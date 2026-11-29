# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Explicit allowlist registry and parameter validation for Wakis MCP templates.

Exposes the six core validated template builders of `wakis.templates`
(`rectangular_waveguide`, `slab_waveguide`, `patch_antenna`,
`dipole_antenna`, `dielectric_slab_cell`, `patch_array_cell`) together with the
14 tutorial textbook templates registered in `registry_tutorial_{a,b,c}`. Each
entry fixes the builder, analyzer, default run arguments, allowed extra
simulation keywords, and validation notes from `docs/templates.md` or
`docs/mcp.md`.
"""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..templates.antennas import (
    dipole_antenna,
    dipole_results,
    patch_antenna,
    patch_results,
)
from ..templates.periodic import (
    dielectric_slab_cell,
    patch_array_cell,
    reflection_transmission,
)
from ..templates.shapes import resolve_material
from ..templates.waveguides import (
    rectangular_waveguide,
    slab_results,
    slab_waveguide,
    waveguide_s_parameters,
)

ALLOWED_SIMULATION_EXTRAS: tuple[str, ...] = (
    "cells_per_wavelength",
    "n_freqs",
    "max_cell",
    "padding",
)

REFUSED_PARAMETERS: frozenset[str] = frozenset(
    {
        "dtype",
        "domain",
        "boundaries",
        "structures",
        "mesh_overrides",
        "min_cells_per_feature",
        "n_pml",
        "grading",
        "cfln",
        "k_bloch",
        "averaging",
    }
)

MATERIAL_PARAMETERS: frozenset[str] = frozenset(
    {"substrate", "core", "cladding", "eps_r"}
)

# Fallback parameter descriptions for builders whose docstring uses prose
# instead of a numpydoc Parameters section (`dielectric_slab_cell`).
_FALLBACK_PARAM_DOCS: dict[str, dict[str, tuple[str | None, str]]] = {
    "dielectric_slab_cell": {
        "eps_r": (
            None,
            "Slab relative permittivity (number >= 1 or dispersive material key).",
        ),
        "thickness": ("m", "Slab thickness along z [m]. Default 10 mm."),
        "f_min": ("Hz", "Lower band edge [Hz]. Default 2 GHz."),
        "f_max": ("Hz", "Upper band edge [Hz]. Default 12 GHz."),
    }
}

# Exact sections copied from `docs/templates.md` (since the docs directory is
# not installed in wheel distributions).
TEMPLATE_DOCS_MD: dict[str, str] = {
    "rectangular_waveguide": (
        "### Rectangular waveguide: `rectangular_waveguide`\n\n"
        "WR-90 (default) PEC guide along z with a TE10 `ModeSource` and two\n"
        "`ModeMonitor` ports, optionally with a thin symmetric inductive iris\n"
        "(`iris_width`). `waveguide_s_parameters` gives S11 and S21 normalized by the\n"
        "injected mode. Empty guide: |S21| = 1 within 1.1 %, |S11| < 3e-3 over\n"
        "1.25-1.9 f_c; the phase advance matches the TE10 propagation\n"
        "constant. Iris (12 mm): |S11|^2+|S21|^2 = 1 within 1.5 %, |S11| within 0.05 of\n"
        "the shunt-susceptance model."
    ),
    "slab_waveguide": (
        "### Silicon photonics: `slab_waveguide` and `PhotonicCircuit`\n\n"
        "220 nm silicon slab (Sellmeier silicon, dispersive) in SiO2 at 1550 nm,\n"
        "2D-like (one periodic cell along y), or a 3D strip with `width=...`. A TE0\n"
        "`ModeSource` and two `ModeMonitor`s; `slab_results` returns the transmission,\n"
        "the effective index from the phase advance and the mode-solver index.\n"
        "Validated: T = 1 within 1.3e-3, n_eff within 0.25 % of the\n"
        "dispersive slab eigenvalue equation over 1395-1705 nm (11 cells across the\n"
        "core)."
    ),
    "patch_antenna": (
        "### Rectangular patch antenna: `patch_antenna`\n\n"
        "Probe-fed rectangular patch on a finite grounded substrate. Defaults: FR-4\n"
        '(eps_r = 4.4, lossless; pass `substrate="fr4"` or `"ro4350b"` for the\n'
        "dispersive, lossy laminate models), h = 1.6 mm, 2.45 GHz, 50 Ohm.\n"
        "The template designs W and L with the transmission-line model (TLM) and\n"
        "places the probe where the cavity-model resistance R(0)cos^2(pi y_0/L) equals\n"
        "50 Ohm; `sim.design` lists all design values.\n\n"
        "Validated (tests/test_027_templates.py): eps_r = 2.2, h = 3.2 mm,\n"
        "15 cells/lambda: resonance -3.1 % from TLM, |S11| = -12 dB, D = 8.0 dBi (15 s);\n"
        "FR-4 at 20 cells/lambda (3 cells across h): -2.5 %, -11.0 dB, 6.4 dBi (~2 min);\n"
        "FR-4 at 30 cells/lambda (4 cells across h): -2.7 %, -11.0 dB, 6.5 dBi (~5 min)."
    ),
    "dipole_antenna": (
        "### Half-wave dipole: `dipole_antenna`\n\n"
        "Centre-fed straight wire along z with a one-cell lumped gap port (Z_0 = 73 Ohm).\n"
        "`dipole_results` returns the first resonance (Im Z_in = 0), the\n"
        "length in wavelengths, Z_in and the directivity. Expect\n"
        "L ~ 0.47-0.48 lambda at resonance, Z_in ~ 70 Ohm and D = 1.64 (2.15 dBi).\n"
        "The zero-radius wire has an effective radius and gap proportional to the cell\n"
        "size, so the resonance converges at first order: 0.434 lambda at 20 cells/lambda,\n"
        "0.445 at 30, 0.452 at 40, 0.460 at 60, extrapolating to 0.47-0.48 lambda. Use\n"
        "40+ cells/lambda, or extrapolate from two meshes as the tests do. The input\n"
        "resistance at resonance is 72.6-72.9 Ohm and D = 2.10-2.20 dBi on all meshes."
    ),
    "dielectric_slab_cell": (
        "### Periodic unit cells: `unit_cell`, `dielectric_slab_cell`, `patch_array_cell`\n\n"
        "Unit cell periodic in x and y, CPML along z, x-polarized plane wave at\n"
        "normal incidence from a sheet current. `reflection_transmission(sim)` returns\n"
        "R and T normalized by the empty-cell reference run (call\n"
        "`sim.run(reference=True)`). These are the specular values, meaningful below\n"
        "the grating threshold f < c/p. Validated: a dielectric slab against the Airy\n"
        "formulas (|Delta T| < 0.016 at >= 20 cells/lambda); a square patch array (p = 15 mm,\n"
        "12 mm patches) is transparent at low frequency (R = 0.2 at 0.2 c/p) and\n"
        "totally reflecting just below c/p (R = 0.995), with R + T = 1 within 3e-4."
    ),
    "patch_array_cell": (
        "### Periodic unit cells: `unit_cell`, `dielectric_slab_cell`, `patch_array_cell`\n\n"
        "Unit cell periodic in x and y, CPML along z, x-polarized plane wave at\n"
        "normal incidence from a sheet current. `reflection_transmission(sim)` returns\n"
        "R and T normalized by the empty-cell reference run (call\n"
        "`sim.run(reference=True)`). These are the specular values, meaningful below\n"
        "the grating threshold f < c/p. Validated: a dielectric slab against the Airy\n"
        "formulas (|Delta T| < 0.016 at >= 20 cells/lambda); a square patch array (p = 15 mm,\n"
        "12 mm patches) is transparent at low frequency (R = 0.2 at 0.2 c/p) and\n"
        "totally reflecting just below c/p (R = 0.995), with R + T = 1 within 3e-4."
    ),
}


@dataclass(frozen=True)
class TemplateEntry:
    """Registry record for an allowlisted Wakis template builder."""

    name: str
    short_name: str
    category: str
    builder: Callable[..., Any]
    analyzer: Callable[..., Any]
    run_kwargs: dict[str, Any]
    allowed_extra: tuple[str, ...]
    results: tuple[str, ...]
    curves: tuple[str, ...]
    validated_in: str
    docs_md: str
    touchstone_1port: bool = False
    runner: str = "simulation"
    fixed_steps: bool = False
    spectra_curves: tuple[str | tuple[str, str], ...] | None = None
    spectra_ylabel: str | None = None


def _first_paragraph(doc: str | None) -> str:
    """Extract the first paragraph of a docstring as a single line."""
    if not doc:
        return ""
    cleaned = inspect.cleandoc(doc)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    if not paragraphs:
        return ""
    return " ".join(line.strip() for line in paragraphs[0].splitlines())


def _parse_numpydoc_parameters(
    template_name: str, builder: Callable[..., Any]
) -> dict[str, tuple[str | None, str]]:
    """
    Parse parameter units and descriptions from a numpydoc docstring.

    Returns a mapping `param_name -> (unit_or_none, description)`.
    """
    doc = inspect.cleandoc(builder.__doc__ or "")
    lines = doc.splitlines()
    parsed: dict[str, tuple[str | None, str]] = {}

    # Locate "Parameters\n----------"
    param_start = None
    for idx in range(len(lines) - 1):
        if lines[idx].strip() == "Parameters" and set(lines[idx + 1].strip()) == {"-"}:
            param_start = idx + 2
            break

    if param_start is not None:
        current_names: list[str] = []
        current_desc_lines: list[str] = []

        def _flush() -> None:
            if not current_names:
                return
            desc = " ".join(s.strip() for s in current_desc_lines if s.strip())
            unit_match = re.search(r"\[([^\]]+)\]", desc)
            unit = unit_match.group(1) if unit_match else None
            for pname in current_names:
                parsed[pname] = (unit, desc)

        for idx in range(param_start, len(lines)):
            line = lines[idx]
            # Stop at next section header
            if (
                idx + 1 < len(lines)
                and line.strip()
                and not line.startswith(" ")
                and len(lines[idx + 1].strip()) >= 3
                and set(lines[idx + 1].strip()) == {"-"}
            ):
                break
            if not line.strip():
                continue
            if not line.startswith(" "):
                _flush()
                current_desc_lines = []
                header_left = line.split(":", 1)[0].strip()
                if header_left.startswith("*"):
                    current_names = []
                else:
                    current_names = [
                        n.strip() for n in header_left.split(",") if n.strip()
                    ]
            else:
                current_desc_lines.append(line)
        _flush()

    if template_name in _FALLBACK_PARAM_DOCS:
        for pname, info in _FALLBACK_PARAM_DOCS[template_name].items():
            if pname not in parsed:
                parsed[pname] = info

    return parsed


def _parameter_type_label(pname: str, default: Any) -> str:
    """Determine the public schema type label for a builder parameter."""
    if pname in MATERIAL_PARAMETERS:
        return "float | str"
    if isinstance(default, bool):
        return "bool"
    if (
        isinstance(default, int)
        or pname.endswith("_cells")
        or pname.startswith("n_")
        or pname == "cells_across"
    ):
        return "int"
    if default is None:
        return "float | null"
    return "float"


def _build_parameter_specs(entry: TemplateEntry) -> list[dict[str, Any]]:
    """Build parameter descriptor dicts in exact `inspect.signature` order."""
    sig = inspect.signature(entry.builder)
    doc_map = _parse_numpydoc_parameters(entry.name, entry.builder)
    specs: list[dict[str, Any]] = []
    for pname, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            continue
        default = None if param.default is inspect.Parameter.empty else param.default
        unit, desc = doc_map.get(pname, (None, ""))
        specs.append(
            {
                "name": pname,
                "default": default,
                "type": _parameter_type_label(pname, default),
                "unit": unit,
                "description": desc,
            }
        )
    return specs


# Run defaults copied from `tests/test_027_templates.py`:
# - `rectangular_waveguide`: `sim.run()` (energy_decay=1e-4, reference=False), l.147
# - `slab_waveguide`: `sim.run()` (energy_decay=1e-4, reference=False), l.193
# - `patch_antenna`: `sim.run(energy_decay=1e-4)`, l.291 (`docs/templates.md` l.26)
# - `dipole_antenna`: `sim.run()` (energy_decay=1e-4, reference=False), l.220
# - `dielectric_slab_cell`: `sim.run(reference=True)` (energy_decay=1e-4), l.107
# - `patch_array_cell`: `sim.run(reference=True, energy_decay=1e-5)`, l.124
REGISTRY: dict[str, TemplateEntry] = {
    "rectangular_waveguide": TemplateEntry(
        name="rectangular_waveguide",
        short_name="rwg",
        category="waveguide",
        builder=rectangular_waveguide,
        analyzer=waveguide_s_parameters,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "max_abs_s11",
            "min_abs_s21",
            "max_abs_s21",
            "power_balance_min",
            "power_balance_max",
        ),
        curves=("S11", "S21"),
        validated_in="docs/templates.md#rectangular-waveguide-rectangular_waveguide",
        docs_md=TEMPLATE_DOCS_MD["rectangular_waveguide"],
        touchstone_1port=False,
    ),
    "slab_waveguide": TemplateEntry(
        name="slab_waveguide",
        short_name="slab",
        category="waveguide",
        builder=slab_waveguide,
        analyzer=slab_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=tuple(
            k for k in ALLOWED_SIMULATION_EXTRAS if k != "cells_per_wavelength"
        ),
        results=(
            "min_transmission",
            "max_transmission",
            "neff_center",
            "neff_modes_center",
        ),
        curves=("transmission", "neff", "neff_modes"),
        validated_in="docs/templates.md#silicon-photonics-slab_waveguide-and-photoniccircuit",
        docs_md=TEMPLATE_DOCS_MD["slab_waveguide"],
        touchstone_1port=False,
    ),
    "patch_antenna": TemplateEntry(
        name="patch_antenna",
        short_name="patch",
        category="antenna",
        builder=patch_antenna,
        analyzer=patch_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=tuple(
            k for k in ALLOWED_SIMULATION_EXTRAS if k != "cells_per_wavelength"
        ),
        results=(
            "resonance",
            "resonance_error",
            "s11_min_db",
            "impedance",
            "bandwidth",
            "directivity",
            "directivity_dbi",
            "directivity_frequency",
        ),
        curves=("S11", "Zin"),
        validated_in="docs/templates.md#rectangular-patch-antenna-patch_antenna",
        docs_md=TEMPLATE_DOCS_MD["patch_antenna"],
        touchstone_1port=True,
    ),
    "dipole_antenna": TemplateEntry(
        name="dipole_antenna",
        short_name="dipole",
        category="antenna",
        builder=dipole_antenna,
        analyzer=dipole_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=tuple(
            k for k in ALLOWED_SIMULATION_EXTRAS if k != "cells_per_wavelength"
        ),
        results=(
            "resonance",
            "length_wavelengths",
            "impedance",
            "directivity",
            "directivity_dbi",
            "directivity_frequency",
        ),
        curves=("S11", "Zin"),
        validated_in="docs/templates.md#half-wave-dipole-dipole_antenna",
        docs_md=TEMPLATE_DOCS_MD["dipole_antenna"],
        touchstone_1port=True,
    ),
    "dielectric_slab_cell": TemplateEntry(
        name="dielectric_slab_cell",
        short_name="dslab",
        category="periodic",
        builder=dielectric_slab_cell,
        analyzer=reflection_transmission,
        run_kwargs={"energy_decay": 1e-4, "reference": True},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "min_R",
            "max_R",
            "min_T",
            "max_T",
            "power_balance_min",
            "power_balance_max",
        ),
        curves=("R", "T", "R_plus_T"),
        validated_in="docs/templates.md#periodic-unit-cells-unit_cell-dielectric_slab_cell-patch_array_cell",
        docs_md=TEMPLATE_DOCS_MD["dielectric_slab_cell"],
        touchstone_1port=False,
    ),
    "patch_array_cell": TemplateEntry(
        name="patch_array_cell",
        short_name="parray",
        category="periodic",
        builder=patch_array_cell,
        analyzer=reflection_transmission,
        run_kwargs={"energy_decay": 1e-5, "reference": True},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "min_R",
            "max_R",
            "min_T",
            "max_T",
            "power_balance_min",
            "power_balance_max",
        ),
        curves=("R", "T", "R_plus_T"),
        validated_in="docs/templates.md#periodic-unit-cells-unit_cell-dielectric_slab_cell-patch_array_cell",
        docs_md=TEMPLATE_DOCS_MD["patch_array_cell"],
        touchstone_1port=False,
    ),
}


def get_template_entry(name: str) -> TemplateEntry:
    """Return the `TemplateEntry` for `name` or raise `ValueError`."""
    if not isinstance(name, str) or name not in REGISTRY:
        raise ValueError(f"Unknown template {name!r}. Choose one of {list(REGISTRY)}.")
    return REGISTRY[name]


def list_templates() -> list[dict[str, str]]:
    """Return `[{name, category, summary}]` for all registered templates."""
    return [
        {
            "name": entry.name,
            "category": entry.category,
            "summary": _first_paragraph(entry.builder.__doc__),
        }
        for entry in REGISTRY.values()
    ]


def describe_template(name: str) -> dict[str, Any]:
    """Return the full schema and validation metadata for template `name`."""
    entry = get_template_entry(name)
    return {
        "name": entry.name,
        "summary": _first_paragraph(entry.builder.__doc__),
        "parameters": _build_parameter_specs(entry),
        "allowed_extra": list(ALLOWED_SIMULATION_EXTRAS),
        "results": list(entry.results),
        "run_defaults": dict(entry.run_kwargs),
        "validated_in": entry.validated_in,
    }


def template_resource_text(name: str) -> str:
    """Return the builder docstring + `docs/templates.md` section for `name`."""
    entry = get_template_entry(name)
    doc = inspect.cleandoc(entry.builder.__doc__ or "")
    return f"# Template `{entry.name}`\n\n{doc}\n\n{entry.docs_md}\n"


def _check_unknown_parameters(
    raw_params: dict[str, Any], allowed_names: set[str]
) -> None:
    """Raise `ValueError` if any key in `raw_params` is not in `allowed_names`."""
    for key in raw_params:
        if key in REFUSED_PARAMETERS:
            raise ValueError(
                f"Parameter {key!r} is not allowed through the MCP server."
            )
        if key not in allowed_names:
            raise ValueError(
                f"Unknown parameter {key!r}. Allowed parameters: {sorted(allowed_names)}."
            )


def _is_sequence_or_mapping(val: Any) -> bool:
    """Return True if `val` is a container rather than a scalar value."""
    return isinstance(val, (list, tuple, dict, set, np.ndarray))


def _is_bool_value(val: Any) -> bool:
    """Return True if `val` is a bool instance."""
    return isinstance(val, bool)


def _is_int_value(val: Any) -> bool:
    """Return True if `val` is an integer and not a boolean."""
    return not isinstance(val, bool) and isinstance(val, (int, np.integer))


def _is_real_number(val: Any) -> bool:
    """Return True if `val` is an int/float and not a boolean."""
    return not isinstance(val, bool) and isinstance(val, (int, float, np.number))


def _validate_single_value(
    key: str,
    val: Any,
    sig_param: inspect.Parameter | None,
    allow_gpu: bool,
) -> Any:
    """Validate and normalize a single template or simulation parameter value."""
    if _is_sequence_or_mapping(val):
        raise ValueError(
            f"Parameter {key!r} must be a scalar, not {type(val).__name__}."
        )

    if key == "use_gpu":
        if not _is_bool_value(val):
            raise ValueError("Parameter 'use_gpu' must be a boolean.")
        if val and not allow_gpu:
            raise ValueError(
                "Parameter 'use_gpu=True' is refused because 'allow_gpu' is false in server config."
            )
        return val

    # Check material parameters (`substrate`, `core`, `cladding`, `eps_r`)
    if key in MATERIAL_PARAMETERS:
        if _is_bool_value(val) or val is None:
            raise ValueError(
                f"Material parameter {key!r} must be a positive number or material name."
            )
        if isinstance(val, str):
            resolve_material(val)
            return val.lower()
        if _is_real_number(val):
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Parameter {key!r} must be finite, got {val!r}.")
            resolve_material(fval)
            return fval
        raise ValueError(
            f"Material parameter {key!r} must be a float or str, got {type(val).__name__}."
        )

    default = None if sig_param is None else sig_param.default

    # Boolean parameters
    if _is_bool_value(default):
        if not _is_bool_value(val):
            raise ValueError(f"Parameter {key!r} must be a boolean.")
        return val

    # Integer parameters (`*_cells`, `n_*`, `cells_across`, or int default)
    is_int_param = (
        _is_int_value(default)
        or key.endswith("_cells")
        or key.startswith("n_")
        or key == "cells_across"
    )
    if is_int_param:
        if not _is_int_value(val):
            raise ValueError(f"Parameter {key!r} must be an integer, got {val!r}.")
        ival = int(val)
        if ival < 1:
            raise ValueError(f"Parameter {key!r} must be >= 1, got {ival}.")
        if key == "n_freqs" and ival > 2001:
            raise ValueError(f"Parameter 'n_freqs' must be <= 2001, got {ival}.")
        return ival

    # Nullable float parameters (default is None, or `max_cell`, `padding`)
    nullable = (sig_param is not None and default is None) or key in (
        "max_cell",
        "padding",
    )
    if val is None:
        if nullable:
            return None
        raise ValueError(f"Parameter {key!r} cannot be null.")

    if not _is_real_number(val):
        raise ValueError(f"Parameter {key!r} must be a finite number, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Parameter {key!r} must be finite, got {val!r}.")
    if key in ("cells_per_wavelength", "max_cell", "padding") and fval <= 0:
        raise ValueError(f"Parameter {key!r} must be > 0, got {fval}.")
    return fval


def validate_parameters(
    template_name: str,
    parameters: dict[str, Any] | None,
    *,
    allow_gpu: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Validate user parameters for `template_name` and fill signature defaults.

    Parameters
    ----------
    template_name : str
        Name of a registered template.
    parameters : dict or None
        User-supplied parameter overrides.
    allow_gpu : bool, optional
        Whether `use_gpu=True` is permitted by server configuration.

    Returns
    -------
    filled_parameters : dict
        All builder signature parameters (with defaults filled) plus any
        validated extra simulation kwargs.
    call_kwargs : dict
        Keyword arguments to pass directly to `entry.builder(**call_kwargs)`.
    """
    entry = get_template_entry(template_name)
    if parameters is None:
        raw_params: dict[str, Any] = {}
    elif isinstance(parameters, dict):
        raw_params = dict(parameters)
    else:
        raise ValueError("parameters must be a JSON object (dict).")

    sig = inspect.signature(entry.builder)
    sig_params = {
        k: p
        for k, p in sig.parameters.items()
        if p.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    }
    allowed_names = (
        set(sig_params.keys()) | set(ALLOWED_SIMULATION_EXTRAS) | {"use_gpu"}
    )

    _check_unknown_parameters(raw_params, allowed_names)

    # Start with exact signature defaults
    filled: dict[str, Any] = {
        k: (None if p.default is inspect.Parameter.empty else p.default)
        for k, p in sig_params.items()
    }
    call_kwargs: dict[str, Any] = dict(filled)

    for key, val in raw_params.items():
        if key not in allowed_names:
            # Reachable only if `_check_unknown_parameters` is monkeypatched in
            # mutation testing (MU6): record in `filled` without crashing
            # `Simulation.__init__` with a TypeError.
            filled[key] = val
            continue
        cleaned = _validate_single_value(
            key, val, sig_params.get(key), allow_gpu=allow_gpu
        )
        filled[key] = cleaned
        call_kwargs[key] = cleaned

    return filled, call_kwargs


# Templates derived from the tutorial textbook live in per-chapter-group modules.
from .registry_tutorial_a import EXTRA_TEMPLATES as _EXTRA_A  # noqa: E402
from .registry_tutorial_b import EXTRA_TEMPLATES as _EXTRA_B  # noqa: E402
from .registry_tutorial_c import EXTRA_TEMPLATES as _EXTRA_C  # noqa: E402

REGISTRY.update(_EXTRA_A)
REGISTRY.update(_EXTRA_B)
REGISTRY.update(_EXTRA_C)
TEMPLATES = REGISTRY
