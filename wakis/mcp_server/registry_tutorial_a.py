# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Extra MCP template registry entries for Chapters 01--04 (`registry_tutorial_a`).

Defines `EXTRA_TEMPLATES` containing `TemplateEntry` records for the six
tutorial-derived templates in `wakis.templates.tutorial_cases_a`:
`oblique_dielectric_slab`, `emi_shielding_slab`, `temporal_interface_1d`,
`mie_cylinder_2d`, `single_slit_diffraction_2d`, and `dipole_near_mirror_2d`.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np

from ..dispersive import dispersive_lib
from ..templates.tutorial_cases_a import (
    dipole_near_mirror_2d,
    dipole_near_mirror_results,
    emi_shielding_results,
    emi_shielding_slab,
    mie_cylinder_2d,
    mie_cylinder_results,
    oblique_dielectric_slab,
    oblique_slab_results,
    single_slit_diffraction_2d,
    single_slit_results,
    temporal_interface_1d,
    temporal_interface_results,
)
from . import registry as _reg
from .registry import ALLOWED_SIMULATION_EXTRAS, REFUSED_PARAMETERS, TemplateEntry

TEMPLATE_DOCS_TUTORIAL_A: dict[str, str] = {
    "oblique_dielectric_slab": (
        "### Oblique dielectric slab: `oblique_dielectric_slab` (Ch01 · `01-02_slab_rt`)\n\n"
        "Homogeneous or dispersive dielectric slab under normal or oblique Bloch\n"
        "plane-wave incidence (`theta_inc_rad`, `'s'`/`'p'` polarization) with\n"
        "Kottke subpixel smoothing and two-run `FluxMonitor` reference normalization.\n"
        "`oblique_slab_results(sim)` returns broadband reflectance `R(f)`,\n"
        "transmittance `T(f)`, power balance `R + T`, and RMS error against the\n"
        "exact Fresnel/Airy transfer matrix (`slab_reflection_transmission` /\n"
        "`slab_rt_oblique`). Validated: normal-incidence RMS error < 6e-3 at\n"
        "28 cells/lambda, |R + T - 1| < 1e-5, and Brewster-angle p-polarization\n"
        "reflection R_p(theta_B) < 1e-3."
    ),
    "emi_shielding_slab": (
        "### EMI shielding slab: `emi_shielding_slab` (Ch02 · `02-04_emi_shielding_materials`)\n\n"
        "Normal-incidence plane-wave reflection, transmission, absorption, and\n"
        "Schelkunoff shielding effectiveness across the six commercial EMI\n"
        "material classes in `wakis.dispersive.dispersive_lib` (`'magnetic particle\n"
        "silicone'`, `'sendust flake sheet'`, `'tio2 ceramic'`, `'cnt silicone'`,\n"
        "`'ni-graphite silicone'`, `'copper foil'`) on a locally refined z-mesh or\n"
        "subcell zero-thickness conductive sheet (`use_thin_sheet=True`).\n"
        "Validated against the exact magnetodielectric transfer matrix and\n"
        "Schelkunoff decomposition `SE = SE_R + SE_A + SE_M`."
    ),
    "temporal_interface_1d": (
        "### 1D temporal interface: `temporal_interface_1d` (Ch03 · `03-06_time_varying_media`)\n\n"
        "Abrupt temporal permittivity switch `eps1 -> eps2` on a 1D periodic FIT\n"
        "domain seeded with a single forward-travelling Yee eigenmode.\n"
        "`temporal_interface_results(sim)` extracts the time-refracted forward\n"
        "amplitude `tau_E`, signed time-reflected backward amplitude `rho_E`,\n"
        "displacement coefficients `tau_D, rho_D` from `solver.get_D()`,\n"
        "post-switch frequency ratio `omega_ratio = omega_2/omega_1`, energy ratio\n"
        "`W_2/W_1`, wave-action conservation, and the discrete Ampère curl-H jump\n"
        "residual `d_continuity_rel_err` against `wakis.time_varying.temporal_fresnel_coefficients`."
    ),
    "mie_cylinder_2d": (
        "### 2D Mie cylinder scattering: `mie_cylinder_2d` (Ch04 · `04-04_mie_cylinder`)\n\n"
        "Broadband total-field/scattered-field (`TFSFSource`) plane-wave scattering\n"
        "by a circular dielectric (`n_cyl >= 1`) or PEC (`n_cyl='pec'`) cylinder in\n"
        "2D for TM (`E_z` || axis) or TE (`H_z` || axis) polarization.\n"
        "`mie_cylinder_results(sim)` returns scattering, extinction, and absorption\n"
        "efficiencies `Q_sca, Q_ext, Q_abs` and cross sections per unit length\n"
        "`C_sca_m, C_ext_m` validated against the exact Bohren & Huffman Bessel/Hankel\n"
        "series (`wakis.analytic.cylinder_efficiencies` and `pec_cylinder_efficiencies`)."
    ),
    "single_slit_diffraction_2d": (
        "### 2D single-slit diffraction: `single_slit_diffraction_2d` (Ch04 · `04-01_single_slit`)\n\n"
        "Plane-wave diffraction by a slit of width `slit_width` in a finite-thickness\n"
        "PEC screen (`screen_thickness > 0`) or conformal knife-edge PEC sheet\n"
        "(`screen_thickness = 0.0`) on a 2D graded mesh for `Ez` (TM_z) or `Hz`\n"
        "(TE_z) polarization. `single_slit_results(sim)` returns the normalized\n"
        "aperture transmission efficiency `tau`, 2D cylindrical far-field intensity\n"
        "`I_farfield(theta)` via `Near2FarMonitor`, the first diffraction null angle\n"
        "`first_null_deg` vs `arcsin(lambda / a)`, and L2 errors against\n"
        "Rayleigh-Sommerfeld and Fraunhofer diffraction theory."
    ),
    "dipole_near_mirror_2d": (
        "### 2D dipole near mirror: `dipole_near_mirror_2d` (Ch05 · `05-03_dipole_near_mirror`)\n\n"
        "2D line dipole (`polarization` in `'y'`, `'x'`, `'z'`) at height `height`\n"
        "above a PEC ground plane (`mirror_type='pec'`) or dispersive Drude silver\n"
        "mirror (`mirror_type='drude_ag'`). `dipole_near_mirror_results(sim)`\n"
        "returns the normalized radiated power (Purcell factor) `purcell_factor`\n"
        "vs `h / lambda` from both local Poynting work (`DFTMonitor`) and enclosing\n"
        "box flux (`Near2FarMonitor` / `FluxMonitor`), validated against exact 2D\n"
        "Bessel image theory (`pec_mirror_purcell_2d`) and CPS Sommerfeld integrals."
    ),
}

EXTRA_TEMPLATES: dict[str, TemplateEntry] = {
    "oblique_dielectric_slab": TemplateEntry(
        name="oblique_dielectric_slab",
        short_name="oslab",
        category="periodic",
        builder=oblique_dielectric_slab,
        analyzer=oblique_slab_results,
        run_kwargs={"energy_decay": 1e-4, "reference": True},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "min_R",
            "max_R",
            "min_T",
            "max_T",
            "R_center",
            "T_center",
            "power_balance_min",
            "power_balance_max",
            "rms_error_R",
            "rms_error_T",
        ),
        curves=("R", "T", "R_plus_T", "R_analytic", "T_analytic"),
        validated_in="docs/mcp.md#ch01-oblique_dielectric_slab",
        docs_md=TEMPLATE_DOCS_TUTORIAL_A["oblique_dielectric_slab"],
        touchstone_1port=False,
        fixed_steps=True,
    ),
    "emi_shielding_slab": TemplateEntry(
        name="emi_shielding_slab",
        short_name="emi",
        category="materials",
        builder=emi_shielding_slab,
        analyzer=emi_shielding_results,
        run_kwargs={"energy_decay": 1e-4, "reference": True},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "min_R",
            "max_R",
            "min_T",
            "max_T",
            "mean_A",
            "mean_SE_db",
            "max_SE_db",
            "SE_R_center_db",
            "SE_A_center_db",
            "rms_error_R",
            "rms_error_T",
        ),
        curves=("R", "T", "R_plus_T", "A", "SE_db", "SE_analytic_db"),
        validated_in="docs/mcp.md#ch02-emi_shielding_slab",
        docs_md=TEMPLATE_DOCS_TUTORIAL_A["emi_shielding_slab"],
        touchstone_1port=False,
        fixed_steps=True,
    ),
    "temporal_interface_1d": TemplateEntry(
        name="temporal_interface_1d",
        short_name="tintf",
        category="materials",
        builder=temporal_interface_1d,
        analyzer=temporal_interface_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "tau_E",
            "rho_E",
            "tau_D",
            "rho_D",
            "omega_ratio",
            "energy_ratio",
            "action_ratio",
            "d_continuity_rel_err",
            "tau_E_analytic",
            "rho_E_analytic",
            "omega_ratio_analytic",
        ),
        curves=("t_s", "e_probe", "d_probe", "b_probe"),
        validated_in="docs/mcp.md#ch03-temporal_interface_1d",
        docs_md=TEMPLATE_DOCS_TUTORIAL_A["temporal_interface_1d"],
        touchstone_1port=False,
        fixed_steps=True,
    ),
    "mie_cylinder_2d": TemplateEntry(
        name="mie_cylinder_2d",
        short_name="miecyl",
        category="scattering",
        builder=mie_cylinder_2d,
        analyzer=mie_cylinder_results,
        run_kwargs={"energy_decay": 2.5e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "mean_Q_sca",
            "max_Q_sca",
            "mean_Q_ext",
            "max_C_sca_m",
            "max_abs_Q_abs",
            "rel_rms_error_Q_sca",
            "rel_rms_error_Q_ext",
        ),
        curves=("x_size", "Q_sca", "Q_ext", "Q_abs", "Q_sca_mie", "C_sca_m", "C_ext_m"),
        validated_in="docs/mcp.md#ch04-mie_cylinder_2d",
        docs_md=TEMPLATE_DOCS_TUTORIAL_A["mie_cylinder_2d"],
        touchstone_1port=False,
        spectra_curves=("Q_sca", "Q_ext", "Q_abs", "Q_sca_mie", "Q_ext_mie"),
        spectra_ylabel="Efficiency Q [-]",
    ),
    "single_slit_diffraction_2d": TemplateEntry(
        name="single_slit_diffraction_2d",
        short_name="slit",
        category="diffraction",
        builder=single_slit_diffraction_2d,
        analyzer=single_slit_results,
        run_kwargs={"energy_decay": 1e-4, "reference": True},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "transmission_efficiency",
            "transmitted_power_per_z",
            "parseval_ratio",
            "first_null_deg",
            "first_null_analytic_deg",
            "first_null_error_deg",
            "l2_error_rayleigh_sommerfeld",
            "l2_error_fraunhofer",
        ),
        curves=(
            "theta_deg",
            "I_farfield",
            "I_fraunhofer",
            "I_rayleigh_sommerfeld",
        ),
        validated_in="docs/mcp.md#ch04-single_slit_diffraction_2d",
        docs_md=TEMPLATE_DOCS_TUTORIAL_A["single_slit_diffraction_2d"],
        touchstone_1port=False,
        fixed_steps=True,
    ),
    "dipole_near_mirror_2d": TemplateEntry(
        name="dipole_near_mirror_2d",
        short_name="dmirror",
        category="antenna",
        builder=dipole_near_mirror_2d,
        analyzer=dipole_near_mirror_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "purcell_center",
            "purcell_flux_center",
            "purcell_analytic_center",
            "min_purcell",
            "max_purcell",
            "h_over_lambda_center",
            "rms_error_purcell",
            "rel_error_center",
        ),
        curves=(
            "h_over_lambda",
            "kh",
            "purcell_factor",
            "purcell_flux",
            "purcell_analytic",
        ),
        validated_in="docs/mcp.md#ch05-dipole_near_mirror_2d",
        docs_md=TEMPLATE_DOCS_TUTORIAL_A["dipole_near_mirror_2d"],
        touchstone_1port=False,
        fixed_steps=True,
        spectra_curves=("purcell_factor", "purcell_flux", "purcell_analytic"),
        spectra_ylabel="Purcell factor F_P [-]",
    ),
}


# ---------------------------------------------------------------------------
# Registry parameter validation and worker/core integration hooks
# ---------------------------------------------------------------------------
_ORIG_PARAM_TYPE_LABEL = _reg._parameter_type_label
_ORIG_VALIDATE_SINGLE = _reg._validate_single_value

_STRING_ENUM_VALUES: dict[str, set[str]] = {
    "polarization": {"s", "p", "te", "tm", "TM", "TE", "Ez", "Hz", "x", "y", "z"},
    "conformal": {"staircase", "all", "tensor", "pec"},
    "mirror_type": {"pec", "drude_ag"},
}


def _extended_parameter_type_label(pname: str, default: Any) -> str:
    """Extend parameter type schema labels for tutorial template parameters."""
    if pname == "n_cyl":
        return "float | str"
    if isinstance(default, str):
        return "str"
    if pname in ("n_cyl", "n_cycles") and isinstance(default, float):
        return "float"
    return _ORIG_PARAM_TYPE_LABEL(pname, default)


def _extended_check_unknown_parameters(
    raw_params: dict[str, Any], allowed_names: set[str]
) -> None:
    """Raise `ValueError` for unknown parameters or refused solver internals."""
    for key in raw_params:
        if key in REFUSED_PARAMETERS and key not in allowed_names:
            raise ValueError(
                f"Parameter {key!r} is not allowed through the MCP server."
            )
        if key not in allowed_names:
            raise ValueError(
                f"Unknown parameter {key!r}. Allowed parameters: {sorted(allowed_names)}."
            )


def _extended_validate_single_value(
    key: str,
    val: Any,
    sig_param: inspect.Parameter | None,
    allow_gpu: bool,
) -> Any:
    """Validate single parameter values including string enums and float `n_*` params."""
    if _reg._is_sequence_or_mapping(val):
        raise ValueError(
            f"Parameter {key!r} must be a scalar, not {type(val).__name__}."
        )

    if key == "n_cyl":
        if _reg._is_bool_value(val) or val is None:
            raise ValueError("Parameter 'n_cyl' must be >= 1.0 or 'pec'.")
        if isinstance(val, str):
            if val.strip().lower() != "pec":
                raise ValueError(
                    f"Parameter 'n_cyl' string value must be 'pec', got {val!r}."
                )
            return "pec"
        if _reg._is_real_number(val):
            fval = float(val)
            if not math.isfinite(fval) or fval < 1.0:
                raise ValueError(
                    f"Parameter 'n_cyl' must be finite and >= 1.0, got {val!r}."
                )
            return fval
        raise ValueError(
            f"Parameter 'n_cyl' must be float or 'pec', got {type(val).__name__}."
        )

    if key == "material_name":
        if not isinstance(val, str):
            raise ValueError(
                f"Parameter 'material_name' must be a string, got {type(val).__name__}."
            )
        norm = val.strip().lower()
        if norm not in dispersive_lib:
            raise ValueError(
                f"Unknown EMI material {val!r}. Allowed: {sorted(dispersive_lib)}."
            )
        return norm

    if key in _STRING_ENUM_VALUES:
        if not isinstance(val, str):
            raise ValueError(
                f"Parameter {key!r} must be a string, got {type(val).__name__}."
            )
        sval = val.strip()
        if sval not in _STRING_ENUM_VALUES[key] and sval.lower() not in {
            s.lower() for s in _STRING_ENUM_VALUES[key]
        }:
            raise ValueError(
                f"Invalid {key!r}={val!r}. Allowed: {sorted(_STRING_ENUM_VALUES[key])}."
            )
        return sval

    if key == "n_cycles":
        if not _reg._is_real_number(val):
            raise ValueError(
                f"Parameter 'n_cycles' must be a finite number, got {val!r}."
            )
        fval = float(val)
        if not math.isfinite(fval) or fval < 2.0:
            raise ValueError(
                f"Parameter 'n_cycles' must be finite and >= 2.0, got {val!r}."
            )
        return fval

    default = None if sig_param is None else sig_param.default
    is_int_param = (
        _reg._is_int_value(default)
        or key.endswith("_cells")
        or (key.startswith("n_") and key not in ("n_cyl", "n_cycles"))
        or key == "cells_across"
    )
    if (
        is_int_param
        and not _reg._is_bool_value(val)
        and isinstance(val, (float, np.floating))
        and math.isfinite(float(val))
        and float(val).is_integer()
    ):
        val = int(val)

    return _ORIG_VALIDATE_SINGLE(key, val, sig_param, allow_gpu)


_reg._parameter_type_label = _extended_parameter_type_label
_reg._check_unknown_parameters = _extended_check_unknown_parameters
_reg._validate_single_value = _extended_validate_single_value
_reg.REGISTRY.update(EXTRA_TEMPLATES)
TEMPLATES: dict[str, TemplateEntry] = _reg.REGISTRY
if not hasattr(_reg, "TEMPLATES"):
    _reg.TEMPLATES = TEMPLATES
