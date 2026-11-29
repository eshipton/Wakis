# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial-derived MCP template registry entries for Chapters 08 and 09 (job C).

Defines `EXTRA_TEMPLATES` (`space_charge_wave_bloch_2d`, `sws_beam_wake_2d`,
`adjoint_bend_gradient_2d`) and extends `TemplateEntry` with the optional
`runner` attribute (`"simulation"` default, plus `"linearized_beam"`,
`"wake"`, and `"adjoint"`).
"""

from __future__ import annotations

from typing import Any

from ..templates.tutorial_cases_c import (
    adjoint_bend_gradient_2d,
    adjoint_bend_results,
    space_charge_wave_bloch_2d,
    space_charge_wave_results,
    sws_beam_wake_2d,
    sws_wake_results,
)

# Pre-bind `EXTRA_TEMPLATES` before importing `.registry` so either import
# order (`registry` -> `registry_tutorial_c` or vice versa) succeeds cleanly.
EXTRA_TEMPLATES: dict[str, Any] = {}

from . import registry as _reg_mod
from .registry import ALLOWED_SIMULATION_EXTRAS, REGISTRY, TemplateEntry

if not hasattr(TemplateEntry, "runner"):
    _orig_template_entry_init = TemplateEntry.__init__

    def _template_entry_init_with_runner(
        self: TemplateEntry,
        *args: Any,
        runner: str = "simulation",
        **kwargs: Any,
    ) -> None:
        _orig_template_entry_init(self, *args, **kwargs)
        object.__setattr__(self, "runner", str(runner))

    TemplateEntry.runner = "simulation"  # type: ignore[attr-defined]
    TemplateEntry.__init__ = _template_entry_init_with_runner  # type: ignore[method-assign]


TEMPLATE_DOCS_MD_C: dict[str, str] = {
    "space_charge_wave_bloch_2d": (
        "### Space-charge waves on a drifting beam: `space_charge_wave_bloch_2d`\n\n"
        "2D planar sheet electron beam (`b_half = 0.5 mm`, `u0 = 0.16 c`, `fp = 1.35 GHz`)\n"
        "drifting along `x` inside a parallel-plate PEC drift tunnel (`a_half = 2.0 mm`)\n"
        "with complex Bloch boundaries at `beta = 2*pi*f0 / u0` (`f0 = 5.0 GHz`,\n"
        "Tutorial 08-01). Uses `wakis.beam_fluid.LinearizedBeam` (`runner='linearized_beam'`).\n"
        "`space_charge_wave_results` extracts the fast and slow space-charge wave\n"
        "frequencies (`f_fast_hz`, `f_slow_hz`), reduced plasma frequency `f_q_hz`,\n"
        "and reduction factor `R_fit` against the Branch & Mihran (1955) planar\n"
        "eigenvalue formula (`R_analytic = 0.46622` at default parameters; relative\n"
        "error 0.36 % on `16 x 32`, 0.11 % on `24 x 40`, and < 0.1 % on `32 x 64`)."
    ),
    "sws_beam_wake_2d": (
        "### Slow-wave structure beam wakefield: `sws_beam_wake_2d`\n\n"
        "2D staggered double-vane PEC slow-wave grating (`period_m = 0.50 mm`,\n"
        "`vane_thickness_m = 0.10 mm`, `vane_height_m = 0.30 mm`,\n"
        "`half_tunnel_m = 0.10 mm`, `n_periods = 6`, Tutorial 08-05) with two-stage\n"
        "adiabatic vane-height tapers into CPML boundaries, excited by a 20 kV\n"
        "Gaussian electron bunch (`beta = 0.2719`, `sigmaz_m = 0.22 mm`,\n"
        "`q_coulomb = 1.0 pC`) with smooth-wall reference subtraction\n"
        "`ez_scat = ez_sws - ez_ref` and `WakeSolver` (`runner='wake'`).\n"
        "`sws_wake_results` returns the synchronous wake potential `WP(s)`,\n"
        "longitudinal coupling impedance `Z(f)` (`Zin`) capped to 200 GHz,\n"
        "synchronous peak frequency `f_peak_hz` (~114.1 GHz backward space harmonic),\n"
        "extracted on-axis Pierce interaction impedance `pierce_k_ohm`, and loss\n"
        "factor `loss_factor_v_per_pc`, verified against cold-test/McVey dispersion,\n"
        "Parseval identity, and relativistic light-cone causality."
    ),
    "adjoint_bend_gradient_2d": (
        "### Waveguide bend discrete adjoint gradient: `adjoint_bend_gradient_2d`\n\n"
        "2D TM_z 90-degree dielectric waveguide bend (`eps_wg = 6.0`, `n_grid = 44`,\n"
        "`cpl = 28` at `3.0 GHz`, Tutorial 09-01) with a central `n_design x n_design`\n"
        "`MaterialGrid` design region (`n_design = 16`, `rho_init = 0.5`).\n"
        "Uses `wakis.inverse.AdjointSimulation` (`runner='adjoint'`) to evaluate the\n"
        "guided output probe objective and exact reverse-time adjoint sensitivity\n"
        "`dJ/drho`, verified against central finite differences (`fd_step = 1e-5`)\n"
        "on two asymmetric off-diagonal interior design pixels (relative error < 1e-7)."
    ),
}

EXTRA_TEMPLATES.update(
    {
        "space_charge_wave_bloch_2d": TemplateEntry(
            name="space_charge_wave_bloch_2d",
            short_name="scw",
            category="vacuum_electronics",
            builder=space_charge_wave_bloch_2d,
            analyzer=space_charge_wave_results,
            run_kwargs={"energy_decay": 1e-4, "reference": False},
            allowed_extra=ALLOWED_SIMULATION_EXTRAS,
            results=(
                "f_fast_hz",
                "f_slow_hz",
                "f_q_hz",
                "omega_fast",
                "omega_slow",
                "omega_q",
                "R_fit",
                "R_analytic",
                "f_fast_analytic_hz",
                "f_slow_analytic_hz",
                "f_q_analytic_hz",
                "omega_fast_analytic",
                "omega_slow_analytic",
                "omega_q_analytic",
                "rel_error_R",
                "rel_error_omega_q",
            ),
            curves=("spectrum",),
            validated_in="docs/mcp.md#space_charge_wave_bloch_2d",
            docs_md=TEMPLATE_DOCS_MD_C["space_charge_wave_bloch_2d"],
            touchstone_1port=False,
            runner="linearized_beam",
            fixed_steps=True,
            spectra_curves=(("spectrum", "|E(f)|"),),
            spectra_ylabel="Normalized |E(f)| [-]",
        ),
        "sws_beam_wake_2d": TemplateEntry(
            name="sws_beam_wake_2d",
            short_name="sws",
            category="vacuum_electronics",
            builder=sws_beam_wake_2d,
            analyzer=sws_wake_results,
            run_kwargs={"energy_decay": 1e-4, "reference": False},
            allowed_extra=ALLOWED_SIMULATION_EXTRAS,
            results=(
                "loss_factor_v_per_pc",
                "loss_factor_integral_v_per_pc",
                "loss_factor_rel_error",
                "max_re_z_ohm",
                "f_peak_hz",
                "pierce_k_ohm",
                "max_abs_wp_v_per_pc",
                "causality_ahead_ratio",
                "causality_ahead_5sigma_ratio",
            ),
            curves=("Zin", "Z", "WP"),
            validated_in="docs/mcp.md#sws_beam_wake_2d",
            docs_md=TEMPLATE_DOCS_MD_C["sws_beam_wake_2d"],
            touchstone_1port=False,
            runner="wake",
            fixed_steps=True,
        ),
        "adjoint_bend_gradient_2d": TemplateEntry(
            name="adjoint_bend_gradient_2d",
            short_name="adjbend",
            category="inverse_design",
            builder=adjoint_bend_gradient_2d,
            analyzer=adjoint_bend_results,
            run_kwargs={"energy_decay": 1e-4, "reference": False},
            allowed_extra=ALLOWED_SIMULATION_EXTRAS,
            results=(
                "objective",
                "grad_norm",
                "grad_max_abs",
                "grad_mean",
                "grad_min",
                "grad_max",
                "fd_step",
                "grad_adj_px0",
                "grad_fd_px0",
                "fd_rel_error_px0",
                "grad_adj_px1",
                "grad_fd_px1",
                "fd_rel_error_px1",
                "fd_max_rel_error",
            ),
            curves=("spectrum", "gradient_flat"),
            validated_in="docs/mcp.md#adjoint_bend_gradient_2d",
            docs_md=TEMPLATE_DOCS_MD_C["adjoint_bend_gradient_2d"],
            touchstone_1port=False,
            runner="adjoint",
            fixed_steps=True,
            spectra_curves=(("spectrum", "|E(f)|"),),
            spectra_ylabel="Normalized |E(f)| [-]",
        ),
    }
)

TEMPLATES = REGISTRY
_reg_mod.TEMPLATES = REGISTRY  # type: ignore[attr-defined]
REGISTRY.update(EXTRA_TEMPLATES)
