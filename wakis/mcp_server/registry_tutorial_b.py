# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Additional MCP template registry entries for Chapters 05-07 of the Wakis
tutorial textbook (`soi_euler_bend`, `soi_y_junction`,
`quasi_bic_metasurface`, `slanted_grating_coupler`, `dfb_laser_1d`).
"""

from __future__ import annotations

from ..templates.tutorial_cases_b import (
    dfb_laser_1d,
    dfb_laser_1d_results,
    quasi_bic_metasurface,
    quasi_bic_metasurface_results,
    slanted_grating_coupler,
    slanted_grating_coupler_results,
    soi_euler_bend,
    soi_euler_bend_results,
    soi_y_junction,
    soi_y_junction_results,
)
from .registry import ALLOWED_SIMULATION_EXTRAS, TemplateEntry

TEMPLATE_DOCS_MD_B: dict[str, str] = {
    "soi_euler_bend": (
        "### SOI 90-degree Euler waveguide bend: `soi_euler_bend`\n\n"
        "Tutorial: `tutorials/05_guided_waves/05-02_euler_bend` (Chapter 05).\n"
        "2D effective-index (EIM) silicon-on-insulator (SOI) 90-degree strip\n"
        "waveguide bend (`h_si = 210 nm`, `width = 400 nm`, `r_eff = 4.0 um`)\n"
        "with Kottke subpixel smoothing and a mirror-symmetric graded Cartesian\n"
        "mesh. Setting `p = 0.0` builds a constant-radius circular arc; `0 < p <= 1`\n"
        "builds a hybrid clothoid-circular-clothoid Euler bend (`p = 0.4108`\n"
        "matches Fujisawa et al., Opt. Express 2017, `A = 0.6 * r_eff`).\n"
        "Outputs `S11`, `S21`, `mean_transmission`, `bend_loss_db`,\n"
        "`circular_loss_ref_db`, `n_eff_slab`, `n_eff_channel`, and power\n"
        "balance `|S11|^2 + |S21|^2`."
    ),
    "soi_y_junction": (
        "### SOI 1x2 multimode Y-junction splitter: `soi_y_junction`\n\n"
        "Tutorial: `tutorials/05_guided_waves/05-01_y_junction` (Chapter 05).\n"
        "2D effective-index (EIM) SOI 1x2 optical power splitter (Zhang et al.,\n"
        "Opt. Express 2013) combining a 2.0 um 13-knot cubic-spline multimode\n"
        "taper, a 200 nm bifurcation tip gap, and two 2.0 um cosine S-bend\n"
        "output arms on a mirror-symmetric graded mesh. Outputs 3-port\n"
        "S-parameters (`S11`, `S21`, `S31`), `splitting_ratio` (0.5 by mirror\n"
        "symmetry), `max_symmetry_error`, `excess_loss_db`, `n_eff_slab`, and\n"
        "power balance `|S11|^2 + |S21|^2 + |S31|^2`."
    ),
    "quasi_bic_metasurface": (
        "### Symmetry-protected quasi-BIC metasurface: `quasi_bic_metasurface`\n\n"
        "Tutorial: `tutorials/06_periodic_structures/06-03_quasi_bic_metasurface` (Chapter 06).\n"
        "2D TE dimerized silicon bar-pair Floquet unit cell (`p = 680 nm`,\n"
        "`d = 255 nm`, `w0 = 170 nm`, `h = 190 nm`, `eps_r = 12.1104`) with\n"
        "bar-width asymmetry parameter `alpha = (w_1 - w_2) / w0` (Koshelev et\n"
        "al., Phys. Rev. Lett. 121, 193903, 2018). Extracts the FIT ring-down\n"
        "resonance frequency `resonance_f_hz`, radiative quality factor `Q` via\n"
        "`ResonanceMonitor.harminv`, C2 parity correlation `c2_parity_correlation`,\n"
        "and ring-down `spectrum`, alongside explicitly prefixed 1D RCWA Fano\n"
        "reference metrics and curves (`f0_rcwa_hz`, `Q_fano_rcwa`, `R_rcwa`, `T_rcwa`)."
    ),
    "slanted_grating_coupler": (
        "### Slanted/blazed surface-relief grating coupler: `slanted_grating_coupler`\n\n"
        "Tutorial: `tutorials/06_periodic_structures/06-05_slanted_grating_coupler` (Chapter 06).\n"
        "2D Floquet-Bloch unit cell of a slanted high-index TiO2 ridge grating\n"
        "(`period = 400 nm`, `height = 320 nm`, `slant_deg = 25 deg`, `fill_factor = 0.55`,\n"
        "`eps_ridge = 5.5225`) on an N-LAF2 glass waveguide substrate (`eps_substrate = 3.0276`)\n"
        "at `wavelength = 525 nm` with Kottke conformal subpixel smoothing\n"
        "(Wang & Ma 2023; Levola 2006). Outputs per-order diffraction efficiencies\n"
        "(`R_0`, `T_m1`, `T_0`, `T_p1`), blazing directionality `T_{-1} / T_{+1}`,\n"
        "grating-equation diffraction angles, and multi-order energy conservation."
    ),
    "dfb_laser_1d": (
        "### 1D distributed-feedback (DFB) laser resonator: `dfb_laser_1d`\n\n"
        "Tutorial: `tutorials/07_light_sources/07-07_dfb_laser` (Chapter 07).\n"
        "1D index-coupled DFB grating cavity (`lam0 = 1.50 um`, `n0 = 3.0`,\n"
        "`n_periods = 40`, `kappa_l = 2.0`, `phase_shift = pi / 2`, `cpp = 24`)\n"
        "with reflectionless index-matched facets and optional `SaturableGain`\n"
        "(Kogelnik & Shank 1972; Haus & Shank 1976). Extracts the lowest-threshold\n"
        "lasing mode (`lasing_mode_f_hz`, `lasing_mode_q`, `alpha_th_l`, `delta_th_l`),\n"
        "stopband edge frequencies (`stopband_low_f_hz`, `stopband_high_f_hz`,\n"
        "`stopband_delta_l`, `stopband_alpha_th_l`) via `harminv`, and cavity\n"
        "ring-down spectral density `spectrum`, validated against coupled-wave theory."
    ),
}

EXTRA_TEMPLATES: dict[str, TemplateEntry] = {
    "soi_euler_bend": TemplateEntry(
        name="soi_euler_bend",
        short_name="ebend",
        category="waveguide",
        builder=soi_euler_bend,
        analyzer=soi_euler_bend_results,
        run_kwargs={"energy_decay": 5e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "max_abs_s11",
            "min_abs_s21",
            "max_abs_s21",
            "mean_transmission",
            "bend_loss_db",
            "circular_loss_ref_db",
            "power_balance_min",
            "power_balance_max",
            "n_eff_slab",
            "n_eff_channel",
        ),
        curves=("S11", "S21", "transmission", "power_balance"),
        validated_in="docs/mcp.md#soi_euler_bend",
        docs_md=TEMPLATE_DOCS_MD_B["soi_euler_bend"],
        touchstone_1port=False,
    ),
    "soi_y_junction": TemplateEntry(
        name="soi_y_junction",
        short_name="yjunc",
        category="waveguide",
        builder=soi_y_junction,
        analyzer=soi_y_junction_results,
        run_kwargs={"energy_decay": 2e-3, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "max_abs_s11",
            "min_abs_s21",
            "max_abs_s21",
            "min_abs_s31",
            "max_abs_s31",
            "mean_t21",
            "mean_t31",
            "splitting_ratio",
            "max_symmetry_error",
            "excess_loss_db",
            "power_balance_min",
            "power_balance_max",
            "n_eff_slab",
        ),
        curves=("S11", "S21", "S31", "transmission", "power_balance"),
        validated_in="docs/mcp.md#soi_y_junction",
        docs_md=TEMPLATE_DOCS_MD_B["soi_y_junction"],
        touchstone_1port=False,
    ),
    "quasi_bic_metasurface": TemplateEntry(
        name="quasi_bic_metasurface",
        short_name="qbic",
        category="periodic",
        builder=quasi_bic_metasurface,
        analyzer=quasi_bic_metasurface_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "resonance_f_hz",
            "resonance_wavelength_nm",
            "Q",
            "q_alpha2",
            "decay_rate_s_inv",
            "c2_parity_correlation",
            "f0_rcwa_hz",
            "wavelength_rcwa_nm",
            "Q_fano_rcwa",
            "q_fano_rcwa",
            "min_R_rcwa",
            "max_R_rcwa",
            "min_T_rcwa",
            "max_T_rcwa",
        ),
        curves=("spectrum", "R_rcwa", "T_rcwa"),
        validated_in="docs/mcp.md#quasi_bic_metasurface",
        docs_md=TEMPLATE_DOCS_MD_B["quasi_bic_metasurface"],
        touchstone_1port=False,
        fixed_steps=True,
        spectra_curves=(("spectrum", "|E(f)|"),),
        spectra_ylabel="Normalized |E(f)| [-]",
    ),
    "slanted_grating_coupler": TemplateEntry(
        name="slanted_grating_coupler",
        short_name="sgrat",
        category="periodic",
        builder=slanted_grating_coupler,
        analyzer=slanted_grating_coupler_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "R_0",
            "T_m2",
            "T_m1",
            "T_0",
            "T_p1",
            "T_p2",
            "directionality_m1_over_p1",
            "R_total",
            "T_total",
            "energy_total",
            "min_R",
            "max_R",
            "min_T",
            "max_T",
            "power_balance_min",
            "power_balance_max",
            "bragg_slant_angle_deg",
            "theta_tran_m1_deg",
            "theta_tran_0_deg",
            "theta_tran_p1_deg",
        ),
        curves=("R", "T", "R_plus_T", "T_m1", "T_0", "T_p1", "R_0"),
        validated_in="docs/mcp.md#slanted_grating_coupler",
        docs_md=TEMPLATE_DOCS_MD_B["slanted_grating_coupler"],
        touchstone_1port=False,
        fixed_steps=True,
    ),
    "dfb_laser_1d": TemplateEntry(
        name="dfb_laser_1d",
        short_name="dfb1d",
        category="laser",
        builder=dfb_laser_1d,
        analyzer=dfb_laser_1d_results,
        run_kwargs={"energy_decay": 1e-4, "reference": False},
        allowed_extra=ALLOWED_SIMULATION_EXTRAS,
        results=(
            "lasing_mode_f_hz",
            "lasing_mode_q",
            "alpha_th_l",
            "delta_th_l",
            "stopband_low_f_hz",
            "stopband_high_f_hz",
            "stopband_width_hz",
            "stopband_delta_l",
            "stopband_alpha_th_l",
            "cwt_alpha_th_l",
            "cwt_delta_th_l",
            "cwt_stopband_low_f_hz",
            "cwt_stopband_high_f_hz",
            "cwt_stopband_delta_l",
        ),
        curves=("spectrum",),
        validated_in="docs/mcp.md#dfb_laser_1d",
        docs_md=TEMPLATE_DOCS_MD_B["dfb_laser_1d"],
        touchstone_1port=False,
        fixed_steps=True,
        spectra_curves=(("spectrum", "|E(f)|^2"),),
        spectra_ylabel="Normalized spectral density [-]",
    ),
}
