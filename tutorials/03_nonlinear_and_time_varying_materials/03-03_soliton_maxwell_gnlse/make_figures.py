# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# SPDX-License-Identifier: Apache-2.0         #
# ########################################### #

"""Generate publication figures, setup tables, and derived metrics for Tutorial 3.3.

Compares 3D Finite Integration Technique (FIT) Maxwell simulations in a periodic
co-moving domain against the Generalized Nonlinear Schroedinger Equation (GNLSE)
for Raman soliton self-frequency shift (SSFS), higher-order soliton compression
and fission, and diamond-waveguide dispersion after Melchert et al. (2023).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter
from scipy import constants as const
from scipy.fft import rfft, rfftfreq
from scipy.optimize import brentq

from wakis import figstyle

TUT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = TUT_DIR / "data"
DEFAULT_OUT_DIR = TUT_DIR / "figures"

BATCH_FAST_FILES = {
    "15": "batch/nlg15bx_summary.json",
    "30": "batch/nlg30abx_summary.json",
    "60": "batch/nlfast60_summary.json",
}
BATCH_OLD_30_FILE = "batch/nlv2c30_summary.json"


def _load_json(path: Path) -> dict[str, Any]:
    """Load and parse a JSON file from disk.

    Parameters
    ----------
    path : Path
        Path to the JSON file.

    Returns
    -------
    dict
        Parsed JSON dictionary.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def _eq_max_abs_diff(rec: dict[str, Any], base: dict[str, Any], key: str) -> tuple[float, float]:
    """Return ``max|rec[key] - base[key]|`` and ``max|base[key]|`` for an equivalence run [V/m].

    Reads the field arrays of the full ``perf/eq_*.json`` when present and otherwise the
    ``<key>_max_abs_diff_vs_base_v_m`` / ``<key>_max_abs_v_m`` scalars of the committed slim files
    (``tutorial_data.slim_perf`` computes them from the full arrays).

    Parameters
    ----------
    rec, base : dict
        Loaded equivalence-run JSON and its base run (same ``Nz``).
    key : str
        ``"probe"`` or ``"final_ex"``.

    Returns
    -------
    tuple of float
        Maximum absolute difference and maximum absolute base value [V/m].
    """
    if key in rec and key in base:
        arr = np.asarray(rec[key], dtype=float)
        ref = np.asarray(base[key], dtype=float)
        return float(np.max(np.abs(arr - ref))), float(np.max(np.abs(ref)))
    return float(rec[f"{key}_max_abs_diff_vs_base_v_m"]), float(base[f"{key}_max_abs_v_m"])


def _link_study_data(data_dir: Path) -> None:
    """Copy the study files listed in ``data_dir/links.json`` into ``data_dir`` (see ``tutorial_data.py``)."""
    spec = importlib.util.spec_from_file_location("tutorial_data", TUT_DIR / "tutorial_data.py")
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.link_study_data(data_dir)


def _first_case(summary: dict[str, Any]) -> dict[str, Any]:
    """Extract the primary case entry from a batch summary dictionary.

    Parameters
    ----------
    summary : dict
        Loaded batch summary JSON structure containing ``cases``.

    Returns
    -------
    dict
        First case dictionary under ``summary['cases']``.
    """
    case_id = next(iter(summary["cases"]))
    return summary["cases"][case_id]


def _ssfs_scale_through_origin(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the least-squares scale factor ``s = sum(x * y) / sum(x * x)``.

    Parameters
    ----------
    x : ndarray
        Reference baseline-subtracted shift trace [THz].
    y : ndarray
        Target baseline-subtracted shift trace [THz].

    Returns
    -------
    float
        Dimensionless least-squares scale factor ``s`` [-].
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    return float(np.sum(x_arr * y_arr) / np.sum(x_arr * x_arr))


def _ssfs_rate_thz_per_mm(z_m: np.ndarray, df_thz: np.ndarray) -> float:
    """Compute the least-squares SSFS red-shift rate ``-d(df)/dz`` through the origin.

    Parameters
    ----------
    z_m : ndarray
        Propagation distances [m].
    df_thz : ndarray
        Baseline-subtracted spectral centroid shift [THz] (negative for red-shift).

    Returns
    -------
    float
        SSFS red-shift rate [THz/mm].
    """
    z_mm = np.asarray(z_m, dtype=float) * 1e3
    shift_mag = -np.asarray(df_thz, dtype=float)
    return float(np.sum(z_mm * shift_mag) / np.sum(z_mm * z_mm))


def _lorentz_dispersion(
    freq_hz: np.ndarray,
    eps_inf: float,
    delta_eps: float,
    f_p_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate analytic single-pole lossless Lorentz dispersion quantities.

    Computes ``eps(w) = eps_inf + delta_eps * w_p^2 / (w_p^2 - w^2)``, phase
    index ``n(w) = sqrt(eps(w))``, group index ``n_g(w) = c * d(beta)/dw``, and
    group-velocity dispersion ``beta_2(w) = d^2(beta)/dw^2`` in closed form.

    Parameters
    ----------
    freq_hz : ndarray
        Optical frequency array [Hz].
    eps_inf : float
        High-frequency background relative permittivity [-].
    delta_eps : float
        Lorentz oscillator strength [-].
    f_p_hz : float
        Lorentz pole resonance frequency [Hz].

    Returns
    -------
    eps : ndarray
        Relative permittivity ``eps(w)`` [-].
    n : ndarray
        Phase refractive index ``n(w)`` [-] (NaN inside stop band ``eps <= 0``).
    n_g : ndarray
        Group refractive index ``n_g(w)`` [-] (NaN inside stop band).
    beta2_s2_m : ndarray
        Group-velocity dispersion ``beta_2(w)`` [s^2/m] (NaN inside stop band).
    """
    w = 2.0 * np.pi * np.asarray(freq_hz, dtype=float)
    w_p = 2.0 * np.pi * float(f_p_hz)
    denom = w_p**2 - w**2
    eps = float(eps_inf) + float(delta_eps) * (w_p**2) / denom
    de_dw = 2.0 * float(delta_eps) * (w_p**2) * w / (denom**2)
    d2e_dw2 = 2.0 * float(delta_eps) * (w_p**2) * (w_p**2 + 3.0 * w**2) / (denom**3)

    n = np.full_like(eps, np.nan, dtype=float)
    n_g = np.full_like(eps, np.nan, dtype=float)
    beta2 = np.full_like(eps, np.nan, dtype=float)

    valid = eps > 0.0
    n_v = np.sqrt(eps[valid])
    dn_dw = de_dw[valid] / (2.0 * n_v)
    d2n_dw2 = (d2e_dw2[valid] - 2.0 * dn_dw**2) / (2.0 * n_v)

    n[valid] = n_v
    n_g[valid] = n_v + w[valid] * dn_dw
    beta2[valid] = (2.0 * dn_dw + w[valid] * d2n_dw2) / const.c
    return eps, n, n_g, beta2


def make_00a_setup_geometry(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 00a: periodic box geometry for the diamond production run.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "00a_setup_geometry.png"
    meta_rel = "diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json"
    host_rel = "diamond/host_melchert_fig1_discrete_dz25nm.json"
    meta_path = data_dir / meta_rel
    host_path = data_dir / host_rel
    for pth in (meta_path, host_path):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    meta = _load_json(meta_path)
    host = _load_json(host_path)
    g = meta["grid"]
    lch = meta["launch"]
    nl = meta["nonlinear"]
    pump = host["pump"]

    nz = int(float(g["Nz"]))
    dz_m = float(g["dz_m"])
    dz_nm = dz_m * 1e9
    l_m = float(g["L_m"])
    l_um = l_m * 1e6
    vg_m_s = float(g["vg_m_s"])
    box_mult = float(g["box_t0_multiple"])
    dx_t_um = float(g["dx_transverse_m"]) * 1e6

    t0_s = float(lch["t0_s"])
    t0_fs = t0_s * 1e15
    omega_0 = float(lch["omega_0_rad_s"])
    k_probe = int(float(nl["k_probe_index"]))

    n0 = float(pump["discrete"]["n0"])
    lam0_nm = float(pump["wavelength_nm"])
    k0_rad_m = n0 * omega_0 / const.c
    k0_um = k0_rad_m * 1e-6

    z_c_um = (nz // 2) * dz_m * 1e6
    z_probe_um = k_probe * dz_m * 1e6
    vg_t0_um = vg_m_s * t0_s * 1e6
    vg_um_per_ps = vg_m_s * 1e-6
    t_box_ps = (l_m / vg_m_s) * 1e12

    derived["setup_diamond_geometry"] = {
        "sources": [meta_rel, host_rel],
        "L_um": l_um,
        "z_c_um": z_c_um,
        "z_probe_um": z_probe_um,
        "vg_um_per_ps": vg_um_per_ps,
        "vg_t0_um": vg_t0_um,
        "box_t0_multiple": box_mult,
        "comoving_window_ps": t_box_ps,
        "dx_transverse_um": dx_t_um,
    }

    z_um = np.linspace(0.0, l_um, nz)
    env = 1.0 / np.cosh((z_um - z_c_um) / vg_t0_um)

    fig, ax = figstyle.new_figure(width_in=11.0, height_in=3.8)

    box_patch = Rectangle(
        (0.0, -1.05),
        l_um,
        2.10,
        facecolor="#f1f5f9",
        edgecolor="none",
        zorder=0,
    )
    ax.add_patch(box_patch)

    for z_edge in (0.0, l_um):
        ax.axvline(
            z_edge,
            color=figstyle.OKABE_ITO[1],
            linestyle="--",
            linewidth=1.8,
            zorder=3,
        )

    ax.plot(
        z_um,
        env,
        color=figstyle.INK,
        linewidth=2.0,
        linestyle="-",
        marker="none",
        label=r"Launch sech envelope $\pm\mathrm{sech}((z - z_c) / (v_g t_0))$",
        zorder=4,
    )
    ax.plot(
        z_um,
        -env,
        color=figstyle.INK,
        linewidth=2.0,
        linestyle="-",
        marker="none",
        zorder=4,
    )
    ax.axvline(
        z_c_um,
        color=figstyle.OKABE_ITO[0],
        linestyle=":",
        linewidth=1.5,
        label=rf"Launch centre $z_c = z[N_z // 2] = {z_c_um:.1f}$ µm",
        zorder=4,
    )
    ax.axvline(
        z_probe_um,
        color=figstyle.OKABE_ITO[2],
        linestyle="-.",
        linewidth=1.8,
        label=rf"Probe $z[k_{{\mathrm{{probe}}}}] = z[N_z // 3] = {z_probe_um:.1f}$ µm",
        zorder=5,
    )
    ax.plot(
        [z_probe_um],
        [1.0],
        linestyle="none",
        marker="v",
        markersize=7.0,
        color=figstyle.OKABE_ITO[2],
        zorder=6,
    )

    # Periodic boundary arrows
    ax.annotate(
        "",
        xy=(16.0, 0.82),
        xytext=(1.0, 0.82),
        arrowprops={"arrowstyle": "->", "color": figstyle.OKABE_ITO[1], "lw": 1.6},
    )
    ax.annotate(
        "",
        xy=(l_um - 1.0, 0.82),
        xytext=(l_um - 16.0, 0.82),
        arrowprops={"arrowstyle": "->", "color": figstyle.OKABE_ITO[1], "lw": 1.6},
    )
    ax.text(
        4.0,
        0.93,
        "periodic BC",
        fontsize=9.2,
        fontweight="bold",
        color=figstyle.OKABE_ITO[1],
    )

    # Group velocity arrow
    ax.annotate(
        "",
        xy=(z_c_um + 28.0, 0.72),
        xytext=(z_c_um + 4.0, 0.72),
        arrowprops={"arrowstyle": "->", "color": figstyle.OKABE_ITO[0], "lw": 2.0},
    )
    ax.text(
        z_c_um + 4.0,
        0.84,
        rf"$v_g = {vg_um_per_ps:.1f}$ µm/ps",
        fontsize=9.0,
        color=figstyle.OKABE_ITO[0],
        fontweight="bold",
    )

    # Text box with diamond host summary
    info_text = (
        f"diamond effective host, $\\lambda_0 = {lam0_nm:.0f}$ nm, $t_0 = {t0_fs:.0f}$ fs,\n"
        f"$N_z = {nz}$, $\\Delta z = {dz_nm:.1f}$ nm, box $= {box_mult:.0f}\\,t_0$,\n"
        "probe distance $(p + 5/6)\\,L$"
    )
    ax.text(
        0.02,
        0.22,
        info_text,
        transform=ax.transAxes,
        fontsize=8.6,
        va="bottom",
        ha="left",
        color=figstyle.INK,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": figstyle.PAPER,
            "edgecolor": "#cbd5e1",
            "alpha": 0.94,
        },
        zorder=6,
    )

    # Dimension arrow for periodic box L
    ax.annotate(
        "",
        xy=(l_um, -1.22),
        xytext=(0.0, -1.22),
        arrowprops={"arrowstyle": "<->", "color": figstyle.INK, "lw": 1.3},
    )
    ax.text(
        0.5 * l_um,
        -1.34,
        rf"$L = {box_mult:.0f}\,v_g t_0 = {l_um:.3f}$ µm ($v_g t_0 = {vg_t0_um:.2f}$ µm)",
        fontsize=9.3,
        ha="center",
        va="top",
        color=figstyle.INK,
    )

    # Inset zooming +-3 v_g t0 around z_c showing the real optical carrier
    ax_ins = ax.inset_axes([0.66, 0.44, 0.31, 0.44])
    ax_ins._is_inset = True
    dz_zoom_um = np.linspace(-3.0 * vg_t0_um, 3.0 * vg_t0_um, 1200)
    env_zoom = 1.0 / np.cosh(dz_zoom_um / vg_t0_um)
    carrier_zoom = env_zoom * np.cos(k0_um * dz_zoom_um)
    ax_ins.plot(
        dz_zoom_um,
        carrier_zoom,
        color=figstyle.OKABE_ITO[0],
        linewidth=0.85,
        marker="none",
    )
    ax_ins.plot(
        dz_zoom_um,
        env_zoom,
        color=figstyle.INK,
        linestyle="--",
        linewidth=1.2,
        marker="none",
    )
    ax_ins.plot(
        dz_zoom_um,
        -env_zoom,
        color=figstyle.INK,
        linestyle="--",
        linewidth=1.2,
        marker="none",
    )
    ax_ins.set_xlim(-3.0 * vg_t0_um, 3.0 * vg_t0_um)
    ax_ins.set_ylim(-1.15, 1.15)
    ax_ins.set_title(r"Carrier zoom $\pm 3\,v_g t_0$ around $z_c$", fontsize=8.4)
    ax_ins.set_xlabel(r"$z - z_c$ [µm]", fontsize=8.2)
    ax_ins.set_ylabel(r"$E_x / E_0$", fontsize=8.2)
    ax_ins.tick_params(labelsize=7.8)

    secax = ax.secondary_xaxis(
        "top",
        functions=(lambda z: z / vg_um_per_ps, lambda t: t * vg_um_per_ps),
    )
    secax._is_inset = True
    secax.set_xlabel(r"Comoving time $t = z / v_g$ [ps]")

    ax.set_xlim(-8.0, l_um + 8.0)
    ax.set_ylim(-1.76, 1.25)
    ax.set_xlabel(r"Longitudinal coordinate $z$ [µm]")
    ax.set_ylabel(r"Normalized field $E_x / E_0$ [-]")

    figstyle.place_legend_below(ax, ncol=3, y_offset=-0.22)
    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_00b_setup_mesh_and_excitation(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 00b: Yee staggering, diamond launch field, and spectrum.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "00b_setup_mesh_and_excitation.png"
    meta_rel = "diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json"
    host_rel = "diamond/host_melchert_fig1_discrete_dz25nm.json"
    meta_path = data_dir / meta_rel
    host_path = data_dir / host_rel
    for pth in (meta_path, host_path):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    meta = _load_json(meta_path)
    host = _load_json(host_path)
    g = meta["grid"]
    lch = meta["launch"]
    pump = host["pump"]
    zdw = host["zdw"]
    div = host["divergence"]

    nz = int(float(g["Nz"]))
    dz_m = float(g["dz_m"])
    dz_nm = dz_m * 1e9
    vg_m_s = float(g["vg_m_s"])

    e0_gv_m = float(lch["E0_V_per_m"]) * 1e-9
    t0_s = float(lch["t0_s"])
    omega_0 = float(lch["omega_0_rad_s"])

    n0 = float(pump["discrete"]["n0"])
    lam0_nm = float(pump["wavelength_nm"])
    zdw_lower_nm = float(zdw["fit_lower_nm"])
    band_short_nm = float(div["shortest_5pct_nm"])
    band_long_nm = float(div["longest_5pct_nm"])

    lam_med_nm = lam0_nm / n0
    cpw = lam_med_nm / dz_nm
    k0_rad_m = n0 * omega_0 / const.c
    z_c_m = (nz // 2) * dz_m
    vg_t0_m = vg_m_s * t0_s

    n_cells_wave = round(cpw)
    z_e_nm = np.arange(n_cells_wave + 1, dtype=float) * dz_nm
    z_h_nm = (np.arange(n_cells_wave, dtype=float) + 0.5) * dz_nm

    fig, axes = figstyle.new_figure(
        width_in=10.2,
        height_in=8.6,
        nrows=3,
        ncols=1,
        gridspec_kw={"hspace": 0.58},
    )
    ax_a, ax_b, ax_c = axes

    # Panel (a): 1D Yee staggering over one medium wavelength lambda_0 / n_0
    for z_cell in z_e_nm:
        ax_a.axvline(z_cell, color="#cbd5e1", linewidth=0.6, zorder=1)
    y_e = np.cos(k0_rad_m * (z_e_nm * 1e-9))
    y_h = np.cos(k0_rad_m * (z_h_nm * 1e-9))
    ax_a.plot(
        z_e_nm,
        y_e,
        linestyle="none",
        marker="o",
        markersize=4.5,
        color=figstyle.OKABE_ITO[0],
        label=r"$E_x$ at integer nodes $z_k = k\Delta z$",
        zorder=3,
    )
    ax_a.plot(
        z_h_nm,
        y_h,
        linestyle="none",
        marker="s",
        markersize=4.0,
        color=figstyle.OKABE_ITO[1],
        label=r"$H_y$ at half nodes $z_{k+1/2} = (k+\frac{1}{2})\Delta z$",
        zorder=3,
    )
    ax_a.axhline(0.0, color="#94a3b8", linewidth=0.7, zorder=1)
    ax_a.text(
        0.02,
        0.06,
        rf"$\Delta z = {dz_nm:.1f}$ nm, $(\lambda_0 / n_0)/\Delta z = {cpw:.2f}$ ({n_cells_wave} cells over $\lambda_0/n_0 = {lam_med_nm:.1f}$ nm)",
        transform=ax_a.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.0,
        color=figstyle.INK,
    )
    ax_a.set_xlim(-0.5 * dz_nm, lam_med_nm + 0.5 * dz_nm)
    ax_a.set_ylim(-1.55, 1.30)
    ax_a.set_xlabel(r"Position within one medium wavelength $z$ [nm]")
    ax_a.set_ylabel(r"Carrier phase [-]")
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.28, fontsize=8.8)
    figstyle.panel_label(ax_a, "(a)", x=-0.08, y=1.08)

    # Panel (b): Launched field E_x(z, 0) in GV/m over +-8 v_g t0 around z_c
    z_box_m = np.arange(nz, dtype=float) * dz_m
    env_gv = e0_gv_m / np.cosh((z_box_m - z_c_m) / vg_t0_m)
    ex_gv = env_gv * np.cos(k0_rad_m * (z_box_m - z_c_m))

    z_box_um = z_box_m * 1e6
    z_c_um = z_c_m * 1e6
    half_span_um = 8.0 * vg_t0_m * 1e6
    mask_b = np.abs(z_box_um - z_c_um) <= half_span_um

    ax_b.plot(
        z_box_um[mask_b],
        ex_gv[mask_b],
        color=figstyle.OKABE_ITO[0],
        linewidth=0.9,
        marker="none",
        label=r"Carrier $E_x(z, 0) = E_0\,\mathrm{sech}((z - z_c)/(v_g t_0))\cos(k_0(z - z_c))$",
    )
    ax_b.plot(
        z_box_um[mask_b],
        env_gv[mask_b],
        color=figstyle.INK,
        linestyle="--",
        linewidth=1.6,
        marker="none",
        label=rf"Envelope $\pm E_0$, $E_0 = {e0_gv_m:.2f}$ GV/m",
    )
    ax_b.plot(
        z_box_um[mask_b],
        -env_gv[mask_b],
        color=figstyle.INK,
        linestyle="--",
        linewidth=1.6,
        marker="none",
    )
    ax_b.set_xlim(z_c_um - half_span_um, z_c_um + half_span_um)
    ax_b.set_ylim(-1.22 * e0_gv_m, 1.22 * e0_gv_m)
    ax_b.set_xlabel(r"Longitudinal coordinate $z$ [µm] ($\pm 8\,v_g t_0$ around $z_c$)")
    ax_b.set_ylabel(r"$E_x(z, 0)$ [GV/m]")
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.28, fontsize=8.8)
    figstyle.panel_label(ax_b, "(b)", x=-0.08, y=1.08)

    # Panel (c): Normalised launch spectrum |S(lambda)| vs wavelength [nm] from grid FFT
    spec_mag = np.abs(rfft(ex_gv))
    spec_norm = spec_mag / np.max(spec_mag)
    k_grid = 2.0 * np.pi * rfftfreq(nz, d=dz_m)
    omega_grid = omega_0 + vg_m_s * (k_grid - k0_rad_m)
    valid_w = omega_grid > 0.0
    lam_grid_nm = (2.0 * np.pi * const.c / omega_grid[valid_w]) * 1e9
    spec_valid = spec_norm[valid_w]
    order_lam = np.argsort(lam_grid_nm)
    lam_sorted_nm = lam_grid_nm[order_lam]
    spec_sorted = spec_valid[order_lam]

    ax_c.axvspan(
        band_short_nm,
        band_long_nm,
        color=figstyle.OKABE_ITO[5],
        alpha=0.20,
        label=rf"5 % $\beta_2$-validity band $[{band_short_nm:.0f}, {band_long_nm:.0f}]$ nm",
    )
    ax_c.plot(
        lam_sorted_nm,
        spec_sorted,
        color=figstyle.OKABE_ITO[0],
        linewidth=2.0,
        marker="none",
        label=r"Normalized launch spectrum $|S(\lambda)| / \max|S|$",
    )
    ax_c.axvline(
        lam0_nm,
        color=figstyle.OKABE_ITO[1],
        linestyle="--",
        linewidth=1.6,
        label=rf"Pump $\lambda_0 = {lam0_nm:.0f}$ nm",
    )
    ax_c.axvline(
        zdw_lower_nm,
        color=figstyle.OKABE_ITO[2],
        linestyle="-.",
        linewidth=1.6,
        label=rf"Fitted lower ZDW $= {zdw_lower_nm:.1f}$ nm",
    )
    ax_c.set_xlim(780.0, 1280.0)
    ax_c.set_ylim(0.0, 1.15)
    ax_c.set_xlabel(r"Wavelength $\lambda$ [nm]")
    ax_c.set_ylabel(r"Normalized $|S(\lambda)|$ [-]")
    figstyle.spectrum_grid(ax_c)
    figstyle.place_legend_below(ax_c, ncol=2, y_offset=-0.28, fontsize=8.8)
    figstyle.panel_label(ax_c, "(c)", x=-0.08, y=1.08)

    derived["setup_diamond_mesh_excitation"] = {
        "sources": [meta_rel, host_rel],
        "dz_nm": dz_nm,
        "cells_per_wavelength_in_medium": cpw,
        "wavelength_medium_nm": lam_med_nm,
        "E0_GV_per_m": e0_gv_m,
        "lambda0_nm": lam0_nm,
        "fit_lower_zdw_nm": zdw_lower_nm,
        "beta2_5pct_band_nm": [band_short_nm, band_long_nm],
    }

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_00_setup_table(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Write ``00_setup_table.md`` with diamond production and controlled-host tables.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written Markdown table path, or None if required files are missing.
    """
    md_name = "00_setup_table.md"
    d_meta_rel = "diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json"
    d_host_rel = "diamond/host_melchert_fig1_discrete_dz25nm.json"
    d_ram_rel = "diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json"
    d_cmp_rel = "diamond/prod_comparison_metrics.json"
    for rel_p in (d_meta_rel, d_host_rel, d_ram_rel, d_cmp_rel):
        pth = data_dir / rel_p
        if not pth.exists():
            print(f"SKIP {md_name}: missing {pth}")
            return None

    cases_data: dict[str, dict[str, Any]] = {}
    for t0_key, rel_file in BATCH_FAST_FILES.items():
        fpath = data_dir / rel_file
        if not fpath.exists():
            print(f"SKIP {md_name}: missing {fpath}")
            return None
        cases_data[t0_key] = _load_json(fpath)

    map_path = data_dir / "study/mapping_check.json"
    if not map_path.exists():
        print(f"SKIP {md_name}: missing {map_path}")
        return None
    mapping = _load_json(map_path)

    d_meta = _load_json(data_dir / d_meta_rel)
    d_host = _load_json(data_dir / d_host_rel)
    d_ram = _load_json(data_dir / d_ram_rel)
    d_cmp = _load_json(data_dir / d_cmp_rel)

    dg = d_meta["grid"]
    dlch = d_meta["launch"]
    dnl = d_meta["nonlinear"]
    dpump = d_host["pump"]
    probe_list_mm = [
        float(x) for x in d_cmp["runs"]["prod_dz25_melchert_z3"]["probe_z_mm"]
    ]
    probe_str = ", ".join(f"{z:.3f}" for z in probe_list_mm)

    p15 = _first_case(cases_data["15"])["parameters"]
    p30 = _first_case(cases_data["30"])["parameters"]
    p60 = _first_case(cases_data["60"])["parameters"]
    w15 = cases_data["15"]["sweep_table"][0]["wall_time_breakdown_s"]
    w30 = cases_data["30"]["sweep_table"][0]["wall_time_breakdown_s"]
    w60 = cases_data["60"]["sweep_table"][0]["wall_time_breakdown_s"]

    params_by_t0 = {"15": p15, "30": p30, "60": p60}
    walls_by_t0 = {"15": w15, "30": w30, "60": w60}

    src_meta = f"`data/{d_meta_rel}`"
    src_host = f"`data/{d_host_rel}`"
    src_ram = f"`data/{d_ram_rel}`"
    src_cmp = f"`data/{d_cmp_rel}`"

    lines = [
        "### Diamond production run (25 nm host, Melchert Raman)",
        "",
        "| Quantity | Value | Source file |",
        "| :--- | :--- | :--- |",
        f"| Pump wavelength $\\lambda_0$ | {float(dpump['wavelength_nm']):.1f} nm | {src_host} |",
        f"| Pulse duration $t_0$ | {float(dlch['t0_s']) * 1e15:.1f} fs | {src_meta} |",
        f"| Soliton order $N$ | {float(d_ram['kerr']['N_fit']):.4f} | {src_ram} |",
        f"| Dispersion length $L_D$ | {float(d_ram['kerr']['L_D_mm']):.4f} mm | {src_ram} |",
        f"| Phase index $n_0$ | {float(dpump['discrete']['n0']):.6f} | {src_host} |",
        f"| Group index $n_g$ | {float(dpump['discrete']['ng']):.6f} | {src_host} |",
        f"| GVD $\\beta_2$ | {float(dpump['discrete']['beta2']) * 1e27:.2f} $\\mathrm{{fs^2/mm}}$ | {src_host} |",
        f"| Lower ZDW | {float(d_host['zdw']['fit_lower_nm']):.2f} nm | {src_host} |",
        f"| Longitudinal cell size $\\Delta z$ | {float(dg['dz_m']) * 1e9:.1f} nm | {src_meta} |",
        f"| Time step $\\Delta t$ | {float(dg['dt_s']) * 1e15:.5f} fs | {src_meta} |",
        f"| Courant number | {float(dg['courant']):.2f} | {src_meta} |",
        f"| Grid cells $N_z$ | {int(float(dg['Nz']))} | {src_meta} |",
        f"| Periodic box length $L$ | {float(dg['L_m']) * 1e6:.3f} µm ({float(dg['L_m']) * 1e3:.6f} mm) | {src_meta} |",
        f"| Box multiple $L / (v_g t_0)$ | {float(dg['box_t0_multiple']):.0f} | {src_meta} |",
        f"| Number of passes | {int(float(dg['n_passes']))} | {src_meta} |",
        f"| Steps per pass | {int(float(dg['steps_per_pass']))} | {src_meta} |",
        f"| Total steps | {int(float(dg['total_steps']))} | {src_meta} |",
        f"| Envelope Raman fraction $f_R$ | {float(d_ram['melchert']['f_R_target']):.2f} | {src_ram} |",
        f"| Maxwell Raman fraction $f_{{\\mathrm{{Maxwell}}}}$ | {float(dnl['f_Maxwell']):.6f} | {src_meta} |",
        f"| Raman time constant $\\tau_1$ | {float(dnl['tau_1_s']) * 1e15:.2f} fs | {src_meta} |",
        f"| Raman damping time $\\tau_2$ | {float(dnl['tau_2_s']) * 1e15:.2f} fs | {src_meta} |",
        f"| Kerr susceptibility $\\chi^{{(3)}}$ | {float(dnl['chi3_m2_per_V2']):.4e} $\\mathrm{{m^2/V^2}}$ | {src_meta} |",
        f"| Launch peak electric field $E_0$ | {float(dlch['E0_V_per_m']) * 1e-9:.4f} GV/m ({float(dlch['E0_V_per_m']):.4e} V/m) | {src_meta} |",
        f"| Probe distances | [{probe_str}] mm | {src_cmp} |",
        f"| Total wall time | {float(d_meta['timing']['total_wall_seconds']):.2f} s | {src_meta} |",
        "",
        "### Table 1: Controlled-Host Periodic-Box Maxwell and GNLSE Discretization Parameters by Pulse Duration $T_0$",
        "",
        "| Parameter | Symbol [Unit] | $T_0 = 15\\;\\mathrm{fs}$ | $T_0 = 30\\;\\mathrm{fs}$ | $T_0 = 60\\;\\mathrm{fs}$ |",
        "| :--- | :--- | :---: | :---: | :---: |",
        (
            f"| Longitudinal cell size | $\\Delta z$ [nm] | "
            f"{p15['dx_m'] * 1e9:.1f} | {p30['dx_m'] * 1e9:.1f} | {p60['dx_m'] * 1e9:.1f} |"
        ),
        (
            f"| Time step (1D Courant $S_{{1\\mathrm{{D}}}} = {p30['courant_1d']:.4f}$) | $\\Delta t$ [fs] | "
            f"{p15['dt_s'] * 1e15:.5f} | {p30['dt_s'] * 1e15:.5f} | {p60['dt_s'] * 1e15:.5f} |"
        ),
        (
            f"| Cells per medium wavelength | $\\lambda_{{\\mathrm{{med}}}}/\\Delta z$ [-] | "
            f"{p15['cells_per_wavelength_in_medium']:.2f} | "
            f"{p30['cells_per_wavelength_in_medium']:.2f} | "
            f"{p60['cells_per_wavelength_in_medium']:.2f} |"
        ),
        (
            f"| Longitudinal grid cells | $N_z$ [-] | "
            f"{p15['Nz']} | {p30['Nz']} | {p60['Nz']} |"
        ),
        (
            f"| Transverse grid cells and pitch | $N_x \\times N_y$, $\\Delta x_\\perp$ [µm] | "
            f"{p15['Nx']}$\\times${p15['Ny']} ({p15['dx_transverse_m'] * 1e6:.1f}) | "
            f"{p30['Nx']}$\\times${p30['Ny']} ({p30['dx_transverse_m'] * 1e6:.1f}) | "
            f"{p60['Nx']}$\\times${p60['Ny']} ({p60['dx_transverse_m'] * 1e6:.1f}) |"
        ),
        (
            f"| Periodic box length | $L_{{\\mathrm{{dom}}}}$ [µm] | "
            f"{p15['L_dom_m'] * 1e6:.3f} | {p30['L_dom_m'] * 1e6:.3f} | {p60['L_dom_m'] * 1e6:.3f} |"
        ),
        (
            f"| Effective box width in pulse durations | $L_{{\\mathrm{{dom}}}}/(v_g T_0)$ [-] | "
            f"{p15['box_t0_effective']:.2f} | {p30['box_t0_effective']:.2f} | {p60['box_t0_effective']:.2f} |"
        ),
        (
            f"| Dispersion length | $L_D = T_0^2/|\\beta_2|$ [µm] | "
            f"{p15['L_D_m'] * 1e6:.3f} | {p30['L_D_m'] * 1e6:.3f} | {p60['L_D_m'] * 1e6:.3f} |"
        ),
        (
            f"| Box length in dispersion lengths | $L_{{\\mathrm{{dom}}}}/L_D$ [-] | "
            f"{p15['L_dom_m'] / p15['L_D_m']:.3f} | "
            f"{p30['L_dom_m'] / p30['L_D_m']:.3f} | "
            f"{p60['L_dom_m'] / p60['L_D_m']:.3f} |"
        ),
        (
            f"| Number of periodic box transits | $N_{{\\mathrm{{passes}}}}$ [-] | "
            f"{p15['n_passes']} | {p30['n_passes']} | {p60['n_passes']} |"
        ),
        (
            f"| Total propagation distance | $Z_{{\\mathrm{{tot}}}}/L_D$ ($Z_{{\\mathrm{{tot}}}}$ [µm]) | "
            f"{p15['n_passes'] * p15['L_dom_m'] / p15['L_D_m']:.2f} ({p15['n_passes'] * p15['L_dom_m'] * 1e6:.1f}) | "
            f"{p30['n_passes'] * p30['L_dom_m'] / p30['L_D_m']:.2f} ({p30['n_passes'] * p30['L_dom_m'] * 1e6:.1f}) | "
            f"{p60['n_passes'] * p60['L_dom_m'] / p60['L_D_m']:.2f} ({p60['n_passes'] * p60['L_dom_m'] * 1e6:.1f}) |"
        ),
        (
            f"| Steps per pass / total Maxwell steps | $N_{{\\mathrm{{steps,pass}}}} / N_{{\\mathrm{{steps}}}}$ [-] | "
            f"{p15['steps_per_pass']} / {p15['total_steps']} | "
            f"{p30['steps_per_pass']} / {p30['total_steps']} | "
            f"{p60['steps_per_pass']} / {p60['total_steps']} |"
        ),
        (
            f"| Launch peak intensity ($N = 1$) | $I_0$ [$\\mathrm{{W/m^2}}$] | "
            f"{p15['I0_w_m2']:.3e} | {p30['I0_w_m2']:.3e} | {p60['I0_w_m2']:.3e} |"
        ),
        (
            f"| Launch peak electric field | $E_0$ [MV/m] | "
            f"{p15['E0_v_m'] * 1e-6:.2f} | {p30['E0_v_m'] * 1e-6:.2f} | {p60['E0_v_m'] * 1e-6:.2f} |"
        ),
        (
            f"| Probe coordinate | $z_{{\\mathrm{{probe}}}}$ [µm] | "
            f"{p15['z_probe_m'] * 1e6:.3f} | {p30['z_probe_m'] * 1e6:.3f} | {p60['z_probe_m'] * 1e6:.3f} |"
        ),
        (
            f"| GNLSE time window and grid size | $T_w$ [ps], $N_T$ [-] | "
            f"{p15['T_w_s'] * 1e12:.2f}, {p15['N_T']} | "
            f"{p30['T_w_s'] * 1e12:.2f}, {p30['N_T']} | "
            f"{p60['T_w_s'] * 1e12:.2f}, {p60['N_T']} |"
        ),
        (
            f"| Maxwell wall time ($M_0$, $f_R = 0$) | $t_{{\\mathrm{{wall}},M_0}}$ [s] | "
            f"{w15['maxwell_M0']:.2f} | {w30['maxwell_M0']:.2f} | {w60['maxwell_M0']:.2f} |"
        ),
        (
            f"| Maxwell wall time ($M_1$, $f_R = {p30['f_R_raman']:.2f}$) | $t_{{\\mathrm{{wall}},M_1}}$ [s] | "
            f"{w15['maxwell_M1']:.2f} | {w30['maxwell_M1']:.2f} | {w60['maxwell_M1']:.2f} |"
        ),
        "",
        "### Table 2: Controlled-Host Lorentz–Kerr–Raman Material and Mapped GNLSE Parameters",
        "",
        "| Parameter | Symbol | Value | Unit |",
        "| :--- | :--- | :---: | :---: |",
        f"| High-frequency background permittivity | $\\varepsilon_\\infty$ | {p30['eps_inf']:.4f} | - |",
        f"| Lorentz pole oscillator strength | $\\Delta\\varepsilon$ | {p30['delta_eps']:.4f} | - |",
        f"| Lorentz resonance frequency | $f_p$ | {p30['f_p_hz'] * 1e-12:.2f} | THz |",
        f"| Carrier frequency | $f_0$ | {p30['f0_hz'] * 1e-12:.2f} | THz |",
        f"| Vacuum carrier wavelength | $\\lambda_0$ | {p30['wavelength_um']:.5f} | µm |",
        f"| Phase refractive index at $f_0$ | $n_0 = n(f_0)$ | {p30['n_f0']:.4f} | - |",
        f"| Group index at $f_0$ (discrete / continuous) | $n_g(f_0)$ | {p30['n_g']:.5f} / {p30['n_g_cont']:.5f} | - |",
        f"| Group velocity at $f_0$ (discrete) | $v_g(f_0)$ | {p30['vg_m_s']:.6e} | m/s |",
        (
            f"| GVD at $f_0$ (discrete / continuous) | $\\beta_2(f_0)$ | "
            f"{p30['beta2_s2_m']:.5e} / {p30['beta2_cont_s2_m']:.5e} | $\\mathrm{{s^2/m}}$ |"
        ),
        (
            f"| GVD at $f_0$ in waveguide units (discrete / continuous) | $\\beta_2(f_0)$ | "
            f"{p30['beta2_s2_m'] * 1e27:.2f} / {p30['beta2_cont_s2_m'] * 1e27:.2f} | $\\mathrm{{fs^2/mm}}$ |"
        ),
        f"| Third-order Kerr susceptibility | $\\chi^{{(3)}}$ | {p30['chi3_m2_v2']:.3e} | $\\mathrm{{m^2/V^2}}$ |",
        f"| Nonlinear refractive index | $n_2$ | {p30['n2_m2_w']:.5e} | $\\mathrm{{m^2/W}}$ |",
        f"| Nonlinear coefficient | $\\gamma$ | {p30['gamma_w_m']:.5e} | $\\mathrm{{W^{{-1}}m^{{-1}}}}$ |",
        f"| Nominal Maxwell Raman fraction | $f_R$ | {p30['f_R_raman']:.4f} | - |",
        f"| Raman response time constants | $\\tau_1, \\tau_2$ | {p30['tau_1_s'] * 1e15:.2f}, {p30['tau_2_s'] * 1e15:.2f} | fs |",
        f"| Mapped GNLSE effective Raman fraction | $f_{{R,\\mathrm{{eff}}}} = 2f_R/(3-f_R)$ | {mapping['f_R_eff']:.6f} | - |",
        f"| Mapped GNLSE nonlinear scale | $\\gamma_{{\\mathrm{{scale}}}} = 1 - f_R/3$ | {mapping['gamma_scale']:.4f} | - |",
        f"| Spectral centroid analysis band | $[f_{{\\min}}, f_{{\\max}}]$ | $[{p30['band_min_hz'] * 1e-12:.0f}, {p30['band_max_hz'] * 1e-12:.0f}]$ | THz |",
        "",
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / md_name
    out_path.write_text("\n".join(lines), encoding="utf-8")

    derived["setup_table"] = {
        "sources": [
            d_meta_rel,
            d_host_rel,
            d_ram_rel,
            d_cmp_rel,
            *BATCH_FAST_FILES.values(),
            "study/mapping_check.json",
        ],
        "diamond_production": {
            "wavelength_nm": float(dpump["wavelength_nm"]),
            "t0_fs": float(dlch["t0_s"]) * 1e15,
            "N_fit": float(d_ram["kerr"]["N_fit"]),
            "L_D_mm": float(d_ram["kerr"]["L_D_mm"]),
            "n0": float(dpump["discrete"]["n0"]),
            "ng": float(dpump["discrete"]["ng"]),
            "beta2_fs2_per_mm": float(dpump["discrete"]["beta2"]) * 1e27,
            "lower_zdw_nm": float(d_host["zdw"]["fit_lower_nm"]),
            "dz_nm": float(dg["dz_m"]) * 1e9,
            "dt_fs": float(dg["dt_s"]) * 1e15,
            "courant": float(dg["courant"]),
            "Nz": int(float(dg["Nz"])),
            "L_um": float(dg["L_m"]) * 1e6,
            "box_t0_multiple": float(dg["box_t0_multiple"]),
            "n_passes": int(float(dg["n_passes"])),
            "steps_per_pass": int(float(dg["steps_per_pass"])),
            "total_steps": int(float(dg["total_steps"])),
            "f_R_envelope": float(d_ram["melchert"]["f_R_target"]),
            "f_Maxwell": float(dnl["f_Maxwell"]),
            "tau_1_fs": float(dnl["tau_1_s"]) * 1e15,
            "tau_2_fs": float(dnl["tau_2_s"]) * 1e15,
            "chi3_m2_per_V2": float(dnl["chi3_m2_per_V2"]),
            "E0_V_per_m": float(dlch["E0_V_per_m"]),
            "probe_z_mm": probe_list_mm,
            "total_wall_seconds": float(d_meta["timing"]["total_wall_seconds"]),
        },
        "by_T0_fs": {
            k: {
                "Nz": int(params_by_t0[k]["Nz"]),
                "L_dom_um": float(params_by_t0[k]["L_dom_m"]) * 1e6,
                "L_D_um": float(params_by_t0[k]["L_D_m"]) * 1e6,
                "n_passes": int(params_by_t0[k]["n_passes"]),
                "total_steps": int(params_by_t0[k]["total_steps"]),
                "I0_w_m2": float(params_by_t0[k]["I0_w_m2"]),
                "E0_v_m": float(params_by_t0[k]["E0_v_m"]),
                "wall_M0_s": float(walls_by_t0[k]["maxwell_M0"]),
                "wall_M1_s": float(walls_by_t0[k]["maxwell_M1"]),
            }
            for k in ("15", "30", "60")
        },
        "mapping": {
            "f_R": float(mapping["f_R"]),
            "f_R_eff": float(mapping["f_R_eff"]),
            "gamma_scale": float(mapping["gamma_scale"]),
        },
    }

    print(f"WROTE {out_path}")
    return out_path


def make_01_diamond_host_dispersion(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 01: fitted discrete diamond host GVD and relative error.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "01_diamond_host_dispersion.png"
    mel_rel = "diamond/melchert_fig1_beta2.json"
    host_rel = "diamond/host_melchert_fig1_discrete_dz25nm.json"
    mel_path = data_dir / mel_rel
    host_path = data_dir / host_rel
    for pth in (mel_path, host_path):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    mel = _load_json(mel_path)
    host = _load_json(host_path)
    pump = host["pump"]
    zdw = host["zdw"]
    div = host["divergence"]

    mel_wl_nm = np.asarray(mel["wavelength_nm"], dtype=float)
    mel_b2_fs2_mm = np.asarray(mel["beta2_ps2_per_m"], dtype=float) * 1e3

    # Verify unit conversion: pump.discrete.beta2 and pump.target_beta2 are in s^2/m,
    # whereas melchert_fig1_beta2 is in ps^2/m (= 10^3 fs^2/mm = 10^-24 s^2/m).
    div_wl_nm = np.asarray(div["lambda_nm"], dtype=float)
    b2_disc_fs2_mm = np.asarray(div["fit_beta2_discrete"], dtype=float) * 1e27
    b2_cont_fs2_mm = np.asarray(div["fit_beta2_continuous"], dtype=float) * 1e27
    rel_err = np.asarray(div["rel_error"], dtype=float)

    pump_wl_nm = float(pump["wavelength_nm"])
    zdw_fit_nm = float(zdw["fit_lower_nm"])
    zdw_tgt_nm = float(zdw["target_zdw_nm"])
    band_short_nm = float(div["shortest_5pct_nm"])
    band_long_nm = float(div["longest_5pct_nm"])

    derived["diamond_host_dispersion"] = {
        "sources": [mel_rel, host_rel],
        "pump_wavelength_nm": pump_wl_nm,
        "pump_beta2_discrete_fs2_per_mm": float(pump["discrete"]["beta2"]) * 1e27,
        "pump_beta2_target_fs2_per_mm": float(pump["target_beta2"]) * 1e27,
        "zdw_fit_lower_nm": zdw_fit_nm,
        "zdw_target_lower_nm": zdw_tgt_nm,
        "shortest_5pct_nm": band_short_nm,
        "longest_5pct_nm": band_long_nm,
    }

    fig, axes = figstyle.new_figure(
        width_in=10.4,
        height_in=6.8,
        nrows=2,
        ncols=1,
        sharex=True,
        gridspec_kw={"hspace": 0.16, "height_ratios": [1.3, 1.0]},
    )
    ax_a, ax_b = axes

    # Panel (a): beta2 [fs^2/mm] vs wavelength
    ax_a.axvspan(
        band_short_nm,
        band_long_nm,
        color=figstyle.OKABE_ITO[5],
        alpha=0.22,
        label=rf"$\beta_2$ within 5 %: {band_short_nm:.0f}–{band_long_nm:.0f} nm",
        zorder=1,
    )
    ax_a.axhline(0.0, color=figstyle.INK, linestyle=":", linewidth=0.9, zorder=2)
    ax_a.plot(
        mel_wl_nm,
        mel_b2_fs2_mm,
        color=figstyle.INK,
        linestyle="-",
        linewidth=1.6,
        marker="o",
        markersize=2.8,
        markevery=5,
        label="Melchert et al. 2023 Fig. 1(b) target",
        zorder=4,
    )
    ax_a.plot(
        div_wl_nm,
        b2_disc_fs2_mm,
        color=figstyle.OKABE_ITO[0],
        linestyle="-",
        linewidth=2.1,
        marker="none",
        label=r"Fitted 2-pole host (discrete FIT, $\Delta z = 25$ nm)",
        zorder=5,
    )
    ax_a.plot(
        div_wl_nm,
        b2_cont_fs2_mm,
        color=figstyle.OKABE_ITO[1],
        linestyle="--",
        linewidth=1.9,
        marker="none",
        label="Same host (continuous Lorentz relation)",
        zorder=4,
    )
    ax_a.axvline(
        pump_wl_nm,
        color=figstyle.OKABE_ITO[2],
        linestyle="-.",
        linewidth=1.6,
        label=rf"Pump $\lambda_0 = {pump_wl_nm:.0f}$ nm",
        zorder=3,
    )
    ax_a.axvline(
        zdw_fit_nm,
        color=figstyle.OKABE_ITO[4],
        linestyle="--",
        linewidth=1.5,
        label=rf"Lower ZDW (fit {zdw_fit_nm:.1f} nm / target {zdw_tgt_nm:.1f} nm)",
        zorder=3,
    )
    ax_a.axvline(
        zdw_tgt_nm,
        color=figstyle.OKABE_ITO[4],
        linestyle=":",
        linewidth=1.4,
        zorder=3,
    )
    ax_a.text(
        0.5 * (band_short_nm + band_long_nm),
        540.0,
        rf"$\beta_2$ within 5 %: {band_short_nm:.0f}–{band_long_nm:.0f} nm",
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color=figstyle.INK,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": figstyle.PAPER,
            "edgecolor": "#cbd5e1",
            "alpha": 0.92,
        },
        zorder=6,
    )
    ax_a.set_ylim(-950.0, 780.0)
    ax_a.set_ylabel(r"GVD $\beta_2$ [$\mathrm{fs^2/mm}$]")
    figstyle.spectrum_grid(ax_a)
    figstyle.panel_label(ax_a, "(a)", x=-0.08, y=1.05)

    # Panel (b): relative beta2 error of discrete host vs target
    ax_b.axvspan(
        band_short_nm,
        band_long_nm,
        color=figstyle.OKABE_ITO[5],
        alpha=0.22,
        zorder=1,
    )
    ax_b.axhline(0.0, color=figstyle.INK, linestyle=":", linewidth=0.9, zorder=2)
    for err_guide, ls_guide, lbl_guide in (
        (0.05, "--", "±5 % guide"),
        (0.10, "-.", "±10 % guide"),
    ):
        ax_b.axhline(
            err_guide,
            color="#64748b",
            linestyle=ls_guide,
            linewidth=1.2,
            label=lbl_guide,
            zorder=2,
        )
        ax_b.axhline(
            -err_guide,
            color="#64748b",
            linestyle=ls_guide,
            linewidth=1.2,
            zorder=2,
        )
    ax_b.axvline(
        pump_wl_nm,
        color=figstyle.OKABE_ITO[2],
        linestyle="-.",
        linewidth=1.4,
        zorder=3,
    )
    ax_b.plot(
        div_wl_nm,
        rel_err,
        color=figstyle.OKABE_ITO[0],
        linestyle="-",
        linewidth=2.0,
        marker="none",
        label=r"Discrete host relative $\beta_2$ error",
        zorder=4,
    )
    ax_b.set_xlim(600.0, 2600.0)
    ax_b.set_ylim(-0.3, 0.3)
    ax_b.set_xlabel(r"Wavelength $\lambda$ [nm]")
    ax_b.set_ylabel(r"Relative $\beta_2$ error [-]")
    figstyle.spectrum_grid(ax_b)
    figstyle.panel_label(ax_b, "(b)", x=-0.08, y=1.05)

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    handles_b, labels_b = ax_b.get_legend_handles_labels()
    ax_b.legend(
        handles_a + handles_b,
        labels_a + labels_b,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=3,
        frameon=False,
        fontsize=8.8,
    )

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_02_diamond_waveguide_zdw(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 02: diamond waveguide GVD curves and ZDW Richardson extrapolation.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "02_diamond_waveguide_zdw.png"
    rich_path = data_dir / "diamond_wg_richardson.json"
    sum_path = data_dir / "diamond_wg_summary.json"
    mel_path = data_dir / "melchert2023_parameters.json"
    for pth in (rich_path, sum_path, mel_path):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    rich = _load_json(rich_path)
    wg_sum = _load_json(sum_path)
    mel = _load_json(mel_path)

    levels = [int(x) for x in rich["mesh_levels"]]
    zdw_per_level = wg_sum["zdw_per_level_nm"]
    zdw_rich = [float(x) for x in wg_sum["zdw_richardson_extrapolated_nm"]]
    zdw_paper = [float(x) for x in wg_sum["paper_zdw_nm"]]
    geom = wg_sum["geometry_um"]

    mel_wl = np.asarray(
        mel["beta2_digitized_from_fig01_OM_pdf"]["wavelength_nm"], dtype=float
    )
    mel_b2_ps2_m = np.asarray(
        mel["beta2_digitized_from_fig01_OM_pdf"]["beta2_ps2_per_m"], dtype=float
    )
    scal = mel["scalars"]
    case_a_wl = float(scal["caseA_lambda0_nm"]["value"])
    case_a_b2 = float(scal["caseA_beta2_vector_ps2_per_m"]["value"])
    case_b_wl = float(scal["caseB_lambda0_nm_arxiv"]["value"])
    case_b_b2 = float(scal["caseB_beta2_ps2_per_m"]["value"])

    derived["diamond_waveguide"] = {
        "sources": [
            "diamond_wg_richardson.json",
            "diamond_wg_summary.json",
            "melchert2023_parameters.json",
        ],
        "geometry_um": {"W": float(geom["W"]), "H": float(geom["H"])},
        "mesh_levels": levels,
        "zdw_per_level_nm": {
            str(k): [float(v[0]), float(v[1])] for k, v in zdw_per_level.items()
        },
        "zdw_richardson_extrapolated_nm": zdw_rich,
        "paper_zdw_nm": zdw_paper,
        "observed_order_p": {
            k: float(v) for k, v in wg_sum["observed_order_p"].items()
        },
        "caseA_pump": {"wavelength_nm": case_a_wl, "beta2_ps2_per_m": case_a_b2},
        "caseB_pump": {"wavelength_nm": case_b_wl, "beta2_ps2_per_m": case_b_b2},
    }

    fig, axes = figstyle.new_figure(
        width_in=11.8,
        height_in=4.3,
        nrows=1,
        ncols=2,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )
    ax_a, ax_b = axes

    # Panel (a): GVD vs wavelength (in ps^2/m = 10^3 fs^2/mm)
    ax_a.axhline(0.0, color=figstyle.INK, linestyle=":", linewidth=0.9)
    for idx, lvl in enumerate(levels):
        s_lvl = str(lvl)
        wl = np.asarray(rich["beta2_per_level"][s_lvl]["wavelength_nm"], dtype=float)
        b2_ps2_m = (
            np.asarray(rich["beta2_per_level"][s_lvl]["beta2_fs2_per_mm"], dtype=float)
            * 1e-3
        )
        st = figstyle.series_style(idx, with_marker=False, lw=1.8)
        ax_a.plot(
            wl, b2_ps2_m, label=rf"FIT $N = {lvl}\;\mathrm{{cells}}/\lambda$", **st
        )
        zdws = zdw_per_level[s_lvl]
        ax_a.plot(
            zdws,
            [0.0, 0.0],
            linestyle="none",
            marker=figstyle.MARKERS[idx],
            markersize=5.5,
            color=st["color"],
        )

    ax_a.plot(
        mel_wl,
        mel_b2_ps2_m,
        color=figstyle.INK,
        linestyle="-.",
        linewidth=2.0,
        marker="none",
        label="Melchert et al. 2023, Fig. 1(b) (digitised in our audit)",
    )
    ax_a.plot(
        zdw_rich,
        [0.0, 0.0],
        linestyle="none",
        marker="D",
        markersize=6.8,
        color=figstyle.OKABE_ITO[4],
        label=rf"Richardson ZDW ({zdw_rich[0]:.0f}, {zdw_rich[1]:.0f} nm)",
        zorder=6,
    )
    ax_a.plot(
        zdw_paper,
        [0.0, 0.0],
        linestyle="none",
        marker="*",
        markersize=8.5,
        color=figstyle.OKABE_ITO[3],
        label=rf"Paper ZDW ({zdw_paper[0]:.0f}, {zdw_paper[1]:.0f} nm)",
        zorder=7,
    )
    ax_a.plot(
        [case_a_wl, case_b_wl],
        [case_a_b2, case_b_b2],
        linestyle="none",
        marker="P",
        markersize=7.2,
        color=figstyle.OKABE_ITO[6],
        label=rf"Pumps ({case_a_wl:.0f}, {case_b_wl:.0f} nm)",
        zorder=7,
    )

    ax_a.set_xlim(650.0, 2620.0)
    ax_a.set_ylim(-0.88, 0.85)
    ax_a.set_xlabel(r"Wavelength $\lambda$ [nm]")
    ax_a.set_ylabel(r"$\beta_2$ [$\mathrm{ps^2/m} = 10^3\;\mathrm{fs^2/mm}$]")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_a, "(a)", x=-0.12, y=1.06)

    # Panel (b): ZDW convergence vs 1/N^2
    inv_n2 = np.array([1.0 / (lvl**2) for lvl in levels], dtype=float)
    zdw1_lvl = np.array(
        [float(zdw_per_level[str(lvl)][0]) for lvl in levels], dtype=float
    )
    zdw2_lvl = np.array(
        [float(zdw_per_level[str(lvl)][1]) for lvl in levels], dtype=float
    )

    ax_b.plot(
        np.append(inv_n2, 0.0),
        np.append(zdw1_lvl, zdw_rich[0]),
        color=figstyle.OKABE_ITO[0],
        marker="o",
        linewidth=1.8,
        label=rf"Lower $\mathrm{{ZDW}}_1 \to {zdw_rich[0]:.1f}\;\mathrm{{nm}}$",
    )
    ax_b.axhline(
        zdw_paper[0],
        color=figstyle.OKABE_ITO[0],
        linestyle="--",
        linewidth=1.4,
        label=rf"Paper $\mathrm{{ZDW}}_1 = {zdw_paper[0]:.0f}\;\mathrm{{nm}}$",
    )
    ax_b.plot(
        np.append(inv_n2, 0.0),
        np.append(zdw2_lvl, zdw_rich[1]),
        color=figstyle.OKABE_ITO[1],
        marker="s",
        linewidth=1.8,
        label=rf"Upper $\mathrm{{ZDW}}_2 \to {zdw_rich[1]:.1f}\;\mathrm{{nm}}$",
    )
    ax_b.axhline(
        zdw_paper[1],
        color=figstyle.OKABE_ITO[1],
        linestyle=":",
        linewidth=1.5,
        label=rf"Paper $\mathrm{{ZDW}}_2 = {zdw_paper[1]:.0f}\;\mathrm{{nm}}$",
    )

    ax_b.set_xlim(-0.0006, max(inv_n2) * 1.08)
    ax_b.set_xlabel(r"Mesh factor $1 / N^2$ [-]")
    ax_b.set_ylabel(r"Zero-dispersion wavelength [nm]")
    figstyle.spectrum_grid(ax_b)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_03_diamond_maxwell_vs_references(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 03: diamond Maxwell vs GNLSE, FME, and BFME references.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "03_diamond_maxwell_vs_references.png"
    cmp_rel = "diamond/prod_comparison_metrics.json"
    npz_rel = "diamond/prod_reduced.npz"
    cmp_path = data_dir / cmp_rel
    npz_path = data_dir / npz_rel
    for pth in (cmp_path, npz_path):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    m_metrics = _load_json(cmp_path)
    col_gnlse_std = "#6b7280"
    col_gnlse_mx1d = figstyle.OKABE_ITO[3]
    col_fme = figstyle.OKABE_ITO[2]
    col_bfme = figstyle.OKABE_ITO[5]

    with np.load(npz_path) as r_npz:
        z_gstd_mm = (
            np.asarray(r_npz["gnlse_dz25_melchert_standard__z_m"], dtype=float) * 1e3
        )
        p_gstd = np.asarray(r_npz["gnlse_dz25_melchert_standard__P_peak"], dtype=float)
        lam_gstd_nm = (
            2.0
            * np.pi
            * const.c
            / np.asarray(
                r_npz["gnlse_dz25_melchert_standard__omega_c_rad_s"], dtype=float
            )
            * 1e9
        )

        z_gmx_mm = (
            np.asarray(r_npz["gnlse_dz25_melchert_maxwell_1d__z_m"], dtype=float) * 1e3
        )
        p_gmx = np.asarray(r_npz["gnlse_dz25_melchert_maxwell_1d__P_peak"], dtype=float)
        lam_gmx_nm = (
            2.0
            * np.pi
            * const.c
            / np.asarray(
                r_npz["gnlse_dz25_melchert_maxwell_1d__omega_c_rad_s"], dtype=float
            )
            * 1e9
        )

        z_fme_mm = np.asarray(r_npz["fme_dz25_melchert_box150__z_m"], dtype=float) * 1e3
        p_fme = np.asarray(r_npz["fme_dz25_melchert_box150__P_peak"], dtype=float)
        lam_fme_nm = (
            2.0
            * np.pi
            * const.c
            / np.asarray(r_npz["fme_dz25_melchert_box150__omega_c_rad_s"], dtype=float)
            * 1e9
        )

        z_bfme_mm = (
            np.asarray(r_npz["bfme_dz25_melchert_box150__z_m"], dtype=float) * 1e3
        )
        p_bfme = np.asarray(r_npz["bfme_dz25_melchert_box150__P_peak"], dtype=float)
        lam_bfme_nm = (
            2.0
            * np.pi
            * const.c
            / np.asarray(r_npz["bfme_dz25_melchert_box150__omega_c_rad_s"], dtype=float)
            * 1e9
        )

        z_mx100_mm = np.asarray(r_npz["maxwell_z3__z_m"], dtype=float) * 1e3
        p_mx100 = np.asarray(r_npz["maxwell_z3__P_peak"], dtype=float)
        lam_mx100_nm = (
            2.0
            * np.pi
            * const.c
            / np.asarray(r_npz["maxwell_z3__omega_c_rad_s"], dtype=float)
            * 1e9
        )

        z_mx150_mm = np.asarray(r_npz["maxwell_z6__z_m"], dtype=float) * 1e3
        p_mx150 = np.asarray(r_npz["maxwell_z6__P_peak"], dtype=float)
        lam_mx150_nm = (
            2.0
            * np.pi
            * const.c
            / np.asarray(r_npz["maxwell_z6__omega_c_rad_s"], dtype=float)
            * 1e9
        )

        snap_z_mm = float(r_npz["snap_z_m"]) * 1e3
        w_edges = np.asarray(r_npz["omega_bin_edges_rad_s"], dtype=float)
        w_centres = 0.5 * (w_edges[:-1] + w_edges[1:])
        lam_snap_nm = (2.0 * np.pi * const.c / w_centres) * 1e9
        order_lam = np.argsort(lam_snap_nm)
        lam_snap_sorted_nm = lam_snap_nm[order_lam]

        esd_mx = np.asarray(r_npz["maxwell_z6__esd_snap"], dtype=float)[order_lam]
        esd_gmx = np.asarray(
            r_npz["gnlse_dz25_melchert_maxwell_1d__esd_snap"], dtype=float
        )[order_lam]
        esd_bfme = np.asarray(
            r_npz["bfme_dz25_melchert_box150__esd_snap"], dtype=float
        )[order_lam]

    # Compute first local maximum of P(z) of box-150 BFME and assert match to M
    loc_max_idx = (
        np.where((p_bfme[1:-1] > p_bfme[:-2]) & (p_bfme[1:-1] >= p_bfme[2:]))[0] + 1
    )
    z_fiss_calc_mm = float(z_bfme_mm[loc_max_idx[0]])
    z_fiss_json_mm = float(
        m_metrics["fission"]["dz25_melchert"]["bfme_dz25_melchert_box150"]["z_fiss_mm"]
    )
    if abs(z_fiss_calc_mm - z_fiss_json_mm) >= 1e-9:
        raise ValueError(
            f"Fission distance mismatch: computed {z_fiss_calc_mm} vs JSON {z_fiss_json_mm}"
        )

    derived["diamond_maxwell_vs_references"] = {
        "sources": [cmp_rel, npz_rel],
        "z_fiss_bfme_box150_mm": z_fiss_calc_mm,
        "snap_z_mm": snap_z_mm,
    }

    fig, axes = figstyle.new_figure(
        width_in=12.0,
        height_in=4.4,
        nrows=1,
        ncols=3,
    )
    ax_a, ax_b, ax_c = axes

    # Panel (a): P / P0 vs z for z <= 1.6 mm
    z_lim_a = 1.6
    ax_a.plot(
        z_gstd_mm[z_gstd_mm <= z_lim_a],
        p_gstd[z_gstd_mm <= z_lim_a],
        color=col_gnlse_std,
        linestyle=":",
        linewidth=1.9,
        marker="none",
        label="GNLSE (shock 1)",
    )
    ax_a.plot(
        z_gmx_mm[z_gmx_mm <= z_lim_a],
        p_gmx[z_gmx_mm <= z_lim_a],
        color=col_gnlse_mx1d,
        linestyle="--",
        linewidth=1.9,
        marker="none",
        label=r"GNLSE (Mx-1D $p(\Omega)$)",
    )
    ax_a.plot(
        z_fme_mm[z_fme_mm <= z_lim_a],
        p_fme[z_fme_mm <= z_lim_a],
        color=col_fme,
        linestyle="-.",
        linewidth=1.8,
        marker="none",
        label="FME (forward only)",
    )
    ax_a.plot(
        z_bfme_mm[z_bfme_mm <= z_lim_a],
        p_bfme[z_bfme_mm <= z_lim_a],
        color=col_bfme,
        linestyle="-",
        linewidth=2.0,
        marker="none",
        label="BFME (+ locked backward)",
    )
    ax_a.plot(
        z_mx100_mm[z_mx100_mm <= z_lim_a],
        p_mx100[z_mx100_mm <= z_lim_a],
        color=figstyle.INK,
        linestyle="none",
        marker="o",
        markersize=5.6,
        label=r"Maxwell (box $100\,t_0$)",
        zorder=5,
    )
    ax_a.plot(
        z_mx150_mm[z_mx150_mm <= z_lim_a],
        p_mx150[z_mx150_mm <= z_lim_a],
        color=figstyle.INK,
        linestyle="none",
        marker="s",
        markerfacecolor="none",
        markeredgewidth=1.4,
        markersize=5.8,
        label=r"Maxwell (box $150\,t_0$)",
        zorder=5,
    )
    ax_a.axvline(
        z_fiss_calc_mm,
        color=figstyle.INK,
        linestyle=":",
        linewidth=1.2,
    )
    ax_a.annotate(
        rf"$z_{{\mathrm{{fiss}}}} = {z_fiss_calc_mm:.2f}$ mm",
        xy=(z_fiss_calc_mm, float(p_bfme[loc_max_idx[0]])),
        xytext=(z_fiss_calc_mm + 0.36, float(p_bfme[loc_max_idx[0]]) * 0.88),
        fontsize=8.8,
        ha="left",
        va="center",
        color=figstyle.INK,
        arrowprops={"arrowstyle": "->", "color": figstyle.INK, "lw": 1.0},
    )
    ax_a.set_xlim(0.0, z_lim_a)
    ax_a.set_xlabel(r"Propagation distance $z$ [mm]")
    ax_a.set_ylabel(r"Normalized peak power $P / P_0$ [-]")
    ax_a.set_title("Compression & fission")
    figstyle.spectrum_grid(ax_a)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    # Panel (b): Soliton centre wavelength vs z over the whole range
    ax_b.plot(
        z_gstd_mm,
        lam_gstd_nm,
        color=col_gnlse_std,
        linestyle=":",
        linewidth=1.9,
        marker="none",
    )
    ax_b.plot(
        z_gmx_mm,
        lam_gmx_nm,
        color=col_gnlse_mx1d,
        linestyle="--",
        linewidth=1.9,
        marker="none",
    )
    ax_b.plot(
        z_fme_mm,
        lam_fme_nm,
        color=col_fme,
        linestyle="-.",
        linewidth=1.8,
        marker="none",
    )
    ax_b.plot(
        z_bfme_mm,
        lam_bfme_nm,
        color=col_bfme,
        linestyle="-",
        linewidth=2.0,
        marker="none",
    )
    ax_b.plot(
        z_mx100_mm,
        lam_mx100_nm,
        color=figstyle.INK,
        linestyle="none",
        marker="o",
        markersize=5.6,
        zorder=5,
    )
    ax_b.plot(
        z_mx150_mm,
        lam_mx150_nm,
        color=figstyle.INK,
        linestyle="none",
        marker="s",
        markerfacecolor="none",
        markeredgewidth=1.4,
        markersize=5.8,
        zorder=5,
    )
    ax_b.set_xlabel(r"Propagation distance $z$ [mm]")
    ax_b.set_ylabel(r"Soliton centre wavelength $\lambda_c$ [nm]")
    ax_b.set_title("Soliton self-frequency shift")
    figstyle.spectrum_grid(ax_b)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    # Panel (c): Spectrum at snap_z_m in dB vs wavelength 350-2400 nm
    floor_db = -70.0
    db_mx = 10.0 * np.log10(
        np.maximum(esd_mx / np.max(esd_mx), 10.0 ** (floor_db / 10.0))
    )
    db_gmx = 10.0 * np.log10(
        np.maximum(esd_gmx / np.max(esd_gmx), 10.0 ** (floor_db / 10.0))
    )
    db_bfme = 10.0 * np.log10(
        np.maximum(esd_bfme / np.max(esd_bfme), 10.0 ** (floor_db / 10.0))
    )

    mask_c = (lam_snap_sorted_nm >= 350.0) & (lam_snap_sorted_nm <= 2400.0)
    ax_c.axhline(
        -40.0,
        color="#64748b",
        linestyle=":",
        linewidth=1.2,
        label="-40 dB threshold",
    )
    ax_c.plot(
        lam_snap_sorted_nm[mask_c],
        db_gmx[mask_c],
        color=col_gnlse_mx1d,
        linestyle="--",
        linewidth=1.5,
        marker="none",
    )
    ax_c.plot(
        lam_snap_sorted_nm[mask_c],
        db_bfme[mask_c],
        color=col_bfme,
        linestyle="-",
        linewidth=1.6,
        marker="none",
    )
    ax_c.plot(
        lam_snap_sorted_nm[mask_c],
        db_mx[mask_c],
        color=figstyle.INK,
        linestyle="-",
        linewidth=1.0,
        marker="none",
    )
    ax_c.text(
        0.96,
        0.55,
        rf"$z = {snap_z_mm:.2f}$ mm",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color=figstyle.INK,
    )
    ax_c.set_xlim(350.0, 2400.0)
    ax_c.set_ylim(-65.0, 4.0)
    ax_c.set_xlabel(r"Wavelength $\lambda$ [nm]")
    ax_c.set_ylabel(r"Normalized ESD [dB]")
    ax_c.set_title("Spectrum at snapshot")
    figstyle.spectrum_grid(ax_c)
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.06)

    handles_a, labels_a = ax_a.get_legend_handles_labels()
    handles_c, labels_c = ax_c.get_legend_handles_labels()
    fig.tight_layout(rect=(0.0, 0.17, 1.0, 1.0))
    fig.legend(
        handles_a + handles_c,
        labels_a + labels_c,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )
    fig._wakis_custom_layout = True

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_04_diamond_host_limit_and_raman_variants(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 04: diamond host validity limit and phonon-line Raman variant.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "04_diamond_host_limit_and_raman_variants.png"
    g_rel = "diamond/gnlse_caseA_melchertfit_metrics.json"
    host_rel = "diamond/host_melchert_fig1_discrete_dz25nm.json"
    cmp_rel = "diamond/prod_comparison_metrics.json"
    pl_meta_rel = "diamond/maxwell_meta/maxwell_prod_dz25_phonon_line_z3.json"
    for rel_p in (g_rel, host_rel, cmp_rel, pl_meta_rel):
        pth = data_dir / rel_p
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    g_metrics = _load_json(data_dir / g_rel)
    host = _load_json(data_dir / host_rel)
    m_metrics = _load_json(data_dir / cmp_rel)
    pl_meta = _load_json(data_dir / pl_meta_rel)

    tgt_m = g_metrics["runs"]["caseA_target_melchert"]["metrics"]
    hst_m = g_metrics["runs"]["caseA_host_melchert"]["metrics"]

    z_3mm = float(tgt_m["ssfs_at_3mm"]["z_mm"])
    z_max = float(tgt_m["ssfs_at_zmax"]["z_mm"])
    tgt_3mm_nm = float(tgt_m["ssfs_at_3mm"]["lambda_c_nm"])
    tgt_zmax_nm = float(tgt_m["ssfs_at_zmax"]["lambda_c_nm"])
    hst_3mm_nm = float(hst_m["ssfs_at_3mm"]["lambda_c_nm"])
    hst_zmax_nm = float(hst_m["ssfs_at_zmax"]["lambda_c_nm"])

    pump_wl_nm = float(host["pump"]["wavelength_nm"])
    band_long_nm = float(host["divergence"]["longest_5pct_nm"])
    tau2_pl_ps = float(pl_meta["nonlinear"]["tau_2_s"]) * 1e12

    tr_z3 = m_metrics["soliton_centre_traj"]["prod_dz25_phonon_line_z3"]
    tr_z6 = m_metrics["soliton_centre_traj"]["prod_dz25_phonon_line_z6"]
    tw8_entry = m_metrics["tables"]["prod_dz25_phonon_line_z3"]["3mm"]["bfme_tw8ps"]
    tw8_z_mm = float(tw8_entry["z_mm"])
    tw8_lam_nm = float(tw8_entry["soliton_centre_nm"])

    def _filter_none(
        z_seq: list[Any], y_seq: list[Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        pairs = [
            (float(z), float(y))
            for z, y in zip(z_seq, y_seq)
            if z is not None and y is not None
        ]
        if not pairs:
            return np.array([], dtype=float), np.array([], dtype=float)
        zs, ys = zip(*pairs)
        return np.asarray(zs, dtype=float), np.asarray(ys, dtype=float)

    derived["diamond_host_limit_and_raman"] = {
        "sources": [g_rel, host_rel, cmp_rel, pl_meta_rel],
        "target_melchert_lambda_c_nm": {"3mm": tgt_3mm_nm, "zmax": tgt_zmax_nm},
        "host_melchert_lambda_c_nm": {"3mm": hst_3mm_nm, "zmax": hst_zmax_nm},
        "longest_5pct_nm": band_long_nm,
        "phonon_line_tau2_ps": tau2_pl_ps,
        "bfme_tw8ps_3mm_lambda_c_nm": tw8_lam_nm,
    }

    fig, axes = figstyle.new_figure(
        width_in=12.0,
        height_in=4.4,
        nrows=1,
        ncols=2,
    )
    ax_a, ax_b = axes

    # Panel (a): Host limit grouped bars comparing target vs fitted host at 3 mm and 6 mm
    x_pos = np.array([0.0, 1.0], dtype=float)
    bar_w = 0.28
    vals_tgt = [tgt_3mm_nm, tgt_zmax_nm]
    vals_hst = [hst_3mm_nm, hst_zmax_nm]

    bars_t = ax_a.bar(
        x_pos - 0.55 * bar_w,
        vals_tgt,
        width=bar_w,
        color=figstyle.OKABE_ITO[0],
        label="Melchert target dispersion",
        zorder=3,
    )
    bars_h = ax_a.bar(
        x_pos + 0.55 * bar_w,
        vals_hst,
        width=bar_w,
        color=figstyle.OKABE_ITO[1],
        label=r"Fitted 2-pole host ($\Delta z = 25$ nm)",
        zorder=3,
    )
    for b_patch, val in [*zip(bars_t, vals_tgt), *zip(bars_h, vals_hst)]:
        ax_a.text(
            b_patch.get_x() + 0.5 * b_patch.get_width(),
            val + 14.0,
            f"{val:.1f} nm",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=figstyle.INK,
        )

    ax_a.axhline(
        pump_wl_nm,
        color=figstyle.OKABE_ITO[2],
        linestyle=":",
        linewidth=1.5,
        label=rf"Pump $\lambda_0 = {pump_wl_nm:.0f}$ nm",
        zorder=4,
    )
    ax_a.axhline(
        band_long_nm,
        color=figstyle.OKABE_ITO[4],
        linestyle="--",
        linewidth=1.6,
        label=rf"5 % $\beta_2$ band upper edge ({band_long_nm:.0f} nm)",
        zorder=4,
    )
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([f"z = {z_3mm:.0f} mm", f"z = {z_max:.0f} mm"])
    ax_a.set_xlim(-0.55, 1.55)
    ax_a.set_ylim(950.0, 1860.0)
    ax_a.set_ylabel(r"Soliton centre wavelength $\lambda_c$ [nm]")
    ax_a.set_title("Host limit (GNLSE, shock 1)")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.20, fontsize=8.6)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    # Panel (b): Phonon-line variant (tau_2 = 6.8 ps)
    col_gnlse_mx1d = figstyle.OKABE_ITO[3]
    col_bfme = figstyle.OKABE_ITO[5]

    z6_gmx, y6_gmx = _filter_none(tr_z6["z_mm"], tr_z6["gnlse_mx1d_nm"])
    z3_gmx, y3_gmx = _filter_none(tr_z3["z_mm"], tr_z3["gnlse_mx1d_nm"])
    z6_bfme, y6_bfme = _filter_none(tr_z6["z_mm"], tr_z6["bfme_nm"])
    z3_bfme, y3_bfme = _filter_none(tr_z3["z_mm"], tr_z3["bfme_nm"])
    z3_mx, y3_mx = _filter_none(tr_z3["z_mm"], tr_z3["maxwell_nm"])
    z6_mx, y6_mx = _filter_none(tr_z6["z_mm"], tr_z6["maxwell_nm"])

    ax_b.plot(
        z6_gmx,
        y6_gmx,
        color=col_gnlse_mx1d,
        linestyle="--",
        linewidth=1.9,
        marker="none",
        label=r"GNLSE (Mx-1D $p(\Omega)$)",
    )
    ax_b.plot(
        z3_gmx,
        y3_gmx,
        color=col_gnlse_mx1d,
        linestyle=":",
        linewidth=1.4,
        marker="none",
    )
    ax_b.plot(
        z6_bfme,
        y6_bfme,
        color=col_bfme,
        linestyle="-",
        linewidth=2.0,
        marker="none",
        label=r"BFME (box $150\,t_0$)",
    )
    ax_b.plot(
        z3_bfme,
        y3_bfme,
        color=col_bfme,
        linestyle="-.",
        linewidth=1.5,
        marker="none",
        label=r"BFME (box $100\,t_0$)",
    )
    ax_b.plot(
        z3_mx,
        y3_mx,
        color=figstyle.INK,
        linestyle="none",
        marker="o",
        markersize=5.4,
        label=r"Maxwell (box $100\,t_0$)",
        zorder=5,
    )
    ax_b.plot(
        z6_mx,
        y6_mx,
        color=figstyle.INK,
        linestyle="none",
        marker="s",
        markerfacecolor="none",
        markeredgewidth=1.4,
        markersize=5.6,
        label=r"Maxwell (box $150\,t_0$)",
        zorder=5,
    )
    ax_b.plot(
        [tw8_z_mm],
        [tw8_lam_nm],
        color=figstyle.OKABE_ITO[6],
        linestyle="none",
        marker="D",
        markersize=7.0,
        label=r"BFME ($8\;\mathrm{ps}$ window)",
        zorder=6,
    )
    ax_b.text(
        0.03,
        0.97,
        "periodic-box memory: not quantitative",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color=figstyle.INK,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": figstyle.PAPER,
            "edgecolor": "#cbd5e1",
            "alpha": 0.92,
        },
    )
    ax_b.set_xlabel(r"Propagation distance $z$ [mm]")
    ax_b.set_ylabel(r"Soliton centre wavelength $\lambda_c$ [nm]")
    ax_b.set_title(rf"Phonon-line variant ($\tau_2 = {tau2_pl_ps:.1f}$ ps)")
    figstyle.spectrum_grid(ax_b)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.20, fontsize=8.6)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_05_controlled_host_dispersion(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 05: controlled-host single-pole Lorentz refractive index and GVD.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "05_controlled_host_dispersion.png"
    rel_src = BATCH_FAST_FILES["30"]
    src_path = data_dir / rel_src
    if not src_path.exists():
        print(f"SKIP {fig_name}: missing {src_path}")
        return None

    p = _first_case(_load_json(src_path))["parameters"]
    eps_inf = float(p["eps_inf"])
    delta_eps = float(p["delta_eps"])
    f_p_hz = float(p["f_p_hz"])
    f0_hz = float(p["f0_hz"])
    band_max_hz = float(p["band_max_hz"])

    # Solve eps(f) = 0 numerically in (f_p, f0) for the upper stop-band edge
    f_zero_hz = float(
        brentq(
            lambda f: _lorentz_dispersion(np.array([f]), eps_inf, delta_eps, f_p_hz)[0][
                0
            ],
            f_p_hz * (1.0 + 1e-7),
            f0_hz,
        )
    )
    _, n_f0_calc, ng_f0_calc, b2_f0_calc = _lorentz_dispersion(
        np.array([f0_hz]), eps_inf, delta_eps, f_p_hz
    )
    n_f0_val = float(n_f0_calc[0])
    ng_f0_val = float(ng_f0_calc[0])
    b2_f0_val = float(b2_f0_calc[0])

    print(
        f"Lorentz host verification at f0={f0_hz * 1e-12:.1f} THz: "
        f"analytic n_g={ng_f0_val:.6f} vs JSON n_g_cont={p['n_g_cont']:.6f} (disc n_g={p['n_g']:.6f}); "
        f"analytic beta2={b2_f0_val:.6e} s^2/m vs JSON beta2_cont_s2_m={p['beta2_cont_s2_m']:.6e} "
        f"(disc beta2_s2_m={p['beta2_s2_m']:.6e})"
    )

    derived["lorentz_host_dispersion"] = {
        "source": rel_src,
        "f_p_THz": f_p_hz * 1e-12,
        "f_eps_zero_THz": f_zero_hz * 1e-12,
        "f0_THz": f0_hz * 1e-12,
        "n_f0_analytic": n_f0_val,
        "n_f0_json": float(p["n_f0"]),
        "n_g_f0_analytic": ng_f0_val,
        "n_g_cont_json": float(p["n_g_cont"]),
        "n_g_disc_json": float(p["n_g"]),
        "beta2_f0_analytic_s2_m": b2_f0_val,
        "beta2_cont_json_s2_m": float(p["beta2_cont_s2_m"]),
        "beta2_disc_json_s2_m": float(p["beta2_s2_m"]),
        "beta2_f0_analytic_fs2_per_mm": b2_f0_val * 1e27,
        "beta2_disc_json_fs2_per_mm": float(p["beta2_s2_m"]) * 1e27,
    }

    f_low_hz = np.linspace(0.5 * f_p_hz, f_p_hz * 0.985, 400)
    f_high_hz = np.linspace(f_zero_hz * 1.015, band_max_hz, 600)
    _, n_low, ng_low, _ = _lorentz_dispersion(f_low_hz, eps_inf, delta_eps, f_p_hz)
    _, n_high, ng_high, b2_high = _lorentz_dispersion(
        f_high_hz, eps_inf, delta_eps, f_p_hz
    )

    f_p_thz = f_p_hz * 1e-12
    f_zero_thz = f_zero_hz * 1e-12
    f0_thz = f0_hz * 1e-12

    fig, axes = figstyle.new_figure(
        width_in=11.4,
        height_in=4.2,
        nrows=1,
        ncols=2,
    )
    ax_a, ax_b = axes

    # Panel (a): n(f) and n_g(f)
    ax_a.axvspan(
        f_p_thz,
        f_zero_thz,
        color="#cbd5e1",
        alpha=0.55,
        label=rf"Stop band $[{f_p_thz:.0f}, {f_zero_thz:.1f}]\;\mathrm{{THz}}$",
    )
    ax_a.plot(
        f_low_hz * 1e-12,
        n_low,
        color=figstyle.OKABE_ITO[0],
        linestyle="-",
        linewidth=2.0,
        marker="none",
        label=r"Phase index $n(f)$",
    )
    ax_a.plot(
        f_high_hz * 1e-12,
        n_high,
        color=figstyle.OKABE_ITO[0],
        linestyle="-",
        linewidth=2.0,
        marker="none",
    )

    ax_a.plot(
        f_low_hz * 1e-12,
        ng_low,
        color=figstyle.OKABE_ITO[1],
        linestyle="--",
        linewidth=2.0,
        marker="none",
        label=r"Group index $n_g(f)$",
    )
    ax_a.plot(
        f_high_hz * 1e-12,
        ng_high,
        color=figstyle.OKABE_ITO[1],
        linestyle="--",
        linewidth=2.0,
        marker="none",
    )

    ax_a.axvline(
        f0_thz,
        color=figstyle.OKABE_ITO[2],
        linestyle=":",
        linewidth=1.7,
        label=rf"Pump $f_0 = {f0_thz:.0f}\;\mathrm{{THz}}$",
    )
    ax_a.plot(
        [f0_thz],
        [float(p["n_f0"])],
        linestyle="none",
        marker="o",
        markersize=5.8,
        color=figstyle.OKABE_ITO[0],
    )
    ax_a.plot(
        [f0_thz],
        [float(p["n_g"])],
        linestyle="none",
        marker="s",
        markersize=5.8,
        color=figstyle.OKABE_ITO[1],
    )
    ax_a.set_xlim(0.5 * f_p_thz, band_max_hz * 1e-12)
    ax_a.set_ylim(0.0, 8.4)
    ax_a.set_xlabel(r"Frequency $f$ [THz]")
    ax_a.set_ylabel(r"Refractive index $n, n_g$ [-]")
    ax_a.set_title("Controlled host: refractive index")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.22)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    # Panel (b): beta_2(f) in fs^2/mm (1 s^2/m = 1e27 fs^2/mm)
    b2_high_fs2_mm = b2_high * 1e27
    b2_disc_fs2_mm = float(p["beta2_s2_m"]) * 1e27

    ax_b.axhspan(
        -6.0e4,
        0.0,
        color=figstyle.OKABE_ITO[5],
        alpha=0.18,
        label=r"Anomalous GVD ($\beta_2 < 0$)",
    )
    ax_b.axhline(0.0, color=figstyle.INK, linewidth=0.9, linestyle=":")
    ax_b.plot(
        f_high_hz * 1e-12,
        b2_high_fs2_mm,
        color=figstyle.OKABE_ITO[0],
        linewidth=2.0,
        marker="none",
        label=r"Continuous $\beta_2(f)$",
    )
    ax_b.plot(
        [f0_thz],
        [b2_disc_fs2_mm],
        marker="D",
        markersize=6.5,
        linestyle="none",
        color=figstyle.OKABE_ITO[1],
        label=rf"Discrete FIT $\beta_2(f_0) = {b2_disc_fs2_mm:.0f}\;\mathrm{{fs^2/mm}}$",
    )
    ax_b.axvline(f0_thz, color=figstyle.OKABE_ITO[2], linestyle=":", linewidth=1.6)
    ax_b.set_xlim(f_zero_thz, band_max_hz * 1e-12)
    ax_b.set_ylim(-5.5e4, 0.5e4)
    ax_b.set_xlabel(r"Frequency $f$ [THz]")
    ax_b.set_ylabel(r"GVD $\beta_2$ [$\mathrm{fs^2/mm}$]")
    ax_b.set_title("Controlled host: GVD")
    ax_b.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    figstyle.spectrum_grid(ax_b)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.22)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def _extract_evo_params(meta: dict[str, Any]) -> dict[str, Any]:
    """Return the parameter sub-dictionary from an evolution JSON file."""
    if "params" in meta and isinstance(meta["params"], dict):
        return meta["params"]
    if "parameters" in meta and isinstance(meta["parameters"], dict):
        return meta["parameters"]
    return meta


def make_06_controlled_host_evolution_N1_T30(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 06: controlled-host ``N = 1, T0 = 30 fs`` spectral maps and shift.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if ``data/evolution/evolution_N1_T30.*`` is missing.
    """
    fig_name = "06_controlled_host_evolution_N1_T30.png"
    npz_path = data_dir / "evolution/evolution_N1_T30.npz"
    json_path = data_dir / "evolution/evolution_N1_T30.json"
    for pth in (npz_path, json_path):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    meta = _load_json(json_path)
    p = _extract_evo_params(meta)
    for req_key in ("L_D_m", "f0_hz"):
        if req_key not in p:
            print(f"SKIP {fig_name}: missing {req_key} in {json_path}")
            return None

    l_d_m = float(p["L_D_m"])
    f0_hz = float(p["f0_hz"])

    with np.load(npz_path) as npz:
        required_npz = [
            "M1__pass_distances_m",
            "M1__pass_df_thz",
            "M1__freqs_band_hz",
            "M1__pass_spectra_norm",
            "M0__pass_distances_m",
            "M0__pass_df_thz",
            "Gmap_mx__pass_distances_m",
            "Gmap_mx__pass_df_thz",
            "Gmap_mx__freqs_band_hz",
            "Gmap_mx__pass_spectra_norm",
            "Gmap_mx__z_curve_m",
            "Gmap_mx__df_curve_thz",
            "G0_mx__pass_distances_m",
            "G0_mx__pass_df_thz",
            "G0_mx__z_curve_m",
            "G0_mx__df_curve_thz",
        ]
        for k in required_npz:
            if k not in npz:
                print(f"SKIP {fig_name}: missing {k} in {npz_path}")
                return None

        m1_z_ld = np.asarray(npz["M1__pass_distances_m"], dtype=float) / l_d_m
        m1_df = np.asarray(npz["M1__pass_df_thz"], dtype=float)
        m1_f_off_thz = (
            np.asarray(npz["M1__freqs_band_hz"], dtype=float) - f0_hz
        ) * 1e-12
        m1_spec = np.asarray(npz["M1__pass_spectra_norm"], dtype=float)

        m0_z_ld = np.asarray(npz["M0__pass_distances_m"], dtype=float) / l_d_m
        m0_df = np.asarray(npz["M0__pass_df_thz"], dtype=float)

        g1_z_ld = np.asarray(npz["Gmap_mx__pass_distances_m"], dtype=float) / l_d_m
        g1_df = np.asarray(npz["Gmap_mx__pass_df_thz"], dtype=float)
        g1_f_off_thz = (
            np.asarray(npz["Gmap_mx__freqs_band_hz"], dtype=float) - f0_hz
        ) * 1e-12
        g1_spec = np.asarray(npz["Gmap_mx__pass_spectra_norm"], dtype=float)
        g1_zc_ld = np.asarray(npz["Gmap_mx__z_curve_m"], dtype=float) / l_d_m
        g1_dfc = np.asarray(npz["Gmap_mx__df_curve_thz"], dtype=float)

        g0_z_ld = np.asarray(npz["G0_mx__pass_distances_m"], dtype=float) / l_d_m
        g0_df = np.asarray(npz["G0_mx__pass_df_thz"], dtype=float)
        g0_zc_ld = np.asarray(npz["G0_mx__z_curve_m"], dtype=float) / l_d_m
        g0_dfc = np.asarray(npz["G0_mx__df_curve_thz"], dtype=float)

    z_rows_m1 = (
        np.concatenate(([0.0], m1_z_ld))
        if m1_spec.shape[0] == m1_z_ld.size + 1
        else m1_z_ld
    )
    z_rows_g1 = (
        np.concatenate(([0.0], g1_z_ld))
        if g1_spec.shape[0] == g1_z_ld.size + 1
        else g1_z_ld
    )

    floor_db = -30.0
    m1_db = np.clip(
        10.0 * np.log10(np.maximum(m1_spec, 10.0 ** (floor_db / 10.0))), floor_db, 0.0
    )
    g1_db = np.clip(
        10.0 * np.log10(np.maximum(g1_spec, 10.0 ** (floor_db / 10.0))), floor_db, 0.0
    )

    fig, axes = figstyle.new_figure(
        width_in=14.2,
        height_in=4.2,
        nrows=1,
        ncols=3,
    )
    ax_a, ax_b, ax_c = axes

    ax_a.pcolormesh(
        m1_f_off_thz,
        z_rows_m1,
        m1_db,
        cmap=figstyle.CMAP_INTENSITY,
        vmin=floor_db,
        vmax=0.0,
        shading="nearest",
    )
    ax_a.text(
        0.04,
        0.94,
        "sampled once per box transit",
        transform=ax_a.transAxes,
        fontsize=8.8,
        va="top",
        color=figstyle.INK,
    )
    ax_a.set_xlabel(r"$f - f_0$ [THz]")
    ax_a.set_ylabel(r"Distance $z / L_D$ [-]")
    ax_a.set_title(r"Controlled host: Maxwell $M_1$ [dB]")
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    im_b = ax_b.pcolormesh(
        g1_f_off_thz,
        z_rows_g1,
        g1_db,
        cmap=figstyle.CMAP_INTENSITY,
        vmin=floor_db,
        vmax=0.0,
        shading="nearest",
    )
    ax_b.set_xlim(ax_a.get_xlim())
    ax_b.set_ylim(ax_a.get_ylim())
    ax_b.set_xlabel(r"$f - f_0$ [THz]")
    ax_b.set_ylabel(r"Distance $z / L_D$ [-]")
    ax_b.set_title("Controlled host: GNLSE [dB]")
    fig.colorbar(im_b, ax=ax_b, label="Spectral intensity [dB]", pad=0.03)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    ax_c.plot(
        g1_zc_ld,
        g1_dfc,
        color=figstyle.OKABE_ITO[0],
        linewidth=1.9,
        marker="none",
        label=r"GNLSE $G_{\mathrm{map,mx}}$",
    )
    ax_c.plot(
        g1_z_ld,
        g1_df,
        linestyle="none",
        marker="s",
        markersize=4.5,
        color=figstyle.OKABE_ITO[0],
    )
    ax_c.plot(
        m1_z_ld,
        m1_df,
        linestyle="none",
        marker="o",
        markersize=5.2,
        color=figstyle.OKABE_ITO[1],
        label=r"Maxwell $M_1$",
    )
    ax_c.plot(
        g0_zc_ld,
        g0_dfc,
        color=figstyle.OKABE_ITO[2],
        linestyle="--",
        linewidth=1.7,
        marker="none",
        label=r"GNLSE $G_{0,\mathrm{mx}}$",
    )
    ax_c.plot(
        g0_z_ld,
        g0_df,
        linestyle="none",
        marker="D",
        markersize=4.2,
        color=figstyle.OKABE_ITO[2],
    )
    ax_c.plot(
        m0_z_ld,
        m0_df,
        linestyle="none",
        marker="^",
        markersize=5.2,
        color=figstyle.OKABE_ITO[4],
        label=r"Maxwell $M_0$",
    )
    ax_c.set_xlabel(r"Distance $z / L_D$ [-]")
    ax_c.set_ylabel(r"Centroid shift $\Delta f_c$ [THz]")
    ax_c.set_title(r"Controlled host: centroid shift")
    figstyle.spectrum_grid(ax_c)
    figstyle.place_legend_below(ax_c, ncol=2, y_offset=-0.22)
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.06)

    derived["evolution_N1_T30"] = {
        "source": "evolution/evolution_N1_T30.npz",
        "M1_final_df_thz": float(m1_df[-1]),
        "Gmap_mx_final_df_thz": float(g1_df[-1]),
        "M0_final_df_thz": float(m0_df[-1]),
        "G0_mx_final_df_thz": float(g0_df[-1]),
    }

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_07_controlled_host_fission_N2_N3(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 07: controlled-host compression and fission for ``N = 2`` and ``N = 3``.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if ``evolution_{N2,N3}_T60`` files are missing.
    """
    fig_name = "07_controlled_host_fission_N2_N3.png"
    n2_npz = data_dir / "evolution/evolution_N2_T60.npz"
    n2_json = data_dir / "evolution/evolution_N2_T60.json"
    n3_npz = data_dir / "evolution/evolution_N3_T60.npz"
    n3_json = data_dir / "evolution/evolution_N3_T60.json"
    for pth in (n2_npz, n2_json, n3_npz, n3_json):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    meta2 = _load_json(n2_json)
    meta3 = _load_json(n3_json)
    p2 = _extract_evo_params(meta2)
    p3 = _extract_evo_params(meta3)
    for req_key in ("L_D_m", "I0_w_m2", "f0_hz"):
        if req_key not in p2 or req_key not in p3:
            print(f"SKIP {fig_name}: missing {req_key} in {n2_json} or {n3_json}")
            return None

    ld2, i0_2 = float(p2["L_D_m"]), float(p2["I0_w_m2"])
    ld3, i0_3, f0_3 = float(p3["L_D_m"]), float(p3["I0_w_m2"]), float(p3["f0_hz"])

    with np.load(n2_npz) as npz2, np.load(n3_npz) as npz3:
        req2 = [
            "M1__pass_distances_m",
            "M1__pass_i_peak_w_m2",
            "Gmap_mx__z_curve_m",
            "Gmap_mx__ipk_curve_w_m2",
        ]
        req3 = [
            "M1__pass_distances_m",
            "M1__pass_i_peak_w_m2",
            "M1__freqs_band_hz",
            "M1__pass_spectra_norm",
            "Gmap_mx__z_curve_m",
            "Gmap_mx__ipk_curve_w_m2",
            "Gmap_mx__freqs_band_hz",
            "Gmap_mx__pass_spectra_norm",
            "Gmap_mx__pass_distances_m",
        ]
        for k in req2:
            if k not in npz2:
                print(f"SKIP {fig_name}: missing {k} in {n2_npz}")
                return None
        for k in req3:
            if k not in npz3:
                print(f"SKIP {fig_name}: missing {k} in {n3_npz}")
                return None

        z2_mx = np.asarray(npz2["M1__pass_distances_m"], dtype=float) / ld2
        ipk2_mx = np.asarray(npz2["M1__pass_i_peak_w_m2"], dtype=float) / i0_2
        z2_gn = np.asarray(npz2["Gmap_mx__z_curve_m"], dtype=float) / ld2
        ipk2_gn = np.asarray(npz2["Gmap_mx__ipk_curve_w_m2"], dtype=float) / i0_2

        z3_mx = np.asarray(npz3["M1__pass_distances_m"], dtype=float) / ld3
        ipk3_mx = np.asarray(npz3["M1__pass_i_peak_w_m2"], dtype=float) / i0_3
        z3_gn = np.asarray(npz3["Gmap_mx__z_curve_m"], dtype=float) / ld3
        ipk3_gn = np.asarray(npz3["Gmap_mx__ipk_curve_w_m2"], dtype=float) / i0_3

        f3_mx_thz = (np.asarray(npz3["M1__freqs_band_hz"], dtype=float) - f0_3) * 1e-12
        spec3_mx = np.asarray(npz3["M1__pass_spectra_norm"], dtype=float)
        f3_gn_thz = (
            np.asarray(npz3["Gmap_mx__freqs_band_hz"], dtype=float) - f0_3
        ) * 1e-12
        spec3_gn = np.asarray(npz3["Gmap_mx__pass_spectra_norm"], dtype=float)
        z3_gn_pass = np.asarray(npz3["Gmap_mx__pass_distances_m"], dtype=float) / ld3

    fig, axes = figstyle.new_figure(
        width_in=14.2,
        height_in=4.2,
        nrows=1,
        ncols=3,
    )
    ax_a, ax_b, ax_c = axes

    ax_a.plot(
        z2_gn,
        ipk2_gn,
        color=figstyle.OKABE_ITO[0],
        linewidth=1.9,
        marker="none",
        label=r"$N = 2$ GNLSE",
    )
    ax_a.plot(
        z2_mx,
        ipk2_mx,
        linestyle="none",
        marker="o",
        markersize=5.0,
        color=figstyle.OKABE_ITO[0],
        label=r"$N = 2$ Maxwell",
    )
    ax_a.plot(
        z3_gn,
        ipk3_gn,
        color=figstyle.OKABE_ITO[1],
        linestyle="--",
        linewidth=1.9,
        marker="none",
        label=r"$N = 3$ GNLSE",
    )
    ax_a.plot(
        z3_mx,
        ipk3_mx,
        linestyle="none",
        marker="s",
        markersize=5.0,
        color=figstyle.OKABE_ITO[1],
        label=r"$N = 3$ Maxwell",
    )
    ax_a.set_xlabel(r"Distance $z / L_D$ [-]")
    ax_a.set_ylabel(r"Peak intensity $I_{\mathrm{peak}} / I_0$ [-]")
    ax_a.set_title(r"Controlled host: compression & fission")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.22)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    floor_db = -30.0
    z_rows_mx = (
        np.concatenate(([0.0], z3_mx)) if spec3_mx.shape[0] == z3_mx.size + 1 else z3_mx
    )
    z_rows_gn = (
        np.concatenate(([0.0], z3_gn_pass))
        if spec3_gn.shape[0] == z3_gn_pass.size + 1
        else z3_gn_pass
    )
    db_mx = np.clip(
        10.0 * np.log10(np.maximum(spec3_mx, 10.0 ** (floor_db / 10.0))), floor_db, 0.0
    )
    db_gn = np.clip(
        10.0 * np.log10(np.maximum(spec3_gn, 10.0 ** (floor_db / 10.0))), floor_db, 0.0
    )

    ax_b.pcolormesh(
        f3_mx_thz,
        z_rows_mx,
        db_mx,
        cmap=figstyle.CMAP_INTENSITY,
        vmin=floor_db,
        vmax=0.0,
        shading="nearest",
    )
    ax_b.set_xlabel(r"$f - f_0$ [THz]")
    ax_b.set_ylabel(r"Distance $z / L_D$ [-]")
    ax_b.set_title(r"Controlled host: Maxwell $N = 3$ [dB]")
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    im_c = ax_c.pcolormesh(
        f3_gn_thz,
        z_rows_gn,
        db_gn,
        cmap=figstyle.CMAP_INTENSITY,
        vmin=floor_db,
        vmax=0.0,
        shading="nearest",
    )
    ax_c.set_xlim(ax_b.get_xlim())
    ax_c.set_ylim(ax_b.get_ylim())
    ax_c.set_xlabel(r"$f - f_0$ [THz]")
    ax_c.set_ylabel(r"Distance $z / L_D$ [-]")
    ax_c.set_title(r"Controlled host: GNLSE $N = 3$ [dB]")
    fig.colorbar(im_c, ax=ax_c, label="Spectral intensity [dB]", pad=0.03)
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.06)

    derived["compression_fission_N2_N3"] = {
        "sources": [
            "evolution/evolution_N2_T60.npz",
            "evolution/evolution_N3_T60.npz",
        ],
        "N2_max_ipk_over_I0_maxwell": float(np.max(ipk2_mx)),
        "N2_max_ipk_over_I0_gnlse": float(np.max(ipk2_gn)),
        "N3_max_ipk_over_I0_maxwell": float(np.max(ipk3_mx)),
        "N3_max_ipk_over_I0_gnlse": float(np.max(ipk3_gn)),
    }

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_08_controlled_host_temporal_N3(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 08: controlled-host co-moving temporal maps and profile for ``N = 3``.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if ``evolution_N3_T60`` files are missing.
    """
    fig_name = "08_controlled_host_temporal_N3.png"
    n3_npz = data_dir / "evolution/evolution_N3_T60.npz"
    n3_json = data_dir / "evolution/evolution_N3_T60.json"
    for pth in (n3_npz, n3_json):
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    meta3 = _load_json(n3_json)
    p3 = _extract_evo_params(meta3)
    for req_key in ("L_D_m", "vg_m_s", "I0_w_m2"):
        if req_key not in p3:
            print(f"SKIP {fig_name}: missing {req_key} in {n3_json}")
            return None

    ld3 = float(p3["L_D_m"])
    vg3 = float(p3["vg_m_s"])
    i0_3 = float(p3["I0_w_m2"])

    with np.load(n3_npz) as npz3:
        req = [
            "M1__pass_distances_m",
            "M1__pass_arrival_s",
            "M1__pass_t_rel_s",
            "M1__pass_intensity_w_m2",
            "Gmap_mx__pass_distances_m",
            "Gmap_mx__T_s",
            "Gmap_mx__pass_intensity_w_m2",
        ]
        for k in req:
            if k not in npz3:
                print(f"SKIP {fig_name}: missing {k} in {n3_npz}")
                return None

        z_mx_m = np.asarray(npz3["M1__pass_distances_m"], dtype=float)
        t_arr_s = np.asarray(npz3["M1__pass_arrival_s"], dtype=float)
        t_rel_s = np.asarray(npz3["M1__pass_t_rel_s"], dtype=float)
        inten_mx = np.asarray(npz3["M1__pass_intensity_w_m2"], dtype=float) / i0_3

        z_gn_m = np.asarray(npz3["Gmap_mx__pass_distances_m"], dtype=float)
        t_gn_s = np.asarray(npz3["Gmap_mx__T_s"], dtype=float)
        inten_gn = np.asarray(npz3["Gmap_mx__pass_intensity_w_m2"], dtype=float) / i0_3

    del t_arr_s, vg3
    delay_mx_fs = (
        t_rel_s if t_rel_s.ndim == 2 else np.tile(t_rel_s, (z_mx_m.size, 1))
    ) * 1e15
    t_gn_fs = t_gn_s * 1e15
    tw_fs = float(t_gn_fs[1] - t_gn_fs[0]) * t_gn_fs.size
    gn_rel = []
    for k in range(inten_gn.shape[0]):
        t_pk = t_gn_fs[int(np.argmax(inten_gn[k]))]
        rel = (t_gn_fs - t_pk + 0.5 * tw_fs) % tw_fs - 0.5 * tw_fs
        order = np.argsort(rel)
        gn_rel.append((rel[order], inten_gn[k][order]))

    z_mx_ld = z_mx_m / ld3
    z_gn_ld = z_gn_m / ld3

    t_min_fs = float(np.nanmin(delay_mx_fs))
    t_max_fs = float(np.nanmax(delay_mx_fs))
    delay_common_fs = np.linspace(t_min_fs, t_max_fs, delay_mx_fs.shape[1])
    inten_mx_grid = np.zeros((z_mx_ld.size, delay_common_fs.size), dtype=float)
    for k in range(z_mx_ld.size):
        inten_mx_grid[k] = np.interp(
            delay_common_fs, delay_mx_fs[k], inten_mx[k], left=0.0, right=0.0
        )
    inten_gn = np.array(
        [np.interp(delay_common_fs, r, v, left=0.0, right=0.0) for r, v in gn_rel]
    )
    t_gn_fs = delay_common_fs
    vmax_lin = float(max(np.nanmax(inten_mx_grid), np.nanmax(inten_gn)))

    fig, axes = figstyle.new_figure(
        width_in=14.2,
        height_in=4.2,
        nrows=1,
        ncols=3,
    )
    ax_a, ax_b, ax_c = axes

    ax_a.pcolormesh(
        delay_common_fs,
        z_mx_ld,
        inten_mx_grid,
        cmap=figstyle.CMAP_INTENSITY,
        vmin=0.0,
        vmax=vmax_lin,
        shading="nearest",
    )
    ax_a.set_xlim(t_min_fs, t_max_fs)
    ax_a.set_xlabel(r"Delay from pass peak [fs]")
    ax_a.set_ylabel(r"Distance $z / L_D$ [-]")
    ax_a.set_title(r"Controlled host: Maxwell $N = 3$ [$I / I_0$]")
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    im_b = ax_b.pcolormesh(
        t_gn_fs,
        z_gn_ld,
        inten_gn,
        cmap=figstyle.CMAP_INTENSITY,
        vmin=0.0,
        vmax=vmax_lin,
        shading="nearest",
    )
    ax_b.set_xlim(t_min_fs, t_max_fs)
    ax_b.set_ylim(ax_a.get_ylim())
    ax_b.set_xlabel(r"Delay from pass peak [fs]")
    ax_b.set_ylabel(r"Distance $z / L_D$ [-]")
    ax_b.set_title(r"Controlled host: GNLSE $N = 3$ [$I / I_0$]")
    fig.colorbar(im_b, ax=ax_b, label=r"Normalized intensity $I / I_0$ [-]", pad=0.03)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    ax_c.plot(
        t_gn_fs,
        inten_gn[-1],
        color=figstyle.OKABE_ITO[0],
        linewidth=1.9,
        marker="none",
        label=r"GNLSE $G_{\mathrm{map,mx}}$",
    )
    ax_c.plot(
        delay_mx_fs[-1],
        inten_mx[-1],
        color=figstyle.OKABE_ITO[1],
        linestyle="--",
        linewidth=1.8,
        marker="none",
        label=r"Maxwell $M_1$",
    )
    ax_c.set_xlim(t_min_fs, t_max_fs)
    ax_c.set_xlabel(r"Delay from pass peak [fs]")
    ax_c.set_ylabel(r"Final-pass $I / I_0$ [-]")
    ax_c.set_title(r"Controlled host: final-pass profile")
    figstyle.spectrum_grid(ax_c)
    figstyle.place_legend_below(ax_c, ncol=2, y_offset=-0.22)
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.06)

    derived["temporal_evolution_N3"] = {
        "source": "evolution/evolution_N3_T60.npz",
        "final_pass_peak_over_I0_maxwell": float(np.max(inten_mx[-1])),
        "final_pass_peak_over_I0_gnlse": float(np.max(inten_gn[-1])),
    }

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_09_ssfs_rate_vs_T0(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 09: controlled-host SSFS traces, ``T0^-4`` scaling, and scale ``s``.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input files are missing.
    """
    fig_name = "09_ssfs_rate_vs_T0.png"
    traces_path = data_dir / "study/maxwell_fast_traces.json"
    map_path = data_dir / "study/mapping_check.json"
    req_paths = [
        traces_path,
        map_path,
        *[data_dir / f for f in BATCH_FAST_FILES.values()],
        *[data_dir / f"study/launch_T0_{t}fs.json" for t in ("15", "30", "60")],
        *[data_dir / f"study/gnl_T{t}_bl.json" for t in ("15", "30", "60")],
        *[data_dir / f"study/gnl_T{t}.json" for t in ("15", "30", "60")],
    ]
    for pth in req_paths:
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    traces = _load_json(traces_path)
    mcheck = _load_json(map_path)

    t0_keys = ("15", "30", "60")
    t0_vals_fs = np.zeros(len(t0_keys), dtype=float)
    rates_mx = np.zeros(len(t0_keys), dtype=float)
    rates_map = np.zeros(len(t0_keys), dtype=float)
    rates_w1 = np.zeros(len(t0_keys), dtype=float)

    s_w1 = np.zeros(len(t0_keys), dtype=float)
    s_map = np.zeros(len(t0_keys), dtype=float)
    s_map_mx = np.zeros(len(t0_keys), dtype=float)
    s_lin = np.zeros(len(t0_keys), dtype=float)
    s_eig = np.zeros(len(t0_keys), dtype=float)
    s_eig_q = np.zeros(len(t0_keys), dtype=float)
    s_gnl1 = np.zeros(len(t0_keys), dtype=float)
    s_gnl1_q = np.zeros(len(t0_keys), dtype=float)

    z_ld_by_t0: dict[str, np.ndarray] = {}
    y_mx_by_t0: dict[str, np.ndarray] = {}
    x_map_by_t0: dict[str, np.ndarray] = {}

    for idx, tk in enumerate(t0_keys):
        b_sum = _load_json(data_dir / BATCH_FAST_FILES[tk])
        p = _first_case(b_sum)["parameters"]
        t0_vals_fs[idx] = float(p["T0_fs"])
        l_d_m = float(p["L_D_m"])

        tr = traces[tk]
        z_m = np.asarray(tr["z_um"], dtype=float) * 1e-6
        z_ld_by_t0[tk] = z_m / l_d_m

        y_mx = np.asarray(tr["M1_thz"], dtype=float) - np.asarray(
            tr["M0_thz"], dtype=float
        )
        x_w1 = np.asarray(tr["G_G1_thz"], dtype=float) - np.asarray(
            tr["G_G0_thz"], dtype=float
        )

        mc = mcheck["pass_df_thz"][f"T0_{tk}fs"]
        x_map = np.asarray(mc["Gmap"], dtype=float) - np.asarray(mc["G0"], dtype=float)
        x_map_mx = np.asarray(mc["Gmap_mx"], dtype=float) - np.asarray(
            mc["G0_mx"], dtype=float
        )

        y_mx_by_t0[tk] = y_mx
        x_map_by_t0[tk] = x_map

        rates_mx[idx] = _ssfs_rate_thz_per_mm(z_m, y_mx)
        rates_map[idx] = _ssfs_rate_thz_per_mm(z_m, x_map)
        rates_w1[idx] = _ssfs_rate_thz_per_mm(z_m, x_w1)

        s_w1[idx] = _ssfs_scale_through_origin(x_w1, y_mx)
        s_map[idx] = _ssfs_scale_through_origin(x_map, y_mx)
        s_map_mx[idx] = _ssfs_scale_through_origin(x_map_mx, y_mx)

        lch = _load_json(data_dir / f"study/launch_T0_{tk}fs.json")
        y_lin = np.asarray(
            lch["maxwell"]["M1_spectral"]["pass_df_thz"], dtype=float
        ) - np.asarray(lch["maxwell"]["M0_spectral"]["pass_df_thz"], dtype=float)
        x_lin = np.asarray(
            lch["gnlse_unseeded"]["Gmap_mx"]["pass_df_thz"], dtype=float
        ) - np.asarray(lch["gnlse_unseeded"]["G0_mx"]["pass_df_thz"], dtype=float)
        s_lin[idx] = _ssfs_scale_through_origin(x_lin, y_lin)

        gbl = _load_json(data_dir / f"study/gnl_T{tk}_bl.json")
        s_eig[idx] = float(gbl["launches"]["eig"]["compare"]["s_mx"])
        s_eig_q[idx] = float(gbl["launches"]["eig"]["compare"]["s_mx_q"])

        gnl = _load_json(data_dir / f"study/gnl_T{tk}.json")
        s_gnl1[idx] = float(gnl["launches"]["gnl1"]["compare"]["s_mx"])
        s_gnl1_q[idx] = float(gnl["launches"]["gnl1"]["compare"]["s_mx_q"])

    derived["ssfs_rates_and_scales"] = {
        "sources": [
            "study/maxwell_fast_traces.json",
            "study/mapping_check.json",
            "study/launch_T0_15fs.json",
            "study/launch_T0_30fs.json",
            "study/launch_T0_60fs.json",
            "study/gnl_T15_bl.json",
            "study/gnl_T30_bl.json",
            "study/gnl_T60_bl.json",
            "study/gnl_T15.json",
            "study/gnl_T30.json",
            "study/gnl_T60.json",
        ],
        "T0_fs": t0_vals_fs.tolist(),
        "rate_maxwell_THz_per_mm": rates_mx.tolist(),
        "rate_mapped_gnlse_THz_per_mm": rates_map.tolist(),
        "rate_w1_gnlse_THz_per_mm": rates_w1.tolist(),
        "s_vs_w1_gnlse": s_w1.tolist(),
        "s_vs_mapped_gnlse_shock": s_map.tolist(),
        "s_vs_mapped_maxwell1d_snapshot": s_map_mx.tolist(),
        "s_linear_spectral_vs_mapped_maxwell1d": s_lin.tolist(),
        "s_matched_eig_vs_mapped_maxwell1d": s_eig.tolist(),
        "s_matched_eig_quintic": s_eig_q.tolist(),
        "s_gnl1_vs_mapped_maxwell1d": s_gnl1.tolist(),
        "s_gnl1_quintic": s_gnl1_q.tolist(),
    }

    fig, axes = figstyle.new_figure(
        width_in=14.2,
        height_in=4.3,
        nrows=1,
        ncols=3,
    )
    ax_a, ax_b, ax_c = axes

    # Panel (a): Baseline-subtracted shift vs z/L_D
    for idx, tk in enumerate(t0_keys):
        col = figstyle.OKABE_ITO[idx]
        mk = figstyle.MARKERS[idx]
        t_val = t0_vals_fs[idx]
        ax_a.plot(
            z_ld_by_t0[tk],
            x_map_by_t0[tk],
            color=col,
            linestyle="-",
            linewidth=1.8,
            marker="none",
            label=rf"$T_0 = {t_val:.0f}\;\mathrm{{fs}}$ GNLSE",
        )
        ax_a.plot(
            z_ld_by_t0[tk],
            y_mx_by_t0[tk],
            color=col,
            linestyle="none",
            marker=mk,
            markersize=5.2,
            label=rf"$T_0 = {t_val:.0f}\;\mathrm{{fs}}$ Maxwell",
        )
    ax_a.set_xlabel(r"Distance $z / L_D$ [-]")
    ax_a.set_ylabel(r"Shift $\Delta f_c - \Delta f_{c,0}$ [THz]")
    ax_a.set_title(r"Controlled host: baseline-subtracted SSFS")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    # Panel (b): SSFS rate vs T0 on log-log axes with T0^-4 guide
    t_guide = np.geomspace(t0_vals_fs[0] * 0.9, t0_vals_fs[-1] * 1.1, 100)
    rate_guide = rates_map[-1] * (t_guide / t0_vals_fs[-1]) ** (-4)

    ax_b.loglog(
        t_guide,
        rate_guide,
        color=figstyle.INK,
        linestyle=":",
        linewidth=1.6,
        marker="none",
        label=r"$T_0^{-4}$ guide",
    )
    ax_b.loglog(
        t0_vals_fs,
        rates_w1,
        **figstyle.series_style(3, lw=1.8, ms=5.5),
        label=r"GNLSE ($w = 1$)",
    )
    ax_b.loglog(
        t0_vals_fs,
        rates_map,
        **figstyle.series_style(0, lw=1.8, ms=5.5),
        label=r"Mapped GNLSE",
    )
    ax_b.loglog(
        t0_vals_fs,
        rates_mx,
        **figstyle.series_style(1, with_line=False, ms=6.2),
        label=r"Maxwell ($M_1 - M_0$)",
    )
    ax_b.set_xticks(t0_vals_fs)
    ax_b.xaxis.set_major_formatter(ScalarFormatter())
    ax_b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_b.set_xlabel(r"Pulse duration $T_0$ [fs]")
    ax_b.set_ylabel(r"SSFS rate [THz/mm]")
    ax_b.set_title(r"Controlled host: rate scaling ($\propto T_0^{-4}$)")
    figstyle.spectrum_grid(ax_b)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    # Panel (c): SSFS scale s vs T0
    ax_c.axhspan(
        0.98, 1.02, color=figstyle.OKABE_ITO[2], alpha=0.16, label=r"$s = 1 \pm 2\%$"
    )
    ax_c.axhline(1.0, color=figstyle.INK, linestyle=":", linewidth=1.1)

    series_c = [
        (s_w1, "vs $w=1$ GNLSE"),
        (s_map, "vs mapped (shock)"),
        (s_map_mx, "vs mapped+mx1d (snap)"),
        (s_lin, "linear spectral launch"),
        (s_eig, "matched launch (eig)"),
        (s_eig_q, "matched (eig) + quintic"),
    ]
    for idx, (arr, lbl) in enumerate(series_c):
        ax_c.plot(
            t0_vals_fs, arr, **figstyle.series_style(idx, lw=1.7, ms=5.0), label=lbl
        )

    ax_c.set_xticks(t0_vals_fs)
    ax_c.set_xlim(11.0, 64.0)
    ax_c.set_ylim(0.50, 1.06)
    ax_c.set_xlabel(r"Pulse duration $T_0$ [fs]")
    ax_c.set_ylabel(r"SSFS scale $s$ [-]")
    ax_c.set_title(r"Controlled host: Maxwell / GNLSE scale $s$")
    figstyle.spectrum_grid(ax_c)
    figstyle.place_legend_below(ax_c, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_10_error_budget_15fs(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 10: controlled-host SSFS error budget, Kerr gap, and THG scaling.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required study JSON files are missing.
    """
    fig_name = "10_error_budget_15fs.png"
    shift_path = data_dir / "study/soliton_shift_check.json"
    kerr_ks0_files = [
        "study/kerr_a0.0001_ks0.json",
        "study/kerr_a0.25_ks0.json",
        "study/kerr_a0.5_ks0.json",
        "study/kerr_a1_ks0.json",
        "study/kerr_a1.5_ks0.json",
    ]
    kerr_ks1_files = [
        "study/kerr_a0.25_ks1.json",
        "study/kerr_a0.5_ks1.json",
        "study/kerr_a1_ks1.json",
        "study/kerr_a1.5_ks1.json",
    ]
    req_paths = [
        shift_path,
        *[data_dir / f"study/launch_T0_{t}fs.json" for t in ("15", "30", "60")],
        *[data_dir / f"study/gnl_T{t}_bl.json" for t in ("15", "30", "60")],
        *[data_dir / f"study/gnl_T{t}.json" for t in ("15", "30", "60")],
        *[data_dir / f for f in kerr_ks0_files],
        *[data_dir / f for f in kerr_ks1_files],
    ]
    for pth in req_paths:
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    t0_keys = ("15", "30", "60")
    s_lin = np.zeros(len(t0_keys), dtype=float)
    s_eig = np.zeros(len(t0_keys), dtype=float)
    s_eig_q = np.zeros(len(t0_keys), dtype=float)
    s_gnl1 = np.zeros(len(t0_keys), dtype=float)
    t0_labels = []

    for idx, tk in enumerate(t0_keys):
        lch = _load_json(data_dir / f"study/launch_T0_{tk}fs.json")
        t0_labels.append(f"{float(lch['t0_fs']):.0f} fs")
        y_lin = np.asarray(
            lch["maxwell"]["M1_spectral"]["pass_df_thz"], dtype=float
        ) - np.asarray(lch["maxwell"]["M0_spectral"]["pass_df_thz"], dtype=float)
        x_lin = np.asarray(
            lch["gnlse_unseeded"]["Gmap_mx"]["pass_df_thz"], dtype=float
        ) - np.asarray(lch["gnlse_unseeded"]["G0_mx"]["pass_df_thz"], dtype=float)
        s_lin[idx] = _ssfs_scale_through_origin(x_lin, y_lin)

        gbl = _load_json(data_dir / f"study/gnl_T{tk}_bl.json")
        s_eig[idx] = float(gbl["launches"]["eig"]["compare"]["s_mx"])
        s_eig_q[idx] = float(gbl["launches"]["eig"]["compare"]["s_mx_q"])

        gnl = _load_json(data_dir / f"study/gnl_T{tk}.json")
        s_gnl1[idx] = float(gnl["launches"]["gnl1"]["compare"]["s_mx"])

    c_launch = s_eig - s_lin
    c_thg = s_eig_q - s_eig
    c_resid = 1.0 - s_eig_q
    c_gnl1 = s_gnl1 - s_lin

    shift_chk = _load_json(shift_path)

    def _read_kerr_series(rel_list: list[str]) -> dict[str, np.ndarray]:
        a_list, pk_list, bl_list, th_list, pred_list = [], [], [], [], []
        for rf in rel_list:
            kd = _load_json(data_dir / rf)
            a_list.append(float(kd["params"]["amp_scale"]))
            cmp_block = kd["compare"]
            if "peak_gap" in cmp_block:
                pk_val = float(cmp_block["peak_gap"]["G0_mx"])
            else:
                pk_val = float(cmp_block["peak_rel"]["G0_mx"][0])
            if "bl_gap" in cmp_block:
                bl_val = float(cmp_block["bl_gap"]["G0_mx"])
            else:
                m0_bl = float(kd["maxwell"]["M0"]["i_peak_bandlimited"])
                g0_p1 = float(kd["pass_i_peak_w_m2"]["G0_mx"][0])
                bl_val = (m0_bl - g0_p1) / g0_p1
            pk_list.append(pk_val)
            bl_list.append(bl_val)
            th_list.append(float(kd["maxwell"]["M0"]["th_fraction"]))
            pred_list.append(float(kd["derived"]["f_th_pred_disc"]))
        return {
            "a": np.asarray(a_list, dtype=float),
            "peak_gap": np.asarray(pk_list, dtype=float),
            "bl_gap": np.asarray(bl_list, dtype=float),
            "th_fraction": np.asarray(th_list, dtype=float),
            "f_th_pred_disc": np.asarray(pred_list, dtype=float),
        }

    ks0 = _read_kerr_series(kerr_ks0_files)
    ks1 = _read_kerr_series(kerr_ks1_files)

    derived["error_budget_and_kerr"] = {
        "sources": [
            "study/launch_T0_15fs.json",
            "study/launch_T0_30fs.json",
            "study/launch_T0_60fs.json",
            "study/gnl_T15_bl.json",
            "study/gnl_T30_bl.json",
            "study/gnl_T60_bl.json",
            "study/gnl_T15.json",
            "study/gnl_T30.json",
            "study/gnl_T60.json",
            "study/soliton_shift_check.json",
            *kerr_ks0_files,
            *kerr_ks1_files,
        ],
        "budget_by_T0": {
            tk: {
                "s_lin": float(s_lin[i]),
                "s_eig": float(s_eig[i]),
                "s_eig_q": float(s_eig_q[i]),
                "s_gnl1": float(s_gnl1[i]),
                "launch_contrib": float(c_launch[i]),
                "cascaded_thg_contrib": float(c_thg[i]),
                "residual_propagation": float(c_resid[i]),
                "total_deficit_1_minus_s_lin": float(1.0 - s_lin[i]),
            }
            for i, tk in enumerate(t0_keys)
        },
        "soliton_shift_check": shift_chk,
        "kerr_ks0": {k: v.tolist() for k, v in ks0.items()},
        "kerr_ks1": {k: v.tolist() for k, v in ks1.items()},
    }

    fig, axes = figstyle.new_figure(
        width_in=14.2,
        height_in=4.3,
        nrows=1,
        ncols=3,
    )
    ax_a, ax_b, ax_c = axes

    # Panel (a): Stacked horizontal bars per T0
    y_pos = np.arange(len(t0_keys), dtype=float)
    bar_h = 0.52
    ax_a.barh(
        y_pos,
        c_launch,
        height=bar_h,
        color=figstyle.OKABE_ITO[0],
        label=r"Launch ($s_{\mathrm{eig}} - s_{\mathrm{lin}}$)",
    )
    ax_a.barh(
        y_pos,
        c_thg,
        left=c_launch,
        height=bar_h,
        color=figstyle.OKABE_ITO[1],
        label=r"Cascaded THG ($s_{\mathrm{eig,q}} - s_{\mathrm{eig}}$)",
    )
    left_resid = np.where(c_resid >= 0.0, c_launch + c_thg, 0.0)
    ax_a.barh(
        y_pos,
        c_resid,
        left=left_resid,
        height=bar_h,
        color=figstyle.OKABE_ITO[2],
        label=r"Residual ($1 - s_{\mathrm{eig,q}}$)",
    )
    ax_a.plot(
        c_gnl1,
        y_pos,
        linestyle="none",
        marker="D",
        markersize=5.8,
        color=figstyle.INK,
        label=r"$\mathrm{gnl1}$ launch ($s_{\mathrm{gnl1}} - s_{\mathrm{lin}}$)",
        zorder=5,
    )
    ax_a.axvline(0.0, color=figstyle.INK, linewidth=0.8)

    for i in range(len(t0_keys)):
        x_end = float(
            max(c_launch[i] + c_thg[i] + max(c_resid[i], 0.0), c_launch[i] + c_thg[i])
        )
        ax_a.text(
            x_end + 0.003,
            y_pos[i],
            f"s_lin={s_lin[i]:.3f}, s_q={s_eig_q[i]:.3f}",
            va="center",
            ha="left",
            fontsize=8.8,
            color=figstyle.INK,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(t0_labels)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.015, 0.175)
    ax_a.set_xlabel(r"Deficit contribution $\Delta s$ [-]")
    ax_a.set_title(r"Controlled host: error budget ($1 - s_{\mathrm{lin}}$)")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    # Panel (b): Hilbert peak gap vs amplitude a & soliton launch centroid shift check
    ax_b.axhline(0.0, color=figstyle.INK, linestyle=":", linewidth=0.9)
    ax_b.plot(
        ks0["a"],
        ks0["peak_gap"] * 100.0,
        **figstyle.series_style(0, lw=1.8, ms=5.2),
        label=r"Hilbert gap ($k_s = 0$, linear)",
    )
    ax_b.plot(
        ks1["a"],
        ks1["peak_gap"] * 100.0,
        **figstyle.series_style(1, lw=1.8, ms=5.2),
        label=r"Hilbert gap ($k_s = 1$, soliton)",
    )
    ax_b.plot(
        ks0["a"],
        ks0["bl_gap"] * 100.0,
        **figstyle.series_style(2, lw=1.6, ms=4.6),
        label=r"Band-limited gap ($k_s = 0$)",
    )

    t15_chk = shift_chk["T15"]
    t30_chk = shift_chk["T30"]
    shift_txt = (
        f"Kerr launch shift (pred vs meas):\n"
        f"15 fs: {t15_chk['pred_vg_kshift_over_2pi_thz']:.3f} vs "
        f"{t15_chk['meas_dfc_change_pass1_thz']:.3f} THz (ratio {t15_chk['ratio']:.3f})\n"
        f"30 fs: {t30_chk['pred_vg_kshift_over_2pi_thz']:.3f} vs "
        f"{t30_chk['meas_dfc_change_pass1_thz']:.3f} THz (ratio {t30_chk['ratio']:.3f})"
    )
    ax_b.text(
        0.03,
        0.92,
        shift_txt,
        transform=ax_b.transAxes,
        fontsize=8.4,
        va="top",
        ha="left",
        color=figstyle.INK,
    )
    ax_b.set_xlim(-0.05, 1.60)
    ax_b.set_ylim(-13.0, 7.2)
    ax_b.set_yticks([-10.0, -5.0, 0.0, 5.0])
    ax_b.set_xlabel(r"Amplitude scale $a = I / I_0$ [-]")
    ax_b.set_ylabel(r"Pass-1 peak gap [%]")
    ax_b.set_title(r"Controlled host: Kerr launch gap ($15\;\mathrm{fs}$)")
    figstyle.spectrum_grid(ax_b)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    # Panel (c): Measured vs predicted third-harmonic energy fraction vs a (log-log)
    ax_c.loglog(
        ks0["a"],
        ks0["f_th_pred_disc"],
        color=figstyle.INK,
        linestyle="--",
        linewidth=1.8,
        marker="D",
        markersize=4.8,
        label=r"Predicted locked TH ($\frac{8}{15}r_3^2 \propto a^2$)",
    )
    ax_c.loglog(
        ks0["a"],
        ks0["th_fraction"],
        **figstyle.series_style(0, lw=1.8, ms=5.2),
        label=r"Measured $M_0$ ($k_s = 0$)",
    )
    ax_c.loglog(
        ks1["a"],
        ks1["th_fraction"],
        **figstyle.series_style(1, lw=1.8, ms=5.2),
        label=r"Measured $M_0$ ($k_s = 1$)",
    )
    ax_c.set_xlabel(r"Amplitude scale $a = I / I_0$ [-]")
    ax_c.set_ylabel(r"Third-harmonic fraction $U_{3\omega} / U_{\mathrm{tot}}$ [-]")
    ax_c.set_title(r"Controlled host: locked THG fraction")
    figstyle.spectrum_grid(ax_c)
    figstyle.place_legend_below(ax_c, ncol=1, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_c, "(c)", x=-0.12, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_11_lattice_exactness_and_bfme(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 11: Yee lattice Green-function exactness and BFME SSFS scale.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required study files are missing.
    """
    fig_name = "11_lattice_exactness_and_bfme.png"
    lat_rel = "study/lattice_full.json"
    lat_path = data_dir / lat_rel
    t0_keys = ("15", "30", "60")
    fwd_rels = [
        f"study/{mdir}/fwd_T{tk}_{lch}.json"
        for mdir in ("fwd", "bfme")
        for tk in t0_keys
        for lch in ("eig", "gnl1")
    ]
    for rel_p in (lat_rel, *fwd_rels):
        pth = data_dir / rel_p
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    lat = _load_json(lat_path)
    variant_specs = [
        ("rel_err_exact", "exact lattice Green function", figstyle.OKABE_ITO[2]),
        ("rel_err_lagged", "P_NL one step lagged", figstyle.OKABE_ITO[0]),
        ("rel_err_continuous", "continuum Green function", figstyle.OKABE_ITO[1]),
        ("rel_err_eps_inf_norm", "ε∞ χ3 normalisation", figstyle.OKABE_ITO[3]),
        ("rel_err_fwd_only", "forward-only locked TH", figstyle.OKABE_ITO[4]),
        ("rel_err_raman_weight_1", "Raman weight 1 (not 2/3)", figstyle.OKABE_ITO[5]),
        ("rel_err_no_three_quarters", "no 3/4", figstyle.OKABE_ITO[6]),
    ]

    selected_rows: list[tuple[str, dict[str, Any]]] = []
    for row in lat["summary"]:
        if row["test"] == "thg" and row["host"] is True:
            selected_rows.append(("THG", row))
        elif (
            row["test"] == "spm"
            and row["host"] is True
            and abs(float(row["chi3A2"]) - 1e-4) < 1e-12
        ):
            f_r_val = float(row["f_R"])
            selected_rows.append((f"SPM (f_R = {f_r_val:g})", row))

    # Load FME/BFME s(M/U) vs T0
    t0_vals_fs = np.zeros(len(t0_keys), dtype=float)
    s_curves: dict[tuple[str, str, str], np.ndarray] = {}
    for mdir in ("fwd", "bfme"):
        for lch in ("eig", "gnl1"):
            for cpl in ("yee", "cont"):
                s_curves[(mdir, lch, cpl)] = np.zeros(len(t0_keys), dtype=float)
            for idx, tk in enumerate(t0_keys):
                d_f = _load_json(data_dir / f"study/{mdir}/fwd_T{tk}_{lch}.json")
                t0_vals_fs[idx] = float(d_f["settings"]["t0_fs"])
                for cpl in ("yee", "cont"):
                    s_curves[(mdir, lch, cpl)][idx] = float(
                        d_f["compare"][cpl]["s_M_vs_U"]
                    )

    derived["lattice_exactness_and_bfme"] = {
        "sources": [lat_rel, *fwd_rels],
        "t0_fs": t0_vals_fs.tolist(),
        "s_M_vs_U": {
            f"{mdir}_{lch}_{cpl}": arr.tolist()
            for (mdir, lch, cpl), arr in s_curves.items()
        },
    }

    fig, axes = figstyle.new_figure(
        width_in=13.2,
        height_in=4.8,
        nrows=1,
        ncols=2,
        gridspec_kw={"width_ratios": [1.3, 1.0]},
    )
    ax_a, ax_b = axes

    # Panel (a): Log-scale horizontal bar chart of relative error
    floor_err = 1e-12
    y_cursor = 0.0
    group_ticks = []
    group_labels = []
    seen_labels: set[str] = set()

    for grp_lbl, row in selected_rows:
        ex_val = float(row["rel_err_exact"])
        row_bars: list[tuple[str, str, str, float]] = [
            (
                "rel_err_exact",
                "exact lattice Green function",
                figstyle.OKABE_ITO[2],
                ex_val,
            )
        ]
        for v_key, v_lbl, v_col in variant_specs[1:]:
            raw_v = row.get(v_key)
            if raw_v is None:
                continue
            f_v = float(raw_v)
            if abs(f_v - ex_val) <= 1e-12:
                continue
            row_bars.append((v_key, v_lbl, v_col, f_v))

        n_b = len(row_bars)
        y_positions = y_cursor + np.arange(n_b, dtype=float) * 0.72
        group_ticks.append(float(np.mean(y_positions)))
        group_labels.append(grp_lbl)

        for yp, (v_key, v_lbl, v_col, v_val) in zip(y_positions, row_bars):
            plot_val = max(v_val, floor_err)
            lbl = v_lbl if v_lbl not in seen_labels else None
            seen_labels.add(v_lbl)
            ax_a.barh(
                yp,
                plot_val,
                height=0.58,
                color=v_col,
                edgecolor=figstyle.PAPER,
                linewidth=0.4,
                label=lbl,
            )
            if v_key == "rel_err_exact":
                ax_a.text(
                    plot_val * 1.4,
                    yp,
                    "< fit noise",
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    fontweight="bold",
                    color=figstyle.INK,
                )

        y_cursor = float(y_positions[-1]) + 1.35

    ax_a.set_xscale("log")
    ax_a.set_xlim(floor_err, 3.0)
    ax_a.set_yticks(group_ticks)
    ax_a.set_yticklabels(group_labels)
    ax_a.invert_yaxis()
    ax_a.set_xlabel(r"Relative error vs exact lattice test [-]")
    ax_a.set_title("Lattice Green-function exactness")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.20, fontsize=8.4)
    figstyle.panel_label(ax_a, "(a)", x=-0.12, y=1.06)

    # Panel (b): Raman-shift scale s(M/U) vs T0 for FME and BFME
    ax_b.axhspan(
        0.98,
        1.02,
        color=figstyle.OKABE_ITO[2],
        alpha=0.16,
        label=r"$s = 1 \pm 2\;\%$",
    )
    ax_b.axhline(1.0, color=figstyle.INK, linestyle=":", linewidth=1.1)

    curve_styles = [
        ("bfme", "eig", "yee", figstyle.OKABE_ITO[0], "-", "o", True, "BFME yee (eig)"),
        (
            "bfme",
            "gnl1",
            "yee",
            figstyle.OKABE_ITO[0],
            "-",
            "o",
            False,
            "BFME yee (gnl1)",
        ),
        (
            "bfme",
            "eig",
            "cont",
            figstyle.OKABE_ITO[5],
            "-",
            "s",
            True,
            "BFME cont (eig)",
        ),
        (
            "bfme",
            "gnl1",
            "cont",
            figstyle.OKABE_ITO[5],
            "-",
            "s",
            False,
            "BFME cont (gnl1)",
        ),
        ("fwd", "eig", "yee", figstyle.OKABE_ITO[1], "--", "^", True, "FME yee (eig)"),
        (
            "fwd",
            "gnl1",
            "yee",
            figstyle.OKABE_ITO[1],
            "--",
            "^",
            False,
            "FME yee (gnl1)",
        ),
        (
            "fwd",
            "eig",
            "cont",
            figstyle.OKABE_ITO[3],
            "--",
            "D",
            True,
            "FME cont (eig)",
        ),
        (
            "fwd",
            "gnl1",
            "cont",
            figstyle.OKABE_ITO[3],
            "--",
            "D",
            False,
            "FME cont (gnl1)",
        ),
    ]
    for mdir, lch, cpl, col, ls, mk, filled, lbl in curve_styles:
        ax_b.plot(
            t0_vals_fs,
            s_curves[(mdir, lch, cpl)],
            color=col,
            linestyle=ls,
            linewidth=1.7,
            marker=mk,
            markersize=5.6,
            markerfacecolor=col if filled else "none",
            markeredgewidth=1.4,
            label=lbl,
        )

    ax_b.set_xscale("log")
    ax_b.set_xticks(t0_vals_fs)
    ax_b.xaxis.set_major_formatter(ScalarFormatter())
    ax_b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_b.set_xlim(13.0, 68.0)
    ax_b.set_ylim(0.945, 1.028)
    ax_b.set_xlabel(r"Pulse duration $T_0$ [fs]")
    ax_b.set_ylabel(r"Raman-shift scale $s(M / U)$ [-]")
    ax_b.set_title("Field-resolved forward models vs Maxwell")
    figstyle.spectrum_grid(ax_b)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.20, fontsize=8.2)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_12_diamond_model_ladder(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 12: diamond model ladder waterfall and dispersive-wave peak.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required input data is missing.
    """
    fig_name = "12_diamond_model_ladder.png"
    cmp_rel = "diamond/prod_comparison_metrics.json"
    cmp_path = data_dir / cmp_rel
    if not cmp_path.exists():
        print(f"SKIP {fig_name}: missing {cmp_path}")
        return None

    m_metrics = _load_json(cmp_path)
    t3 = m_metrics["tables"]["prod_dz25_melchert_z3"]["3mm"]

    model_keys = ["gnlse_std", "gnlse_mx1d", "fme", "bfme", "bfme_fcut4", "maxwell"]
    sol_nm = [float(t3[k]["soliton_centre_nm"]) for k in model_keys]
    dw_nm = [float(t3[k]["dw_peak_nm"]) for k in model_keys]
    z_mm = float(t3["maxwell"]["z_mm"])

    step_names = [
        "shock 1 → p(Ω)",
        "envelope → real field (FME)",
        "+ locked backward (BFME)",
        "+ forward THG",
        "residual → Maxwell FIT",
    ]
    step_vals = [sol_nm[i + 1] - sol_nm[i] for i in range(len(step_names))]
    steps_dict = {
        name: float(val) for name, val in zip(step_names, step_vals, strict=True)
    }

    derived["diamond_ladder_steps_nm"] = steps_dict
    derived["diamond_ladder_z_mm"] = z_mm

    fig, axes = figstyle.new_figure(
        width_in=12.8,
        height_in=4.6,
        nrows=1,
        ncols=2,
        gridspec_kw={"width_ratios": [1.45, 1.0]},
    )
    ax_a, ax_b = axes

    # Panel (a): Waterfall of the soliton centre wavelength
    wf_labels = [
        "GNLSE\nshock 1",
        "shock 1\n→ p(Ω)",
        "envelope →\nreal field\n(FME)",
        "+ locked\nbackward\n(BFME)",
        "+ forward\nTHG",
        "residual →\nMaxwell FIT",
        "Maxwell",
    ]
    x_wf = np.arange(len(wf_labels), dtype=float)
    y_base = float(min(sol_nm)) - 14.0
    bar_w = 0.56

    # Start and end bars anchored at y_base
    ax_a.bar(
        x_wf[0],
        sol_nm[0] - y_base,
        bottom=y_base,
        width=bar_w,
        color="#6b7280",
        label="Endpoint model (GNLSE shock 1 / Maxwell)",
        zorder=3,
    )
    ax_a.text(
        x_wf[0],
        sol_nm[0] + 1.0,
        f"{sol_nm[0]:.1f} nm",
        ha="center",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color=figstyle.INK,
    )

    ax_a.bar(
        x_wf[-1],
        sol_nm[-1] - y_base,
        bottom=y_base,
        width=bar_w,
        color=figstyle.INK,
        zorder=3,
    )
    ax_a.text(
        x_wf[-1],
        sol_nm[-1] + 1.0,
        f"{sol_nm[-1]:.1f} nm",
        ha="center",
        va="bottom",
        fontsize=8.4,
        fontweight="bold",
        color=figstyle.INK,
    )

    # Signed step bars
    pos_labelled = False
    neg_labelled = False
    for idx, step_v in enumerate(step_vals):
        x_i = x_wf[idx + 1]
        y_prev = sol_nm[idx]
        y_curr = sol_nm[idx + 1]
        bot = min(y_prev, y_curr)
        h_val = max(abs(step_v), 0.35)
        is_pos = step_v >= 0.0
        col = figstyle.OKABE_ITO[3] if is_pos else figstyle.OKABE_ITO[0]
        lbl = None
        if is_pos and not pos_labelled:
            lbl = "Red-shift step (+nm)"
            pos_labelled = True
        elif not is_pos and not neg_labelled:
            lbl = "Blue-shift step (−nm)"
            neg_labelled = True

        ax_a.bar(
            x_i,
            h_val,
            bottom=bot,
            width=bar_w,
            color=col,
            label=lbl,
            zorder=4,
        )
        # Connector from previous cumulative level
        ax_a.plot(
            [x_i - 1.0 + 0.5 * bar_w, x_i - 0.5 * bar_w],
            [y_prev, y_prev],
            color="#94a3b8",
            linestyle=":",
            linewidth=1.0,
            zorder=2,
        )
        y_txt = max(y_prev, y_curr) + 1.0
        ax_a.text(
            x_i,
            y_txt,
            f"{step_v:+.1f} nm",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color=figstyle.INK,
        )

    ax_a.plot(
        [x_wf[-2] + 0.5 * bar_w, x_wf[-1] - 0.5 * bar_w],
        [sol_nm[-1], sol_nm[-1]],
        color="#94a3b8",
        linestyle=":",
        linewidth=1.0,
        zorder=2,
    )

    mx_minus_mx1d = sol_nm[-1] - sol_nm[1]
    ax_a.text(
        0.97,
        0.94,
        f"Maxwell − GNLSE(p(Ω)) = {mx_minus_mx1d:+.1f} nm\n(z = {z_mm:.2f} mm)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color=figstyle.INK,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": figstyle.PAPER,
            "edgecolor": "#cbd5e1",
            "alpha": 0.92,
        },
    )

    ax_a.set_xticks(x_wf)
    ax_a.set_xticklabels(wf_labels, fontsize=8.2)
    ax_a.set_ylim(y_base, max(sol_nm) + 12.0)
    ax_a.set_ylabel("soliton centre [nm]")
    ax_a.set_title("Model ladder waterfall (soliton centre)")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=3, y_offset=-0.26, fontsize=8.4)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    # Panel (b): Dispersive-wave peak wavelength across the 6 models
    model_short_labels = [
        "GNLSE\nshock 1",
        "GNLSE\np(Ω)",
        "FME",
        "BFME",
        "BFME\n+ THG",
        "Maxwell\nFIT",
    ]
    x_dw = np.arange(len(model_keys), dtype=float)
    dw_colors = [
        "#6b7280",
        figstyle.OKABE_ITO[3],
        figstyle.OKABE_ITO[2],
        figstyle.OKABE_ITO[5],
        figstyle.OKABE_ITO[4],
        figstyle.INK,
    ]
    ax_b.plot(
        x_dw,
        dw_nm,
        color="#94a3b8",
        linestyle="--",
        linewidth=1.2,
        marker="none",
        zorder=2,
    )
    for idx, (xv, yv, col) in enumerate(zip(x_dw, dw_nm, dw_colors)):
        ax_b.plot(
            [xv],
            [yv],
            color=col,
            linestyle="none",
            marker=figstyle.MARKERS[idx % len(figstyle.MARKERS)],
            markersize=7.2,
            zorder=4,
        )
        ax_b.text(
            xv,
            yv + 0.35,
            f"{yv:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=figstyle.INK,
        )

    ax_b.set_xticks(x_dw)
    ax_b.set_xticklabels(model_short_labels, fontsize=8.4)
    ax_b.set_xlim(-0.5, len(model_keys) - 0.5)
    ax_b.set_ylim(min(dw_nm) - 2.2, max(dw_nm) + 2.5)
    ax_b.set_ylabel("dispersive-wave peak [nm]")
    ax_b.set_title("Dispersive-wave peak stability")
    figstyle.spectrum_grid(ax_b)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


def make_13_performance(
    data_dir: Path,
    out_dir: Path,
    derived: dict[str, Any],
) -> Path | None:
    """Render Figure 13: Maxwell wall-time scaling, per-step breakdown, and speedup.

    Parameters
    ----------
    data_dir : Path
        Root tutorial data directory.
    out_dir : Path
        Output figures directory.
    derived : dict
        Mutable dictionary recording computed derived numbers and provenance.

    Returns
    -------
    Path or None
        Written PNG path, or None if required batch or perf files are missing.
    """
    fig_name = "13_performance.png"
    old_30_path = data_dir / BATCH_OLD_30_FILE
    prof_variants = ("base", "exonly", "nx1", "nx1_exonly")
    prof_nz_files = sorted((data_dir / "perf").glob("prof_nz*_base.json"))
    if not prof_nz_files:
        print(f"SKIP {fig_name}: missing perf/prof_nz*_base.json")
        return None

    nz_list = []
    for bf in prof_nz_files:
        bd = _load_json(bf)
        nz_list.append(int(bd["Nz"]))
    nz_list.sort()

    req_paths = [
        old_30_path,
        *[data_dir / f for f in BATCH_FAST_FILES.values()],
        *[
            data_dir / f"perf/prof_nz{nz}_{var}.json"
            for nz in nz_list
            for var in prof_variants
        ],
    ]
    for pth in req_paths:
        if not pth.exists():
            print(f"SKIP {fig_name}: missing {pth}")
            return None

    # Panel (a) data: full-run (12 L_D) Maxwell wall time vs T0
    t0_vals = []
    wall_m0 = []
    wall_m1 = []
    for tk in ("15", "30", "60"):
        bs = _load_json(data_dir / BATCH_FAST_FILES[tk])
        row = bs["sweep_table"][0]
        t0_vals.append(float(row["T0_fs"]))
        wall_m0.append(float(row["wall_time_breakdown_s"]["maxwell_M0"]))
        wall_m1.append(float(row["wall_time_breakdown_s"]["maxwell_M1"]))

    t0_arr = np.asarray(t0_vals, dtype=float)
    m0_arr = np.asarray(wall_m0, dtype=float)
    m1_arr = np.asarray(wall_m1, dtype=float)
    exp_m0 = float(np.polyfit(np.log(t0_arr), np.log(m0_arr), 1)[0])
    exp_m1 = float(np.polyfit(np.log(t0_arr), np.log(m1_arr), 1)[0])

    # Panel (b) data: per-step breakdown across profiled Nz and variants
    stage_groups = [
        ("Kerr Newton", ("kerr_newton",)),
        ("Lorentz + Raman ADE", ("lorentz_ade", "raman_ade")),
        ("NL gather / scatter", ("nl_gather", "nl_scatter_pnl")),
        ("Curl E + H", ("curl_E_update", "curl_H_update")),
        (
            "Periodic BC + other",
            (
                "periodic_copy",
                "monitor_probe",
                "monitor_energy_bf",
                "base_step_other",
                "python_overhead_rest",
            ),
        ),
    ]
    prof_records: dict[int, dict[str, dict[str, Any]]] = {}
    for nz in nz_list:
        prof_records[nz] = {}
        for var in prof_variants:
            pd = _load_json(data_dir / f"perf/prof_nz{nz}_{var}.json")
            prof_records[nz][var] = pd

    # Equivalence checks in perf/eq_*.json
    eq_reports: dict[str, Any] = {}
    for eq_file in sorted((data_dir / "perf").glob("eq_*.json")):
        eq_d = _load_json(eq_file)
        eq_reports[eq_file.stem] = {
            "Nz": int(eq_d["Nz"]),
            "Nx": int(eq_d["Nx"]),
            "dxt_over_dz": float(eq_d["dxt_over_dz"]),
            "exonly": bool(eq_d["exonly"]),
            "dt_fs": float(eq_d["dt_fs"]),
            "steps": int(eq_d["steps"]),
            "ms_per_step": float(eq_d["ms_per_step"]),
            "material_is_stable_3d": eq_d["material_is_stable_3d"],
            "_eq": eq_d,
        }

    eq_comparisons: dict[str, Any] = {}
    for name, rec in eq_reports.items():
        base_key = f"eq_nz{rec['Nz']}_base"
        if base_key in eq_reports and name != base_key:
            ref = eq_reports[base_key]
            p_diff, p_ref = _eq_max_abs_diff(rec["_eq"], ref["_eq"], "probe")
            e_diff, e_ref = _eq_max_abs_diff(rec["_eq"], ref["_eq"], "final_ex")
            p_rel = float(p_diff / p_ref)
            e_rel = float(e_diff / e_ref)
            eq_comparisons[f"{name}_vs_{base_key}"] = {
                "max_abs_probe_diff_v_m": p_diff,
                "max_rel_probe_diff": p_rel,
                "max_abs_final_ex_diff_v_m": e_diff,
                "max_rel_final_ex_diff": e_rel,
            }
    for rec in eq_reports.values():
        rec.pop("_eq", None)

    # Panel (c) data: old (nlv2c30) vs fast (nlg30abx) at T0 = 30 fs
    d_old = _load_json(old_30_path)
    d_fast = _load_json(data_dir / BATCH_FAST_FILES["30"])
    r_old = d_old["sweep_table"][0]
    r_fast = d_fast["sweep_table"][0]
    p_old = _first_case(d_old)["parameters"]
    p_fast = _first_case(d_fast)["parameters"]
    m0_old_s = float(r_old["wall_time_breakdown_s"]["maxwell_M0"])
    m0_fast_s = float(r_fast["wall_time_breakdown_s"]["maxwell_M0"])
    speedup_m0 = m0_old_s / m0_fast_s

    derived["performance"] = {
        "sources": [
            *BATCH_FAST_FILES.values(),
            BATCH_OLD_30_FILE,
            *[
                f"perf/prof_nz{nz}_{var}.json"
                for nz in nz_list
                for var in prof_variants
            ],
            *[f"perf/{k}.json" for k in eq_reports],
        ],
        "scaling_vs_T0": {
            "T0_fs": t0_arr.tolist(),
            "maxwell_M0_s": m0_arr.tolist(),
            "maxwell_M1_s": m1_arr.tolist(),
            "fitted_exponent_M0": exp_m0,
            "fitted_exponent_M1": exp_m1,
        },
        "profile_per_step_ms": {
            str(nz): {
                var: {
                    "total_ms_per_step": float(
                        prof_records[nz][var]["total_ms_per_step"]
                    ),
                    "per_step_ms": {
                        k: float(v)
                        for k, v in prof_records[nz][var]["per_step_ms"].items()
                    },
                }
                for var in prof_variants
            }
            for nz in nz_list
        },
        "equivalence_checks": {
            "runs": eq_reports,
            "comparisons_vs_base": eq_comparisons,
        },
        "end_to_end_30fs_speedup": {
            "old_M0_wall_s": m0_old_s,
            "fast_M0_wall_s": m0_fast_s,
            "speedup_ratio_M0": speedup_m0,
            "old_settings": {
                "L_dom_um": float(p_old["L_dom_m"]) * 1e6,
                "Nx": int(p_old["Nx"]),
                "Ny": int(p_old["Ny"]),
                "Nz": int(p_old["Nz"]),
                "cells": int(r_old["cells"]),
                "dt_fs": float(p_old["dt_s"]) * 1e15,
                "steps": int(r_old["steps"]),
            },
            "fast_settings": {
                "L_dom_um": float(p_fast["L_dom_m"]) * 1e6,
                "Nx": int(p_fast["Nx"]),
                "Ny": int(p_fast["Ny"]),
                "Nz": int(p_fast["Nz"]),
                "cells": int(r_fast["cells"]),
                "dt_fs": float(p_fast["dt_s"]) * 1e15,
                "steps": int(r_fast["steps"]),
            },
        },
    }

    fig, axes = figstyle.new_figure(
        width_in=14.2,
        height_in=4.3,
        nrows=1,
        ncols=3,
    )
    ax_a, ax_b, ax_c = axes

    # Panel (a): Wall time vs T0 on log-log axes
    t_guide = np.geomspace(t0_arr[0] * 0.9, t0_arr[-1] * 1.1, 100)
    w_guide = m0_arr[1] * (t_guide / t0_arr[1]) ** 3
    ax_a.loglog(
        t_guide,
        w_guide,
        color=figstyle.INK,
        linestyle=":",
        linewidth=1.6,
        marker="none",
        label=r"$T_0^3$ guide",
    )
    ax_a.loglog(
        t0_arr,
        m0_arr,
        **figstyle.series_style(0, lw=1.8, ms=5.5),
        label=rf"Maxwell $M_0$ ($\propto T_0^{{{exp_m0:.2f}}}$)",
    )
    ax_a.loglog(
        t0_arr,
        m1_arr,
        **figstyle.series_style(1, lw=1.8, ms=5.5),
        label=rf"Maxwell $M_1$ ($\propto T_0^{{{exp_m1:.2f}}}$)",
    )
    ax_a.set_xticks(t0_arr)
    ax_a.xaxis.set_major_formatter(ScalarFormatter())
    ax_a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_a.set_xlabel(r"Pulse duration $T_0$ [fs]")
    ax_a.set_ylabel(r"Wall time for $12\,L_D$ [s]")
    ax_a.set_title(r"Maxwell cost vs $T_0$")
    figstyle.spectrum_grid(ax_a)
    figstyle.place_legend_below(ax_a, ncol=1, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.06)

    # Panel (b): Grouped stacked bars of per-step cost (ms) across profiled Nz and variants
    n_groups = len(nz_list)
    n_vars = len(prof_variants)
    x_centers = np.arange(n_groups, dtype=float)
    bar_w = 0.18
    offsets = (np.arange(n_vars, dtype=float) - 0.5 * (n_vars - 1)) * bar_w

    for v_idx, var in enumerate(prof_variants):
        x_pos = x_centers + offsets[v_idx]
        bottoms = np.zeros(n_groups, dtype=float)
        for s_idx, (s_label, s_keys) in enumerate(stage_groups):
            vals = np.array(
                [
                    sum(
                        float(prof_records[nz][var]["per_step_ms"][k])
                        for k in s_keys
                        if k in prof_records[nz][var]["per_step_ms"]
                    )
                    for nz in nz_list
                ],
                dtype=float,
            )
            lbl = s_label if v_idx == 0 else None
            ax_b.bar(
                x_pos,
                vals,
                width=bar_w * 0.90,
                bottom=bottoms,
                color=figstyle.OKABE_ITO[s_idx],
                edgecolor=figstyle.PAPER,
                linewidth=0.4,
                label=lbl,
            )
            bottoms += vals

    for g_idx, nz in enumerate(nz_list):
        t_base = float(prof_records[nz]["base"]["total_ms_per_step"])
        t_fast = float(prof_records[nz]["nx1_exonly"]["total_ms_per_step"])
        ax_b.text(
            x_centers[g_idx],
            t_base + 1.5,
            f"{t_base / t_fast:.1f}x ({t_base:.1f}->{t_fast:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=figstyle.INK,
        )

    ax_b.set_xticks(x_centers)
    ax_b.set_xticklabels([f"Nz = {nz}" for nz in nz_list])
    ax_b.set_ylim(
        0.0,
        max(float(prof_records[nz]["base"]["total_ms_per_step"]) for nz in nz_list)
        * 1.25,
    )
    ax_b.set_xlabel(r"Grid size $N_z$ (bars: base, exonly, nx1, nx1+exonly)")
    ax_b.set_ylabel(r"Per-step time [ms]")
    ax_b.set_title(r"Per-step stage breakdown")
    figstyle.spectrum_grid(ax_b)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.22, fontsize=8.8)
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.06)

    # Panel (c): End-to-end Maxwell M0 wall time at T0 = 30 fs (old vs fast)
    x_c = np.array([0.0, 1.0], dtype=float)
    bars_c = ax_c.bar(
        x_c,
        [m0_old_s, m0_fast_s],
        width=0.42,
        color=[figstyle.OKABE_ITO[1], figstyle.OKABE_ITO[2]],
    )
    for b_patch, val in zip(bars_c, (m0_old_s, m0_fast_s)):
        ax_c.text(
            b_patch.get_x() + 0.5 * b_patch.get_width(),
            val + 55.0,
            f"{val:.1f} s",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=figstyle.INK,
        )

    diff_txt = (
        f"Speedup: {speedup_m0:.1f}x\n"
        f"L_dom: {p_old['L_dom_m'] * 1e6:.1f} -> {p_fast['L_dom_m'] * 1e6:.1f} µm\n"
        f"Nx x Ny: {p_old['Nx']}x{p_old['Ny']} -> {p_fast['Nx']}x{p_fast['Ny']}\n"
        f"dt: {p_old['dt_s'] * 1e15:.3f} -> {p_fast['dt_s'] * 1e15:.3f} fs\n"
        f"Cells: {r_old['cells']} -> {r_fast['cells']}\n"
        f"Steps: {r_old['steps']} -> {r_fast['steps']}"
    )
    ax_c.text(
        0.44,
        0.94,
        diff_txt,
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        color=figstyle.INK,
    )
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["Old settings\n(nlv2c30)", "Fast settings\n(nlg30abx)"])
    ax_c.set_xlim(-0.45, 1.55)
    ax_c.set_ylim(0.0, m0_old_s * 1.22)
    ax_c.set_ylabel(r"End-to-end $M_0$ wall time [s]")
    ax_c.set_title(r"$T_0 = 30\;\mathrm{fs}$ run ($12\,L_D$)")
    figstyle.spectrum_grid(ax_c)
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.06)

    out_path = figstyle.save(
        fig, out_dir / fig_name, close=True, auto_legend_below=False
    )
    print(f"WROTE {out_path}")
    return out_path


TARGETS = [
    ("00a_setup_geometry.png", make_00a_setup_geometry),
    ("00b_setup_mesh_and_excitation.png", make_00b_setup_mesh_and_excitation),
    ("00_setup_table.md", make_00_setup_table),
    ("01_diamond_host_dispersion.png", make_01_diamond_host_dispersion),
    ("02_diamond_waveguide_zdw.png", make_02_diamond_waveguide_zdw),
    ("03_diamond_maxwell_vs_references.png", make_03_diamond_maxwell_vs_references),
    (
        "04_diamond_host_limit_and_raman_variants.png",
        make_04_diamond_host_limit_and_raman_variants,
    ),
    ("05_controlled_host_dispersion.png", make_05_controlled_host_dispersion),
    (
        "06_controlled_host_evolution_N1_T30.png",
        make_06_controlled_host_evolution_N1_T30,
    ),
    (
        "07_controlled_host_fission_N2_N3.png",
        make_07_controlled_host_fission_N2_N3,
    ),
    (
        "08_controlled_host_temporal_N3.png",
        make_08_controlled_host_temporal_N3,
    ),
    ("09_ssfs_rate_vs_T0.png", make_09_ssfs_rate_vs_T0),
    ("10_error_budget_15fs.png", make_10_error_budget_15fs),
    ("11_lattice_exactness_and_bfme.png", make_11_lattice_exactness_and_bfme),
    ("12_diamond_model_ladder.png", make_12_diamond_model_ladder),
    ("13_performance.png", make_13_performance),
]


def _matches_only(target_name: str, only_filters: list[str] | None) -> bool:
    """Return True if ``target_name`` matches any filter in ``only_filters``."""
    if not only_filters:
        return True
    stem = Path(target_name).stem
    for flt in only_filters:
        f_clean = flt.strip()
        if (
            f_clean in (target_name, stem)
            or target_name.startswith(f_clean)
            or f_clean in target_name
        ):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and build Tutorial 3.3 figures, tables, and derived JSON.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. Uses ``sys.argv[1:]`` when None.

    Returns
    -------
    int
        Process exit code (0 on success).
    """
    parser = argparse.ArgumentParser(
        description="Generate figures and tables for Tutorial 3.3 (Maxwell vs GNLSE Raman solitons)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Input data directory (default: TUT/data).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output figures directory (default: TUT/figures).",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of figure/table names or prefixes to generate.",
    )
    args = parser.parse_args(argv)

    data_dir = args.data.resolve()
    out_dir = args.out.resolve()
    _link_study_data(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    derived_path = out_dir / "derived_numbers.json"
    derived: dict[str, Any] = {}
    if derived_path.exists():
        try:
            derived = _load_json(derived_path)
        except (OSError, json.JSONDecodeError):
            derived = {}

    for target_name, builder in TARGETS:
        if _matches_only(target_name, args.only):
            builder(data_dir, out_dir, derived)

    derived_path.write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {derived_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
