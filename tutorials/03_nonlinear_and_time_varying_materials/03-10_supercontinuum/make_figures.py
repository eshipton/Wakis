# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Generate the eight figures of Tutorial 3.10 (supercontinuum generation) from committed data files.

Usage::

    python make_figures.py

Reads ``data/summary.json``, ``data/hosts/host_*.json``, ``data/gnlse/*.json``, ``data/gnlse/*.npz``,
and (when present) ``data/fit/*.json`` and ``data/fit/*_reduced.npz``, and writes ``figures/01_*.png``
through ``figures/08_*.png``. No simulations are executed.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.constants import c, pi

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sc_model as sm  # noqa: E402

DATA = HERE / "data"
FIG = HERE / "figures"

DPI = 150
CMAP_SPEC = "magma"
COL_FIT = "black"
COL_HOST = "tab:orange"
COL_PCF = "tab:blue"
COL_PRED = "tab:green"


def _apply_paper_style() -> None:
    """Configure matplotlib rcParams for 150 dpi high-contrast publication style."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cccccc",
            "axes.edgecolor": "#1a1a1a",
            "axes.linewidth": 0.85,
            "axes.grid": True,
            "grid.color": "#d8dee9",
            "grid.linestyle": ":",
            "grid.linewidth": 0.65,
            "lines.linewidth": 1.6,
        }
    )


def _load_json(path: Path) -> dict:
    """Load and parse a JSON file from ``path``.

    Parameters
    ----------
    path : Path
        JSON file path.

    Returns
    -------
    dict
        Parsed JSON contents.
    """
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _mark_fit_pending(ax: plt.Axes, pos: tuple[float, float] = (0.5, 0.5)) -> None:
    """Draw a centred high-contrast 'FIT run pending' badge on ``ax`` in axes coordinates.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    pos : tuple of float, optional
        Axes coordinates ``(x, y)`` in ``[0, 1]``. Default is ``(0.5, 0.5)``.
    """
    ax.text(
        pos[0],
        pos[1],
        "FIT run pending",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1a1a1a",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#fff8e7",
            "edgecolor": "#cc7a00",
            "linewidth": 1.1,
            "alpha": 0.94,
        },
        zorder=10,
    )


def _host_beta2_ps2_km(
    host: dict, Omega: np.ndarray, dz: float, dt: float, discrete: bool
) -> np.ndarray:
    """Compute host ``beta_2(Omega)`` [ps^2/km] via central second difference of ``sc_model.host_D``.

    Parameters
    ----------
    host : dict
        Lorentz host dictionary from ``data/hosts/host_<grid>.json``.
    Omega : ndarray
        Detuning from the pump angular frequency [rad/s].
    dz : float
        Grid cell size [m].
    dt : float
        Grid time step [s].
    discrete : bool
        If True, evaluate the discrete FIT dispersion relation; otherwise the continuous relation.

    Returns
    -------
    ndarray
        Group-velocity dispersion ``beta_2(Omega)`` [ps^2/km].
    """
    step = 2.0e-3 * sm.OMEGA0
    d_plus = sm.host_D(host, Omega + step, dz, dt, discrete=discrete)
    d_mid = sm.host_D(host, Omega, dz, dt, discrete=discrete)
    d_minus = sm.host_D(host, Omega - step, dz, dt, discrete=discrete)
    beta2_s2_m = (d_plus - 2.0 * d_mid + d_minus) / (step**2)
    return beta2_s2_m * 1.0e27


def make_01_setup_schematic(S: dict) -> Path:
    """Figure 1: two-panel schematic of (a) Full Maxwell (Wakis FIT) and (b) GNLSE (envelope).

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/01_setup_schematic.png``.
    """
    hd18 = _load_json(DATA / "hosts" / "host_dz18.json")
    hd12 = _load_json(DATA / "hosts" / "host_dz12.json")
    hd9 = _load_json(DATA / "hosts" / "host_dz9.json")
    dz18_nm = hd18["grid"]["dz_nm"]
    dz12_nm = hd12["grid"]["dz_nm"]
    dz9_nm = hd9["grid"]["dz_nm"]

    t_grid, dt_grid = sm.time_grid()
    n_t_exp = round(float(np.log2(len(t_grid))))
    window_ps = len(t_grid) * dt_grid * 1.0e12
    z_bench_cm = sm.BENCH_Z_M * 100.0

    hr18 = np.load(DATA / "gnlse" / "hostref_dz18.npz")
    t_hr = np.asarray(hr18["t_s"], dtype=float)
    ring_t_ps = float((t_hr[-1] - t_hr[0]) * len(t_hr) / (len(t_hr) - 1) * 1.0e12)
    n_probes = 4

    fig, (ax_a, ax_b) = plt.subplots(
        2, 1, figsize=(10.2, 5.6), dpi=DPI, gridspec_kw={"height_ratios": [1.2, 1.0]}
    )

    # --- Panel (a): Full Maxwell (Wakis FIT) ---
    ax_a.set_xlim(0.0, 100.0)
    ax_a.set_ylim(-2.15, 2.15)
    ax_a.axis("off")
    ax_a.set_title("(a) Full Maxwell (Wakis FIT)", loc="left", pad=4)

    strip_x0, strip_w = 8.0, 84.0
    strip_y0, strip_h = -0.45, 1.00
    ax_a.add_patch(
        Rectangle(
            (strip_x0, strip_y0),
            strip_w,
            strip_h,
            facecolor="#e8f1fa",
            edgecolor="#1a1a1a",
            linewidth=1.2,
            zorder=1,
        )
    )
    # Draw cell grid ticks near both ends of the 1D strip
    for x_cell in np.linspace(strip_x0, strip_x0 + 8.0, 9):
        ax_a.plot(
            [x_cell, x_cell],
            [strip_y0, strip_y0 + strip_h],
            color="#94a3b8",
            lw=0.6,
            zorder=2,
        )
    for x_cell in np.linspace(strip_x0 + strip_w - 8.0, strip_x0 + strip_w, 9):
        ax_a.plot(
            [x_cell, x_cell],
            [strip_y0, strip_y0 + strip_h],
            color="#94a3b8",
            lw=0.6,
            zorder=2,
        )

    # Periodic ring closure arrow below the strip (avoids all upper labels)
    periodic_arrow = FancyArrowPatch(
        (strip_x0 + strip_w, strip_y0 - 0.10),
        (strip_x0, strip_y0 - 0.10),
        connectionstyle="arc3,rad=-0.15",
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.3,
        linestyle="--",
        color="#0072B2",
        zorder=4,
    )
    ax_a.add_patch(periodic_arrow)
    ax_a.text(
        strip_x0 + 0.5 * strip_w,
        -1.92,
        f"1D periodic ring (closes on itself): ring transit T = {ring_t_ps:.1f} ps, "
        f"dz = {dz18_nm:.0f} / {dz12_nm:.0f} / {dz9_nm:.0f} nm",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#0072B2",
    )

    # Sech-enveloped carrier at launch point
    x_pulse = np.linspace(strip_x0 + 10.0, strip_x0 + 30.0, 500)
    x_c = strip_x0 + 20.0
    y_mid = strip_y0 + 0.5 * strip_h
    env = 0.40 / np.cosh((x_pulse - x_c) / 2.6)
    carrier = y_mid + env * np.cos(2.8 * (x_pulse - x_c))
    ax_a.plot(x_pulse, carrier, color=COL_FIT, lw=1.0, zorder=3)
    ax_a.plot(x_pulse, y_mid + env, color="#555555", ls="--", lw=0.9, zorder=3)
    ax_a.plot(x_pulse, y_mid - env, color="#555555", ls="--", lw=0.9, zorder=3)
    ax_a.add_patch(
        FancyArrowPatch(
            (x_c + 4.5, y_mid + 0.22),
            (x_c + 12.0, y_mid + 0.22),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.4,
            color=COL_FIT,
            zorder=4,
        )
    )
    ax_a.text(
        x_c,
        strip_y0 + strip_h + 0.18,
        f"launch: {sm.LAMBDA0_NM:.0f} nm, t0 = {sm.T0_FS:.1f} fs\n(sech-enveloped carrier)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color=COL_FIT,
    )

    # Four probe markers spaced by L/4
    probe_xs = [strip_x0 + strip_w * (j / n_probes + 0.125) for j in range(n_probes)]
    for idx, px in enumerate(probe_xs, start=1):
        ax_a.plot(
            [px, px],
            [strip_y0, strip_y0 + strip_h],
            color="#D55E00",
            lw=1.6,
            ls=":",
            zorder=4,
        )
        ax_a.plot(
            px,
            strip_y0 + strip_h,
            marker="v",
            color="#D55E00",
            markersize=6.5,
            zorder=5,
        )
        ax_a.text(
            px,
            strip_y0 - 0.14,
            f"probe {idx}",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#D55E00",
        )
    ax_a.text(
        0.5 * (probe_xs[1] + probe_xs[2]),
        strip_y0 + strip_h + 0.12,
        f"probe 1..{n_probes} (spaced by L/{n_probes})",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#D55E00",
    )

    # Material labels above the strip on the right
    ax_a.text(
        strip_x0 + strip_w,
        2.02,
        "lossless 2-pole Lorentz host (D fitted on the discrete FIT relation)\n"
        "Kerr chi(3) + Raman oscillator (KerrMaterial)",
        ha="right",
        va="top",
        fontsize=8.8,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "#f8fafc",
            "edgecolor": "#94a3b8",
        },
    )

    # --- Panel (b): GNLSE (envelope) ---
    ax_b.set_xlim(0.0, 100.0)
    ax_b.set_ylim(-1.55, 1.55)
    ax_b.axis("off")
    ax_b.set_title("(b) GNLSE (envelope)", loc="left", pad=4)

    # Fibre cladding + core band from z = 0 to 15 cm
    fib_x0, fib_w = 8.0, 52.0
    ax_b.add_patch(
        Rectangle(
            (fib_x0, -0.35),
            fib_w,
            0.95,
            facecolor="#e2e8f0",
            edgecolor="#1a1a1a",
            linewidth=1.1,
            zorder=1,
        )
    )
    ax_b.add_patch(
        Rectangle(
            (fib_x0, -0.08),
            fib_w,
            0.40,
            facecolor="#bae6fd",
            edgecolor="#0284c7",
            linewidth=0.9,
            zorder=2,
        )
    )
    ax_b.text(
        fib_x0, -0.50, "z = 0", ha="left", va="top", fontsize=9.0, fontweight="bold"
    )
    ax_b.text(
        fib_x0 + fib_w,
        -0.50,
        f"z = {z_bench_cm:.0f} cm",
        ha="right",
        va="top",
        fontsize=9.0,
        fontweight="bold",
    )
    ax_b.add_patch(
        FancyArrowPatch(
            (fib_x0 + 4.0, 0.12),
            (fib_x0 + fib_w - 4.0, 0.12),
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.5,
            color="#0284c7",
            zorder=3,
        )
    )
    ax_b.text(
        fib_x0 + 0.5 * fib_w,
        0.74,
        f"Photonic crystal fibre (z = 0 to {z_bench_cm:.0f} cm)",
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
    )

    # Co-moving time window sketch on the right
    win_x0, win_w = 65.0, 27.0
    win_y0, win_h = -0.35, 1.05
    ax_b.add_patch(
        Rectangle(
            (win_x0, win_y0),
            win_w,
            win_h,
            facecolor="#fffbeb",
            edgecolor="#d97706",
            linewidth=1.1,
            zorder=1,
        )
    )
    t_sk = np.linspace(win_x0 + 1.5, win_x0 + win_w - 1.5, 300)
    t_c = win_x0 + 0.5 * win_w
    env_sk = win_y0 + 0.12 + 0.72 / np.cosh((t_sk - t_c) / 2.2)
    ax_b.plot(t_sk, env_sk, color="#d97706", lw=1.6, zorder=3)
    ax_b.text(
        t_c,
        win_y0 + win_h + 0.10,
        f"time window: {window_ps:.0f} ps, 2^{n_t_exp} points",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#b45309",
    )
    ax_b.text(
        t_c,
        win_y0 - 0.12,
        "envelope |A(z, T)|",
        ha="center",
        va="top",
        fontsize=8.5,
        color="#b45309",
    )

    # Equation text
    ax_b.text(
        50.0,
        -1.22,
        "dA/dz = i D(Omega) A + i gamma (1 + Omega/omega0) A (R*|A|^2)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1a1a1a",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#f1f5f9",
            "edgecolor": "#475569",
        },
    )

    fig.tight_layout()
    out = FIG / "01_setup_schematic.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def make_02_mesh_dispersion(S: dict) -> Path:
    """Figure 2: (a) beta2 vs wavelength, (b) DW phase-matching diagram, (c) cells per wavelength in host.

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/02_mesh_dispersion.png``.
    """
    lam = np.linspace(450.0, 1400.0, 600)
    W = sm.omega_of_lam(lam)

    hd18 = _load_json(DATA / "hosts" / "host_dz18.json")
    h18, dz18, dt18 = hd18["host"], hd18["grid"]["dz_m"], hd18["grid"]["dt_s"]

    b2_pcf = sm.d2_taylor(W) * 1.0e27
    b2_disc = _host_beta2_ps2_km(h18, W, dz18, dt18, discrete=True)
    b2_cont = _host_beta2_ps2_km(h18, W, dz18, dt18, discrete=False)

    zdw_pcf = S["theory"]["zdw_nm"][0]
    zdw_host = S["hosts"]["dz18"]["discrete"]["zdw_nm"][0]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=DPI)

    # --- Panel (a): beta2 vs wavelength ---
    ax_a.axhline(0.0, color="#666666", lw=0.8)
    ax_a.plot(lam, b2_pcf, color=COL_PCF, ls="-", label="PCF Taylor")
    ax_a.plot(
        lam,
        b2_disc,
        color=COL_HOST,
        ls="--",
        label=f"host dz = {hd18['grid']['dz_nm']:.0f} nm (discrete)",
    )
    ax_a.plot(lam, b2_cont, color="tab:red", ls="-.", label="same host (continuous)")
    ax_a.axvline(
        zdw_pcf, color=COL_PCF, ls=":", lw=1.3, label=f"PCF ZDW ({zdw_pcf:.1f} nm)"
    )
    ax_a.axvline(
        zdw_host, color=COL_HOST, ls=":", lw=1.3, label=f"host ZDW ({zdw_host:.1f} nm)"
    )
    ax_a.set_xlim(450.0, 1400.0)
    ax_a.set_xlabel("Wavelength [nm]")
    ax_a.set_ylabel(r"$\beta_2$ [ps$^2$/km]")
    ax_a.set_title(r"(a) Group-velocity dispersion $\beta_2(\lambda)$")
    ax_a.legend(loc="lower left", fontsize=8.0)

    # --- Panel (b): phase-matching diagram ---
    d_mm = sm.d_taylor(W) * 1.0e-3
    p1_w = S["theory"]["P1_W"]
    gp0_mm = 0.5 * sm.GAMMA_W_M * sm.P0_W * 1.0e-3
    gp1_mm = 0.5 * sm.GAMMA_W_M * p1_w * 1.0e-3

    dw_lin = S["theory"]["dw_linear_nm"][0]
    dw_p0 = S["theory"]["dw_P0_nm"][0]
    dw_p1 = S["theory"]["dw_P1_nm"][0]

    ax_b.axhline(0.0, color="#666666", lw=0.8)
    ax_b.plot(lam, d_mm, color="tab:gray", ls="-", label=f"P = 0 (DW {dw_lin:.1f} nm)")
    ax_b.plot(
        lam,
        d_mm - gp0_mm,
        color=COL_PCF,
        ls="--",
        label=f"P0 = {sm.P0_W * 1e-3:.0f} kW (DW {dw_p0:.1f} nm)",
    )
    ax_b.plot(
        lam,
        d_mm - gp1_mm,
        color=COL_PRED,
        ls="-.",
        label=f"P1 = {p1_w * 1e-3:.1f} kW (DW {dw_p1:.1f} nm)",
    )
    ax_b.axvline(dw_lin, color="tab:gray", ls=":", lw=1.3)
    ax_b.axvline(dw_p0, color=COL_PCF, ls=":", lw=1.3)
    ax_b.axvline(dw_p1, color=COL_PRED, ls=":", lw=1.3)
    ax_b.set_xlim(450.0, 1400.0)
    ax_b.set_ylim(-3.0, 3.0)
    ax_b.set_xlabel("Wavelength [nm]")
    ax_b.set_ylabel(r"$D(\Omega) - \gamma P / 2$ [1/mm]")
    ax_b.set_title("(b) Cherenkov phase matching")
    ax_b.legend(loc="upper right", fontsize=8.0)

    # --- Panel (c): cells per wavelength in host ---
    grid_styles = [
        ("dz18", COL_FIT, "-"),
        ("dz12", COL_HOST, "--"),
        ("dz9", COL_PCF, "-."),
    ]
    for g_name, col, ls in grid_styles:
        hd_g = _load_json(DATA / "hosts" / f"host_{g_name}.json")
        dz_m = hd_g["grid"]["dz_m"]
        dz_nm = hd_g["grid"]["dz_nm"]
        n0 = S["hosts"][g_name]["discrete"]["n0"]
        cpw = (lam * 1.0e-9) / (n0 * dz_m)
        ax_c.plot(
            lam, cpw, color=col, ls=ls, label=f"dz = {dz_nm:.0f} nm (n0 = {n0:.3f})"
        )

    cpw_min_line = 20
    ax_c.axhline(
        cpw_min_line,
        color=COL_PRED,
        ls=":",
        lw=1.4,
        label=f"{cpw_min_line} cells / wavelength",
    )
    ax_c.set_xlim(450.0, 1400.0)
    ax_c.set_xlabel("Wavelength [nm]")
    ax_c.set_ylabel(r"Cells per wavelength $\lambda / (n_0 \Delta z)$ [-]")
    ax_c.set_title("(c) Grid sampling in the host")
    ax_c.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    out = FIG / "02_mesh_dispersion.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def make_03_gnlse_evolution(S: dict) -> Path:
    """Figure 3: PCF GNLSE benchmark evolution (a) spectral map, (b) temporal map, (c) spectra at 14 and 15 cm.

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/03_gnlse_evolution.png``.
    """
    bm = np.load(DATA / "gnlse" / "bench_maps.npz")
    bench = _load_json(DATA / "gnlse" / "bench.json")

    z_cm = bm["z_mm"] * 0.1
    omega_abs_rad_fs = bm["omega_rad_fs"] + sm.OMEGA0 * 1.0e-15
    lam_map = 2.0 * pi * c / (omega_abs_rad_fs * 1.0e15) * 1.0e9
    order = np.argsort(lam_map)
    lam_sorted = lam_map[order]
    spec_sorted = np.asarray(bm["spec_dB"], dtype=float)[:, order]

    t_ps = bm["t_ps"]
    power_db = sm.to_db(bm["power_W"], sm.P0_W)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=DPI)

    # --- Panel (a): spectral evolution map ---
    im_a = ax_a.pcolormesh(
        lam_sorted,
        z_cm,
        spec_sorted,
        cmap=CMAP_SPEC,
        vmin=-40.0,
        vmax=0.0,
        shading="auto",
    )
    ax_a.set_xlim(450.0, 1400.0)
    ax_a.set_ylim(float(z_cm[0]), float(z_cm[-1]))
    ax_a.set_xlabel("Wavelength [nm]")
    ax_a.set_ylabel("Propagation distance z [cm]")
    ax_a.set_title("(a) Spectral evolution [dB]")
    fig.colorbar(im_a, ax=ax_a, label="Spectral density [dB]")

    # --- Panel (b): temporal evolution map ---
    im_b = ax_b.pcolormesh(
        t_ps,
        z_cm,
        power_db,
        cmap=CMAP_SPEC,
        vmin=-40.0,
        vmax=0.0,
        shading="auto",
    )
    ax_b.set_xlim(-0.5, 3.0)
    ax_b.set_ylim(float(z_cm[0]), float(z_cm[-1]))
    ax_b.set_xlabel("Retarded time t [ps]")
    ax_b.set_ylabel("Propagation distance z [cm]")
    ax_b.set_title(r"(b) Temporal evolution $10\log_{10}(P/P_0)$ [dB]")
    fig.colorbar(im_b, ax=ax_b, label=r"Power $10\log_{10}(P/P_0)$ [dB]")

    # --- Panel (c): spectra at 14 and 15 cm ---
    for key, col, ls in (("0.140", COL_HOST, "--"), ("0.150", COL_PCF, "-")):
        spec_z = np.asarray(bench["spectra_dB"][key], dtype=float)
        ax_c.plot(
            sm.LAM_GRID_NM,
            spec_z,
            color=col,
            ls=ls,
            label=f"z = {float(key) * 100.0:.0f} cm",
        )
    floor_db = -40.0
    ax_c.axhline(
        floor_db, color=COL_PRED, ls=":", lw=1.3, label=f"{floor_db:.0f} dB level"
    )
    ax_c.set_xlim(450.0, 1400.0)
    ax_c.set_ylim(-60.0, 8.0)
    ax_c.set_xlabel("Wavelength [nm]")
    ax_c.set_ylabel("Spectral density [dB]")
    ax_c.set_title("(c) Output spectra")
    ax_c.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out = FIG / "03_gnlse_evolution.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def make_04_mechanisms(S: dict) -> Path:
    """Figure 4: (a) peak power and fission, (b) DW band centroid and phase matching, (c) soliton SSFS track.

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/04_mechanisms.png``.
    """
    bench = _load_json(DATA / "gnlse" / "bench.json")
    rows = bench["track"]

    z_m = np.array([r["z_m"] for r in rows], dtype=float)
    p_kw = np.array([r["P_W"] * 1.0e-3 for r in rows], dtype=float)
    dw_cent = np.array([r["dw_centroid_nm"] for r in rows], dtype=float)
    lam_c = np.array([r["lam_c_nm"] for r in rows], dtype=float)

    l_fiss_mm = S["theory"]["L_fiss_m"] * 1.0e3
    z_fiss_mm = S["bench"]["z_fiss_m"] * 1.0e3

    dw_p0_nm = S["theory"]["dw_P0_nm"][0]
    dw_p1_nm = S["theory"]["dw_P1_nm"][0]
    dw_meas_sol_nm = S["bench"]["dw_pm_measured_soliton_nm"]

    # Moment-equation paths (same integration as summarize.gordon_prediction), windows from S["bench"]["ssfs"]
    def gordon_path(z_lo, z_hi, ts_from):
        sel = [r for r in rows if z_lo - 1.0e-9 <= r["z_m"] <= z_hi + 1.0e-9]

        def ts_of(r):
            if ts_from == "fwhm":
                return r["ts_s"]
            b2 = float(sm.d2_taylor(np.array([r["omega_c"] - sm.OMEGA0]))[0])
            return float(np.sqrt(abs(b2) / (sm.GAMMA_W_M * r["P_W"])))

        om = sel[0]["omega_c"] - sm.OMEGA0
        zp, lp = [sel[0]["z_m"] * 100.0], [float(sm.lam_nm(om))]
        for r0, r1 in itertools.pairwise(sel):
            ts = 0.5 * (ts_of(r0) + ts_of(r1))
            om += sm.gordon_rate(ts, float(sm.d2_taylor(np.array([om]))[0])) * (r1["z_m"] - r0["z_m"])
            zp.append(r1["z_m"] * 100.0)
            lp.append(float(sm.lam_nm(om)))
        return zp, lp

    windows = [tuple(float(x) for x in k.split("-")) for k, v in S["bench"]["ssfs"].items() if isinstance(v, dict)]
    rows_r0 = json.loads((DATA / "gnlse" / "mut_raman0.json").read_text())["track"]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=DPI)

    # --- Panel (a): peak power vs z (z < 30 mm) ---
    mask_30 = z_m < 0.03
    ax_a.plot(
        z_m[mask_30] * 1.0e3,
        p_kw[mask_30],
        color=COL_PCF,
        ls="-",
        label="PCF GNLSE peak power",
    )
    ax_a.axvline(
        l_fiss_mm,
        color=COL_PRED,
        ls=":",
        lw=1.6,
        label=f"L_D/N = {l_fiss_mm:.2f} mm",
    )
    ax_a.axvline(
        z_fiss_mm,
        color=COL_FIT,
        ls="--",
        lw=1.4,
        label=f"measured fission = {z_fiss_mm:.1f} mm",
    )
    ax_a.set_xlim(0.0, 30.0)
    ax_a.set_xlabel("Propagation distance z [mm]")
    ax_a.set_ylabel("Peak power [kW]")
    ax_a.set_title("(a) Soliton compression & fission")
    ax_a.legend(loc="upper right", fontsize=8.0)

    # --- Panel (b): DW band centroid vs z ---
    ax_b.plot(
        z_m * 100.0,
        dw_cent,
        color=COL_PCF,
        ls="-",
        label="DW band centroid (PCF GNLSE)",
    )
    ax_b.axhline(
        dw_p0_nm,
        color="tab:gray",
        ls=":",
        lw=1.5,
        label="phase matching, soliton at pump with P0",
    )
    ax_b.axhline(
        dw_p1_nm,
        color=COL_HOST,
        ls=":",
        lw=1.5,
        label="phase matching, soliton at pump with P1",
    )
    ax_b.axhline(
        dw_meas_sol_nm,
        color=COL_PRED,
        ls=":",
        lw=1.7,
        label="phase matching, measured soliton at fission",
    )
    ax_b.set_xlim(0.0, float(z_m[-1] * 100.0))
    ax_b.set_xlabel("Propagation distance z [cm]")
    ax_b.set_ylabel("Dispersive-wave wavelength [nm]")
    ax_b.set_title("(b) Cherenkov radiation")
    ax_b.legend(loc="upper right", fontsize=7.8)

    # --- Panel (c): tracked soliton centre vs z and moment-equation prediction ---
    ax_c.plot(
        z_m * 100.0, lam_c, color=COL_PCF, ls="-", label="tracked soliton (PCF GNLSE)"
    )
    ax_c.plot([r["z_m"] * 100.0 for r in rows_r0], [r["lam_c_nm"] for r in rows_r0], color="0.5", ls="-", lw=1.2,
              label="same, f_R = 0 (5 cm run)")
    for i_w, (z_lo, z_hi) in enumerate(windows):
        for ts_from, ls in (("fwhm", "-"), ("power", "--")):
            zp, lp = gordon_path(z_lo, z_hi, ts_from)
            lab = None
            if i_w == 0:
                lab = "moment eq., t_s = FWHM/1.763" if ts_from == "fwhm" else "moment eq., t_s from peak power"
            ax_c.plot(zp, lp, color=COL_PRED, ls=ls, lw=1.8, label=lab)
    ax_c.set_xlim(0.0, float(z_m[-1] * 100.0))
    ax_c.set_xlabel("Propagation distance z [cm]")
    ax_c.set_ylabel("Soliton centre wavelength [nm]")
    ax_c.set_title("(c) Raman self-frequency shift")
    ax_c.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    out = FIG / "04_mechanisms.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def make_05_fit_vs_gnlse(S: dict) -> Path:
    """Figure 5: FIT main vs hostref dz18 spectra at 0.5, 1.0, 2.0, 3.0 cm and spectral evolution maps.

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/05_fit_vs_gnlse.png``.
    """
    ref_npz = np.load(DATA / "gnlse" / "hostref_dz18.npz")
    z_ref = np.asarray(ref_npz["z_m"], dtype=float)
    spec_ref = np.asarray(ref_npz["spec_dB"], dtype=float)

    fit_path = DATA / "fit" / "main_reduced.npz"
    has_fit = fit_path.exists()
    if has_fit:
        fit_npz = np.load(fit_path)
        z_fit = np.asarray(fit_npz["z_m"], dtype=float)
        spec_fit = np.asarray(fit_npz["spec_dB"], dtype=float)
    else:
        print(
            f"WARNING: missing {fit_path}; drawing GNLSE(host) curves and marking 'FIT run pending' in Figure 5"
        )

    fig = plt.figure(figsize=(13.8, 7.2), dpi=DPI)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.38, wspace=0.28)

    targets_m = (0.005, 0.010, 0.020, 0.030)
    for col_idx, z_t in enumerate(targets_m):
        ax = fig.add_subplot(gs[0, col_idx])
        i_r = int(np.argmin(np.abs(z_ref - z_t)))
        if has_fit:
            i_f = int(np.argmin(np.abs(z_fit - z_t)))
            z_actual_cm = z_fit[i_f] * 100.0
            ax.plot(
                sm.LAM_GRID_NM, spec_fit[i_f], color=COL_FIT, ls="-", label="FIT (main)"
            )
        else:
            z_actual_cm = z_ref[i_r] * 100.0
            _mark_fit_pending(ax, pos=(0.5, 0.5))

        ax.plot(
            sm.LAM_GRID_NM,
            spec_ref[i_r],
            color=COL_HOST,
            ls="--",
            label="GNLSE(host dz18)",
        )
        ax.set_xlim(450.0, 1400.0)
        ax.set_ylim(-50.0, 5.0)
        ax.set_xlabel("Wavelength [nm]")
        if col_idx == 0:
            ax.set_ylabel("Spectral density [dB]")
        ax.set_title(f"z = {z_actual_cm:.2f} cm")
        if col_idx == 0:
            ax.legend(loc="upper right", fontsize=8.0)

    # Bottom row: spectral evolution maps
    ax_map_fit = fig.add_subplot(gs[1, 0:2])
    ax_map_ref = fig.add_subplot(gs[1, 2:4])

    if has_fit:
        im_f = ax_map_fit.pcolormesh(
            sm.LAM_GRID_NM,
            z_fit * 100.0,
            spec_fit,
            cmap=CMAP_SPEC,
            vmin=-40.0,
            vmax=0.0,
            shading="auto",
        )
        ax_map_fit.set_ylim(float(z_fit[0] * 100.0), float(z_fit[-1] * 100.0))
        fig.colorbar(im_f, ax=ax_map_fit, label="Spectral density [dB]")
    else:
        ax_map_fit.set_ylim(float(z_ref[0] * 100.0), float(z_ref[-1] * 100.0))
        _mark_fit_pending(ax_map_fit, pos=(0.5, 0.5))

    ax_map_fit.set_xlim(450.0, 1400.0)
    ax_map_fit.set_xlabel("Wavelength [nm]")
    ax_map_fit.set_ylabel("Propagation distance z [cm]")
    ax_map_fit.set_title("(e) Full Maxwell (Wakis FIT, main)")

    im_r = ax_map_ref.pcolormesh(
        sm.LAM_GRID_NM,
        z_ref * 100.0,
        spec_ref,
        cmap=CMAP_SPEC,
        vmin=-40.0,
        vmax=0.0,
        shading="auto",
    )
    ax_map_ref.set_xlim(450.0, 1400.0)
    ax_map_ref.set_ylim(float(z_ref[0] * 100.0), float(z_ref[-1] * 100.0))
    ax_map_ref.set_xlabel("Wavelength [nm]")
    ax_map_ref.set_ylabel("Propagation distance z [cm]")
    ax_map_ref.set_title("(f) GNLSE on discrete host dispersion (dz18)")
    fig.colorbar(im_r, ax=ax_map_ref, label="Spectral density [dB]")

    out = FIG / "05_fit_vs_gnlse.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def make_06_convergence(S: dict) -> Path:
    """Figure 6: (a) FIT convergence at 1.2 cm, (b) hostref convergence at 1.2 cm, (c) grid-dispersion & shock controls.

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/06_convergence.png``.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=DPI)

    fit_specs = [
        ("dz18_short", "dz18_short", COL_FIT, "-"),
        ("dt_half_short", "dt_half_short", COL_HOST, "--"),
        ("dz12_short", "dz12_short", COL_PCF, "-."),
        ("dz9_short", "dz9_short", COL_PRED, ":"),
    ]

    # --- Panel (a): FIT spectra at z nearest 2.0 cm ---
    z_target_a = 0.012  # end of the 1.2 cm convergence runs
    any_fit_missing = False
    z_a_actual_cm = None
    for run_name, _, col, ls in fit_specs:
        fpath = DATA / "fit" / f"{run_name}_reduced.npz"
        if fpath.exists():
            d = np.load(fpath)
            z_arr = np.asarray(d["z_m"], dtype=float)
            idx = int(np.argmin(np.abs(z_arr - z_target_a)))
            z_a_actual_cm = z_arr[idx] * 100.0
            ax_a.plot(
                sm.LAM_GRID_NM,
                np.asarray(d["spec_dB"][idx], dtype=float),
                color=col,
                ls=ls,
                label=f"FIT {run_name} ({z_arr[idx] * 100.0:.2f} cm)",
            )
        else:
            any_fit_missing = True
            print(f"WARNING: missing {fpath}; marking 'FIT run pending' in Figure 6(a)")

    if any_fit_missing:
        _mark_fit_pending(ax_a, pos=(0.5, 0.5))
    ax_a.set_xlim(450.0, 1400.0)
    ax_a.set_ylim(-50.0, 8.0)
    ax_a.set_xlabel("Wavelength [nm]")
    ax_a.set_ylabel("Spectral density [dB]")
    title_a_z = (
        f"{z_a_actual_cm:.2f}"
        if z_a_actual_cm is not None
        else f"{z_target_a * 100.0:.1f}"
    )
    ax_a.set_title(f"(a) FIT convergence (z ≈ {title_a_z} cm)")
    if ax_a.get_legend_handles_labels()[0]:
        ax_a.legend(loc="upper right", fontsize=8.0)

    # --- Panel (b): hostref spectra at z nearest 2.0 cm ---
    for _, ref_name, col, ls in fit_specs:
        d = np.load(DATA / "gnlse" / f"hostref_{ref_name}.npz")
        z_arr = np.asarray(d["z_m"], dtype=float)
        idx = int(np.argmin(np.abs(z_arr - z_target_a)))
        ax_b.plot(
            sm.LAM_GRID_NM,
            np.asarray(d["spec_dB"][idx], dtype=float),
            color=col,
            ls=ls,
            label=f"hostref {ref_name} ({z_arr[idx] * 100.0:.2f} cm)",
        )
    ax_b.set_xlim(450.0, 1400.0)
    ax_b.set_ylim(-50.0, 8.0)
    ax_b.set_xlabel("Wavelength [nm]")
    ax_b.set_ylabel("Spectral density [dB]")
    ax_b.set_title("(b) GNLSE(host) convergence")
    ax_b.legend(loc="upper right", fontsize=7.8)

    # --- Panel (c): FIT main vs hostref dz18_cont and dz18_stdshock at z nearest 3.0 cm ---
    z_target_c = 0.03
    f_main = DATA / "fit" / "main_reduced.npz"
    if f_main.exists():
        dm = np.load(f_main)
        zm = np.asarray(dm["z_m"], dtype=float)
        im = int(np.argmin(np.abs(zm - z_target_c)))
        ax_c.plot(
            sm.LAM_GRID_NM,
            np.asarray(dm["spec_dB"][im], dtype=float),
            color=COL_FIT,
            ls="-",
            label=f"FIT main ({zm[im] * 100.0:.2f} cm)",
        )
    else:
        print(f"WARNING: missing {f_main}; marking 'FIT run pending' in Figure 6(c)")
        _mark_fit_pending(ax_c, pos=(0.5, 0.5))

    for ref_key, col, ls, label_txt in (
        ("dz18", COL_HOST, "--", "hostref dz18 (discrete)"),
        ("dz18_cont", "tab:red", "-.", "hostref dz18_cont (continuous)"),
        ("dz18_stdshock", COL_PCF, ":", "hostref dz18_stdshock"),
    ):
        dr = np.load(DATA / "gnlse" / f"hostref_{ref_key}.npz")
        zr = np.asarray(dr["z_m"], dtype=float)
        ir = int(np.argmin(np.abs(zr - z_target_c)))
        z_c_cm = zr[ir] * 100.0
        ax_c.plot(
            sm.LAM_GRID_NM,
            np.asarray(dr["spec_dB"][ir], dtype=float),
            color=col,
            ls=ls,
            label=label_txt,
        )

    ax_c.set_xlim(450.0, 1400.0)
    ax_c.set_ylim(-50.0, 8.0)
    ax_c.set_xlabel("Wavelength [nm]")
    ax_c.set_ylabel("Spectral density [dB]")
    ax_c.set_title(f"(c) Grid & shock models (z = {z_c_cm:.2f} cm)")
    ax_c.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    out = FIG / "06_convergence.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def make_07_mutations(S: dict) -> Path:
    """Figure 7: (a) PCF GNLSE mutations at 5 cm, (b) N=1 phase matching at 2 cm, (c) SSFS tracks, (d) FIT kerr_off.

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/07_mutations.png``.
    """
    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=DPI)

    # --- Panel (a): PCF GNLSE at 5 cm ---
    base_d = _load_json(DATA / "gnlse" / "mut_base.json")
    ax_a.plot(
        sm.LAM_GRID_NM,
        np.asarray(base_d["spec_in_dB"], dtype=float),
        color="tab:gray",
        ls=":",
        lw=1.3,
        label="input (z = 0)",
    )
    mut_a_specs = [
        ("base", COL_PCF, "-", "base"),
        ("gamma0", COL_FIT, "--", "gamma0 (gamma = 0)"),
        ("raman0", COL_HOST, "-.", "raman0 (f_R = 0)"),
        ("b3flip", "tab:purple", ":", "b3flip (odd beta_n flipped)"),
    ]
    for k, col, ls, lab in mut_a_specs:
        md = _load_json(DATA / "gnlse" / f"mut_{k}.json")
        ax_a.plot(
            sm.LAM_GRID_NM,
            np.asarray(md["spec_end_dB"], dtype=float),
            color=col,
            ls=ls,
            label=lab,
        )

    ax_a.set_xlim(450.0, 1400.0)
    ax_a.set_ylim(-60.0, 14.0)
    ax_a.set_xlabel("Wavelength [nm]")
    ax_a.set_ylabel("Spectral density [dB]")
    ax_a.set_title(f"(a) PCF GNLSE mutations at z = {base_d['z_end_m'] * 100.0:.0f} cm")
    ax_a.legend(loc="upper right", fontsize=7.8, ncol=2)

    # --- Panel (b): clean phase-matching runs at 2 cm ---
    n1_specs = [
        ("n1", COL_PCF, "-"),
        ("n1_noshock", "tab:cyan", "--"),
        ("n1_b3flip", COL_HOST, "-."),
        ("n1_b3flip_noshock", "tab:red", ":"),
    ]
    z_n1_cm = S["gnlse_mutations"]["n1"]["z_end_m"] * 100.0
    for k, col, ls in n1_specs:
        md = _load_json(DATA / "gnlse" / f"mut_{k}.json")
        ax_b.plot(
            sm.LAM_GRID_NM,
            np.asarray(md["spec_end_dB"], dtype=float),
            color=col,
            ls=ls,
            label=k,
        )

    # Vertical dotted lines at their dw_pm_P0_nm[0] and dw_pm_linear_nm[0]
    for k, col_pm, side_tag in (
        ("n1", COL_PRED, "blue"),
        ("n1_b3flip", "tab:brown", "red"),
    ):
        pm_p0 = S["gnlse_mutations"][k]["dw_pm_P0_nm"][0]
        pm_lin = S["gnlse_mutations"][k]["dw_pm_linear_nm"][0]
        ax_b.axvline(
            pm_p0,
            color=col_pm,
            ls=":",
            lw=1.6,
            label=f"{side_tag} PM P0 ({pm_p0:.1f} nm)",
        )
        ax_b.axvline(
            pm_lin,
            color=col_pm,
            ls="--",
            lw=1.1,
            alpha=0.75,
            label=f"{side_tag} PM lin ({pm_lin:.1f} nm)",
        )

    ax_b.set_xlim(550.0, 1250.0)
    ax_b.set_ylim(-65.0, 15.0)
    ax_b.set_xlabel("Wavelength [nm]")
    ax_b.set_ylabel("Spectral density [dB]")
    ax_b.set_title(f"(b) Clean N = 1 phase matching at z = {z_n1_cm:.0f} cm")
    ax_b.legend(loc="upper right", fontsize=7.5, ncol=2)

    # --- Panel (c): soliton centre lam_c_nm vs z ---
    for m_key, col, ls, lab in (
        ("base", COL_PCF, "-", "PCF GNLSE base"),
        ("raman0", COL_PCF, ":", "PCF GNLSE raman0"),
    ):
        tr = _load_json(DATA / "gnlse" / f"mut_{m_key}.json")["track"]
        ax_c.plot(
            [r["z_m"] * 100.0 for r in tr],
            [r["lam_c_nm"] for r in tr],
            color=col,
            ls=ls,
            label=lab,
        )

    for hr_key, ls, lab in (
        ("dz18", "--", "hostref dz18"),
        ("dz18_raman0", "-.", "hostref dz18_raman0"),
    ):
        tr = _load_json(DATA / "gnlse" / f"hostref_{hr_key}.json")["track"]
        ax_c.plot(
            [r["z_m"] * 100.0 for r in tr],
            [r["lam_c_nm"] for r in tr],
            color=COL_HOST,
            ls=ls,
            label=lab,
        )

    fit_c_missing = False
    for fit_key, ls, lab in (
        ("main", "-", "FIT main"),
        ("raman_off", "--", "FIT raman_off"),
    ):
        fp = DATA / "fit" / f"{fit_key}.json"
        if fp.exists():
            tr = _load_json(fp)["track"]
            ax_c.plot(
                [r["z_m"] * 100.0 for r in tr],
                [r["lam_c_nm"] for r in tr],
                color=COL_FIT,
                ls=ls,
                label=lab,
            )
        else:
            fit_c_missing = True
            print(f"WARNING: missing {fp}; marking 'FIT run pending' in Figure 7(c)")

    if fit_c_missing:
        _mark_fit_pending(ax_c, pos=(0.5, 0.5))

    ax_c.set_xlim(0.0, float(base_d["z_end_m"] * 100.0))
    ax_c.set_xlabel("Propagation distance z [cm]")
    ax_c.set_ylabel("Tracked soliton centre [nm]")
    ax_c.set_title("(c) Soliton centre wavelength with & without Raman")
    ax_c.legend(loc="upper left", fontsize=8.0)

    # --- Panel (d): FIT kerr_off first and last spec_dB rows ---
    kerr_off_path = DATA / "fit" / "kerr_off_reduced.npz"
    if kerr_off_path.exists():
        ko = np.load(kerr_off_path)
        z_ko = np.asarray(ko["z_m"], dtype=float)
        sp_ko = np.asarray(ko["spec_dB"], dtype=float)
        ax_d.plot(
            sm.LAM_GRID_NM,
            sp_ko[0],
            color="tab:gray",
            ls="--",
            label=f"first sample (z = {z_ko[0] * 100.0:.2f} cm)",
        )
        ax_d.plot(
            sm.LAM_GRID_NM,
            sp_ko[-1],
            color=COL_FIT,
            ls="-",
            label=f"last sample (z = {z_ko[-1] * 100.0:.2f} cm)",
        )
        ax_d.legend(loc="upper right", fontsize=8.0)
    else:
        print(
            f"WARNING: missing {kerr_off_path}; marking 'FIT run pending' in Figure 7(d)"
        )
        _mark_fit_pending(ax_d, pos=(0.5, 0.5))

    ax_d.set_xlim(450.0, 1400.0)
    ax_d.set_ylim(-50.0, 5.0)
    ax_d.set_xlabel("Wavelength [nm]")
    ax_d.set_ylabel("Spectral density [dB]")
    ax_d.set_title(r"(d) FIT linear dispersive control ($\chi^{(3)} = 0$)")

    fig.tight_layout()
    out = FIG / "07_mutations.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def make_08_coherence(S: dict) -> Path:
    """Figure 8: shot-to-shot coherence |g12| and mean spectrum at 10 cm for t0 = 28.4, 56.7, 85.0 fs.

    Parameters
    ----------
    S : dict
        Parsed ``data/summary.json`` dictionary.

    Returns
    -------
    Path
        Saved PNG path ``figures/08_coherence.png``.
    """
    coh = _load_json(DATA / "gnlse" / "coherence.json")
    keys = ("28.4", "56.7", "85.0")

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.2), sharex=True, dpi=DPI)

    for idx, (ax, k) in enumerate(zip(axes, keys)):
        entry = coh[k]
        mean_spec = np.asarray(entry["mean_spec_dB"], dtype=float)
        g12_lam = np.asarray(entry["g12_lam"], dtype=float)
        n_sol = entry["N"]
        g12_avg = entry["g12_mean_weighted"]

        l1 = ax.plot(
            sm.LAM_GRID_NM,
            mean_spec,
            color=COL_PCF,
            ls="-",
            lw=1.5,
            label="Mean spectrum [dB]",
        )
        ax.set_xlim(450.0, 1400.0)
        ax.set_ylim(-50.0, 5.0)
        ax.set_ylabel("Mean spectrum [dB]", color=COL_PCF)
        ax.tick_params(axis="y", labelcolor=COL_PCF)

        ax_r = ax.twinx()
        ax_r.grid(False)
        l2 = ax_r.plot(
            sm.LAM_GRID_NM,
            g12_lam,
            color=COL_FIT,
            ls="-",
            lw=1.2,
            alpha=0.85,
            label=r"$|g_{12}|$",
        )
        ax_r.set_ylim(0.0, 1.05)
        ax_r.set_ylabel(r"Coherence $|g_{12}|$ [-]", color=COL_FIT)
        ax_r.tick_params(axis="y", labelcolor=COL_FIT)

        ax.set_title(
            f"t0 = {float(k):.1f} fs, N = {n_sol:.1f}, <|g12|> = {g12_avg:.3f}"
        )
        if idx == 0:
            lines = l1 + l2
            labels = [ln.get_label() for ln in lines]
            ax.legend(
                lines,
                labels,
                loc="lower left",
                bbox_to_anchor=(0.08, 0.04),
                fontsize=8.5,
            )

    axes[-1].set_xlabel("Wavelength [nm]")

    fig.tight_layout()
    out = FIG / "08_coherence.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Load summary data and generate all eight figures of Tutorial 3.10."""
    _apply_paper_style()
    FIG.mkdir(parents=True, exist_ok=True)
    S = _load_json(DATA / "summary.json")
    print("summary.json keys:", list(S.keys()))
    for fn in (
        make_01_setup_schematic,
        make_02_mesh_dispersion,
        make_03_gnlse_evolution,
        make_04_mechanisms,
        make_05_fit_vs_gnlse,
        make_06_convergence,
        make_07_mutations,
        make_08_coherence,
    ):
        out = fn(S)
        print(f"wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
