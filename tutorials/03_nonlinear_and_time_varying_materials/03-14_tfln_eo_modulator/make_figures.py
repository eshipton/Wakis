# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Figures of Tutorial 3.14 (thin-film lithium niobate electro-optic modulator) from ``data/``.

Every physical quantity and geometry parameter is computed from ``eo_model`` (``em``), ``td_check``
(``td``), or loaded from the Batch summaries in ``data/<group>.json`` written by ``run_sweeps.py``
and ``td_check.py``. Also writes ``figures/derived_numbers.json`` with the headline numbers quoted
in the notebook.

Usage::

    python make_figures.py            # all figures
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib

matplotlib.use("Agg")
import eo_model as em
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import td_check as td
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Ellipse, Polygon, Rectangle

DATA = HERE / "data"
FIG = HERE / "figures"
UM = 1.0e6
NM = 1.0e9

# Wang et al., Nature 562, 101 (2018), Fig. S3
WANG2018_VPIL_VCM = (2.2, 2.3, 2.8)
WANG2018_LENGTHS_MM = (5.0, 10.0, 20.0)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.6,
        "savefig.dpi": 170,
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

C_BLUE = "#0b5394"
C_RED = "#c0392b"
C_GREEN = "#2e8b57"
C_GOLD = "#d4a017"
C_MUT = "#e69f00"
C_DARK = "#111111"
C_GREY = "#555555"


def load(group):
    """Load ``data/<group>.json`` (``None`` if absent)."""
    p = DATA / f"{group}.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_td3d():
    """Load available ``data/td_3d_cpw*.json`` files keyed by integer/float cpw."""
    out = {}
    for p in sorted(DATA.glob("td_3d_cpw*.json")):
        d = json.loads(p.read_text())
        cpw = d.get("inputs", {}).get("cpw")
        if cpw is not None:
            out[round(float(cpw))] = d
    return out


def savefig(fig, name):
    """Save ``fig`` to ``figures/<name>`` and close it."""
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}")


def draw_outlines(ax, geom, color_main="k", color_sub="#666666", lw=0.9):
    """Draw the LiNbO3 rib/slab, SiO2 cladding top, and Au electrodes in micrometres."""
    g = geom
    xh = g.x_half * UM
    ts = g.t_slab * UM
    tf = g.t_film * UM
    ta = (g.t_slab + g.t_au) * UM
    yc = g.y_clad * UM
    wt = 0.5 * g.w_top * UM
    wb = 0.5 * g.w_bottom * UM
    gx = 0.5 * g.gap * UM

    # Buried oxide / film bottom (y = 0) and cladding top (y = y_clad)
    ax.plot([-xh, xh], [0.0, 0.0], color=color_main, lw=lw)
    ax.plot([-xh, xh], [yc, yc], color=color_sub, lw=0.7 * lw, ls="--")

    # Slab top + trapezoidal rib contour
    rib_x = [-xh, -wb, -wt, wt, wb, xh]
    rib_y = [ts, ts, tf, tf, ts, ts]
    ax.plot(rib_x, rib_y, color=color_main, lw=lw)
    ax.plot([-wb, wb], [ts, ts], color=color_sub, lw=0.65 * lw, ls=":")

    # Left and right gold electrodes
    for sgn in (-1.0, 1.0):
        ex = [sgn * gx, sgn * xh, sgn * xh, sgn * gx, sgn * gx]
        ey = [ts, ts, ta, ta, ts]
        ax.plot(ex, ey, color=color_main, lw=lw)


# ------------------------------------------------------------------------------------------------
def fig01_setup_schematic(geom):
    """Labelled X-cut TFLN cross-section and top-view push-pull Mach-Zehnder schematic."""
    g = geom
    ts = g.t_slab * UM
    tf = g.t_film * UM
    ta = (g.t_slab + g.t_au) * UM
    yc = g.y_clad * UM
    wt = 0.5 * g.w_top * UM
    wb = 0.5 * g.w_bottom * UM
    gx = 0.5 * g.gap * UM
    xh = gx + 1.9
    ylo, yhi = -1.05, yc + 0.55

    fig = plt.figure(figsize=(12.2, 4.7))
    ax = fig.add_axes([0.03, 0.09, 0.52, 0.82])
    ax.set_xlim(-xh - 0.25, xh + 0.25)
    ax.set_ylim(ylo, yhi)
    ax.axis("off")

    # SiO2 buried oxide (Si-free bottom domain)
    ax.add_patch(
        Rectangle((-xh, ylo + 0.1), 2 * xh, -(ylo + 0.1), fc="#e8eef5", ec="k", lw=0.8)
    )
    ax.text(
        0.0,
        0.5 * (ylo + 0.1),
        r"SiO$_2$ (buried oxide)",
        ha="center",
        va="center",
        fontsize=9,
        color="#2c3e50",
    )

    # SiO2 upper cladding
    ax.add_patch(Rectangle((-xh, 0.0), 2 * xh, yc, fc="#f4f7fb", ec="k", lw=0.8))
    ax.text(
        -3.45,
        yc - 0.14,
        r"SiO$_2$ cladding",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#2c3e50",
    )

    # X-cut LiNbO3 slab + trapezoidal rib
    ln_poly = [
        (-xh, 0.0),
        (xh, 0.0),
        (xh, ts),
        (wb, ts),
        (wt, tf),
        (-wt, tf),
        (-wb, ts),
        (-xh, ts),
    ]
    ax.add_patch(Polygon(ln_poly, closed=True, fc="#cfe2f3", ec="#073763", lw=1.1))
    ax.plot([-wb, wb], [ts, ts], color="#073763", lw=0.7, ls=":")
    ax.text(
        2.9,
        0.48 * ts,
        r"X-cut LiNbO$_3$",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#073763",
    )

    # Gold electrodes
    ax.add_patch(
        Rectangle((-xh, ts), xh - gx, ta - ts, fc="#f1c232", ec="#7f6000", lw=1.0)
    )
    ax.add_patch(
        Rectangle((gx, ts), xh - gx, ta - ts, fc="#f1c232", ec="#7f6000", lw=1.0)
    )
    ax.text(
        -0.5 * (xh + gx),
        0.5 * (ts + ta),
        "Au (signal, $+V$)",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.text(
        0.5 * (xh + gx),
        0.5 * (ts + ta),
        "Au (ground)",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
    )

    # Sketched TE00 mode ellipse inside the rib
    mode_ell = Ellipse(
        (0.0, 0.48 * tf),
        width=1.35 * wt,
        height=0.68 * tf,
        fc="#e06666",
        ec="#990000",
        lw=1.0,
        alpha=0.8,
    )
    ax.add_patch(mode_ell)
    ax.annotate(
        r"TE$_{00}$ ($E \parallel z_c$)",
        xy=(0.0, 0.62 * tf),
        xytext=(0.0, tf + 0.17),
        ha="center",
        va="bottom",
        fontsize=8.6,
        color="#990000",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#990000"},
    )

    # RF electric field arrows across the gap (E along crystal z_c = +x)
    for x0_a, x1_a, y_a in (
        (-gx + 0.12, -wt - 0.12, 0.45 * tf),
        (wt + 0.12, gx - 0.12, 0.45 * tf),
        (-gx + 0.12, -wb - 0.08, 0.72 * tf),
        (wb + 0.08, gx - 0.12, 0.72 * tf),
    ):
        ax.annotate(
            "",
            xy=(x1_a, y_a),
            xytext=(x0_a, y_a),
            arrowprops={"arrowstyle": "-|>", "lw": 1.15, "color": C_RED, "ls": "--"},
        )
    ax.text(
        -1.58,
        0.78 * tf,
        r"$\mathbf{E}_\mathrm{RF}$ ($E \parallel z_c$)",
        fontsize=8.3,
        color=C_RED,
        ha="center",
        va="bottom",
    )

    # Dimension arrows: gap g, slab thickness t_slab, film thickness t_film
    y_dim_g = yc - 0.22
    ax.annotate(
        "",
        xy=(-gx, y_dim_g),
        xytext=(gx, y_dim_g),
        arrowprops={"arrowstyle": "<->", "lw": 1.0, "color": "k"},
    )
    ax.text(
        0.0,
        y_dim_g + 0.04,
        rf"gap $g = {g.gap * UM:.0f}\ \mu$m (swept)",
        ha="center",
        va="bottom",
        fontsize=8.8,
    )

    x_dim_slab = -gx + 0.32
    ax.annotate(
        "",
        xy=(x_dim_slab, 0.0),
        xytext=(x_dim_slab, ts),
        arrowprops={"arrowstyle": "<->", "lw": 0.9, "color": "k"},
    )
    ax.text(
        x_dim_slab + 0.08,
        0.48 * ts,
        rf"$t_\mathrm{{slab}}={g.t_slab * NM:.0f}$ nm",
        ha="left",
        va="center",
        fontsize=8,
    )

    x_dim_film = wb + 0.22
    ax.annotate(
        "",
        xy=(x_dim_film, 0.0),
        xytext=(x_dim_film, tf),
        arrowprops={"arrowstyle": "<->", "lw": 0.9, "color": "k"},
    )
    ax.text(
        x_dim_film + 0.08,
        0.85 * tf,
        rf"$t_\mathrm{{film}}={g.t_film * NM:.0f}$ nm",
        ha="left",
        va="center",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=0.12",
            "fc": "#f4f7fb",
            "ec": "none",
            "alpha": 0.85,
        },
    )

    # Crystal axes triad (z_c along x, x_c along y)
    tx0, ty0 = -xh + 0.35, ylo + 0.22
    ax.annotate(
        "",
        xy=(tx0 + 0.85, ty0),
        xytext=(tx0, ty0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "k"},
    )
    ax.text(
        tx0 + 0.9,
        ty0,
        r"$x \parallel z_c$ (optic axis)",
        ha="left",
        va="center",
        fontsize=8.2,
    )
    ax.annotate(
        "",
        xy=(tx0, ty0 + 0.48),
        xytext=(tx0, ty0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "k"},
    )
    ax.text(
        tx0 + 0.08,
        ty0 + 0.48,
        r"$y \parallel x_c$",
        ha="left",
        va="center",
        fontsize=8.2,
    )
    ax.set_title(
        "(a) One modulator arm cross-section (model geometry to scale)", fontsize=10
    )

    # ---- Right panel: top view of a push-pull Mach-Zehnder interferometer ----
    bx = fig.add_axes([0.58, 0.09, 0.40, 0.82])
    bx.set_xlim(0.0, 10.0)
    bx.set_ylim(-2.8, 2.8)
    bx.axis("off")

    # GSG gold stripes (G - S - G)
    x_el0, x_el1 = 2.0, 8.0
    stripes = [
        (1.35, 0.85, "G (0 V)"),
        (-0.42, 0.84, "S ($+V$)"),
        (-2.20, 0.85, "G (0 V)"),
    ]
    for y0_s, h_s, lab in stripes:
        bx.add_patch(
            Rectangle(
                (x_el0, y0_s),
                x_el1 - x_el0,
                h_s,
                fc="#f1c232",
                ec="#7f6000",
                lw=0.9,
                alpha=0.88,
            )
        )
        bx.text(
            0.5 * (x_el0 + x_el1),
            y0_s + 0.5 * h_s,
            lab,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # Waveguide arms: input -> Y-splitter -> upper & lower arms in the two gaps -> Y-combiner -> output
    y_arm_up, y_arm_dn = 0.88, -0.88
    wg_col = "#0b5394"
    bx.plot([0.3, 1.1], [0.0, 0.0], color=wg_col, lw=2.6)
    bx.plot([1.1, 2.0], [0.0, y_arm_up], color=wg_col, lw=2.3)
    bx.plot([1.1, 2.0], [0.0, y_arm_dn], color=wg_col, lw=2.3)
    bx.plot([x_el0, x_el1], [y_arm_up, y_arm_up], color=wg_col, lw=2.5)
    bx.plot([x_el0, x_el1], [y_arm_dn, y_arm_dn], color=wg_col, lw=2.5)
    bx.plot([8.0, 8.9], [y_arm_up, 0.0], color=wg_col, lw=2.3)
    bx.plot([8.0, 8.9], [y_arm_dn, 0.0], color=wg_col, lw=2.3)
    bx.plot([8.9, 9.7], [0.0, 0.0], color=wg_col, lw=2.6)
    bx.annotate(
        "",
        xy=(0.95, 0.0),
        xytext=(0.25, 0.0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": wg_col},
    )
    bx.annotate(
        "",
        xy=(9.75, 0.0),
        xytext=(9.05, 0.0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": wg_col},
    )
    bx.text(0.6, 0.25, "in", ha="center", va="bottom", fontsize=8.5, color=wg_col)
    bx.text(9.4, 0.25, "out", ha="center", va="bottom", fontsize=8.5, color=wg_col)

    # Opposite RF field arrows in the two gaps (leaving the middle clear for the +/-Delta n labels)
    for xv in (2.45, 3.15, 6.85, 7.55):
        bx.annotate(
            "",
            xy=(xv, 1.32),
            xytext=(xv, 0.44),
            arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": C_RED},
        )
        bx.annotate(
            "",
            xy=(xv, -1.32),
            xytext=(xv, -0.44),
            arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": C_RED},
        )

    bx.text(
        5.0,
        y_arm_up + 0.14,
        r"$-\Delta n$ ($\mathbf{E}_\mathrm{RF} \parallel +z_c$)",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#990000",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.12", "fc": "w", "ec": "none", "alpha": 0.85},
    )
    bx.text(
        5.0,
        y_arm_dn - 0.14,
        r"$+\Delta n$ ($\mathbf{E}_\mathrm{RF} \parallel -z_c$)",
        ha="center",
        va="top",
        fontsize=8.3,
        color="#073763",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.12", "fc": "w", "ec": "none", "alpha": 0.85},
    )

    # Active length L bracket and crystal propagation axis triad
    bx.annotate(
        "",
        xy=(x_el0, -2.48),
        xytext=(x_el1, -2.48),
        arrowprops={"arrowstyle": "<->", "lw": 1.1, "color": "k"},
    )
    bx.text(
        0.5 * (x_el0 + x_el1),
        -2.58,
        r"length $L$ ($\Delta\varphi_\mathrm{MZM} = 2 k_0 |\Delta n_\mathrm{eff}| L$)",
        ha="center",
        va="top",
        fontsize=8.5,
    )
    bx.annotate(
        "",
        xy=(1.25, 1.95),
        xytext=(0.3, 1.95),
        arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": "k"},
    )
    bx.text(1.32, 1.95, r"$z \parallel y_c$", ha="left", va="center", fontsize=8.2)
    bx.annotate(
        "",
        xy=(0.3, 2.48),
        xytext=(0.3, 1.95),
        arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": "k"},
    )
    bx.text(0.42, 2.48, r"$x \parallel z_c$", ha="left", va="center", fontsize=8.2)
    bx.set_title("(b) Top view: push-pull GSG Mach-Zehnder modulator", fontsize=10)

    savefig(fig, "01_setup_schematic.png")


# ------------------------------------------------------------------------------------------------
def _material_rgb(fills):
    """Blend cell fill fractions (ln, au, sio2, air) into an RGB array of shape (ny-1, nx-1, 3)."""
    palette = {
        "ln": np.array([0.72, 0.85, 0.96]),
        "au": np.array([0.95, 0.78, 0.22]),
        "sio2": np.array([0.92, 0.94, 0.97]),
        "air": np.array([1.00, 1.00, 1.00]),
    }
    rgb = np.zeros((fills["ln"].shape[1], fills["ln"].shape[0], 3))
    for k, col in palette.items():
        rgb += fills[k].T[:, :, None] * col[None, None, :]
    return np.clip(rgb, 0.0, 1.0)


def _draw_grid_lines(ax, x_um, y_um, lw=0.35, alpha=0.55, color="#333333"):
    """Draw tensor-grid node lines efficiently with a LineCollection."""
    vlines = [[(xv, y_um[0]), (xv, y_um[-1])] for xv in x_um]
    hlines = [[(x_um[0], yv), (x_um[-1], yv)] for yv in y_um]
    lc = LineCollection(vlines + hlines, colors=color, linewidths=lw, alpha=alpha)
    ax.add_collection(lc)


def fig02_mesh(geom, cpw=20):
    """Graded cross-section mesh over the cell-fill material map, full domain and rib/electrode zoom."""
    x, y = em.build_mesh(geom, cpw=cpw)
    fills = em.cell_fills(geom, x, y)
    x_um, y_um = x * UM, y * UM
    rgb = _material_rgb(fills)
    h_fine_nm = em.cell_size(cpw) * NM

    fig, axs = plt.subplots(
        1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    # (a) Full cross-section domain
    ax = axs[0]
    ax.pcolormesh(x_um, y_um, rgb, shading="flat")
    _draw_grid_lines(ax, x_um, y_um, lw=0.32, alpha=0.5)
    draw_outlines(ax, geom, lw=0.9)

    zx0, zx1 = -1.0, 0.5 * geom.gap * UM + 0.45
    zy0, zy1 = -0.25, (geom.t_slab + geom.t_au) * UM + 0.25
    ax.add_patch(
        Rectangle(
            (zx0, zy0), zx1 - zx0, zy1 - zy0, fc="none", ec=C_RED, lw=1.2, ls="--"
        )
    )
    ax.text(
        0.02,
        0.97,
        f"{x.size} × {y.size} = {x.size * y.size:,} nodes\n"
        f"fine cell $h = {h_fine_nm:.1f}$ nm (cpw = {cpw})",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "fc": "w", "ec": "#cccccc", "alpha": 0.92},
    )
    for lab, col in (
        (r"LiNbO$_3$", "#b8d9f5"),
        ("Au", "#f2c738"),
        (r"SiO$_2$", "#ebeff7"),
        ("air", "#ffffff"),
    ):
        ax.plot([], [], "s", color=col, mec="k", ms=7, label=lab)
    ax.legend(loc="lower right", fontsize=8, ncol=2, framealpha=0.92)
    ax.set_xlim(x_um[0], x_um[-1])
    ax.set_ylim(y_um[0], y_um[-1])
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title("(a) Full graded cross-section grid")
    ax.grid(False)

    # (b) Zoom on the rib and inner right electrode edge
    ax = axs[1]
    ax.pcolormesh(x_um, y_um, rgb, shading="flat")
    _draw_grid_lines(ax, x_um, y_um, lw=0.55, alpha=0.65)
    draw_outlines(ax, geom, lw=1.1)
    ax.set_xlim(zx0, zx1)
    ax.set_ylim(zy0, zy1)
    ax.annotate(
        "sub-cell fill on\nsloped sidewall",
        xy=(
            -0.5 * (geom.w_top + geom.w_bottom) * 0.5 * UM,
            0.5 * (geom.t_slab + geom.t_film) * UM,
        ),
        xytext=(-0.88, 0.83),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "k"},
        bbox={"boxstyle": "round,pad=0.2", "fc": "w", "ec": "#cccccc", "alpha": 0.9},
    )
    ax.annotate(
        "inner electrode edge\n($0.5\\,h$ refinement)",
        xy=(0.5 * geom.gap * UM, 0.5 * (geom.t_slab + geom.t_film) * UM),
        xytext=(1.15, 0.83),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "k"},
        bbox={"boxstyle": "round,pad=0.2", "fc": "w", "ec": "#cccccc", "alpha": 0.9},
    )
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title("(b) Zoom: trapezoidal rib and inner Au edge")
    ax.grid(False)

    fig.tight_layout()
    savefig(fig, "02_mesh.png")


# ------------------------------------------------------------------------------------------------
def fig03_rf_field(live):
    """RF E_x map with phi contours, mid-rib horizontal profile, and conformal-map convergence."""
    rf_conv = load("rf_conv")
    if rf_conv is None:
        print("SKIP fig03: data/rf_conv.json missing")
        return

    geom = em.Geometry(**live["geometry"])
    f = live["_fields"]
    x, y, rf = f["x"], f["y"], f["rf"]
    x_um, y_um = x * UM, y * UM
    xm_um = 0.5 * (x_um[1:] + x_um[:-1])
    Ex = rf["Ex"]
    phi = rf["phi"]

    fig, axs = plt.subplots(
        1, 3, figsize=(14.4, 4.2), gridspec_kw={"width_ratios": [1.22, 1.0, 1.08]}
    )

    # (a) RF E_x map with equipotential contours of phi
    ax = axs[0]
    xlim_a = 0.5 * geom.gap * UM + 1.0
    ylim_lo, ylim_hi = -1.0, 1.6
    ix = np.abs(xm_um) <= xlim_a
    iy = (y_um >= ylim_lo) & (y_um <= ylim_hi)
    vmax = float(np.percentile(np.abs(Ex[np.ix_(ix, iy)]), 99.0))
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    pcm = ax.pcolormesh(xm_um, y_um, Ex.T, cmap="RdBu_r", norm=norm, shading="auto")
    cb = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"$E_x^\mathrm{RF}$ [V/m per V]")
    levels = np.linspace(0.08, 0.92, 8)
    ax.contour(
        x_um, y_um, phi.T, levels=levels, colors="#222222", linewidths=0.65, alpha=0.75
    )
    draw_outlines(ax, geom, lw=0.95)
    ax.set_xlim(-xlim_a, xlim_a)
    ax.set_ylim(ylim_lo, ylim_hi)
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title(r"(a) Quasi-static $E_x^\mathrm{RF}$ and $\varphi$ contours")
    ax.grid(False)

    # (b) Horizontal cut of E_x * g / V through the rib centre (y = t_film / 2)
    ax = axs[1]
    j_mid = int(np.argmin(np.abs(y - 0.5 * geom.t_film)))
    ex_norm = Ex[:, j_mid] * geom.gap
    ax.plot(
        xm_um, ex_norm, color=C_BLUE, lw=1.7, label=r"$E_x(x, t_\mathrm{film}/2)\,g/V$"
    )
    ax.axhline(1.0, color=C_GREY, lw=0.9, ls="--", label=r"uniform reference $V/g$")
    w_mid_um = 0.25 * (geom.w_top + geom.w_bottom) * UM
    ax.axvspan(-w_mid_um, w_mid_um, color="#cfe2f3", alpha=0.45, label="rib core")
    gx_um = 0.5 * geom.gap * UM
    ax.axvline(-gx_um, color=C_GOLD, lw=1.1, ls=":")
    ax.axvline(gx_um, color=C_GOLD, lw=1.1, ls=":", label="Au inner edges")
    ec0 = live["E_center_over_V_per_g"]
    ax.plot(0.0, ec0, "o", color=C_RED, ms=5.5)
    ax.annotate(
        f"rib centre: {ec0:.3f} $V/g$",
        xy=(0.0, ec0),
        xytext=(0.0, ec0 - 0.32),
        ha="center",
        fontsize=8.3,
        color=C_RED,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_RED},
    )
    ax.set_xlim(-gx_um - 0.6, gx_um + 0.6)
    ax.set_ylim(0.0, 2.2)
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$E_x^\mathrm{RF}\,g / V$ [-]")
    ax.set_title(r"(b) Mid-rib cut ($y = t_\mathrm{film}/2$)")
    ax.legend(loc="upper center", fontsize=7.6)

    # (c) Validation against the conformal map (coplanar plates on anisotropic LN / SiO2)
    ax = axs[2]
    rows = sorted(
        (r for r in rf_conv.values() if r.get("ok")), key=lambda r: r["n_per_gap"]
    )
    n_pg = np.array([r["n_per_gap"] for r in rows], dtype=float)
    err_gap = np.array([r["gap_line"] for r in rows], dtype=float)
    err_qtr = np.array([r["depth_quarter_gap"] for r in rows], dtype=float)
    ax.loglog(n_pg, err_gap, "o-", color=C_RED, mfc="w", label=r"gap line $y=0$")
    ax.loglog(n_pg, err_qtr, "s-", color=C_BLUE, mfc="w", label=r"inside LN $y=-g/4$")
    ax.loglog(
        n_pg,
        err_qtr[0] * (n_pg / n_pg[0]) ** -1.0,
        "k:",
        lw=1.0,
        label=r"$\propto N_g^{-1}$",
    )
    ax.set_xticks(n_pg.astype(int))
    ax.set_xticklabels([str(int(v)) for v in n_pg])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"cells per gap $N_g$ [-]")
    ax.set_ylabel(
        r"$\max|E_x^\mathrm{FIT} - E_x^\mathrm{exact}| / \max|E_x^\mathrm{exact}|$ [-]"
    )
    ax.set_title("(c) Conformal-map validation")
    ax.legend(loc="upper right", fontsize=7.6)

    # Inset: profile_fit vs profile_analytic at the finest N_g
    finest = rows[-1]
    ins = ax.inset_axes([0.14, 0.14, 0.48, 0.36])
    px_um = np.asarray(finest["profile_x_m"]) * UM
    p_an = np.asarray(finest["profile_analytic"]) * 1e-3
    p_fit = np.asarray(finest["profile_fit"]) * 1e-3
    ins.plot(px_um, p_an, color=C_DARK, lw=1.2, label="exact")
    ins.plot(px_um[::3], p_fit[::3], "o", color=C_BLUE, ms=3.0, mfc="w", label="FIT")
    ins.set_xlabel(r"$x$ [$\mu$m]", fontsize=6.8, labelpad=1)
    ins.set_ylabel(r"$E_x$ [kV/m]", fontsize=6.8, labelpad=1)
    ins.set_title(f"$N_g = {finest['n_per_gap']}$, $y=-g/4$", fontsize=7)
    ins.tick_params(labelsize=6.5)
    ins.legend(fontsize=6, loc="upper center", handlelength=1.2)

    fig.tight_layout()
    savefig(fig, "03_rf_field.png")


# ------------------------------------------------------------------------------------------------
def fig04_optical_mode(live):
    """TE00 intensity profile |E|^2 with outlines and cpw convergence of n_eff and V_pi L."""
    cpw_data = load("cpw")
    if cpw_data is None:
        print("SKIP fig04: data/cpw.json missing")
        return

    geom = em.Geometry(**live["geometry"])
    f = live["_fields"]
    mode = f["mode"]
    xb, yb = mode.coords["Eb"]
    xb_um, yb_um = xb * UM, yb * UM
    e_sq = np.abs(mode.e["b"]) ** 2 + np.abs(mode.e["c"]) ** 2

    fig, axs = plt.subplots(
        1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # (a) |E|^2 of TE00 on the cross-section plane
    ax = axs[0]
    pcm = ax.pcolormesh(xb_um, yb_um, (e_sq * 1e-12).T, cmap="viridis", shading="auto")
    cb = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"$|\mathbf{E}|^2$ [$10^{12}$ V$^2$/m$^2$] ($P=1$ W)")
    draw_outlines(ax, geom, color_main="#777777", color_sub="#555555", lw=0.95)
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-0.7, 1.45)
    ax.text(
        0.02,
        0.96,
        f"TE$_{{00}}$: $n_\\mathrm{{eff}} = {live['neff']:.5f}$\n"
        f"rib $|E_x|^2$ fraction = {live['rib_fraction']:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        color="w",
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "#111111",
            "ec": "#666666",
            "alpha": 0.75,
        },
    )
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title(
        r"(a) TE$_{00}$ transverse intensity $|\mathbf{E}|^2 = |e_x|^2 + |e_y|^2$"
    )
    ax.grid(False)

    # (b) Relative change of n_eff and V_pi L vs cpw w.r.t. the finest cpw
    ax = axs[1]
    rows = sorted((r for r in cpw_data.values() if r.get("ok")), key=lambda r: r["cpw"])
    ref = rows[-1]
    sub = rows[:-1]
    cpws = np.array([r["cpw"] for r in sub], dtype=float)
    neff_rel = np.array(
        [abs(r["neff"] - ref["neff"]) / ref["neff"] for r in sub], dtype=float
    )
    vpil_rel = np.array(
        [
            abs(r["vpil_mzm_Vcm"] - ref["vpil_mzm_Vcm"]) / ref["vpil_mzm_Vcm"]
            for r in sub
        ],
        dtype=float,
    )
    gam_rel = np.array(
        [abs(r["gamma_pert"] - ref["gamma_pert"]) / ref["gamma_pert"] for r in sub],
        dtype=float,
    )

    ax.loglog(
        cpws,
        neff_rel,
        "o-",
        color=C_BLUE,
        mfc="w",
        label=r"$|n_\mathrm{eff} - n_\mathrm{eff}^\mathrm{ref}| / n_\mathrm{eff}^\mathrm{ref}$",
    )
    ax.loglog(
        cpws,
        vpil_rel,
        "s-",
        color=C_RED,
        mfc="w",
        label=r"$|V_\pi L - V_\pi L^\mathrm{ref}| / V_\pi L^\mathrm{ref}$",
    )
    ax.loglog(
        cpws,
        gam_rel,
        "^--",
        color=C_GREEN,
        mfc="w",
        lw=1.1,
        label=r"$|\Gamma - \Gamma^\mathrm{ref}| / \Gamma^\mathrm{ref}$",
    )
    ax.loglog(
        cpws,
        vpil_rel[1] * (cpws / cpws[1]) ** -2.0,
        "k:",
        lw=1.0,
        label=r"$\propto \mathrm{cpw}^{-2}$",
    )
    ax.set_xticks(cpws.astype(int))
    ax.set_xticklabels([str(int(c_)) for c_ in cpws])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.text(
        0.03,
        0.05,
        f"ref (cpw = {ref['cpw']}): $n_\\mathrm{{eff}} = {ref['neff']:.5f}$, "
        f"$V_\\pi L = {ref['vpil_mzm_Vcm']:.3f}$ V·cm",
        transform=ax.transAxes,
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.22", "fc": "w", "ec": "#cccccc", "alpha": 0.9},
    )
    ax.set_xlabel("cells per wavelength in LN (cpw) [-]")
    ax.set_ylabel(f"relative difference vs cpw = {ref['cpw']} [-]")
    ax.set_title("(b) Mesh convergence at $g = 5\\,\\mu$m")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    savefig(fig, "04_optical_mode.png")


# ------------------------------------------------------------------------------------------------
def fig05_overlap(live):
    """Map of the electro-optic overlap integrand E_x^RF * |e_x|^2 with annotated Gamma and V_pi L."""
    geom = em.Geometry(**live["geometry"])
    f = live["_fields"]
    x, y, rf, mode = f["x"], f["y"], f["rf"], f["mode"]
    xm_um = 0.5 * (x[1:] + x[:-1]) * UM
    y_um = y * UM
    integ = rf["Ex"] * (np.abs(mode.e["b"][:-1, :]) ** 2)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    scale = 1e-17
    vmax = float(np.max(np.abs(integ)) * scale)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    pcm = ax.pcolormesh(
        xm_um, y_um, (integ * scale).T, cmap="RdBu_r", norm=norm, shading="auto"
    )
    cb = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"$E_x^\mathrm{RF}\,|e_x|^2$ [$10^{17}$ V$^3$/m$^3$ per V] ($P=1$ W)")
    draw_outlines(ax, geom, lw=1.0)

    ex_dn = live["exact_r33"][0]["dneff"] / live["exact_r33"][0]["V"]
    ax.text(
        0.02,
        0.96,
        f"$g = {geom.gap * UM:.1f}\\,\\mu$m, cpw = {live['cpw']}\n"
        f"$\\Gamma_\\mathrm{{pert}} = {live['gamma_pert']:.4f}$, $\\Gamma_\\mathrm{{conv}} = {live['gamma_conv']:.4f}$\n"
        f"$V_\\pi L = {live['vpil_mzm_Vcm']:.3f}$ V·cm (exact re-solve: {em.vpil_mzm_Vcm(ex_dn):.3f} V·cm)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.28", "fc": "w", "ec": "#bbbbbb", "alpha": 0.92},
    )
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-0.6, 1.4)
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title(
        r"Electro-optic overlap integrand $E_x^\mathrm{RF}(x,y)\,|e_x(x,y)|^2$"
    )
    ax.grid(False)

    fig.tight_layout()
    savefig(fig, "05_overlap.png")


# ------------------------------------------------------------------------------------------------
def fig06_vpil_vs_gap():
    """Push-pull V_pi L and overlap factors Gamma_pert, Gamma_conv vs electrode gap."""
    gap_data = load("gap")
    if gap_data is None:
        print("SKIP fig06: data/gap.json missing")
        return

    rows = sorted(
        (r for r in gap_data.values() if r.get("ok")),
        key=lambda r: r["geometry"]["gap"],
    )
    gaps_um = np.array([r["geometry"]["gap"] * UM for r in rows], dtype=float)
    vpil_pert = np.array([r["vpil_mzm_Vcm"] for r in rows], dtype=float)
    vpil_ex = np.array(
        [
            em.vpil_mzm_Vcm(r["exact_r33"][0]["dneff"] / r["exact_r33"][0]["V"])
            for r in rows
        ],
        dtype=float,
    )
    vpil_r13 = np.array(
        [em.vpil_mzm_Vcm(r["dn_per_volt_exact_r33_r13"]) for r in rows], dtype=float
    )
    g_pert = np.array([r["gamma_pert"] for r in rows], dtype=float)
    g_conv = np.array([r["gamma_conv"] for r in rows], dtype=float)
    e_cent = np.array([r["E_center_over_V_per_g"] for r in rows], dtype=float)

    fig, axs = plt.subplots(
        1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # (a) V_pi L vs gap
    ax = axs[0]
    ax.axhspan(
        min(WANG2018_VPIL_VCM),
        max(WANG2018_VPIL_VCM),
        color="#ffe599",
        alpha=0.55,
        label="Wang et al. 2018 (measured; geometry assumed here)",
    )
    ax.plot(
        gaps_um,
        vpil_pert,
        "o-",
        color=C_BLUE,
        lw=1.6,
        label=r"perturbation theory ($r_{33}$)",
    )
    ax.plot(
        gaps_um,
        vpil_ex,
        "s",
        color=C_RED,
        mfc="w",
        ms=6.2,
        mew=1.4,
        label=r"exact mode re-solve ($r_{33}$)",
    )
    ax.plot(
        gaps_um,
        vpil_r13,
        "--",
        color=C_DARK,
        lw=1.1,
        label=r"exact mode re-solve ($r_{33}+r_{13}$)",
    )
    ax.set_xlabel(r"electrode gap $g$ [$\mu$m]")
    ax.set_ylabel(r"push-pull MZM $V_\pi L$ [V$\cdot$cm]")
    ax.set_title(r"(a) Half-wave voltage-length product vs gap")
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Secondary panel: Gamma_pert and Gamma_conv vs gap
    ax = axs[1]
    ax.plot(
        gaps_um,
        g_pert,
        "o-",
        color=C_BLUE,
        label=r"$\Gamma_\mathrm{pert}$ (first-order perturbation)",
    )
    ax.plot(
        gaps_um,
        g_conv,
        "s--",
        color=C_RED,
        mfc="w",
        label=r"$\Gamma_\mathrm{conv}$ (normalised intensity)",
    )
    ax.plot(
        gaps_um,
        e_cent,
        "d:",
        color=C_GREY,
        ms=4.8,
        label=r"$E_x^\mathrm{RF}(0, t_\mathrm{film}/2)\,g/V$",
    )
    ax.set_xlabel(r"electrode gap $g$ [$\mu$m]")
    ax.set_ylabel("electro-optic overlap factor [-]")
    ax.set_title(
        r"(b) Overlap factors $\Gamma_\mathrm{pert}$ and $\Gamma_\mathrm{conv}$"
    )
    ax.set_ylim(0.45, 0.74)
    ax.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    savefig(fig, "06_vpil_vs_gap.png")


# ------------------------------------------------------------------------------------------------
def fig07_loss_tradeoff():
    """Gold absorption vs h_metal, gold absorption vs gap, and V_pi L vs loss trade-off."""
    loss_data = load("loss")
    gap_data = load("gap")
    if loss_data is None or gap_data is None:
        print("SKIP fig07: data/loss.json or data/gap.json missing")
        return

    fig, axs = plt.subplots(1, 3, figsize=(14.4, 4.2))

    # (a) Gold loss [dB/cm] vs h_metal [nm] for gaps in data/loss.json (log-log)
    ax = axs[0]
    loss_gaps_m = sorted({float(r["gap"]) for r in loss_data.values() if r.get("ok")})
    for gap_m, col, mk in zip(loss_gaps_m, (C_RED, C_BLUE), ("o-", "s-")):
        sel = sorted(
            (
                r
                for r in loss_data.values()
                if r.get("ok") and abs(r["gap"] - gap_m) < 1e-12
            ),
            key=lambda r: r["h_metal"],
        )
        hm_nm = np.array([r["h_metal"] * NM for r in sel], dtype=float)
        losses = np.array([r["loss_dB_per_cm"] for r in sel], dtype=float)
        ax.loglog(
            hm_nm, losses, mk, color=col, mfc="w", label=rf"$g = {gap_m * UM:g}\ \mu$m"
        )
    skin_nm = em.WAVELENGTH_M / (2 * np.pi * abs(np.imag(np.sqrt(em.EPS_OPT_AU)))) * NM
    ax.axvline(
        skin_nm,
        color=C_GREY,
        lw=0.9,
        ls=":",
        label=rf"Au skin depth $\delta \approx {skin_nm:.0f}$ nm",
    )
    hm_ticks = sorted(
        {float(r["h_metal"] * NM) for r in loss_data.values() if r.get("ok")}
    )
    ax.set_xticks(hm_ticks)
    ax.set_xticklabels([f"{v:g}" for v in hm_ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"gold-face cell size $h_\mathrm{Au}$ [nm]")
    ax.set_ylabel(r"gold absorption $\alpha_\mathrm{dB}$ [dB/cm]")
    ax.set_title(r"(a) Convergence with metal mesh $h_\mathrm{Au}$")
    ax.legend(loc="upper left", fontsize=7.8)

    # (b) Gold loss vs gap from data/gap.json (finest h_metal; error bar = spread over listed h_metal)
    ax = axs[1]
    rows = sorted(
        (r for r in gap_data.values() if r.get("ok")),
        key=lambda r: r["geometry"]["gap"],
    )
    gaps_um = np.array([r["geometry"]["gap"] * UM for r in rows], dtype=float)
    loss_finest = []
    err_lo = []
    err_hi = []
    for r in rows:
        l_sorted = sorted(r["loss"], key=lambda item: item["h_metal_m"])
        l_fine = l_sorted[0]["loss_dB_per_cm"]
        vals = [item["loss_dB_per_cm"] for item in l_sorted]
        loss_finest.append(l_fine)
        err_lo.append(max(0.0, l_fine - min(vals)))
        err_hi.append(max(0.0, max(vals) - l_fine))
    loss_finest = np.asarray(loss_finest, dtype=float)
    yerr = np.vstack([err_lo, err_hi])
    hm_list_nm = sorted({round(item["h_metal_m"] * NM, 2) for item in rows[0]["loss"]})
    ax.errorbar(
        gaps_um,
        loss_finest,
        yerr=yerr,
        fmt="o-",
        color=C_BLUE,
        mfc="w",
        capsize=3,
        label=f"finest $h_\\mathrm{{Au}} = {hm_list_nm[0]:g}$ nm\n(bar: spread over {', '.join(f'{v:g}' for v in hm_list_nm)} nm)",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"electrode gap $g$ [$\mu$m]")
    ax.set_ylabel(r"gold absorption $\alpha_\mathrm{dB}$ [dB/cm]")
    ax.set_title("(b) Electrode absorption vs gap")
    ax.legend(loc="upper right", fontsize=7.6)

    # (c) V_pi L vs loss with constant V*dB contours (0.1, 1, 10 V dB)
    ax = axs[2]
    vpil = np.array([r["vpil_mzm_Vcm"] for r in rows], dtype=float)
    l_grid = np.geomspace(
        max(1e-9, 0.3 * loss_finest.min()), 2.5 * loss_finest.max(), 300
    )
    for v_db, ls in ((0.1, ":"), (1.0, "--"), (10.0, "-.")):
        ax.semilogx(
            l_grid,
            v_db / l_grid,
            color=C_GREY,
            lw=0.95,
            ls=ls,
            label=f"$V_\\pi L \\cdot \\alpha = {v_db:g}$ V·dB",
        )
    ax.semilogx(
        loss_finest,
        vpil,
        "o-",
        color=C_RED,
        mfc="w",
        ms=5.5,
        label="model sweep ($g = 2.5..10\\,\\mu$m)",
    )
    for idx, (g_u, lv, vp) in enumerate(zip(gaps_um, loss_finest, vpil)):
        custom_offsets = {
            2.5: (-14, 7),
            3.0: (-18, -12),
            3.5: (5, 5),
            4.0: (-22, -11),
            4.5: (5, 4),
            5.0: (-22, -10),
            6.0: (5, 4),
            7.0: (-22, -10),
            8.0: (5, 4),
            10.0: (6, -3),
        }
        dx_pt, dy_pt = custom_offsets.get(
            round(float(g_u), 1), (4, 4) if idx % 2 == 0 else (-20, -10)
        )
        ax.annotate(
            f"{g_u:g} µm",
            xy=(lv, vp),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=7.3,
        )
    ax.set_xlim(l_grid[0], l_grid[-1])
    ax.set_ylim(0.8, 4.6)
    ax.set_xlabel(r"gold absorption $\alpha_\mathrm{dB}$ [dB/cm]")
    ax.set_ylabel(r"push-pull MZM $V_\pi L$ [V$\cdot$cm]")
    ax.set_title(r"(c) Voltage–loss trade-off ($V_\pi L \cdot \alpha_\mathrm{dB}$)")
    ax.legend(loc="upper right", fontsize=7.4)

    fig.tight_layout()
    savefig(fig, "07_loss_tradeoff.png")


# ------------------------------------------------------------------------------------------------
def fig08_td_crosscheck():
    """Time-domain cross-checks: 1D Chi2Material Pockels run (plus mutants) and 3D rib phase run."""
    td1 = load("td_1d")
    mut = load("td_1d_mutants")
    td3 = load_td3d()
    if td1 is None and not td3:
        print("SKIP fig08: data/td_1d.json and data/td_3d_cpw*.json missing")
        return

    fig, axs = plt.subplots(
        1, 3, figsize=(14.4, 4.2), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05]}
    )

    # (a) 1D: dk_meas / dk_discrete vs cpw + mutants
    ax = axs[0]
    if td1 is not None:
        cpws_1d = sorted(td1, key=float)
        x_cpw = np.array([float(k) for k in cpws_1d], dtype=float)
        ratios = np.array(
            [td1[k]["dk_meas"] / td1[k]["dk_discrete"] for k in cpws_1d], dtype=float
        )
        chi_zzz_pm_v = float(td.chi2_eo_crystal()[2, 2, 2] * 1e12)
        ax.axhline(
            1.0, color=C_GREY, lw=0.9, ls="--", label="exact discrete dispersion (1.0)"
        )
        ax.plot(
            x_cpw,
            ratios,
            "o-",
            color=C_BLUE,
            mfc="w",
            ms=6,
            label=rf"$\chi^{{(2)}}_\mathrm{{EO,zzz}} = {chi_zzz_pm_v:.1f}$ pm/V ($-\varepsilon_e^2 r_{{33}}/2$)",
        )
        if mut is not None:
            m_sf = mut.get("sign_flipped")
            if m_sf:
                r_sf = m_sf["dk_meas"] / m_sf["dk_discrete"]
                c_sf = float(m_sf["inputs"]["cpw"])
                ax.plot(
                    c_sf,
                    r_sf,
                    "v",
                    color=C_RED,
                    ms=7.5,
                    label=f"mutant: sign flipped ({r_sf:+.3f})",
                )
            m_f1 = mut.get("factor_1")
            if m_f1:
                r_f1 = m_f1["dk_meas"] / m_f1["dk_discrete"]
                c_f1 = float(m_f1["inputs"]["cpw"])
                ax.plot(
                    c_f1,
                    r_f1,
                    "^",
                    color=C_MUT,
                    ms=7.5,
                    label=f"mutant: factor 1 ({r_f1:+.3f})",
                )
        max_dev = float(np.max(np.abs(ratios - 1.0)))
        ax.text(
            0.03,
            0.34,
            f"max $|\\Delta k_\\mathrm{{meas}}/\\Delta k_\\mathrm{{disc}} - 1| = {max_dev:.2e}$",
            transform=ax.transAxes,
            fontsize=7.8,
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": "w",
                "ec": "#cccccc",
                "alpha": 0.9,
            },
        )
        ax.set_xticks(x_cpw.astype(int))
    ax.set_ylim(-1.35, 2.35)
    ax.set_xlabel("cells per wavelength in LN (cpw) [-]")
    ax.set_ylabel(r"$\Delta k_\mathrm{meas} / \Delta k_\mathrm{discrete}$ [-]")
    ax.set_title(r"(a) 1D TD: discrete dispersion & mutants")
    ax.legend(loc="lower right", fontsize=7.4)

    # (a, part 2) 1D: dn_meas_over_k0 vs cpw with horizontal lines for continuum & first-order
    ax = axs[1]
    if td1 is not None:
        cpws_1d = sorted(td1, key=float)
        x_cpw = np.array([float(k) for k in cpws_1d], dtype=float)
        dn_meas = (
            np.array([td1[k]["dn_meas_over_k0"] for k in cpws_1d], dtype=float) * 1e3
        )
        dn_disc = (
            np.array(
                [
                    td1[k]["dk_discrete"] / (2 * np.pi / em.WAVELENGTH_M)
                    for k in cpws_1d
                ],
                dtype=float,
            )
            * 1e3
        )
        dn_cont = float(td1[cpws_1d[0]]["dn_exact_continuum"]) * 1e3
        dn_first = float(td1[cpws_1d[0]]["dn_first_order"]) * 1e3
        ax.plot(
            x_cpw,
            dn_meas,
            "o-",
            color=C_BLUE,
            mfc="w",
            ms=6,
            label=r"1D TD lock-in $\Delta k_\mathrm{meas}/k_0$",
        )
        ax.plot(
            x_cpw,
            dn_disc,
            "s:",
            color=C_DARK,
            mfc="none",
            ms=5.5,
            label=r"discrete leapfrog $\Delta k_\mathrm{disc}/k_0$",
        )
        ax.axhline(
            dn_cont, color=C_RED, lw=1.2, ls="--", label=r"continuum exact $\Delta n_e$"
        )
        ax.axhline(
            dn_first,
            color=C_GREEN,
            lw=1.1,
            ls="-.",
            label=r"first order $-\frac{1}{2}n_e^3 r_{33} E_b$",
        )
        ax.set_xticks(x_cpw.astype(int))
    ax.set_xlabel("cells per wavelength in LN (cpw) [-]")
    ax.set_ylabel(r"index shift $\Delta n_e$ [$10^{-3}$]")
    ax.set_title(r"(b) 1D TD: convergence to continuum $\Delta n_e$")
    ax.legend(loc="lower right", fontsize=7.4)

    # (b) 3D: dneff_td and dneff_mode_exact vs cpw
    ax = axs[2]
    if td3:
        cpws_3d = sorted(td3)
        c3 = np.array(cpws_3d, dtype=float)
        dn_td = np.array([td3[k]["dneff_td"] for k in cpws_3d], dtype=float) * 1e3
        dn_ex = (
            np.array([td3[k]["dneff_mode_exact"] for k in cpws_3d], dtype=float) * 1e3
        )
        dn_pt = (
            np.array([td3[k]["dneff_pert_transverse"] for k in cpws_3d], dtype=float)
            * 1e3
        )
        ax.plot(
            c3,
            dn_td,
            "o-",
            color=C_BLUE,
            mfc="w",
            ms=6,
            label=r"3D FIT time-domain $\Delta n_\mathrm{eff}^\mathrm{TD}$",
        )
        ax.plot(
            c3,
            dn_ex,
            "s--",
            color=C_RED,
            mfc="none",
            ms=6,
            label=r"mode re-solve $\Delta n_\mathrm{eff}^\mathrm{exact}$",
        )
        ax.plot(
            c3,
            dn_pt,
            "^:",
            color=C_GREEN,
            ms=5.5,
            label=r"first-order transverse $\Delta n_\mathrm{eff}^\mathrm{pert}$",
        )
        ax.set_xticks(c3.astype(int))
        ratios_3d = [td3[k]["dneff_td"] / td3[k]["dneff_mode_exact"] for k in cpws_3d]
        ax.text(
            0.03,
            0.96,
            "TD / mode-exact: "
            + ", ".join(f"{r:.4f} (cpw {k})" for k, r in zip(cpws_3d, ratios_3d)),
            transform=ax.transAxes,
            fontsize=7.5,
            va="top",
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": "w",
                "ec": "#cccccc",
                "alpha": 0.9,
            },
        )
    else:
        print(
            "note: data/td_3d_cpw*.json missing; panel (c) shows mode-solver reference from data/cpw.json"
        )
        cpw_data = load("cpw")
        if cpw_data is not None:
            rows = sorted(
                (r for r in cpw_data.values() if r.get("ok")), key=lambda r: r["cpw"]
            )
            c_all = np.array([r["cpw"] for r in rows], dtype=float)
            dn_ex = (
                np.array([r["dn_per_volt_exact_r33_r13"] for r in rows], dtype=float)
                * 1e5
            )
            dn_pt = np.array([r["dn_per_volt_pert"] for r in rows], dtype=float) * 1e5
            ax.plot(
                c_all,
                dn_ex,
                "s--",
                color=C_RED,
                mfc="w",
                label=r"mode re-solve $\partial n_\mathrm{eff}/\partial V$ ($r_{33}+r_{13}$)",
            )
            ax.plot(
                c_all,
                dn_pt,
                "o-",
                color=C_BLUE,
                mfc="w",
                label=r"transverse perturbation ($r_{33}$)",
            )
            ax.set_ylabel(r"$\partial n_\mathrm{eff}/\partial V$ [$10^{-5}$ V$^{-1}$]")
        ax.text(
            0.5,
            0.5,
            "data/td_3d_cpw*.json not present\n(run batch_build.sh td3d)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.2,
            bbox={
                "boxstyle": "round,pad=0.3",
                "fc": "#fff8dc",
                "ec": "#cccccc",
                "alpha": 0.92,
            },
        )
    ax.set_xlabel("cells per wavelength in LN (cpw) [-]")
    if td3:
        v3 = float(td3[cpws_3d[0]]["inputs"]["volts"])
        ax.set_ylabel(rf"$\Delta n_\mathrm{{eff}}$ at {v3:g} V [$10^{{-3}}$]")
    ax.set_title(r"(c) 3D rib: TD phase shift vs mode solver")
    ax.legend(loc="lower right", fontsize=7.4)

    fig.tight_layout()
    savefig(fig, "08_td_crosscheck.png")


# ------------------------------------------------------------------------------------------------
def compute_derived_numbers(geom_ref):
    """Build the dictionary written to ``figures/derived_numbers.json`` from ``data/*.json``."""
    derived = {}

    gap_data = load("gap")
    if gap_data is not None:
        rows = sorted(
            (r for r in gap_data.values() if r.get("ok")),
            key=lambda r: r["geometry"]["gap"],
        )
        for r in rows:
            if abs(r["geometry"]["gap"] - geom_ref.gap) < 1e-12:
                derived["gap_5um_cpw20"] = {
                    "vpil_mzm_Vcm": float(r["vpil_mzm_Vcm"]),
                    "gamma_pert": float(r["gamma_pert"]),
                    "gamma_conv": float(r["gamma_conv"]),
                    "neff": float(r["neff"]),
                }
                derived["gap_5um_vpil_mzm_Vcm"] = float(r["vpil_mzm_Vcm"])
                derived["gap_5um_gamma_pert"] = float(r["gamma_pert"])
                derived["gap_5um_gamma_conv"] = float(r["gamma_conv"])
                break

        vp = np.array([r["vpil_mzm_Vcm"] for r in rows], dtype=float)
        gp = np.array([r["geometry"]["gap"] for r in rows], dtype=float)
        targets = (min(WANG2018_VPIL_VCM), max(WANG2018_VPIL_VCM))
        derived["model_gap_for_vpil_m"] = {
            f"{t:.1f}": float(np.interp(t, vp, gp)) for t in targets
        }
        derived["model_gap_for_vpil_um"] = {
            f"{t:.1f}": float(np.interp(t, vp, gp) * UM) for t in targets
        }

    loss_data = load("loss")
    if loss_data is not None:
        loss_summary = {}
        loss_gaps_m = sorted(
            {float(r["gap"]) for r in loss_data.values() if r.get("ok")}
        )
        for gap_m in loss_gaps_m:
            gap_um = round(gap_m * UM)
            sel = sorted(
                (
                    r
                    for r in loss_data.values()
                    if r.get("ok") and abs(r["gap"] - gap_m) < 1e-12
                ),
                key=lambda r: r["h_metal"],
            )
            if len(sel) >= 2:
                l0 = float(sel[0]["loss_dB_per_cm"])
                l1 = float(sel[1]["loss_dB_per_cm"])
                rel_spread = abs(l0 - l1) / l0
                loss_summary[f"{gap_um}um"] = {
                    "finest_h_metal_m": float(sel[0]["h_metal"]),
                    "loss_dB_per_cm": l0,
                    "second_finest_h_metal_m": float(sel[1]["h_metal"]),
                    "second_finest_loss_dB_per_cm": l1,
                    "rel_spread_two_finest": float(rel_spread),
                }
                derived[f"loss_gap{gap_um}um_finest_dB_per_cm"] = l0
                derived[f"loss_gap{gap_um}um_rel_spread_two_finest"] = float(rel_spread)
        derived["loss"] = loss_summary

    td1 = load("td_1d")
    if td1 is not None:
        derived["td_1d_dk_ratio"] = {
            str(k): float(td1[k]["dk_meas"] / td1[k]["dk_discrete"])
            for k in sorted(td1, key=float)
        }

    td3 = load_td3d()
    derived["td_3d_dneff_ratio"] = {
        str(k): float(td3[k]["dneff_td"] / td3[k]["dneff_mode_exact"])
        for k in sorted(td3)
    }

    return derived


def main():
    geom = em.Geometry()
    live = em.analyse(geom, cpw=20, keep_fields=True)

    fig01_setup_schematic(geom)
    fig02_mesh(geom, cpw=20)
    fig03_rf_field(live)
    fig04_optical_mode(live)
    fig05_overlap(live)
    fig06_vpil_vs_gap()
    fig07_loss_tradeoff()
    fig08_td_crosscheck()

    FIG.mkdir(exist_ok=True)
    derived = compute_derived_numbers(geom)
    (FIG / "derived_numbers.json").write_text(
        json.dumps(derived, indent=1, sort_keys=True) + "\n"
    )
    print("wrote figures/derived_numbers.json")


if __name__ == "__main__":
    main()
