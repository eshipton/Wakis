# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Figures of Tutorial 3.15 (silicon-organic hybrid slot electro-optic modulator) from ``data/``.

Every physical quantity and geometry parameter is computed from ``soh_model`` (``sm``) or loaded
from the Batch summaries in ``data/<group>.json`` written by ``run_sweeps.py`` and ``td_check.py``.
Also writes ``figures/derived_numbers.json`` with the headline numbers shown on the figures and
quoted in the notebook.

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

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import soh_model as sm  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402

DATA = HERE / "data"
FIG = HERE / "figures"
UM = 1.0e6
NM = 1.0e9

# Kieninger et al., Optica 5, 739 (2018): 190 nm slot width, U_pi L = 0.32 V mm
KIENINGER2018_W_SLOT_M = 190e-9
KIENINGER2018_VPIL_VMM = 0.32
KIENINGER2018_LABEL = "Kieninger et al. 2018 (measured)"

# Doping trade-off illustration (tutorial choices; the two-level idea is from Zwickel et al., Opt. Express 28, 12951 (2020))
DOPING_RANGE_CM3 = np.logspace(16, 19, 61)
TWO_LEVEL_W_WEAK_M = 0.5e-6
TWO_LEVEL_N_WEAK_CM3 = 1.0e17
TWO_LEVEL_HEAVY_FACTOR = 10.0

C_BLUE = "#0b5394"
C_RED = "#c0392b"
C_GREEN = "#2e8b57"
C_GOLD = "#d4a017"
C_PURPLE = "#6c3483"
C_ORANGE = "#d35400"
C_DARK = "#111111"
C_GREY = "#555555"


def style():
    """Configure matplotlib rcParams for publication-style high-contrast figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.6,
            "savefig.dpi": 200,
            "figure.dpi": 120,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


style()


def load(group):
    """Load ``data/<group>.json`` (``None`` if absent)."""
    p = DATA / f"{group}.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_td3d():
    """Load available ``data/td_3d_cpw*.json`` files keyed by integer cpw."""
    out = {}
    for p in sorted(DATA.glob("td_3d_cpw*.json")):
        d = json.loads(p.read_text())
        if d.get("ok") is False:
            continue
        cpw = d.get("inputs", {}).get("cpw")
        if cpw is not None:
            out[round(float(cpw))] = d
    return out


def savefig(fig, name):
    """Save ``fig`` to ``figures/<name>`` at 200 dpi and close it."""
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print(f"wrote figures/{name}")


def draw_outlines(ax, geom, scale=UM, color_main="k", color_sub="#555555", lw=0.95):
    """
    Draw the buried-oxide top (y = 0) and the two L-shaped Si rail+slab conductors.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    geom : sm.Geometry
        Slot-waveguide cross-section geometry [m].
    scale : float
        Coordinate multiplier from metres to axis units (``UM`` for µm, ``NM`` for nm).
    """
    g = geom
    a = 0.5 * g.w_slot * scale
    xr = g.x_rail * scale
    xh = g.x_half * scale
    hr = g.h_rail * scale
    hs = g.h_slab * scale

    # Buried oxide interface across the slot
    ax.plot([-a, a], [0.0, 0.0], color=color_sub, lw=0.8 * lw, ls="--")

    # Left and right Si rail + slab outlines
    for sgn in (-1.0, 1.0):
        px = [sgn * a, sgn * xh, sgn * xh, sgn * xr, sgn * xr, sgn * a, sgn * a]
        py = [0.0, 0.0, hs, hs, hr, hr, 0.0]
        ax.plot(px, py, color=color_main, lw=lw)


# ------------------------------------------------------------------------------------------------
def fig01_setup_schematic(geom):
    """Labelled SOH slot cross-section schematic and top-view push-pull MZM schematic."""
    g = geom
    w_slot_nm = g.w_slot * NM
    w_rail_nm = g.w_rail * NM
    h_rail_nm = g.h_rail * NM
    h_slab_nm = g.h_slab * NM
    w_slab_um = g.w_slab * UM

    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(13.6, 4.9),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )

    # ---- (a) Cross-section schematic (compressed slab width so slot & rails are readable) ----
    # Schematic horizontal coordinates (arbitrary schematic units, symmetric about 0)
    a_s = 0.75
    xr_s = a_s + 1.15
    xv_s = xr_s + 2.35
    x_dom = xv_s + 0.55
    hs_s = 0.65
    hr_s = 2.05
    h_via = 2.45
    y_lo, y_hi = -1.65, 3.65

    ax.set_xlim(-x_dom - 0.15, x_dom + 0.15)
    ax.set_ylim(y_lo, y_hi)
    ax.axis("off")

    # BOX below y = 0
    ax.add_patch(
        Rectangle((-x_dom, y_lo), 2 * x_dom, -y_lo, fc="#e8eef5", ec="k", lw=0.9)
    )
    ax.text(
        0.0,
        0.52 * y_lo,
        r"SiO$_2$ buried oxide (BOX, $n = "
        f"{np.sqrt(sm.EPS_OPT_SIO2):.2f}"
        r"$)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#2c3e50",
    )

    # EO polymer upper cladding
    ax.add_patch(
        Rectangle((-x_dom, 0.0), 2 * x_dom, y_hi, fc="#f6f1fa", ec="k", lw=0.9)
    )
    ax.text(
        0.0,
        y_hi - 0.28,
        rf"EO polymer cladding (JRD1, $n_\mathrm{{EO}} = {sm.N_EO:.2f}$, $n_\mathrm{{EO}}^3 r_{{33}} = {sm.N3R33_M_PER_V * 1e12:.0f}$ pm/V)",
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color="#5b2c6f",
    )

    # Highlighted poled EO polymer inside the slot
    ax.add_patch(
        Rectangle(
            (-a_s, 0.0),
            2 * a_s,
            hr_s,
            fc="#fadbd8",
            ec="#c0392b",
            lw=1.1,
            ls="--",
        )
    )
    ax.text(
        0.0,
        hr_s + 0.14,
        "poled EO slot",
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=C_RED,
    )

    # Left and right doped-Si rail + slab polygons
    for sgn in (-1.0, 1.0):
        si_poly = [
            (sgn * a_s, 0.0),
            (sgn * x_dom, 0.0),
            (sgn * x_dom, hs_s),
            (sgn * xr_s, hs_s),
            (sgn * xr_s, hr_s),
            (sgn * a_s, hr_s),
        ]
        ax.add_patch(Polygon(si_poly, closed=True, fc="#a9cce3", ec="#0b5394", lw=1.15))

    ax.text(
        -0.5 * (a_s + xr_s),
        0.52 * hr_s,
        "$n$-Si\nrail\n($+U$)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#073763",
    )
    ax.text(
        0.5 * (a_s + xr_s),
        0.52 * hr_s,
        "$n$-Si\nrail\n($0$ V)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#073763",
    )
    ax.text(
        -0.5 * (xr_s + xv_s),
        0.5 * hs_s,
        "doped Si slab",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#073763",
    )
    ax.text(
        0.5 * (xr_s + xv_s),
        0.5 * hs_s,
        "doped Si slab",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#073763",
    )

    # Metal vias / electrodes at the outer domain edges
    ax.add_patch(
        Rectangle(
            (-x_dom, hs_s),
            x_dom - xv_s,
            h_via - hs_s,
            fc="#f1c232",
            ec="#7f6000",
            lw=1.0,
        )
    )
    ax.add_patch(
        Rectangle(
            (xv_s, hs_s),
            x_dom - xv_s,
            h_via - hs_s,
            fc="#f1c232",
            ec="#7f6000",
            lw=1.0,
        )
    )
    ax.text(
        -0.5 * (xv_s + x_dom),
        0.5 * (hs_s + h_via),
        "metal\nvia\n$+U$",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
    )
    ax.text(
        0.5 * (xv_s + x_dom),
        0.5 * (hs_s + h_via),
        "metal\nvia\n$0$ V",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
    )

    # RF field arrows and poling direction inside the slot
    for y_a in (0.38 * hr_s, 0.72 * hr_s):
        ax.annotate(
            "",
            xy=(a_s - 0.08, y_a),
            xytext=(-a_s + 0.08, y_a),
            arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": C_RED},
        )
    ax.text(
        0.0,
        0.84 * hr_s,
        r"$\mathbf{E}_\mathrm{RF}$",
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=C_RED,
    )
    ax.annotate(
        "",
        xy=(a_s - 0.1, 0.15 * hr_s),
        xytext=(-a_s + 0.1, 0.15 * hr_s),
        arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": C_PURPLE, "ls": ":"},
    )
    ax.text(
        0.0,
        0.18 * hr_s,
        r"$\hat{\mathbf{a}}_\mathrm{pol}$",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=C_PURPLE,
        fontweight="bold",
    )

    # Dimension arrows: w_slot, w_rail, h_rail, h_slab, w_slab (all numbers from sm.Geometry)
    # 1) w_slot (below slot in BOX)
    y_ws = -0.32
    ax.annotate(
        "",
        xy=(-a_s, y_ws),
        xytext=(a_s, y_ws),
        arrowprops={"arrowstyle": "<->", "lw": 1.0, "color": "k"},
    )
    ax.text(
        0.0,
        y_ws - 0.08,
        rf"$w_\mathrm{{slot}} = {w_slot_nm:.0f}$ nm",
        ha="center",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.12", "fc": "#e8eef5", "ec": "none"},
    )

    # 2) w_rail (above right rail)
    y_wr = hr_s + 0.42
    ax.annotate(
        "",
        xy=(a_s, y_wr),
        xytext=(xr_s, y_wr),
        arrowprops={"arrowstyle": "<->", "lw": 1.0, "color": "k"},
    )
    ax.text(
        0.5 * (a_s + xr_s),
        y_wr + 0.08,
        rf"$w_\mathrm{{rail}} = {w_rail_nm:.0f}$ nm",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )

    # 3) h_rail (to the right of the right rail, above the right slab)
    x_hr = xr_s + 0.32
    ax.annotate(
        "",
        xy=(x_hr, 0.0),
        xytext=(x_hr, hr_s),
        arrowprops={"arrowstyle": "<->", "lw": 1.0, "color": "k"},
    )
    ax.text(
        x_hr + 0.12,
        0.64 * hr_s,
        rf"$h_\mathrm{{rail}} = {h_rail_nm:.0f}$ nm",
        ha="left",
        va="center",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.12", "fc": "#f6f1fa", "ec": "none"},
    )

    # 4) h_slab (near outer right slab, with label in BOX below)
    x_hs = xv_s - 0.35
    ax.annotate(
        "",
        xy=(x_hs, 0.0),
        xytext=(x_hs, hs_s),
        arrowprops={"arrowstyle": "<->", "lw": 0.95, "color": "k"},
    )
    ax.annotate(
        rf"$h_\mathrm{{slab}} = {h_slab_nm:.0f}$ nm",
        xy=(x_hs, 0.0),
        xytext=(x_hs - 0.15, -0.48),
        ha="center",
        va="top",
        fontsize=8.1,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "k"},
        bbox={"boxstyle": "round,pad=0.1", "fc": "#e8eef5", "ec": "none"},
    )

    # 5) w_slab (above left slab, between via and left rail)
    y_wsl = hs_s + 0.55
    ax.annotate(
        "",
        xy=(-xv_s, y_wsl),
        xytext=(-xr_s, y_wsl),
        arrowprops={"arrowstyle": "<->", "lw": 1.0, "color": "k"},
    )
    ax.text(
        -0.5 * (xv_s + xr_s),
        y_wsl + 0.08,
        rf"$w_\mathrm{{slab}} = {w_slab_um:.2f}\ \mu$m",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )

    # Coordinate axes triad in BOX corner
    tx0, ty0 = -x_dom + 0.35, y_lo + 0.25
    ax.annotate(
        "",
        xy=(tx0 + 0.75, ty0),
        xytext=(tx0, ty0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": "k"},
    )
    ax.text(tx0 + 0.82, ty0, r"$x$", ha="left", va="center", fontsize=8.3)
    ax.annotate(
        "",
        xy=(tx0, ty0 + 0.55),
        xytext=(tx0, ty0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": "k"},
    )
    ax.text(tx0 + 0.08, ty0 + 0.55, r"$y$", ha="left", va="center", fontsize=8.3)
    ax.set_title("(a) SOH slot-waveguide phase shifter cross-section")

    # ---- (b) Top view: push-pull GSG Mach-Zehnder modulator ----
    bx.set_xlim(0.0, 10.6)
    bx.set_ylim(-3.1, 3.1)
    bx.axis("off")

    x_el0, x_el1 = 2.4, 8.2
    # GSG gold electrodes: G (top), S (middle), G (bottom)
    stripes = [
        (1.55, 0.85, "G ($0$ V)"),
        (-0.42, 0.84, "S ($+U$)"),
        (-2.40, 0.85, "G ($0$ V)"),
    ]
    for y0_s, h_s, lab in stripes:
        bx.add_patch(
            Rectangle(
                (x_el0, y0_s),
                x_el1 - x_el0,
                h_s,
                fc="#f1c232",
                ec="#7f6000",
                lw=0.95,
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

    # MMI splitter and combiner boxes
    y_arm_up, y_arm_dn = 0.98, -0.98
    for x_mmi, lab_mmi in ((1.05, "MMI\nsplitter"), (8.75, "MMI\ncombiner")):
        bx.add_patch(
            FancyBboxPatch(
                (x_mmi, -0.52),
                0.8,
                1.04,
                boxstyle="round,pad=0.06",
                fc="#d6eaf8",
                ec=C_BLUE,
                lw=1.1,
            )
        )
        bx.text(
            x_mmi + 0.4,
            0.0,
            lab_mmi,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=C_BLUE,
        )

    # Input / output waveguides and arrows
    bx.plot([0.2, 1.05], [0.0, 0.0], color=C_BLUE, lw=2.6)
    bx.plot([9.55, 10.4], [0.0, 0.0], color=C_BLUE, lw=2.6)
    bx.annotate(
        "",
        xy=(0.95, 0.0),
        xytext=(0.15, 0.0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": C_BLUE},
    )
    bx.annotate(
        "",
        xy=(10.45, 0.0),
        xytext=(9.65, 0.0),
        arrowprops={"arrowstyle": "-|>", "lw": 1.5, "color": C_BLUE},
    )
    bx.text(
        0.55,
        0.22,
        "light in",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=C_BLUE,
        fontweight="bold",
    )
    bx.text(
        10.0,
        0.22,
        "light out",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=C_BLUE,
        fontweight="bold",
    )

    # S-bends from MMI to the two slot arms
    for y_a in (y_arm_up, y_arm_dn):
        bx.plot([1.85, x_el0], [0.28 * np.sign(y_a), y_a], color=C_BLUE, lw=2.1)
        bx.plot([x_el1, 8.75], [y_a, 0.28 * np.sign(y_a)], color=C_BLUE, lw=2.1)
        # Double rail + polymer slot along the active region
        bx.add_patch(
            Rectangle(
                (x_el0, y_a - 0.11),
                x_el1 - x_el0,
                0.22,
                fc="#fadbd8",
                ec="none",
                alpha=0.9,
            )
        )
        bx.plot([x_el0, x_el1], [y_a + 0.11, y_a + 0.11], color=C_BLUE, lw=1.8)
        bx.plot([x_el0, x_el1], [y_a - 0.11, y_a - 0.11], color=C_BLUE, lw=1.8)

    # Poling arrows (same direction in both slots: downward) and RF arrows (opposite: push-pull)
    for xv in (2.85, 3.55):
        # Poling arrows: same direction (-y) in both arms
        bx.annotate(
            "",
            xy=(xv, y_arm_up - 0.45),
            xytext=(xv, y_arm_up + 0.45),
            arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": C_PURPLE, "ls": ":"},
        )
        bx.annotate(
            "",
            xy=(xv, y_arm_dn - 0.45),
            xytext=(xv, y_arm_dn + 0.45),
            arrowprops={"arrowstyle": "-|>", "lw": 1.2, "color": C_PURPLE, "ls": ":"},
        )
    bx.text(
        3.2,
        0.0,
        r"$\hat{\mathbf{a}}_\mathrm{pol}$ (same)",
        ha="center",
        va="center",
        fontsize=7.8,
        color=C_PURPLE,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.12", "fc": "#f1c232", "ec": "none"},
    )

    for xv in (7.05, 7.75):
        # RF arrows: from S (+U) toward G (0 V), so opposite in the two arms
        bx.annotate(
            "",
            xy=(xv, y_arm_up + 0.48),
            xytext=(xv, y_arm_up - 0.48),
            arrowprops={"arrowstyle": "-|>", "lw": 1.25, "color": C_RED},
        )
        bx.annotate(
            "",
            xy=(xv, y_arm_dn - 0.48),
            xytext=(xv, y_arm_dn + 0.48),
            arrowprops={"arrowstyle": "-|>", "lw": 1.25, "color": C_RED},
        )
    bx.text(
        7.4,
        0.0,
        r"$\mathbf{E}_\mathrm{RF}$ (push-pull)",
        ha="center",
        va="center",
        fontsize=7.8,
        color=C_RED,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.12", "fc": "#f1c232", "ec": "none"},
    )

    # Opposite index shifts in the two arms
    bx.text(
        5.3,
        y_arm_up + 0.16,
        r"$+\Delta n_\mathrm{eff}$ ($\mathbf{E}_\mathrm{RF} \uparrow\downarrow \hat{\mathbf{a}}_\mathrm{pol}$)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=C_BLUE,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.1", "fc": "w", "ec": "none", "alpha": 0.9},
    )
    bx.text(
        5.3,
        y_arm_dn - 0.16,
        r"$-\Delta n_\mathrm{eff}$ ($\mathbf{E}_\mathrm{RF} \parallel \hat{\mathbf{a}}_\mathrm{pol}$)",
        ha="center",
        va="top",
        fontsize=8.0,
        color=C_RED,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.1", "fc": "w", "ec": "none", "alpha": 0.9},
    )

    # Active length L arrow
    bx.annotate(
        "",
        xy=(x_el0, -2.68),
        xytext=(x_el1, -2.68),
        arrowprops={"arrowstyle": "<->", "lw": 1.1, "color": "k"},
    )
    bx.text(
        0.5 * (x_el0 + x_el1),
        -2.78,
        r"active length $L$ (push-pull: $U_\pi L = \lambda w_\mathrm{slot} / [2 n_\mathrm{EO}^3 r_{33} \Gamma]$)",
        ha="center",
        va="top",
        fontsize=8.2,
    )
    bx.set_title("(b) Top view: push-pull GSG Mach-Zehnder modulator")

    savefig(fig, "01_setup_schematic.png")


# ------------------------------------------------------------------------------------------------
def _material_rgb(masks):
    """Map primary-cell masks ('si', 'box', 'eo', 'slot') to an RGB image (ny-1, nx-1, 3)."""
    palette = {
        "box": np.array([0.90, 0.93, 0.97]),
        "eo": np.array([0.97, 0.95, 0.98]),
        "slot": np.array([0.99, 0.84, 0.82]),
        "si": np.array([0.64, 0.80, 0.92]),
    }
    ny1, nx1 = masks["si"].shape[1], masks["si"].shape[0]
    rgb = np.ones((ny1, nx1, 3))
    for k in ("box", "eo", "slot", "si"):
        sel = masks[k].T
        rgb[sel] = palette[k]
    return rgb


def _draw_grid_lines(ax, x_coord, y_coord, lw=0.35, alpha=0.55, color="#333333"):
    """Draw tensor-grid node lines efficiently with a LineCollection."""
    vlines = [[(xv, y_coord[0]), (xv, y_coord[-1])] for xv in x_coord]
    hlines = [[(x_coord[0], yv), (x_coord[-1], yv)] for yv in y_coord]
    lc = LineCollection(vlines + hlines, colors=color, linewidths=lw, alpha=alpha)
    ax.add_collection(lc)


def fig02_mesh(geom, cpw=20, n_slot=16):
    """Graded cross-section mesh over the material map: full domain and slot zoom."""
    x, y = sm.build_mesh(geom, cpw=cpw, n_slot=n_slot)
    masks = sm.cell_masks(geom, x, y)
    rgb = _material_rgb(masks)

    h_si_nm = sm.cell_size(cpw) * NM
    in_slot = (x >= -0.5 * geom.w_slot - 1e-12) & (x <= 0.5 * geom.w_slot + 1e-12)
    n_slot_actual = int(np.sum(in_slot) - 1)
    dx_slot_nm = float(np.mean(np.diff(x[in_slot]))) * NM

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12.6, 4.6),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.3, 1.0]},
    )

    # (a) Full cross-section domain in µm
    ax = axs[0]
    x_um, y_um = x * UM, y * UM
    ax.pcolormesh(x_um, y_um, rgb, shading="flat")
    _draw_grid_lines(ax, x_um, y_um, lw=0.32, alpha=0.52)
    draw_outlines(ax, geom, scale=UM, lw=0.95)

    zx0_nm, zx1_nm = -380.0, 380.0
    zy0_nm, zy1_nm = -80.0, 300.0
    ax.add_patch(
        Rectangle(
            (zx0_nm * 1e-3, zy0_nm * 1e-3),
            (zx1_nm - zx0_nm) * 1e-3,
            (zy1_nm - zy0_nm) * 1e-3,
            fc="none",
            ec=C_RED,
            lw=1.3,
            ls="--",
        )
    )
    ax.text(
        0.02,
        0.96,
        f"{x.size} × {y.size} = {x.size * y.size:,} nodes\n"
        f"Si wave cell $h_\\mathrm{{Si}} = {h_si_nm:.1f}$ nm (cpw = {cpw})\n"
        f"slot: {n_slot_actual} cells, $h_\\mathrm{{slot}} = {dx_slot_nm:.2f}$ nm",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.25", "fc": "w", "ec": "#cccccc", "alpha": 0.93},
    )
    for lab, col in (
        ("Si (rail + slab)", "#a3cceb"),
        ("EO polymer (slot)", "#fcd6d1"),
        ("EO polymer (cladding)", "#f7f2fa"),
        (r"SiO$_2$ (BOX)", "#e6edf7"),
    ):
        ax.plot([], [], "s", color=col, mec="k", ms=7, label=lab)
    ax.legend(loc="lower right", fontsize=7.8, ncol=2, framealpha=0.93)
    ax.set_xlim(x_um[0], x_um[-1])
    ax.set_ylim(y_um[0], y_um[-1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    ax.set_title("(a) Full graded cross-section mesh")
    ax.grid(False)

    # (b) Zoom on the slot and rails in nm
    ax = axs[1]
    x_nm, y_nm = x * NM, y * NM
    ax.pcolormesh(x_nm, y_nm, rgb, shading="flat")
    _draw_grid_lines(ax, x_nm, y_nm, lw=0.6, alpha=0.68)
    draw_outlines(ax, geom, scale=NM, lw=1.2)
    ax.set_xlim(zx0_nm, zx1_nm)
    ax.set_ylim(zy0_nm, zy1_nm)
    ax.set_aspect("equal", adjustable="box")

    # Annotate the number of cells across the slot and fine cell size
    y_arr = 0.5 * geom.h_rail * NM
    w_half_nm = 0.5 * geom.w_slot * NM
    ax.annotate(
        "",
        xy=(-w_half_nm, y_arr),
        xytext=(w_half_nm, y_arr),
        arrowprops={"arrowstyle": "<->", "lw": 1.2, "color": C_RED},
    )
    ax.text(
        0.0,
        y_arr + 12.0,
        f"{n_slot_actual} cells across {geom.w_slot * NM:.0f} nm slot\n"
        f"($h_\\mathrm{{slot}} = {dx_slot_nm:.2f}$ nm)",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=C_RED,
        bbox={"boxstyle": "round,pad=0.2", "fc": "w", "ec": C_RED, "alpha": 0.92},
    )
    ax.annotate(
        f"rail corner refinement\n($h_\\mathrm{{slot}} = {dx_slot_nm:.2f}$ nm)",
        xy=(-w_half_nm, geom.h_rail * NM),
        xytext=(-355.0, 248.0),
        fontsize=7.8,
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "k"},
        bbox={"boxstyle": "round,pad=0.2", "fc": "w", "ec": "#cccccc", "alpha": 0.92},
    )
    ax.set_xlabel(r"$x$ [nm]")
    ax.set_ylabel(r"$y$ [nm]")
    ax.set_title("(b) Zoom: slot and Si rails (equal aspect)")
    ax.grid(False)

    savefig(fig, "02_mesh.png")


# ------------------------------------------------------------------------------------------------
def fig03_rf_field(live):
    """
    Seven-panel electrostatic figure:
    (a) phi map, (b) |E| log map near slot, (c) mid-height E_x w / U cut (doped vs undoped Si),
    (d) es_conv C' convergence with h^(4/3), (e) es_pad C' & tau convergence,
    (f) tall-rail fringing C' - C_pp vs h_rail, (g) left-conductor column charge bar chart.
    """
    es_conv = load("es_conv")
    es_pad = load("es_pad")
    tall = load("tall")
    slot_data = load("slot")
    if any(d is None for d in (es_conv, es_pad, tall, slot_data)):
        print("SKIP fig03: missing electrostatic sweep JSON in data/")
        return

    geom = sm.Geometry(**live["geometry"])
    f = live["_fields"]
    x, y, rf, masks = f["x"], f["y"], f["rf"], f["masks"]
    diel = sm.rf_field_dielectric_si(geom, x, y, 1.0, masks=masks)
    _, _, (Ex_n, Ey_n) = sm._fields_at_all_samples(x, y, rf)
    E_mag = np.hypot(Ex_n, Ey_n)

    fig = plt.figure(figsize=(14.6, 11.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 6)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2:4])
    ax_c = fig.add_subplot(gs[0, 4:6])
    ax_d = fig.add_subplot(gs[1, 0:3])
    ax_e = fig.add_subplot(gs[1, 3:6])
    ax_f = fig.add_subplot(gs[2, 0:3])
    ax_g = fig.add_subplot(gs[2, 3:6])

    # (a) Potential map phi with conductor outlines
    x_um, y_um = x * UM, y * UM
    phi = rf["phi"]
    norm_phi = TwoSlopeNorm(vcenter=0.5, vmin=0.0, vmax=1.0)
    pcm_a = ax_a.pcolormesh(
        x_um, y_um, phi.T, cmap="RdBu_r", norm=norm_phi, shading="auto"
    )
    cb_a = fig.colorbar(pcm_a, ax=ax_a, pad=0.02, fraction=0.046)
    cb_a.set_label(r"potential $\varphi / U$ [-]")
    levels = np.linspace(0.1, 0.9, 9)
    ax_a.contour(
        x_um,
        y_um,
        phi.T,
        levels=levels,
        colors="#222222",
        linewidths=0.6,
        alpha=0.75,
    )
    draw_outlines(ax_a, geom, scale=UM, lw=0.95)
    ax_a.set_xlim(x_um[0], x_um[-1])
    ax_a.set_ylim(y_um[0], y_um[-1])
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel(r"$x$ [$\mu$m]")
    ax_a.set_ylabel(r"$y$ [$\mu$m]")
    ax_a.set_title(r"(a) Potential $\varphi(x, y)$ (doped Si rails at $U, 0$)")
    ax_a.grid(False)

    # (b) |E| map (log colour scale) near the slot in nm
    x_nm, y_nm = x * NM, y * NM
    e_norm_w = np.maximum(E_mag * geom.w_slot, 1e-3)
    pcm_b = ax_b.pcolormesh(
        x_nm,
        y_nm,
        e_norm_w.T,
        cmap="magma",
        norm=LogNorm(vmin=2e-2, vmax=float(np.max(e_norm_w))),
        shading="auto",
    )
    cb_b = fig.colorbar(pcm_b, ax=ax_b, pad=0.02, fraction=0.046)
    cb_b.set_label(r"$|\mathbf{E}_\mathrm{RF}|\,w_\mathrm{slot}/U$ [-]")
    draw_outlines(ax_b, geom, scale=NM, color_main="w", color_sub="#dddddd", lw=1.0)
    ax_b.set_xlim(-450.0, 450.0)
    ax_b.set_ylim(-140.0, 360.0)
    ax_b.set_aspect("equal", adjustable="box")
    ax_b.set_xlabel(r"$x$ [nm]")
    ax_b.set_ylabel(r"$y$ [nm]")
    ax_b.set_title(r"(b) $|\mathbf{E}_\mathrm{RF}|$ near slot (log scale)")
    ax_b.grid(False)

    # (c) Line cut of E_x * w / U along y = h_rail / 2 for doped rails vs undoped Si
    j_mid = int(np.argmin(np.abs(y - 0.5 * geom.h_rail)))
    xm_nm = 0.5 * (x[1:] + x[:-1]) * NM
    ex_doped = rf["Ex"][:, j_mid] * geom.w_slot
    ex_undoped = diel["Ex"][:, j_mid] * geom.w_slot
    ec_doped = sm.slot_centre_field(geom, x, y, rf) * geom.w_slot
    ec_undoped = sm.slot_centre_field(geom, x, y, diel) * geom.w_slot

    w_half_nm = 0.5 * geom.w_slot * NM
    ax_c.axvspan(-w_half_nm, w_half_nm, color="#fadbd8", alpha=0.45, label="slot")
    ax_c.axhline(
        1.0, color=C_GREY, lw=0.9, ls=":", label=r"ideal $U / w_\mathrm{slot}$"
    )
    ax_c.plot(
        xm_nm,
        ex_doped,
        color=C_BLUE,
        lw=1.8,
        label=f"doped Si rails (centre: {ec_doped:.3f})",
    )
    ax_c.plot(
        xm_nm,
        ex_undoped,
        color=C_RED,
        lw=1.6,
        ls="--",
        label=f"undoped Si, $\\omega\\tau \\gg 1$ (centre: {ec_undoped:.3f})",
    )
    ax_c.set_xlim(-400.0, 400.0)
    ax_c.set_ylim(-0.08, 1.32)
    ax_c.set_xlabel(r"$x$ [nm]")
    ax_c.set_ylabel(r"$E_x^\mathrm{RF}\,w_\mathrm{slot} / U$ [-]")
    ax_c.set_title(r"(c) Mid-height cut ($y = h_\mathrm{rail}/2$)")
    ax_c.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    # (d) es_conv: relative change of C' vs h_slot_m in nm (log-log) with h^(4/3) guide line
    es_rows = sorted(
        (r for r in es_conv.values() if r.get("ok")), key=lambda r: r["n_slot"]
    )
    c_finest = es_rows[-1]["C_per_m"]
    sub_es = es_rows[:-1]
    h_nm = np.array([r["h_slot_m"] * NM for r in sub_es], dtype=float)
    ns_arr = np.array([r["n_slot"] for r in sub_es], dtype=int)
    c_rel = np.array(
        [abs(r["C_per_m"] - c_finest) / c_finest for r in sub_es], dtype=float
    )
    guide_43 = c_rel[-2] * (h_nm / h_nm[-2]) ** (4.0 / 3.0)

    ax_d.loglog(
        h_nm,
        c_rel,
        "o-",
        color=C_BLUE,
        mfc="w",
        ms=6,
        label=rf"$|C' - C'_\mathrm{{finest}}| / C'_\mathrm{{finest}}$ ($N_\mathrm{{slot}}^\mathrm{{max}}={es_rows[-1]['n_slot']}$)",
    )
    ax_d.loglog(
        h_nm,
        guide_43,
        "k--",
        lw=1.1,
        label=r"$\propto h_\mathrm{slot}^{4/3}$ ($270^\circ$ rail corner)",
    )
    for xv, yv, ns_v in zip(h_nm, c_rel, ns_arr):
        dx_pt, dy_pt = (-38, 6) if ns_v == 8 else (7, -11)
        ax_d.annotate(
            f"$N_\\mathrm{{slot}}={ns_v}$",
            xy=(xv, yv),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=7.4,
        )
    ax_d.set_ylim(1.1e-4, 1.1e-2)
    ax_d.set_xlabel(r"slot cell size $h_\mathrm{slot}$ [nm]")
    ax_d.set_ylabel(r"$|C' - C'_\mathrm{finest}| / C'_\mathrm{finest}$ [-]")
    ax_d.set_title(
        rf"(d) Capacitance mesh convergence ($C'_\mathrm{{finest}} = {c_finest * 1e12:.2f}$ pF/m)"
    )
    ax_d.legend(loc="lower right", fontsize=7.8)

    # (e) es_pad.json: C', tau_Elmore, tau_lumped vs BOX/cladding extent (normalised to largest extent)
    pad_rows = sorted(
        (r for r in es_pad.values() if r.get("ok")),
        key=lambda r: -r["geometry"]["y_min"],
    )
    pad_um = np.array([-r["geometry"]["y_min"] * UM for r in pad_rows], dtype=float)
    c_norm = np.array(
        [r["C_per_m"] / pad_rows[-1]["C_per_m"] for r in pad_rows], dtype=float
    )
    te_norm = np.array(
        [r["tau_elmore_1e17_s"] / pad_rows[-1]["tau_elmore_1e17_s"] for r in pad_rows],
        dtype=float,
    )
    tl_norm = np.array(
        [r["tau_lumped_1e17_s"] / pad_rows[-1]["tau_lumped_1e17_s"] for r in pad_rows],
        dtype=float,
    )
    ax_e.axhline(1.0, color=C_GREY, lw=0.8, ls=":")
    ax_e.plot(
        pad_um,
        te_norm,
        "o-",
        color=C_BLUE,
        lw=1.8,
        label=rf"Elmore $\tau_\mathrm{{E}} / \tau_\mathrm{{E}}({pad_um[-1]:.0f}\ \mu\mathrm{{m}})$ ({pad_rows[-1]['tau_elmore_1e17_s'] * 1e12:.2f} ps)",
    )
    ax_e.plot(
        pad_um,
        c_norm,
        "s--",
        color=C_RED,
        mfc="w",
        label=rf"total $C' / C'({pad_um[-1]:.0f}\ \mu\mathrm{{m}})$ ({pad_rows[-1]['C_per_m'] * 1e12:.1f} pF/m)",
    )
    ax_e.plot(
        pad_um,
        tl_norm,
        "^:",
        color=C_GOLD,
        label=rf"lumped $2R'C' / (2R'C')({pad_um[-1]:.0f}\ \mu\mathrm{{m}})$ ({pad_rows[-1]['tau_lumped_1e17_s'] * 1e12:.2f} ps)",
    )
    ax_e.set_xticks(pad_um)
    ax_e.set_ylim(0.84, 1.03)
    ax_e.set_xlabel(
        r"BOX / cladding vertical extent $|y_\mathrm{min}| = y_\mathrm{max}$ [$\mu$m]"
    )
    ax_e.set_ylabel(f"value normalised to {pad_um[-1]:.0f} µm extent [-]")
    ax_e.set_title(
        r"(e) Domain extent: $\tau_\mathrm{Elmore}$ converges faster than $C'$"
    )
    ax_e.legend(loc="lower right", fontsize=7.6)

    # (f) tall.json: fringing capacitance C' - C_pp vs h_rail
    tall_rows = sorted(
        (r for r in tall.values() if r.get("ok")),
        key=lambda r: r["geometry"]["h_rail"],
    )
    h_rail_um = np.array([r["geometry"]["h_rail"] * UM for r in tall_rows], dtype=float)
    c_fringe_pf = np.array(
        [(r["C_per_m"] - r["C_pp_per_m"]) * 1e12 for r in tall_rows], dtype=float
    )
    c_tot_pf = np.array([r["C_per_m"] * 1e12 for r in tall_rows], dtype=float)
    c_pp_pf = np.array([r["C_pp_per_m"] * 1e12 for r in tall_rows], dtype=float)

    ax_f.plot(
        h_rail_um,
        c_fringe_pf,
        "o-",
        color=C_BLUE,
        lw=1.8,
        ms=6,
        label=r"fringing $C' - C'_\mathrm{pp}$",
    )
    ax_f.axhline(
        c_fringe_pf[-1],
        color=C_RED,
        lw=1.0,
        ls="--",
        label=f"asymptote $\\approx {c_fringe_pf[-1]:.1f}$ pF/m",
    )
    ax_f.set_xlabel(
        r"rail height $h_\mathrm{rail}$ [$\mu$m] ($w_\mathrm{slot} = 100$ nm)"
    )
    ax_f.set_ylabel(r"fringing capacitance $C' - C'_\mathrm{pp}$ [pF/m]")
    ax_f.set_ylim(80.0, 103.0)
    ax_f.set_title(
        r"(f) Tall-rail check: $C' - \varepsilon_0\varepsilon h_\mathrm{rail}/w_\mathrm{slot} \to$ const"
    )
    ax_f.legend(loc="lower right", fontsize=7.8)

    # Small inset in (f) in the open upper-right region showing total C' and C'_pp vs h_rail
    ins_f = ax_f.inset_axes([0.46, 0.51, 0.48, 0.43])
    ins_f.plot(h_rail_um, c_tot_pf, "o-", color=C_BLUE, ms=3.5, lw=1.1, label=r"$C'$")
    ins_f.plot(
        h_rail_um, c_pp_pf, "--", color=C_DARK, lw=1.0, label=r"$C'_\mathrm{pp}$"
    )
    ins_f.set_xlabel(r"$h_\mathrm{rail}$ [$\mu$m]", fontsize=7, labelpad=1)
    ins_f.set_ylabel("pF/m", fontsize=7, labelpad=1)
    ins_f.tick_params(labelsize=6.5)
    ins_f.legend(fontsize=6.5, loc="upper left", handlelength=1.2)

    # (g) Bar chart of the charge on the left conductor per x column (w = 190 nm, eps = n_EO^2)
    r190 = next(
        r
        for r in slot_data.values()
        if r.get("ok") and abs(r["geometry"]["w_slot"] - geom.w_slot) < 1e-12
    )
    rc_key = min(r190["rc"], key=lambda k: abs(float(k) - sm.EPS_RF_EO))
    rc190 = r190["rc"][rc_key]
    qx_um = np.asarray(rc190["q_x"], dtype=float) * UM
    qc_pf = np.asarray(rc190["q_col"], dtype=float) * 1e12
    q_rail_frac = float(rc190["q_rail_fraction"])

    # Compute local bar widths so bars never overlap on the graded mesh
    edges_um = np.empty(qx_um.size + 1)
    edges_um[1:-1] = 0.5 * (qx_um[:-1] + qx_um[1:])
    edges_um[0] = qx_um[0] - 0.5 * (qx_um[1] - qx_um[0])
    edges_um[-1] = qx_um[-1] + 0.5 * (qx_um[-1] - qx_um[-2])
    widths_um = 0.84 * np.diff(edges_um)

    in_rail_mask = qx_um > -geom.x_rail * UM - 1e-9
    bar_colors = [C_RED if flag else C_BLUE for flag in in_rail_mask]
    ax_g.axvspan(
        -geom.x_rail * UM,
        -0.5 * geom.w_slot * UM,
        color="#fadbd8",
        alpha=0.45,
        label=f"rail region ({q_rail_frac * 100:.1f}% of total charge)",
    )
    ax_g.bar(
        qx_um,
        qc_pf,
        width=widths_um,
        color=bar_colors,
        edgecolor="none",
        alpha=0.9,
    )
    ax_g.set_yscale("log")
    ax_g.set_ylim(0.4, 80.0)
    ax_g.set_xlim(qx_um[0] - 0.06, 0.0)
    ax_g.annotate(
        f"slot wall ($x = -{0.5 * geom.w_slot * NM:.0f}$ nm):\n"
        f"$q_\\mathrm{{col}} = {qc_pf[-1]:.1f}$ pC/(m·V)",
        xy=(qx_um[-1], qc_pf[-1]),
        xytext=(-1.05, 22.0),
        fontsize=7.8,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": C_RED},
        bbox={"boxstyle": "round,pad=0.2", "fc": "w", "ec": C_RED, "alpha": 0.92},
    )
    ax_g.text(
        0.03,
        0.93,
        f"total $\\sum q_\\mathrm{{col}} / U = {qc_pf.sum():.1f}$ pF/m\n"
        f"rail charge fraction = {q_rail_frac:.3f} ({q_rail_frac * 100:.1f}%)\n"
        f"slab fringe fraction = {1.0 - q_rail_frac:.3f} ({(1.0 - q_rail_frac) * 100:.1f}%)",
        transform=ax_g.transAxes,
        va="top",
        ha="left",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.22", "fc": "w", "ec": "#cccccc", "alpha": 0.92},
    )
    ax_g.set_xlabel(r"left-conductor column position $q_x$ [$\mu$m]")
    ax_g.set_ylabel(r"column charge $q_\mathrm{col} / U$ [pC/(m$\cdot$V)]")
    ax_g.set_title(
        rf"(g) Left-conductor charge distribution ($w_\mathrm{{slot}} = {geom.w_slot * NM:.0f}$ nm, $\varepsilon_\mathrm{{RF}} = n_\mathrm{{EO}}^2$)"
    )
    ax_g.legend(loc="lower left", fontsize=7.6)

    savefig(fig, "03_rf_field.png")


# ------------------------------------------------------------------------------------------------
def fig04_optical_mode(live):
    """
    Four-panel optical mode figure:
    (a) |E_x| map, (b) |E_y| map, (c) mid-height |E_x| cut with enhancement ratio,
    (d) conv.json relative error |ratio - exact|/exact vs h_slot with O(h) guide line.
    """
    conv_data = load("conv")
    if conv_data is None:
        print("SKIP fig04: data/conv.json missing")
        return

    geom = sm.Geometry(**live["geometry"])
    f = live["_fields"]
    x, y, mode = f["x"], f["y"], f["mode"]
    xm_nm = 0.5 * (x[1:] + x[:-1]) * NM
    y_nm = y * NM
    x_nm = x * NM
    ym_nm = 0.5 * (y[1:] + y[:-1]) * NM

    ex_abs = np.abs(mode.e["b"][:-1, :]) * 1e-6
    ey_abs = np.abs(mode.e["c"][:, :-1]) * 1e-6

    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.8), constrained_layout=True)

    # (a) |E_x| of the slot mode (perceptual cmap) with outlines
    ax = axs[0, 0]
    pcm_a = ax.pcolormesh(xm_nm, y_nm, ex_abs.T, cmap="viridis", shading="auto")
    cb_a = fig.colorbar(pcm_a, ax=ax, pad=0.02, fraction=0.046)
    cb_a.set_label(r"$|E_x|$ [MV/m] ($P = 1$ W)")
    draw_outlines(ax, geom, scale=NM, color_main="w", color_sub="#dddddd", lw=1.0)
    ax.set_xlim(-550.0, 550.0)
    ax.set_ylim(-220.0, 420.0)
    ax.set_aspect("equal", adjustable="box")
    ax.text(
        0.02,
        0.96,
        f"quasi-TE slot mode: $n_\\mathrm{{eff}} = {live['neff']:.5f}$\n"
        f"slot $|E_x|^2$ share = {live['slot_fraction_Ex2']:.3f}, "
        f"slot $|\\mathbf{{E}}|^2$ share = {live['slot_power_fraction_E2']:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        color="w",
        bbox={
            "boxstyle": "round,pad=0.22",
            "fc": "#111111",
            "ec": "#666666",
            "alpha": 0.78,
        },
    )
    ax.set_xlabel(r"$x$ [nm]")
    ax.set_ylabel(r"$y$ [nm]")
    ax.set_title(r"(a) Transverse normal component $|E_x(x, y)|$")
    ax.grid(False)

    # (b) |E_y| of the slot mode (perceptual cmap) with outlines
    ax = axs[0, 1]
    pcm_b = ax.pcolormesh(x_nm, ym_nm, ey_abs.T, cmap="viridis", shading="auto")
    cb_b = fig.colorbar(pcm_b, ax=ax, pad=0.02, fraction=0.046)
    cb_b.set_label(r"$|E_y|$ [MV/m] ($P = 1$ W)")
    draw_outlines(ax, geom, scale=NM, color_main="w", color_sub="#dddddd", lw=1.0)
    ax.set_xlim(-550.0, 550.0)
    ax.set_ylim(-220.0, 420.0)
    ax.set_aspect("equal", adjustable="box")
    ax.text(
        0.02,
        0.96,
        r"$E_y$ tangential to vertical slot walls:"
        "\ncontinuous across $x = \\pm w_\\mathrm{slot}/2$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        color="w",
        bbox={
            "boxstyle": "round,pad=0.22",
            "fc": "#111111",
            "ec": "#666666",
            "alpha": 0.78,
        },
    )
    ax.set_xlabel(r"$x$ [nm]")
    ax.set_ylabel(r"$y$ [nm]")
    ax.set_title(r"(b) Transverse vertical component $|E_y(x, y)|$")
    ax.grid(False)

    # (c) Line cut of |E_x| along y = h_rail / 2 vs x with wall positions & jump ratio annotated
    ax = axs[1, 0]
    j_mid = int(np.argmin(np.abs(y - 0.5 * geom.h_rail)))
    ex_cut = ex_abs[:, j_mid]
    ratio, _h_in, _h_out = sm.field_enhancement_ratio(geom, mode, x, y)
    exact_ratio = sm.EPS_OPT_SI / sm.EPS_OPT_EO

    w_half_nm = 0.5 * geom.w_slot * NM
    x_rail_nm = geom.x_rail * NM
    i_slot = int(np.where(xm_nm > -w_half_nm)[0][0])
    i_rail = i_slot - 1
    ex_rail_edge = float(ex_cut[i_rail])
    ex_slot_edge = float(ex_cut[i_slot])
    ex_continuum_target = ex_rail_edge * exact_ratio

    ax.axvspan(
        -w_half_nm, w_half_nm, color="#fadbd8", alpha=0.45, label="slot (EO polymer)"
    )
    ax.axvspan(-x_rail_nm, -w_half_nm, color="#d4e6f1", alpha=0.45, label="Si rails")
    ax.axvspan(w_half_nm, x_rail_nm, color="#d4e6f1", alpha=0.45)
    for xw in (-x_rail_nm, -w_half_nm, w_half_nm, x_rail_nm):
        ax.axvline(xw, color=C_GREY, lw=0.85, ls=":")

    ax.plot(xm_nm, ex_cut, color=C_BLUE, lw=1.8, label=r"$|E_x(x, h_\mathrm{rail}/2)|$")
    ax.plot(
        [xm_nm[i_rail], xm_nm[i_slot]],
        [ex_rail_edge, ex_slot_edge],
        "o",
        color=C_RED,
        ms=6,
        label=f"wall-adjacent edges (ratio = {ratio:.2f})",
    )
    ax.axhline(
        ex_continuum_target,
        color=C_GREEN,
        lw=1.2,
        ls="--",
        label=rf"$|E_x^\mathrm{{Si}}|\,\varepsilon_\mathrm{{Si}}/\varepsilon_\mathrm{{EO}}$ ($\varepsilon_\mathrm{{Si}}/\varepsilon_\mathrm{{EO}} = {exact_ratio:.2f}$)",
    )
    ax.annotate(
        f"discrete jump = {ratio:.2f}×\n(exact $\\varepsilon_\\mathrm{{Si}}/\\varepsilon_\\mathrm{{EO}} = {exact_ratio:.2f}$×)",
        xy=(xm_nm[i_slot], ex_slot_edge),
        xytext=(15.0, ex_slot_edge * 0.62),
        fontsize=8.0,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": C_RED},
        bbox={"boxstyle": "round,pad=0.2", "fc": "w", "ec": C_RED, "alpha": 0.92},
    )
    ax.set_xlim(-500.0, 500.0)
    ax.set_ylim(0.0, max(ex_continuum_target, float(np.max(ex_cut))) * 1.18)
    ax.set_xlabel(r"$x$ [nm]")
    ax.set_ylabel(r"$|E_x(x, h_\mathrm{rail}/2)|$ [MV/m]")
    ax.set_title(r"(c) Mid-height cut and $\mathbf{D}$-continuity jump at slot walls")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    # (d) conv.json: |ratio - exact| / exact vs h_slot (log-log) for both slot widths + O(h) guide
    ax = axs[1, 1]
    for w_m, col, mk in ((190e-9, C_BLUE, "o-"), (100e-9, C_RED, "s-")):
        rows = sorted(
            (
                r
                for r in conv_data.values()
                if r.get("ok") and abs(r["geometry"]["w_slot"] - w_m) < 1e-12
            ),
            key=lambda r: r["n_slot"],
        )
        hs_nm = np.array([r["h_slot_m"] * NM for r in rows], dtype=float)
        rel_err = np.array(
            [
                abs(r["enhancement_ratio"] - r["enhancement_ratio_exact"])
                / r["enhancement_ratio_exact"]
                for r in rows
            ],
            dtype=float,
        )
        ax.loglog(
            hs_nm,
            rel_err,
            mk,
            color=col,
            mfc="w",
            ms=6,
            label=rf"$w_\mathrm{{slot}} = {w_m * NM:.0f}$ nm ($N_\mathrm{{slot}} = 4..128$)",
        )
        if abs(w_m - 100e-9) < 1e-12:
            guide_h = 1.25 * rel_err[-2] * (hs_nm / hs_nm[-2]) ** 1.0
            ax.loglog(
                hs_nm,
                guide_h,
                "k:",
                lw=1.1,
                label=r"$\mathcal{O}(h_\mathrm{slot})$ first-order guide",
            )

    ax.set_xlabel(r"slot cell size $h_\mathrm{slot}$ [nm]")
    ax.set_ylabel(
        r"$|\mathrm{ratio} - \varepsilon_\mathrm{Si}/\varepsilon_\mathrm{EO}| / (\varepsilon_\mathrm{Si}/\varepsilon_\mathrm{EO})$ [-]"
    )
    ax.set_title(r"(d) First-order convergence of sidewall field jump")
    ax.legend(loc="lower right", fontsize=7.8)

    savefig(fig, "04_optical_mode.png")


# ------------------------------------------------------------------------------------------------
def fig05_overlap(live):
    """
    (a) Map of the electro-optic overlap integrand E_RF,x |e_x|^2 around the slot;
    (b) conv.json: relative change of Gamma and V_pi L vs cells across the slot.
    """
    conv_data = load("conv")
    if conv_data is None:
        print("SKIP fig05: data/conv.json missing")
        return

    geom = sm.Geometry(**live["geometry"])
    f = live["_fields"]
    x, y, rf, mode = f["x"], f["y"], f["rf"], f["mode"]
    xm_nm = 0.5 * (x[1:] + x[:-1]) * NM
    y_nm = y * NM
    integ = rf["Ex"] * (np.abs(mode.e["b"][:-1, :]) ** 2)

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12.4, 4.6),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    # (a) Map of E_x^RF |e_x|^2 zoomed around the slot
    ax = axs[0]
    scale = 1e-21
    vmax = float(np.max(np.abs(integ)) * scale)
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
    pcm = ax.pcolormesh(
        xm_nm, y_nm, (integ * scale).T, cmap="RdBu_r", norm=norm, shading="auto"
    )
    cb = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label(r"$E_x^\mathrm{RF}\,|e_x|^2$ [$10^{21}$ V$^3$/m$^3$ per V] ($P=1$ W)")
    draw_outlines(ax, geom, scale=NM, lw=1.05)

    ex_dn = live["exact_x_r33"][0]["dneff"] / live["exact_x_r33"][0]["V"]
    vpil_exact = sm.vpil_mzm_Vmm(ex_dn)
    ax.text(
        0.02,
        0.96,
        f"$w_\\mathrm{{slot}} = {geom.w_slot * NM:.0f}$ nm, cpw = {live['cpw']}, $N_\\mathrm{{slot}} = {live['n_slot']}$\n"
        f"$\\Gamma_\\mathrm{{pert}} = {live['gamma_pert']:.4f}$ ($\\Gamma_\\mathrm{{conv}} = {live['gamma_conv']:.4f}$)\n"
        f"$V_\\pi L = {live['vpil_Vmm']:.3f}$ V·mm (exact re-solve: {vpil_exact:.3f} V·mm)",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.24", "fc": "w", "ec": "#bbbbbb", "alpha": 0.92},
    )
    ax.set_xlim(-500.0, 500.0)
    ax.set_ylim(-200.0, 400.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$ [nm]")
    ax.set_ylabel(r"$y$ [nm]")
    ax.set_title(r"(a) Overlap integrand $E_x^\mathrm{RF}(x, y)\,|e_x(x, y)|^2$")
    ax.grid(False)

    # (b) conv.json: Gamma and V_pi L vs cells across the slot (relative change to finest)
    ax = axs[1]
    for w_m, col_g, col_v, mk_g, mk_v in (
        (190e-9, C_BLUE, C_RED, "o-", "s--"),
        (100e-9, C_GREEN, C_ORANGE, "^-", "d--"),
    ):
        rows = sorted(
            (
                r
                for r in conv_data.values()
                if r.get("ok") and abs(r["geometry"]["w_slot"] - w_m) < 1e-12
            ),
            key=lambda r: r["n_slot"],
        )
        ref = rows[-1]
        sub = rows[:-1]
        ns = np.array([r["n_slot"] for r in sub], dtype=float)
        g_rel = np.array(
            [abs(r["gamma_pert"] - ref["gamma_pert"]) / ref["gamma_pert"] for r in sub],
            dtype=float,
        )
        v_rel = np.array(
            [abs(r["vpil_Vmm"] - ref["vpil_Vmm"]) / ref["vpil_Vmm"] for r in sub],
            dtype=float,
        )
        w_nm = w_m * NM
        ax.loglog(
            ns,
            g_rel,
            mk_g,
            color=col_g,
            mfc="w",
            ms=6,
            label=rf"$\Gamma$, $w={w_nm:.0f}$ nm (ref {ref['gamma_pert']:.4f})",
        )
        ax.loglog(
            ns,
            v_rel,
            mk_v,
            color=col_v,
            mfc="none",
            ms=5.8,
            lw=1.2,
            label=rf"$V_\pi L$, $w={w_nm:.0f}$ nm (ref {ref['vpil_Vmm']:.3f} V·mm)",
        )

    ns_ticks = sorted(
        {
            int(r["n_slot"])
            for r in conv_data.values()
            if r.get("ok") and r["n_slot"] < 128
        }
    )
    ax.set_xticks(ns_ticks)
    ax.set_xticklabels([str(v) for v in ns_ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axhline(1e-2, color=C_GREY, lw=0.8, ls=":", label="1% level")
    ax.set_ylim(4e-4, 3.2e-2)
    ax.set_xlabel(r"cells across the slot $N_\mathrm{slot}$ [-]")
    ax.set_ylabel(r"relative difference vs $N_\mathrm{slot} = 128$ (cpw = 56) [-]")
    ax.set_title(r"(b) Convergence of $\Gamma$ and $V_\pi L$ vs $N_\mathrm{slot}$")
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    savefig(fig, "05_overlap.png")


# ------------------------------------------------------------------------------------------------
def fig06_vpil_vs_slot():
    """
    (a) V_pi L [V mm] vs slot width [nm] from slot.json for the three models + Kieninger et al. 2018;
    (b) Gamma and slot power fraction vs slot width + Gamma implied by Kieninger et al. 2018.
    """
    slot_data = load("slot")
    if slot_data is None:
        print("SKIP fig06: data/slot.json missing")
        return

    rows = sorted(
        (r for r in slot_data.values() if r.get("ok")),
        key=lambda r: r["geometry"]["w_slot"],
    )
    w_nm = np.array([r["geometry"]["w_slot"] * NM for r in rows], dtype=float)
    vpil_slot = np.array([r["vpil_Vmm"] for r in rows], dtype=float)
    vpil_full = np.array([r["vpil_full_Vmm"] for r in rows], dtype=float)
    vpil_clad = np.array([r["vpil_cladding_Vmm"] for r in rows], dtype=float)
    vpil_exact = np.array(
        [
            sm.vpil_mzm_Vmm(r["exact_x_r33"][0]["dneff"] / r["exact_x_r33"][0]["V"])
            for r in rows
        ],
        dtype=float,
    )

    g_pert = np.array([r["gamma_pert"] for r in rows], dtype=float)
    g_conv = np.array([r["gamma_conv"] for r in rows], dtype=float)
    p_slot = np.array([r["slot_power_fraction_E2"] for r in rows], dtype=float)
    g_kieninger = sm.gamma_from_vpil(KIENINGER2018_W_SLOT_M, KIENINGER2018_VPIL_VMM)

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.4),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )

    # (a) V_pi L vs slot width
    ax = axs[0]
    ax.plot(
        w_nm,
        vpil_slot,
        "o-",
        color=C_BLUE,
        lw=1.7,
        label=r"slot only ($r_{33}$ along $x$)",
    )
    ax.plot(
        w_nm,
        vpil_exact,
        "s",
        color=C_BLUE,
        mfc="w",
        ms=6.5,
        mew=1.3,
        label=r"exact mode re-solve ($U = 0.05$ V)",
    )
    ax.plot(
        w_nm,
        vpil_full,
        "--",
        color=C_DARK,
        lw=1.3,
        label=r"full poled tensor ($\hat{\mathbf{a}} \parallel \mathbf{E}$, $r_{33}+r_{13}$)",
    )
    ax.plot(
        w_nm,
        vpil_clad,
        "^-.",
        color=C_GREEN,
        mfc="w",
        ms=5.8,
        label=r"poled cladding ($r \propto |\mathbf{E}_\mathrm{pol}|$)",
    )
    ax.plot(
        KIENINGER2018_W_SLOT_M * NM,
        KIENINGER2018_VPIL_VMM,
        "*",
        color=C_RED,
        ms=11.5,
        mec="k",
        mew=0.7,
        label=KIENINGER2018_LABEL,
    )
    ax.annotate(
        f"{KIENINGER2018_LABEL}\n($w = {KIENINGER2018_W_SLOT_M * NM:.0f}$ nm, "
        f"$U_\\pi L = {KIENINGER2018_VPIL_VMM:.2f}$ V·mm)",
        xy=(KIENINGER2018_W_SLOT_M * NM, KIENINGER2018_VPIL_VMM),
        xytext=(136.0, 0.145),
        fontsize=7.8,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": C_RED},
        bbox={"boxstyle": "round,pad=0.2", "fc": "w", "ec": C_RED, "alpha": 0.92},
    )
    ax.set_xlabel(r"slot width $w_\mathrm{slot}$ [nm]")
    ax.set_ylabel(r"push-pull MZM $V_\pi L$ [V$\cdot$mm]")
    ax.set_title(r"(a) Half-wave voltage–length product vs slot width")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    # (b) Gamma and slot power fraction vs slot width
    ax = axs[1]
    ax.plot(
        w_nm,
        g_pert,
        "o-",
        color=C_BLUE,
        lw=1.7,
        label=r"electro-optic overlap $\Gamma_\mathrm{pert}$",
    )
    ax.plot(
        w_nm,
        g_conv,
        "s--",
        color=C_PURPLE,
        mfc="w",
        ms=5.5,
        label=r"conventional overlap $\Gamma_\mathrm{conv}$",
    )
    ax.plot(
        w_nm,
        p_slot,
        "d:",
        color=C_GREEN,
        ms=5.5,
        label=r"slot optical power fraction $\int_\mathrm{slot}|\mathbf{E}|^2 dA / \int|\mathbf{E}|^2 dA$",
    )
    ax.plot(
        KIENINGER2018_W_SLOT_M * NM,
        g_kieninger,
        "*",
        color=C_RED,
        ms=11.5,
        mec="k",
        mew=0.7,
        label=rf"$\Gamma$ implied by {KIENINGER2018_LABEL} ({g_kieninger:.3f})",
    )
    ax.set_xlabel(r"slot width $w_\mathrm{slot}$ [nm]")
    ax.set_ylabel("confinement / overlap factor [-]")
    ax.set_ylim(0.14, 0.27)
    ax.set_title(r"(b) Electro-optic overlap $\Gamma$ and slot confinement")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    savefig(fig, "06_vpil_vs_slot.png")


# ------------------------------------------------------------------------------------------------
def fig07_loss_bandwidth():
    """
    (a) Free-carrier loss [dB/mm] vs RC corner f_RC [GHz] (log-log) for uniform doping at
        w = 100, 150, 200 nm, plus two-level and uniform (Elmore & lumped) at w = 190 nm;
    (b) Capacitance C' vs slot width for each polymer RF permittivity, with parallel-plate dashed.
    """
    slot_data = load("slot")
    if slot_data is None:
        print("SKIP fig07: data/slot.json missing")
        return

    rows_by_w = {
        round(r["geometry"]["w_slot"] * NM): r
        for r in slot_data.values()
        if r.get("ok")
    }
    n_vec = DOPING_RANGE_CM3
    decades = (1e16, 1e17, 1e18, 1e19)
    idx_dec = [int(np.argmin(np.abs(n_vec - nd))) for nd in decades]

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(12.6, 4.7),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )

    # (a) Free-carrier loss vs RC corner f_RC
    ax = axs[0]
    uniform_specs = [
        (100, C_BLUE, "-"),
        (150, C_GREEN, "-"),
        (200, C_ORANGE, "-"),
    ]
    for w_nm_i, col, ls in uniform_specs:
        r = rows_by_w[w_nm_i]
        tc = sm.tradeoff_curve(r, n_vec)
        f_ghz = tc["f_rc_hz"] * 1e-9
        loss = tc["loss_dB_per_mm"]
        ax.loglog(
            f_ghz,
            loss,
            ls=ls,
            color=col,
            lw=1.7,
            label=f"uniform doping, $w = {w_nm_i}$ nm (Elmore)",
        )
        ax.loglog(f_ghz[idx_dec], loss[idx_dec], "o", color=col, mfc="w", ms=5.2)

    # 190 nm uniform (Elmore and lumped 2R'C') and two-level profile
    r190 = rows_by_w[190]
    tc190 = sm.tradeoff_curve(r190, n_vec)
    ax.loglog(
        tc190["f_rc_hz"] * 1e-9,
        tc190["loss_dB_per_mm"],
        color=C_PURPLE,
        lw=1.4,
        ls="-.",
        label="uniform doping, $w = 190$ nm (Elmore)",
    )
    ax.loglog(
        tc190["f_rc_lumped_hz"] * 1e-9,
        tc190["loss_dB_per_mm"],
        color=C_DARK,
        lw=1.3,
        ls="--",
        label=r"uniform doping, $w = 190$ nm (lumped $2R'C'$)",
    )
    ax.loglog(
        tc190["f_rc_lumped_hz"][idx_dec] * 1e-9,
        tc190["loss_dB_per_mm"][idx_dec],
        "s",
        color=C_DARK,
        mfc="w",
        ms=4.8,
    )

    tc_two = sm.tradeoff_curve(
        r190,
        np.full_like(n_vec, TWO_LEVEL_N_WEAK_CM3),
        TWO_LEVEL_HEAVY_FACTOR * n_vec,
        w_weak=TWO_LEVEL_W_WEAK_M,
    )
    f2_ghz = tc_two["f_rc_hz"] * 1e-9
    loss2 = tc_two["loss_dB_per_mm"]
    ax.loglog(
        f2_ghz,
        loss2,
        color=C_RED,
        lw=2.0,
        label=(
            f"two-level, $w = 190$ nm ($N_\\mathrm{{weak}} = 10^{{17}}$ cm$^{{-3}}$\n"
            f"in $w_\\mathrm{{weak}} = {TWO_LEVEL_W_WEAK_M * UM:.1f}\\ \\mu$m, $N_\\mathrm{{heavy}} = 10 N$)"
        ),
    )
    ax.loglog(f2_ghz[idx_dec], loss2[idx_dec], "D", color=C_RED, mfc="w", ms=5.5)

    # Annotate doping decades along the uniform and two-level curves
    f100_ghz = sm.tradeoff_curve(rows_by_w[100], n_vec)["f_rc_hz"] * 1e-9
    l100 = sm.tradeoff_curve(rows_by_w[100], n_vec)["loss_dB_per_mm"]
    f200_ghz = sm.tradeoff_curve(rows_by_w[200], n_vec)["f_rc_hz"] * 1e-9
    l200 = sm.tradeoff_curve(rows_by_w[200], n_vec)["loss_dB_per_mm"]
    for k_i, exp_i in zip(idx_dec, (16, 17, 18, 19)):
        if exp_i == 17:
            ax.annotate(
                rf"$N = 10^{{{exp_i}}}$ cm$^{{-3}}$",
                xy=(f100_ghz[k_i], l100[k_i]),
                xytext=(-78, 8),
                textcoords="offset points",
                fontsize=7.5,
                color=C_DARK,
                arrowprops={"arrowstyle": "->", "lw": 0.7, "color": C_BLUE},
            )
        else:
            ax.annotate(
                rf"$N = 10^{{{exp_i}}}$ cm$^{{-3}}$",
                xy=(f200_ghz[k_i], l200[k_i]),
                xytext=(8, -4),
                textcoords="offset points",
                fontsize=7.5,
                color=C_DARK,
            )
    ax.annotate(
        r"two-level $N = 10^{16}$",
        xy=(f2_ghz[idx_dec[0]], loss2[idx_dec[0]]),
        xytext=(18, -22),
        textcoords="offset points",
        fontsize=7.4,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": C_RED},
    )
    ax.annotate(
        r"two-level $N = 10^{19}$",
        xy=(f2_ghz[idx_dec[-1]], loss2[idx_dec[-1]]),
        xytext=(-82, 10),
        textcoords="offset points",
        fontsize=7.4,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": C_RED},
    )

    ax.set_xlim(2.5, 1600.0)
    ax.set_ylim(0.012, 30.0)
    ax.set_xlabel(r"RC 3 dB bandwidth $f_\mathrm{RC} = 1 / (2\pi\tau)$ [GHz]")
    ax.set_ylabel(r"free-carrier optical loss $\alpha_\mathrm{FCA}$ [dB/mm]")
    ax.set_title("(a) Free-carrier optical loss vs RC electrical bandwidth")
    ax.legend(loc="upper left", fontsize=7.1, framealpha=0.93)

    # (b) Capacitance C' vs slot width for each polymer RF permittivity in C_per_m_vs_eps
    ax = axs[1]
    rows_sorted = [rows_by_w[w] for w in sorted(rows_by_w)]
    w_all_nm = np.array(
        [r["geometry"]["w_slot"] * NM for r in rows_sorted], dtype=float
    )
    eps_keys = sorted(rows_sorted[0]["C_per_m_vs_eps"], key=float)
    cmap_eps = plt.cm.viridis(np.linspace(0.12, 0.88, len(eps_keys)))

    for k_eps, col_e in zip(eps_keys, cmap_eps):
        val_eps = float(k_eps)
        c_pf = np.array(
            [r["C_per_m_vs_eps"][k_eps] * 1e12 for r in rows_sorted], dtype=float
        )
        is_opt = abs(val_eps - sm.EPS_RF_EO) < 1e-3
        lab_e = (
            rf"$\varepsilon_\mathrm{{RF,EO}} = n_\mathrm{{EO}}^2 = {val_eps:.2f}$"
            if is_opt
            else rf"$\varepsilon_\mathrm{{RF,EO}} = {val_eps:g}$"
        )
        ax.plot(
            w_all_nm,
            c_pf,
            "o-" if is_opt else "s-",
            color=C_RED if is_opt else col_e,
            mfc="w" if not is_opt else C_RED,
            ms=5.5,
            lw=1.9 if is_opt else 1.4,
            label=lab_e,
        )

    c_pp_pf = np.array([r["C_pp_per_m"] * 1e12 for r in rows_sorted], dtype=float)
    ax.plot(
        w_all_nm,
        c_pp_pf,
        "k--",
        lw=1.3,
        label=r"parallel plate $\varepsilon_0 n_\mathrm{EO}^2 h_\mathrm{rail} / w_\mathrm{slot}$",
    )
    ax.set_xlabel(r"slot width $w_\mathrm{slot}$ [nm]")
    ax.set_ylabel(r"capacitance per unit length $C'$ [pF/m]")
    ax.set_title(
        r"(b) Slot + slab capacitance $C'$ vs $w_\mathrm{slot}$ and $\varepsilon_\mathrm{RF,EO}$"
    )
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.93)

    savefig(fig, "07_loss_bandwidth.png")


# ------------------------------------------------------------------------------------------------
def fig08_td_crosscheck():
    """
    3D time-domain cross-check (``td_check.summarize``):
    (a) Delta n_eff measured in the time domain over two references - the monitor modes solved on the
        3D grid itself (same z spacing and time step) and the cross-section re-solve (finer z spacing) -
        and the first-order formula, vs cells per wavelength;
    (b) measured phase between the two unbiased monitors (2 pi resolved) vs the monitor-mode n_eff.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("td_check_315", HERE / "td_check.py")
    tdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdm)
    td3 = load_td3d()
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    if not td3:
        for ax in axs:
            ax.text(0.5, 0.5, "time-domain runs pending", transform=ax.transAxes, ha="center", va="center")
        savefig(fig, "08_td_crosscheck.png")
        return
    cpws = sorted(td3)
    summ = {k: tdm.summarize(td3[k]) for k in cpws}
    xc = np.array(cpws, float)
    ax = axs[0]
    ax.axhline(1.0, color=C_GREY, lw=0.9, ls="--")
    ax.plot(xc, [summ[k]["ratio_td_monitor"] for k in cpws], "o-", color=C_BLUE, mfc="w", ms=6.5, lw=1.8,
            label=r"TD / monitor modes on the 3D grid (same discretisation)")
    ax.plot(xc, [summ[k]["ratio_td_cross_section"] for k in cpws], "s--", color=C_ORANGE, mfc="w", ms=6, lw=1.4,
            label=r"TD / cross-section re-solve ($\Delta z$ = smallest transverse cell)")
    ax.plot(xc, [td3[k]["dneff_pert_transverse"] / summ[k]["dneff_monitor_ref"] for k in cpws], "^:", color=C_RED,
            mfc="w", ms=6, lw=1.2, label="first-order transverse formula / monitor modes")
    ax.set_xticks(xc.astype(int))
    ax.set_xticklabels([f"{k}\n({td3[k]['inputs']['n_slot']} in slot)" for k in cpws])
    ax.set_xlabel("cells per wavelength in Si (cells across the slot)")
    ax.set_ylabel(r"$\Delta n_\mathrm{eff}$ ratio [-]")
    v = td3[cpws[0]]["inputs"]["volts"]
    ax.set_title(rf"(a) biased slot section, $U$ = {v:g} V across {td3[cpws[0]]['inputs']['w_slot_m'] * NM:.0f} nm")
    ax.legend(loc="best", fontsize=7.6, framealpha=0.92)
    ax = axs[1]
    nt = np.array([summ[k]["neff_td_unbiased_unwrapped"] for k in cpws])
    nm = np.array([summ[k]["neff_monitor_unbiased"] for k in cpws])
    ax.plot(xc, nt, "o-", color=C_BLUE, mfc="w", ms=6.5, label="TD phase delay between monitors")
    ax.plot(xc, nm, "s--", color=C_RED, mfc="w", ms=6, label="monitor mode (3D grid)")
    ax.plot(xc, [td3[k]["neff_unbiased_mode"] for k in cpws], "^:", color=C_GREY, mfc="w", ms=6,
            label="cross-section mode solver")
    ax.set_xticks(xc.astype(int))
    ax.set_xlabel("cells per wavelength in Si")
    ax.set_ylabel(r"unbiased $n_\mathrm{eff}$ [-]")
    ax.set_title("(b) unbiased effective index")
    ax.legend(loc="best", fontsize=7.6, framealpha=0.92)
    savefig(fig, "08_td_crosscheck.png")


# ------------------------------------------------------------------------------------------------
def kieninger_waterfall(kd, res="fine"):
    """Ordered Gamma steps from this tutorial's slot model to Eq. (S6) on the fabricated cross-section."""
    v, f = kd[f"step_vertical_{res}"], kd[f"step_fab_{res}"]
    return [
        ("Section 5:\nslot only, $E_x$,\nuniform $r_{33}$", v["gamma_ours"]),
        ("Eq. (S6)\nweighting\n(diagonal)", v["gamma_k_slot_diag"]),
        ("+ oblique\nterm", v["gamma_k_slot"]),
        ("+ 5° walls,\n150 nm trench\n(unpoled)", f["gamma_k_slot"]),
        ("+ poled\ntrench", f["gamma_k_slot_trench"]),
        ("+ poled cladding\n($r \\propto |E|$,\nin $A_\\mathrm{EO}$)", f["gamma_k_window"]),
    ]


def fig09_gamma_reconciliation():
    """
    (a) Waterfall of the overlap Gamma from the slot-only model to Eq. (S6) of Kieninger et al. (2018) on
    their simulated cross-section; (b) Gamma vs slot width against their Fig. S4; (c) Gamma vs n_EO against
    their Fig. S5 band.
    """
    kd = load("kieninger")
    if kd is None:
        print("SKIP fig09: data/kieninger.json missing")
        return
    ref = sm.KIENINGER_2018_SUPP
    steps = kieninger_waterfall(kd)
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True,
                            gridspec_kw={"width_ratios": [1.5, 1.0, 1.0]})
    ax = axs[0]
    prev = 0.0
    for k, (lab, g) in enumerate(steps):
        if k == 0:
            ax.bar(k, g, color=C_BLUE, width=0.62)
        else:
            lo, hi = sorted((prev, g))
            ax.bar(k, hi - lo, bottom=lo, color=C_GREEN if g >= prev else C_RED, width=0.62)
            ax.plot([k - 1.31, k + 0.31], [prev, prev], color=C_GREY, lw=0.8, ls=":")
        ax.text(k, g + 0.002, f"{g:.3f}", ha="center", va="bottom", fontsize=8.5)
        prev = g
    ax.axhline(ref["gamma_190nm"], color=C_RED, lw=1.4, ls="--")
    ax.text(-0.4, ref["gamma_190nm"] + 0.0015, f"published $\\Gamma$ = {ref['gamma_190nm']:.3f} (Kieninger et al., Fig. S5)",
            ha="left", va="bottom", color=C_RED, fontsize=8.5)
    g_impl = sm.gamma_from_vpil(190e-9, ref["u_pi_V"] * ref["length_mm"])
    ax.axhline(g_impl, color=C_GOLD, lw=1.2, ls="-.")
    ax.text(-0.4, g_impl - 0.002, f"implied by 0.315 V·mm and 2300 pm/V: {g_impl:.3f}", ha="left", va="top",
            color=C_DARK, fontsize=8)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([s[0] for s in steps], fontsize=7.6)
    ax.set_ylim(0.14, 0.225)
    ax.set_ylabel(r"interaction factor $\Gamma$ [-]")
    ax.set_title(r"(a) $\Gamma$ at $w$ = 190 nm: model steps (40 cpw, 64 cells/slot)")

    ax = axs[1]
    rows = [kd["step_fab_fine"]] + [r for k, r in kd.items() if k.startswith("w_") and r.get("ok")]
    rows.sort(key=lambda r: r["geometry"]["w_slot"])
    w = np.array([r["geometry"]["w_slot"] * NM for r in rows])
    ax.plot(w, [r["gamma_k_window"] for r in rows], "o-", color=C_BLUE, label=r"this model, Eq. (S6)")
    ax.plot(w, [r["gamma_k_slot_trench"] for r in rows], "s--", color=C_PURPLE, mfc="w",
            label="this model, slot + trench only")
    ax.plot(ref["fig_s4_w_nm"], ref["fig_s4_gamma"], "x", color=C_RED, ms=8, mew=1.8,
            label="Kieninger et al., Fig. S4 (read off)")
    ax.set_xlabel(r"slot width at half rail height $w_\mathrm{slot}$ [nm]")
    ax.set_ylabel(r"$\Gamma$ [-]")
    ax.set_title(r"(b) $\Gamma$ vs slot width ($n_\mathrm{EO}$ = 1.81)")
    ax.legend(fontsize=7.8, loc="upper right")

    ax = axs[2]
    rows = [kd["step_fab_fine"]] + [r for k, r in kd.items() if k.startswith("n_") and r.get("ok")]
    rows.sort(key=lambda r: r["n_eo"])
    n = np.array([r["n_eo"] for r in rows])
    ax.plot(n, [r["gamma_k_window"] for r in rows], "o-", color=C_BLUE, label=r"this model, Eq. (S6)")
    g0, dg = ref["gamma_190nm"], ref["dgamma_for_dn_0p1"]
    ax.errorbar([1.81], [g0], yerr=[dg], fmt="*", color=C_RED, ms=11, capsize=4,
                label=r"Fig. S5: $\Gamma$ = 0.208 $\pm$ 0.011 for $n$ = 1.81 $\pm$ 0.1")
    ax.plot([1.71, 1.91], [g0 - dg, g0 + dg], ":", color=C_RED, lw=1.0)
    ax.set_xlabel(r"EO-material index $n_\mathrm{EO}$ [-]")
    ax.set_ylabel(r"$\Gamma$ [-]")
    ax.set_title(r"(c) $\Gamma$ vs $n_\mathrm{EO}$ ($w$ = 190 nm)")
    ax.legend(fontsize=7.8, loc="upper left")
    savefig(fig, "09_gamma_reconciliation.png")


def compute_derived_numbers(geom_ref, live):
    """Build the dictionary written to ``figures/derived_numbers.json`` from ``data/*.json`` and ``live``."""
    f = live["_fields"]
    diel = sm.rf_field_dielectric_si(geom_ref, f["x"], f["y"], 1.0, masks=f["masks"])
    derived = {
        "geometry_default": {
            "w_slot_nm": float(geom_ref.w_slot * NM),
            "w_rail_nm": float(geom_ref.w_rail * NM),
            "h_rail_nm": float(geom_ref.h_rail * NM),
            "h_slab_nm": float(geom_ref.h_slab * NM),
            "w_slab_um": float(geom_ref.w_slab * UM),
        },
        "materials": {
            "n_Si": float(sm.N_SI),
            "n_EO": float(sm.N_EO),
            "eps_Si_over_eps_EO": float(sm.EPS_OPT_SI / sm.EPS_OPT_EO),
            "n3r33_pm_per_V": float(sm.N3R33_M_PER_V * 1e12),
            "r33_pm_per_V": float(sm.R33_M_PER_V * 1e12),
            "r13_pm_per_V": float(sm.R13_OVER_R33 * sm.R33_M_PER_V * 1e12),
        },
        "kieninger2018_reference": {
            "w_slot_nm": float(KIENINGER2018_W_SLOT_M * NM),
            "vpil_Vmm": float(KIENINGER2018_VPIL_VMM),
            "implied_gamma": float(
                sm.gamma_from_vpil(KIENINGER2018_W_SLOT_M, KIENINGER2018_VPIL_VMM)
            ),
        },
        "live_190nm_cpw20_ns16": {
            "nx": int(live["nx"]),
            "ny": int(live["ny"]),
            "h_slot_nm": float(live["h_slot_m"] * NM),
            "neff": float(live["neff"]),
            "slot_fraction_Ex2": float(live["slot_fraction_Ex2"]),
            "slot_power_fraction_E2": float(live["slot_power_fraction_E2"]),
            "enhancement_ratio": float(live["enhancement_ratio"]),
            "enhancement_ratio_exact": float(live["enhancement_ratio_exact"]),
            "E_centre_w_over_V_doped": float(live["E_centre_w_over_V"]),
            "E_centre_w_over_V_undoped": float(
                sm.slot_centre_field(geom_ref, f["x"], f["y"], diel) * geom_ref.w_slot
            ),
            "C_per_m_pF_per_m": float(live["C_per_m"] * 1e12),
            "C_pp_per_m_pF_per_m": float(live["C_pp_per_m"] * 1e12),
            "gamma_pert": float(live["gamma_pert"]),
            "gamma_conv": float(live["gamma_conv"]),
            "vpil_Vmm": float(live["vpil_Vmm"]),
            "vpil_full_Vmm": float(live["vpil_full_Vmm"]),
            "vpil_cladding_Vmm": float(live["vpil_cladding_Vmm"]),
        },
    }

    slot_data = load("slot")
    if slot_data is not None:
        rows = sorted(
            (r for r in slot_data.values() if r.get("ok")),
            key=lambda r: r["geometry"]["w_slot"],
        )
        derived["slot_sweep"] = {
            f"{round(r['geometry']['w_slot'] * NM)}nm": {
                "neff": float(r["neff"]),
                "gamma_pert": float(r["gamma_pert"]),
                "slot_power_fraction_E2": float(r["slot_power_fraction_E2"]),
                "vpil_Vmm": float(r["vpil_Vmm"]),
                "vpil_full_Vmm": float(r["vpil_full_Vmm"]),
                "vpil_cladding_Vmm": float(r["vpil_cladding_Vmm"]),
                "C_per_m_pF_per_m": float(r["C_per_m"] * 1e12),
                "C_pp_per_m_pF_per_m": float(r["C_pp_per_m"] * 1e12),
            }
            for r in rows
        }
        r190 = next(r for r in rows if abs(r["geometry"]["w_slot"] - 190e-9) < 1e-12)
        rc_key = min(r190["rc"], key=lambda k: abs(float(k) - sm.EPS_RF_EO))
        derived["live_190nm_cpw20_ns16"]["q_rail_fraction"] = float(
            r190["rc"][rc_key]["q_rail_fraction"]
        )

    es_conv = load("es_conv")
    if es_conv is not None:
        es_rows = sorted(
            (r for r in es_conv.values() if r.get("ok")), key=lambda r: r["n_slot"]
        )
        derived["es_conv_finest_C_pF_per_m"] = float(es_rows[-1]["C_per_m"] * 1e12)

    td3 = load_td3d()
    kd = load("kieninger")
    if kd is not None:
        ref = sm.KIENINGER_2018_SUPP
        derived["kieninger_reconciliation_190nm"] = {
            "steps": [{"step": lab.replace("\n", " "), "gamma": float(g),
                       "vpil_Vmm_at_2300": float(sm.vpil_from_gamma_Vmm(190e-9, g))} for lab, g in kieninger_waterfall(kd)],
            "published_gamma": ref["gamma_190nm"],
            "gamma_implied_0p315Vmm": float(sm.gamma_from_vpil(190e-9, ref["u_pi_V"] * ref["length_mm"])),
            "gamma_implied_0p32Vmm": float(sm.gamma_from_vpil(190e-9, ref["vpil_Vmm"])),
            "n3r33_inferred_pm_per_V": float(2300 * sm.gamma_from_vpil(190e-9, ref["u_pi_V"] * ref["length_mm"])
                                             / kd["step_fab_fine"]["gamma_k_window"]),
        }

    derived["td_3d_dneff_ratio"] = {
        str(k): float(td3[k]["dneff_td"] / td3[k]["dneff_mode_exact"])
        for k in sorted(td3)
    }
    derived["td_3d_neff_diff"] = {
        str(k): float(abs(td3[k]["neff_td_unbiased"] - td3[k]["neff_unbiased_mode"]))
        for k in sorted(td3)
    }
    return derived


def main():
    style()
    geom = sm.Geometry()
    live = sm.analyse(geom, cpw=20, n_slot=16, keep_fields=True, exact_volts=(0.05,))

    fig01_setup_schematic(geom)
    fig02_mesh(geom, cpw=20, n_slot=16)
    fig03_rf_field(live)
    fig04_optical_mode(live)
    fig05_overlap(live)
    fig06_vpil_vs_slot()
    fig07_loss_bandwidth()
    fig08_td_crosscheck()
    fig09_gamma_reconciliation()

    FIG.mkdir(exist_ok=True)
    derived = compute_derived_numbers(geom, live)
    (FIG / "derived_numbers.json").write_text(
        json.dumps(derived, indent=1, sort_keys=True) + "\n"
    )
    print("wrote figures/derived_numbers.json")


if __name__ == "__main__":
    main()
