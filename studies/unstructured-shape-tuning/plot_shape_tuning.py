# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Plot figures for the shape-derivative and derivative-tuning study
(`studies/unstructured-shape-tuning/plot_shape_tuning.py`).

Usage
-----
    python studies/unstructured-shape-tuning/plot_shape_tuning.py \
        --results FILE --outdir DIR

Generates:
    DIR/unstructured_shape_tuning_setup.png
    DIR/unstructured_shape_tuning_tracking.png
    DIR/unstructured_shape_tuning_derivative.png
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter
from matplotlib.tri import Triangulation

from wakis import figstyle

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = (
    Path(__file__).resolve().parent / "results" / "shape_tuning_study.json"
)
DEFAULT_OUTDIR = REPO_ROOT / "docs" / "img"


def _add_iris_patches(ax, info_mm: dict, face_color="#cbd5e1", edge_color="#1a1a1a"):
    """Draw the two PEC inductive irises on the mid-height (z, x) cut [mm]."""
    a = info_mm["a"]
    z1, z2, z3, z4 = info_mm["z_iris"]
    w0, w1 = info_mm["window"]
    for za, zb in ((z1, z2), (z3, z4)):
        ax.add_patch(
            Rectangle(
                (za, 0.0),
                zb - za,
                w0,
                facecolor=face_color,
                edgecolor=edge_color,
                linewidth=0.8,
                zorder=3,
            )
        )
        ax.add_patch(
            Rectangle(
                (za, w1),
                zb - za,
                a - w1,
                facecolor=face_color,
                edgecolor=edge_color,
                linewidth=0.8,
                zorder=3,
            )
        )


def plot_setup(data: dict, outdir: str) -> str:
    """
    Plot `unstructured_shape_tuning_setup.png`:
    (a) Mid-height cut schematic and mesh with ports, irises, dimensions L and w,
        morphed iris-2/port-2 overlay at k = +-2, and scale bar;
    (b) Laplace velocity field |V_len| + arrows for 'cavity_length';
    (c) Laplace velocity field |V_gap| + arrows for 'iris_gap'.
    """
    arms = data["arms"]
    tun = arms["tuning"]
    cut = (
        tun["setup_cut"]
        if "setup_cut" in tun
        else arms["deriv"]["midheight_cut_refine1"]
    )
    info = tun["geometry_info"]

    z_mm = np.asarray(cut["z_m"], dtype=float) * 1e3
    x_mm = np.asarray(cut["x_m"], dtype=float) * 1e3
    tris = np.asarray(cut["triangles"], dtype=int)
    tri = Triangulation(z_mm, x_mm, tris)

    info_mm = {
        "a": float(info["a_m"]) * 1e3,
        "b": float(info["b_m"]) * 1e3,
        "z_iris": [float(v) * 1e3 for v in info["z_iris_m"]],
        "z_total": float(info["z_total_m"]) * 1e3,
        "window": [float(v) * 1e3 for v in info["window_m"]],
        "L": float(info["cavity_length_m"]) * 1e3,
        "w": float(info["iris_gap_m"]) * 1e3,
    }
    a_mm = info_mm["a"]
    z_tot_mm = info_mm["z_total"]
    z1, z2, z3, _z4 = info_mm["z_iris"]
    w0, w1 = info_mm["window"]

    dp_lw_mm = float(tun["resonance"]["dp_lw_m"]) * 1e3
    v_len_zx = np.asarray(cut["v_len_zx"], dtype=float)
    v_len_mag = np.asarray(cut["v_len_mag"], dtype=float)
    v_gap_zx = np.asarray(cut["v_gap_zx"], dtype=float)
    v_gap_mag = np.asarray(cut["v_gap_mag"], dtype=float)

    fig, _ = figstyle.new_figure(width_in=figstyle.FULL_WIDTH_IN, height_in=8.4)
    fig.clear()
    gs = fig.add_gridspec(3, 1, hspace=0.72)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[2, 0])

    # Panel (a): Schematic + mesh + morphed k=+-2 overlay + scale bar
    ax_a.triplot(
        tri,
        color="#94a3b8",
        linestyle="-",
        linewidth=0.45,
        alpha=0.75,
        marker="none",
    )
    vis_scale = 4.0
    for k_val, col, lab in (
        (-2.0, figstyle.PALETTE[0], r"Morphed $k=-2$ ($4\times$)"),
        (2.0, figstyle.PALETTE[1], r"Morphed $k=+2$ ($4\times$)"),
    ):
        shift_mm = vis_scale * k_val * dp_lw_mm
        z_m_k = z_mm + shift_mm * v_len_zx[:, 0]
        x_m_k = x_mm + shift_mm * v_len_zx[:, 1]
        tri_k = Triangulation(z_m_k, x_m_k, tris)
        ax_a.triplot(
            tri_k, color=col, linewidth=0.35, alpha=0.45, linestyle="--", marker="none"
        )
        ax_a.plot(
            [z_tot_mm + shift_mm, z_tot_mm + shift_mm],
            [0.0, a_mm],
            color=col,
            linestyle="--",
            linewidth=1.4,
            marker="none",
            label=lab,
        )

    _add_iris_patches(ax_a, info_mm)
    ax_a.plot(
        [0.0, 0.0],
        [0.0, a_mm],
        color=figstyle.PALETTE[2],
        linestyle="-",
        linewidth=2.4,
        marker="none",
        label="Port 1 & Port 2",
    )
    ax_a.plot(
        [z_tot_mm, z_tot_mm],
        [0.0, a_mm],
        color=figstyle.PALETTE[2],
        linestyle="-",
        linewidth=2.4,
        marker="none",
    )

    # Dimension arrows for cavity_length L and iris_gap w
    ax_a.annotate(
        "",
        xy=(z3, 2.8),
        xytext=(z2, 2.8),
        arrowprops={"arrowstyle": "<->", "color": "#1a1a1a", "lw": 1.2},
    )
    ax_a.text(
        0.5 * (z2 + z3),
        4.2,
        r"$L$ (cavity length)",
        ha="center",
        va="bottom",
        fontsize=8.8,
    )
    ax_a.annotate(
        "",
        xy=(0.5 * (z1 + z2), w1),
        xytext=(0.5 * (z1 + z2), w0),
        arrowprops={"arrowstyle": "<->", "color": "#D55E00", "lw": 1.2},
    )
    ax_a.text(
        z1 - 1.2,
        0.5 * (w0 + w1),
        r"$w$ (iris gap)",
        ha="right",
        va="center",
        fontsize=8.8,
        color="#D55E00",
    )

    # 5 mm scale bar (explicit solid linestyle so prop_cycle does not dash it)
    ax_a.plot(
        [2.5, 7.5],
        [20.2, 20.2],
        color="#1a1a1a",
        linestyle="-",
        linewidth=2.4,
        marker="none",
    )
    ax_a.text(5.0, 18.6, "5 mm", ha="center", va="top", fontsize=8.5)

    ax_a.set_xlim(-1.5, z_tot_mm + 4.5)
    ax_a.set_ylim(-1.0, a_mm + 1.0)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel("$z$ [mm]")
    ax_a.set_ylabel("$x$ [mm]")
    ax_a.set_title(
        "Mid-height cut ($y = b/2$): mesh and morphed overlay",
        loc="left",
        fontsize=10.5,
        pad=8,
    )
    figstyle.place_legend_below(ax_a, ncol=3, y_offset=-0.24, fontsize=8.8)
    figstyle.panel_label(ax_a, "(a)", x=-0.10, y=1.14)

    # Panel (b): Velocity field V_len
    im_b = ax_b.tripcolor(
        tri,
        v_len_mag,
        shading="gouraud",
        cmap=figstyle.CMAP_MAGNITUDE,
        vmin=0.0,
        vmax=1.0,
    )
    ax_b.triplot(
        tri,
        color="#ffffff",
        linestyle="-",
        linewidth=0.22,
        alpha=0.35,
        marker="none",
    )
    _add_iris_patches(ax_b, info_mm)
    stride = max(1, len(z_mm) // 45)
    ax_b.quiver(
        z_mm[::stride],
        x_mm[::stride],
        v_len_zx[::stride, 0],
        v_len_zx[::stride, 1],
        color="#ffffff",
        edgecolor="#1a1a1a",
        linewidth=0.3,
        scale=18.0,
        width=0.0035,
        zorder=4,
    )
    cb_a = fig.colorbar(im_b, ax=ax_a, fraction=0.025, pad=0.02)
    cb_a.ax.set_visible(False)
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=0.025, pad=0.02)
    cb_b.set_label(r"$|\mathbf{V}_{\mathrm{len}}|$ [-]", fontsize=9.0)
    ax_b.set_xlim(-1.5, z_tot_mm + 4.5)
    ax_b.set_ylim(-1.0, a_mm + 1.0)
    ax_b.set_aspect("equal")
    ax_b.set_xlabel("$z$ [mm]")
    ax_b.set_ylabel("$x$ [mm]")
    ax_b.set_title(
        r"Laplace velocity $|\mathbf{V}_{\mathrm{len}}|$ (cavity length, stiffen $= 1$)",
        loc="left",
        fontsize=10.5,
        pad=8,
    )
    figstyle.panel_label(ax_b, "(b)", x=-0.10, y=1.14)

    # Panel (c): Velocity field V_gap
    im_c = ax_c.tripcolor(
        tri,
        v_gap_mag,
        shading="gouraud",
        cmap=figstyle.CMAP_MAGNITUDE,
        vmin=0.0,
        vmax=1.0,
    )
    ax_c.triplot(
        tri,
        color="#ffffff",
        linestyle="-",
        linewidth=0.22,
        alpha=0.35,
        marker="none",
    )
    _add_iris_patches(ax_c, info_mm)
    ax_c.quiver(
        z_mm[::stride],
        x_mm[::stride],
        v_gap_zx[::stride, 0],
        v_gap_zx[::stride, 1],
        color="#ffffff",
        edgecolor="#1a1a1a",
        linewidth=0.3,
        scale=18.0,
        width=0.0035,
        zorder=4,
    )
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.025, pad=0.02)
    cb_c.set_label(r"$|\mathbf{V}_{\mathrm{gap}}|$ [-]", fontsize=9.0)
    ax_c.set_xlim(-1.5, z_tot_mm + 4.5)
    ax_c.set_ylim(-1.0, a_mm + 1.0)
    ax_c.set_aspect("equal")
    ax_c.set_xlabel("$z$ [mm]")
    ax_c.set_ylabel("$x$ [mm]")
    ax_c.set_title(
        r"Laplace velocity $|\mathbf{V}_{\mathrm{gap}}|$ (iris gap, stiffen $= 1$)",
        loc="left",
        fontsize=10.5,
        pad=8,
    )
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.14)

    out_path = os.path.join(outdir, "unstructured_shape_tuning_setup.png")
    fig._wakis_custom_layout = True
    figstyle.save(fig, out_path, close=True, auto_legend_below=False)
    return out_path


def plot_tracking(data: dict, outdir: str) -> str:
    """
    Plot `unstructured_shape_tuning_tracking.png`:
    (a) |S21|(f) at k = -2, 0, +2: full re-solve (markers), tuned model (solid),
        first-order Taylor series of S (dashed), and the |S| = 1 line;
    (b) Honest panel: max error vs |k|, log-log, for second-order model,
        first-order model, exact-matrix model, S-Taylor 1 and 2, with k^2 and
        k^3 guides, the registered 0.02 bound, round-off floor, and shaded
        region where model error exceeds 0.02.
    """
    tun = data["arms"]["tuning"]
    curves = tun["curves_s21"]
    k_sweep = tun["k_sweep"]

    freqs_ghz = np.asarray(curves["freqs_hz"], dtype=float) * 1e-9

    fig, axes = figstyle.new_figure(
        width_in=figstyle.FULL_WIDTH_IN,
        height_in=4.0,
        nrows=1,
        ncols=2,
        gridspec_kw={"wspace": 0.44, "bottom": 0.30, "top": 0.88},
    )
    ax_a, ax_b = axes[0], axes[1]

    # Panel (a): |S21|(f) at k = -2, 0, +2
    ax_a.axhline(
        1.0, color="#64748b", linestyle=":", linewidth=1.1, label=r"$|S_{21}| = 1$"
    )
    k_configs = [
        ("k_-2", r"$k=-2$", figstyle.PALETTE[0], "o"),
        ("k_0", r"$k=0$", figstyle.PALETTE[2], "s"),
        ("k_+2", r"$k=+2$", figstyle.PALETTE[1], "^"),
    ]
    for key, k_lab, col, mk in k_configs:
        c = curves[key]
        y_full = np.asarray(c["full_abs"], dtype=float)
        y_mod = np.asarray(c["model_o2_abs"], dtype=float)
        y_tay = np.asarray(c["s_taylor1_abs"], dtype=float)

        ax_a.plot(
            freqs_ghz,
            y_mod,
            color=col,
            linestyle="-",
            linewidth=1.9,
            marker="none",
            label=f"Tuned ({k_lab})",
        )
        ax_a.plot(
            freqs_ghz[::6],
            y_full[::6],
            color=col,
            linestyle="none",
            marker=mk,
            markersize=4.8,
            label="Full solve" if key == "k_-2" else "_nolegend_",
        )
        if key != "k_0":
            ax_a.plot(
                freqs_ghz,
                y_tay,
                color=col,
                linestyle="--",
                linewidth=1.3,
                alpha=0.8,
                marker="none",
                label="$S$-Taylor 1" if key == "k_+2" else "_nolegend_",
            )

    figstyle.spectrum_grid(ax_a)
    ax_a.set_ylim(0.0, 2.15)
    ax_a.set_xlabel("Frequency $f$ [GHz]")
    ax_a.set_ylabel(r"$|S_{21}(f)|$ [-]")
    ax_a.set_title(r"$|S_{21}(f)|$ for $k \in \{-2, 0, +2\}$", fontsize=10.5, pad=10)
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.25, fontsize=8.5)
    figstyle.panel_label(ax_a, "(a)", x=-0.22, y=1.10)

    # Panel (b): Honest panel — max error vs |k| (max over +k and -k)
    abs_ks = sorted(
        {abs(float(r["k_linewidths"])) for r in k_sweep if r["k_linewidths"] != 0}
    )
    err_o2 = []
    err_o1 = []
    err_ex = []
    err_t1 = []
    err_t2 = []
    for ak in abs_ks:
        matching = [
            r for r in k_sweep if abs(abs(float(r["k_linewidths"])) - ak) < 1e-9
        ]
        err_o2.append(max(r["err_order2"] for r in matching))
        err_o1.append(max(r["err_order1"] for r in matching))
        err_ex.append(max(r["err_exact"] for r in matching))
        err_t1.append(max(r["err_s_taylor1"] for r in matching))
        err_t2.append(max(r["err_s_taylor2"] for r in matching))

    abs_ks_arr = np.asarray(abs_ks, dtype=float)
    err_o2_arr = np.asarray(err_o2, dtype=float)

    ax_b.loglog(abs_ks_arr, err_t1, **figstyle.series_style(3), label="$S$-Taylor 1")
    ax_b.loglog(abs_ks_arr, err_t2, **figstyle.series_style(4), label="$S$-Taylor 2")
    ax_b.loglog(abs_ks_arr, err_o1, **figstyle.series_style(1), label="Matrix order 1")
    ax_b.loglog(
        abs_ks_arr, err_o2_arr, **figstyle.series_style(0), label="Matrix order 2"
    )
    ax_b.loglog(abs_ks_arr, err_ex, **figstyle.series_style(2), label="Exact matrices")

    k_ref = np.geomspace(min(abs_ks_arr), max(abs_ks_arr), 50)
    idx_1 = int(np.argmin(np.abs(abs_ks_arr - 1.0)))
    ax_b.loglog(
        k_ref,
        err_o1[idx_1] * (k_ref / abs_ks_arr[idx_1]) ** 2,
        color="#64748b",
        linestyle=":",
        linewidth=1.1,
        marker="none",
        label=r"$|k|^2, |k|^3$ guides",
    )
    ax_b.loglog(
        k_ref,
        err_o2_arr[idx_1] * (k_ref / abs_ks_arr[idx_1]) ** 3,
        color="#64748b",
        linestyle="-.",
        linewidth=1.1,
        marker="none",
    )

    ax_b.axhline(
        0.02, color="#D55E00", linestyle="--", linewidth=1.2, label="Bound 0.02"
    )
    ax_b.axhline(
        1e-13, color="#475569", linestyle=":", linewidth=1.0, label="Round-off"
    )

    ax_b.axhspan(0.02, 50.0, color="#fee2e2", alpha=0.35, zorder=0)
    if np.any(err_o2_arr > 0.02):
        above = np.flatnonzero(err_o2_arr > 0.02)[0]
        if above > 0:
            k_cross = float(
                10.0
                ** np.interp(
                    np.log10(0.02),
                    np.log10(err_o2_arr[above - 1 : above + 1]),
                    np.log10(abs_ks_arr[above - 1 : above + 1]),
                )
            )
            ax_b.axvspan(
                k_cross,
                max(abs_ks_arr) * 1.1,
                color="#fecaca",
                alpha=0.35,
                zorder=0,
            )

    figstyle.spectrum_grid(ax_b)
    ax_b.set_xticks(abs_ks_arr)
    ax_b.set_xticklabels([f"{v:g}" for v in abs_ks_arr])
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_ylim(1e-14, 40.0)
    ax_b.set_xlabel(r"Shift $|k| = |\Delta p| / \Delta p_{\mathrm{LW}}$ [linewidths]")
    ax_b.set_ylabel(r"Max error $\max |S_{\mathrm{model}} - S_{\mathrm{full}}|$ [-]")
    ax_b.set_title("Error scaling vs shift $|k|$", fontsize=10.5, pad=10)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.25, fontsize=8.5)
    figstyle.panel_label(ax_b, "(b)", x=-0.24, y=1.10)

    out_path = os.path.join(outdir, "unstructured_shape_tuning_tracking.png")
    fig._wakis_custom_layout = True
    figstyle.save(fig, out_path, close=True, auto_legend_below=False)
    return out_path


def plot_derivative(data: dict, outdir: str) -> str:
    """
    Plot `unstructured_shape_tuning_derivative.png`:
    (a) Re/Im dS21/dL vs f (direct, adjoint, Richardson);
    (b) Finite-difference relative error vs step d/h with d^2 guide and round-off branch;
    (c) Node-gradient magnitude |G_21| [1/m] on the mid-height cut.
    """
    arms = data["arms"]
    deriv = arms["deriv"]
    curve = deriv["resonance_curve_refine1"]
    step_scan = deriv["fd_step_scan_refine1"]
    cut = deriv["midheight_cut_refine1"]
    tun_info = arms["tuning"]["geometry_info"]

    fig, _ = figstyle.new_figure(width_in=figstyle.FULL_WIDTH_IN, height_in=6.8)
    fig.clear()
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.86, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # Panel (a): Re/Im dS21/dL vs f
    f_ghz = np.asarray(curve["freqs_hz"], dtype=float) * 1e-9
    f_rich_ghz = np.asarray(curve["rich_freqs_hz"], dtype=float) * 1e-9

    ax_a.plot(
        f_ghz,
        np.asarray(curve["ds21_dL_direct_real"]) * 1e-3,
        color=figstyle.PALETTE[0],
        linestyle="-",
        linewidth=1.9,
        marker="none",
        label="Re (direct)",
    )
    ax_a.plot(
        f_ghz,
        np.asarray(curve["ds21_dL_adjoint_real"]) * 1e-3,
        color=figstyle.PALETTE[2],
        linestyle="--",
        linewidth=1.5,
        marker="none",
        label="Re (adjoint)",
    )
    ax_a.plot(
        f_rich_ghz,
        np.asarray(curve["ds21_dL_rich_real"]) * 1e-3,
        color=figstyle.PALETTE[0],
        linestyle="none",
        marker="o",
        markersize=5.0,
        label="Re (Rich. FD)",
    )

    ax_a.plot(
        f_ghz,
        np.asarray(curve["ds21_dL_direct_imag"]) * 1e-3,
        color=figstyle.PALETTE[1],
        linestyle="-",
        linewidth=1.9,
        marker="none",
        label="Im (direct)",
    )
    ax_a.plot(
        f_ghz,
        np.asarray(curve["ds21_dL_adjoint_imag"]) * 1e-3,
        color=figstyle.PALETTE[4],
        linestyle=":",
        linewidth=1.6,
        marker="none",
        label="Im (adjoint)",
    )
    ax_a.plot(
        f_rich_ghz,
        np.asarray(curve["ds21_dL_rich_imag"]) * 1e-3,
        color=figstyle.PALETTE[1],
        linestyle="none",
        marker="s",
        markersize=5.0,
        label="Im (Rich. FD)",
    )

    figstyle.spectrum_grid(ax_a)
    ax_a.set_xlabel("Frequency $f$ [GHz]")
    ax_a.set_ylabel(r"$\mathrm{d}S_{21}/\mathrm{d}L$ [$\mathrm{mm}^{-1}$]")
    ax_a.set_title(
        r"Shape derivative $\mathrm{d}S_{21}/\mathrm{d}L(f)$", fontsize=10.5, pad=10
    )
    figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.25, fontsize=8.5)
    figstyle.panel_label(ax_a, "(a)", x=-0.22, y=1.10)

    # Panel (b): FD error vs step d/h
    d_over_h = np.asarray(step_scan["d_over_h"], dtype=float)
    err_l = np.asarray(step_scan["rel_err_cavity_length"], dtype=float)
    err_g = np.asarray(step_scan["rel_err_iris_gap"], dtype=float)

    ax_b.loglog(d_over_h, err_l, **figstyle.series_style(0), label="Cavity length CD")
    ax_b.loglog(d_over_h, err_g, **figstyle.series_style(1), label="Iris gap CD")

    n_tr = min(4, len(d_over_h))
    d_trunc = d_over_h[:n_tr]
    ref_i = min(1, len(d_over_h) - 1)
    ax_b.loglog(
        d_trunc,
        err_l[ref_i] * (d_trunc / d_over_h[ref_i]) ** 2,
        color="#1a1a1a",
        linestyle="--",
        linewidth=1.2,
        marker="none",
        label=r"$\propto (d/h)^2$ truncation",
    )
    d_round = d_over_h[max(0, len(d_over_h) - 3) :]
    ax_b.loglog(
        d_round,
        err_l[-1] * (d_over_h[-1] / d_round),
        color="#64748b",
        linestyle=":",
        linewidth=1.2,
        marker="none",
        label=r"$\propto (d/h)^{-1}$ round-off",
    )

    figstyle.spectrum_grid(ax_b)
    ax_b.set_xlabel("Central-difference step $d / h$ [-]")
    ax_b.set_ylabel("Relative error vs direct [-]")
    ax_b.set_title("FD error vs step $d/h$", fontsize=10.5, pad=10)
    figstyle.place_legend_below(ax_b, ncol=2, y_offset=-0.25, fontsize=8.5)
    figstyle.panel_label(ax_b, "(b)", x=-0.22, y=1.10)

    # Panel (c): Node gradient |G_21| on mid-height cut
    z_mm = np.asarray(cut["z_m"], dtype=float) * 1e3
    x_mm = np.asarray(cut["x_m"], dtype=float) * 1e3
    tris = np.asarray(cut["triangles"], dtype=int)
    g21 = np.asarray(cut["node_scalar"], dtype=float)
    tri = Triangulation(z_mm, x_mm, tris)

    im_c = ax_c.tripcolor(tri, g21, shading="gouraud", cmap=figstyle.CMAP_MAGNITUDE)
    ax_c.triplot(
        tri,
        color="#ffffff",
        linestyle="-",
        linewidth=0.22,
        alpha=0.35,
        marker="none",
    )
    info_mm = {
        "a": float(tun_info["a_m"]) * 1e3,
        "z_iris": [float(v) * 1e3 for v in tun_info["z_iris_m"]],
        "window": [float(v) * 1e3 for v in tun_info["window_m"]],
    }
    _add_iris_patches(ax_c, info_mm)
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=0.025, pad=0.02)
    cb_c.set_label(r"$|\mathbf{G}_{21,n}|$ [$\mathrm{m}^{-1}$]", fontsize=9.0)
    ax_c.set_xlim(float(np.min(z_mm)), float(np.max(z_mm)))
    ax_c.set_ylim(float(np.min(x_mm)), float(np.max(x_mm)))
    ax_c.set_aspect("equal")
    ax_c.set_xlabel("$z$ [mm]")
    ax_c.set_ylabel("$x$ [mm]")
    ax_c.set_title(
        r"Adjoint nodal sensitivity $|\mathrm{d}S_{21}/\mathrm{d}\mathbf{x}_n|$ on $y = b/2$",
        loc="left",
        fontsize=10.5,
        pad=8,
    )
    figstyle.panel_label(ax_c, "(c)", x=-0.10, y=1.14)

    out_path = os.path.join(outdir, "unstructured_shape_tuning_derivative.png")
    fig._wakis_custom_layout = True
    figstyle.save(fig, out_path, close=True, auto_legend_below=False)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot figures for the shape-derivative and derivative-tuning study."
    )
    parser.add_argument(
        "--results",
        default=str(DEFAULT_RESULTS),
        help="Input merged JSON file path.",
    )
    parser.add_argument(
        "--outdir",
        default=str(DEFAULT_OUTDIR),
        help="Output directory for PNG figures.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print full-study verdict and metric summary from merged JSON.",
    )
    args = parser.parse_args(argv)

    with open(args.results, encoding="utf-8") as fh:
        data = json.load(fh)

    if args.summary:
        from merge_results import format_summary

        print(format_summary(data))

    os.makedirs(args.outdir, exist_ok=True)
    p1 = plot_setup(data, args.outdir)
    p2 = plot_tracking(data, args.outdir)
    p3 = plot_derivative(data, args.outdir)
    print(f"[plot_shape_tuning] wrote:\n  {p1}\n  {p2}\n  {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
