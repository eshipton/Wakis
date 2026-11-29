# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Plot figures for the S-parameter-driven adaptive tetrahedral refinement study
(`studies/unstructured-adapt-driven/plot_driven_study.py`).

Usage
-----
    python studies/unstructured-adapt-driven/plot_driven_study.py \
        --results FILE --outdir DIR

Generates:
    DIR/unstructured_adapt_driven_convergence.png
    DIR/unstructured_adapt_driven_noise.png
    DIR/unstructured_adapt_driven_mesh.png
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, NullFormatter
from matplotlib.tri import Triangulation

from wakis import figstyle

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "driven_study.json"
DEFAULT_OUTDIR = REPO_ROOT / "docs" / "img"

ARM_META = {
    "uniform": ("Uniform", 0),
    "adaptive": (r"Dörfler ($\theta=0.5$)", 1),
    "theta03": (r"Dörfler ($\theta=0.3$)", 2),
    "theta07": (r"Dörfler ($\theta=0.7$)", 3),
    "random0": ("Random (3 seeds)", 4),
    "random1": ("_nolegend_", 4),
    "random2": ("_nolegend_", 4),
}


def _set_clean_log_yticks(ax: plt.Axes) -> None:
    """Format log y-axis with (1, 2, 5) ticks per decade so labels never crowd."""
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(
        LogFormatterSciNotation(base=10.0, labelOnlyBase=False)
    )
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(1.0, 10.0)))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_convergence(data: dict, outdir: str) -> str:
    """
    Plot (a) |S - S_ref| vs DOFs (log-log) for all arms with N^(-4/9) and
    N^(-2/3) guides; (b) honest panel: per pass true error |S - S_ref|, raw
    |dS| and extrapolated estimate err_extrap (showing raw |dS| understates
    true error), plus (c) |S - S_ref| vs cumulative wall time [s].
    """
    arms = data["arms"]
    fig, (ax_dof, ax_honest, ax_time) = figstyle.new_figure(
        width_in=10.8, height_in=4.1, ncols=3, nrows=1
    )
    fig._wakis_custom_layout = True
    fig.subplots_adjust(left=0.07, right=0.98, wspace=0.40, top=0.86, bottom=0.30)

    # Panel (a): |S - S_ref| vs DOFs N
    for name in (
        "uniform",
        "adaptive",
        "theta03",
        "theta07",
        "random0",
        "random1",
        "random2",
    ):
        if name not in arms:
            continue
        hist = arms[name]["history"]
        if not hist:
            continue
        dofs = np.array([float(h["n_dofs"]) for h in hist])
        err = np.array([max(float(h["err_ref"]), 1e-16) for h in hist])
        label, s_idx = ARM_META[name]
        st = dict(figstyle.series_style(s_idx))
        if name in ("random1", "random2"):
            st["alpha"] = 0.5
        ax_dof.loglog(dofs, err, label=label, **st)

    if "uniform" in arms and arms["uniform"]["history"]:
        u_hist = arms["uniform"]["history"]
        n0 = float(u_hist[0]["n_dofs"])
        n1 = float(u_hist[-1]["n_dofs"])
        e0 = float(u_hist[0]["err_ref"])
        n_grid = np.geomspace(n0, n1, 50)
        ax_dof.loglog(
            n_grid,
            0.90 * e0 * (n_grid / n0) ** (-4.0 / 9.0),
            color="#555555",
            linestyle=":",
            marker="none",
            linewidth=1.3,
            label=r"$N^{-4/9}$ (P1)",
        )
        ax_dof.loglog(
            n_grid,
            0.78 * e0 * (n_grid / n0) ** (-2.0 / 3.0),
            color="#1a1a1a",
            linestyle="-.",
            marker="none",
            linewidth=1.3,
            label=r"$N^{-2/3}$ (P2)",
        )

    ax_dof.xaxis.set_minor_formatter(NullFormatter())
    _set_clean_log_yticks(ax_dof)
    ax_dof.set_xlabel("Free-edge DOFs $N$ [-]")
    ax_dof.set_ylabel(r"$\max_{q,p}|S_{qp} - S_{\mathrm{ref},qp}|$ [-]")
    ax_dof.set_title("Error vs DOFs", pad=8)
    figstyle.panel_label(ax_dof, "(a)", x=-0.22, y=1.08)

    # Panel (b): Honest panel (true error, raw |dS|, and extrapolated estimate vs pass)
    ad_hist = arms["adaptive"]["history"]
    if ad_hist:
        passes = np.arange(len(ad_hist), dtype=int)
        err_true = np.array([float(h["err_ref"]) for h in ad_hist])
        st_true = figstyle.series_style(1)
        ax_honest.semilogy(
            passes,
            err_true,
            label=r"True error $|S_k - S_{\mathrm{ref}}|$",
            **st_true,
        )
        if len(ad_hist) >= 2:
            passes_ds = passes[1:]
            ds_raw = np.array([float(h["delta_s"]) for h in ad_hist[1:]])
            err_ext = np.array([float(h["err_extrap"]) for h in ad_hist[1:]])
            st_raw = figstyle.series_style(0)
            st_ext = figstyle.series_style(2)
            ax_honest.semilogy(
                passes_ds,
                ds_raw,
                color=st_raw["color"],
                linestyle="--",
                marker="s",
                markersize=4.8,
                linewidth=1.3,
                label=r"Raw $|\Delta S_k|$ (understates)",
            )
            ax_honest.semilogy(
                passes_ds,
                err_ext,
                color=st_ext["color"],
                linestyle="-.",
                marker="^",
                markersize=5.0,
                linewidth=1.3,
                label=r"Extrapolated $|\Delta S_k|\,r_k/(1-r_k)$",
            )

    ax_honest.set_xlabel("Adaptive pass $k$ [-]")
    ax_honest.set_ylabel("Error / step magnitude [-]")
    ax_honest.set_title(r"True error vs $|\Delta S_k|$", pad=8)
    figstyle.panel_label(ax_honest, "(b)", x=-0.20, y=1.08)

    # Panel (c): Error vs cumulative wall time (adaptive) and single solve time (uniform)
    for name in ("adaptive", "theta03", "theta07", "random0"):
        if name not in arms:
            continue
        hist = arms[name]["history"]
        if not hist:
            continue
        t_cum = np.array([float(h["cum_wall_s"]) for h in hist])
        err = np.array([float(h["err_ref"]) for h in hist])
        label, s_idx = ARM_META[name]
        short_label = "Random (seed 0)" if name == "random0" else f"{label} (cum.)"
        ax_time.loglog(t_cum, err, label=short_label, **figstyle.series_style(s_idx))

    if "uniform" in arms and arms["uniform"]["history"]:
        u_hist = arms["uniform"]["history"]
        t_single = np.array([float(h["t_total_s"]) for h in u_hist])
        u_err = np.array([float(h["err_ref"]) for h in u_hist])
        st_u = figstyle.series_style(0)
        ax_time.loglog(
            t_single,
            u_err,
            label="Uniform (single solve)",
            **st_u,
        )

    ax_time.xaxis.set_minor_formatter(NullFormatter())
    _set_clean_log_yticks(ax_time)
    ax_time.set_xlabel("Wall time [s]")
    ax_time.set_ylabel(r"$\max_{q,p}|S_{qp} - S_{\mathrm{ref},qp}|$ [-]")
    ax_time.set_title("Error vs wall time", pad=8)
    figstyle.panel_label(ax_time, "(c)", x=-0.22, y=1.08)

    figstyle.place_legend_below(ax_dof, ncol=2, y_offset=-0.22, fontsize=8.5)
    figstyle.place_legend_below(ax_honest, ncol=1, y_offset=-0.22, fontsize=8.5)
    figstyle.place_legend_below(ax_time, ncol=1, y_offset=-0.22, fontsize=8.5)

    out_path = os.path.join(outdir, "unstructured_adapt_driven_convergence.png")
    figstyle.save(fig, out_path, close=True, auto_legend_below=False)
    return out_path


def plot_noise(data: dict, outdir: str) -> str:
    """
    Plot nested step d_k, cross-mesh step c_k, and inter-variant scatter n_k
    per step with variant spread and hypothesis verdict.
    """
    noise = data["noise_table"]
    steps = noise["steps"]
    fig, (ax_step, ax_phi) = figstyle.new_figure(
        width_in=7.6, height_in=3.9, ncols=2, nrows=1
    )
    fig._wakis_custom_layout = True
    fig.subplots_adjust(left=0.10, right=0.98, wspace=0.38, top=0.86, bottom=0.28)

    if steps:
        k_arr = np.array([int(s["step"]) for s in steps])
        d_med = np.array([float(s["d_k_median"]) for s in steps])
        d_min = np.array([float(s["d_k_min"]) for s in steps])
        d_max = np.array([float(s["d_k_max"]) for s in steps])

        c_med = np.array([float(s["c_k_median"]) for s in steps])
        c_min = np.array([float(s["c_k_min"]) for s in steps])
        c_max = np.array([float(s["c_k_max"]) for s in steps])

        n_next = np.array([float(s["n_k_next"]) for s in steps])
        phi_k = np.array([float(s["phi_k"]) for s in steps])

        st_d = figstyle.series_style(1)
        st_c = figstyle.series_style(0)
        st_n = figstyle.series_style(2)

        ax_step.fill_between(k_arr, d_min, d_max, color=st_d["color"], alpha=0.18)
        ax_step.fill_between(k_arr, c_min, c_max, color=st_c["color"], alpha=0.18)
        ax_step.semilogy(
            k_arr, d_med, label=r"Nested step $d_k$ (median & range)", **st_d
        )
        ax_step.semilogy(
            k_arr, c_med, label=r"Cross-mesh step $c_k$ (median & range)", **st_c
        )
        ax_step.semilogy(
            k_arr,
            n_next,
            color=st_n["color"],
            linestyle="--",
            marker="^",
            markersize=4.8,
            linewidth=1.2,
            label=r"Scatter $n_{k+1}$ across variants",
        )
        ax_step.set_ylim(4.0e-4, 5.5e-2)

        verdict = noise["verdict"]
        g_val = float(noise["G"])
        se_val = float(noise["SE"])
        ax_step.text(
            0.97,
            0.96,
            f"H-N verdict: {verdict}\n$G = {g_val:+.3f} \\pm {se_val:.3f}$ (SE)",
            transform=ax_step.transAxes,
            fontsize=8.5,
            va="top",
            ha="right",
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": "#f8f9fa",
                "ec": "#cccccc",
                "alpha": 0.92,
            },
        )

        ax_phi.plot(
            k_arr,
            phi_k,
            color=st_n["color"],
            linestyle="-",
            marker="o",
            markersize=5.0,
            linewidth=1.4,
            label=r"Noise-to-step ratio $\phi_k = n_{k+1} / \mathrm{median}(d_k)$",
        )
        ax_phi.axhline(
            1.0,
            color="#555555",
            linestyle=":",
            marker="none",
            linewidth=1.2,
            label=r"$\phi_k = 1$ (scatter equals nested step)",
        )
        ax_phi.set_ylim(0.0, 1.12)

    ax_step.set_xlabel(r"Pass step $k \to k + 1$ [-]")
    ax_step.set_ylabel("Step / scatter magnitude [-]")
    ax_step.set_title("Step and variant scatter", pad=8)
    figstyle.panel_label(ax_step, "(a)", x=-0.20, y=1.08)

    ax_phi.set_xlabel(r"Pass step $k \to k + 1$ [-]")
    ax_phi.set_ylabel(r"$\phi_k = n_{k+1} / \mathrm{median}(d_k)$ [-]")
    ax_phi.set_title(r"Scatter ratio $\phi_k$", pad=8)
    figstyle.panel_label(ax_phi, "(b)", x=-0.20, y=1.08)

    figstyle.place_legend_below(ax_step, ncol=1, y_offset=-0.22, fontsize=8.5)
    figstyle.place_legend_below(ax_phi, ncol=1, y_offset=-0.22, fontsize=8.5)

    out_path = os.path.join(outdir, "unstructured_adapt_driven_noise.png")
    figstyle.save(fig, out_path, close=True, auto_legend_below=False)
    return out_path


def plot_mesh(data: dict, outdir: str) -> str:
    """
    Plot top wall (y = b) triangulation of the final adaptive mesh coloured by
    log10(h), with iris outline, ports labelled, scale bar, and zoom at one
    iris re-entrant edge.
    """
    ad_arm = data["arms"]["adaptive"]
    if "top_wall" not in ad_arm or not ad_arm["top_wall"]:
        raise ValueError("Merged JSON is missing arms.adaptive.top_wall")
    top = ad_arm["top_wall"]

    xz_m = np.asarray(top["xz_m"], dtype=float)
    tris = np.asarray(top["triangles"], dtype=int)
    log10_h = np.asarray(top["log10_h_m"], dtype=float)
    geom = top["geom"]
    a_m = float(geom["a_m"])
    x1_m = float(geom["x1_m"])
    d1_m = float(geom["d1_m"])
    t_m = float(geom["t_m"])
    length_m = float(geom["length_m"])

    # Plot coordinates in mm for readability while colouring by log10(h [m])
    tri_mm = Triangulation(xz_m[:, 0] * 1e3, xz_m[:, 1] * 1e3, tris)
    a_mm = a_m * 1e3
    x1_mm = x1_m * 1e3
    d1_mm = d1_m * 1e3
    d2_iris_mm = (d1_m + t_m) * 1e3
    len_mm = length_m * 1e3

    fig, (ax_full, ax_zoom) = figstyle.new_figure(
        width_in=7.8,
        height_in=3.5,
        ncols=2,
        nrows=1,
        gridspec_kw={
            "wspace": 0.30,
            "left": 0.08,
            "right": 0.86,
            "bottom": 0.16,
            "top": 0.85,
        },
    )
    fig._wakis_custom_layout = True

    # Panel (a): Full top wall y = b
    im = ax_full.tripcolor(
        tri_mm,
        facecolors=log10_h,
        cmap="viridis",
        edgecolors="none",
    )
    ax_full.triplot(
        tri_mm,
        color="#1a1a1a",
        linestyle="-",
        linewidth=0.22,
        alpha=0.50,
        marker="none",
    )

    # Iris PEC block outline and hatching
    iris_rect = Rectangle(
        (0.0, d1_mm),
        x1_mm,
        t_m * 1e3,
        facecolor="#e9ecef",
        edgecolor="#D55E00",
        linewidth=1.3,
        hatch="///",
        zorder=4,
    )
    ax_full.add_patch(iris_rect)
    ax_full.text(
        0.5 * x1_mm,
        0.5 * (d1_mm + d2_iris_mm),
        "PEC iris",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#1a1a1a",
        zorder=5,
    )

    # Port labels at z = 0 and z = L
    ax_full.plot(
        [0.0, a_mm],
        [0.0, 0.0],
        color="#0072B2",
        linestyle="-",
        marker="none",
        linewidth=2.2,
        zorder=5,
    )
    ax_full.text(
        0.5 * a_mm,
        -0.9,
        "Port 1 ($z=0$)",
        ha="center",
        va="top",
        fontsize=8.5,
        color="#0072B2",
    )
    ax_full.plot(
        [0.0, a_mm],
        [len_mm, len_mm],
        color="#009E73",
        linestyle="-",
        marker="none",
        linewidth=2.2,
        zorder=5,
    )
    ax_full.text(
        0.5 * a_mm,
        len_mm + 0.8,
        "Port 2 ($z=L$)",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#009E73",
    )

    # 5 mm scale bar
    sb_x0, sb_y = a_mm - 6.5, 2.0
    ax_full.plot(
        [sb_x0, sb_x0 + 5.0],
        [sb_y, sb_y],
        color="#ffffff",
        linestyle="-",
        marker="none",
        linewidth=2.8,
        zorder=6,
    )
    ax_full.plot(
        [sb_x0, sb_x0 + 5.0],
        [sb_y, sb_y],
        color="#1a1a1a",
        linestyle="-",
        marker="none",
        linewidth=1.6,
        zorder=7,
    )
    ax_full.text(
        sb_x0 + 2.5,
        sb_y + 0.65,
        "5 mm",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#1a1a1a",
        zorder=7,
    )

    # Zoom box around iris re-entrant corners at x = x1
    zw = 4.5
    zoom_box = Rectangle(
        (x1_mm - zw, d1_mm - 0.6 * zw),
        2.0 * zw,
        t_m * 1e3 + 1.2 * zw,
        fill=False,
        edgecolor="#D55E00",
        linestyle="--",
        linewidth=1.1,
        zorder=6,
    )
    ax_full.add_patch(zoom_box)

    ax_full.set_aspect("equal")
    ax_full.set_xlim(-0.8, a_mm + 0.8)
    ax_full.set_ylim(-3.6, len_mm + 3.6)
    ax_full.set_xlabel("$x$ [mm]")
    ax_full.set_ylabel("$z$ [mm]")
    ax_full.set_title("Top wall $y=b$", pad=8)
    figstyle.panel_label(ax_full, "(a)", x=-0.20, y=1.08)

    # Panel (b): Zoom at iris re-entrant edges (x = x1, z = d1 and z = d1 + t)
    ax_zoom.tripcolor(
        tri_mm,
        facecolors=log10_h,
        cmap="viridis",
        edgecolors="none",
    )
    ax_zoom.triplot(
        tri_mm,
        color="#1a1a1a",
        linestyle="-",
        linewidth=0.38,
        alpha=0.70,
        marker="none",
    )
    iris_zoom = Rectangle(
        (0.0, d1_mm),
        x1_mm,
        t_m * 1e3,
        facecolor="#e9ecef",
        edgecolor="#D55E00",
        linewidth=1.4,
        hatch="///",
        zorder=4,
    )
    ax_zoom.add_patch(iris_zoom)
    ax_zoom.plot(
        [x1_mm, x1_mm],
        [d1_mm, d2_iris_mm],
        marker="o",
        markersize=5.0,
        color="#D55E00",
        markeredgecolor="#ffffff",
        markeredgewidth=0.8,
        linestyle="none",
        zorder=6,
    )
    ax_zoom.set_aspect("equal")
    ax_zoom.set_xlim(x1_mm - zw, x1_mm + zw)
    ax_zoom.set_ylim(d1_mm - 0.6 * zw, d2_iris_mm + 0.6 * zw)
    ax_zoom.set_xlabel("$x$ [mm]")
    ax_zoom.set_ylabel("$z$ [mm]")
    ax_zoom.set_title("Iris re-entrant edges", pad=8)
    figstyle.panel_label(ax_zoom, "(b)", x=-0.16, y=1.08)

    cbar_ax = fig.add_axes([0.885, 0.16, 0.018, 0.68])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label(r"$\log_{10}(h_F / \mathrm{m})$ [-]", fontsize=figstyle.PT_LABEL)
    cb.ax.tick_params(labelsize=figstyle.PT_TICK)

    out_path = os.path.join(outdir, "unstructured_adapt_driven_mesh.png")
    figstyle.save(fig, out_path, close=True, auto_legend_below=False)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot S-parameter-driven adaptive refinement study figures."
    )
    parser.add_argument(
        "--results",
        default=str(DEFAULT_RESULTS),
        help="Path to merged study JSON file.",
    )
    parser.add_argument(
        "--outdir",
        default=str(DEFAULT_OUTDIR),
        help="Output directory for PNG figures.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print full-study numerical summary to stdout.",
    )
    args = parser.parse_args(argv)

    with open(args.results, encoding="utf-8") as fh:
        data = json.load(fh)

    if args.summary:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from merge_results import _print_summary

        _print_summary(data)

    os.makedirs(args.outdir, exist_ok=True)
    with figstyle.apply_style():
        p1 = plot_convergence(data, args.outdir)
        p2 = plot_noise(data, args.outdir)
        p3 = plot_mesh(data, args.outdir)

    print(f"[plot_driven_study] wrote:\n  {p1}\n  {p2}\n  {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
