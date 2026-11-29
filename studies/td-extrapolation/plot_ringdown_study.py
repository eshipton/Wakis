# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Plot figures for the time-domain ring-down extrapolation study.

Usage:
    python studies/td-extrapolation/plot_ringdown_study.py \
        --results FILE --outdir DIR [--summary]
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wakis import figstyle

STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
if STUDY_DIR not in sys.path:
    sys.path.insert(0, STUDY_DIR)

from merge_results import print_summary


def _pick_cavity_arm(arms):
    for key in ("cavity_r5000", "cavity_r1500", "cavity_r15000"):
        if key in arms:
            return key, arms[key]
    for k, v in arms.items():
        if k.startswith("cavity"):
            return k, v
    raise KeyError("No cavity arm found in results JSON.")


def plot_cavity_spectrum_figure(data, outdir):
    """Plot 2-panel cavity waveform windows and |S21(f)| spectrum figure."""
    arms = data["arms"]
    _, cav = _pick_cavity_arm(arms)
    freqs_ghz = np.asarray(cav["freqs_hz"], dtype=float) / 1e9

    with figstyle.apply_style():
        fig, axes = figstyle.new_figure(
            ncols=2, nrows=1, width_in=figstyle.FULL_WIDTH_IN, height_in=3.4
        )
        ax_a, ax_b = axes[0], axes[1]

        # (a) Port voltage with fit / selection / held-out windows shaded and model overlaid
        wf = cav["waveform_plot"]
        t_ns = np.asarray(wf["t_ns"], dtype=float)
        v2_mv = np.asarray(wf["v2_rec"], dtype=float) * 1e3
        t_ring_ns = np.asarray(wf["t_ring_ns"], dtype=float)
        v2_mod_mv = np.asarray(wf["v2_model"], dtype=float) * 1e3

        ax_a.axvspan(
            wf["t_fit_start_ns"],
            wf["t_select_start_ns"],
            color="#0072B2",
            alpha=0.14,
            label="Fit (1/2)",
        )
        ax_a.axvspan(
            wf["t_select_start_ns"],
            wf["t_heldout_start_ns"],
            color="#E69F00",
            alpha=0.18,
            label="Select (1/4)",
        )
        ax_a.axvspan(
            wf["t_heldout_start_ns"],
            wf["t_stop_ns"],
            color="#009E73",
            alpha=0.18,
            label="Held-out (1/4)",
        )
        ax_a.plot(
            t_ns,
            v2_mv,
            color="#1A1A1A",
            lw=1.1,
            marker="none",
            label="Recorded $V_2(t)$",
        )
        ax_a.plot(
            t_ring_ns,
            v2_mod_mv,
            color="#D55E00",
            ls="--",
            lw=1.4,
            marker="none",
            label="Pencil model",
        )
        ax_a.set_xlabel("Time $t$ [ns]")
        ax_a.set_ylabel("Port-2 voltage $V_2$ [mV]")
        ax_a.set_title(
            f"Ring-down windows ($R={cav['r_ohm'] / 1e3:g}$ k$\\Omega$)", pad=8
        )
        figstyle.panel_label(ax_a, "(a)", x=-0.16, y=1.13)
        figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.24, fontsize=8.5)
        figstyle.spectrum_grid(ax_a)

        # (b) |S21|: reference, truncated at n_stop, extrapolated
        s21_ref = np.asarray(cav["s_ref_abs_s21"], dtype=float)
        s21_trunc = np.asarray(cav["s_trunc_stop_abs_s21"], dtype=float)
        s21_ext = np.asarray(cav["s_ext_abs_s21"], dtype=float)

        ax_b.plot(
            freqs_ghz,
            s21_ref,
            color="#1A1A1A",
            lw=1.8,
            label=f"Reference ($N={cav['n_ref']}$)",
        )
        ax_b.plot(
            freqs_ghz,
            s21_trunc,
            color="#0072B2",
            ls=":",
            lw=1.4,
            label=f"Truncated ($N={cav['n_stop']}$)",
        )
        ax_b.plot(
            freqs_ghz,
            s21_ext,
            color="#D55E00",
            ls="--",
            lw=1.5,
            label=f"Extrapolated ($N={cav['n_stop']}$)",
        )
        ax_b.set_xlabel("Frequency $f$ [GHz]")
        ax_b.set_ylabel("$|S_{21}(f)|$ [linear]")
        ax_b.set_title("Transmission $|S_{21}(f)|$", pad=8)
        figstyle.panel_label(ax_b, "(b)", x=-0.16, y=1.13)
        figstyle.place_legend_below(ax_b, ncol=1, y_offset=-0.24, fontsize=8.5)
        figstyle.spectrum_grid(ax_b)

        out_path = os.path.join(outdir, "ringdown_extrapolation_cavity.png")
        figstyle.save(fig, out_path, close=True, auto_legend_below=False)
        print(f"Wrote {out_path}")


def plot_cavity_convergence_figure(data, outdir):
    """Plot 2-panel cavity convergence vs. steps and spectral tail/error figure."""
    arms = data["arms"]
    _, cav = _pick_cavity_arm(arms)
    freqs_ghz = np.asarray(cav["freqs_hz"], dtype=float) / 1e9

    with figstyle.apply_style():
        fig, axes = figstyle.new_figure(
            ncols=2, nrows=1, width_in=figstyle.FULL_WIDTH_IN, height_in=3.5
        )
        ax_a, ax_b = axes[0], axes[1]

        # (a) Error vs steps (log-log): truncated, extrapolated, err_est, stop point, energy levels
        cc = cav["convergence_curve"]
        n_cc = np.asarray([row["n_steps"] for row in cc], dtype=float)
        err_tr_cc = np.asarray([row["err_trunc"] for row in cc], dtype=float)
        err_ex_cc = np.asarray([row["err_ext"] for row in cc], dtype=float)
        err_est_cc = np.asarray([row["err_est"] for row in cc], dtype=float)

        ax_a.loglog(
            n_cc,
            err_tr_cc,
            color="#0072B2",
            ls="-",
            lw=1.6,
            label="Truncated $|\\Delta S|_\\infty$",
        )
        ax_a.loglog(
            n_cc,
            err_ex_cc,
            color="#D55E00",
            ls="-",
            marker="o",
            ms=4.0,
            lw=1.6,
            label="Extrapolated $|\\Delta S|_\\infty$",
        )
        ax_a.loglog(
            n_cc,
            err_est_cc,
            color="#009E73",
            ls="--",
            lw=1.4,
            label="Estimate $\\mathrm{err}_{\\mathrm{est}}$",
        )
        ax_a.axvline(
            cav["n_stop"],
            color="#1A1A1A",
            ls=":",
            lw=1.2,
            label=f"Stop $N={cav['n_stop']}$",
        )
        ax_a.axhline(
            1e-3,
            color="#CC79A7",
            ls="-.",
            lw=1.0,
            label="$\\mathrm{tol}_S = 10^{-3}$",
        )

        labeled_el = False
        for el in cav["energy_levels"]:
            if (
                el["decay_threshold"] in (1e-2, 1e-4, 1e-6)
                and el["n_steps"] < cav["n_ref"]
            ):
                ax_a.scatter(
                    [el["n_steps"]],
                    [el["err_trunc"]],
                    color="#8C6D00",
                    marker="^",
                    s=32,
                    zorder=5,
                    label="Energy $10^{-2..-6}$" if not labeled_el else None,
                )
                labeled_el = True

        ax_a.set_xlabel("Timesteps $N$ [steps]")
        ax_a.set_ylabel("Max error $|\\Delta S|_\\infty$ [linear]")
        ax_a.set_title("Convergence vs. timesteps", pad=8)
        figstyle.panel_label(ax_a, "(a)", x=-0.18, y=1.13)
        figstyle.place_legend_below(ax_a, ncol=2, y_offset=-0.24, fontsize=8.5)
        figstyle.spectrum_grid(ax_a)

        # (b) Tail fraction and error per frequency + wall-time summary
        tail_f = np.maximum(
            np.asarray(cav["tail_fraction_vs_freq"], dtype=float), 1e-12
        )
        err_f = np.maximum(np.asarray(cav["err_ext_vs_freq"], dtype=float), 1e-12)
        ax_b.semilogy(
            freqs_ghz,
            tail_f,
            color="#0072B2",
            lw=1.5,
            label="Tail fraction $|T|/(\\sqrt{Z_0}|a_1|)$",
        )
        ax_b.semilogy(
            freqs_ghz,
            err_f,
            color="#D55E00",
            ls="--",
            lw=1.5,
            label="Extrapolated error $|S_{\\mathrm{ext}}-S_{\\mathrm{ref}}|$",
        )
        ax_b.set_ylim(1e-9, 10.0)
        tm = cav["timing"]
        txt = (
            f"Step {tm['mean_step_s']:.2f} s + fit {tm['mean_fit_s']:.2f} s "
            f"= {tm['mean_total_s']:.2f} s\n"
            f"vs. trunc {tm['est_trunc_3e_3_wall_s']:.1f} s "
            f"({tm['speedup_vs_trunc_3e_3']:.1f}$\\times$ speedup)\n"
            f"Break-even $\\approx {tm['breakeven_cells']:.0f}$ cells"
        )
        ax_b.set_xlabel("Frequency $f$ [GHz]")
        ax_b.set_ylabel("Magnitude [linear]")
        ax_b.set_title("Tail & error at $N_{\\mathrm{stop}}$", pad=8)
        figstyle.panel_label(ax_b, "(b)", x=-0.18, y=1.13)
        ax_b.text(
            0.16,
            0.46,
            txt,
            transform=ax_b.transAxes,
            fontsize=8.5,
            color=figstyle.INK,
            va="center",
            ha="left",
        )
        figstyle.place_legend_below(ax_b, ncol=1, y_offset=-0.24, fontsize=8.5)
        figstyle.spectrum_grid(ax_b)

        out_path = os.path.join(outdir, "ringdown_extrapolation_cavity_convergence.png")
        figstyle.save(fig, out_path, close=True, auto_legend_below=False)
        print(f"Wrote {out_path}")


def plot_cavity_figure(data, outdir):
    """Render both 2-panel cavity study figures."""
    plot_cavity_spectrum_figure(data, outdir)
    plot_cavity_convergence_figure(data, outdir)


def plot_limits_figure(data, outdir):
    """Render 3-panel echo guard and open low-Q line limits figure."""
    arms = data["arms"]
    echo = arms["line_echo"]
    open_line = arms["line_open"]

    with figstyle.apply_style():
        fig, axes = figstyle.new_figure(
            ncols=3, nrows=1, width_in=figstyle.FULL_WIDTH_IN, height_in=3.3
        )
        ax_a, ax_b, ax_c = axes[0], axes[1], axes[2]

        # (a) Echo line port voltage and stop times (guard on vs guard off)
        wf = echo["waveform_plot"]
        t_ns = np.asarray(wf["t_ns"], dtype=float)
        v_rec = np.asarray(wf["v_rec"], dtype=float)
        t_echo_ns = float(echo["t_echo_ns"])
        t_off_ns = float(echo["guard_off"]["t_stop_ns"])
        t_on_ns = float(echo["guard_on"]["t_stop_ns"])

        ax_a.plot(t_ns, v_rec, color="#1A1A1A", lw=1.2, marker="none", label="$V_1(t)$")
        ax_a.axvline(
            t_echo_ns,
            color="#0072B2",
            ls="--",
            lw=1.4,
            label=f"$t_{{\\mathrm{{echo}}}}={t_echo_ns:.1f}$ ns",
        )
        ax_a.axvline(
            t_off_ns,
            color="#D55E00",
            ls=":",
            lw=1.5,
            label=f"Guard off ({t_off_ns:.1f} ns)",
        )
        ax_a.axvline(
            t_on_ns,
            color="#009E73",
            ls="-.",
            lw=1.4,
            label=f"Guard on ({t_on_ns:.1f} ns)",
        )
        ax_a.set_xlabel("Time $t$ [ns]")
        ax_a.set_ylabel("Port voltage $V_1$ [V]")
        ax_a.set_title("Echo waveform", pad=8)
        figstyle.panel_label(ax_a, "(a)", x=-0.24, y=1.14)
        figstyle.place_legend_below(ax_a, ncol=1, y_offset=-0.25, fontsize=8.5)
        figstyle.spectrum_grid(ax_a)

        # (b) Echo line energy_closure per check vs threshold 0.5
        hist_on = echo["guard_on"]["info"]["history"]
        dt_s = float(echo["dt_s"])
        t_chk_ns = np.asarray([(h["n"] + 1) * dt_s * 1e9 for h in hist_on], dtype=float)
        closures = np.maximum(
            np.asarray([h["energy_closure"] for h in hist_on], dtype=float), 1e-20
        )
        ax_b.semilogy(
            t_chk_ns,
            closures,
            color="#0072B2",
            marker="o",
            ms=4.2,
            lw=1.5,
            label="$E_{\\mathrm{tail}} / W_{\\mathrm{field}}$",
        )
        ax_b.axhline(0.5, color="#D55E00", ls="--", lw=1.3, label="Min threshold $0.5$")
        ax_b.axvline(
            t_echo_ns, color="#1A1A1A", ls=":", lw=1.2, label="$t_{\\mathrm{echo}}$"
        )
        ax_b.set_ylim(1e-21, 25.0)
        ax_b.set_xlabel("Check time $t$ [ns]")
        ax_b.set_ylabel("$E_{\\mathrm{tail}}/W_{\\mathrm{field}}$ [ratio]")
        ax_b.set_title("Energy closure", pad=8)
        figstyle.panel_label(ax_b, "(b)", x=-0.24, y=1.14)
        figstyle.place_legend_below(ax_b, ncol=1, y_offset=-0.25, fontsize=8.5)
        figstyle.spectrum_grid(ax_b)

        # (c) Open low-Q line (nothing gained, identical S)
        f_open_ghz = np.asarray(open_line["freqs_hz"], dtype=float) / 1e9
        s21_leg = np.asarray(open_line["s21_abs_legacy"], dtype=float)
        s21_ext = np.asarray(open_line["s21_abs_extrapolate"], dtype=float)
        ax_c.plot(
            f_open_ghz,
            s21_leg,
            color="#1A1A1A",
            lw=1.8,
            label=f"Legacy ($N={open_line['nt_legacy'][0]}$)",
        )
        ax_c.plot(
            f_open_ghz,
            s21_ext,
            color="#009E73",
            ls="--",
            lw=1.5,
            label=f"Extrapolated ($N={open_line['nt_extrapolate'][0]}$)",
        )
        max_diff = float(open_line["max_s_diff"])
        exp_d = int(np.floor(np.log10(max_diff)))
        mant_d = max_diff / (10.0**exp_d)
        ax_c.text(
            0.96,
            0.88,
            f"$|\\Delta S|_\\infty = {mant_d:.1f}\\times 10^{{{exp_d}}}$",
            transform=ax_c.transAxes,
            fontsize=8.5,
            color=figstyle.INK,
            ha="right",
            va="top",
        )
        ax_c.set_xlabel("Frequency $f$ [GHz]")
        ax_c.set_ylabel("$|S_{21}(f)|$ [linear]")
        ax_c.set_title("Open low-$Q$ line", pad=8)
        figstyle.panel_label(ax_c, "(c)", x=-0.24, y=1.14)
        figstyle.place_legend_below(ax_c, ncol=1, y_offset=-0.25, fontsize=8.5)
        figstyle.spectrum_grid(ax_c)

        out_path = os.path.join(outdir, "ringdown_extrapolation_limits.png")
        figstyle.save(fig, out_path, close=True, auto_legend_below=False)
        print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot time-domain ring-down extrapolation study figures."
    )
    parser.add_argument("--results", required=True, help="Input study JSON file.")
    parser.add_argument("--outdir", help="Output directory for PNGs.")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print formatted summary of study numbers.",
    )
    args = parser.parse_args()

    if not args.outdir and not args.summary:
        parser.error("Provide --outdir to render figures and/or --summary.")

    with open(args.results, encoding="utf-8") as fh:
        data = json.load(fh)

    if args.summary:
        print_summary(data)

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        plot_cavity_figure(data, args.outdir)
        plot_limits_figure(data, args.outdir)


if __name__ == "__main__":
    main()
