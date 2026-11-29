# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# SPDX-License-Identifier: Apache-2.0         #
# ########################################### #

"""
Publication-styled figure generator and summary reporter for the RF benchmark
suite (`studies/rf-bench/plot_rf_bench.py`).

Uses ``matplotlib`` (Agg backend) and ``wakis.figstyle`` to render:
* ``rf_bench_cells.png``: 2x2 panels of error vs grid cells per case for both
  arms with pre-registered accuracy gates.
* ``rf_bench_convergence.png``: 2x2 panels of error vs counted solver time per
  case showing repeat scatter, geometric-mean ladder curves, pre-registered
  gates, and time-to-accuracy markers.
* ``rf_bench_spectra.png``: 2x2 panels of simulated finest-rung spectra vs
  analytic/semi-analytic references per case.
* ``rf_bench_score.png``: 1x2 panels of per-case speed ratios and geometric-mean
  suite score with ``+-2`` standard-error bars.

Passing ``--summary`` prints every full-study number quoted in
``docs/physicsguide_sections/rf_bench.md``.
"""

import argparse
import json
import logging
import math
import statistics
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.ticker as mticker
import numpy as np
from scipy.constants import c as c0

from wakis import figstyle
from wakis.benchmarks.rf.cases import SCORED, get_rf_case, list_rf_cases
from wakis.benchmarks.rf.score import (
    make_reference,
    rung_times,
    score_records,
    time_to_accuracy,
    total_time_s,
)


def _arm_label(arm_name):
    if arm_name == "wakis-cart-conformal":
        return "Conformal FIT"
    if arm_name == "wakis-cart-staircase":
        return "Staircase FIT"
    return str(arm_name)


def _load_results(path):
    p = Path(path)
    if p.is_dir():
        records = []
        for f in sorted(p.glob("*.json")):
            data = json.loads(f.read_text())
            if isinstance(data, dict) and data["schema"] == "rfbench-record/1":
                records.append(data)
            elif isinstance(data, dict) and "records" in data:
                records.extend(data["records"])
        return {
            "records": records,
            "synthetic": any(bool(r["synthetic"]) for r in records),
        }
    data = json.loads(p.read_text())
    if isinstance(data, list):
        return {
            "records": data,
            "synthetic": any(bool(r["synthetic"]) for r in data),
        }
    return data


def _ordered_cases(records):
    all_cases = list_rf_cases(status="active") + list_rf_cases(status="control")
    present = [
        c for c in all_cases if any(r["case"] == c and "metrics" in r for r in records)
    ]
    return present if present else list(SCORED)


def _stamp_synthetic(fig, is_synthetic):
    if is_synthetic:
        fig.text(
            0.5,
            0.99,
            "SYNTHETIC DATA (dry run / test double)",
            ha="center",
            va="top",
            fontsize=10.0,
            fontweight="bold",
            color="#D55E00",
        )


def _clean_log_axes(ax, x_vals, y_vals):
    """Disable overlapping minor log tick labels and ensure readable major ticks."""
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
    if x_max / max(x_min, 1e-30) < 20.0:
        if x_max > 1e4:
            ax.set_xticks([2e5, 5e5, 1e6])
            ax.set_xticklabels([r"$2\times 10^5$", r"$5\times 10^5$", r"$10^6$"])
        else:
            ax.set_xticks([50.0, 100.0, 250.0, 600.0])
            ax.set_xticklabels(["50", "100", "250", "600"])


def _save_2x2(fig, out_path):
    fig.subplots_adjust(
        left=0.11, right=0.97, top=0.91, bottom=0.14, wspace=0.35, hspace=0.46
    )
    fig._wakis_custom_layout = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        figstyle.finish(fig, max_panels=4, auto_legend_below=False)
        return figstyle.save(fig, out_path, close=True, auto_legend_below=False)


def plot_cells(records, outdir, is_synthetic=False):
    """Render rf_bench_cells.png (2x2 error vs grid cells per case, both arms + gate)."""
    figstyle.apply_style()
    case_names = _ordered_cases(records)[:4]
    fig, axes = figstyle.new_figure(
        width_in=figstyle.FULL_WIDTH_IN,
        height_in=5.6,
        nrows=2,
        ncols=2,
    )
    axes_flat = np.asarray(axes).ravel()

    for idx, c_name in enumerate(case_names):
        ax = axes_flat[idx]
        figstyle.spectrum_grid(ax)
        case = get_rf_case(c_name)
        c_recs = [
            r for r in records if r["case"] == c_name and "metrics" in r and "cost" in r
        ]
        arms = sorted({r["arm"] for r in c_recs})
        all_cells = []
        all_errs = [float(case.gate)]
        for a_idx, arm in enumerate(arms):
            arm_recs = [r for r in c_recs if r["arm"] == arm]
            st = figstyle.series_style(a_idx, with_marker=True)
            rt = rung_times(arm_recs)
            rungs = sorted(rt.values(), key=lambda x: float(x["resolution"]))
            cells = [
                next(
                    int(r["cost"]["cells"])
                    for r in arm_recs
                    if int(r["rung"]) == int(rg["rung"])
                )
                for rg in rungs
            ]
            errs = [float(rg["error"]) for rg in rungs]
            all_cells.extend(cells)
            all_errs.extend(errs)
            ax.plot(cells, errs, label=_arm_label(arm), **st)

        ax.axhline(
            case.gate,
            color="#D55E00",
            ls=":",
            lw=1.6,
            label="Accuracy gate",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        _clean_log_axes(ax, all_cells, all_errs)
        ax.set_title(c_name)
        figstyle.panel_label(ax, f"({chr(ord('a') + idx)})", x=-0.20, y=1.11)
        ax.set_xlabel("Grid cells [count]")
        unit = "dB" if case.kind == "rcs" else "1"
        ax.set_ylabel(f"Error [{unit}]")
        if idx >= 2:
            figstyle.place_legend_below(ax, ncol=2, y_offset=-0.26, fontsize=8.5)

    for idx in range(len(case_names), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    _stamp_synthetic(fig, is_synthetic)
    out_path = Path(outdir) / "rf_bench_cells.png"
    return _save_2x2(fig, out_path)


def plot_convergence(records, outdir, is_synthetic=False):
    """Render rf_bench_convergence.png (2x2 error vs counted time per case)."""
    figstyle.apply_style()
    case_names = _ordered_cases(records)[:4]
    fig, axes = figstyle.new_figure(
        width_in=figstyle.FULL_WIDTH_IN,
        height_in=5.6,
        nrows=2,
        ncols=2,
    )
    axes_flat = np.asarray(axes).ravel()

    for idx, c_name in enumerate(case_names):
        ax = axes_flat[idx]
        figstyle.spectrum_grid(ax)
        case = get_rf_case(c_name)
        c_recs = [
            r for r in records if r["case"] == c_name and "metrics" in r and "cost" in r
        ]
        arms = sorted({r["arm"] for r in c_recs})
        all_times = []
        all_errs = [float(case.gate)]
        for a_idx, arm in enumerate(arms):
            arm_recs = [r for r in c_recs if r["arm"] == arm]
            st = figstyle.series_style(a_idx, with_marker=True)
            t_pts = [total_time_s(r) for r in arm_recs]
            e_pts = [float(r["metrics"]["error"]) for r in arm_recs]
            all_times.extend(t_pts)
            all_errs.extend(e_pts)
            ax.scatter(t_pts, e_pts, color=st["color"], alpha=0.35, s=16)

            rt = rung_times(arm_recs)
            rungs = sorted(rt.values(), key=lambda x: float(x["resolution"]))
            t_mean = [float(rg["time_s"]) for rg in rungs]
            e_mean = [float(rg["error"]) for rg in rungs]
            ax.plot(t_mean, e_mean, label=_arm_label(arm), **st)

            tta = time_to_accuracy(arm_recs, case.gate)
            if tta["tta_s"] is not None:
                ax.scatter(
                    [tta["tta_s"]],
                    [case.gate],
                    color=st["color"],
                    marker="*",
                    s=85,
                    zorder=5,
                )

        ax.axhline(
            case.gate,
            color="#D55E00",
            ls=":",
            lw=1.6,
            label="Accuracy gate",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        _clean_log_axes(ax, all_times, all_errs)
        ax.set_title(c_name)
        figstyle.panel_label(ax, f"({chr(ord('a') + idx)})", x=-0.20, y=1.11)
        ax.set_xlabel("Counted time [s]")
        unit = "dB" if case.kind == "rcs" else "1"
        ax.set_ylabel(f"Error [{unit}]")
        if idx >= 2:
            figstyle.place_legend_below(ax, ncol=2, y_offset=-0.26, fontsize=8.5)

    for idx in range(len(case_names), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    _stamp_synthetic(fig, is_synthetic)
    out_path = Path(outdir) / "rf_bench_convergence.png"
    return _save_2x2(fig, out_path)


def plot_spectra(records, outdir, is_synthetic=False):
    """Render rf_bench_spectra.png (2x2 finest-rung spectra vs reference per case)."""
    figstyle.apply_style()
    case_names = _ordered_cases(records)[:4]
    fig, axes = figstyle.new_figure(
        width_in=figstyle.FULL_WIDTH_IN,
        height_in=5.6,
        nrows=2,
        ncols=2,
    )
    axes_flat = np.asarray(axes).ravel()

    for idx, c_name in enumerate(case_names):
        ax = axes_flat[idx]
        figstyle.spectrum_grid(ax)
        case = get_rf_case(c_name)
        ref = case.reference_values()
        f_ghz = np.asarray(case.freqs_hz, dtype=float) / 1e9

        if case.kind == "rcs":
            ax.plot(
                f_ghz,
                10.0 * np.log10(ref["rcs_m2"]),
                color=figstyle.INK,
                lw=2.0,
                ls="-",
                marker="none",
                label="Reference",
            )
            ax.set_ylabel(r"RCS $\sigma$ [dBsm]")
        else:
            ax.plot(
                f_ghz,
                np.abs(ref["s11"]),
                color=figstyle.INK,
                lw=2.0,
                ls="-",
                marker="none",
                label="Reference",
            )
            ax.set_ylabel(r"$|S_{11}|$ [1]")

        c_recs = [r for r in records if r["case"] == c_name and "metrics" in r]
        arms = sorted({r["arm"] for r in c_recs})
        for a_idx, arm in enumerate(arms):
            arm_recs = [r for r in c_recs if r["arm"] == arm]
            max_rung = max(int(r["rung"]) for r in arm_recs)
            r_finest = next(r for r in arm_recs if int(r["rung"]) == max_rung)
            sp = r_finest["metrics"]["spectra"]
            st = figstyle.series_style(
                a_idx, with_marker=True, lw=1.5, ms=4.2, markevery=5
            )
            lbl = _arm_label(arm)
            if case.kind == "rcs":
                rcs_arr = np.asarray(sp["rcs_m2"], dtype=float)
                ax.plot(f_ghz, 10.0 * np.log10(rcs_arr), label=lbl, **st)
            else:
                s11 = np.asarray(sp["s11_real"], dtype=float) + 1j * np.asarray(
                    sp["s11_imag"], dtype=float
                )
                ax.plot(f_ghz, np.abs(s11), label=lbl, **st)

        ax.set_title(c_name)
        figstyle.panel_label(ax, f"({chr(ord('a') + idx)})", x=-0.20, y=1.11)
        ax.set_xlabel("Frequency [GHz]")
        if idx >= 2:
            figstyle.place_legend_below(ax, ncol=2, y_offset=-0.26, fontsize=8.5)

    for idx in range(len(case_names), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    _stamp_synthetic(fig, is_synthetic)
    out_path = Path(outdir) / "rf_bench_spectra.png"
    return _save_2x2(fig, out_path)


def _collect_scores(data, records, reference, is_synthetic):
    score_objs = []
    if isinstance(data, dict) and data.get("schema") == "rfbench-score/1":
        score_objs.append(data)
        return score_objs
    if (
        reference is None
        and records
        and any(r["arm"] == "wakis-cart-conformal" for r in records)
    ):
        try:
            reference = make_reference(
                records, "wakis-cart-conformal", allow_synthetic=is_synthetic
            )
        except ValueError:
            reference = None
    if reference is not None and records:
        arms = sorted({r["arm"] for r in records})
        for arm in arms:
            try:
                sc = score_records(
                    records, reference, arm, mode="ladder", allow_synthetic=True
                )
                score_objs.append(sc)
            except ValueError as exc:
                print(f"Skipping score for {arm}: {exc}")
    return score_objs


def plot_score(data, records, reference, outdir, is_synthetic=False):
    """Render rf_bench_score.png (1x2 per-case speed ratios and suite score)."""
    score_objs = _collect_scores(data, records, reference, is_synthetic)
    if not score_objs:
        print("Omitting rf_bench_score.png: no reference file or score data available.")
        return None

    figstyle.apply_style()
    fig, axes = figstyle.new_figure(
        width_in=figstyle.FULL_WIDTH_IN, height_in=3.4, nrows=1, ncols=2
    )
    ax_ratios, ax_score = axes[0], axes[1]
    figstyle.spectrum_grid(ax_ratios)
    figstyle.spectrum_grid(ax_score)

    cases_list = list(SCORED)
    x_pos = np.arange(len(cases_list))
    width = 0.72 / max(1, len(score_objs))

    for i, sc in enumerate(score_objs):
        color = figstyle.PALETTE[i % len(figstyle.PALETTE)]
        arm = sc["arm"]
        ratios_dict = sc["ratios"]
        x_bars = []
        y_bars = []
        for c_idx, c_name in enumerate(cases_list):
            x_c = float(x_pos[c_idx] + (i - 0.5 * (len(score_objs) - 1)) * width)
            if c_name in ratios_dict:
                x_bars.append(x_c)
                y_bars.append(float(ratios_dict[c_name]))
            else:
                ax_ratios.text(
                    x_c,
                    0.08,
                    "fail",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=color,
                    rotation=90,
                )
        ax_ratios.bar(
            x_bars,
            y_bars,
            width=width,
            color=color,
            label=_arm_label(arm),
        )

        val = sc["score"]
        se = sc["ln_score_se"]
        if val is not None:
            yerr = None
            if se is not None:
                lo = val * (1.0 - math.exp(-2.0 * float(se)))
                hi = val * (math.exp(2.0 * float(se)) - 1.0)
                yerr = [[lo], [hi]]
            ax_score.bar([i], [val], width=0.45, color=color, yerr=yerr, capsize=4)
        else:
            ax_score.text(
                i,
                120.0,
                "incomplete\n(1/3 cases)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=color,
            )

    ax_ratios.axhline(1.0, color=figstyle.INK, ls="--", lw=1.1, label="Reference (1.0)")
    ax_ratios.set_xticks(x_pos)
    ax_ratios.set_xticklabels(cases_list)
    ax_ratios.set_ylabel(r"Speed ratio $T_{\mathrm{ref}} / T$ [1]")
    ax_ratios.set_title("Per-case speed ratios")
    figstyle.panel_label(ax_ratios, "(a)", x=-0.18, y=1.10)
    figstyle.place_legend_below(ax_ratios, ncol=2, y_offset=-0.24, fontsize=8.5)

    ax_score.set_xticks(range(len(score_objs)))
    ax_score.set_xticklabels([_arm_label(s["arm"]) for s in score_objs])
    ax_score.axhline(
        1000.0, color=figstyle.INK, ls="--", lw=1.1, label="Reference (1000)"
    )
    ax_score.set_ylim(0.0, 1750.0)
    ax_score.set_ylabel("Suite score [ref = 1000]")
    ax_score.set_title(r"Suite score ($\pm 2$ SE)")
    figstyle.panel_label(ax_score, "(b)", x=-0.18, y=1.10)
    figstyle.place_legend_below(ax_score, ncol=1, y_offset=-0.24, fontsize=8.5)

    _stamp_synthetic(fig, is_synthetic)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.26, wspace=0.34)
    fig._wakis_custom_layout = True
    out_path = Path(outdir) / "rf_bench_score.png"
    return figstyle.save(fig, out_path, close=True, auto_legend_below=False)


def print_summary(records, reference=None):
    """Print all full-study numbers for docs/physicsguide_sections/rf_bench.md."""
    is_synth = any(bool(r["synthetic"]) for r in records)
    if reference is None and any(r["arm"] == "wakis-cart-conformal" for r in records):
        reference = make_reference(
            records, "wakis-cart-conformal", allow_synthetic=is_synth
        )

    m0 = records[0]["machine"]
    print(
        f"Summary: {len(records)} records on {m0['machine_type']} ({m0['cpu']}), "
        f"threads={records[0]['cost']['threads']}, synthetic={is_synth}"
    )

    for c_name in _ordered_cases(records):
        case = get_rf_case(c_name)
        c_recs = [r for r in records if r["case"] == c_name and "metrics" in r]
        for arm in sorted({r["arm"] for r in c_recs}):
            arm_recs = [r for r in c_recs if r["arm"] == arm]
            rt = rung_times(arm_recs)
            err_unit = arm_recs[0]["metrics"]["error_unit"]
            print(f"\n[{c_name} | {arm}] (gate={case.gate} {err_unit})")
            for rg_idx in sorted(rt):
                v = rt[rg_idx]
                rg_recs = [r for r in arm_recs if int(r["rung"]) == int(rg_idx)]
                cells = int(rg_recs[0]["cost"]["cells"])
                steps = int(rg_recs[0]["cost"]["steps"])
                ts = [total_time_s(r) for r in rg_recs]
                med_t = statistics.median(ts)
                m = rg_recs[0]["metrics"]
                f_ghz = float(m["argmax_freq_hz"]) / 1e9
                if case.kind == "rcs":
                    ka = (
                        2.0
                        * math.pi
                        * float(m["argmax_freq_hz"])
                        * float(case.geometry["radius_m"])
                        / c0
                    )
                    diag_str = f"argmax_f={f_ghz:.4f} GHz (ka={ka:.2f})"
                else:
                    pbal = float(m["diagnostics"]["power_balance_max"])
                    diag_str = f"argmax_f={f_ghz:.4f} GHz, power_balance_max={pbal:.5f}"
                print(
                    f"  rung {rg_idx}: q={v['resolution']}, cells={cells} "
                    f"({cells / 1e6:.2f}M), steps={steps}, "
                    f"error={v['error']:.4f} {err_unit} "
                    f"({v['error']:.6f}), pass={v['gate_pass']}, "
                    f"median_t={med_t:.2f} s ({med_t:.3f} s), "
                    f"geomean_t={v['time_s']:.2f} s ({v['time_s']:.3f} s), "
                    f"ln_t_se={v['ln_time_se']:.4f}, {diag_str}"
                )

    if reference is not None:
        print("\n[Reference certified rungs]")
        for c_name, ref_c in sorted(reference["cases"].items()):
            print(
                f"  {c_name}: rung={ref_c['certified_rung']}, "
                f"q={ref_c['resolution']}, error={ref_c['error']:.6f}, "
                f"time_s={ref_c['time_s']:.2f} s ({ref_c['time_s']:.3f} s), "
                f"ln_time_se={ref_c['ln_time_se']:.5f}"
            )

        print("\n[Ladder scores]")
        for arm in sorted({r["arm"] for r in records}):
            sc = score_records(
                records, reference, arm, mode="ladder", allow_synthetic=is_synth
            )
            if sc["score"] is not None:
                val = float(sc["score"])
                se = float(sc["ln_score_se"])
                se_abs = val * se
                lo_2se = val * math.exp(-2.0 * se)
                hi_2se = val * math.exp(2.0 * se)
                print(
                    f"  {arm}: complete={sc['complete']}, score={val:.2f} "
                    f"({val:.4f}), ln_score_se={se:.5f}, "
                    f"1SE={se_abs:.2f}, 2SE=[{lo_2se:.2f}, {hi_2se:.2f}]"
                )
            else:
                part = sc["partial_score"]
                part_str = f"{part:.2f}" if part is not None else "None"
                print(
                    f"  {arm}: complete={sc['complete']}, score=None, "
                    f"partial_score={part_str}, invalid={sc['invalid']}"
                )
            for c_name in SCORED:
                tta = sc["time_to_accuracy"][c_name]
                ratios_map = sc["ratios"]
                ratio = ratios_map[c_name] if c_name in ratios_map else None  # noqa: SIM401
                print(
                    f"    {c_name}: kind={tta['kind']}, tta_s={tta['tta_s']}, "
                    f"ln_tta_se={tta['ln_tta_se']}, ratio={ratio}"
                )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Render publication figures and print summary numbers for the RF benchmark suite."
    )
    parser.add_argument(
        "--results", required=True, help="Suite JSON, score JSON, or records directory."
    )
    parser.add_argument("--outdir", default=None, help="Output directory for PNGs.")
    parser.add_argument(
        "--reference", default=None, help="Optional rfbench-reference/1 JSON file."
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print full-study summary tables and scores to stdout.",
    )
    args = parser.parse_args(argv)

    if not args.summary and args.outdir is None:
        parser.error("--outdir is required unless --summary is set.")

    data = _load_results(args.results)
    records = data["records"] if isinstance(data, dict) and "records" in data else []
    reference = json.loads(Path(args.reference).read_text()) if args.reference else None
    is_synth = bool(
        (isinstance(data, dict) and data.get("synthetic", False))
        or any(bool(r["synthetic"]) for r in records)
        or (reference is not None and reference.get("synthetic", False))
    )

    if args.summary and records:
        print_summary(records, reference=reference)

    if args.outdir is not None:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        if records:
            p_cells = plot_cells(records, outdir, is_synthetic=is_synth)
            p_conv = plot_convergence(records, outdir, is_synthetic=is_synth)
            p_spec = plot_spectra(records, outdir, is_synthetic=is_synth)
            print(f"Wrote {p_cells}, {p_conv}, and {p_spec}")
        p_score = plot_score(data, records, reference, outdir, is_synthetic=is_synth)
        if p_score is not None:
            print(f"Wrote {p_score}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
