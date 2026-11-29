# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Merge per-arm shape-tuning study JSON files and evaluate P1-P9 verdicts
(`studies/unstructured-shape-tuning/merge_results.py`).

Usage
-----
    python studies/unstructured-shape-tuning/merge_results.py --indir DIR --out FILE [--summary]
    python studies/unstructured-shape-tuning/merge_results.py --summary [FILE]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

DEFAULT_MERGED = Path(__file__).resolve().parents[2] / "out_full" / "merged.json"


def _evaluate_verdicts(arms: dict) -> dict:
    """Compute verdicts ('confirmed' | 'refuted' | 'unresolved') for P1-P9."""
    verdicts = {}

    # P1: ds_direct vs ds_adjoint <= 1e-9, FD d/d2 ratio in [3.5, 4.5], Richardson <= 1e-6
    if "deriv" in arms and arms["deriv"]["levels"]:
        lv0 = arms["deriv"]["levels"][0]
        freqs = lv0["frequencies"]
        max_adj = max(f["rel_direct_vs_adjoint"] for f in freqs)
        ratios = [
            p["ratio_1e3_over_5e4"] for f in freqs for p in f["parameters"].values()
        ]
        rich_errs = [
            p["richardson_rel_error"] for f in freqs for p in f["parameters"].values()
        ]
        ok_p1 = (
            max_adj <= 1e-9
            and all(3.5 <= r <= 4.5 for r in ratios)
            and max(rich_errs) <= 1e-6
        )
        verdicts["P1"] = {
            "verdict": "confirmed" if ok_p1 else "refuted",
            "max_rel_direct_vs_adjoint": float(max_adj),
            "fd_ratio_range": [float(min(ratios)), float(max(ratios))],
            "max_richardson_rel_error": float(max(rich_errs)),
        }

    # P2, P3, P7 from tuning arm
    if "tuning" in arms:
        tun = arms["tuning"]
        slopes = tun["slopes"]
        r_pos_o2 = slopes["log2_ratio_2_over_1_order2_pos"]
        r_neg_o2 = slopes["log2_ratio_2_over_1_order2_neg"]
        r_pos_o1 = slopes["log2_ratio_2_over_1_order1_pos"]
        r_neg_o1 = slopes["log2_ratio_2_over_1_order1_neg"]
        s_ex = slopes["exact_pos"]["slope"]
        ok_p2 = (
            r_pos_o2 is not None
            and 2.5 <= r_pos_o2 <= 3.5
            and 2.5 <= r_neg_o2 <= 3.5
            and 1.5 <= r_pos_o1 <= 2.5
            and 1.5 <= r_neg_o1 <= 2.5
        )
        verdicts["P2"] = {
            "verdict": "confirmed" if ok_p2 else "refuted",
            "log2_ratio_order2_pos": r_pos_o2,
            "log2_ratio_order2_neg": r_neg_o2,
            "log2_ratio_order1_pos": r_pos_o1,
            "log2_ratio_order1_neg": r_neg_o1,
            "exact_slope_pos": s_ex,
        }

        k_rows = {
            r["k_linewidths"]: r
            for r in tun["k_sweep"]
            if abs(r["k_linewidths"]) in (1.0, 2.0)
        }
        max_mod_err_12 = max(r["err_order2"] for r in k_rows.values())
        ok_t1_bound = all(
            r["err_s_taylor1"] >= 0.5 * r["one_pole_taylor1_formula"]
            for r in k_rows.values()
        )
        max_s21_t1_k2 = max(
            k_rows[-2.0]["max_abs_s21"]["s_taylor1"],
            k_rows[2.0]["max_abs_s21"]["s_taylor1"],
        )
        ok_p3 = max_mod_err_12 <= 0.02 and ok_t1_bound and max_s21_t1_k2 > 1.0
        verdicts["P3"] = {
            "verdict": "confirmed" if ok_p3 else "refuted",
            "max_model_err_abs_k_1_2": float(max_mod_err_12),
            "s_taylor1_exceeds_half_one_pole": bool(ok_t1_bound),
            "max_abs_s21_taylor1_at_k2": float(max_s21_t1_k2),
        }

        max_unit = max(r["unitarity_err"] for r in tun["k_sweep"])
        max_sym = max(r["symmetry_err"] for r in tun["k_sweep"])
        verdicts["P7"] = {
            "verdict": (
                "confirmed" if (max_unit <= 1e-10 and max_sym <= 1e-10) else "refuted"
            ),
            "max_unitarity_err": float(max_unit),
            "max_symmetry_err": float(max_sym),
        }

    # P4 from ablation arm
    if "ablation" in arms:
        combos = {
            (c["basis_label"], c["matrix_mode"]): c
            for c in arms["ablation"]["combinations"]
        }
        c_full_ex = combos[("x0+xi+xij", "exact")]
        c_full_o2 = combos[("x0+xi+xij", "order2")]
        c_xi_o2 = combos[("x0+xi", "order2")]
        c_x0_ex = combos[("x0", "exact")]
        ex_over_o2 = max(
            c_full_ex["errors_by_k"][k] / c_full_o2["errors_by_k"][k]
            for k in ("-1.0", "1.0")
        )
        xi_over_full = max(
            c_xi_o2["errors_by_k"][k] / c_full_o2["errors_by_k"][k]
            for k in ("-1.0", "1.0")
        )
        x0_over_full_ex = min(
            c_x0_ex["errors_by_k"][k] / c_full_ex["errors_by_k"][k]
            for k in ("-1.0", "1.0")
        )
        slope_x0_ex = c_x0_ex["fitted_order_pos"]["slope"]
        ok_p4 = (
            ex_over_o2 <= 0.1 and 0.5 <= xi_over_full <= 2.0 and x0_over_full_ex >= 10.0
        )
        verdicts["P4"] = {
            "verdict": "confirmed" if ok_p4 else "refuted",
            "max_exact_over_order2_at_k1": float(ex_over_o2),
            "max_x0_xi_over_full_order2_at_k1": float(xi_over_full),
            "min_x0_over_full_exact_at_k1": float(x0_over_full_ex),
            "x0_exact_slope_pos": slope_x0_ex,
        }

    # P5 from qscan arm
    if "qscan" in arms:
        sc = arms["qscan"]["scaling_summary"]
        if sc:
            f_k1 = sc["scaling_factor_k1"]
            f_k2 = sc["scaling_factor_k2"]
            ok_p5 = (1.0 / 3.0 <= f_k1 <= 3.0) and (1.0 / 3.0 <= f_k2 <= 3.0)
            verdicts["P5"] = {
                "verdict": "confirmed" if ok_p5 else "refuted",
                "scaling_factor_k1": f_k1,
                "scaling_factor_k2": f_k2,
                "slope_err_k1_vs_q": sc["slope_err_k1_vs_q"]["slope"],
                "slope_err_k2_vs_q": sc["slope_err_k2_vs_q"]["slope"],
            }
        else:
            verdicts["P5"] = {
                "verdict": "unresolved",
                "reason": "single window in --quick mode; full qscan required",
            }

    # P6 and P8 from extension arm
    if "extension" in arms:
        ext = arms["extension"]
        lv_ok = [lv for lv in ext["p6_extension_levels"] if not lv["skipped"]]
        if lv_ok:
            r1_err = lv_ok[0]["rel_stiffen1_vs_ramp"]
            ok_p6 = r1_err <= 0.05
            if len(lv_ok) >= 2:
                ok_p6 = ok_p6 and (lv_ok[1]["rel_stiffen1_vs_ramp"] < r1_err)
            verdicts["P6"] = {
                "verdict": "confirmed" if ok_p6 else "refuted",
                "refine1_rel_diff": float(r1_err),
                "refine2_rel_diff": (
                    float(lv_ok[1]["rel_stiffen1_vs_ramp"]) if len(lv_ok) >= 2 else None
                ),
            }
        p8 = ext["p8_bisected_stiffening"]
        if p8:
            ok_p8 = p8["mean_frob_stiffen1"] < p8["mean_frob_stiffen0"] and p8[
                "span_stiffen1_m"
            ] >= p8["span_stiffen0_m"] * (1.0 - 1e-6)
            verdicts["P8"] = {
                "verdict": "confirmed" if ok_p8 else "refuted",
                "frob_ratio_stiffen1_over_0": p8["frob_ratio_stiffen1_over_0"],
                "span_stiffen1_m": p8["span_stiffen1_m"],
                "span_stiffen0_m": p8["span_stiffen0_m"],
            }

    # P9 from cost arm
    if "cost" in arms:
        cost = arms["cost"]
        r = cost["ratios"]
        status = r["slider_taylor_vs_full_band_status"]
        verdicts["P9"] = {
            "verdict": (
                "unresolved"
                if status == "UNRESOLVED"
                else (
                    "confirmed"
                    if r["full_band_over_slider_taylor"] > 1.0
                    else "refuted"
                )
            ),
            "build_over_full_band": r["build_over_full_band"],
            "full_band_over_slider_taylor": r["full_band_over_slider_taylor"],
            "ms_per_band_move_taylor": cost["slider_move_taylor"]["ms_per_band_move"],
        }

    return verdicts


def format_summary(data: dict) -> str:
    """Format a human-readable summary of verdicts P1-P9 and full-study metrics."""
    verdicts = data["verdicts"]
    arms = data["arms"]
    lines = ["=== Shape-Tuning Full-Study Summary (P1-P9 Verdicts) ==="]
    for pid in ("P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9"):
        v = verdicts[pid]
        details = ", ".join(f"{k}={val}" for k, val in v.items() if k != "verdict")
        lines.append(f"{pid}: verdict={v['verdict']} ({details})")

    deriv = arms["deriv"]
    lines.append("\n--- Arm: deriv ---")
    for lv in deriv["levels"]:
        ref = lv["refine"]
        if lv["skipped"]:
            lines.append(
                f"refine={ref}: n_cells={lv['n_cells']}, skipped=True "
                f"({lv['skip_reason']})"
            )
            continue
        freqs = lv["frequencies"]
        max_adj = max(f["rel_direct_vs_adjoint"] for f in freqs)
        ratios = [
            p["ratio_1e3_over_5e4"] for f in freqs for p in f["parameters"].values()
        ]
        rich = max(
            p["richardson_rel_error"] for f in freqs for p in f["parameters"].values()
        )
        res = lv["resonance"]
        lines.append(
            f"refine={ref}: n_cells={lv['n_cells']}, n_free={lv['n_free']}, "
            f"h_mm={lv['h_m'] * 1e3:.2f}, f0_GHz={res['f0_hz'] * 1e-9:.5f}, "
            f"FWHM_MHz={res['fwhm_hz'] * 1e-6:.4f}, Q={res['q_factor']:.2f}, "
            f"df0_dL_GHz_per_m={res['df0_dL_hz_per_m'] * 1e-9:.3f}, "
            f"dp_lw_mm={res['dp_lw_m'] * 1e3:.4f}, "
            f"max_rel_adj={max_adj:.3e}, "
            f"fd_ratio=[{min(ratios):.5f}, {max(ratios):.5f}], "
            f"max_rich_err={rich:.3e}"
        )
    scan = deriv["fd_step_scan_refine1"]
    tfit = scan["truncation_slope_fit"]
    lines.append(
        f"fd_step_scan_refine1: f_hi_GHz={scan['f_hi_hz'] * 1e-9:.5f}, "
        f"trunc_slope={tfit['slope']:.4f}+/-{tfit['slope_se']:.4f}, "
        f"min_err_len={min(scan['rel_err_cavity_length']):.3e}, "
        f"min_err_gap={min(scan['rel_err_iris_gap']):.3e}, "
        f"err_len_1e-7={scan['rel_err_cavity_length'][-1]:.3e}, "
        f"err_gap_1e-7={scan['rel_err_iris_gap'][-1]:.3e}"
    )

    tun = arms["tuning"]
    ms = tun["model_summary"]
    sl = tun["slopes"]
    dm = tun["diagonal_move"]
    lines.append("\n--- Arm: tuning ---")
    lines.append(
        f"model_summary: rank={ms['rank']}, n_expansions={ms['n_expansions']}, "
        f"converged={ms['converged']}, cond_max={ms['cond_max']:.3e}, "
        f"err_dp0={ms['err_dp0']:.3e}, residual_dp0_max={ms['residual_dp0_max']:.3e}"
    )
    lines.append(
        f"slopes: order2_pos={sl['order2_pos']['slope']:.4f}+/-{sl['order2_pos']['slope_se']:.4f}, "
        f"order2_neg={sl['order2_neg']['slope']:.4f}+/-{sl['order2_neg']['slope_se']:.4f}, "
        f"order1_pos={sl['order1_pos']['slope']:.4f}+/-{sl['order1_pos']['slope_se']:.4f}, "
        f"order1_neg={sl['order1_neg']['slope']:.4f}+/-{sl['order1_neg']['slope_se']:.4f}, "
        f"exact_pos={sl['exact_pos']['slope']:.4f}+/-{sl['exact_pos']['slope_se']:.4f}"
    )
    for r in tun["k_sweep"]:
        lines.append(
            f"k={r['k_linewidths']:+.2f}: dp_mm={r['dp_m'] * 1e3:+.4f}, "
            f"shift_FWHM={r['shift_fwhm']:+.3f}, min_vr={r['min_volume_ratio']:.4f}, "
            f"err_o2={r['err_order2']:.4e}, err_o1={r['err_order1']:.4e}, "
            f"err_ex={r['err_exact']:.4e}, err_t1={r['err_s_taylor1']:.4f}, "
            f"err_t2={r['err_s_taylor2']:.4f}, max_s21_t1={r['max_abs_s21']['s_taylor1']:.4f}, "
            f"res_max={r['residual_max']:.3e}"
        )
    lines.append(
        f"diagonal_move: dp_mm=[{dm['dp_m'][0] * 1e3:.3f}, {dm['dp_m'][1] * 1e3:.3f}], "
        f"shift_FWHM={dm['shift_fwhm']:.3f}, err_order2={dm['err_order2']:.4e}, "
        f"residual_max={dm['residual_max']:.3e}"
    )

    lines.append("\n--- Arm: ablation ---")
    for c in arms["ablation"]["combinations"]:
        ek = c["errors_by_k"]
        fp = c["fitted_order_pos"]
        lines.append(
            f"basis={c['basis_label']}, matrix={c['matrix_mode']}, rank={c['rank']}: "
            f"err(k=-1)={ek['-1.0']:.4e}, err(k=+1)={ek['1.0']:.4e}, "
            f"err(k=-2)={ek['-2.0']:.4e}, err(k=+2)={ek['2.0']:.4e}, "
            f"slope_pos={fp['slope']:.4f}+/-{fp['slope_se']:.4f}"
        )

    lines.append("\n--- Arm: qscan ---")
    for w in arms["qscan"]["windows"]:
        if not w["single_resonance"]:
            lines.append(f"window={w['window']}: skipped ({w['skip_reason']})")
            continue
        lines.append(
            f"window={w['window']}: f0_GHz={w['f0_hz'] * 1e-9:.5f}, "
            f"FWHM_MHz={w['fwhm_hz'] * 1e-6:.4f}, Q={w['q_factor']:.2f}, "
            f"dp_lw_um={w['dp_lw_m'] * 1e6:.2f}, "
            f"err_k1={w['err_abs_k1']:.4e}, err_k2={w['err_abs_k2']:.4e}"
        )
    sc = arms["qscan"]["scaling_summary"]
    lines.append(
        f"qscan_scaling: q_ratio={sc['q_ratio_narrow_over_wide']:.4f}, "
        f"q_ratio_sq={sc['q_ratio_squared']:.3f}, "
        f"err_ratio_k1={sc['err_ratio_wide_over_narrow_k1']:.2f}, "
        f"err_ratio_k2={sc['err_ratio_wide_over_narrow_k2']:.2f}, "
        f"factor_k1={sc['scaling_factor_k1']:.4f}, "
        f"factor_k2={sc['scaling_factor_k2']:.4f}, "
        f"slope_k1={sc['slope_err_k1_vs_q']['slope']:.4f}+/-{sc['slope_err_k1_vs_q']['slope_se']:.4f}, "
        f"slope_k2={sc['slope_err_k2_vs_q']['slope']:.4f}+/-{sc['slope_err_k2_vs_q']['slope_se']:.4f}"
    )

    ext = arms["extension"]
    lines.append("\n--- Arm: extension ---")
    for lv in ext["p6_extension_levels"]:
        if lv["skipped"]:
            lines.append(f"p6 refine={lv['refine']}: skipped ({lv['skip_reason']})")
            continue
        lines.append(
            f"p6 refine={lv['refine']}: h_mm={lv['h_m'] * 1e3:.2f}, "
            f"rel_stiffen1_vs_ramp={lv['rel_stiffen1_vs_ramp']:.4e}, "
            f"rel_stiffen0_vs_ramp={lv['rel_stiffen0_vs_ramp']:.4e}, "
            f"rel_stiffen1_vs_0={lv['rel_stiffen1_vs_stiffen0']:.4e}"
        )
    p8 = ext["p8_bisected_stiffening"]
    lines.append(
        f"p8_bisected: n_cells={p8['n_cells']}, n_small_10pct={p8['n_small_10pct']}, "
        f"mean_frob_stiffen0={p8['mean_frob_stiffen0']:.4f}, "
        f"mean_frob_stiffen1={p8['mean_frob_stiffen1']:.4f}, "
        f"ratio={p8['frob_ratio_stiffen1_over_0']:.4f}, "
        f"span0_mm={p8['span_stiffen0_m'] * 1e3:.4f}, "
        f"span1_mm={p8['span_stiffen1_m'] * 1e3:.4f}"
    )

    cost = arms["cost"]
    mb = cost["model_build"]
    fb = cost["full_band_resolve"]
    st = cost["slider_move_taylor"]
    se = cost["slider_move_exact"]
    rat = cost["ratios"]
    lines.append("\n--- Arm: cost ---")
    lines.append(
        f"cost: n_cells={cost['n_cells']}, n_free={cost['n_free']}, "
        f"n_band_freqs={cost['n_band_freqs']}, n_exp={cost['n_exp']}, "
        f"rank={cost['rank']}, lu_fac={cost['factorizations_in_build']}, "
        f"backsubs={cost['backsubstitutions_in_build']}, "
        f"build_s={mb['mean_s']:.4f}+/-{mb['se_s']:.4f}, "
        f"full_band_s={fb['mean_s']:.4f}+/-{fb['se_s']:.4f}, "
        f"slider_taylor_ms={st['ms_per_band_move']:.4f}+/-{st['ms_se']:.4f}, "
        f"slider_exact_ms={se['ms_per_band_move']:.4f}+/-{se['ms_se']:.4f}, "
        f"build_over_full={rat['build_over_full_band']:.4f} ({rat['build_vs_full_band_status']}), "
        f"full_over_taylor={rat['full_band_over_slider_taylor']:.2f} ({rat['slider_taylor_vs_full_band_status']}), "
        f"full_over_exact={rat['full_band_over_slider_exact']:.2f}"
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge per-arm shape-tuning study JSON files or print summary."
    )
    parser.add_argument(
        "--indir",
        default=None,
        help="Input directory containing shape_tuning_*.json files.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output merged JSON file path.",
    )
    parser.add_argument(
        "--summary",
        nargs="?",
        const=True,
        default=None,
        help="Print full-study verdict and metric summary from merged JSON.",
    )
    args = parser.parse_args(argv)

    if args.indir is None and args.summary is not None:
        summary_path = (
            args.summary
            if isinstance(args.summary, str)
            else (args.out or str(DEFAULT_MERGED))
        )
        with open(summary_path, encoding="utf-8") as fh:
            merged = json.load(fh)
        print(format_summary(merged))
        return 0

    if not args.indir or not args.out:
        parser.error("--indir and --out are required when not running --summary alone.")

    out_abs = os.path.abspath(args.out)
    candidates = sorted(glob.glob(os.path.join(args.indir, "shape_tuning_*.json")))
    files = [
        p
        for p in candidates
        if os.path.abspath(p) != out_abs
        and not os.path.basename(p).startswith("shape_tuning_study")
    ]
    if not files:
        raise FileNotFoundError(f"No shape_tuning_*.json files found in {args.indir!r}")

    merged_meta = {}
    merged_pred = {}
    merged_arms = {}

    single_files = [
        p for p in files if not os.path.basename(p).startswith("shape_tuning_all")
    ]
    all_files = [p for p in files if os.path.basename(p).startswith("shape_tuning_all")]
    for path in all_files + single_files:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not merged_meta and "meta" in data:
            merged_meta = data["meta"]
        if not merged_pred and "predictions" in data:
            merged_pred = data["predictions"]
        for arm_name, arm_payload in data["arms"].items():
            merged_arms[arm_name] = arm_payload

    verdicts = _evaluate_verdicts(merged_arms)
    merged = {
        "meta": merged_meta,
        "predictions": merged_pred,
        "arms": merged_arms,
        "verdicts": verdicts,
    }

    os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
    with open(out_abs, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)
    print(
        f"[merge_results] merged {len(merged_arms)} arms "
        f"({', '.join(sorted(merged_arms))}) -> {args.out}"
    )
    if args.summary is not None:
        print(format_summary(merged))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
