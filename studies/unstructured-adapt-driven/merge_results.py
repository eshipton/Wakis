# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Merge per-arm driven adaptive study JSON files and compute cross-arm tables
(`studies/unstructured-adapt-driven/merge_results.py`).

Usage
-----
    python studies/unstructured-adapt-driven/merge_results.py --indir DIR --out FILE
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from wakis.unstructured.adapt_driven import delta_s_converged


def _loglog_interp_with_bracket(
    x_curve: np.ndarray, y_curve: np.ndarray, x_target: float
) -> tuple[float, list[float]]:
    """Interpolate y(x_target) in log10-log10 space without extrapolation."""
    x_arr = np.asarray(x_curve, dtype=float)
    y_arr = np.asarray(y_curve, dtype=float)
    order = np.argsort(x_arr)
    x_arr = x_arr[order]
    y_arr = y_arr[order]
    if x_target < x_arr[0] or x_target > x_arr[-1]:
        raise ValueError(f"x_target={x_target} outside [{x_arr[0]}, {x_arr[-1]}]")
    idx = int(np.searchsorted(x_arr, x_target, side="right") - 1)
    idx = min(max(idx, 0), len(x_arr) - 2)
    bracket = [float(x_arr[idx]), float(x_arr[idx + 1])]
    lx = np.log10(x_arr)
    ly = np.log10(np.maximum(y_arr, 1e-30))
    val = float(10.0 ** np.interp(np.log10(x_target), lx, ly))
    return val, bracket


def _compute_dof_ratios(arms: dict) -> dict:
    """
    Compute DOF ratio N_U(err_A) / N_A at equal error (with interpolation
    bracket and censored flag) and error ratio err_U(N_A) / err_A at equal DOFs.
    """
    out = {}
    if "uniform" not in arms:
        return out
    u_hist = arms["uniform"].get("history", [])
    if len(u_hist) < 2:
        return out

    u_dofs = np.array([float(h["n_dofs"]) for h in u_hist])
    u_errs = np.array([float(h["err_ref"]) for h in u_hist])

    for name, arm in arms.items():
        if name in ("slab", "uniform") or arm.get("skipped"):
            continue
        hist = arm.get("history", [])
        if not hist:
            continue

        n0 = float(hist[0]["n_dofs"])
        n_a = float(hist[-1]["n_dofs"])
        err_a = float(hist[-1]["err_ref"])

        reaching = np.flatnonzero(u_errs <= err_a)
        if reaching.size > 0:
            g_idx = int(reaching[0])
            if g_idx == 0:
                n_u = float(u_dofs[0])
                interp_range = [int(u_dofs[0]), int(u_dofs[0])]
            else:
                e_prev, e_cur = float(u_errs[g_idx - 1]), float(u_errs[g_idx])
                n_prev, n_cur = float(u_dofs[g_idx - 1]), float(u_dofs[g_idx])
                t_frac = (np.log(err_a) - np.log(e_prev)) / (
                    np.log(e_cur) - np.log(e_prev)
                )
                n_u = float(
                    np.exp(np.log(n_prev) + t_frac * (np.log(n_cur) - np.log(n_prev)))
                )
                interp_range = [int(n_prev), int(n_cur)]
            censored = False
        else:
            n_u = float(u_dofs[-1])
            interp_range = [int(u_dofs[-2]), int(u_dofs[-1])]
            censored = True

        # Equal-DOF error comparison at the last adaptive pass inside the uniform DOF range
        inside = [h for h in hist if u_dofs[0] <= float(h["n_dofs"]) <= u_dofs[-1]]
        eq_dof_entry = None
        if inside:
            h_in = inside[-1]
            d_in = float(h_in["n_dofs"])
            e_in = float(h_in["err_ref"])
            e_u_in, br_in = _loglog_interp_with_bracket(u_dofs, u_errs, d_in)
            eq_dof_entry = {
                "pass": int(h_in.get("pass", len(inside) - 1)),
                "n_dofs": int(d_in),
                "err_arm": e_in,
                "err_uniform_interp": e_u_in,
                "error_ratio_uniform_over_arm": float(e_u_in / max(e_in, 1e-30)),
                "uniform_dof_bracket": [int(br_in[0]), int(br_in[1])],
            }

        out[name] = {
            "n_0": int(n0),
            "n_a": int(n_a),
            "err_a": err_a,
            "n_u_at_err_a": n_u,
            "dof_ratio_nu_over_na": float(n_u / n_a),
            "predicted_sqrt_na_over_n0": float(np.sqrt(n_a / n0)),
            "interpolation_dof_range": interp_range,
            "censored": bool(censored),
            "equal_dof": eq_dof_entry,
        }
    return out


def _compute_slope_summary(arms: dict) -> dict:
    summary = {
        "predictions": {
            "P1_uniform": -4.0 / 9.0,
            "P2_adaptive": -2.0 / 3.0,
        },
        "arms": {},
    }
    for name, arm in arms.items():
        if arm.get("skipped"):
            continue
        sf = arm.get("slope_fit")
        sf_e2e = arm.get("slope_fit_end_to_end")
        if sf is not None:
            summary["arms"][name] = {
                "tail_slope_fit": sf,
                "end_to_end_slope_fit": sf_e2e,
            }
    return summary


def _compute_extrapolation_table(arms: dict) -> dict:
    out = {}
    for name in ("adaptive", "theta03", "theta07", "uniform"):
        if name not in arms:
            continue
        hist = arms[name].get("history", [])
        rows = []
        for k, h in enumerate(hist):
            err_ref = float(h.get("err_ref", float("nan")))
            ds = float(h.get("delta_s", float("nan")))
            ext = float(h.get("err_extrap", float("nan")))
            rows.append(
                {
                    "pass": int(k),
                    "n_dofs": int(h["n_dofs"]),
                    "delta_s": ds,
                    "err_extrap": ext,
                    "err_ref": err_ref,
                    "ratio_delta_s_over_err_ref": float(ds / err_ref)
                    if (k >= 1 and err_ref > 0.0)
                    else float("nan"),
                    "ratio_err_extrap_over_err_ref": float(ext / err_ref)
                    if (k >= 1 and err_ref > 0.0)
                    else float("nan"),
                }
            )
        out[name] = rows
    return out


def _collect_variants(arms: dict) -> list[tuple[int, dict]]:
    variants = []
    for name, arm in arms.items():
        if name.startswith("variant_") and not arm.get("skipped", False):
            j_idx = int(arm.get("variant", name.split("_", 1)[1]))
            if arm.get("history"):
                variants.append((j_idx, arm))
    variants.sort(key=lambda item: item[0])
    return variants


def _compute_noise_table(arms: dict) -> dict:
    variants = _collect_variants(arms)
    j_cnt = len(variants)
    if j_cnt < 2:
        return {}

    k_min = min(len(v["history"]) for _, v in variants)
    if k_min < 2:
        return {}

    s_seq = [
        [
            np.asarray(h["s_re"], dtype=float) + 1j * np.asarray(h["s_im"], dtype=float)
            for h in v["history"][:k_min]
        ]
        for _, v in variants
    ]

    n_k = []
    for k in range(k_min):
        pair_diffs = [
            float(np.max(np.abs(s_seq[i][k] - s_seq[j][k])))
            for i in range(j_cnt)
            for j in range(i + 1, j_cnt)
        ]
        n_k.append(float(np.median(pair_diffs)))

    steps = []
    d_k_arr = np.zeros((k_min - 1, j_cnt), dtype=float)
    c_k_arr = np.zeros((k_min - 1, j_cnt, j_cnt), dtype=float)

    for k in range(k_min - 1):
        c_list = []
        for j in range(j_cnt):
            d_k_arr[k, j] = float(np.max(np.abs(s_seq[j][k + 1] - s_seq[j][k])))
            for i in range(j_cnt):
                if i != j:
                    c_val = float(np.max(np.abs(s_seq[j][k + 1] - s_seq[i][k])))
                    c_k_arr[k, i, j] = c_val
                    c_list.append(c_val)
        d_med = float(np.median(d_k_arr[k, :]))
        c_med = float(np.median(c_list))
        phi_k = float(n_k[k + 1] / d_med) if d_med > 0.0 else float("nan")
        steps.append(
            {
                "step": int(k),
                "n_k": float(n_k[k]),
                "n_k_next": float(n_k[k + 1]),
                "d_k_per_variant": d_k_arr[k, :].tolist(),
                "d_k_median": d_med,
                "d_k_min": float(np.min(d_k_arr[k, :])),
                "d_k_max": float(np.max(d_k_arr[k, :])),
                "c_k_values": c_list,
                "c_k_median": c_med,
                "c_k_min": float(np.min(c_list)),
                "c_k_max": float(np.max(c_list)),
                "phi_k": phi_k,
            }
        )

    k_late_start = int(np.ceil((k_min - 1) / 2.0))
    late_steps = list(range(k_late_start, k_min - 1))
    g_j = np.zeros(j_cnt, dtype=float)
    for j in range(j_cnt):
        vals = [
            np.log(c_k_arr[k, i, j] / d_k_arr[k, j])
            for k in late_steps
            for i in range(j_cnt)
            if i != j
        ]
        g_j[j] = float(np.mean(vals))

    g_mean = float(np.mean(g_j))
    se = float(np.std(g_j, ddof=1) / np.sqrt(j_cnt))
    if g_mean - 2.0 * se > 0.0:
        verdict = "SUPPORTED"
    elif g_mean + 2.0 * se < 0.0:
        verdict = "REFUTED"
    else:
        verdict = "UNRESOLVED"

    return {
        "n_variants": j_cnt,
        "variant_ids": [j_id for j_id, _ in variants],
        "K": k_min,
        "n_k": n_k,
        "steps": steps,
        "late_steps": late_steps,
        "g_j": g_j.tolist(),
        "G": g_mean,
        "SE": se,
        "verdict": verdict,
    }


def _compute_stop_decision_table(arms: dict, s_ref: np.ndarray) -> dict:
    """
    For a log grid of tolerances `tol`, record stop pass, DOFs, and err_ref/tol
    for nested variant chains and cross chains that take pass k from variant
    (k + offset) mod J.
    """
    variants = _collect_variants(arms)
    j_cnt = len(variants)
    if j_cnt == 0:
        return {}

    k_min = min(len(v["history"]) for _, v in variants)
    tols = np.geomspace(0.005, 0.08, 9).tolist()

    nested_chains = []
    for _, v in variants:
        hist = v["history"][:k_min]
        nested_chains.append(
            {
                "dofs": [int(h["n_dofs"]) for h in hist],
                "delta_s": [float(h["delta_s"]) for h in hist],
                "err_ref": [float(h["err_ref"]) for h in hist],
            }
        )

    cross_chains = []
    if j_cnt >= 2:
        for offset in range(j_cnt):
            s_chain = []
            dofs_chain = []
            err_chain = []
            for k in range(k_min):
                v_idx = (k + offset) % j_cnt
                h = variants[v_idx][1]["history"][k]
                s_k = np.asarray(h["s_re"], dtype=float) + 1j * np.asarray(
                    h["s_im"], dtype=float
                )
                s_chain.append(s_k)
                dofs_chain.append(int(h["n_dofs"]))
                err_chain.append(float(np.max(np.abs(s_k - s_ref))))
            ds_chain = [float("nan")] + [
                float(np.max(np.abs(s_chain[k] - s_chain[k - 1])))
                for k in range(1, k_min)
            ]
            cross_chains.append(
                {
                    "dofs": dofs_chain,
                    "delta_s": ds_chain,
                    "err_ref": err_chain,
                }
            )

    def _eval_chain(chain: dict, tol_val: float) -> dict:
        ds_seq = chain["delta_s"]
        stop_k = len(ds_seq) - 1
        conv = False
        for k in range(len(ds_seq)):
            if delta_s_converged(
                ds_seq[: k + 1], tol_val, min_passes=2, min_converged_passes=2
            ):
                stop_k = k
                conv = True
                break
        err_val = float(chain["err_ref"][stop_k])
        return {
            "converged": conv,
            "stop_pass": int(stop_k),
            "n_dofs": int(chain["dofs"][stop_k]),
            "err_ref": err_val,
            "err_ref_over_tol": float(err_val / tol_val),
        }

    rows = []
    for tol_val in tols:
        n_res = [_eval_chain(ch, tol_val) for ch in nested_chains]
        c_res = [_eval_chain(ch, tol_val) for ch in cross_chains]
        rows.append(
            {
                "tol": float(tol_val),
                "nested": n_res,
                "nested_median_err_ref_over_tol": float(
                    np.median([r["err_ref_over_tol"] for r in n_res])
                ),
                "cross": c_res,
                "cross_median_err_ref_over_tol": float(
                    np.median([r["err_ref_over_tol"] for r in c_res])
                )
                if c_res
                else None,
            }
        )
    return {"tols": tols, "rows": rows}


def _compute_time_to_error(arms: dict) -> dict:
    if "uniform" not in arms:
        return {}
    u_hist = arms["uniform"].get("history", [])
    if not u_hist:
        return {}

    finest_u = u_hist[-1]
    target_err = float(finest_u["err_ref"])
    u_single_s = float(finest_u["t_total_s"])
    u_cum_s = float(finest_u["cum_wall_s"])

    out = {}
    for name, arm in arms.items():
        if name in ("slab", "uniform") or arm.get("skipped"):
            continue
        hist = arm.get("history", [])
        if not hist:
            continue
        reaching = [h for h in hist if float(h["err_ref"]) <= target_err]
        reached = len(reaching) > 0
        h_pick = (
            reaching[0] if reached else min(hist, key=lambda h: float(h["err_ref"]))
        )
        t_cum = float(h_pick["cum_wall_s"])
        out[name] = {
            "reached_finest_uniform_error": bool(reached),
            "target_uniform_err_ref": target_err,
            "picked_pass": int(h_pick["pass"]),
            "picked_dofs": int(h_pick["n_dofs"]),
            "picked_err_ref": float(h_pick["err_ref"]),
            "adapt_cum_wall_s": t_cum,
            "adapt_single_pass_wall_s": float(h_pick["t_total_s"]),
            "uniform_finest_single_solve_s": u_single_s,
            "uniform_finest_cum_wall_s": u_cum_s,
            "ratio_adapt_cum_over_uniform_single": float(
                t_cum / max(u_single_s, 1e-12)
            ),
        }
    return out


def _print_summary(merged: dict) -> None:
    """Print full-study numerical summary from merged results dictionary."""
    meta = merged["meta"]
    ref = merged["reference"]
    arms = merged["arms"]
    slopes = merged["slope_summary"]
    dof_ratios = merged["dof_ratios"]
    extrap = merged["extrapolation_table"]
    noise = merged["noise_table"]
    stop_tbl = merged["stop_decision_table"]
    tte = merged["time_to_error"]

    print("=== Study Metadata & Reference ===")
    print(
        f"git_sha={meta['git_sha']}, cpu={meta['cpu_model']}, "
        f"peak_rss_gb={meta['peak_rss_bytes'] / 1e9:.2f}, "
        f"max_memory_gb={meta['max_memory_gb']:.1f}"
    )
    s_ref = np.asarray(ref["s_re"], dtype=float) + 1j * np.asarray(
        ref["s_im"], dtype=float
    )
    print(
        f"reference: f_hz={ref['f_hz']:.3e}, h_m={ref['h_m']:.5f}, "
        f"M={ref['M']}, N={ref['N']}, M_half={ref['M_half']}, N_half={ref['N_half']}, "
        f"max_diff={ref['max_diff']:.4e}, err_est={ref['err_est']:.4e}"
    )
    print(
        f"S_ref: S11={s_ref[0, 0].real:+.6f}{s_ref[0, 0].imag:+.6f}j, "
        f"S21={s_ref[1, 0].real:+.6f}{s_ref[1, 0].imag:+.6f}j, "
        f"S22={s_ref[1, 1].real:+.6f}{s_ref[1, 1].imag:+.6f}j"
    )

    if "slab" in arms:
        slab_arm = arms["slab"]
        sh = slab_arm["history"]
        sf = slab_arm["slope_fit"]
        print(
            f"slab: passes={len(sh)}, dofs={sh[0]['n_dofs']}..{sh[-1]['n_dofs']}, "
            f"err_ref={sh[0]['err_ref']:.4e}..{sh[-1]['err_ref']:.4e}, "
            f"slope={sf['slope']:.4f} +/- {sf['slope_se']:.4f} "
            f"(order_h={slab_arm['fitted_order_h']:.4f})"
        )

    print("\n=== Equal-DOF Log-Log Interpolation (25k, 100k, 231k, 231,102 DOFs) ===")
    u_hist = arms["uniform"]["history"]
    u_dofs = np.array([float(h["n_dofs"]) for h in u_hist])
    u_errs = np.array([float(h["err_ref"]) for h in u_hist])
    for target in (25000, 100000, 231000, 231102):
        e_u, br_u = _loglog_interp_with_bracket(u_dofs, u_errs, float(target))
        print(
            f"N={target:7d}: uniform err={e_u:.4e} "
            f"(bracket {int(br_u[0])}..{int(br_u[1])})"
        )
        for name in (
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
            a_dofs = np.array([float(h["n_dofs"]) for h in hist])
            a_errs = np.array([float(h["err_ref"]) for h in hist])
            if a_dofs[0] <= target <= a_dofs[-1]:
                e_a, br_a = _loglog_interp_with_bracket(a_dofs, a_errs, float(target))
                print(
                    f"  {name:10s}: err={e_a:.4e} "
                    f"(bracket {int(br_a[0])}..{int(br_a[1])}), "
                    f"err_U/err_arm={e_u / e_a:.3f}x"
                )

    print("\n=== Equal-Error & Final-Pass Equal-DOF Ratios ===")
    for name in (
        "adaptive",
        "theta03",
        "theta07",
        "random0",
        "random1",
        "random2",
        "variant_0",
    ):
        if name not in dof_ratios:
            continue
        dr = dof_ratios[name]
        eq = dr["equal_dof"]
        c_tag = "censored (>=)" if dr["censored"] else "uncensored"
        print(
            f"{name:10s}: N_0={dr['n_0']}, N_A={dr['n_a']}, err_A={dr['err_a']:.4e}, "
            f"N_U(err_A)={dr['n_u_at_err_a']:.1f} ({c_tag}), "
            f"N_U/N_A={dr['dof_ratio_nu_over_na']:.3f} "
            f"(pred sqrt(N_A/N_0)={dr['predicted_sqrt_na_over_n0']:.3f}), "
            f"eq_dof err_U={eq['err_uniform_interp']:.4e} "
            f"err_U/err_arm={eq['error_ratio_uniform_over_arm']:.3f}x"
        )

    print("\n=== Fitted Log-Log Slopes (err_ref vs N) ===")
    preds = slopes["predictions"]
    print(
        f"predictions: P1_uniform={preds['P1_uniform']:.4f} (-4/9), "
        f"P2_adaptive={preds['P2_adaptive']:.4f} (-2/3)"
    )
    for name in (
        "uniform",
        "adaptive",
        "theta03",
        "theta07",
        "random0",
        "random1",
        "random2",
        "slab",
    ):
        if name not in slopes["arms"]:
            continue
        sa = slopes["arms"][name]
        tf = sa["tail_slope_fit"]
        ef = sa["end_to_end_slope_fit"]
        tf_str = (
            f"{tf['slope']:.4f} +/- {tf['slope_se']:.4f} "
            f"(passes {tf['index_range'][0]}..{tf['index_range'][1]}, "
            f"DOFs {tf['dof_range'][0]}..{tf['dof_range'][1]})"
        )
        if ef is not None and ef["slope"] is not None:
            ef_str = (
                f"{ef['slope']:.4f} +/- {ef['slope_se']:.4f} "
                f"(passes {ef['index_range'][0]}..{ef['index_range'][1]}, "
                f"DOFs {ef['dof_range'][0]}..{ef['dof_range'][1]})"
            )
        else:
            ef_str = "n/a"
        print(f"{name:10s}: tail={tf_str}; end_to_end={ef_str}")

    print("\n=== Time-to-Error vs Finest Uniform Solve ===")
    u_finest = u_hist[-1]
    print(
        f"uniform finest: pass={u_finest['pass']}, cells={u_finest['n_cells']}, "
        f"dofs={u_finest['n_dofs']}, err_ref={u_finest['err_ref']:.4e}, "
        f"single_solve_s={u_finest['t_total_s']:.2f}s, "
        f"cum_wall_s={u_finest['cum_wall_s']:.2f}s"
    )
    for name in ("adaptive", "theta03", "theta07", "random0", "random1", "random2"):
        if name not in tte:
            continue
        t_row = tte[name]
        h_last = arms[name]["history"][-1]
        print(
            f"{name:10s}: reached={t_row['reached_finest_uniform_error']}, "
            f"picked_pass={t_row['picked_pass']} (dofs={t_row['picked_dofs']}, "
            f"err_ref={t_row['picked_err_ref']:.4e}), "
            f"cum_wall_s={t_row['adapt_cum_wall_s']:.2f}s "
            f"(single_pass_s={t_row['adapt_single_pass_wall_s']:.2f}s, "
            f"ratio_cum_over_u_single={t_row['ratio_adapt_cum_over_uniform_single']:.4f}x, "
            f"speedup={1.0 / t_row['ratio_adapt_cum_over_uniform_single']:.2f}x); "
            f"final pass={h_last['pass']} (cells={h_last['n_cells']}, "
            f"dofs={h_last['n_dofs']}, err_ref={h_last['err_ref']:.4e}, "
            f"cum_wall_s={h_last['cum_wall_s']:.2f}s, "
            f"min_rr={h_last['min_radius_ratio']:.4f})"
        )

    if "adaptive" in arms and len(arms["adaptive"]["history"]) > 9:
        h9 = arms["adaptive"]["history"][9]
        print(
            f"adaptive pass 9: dofs={h9['n_dofs']}, err_ref={h9['err_ref']:.4e}, "
            f"cum_wall_s={h9['cum_wall_s']:.2f}s"
        )

    print("\n=== Extrapolation & Stopping Table Summary ===")
    if "adaptive" in extrap:
        ad_rows = extrap["adaptive"][1:]
        ds_ratios = [r["ratio_delta_s_over_err_ref"] for r in ad_rows]
        ex_ratios = [r["ratio_err_extrap_over_err_ref"] for r in ad_rows]
        ex_ratios_ge2 = [r["ratio_err_extrap_over_err_ref"] for r in ad_rows[1:]]
        print(
            f"adaptive (passes 1..{ad_rows[-1]['pass']}): "
            f"delta_s/err_ref in [{min(ds_ratios):.3f}, {max(ds_ratios):.3f}] "
            f"(median {float(np.median(ds_ratios)):.3f}); "
            f"err_extrap/err_ref in [{min(ex_ratios):.3f}, {max(ex_ratios):.3f}] "
            f"(passes >=2: [{min(ex_ratios_ge2):.3f}, {max(ex_ratios_ge2):.3f}], "
            f"median {float(np.median(ex_ratios_ge2)):.3f})"
        )
    if "rows" in stop_tbl:
        for s_row in stop_tbl["rows"]:
            print(
                f"  tol={s_row['tol']:.5f}: "
                f"nested_median(err_ref/tol)={s_row['nested_median_err_ref_over_tol']:.3f}, "
                f"cross_median(err_ref/tol)={s_row['cross_median_err_ref_over_tol']:.3f}"
            )

    print("\n=== Remeshing-Noise Hypothesis Test (Open Question) ===")
    if noise:
        phis = [s["phi_k"] for s in noise["steps"]]
        v_final_dofs = [
            arms[f"variant_{vid}"]["history"][noise["K"] - 1]["n_dofs"]
            for vid in noise["variant_ids"]
        ]
        v_init_dofs = arms[f"variant_{noise['variant_ids'][0]}"]["history"][0]["n_dofs"]
        print(
            f"n_variants={noise['n_variants']}, K={noise['K']} "
            f"(dofs {v_init_dofs}..{min(v_final_dofs)}-{max(v_final_dofs)}), "
            f"n_0={noise['n_k'][0]:.4e}, n_{noise['K'] - 1}={noise['n_k'][-1]:.4e}, "
            f"late_steps={noise['late_steps']}, "
            f"G={noise['G']:+.4f}, SE={noise['SE']:.4f}, "
            f"G-2*SE={noise['G'] - 2.0 * noise['SE']:+.4f}, "
            f"G+2*SE={noise['G'] + 2.0 * noise['SE']:+.4f}, "
            f"verdict={noise['verdict']}, "
            f"phi_k in [{min(phis):.4f}, {max(phis):.4f}] "
            f"(median {float(np.median(phis)):.4f})"
        )
        for s in noise["steps"]:
            print(
                f"  step {s['step']}->{s['step'] + 1}: "
                f"d_k_med={s['d_k_median']:.4e} [{s['d_k_min']:.4e}, {s['d_k_max']:.4e}], "
                f"c_k_med={s['c_k_median']:.4e} [{s['c_k_min']:.4e}, {s['c_k_max']:.4e}], "
                f"n_{{k+1}}={s['n_k_next']:.4e}, phi_k={s['phi_k']:.4f}"
            )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge per-arm driven S-parameter adaptive study JSON files."
    )
    parser.add_argument(
        "--indir",
        default=None,
        help="Input directory containing driven_*.json files.",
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
        help="Print study summary from merged JSON (optionally pass merged JSON path).",
    )
    args = parser.parse_args(argv)

    if args.indir is None:
        if args.summary is None:
            parser.error("--indir and --out are required unless --summary is given.")
        summary_path = (
            args.summary
            if isinstance(args.summary, str)
            else (args.out if args.out is not None else "out_full/merged.json")
        )
        with open(summary_path, encoding="utf-8") as fh:
            merged = json.load(fh)
        _print_summary(merged)
        return 0

    if args.out is None:
        parser.error("--out is required when --indir is given.")

    out_abs = os.path.abspath(args.out)
    candidates = sorted(glob.glob(os.path.join(args.indir, "driven_*.json")))
    files = [
        p
        for p in candidates
        if os.path.abspath(p) != out_abs
        and not os.path.basename(p).startswith("driven_study")
    ]
    if not files:
        raise FileNotFoundError(f"No driven_*.json files found in {args.indir!r}")

    merged_meta = {}
    merged_ref = {}
    merged_pred = {}
    merged_arms = {}

    single_files = [
        p for p in files if not os.path.basename(p).startswith("driven_all")
    ]
    all_files = [p for p in files if os.path.basename(p).startswith("driven_all")]
    for path in all_files + single_files:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not merged_meta and "meta" in data:
            merged_meta = data["meta"]
        if not merged_ref and "reference" in data:
            merged_ref = data["reference"]
        if not merged_pred and "predictions" in data:
            merged_pred = data["predictions"]
        for arm_name, arm_payload in data["arms"].items():
            merged_arms[arm_name] = arm_payload

    s_ref = np.asarray(merged_ref["s_re"], dtype=float) + 1j * np.asarray(
        merged_ref["s_im"], dtype=float
    )

    merged = {
        "meta": merged_meta,
        "reference": merged_ref,
        "predictions": merged_pred,
        "arms": merged_arms,
        "slope_summary": _compute_slope_summary(merged_arms),
        "dof_ratios": _compute_dof_ratios(merged_arms),
        "extrapolation_table": _compute_extrapolation_table(merged_arms),
        "noise_table": _compute_noise_table(merged_arms),
        "stop_decision_table": _compute_stop_decision_table(merged_arms, s_ref),
        "time_to_error": _compute_time_to_error(merged_arms),
    }

    os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
    with open(out_abs, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)
    print(
        f"[merge_results] merged {len(merged_arms)} arms "
        f"({', '.join(sorted(merged_arms))}) -> {args.out}"
    )
    if args.summary is not None:
        _print_summary(merged)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
