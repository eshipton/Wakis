# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Merge per-arm JSON outputs from `run_ringdown_study.py` into a single JSON file,
or print a formatted summary of the full-study metrics with ``--summary``.

Usage:
    python studies/td-extrapolation/merge_results.py --indir DIR --out FILE [--summary]
    python studies/td-extrapolation/merge_results.py --summary [FILE]
"""

import argparse
import glob
import json
import os


def print_summary(data):
    """Print all key full-study numbers from a merged study JSON dictionary.

    Parameters
    ----------
    data : dict
        Loaded study JSON containing ``meta`` and ``arms`` keys. Every metric
        is accessed via direct key indexing so missing keys raise ``KeyError``.
    """
    meta = data["meta"]
    arms = data["arms"]

    print(
        f"Study meta: git_sha={meta['git_sha']}, cpu={meta['cpu_model']}, "
        f"python={meta['python_version']}, numpy={meta['numpy_version']}, "
        f"scipy={meta['scipy_version']}, quick={meta['quick']}"
    )

    cavity_keys = ["cavity_r1500", "cavity_r5000", "cavity_r15000"]
    print("\n=== Cavity port-impedance scan (R = 1.5, 5, 15 kOhm) ===")
    for key in cavity_keys:
        cav = arms[key]
        r_kohm = cav["r_ohm"] / 1e3
        n_ref = cav["n_ref"]
        n_stop = cav["n_stop"]
        n_free = cav["n_free"]
        dt_ps = cav["dt_s"] * 1e12
        fmax_ghz = cav["fmax_hz"] / 1e9
        freqs_hz = cav["freqs_hz"]
        f_lo_ghz = freqs_hz[0] / 1e9
        f_hi_ghz = freqs_hz[-1] / 1e9
        n_freqs = len(freqs_hz)
        cc = cav["convergence_curve"]
        eff_min = min(row["effectivity"] for row in cc)
        eff_max = max(row["effectivity"] for row in cc)
        ec_stop = cav["energy_closure_stop"]
        ec_dev = abs(ec_stop - 1.0)
        ec_bound = cav["energy_closure_bound"]
        n_trunc = cav["n_steps_trunc_3e_3"]
        e_thresh = cav["energy_level_for_3e_3"]
        step_ratio_ref = n_stop / n_ref
        step_saving_vs_trunc = n_trunc / n_stop
        tm = cav["timing"]
        wf = cav["waveform_plot"]
        poles = cav["pole_table"]
        q_min = min(p["q_analytic"] for p in poles)
        q_max = max(p["q_analytic"] for p in poles)
        max_rel_f = max(p["rel_err_f"] for p in poles)
        max_rel_q = max(p["rel_err_q"] for p in poles)

        print(
            f"[{key}] R = {r_kohm:g} kOhm, cells = {cav['cells']}, "
            f"dt = {dt_ps:.3f} ps, fmax = {fmax_ghz:g} GHz, "
            f"band = {f_lo_ghz:g}-{f_hi_ghz:g} GHz ({n_freqs} pts), "
            f"D = {cav['decimation']}, n_free = {n_free} ({wf['t_free_ns']:.2f} ns)"
        )
        print(
            f"  Reference: N_ref = {n_ref}, "
            f"ref_convergence_diff = {cav['ref_convergence_diff']:.2e}, "
            f"ref_wall_s = {tm['ref_wall_s']:.2f} s"
        )
        print(
            f"  Stop: n_stop = {n_stop} ({100.0 * step_ratio_ref:.2f}% of N_ref, "
            f"t_stop = {wf['t_stop_ns']:.2f} ns; windows: "
            f"fit [{wf['t_fit_start_ns']:.2f}, {wf['t_select_start_ns']:.2f}] ns, "
            f"select [{wf['t_select_start_ns']:.2f}, {wf['t_heldout_start_ns']:.2f}] ns, "
            f"held-out [{wf['t_heldout_start_ns']:.2f}, {wf['t_stop_ns']:.2f}] ns)"
        )
        print(
            f"  Errors at n_stop: err_ext_max = {cav['err_ext_max']:.2e}, "
            f"err_trunc_stop_max = {cav['err_trunc_stop_max']:.3f}, "
            f"err_est_stop = {cav['err_est_stop']:.2e}, "
            f"effectivity_stop = {cav['effectivity_stop']:.3f} "
            f"(curve range [{eff_min:.3f}, {eff_max:.3f}]), "
            f"tail_fraction_max = {cav['tail_fraction_max']:.3f}"
        )
        print(
            f"  Conservation: unitarity_defect_ext = {cav['unitarity_defect_ext']:.2e} "
            f"(trunc at n_stop: {cav['unitarity_defect_trunc_stop']:.3f}), "
            f"energy_closure_stop = {ec_stop:.4f} "
            f"(|closure - 1| = {ec_dev:.4f} <= bound {ec_bound:.4f})"
        )
        print(
            f"  Plain truncation for <= 3e-3: n_steps_trunc_3e_3 = {n_trunc} "
            f"(decay_threshold = {e_thresh:.0e}, {step_saving_vs_trunc:.2f}x steps vs n_stop)"
        )
        for el in cav["energy_levels"]:
            print(
                f"    decay_threshold = {el['decay_threshold']:.0e}: "
                f"n_steps = {el['n_steps']}, err_trunc = {el['err_trunc']:.3e}"
            )
        print(
            f"  Timing & break-even: step = {tm['mean_step_s']:.3f} s "
            f"({tm['ms_per_step']:.3f} ms/step) + fit = {tm['mean_fit_s']:.3f} s "
            f"= {tm['mean_total_s']:.3f} +/- {tm['se_total_s']:.3f} s; "
            f"est_trunc_3e_3_wall_s = {tm['est_trunc_3e_3_wall_s']:.2f} s; "
            f"speedup_vs_trunc_3e_3 = {tm['speedup_vs_trunc_3e_3']:.2f} +/- "
            f"{tm['time_ratio_se']:.2f}x ({tm['time_verdict']}); "
            f"breakeven_cells = {tm['breakeven_cells']:.0f} "
            f"({tm['breakeven_cells']:.1f}, "
            f"{cav['cells'] / tm['breakeven_cells']:.1f}x smaller than {cav['cells']} cells)"
        )
        print(
            f"  Poles (5 TM_m0p modes, Q_analytic in [{q_min:.1f}, {q_max:.1f}]): "
            f"max rel_err_f = {max_rel_f:.2e}, max rel_err_q = {max_rel_q:.2e}"
        )
        for p in poles:
            print(
                f"    {p['mode']}: f_analytic = {p['f_analytic_hz'] / 1e9:.4f} GHz, "
                f"f_fit = {p['f_fit_hz'] / 1e9:.4f} GHz (rel_err_f = {p['rel_err_f']:.2e}), "
                f"Q_analytic = {p['q_analytic']:.1f}, Q_fit = {p['q_fit']:.1f} "
                f"(rel_err_q = {p['rel_err_q']:.2e})"
            )

    echo = arms["line_echo"]
    g_on = echo["guard_on"]
    g_off = echo["guard_off"]
    hist_on = g_on["info"]["history"]
    hist_off = g_off["info"]["history"]
    dt_echo_ns = echo["dt_s"] * 1e9
    pre_echo_checks = [
        h for h in hist_on if (h["n"] + 1) * dt_echo_ns < echo["t_echo_ns"]
    ]
    pre_echo_max_closure = max(h["energy_closure"] for h in pre_echo_checks)
    sub_half_checks = [h for h in hist_on if h["energy_closure"] < 0.5]
    sub_half_max_closure = max(h["energy_closure"] for h in sub_half_checks)
    print("\n=== PEC-shorted echo delay line (line_echo) ===")
    print(
        f"  dt = {echo['dt_s'] * 1e12:.3f} ps, t_echo = {echo['t_echo_ns']:.2f} ns "
        f"({echo['t_echo_ns']:.3f} ns)"
    )
    print(
        f"  guard_off: n_steps = {g_off['n_steps']}, "
        f"t_stop = {g_off['t_stop_ns']:.2f} ns, converged = {g_off['converged']}, "
        f"err_max = {g_off['err_max']:.3f} ({g_off['err_max']:.4f}), "
        f"energy_closure at stop = {hist_off[-1]['energy_closure']:.2e}"
    )
    print(
        f"  guard_on:  n_steps = {g_on['n_steps']}, "
        f"t_stop = {g_on['t_stop_ns']:.2f} ns, converged = {g_on['converged']}, "
        f"err_max = {g_on['err_max']:.2e}, "
        f"energy_closure at stop = {hist_on[-1]['energy_closure']:.3f}; "
        f"pre-echo checks ({len(pre_echo_checks)}): max closure = {pre_echo_max_closure:.2e}; "
        f"checks with closure < 0.5 ({len(sub_half_checks)}): max closure = {sub_half_max_closure:.2e}"
    )

    open_line = arms["line_open"]
    print("\n=== Open low-Q transmission line (line_open) ===")
    print(
        f"  nt_legacy = {open_line['nt_legacy']}, "
        f"nt_extrapolate = {open_line['nt_extrapolate']}, "
        f"converged = {open_line['infos'][0]['converged']}, "
        f"tail_applied = {open_line['infos'][0]['tail_applied']}, "
        f"max_s_diff = {open_line['max_s_diff']:.2e}"
    )


def main():
    parser = argparse.ArgumentParser(description="Merge ring-down study JSON files.")
    parser.add_argument("--indir", help="Directory with ringdown_*.json")
    parser.add_argument("--out", help="Merged output JSON path.")
    parser.add_argument("--results", help="Existing merged JSON path for --summary.")
    parser.add_argument(
        "--summary",
        nargs="?",
        const="out_full/merged.json",
        default=None,
        help="Print formatted summary of study numbers (optionally taking JSON path).",
    )
    args = parser.parse_args()

    if args.indir is not None:
        if args.out is None:
            parser.error("--out is required when --indir is specified.")
        pattern = os.path.join(args.indir, "ringdown_*.json")
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(
                f"No ringdown_*.json files found in {args.indir!r}."
            )

        meta = {}
        predictions = {}
        arms = {}
        for path in files:
            base = os.path.basename(path)
            if base.startswith("ringdown_all"):
                continue
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if not meta and "meta" in data:
                meta = data["meta"]
            if not predictions and "predictions" in data:
                predictions = data["predictions"]
            for k, v in data["arms"].items():
                arms[k] = v

        if not arms:
            # Fallback if only ringdown_all*.json was present
            with open(files[0], encoding="utf-8") as fh:
                data = json.load(fh)
            meta = data["meta"]
            predictions = data["predictions"]
            arms = data["arms"]

        payload = {"meta": meta, "predictions": predictions, "arms": arms}
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Merged {len(arms)} arm(s) into {args.out}")
        if args.summary is not None:
            print_summary(payload)
        return

    if args.summary is not None:
        summary_path = args.results or args.out or args.summary
        with open(summary_path, encoding="utf-8") as fh:
            payload = json.load(fh)
        print_summary(payload)
        return

    parser.error(
        "Provide --indir and --out to merge, or --summary [FILE] to summarize."
    )


if __name__ == "__main__":
    main()
