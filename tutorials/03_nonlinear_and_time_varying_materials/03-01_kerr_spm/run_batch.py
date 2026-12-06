# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Batch driver of Tutorial 3.1: run the FIT pulse sweeps in parallel and write the analysis summaries.

Groups (one Cloud Batch job each, every run of a group in its own process)::

    python run_batch.py --group main   # linear + 5 intensities, 2 mutations, dispersive case, cpw 16-28
    python run_batch.py --group fine   # convergence runs at 56 and 80 cells per wavelength
    python run_batch.py --merge        # combine data/batch/*/summary_<group>.json into data/summary.json

Launch (from the repository root)::

    bin/batch-run tut31-main <worktree> tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm/data/batch \
        --machine n2-standard-8 -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-01_kerr_spm && \
        python run_batch.py --group main'
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spm_sim as sim  # noqa: E402

BATCH_DIR = sim.DATA_DIR / "batch"
PHI_SWEEP_PI = (0.5, 1.5, 2.5, 3.5, 4.5)  # Agrawal (2019) Fig. 4.2 values of phi_max / pi
PHI_CONV_PI = 2.5
CPW_CONV = (16, 20, 28, 40, 56, 80)
T0_MAIN_S = 200e-15
T0_DISP_S = 40e-15
LENGTH_M = 0.9e-3


def _cfg(name, phi_pi, cpw=40, t0=T0_MAIN_S, **kw):
    return sim.RunConfig(
        phi_target_rad=phi_pi * np.pi, length_m=LENGTH_M, t0_s=t0, cells_per_wavelength=cpw, name=name, **kw
    )


def task_table(group: str):
    """Runs and (linear, nonlinear) analysis pairs of a group.

    Returns
    -------
    runs : dict name -> RunConfig
    pairs : list of (linear name, nonlinear name, store_arrays, keep_traces)
    """
    runs, pairs = {}, []
    if group == "main":
        runs["lin_cpw40"] = _cfg("lin_cpw40", 0.0)
        for p in PHI_SWEEP_PI:
            nm = f"spm_phi{p:.1f}pi_cpw40"
            runs[nm] = _cfg(nm, p, snapshot=(p == PHI_SWEEP_PI[-1]))
            pairs.append(("lin_cpw40", nm, True, True))
        runs["mut_drop34_phi2.5pi"] = _cfg("mut_drop34_phi2.5pi", PHI_CONV_PI, degeneracy_factor=4.0 / 3.0)
        runs["mut_sign_phi2.5pi"] = _cfg("mut_sign_phi2.5pi", PHI_CONV_PI, chi3_sign=-1.0)
        pairs += [("lin_cpw40", "mut_drop34_phi2.5pi", False, False), ("lin_cpw40", "mut_sign_phi2.5pi", False, False)]
        runs["lin_disp_t40fs"] = _cfg("lin_disp_t40fs", 0.0, t0=T0_DISP_S)
        runs["spm_disp_t40fs"] = _cfg("spm_disp_t40fs", PHI_CONV_PI, t0=T0_DISP_S)
        pairs.append(("lin_disp_t40fs", "spm_disp_t40fs", True, True))
        cpws = [c for c in CPW_CONV if c < 40]
    elif group == "smoke":  # seconds-long pipeline check (not used by the tutorial)
        runs["lin_smoke"] = sim.RunConfig(0.0, 0.3e-3, 100e-15, 16, name="lin_smoke")
        runs["spm_smoke"] = sim.RunConfig(2.5 * np.pi, 0.3e-3, 100e-15, 16, name="spm_smoke", snapshot=True)
        pairs.append(("lin_smoke", "spm_smoke", True, True))
        return runs, pairs
    elif group == "fine":
        cpws = [c for c in CPW_CONV if c > 40]
    else:
        raise ValueError(group)
    for c in cpws:
        runs[f"lin_cpw{c}"] = _cfg(f"lin_cpw{c}", 0.0, cpw=c)
        runs[f"conv_cpw{c}"] = _cfg(f"conv_cpw{c}", PHI_CONV_PI, cpw=c)
        pairs.append((f"lin_cpw{c}", f"conv_cpw{c}", False, False))
    return runs, pairs


def _run_one(cfg):
    return cfg.name, sim.run_fit(cfg)


def _analyze_one(args):
    lin, nl, store = args
    return nl["config"]["name"], sim.analyze_pair(lin, nl, store_arrays=store)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return None


def run_group(group: str, workers: int | None = None) -> Path:
    runs, pairs = task_table(group)
    workers = workers or min(len(runs), os.cpu_count() or 1)
    out_dir = BATCH_DIR / group
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    # longest runs first (cost ~ cpw^2 x T0) so the pool stays full
    order = sorted(runs.values(), key=lambda c: -(c.cells_per_wavelength**2) * c.t0_s)
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, res in ex.map(_run_one, order):
            results[name] = res
            print(f"[{time.perf_counter() - t_start:7.1f} s] {name}: wall {res['wall_time_s']:.1f} s", flush=True)
    t_fit = time.perf_counter() - t_start
    keep = {nl for _, nl, _, k in pairs if k} | {lin for lin, _, _, k in pairs if k}
    for name in keep:
        sim.save_run(results[name], out_dir / "runs" / name)
    jobs = [(results[lin], results[nl], store) for lin, nl, store, _ in pairs]
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers)) as ex:
        analyses = dict(ex.map(_analyze_one, jobs))
    summary = {
        "group": group,
        "git_commit": _git_commit(),
        "machine": platform.node(),
        "cpu_count": os.cpu_count(),
        "workers": workers,
        "fit_wall_s": t_fit,
        "total_wall_s": time.perf_counter() - t_start,
        "runs": {
            n: {
                "config": r["config"],
                "derived": r["derived"],
                "distance_m": r["distance_m"],
                "wall_time_s": r["wall_time_s"],
                "preflight_seconds": r["preflight_seconds"],
            }
            for n, r in results.items()
        },
        "pairs": analyses,
    }
    path = out_dir / f"summary_{group}.json"
    path.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB) in {summary['total_wall_s']:.0f} s")
    return path


def reanalyze(group: str = "main") -> Path:
    """Recompute the analysis of the pairs whose traces are stored in ``data/batch/<group>/runs``."""
    out_dir = BATCH_DIR / group
    path = out_dir / f"summary_{group}.json"
    summary = json.loads(path.read_text())
    _, pairs = task_table(group)
    jobs = []
    for lin, nl, store, keep in pairs:
        if keep:
            jobs.append((sim.load_run(out_dir / "runs" / lin), sim.load_run(out_dir / "runs" / nl), store))
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as ex:
        summary["pairs"].update(dict(ex.map(_analyze_one, jobs)))
    summary["reanalyzed_commit"] = _git_commit()
    path.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(f"re-analyzed {len(jobs)} pairs into {path}")
    return path


def merge(out=sim.DATA_DIR / "summary.json") -> Path:
    """Merge the group summaries into one file with the host parameters."""
    merged = {"host": sim.host_continuous_parameters(T0_MAIN_S), "groups": {}, "runs": {}, "pairs": {}}
    merged["host_disp_case"] = sim.host_continuous_parameters(T0_DISP_S)
    merged["constants"] = {
        "wavelength_m": sim.WAVELENGTH_M,
        "f0_hz": sim.F0_HZ,
        "chi3_m2_v2": sim.CHI3_M2_V2,
        "host_eps_inf": sim.HOST_EPS_INF,
        "host_delta_eps": sim.HOST_DELTA_EPS,
        "host_res_wavelength_m": sim.HOST_RES_WAVELENGTH_M,
        "length_m": LENGTH_M,
        "t0_main_s": T0_MAIN_S,
        "t0_disp_s": T0_DISP_S,
        "phi_sweep_pi": list(PHI_SWEEP_PI),
        "phi_conv_pi": PHI_CONV_PI,
        "cpw_conv": list(CPW_CONV),
    }
    for p in sorted(BATCH_DIR.glob("*/summary_*.json")):
        s = json.loads(p.read_text())
        merged["groups"][s["group"]] = {k: s[k] for k in ("git_commit", "machine", "cpu_count", "workers",
                                                         "fit_wall_s", "total_wall_s")}
        merged["runs"].update(s["runs"])
        merged["pairs"].update(s["pairs"])
    for p in merged["pairs"].values():  # formula only; keeps every pair on the current definition
        p["agrawal_peak_count"] = sim.agrawal_peak_count(p["phi_theory_rad"])
    out.write_text(json.dumps(merged, indent=1) + "\n")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", choices=("main", "fine", "smoke"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--reanalyze", action="store_true", help="redo the analysis of --group from stored traces")
    ap.add_argument("--list", action="store_true", help="print the run table with preflight estimates")
    a = ap.parse_args(argv)
    if a.list:
        for g in ("main", "fine"):
            runs, _ = task_table(g)
            for n, c in runs.items():
                d = sim.derived(c)
                print(f"{g:5s} {n:24s} Nz={d['nz']:6d} steps={d['n_steps']:7d} cell-steps={d['nz'] * d['n_steps']:.2e}")
        return
    if a.group and a.reanalyze:
        reanalyze(a.group)
    elif a.group:
        run_group(a.group, a.workers)
    if a.merge:
        merge()


if __name__ == "__main__":
    main()
