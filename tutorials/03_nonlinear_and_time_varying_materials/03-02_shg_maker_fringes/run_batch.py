# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Batch runs of Tutorial 3.2: resolution sweep, pump sweep, octant-stencil check and the study baseline.

One process per core (each run is a single-threaded 1D simulation). Writes ``data/<task>.json`` and
``data/summary.json``. Run on Cloud Batch::

    bin/batch-run tut32-shg WT tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes/data \\
        --machine n2-standard-16 -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-02_shg_maker_fringes && python run_batch.py'
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import shg_maker as sm  # noqa: E402

CPW_SWEEP = (20, 30, 40, 60, 80, 120, 160)
E_BASE = 5.0e7  # incident fundamental amplitude [V/m] of every run except the pump sweep
PUMP_FACTORS = (1.0 / 27.0, 1.0 / 9.0, 1.0 / 3.0, 3.0)  # times E_BASE (factor 1 is conv_cpw40)


def tasks():
    out = [(f"conv_cpw{cpw}", {"cpw": cpw}) for cpw in CPW_SWEEP]
    out += [(f"pump_{i}", {"cpw": 40, "e_drive_V_per_m": f * E_BASE}) for i, f in enumerate(PUMP_FACTORS)]
    out.append(("octant_cpw20", {"cpw": 20, "stencil": "octant"}))
    out.append(("edge_cpw20_ref", {"cpw": 20}))
    out.append(("study_baseline", None))
    return out


def _run(task):
    name, kw = task
    t0 = time.perf_counter()
    try:
        if kw is None:
            sys.path.insert(0, str(REPO / "studies" / "chi2-maker"))
            import maker_diagnostics

            res = maker_diagnostics.run()
            res = {"summary": res["summary"], "lc_over_dz": res["lc_over_dz"], "source": "studies/chi2-maker"}
        else:
            keep_snapshot = name == "conv_cpw40"
            npts = 1500 if name == "conv_cpw40" else 400
            res = sm.run_maker(max_profile_points=npts, **kw)
            if not keep_snapshot:
                res.pop("snapshot")
        res["task"] = name
        res["task_wall_s"] = time.perf_counter() - t0
        (HERE / "data" / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        return name, "ok", res["task_wall_s"]
    except Exception as exc:  # noqa: BLE001  (report every failure in the summary, then fail loudly)
        return name, f"error: {exc!r}", time.perf_counter() - t0


def summarise():
    data = {p.stem: json.loads(p.read_text()) for p in (HERE / "data").glob("*.json") if p.stem != "summary"}
    conv = []
    for cpw in CPW_SWEEP:
        r = data[f"conv_cpw{cpw}"]
        conv.append({"cpw": cpw, "lc_over_dz": r["lattice"]["lc"] / r["lattice"]["dz"], **r["metrics"]})
    pump = []
    for name in [f"pump_{i}" for i in range(len(PUMP_FACTORS))] + ["conv_cpw40"]:
        r = data[name]
        pump.append(
            {
                "e_drive_V_per_m": r["inputs"]["e_drive_V_per_m"],
                "a1_abs_mean_V_per_m": r["metrics"]["a1_abs_mean_V_per_m"],
                "a2_abs_at_lc_V_per_m": r["metrics"]["a2_abs_at_lc_V_per_m"],
                "rel_err_lattice_near_lc": r["metrics"]["rel_err_lattice_near_lc"],
            }
        )
    pump.sort(key=lambda row: row["e_drive_V_per_m"])
    p1 = [row["a1_abs_mean_V_per_m"] ** 2 for row in pump]
    p2 = [row["a2_abs_at_lc_V_per_m"] ** 2 for row in pump]
    import numpy as np

    def _ab(name):
        m, _, _, a2 = sm.profile_arrays(data[name])
        return m, a2

    m_o, a2_o = _ab("octant_cpw20")
    m_e, a2_e = _ab("edge_cpw20_ref")
    octant_rel = float(np.max(np.abs(a2_o - a2_e)) / np.max(np.abs(a2_e)))
    summary = {
        "convergence": conv,
        "pump": pump,
        "pump_slope_P2_vs_P1": sm.power_law_slope(p1, p2),
        "octant_vs_edge_a2_max_rel_diff": octant_rel,
        "octant_metrics": data["octant_cpw20"]["metrics"],
        "study_baseline": data["study_baseline"]["summary"],
        "wall_s": {k: v.get("task_wall_s") for k, v in data.items()},
    }
    (HERE / "data" / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="task names to run (default all)")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    (HERE / "data").mkdir(exist_ok=True)
    if not args.summary_only:
        todo = [t for t in tasks() if args.only is None or t[0] in args.only]
        # Largest runs first so the pool finishes together
        todo.sort(key=lambda t: -(t[1] or {}).get("cpw", 30))
        with mp.Pool(min(len(todo), os.cpu_count() or 1)) as pool:
            status = pool.map(_run, todo, chunksize=1)
        for row in status:
            print(*row, flush=True)
        if any(s != "ok" for _, s, _ in status):
            raise SystemExit("some tasks failed")
    print(json.dumps(summarise(), indent=1))


if __name__ == "__main__":
    main()
