# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Batch driver of Tutorial 3.13: one named case (or the cavity scan) per Cloud Batch job.

Launch from the repository root, one job per case (each run is single threaded)::

    bin/batch-run tut313-main <worktree> tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/data/runs \
        -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability && python run_batch.py main'

``python run_batch.py --list`` prints the case table with cell counts, steps and preflight estimates.
``python run_batch.py scan`` runs the linear cavity scan (defect radius, barrier rods) sequentially.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phc_sim as sim  # noqa: E402

RUN_DIR = sim.DATA_DIR / "runs"

# Design chosen from the scan (data/runs/scan.json); see the notebook, "Choosing the cavity".
DESIGN = dict(rd_over_a=0.30, n_barrier=2, f_target_norm=0.356, q_guess=800.0, ramp_tau=30.0, p_max=10.0)


def cases():
    base = sim.Case(name="main", **DESIGN)
    t = {
        "main": base,  # cpw ~21, delta = -3
        "cpw10": replace(base, name="cpw10", cells_per_a=14),
        "cpw15": replace(base, name="cpw15", cells_per_a=20),
        "dt_half": replace(base, name="dt_half", cells_per_a=14, cfln=0.45),  # dt / 2 at cpw 10
        "delta_m1": replace(base, name="delta_m1", cells_per_a=14, delta=-1.0),  # below sqrt(3): no loop
        "delta_m2": replace(base, name="delta_m2", cells_per_a=14, delta=-2.0),  # just above sqrt(3): narrow loop
        "slow": replace(base, name="slow", cells_per_a=14, ramp_tau=90.0),  # 3x slower sweep (cpw 10): rate^(2/3) law
        # mutations (FIT material altered; the CMT prediction keeps the physical parameters)
        "mut_chi3_zero": replace(base, name="mut_chi3_zero", cells_per_a=14, n2_m2_w=0.0),
        "mut_n2_sign": replace(base, name="mut_n2_sign", cells_per_a=14, n2_m2_w=-sim.N2_SI_M2_W),
        "mut_n2_sign_blue": replace(base, name="mut_n2_sign_blue", cells_per_a=14, n2_m2_w=-sim.N2_SI_M2_W, delta=+3.0),
    }
    return t


def scan_cases():
    out = []
    for na in (14,):
        for rd in (0.0, 0.1, 0.3, 0.35, 0.4, 0.45):
            for nb in (2, 3):
                out.append(
                    sim.Case(
                        name=f"scan_na{na}_rd{rd:.2f}_nb{nb}",
                        cells_per_a=na,
                        rd_over_a=rd,
                        n_barrier=nb,
                        nonlinear=False,
                        q_guess=1500.0,
                        ringdown_tau=1.0,
                        extra={"keep_mode": True},
                    )
                )
    return out


def table():
    from wakis.estimate import estimate

    for name, c in cases().items():
        x, y, h = sim.grid_nodes(c)
        est = estimate((x.size, y.size, 2), steps=1, dtype="float64", backend="cpu", cpml=True)
        print(f"{name:20s} na={c.cells_per_a:3d} cells={x.size * y.size:7d} host={est.host_bytes / 1e9:.2f} GB "
              f"delta={c.delta:+.1f} n2={c.n2_m2_w:+.2e} ramp={c.ramp_tau:.0f} tau")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--gpu", action="store_true", help="run on the GPU (cupy); identical results, see gpu_smoke")
    a = ap.parse_args(argv)
    if a.list or not a.case:
        table()
        return
    from wakis.estimate import estimate, preflight

    if a.case == "scan":
        res = []
        for c in scan_cases():
            try:
                r = sim.linear_stage(c)
                r["case"] = c.__dict__
                res.append(r)
            except Exception as e:  # keep scanning
                print(f"[scan] {c.name} failed: {e!r}", flush=True)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        (RUN_DIR / "scan.json").write_text(json.dumps(res, default=sim._jsonable))
        return
    if a.case == "gpu_smoke":  # GPU == CPU on a small case, and GPU step time at cpw 21
        import time

        out = {}
        for gpu in (False, True):
            c = sim.Case(name="smoke", cells_per_a=8, nx_half=5, n_rows=3, n_barrier=1, q_guess=80, ringdown_tau=1.0,
                         rd_over_a=0.35, ramp_tau=12, extra={"ref_periods": 40, "use_gpu": gpu})
            r = sim.run_case(c, None, verbose=True)
            out[str(gpu)] = {"f0": r["linear"]["f0_hz"], "Q": r["linear"]["Q"], "P0": r["linear"]["P0_W_m"],
                             "kappa_rd": r["ringdown"]["kappa_fit"], "C": r["reference"]["C_cav"],
                             "nl_s_per_step": r["nonlinear"]["s_per_step"]}
        print(json.dumps(out, indent=1), flush=True)
        for na in (14, 28):
            c = replace(cases()["main"], cells_per_a=na, extra={"use_gpu": True})
            solver, geo = sim.build(c, sim.rods(c), n2_kerr=c.n2_m2_w)
            prof = sim.source_profile(geo)
            vw = sim.Views(solver, sim.src_index(c, geo), prof)
            pr = sim.Probes(solver, geo, c, sim.planes(c), vw)
            for n in range(20):
                solver.one_step()
            t0 = time.perf_counter()
            for n in range(300):
                vw.set_source(0.1)
                solver.one_step()
                pr.flux()
            print(f"GPU na={na}: {(time.perf_counter() - t0) / 300 * 1e3:.3f} ms/step", flush=True)
        return
    if a.case == "linear":  # mode profiles and ring-down traces of the design (figures)
        res = {}
        for name in ("cpw10", "main"):
            c = replace(cases()[name], extra={"keep_mode": True, "keep_probe": True})
            r = sim.linear_stage(c)
            r.pop("_mode", None)
            res[name] = r
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        (RUN_DIR / "linear.json").write_text(json.dumps(res, default=sim._jsonable))
        return
    c = cases()[a.case]
    if a.gpu:
        c = replace(c, extra={**c.extra, "use_gpu": True})
    x, y, h = sim.grid_nodes(c)
    # g2-standard-4: 16 GB host, one 24 GB L4; c3-standard-4: 16 GB host
    machine = {"ram": 16e9, "gpu": 24e9 if a.gpu else 0.0}
    est = estimate((x.size, y.size, 2), steps=1, dtype="float64", backend="gpu" if a.gpu else "cpu", cpml=True)
    preflight(est, machine)
    print(f"preflight: {x.size * y.size} cells, host {est.host_bytes / 1e9:.2f} GB, GPU {est.gpu_bytes / 1e9:.2f} GB "
          f"(limits {machine})", flush=True)
    sim.run_case(c, RUN_DIR)


if __name__ == "__main__":
    main()
