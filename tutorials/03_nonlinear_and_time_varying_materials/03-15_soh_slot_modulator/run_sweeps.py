# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Batch sweeps of Tutorial 3.15 (cross-section analyses). One process per task, packed onto all cores.

Groups and outputs (``data/<group>.json``):

* ``slot``    - slot width 60 .. 200 nm at 20 cells per wavelength (in Si), 16 cells across the slot:
                n_eff, slot confinement, Gamma, V_pi L (three EO models, exact re-solves), capacitance
                for several polymer RF permittivities, free-carrier overlap per Si column
* ``conv``    - joint refinement (cpw, cells across the slot) at w = 190 and 100 nm: n_eff, Gamma,
                V_pi L, enhancement ratio, capacitance
* ``es_conv`` - electrostatics only (4 um BOX/cladding), 8 .. 256 cells across the slot: C', Elmore tau,
                slot-centre field
* ``tall``    - electrostatics only, rail height 0.22 .. 3.2 um at w = 100 nm (fringing capacitance, 4 um BOX/cladding)
* ``domain``  - BOX/cladding truncation 1.0 vs 1.5 vs 2.0 um at w = 190 nm (optics)
* ``es_pad``  - electrostatics only, BOX/cladding extent 1 .. 8 um (C' and Elmore RC time constant)
* ``kieninger`` - Gamma reconciliation with Kieninger et al. (2018), Supplement 1 (`sm.analyse_kieninger`):
                geometry steps (vertical / 150 nm trench / 5 deg walls / both), mesh refinement of the
                fabricated cross-section, Gamma vs n_EO (Fig. S5), vs slot width (Fig. S4), vs polymer RF
                permittivity and vs trench depth

Usage::

    python run_sweeps.py --group all --jobs 32 --out data
    python run_sweeps.py --group slot --jobs 1 --out /tmp/x --quick   # smoke test
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import soh_model as sm  # noqa: E402

CPW_MAIN, NSLOT_MAIN = 20, 16
GROUPS = ("slot", "conv", "es_conv", "tall", "domain", "es_pad", "kieninger")
CPW_FINE, NSLOT_FINE = 40, 64
EPS_RF_LIST = (sm.EPS_RF_EO, 3.0, 4.0, 5.0, 6.0)


def _round(obj, sig=8):
    """Round floats in nested JSON-like structures (keeps files small)."""
    if isinstance(obj, (float, np.floating)):
        return float(f"{float(obj):.{sig}g}")
    if isinstance(obj, dict):
        return {k: _round(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, sig) for v in obj]
    if isinstance(obj, np.ndarray):
        return _round(obj.tolist(), sig)
    return obj


def electrostatics_only(geom, cpw, n_slot, corner_refine=True):
    """C', slot-centre field and the Elmore RC time constant (uniform 1e17 cm^-3) for one mesh."""
    x, y = sm.build_mesh(geom, cpw, n_slot, corner_refine)
    rf = sm.rf_field(geom, x, y, 1.0)
    qx, qc = sm.conductor_charge_columns(geom, x, y, rf)
    n_ref = 1e17
    return {"geometry": asdict(geom), "cpw": cpw, "n_slot": n_slot, "nx": int(x.size), "ny": int(y.size),
            "h_slot_m": float(min(sm.cell_size(cpw), geom.w_slot / n_slot)), "C_per_m": rf["C_per_m"],
            "C_pp_per_m": sm.parallel_plate_C_per_m(geom), "charge_sum_per_m": float(qc.sum()),
            "tau_elmore_1e17_s": sm.elmore_tau_s(geom, qx, qc, n_ref),
            "tau_lumped_1e17_s": sm.rc_time_constant_s(rf["C_per_m"], sm.slab_resistance_ohm_m(geom, n_ref)),
            "E_centre_w_over_V": sm.slot_centre_field(geom, x, y, rf) * geom.w_slot}


def run_task(task):
    """Run one task ``(group, name, kwargs)``; returns ``(group, name, result)``."""
    group, name, kw = task
    t0 = time.perf_counter()
    try:
        geom = replace(sm.Geometry(), **kw.get("geom", {}))
        if group == "kieninger":
            res = sm.analyse_kieninger(geom, cpw=kw["cpw"], n_slot=kw["n_slot"], n_eo=kw.get("n_eo", sm.N_EO),
                                       eps_rf_eo=kw.get("eps_rf", sm.EPS_RF_EO))
        elif group in ("es_conv", "tall", "es_pad"):
            res = electrostatics_only(geom, kw["cpw"], kw["n_slot"])
        else:
            res = sm.analyse(geom, cpw=kw["cpw"], n_slot=kw["n_slot"], exact_volts=(0.05, 0.1),
                             eps_rf_list=EPS_RF_LIST if group == "slot" else (sm.EPS_RF_EO,))
            if group != "slot":
                res.pop("fca_col_x")
                res.pop("fca_col_s")
        res["inputs"] = kw
        res["seconds"] = time.perf_counter() - t0
        res["ok"] = True
    except Exception:  # keep the sweep going; the error is recorded
        res = {"ok": False, "error": traceback.format_exc(), "inputs": kw}
    return group, name, _round(res)


def tasks_for(group, quick=False):
    t = []
    if group == "slot":
        ws = (100, 190) if quick else (60, 80, 100, 120, 150, 190, 200)
        for w in ws:
            t.append((group, f"w_{w}nm", {"geom": {"w_slot": w * 1e-9}, "cpw": 10 if quick else CPW_MAIN,
                                          "n_slot": 8 if quick else NSLOT_MAIN}))
    elif group == "conv":
        pairs = ((10, 4), (14, 8)) if quick else ((10, 4), (14, 8), (20, 16), (28, 32), (40, 64), (56, 128))
        for w in (190, 100):
            for cpw, ns in pairs:
                t.append((group, f"w_{w}nm_cpw{cpw}_ns{ns}", {"geom": {"w_slot": w * 1e-9}, "cpw": cpw, "n_slot": ns}))
    elif group == "es_conv":
        pad = {"y_min": -sm.ES_PAD_M, "y_max": sm.ES_PAD_M}
        for ns in ((8, 16) if quick else (8, 16, 32, 64, 128, 256)):
            t.append((group, f"ns{ns}", {"geom": pad, "cpw": 20, "n_slot": ns}))
    elif group == "tall":
        for h in ((0.22, 0.4) if quick else (0.22, 0.4, 0.8, 1.6, 3.2)):
            t.append((group, f"h_{h:.2f}um", {"geom": {"w_slot": 100e-9, "h_rail": h * 1e-6, "y_min": -sm.ES_PAD_M,
                                                                "y_max": h * 1e-6 + sm.ES_PAD_M},
                                             "cpw": 20, "n_slot": 16}))
    elif group == "domain":
        for d in ((1.0,) if quick else (1.0, 1.5, 2.0)):
            t.append((group, f"pad_{d:.1f}um", {"geom": {"y_min": -d * 1e-6, "y_max": d * 1e-6},
                                               "cpw": CPW_MAIN, "n_slot": NSLOT_MAIN}))
    elif group == "es_pad":
        for d in ((1.0, 2.0) if quick else (1.0, 2.0, 4.0, 8.0)):
            t.append((group, f"pad_{d:.0f}um", {"geom": {"y_min": -d * 1e-6, "y_max": d * 1e-6},
                                               "cpw": CPW_MAIN, "n_slot": NSLOT_MAIN}))
    elif group == "kieninger":
        k = dict(sm.KIENINGER_2018_SIM)
        fine = (14, 8) if quick else (CPW_FINE, NSLOT_FINE)
        steps = {"vertical": {}, "trench": {"over_etch": k["over_etch"]}, "tilt": {"sidewall_deg": k["sidewall_deg"]},
                 "fab": k}
        for res_name, (cpw, ns) in (("main", (10, 8) if quick else (CPW_MAIN, NSLOT_MAIN)), ("fine", fine)):
            for name, g in steps.items():
                t.append((group, f"step_{name}_{res_name}", {"geom": g, "cpw": cpw, "n_slot": ns}))
        if not quick:
            for cpw, ns in ((10, 8), (14, 8), (28, 32), (56, 128)):
                t.append((group, f"conv_cpw{cpw}_ns{ns}", {"geom": k, "cpw": cpw, "n_slot": ns}))
        for n in ((1.71, 1.91) if quick else (1.71, 1.76, 1.86, 1.91)):
            t.append((group, f"n_{n:.2f}", {"geom": k, "cpw": fine[0], "n_slot": fine[1], "n_eo": n}))
        for w in ((150,) if quick else (110, 150, 230, 270, 310)):
            t.append((group, f"w_{w}nm", {"geom": dict(k, w_slot=w * 1e-9), "cpw": fine[0], "n_slot": fine[1]}))
        for e in ((4.0,) if quick else (4.0, 5.0)):
            t.append((group, f"epsrf_{e:.1f}", {"geom": k, "cpw": fine[0], "n_slot": fine[1], "eps_rf": e}))
        for d in ((130,) if quick else (110, 130, 170)):
            t.append((group, f"trench_{d}nm", {"geom": dict(k, over_etch=d * 1e-9), "cpw": fine[0], "n_slot": fine[1]}))
    else:
        raise ValueError(group)
    return t


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="all", choices=("all",) + GROUPS)
    p.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--out", default=str(HERE / "data"))
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)
    groups = GROUPS if a.group == "all" else (a.group,)
    tasks = [t for g in groups for t in tasks_for(g, a.quick)]
    tasks.sort(key=lambda t: -(t[2]["cpw"] * t[2]["n_slot"]))  # longest first
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {g: {} for g in groups}
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(min(a.jobs, len(tasks))) as pool:
        for group, name, res in pool.imap_unordered(run_task, tasks):
            results[group][name] = res
            print(f"[{time.perf_counter() - t0:8.1f} s] {group}/{name} ok={res.get('ok')}", flush=True)
            if not res.get("ok"):
                print(res.get("error"), flush=True)
    for g in groups:
        (out / f"{g}.json").write_text(json.dumps(results[g], indent=1, sort_keys=True))
    print(f"done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
