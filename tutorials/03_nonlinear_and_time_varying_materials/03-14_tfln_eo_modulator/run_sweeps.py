# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Batch sweeps of Tutorial 3.14 (cross-section analyses). One process per task, packed onto all cores.

Groups and outputs (``data/<group>.json``):

* ``gap``      - electrode gap 2.5 .. 10 um at 20 cells per wavelength: n_eff, overlap factors,
                 V_pi L (perturbation and exact re-solve), gold loss at three gold-face resolutions
* ``cpw``      - cells per wavelength 8 .. 40 at the 5 um gap (convergence of n_eff, Gamma, V_pi L)
* ``loss``     - gold-face cell size 16 .. 0.5 nm at gaps 3 and 5 um (convergence of the loss)
* ``width``    - rib top width 0.8 .. 2.0 um at the 5 um gap
* ``rf_conv``  - coplanar-plate electrostatics vs the conformal-map field, n = 20 .. 320 cells per gap

Usage::

    python run_sweeps.py --group all --jobs 32 --out data
    python run_sweeps.py --group cpw --jobs 2 --out /tmp/x --quick   # smoke test
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eo_model as em  # noqa: E402
import numpy as np  # noqa: E402

CPW_MAIN = 20
GROUPS = ("gap", "cpw", "loss", "width", "rf_conv")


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


def rf_convergence(n_per_gap, gap=2.0e-6, extent=4.0):
    """
    FIT electrostatics of two zero-thickness coplanar plates between SiO2 (above) and LiNbO3 with
    its clamped tensor (below), Dirichlet walls at ``+-extent * gap`` from the analytic potential.

    Returns the relative max error of E_x on the gap line and on the line ``y = -gap/4`` (inside the
    anisotropic half-space), for ``|x| < gap/4``.
    """
    from wakis.electrostatics import (
        coplanar_plates_field,
        coplanar_plates_potential,
        edge_fields_2d,
        edge_permittivity,
        solve_potential_2d,
    )

    up = (em.EPS_RF_SIO2, em.EPS_RF_SIO2)
    dn = (em.EPS_RF_LN_33, em.EPS_RF_LN_11)
    n = int(round(n_per_gap * extent))
    L = extent * gap
    x = np.linspace(-L, L, 2 * n + 1)
    y = np.linspace(-L, L, 2 * n + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    yc = 0.5 * (y[1:] + y[:-1])
    above = (yc > 0)[None, :] * np.ones((x.size - 1, 1))
    ecx = np.where(above > 0, up[0], dn[0])
    ecy = np.where(above > 0, up[1], dn[1])
    ex, ey = edge_permittivity(x, y, ecx, ecy)
    tol = 1e-9 * gap
    fixed = np.zeros(X.shape, bool)
    fixed[0, :] = fixed[-1, :] = fixed[:, 0] = fixed[:, -1] = True
    fixed |= (np.abs(Y) < tol) & (np.abs(X) >= gap / 2 - tol)
    ref = coplanar_plates_potential(X, Y, gap, 1.0, 0.0, up, dn)
    phi = solve_potential_2d(x, y, ex, ey, fixed, ref)
    Ex, _ = edge_fields_2d(x, y, phi)
    xm = 0.5 * (x[1:] + x[:-1])
    out = {"n_per_gap": n_per_gap}
    for name, y_line in (("gap_line", 0.0), ("depth_quarter_gap", -0.25 * gap)):
        j = int(np.argmin(np.abs(y - y_line)))
        sel = np.abs(xm) < 0.25 * gap
        Ea, _ = coplanar_plates_field(xm[sel], np.full(sel.sum(), y[j]), gap, 1.0, 0.0, up, dn)
        out[name] = float(np.max(np.abs(Ex[sel, j] - Ea)) / np.max(np.abs(Ea)))
        if name == "depth_quarter_gap":
            out["profile_x_m"] = xm[sel][::max(1, sel.sum() // 40)].tolist()
            out["profile_fit"] = Ex[sel, j][::max(1, sel.sum() // 40)].tolist()
            out["profile_analytic"] = Ea[::max(1, sel.sum() // 40)].tolist()
    out["max_phi_error_V"] = float(np.max(np.abs(phi - ref)))
    return out


def run_task(task):
    """Run one task ``(group, name, kwargs)``; returns ``(group, name, result)``."""
    group, name, kw = task
    t0 = time.perf_counter()
    try:
        if group == "rf_conv":
            res = rf_convergence(**kw)
        elif group == "loss":
            geom = em.with_gap(em.Geometry(), kw["gap"])
            x, y = em.build_mesh(geom, kw["cpw"])
            guess = em.te00_guess(geom, x, y)
            res = em.loss_analysis(geom, kw["cpw"], kw["h_metal"], guess)
            res.update(kw)
        else:
            geom = em.Geometry(gap=kw["gap"], w_top=kw.get("w_top", em.Geometry().w_top))
            res = em.analyse(geom, cpw=kw["cpw"], loss=False)
            if group == "gap":
                x, y = em.build_mesh(geom, kw["cpw"])
                guess = em.te00_guess(geom, x, y)
                res["loss"] = [em.loss_analysis(geom, kw["cpw"], hm, guess) for hm in kw["h_metals"]]
            res["inputs"] = kw
        res["seconds"] = time.perf_counter() - t0
        res["ok"] = True
    except Exception:  # keep the sweep going; the error is recorded
        res = {"ok": False, "error": traceback.format_exc(), "inputs": kw}
    return group, name, _round(res)


def tasks_for(group, quick=False):
    cpw = 10 if quick else CPW_MAIN
    t = []
    if group == "gap":
        gaps = (3.0, 5.0) if quick else (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0)
        hms = (8e-9,) if quick else (4e-9, 2e-9, 1e-9)
        for g in gaps:
            t.append((group, f"gap_{g:.1f}um", {"gap": g * 1e-6, "cpw": cpw, "h_metals": list(hms)}))
    elif group == "cpw":
        for c_ in ((8, 10) if quick else (8, 10, 14, 20, 28, 40, 56)):
            t.append((group, f"cpw_{c_}", {"gap": 5e-6, "cpw": c_}))
    elif group == "loss":
        hms = (16e-9, 8e-9) if quick else (16e-9, 8e-9, 4e-9, 2e-9, 1e-9, 0.5e-9)
        for g in (3.0, 5.0):
            for hm in hms:
                t.append((group, f"gap_{g:.0f}um_h_{hm * 1e9:g}nm", {"gap": g * 1e-6, "cpw": cpw, "h_metal": hm}))
    elif group == "width":
        for w in ((1.2,) if quick else (0.8, 1.0, 1.2, 1.6, 2.0)):
            t.append((group, f"w_{w:.1f}um", {"gap": 5e-6, "cpw": cpw, "w_top": w * 1e-6}))
    elif group == "rf_conv":
        for n in ((20, 40) if quick else (20, 40, 80, 160, 320)):
            t.append((group, f"n_{n}", {"n_per_gap": n}))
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
    # longest first (loss refinement and the gap group with three loss solves)
    tasks.sort(key=lambda t: (t[0] not in ("gap", "loss"), -t[2].get("cpw", 0)))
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
