# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Batch sweeps of Tutorial 3.5 (QPM SHG in PPLN). One process per run, packed onto all cores.

Each run is a 1D lock-in simulation from :func:`qpm_model.run_shg` (tens of seconds at 20 cells
per SH wavelength). Groups and their outputs (``data/<group>.json``):

* ``growth``        - unpoled / QPM (m = 1) / ideal phase-matched / mutants (with z profiles)
* ``tuning_period`` - first-order QPM, poling period swept over +-3 FWHM
* ``tuning_wavelength`` - grid and period fixed at 1064 nm, launched wavelength swept
* ``duty``          - duty cycle D = 0.1 .. 0.9 (m = 1)
* ``orders``        - m = 2 and m = 3 at several duty cycles over 12 L_c (m = 3, D = 0.5 with profile)
* ``convergence``   - cells per SH wavelength 10 .. 40, period from the grid or from Zelmon
* ``walls``         - commensurate period, D = 0.1, sub-cell vs staircased walls, 10 .. 40 cpw

Usage::

    python run_sweeps.py --group all --jobs 32 --out data
    python run_sweeps.py --group growth --jobs 4 --out data --quick   # smoke test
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
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import qpm_model as qm  # noqa: E402

CPW_MAIN = 20
N_LC_MAIN = 10.0


def _round(obj, sig=8):
    """Round floats in nested JSON-like structures to ``sig`` significant digits (keeps files small)."""
    if isinstance(obj, float):
        return float(f"{obj:.{sig}g}")
    if isinstance(obj, dict):
        return {k: _round(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, sig) for v in obj]
    return obj


def tasks_for(group, quick=False):
    """Return ``[(name, kwargs), ...]`` for one group."""
    cpw = 10 if quick else CPW_MAIN
    n_lc = 4.0 if quick else N_LC_MAIN
    base = {"cpw": cpw, "n_lc": n_lc}
    fit = qm.zelmon_poles()
    xh = qm.sinc2_fwhm_x()  # sinc^2 half width in x = dK L / 2
    t = []
    if group == "growth":
        t += [
            ("unpoled", dict(base, poling="none", keep_profiles=True)),
            ("qpm_m1", dict(base, poling="qpm", keep_profiles=True)),
            ("ideal_pm", dict(base, poling="pm", keep_profiles=True)),
            ("mutant_period_3Lc", dict(base, poling="qpm", period_scale=1.5, keep_profiles=True)),
            ("mutant_period_Lc", dict(base, poling="qpm", period_scale=0.5, keep_profiles=True)),
        ]
    elif group == "tuning_period":
        des = qm.grid_design(cpw, fit=fit)
        L = n_lc * des["Lc"]
        # dK = dk - 2 pi / Lambda; |dK| L / 2 = u spans [-3.2 x_h, 3.2 x_h] (+-3.2 half widths)
        us = np.linspace(-3.2 * xh, 3.2 * xh, 9 if quick else 33)
        for u in us:
            per = 2.0 * np.pi / (des["dk"] - 2.0 * u / L)
            t.append((f"u{u:+.4f}", dict(base, poling="qpm", period_m=float(per), keep_profiles=False)))
    elif group == "tuning_wavelength":
        des = qm.grid_design(cpw, fit=fit)
        L = n_lc * des["Lc"]
        lam0 = qm.WAVELENGTH_FUND_M
        lams = lam0 * (1.0 + np.linspace(-0.15, 0.15, 3001))
        # the targets must lie inside the tabulated range (np.interp would clamp them)
        dK = np.array([qm.discrete_dk(lam, des, fit) for lam in lams]) - des["dk"]
        u = dK * L / 2.0
        targets = np.linspace(-3.2 * xh, 3.2 * xh, 9 if quick else 29)
        # dK(lambda) is monotonic near lam0: interpolate the wavelengths that give the target u
        order = np.argsort(u)
        assert u.min() < targets.min() and u.max() > targets.max(), (u.min(), u.max())
        for ut in targets:
            lam = float(np.interp(ut, u[order], lams[order]))
            t.append(
                (
                    f"lam{lam * 1e9:.3f}nm",
                    dict(base, poling="qpm", wavelength_fund_m=lam, design_wavelength_m=lam0, keep_profiles=False),
                )
            )
    elif group == "duty":
        for d in np.round(np.arange(0.1, 0.91, 0.2 if quick else 0.1), 3):
            t.append((f"D{d:.2f}", dict(base, poling="qpm", duty=float(d), keep_profiles=False)))
    elif group == "orders":
        # 12 L_c = 2 periods of m = 3 and 3 periods of m = 2: the probe end sits on a period boundary
        base = dict(base, n_lc=6.0 if quick else 12.0)
        t += [
            ("m3_D0.500", dict(base, poling="qpm", order=3, duty=0.5, keep_profiles=True)),
            ("m3_D0.333", dict(base, poling="qpm", order=3, duty=1.0 / 3.0, keep_profiles=False)),
            ("m3_D0.167", dict(base, poling="qpm", order=3, duty=1.0 / 6.0, keep_profiles=False)),
            ("m2_D0.500", dict(base, poling="qpm", order=2, duty=0.5, keep_profiles=False)),
            ("m2_D0.250", dict(base, poling="qpm", order=2, duty=0.25, keep_profiles=False)),
        ]
    elif group == "convergence":
        cpws = [10, 20] if quick else [10, 14, 20, 28, 40]
        lc_sell = qm.continuum_coherence()["Lc"]
        for cp in cpws:
            t.append((f"grid_cpw{cp}", dict(cpw=cp, n_lc=n_lc, poling="qpm", keep_profiles=False)))
            t.append(
                (
                    f"sellmeier_cpw{cp}",
                    dict(
                        cpw=cp,
                        poling="qpm",
                        period_source="sellmeier",
                        probe_length_m=n_lc * lc_sell,
                        keep_profiles=False,
                    ),
                )
            )
    elif group == "walls":
        # commensurate period (integer cells) and D = 0.1: the staircase rounds every + domain to whole cells.
        # Probe end at 5.55 periods (inside a - domain, so the end edge is not a wall), compared with the
        # exact square wave over the same length
        cpws = [10, 20] if quick else [10, 20, 40]
        for cp in cpws:
            des = qm.grid_design(cp, fit=fit)
            per = round(2.0 * des["Lc"] / des["dz"]) * des["dz"]
            for st in (False, True):
                t.append(
                    (
                        f"cpw{cp}_{'staircase' if st else 'subcell'}",
                        dict(
                            cpw=cp,
                            poling="qpm",
                            duty=0.1,
                            period_m=float(per),
                            probe_length_m=float(((2 if quick else 5) + 0.55) * per),
                            staircase=st,
                            keep_profiles=False,
                        ),
                    )
                )
    else:
        raise ValueError(group)
    return t


def _run(item):
    name, kw = item
    t0 = time.perf_counter()
    res = qm.run_shg(**kw)
    res["name"] = name
    print(f"[{name}] {time.perf_counter() - t0:.1f} s  err={res['summary']['rel_err_lattice']:.2e}", flush=True)
    return _round(res)


GROUPS = ("growth", "tuning_period", "tuning_wavelength", "duty", "orders", "convergence", "walls")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="all", choices=("all",) + GROUPS)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--quick", action="store_true", help="10 cpw, 4 L_c, few points (smoke test)")
    args = ap.parse_args()

    groups = GROUPS if args.group == "all" else (args.group,)
    items = []
    for g in groups:
        items += [(g, it) for it in tasks_for(g, quick=args.quick)]
    # longest first (cpw^2 n_lc) for load balance
    def cost(gi):
        kw = gi[1][1]
        return kw.get("cpw", CPW_MAIN) ** 2 * (kw.get("n_lc", N_LC_MAIN) or N_LC_MAIN)

    items.sort(key=cost, reverse=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(max(1, args.jobs)) as pool:
        results = pool.map(_run, [it for _, it in items], chunksize=1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for g in groups:
        rows = [r for (gg, _), r in zip(items, results) if gg == g]
        rows.sort(key=lambda r: r["name"])
        meta = {
            "group": g,
            "quick": bool(args.quick),
            "n_runs": len(rows),
            "wall_time_total_s": round(time.perf_counter() - t0, 1),
            "cpu_time_s": round(sum(r["summary"]["wall_time_s"] for r in rows), 1),
            "jobs": args.jobs,
        }
        (out / f"{g}.json").write_text(json.dumps({"meta": meta, "runs": rows}) + "\n")
        print(f"wrote {out / (g + '.json')} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
