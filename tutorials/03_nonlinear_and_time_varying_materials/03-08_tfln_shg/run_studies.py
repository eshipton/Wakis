# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial 3.8 studies (Cloud Batch). Each group writes ``<out>/<group>.json``.

    python run_studies.py --group conv|spectrum|geometry|modal|td [--jobs N] [--out DIR] [td options]

Independent points of a group run in a process pool (one point per core, OMP_NUM_THREADS=1).
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import tfln_model as tm  # noqa: E402

LAM = tm.LAM_PUMP_M


def _clean(r):
    r = dict(r)
    r.pop("_fields", None)
    return r


def _modes_table(xs, lam):
    """All SH and pump eigenmodes (n_eff, TE fraction) for diagnosis of hybridisation."""
    from scipy.constants import c

    out = {}
    for tag, lam_ in (("w", lam), ("2w", 0.5 * lam)):
        xs.set_wavelength(lam_)
        ms = xs.modes(c / lam_, n_modes=6)
        rows = []
        for m in ms:
            e = xs.full_vector_cells(m)
            p = np.abs(e) ** 2
            rows.append(
                {
                    "neff": float(m.neff),
                    "te_fraction": float(np.sum(p[0]) / np.sum(p)),
                    "te00": bool(tm.is_te00(e)),
                }
            )
        out[tag] = rows
    return out


def point_conv(args):
    h, hw, pad_b, pad_a = args
    t0 = time.time()
    xs = tm.CrossSection(h, half_width_m=hw, y_below_m=pad_b, y_above_m=pad_a)
    r = _clean(tm.solve_pair(xs, LAM, n_sh_modes=3))
    r["modes"] = _modes_table(xs, LAM)
    r.update(
        {
            "h_m": h,
            "half_width_m": hw,
            "y_below_m": pad_b,
            "y_above_m": pad_a,
            "n_unknowns": int(2 * xs.solver.Nx * xs.solver.Ny),
            "t_s": time.time() - t0,
        }
    )
    return r


def point_spectrum(args):
    h, width, lam = args
    xs = tm.CrossSection(h, geometry={"top_width_m": width})
    r = _clean(tm.solve_pair(xs, lam))
    r.update({"h_m": h, "top_width_m": width})
    return r


def point_geometry(args):
    h, etch, wall, width = args
    xs = tm.CrossSection(
        h, geometry={"etch_m": etch, "sidewall_deg": wall, "top_width_m": width}
    )
    r = _clean(tm.solve_pair(xs, LAM))
    r.update({"h_m": h, "etch_m": etch, "sidewall_deg": wall, "top_width_m": width})
    return r


def point_modal(args):
    h, width, etch, n_sh = args
    xs = tm.CrossSection(h, geometry={"top_width_m": width, "etch_m": etch})
    r = tm.modal_pm_point(xs, LAM, n_sh=n_sh)
    r.update({"h_m": h, "top_width_m": width, "etch_m": etch})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--h", type=float, default=10e-9)
    ap.add_argument("--tag", default="")
    ap.add_argument("--period-scale", type=float, default=1.0)
    ap.add_argument("--n-periods", type=float, default=3.0)
    ap.add_argument(
        "--d-zero", action="store_true", help="TD: chi2 = 0 (linear propagation check)"
    )
    ap.add_argument(
        "--d-only",
        choices=["33", "31", "22"],
        default=None,
        help="TD: keep one tensor element",
    )
    ap.add_argument("--power", type=float, default=10.0, help="TD: pump power [W]")
    ap.add_argument(
        "--n-window", type=int, default=20, help="TD: lock-in window [pump periods]"
    )
    ap.add_argument(
        "--n-probe", type=int, default=13, help="TD: number of probe planes"
    )
    ap.add_argument("--pump-pol", choices=["TE", "TM"], default="TE", help="TD: pump TE00 or TM00")
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    g = a.group
    if g == "conv":
        pts = [
            (h, 2.5e-6, 1.2e-6, 1.0e-6)
            for h in (7.5e-9, 10e-9, 12e-9, 15e-9, 20e-9, 25e-9, 30e-9, 50e-9)
        ]
        pts += [(15e-9, 3.5e-6, 1.8e-6, 1.6e-6), (12e-9, 3.5e-6, 1.8e-6, 1.6e-6)]
        fn = point_conv
    elif g == "spectrum":
        lams = np.round(np.arange(1480e-9, 1680.1e-9, 10e-9), 12)
        pts = [
            (a.h, w, lam) for w in (tm.TOP_WIDTH_M, tm.TOP_WIDTH_ALT_M) for lam in lams
        ]
        fn = point_spectrum
    elif g == "geometry":
        pts = [
            (a.h, e, s, tm.TOP_WIDTH_M)
            for e in (250e-9, 300e-9, 350e-9, 400e-9)
            for s in (60.0, 65.0, 70.0, 80.0, 90.0)
        ]
        fn = point_geometry
    elif g == "modal":
        widths = np.round(np.arange(0.4e-6, 2.01e-6, 0.05e-6), 12)
        pts = [(a.h, w, e, 10) for e in (tm.ETCH_M, tm.FILM_M) for w in widths]
        fn = point_modal
    elif g == "td":
        d = None
        if a.d_zero:
            d = {"d33": 0.0, "d31": 0.0, "d22": 0.0}
        if a.d_only:
            full = tm.d_coefficients_pm_V(LAM)
            d = {
                k: (full[k] if k == "d" + a.d_only else 0.0)
                for k in ("d33", "d31", "d22")
            }
        r = tm.run_td(
            h_m=a.h,
            n_periods=a.n_periods,
            period_scale=a.period_scale,
            power_W=a.power,
            d_pm_V=d,
            n_window=a.n_window,
            n_probe=a.n_probe,
            max_steps=a.max_steps,
            log=lambda s: print(s, flush=True),
            pump_pol=a.pump_pol,
        )
        name = f"td{a.tag}.json"
        (out / name).write_text(json.dumps(r, indent=1))
        print(f"wrote {out / name} in {time.time() - t0:.0f} s")
        return
    else:
        raise SystemExit(f"unknown group {g}")
    print(f"{g}: {len(pts)} points on {a.jobs} processes", flush=True)
    with Pool(min(a.jobs, len(pts))) as pool:
        res = pool.map(fn, pts, chunksize=1)
    name = f"{g}{a.tag}.json"
    (out / name).write_text(
        json.dumps(
            {"group": g, "h_m": a.h, "points": res, "wall_s": time.time() - t0},
            indent=1,
        )
    )
    print(f"wrote {out / name} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
