# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Batch entry point of Tutorial 3.9. One group per Cloud Batch job; independent runs of a group are spread
over the cores of the job's VM (one single-threaded process per run).

    python run_studies.py --group calib   --jobs 8   # alpha = 0 BIC / TE20 vs n_PER (sets N_PER_DEFAULT)
    python run_studies.py --group linear  --jobs 8   # Q(alpha), convergence, oblique Q(theta), spectra
    python run_studies.py --group shg --case a10 --jobs 4   # one SHG case: chi2 TD + linear pump + 2 reciprocal runs

Outputs go to data/<group>/ as small JSON (and .npz with the Ez phasor planes, ~100 kB each).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.constants import c as c_light  # noqa: E402

import qbic_model as qm  # noqa: E402

DATA = HERE / "data"

# ------------------------------------------------------------------ group definitions
N_PER_SWEEP = (1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.85, 1.90, 1.95)
ALPHAS = (2.5, 3.5, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0)
CPW_CONV = (10, 15, 20, 30, 40)
THETAS_DEG = (0.1, 0.2, 0.4, 0.7, 1.0, 2.0, 4.0)


def _ringdown_task(kw):
    name = kw.pop("name")
    group = kw.pop("group")
    out = DATA / group / f"{name}.json"
    if out.exists():
        return name, "cached"
    t0 = time.time()
    try:
        res = qm.run_ringdown(**kw)
        res["task"] = {k: v for k, v in kw.items()}
        res["elapsed_s"] = time.time() - t0
        qm.save_json(out, res)
        return name, f"ok {time.time() - t0:.0f}s"
    except Exception:  # pragma: no cover - reported in the log and the JSON
        qm.save_json(out, {"error": traceback.format_exc(), "task": kw})
        return name, "FAILED"


def _spectrum_task(kw):
    name = kw.pop("name")
    group = kw.pop("group")
    out = DATA / group / f"{name}.json"
    if out.exists():
        return name, "cached"
    t0 = time.time()
    try:
        res = qm.run_spectrum(**kw)
        res["task"] = dict(kw)
        res["elapsed_s"] = time.time() - t0
        qm.save_json(out, res)
        return name, f"ok {time.time() - t0:.0f}s"
    except Exception:  # pragma: no cover
        qm.save_json(out, {"error": traceback.format_exc(), "task": kw})
        return name, "FAILED"


def tasks_calib():
    t = []
    for n in N_PER_SWEEP:
        t.append(dict(name=f"calib_n{n:.2f}", group="calib", alpha_deg=0.0, cpw=20, n_per=n, fwidth_frac=0.04, ring_periods=800))
    return t


def _theta_kx(theta_deg, lam_m):
    return 2 * np.pi / lam_m * np.sin(np.deg2rad(theta_deg))


def tasks_linear(n_per, lam_bic_m):
    t = []
    for a in ALPHAS:
        t.append(dict(name=f"q_a{a:g}_c20", group="linear", alpha_deg=a, cpw=20, n_per=n_per, lam_c_m=lam_bic_m, ring_periods=1500))
    for c in CPW_CONV:
        for a in (0.0, 5.0, 10.0):
            if c == 20 and a in ALPHAS:
                continue
            t.append(dict(name=f"q_a{a:g}_c{c}", group="linear", alpha_deg=a, cpw=c, n_per=n_per, lam_c_m=lam_bic_m, ring_periods=1500))
    for th in THETAS_DEG:
        t.append(
            dict(
                name=f"q_a5_th{th:g}_c20",
                group="linear",
                alpha_deg=5.0,
                cpw=20,
                n_per=n_per,
                lam_c_m=lam_bic_m,
                ring_periods=1500,
                kx=_theta_kx(th, lam_bic_m),
            )
        )
    return t


def tasks_spectra(n_per, lam_bic_m):
    t = []
    for a, periods in ((0.0, 3000), (10.0, 40000), (20.0, 12000)):
        t.append(
            dict(name=f"spec_a{a:g}_c20", group="linear", alpha_deg=a, cpw=20, n_per=n_per, lam_c_m=lam_bic_m, fwidth_frac=0.012, n_freq=401, run_periods=periods)
        )
    return t


# ------------------------------------------------------------------ SHG cases
def shg_cases(lin):
    """
    SHG cases keyed by name. ``lin`` maps alpha -> (f_res_hz, Q) from the cpw-20 ring-downs.

    Each case is a chi2 TD run plus, for the resonant cases, a linear CW pump run and two reciprocal runs at
    2 f (sheets on the substrate and air monitor planes) for the overlap check. The pump frequency is set in
    `_cw_task` from `qbic_model.retune` (the resonance on the CW run's own time step) plus ``det_hwhm`` half
    widths.
    """
    d = qm.d_pm_V()
    full = {"d33": d["d33"], "d31": d["d31"], "d22": d["d22"]}
    cases = {}
    for a in (5.0, 7.0, 10.0, 14.0, 20.0):
        f, q = lin[a]
        # alpha <= 7 deg (Q >= 1e5): ~1-2 ms per chi2 step would need > 6 h for 7 tau; warm-start instead
        # (linear to the pump steady state, then chi2 for 400 periods; validated by a10_warm against a10)
        warm = 400 if a <= 7.0 else None
        cases[f"a{a:g}"] = dict(alpha_deg=a, f_res=f, q=q, chi2=full, e_inc=1e5, overlap=True, warm=warm)
    f, q = lin[10.0]
    cases["a10_warm"] = dict(alpha_deg=10.0, f_res=f, q=q, chi2=full, e_inc=1e5, overlap=False, warm=400)
    for k in (-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
        cases[f"a10_det{k:+g}"] = dict(alpha_deg=10.0, f_res=f, q=q, chi2=full, e_inc=1e5, overlap=False, det_hwhm=k)
    for s in (0.316227766, 3.16227766):
        cases[f"a10_E{s:.3g}"] = dict(alpha_deg=10.0, f_res=f, q=q, chi2=full, e_inc=1e5 * s, overlap=False)
    # mutations (must change the SH as predicted)
    cases["a10_d33zero"] = dict(alpha_deg=10.0, f_res=f, q=q, chi2={"d33": 0.0, "d31": d["d31"], "d22": d["d22"]}, e_inc=1e5, overlap=False)
    cases["a10_d33only"] = dict(alpha_deg=10.0, f_res=f, q=q, chi2={"d33": d["d33"], "d31": 0.0, "d22": 0.0}, e_inc=1e5, overlap=False)
    cases["a10_dzero"] = dict(alpha_deg=10.0, f_res=f, q=q, chi2={"d33": 0.0, "d31": 0.0, "d22": 0.0}, e_inc=1e5, overlap=False)
    f0, _ = lin[0.0]
    # true BIC: the pump cannot couple; drive at the BIC frequency, settle as for alpha = 10
    cases["a0"] = dict(alpha_deg=0.0, f_res=f0, q=q, chi2=full, e_inc=1e5, overlap=True)
    return cases


def _cw_task(args):
    case_name, role, c, n_per, out_dir = args
    out = out_dir / f"{case_name}_{role}.json"
    if out.exists():
        return f"{case_name}_{role}", "cached"
    t0 = time.time()
    try:
        common = dict(alpha_deg=c["alpha_deg"], q_load=c["q"], cpw=c.get("cpw", 20), n_per=n_per)
        # pump at the resonance of the CW run's own discrete operator (dt synced to the period), then detune
        rt = qm.retune(c["alpha_deg"], c["f_res"], cpw=common["cpw"], n_per=n_per) if c["alpha_deg"] > 0 else {"f_hz": c["f_res"], "rel_shift": 0.0}
        c = dict(c)
        c["f"] = rt["f_hz"] + c.get("det_hwhm", 0.0) * rt["f_hz"] / (2 * c["q"])
        c["retune"] = rt
        if role == "td":
            res = qm.run_cw(
                f_pump_hz=c["f"], chi2=c["chi2"], e_inc_V_m=c["e_inc"], harmonic_freqs=[c["f"], 2 * c["f"]],
                warm_start_periods=c.get("warm"), **common
            )
        elif role == "lin":
            res = qm.run_cw(f_pump_hz=c["f"], chi2=None, e_inc_V_m=c["e_inc"], harmonic_freqs=[c["f"], 2 * c["f"]], **common)
        else:  # reciprocal runs at 2 f: non-resonant, settle on a short loaded Q
            plane = {"recT": "y_trans", "recR": "y_refl"}[role]
            common["q_load"] = 400.0
            res = qm.run_cw(f_pump_hz=2 * c["f"], chi2=None, e_inc_V_m=1.0, source_y=plane, **common)
        ez = res.pop("_ez_phasor")
        res.pop("_material", None)
        res["case"] = {k: v for k, v in c.items()}
        res["role"] = role
        res["elapsed_s"] = time.time() - t0
        np.savez_compressed(out.with_suffix(".npz"), ez=ez.astype(np.complex128))
        qm.save_json(out, res)
        return f"{case_name}_{role}", f"ok {time.time() - t0:.0f}s"
    except Exception:  # pragma: no cover
        qm.save_json(out, {"error": traceback.format_exc(), "case": {k: v for k, v in c.items()}, "role": role})
        return f"{case_name}_{role}", "FAILED"


def load_linear_table():
    """alpha -> (f_res, Q) of the q-BIC (TE10) from data/linear/q_a*_c20.json and the alpha = 0 BIC."""
    table = {}
    for p in sorted((DATA / "linear").glob("q_a*_c20.json")):
        if "_th" in p.name:
            continue
        r = json.loads(p.read_text())
        a = float(r["task"]["alpha_deg"])
        table[a] = pick_te10(r)
    return table


def pick_te10(r):
    """The q-BIC (TE10): the mode of highest Q seen by both probes; returns (f [Hz], Q)."""
    best = None
    for probe in r["probes"]:
        for m in probe:
            if "Q" not in m or not np.isfinite(m["Q"]):
                continue
            q = abs(m["Q"])
            if best is None or q > best[1]:
                best = (m["f_hz"], q)
    return best


def pick_te20(r):
    """The leaky TE20 mode: the strongest mode with Q < 5000 on the first probe; returns (f [Hz], Q)."""
    cand = [m for m in r["probes"][0] if "Q" in m and 0 < m["Q"] < 5000]
    if not cand:
        return None
    m = max(cand, key=lambda m: m["amp"])
    return (m["f_hz"], m["Q"])


def calib_n_per():
    """Interpolate n_PER that puts the alpha = 0 BIC at the paper's 1765 nm; also returns the sweep table."""
    rows = []
    for p in sorted((DATA / "calib").glob("calib_n*.json")):
        r = json.loads(p.read_text())
        f10, q10 = pick_te10(r)
        te20 = pick_te20(r)
        rows.append(
            {
                "n_per": r["task"]["n_per"],
                "lam_te10_nm": c_light / f10 * 1e9,
                "q_te10": q10,
                "lam_te20_nm": c_light / te20[0] * 1e9 if te20 else None,
                "q_te20": te20[1] if te20 else None,
            }
        )
    rows.sort(key=lambda r: r["n_per"])
    n = np.array([r["n_per"] for r in rows])
    lam = np.array([r["lam_te10_nm"] for r in rows])
    n_star = float(np.interp(qm.LAM_TE10_BIC_PAPER_NM, lam, n))
    return n_star, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["calib", "linear", "calib_linear", "calib_q", "modes", "spectra", "zoom", "shg"])
    ap.add_argument("--case", default=None, help="SHG case name (see shg_cases); several comma-separated")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--n-per", type=float, default=qm.N_PER_DEFAULT)
    args = ap.parse_args()
    t0 = time.time()
    if args.group in ("calib", "calib_linear", "calib_q"):
        (DATA / "calib").mkdir(parents=True, exist_ok=True)
        with Pool(args.jobs) as pool:
            for name, status in pool.imap_unordered(_ringdown_task, tasks_calib()):
                print(name, status, flush=True)
        n_star, rows = calib_n_per()
        qm.save_json(DATA / "calib" / "summary.json", {"n_per_star": n_star, "rows": rows, "target_nm": qm.LAM_TE10_BIC_PAPER_NM})
        print("n_per* =", n_star)
        args.n_per = round(n_star, 3)
    if args.group == "calib_q":  # only the normal-incidence 20-cpw ring-downs the SHG cases need
        (DATA / "linear").mkdir(parents=True, exist_ok=True)
        lam_bic = qm.LAM_TE10_BIC_PAPER_NM * 1e-9
        tl = [t for t in tasks_linear(args.n_per, lam_bic) if t["name"].endswith("_c20") and "_th" not in t["name"]]
        with Pool(args.jobs) as pool:
            for name, status in pool.imap_unordered(_ringdown_task, tl):
                print(name, status, flush=True)
    if args.group in ("modes", "spectra"):  # the two halves of "linear", as separate Batch jobs
        (DATA / "linear").mkdir(parents=True, exist_ok=True)
        lam_bic = qm.LAM_TE10_BIC_PAPER_NM * 1e-9
        fn, tl = (_ringdown_task, tasks_linear(args.n_per, lam_bic)) if args.group == "modes" else (_spectrum_task, tasks_spectra(args.n_per, lam_bic))
        with Pool(args.jobs) as pool:
            for name, status in pool.imap_unordered(fn, tl):
                print(name, status, flush=True)
    if args.group == "zoom":  # resolve the q-BIC Fano line: +-2.5 linewidths... a narrow window around it
        lin = load_linear_table()
        tz = []
        for a in (14.0, 20.0, 28.0):
            f, q = lin[a]
            lam = c_light / f
            frac = 12.0 / (2.5 * q)  # span +-12 linewidths (f / Q) around the q-BIC
            periods = int(8 * q / (2 * np.pi)) + 2000  # 8 photon lifetimes after the pulse
            tz.append(dict(name=f"zoom_a{a:g}_c20", group="linear", alpha_deg=a, cpw=20, n_per=args.n_per, lam_c_m=lam,
                           fwidth_frac=frac, n_freq=301, run_periods=periods))
        with Pool(args.jobs) as pool:
            for name, status in pool.imap_unordered(_spectrum_task, tz):
                print(name, status, flush=True)
    if args.group in ("linear", "calib_linear"):
        (DATA / "linear").mkdir(parents=True, exist_ok=True)
        lam_bic = qm.LAM_TE10_BIC_PAPER_NM * 1e-9
        tl = tasks_linear(args.n_per, lam_bic)
        ts = tasks_spectra(args.n_per, lam_bic)
        with Pool(args.jobs) as pool:
            jobs = [pool.apply_async(_spectrum_task, (k,)) for k in ts]
            for name, status in pool.imap_unordered(_ringdown_task, tl):
                print(name, status, flush=True)
            for j in jobs:
                print(*j.get(), flush=True)
    if args.group == "shg":
        lin = load_linear_table()
        cases = shg_cases(lin)
        out_dir = DATA / "shg"
        out_dir.mkdir(parents=True, exist_ok=True)
        work = []
        for name in args.case.split(","):
            c = cases[name]
            roles = ["td"] + (["lin", "recT", "recR"] if c["overlap"] else [])
            work += [(name, r, c, args.n_per, out_dir) for r in roles]
        with Pool(min(args.jobs, len(work))) as pool:
            for name, status in pool.imap_unordered(_cw_task, work):
                print(name, status, flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
