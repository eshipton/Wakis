# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Collect every number of Tutorial 3.10 into ``data/summary.json`` (read by the notebook, make_figures.py and the tests).

    python summarize.py

Inputs: ``data/hosts/``, ``data/gnlse/`` (gnlse_studies.py) and ``data/fit/`` (fit_analysis.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c, nano, pi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_run as fr  # noqa: E402
import sc_model as sm  # noqa: E402

DATA = HERE / "data"
LAM = sm.LAM_GRID_NM
FIT_RUNS = ("main", "dz12", "dz9", "dt_half", "raman_off", "kerr_off", "dz18_short", "dz12_short", "dz9_short",
            "dt_half_short")
REF_OF = {"main": "dz18", "dz12": "dz12", "dz9": "dz9", "dt_half": "dt_half", "raman_off": "dz18_raman0",
          "dz18_short": "dz18_short", "dz12_short": "dz12_short", "dz9_short": "dz9_short",
          "dt_half_short": "dt_half_short"}


def load(p):
    return json.loads((DATA / p).read_text())


def at(rows, z, key):
    """Value of ``key`` in the track row closest to ``z`` [m]."""
    zz = np.array([r["z_m"] for r in rows])
    return rows[int(np.argmin(abs(zz - z)))][key]


def fission(rows, z_max=sm.FISSION_SEARCH_M):
    """
    Distance [m] and row of the maximum of the peak power ``P_max_W`` within ``z_max`` (fission: maximum compression).
    The global maximum is used because sampling noise in the first probe windows can create tiny local maxima.
    """
    sel = [r for r in rows if r["z_m"] <= z_max]
    row = max(sel, key=lambda r: r["P_max_W"])
    return row["z_m"], row


def mean_over(rows, key, z_lo, z_hi):
    v = [r[key] for r in rows if z_lo <= r["z_m"] <= z_hi and np.isfinite(r[key])]
    return float(np.mean(v)) if v else float("nan")


def pm_from_row(row, dfun, d1fun):
    """DW wavelength [nm] phase matched to the measured soliton of a track row (its Omega_s and peak power)."""
    om_s = row["omega_c"] - sm.OMEGA0
    r = sm.dw_phase_matching(dfun, d1fun, om_s, sm.GAMMA_W_M * row["P_W"])
    blue = [x for x in r if x < 780.0]
    return blue[-1] if blue else float("nan")


def gordon_prediction(rows, beta2_fun, z_a, z_b, ts_from="fwhm"):
    """
    Integrate ``dOmega/dz = gordon_rate(ts(z), beta2(Omega(z)))`` from ``z_a`` to ``z_b`` along the measured track;
    returns (measured, predicted) shift [THz] of the tracked soliton. ``ts_from='fwhm'`` uses the measured
    duration ``FWHM / 1.763``; ``'power'`` the fundamental-soliton duration ``sqrt(|beta2| / (gamma P))`` implied by
    the measured peak power (the two bracket the prediction because the rate scales as ``ts^-4``).
    """
    sel = [r for r in rows if z_a <= r["z_m"] <= z_b]

    def ts_of(r):
        if ts_from == "fwhm":
            return r["ts_s"]
        b2 = float(beta2_fun(np.array([r["omega_c"] - sm.OMEGA0]))[0])
        return float(np.sqrt(abs(b2) / (sm.GAMMA_W_M * r["P_W"])))

    om = sel[0]["omega_c"] - sm.OMEGA0
    om0 = om
    for r0, r1 in zip(sel[:-1], sel[1:]):
        ts = 0.5 * (ts_of(r0) + ts_of(r1))
        om += sm.gordon_rate(ts, float(beta2_fun(np.array([om]))[0])) * (r1["z_m"] - r0["z_m"])
    meas = (sel[-1]["omega_c"] - sel[0]["omega_c"]) / (2 * pi) / 1e12
    return meas, (om - om0) / (2 * pi) / 1e12


def span_db(spec_db, level=-40.0):
    sel = np.asarray(spec_db) > level
    return [float(LAM[sel].min()), float(LAM[sel].max())]


def rms_db(a, b, floor=-30.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.maximum(a, b) > floor
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def host_d_funs(grid, discrete=True):
    hd = json.loads(fr.host_path(grid).read_text())
    h, dz, dt = hd["host"], hd["grid"]["dz_m"], hd["grid"]["dt_s"]

    def D(W):
        return sm.host_D(h, W, dz, dt, discrete)

    def d1(W):
        e = 1e-4 * sm.OMEGA0
        return (D(np.asarray(W) + e) - D(np.asarray(W) - e)) / (2 * e)

    def d2(W):
        e = 2e-3 * sm.OMEGA0
        return (D(np.asarray(W) + e) - 2 * D(np.asarray(W)) + D(np.asarray(W) - e)) / e**2

    return D, d1, d2, hd


def main():
    s = {}
    sol = sm.soliton_numbers()
    b = sm.betas_si()
    tr = sm.raman_first_moment_s()
    s["theory"] = {
        **sol, "zdw_nm": sm.zdw_nm(sm.d2_taylor, 450, 1400), "T_R_s": tr,
        "dw_linear_nm": sm.dw_phase_matching(sm.d_taylor, sm.d1_taylor, 0.0, 0.0),
        "dw_P0_nm": sm.dw_phase_matching(sm.d_taylor, sm.d1_taylor, 0.0, sm.GAMMA_W_M * sm.P0_W),
        "dw_P1_nm": sm.dw_phase_matching(sm.d_taylor, sm.d1_taylor, 0.0, sm.GAMMA_W_M * sol["P1_W"]),
        "ssfs_first_moment_THz_per_cm_t1": sm.ssfs_rate_rad_s_per_m(sol["t1_s"], b[0], tr) / 2 / pi / 1e12 / 100,
        "ssfs_gordon_THz_per_cm_t1": sm.gordon_rate(sol["t1_s"], b[0]) / 2 / pi / 1e12 / 100,
    }
    s["hosts"] = {}
    for g in fr.GRIDS:
        hd = json.loads(fr.host_path(g).read_text())
        s["hosts"][g] = {"x": hd["x"], "max_band_phase_err_rad_per_Lfiss": hd["max_band_phase_err_rad_per_Lfiss"],
                         "discrete": hd["summary_discrete"], "continuous": hd["summary_continuous_relation"]}

    # --- GNLSE benchmark ----------------------------------------------------------------------------------------
    bench = load("gnlse/bench.json")
    rows = bench["track"]
    z_f, row_f = fission(rows)
    pm_f = pm_from_row(row_f, sm.d_taylor, sm.d1_taylor)
    s["bench"] = {
        "z_fiss_m": z_f, "P_fiss_W": row_f["P_max_W"], "lam_s_fiss_nm": row_f["lam_c_nm"], "ts_fiss_s": row_f["ts_s"],
        "dw_pm_measured_soliton_nm": pm_f,
        "dw_centroid_2_5cm_nm": mean_over(rows, "dw_centroid_nm", 0.02, 0.05),
        "dw_peak_2_5cm_nm": mean_over(rows, "dw_peak_nm", 0.02, 0.05),
        "soliton_lam_nm": {f"{z:.2f}": at(rows, z, "lam_c_nm") for z in (0.02, 0.03, 0.05, 0.10, 0.15)},
        "span_minus40dB_nm": {k: span_db(v) for k, v in bench["spectra_dB"].items()},
        "span_minus20dB_nm": {k: span_db(v, -20.0) for k, v in bench["spectra_dB"].items()},
        "C_ph_max_rel_drift": bench["C_ph_max_rel_drift"], "wall_s": bench["wall_s"],
    }
    ss = {}
    for a, b_ in ((0.02, 0.05), (0.05, 0.15)):
        meas, pred = gordon_prediction(rows, sm.d2_taylor, a, b_)
        ss[f"{a:.2f}-{b_:.2f}"] = {"measured_THz": meas, "gordon_fwhm_THz": pred,
                                   "gordon_power_THz": gordon_prediction(rows, sm.d2_taylor, a, b_, "power")[1]}
    r0 = load("gnlse/mut_raman0.json")["track"]
    ss["raman0_0.02-0.05_measured_THz"] = gordon_prediction(r0, sm.d2_taylor, 0.02, 0.05)[0]
    s["bench"]["ssfs"] = ss
    conv = {}
    for k in ("bench_dz2", "bench_nt2"):
        o = load(f"gnlse/{k}.json")
        conv[k] = {z: rms_db(bench["spectra_dB"][z], o["spectra_dB"][z], -40.0) for z in ("0.050", "0.150")}
        conv[k]["soliton_lam_15cm_nm"] = at(o["track"], 0.15, "lam_c_nm")
        conv[k]["z_fiss_m"] = fission(o["track"])[0]
    s["bench_convergence"] = conv

    # --- GNLSE mutations and the clean phase-matching runs -----------------------------------------------------
    mut = {}
    for k in ("base", "gamma0", "raman0", "b3flip", "b3flip_raman0", "n1", "n1_b3flip", "n1_noshock",
              "n1_b3flip_noshock"):
        o = load(f"gnlse/mut_{k}.json")
        sp, sp0 = np.array(o["spec_end_dB"]), np.array(o["spec_in_dB"])
        e = {"z_end_m": o["z_end_m"], "span_minus20dB_end_nm": span_db(sp, -20.0),
             "span_minus20dB_in_nm": span_db(sp0, -20.0), "soliton_lam_end_nm": at(o["track"], o["z_end_m"], "lam_c_nm"),
             "energy_frac_blue": o["energy_frac_blue"], "energy_frac_red": o["energy_frac_red"],
             "dw_blue_nm": float(sm.lam_nm(o["dw_peak_blue_Omega"])) if o["dw_peak_blue_Omega"] is not None else None,
             "dw_red_nm": float(sm.lam_nm(o["dw_peak_red_Omega"])) if o["dw_peak_red_Omega"] is not None else None,
             "shock": o["shock"], "f_R": o["f_R"], "P0_W": o["P0_W"], "t0_s": o["t0_s"]}
        if k.startswith("n1"):
            bb = sm.betas_si().copy()
            if "b3flip" in k:
                bb[1::2] *= -1.0
            pm = sm.dw_phase_matching(lambda W, bb=bb: sm.d_taylor(W, bb), lambda W, bb=bb: sm.d1_taylor(W, bb), 0.0,
                                      sm.GAMMA_W_M * o["P0_W"])
            pm0 = sm.dw_phase_matching(lambda W, bb=bb: sm.d_taylor(W, bb), lambda W, bb=bb: sm.d1_taylor(W, bb), 0.0,
                                       0.0)
            e["dw_pm_P0_nm"], e["dw_pm_linear_nm"] = pm, pm0
        mut[k] = e
    # exact mirror check (no shock, no Raman): omega_red = 2 omega0 - omega_blue
    wb = 2 * pi * c / (mut["n1_noshock"]["dw_blue_nm"] * nano)
    wr = 2 * pi * c / (mut["n1_b3flip_noshock"]["dw_red_nm"] * nano)
    mut["mirror_rel_err_noshock"] = float(abs((wb - sm.OMEGA0) + (wr - sm.OMEGA0)) / (wb - sm.OMEGA0))
    wb = 2 * pi * c / (mut["n1"]["dw_blue_nm"] * nano)
    wr = 2 * pi * c / (mut["n1_b3flip"]["dw_red_nm"] * nano)
    mut["mirror_rel_err_shock"] = float(abs((wb - sm.OMEGA0) + (wr - sm.OMEGA0)) / (wb - sm.OMEGA0))
    s["gnlse_mutations"] = mut

    # --- FIT vs GNLSE on the host -------------------------------------------------------------------------------
    fit = {}
    for run in FIT_RUNS:
        p = DATA / "fit" / f"{run}.json"
        if not p.exists():
            continue
        f = load(f"fit/{run}.json")
        fz = np.load(DATA / "fit" / f"{run}_reduced.npz")
        e = np.array(f["energy_per_pass"])
        entry = {"nz": f["nz"], "steps": f["steps"], "wall_s": f["wall_s"], "us_per_cell_step": f["us_per_cell_step"],
                 "finite": f["finite"], "max_abs_E_over_E0": f["max_abs_E_over_E0"],
                 "energy_rel_change_end": float(e[-1] / e[0] - 1.0),
                 "energy_rel_change_max": float(np.max(np.abs(e / e[0] - 1.0))),
                 "launch_max_rel_err": f["launch"]["launch_max_rel_err_at_zc"]}
        rows_f = f["track"]
        zmax = f["z_m"][-1]
        if run == "kerr_off":
            spec = fz["spec_dB"]
            entry["max_abs_dB_change_first_last_above_m40"] = f["max_abs_dB_change_first_last_above_m40"]
            entry["span_minus20dB_first_last_nm"] = [span_db(spec[0], -20.0), span_db(spec[-1], -20.0)]
            fit[run] = entry
            continue
        zf_fit, rowf = fission(rows_f)
        entry.update({"z_fiss_m": zf_fit, "P_fiss_W": rowf["P_max_W"], "dz_m": f["dz_m"], "dt_s": f["dt_s"],
                      "window_s": f["window_s"], "lam_s_fiss_nm": rowf["lam_c_nm"],
                      "dw_centroid_late_nm": mean_over(rows_f, "dw_centroid_nm", zmax - 5e-3, zmax),
                      "soliton_lam_end_nm": at(rows_f, zmax, "lam_c_nm"), "z_end_m": zmax})
        refs = {}
        for rk in ([REF_OF[run]] + (["dz18_cont", "dz18_stdshock"] if run == "main" else [])):
            rj = load(f"gnlse/hostref_{rk}.json")
            rz = np.load(DATA / "gnlse" / f"hostref_{rk}.npz")
            zr = rz["z_m"]
            rms = []
            for i, z in enumerate(fz["z_m"]):
                k = int(np.argmin(abs(zr - z)))
                rms.append(rms_db(fz["spec_dB"][i], rz["spec_dB"][k]))
            rms = np.array(rms)
            zz = np.array(fz["z_m"])
            rows_r = rj["track"]
            zf_r, rowr = fission(rows_r)
            refs[rk] = {
                "rms_dB_at": {f"{z:.3f}": float(rms[np.argmin(abs(zz - z))]) for z in (0.005, 0.01, 0.02, 0.029)
                              if z <= zmax + 1e-4},
                "rms_dB_max": float(rms.max()), "rms_dB_median": float(np.median(rms)),
                "z_fiss_m": zf_r, "P_fiss_W": rowr["P_max_W"],
                "dw_centroid_late_nm": mean_over(rows_r, "dw_centroid_nm", zmax - 5e-3, zmax),
                "soliton_lam_end_nm": at(rows_r, zmax, "lam_c_nm"),
            }
        entry["refs"] = refs
        if run == "main":
            D, d1, d2, _ = host_d_funs("dz18")
            entry["dw_pm_measured_soliton_nm"] = pm_from_row(rowf, D, d1)
            za = 0.02  # after DW emission and recoil (see the raman0 control in Sec. 4)
            entry["ssfs_window_m"] = [za, zmax]
            m_, p_ = gordon_prediction(rows_f, d2, za, zmax)
            entry["ssfs_shift_THz_measured"], entry["ssfs_shift_THz_gordon"] = m_, p_
            entry["ssfs_shift_THz_gordon_ts_from_power"] = gordon_prediction(rows_f, d2, za, zmax, "power")[1]
            rr = load(f"gnlse/hostref_{REF_OF[run]}.json")["track"]
            m2, p2 = gordon_prediction(rr, d2, za, zmax)
            ref = entry["refs"]["dz18"]
            ref["ssfs_shift_THz_measured"], ref["ssfs_shift_THz_gordon"] = m2, p2
            ref["ssfs_shift_THz_gordon_ts_from_power"] = gordon_prediction(rr, d2, za, zmax, "power")[1]
        fit[run] = entry
    s["fit"] = fit

    # --- coherence ----------------------------------------------------------------------------------------------
    p = DATA / "gnlse" / "coherence.json"
    if p.exists():
        co = load("gnlse/coherence.json")
        s["coherence"] = {k: {kk: v[kk] for kk in ("n_seeds", "g12_mean_weighted", "g12_mean_in_minus20dB_band",
                                                     "g12_mean_halves", "N")} for k, v in co.items()}
    (DATA / "summary.json").write_text(json.dumps(_clean(s), indent=1) + "\n")
    print(json.dumps(_clean(s), indent=1)[:6000])


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


if __name__ == "__main__":
    main()
