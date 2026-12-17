# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Analysis of the Tutorial 3.13 study runs (`upper_branch`): writes ``data/upper_branch/*.json|npz``.

1. ``gap.json``: the few-per-cent gap between the ``P_0`` fitted to the 30 tau loops and the mode-volume
   prediction, split into the Kerr coefficient (measured directly by the ring-down) and the effective detuning
   at the drive frequency (a two-parameter fit, checked against the transmission of the ``chi3 = 0`` run).
2. ``diag.json`` + ``diag_<run>.npz``: the diagnostic runs, cavity referred, with the event time, the y-odd
   energy fraction and its growth rate, the reflected and sideways power and the third-harmonic power.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phc_sim as sim  # noqa: E402
import upper_branch as ub  # noqa: E402

DATA = sim.DATA_DIR
OUT = DATA / "upper_branch"
LOOP_RUNS = ("cpw10", "dt_half", "cpw15", "main")


# --------------------------------------------------------------------------------------------------
# 1. The P0 gap
# --------------------------------------------------------------------------------------------------
def _series(name):
    with np.load(DATA / "series" / f"{name}.npz") as z:
        return [z[k].astype(float) for k in ("t", "pin", "pout")]


def fit_p0(t, pin, pout, tau, delta, P0, sign=1.0):
    """One-parameter fit (``P_0``, detuning fixed), as `analyse.analyse_run`."""

    def cost(lp):
        return float(np.mean((sim.cmt_dynamics(t, pin, tau, delta, np.exp(lp), sign=sign) - pout) ** 2))

    r = minimize_scalar(cost, bounds=(np.log(P0) - 1.5, np.log(P0) + 1.5), method="bounded",
                        options={"xatol": 1e-5})
    return float(np.exp(r.x) / P0)


def fit_p0_delta(t, pin, pout, tau, delta, P0, sign=1.0):
    """Two-parameter fit (``P_0``, ``delta``); returns ``P0_fit / P0``, ``delta_fit``, rms / max(P_out)."""

    def cost(v):
        m = sim.cmt_dynamics(t, pin, tau, v[1], P0 * np.exp(v[0]), sign=sign)
        return float(np.mean((m - pout) ** 2))

    r = minimize(cost, [0.0, delta], method="Nelder-Mead",
                 options={"xatol": 1e-5, "fatol": 1e-12 * float(np.mean(pout**2))})
    return float(np.exp(r.x[0])), float(r.x[1]), float(np.sqrt(r.fun) / np.max(pout))


def symmetric_transmission(t, pin, pout):
    """Transmission of a linear run from the up- and down-ramp at equal ``P_in`` (the cavity lag cancels to first
    order), median over ``0.3 < P_in / max < 0.95``."""
    k = int(np.argmax(pin))
    grid = np.linspace(0.3, 0.95, 66) * pin[k]
    up = np.interp(grid, pin[:k], pout[:k])
    dn = np.interp(grid, pin[k:][::-1], pout[k:][::-1])
    return float(np.median(0.5 * (up + dn) / grid))


def gap_analysis():
    S = json.loads((DATA / "summary.json").read_text())
    out = {"runs": {}}
    for n in LOOP_RUNS:
        s = S[n]
        t, pin, pout = _series(n)
        p2, d2, rms2 = fit_p0_delta(t, pin, pout, s["tau_s"], s["delta"], s["P0_ref_W_m"])
        out["runs"][n] = {
            "cpw_si": s["cpw_si"], "delta_nominal": s["delta"],
            "P0_fit_over_pred_1p": s["P0_fit_over_pred"], "rms_1p": s["rms_fit_over_max"],
            "P0_fit_over_pred_2p": p2, "delta_fit_2p": d2, "rms_2p": rms2,
            "kappa_rd_over_pred": s["ringdown"]["kappa_over_pred"],
            "inv_kappa_rd": 1.0 / s["ringdown"]["kappa_over_pred"],
        }
    # chi3 = 0 (cpw 10): transmission at the drive frequency -> effective detuning
    t, pin, pout = _series("mut_chi3_zero")
    T_sym = symmetric_transmission(t, pin, pout)
    out["chi3_zero"] = {"T_sym": T_sym, "T_lorentz": 0.1, "delta_eff_abs": float(np.sqrt(1.0 / T_sym - 1.0))}
    # synthetic check (cpw 10 input): CMT with the measured kappa and the transmission detuning, fitted like the
    # tutorial (delta fixed at -3): does it reproduce the one-parameter P0 gap?
    s = S["cpw10"]
    t, pin, _ = _series("cpw10")
    k = s["ringdown"]["kappa_over_pred"]
    syn = sim.cmt_dynamics(t, pin, s["tau_s"], -out["chi3_zero"]["delta_eff_abs"], s["P0_ref_W_m"] / k)
    out["synthetic_cpw10"] = {
        "P0_fit_over_pred_1p": fit_p0(t, pin, syn, s["tau_s"], -3.0, s["P0_ref_W_m"]),
        "measured_1p": s["P0_fit_over_pred"],
    }
    return out


# --------------------------------------------------------------------------------------------------
# 2. Diagnostic runs
# --------------------------------------------------------------------------------------------------
def demodulate(x, t, f, n_avg):
    """Complex envelope of ``x`` at ``f``: ``2 x exp(-i 2 pi f t)`` through two boxcars of ``n_avg`` samples."""
    z = 2.0 * x * np.exp(-2j * np.pi * f * t)
    k = np.ones(n_avg) / n_avg
    return np.convolve(np.convolve(z, k, "same"), k, "same")


def load_diag(name, run_dir):
    r = json.loads((run_dir / f"{name}.json").read_text())
    with np.load(run_dir / f"{name}.npz") as z:
        r["series"] = {k: z[k] for k in z.files}
    return r


def detect_event(t, pout, tau, t_after, drop=0.05):
    """First time after ``t_after`` at which ``P_out`` is more than ``drop`` below its maximum over the preceding
    tau (a dip). Returns nan if none."""
    n = max(1, int(round(tau / (t[1] - t[0]))))
    for i in np.nonzero(t > t_after)[0]:
        ref = np.max(pout[max(0, i - n): i + 1])
        if pout[i] < (1.0 - drop) * ref:
            return float(t[i])
    return float("nan")


def analyse_diag(name, run_dir):
    r = load_diag(name, run_dir)
    s, lin, ref, nl = r["series"], r["linear"], r["reference"], r["nonlinear"]
    tau, P0, f_d = lin["tau_s"], nl["P0_used_W_m"], nl["f_d_hz"]
    delta = r["case"]["delta"]
    t = s["t_s"]
    d_cav = ref["delay_cav_s"]
    d_oc = ref["delay_out_s"] - ref["delay_cav_s"]
    pin_cav = np.interp(t - d_cav, t, s["pin_src_W_m"], left=0.0)
    ratio = ref["C_cav"] / ref["C_out"]
    adv = lambda v: np.interp(t + d_oc, t, v, right=np.nan)  # noqa: E731
    pout = adv(s["flux_out_W_m"]) * ratio
    # input plane (x = -5 a): incident power arrives d_oc before the cavity plane; net flux = incident - reflected,
    # the reflected part is referred forward to the cavity plane (it left the cavity d_oc earlier)
    pin_in = np.interp(t - (d_cav - d_oc), t, s["pin_src_W_m"], left=0.0)
    prefl = np.interp(t + d_oc, t, pin_in - s["flux_in_W_m"] * ratio, right=np.nan)
    pside = adv(s["flux_top_W_m"] + s["flux_bot_W_m"])
    ok = np.isfinite(pout) & np.isfinite(prefl)
    # cavity-mode amplitude (projection on the linear mode), calibrated against P_out on the lower branch
    tf = (np.arange(s["amode_full_dec1_f32"].size) + 1) * nl["dt_s"]
    b = demodulate(s["amode_full_dec1_f32"].astype(float), tf, f_d, nl["nper"])[:: nl["decimation"]][: t.size]
    U = np.abs(b) ** 2
    nper_dec = max(1, int(round(nl["nper"] / nl["decimation"])))
    odd_avg = np.convolve(s["odd2"], np.ones(nper_dec) / nper_dec, "same") / np.maximum(
        np.convolve(s["tot2"], np.ones(nper_dec) / nper_dec, "same"), 1e-300)
    wf = s["win_flux_W_m"]  # (n_win, side, omega)
    wt = s["win_t_s"]
    pin_w = np.interp(wt - d_cav, t, s["pin_src_W_m"], left=0.0)
    p3 = wf[:, :, 1].sum(axis=1)
    p1_out = wf[:, :, 0].sum(axis=1)
    # up-switch (first crossing of the mid-branch level) and the event
    th = sim.cmt_thresholds(delta)
    lvl = 0.5 * (th["p_out_lo"] + th["p_out_hi"]) * P0
    iu = np.nonzero(ok & (pout > lvl))[0]
    t_up = float(t[iu[0]]) if iu.size else float("nan")
    tg = np.arange(t[0], t[ok][-1], tau / 20)
    pg = np.interp(tg, t[ok], pout[ok])
    t_ev = detect_event(tg, pg, tau, t_up + 5 * tau)
    # lower-branch calibration of U: P_out = U / tau  <=>  K |b|^2 = P_out on 0.5 < P_in / P0 < 2 (up-ramp)
    cal = ok & (t < t_up) & (pin_cav > 0.5 * P0) & (pin_cav < 2.0 * P0)
    K = float(np.median(pout[cal] / U[cal])) if np.any(cal) else float("nan")
    # y-odd growth rate: log-linear fit of the period-averaged odd fraction between 1e-22 and 1e-3 before the event
    t_odd = t[: odd_avg.size]
    g = (odd_avg > 1e-22) & (odd_avg < 1e-3) & (t_odd > t_up) & ((t_odd < t_ev) if np.isfinite(t_ev) else True)
    gamma = float("nan")
    if g.sum() > 20:
        slope = np.polyfit(t_odd[g] / tau, np.log(odd_avg[g]), 1)[0]
        gamma = float(0.5 * slope)  # amplitude growth rate [1/tau]
    res = {
        "name": name, "seed_odd": nl["seed_odd"], "protocol": nl["protocol"], "cpw_si": lin["cpw_si"],
        "Q": lin["Q"], "f0_norm": lin["f0_norm"], "tau_s": tau, "P0_W_m": P0, "delta": delta,
        "cells_per_a": r["case"]["cells_per_a"], "nx_half": r["case"]["nx_half"], "kerr_cols": r["case"]["kerr_cols"],
        "cfln": r["case"]["cfln"], "dt_s": nl["dt_s"], "wall_s": r["wall_s"], "s_per_step": nl["s_per_step"],
        "t_up_tau": t_up / tau, "t_event_tau": t_ev / tau,
        "pin_at_event_P0": float(np.interp(t_ev, t, pin_cav) / P0) if np.isfinite(t_ev) else float("nan"),
        "odd_frac_floor": float(np.median(odd_avg[(t_odd > 2 * tau) & (t_odd < t_up)])) if np.isfinite(t_up) else None,
        "odd_frac_max": float(np.max(odd_avg[t_odd > 2 * tau])),
        "odd_growth_per_tau": gamma, "K_cal": K,
        "p3w_over_pin_max": float(np.max(p3[pin_w > 0.5 * P0] / pin_w[pin_w > 0.5 * P0])),
    }
    ser = {"t_tau": t[ok] / tau, "pin_P0": pin_cav[ok] / P0, "pout_P0": pout[ok] / P0, "prefl_P0": prefl[ok] / P0,
           "pside_P0": pside[ok] / P0, "Umode_P0": (K * U[ok]) / P0, "odd_t_tau": t_odd / tau, "odd_frac": odd_avg,
           "win_t_tau": wt / tau, "p3w_P0": p3 / P0, "p1w_net_out_P0": p1_out / P0, "pin_w_P0": pin_w / P0,
           "win_sides_P0": wf / P0}
    # CMT (single mode, no fit) on the same input
    tt = t[ok]
    ser["cmt_P0"] = sim.cmt_dynamics(tt, pin_cav[ok], tau, delta, P0) / P0
    # before / after the event: means over [t_ev - 8, t_ev - 2] tau and the last 10 tau of the hold
    if np.isfinite(t_ev) and nl["protocol"] == "hold":
        t_end_hold = (nl["up_tau"] + nl["hold_tau"]) * tau + d_cav
        wins = {"pre": (t_ev - 8 * tau, t_ev - 2 * tau), "post": (t_end_hold - 10 * tau, t_end_hold)}
        for k, (a, b2) in wins.items():
            m = ok & (t > a) & (t < b2)
            mw = (wt > a) & (wt < b2)
            mo = (t_odd > a) & (t_odd < b2)
            res[k] = {"pout_P0": float(np.mean(pout[m]) / P0), "prefl_P0": float(np.mean(prefl[m]) / P0),
                      "pside_P0": float(np.mean(pside[m]) / P0), "Umode_P0tau": float(np.mean(K * U[m]) / P0),
                      "p3w_over_pin": float(np.mean(p3[mw] / pin_w[mw])),
                      "omega_balance_over_pin": float(np.mean(p1_out[mw] / pin_w[mw])),
                      "odd_frac": float(np.mean(odd_avg[mo]))}
        res["pout_post_over_pre"] = res["post"]["pout_P0"] / res["pre"]["pout_P0"]
        sols = sim.cmt_steady(nl["p_hold"], delta)[0]
        res["cmt_steady_upper_P0"] = float(np.max(sols))
    return res, ser


def main(run_dir=None):
    run_dir = Path(run_dir) if run_dir else ub.OUT_DIR
    OUT.mkdir(parents=True, exist_ok=True)
    gap = gap_analysis()
    (OUT / "gap.json").write_text(json.dumps(gap, indent=1))
    print(json.dumps(gap, indent=1))
    diag = {}
    for p in sorted(run_dir.glob("*.npz")):
        if p.stem.startswith("modes"):
            continue
        try:
            diag[p.stem], ser = analyse_diag(p.stem, run_dir)
        except Exception as e:  # report and continue
            print(f"{p.stem}: {e!r}")
            continue
        step = max(1, ser["t_tau"].size // 5000)
        keep = {k: (v[::step] if k in ("t_tau", "pin_P0", "pout_P0", "prefl_P0", "pside_P0", "Umode_P0", "cmt_P0")
                    else v[:: max(1, v.shape[0] // 5000)] if k in ("odd_t_tau", "odd_frac") else v)
                for k, v in ser.items()}
        np.savez_compressed(OUT / f"diag_{p.stem}.npz", **{k: np.asarray(v, np.float32) for k, v in keep.items()})
        print(p.stem, json.dumps(diag[p.stem], default=float))
    if all(k in diag for k in ("hold", "hold_seed9", "hold_seed5")):
        h = diag["hold"]
        pred = {}
        for k in ("hold_seed9", "hold_seed5"):
            ratio = diag[k]["odd_frac_floor"] / h["odd_frac_floor"]  # energy ratio of the seeds
            pred[k] = {"seed_energy_ratio": ratio,
                       "predicted_shift_tau": float(np.log(ratio) / (2 * h["odd_growth_per_tau"])),
                       "observed_shift_tau": h["t_event_tau"] - diag[k]["t_event_tau"]}
        diag["_seed_test"] = pred
    modes = run_dir / "modes.json"
    if modes.exists():
        m = json.loads(modes.read_text())
        table = {}
        for par in ("odd", "even"):
            good = sorted({(round(f, 5), round(q, 1)) for f, q, a, pr in m[par]["modes"] if q > 50 and 0.30 < f < 0.45})
            table[par] = good
        diag["_modes"] = table
    (OUT / "diag.json").write_text(json.dumps(diag, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
