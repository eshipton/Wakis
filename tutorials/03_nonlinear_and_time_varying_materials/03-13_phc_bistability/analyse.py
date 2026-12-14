# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Analysis of Tutorial 3.13: FIT hysteresis loops against coupled-mode theory; writes ``data/summary.json``.

For every nonlinear run the period-averaged output flux is referred back to the cavity plane (group delay
and the waveguide transmission between the planes from the reference run), the input power to the cavity
plane, and compared with

* the steady-state CMT S-curve and its turning points (`phc_sim.cmt_thresholds`),
* the time-domain CMT driven by the same input power (`phc_sim.cmt_dynamics`) with the FIT-extracted
  ``omega_0``, ``tau`` and the *predicted* ``P_0`` (no fitted parameter), and
* the same CMT with ``P_0`` fitted to the FIT trajectory (one parameter) -> "measured" ``P_0``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phc_sim as sim  # noqa: E402

RUN_DIR = sim.DATA_DIR / "runs"


def load(name, run_dir=RUN_DIR):
    r = json.loads((run_dir / f"{name}.json").read_text())
    p = run_dir / f"{name}.npz"
    if p.exists():
        with np.load(p) as z:
            r["series"] = {k: z[k] for k in z.files}
    return r


def cavity_referred(r):
    """``t``, ``P_in`` and ``P_out`` [W/m] referred to the cavity plane."""
    s, ref = r["series"], r["reference"]
    t = s["t_s"]
    pin = np.interp(t - ref["delay_cav_s"], t, s["pin_src_W_m"], left=0.0)
    d_oc = ref["delay_out_s"] - ref["delay_cav_s"]
    pout = np.interp(t + d_oc, t, s["pout_W_m"], right=np.nan) * ref["C_cav"] / ref["C_out"]
    ok = np.isfinite(pout)
    return t[ok], pin[ok], pout[ok]


def switching(t, pin, pout, t_ramp):
    """Input powers at the steepest rise of ``P_out`` (up-ramp) and the steepest fall (down-ramp)."""
    dp = np.gradient(pout, t)
    up = t < t_ramp
    dn = ~up
    iu = np.nonzero(up)[0][np.argmax(dp[up])]
    idn = np.nonzero(dn)[0][np.argmin(dp[dn])]
    return {
        "P_in_up": float(pin[iu]),
        "P_in_down": float(pin[idn]),
        "jump_up": float(np.max(dp[up]) * (t[1] - t[0])),
        "jump_down": float(-np.min(dp[dn]) * (t[1] - t[0])),
        "t_up": float(t[iu]),
        "t_down": float(t[idn]),
    }


def crossing_switch(t, pin, pout, t_ramp, level):
    """Input powers where ``P_out`` first crosses ``level`` upwards (up-ramp) and first crosses it downwards after
    the peak (down-ramp): robust against later spikes, unlike the steepest-slope rule."""
    up = np.nonzero((t < t_ramp) & (pout > level))[0]
    dn = np.nonzero((t >= t_ramp) & (pout < level))[0]
    return {"P_in_up": float(pin[up[0]]) if up.size else float("nan"),
            "P_in_down": float(pin[dn[0]]) if dn.size else float("nan")}


def max_jump_ratio(t, pout, nper):
    """Largest change of ``P_out`` over one ``tau``-scale window divided by its max (0: smooth)."""
    return float(np.max(np.abs(np.diff(pout[::nper]))) / np.max(pout))


def analyse_run(name, run_dir=RUN_DIR):
    r = load(name, run_dir)
    lin, nl, case = r["linear"], r["nonlinear"], r["case"]
    tau, delta = lin["tau_s"], case["delta"]
    P0_pred = lin["P0_W_m"]
    t, pin, pout = cavity_referred(r)
    # resample to tau / 50 (the period-averaged series vary on the tau scale; RK4 of the CMT is converged there)
    tg = np.arange(t[0], t[-1], tau / 50.0)
    pin, pout, t = np.interp(tg, t, pin), np.interp(tg, t, pout), tg
    t_ramp = nl["t_ramp_s"]
    # P_0 used for the drive scale (physical n2); for the chi3 = 0 or sign mutations the CMT keeps the
    # physical prediction of the main design (stored in case.extra) for comparison.
    P0_ref = lin["P0_phys_W_m"]
    sign_ref = 1.0
    cmt_pred = sim.cmt_dynamics(t, pin, tau, delta, P0_ref, sign=sign_ref)
    # the same prediction with the run's own Kerr sign (differs from cmt_pred only for the n2 < 0 runs)
    sign_run = float(np.sign(case["n2_m2_w"])) if case["n2_m2_w"] else 0.0
    cmt_run = sim.cmt_dynamics(t, pin, tau, delta, P0_ref, sign=sign_run) if sign_run else pin / (1 + delta**2)

    def cost(logp):
        m = sim.cmt_dynamics(t, pin, tau, delta, np.exp(logp), sign=np.sign(case["n2_m2_w"]) or 1.0)
        return float(np.mean((m - pout) ** 2))

    out = {
        "name": name,
        "f0_norm": lin["f0_norm"],
        "Q": lin["Q"],
        "cpw_si": lin["cpw_si"],
        "delta": delta,
        "n2_m2_w": case["n2_m2_w"],
        "P0_pred_W_m": P0_pred,
        "P0_ref_W_m": P0_ref,
        "tau_s": tau,
        "t_ramp_s": nl["t_ramp_s"],
        "f0_hz": lin["f0_hz"],
        "kappa_pred": lin["kappa_rad_s_per_J_m"],
        "kappa_phys": lin["kappa_phys"],
        "V_kerr_over_a2": lin["V_kerr_over_a2"],
        "kerr_overlap_outside": lin["kerr_overlap_outside_kerr_rods"],
        "ref_out_over_cav": r["reference"]["C_out"] / r["reference"]["C_cav"],
        "ref_ripple_out": r["reference"]["ripple_out"],
        "wall_s": r["wall_s"],
        "s_per_step": nl["s_per_step"],
        "ringdown": r.get("ringdown"),
    }
    if case["n2_m2_w"] != 0:
        res = minimize_scalar(cost, bounds=(np.log(P0_ref) - 1.5, np.log(P0_ref) + 1.5), method="bounded",
                              options={"xatol": 1e-4})
        P0_fit = float(np.exp(res.x))
        cmt_fit = sim.cmt_dynamics(t, pin, tau, delta, P0_fit, sign=np.sign(case["n2_m2_w"]))
        out["P0_fit_W_m"] = P0_fit
        out["P0_fit_over_pred"] = P0_fit / P0_ref
        out["rms_fit_over_max"] = float(np.sqrt(np.mean((cmt_fit - pout) ** 2)) / np.max(pout))
    out["rms_pred_over_max"] = float(np.sqrt(np.mean((cmt_pred - pout) ** 2)) / np.max(pout))
    out["rms_run_sign_over_max"] = float(np.sqrt(np.mean((cmt_run - pout) ** 2)) / np.max(pout))
    sw = switching(t, pin, pout, t_ramp)
    sw_cmt = switching(t, pin, cmt_pred, t_ramp)
    out["fit_switch"] = {k: v / P0_ref if k.startswith("P_in") else v for k, v in sw.items()}
    out["cmt_switch"] = {k: v / P0_ref if k.startswith("P_in") else v for k, v in sw_cmt.items()}
    th = sim.cmt_thresholds(delta if case["n2_m2_w"] >= 0 else -delta)
    out["steady_thresholds"] = th
    if th is not None:
        lvl = 0.5 * (th["p_out_lo"] + th["p_out_hi"]) * P0_ref
        cf = crossing_switch(t, pin, pout, t_ramp, lvl)
        cc = crossing_switch(t, pin, cmt_run, t_ramp, lvl)
        out["fit_cross"] = {k: v / P0_ref for k, v in cf.items()}
        out["cmt_cross"] = {k: v / P0_ref for k, v in cc.items()}
    # hysteresis: max |P_out(up) - P_out(down)| at equal P_in, over P_out max
    up = t < t_ramp
    grid = np.linspace(0.05, 0.95, 181) * np.max(pin)
    pu = np.interp(grid, pin[up], pout[up])
    pd = np.interp(grid, pin[~up][::-1], pout[~up][::-1])
    out["loop_open_max"] = float(np.max(np.abs(pu - pd)) / np.max(pout))
    out["loop_area_norm"] = float(np.trapezoid(np.abs(pu - pd), grid) / (np.max(pout) * np.max(pin)))
    pcu = np.interp(grid, pin[up], cmt_pred[up])
    pcd = np.interp(grid, pin[~up][::-1], cmt_pred[~up][::-1])
    out["cmt_loop_open_max"] = float(np.max(np.abs(pcu - pcd)) / np.max(cmt_pred))
    # switching sharpness: largest change of P_out within one tau, over max P_out (a jump is ~0.3-0.8, a smooth
    # sweep through the tilted Lorentzian ~ 0.1); the dynamic "loop" of a monostable sweep has no jump
    k = 50  # samples per tau
    out["jump_per_tau"] = float(np.max(np.abs(pout[k:] - pout[:-k])) / np.max(pout))
    out["cmt_jump_per_tau"] = float(np.max(np.abs(cmt_pred[k:] - cmt_pred[:-k])) / np.max(cmt_pred))
    # low-power transmission (first 15 % of the up-ramp) against the Lorentzian 1 / (1 + delta^2)
    lo = up & (pin > 0.02 * np.max(pin)) & (pin < 0.15 * np.max(pin))
    out["T_low"] = float(np.median(pout[lo] / pin[lo]))
    out["T_lorentz"] = 1.0 / (1.0 + delta**2)
    return out, {"t": t, "pin": pin, "pout": pout, "cmt_pred": cmt_pred, "cmt_run": cmt_run}


def kerr_only_scale_3d(Q, V_over_lam_n3, wavelength_m=1.55e-6, n=sim.N_SI, n2=sim.N2_SI_M2_W):
    """Kerr-only CMT power scale of a 3D in-line cavity (symmetric, lossless coupling, loaded ``Q``).

    ``kappa = omega_0 c n_2 / (n^2 V_Kerr)`` (`wakis.nonlinear.kerr_cavity_frequency_shift`, ``U, V_eff`` form),
    ``P_0 = 1 / (kappa tau^2) = n^2 V omega_0 / (4 c n_2 Q^2)``; the smallest bistable input power is the cusp
    ``8 / (3 sqrt 3) P_0`` at ``delta = -sqrt 3``. ``V`` in units of ``(lambda / n)^3``.
    """
    from scipy.constants import c

    w0 = 2 * np.pi * c / wavelength_m
    V = V_over_lam_n3 * (wavelength_m / n) ** 3
    P0 = n**2 * V * w0 / (4 * c * n2 * Q**2)
    return {"P0_W": float(P0), "P_cusp_W": float(8 / (3 * np.sqrt(3)) * P0), "V_m3": float(V)}


def main():
    names = sorted(p.stem for p in RUN_DIR.glob("*.npz") if not p.stem.endswith("_ringdown"))
    summary = {}
    ser_dir = sim.DATA_DIR / "series"
    ser_dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        try:
            summary[n], ser = analyse_run(n)
            # compact, committed copy of the cavity-referred series (tau / 50 sampling)
            np.savez_compressed(ser_dir / f"{n}.npz", **{k: np.asarray(v, np.float32) for k, v in ser.items()})
            print(n, json.dumps({k: v for k, v in summary[n].items() if not isinstance(v, dict)}, default=float))
        except Exception as e:
            print(f"{n}: {e!r}")
    (sim.DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    compact_linear()


def compact_linear():
    """Small committed copies of the mode profile / ring-down (``linear.json``) and the cavity scan table."""
    lp = RUN_DIR / "linear.json"
    if lp.exists():
        r = json.loads(lp.read_text())["main"]
        pr = np.asarray(r["probe"])
        dec = 8
        np.savez_compressed(sim.DATA_DIR / "linear_main.npz", mode_abs=np.asarray(r["mode_abs"], np.float32),
                            mode_box=np.asarray(r["mode_box"]), probe=pr[::dec].astype(np.float32),
                            dt_probe=r["dt_s"] * dec)
    sp = RUN_DIR / "scan.json"
    if sp.exists():
        rows = []
        for r in json.loads(sp.read_text()):
            modes = sorted((m for m in r["modes"] if m[1] > 100 and m[0] * sim.A_M / sim.C0 < 0.40), key=lambda m: -m[1])
            seen = []
            for f, q, a, p in modes:
                if all(abs(f - g) > 1e-4 * f for g, _ in seen):
                    seen.append((f, q))
            rows.append({"name": r["case"]["name"], "rd_over_a": r["case"]["rd_over_a"],
                         "n_barrier": r["case"]["n_barrier"],
                         "modes_f_norm_Q": [(round(f * sim.A_M / sim.C0, 5), round(q, 1)) for f, q in seen]})
        (sim.DATA_DIR / "scan_table.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
