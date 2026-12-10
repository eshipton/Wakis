# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Reduce the Batch outputs in data/{calib,linear,shg}/ to data/summary.json (every number the notebook, the
figures and the tests quote). Runs in seconds on a laptop; no simulation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c as c_light

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qbic_analysis as qa  # noqa: E402
import qbic_model as qm  # noqa: E402
import run_studies as rs  # noqa: E402

DATA = HERE / "data"


def _j(p):
    return json.loads(Path(p).read_text())


def _load_73_helpers():
    """Tutorial 7.3's helper module (Fano fit of Koshelev et al. Eq. 1), loaded by path."""
    import importlib.util

    path = HERE.parents[1] / "07_periodic_structures" / "07-03_quasi_bic_metasurface" / "_helpers.py"
    spec = importlib.util.spec_from_file_location("qbic73_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def linear_summary():
    out = {}
    cal = _j(DATA / "calib" / "summary.json")
    out["calib"] = cal
    rows = {}
    for p in sorted((DATA / "linear").glob("q_a*.json")):
        r = _j(p)
        if "error" in r:
            rows[p.stem] = {"error": r["error"][-300:]}
            continue
        te10 = rs.pick_te10(r)
        te20 = rs.pick_te20(r)
        rows[p.stem] = {
            "alpha_deg": r["task"]["alpha_deg"],
            "cpw": r["task"]["cpw"],
            "kx": r["task"].get("kx", 0.0),
            "n_per": r["task"]["n_per"],
            "f_te10_hz": te10[0],
            "lam_te10_nm": qa.lam_nm(te10[0]),
            "q_te10": te10[1],
            "f_te20_hz": te20[0] if te20 else None,
            "lam_te20_nm": qa.lam_nm(te20[0]) if te20 else None,
            "q_te20": te20[1] if te20 else None,
            "h_nm": r["meta"]["h_m"] * 1e9,
            "n_cells": r["meta"]["n_cells"],
            "wall_s": r.get("wall_s"),
        }
    out["modes"] = rows
    # Q(alpha) at 20 cpw, normal incidence: fit Q = Q0 * (sin alpha)^-2 and the free power law
    a = np.array([v["alpha_deg"] for k, v in rows.items() if k.endswith("_c20") and "_th" not in k and v.get("alpha_deg", 0) > 0])
    q = np.array([v["q_te10"] for k, v in rows.items() if k.endswith("_c20") and "_th" not in k and v.get("alpha_deg", 0) > 0])
    order = np.argsort(a)
    a, q = a[order], q[order]
    small = a <= 10.0
    p_free, _ = qa.fit_power_law(np.deg2rad(a[small]), q[small])
    s2 = np.sin(np.deg2rad(a)) ** 2
    q0 = float(np.exp(np.mean(np.log(q[small] * s2[small]))))
    out["q_alpha"] = {
        "alpha_deg": a.tolist(),
        "Q": q.tolist(),
        "slope_alpha_le_10": p_free,
        "Q0_sin2": q0,
        "Q_at_5deg": float(np.interp(5.0, a, q)),
    }
    # oblique incidence (alpha = 5 deg): Q(theta)
    # two modes per angle: the q-BIC (TE10, red branch) and the leaky TE20 (blue branch); they hybridise with k_x
    th = []
    for p in sorted((DATA / "linear").glob("q_a5_th*_c20.json")):
        r = _j(p)
        ms = sorted(((m["lam_nm"], abs(m["Q"])) for m in r["probes"][0] if "Q" in m), key=lambda t: -t[0])
        if len(ms) >= 2:
            th.append((float(p.stem.split("_th")[1].split("_")[0]), ms[0][1], ms[0][0], ms[1][1], ms[1][0]))
    th.sort()
    q5 = rows["q_a5_c20"]
    th = [(0.0, q5["q_te10"], q5["lam_te10_nm"], q5["q_te20"], q5["lam_te20_nm"])] + th
    out["q_theta_a5"] = {
        "theta_deg": [t[0] for t in th],
        "Q": [t[1] for t in th],
        "lam_nm": [t[2] for t in th],
        "Q_te20": [t[3] for t in th],
        "lam_te20_nm": [t[4] for t in th],
    }
    # convergence in cpw
    conv = {}
    for a0 in (0.0, 5.0, 10.0):
        cs = sorted((v["cpw"], v["lam_te10_nm"], v["q_te10"]) for k, v in rows.items() if "_th" not in k and v.get("alpha_deg") == a0)
        conv[f"a{a0:g}"] = {"cpw": [c[0] for c in cs], "lam_nm": [c[1] for c in cs], "Q": [c[2] for c in cs]}
    out["convergence"] = conv
    spec = {}
    for p in sorted((DATA / "linear").glob("spec_a*.json")) + sorted((DATA / "linear").glob("zoom_a*.json")):
        r = _j(p)
        if "error" in r:
            continue
        spec[p.stem] = {k: r[k] for k in ("lam_nm", "T0", "R0")}
    out["spectra_files"] = sorted(spec)
    # Fano fit of the resolved q-BIC lines (Tutorial 7.3's fit) against the ring-down Q
    fano = {}
    zoom = [k for k in spec if k.startswith("zoom_")]
    if zoom:
        h73 = _load_73_helpers()
        for k in zoom:
            a = float(k.split("_a")[1].split("_")[0])
            fr = np.asarray(_j(DATA / "linear" / f"{k}.json")["freqs_hz"])
            q_rd = rows[f"q_a{a:g}_c20"]["q_te10"]
            f_rd = rows[f"q_a{a:g}_c20"]["f_te10_hz"]
            # fit within +-4 linewidths of the ring-down line (at 28 deg the window also holds the TE20 dip)
            win = np.abs(fr - f_rd) < 4 * f_rd / q_rd
            fit = h73.fit_fano_spectrum(fr[win], np.asarray(spec[k]["T0"])[win])
            fano[k] = {"alpha_deg": a, "Q_fano": fit["Q_fano"], "Q_ringdown": q_rd, "q_fano": fit["q_fano"],
                       "lambda0_nm": fit["lambda0_nm"], "rms_residual": fit["rms_residual"], "rel_diff": fit["Q_fano"] / q_rd - 1}
    out["fano"] = fano
    return out, spec


def shg_summary(lin_rows):
    out = {}
    base = DATA / "shg"
    if not base.exists():
        return out
    runs = {}
    for p in sorted(base.glob("*_td.json")):
        r = _j(p)
        if "error" in r:
            runs[p.stem[:-3]] = {"error": r["error"][-300:]}
            continue
        eta0, inc, sh = qa.eta_cw(r, "down")
        eta_r, _, sh_r = qa.eta_cw(r, "up")
        runs[p.stem[:-3]] = {
            "alpha_deg": r["case"]["alpha_deg"],
            "f_hz": r["f_pump_hz"],
            "q": r["q_load"],
            "det_hwhm": r["case"].get("det_hwhm", 0.0),
            "e_inc": r["e_inc_V_m"],
            "I_inc_W_m2": inc,
            "I_sh_sub0_W_m2": sh,
            "I_sh_air0_W_m2": sh_r,
            "eta_sub0_m2_W": eta0,
            "eta_air0_m2_W": eta_r,
            "sh_orders": qa.sh_orders(p.stem[:-3]),
            "d": r["chi2"],
            "us_per_step": r["us_per_step"],
            # the retune ring-down and the CW run must share the integer steps per period (same dt to 3e-6)
            "steps_per_period_cw": float(1.0 / (r["case"]["retune"]["f_hz"] * r["meta"]["dt_s"])) if "retune" in r["case"] else None,
            "steps_per_period_retune": float(1.0 / (r["case"]["retune"]["f_guess_hz"] * r["case"]["retune"]["dt_s"]))
            if "retune" in r["case"] and "dt_s" in r["case"]["retune"] else None,
            "retune_rel_shift": r["case"].get("retune", {}).get("rel_shift"),
            "n_steps": r["n_steps"],
            "wall_s": r["wall_s"],
        }
    for k, v in runs.items():
        if "sh_orders" in v:
            inc = v["I_inc_W_m2"]
            v["eta_sub_all_m2_W"] = float(sum(v["sh_orders"]["y_trans"]["I_W_m2"]) / inc**2)
            v["eta_air_all_m2_W"] = float(sum(v["sh_orders"]["y_refl"]["I_W_m2"]) / inc**2)
    out["runs"] = runs
    ok = {k: v for k, v in runs.items() if "error" not in v}
    # eta vs Q (resonant, nominal amplitude, full tensor)
    res = sorted((v["q"], v["eta_sub0_m2_W"], v["alpha_deg"]) for k, v in ok.items() if k in ("a5", "a7", "a10", "a14", "a20"))
    if len(res) >= 3:
        p, a_coef = qa.fit_power_law([r[0] for r in res], [r[1] for r in res])
        out["eta_vs_q"] = {"Q": [r[0] for r in res], "eta_m2_W": [r[1] for r in res], "alpha_deg": [r[2] for r in res], "slope": p,
                           "A_mean_m2_W": float(np.exp(np.mean(np.log([r[1] / r[0] ** 2 for r in res]))))}
    # power law at alpha = 10
    pw = sorted((v["I_inc_W_m2"], v["I_sh_sub0_W_m2"]) for k, v in ok.items() if k in ("a10", "a10_E0.316", "a10_E3.16"))
    if len(pw) == 3:
        p, _ = qa.fit_power_law([x[0] for x in pw], [x[1] for x in pw])
        out["power_law"] = {"I_inc": [x[0] for x in pw], "I_sh": [x[1] for x in pw], "slope": p}
    # detuning
    det = sorted((v["det_hwhm"], v["eta_sub0_m2_W"]) for k, v in ok.items() if k.startswith("a10_det") or k == "a10")
    if len(det) >= 5 and "a10" in ok:
        e_res = ok["a10"]["eta_sub0_m2_W"]
        d = np.array([x[0] for x in det])
        e = np.array([x[1] for x in det]) / e_res
        # the |E|^4 law tested directly: pump energy in the film of each run (no Lorentzian assumed)
        u = []
        for dd in d:
            name = "a10" if dd == 0 else f"a10_det{dd:+g}"
            js_u, ez_u = qa.load_run(name, "td")
            u.append(float(np.sum(np.abs(ez_u[0][:, qa.ln_edge_fill(js_u) > 0]) ** 2)))
        u = np.asarray(u) / u[list(d).index(0.0)]
        from scipy.optimize import curve_fit

        (d0_fit, w_fit), _ = curve_fit(lambda x, d0, w: (1 + (d0 / w) ** 2) / (1 + ((x - d0) / w) ** 2), d, u, p0=[0.0, 1.0])
        out["detuning"] = {"delta_hwhm": d.tolist(), "eta_rel": e.tolist(), "tcmt": qa.tcmt_detuning(d).tolist(),
                           "max_abs_dev": float(np.max(np.abs(e - qa.tcmt_detuning(d)))),
                           "U_rel": u.tolist(), "eta_over_U2_max_dev": float(np.max(np.abs(e / u**2 - 1.0))),
                           "U_lorentz_center_hwhm": float(d0_fit), "U_lorentz_width_hwhm": float(abs(w_fit)),
                           "tcmt_width_fit": (1.0 / (1.0 + (d / abs(w_fit)) ** 2) ** 2).tolist()}
    # mutations relative to the full-tensor alpha = 10 run
    if "a10" in ok:
        ref = ok["a10"]["I_sh_sub0_W_m2"]
        out["mutations"] = {k: (ok[k]["I_sh_sub0_W_m2"] / ref if k in ok else None) for k in ("a10_d33zero", "a10_dzero", "a10_d33only")}
        if "a0" in ok:
            out["mutations"]["a0_over_a10"] = ok["a0"]["I_sh_sub0_W_m2"] / ref
    # overlap check
    ov = {}
    for case in ("a5", "a7", "a10", "a14", "a20", "a0"):
        if all((base / f"{case}_{r}.json").exists() for r in ("td", "lin", "recT", "recR")):
            try:
                ov[case] = qa.overlap_prediction(case)
            except Exception as exc:  # pragma: no cover
                ov[case] = {"error": repr(exc)}
    out["overlap"] = ov
    return out


def experiment_comparison(summary):
    """CW law -> pulse-averaged eta_I,norm of the ps experiment, with and without a non-radiative Q."""
    ev = summary.get("shg", {}).get("eta_vs_q")
    if not ev:
        return {}
    a_coef = ev["A_mean_m2_W"]
    f0 = float(np.mean([summary["shg"]["runs"][k]["f_hz"] for k in ("a5", "a10") if k in summary["shg"]["runs"]]))
    q_grid = np.logspace(2.5, 5.5, 61)
    rows = {}
    for q_nr in (np.inf, 1e4, 3e3):
        eta_cw = qa.tcmt_eta_vs_q(q_grid, a_coef, q_nr)
        q_tot = 1 / (1 / q_grid + (0 if np.isinf(q_nr) else 1 / q_nr))
        fac = np.array([qa.tcmt_pulse_factor(q, f0, qm.TAU_PULSE_S) for q in q_tot])
        eta_pulse = eta_cw * fac * qa.M2_PER_W_TO_CM2_PER_GW
        rows["inf" if np.isinf(q_nr) else f"{q_nr:g}"] = {"eta_I_norm_cm2_GW": eta_pulse.tolist(), "max": float(eta_pulse.max()),
                                                           "Q_rad_at_max": float(q_grid[np.argmax(eta_pulse)])}
    # the model's own operating points: q-BIC Q at the tilt angles of the experiment (alpha = 5 deg), lossless
    th = summary["linear"]["q_theta_a5"]
    at_theta = []
    for t, q in zip(th["theta_deg"], th["Q"]):
        fac = qa.tcmt_pulse_factor(q, f0, qm.TAU_PULSE_S)
        at_theta.append({"theta_deg": t, "Q": q, "eta_cw_cm2_GW": a_coef * q**2 * qa.M2_PER_W_TO_CM2_PER_GW, "pulse_factor": fac,
                         "eta_I_norm_cm2_GW": a_coef * q**2 * fac * qa.M2_PER_W_TO_CM2_PER_GW})
    return {"Q_rad": q_grid.tolist(), "cases": rows, "at_theta": at_theta, "measured_cm2_GW": qm.ETA_NORM_MEASURED_CM2_GW, "f0_hz": f0,
            "A_m2_W": a_coef, "d33_ratio_paper_sq": (abs(qm.D_PAPER_PM_V["d33"]) / qm.d_pm_V()["d33"]) ** 2}


def main():
    lin, spec = linear_summary()
    summary = {"model": {"n_per": None, "d_pm_V": qm.d_pm_V(), "eps": qm.eps_materials(), "device": {
        "period_nm": qm.PERIOD_M * 1e9, "width_nm": qm.WIDTH_M * 1e9, "h_tio2_nm": qm.H_TIO2_M * 1e9, "h_ln_nm": qm.H_LN_M * 1e9,
        "slant_deg": qm.SLANT_DEG}}, "linear": lin}
    summary["model"]["n_per"] = lin["calib"]["n_per_star"]
    summary["shg"] = shg_summary(lin["modes"])
    summary["experiment"] = experiment_comparison(summary)
    qm.save_json(DATA / "summary.json", summary)
    qm.save_json(DATA / "spectra.json", spec)
    print(json.dumps({k: summary["linear"][k] for k in ("q_alpha", "convergence")}, indent=1)[:3000])
    for k in ("eta_vs_q", "power_law", "detuning", "mutations"):
        if k in summary["shg"]:
            print(k, json.dumps(summary["shg"][k])[:600])


if __name__ == "__main__":
    main()
