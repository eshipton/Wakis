# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Post-processing of Tutorial 3.9 (runs on a laptop in seconds from data/):

* `overlap_prediction`: the perturbative (undepleted) SH field on a monitor plane from the linear pump field at
  omega and the reciprocal field at 2 omega (Lorentz reciprocity), to compare with the chi2 time-domain run.
* `tcmt_*`: temporal coupled-mode theory of a single resonance pumped by a plane wave: CW efficiency law,
  detuning line shape, critical coupling, and the pulse-averaged efficiency of a ps pump.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0

import qbic_model as qm

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def load_run(case, role, base=DATA / "shg"):
    """JSON summary and Ez phasor planes (n_freq, nx, ny) of one CW run."""
    js = json.loads((base / f"{case}_{role}.json").read_text())
    ez = np.load(base / f"{case}_{role}.npz")["ez"]
    return js, ez


def row_index(js, y_m):
    """Index of the grid row nearest to ``y_m`` (as the monitors pick their plane)."""
    return int(np.argmin(np.abs(np.asarray(js["y_nodes_m"]) - y_m)))


def ln_edge_fill(js):
    """Fraction of each E_z edge's dual cell inside the LN film (1 inside, 1/2 on the interfaces) [-], shape (ny,)."""
    y = np.asarray(js["y_nodes_m"])
    h = y[1] - y[0]
    lo, hi = y - 0.5 * h, y + 0.5 * h
    return np.clip((np.minimum(hi, qm.H_LN_M) - np.maximum(lo, 0.0)) / h, 0.0, 1.0)


def chi_zzz(chi2_pm_V):
    """Grid-frame chi2_zzz [m/V] of the LN film for the given d coefficients [pm/V]."""
    from wakis.chi2 import rotate_chi2

    return float(rotate_chi2(qm.chi2_crystal(chi2_pm_V["d33"], chi2_pm_V["d31"], chi2_pm_V["d22"]), qm.R_GRID)[2, 2, 2])


def overlap_prediction(case):
    """
    Zero-order SH phasor on the substrate and air monitor planes from reciprocity, and the chi2 TD values.

    For E(t) = Re[E exp(+i w t)], P_NL(2w) = eps0 chi_zzz E_z(w)^2 / 2 and J_NL = i 2w P_NL. With a uniform
    reciprocal sheet K on the plane y_m, int J_NL . E_K dV = int K . E_SH dV gives the x-averaged SH field

        <E_SH>(y_m) = sum_edges J_NL G dA / P,   G = E_K / K   (E_K at 2w from the reciprocal run).

    Returns a dict with complex predictions, TD values and intensities (zero order) [W/m^2].
    """
    js_lin, ez_lin = load_run(case, "lin")
    js_td, ez_td = load_run(case, "td")
    chi2 = js_td["chi2"]
    chi = chi_zzz(chi2)
    f = js_lin["f_pump_hz"]
    w = 2 * np.pi * f
    e1 = ez_lin[0]  # pump phasor at f, shape (nx, ny)
    fill = ln_edge_fill(js_lin)[None, :]
    x = np.asarray(js_lin["x_nodes_m"])
    y = np.asarray(js_lin["y_nodes_m"])
    dA = (x[1] - x[0]) * (y[1] - y[0])
    j_nl = 1j * 2 * w * epsilon_0 * 0.5 * chi * e1**2 * fill
    meta = js_lin["meta"]
    pl = qm.planes(meta)
    out = {"case": case, "f_pump_hz": f, "chi_zzz_m_V": chi}
    eps_sub = meta["eps"]["sio2"]
    for role, key, n_med in (("recT", "y_trans", np.sqrt(eps_sub)), ("recR", "y_refl", 1.0)):
        js_r, ez_r = load_run(case, role)
        s_ph = 2.0 * complex(*js_r["source_dft"][0]) / js_r["t_window_s"]
        k_hat = js_r["k_sheet_A_m"] * s_ph
        g = ez_r[0] / k_hat
        pred = np.sum(j_nl * g) * dA / qm.PERIOD_M
        j = row_index(js_td, pl[key])
        td = np.mean(ez_td[1][:, j])  # x-averaged Ez phasor at 2f on the monitor row = zero order
        mon = js_td[key]
        i0 = mon["orders"].index(0)
        side = "down" if key == "y_trans" else "up"
        out[key] = {
            "pred": [pred.real, pred.imag],
            "td": [td.real, td.imag],
            "I_pred_W_m2": float(n_med * abs(pred) ** 2 / (2 * qm.ETA0)),
            "I_td_row_W_m2": float(n_med * abs(td) ** 2 / (2 * qm.ETA0)),
            "I_td_monitor_W_m2": float(mon[f"I_{side}_W_m2"][1][i0]),
            "ratio_abs": float(abs(td) / abs(pred)),
            "phase_diff_rad": float(np.angle(td / pred)),
        }
    out["I_inc_W_m2"] = float(js_td["y_refl"]["I_down_W_m2"][0][js_td["y_refl"]["orders"].index(0)])
    out["I_inc_lin_W_m2"] = float(js_lin["y_refl"]["I_down_W_m2"][0][js_lin["y_refl"]["orders"].index(0)])
    # the pump field of the chi2 run against the linear run (same discretisation): undepleted check
    out["pump_field_rel_diff"] = float(np.linalg.norm(ez_td[0] - e1) / np.linalg.norm(e1))
    return out


def eta_cw(js_td, side="down", order=0):
    """CW SH efficiency eta = I_SH / I_inc^2 [m^2/W] of a chi2 TD run (zero order by default)."""
    inc = js_td["y_refl"]["I_down_W_m2"][0][js_td["y_refl"]["orders"].index(0)]
    key = "y_trans" if side == "down" else "y_refl"
    mon = js_td[key]
    i = mon["orders"].index(order) if order in mon["orders"] else None
    sh = mon[f"I_{side}_W_m2"][1][i] if i is not None else 0.0
    return float(sh / inc**2), float(inc), float(sh)


def sh_orders(case, base=None):
    """
    SH intensity [W/m^2] of every propagating diffraction order on the substrate and air planes, from the
    x-Fourier series of the E_z(2w) row (TE: I_m = n cos(theta_m) |E_m|^2 / (2 eta0)). Below the structure
    only downgoing SH exists, above it only upgoing (the pump sheet emits nothing at 2w).
    The monitors stored in the run JSON hold the zero order only.
    """
    js, ez = load_run(case, "td") if base is None else load_run(case, "td", base)
    x = np.asarray(js["x_nodes_m"])
    pl = qm.planes(js["meta"])
    lam_sh = c_light / (2 * js["f_pump_hz"])
    out = {}
    for key, n in (("y_trans", np.sqrt(js["meta"]["eps"]["sio2"])), ("y_refl", 1.0)):
        row = ez[1][:, row_index(js, pl[key])]
        orders, inten = [], []
        for m in range(-3, 4):
            s = m * lam_sh / (n * qm.PERIOD_M)
            if abs(s) >= 1:
                continue
            em = np.mean(row * np.exp(-2j * np.pi * m * x / qm.PERIOD_M))
            orders.append(m)
            inten.append(float(n * np.sqrt(1 - s * s) * abs(em) ** 2 / (2 * qm.ETA0)))
        out[key] = {"orders": orders, "I_W_m2": inten}
    return out


M2_PER_W_TO_CM2_PER_GW = 1e4 * 1e9  # 1 m^2/W = 1e4 cm^2 per 1e-9 GW


# ------------------------------------------------------------------ temporal coupled-mode theory
def tcmt_detuning(delta_over_hwhm):
    """CW SH efficiency vs pump detuning, normalised to resonance: |a|^4 = 1 / (1 + (delta/HWHM)^2)^2."""
    d = np.asarray(delta_over_hwhm, dtype=float)
    return 1.0 / (1.0 + d**2) ** 2


def tcmt_eta_vs_q(q_rad, a_coef, q_nr=np.inf):
    """eta_CW = A Q_rad^2 (Q_nr / (Q_rad + Q_nr))^4: radiative pumping with a non-radiative loss channel."""
    q_rad = np.asarray(q_rad, dtype=float)
    lossy = 1.0 if np.isinf(q_nr) else (q_nr / (q_rad + q_nr)) ** 4
    return a_coef * q_rad**2 * lossy


def tcmt_pulse_factor(q_tot, f0_hz, tau_fwhm_s, n_t=4001):
    """
    Pulse-averaged factor F = int |a~|^4 dt / int |g|^2 dt for a transform-limited Gaussian pump.

    g(t) = exp(-2 ln2 t^2 / tau^2) is the field envelope (intensity FWHM tau), centred on resonance;
    a~ solves da/dt = -gamma (a - g) with gamma = omega0 / (2 Q) (normalised so that a~ = g for CW).
    Then eta_I,norm = <P_2w>/(<P_w> I_peak) = eta_CW * F. For tau >> 1/gamma, F -> 1/sqrt(2).
    """
    gam = 2 * np.pi * f0_hz / (2 * q_tot)
    t_span = 4 * tau_fwhm_s + 12 / gam
    t = np.linspace(-t_span, t_span, n_t)
    dt = t[1] - t[0]
    g = np.exp(-2 * np.log(2) * t**2 / tau_fwhm_s**2)
    # exact exponential integrator for a piecewise-linear drive
    a = np.zeros_like(t)
    e = np.exp(-gam * dt)
    for k in range(1, t.size):
        a[k] = a[k - 1] * e + (1 - e) * g[k - 1] + (g[k] - g[k - 1]) * (1 - (1 - e) / (gam * dt))
    return float(np.sum(np.abs(a) ** 4) / np.sum(np.abs(g) ** 2))


def fit_power_law(x, y):
    """Least-squares slope and prefactor of log y = log A + p log x."""
    p, la = np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)
    return float(p), float(np.exp(la))


def lam_nm(f_hz):
    return float(c_light / f_hz * 1e9)
