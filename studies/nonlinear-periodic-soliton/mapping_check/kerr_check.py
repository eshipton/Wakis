# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Kerr and resolution discrimination driver comparing spectral-launch 3D FIT
Maxwell against GNLSE variants (shock, no self-steepening, continuous-coupling
``maxwell_1d``, discrete-coupling ``p_disc``, cascaded third-harmonic quintic
``c5_disc``, 2x fine GNLSE grid, and optional Raman mapping) in a single
process pool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import run_periodic_soliton as r
from scipy.constants import c, epsilon_0
from scipy.fft import fftfreq, ifft, rfft, rfftfreq
from scipy.signal.windows import tukey

from wakis.dispersive import Lorentz
from wakis.nonlinear import KerrMaterial

SPECS = {
    "box_t0_multiple": 23.0,
    "dx_transverse_m": 1.0e-6,
    "Nx": 1,
    "Ny": 1,
    "nl_ex_edges_only": True,
    "energy_gate_tol": 3.0e-3,
}
FR = 0.18
FEFF = 2.0 * FR / (3.0 - FR)
GSCALE = 1.0 - FR / 3.0


def _init_worker() -> None:
    """Enforce single-threaded BLAS/OpenMP in worker processes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def compute_kerr_derived(params: dict) -> tuple[dict[str, float], np.ndarray]:
    """
    Compute discrete and continuous third-harmonic and coupling parameters.

    Evaluates ``k_d(omega)`` at ``(omega0, 3 * omega0)`` and on the GNLSE FFT
    grid, the third-harmonic phase mismatch ``Delta k = 3 * k_1 - k_3``, the
    locked third-harmonic amplitude ratio ``r_3`` at the pulse peak, the
    equivalent quintic Kerr coefficient ``c_5 = r_3 / I_0``, the sech-pulse
    third-harmonic energy fraction ``f_th_pred = (8 / 15) * r_3^2``, and the
    discrete unidirectional nonlinear coupling array ``p_disc(Omega)``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`
        (after applying any amplitude scaling to ``I0_w_m2`` and ``E0_v_m``).

    Returns
    -------
    derived : dict of str to float
        Serializable dictionary of derived quantities:
        - ``k1``, ``k3`` : discrete wavenumbers at ``omega0`` and ``3 * omega0`` [rad/m]
        - ``k1c``, ``k3c`` : continuous wavenumbers at ``omega0`` and ``3 * omega0`` [rad/m]
        - ``n3c`` : continuous refractive index at ``3 * f0`` [-]
        - ``dk_disc``, ``dk_cont`` : phase mismatch ``3 * k_1 - k_3`` [rad/m]
        - ``r3_disc``, ``r3_cont`` : locked TH amplitude ratio ``E_3 / E_1`` at peak [-]
        - ``c5_disc``, ``c5_cont`` : cascaded THG quintic coefficient ``r_3 / I_0`` [m^2/W]
        - ``f_th_pred_disc``, ``f_th_pred_cont`` : predicted TH-to-fundamental energy ratio [-]
        - ``p_disc_at_w0`` : discrete nonlinear coupling ``p_disc(Omega=0)`` [-]
    p_disc : ndarray
        Discrete unidirectional nonlinear prefactor ``p_disc(Omega)`` [-] on the
        GNLSE FFT grid of length ``params['N_T']``.

    Raises
    ------
    RuntimeError
        If ``omega0`` or ``3 * omega0`` lies outside the discrete propagating
        passband.
    """
    f0 = float(params["f0_hz"])
    w0 = float(params["omega0_rad_s"])
    n0 = float(params["n_f0"])
    chi3 = float(params["chi3_m2_v2"])
    E0 = float(params["E0_v_m"])
    I0 = float(params["I0_w_m2"])
    dz = float(params["dz_m"])
    dt = float(params["dt_s"])
    omega_p = float(params["omega_p_rad_s"])

    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=omega_p,
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=chi3,
        f_R=float(params["f_R_raman"]),
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )

    k_pair, pb_pair = r.solve_discrete_k_grid(
        mat, np.array([w0, 3.0 * w0], dtype=float), dz, dt, omega_p=omega_p
    )
    if not np.all(pb_pair):
        raise RuntimeError(
            f"Fundamental or third harmonic fell outside the discrete passband: "
            f"passband={pb_pair.tolist()} at dz={dz:.3e} m, dt={dt:.3e} s."
        )
    k1 = float(k_pair[0])
    k3 = float(k_pair[1])

    n3c = float(np.sqrt(np.real(mat.epsilon_linear(3.0 * f0))))
    k1c = w0 * n0 / c
    k3c = 3.0 * w0 * n3c / c

    dk_disc = 3.0 * k1 - k3
    dk_cont = 3.0 * k1c - k3c

    r3_disc = 9.0 * (w0**2) * chi3 * (E0**2) / (8.0 * k3 * (c**2) * dk_disc)
    r3_cont = 9.0 * (w0**2) * chi3 * (E0**2) / (8.0 * k3c * (c**2) * dk_cont)

    c5_disc = r3_disc / I0
    c5_cont = r3_cont / I0

    f_th_pred_disc = (r3_disc**2) * (8.0 / 15.0)
    f_th_pred_cont = (r3_cont**2) * (8.0 / 15.0)

    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    Omega = 2.0 * np.pi * fftfreq(N_T, d=T_w / N_T)
    omega = w0 + Omega
    k_d, passband = r.solve_discrete_k_grid(mat, omega, dz, dt, omega_p=omega_p)

    valid = passband & (k_d > 0.0)
    k_safe = np.where(valid, k_d, k1)
    num = (
        ((2.0 / dt) ** 2)
        * (np.sin(0.5 * omega * dt) ** 2)
        * dz
        / (2.0 * np.sin(k_safe * dz))
    )
    denom = (w0**2) / (2.0 * k1c)
    p_disc = np.where(valid, num / denom, 1.0 + Omega / w0)
    p_disc_at_w0 = float(p_disc[0])

    derived = {
        "k1": float(k1),
        "k3": float(k3),
        "k1c": float(k1c),
        "k3c": float(k3c),
        "n3c": float(n3c),
        "dk_disc": float(dk_disc),
        "dk_cont": float(dk_cont),
        "r3_disc": float(r3_disc),
        "r3_cont": float(r3_cont),
        "c5_disc": float(c5_disc),
        "c5_cont": float(c5_cont),
        "f_th_pred_disc": float(f_th_pred_disc),
        "f_th_pred_cont": float(f_th_pred_cont),
        "p_disc_at_w0": float(p_disc_at_w0),
    }
    return derived, p_disc


def _compute_pass1_window_diagnostics(
    e_win_raw: np.ndarray,
    t_win_raw: np.ndarray,
    params: dict,
) -> dict[str, float]:
    """
    Compute third-harmonic, low-frequency, and bandlimited peak intensity diagnostics.

    Parameters
    ----------
    e_win_raw : ndarray
        Untapered pass-1 electric field window ``E_x(t)`` [V/m].
    t_win_raw : ndarray
        Pass-1 window sample times ``t`` [s].
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.

    Returns
    -------
    dict of str to float
        Dictionary containing:
        - ``th_fraction`` : ratio of spectral power in ``[2.5 f0, 3.5 f0]`` to
          ``[band_min, band_max]`` [-]
        - ``th_centroid_hz`` : spectral centroid in ``[2.5 f0, 3.5 f0]`` [Hz]
        - ``low_fraction`` : ratio of spectral power in ``(0, 0.5 f0]`` to
          ``[band_min, band_max]`` [-]
        - ``i_peak_bandlimited`` : peak intensity of analytic signal restricted
          to ``0 < f < 2 f0`` [W/m^2]
    """
    e = np.asarray(e_win_raw, dtype=float)
    t = np.asarray(t_win_raw, dtype=float)
    n_win = e.size
    dt = float(t[1] - t[0])
    f0 = float(params["f0_hz"])
    n0 = float(params["n_f0"])
    band_min = float(params["band_min_hz"])
    band_max = float(params["band_max_hz"])

    e_tapered = e * tukey(n_win, alpha=0.15)
    f = rfftfreq(n_win, d=dt)
    spec_rfft = rfft(e_tapered)
    s_power = np.abs(spec_rfft) ** 2

    band_mask = (f >= band_min) & (f <= band_max)
    s_band_sum = float(np.sum(s_power[band_mask]))

    th_mask = (f >= 2.5 * f0) & (f <= 3.5 * f0)
    s_th_sum = float(np.sum(s_power[th_mask]))
    th_fraction = float(s_th_sum / s_band_sum) if s_band_sum > 0.0 else 0.0
    th_centroid_hz = (
        float(np.sum(f[th_mask] * s_power[th_mask]) / s_th_sum)
        if s_th_sum > 0.0
        else 0.0
    )

    low_mask = (f > 0.0) & (f <= 0.5 * f0)
    low_fraction = (
        float(np.sum(s_power[low_mask]) / s_band_sum) if s_band_sum > 0.0 else 0.0
    )

    keep_bins = np.flatnonzero((f > 0.0) & (f < 2.0 * f0))
    z_spec_full = np.zeros(n_win, dtype=complex)
    z_spec_full[keep_bins] = 2.0 * spec_rfft[keep_bins]
    z_analytic = ifft(z_spec_full)
    intensity_bl = 0.5 * c * epsilon_0 * n0 * (np.abs(z_analytic) ** 2)
    i_peak_bandlimited = float(np.max(intensity_bl))

    return {
        "th_fraction": th_fraction,
        "th_centroid_hz": th_centroid_hz,
        "low_fraction": low_fraction,
        "i_peak_bandlimited": i_peak_bandlimited,
    }


def _run_maxwell_job(
    params: dict,
    name: str,
    f_r: float,
    raman_init: str,
) -> tuple[str, str, dict]:
    """
    Execute one spectral-launch Maxwell pass study run and compute pass-1 diagnostics.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    name : str
        Run identifier (``'M0'`` or ``'M1'``).
    f_r : float
        Raman fraction [-].
    raman_init : {'zero', 'steady'}
        Raman state initialization mode.

    Returns
    -------
    kind : str
        ``'maxwell'``.
    name : str
        Run identifier.
    payload : dict
        Serializable dictionary with pass frequency shifts [THz], distances [m],
        peak intensities [W/m^2], pass-1 spectral/bandlimited diagnostics,
        backward-wave fraction (t0, per_pass, max) [-], energy drift [-], and
        wall time [s].
    """
    res = r.run_maxwell_pass_study(
        params,
        f_R=f_r,
        raman_init=raman_init,
        launch="spectral",
    )
    bf = res["backward_fraction"]
    ed = res["energy_drift"]
    win_diag = _compute_pass1_window_diagnostics(
        res["pass1_window_E_v_m"],
        res["pass1_window_t_s"],
        params,
    )
    pass_ipk = [float(x) for x in res["pass_i_peak_w_m2"]]
    out = {
        "f_R": float(f_r),
        "raman_init": str(res["raman_init"]),
        "launch": str(res["launch"]),
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": pass_ipk,
        "pass1_i_peak_w_m2": float(pass_ipk[0]),
        "i_peak_bandlimited": float(win_diag["i_peak_bandlimited"]),
        "th_fraction": float(win_diag["th_fraction"]),
        "th_centroid_hz": float(win_diag["th_centroid_hz"]),
        "low_fraction": float(win_diag["low_fraction"]),
        "backward_fraction": {
            "t0": float(bf["t0"]),
            "per_pass": [float(x) for x in bf["per_pass"]],
            "max": float(bf["max"]),
        },
        "energy_drift": {
            "U_total_0_J": float(ed["U_total_0_J"]),
            "U_em_kerr_0_J": float(ed["U_em_kerr_0_J"]),
            "U_pole_0_J": float(ed["U_pole_0_J"]),
            "rel_drift_total_per_pass": [
                float(x) for x in ed["rel_drift_total_per_pass"]
            ],
            "max_abs_rel_drift_total": float(ed["max_abs_rel_drift_total"]),
            "final_rel_drift_total": float(ed["final_rel_drift_total"]),
            "rel_drift_em_kerr_per_pass": [
                float(x) for x in ed["rel_drift_em_kerr_per_pass"]
            ],
            "max_abs_rel_drift_em_kerr": float(ed["max_abs_rel_drift_em_kerr"]),
            "final_rel_drift_em_kerr": float(ed["final_rel_drift_em_kerr"]),
        },
        "wall_time_s": float(res["wall_time_s"]),
    }
    return "maxwell", name, out


def _run_gnlse_job(
    params: dict,
    name: str,
    f_r: float = 0.0,
    gamma_scale: float = 1.0,
    self_steepening: bool = True,
    nonlinear_prefactor: str = "shock",
    quintic_c5_m2_w: float = 0.0,
    prefactor_override: np.ndarray | None = None,
    dz: float | None = None,
) -> tuple[str, str, dict]:
    """
    Execute a GNLSE reference run and return serializable pass diagnostics.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    name : str
        Run identifier (e.g. ``'G0'``, ``'G0_mx'``, ``'G0_mxd'``, ``'G0_mx_q'``).
    f_r : float, optional
        GNLSE Raman fraction [-]. Default ``0.0``.
    gamma_scale : float, optional
        Multiplier applied to ``params['gamma_w_m']`` [-]. Default ``1.0``.
    self_steepening : bool, optional
        Whether self-steepening is enabled. Default ``True``.
    nonlinear_prefactor : {'shock', 'maxwell_1d'}, optional
        Spectral nonlinear prefactor mode. Default ``'shock'``.
    quintic_c5_m2_w : float, optional
        Cascaded third-harmonic quintic coefficient ``c_5`` [m^2/W]. Default ``0.0``.
    prefactor_override : ndarray, optional
        Custom spectral nonlinear prefactor ``p(Omega)`` [-] on the FFT grid.
    dz : float, optional
        Spatial step size override [m].

    Returns
    -------
    kind : str
        ``'gnlse'``.
    name : str
        Run identifier.
    payload : dict
        Serializable dictionary with pass frequency shifts [THz], distances [m],
        peak intensities [W/m^2], configuration metadata, and wall time [s].
    """
    gamma_override = float(gamma_scale) * float(params["gamma_w_m"])
    res = r.solve_gnlse(
        params,
        f_R=f_r,
        raman_envelope_weight=1.0,
        self_steepening=self_steepening,
        gamma_override=gamma_override,
        nonlinear_prefactor=nonlinear_prefactor,
        quintic_c5_m2_w=quintic_c5_m2_w,
        prefactor_override=prefactor_override,
        dz=dz,
        record_every_step=False,
    )
    pref_label = (
        "p_disc" if prefactor_override is not None else str(nonlinear_prefactor)
    )
    out = {
        "f_R": float(f_r),
        "gamma_scale": float(gamma_scale),
        "raman_envelope_weight": 1.0,
        "self_steepening": bool(self_steepening),
        "nonlinear_prefactor": pref_label,
        "quintic_c5_m2_w": float(quintic_c5_m2_w),
        "N_T": int(res["N_T"]),
        "dz_m": float(res["dz_m"]),
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
        "wall_time_s": float(res["wall_time_s"]),
    }
    return "gnlse", name, out


def run_kerr_check(
    t0_fs: float,
    amp_scale: float,
    dx_nm: float,
    courant: float,
    tag: str,
    out_dir: Path,
    with_raman: bool = False,
    workers: int = 8,
    k_shift_soliton: float = 0.0,
) -> Path:
    """
    Run Maxwell and GNLSE Kerr/resolution discrimination variants in one pool.

    Parameters
    ----------
    t0_fs : float
        Soliton duration parameter ``T0`` [fs].
    amp_scale : float
        Intensity scaling factor ``a`` [-] (soliton order ``N = sqrt(a)``).
    dx_nm : float
        Longitudinal grid cell size ``dx`` [nm].
    courant : float
        3D Courant number [-].
    tag : str
        Output tag used in ``<out_dir>/kerr_<tag>.json``.
    out_dir : Path
        Output directory for the JSON file.
    with_raman : bool, optional
        Whether to include Raman runs ``M1``, ``Gmap_mx``, and ``Gmap_mx_q``.
        Default ``False``.
    workers : int, optional
        Process pool worker count [-]. Default ``8``.
    k_shift_soliton : float, optional
        Launch wavenumber shift in units of the soliton wavenumber
        ``gamma * I0 / 2`` [-]; 0 is the linear spectral launch. Default ``0``.

    Returns
    -------
    Path
        Path to the written JSON file.
    """
    t_start = time.perf_counter()
    t0_f = float(t0_fs)
    a_scale = float(amp_scale)
    dx_f = float(dx_nm)
    courant_f = float(courant)

    base_params = r.compute_derived_parameters(
        {
            **SPECS,
            "T0_s": t0_f * 1.0e-15,
            "dx_m": dx_f * 1.0e-9,
            "courant": courant_f,
        }
    )
    params = dict(base_params)
    params["I0_w_m2"] = float(params["I0_w_m2"]) * a_scale
    params["E0_v_m"] = float(params["E0_v_m"]) * float(np.sqrt(a_scale))
    # Nonlinear (soliton) launch: k_m = k_d(w_m) + ks * gamma * I0 / 2
    params["launch_k_shift_rad_m"] = (
        float(k_shift_soliton) * float(params["gamma_w_m"]) * params["I0_w_m2"] / 2.0
    )

    derived, p_disc = compute_kerr_derived(params)
    c5_disc = float(derived["c5_disc"])

    params_fine = dict(params)
    params_fine["N_T"] = 2 * int(params["N_T"])
    params_fine["dT_s"] = float(params["T_w_s"]) / float(params_fine["N_T"])
    dz_fine = 0.5 * float(params["dz_gnlse_m"])

    maxwell_jobs: list[tuple[str, float, str]] = [("M0", 0.0, "zero")]
    if with_raman:
        maxwell_jobs.append(("M1", FR, "steady"))

    gnlse_jobs: list[tuple[str, dict, dict]] = [
        ("G0", params, {"nonlinear_prefactor": "shock"}),
        ("G0_ss0", params, {"self_steepening": False, "nonlinear_prefactor": "shock"}),
        ("G0_mx", params, {"nonlinear_prefactor": "maxwell_1d"}),
        (
            "G0_mxd",
            params,
            {"nonlinear_prefactor": "maxwell_1d", "prefactor_override": p_disc},
        ),
        (
            "G0_mx_q",
            params,
            {"nonlinear_prefactor": "maxwell_1d", "quintic_c5_m2_w": c5_disc},
        ),
        (
            "G0_mx_fine",
            params_fine,
            {"nonlinear_prefactor": "maxwell_1d", "dz": dz_fine},
        ),
    ]
    if with_raman:
        c5_raman = c5_disc * ((1.0 - FR) ** 2) / GSCALE
        gnlse_jobs.extend(
            [
                (
                    "Gmap_mx",
                    params,
                    {
                        "f_r": FEFF,
                        "gamma_scale": GSCALE,
                        "nonlinear_prefactor": "maxwell_1d",
                    },
                ),
                (
                    "Gmap_mx_q",
                    params,
                    {
                        "f_r": FEFF,
                        "gamma_scale": GSCALE,
                        "nonlinear_prefactor": "maxwell_1d",
                        "quintic_c5_m2_w": c5_raman,
                    },
                ),
            ]
        )

    maxwell_out: dict[str, dict] = {}
    gnlse_out: dict[str, dict] = {}
    pass_df_summary: dict[str, list[float]] = {}
    pass_ipk_summary: dict[str, list[float]] = {}
    timings_s: dict[str, float] = {}

    with ProcessPoolExecutor(
        max_workers=int(workers), initializer=_init_worker
    ) as pool:
        pending = set()
        for m_name, f_r, r_init in maxwell_jobs:
            pending.add(pool.submit(_run_maxwell_job, params, m_name, f_r, r_init))
        for g_name, g_params, g_kwargs in gnlse_jobs:
            pending.add(pool.submit(_run_gnlse_job, g_params, g_name, **g_kwargs))

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                kind, name, data = fut.result()
                df_list = data["pass_df_thz"]
                ipk_list = data["pass_i_peak_w_m2"]
                wt = data["wall_time_s"]
                pass_df_summary[name] = df_list
                pass_ipk_summary[name] = ipk_list
                timings_s[name] = wt
                print(
                    f"T0={t0_f:g} {name}: final {df_list[-1]:+.5f} THz ({wt:.1f} s)",
                    flush=True,
                )
                if kind == "maxwell":
                    maxwell_out[name] = data
                elif kind == "gnlse":
                    gnlse_out[name] = data

    m0_ipk = maxwell_out["M0"]["pass_i_peak_w_m2"]
    m0_df = maxwell_out["M0"]["pass_df_thz"]
    peak_rel: dict[str, list[float]] = {}
    dfc_thz: dict[str, list[float]] = {}
    for g_name, g_data in gnlse_out.items():
        g_ipk = g_data["pass_i_peak_w_m2"]
        g_df = g_data["pass_df_thz"]
        peak_rel[g_name] = [float(m_v / g_v - 1.0) for m_v, g_v in zip(m0_ipk, g_ipk)]
        dfc_thz[g_name] = [float(m_v - g_v) for m_v, g_v in zip(m0_df, g_df)]

    compare: dict[str, object] = {
        "peak_rel": peak_rel,
        "dfc_thz": dfc_thz,
    }
    if with_raman:
        y = np.asarray(maxwell_out["M1"]["pass_df_thz"], dtype=float) - np.asarray(
            m0_df, dtype=float
        )
        x_mx = np.asarray(
            gnlse_out["Gmap_mx"]["pass_df_thz"], dtype=float
        ) - np.asarray(gnlse_out["G0_mx"]["pass_df_thz"], dtype=float)
        x_mx_q = np.asarray(
            gnlse_out["Gmap_mx_q"]["pass_df_thz"], dtype=float
        ) - np.asarray(gnlse_out["G0_mx_q"]["pass_df_thz"], dtype=float)
        compare["s_mx"] = float(np.sum(x_mx * y) / np.sum(x_mx * x_mx))
        compare["s_mx_q"] = float(np.sum(x_mx_q * y) / np.sum(x_mx_q * x_mx_q))

    timings_s["total_wall_s"] = float(time.perf_counter() - t_start)

    chi3_e0_sq = float(params["chi3_m2_v2"]) * (float(params["E0_v_m"]) ** 2)
    params_subset = {
        "t0_fs": t0_f,
        "amp_scale": a_scale,
        "dx_nm": dx_f,
        "courant": courant_f,
        "k_shift_soliton": float(k_shift_soliton),
        "launch_k_shift_rad_m": float(params["launch_k_shift_rad_m"]),
        "dt_s": float(params["dt_s"]),
        "Nz": int(params["Nz"]),
        "n_passes": int(params["n_passes"]),
        "L_dom_m": float(params["L_dom_m"]),
        "I0": float(params["I0_w_m2"]),
        "I0_w_m2": float(params["I0_w_m2"]),
        "E0": float(params["E0_v_m"]),
        "E0_v_m": float(params["E0_v_m"]),
        "gamma": float(params["gamma_w_m"]),
        "gamma_w_m": float(params["gamma_w_m"]),
        "chi3*E0**2": chi3_e0_sq,
        "chi3_E0_sq": chi3_e0_sq,
        "beta2_rel_diff_vs_cont": float(params["beta2_rel_diff_vs_cont"]),
        "cells_per_wavelength_in_medium": float(
            params["cells_per_wavelength_in_medium"]
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"kerr_{tag}.json"
    payload = {
        "tag": str(tag),
        "with_raman": bool(with_raman),
        "specs": SPECS,
        "f_R": FR,
        "f_R_eff": FEFF,
        "gamma_scale": GSCALE,
        "params": params_subset,
        "derived": derived,
        "maxwell": maxwell_out,
        "gnlse": gnlse_out,
        "compare": compare,
        "pass_df_thz": pass_df_summary,
        "pass_i_peak_w_m2": pass_ipk_summary,
        "timings_s": timings_s,
    }
    out_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    """CLI entry point for the Kerr and resolution discrimination check."""
    parser = argparse.ArgumentParser(
        description="Kerr and resolution discrimination driver (Maxwell vs GNLSE variants)."
    )
    parser.add_argument(
        "--t0-fs",
        type=float,
        default=15.0,
        help="Pulse duration T0 in fs (default: 15.0).",
    )
    parser.add_argument(
        "--amp-scale",
        type=float,
        default=1.0,
        help="Intensity scaling factor a (N = sqrt(a), default: 1.0).",
    )
    parser.add_argument(
        "--dx-nm",
        type=float,
        default=25.0,
        help="Longitudinal grid spacing dx in nm (default: 25.0).",
    )
    parser.add_argument(
        "--courant",
        type=float,
        default=0.9,
        help="3D CFL Courant factor (default: 0.9).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Output tag for <out>/kerr_<tag>.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("mapping_out"),
        help="Output directory for kerr_<tag>.json (default: mapping_out).",
    )
    parser.add_argument(
        "--with-raman",
        action="store_true",
        help="Also run M1 (steady Raman), Gmap_mx, and Gmap_mx_q.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker processes in the shared pool (default: 8).",
    )
    parser.add_argument(
        "--k-shift-soliton",
        type=float,
        default=0.0,
        help="Launch k shift in units of gamma*I0/2 (0 = linear launch).",
    )
    args = parser.parse_args()
    tag = (
        args.tag
        if args.tag is not None
        else f"T0_{args.t0_fs:g}fs_a{args.amp_scale:g}_dx{args.dx_nm:g}nm_c{args.courant:g}"
    )
    run_kerr_check(
        t0_fs=args.t0_fs,
        amp_scale=args.amp_scale,
        dx_nm=args.dx_nm,
        courant=args.courant,
        tag=tag,
        out_dir=args.out,
        with_raman=args.with_raman,
        workers=args.workers,
        k_shift_soliton=args.k_shift_soliton,
    )


if __name__ == "__main__":
    main()
