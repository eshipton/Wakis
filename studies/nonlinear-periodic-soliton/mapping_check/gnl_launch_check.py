# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
GNLSE-consistent ("nonlinear-ridge") Maxwell launch (``gnl1``) and fixed-point
Maxwell eigen-launch (``eig``) comparison driver.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_STUDY_DIR = os.path.dirname(_THIS_DIR)
if _STUDY_DIR not in sys.path:
    sys.path.insert(0, _STUDY_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import run_periodic_soliton as r
from kerr_check import (
    FEFF,
    FR,
    GSCALE,
    SPECS,
    _compute_pass1_window_diagnostics,
    _init_worker,
    compute_kerr_derived,
)
from scipy.fft import fft, fftfreq, ifft

from wakis.dispersive import Lorentz
from wakis.nonlinear import KerrMaterial


def _fft_spectral_centroid_omega(
    A: np.ndarray,
    Omega_fft: np.ndarray,
) -> float:
    """
    Compute the power-weighted mean of ``Omega`` [rad/s] of ``|Atil|^2`` on the FFT grid.

    On the FFT grid ``Omega_fft = 2 * pi * fftfreq(N_T, d=dT)``,
    ``|Atil(Omega_k)|^2 = (N_T * dT)^2 * |ifft(A)[k]|^2``.

    Parameters
    ----------
    A : ndarray of complex
        Complex temporal envelope ``A(T)`` [W^(1/2)/m] of length ``N_T``.
    Omega_fft : ndarray of float
        Unshifted FFT angular frequency grid ``2 * pi * fftfreq(N_T, d=dT)`` [rad/s].

    Returns
    -------
    float
        Power-weighted mean angular frequency offset ``Omega_c`` [rad/s].
    """
    p_spec = np.abs(ifft(np.asarray(A, dtype=complex))) ** 2
    return float(np.sum(Omega_fft * p_spec) / np.sum(p_spec))


def _run_maxwell_launch_job(
    params: dict,
    modes: dict[str, np.ndarray],
    A0: np.ndarray,
    launch_name: str,
    run_name: str,
    f_r: float,
    raman_init: str,
) -> tuple[str, str, str, dict]:
    """
    Execute one spectral-launch Maxwell pass study with ``launch_mode_override``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    modes : dict of str to ndarray
        Precomputed periodic-box launch modes ``(k_m, w_m, a_m, vg_m)``.
    A0 : ndarray of complex
        Launch envelope ``A(0, T)`` [W^(1/2)/m] on the GNLSE ``T`` grid.
    launch_name : str
        Launch identifier (e.g. ``'gnl1'`` or ``'eig'``).
    run_name : str
        Run identifier (``'M0'`` or ``'M1'``).
    f_r : float
        Raman fraction [-].
    raman_init : {'zero', 'steady'}
        Raman state initialization mode.

    Returns
    -------
    launch_name : str
        Launch identifier.
    kind : str
        ``'maxwell'``.
    run_name : str
        Run identifier.
    payload : dict
        Serializable dictionary of Maxwell pass and pass-1 diagnostics.
    """
    p_run = {**params, "launch_mode_override": modes}
    res = r.run_maxwell_pass_study(
        p_run,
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
    L = float(params["L_dom_m"])
    a_pass1 = r.maxwell_envelope_on_gnlse_grid(
        res["pass1_window_E_v_m"],
        res["pass1_window_t_s"],
        params,
        L,
    )
    _, align_info = r.align_envelope(A0, a_pass1)

    pass_ipk = [float(x) for x in res["pass_i_peak_w_m2"]]
    out = {
        "f_R": float(f_r),
        "raman_init": str(res["raman_init"]),
        "launch": str(res["launch"]),
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_fc_hz": [float(x) for x in res["pass_fc_hz"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": pass_ipk,
        "pass1_i_peak_w_m2": float(pass_ipk[0]),
        "i_peak_bandlimited": float(win_diag["i_peak_bandlimited"]),
        "th_fraction": float(win_diag["th_fraction"]),
        "th_centroid_hz": float(win_diag["th_centroid_hz"]),
        "low_fraction": float(win_diag["low_fraction"]),
        "pass1_residual_vs_input": float(align_info["residual"]),
        "pass1_shift_s_vs_input": float(align_info["shift_s"]),
        "pass1_phase_rad_vs_input": float(align_info["phase_rad"]),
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
    return launch_name, "maxwell", run_name, out


def _run_gnlse_launch_job(
    params: dict,
    A0: np.ndarray,
    launch_name: str,
    run_name: str,
    f_r: float = 0.0,
    gamma_scale: float = 1.0,
    nonlinear_prefactor: str = "maxwell_1d",
    quintic_c5_m2_w: float = 0.0,
) -> tuple[str, str, str, dict]:
    """
    Execute a GNLSE reference run seeded with ``A0_override = A0``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    A0 : ndarray of complex
        Initial envelope ``A(0, T)`` [W^(1/2)/m] on the GNLSE ``T`` grid.
    launch_name : str
        Launch identifier (e.g. ``'gnl1'`` or ``'eig'``).
    run_name : str
        Run identifier (``'G0_mx'``, ``'G0_mx_q'``, ``'Gmap_mx'``, ``'Gmap_mx_q'``).
    f_r : float, optional
        GNLSE Raman fraction [-]. Default ``0.0``.
    gamma_scale : float, optional
        Multiplier applied to ``params['gamma_w_m']`` [-]. Default ``1.0``.
    nonlinear_prefactor : {'shock', 'maxwell_1d'}, optional
        Spectral nonlinear prefactor mode. Default ``'maxwell_1d'``.
    quintic_c5_m2_w : float, optional
        Cascaded third-harmonic quintic coefficient ``c_5`` [m^2/W]. Default ``0.0``.

    Returns
    -------
    launch_name : str
        Launch identifier.
    kind : str
        ``'gnlse'``.
    run_name : str
        Run identifier.
    payload : dict
        Serializable dictionary of GNLSE pass diagnostics.
    """
    gamma_override = float(gamma_scale) * float(params["gamma_w_m"])
    res = r.solve_gnlse(
        params,
        f_R=f_r,
        raman_envelope_weight=1.0,
        self_steepening=True,
        gamma_override=gamma_override,
        nonlinear_prefactor=nonlinear_prefactor,
        quintic_c5_m2_w=quintic_c5_m2_w,
        A0_override=A0,
        record_every_step=False,
    )
    out = {
        "f_R": float(f_r),
        "gamma_scale": float(gamma_scale),
        "raman_envelope_weight": 1.0,
        "self_steepening": True,
        "nonlinear_prefactor": str(nonlinear_prefactor),
        "quintic_c5_m2_w": float(quintic_c5_m2_w),
        "N_T": int(res["N_T"]),
        "dz_m": float(res["dz_m"]),
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_fc_hz": [float(x) for x in res["pass_fc_hz"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
        "wall_time_s": float(res["wall_time_s"]),
    }
    return launch_name, "gnlse", run_name, out


def _submit_launch_eval_jobs(
    pool: ProcessPoolExecutor,
    params: dict,
    launch_name: str,
    modes: dict[str, np.ndarray],
    A0: np.ndarray,
    c5: float,
) -> set:
    """Submit the 6 Maxwell and GNLSE evaluation jobs for a single launch."""
    c5_raman = float(c5) * ((1.0 - FR) ** 2) / GSCALE
    futs = set()
    futs.add(
        pool.submit(
            _run_maxwell_launch_job,
            params,
            modes,
            A0,
            launch_name,
            "M0",
            0.0,
            "zero",
        )
    )
    futs.add(
        pool.submit(
            _run_maxwell_launch_job,
            params,
            modes,
            A0,
            launch_name,
            "M1",
            FR,
            "steady",
        )
    )
    futs.add(
        pool.submit(
            _run_gnlse_launch_job,
            params,
            A0,
            launch_name,
            "G0_mx",
            0.0,
            1.0,
            "maxwell_1d",
            0.0,
        )
    )
    futs.add(
        pool.submit(
            _run_gnlse_launch_job,
            params,
            A0,
            launch_name,
            "G0_mx_q",
            0.0,
            1.0,
            "maxwell_1d",
            float(c5),
        )
    )
    futs.add(
        pool.submit(
            _run_gnlse_launch_job,
            params,
            A0,
            launch_name,
            "Gmap_mx",
            FEFF,
            GSCALE,
            "maxwell_1d",
            0.0,
        )
    )
    futs.add(
        pool.submit(
            _run_gnlse_launch_job,
            params,
            A0,
            launch_name,
            "Gmap_mx_q",
            FEFF,
            GSCALE,
            "maxwell_1d",
            c5_raman,
        )
    )
    return futs


def _build_launch_block(
    launch_name: str,
    params: dict,
    modes: dict[str, np.ndarray],
    lin_modes: dict[str, np.ndarray],
    psi_at_0_rad: float,
    iter_history: list[dict] | None,
    maxwell_out: dict[str, dict],
    gnlse_out: dict[str, dict],
    timings_s: dict[str, float],
) -> dict:
    """Assemble the JSON summary block and comparison metrics for one launch."""
    w0 = float(params["omega0_rad_s"])
    b1 = float(params["beta1_s_m"])
    L = float(params["L_dom_m"])
    gamma = float(params["gamma_w_m"])
    I0 = float(params["I0_w_m2"])
    dw_box = 2.0 * np.pi / (b1 * L)

    idx_near = int(np.argmin(np.abs(modes["w_m"] - w0)))
    k_near = float(modes["k_m"][idx_near])
    w_near = float(modes["w_m"][idx_near])
    idx_lin = int(np.argmin(np.abs(lin_modes["k_m"] - k_near)))
    w_lin_near = float(lin_modes["w_m"][idx_lin])
    dw_near_rad_s = float(w_near - w_lin_near)
    dw_near_dw_box = float(dw_near_rad_s / dw_box)

    m0 = maxwell_out["M0"]
    m1 = maxwell_out["M1"]
    m0_ipk0 = float(m0["pass_i_peak_w_m2"][0])
    m0_bl = float(m0["i_peak_bandlimited"])
    m0_fc = [float(x) for x in m0["pass_fc_hz"]]

    peak_gap: dict[str, float] = {}
    bl_gap: dict[str, float] = {}
    for g_name in ("G0_mx", "G0_mx_q"):
        g_ipk0 = float(gnlse_out[g_name]["pass_i_peak_w_m2"][0])
        peak_gap[g_name] = float(m0_ipk0 / g_ipk0 - 1.0)
        bl_gap[g_name] = float(m0_bl / g_ipk0 - 1.0)

    dfc_thz: dict[str, list[float]] = {}
    for g_name, g_data in gnlse_out.items():
        dfc_thz[g_name] = [
            float((m_v - g_v) * 1.0e-12)
            for m_v, g_v in zip(m0_fc, g_data["pass_fc_hz"])
        ]

    y = np.asarray(m1["pass_df_thz"], dtype=float) - np.asarray(
        m0["pass_df_thz"], dtype=float
    )
    x_mx = np.asarray(gnlse_out["Gmap_mx"]["pass_df_thz"], dtype=float) - np.asarray(
        gnlse_out["G0_mx"]["pass_df_thz"], dtype=float
    )
    x_mx_q = np.asarray(
        gnlse_out["Gmap_mx_q"]["pass_df_thz"], dtype=float
    ) - np.asarray(gnlse_out["G0_mx_q"]["pass_df_thz"], dtype=float)
    s_mx = float(np.sum(x_mx * y) / np.sum(x_mx * x_mx))
    s_mx_q = float(np.sum(x_mx_q * y) / np.sum(x_mx_q * x_mx_q))

    pass_fc_summary: dict[str, list[float]] = {}
    pass_df_summary: dict[str, list[float]] = {}
    pass_ipk_summary: dict[str, list[float]] = {}
    for r_name, r_data in {**maxwell_out, **gnlse_out}.items():
        pass_fc_summary[r_name] = [float(x) for x in r_data["pass_fc_hz"]]
        pass_df_summary[r_name] = [float(x) for x in r_data["pass_df_thz"]]
        pass_ipk_summary[r_name] = [float(x) for x in r_data["pass_i_peak_w_m2"]]

    compare = {
        "peak_gap": peak_gap,
        "bl_gap": bl_gap,
        "dfc_thz": dfc_thz,
        "s_mx": s_mx,
        "s_mx_q": s_mx_q,
        "pass1_residual_vs_input": float(m0["pass1_residual_vs_input"]),
        "pass_criterion": {
            "s_mx_within_2pct": bool(abs(s_mx - 1.0) <= 0.02),
            "s_mx_q_within_2pct": bool(abs(s_mx_q - 1.0) <= 0.02),
            "both_within_2pct": bool(
                abs(s_mx_q - 1.0) <= 0.02 and abs(s_mx - 1.0) <= 0.02
            ),
        },
    }

    block: dict[str, object] = {
        "launch": str(launch_name),
        "n_modes": len(modes["k_m"]),
        "w_m_minus_w_lin_rad_s": dw_near_rad_s,
        "w_m_minus_w_lin_dw_box": dw_near_dw_box,
        "ridge_psi_at_0_rad": float(psi_at_0_rad),
        "ridge_psi_at_0_over_soliton": float(psi_at_0_rad / (0.5 * gamma * I0 * L)),
        "maxwell": maxwell_out,
        "gnlse": gnlse_out,
        "pass_fc_hz": pass_fc_summary,
        "pass_df_thz": pass_df_summary,
        "pass_i_peak_w_m2": pass_ipk_summary,
        "compare": compare,
        "timings_s": timings_s,
    }
    if iter_history is not None:
        block["iteration_history"] = iter_history
    return block


def run_gnl_launch_check(
    *,
    t0_fs: float = 15.0,
    amp_scale: float = 1.0,
    dx_nm: float = 25.0,
    courant: float = 0.9,
    box_t0_multiple: float = 23.0,
    dx_transverse_nm: float = 1000.0,
    nx_transverse: int = 1,
    nl_ex_edges_only: bool = False,
    energy_gate_tol: float = 3.0e-3,
    launches: list[str] | tuple[str, ...] = ("gnl1", "eig"),
    ridge_model: str = "mx_q",
    n_iter: int = 8,
    mix: float = 0.5,
    power_floor: float = 1.0e-6,
    workers: int = 8,
    tag: str | None = None,
    out_dir: Path = Path("mapping_check/gnl_out"),
) -> tuple[Path, Path]:
    """
    Run the ``gnl1`` and/or ``eig`` launch study and write JSON and NPZ outputs.

    Parameters
    ----------
    t0_fs : float, optional
        Soliton duration parameter ``T0`` [fs]. Default ``15.0``.
    amp_scale : float, optional
        Intensity scaling factor ``a`` [-] (soliton order ``N = sqrt(a)``).
        Default ``1.0``.
    dx_nm : float, optional
        Longitudinal cell size ``dx`` [nm]. Default ``25.0``.
    courant : float, optional
        3D CFL safety factor [-]. Default ``0.9``.
    box_t0_multiple : float, optional
        Periodic box length in units of ``v_g * T0`` [-]. Default ``23.0``.
    dx_transverse_nm : float, optional
        Transverse cell size along x and y [nm]. Default ``1000.0``.
    nx_transverse : int, optional
        Transverse cell count ``Nx = Ny`` [-]. Default ``1``.
    nl_ex_edges_only : bool, optional
        Whether to attach the nonlinear material to ``E_x`` edges only.
        Default ``False``.
    energy_gate_tol : float, optional
        Lossless total energy drift gate [-]. Default ``3.0e-3``.
    launches : sequence of str, optional
        Launches to evaluate (subset of ``('gnl1', 'eig')``).
        Default ``('gnl1', 'eig')``.
    ridge_model : {'mx', 'mx_q'}, optional
        GNLSE ridge model for ``gnl1``. Default ``'mx_q'``.
    n_iter : int, optional
        Fixed-point iteration count for ``eig`` [-]. Default ``8``.
    mix : float, optional
        Relaxation mixing weight in ``(0, 1]`` [-]. Default ``0.5``.
    power_floor : float, optional
        Relative spectral power floor [-] for :func:`ridge_phase_from_pair`.
        Default ``1.0e-6``.
    workers : int, optional
        Worker count (pool uses ``max(1, workers - 1)`` while ``eig`` iterates
        in the main process) [-]. Default ``8``.
    tag : str, optional
        Output file tag for ``gnl_<tag>.json`` and ``gnl_<tag>.npz``.
    out_dir : Path, optional
        Output directory. Default ``Path('mapping_check/gnl_out')``.

    Returns
    -------
    json_path, npz_path : Path
        Paths to the written JSON and NPZ files.
    """
    t_start = time.perf_counter()
    launch_list = [s.strip() for s in launches if s.strip()]
    for lname in launch_list:
        if lname not in ("gnl1", "eig"):
            raise ValueError(f"Unknown launch {lname!r}; expected 'gnl1' and/or 'eig'.")
    if ridge_model not in ("mx", "mx_q"):
        raise ValueError(
            f"Unknown ridge_model={ridge_model!r}; expected 'mx' or 'mx_q'."
        )

    specs = {
        **SPECS,
        "box_t0_multiple": float(box_t0_multiple),
        "dx_transverse_m": float(dx_transverse_nm) * 1.0e-9,
        "Nx": int(nx_transverse),
        "Ny": int(nx_transverse),
        "nl_ex_edges_only": bool(nl_ex_edges_only),
        "energy_gate_tol": float(energy_gate_tol),
    }
    params = r.compute_derived_parameters(
        {
            **specs,
            "T0_s": float(t0_fs) * 1.0e-15,
            "dx_m": float(dx_nm) * 1.0e-9,
            "courant": float(courant),
        }
    )
    a = float(amp_scale)
    params["I0_w_m2"] *= a
    params["E0_v_m"] *= float(np.sqrt(a))
    derived, _ = compute_kerr_derived(params)
    c5 = float(derived["c5_disc"])

    ridge_kwargs: dict[str, object] = {"nonlinear_prefactor": "maxwell_1d"}
    if ridge_model == "mx_q":
        ridge_kwargs["quintic_c5_m2_w"] = c5

    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    Omega_fft = 2.0 * np.pi * fftfreq(N_T, d=dT)
    T0 = float(params["T0_s"])
    dt = float(params["dt_s"])
    I0 = float(params["I0_w_m2"])
    gamma = float(params["gamma_w_m"])
    L = float(params["L_dom_m"])

    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=0.0,
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )
    lin_modes = r.spectral_launch_modes(params, mat)

    sech_A0 = np.sqrt(I0) / np.cosh(T / T0) + 0.0j
    sech_energy = float(np.sum(np.abs(sech_A0) ** 2))

    t0_gnl1 = time.perf_counter()
    gnl1_res = r.gnlse_nonlinear_launch_modes(
        params,
        sech_A0,
        gnlse_kwargs=ridge_kwargs,
        power_floor=float(power_floor),
    )
    gnl1_build_s = float(time.perf_counter() - t0_gnl1)
    modes_gnl1 = {k: gnl1_res[k] for k in ("k_m", "w_m", "a_m", "vg_m")}
    Omega_ridge = np.asarray(gnl1_res["ridge"]["Omega_rad_s"], dtype=float)
    psi_gnl1 = np.asarray(gnl1_res["ridge"]["psi_rad"], dtype=float)
    psi0_gnl1 = float(gnl1_res["ridge"]["psi_at_0_rad"])
    print(
        f"[gnl1 ridge ({ridge_model})] n_modes={len(modes_gnl1['k_m'])} "
        f"psi_at_0={psi0_gnl1:.5f} rad "
        f"({psi0_gnl1 / (0.5 * gamma * I0 * L):.4f} * gamma*I0*L/2) "
        f"({gnl1_build_s:.2f} s)",
        flush=True,
    )

    pool_workers = (
        max(1, int(workers) - 1) if "eig" in launch_list else max(1, int(workers))
    )
    maxwell_by_launch: dict[str, dict[str, dict]] = {lname: {} for lname in launch_list}
    gnlse_by_launch: dict[str, dict[str, dict]] = {lname: {} for lname in launch_list}
    timings_by_launch: dict[str, dict[str, float]] = {
        lname: {} for lname in launch_list
    }
    modes_by_launch: dict[str, dict[str, np.ndarray]] = {}
    a0_by_launch: dict[str, np.ndarray] = {}
    psi_by_launch: dict[str, np.ndarray] = {}
    psi0_by_launch: dict[str, float] = {}
    iter_hist_by_launch: dict[str, list[dict] | None] = {}

    if "gnl1" in launch_list:
        modes_by_launch["gnl1"] = modes_gnl1
        a0_by_launch["gnl1"] = sech_A0.copy()
        psi_by_launch["gnl1"] = psi_gnl1.copy()
        psi0_by_launch["gnl1"] = psi0_gnl1
        iter_hist_by_launch["gnl1"] = None
        timings_by_launch["gnl1"]["launch_build_s"] = gnl1_build_s

    with ProcessPoolExecutor(
        max_workers=pool_workers, initializer=_init_worker
    ) as pool:
        pending = set()
        if "gnl1" in launch_list:
            pending |= _submit_launch_eval_jobs(
                pool, params, "gnl1", modes_gnl1, sech_A0, c5
            )

        if "eig" in launch_list:
            t0_eig = time.perf_counter()
            A_in = sech_A0.copy()
            psi = psi_gnl1.copy()
            p1 = dict(params)
            p1["n_passes"] = 1
            p1["total_steps"] = round(1.65 * float(params["steps_per_pass"])) + round(
                4.0 * T0 / dt
            )
            W_sg = min(0.45 * T_w, 12.0 * T0)
            sg_win = np.exp(-((T / W_sg) ** 20))
            mix_f = float(mix)
            iter_history: list[dict] = []

            for j in range(int(n_iter)):
                modes_j = r.modes_from_ridge(params, mat, A_in, Omega_ridge, psi)
                res_j = r.run_maxwell_pass_study(
                    {**p1, "launch_mode_override": modes_j},
                    f_R=0.0,
                    launch="spectral",
                )
                A_out = r.maxwell_envelope_on_gnlse_grid(
                    res_j["pass1_window_E_v_m"],
                    res_j["pass1_window_t_s"],
                    params,
                    L,
                )
                # Band-limit to |Omega| < 0.8 w0 (GNLSE dealias band): drop the 3 w0 harmonic
                A_out = fft(
                    ifft(A_out)
                    * (np.abs(Omega_fft) < 0.8 * float(params["omega0_rad_s"]))
                )
                rm = r.ridge_phase_from_pair(
                    params,
                    A_in,
                    A_out,
                    psi_ref=psi,
                    power_floor=float(power_floor),
                )
                A_al, info = r.align_envelope(A_in, A_out)

                peak_ratio = float(
                    np.max(np.abs(A_out) ** 2) / np.max(np.abs(A_in) ** 2)
                )
                energy_ratio = float(
                    np.sum(np.abs(A_out) ** 2) / np.sum(np.abs(A_in) ** 2)
                )
                psi_0_ratio = float(rm["psi_at_0_rad"] / (0.5 * gamma * I0 * L))
                df_centroid_hz = float(
                    (
                        _fft_spectral_centroid_omega(A_out, Omega_fft)
                        - _fft_spectral_centroid_omega(A_in, Omega_fft)
                    )
                    / (2.0 * np.pi)
                )
                rec = {
                    "iter": int(j),
                    "residual": float(info["residual"]),
                    "shift_s": float(info["shift_s"]),
                    "phase_rad": float(info["phase_rad"]),
                    "peak_ratio": peak_ratio,
                    "energy_ratio": energy_ratio,
                    "psi_at_0_rad": float(rm["psi_at_0_rad"]),
                    "psi_at_0_over_soliton": psi_0_ratio,
                    "centroid_offset_hz": df_centroid_hz,
                    "wall_time_s": float(res_j["wall_time_s"]),
                }
                iter_history.append(rec)
                print(
                    f"[eig iter {j + 1}/{int(n_iter)}] "
                    f"residual={info['residual']:.4e} "
                    f"shift_fs={info['shift_s'] * 1.0e15:+.3f} "
                    f"peak_ratio={peak_ratio:.5f} "
                    f"energy_ratio={energy_ratio:.5f} "
                    f"psi0/(gI0L/2)={psi_0_ratio:.4f} "
                    f"df_hz={df_centroid_hz:+.3e} "
                    f"({res_j['wall_time_s']:.1f} s)",
                    flush=True,
                )

                A_new = (1.0 - mix_f) * A_in + mix_f * A_al
                A_new = A_new * sg_win
                omega_c = _fft_spectral_centroid_omega(A_new, Omega_fft)
                A_new = A_new * np.exp(1j * omega_c * T)
                A_new = A_new * np.sqrt(sech_energy / float(np.sum(np.abs(A_new) ** 2)))
                psi_new = (1.0 - mix_f) * psi + mix_f * rm["psi_rad"]
                A_in, psi = A_new, psi_new

            modes_eig = r.modes_from_ridge(params, mat, A_in, Omega_ridge, psi)
            eig_build_s = float(time.perf_counter() - t0_eig)
            i0 = int(np.argmin(np.abs(Omega_ridge)))
            psi0_eig = float(psi[i0])

            modes_by_launch["eig"] = modes_eig
            a0_by_launch["eig"] = A_in.copy()
            psi_by_launch["eig"] = psi.copy()
            psi0_by_launch["eig"] = psi0_eig
            iter_hist_by_launch["eig"] = iter_history
            timings_by_launch["eig"]["launch_build_s"] = eig_build_s

            pending |= _submit_launch_eval_jobs(
                pool, params, "eig", modes_eig, A_in, c5
            )

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                lname, kind, rname, data = fut.result()
                df_list = data["pass_df_thz"]
                wt = data["wall_time_s"]
                timings_by_launch[lname][rname] = wt
                print(
                    f"[{lname} {rname}] final {df_list[-1]:+.5f} THz ({wt:.1f} s)",
                    flush=True,
                )
                if kind == "maxwell":
                    maxwell_by_launch[lname][rname] = data
                else:
                    gnlse_by_launch[lname][rname] = data

    launches_out: dict[str, dict] = {}
    for lname in launch_list:
        launches_out[lname] = _build_launch_block(
            launch_name=lname,
            params=params,
            modes=modes_by_launch[lname],
            lin_modes=lin_modes,
            psi_at_0_rad=psi0_by_launch[lname],
            iter_history=iter_hist_by_launch[lname],
            maxwell_out=maxwell_by_launch[lname],
            gnlse_out=gnlse_by_launch[lname],
            timings_s=timings_by_launch[lname],
        )

    total_wall_s = float(time.perf_counter() - t_start)
    chi3_e0_sq = float(params["chi3_m2_v2"]) * (float(params["E0_v_m"]) ** 2)
    params_subset = {
        "t0_fs": float(t0_fs),
        "dx_nm": float(dx_nm),
        "courant": float(courant),
        "box_t0_multiple": float(box_t0_multiple),
        "dx_transverse_nm": float(dx_transverse_nm),
        "nx_transverse": int(nx_transverse),
        "nl_ex_edges_only": bool(nl_ex_edges_only),
        "energy_gate_tol": float(energy_gate_tol),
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
        "beta1_s_m": float(params["beta1_s_m"]),
        "beta2_s2_m": float(params["beta2_s2_m"]),
        "beta2_rel_diff_vs_cont": float(params["beta2_rel_diff_vs_cont"]),
        "cells_per_wavelength_in_medium": float(
            params["cells_per_wavelength_in_medium"]
        ),
    }

    eff_tag = (
        tag
        if tag is not None
        else f"T0_{float(t0_fs):g}fs_dx{float(dx_nm):g}nm_c{float(courant):g}"
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"gnl_{eff_tag}.json"
    npz_path = out_dir / f"gnl_{eff_tag}.npz"

    payload = {
        "tag": str(eff_tag),
        "amp_scale": a,
        "launches_requested": launch_list,
        "ridge_model": str(ridge_model),
        "n_iter": int(n_iter),
        "mix": float(mix),
        "eig_bandlimit_frac_omega0": 0.8,
        "power_floor": float(power_floor),
        "specs": specs,
        "f_R": FR,
        "f_R_eff": FEFF,
        "gamma_scale": GSCALE,
        "params": params_subset,
        "derived": derived,
        "launches": launches_out,
        "timings_s": {
            **{lname: timings_by_launch[lname] for lname in launch_list},
            "total_wall_s": total_wall_s,
        },
    }
    json_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")

    npz_dict: dict[str, np.ndarray] = {
        "T": T,
        "T_s": T,
        "Omega": Omega_ridge,
        "Omega_rad_s": Omega_ridge,
    }
    for lname in launch_list:
        a0_arr = a0_by_launch[lname]
        psi_arr = psi_by_launch[lname]
        npz_dict[f"A0_{lname}_real"] = np.asarray(a0_arr.real, dtype=float)
        npz_dict[f"A0_{lname}_imag"] = np.asarray(a0_arr.imag, dtype=float)
        npz_dict[f"A0_{lname}"] = a0_arr
        npz_dict[f"Omega_{lname}"] = Omega_ridge
        npz_dict[f"Omega_{lname}_rad_s"] = Omega_ridge
        npz_dict[f"psi_{lname}"] = psi_arr
        npz_dict[f"psi_{lname}_rad"] = psi_arr
    np.savez(npz_path, **npz_dict)
    return json_path, npz_path


def main() -> None:
    """CLI entry point for the GNLSE-consistent and fixed-point launch driver."""
    parser = argparse.ArgumentParser(
        description=(
            "GNLSE-consistent ('nonlinear-ridge') Maxwell launch (gnl1) and "
            "fixed-point Maxwell eigen-launch (eig) comparison driver."
        )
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
        "--box-t0-multiple",
        type=float,
        default=23.0,
        help="Periodic box length in units of vg * T0 (default: 23.0).",
    )
    parser.add_argument(
        "--dx-transverse-nm",
        type=float,
        default=1000.0,
        help="Transverse grid spacing along x and y in nm (default: 1000.0).",
    )
    parser.add_argument(
        "--nx-transverse",
        type=int,
        default=1,
        help="Transverse cell count Nx = Ny (default: 1).",
    )
    parser.add_argument(
        "--nl-ex-edges-only",
        action="store_true",
        help="Attach nonlinear material to E_x edges only.",
    )
    parser.add_argument(
        "--energy-gate-tol",
        type=float,
        default=3.0e-3,
        help="Lossless total energy drift gate (default: 3e-3).",
    )
    parser.add_argument(
        "--launches",
        type=str,
        default="gnl1,eig",
        help="Comma-separated launches to evaluate (default: 'gnl1,eig').",
    )
    parser.add_argument(
        "--ridge-model",
        type=str,
        choices=("mx", "mx_q"),
        default="mx_q",
        help="GNLSE ridge model for gnl1 (default: mx_q).",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=8,
        help="Fixed-point iteration count for eig (default: 8).",
    )
    parser.add_argument(
        "--mix",
        type=float,
        default=0.5,
        help="Relaxation mixing weight for eig updates (default: 0.5).",
    )
    parser.add_argument(
        "--power-floor",
        type=float,
        default=1.0e-6,
        help="Relative spectral power floor for ridge extraction (default: 1e-6).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Total worker budget (pool uses workers - 1 during eig, default: 8).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Output tag for gnl_<tag>.json and gnl_<tag>.npz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("mapping_check/gnl_out"),
        help="Output directory (default: mapping_check/gnl_out).",
    )
    args = parser.parse_args()
    launches = [s.strip() for s in args.launches.split(",") if s.strip()]
    run_gnl_launch_check(
        t0_fs=args.t0_fs,
        amp_scale=args.amp_scale,
        dx_nm=args.dx_nm,
        courant=args.courant,
        box_t0_multiple=args.box_t0_multiple,
        dx_transverse_nm=args.dx_transverse_nm,
        nx_transverse=args.nx_transverse,
        nl_ex_edges_only=args.nl_ex_edges_only,
        energy_gate_tol=args.energy_gate_tol,
        launches=launches,
        ridge_model=args.ridge_model,
        n_iter=args.n_iter,
        mix=args.mix,
        power_floor=args.power_floor,
        workers=args.workers,
        tag=args.tag,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
