# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Driver comparing the 1D field-resolved forward Maxwell equation (FME) model
``U0`` / ``U1`` against 3D FIT Maxwell (``M0`` / ``M1`` from ``gnl_<tag>.json``)
and GNLSE variants (``G0_mx``, ``G0_mx_q``, ``Gmap_mx``, ``Gmap_mx_q``,
``G0_std``, ``G0_ss0``) from a shared initial envelope ``A_0``.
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
from fwd_field import (
    coupling_log_slope,
    gnlse_t_centroid,
    maxwell_style_pass_analysis,
    solve_fwd_field,
)
from kerr_check import (
    FEFF,
    FR,
    GSCALE,
    SPECS,
    _init_worker,
    compute_kerr_derived,
)
from scipy.constants import c

from wakis.nonlinear import chi3_to_n2


def _resolve_gnl_paths(gnl_tag: str) -> tuple[Path, Path]:
    """Locate ``gnl_<gnl_tag>.json`` and ``gnl_<gnl_tag>.npz``."""
    candidates = [
        Path("mapping_check/gnl_out"),
        Path(_THIS_DIR) / "gnl_out",
        Path(_STUDY_DIR) / "mapping_check" / "gnl_out",
    ]
    for base in candidates:
        jp = base / f"gnl_{gnl_tag}.json"
        np_path = base / f"gnl_{gnl_tag}.npz"
        if jp.is_file() and np_path.is_file():
            return jp, np_path
    raise FileNotFoundError(
        f"Could not find gnl_{gnl_tag}.json and .npz in mapping_check/gnl_out. The .npz files are not "
        "committed; fetch them with `python tutorials/03_nonlinear_and_time_varying_materials/"
        "03-03_soliton_maxwell_gnlse/tutorial_data.py fetch --dest . --only "
        "studies/nonlinear-periodic-soliton/mapping_check/gnl_out` (from the repository root) or "
        "regenerate them with gnl_launch_check.py."
    )


def _run_fwd_job(
    params: dict,
    A0: np.ndarray,
    coupling: str,
    u_name: str,
    f_r: float,
    coupling_scale: float,
    dz_scale: float,
    f_cut_f0: float,
    n_min_frac: float,
    fc0_hz: float,
    backward_locked: bool = False,
    bl_iters: int = 3,
) -> tuple[str, str, str, dict]:
    """
    Execute one 1D forward-field run (``U0`` or ``U1``) and compute per-pass diagnostics.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    A0 : ndarray of complex
        Initial complex envelope ``A_0(T)`` [W^(1/2)/m].
    coupling : {'yee', 'cont', 'const_n'}
        Nonlinear coupling mode.
    u_name : {'U0', 'U1'}
        Run identifier.
    f_r : float
        Raman fraction [-].
    coupling_scale : float
        Multiplier on ``C(omega)`` [-].
    dz_scale : float
        Multiplier on ``dz_target`` [-].
    f_cut_f0 : float
        High-frequency cutoff in units of ``f_0`` [-].
    n_min_frac : float
        Minimum phase-index fraction [-].
    fc0_hz : float
        Shared reference spectral centroid ``f_c(0)`` [Hz].
    backward_locked : bool, optional
        Whether to enable the locked backward-projected field (BFME).
        Default ``False``.
    bl_iters : int, optional
        Fixed-point iteration count for ``E = F + B(E)`` [-]. Default ``3``.

    Returns
    -------
    kind : str
        ``'fwd'``.
    coupling : str
        Coupling identifier.
    u_name : str
        Run identifier.
    payload : dict
        Serializable dictionary of per-pass and pass-1 diagnostics.
    """
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    L = float(params["L_dom_m"])
    passes = int(params["n_passes"])

    if backward_locked:
        res = solve_fwd_field(
            params,
            A0,
            f_R=f_r,
            n_passes=passes,
            coupling=coupling,
            coupling_scale=coupling_scale,
            f_cut_f0=f_cut_f0,
            n_min_frac=n_min_frac,
            dz_scale=dz_scale,
            backward_locked=True,
            bl_iters=int(bl_iters),
        )
    else:
        res = solve_fwd_field(
            params,
            A0,
            f_R=f_r,
            n_passes=passes,
            coupling=coupling,
            coupling_scale=coupling_scale,
            f_cut_f0=f_cut_f0,
            n_min_frac=n_min_frac,
            dz_scale=dz_scale,
        )

    diag_0 = maxwell_style_pass_analysis(params, res["E0_field"], T, fc0_hz=fc0_hz)
    t_c_0_s = float(diag_0["t_c_s"])

    pass_diags = [
        maxwell_style_pass_analysis(params, e_k, T, fc0_hz=fc0_hz)
        for e_k in res["pass_E"]
    ]
    pass_distances_m = [float((k + 1) * L) for k in range(passes)]
    pass_fc_hz = [float(d["fc_hz"]) for d in pass_diags]
    pass_df_thz = [float((d["fc_hz"] - fc0_hz) * 1.0e-12) for d in pass_diags]
    pass_ipk = [float(d["i_peak_w_m2"]) for d in pass_diags]
    pass_ipk_bl = [float(d["i_peak_bandlimited"]) for d in pass_diags]
    pass_t_c_s = [float(d["t_c_s"]) for d in pass_diags]
    pass_t_c_drift_s = [float(tc - t_c_0_s) for tc in pass_t_c_s]
    pass_t_c_drift_fs = [float((tc - t_c_0_s) * 1.0e15) for tc in pass_t_c_s]

    d1 = pass_diags[0]
    out = {
        "f_R": float(f_r),
        "coupling": str(coupling),
        "coupling_scale": float(coupling_scale),
        "dz_scale": float(dz_scale),
        "f_cut_f0": float(f_cut_f0),
        "n_min_frac": float(n_min_frac),
        "h_m": float(res["h_m"]),
        "steps_per_pass": int(res["steps_per_pass"]),
        "fc_0_hz": float(fc0_hz),
        "t_c_0_s": t_c_0_s,
        "pass_distances_m": pass_distances_m,
        "pass_fc_hz": pass_fc_hz,
        "pass_df_thz": pass_df_thz,
        "pass_i_peak_w_m2": pass_ipk,
        "i_peak": pass_ipk,
        "pass_i_peak_bandlimited": pass_ipk_bl,
        "pass1_i_peak_w_m2": float(pass_ipk[0]),
        "i_peak_bandlimited": float(d1["i_peak_bandlimited"]),
        "i_peak_bl": float(d1["i_peak_bandlimited"]),
        "th_fraction": float(d1["th_fraction"]),
        "th_centroid_hz": float(d1["th_centroid_hz"]),
        "low_fraction": float(d1["low_fraction"]),
        "pass_t_c_s": pass_t_c_s,
        "pass_t_c_drift_s": pass_t_c_drift_s,
        "pass_t_c_drift_fs": pass_t_c_drift_fs,
        "pass_flux_rel": [float(x) for x in res["pass_flux_rel"]],
        "wall_time_s": float(res["wall_time_s"]),
    }
    return "fwd", coupling, u_name, out


def _run_gnlse_fwd_job(
    params: dict,
    A0: np.ndarray,
    g_name: str,
    f_r: float = 0.0,
    gamma_scale: float = 1.0,
    self_steepening: bool = True,
    nonlinear_prefactor: str = "maxwell_1d",
    quintic_c5_m2_w: float = 0.0,
) -> tuple[str, str, str, dict]:
    """
    Execute one GNLSE reference run from ``A0_override = A0`` and record temporal centroids.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    A0 : ndarray of complex
        Initial complex envelope ``A_0(T)`` [W^(1/2)/m].
    g_name : str
        GNLSE run identifier.
    f_r : float, optional
        GNLSE Raman fraction [-]. Default ``0.0``.
    gamma_scale : float, optional
        Multiplier on ``params['gamma_w_m']`` [-]. Default ``1.0``.
    self_steepening : bool, optional
        Whether self-steepening is enabled. Default ``True``.
    nonlinear_prefactor : {'shock', 'maxwell_1d'}, optional
        Spectral nonlinear prefactor mode. Default ``'maxwell_1d'``.
    quintic_c5_m2_w : float, optional
        Cascaded third-harmonic quintic coefficient ``c_5`` [m^2/W]. Default ``0.0``.

    Returns
    -------
    kind : str
        ``'gnlse'``.
    group : str
        ``'gnlse'``.
    g_name : str
        Run identifier.
    payload : dict
        Serializable dictionary of GNLSE pass diagnostics and centroid drifts.
    """
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    passes = int(params["n_passes"])

    t_c_0_s = gnlse_t_centroid(np.abs(A0) ** 2, T)

    gamma_override = float(gamma_scale) * float(params["gamma_w_m"])
    res = r.solve_gnlse(
        params,
        f_R=f_r,
        raman_envelope_weight=1.0,
        self_steepening=self_steepening,
        gamma_override=gamma_override,
        nonlinear_prefactor=nonlinear_prefactor,
        quintic_c5_m2_w=quintic_c5_m2_w,
        A0_override=A0,
        n_passes=passes,
        record_every_step=False,
    )

    pass_t_c_s = [float(gnlse_t_centroid(i_k, T)) for i_k in res["pass_intensities"]]
    pass_t_c_drift_s = [float(tc - t_c_0_s) for tc in pass_t_c_s]
    pass_t_c_drift_fs = [float((tc - t_c_0_s) * 1.0e15) for tc in pass_t_c_s]

    out = {
        "f_R": float(f_r),
        "gamma_scale": float(gamma_scale),
        "raman_envelope_weight": 1.0,
        "self_steepening": bool(self_steepening),
        "nonlinear_prefactor": str(nonlinear_prefactor),
        "quintic_c5_m2_w": float(quintic_c5_m2_w),
        "N_T": int(res["N_T"]),
        "dz_m": float(res["dz_m"]),
        "fc_0_hz": float(res["fc_0_hz"]),
        "t_c_0_s": float(t_c_0_s),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_fc_hz": [float(x) for x in res["pass_fc_hz"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
        "pass_t_c_s": pass_t_c_s,
        "pass_t_c_drift_s": pass_t_c_drift_s,
        "pass_t_c_drift_fs": pass_t_c_drift_fs,
        "wall_time_s": float(res["wall_time_s"]),
    }
    return "gnlse", "gnlse", g_name, out


def _build_coupling_compare(
    coupling: str,
    u_runs_for_cp: dict[str, dict],
    gnlse_out: dict[str, dict],
    maxwell_out: dict[str, dict] | None,
    maxwell_compare_ref: dict | None,
    passes: int,
) -> dict:
    """Assemble the per-coupling comparison block against Maxwell and GNLSE."""
    cmp_block: dict[str, object] = {"coupling": str(coupling)}

    u0 = u_runs_for_cp.get("U0")
    u1 = u_runs_for_cp.get("U1")

    if u0 is not None:
        u0_ipk0 = float(u0["pass_i_peak_w_m2"][0])
        u0_bl = float(u0["i_peak_bandlimited"])
        cmp_block["th_fraction_U0"] = float(u0["th_fraction"])

        if "G0_mx_qb" in gnlse_out:
            g_qb_ipk0 = float(gnlse_out["G0_mx_qb"]["pass_i_peak_w_m2"][0])
            cmp_block["peak_gap_U0_vs_G0_mx_qb"] = float(u0_ipk0 / g_qb_ipk0 - 1.0)
            cmp_block["bl_gap_U0_vs_G0_mx_qb"] = float(u0_bl / g_qb_ipk0 - 1.0)
            cmp_block["dfc_U0_minus_G0_mx_qb_thz"] = [
                float((u_fc - g_fc) * 1.0e-12)
                for u_fc, g_fc in zip(
                    u0["pass_fc_hz"], gnlse_out["G0_mx_qb"]["pass_fc_hz"]
                )
            ]

        if "G0_mx_q" in gnlse_out:
            g_q_ipk0 = float(gnlse_out["G0_mx_q"]["pass_i_peak_w_m2"][0])
            cmp_block["peak_gap_U0_vs_G0_mx_q"] = float(u0_ipk0 / g_q_ipk0 - 1.0)
            cmp_block["bl_gap_U0_vs_G0_mx_q"] = float(u0_bl / g_q_ipk0 - 1.0)
            cmp_block["dfc_U0_minus_G0_mx_q_thz"] = [
                float((u_fc - g_fc) * 1.0e-12)
                for u_fc, g_fc in zip(
                    u0["pass_fc_hz"], gnlse_out["G0_mx_q"]["pass_fc_hz"]
                )
            ]

        if "G0_mx" in gnlse_out:
            g_ipk0 = float(gnlse_out["G0_mx"]["pass_i_peak_w_m2"][0])
            cmp_block["peak_gap_U0_vs_G0_mx"] = float(u0_ipk0 / g_ipk0 - 1.0)
            cmp_block["bl_gap_U0_vs_G0_mx"] = float(u0_bl / g_ipk0 - 1.0)
            cmp_block["dfc_U0_minus_G0_mx_thz"] = [
                float((u_fc - g_fc) * 1.0e-12)
                for u_fc, g_fc in zip(
                    u0["pass_fc_hz"], gnlse_out["G0_mx"]["pass_fc_hz"]
                )
            ]

    if u0 is not None and u1 is not None:
        y_u = np.asarray(u1["pass_df_thz"], dtype=float) - np.asarray(
            u0["pass_df_thz"], dtype=float
        )
        if "Gmap_mx_qb" in gnlse_out and "G0_mx_qb" in gnlse_out:
            x_gqb = np.asarray(
                gnlse_out["Gmap_mx_qb"]["pass_df_thz"], dtype=float
            ) - np.asarray(gnlse_out["G0_mx_qb"]["pass_df_thz"], dtype=float)
            cmp_block["s_U_vs_Gmap_qb"] = float(
                np.sum(x_gqb * y_u) / np.sum(x_gqb * x_gqb)
            )
        if "Gmap_mx_q" in gnlse_out and "G0_mx_q" in gnlse_out:
            x_gq = np.asarray(
                gnlse_out["Gmap_mx_q"]["pass_df_thz"], dtype=float
            ) - np.asarray(gnlse_out["G0_mx_q"]["pass_df_thz"], dtype=float)
            cmp_block["s_U_vs_Gmap_q"] = float(np.sum(x_gq * y_u) / np.sum(x_gq * x_gq))
        if "Gmap_mx" in gnlse_out and "G0_mx" in gnlse_out:
            x_g = np.asarray(
                gnlse_out["Gmap_mx"]["pass_df_thz"], dtype=float
            ) - np.asarray(gnlse_out["G0_mx"]["pass_df_thz"], dtype=float)
            cmp_block["s_U_vs_Gmap"] = float(np.sum(x_g * y_u) / np.sum(x_g * x_g))

    if maxwell_out is not None and "M0" in maxwell_out:
        m0 = maxwell_out["M0"]
        m0_ipk0 = float(m0["pass_i_peak_w_m2"][0])
        m0_bl = float(m0["i_peak_bandlimited"])
        cmp_block["th_fraction_M0"] = float(m0["th_fraction"])
        if u0 is not None:
            u0_ipk0 = float(u0["pass_i_peak_w_m2"][0])
            u0_bl = float(u0["i_peak_bandlimited"])
            cmp_block["peak_gap_M0_vs_U0"] = float(m0_ipk0 / u0_ipk0 - 1.0)
            cmp_block["bl_gap_M0_vs_U0"] = float(m0_bl / u0_bl - 1.0)
            cmp_block["dfc_M0_minus_U0_thz"] = [
                float((m_fc - u_fc) * 1.0e-12)
                for m_fc, u_fc in zip(
                    m0["pass_fc_hz"][:passes], u0["pass_fc_hz"][:passes]
                )
            ]

        if "G0_mx_qb" in gnlse_out:
            g_qb_ipk0 = float(gnlse_out["G0_mx_qb"]["pass_i_peak_w_m2"][0])
            cmp_block["peak_gap_M0_vs_G0_mx_qb"] = float(m0_ipk0 / g_qb_ipk0 - 1.0)
            cmp_block["bl_gap_M0_vs_G0_mx_qb"] = float(m0_bl / g_qb_ipk0 - 1.0)

        if (
            "M1" in maxwell_out
            and "Gmap_mx_qb" in gnlse_out
            and "G0_mx_qb" in gnlse_out
        ):
            m1 = maxwell_out["M1"]
            y_m_qb = np.asarray(m1["pass_df_thz"][:passes], dtype=float) - np.asarray(
                m0["pass_df_thz"][:passes], dtype=float
            )
            x_gqb_m = np.asarray(
                gnlse_out["Gmap_mx_qb"]["pass_df_thz"][:passes], dtype=float
            ) - np.asarray(gnlse_out["G0_mx_qb"]["pass_df_thz"][:passes], dtype=float)
            cmp_block["s_M_vs_Gmap_qb"] = float(
                np.sum(x_gqb_m * y_m_qb) / np.sum(x_gqb_m * x_gqb_m)
            )

        if "M1" in maxwell_out and u0 is not None and u1 is not None:
            m1 = maxwell_out["M1"]
            y_m = np.asarray(m1["pass_df_thz"][:passes], dtype=float) - np.asarray(
                m0["pass_df_thz"][:passes], dtype=float
            )
            x_u = np.asarray(u1["pass_df_thz"][:passes], dtype=float) - np.asarray(
                u0["pass_df_thz"][:passes], dtype=float
            )
            cmp_block["s_M_vs_U"] = float(np.sum(x_u * y_m) / np.sum(x_u * x_u))
            cmp_block["final_ratio_M_vs_U"] = float(y_m[-1] / x_u[-1])

    if maxwell_compare_ref is not None:
        ref_copy = {
            "peak_gap": maxwell_compare_ref["peak_gap"],
            "bl_gap": maxwell_compare_ref["bl_gap"],
            "s_mx": float(maxwell_compare_ref["s_mx"]),
            "s_mx_q": float(maxwell_compare_ref["s_mx_q"]),
        }
        cmp_block["maxwell_vs_gnlse"] = ref_copy
        cmp_block["peak_gap"] = ref_copy["peak_gap"]
        cmp_block["bl_gap"] = ref_copy["bl_gap"]
        cmp_block["s_mx"] = ref_copy["s_mx"]
        cmp_block["s_mx_q"] = ref_copy["s_mx_q"]

        if (
            "peak_gap_U0_vs_G0_mx_q" in cmp_block
            and "bl_gap_U0_vs_G0_mx_q" in cmp_block
        ):
            m_pk_gap_q = float(maxwell_compare_ref["peak_gap"]["G0_mx_q"])
            m_bl_gap_q = float(maxwell_compare_ref["bl_gap"]["G0_mx_q"])
            peak_ok = bool(
                abs(float(cmp_block["peak_gap_U0_vs_G0_mx_q"])) <= abs(m_pk_gap_q)
            )
            bl_ok = bool(
                abs(float(cmp_block["bl_gap_U0_vs_G0_mx_q"])) <= abs(m_bl_gap_q)
            )
            if "s_U_vs_Gmap_q" in cmp_block:
                s_ok = bool(
                    abs(float(cmp_block["s_U_vs_Gmap_q"]) - 1.0)
                    <= abs(float(maxwell_compare_ref["s_mx_q"]) - 1.0)
                )
                all_ok = bool(peak_ok and bl_ok and s_ok)
            else:
                s_ok = None
                all_ok = bool(peak_ok and bl_ok)
            cmp_block["agreement_check"] = {
                "peak_ok": peak_ok,
                "bl_ok": bl_ok,
                "s_ok": s_ok,
                "all_ok": all_ok,
            }

    return cmp_block


def _build_shock_check(
    coupling: str,
    u_runs_for_cp: dict[str, dict],
    gnlse_out: dict[str, dict],
    shock_factor_derived: float,
    cp_log_slope: float,
) -> dict:
    """Assemble the per-coupling last-pass centroid drift and shock-factor linear fit."""
    sc: dict[str, object] = {
        "coupling": str(coupling),
        "coupling_log_slope": float(cp_log_slope),
        "shock_factor_derived": float(shock_factor_derived),
    }
    u0 = u_runs_for_cp.get("U0")
    if u0 is not None:
        sc["drift_U0_fs"] = float(u0["pass_t_c_drift_fs"][-1])
    for g_key in ("G0_mx", "G0_std", "G0_ss0"):
        if g_key in gnlse_out:
            sc[f"drift_{g_key}_fs"] = float(gnlse_out[g_key]["pass_t_c_drift_fs"][-1])

    if (
        u0 is not None
        and "G0_ss0" in gnlse_out
        and "G0_mx" in gnlse_out
        and "G0_std" in gnlse_out
    ):
        x_factors = np.array([0.0, float(shock_factor_derived), 1.0], dtype=float)
        y_drifts = np.array(
            [
                float(gnlse_out["G0_ss0"]["pass_t_c_drift_fs"][-1]),
                float(gnlse_out["G0_mx"]["pass_t_c_drift_fs"][-1]),
                float(gnlse_out["G0_std"]["pass_t_c_drift_fs"][-1]),
            ],
            dtype=float,
        )
        slope_arr, intercept_arr = np.polyfit(x_factors, y_drifts, 1)
        slope = float(slope_arr)
        intercept = float(intercept_arr)
        y_pred = intercept + slope * x_factors
        residuals = y_drifts - y_pred
        rms_res = float(np.sqrt(np.mean(residuals**2)))
        max_res = float(np.max(np.abs(residuals)))
        drift_u0 = float(u0["pass_t_c_drift_fs"][-1])
        implied_factor_u0 = float((drift_u0 - intercept) / slope)

        sc["slope"] = slope
        sc["intercept"] = intercept
        sc["fit_slope_fs_per_unit"] = slope
        sc["fit_intercept_fs"] = intercept
        sc["fit_residual"] = rms_res
        sc["fit_residual_fs"] = rms_res
        sc["fit_max_abs_residual_fs"] = max_res
        sc["implied_factor_U0"] = implied_factor_u0

    return sc


def run_fwd_field_check(
    *,
    t0_fs: float = 15.0,
    dx_nm: float = 25.0,
    courant: float = 0.9,
    box_t0_multiple: float = 23.0,
    dx_transverse_nm: float = 1000.0,
    nx_transverse: int = 1,
    nl_ex_edges_only: bool = False,
    energy_gate_tol: float = 3.0e-3,
    amp_scale: float = 1.0,
    a0: str = "sech",
    gnl_tag: str | None = None,
    couplings: list[str] | tuple[str, ...] = ("yee", "cont"),
    coupling_scale: float = 1.0,
    dz_scale: float = 1.0,
    f_cut_f0: float = 4.0,
    n_min_frac: float = 0.25,
    n_passes: int | None = None,
    u_runs: list[str] | tuple[str, ...] = ("U0", "U1"),
    g_runs: list[str] | tuple[str, ...] = (
        "G0_mx",
        "G0_mx_q",
        "Gmap_mx",
        "Gmap_mx_q",
        "G0_std",
        "G0_ss0",
    ),
    backward_locked: bool = False,
    bl_iters: int = 3,
    workers: int = 8,
    tag: str | None = None,
    out_dir: Path = Path("mapping_check/fwd_out"),
) -> Path:
    """
    Run the 1D forward-field (``U0``, ``U1``) and GNLSE comparison driver and write ``fwd_<tag>.json``.

    Parameters
    ----------
    t0_fs : float, optional
        Soliton duration parameter ``T0`` [fs]. Default ``15.0``.
    dx_nm : float, optional
        Longitudinal cell size ``dx`` [nm]. Default ``25.0``.
    courant : float, optional
        3D CFL Courant factor [-]. Default ``0.9``.
    box_t0_multiple : float, optional
        Periodic box length in units of ``v_g * T0`` [-]. Default ``23.0``.
    dx_transverse_nm : float, optional
        Transverse cell size along x and y [nm]. Default ``1000.0``.
    nx_transverse : int, optional
        Transverse cell count ``Nx = Ny`` [-]. Default ``1``.
    nl_ex_edges_only : bool, optional
        Whether to attach nonlinear material to ``E_x`` edges only. Default ``False``.
    energy_gate_tol : float, optional
        Lossless total energy drift gate [-]. Default ``3.0e-3``.
    amp_scale : float, optional
        Intensity scaling factor ``a`` [-]. Default ``1.0``.
    a0 : {'sech', 'gnl1', 'eig'}, optional
        Initial envelope selection. Default ``'sech'``.
    gnl_tag : str, optional
        Tag for reading ``mapping_check/gnl_out/gnl_<tag>.json`` and ``.npz``
        (required when ``a0`` is ``'gnl1'`` or ``'eig'``). Default ``None``.
    couplings : sequence of str, optional
        Coupling modes to evaluate (subset of ``('yee', 'cont', 'const_n')``).
        Default ``('yee', 'cont')``.
    coupling_scale : float, optional
        Multiplier on ``C(omega)`` [-]. Default ``1.0``.
    dz_scale : float, optional
        Multiplier on ``dz_target`` [-]. Default ``1.0``.
    f_cut_f0 : float, optional
        High-frequency mask cutoff in units of ``f_0`` [-]. Default ``4.0``.
    n_min_frac : float, optional
        Minimum phase-index fraction [-]. Default ``0.25``.
    n_passes : int, optional
        Override for number of box passes [-]. Default ``None`` (uses ``params['n_passes']``).
    u_runs : sequence of str, optional
        Forward-field runs per coupling (subset of ``('U0', 'U1')``). Default ``('U0', 'U1')``.
    g_runs : sequence of str, optional
        GNLSE runs to execute. Default ``('G0_mx', 'G0_mx_q', 'Gmap_mx', 'Gmap_mx_q', 'G0_std', 'G0_ss0')``.
    backward_locked : bool, optional
        Whether to enable the locked backward-projected field (BFME) and add
        ``G0_mx_qb`` and ``Gmap_mx_qb`` to the GNLSE run list. Default ``False``.
    bl_iters : int, optional
        Fixed-point iteration count for ``E = F + B(E)`` [-]. Default ``3``.
    workers : int, optional
        Process pool worker count [-]. Default ``8``.
    tag : str, optional
        Output file tag for ``fwd_<tag>.json``.
    out_dir : Path, optional
        Output directory. Default ``Path('mapping_check/fwd_out')``.

    Returns
    -------
    Path
        Path to the written ``fwd_<tag>.json`` file.
    """
    t_start = time.perf_counter()
    if a0 not in ("sech", "gnl1", "eig"):
        raise ValueError(f"Unknown a0={a0!r}; expected 'sech', 'gnl1', or 'eig'.")
    if a0 in ("gnl1", "eig") and gnl_tag is None:
        raise ValueError(f"--gnl-tag is required when --a0 is {a0!r}.")

    coupling_list = [s.strip() for s in couplings if s.strip()]
    for cp in coupling_list:
        if cp not in ("yee", "cont", "const_n"):
            raise ValueError(
                f"Unknown coupling={cp!r}; expected 'yee', 'cont', or 'const_n'."
            )

    u_run_list = [s.strip() for s in u_runs if s.strip()]
    for uname in u_run_list:
        if uname not in ("U0", "U1"):
            raise ValueError(f"Unknown U run {uname!r}; expected 'U0' and/or 'U1'.")

    valid_g_runs = (
        "G0_mx",
        "G0_mx_q",
        "Gmap_mx",
        "Gmap_mx_q",
        "G0_std",
        "G0_ss0",
        "G0_mx_qb",
        "Gmap_mx_qb",
    )
    g_run_list = [s.strip() for s in g_runs if s.strip()]
    for gname in g_run_list:
        if gname not in valid_g_runs:
            raise ValueError(
                f"Unknown G run {gname!r}; expected a subset of {valid_g_runs}."
            )
    if backward_locked and g_run_list:
        for g_extra in ("G0_mx_qb", "Gmap_mx_qb"):
            if g_extra not in g_run_list:
                g_run_list.append(g_extra)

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
    params["I0_w_m2"] = float(params["I0_w_m2"]) * a
    params["E0_v_m"] = float(params["E0_v_m"]) * float(np.sqrt(a))
    if n_passes is not None:
        params["n_passes"] = int(n_passes)
        params["total_distance_m"] = int(n_passes) * float(params["L_dom_m"])

    passes = int(params["n_passes"])
    derived, _ = compute_kerr_derived(params)
    c5_disc = float(derived["c5_disc"])
    c5_raman = c5_disc * ((1.0 - FR) ** 2) / GSCALE
    k1_disc = float(derived["k1"])
    k3_disc = float(derived["k3"])
    thg_bidir_factor = 2.0 * k3_disc / (3.0 * k1_disc + k3_disc)
    c5_thg_b = c5_disc * thg_bidir_factor
    n0_f0 = float(params["n_f0"])
    n2_f0 = float(chi3_to_n2(float(params["chi3_m2_v2"]), n0=n0_f0))
    c5_sqrt = -n2_f0 / (2.0 * n0_f0)
    if backward_locked:
        derived["thg_bidir_factor"] = float(thg_bidir_factor)
        derived["c5_thg_b"] = float(c5_thg_b)
        derived["c5_sqrt"] = float(c5_sqrt)

    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    I0 = float(params["I0_w_m2"])
    T0 = float(params["T0_s"])
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    n_g = c * b1
    n0_disc = c * k0d / w0
    shock_factor_derived = float(2.0 - n_g / n0_disc)

    gnl_json: dict | None = None
    maxwell_ref: dict[str, dict] | None = None
    maxwell_compare_ref: dict | None = None

    if gnl_tag is not None:
        gnl_json_path, gnl_npz_path = _resolve_gnl_paths(gnl_tag)
        gnl_json = json.loads(gnl_json_path.read_text(encoding="utf-8"))
        json_i0 = float(gnl_json["params"]["I0_w_m2"])
        if abs(json_i0 - I0) > 1.0e-9 * abs(I0):
            raise ValueError(
                f"gnl_{gnl_tag}.json params.I0_w_m2 ({json_i0:.12e}) differs from "
                f"params I0_w_m2 ({I0:.12e}) by > 1e-9 relative."
            )
        launches_dict = gnl_json.get("launches", {})
        launch_key = (
            a0 if a0 in launches_dict else ("gnl1" if "gnl1" in launches_dict else None)
        )
        if launch_key is not None and (
            a0 in launches_dict or (a0 == "sech" and launch_key == "gnl1")
        ):
            lblock = launches_dict[launch_key]
            maxwell_ref = lblock.get("maxwell")
            maxwell_compare_ref = lblock.get("compare")
        if a0 in ("gnl1", "eig"):
            with np.load(gnl_npz_path) as npz_data:
                key_a0 = f"A0_{a0}"
                if key_a0 not in npz_data:
                    raise KeyError(
                        f"Key {key_a0!r} not found in {gnl_npz_path}; available: {list(npz_data.keys())}."
                    )
                A0 = np.asarray(npz_data[key_a0], dtype=complex)
        else:
            A0 = np.sqrt(I0) / np.cosh(T / T0) + 0.0j
    else:
        A0 = np.sqrt(I0) / np.cosh(T / T0) + 0.0j

    # Compute shared fc0 once using maxwell_style_pass_analysis
    e_dummy = np.real(A0 * np.exp(-1j * w0 * T)) * (
        float(params["E0_v_m"]) / np.sqrt(I0)
    )
    fc0_hz = float(
        maxwell_style_pass_analysis(params, e_dummy, T, fc0_hz=None)["fc0_hz"]
    )

    all_slope_couplings = list(dict.fromkeys(["yee", "cont", *coupling_list]))
    coupling_slopes = {
        cp: float(coupling_log_slope(params, cp)) for cp in all_slope_couplings
    }

    g_configs: dict[str, dict[str, object]] = {
        "G0_mx": {
            "f_r": 0.0,
            "gamma_scale": 1.0,
            "self_steepening": True,
            "nonlinear_prefactor": "maxwell_1d",
            "quintic_c5_m2_w": 0.0,
        },
        "G0_mx_q": {
            "f_r": 0.0,
            "gamma_scale": 1.0,
            "self_steepening": True,
            "nonlinear_prefactor": "maxwell_1d",
            "quintic_c5_m2_w": c5_disc,
        },
        "Gmap_mx": {
            "f_r": FEFF,
            "gamma_scale": GSCALE,
            "self_steepening": True,
            "nonlinear_prefactor": "maxwell_1d",
            "quintic_c5_m2_w": 0.0,
        },
        "Gmap_mx_q": {
            "f_r": FEFF,
            "gamma_scale": GSCALE,
            "self_steepening": True,
            "nonlinear_prefactor": "maxwell_1d",
            "quintic_c5_m2_w": c5_raman,
        },
        "G0_std": {
            "f_r": 0.0,
            "gamma_scale": 1.0,
            "self_steepening": True,
            "nonlinear_prefactor": "shock",
            "quintic_c5_m2_w": 0.0,
        },
        "G0_ss0": {
            "f_r": 0.0,
            "gamma_scale": 1.0,
            "self_steepening": False,
            "nonlinear_prefactor": "shock",
            "quintic_c5_m2_w": 0.0,
        },
        "G0_mx_qb": {
            "f_r": 0.0,
            "gamma_scale": 1.0,
            "self_steepening": True,
            "nonlinear_prefactor": "maxwell_1d",
            "quintic_c5_m2_w": c5_thg_b + c5_sqrt,
        },
        "Gmap_mx_qb": {
            "f_r": FEFF,
            "gamma_scale": GSCALE,
            "self_steepening": True,
            "nonlinear_prefactor": "maxwell_1d",
            "quintic_c5_m2_w": c5_thg_b * ((1.0 - FR) ** 2) / GSCALE + c5_sqrt * GSCALE,
        },
    }

    u_out_by_coupling: dict[str, dict[str, dict]] = {cp: {} for cp in coupling_list}
    gnlse_out: dict[str, dict] = {}
    timings_u: dict[str, dict[str, float]] = {cp: {} for cp in coupling_list}
    timings_g: dict[str, float] = {}

    pool_workers = max(1, int(workers))
    with ProcessPoolExecutor(
        max_workers=pool_workers, initializer=_init_worker
    ) as pool:
        pending = set()
        for cp in coupling_list:
            for uname in u_run_list:
                f_r_val = 0.0 if uname == "U0" else FR
                pending.add(
                    pool.submit(
                        _run_fwd_job,
                        params,
                        A0,
                        cp,
                        uname,
                        f_r_val,
                        float(coupling_scale),
                        float(dz_scale),
                        float(f_cut_f0),
                        float(n_min_frac),
                        fc0_hz,
                        bool(backward_locked),
                        int(bl_iters),
                    )
                )
        for gname in g_run_list:
            pending.add(
                pool.submit(
                    _run_gnlse_fwd_job,
                    params,
                    A0,
                    gname,
                    **g_configs[gname],
                )
            )

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                kind, grp, rname, data = fut.result()
                df_list = data["pass_df_thz"]
                wt = data["wall_time_s"]
                if kind == "fwd":
                    u_out_by_coupling[grp][rname] = data
                    timings_u[grp][rname] = wt
                    print(
                        f"[fwd {grp} {rname}] final {df_list[-1]:+.5f} THz ({wt:.1f} s)",
                        flush=True,
                    )
                else:
                    gnlse_out[rname] = data
                    timings_g[rname] = wt
                    print(
                        f"[gnlse {rname}] final {df_list[-1]:+.5f} THz ({wt:.1f} s)",
                        flush=True,
                    )

    compare_by_coupling: dict[str, dict] = {}
    shock_check_by_coupling: dict[str, dict] = {}
    agreement_check_by_coupling: dict[str, dict] = {}

    for cp in coupling_list:
        cmp_cp = _build_coupling_compare(
            coupling=cp,
            u_runs_for_cp=u_out_by_coupling[cp],
            gnlse_out=gnlse_out,
            maxwell_out=maxwell_ref,
            maxwell_compare_ref=maxwell_compare_ref,
            passes=passes,
        )
        sc_cp = _build_shock_check(
            coupling=cp,
            u_runs_for_cp=u_out_by_coupling[cp],
            gnlse_out=gnlse_out,
            shock_factor_derived=shock_factor_derived,
            cp_log_slope=coupling_slopes[cp],
        )
        cmp_cp["shock_check"] = sc_cp
        compare_by_coupling[cp] = cmp_cp
        shock_check_by_coupling[cp] = sc_cp
        if "agreement_check" in cmp_cp:
            agreement_check_by_coupling[cp] = cmp_cp["agreement_check"]

    pass_fc_summary: dict[str, list[float]] = {}
    pass_df_summary: dict[str, list[float]] = {}
    pass_ipk_summary: dict[str, list[float]] = {}
    pass_tc_drift_fs_summary: dict[str, list[float]] = {}
    pass_flux_rel_summary: dict[str, list[float]] = {}
    u_pass1_window_diagnostics: dict[str, dict[str, dict[str, float]]] = {}

    for cp in coupling_list:
        u_pass1_window_diagnostics[cp] = {}
        for uname, udata in u_out_by_coupling[cp].items():
            key = f"{uname}_{cp}"
            pass_fc_summary[key] = [float(x) for x in udata["pass_fc_hz"]]
            pass_df_summary[key] = [float(x) for x in udata["pass_df_thz"]]
            pass_ipk_summary[key] = [float(x) for x in udata["pass_i_peak_w_m2"]]
            pass_tc_drift_fs_summary[key] = [
                float(x) for x in udata["pass_t_c_drift_fs"]
            ]
            pass_flux_rel_summary[key] = [float(x) for x in udata["pass_flux_rel"]]
            u_pass1_window_diagnostics[cp][uname] = {
                "pass1_i_peak_w_m2": float(udata["pass1_i_peak_w_m2"]),
                "i_peak_bandlimited": float(udata["i_peak_bandlimited"]),
                "th_fraction": float(udata["th_fraction"]),
                "th_centroid_hz": float(udata["th_centroid_hz"]),
                "low_fraction": float(udata["low_fraction"]),
            }

    for gname, gdata in gnlse_out.items():
        pass_fc_summary[gname] = [float(x) for x in gdata["pass_fc_hz"]]
        pass_df_summary[gname] = [float(x) for x in gdata["pass_df_thz"]]
        pass_ipk_summary[gname] = [float(x) for x in gdata["pass_i_peak_w_m2"]]
        pass_tc_drift_fs_summary[gname] = [float(x) for x in gdata["pass_t_c_drift_fs"]]

    total_wall_s = float(time.perf_counter() - t_start)
    chi3_e0_sq = float(params["chi3_m2_v2"]) * (float(params["E0_v_m"]) ** 2)
    params_subset = {
        "t0_fs": float(t0_fs),
        "amp_scale": a,
        "dx_nm": float(dx_nm),
        "courant": float(courant),
        "box_t0_multiple": float(box_t0_multiple),
        "dx_transverse_nm": float(dx_transverse_nm),
        "nx_transverse": int(nx_transverse),
        "nl_ex_edges_only": bool(nl_ex_edges_only),
        "energy_gate_tol": float(energy_gate_tol),
        "dt_s": float(params["dt_s"]),
        "Nz": int(params["Nz"]),
        "n_passes": passes,
        "L_dom_m": float(params["L_dom_m"]),
        "I0": I0,
        "I0_w_m2": I0,
        "E0": float(params["E0_v_m"]),
        "E0_v_m": float(params["E0_v_m"]),
        "gamma": float(params["gamma_w_m"]),
        "gamma_w_m": float(params["gamma_w_m"]),
        "chi3*E0**2": chi3_e0_sq,
        "chi3_E0_sq": chi3_e0_sq,
        "k0_discrete_rad_m": k0d,
        "n0_disc": float(n0_disc),
        "n_g": float(n_g),
        "beta1_s_m": b1,
        "beta2_s2_m": float(params["beta2_s2_m"]),
        "beta2_rel_diff_vs_cont": float(params["beta2_rel_diff_vs_cont"]),
        "cells_per_wavelength_in_medium": float(
            params["cells_per_wavelength_in_medium"]
        ),
    }

    settings = {
        "t0_fs": float(t0_fs),
        "dx_nm": float(dx_nm),
        "courant": float(courant),
        "box_t0_multiple": float(box_t0_multiple),
        "dx_transverse_nm": float(dx_transverse_nm),
        "nx_transverse": int(nx_transverse),
        "nl_ex_edges_only": bool(nl_ex_edges_only),
        "energy_gate_tol": float(energy_gate_tol),
        "amp_scale": a,
        "a0": str(a0),
        "gnl_tag": gnl_tag,
        "couplings": coupling_list,
        "coupling_scale": float(coupling_scale),
        "dz_scale": float(dz_scale),
        "f_cut_f0": float(f_cut_f0),
        "n_min_frac": float(n_min_frac),
        "n_passes": passes,
        "u_runs": u_run_list,
        "g_runs": g_run_list,
        "workers": int(workers),
    }
    if backward_locked:
        settings["backward_locked"] = True
        settings["bl_iters"] = int(bl_iters)

    eff_tag = (
        tag
        if tag is not None
        else f"T0_{float(t0_fs):g}fs_a{a:g}_{a0}_dx{float(dx_nm):g}nm_c{float(courant):g}"
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"fwd_{eff_tag}.json"

    payload: dict[str, object] = {
        "tag": str(eff_tag),
        "model": "bfme" if backward_locked else "fme",
        "settings": settings,
        "specs": specs,
        "f_R": FR,
        "f_R_eff": FEFF,
        "gamma_scale": GSCALE,
        "params": params_subset,
        "derived": derived,
        "coupling_log_slope": coupling_slopes,
        "shock_factor_derived": shock_factor_derived,
        "fc_0_hz": fc0_hz,
        "fwd": u_out_by_coupling,
        "u_pass1_window_diagnostics": u_pass1_window_diagnostics,
        "gnlse": gnlse_out,
        "maxwell": maxwell_ref,
        "pass_fc_hz": pass_fc_summary,
        "pass_df_thz": pass_df_summary,
        "pass_i_peak_w_m2": pass_ipk_summary,
        "pass_t_c_drift_fs": pass_tc_drift_fs_summary,
        "pass_flux_rel": pass_flux_rel_summary,
        "compare": compare_by_coupling,
        "shock_check": shock_check_by_coupling,
        "timings_s": {
            "fwd": timings_u,
            "gnlse": timings_g,
            "total_wall_s": total_wall_s,
        },
    }
    if agreement_check_by_coupling:
        payload["agreement_check"] = agreement_check_by_coupling

    json_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return json_path


def main() -> None:
    """CLI entry point for the 1D field-resolved forward Maxwell equation check driver."""
    parser = argparse.ArgumentParser(
        description="1D field-resolved forward Maxwell equation (FME) vs Maxwell and GNLSE driver."
    )
    parser.add_argument(
        "--t0-fs",
        type=float,
        default=15.0,
        help="Pulse duration T0 in fs (default: 15.0).",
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
        "--amp-scale",
        type=float,
        default=1.0,
        help="Intensity scaling factor a (N = sqrt(a), default: 1.0).",
    )
    parser.add_argument(
        "--a0",
        type=str,
        choices=("sech", "gnl1", "eig"),
        default="sech",
        help="Initial envelope A0 choice (default: sech).",
    )
    parser.add_argument(
        "--gnl-tag",
        type=str,
        default=None,
        help="Tag for mapping_check/gnl_out/gnl_<tag>.json and .npz.",
    )
    parser.add_argument(
        "--couplings",
        type=str,
        default="yee,cont",
        help="Comma-separated couplings to evaluate (default: 'yee,cont').",
    )
    parser.add_argument(
        "--coupling-scale",
        type=float,
        default=1.0,
        help="Multiplier on C(w) (default: 1.0).",
    )
    parser.add_argument(
        "--dz-scale",
        type=float,
        default=1.0,
        help="Multiplier on dz_target (default: 1.0).",
    )
    parser.add_argument(
        "--f-cut-f0",
        type=float,
        default=4.0,
        help="High-frequency mask cutoff in units of f0 (default: 4.0).",
    )
    parser.add_argument(
        "--n-min-frac",
        type=float,
        default=0.25,
        help="Minimum phase-index fraction (c*k_d/w)/n0 (default: 0.25).",
    )
    parser.add_argument(
        "--n-passes",
        type=int,
        default=None,
        help="Number of passes override (default: None = params).",
    )
    parser.add_argument(
        "--u-runs",
        type=str,
        default="U0,U1",
        help="Comma-separated U runs per coupling (default: 'U0,U1').",
    )
    parser.add_argument(
        "--g-runs",
        type=str,
        default="G0_mx,G0_mx_q,Gmap_mx,Gmap_mx_q,G0_std,G0_ss0",
        help="Comma-separated GNLSE runs (default: all 6; '' for none).",
    )
    parser.add_argument(
        "--backward-locked",
        action="store_true",
        help="Include pulse-locked backward-projected field (BFME) and add G0_mx_qb, Gmap_mx_qb.",
    )
    parser.add_argument(
        "--bl-iters",
        type=int,
        default=3,
        help="Fixed-point iterations for locked backward field (default: 3).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker processes in the pool (default: 8).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Output tag for fwd_<tag>.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("mapping_check/fwd_out"),
        help="Output directory (default: mapping_check/fwd_out).",
    )
    args = parser.parse_args()
    couplings = [s.strip() for s in args.couplings.split(",") if s.strip()]
    u_runs = [s.strip() for s in args.u_runs.split(",") if s.strip()]
    g_runs = [s.strip() for s in args.g_runs.split(",") if s.strip()]

    run_fwd_field_check(
        t0_fs=args.t0_fs,
        dx_nm=args.dx_nm,
        courant=args.courant,
        box_t0_multiple=args.box_t0_multiple,
        dx_transverse_nm=args.dx_transverse_nm,
        nx_transverse=args.nx_transverse,
        nl_ex_edges_only=args.nl_ex_edges_only,
        energy_gate_tol=args.energy_gate_tol,
        amp_scale=args.amp_scale,
        a0=args.a0,
        gnl_tag=args.gnl_tag,
        couplings=couplings,
        coupling_scale=args.coupling_scale,
        dz_scale=args.dz_scale,
        f_cut_f0=args.f_cut_f0,
        n_min_frac=args.n_min_frac,
        n_passes=args.n_passes,
        u_runs=u_runs,
        g_runs=g_runs,
        backward_locked=args.backward_locked,
        bl_iters=args.bl_iters,
        workers=args.workers,
        tag=args.tag,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
