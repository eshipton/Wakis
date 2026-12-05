# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Pytest verification and mutation suite for ``gnlse_diamond.py``.

Covers:
1. Fundamental soliton (``N = 1``, ``taylor`` ``beta2 < 0`` only, ``f_R = 0``,
   ``p = none``) peak-power invariance to ``1e-3`` over ``5 L_D``, and
   mutation check with flipped ``beta2`` sign (peak power drops by ``> 10 %``
   and fails the ``1e-3`` check).
2. Photon-number conservation to ``1e-6`` relative with ``p = standard`` and
   Raman ``melchert`` over ``2 L_D`` (``N = 2``, zero absorber loss), plus
   mutation check verifying that unweighted spectral energy is not conserved
   when Raman is active.
3. Gordon soliton self-frequency shift (SSFS) law for ``N = 1``,
   ``t0 = 100 fs``, Raman ``melchert``, ``p = none``: measured centroid shift
   rate ``dOmega/dz`` agrees with ``-(8/15) T_R |beta2| / t0^4`` within ``15 %``
   where ``T_R = f_R * int t h_R(t) dt`` is integrated from the sampled ``h_R``,
   and mutation ``f_R = 0`` gives ``|shift| < 5 %`` of the Gordon value.
4. Discrete ``host`` dispersion operator ``build_D('host', ...)``: for a
   lossless multi-pole Lorentz host, ``D(0) = 0`` and ``dD/dOmega(0) = 0`` to
   round-off and ``D''(0)`` matches ``host_model.taylor_coefficients(...)['beta2']``
   to ``1e-6`` relative.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.constants import c, femto, nano, pi, pico

_STUDY_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STUDY_DIR.parents[1]
for _p in (str(_STUDY_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gnlse_diamond as gd  # noqa: E402
import host_model  # noqa: E402
import plot_gnlse as pg  # noqa: E402


def _setup_grid_and_materials(
    n_t: int = 2**12,
    t0_s: float | None = None,
    window_factor: float = 64.0,
) -> dict:
    """
    Build test grid and physical inputs read from ``material_sources.json`` and ``melchert_fig1_beta2.json``.

    Parameters
    ----------
    n_t : int, optional
        Number of temporal grid points ``N_t`` [-]. Default ``2**12``.
    t0_s : float, optional
        Pulse duration parameter ``t_0`` [s]. Reads ``pump_case_A.t0_fs`` when None.
    window_factor : float, optional
        Ratio ``T / t_0`` defining the periodic time window [s]. Default ``64.0``.

    Returns
    -------
    dict
        Dictionary of physical parameters and grids.
    """
    sources = gd.load_material_sources()
    target = gd.load_target_beta2()
    spline, _, _ = gd.target_beta2_spline(target)

    lam0_nm = float(sources["pump_case_A"]["wavelength_nm"])
    omega0 = 2.0 * pi * c / (lam0_nm * nano)
    beta2 = float(spline(omega0))
    gamma = float(sources["gamma_W_per_m"]["value"])
    t0_val = (
        float(t0_s)
        if t0_s is not None
        else float(sources["pump_case_A"]["t0_fs"]) * femto
    )

    t_win = float(window_factor) * t0_val
    dT = t_win / int(n_t)
    t = (np.arange(int(n_t), dtype=float) - (int(n_t) // 2)) * dT
    Omega = 2.0 * pi * np.fft.fftfreq(int(n_t), d=dT)

    return {
        "sources": sources,
        "target": target,
        "n_t": int(n_t),
        "t0": t0_val,
        "dT": dT,
        "t": t,
        "Omega": Omega,
        "omega0": omega0,
        "beta2": beta2,
        "gamma": gamma,
    }


def test_fundamental_soliton_and_beta2_sign_mutation() -> None:
    """
    Verify fundamental soliton (``N = 1``, ``taylor`` ``beta2 < 0``, ``f_R = 0``, ``p = none``)
    keeps peak power to ``1e-3`` over ``5 L_D``, and flipping ``beta2`` sign drops peak power by ``> 10 %``.
    """
    cfg = _setup_grid_and_materials(n_t=2**12)
    t = cfg["t"]
    Omega = cfg["Omega"]
    omega0 = cfg["omega0"]
    beta2 = cfg["beta2"]
    gamma = cfg["gamma"]
    t0 = cfg["t0"]

    assert beta2 < 0.0, (
        "Target dispersion at Case A pump must be anomalous (beta2 < 0)."
    )

    L_D = (t0**2) / abs(beta2)
    P0 = abs(beta2) / (gamma * (t0**2))
    At0 = np.sqrt(P0) * gd.sech(t / t0)

    D_anom, valid_mask = gd.build_D(
        "taylor",
        omega0,
        Omega,
        beta2=beta2,
        absorber_alpha_per_mm=0.0,
    )
    p_none = gd.build_p("none", omega0, Omega)

    z_max = 5.0 * L_D
    dz = z_max / 1000.0
    z_save = z_max / 50.0

    res = gd.propagate(
        At0,
        t,
        omega0,
        D_anom,
        p_none,
        gamma,
        0.0,
        None,
        z_max,
        dz,
        z_save,
        False,
        valid_mask=valid_mask,
        t0=t0,
    )
    rel_peak_err = float(np.max(np.abs(res["P_peak"] - P0) / P0))
    assert rel_peak_err < 1.0e-3, (
        f"Fundamental soliton peak power drifted by {rel_peak_err:.3e} >= 1e-3 over 5 L_D."
    )

    # MUTATION: flip sign of beta2 -> normal dispersion + Kerr self-phase modulation broadens pulse
    D_norm, _ = gd.build_D(
        "taylor",
        omega0,
        Omega,
        beta2=-beta2,
        absorber_alpha_per_mm=0.0,
    )
    res_mut = gd.propagate(
        At0,
        t,
        omega0,
        D_norm,
        p_none,
        gamma,
        0.0,
        None,
        z_max,
        dz,
        z_save,
        False,
        valid_mask=valid_mask,
        t0=t0,
    )
    mut_rel_peak_err = float(np.max(np.abs(res_mut["P_peak"] - P0) / P0))
    peak_drop_frac = float((P0 - res_mut["P_peak"][-1]) / P0)
    assert mut_rel_peak_err > 1.0e-3, (
        "Mutation (flipped beta2 sign) must fail the 1e-3 peak-power constancy check."
    )
    assert peak_drop_frac > 0.10, (
        f"Mutation (flipped beta2 sign) peak power dropped by {peak_drop_frac:.3f} <= 10 %."
    )


def test_photon_number_conservation_and_mutation() -> None:
    """
    Verify photon number ``C_ph(z)`` is conserved to ``1e-6`` relative with ``p = standard``
    and Raman ``melchert`` over ``2 L_D`` (``N = 2``, no absorption hit).
    """
    sources = gd.load_material_sources()
    t0_test = 3.0 * float(sources["pump_case_A"]["t0_fs"]) * femto
    cfg = _setup_grid_and_materials(n_t=2**12, t0_s=t0_test, window_factor=256.0)
    t = cfg["t"]
    dT = cfg["dT"]
    Omega = cfg["Omega"]
    omega0 = cfg["omega0"]
    beta2 = cfg["beta2"]
    gamma = cfg["gamma"]
    t0 = cfg["t0"]
    n_t = cfg["n_t"]

    L_D = (t0**2) / abs(beta2)
    n_sol = 2
    P0 = (n_sol**2) * abs(beta2) / (gamma * (t0**2))
    At0 = np.sqrt(P0) * gd.sech(t / t0)

    D, valid_mask = gd.build_D("taylor", omega0, Omega, beta2=beta2)
    p_std = gd.build_p("standard", omega0, Omega)
    f_R, h_R, raman_info = gd.build_raman("melchert", n_t, dT, sources=sources)

    assert raman_info["raw_integral"] > 0.0
    assert np.isclose(np.sum(h_R) * dT, 1.0, rtol=1.0e-12)

    z_max = 2.0 * L_D
    dz = z_max / 800.0
    z_save = z_max / 40.0

    res = gd.propagate(
        At0,
        t,
        omega0,
        D,
        p_std,
        gamma,
        f_R,
        h_R,
        z_max,
        dz,
        z_save,
        None,
        valid_mask=valid_mask,
        t0=t0,
    )

    assert np.all(valid_mask), (
        "Expected all FFT bins to lie inside the unabsorbed passband."
    )
    assert res["C_ph_absorbed"] == 0.0, "Expected zero absorbed photon number."
    assert res["C_ph_max_rel_drift"] < 1.0e-6, (
        f"Photon number relative drift {res['C_ph_max_rel_drift']:.3e} exceeded 1e-6."
    )
    assert res["C_ph_valid_max_rel_drift"] < 1.0e-6

    # Mutation check: optical energy sum(|A_Omega|^2) is NOT conserved under Raman redshift
    energy_0 = float(np.sum(np.abs(np.fft.ifft(At0)) ** 2))
    energy_end = float(np.sum(np.abs(res["Aw_final"]) ** 2))
    energy_rel_change = abs(energy_end - energy_0) / energy_0
    assert energy_rel_change > 1.0e-4, (
        f"Optical energy should change under Raman SSFS (> 1e-4), got {energy_rel_change:.3e}."
    )


def test_gordon_ssfs_law_and_fr_zero_mutation() -> None:
    """
    Verify Gordon SSFS rate ``dOmega_c/dz`` for ``N = 1``, ``t0 = 100 fs``, Raman ``melchert``,
    ``p = none`` agrees with ``-(8/15) T_R |beta2| / t0^4`` within ``15 %``, and ``f_R = 0``
    gives ``|shift| < 5 %`` of the Gordon shift.
    """
    t0_gordon = 100.0 * femto
    cfg = _setup_grid_and_materials(n_t=2**12, t0_s=t0_gordon, window_factor=160.0)
    t = cfg["t"]
    dT = cfg["dT"]
    Omega = cfg["Omega"]
    omega0 = cfg["omega0"]
    beta2 = cfg["beta2"]
    gamma = cfg["gamma"]
    n_t = cfg["n_t"]

    f_R, h_R, _ = gd.build_raman("melchert", n_t, dT, sources=cfg["sources"])
    t_prime = np.arange(n_t, dtype=float) * dT
    T_R = f_R * float(np.sum(t_prime * h_R) * dT)
    assert T_R > 0.0

    gordon_rate = -(8.0 / 15.0) * T_R * abs(beta2) / (t0_gordon**4)

    L_D = (t0_gordon**2) / abs(beta2)
    P0 = abs(beta2) / (gamma * (t0_gordon**2))
    At0 = np.sqrt(P0) * gd.sech(t / t0_gordon)

    D, valid_mask = gd.build_D(
        "taylor",
        omega0,
        Omega,
        beta2=beta2,
        absorber_alpha_per_mm=0.0,
    )
    p_none = gd.build_p("none", omega0, Omega)

    z_max = 2.0 * L_D
    dz = z_max / 200.0
    z_save = z_max / 20.0

    res = gd.propagate(
        At0,
        t,
        omega0,
        D,
        p_none,
        gamma,
        f_R,
        h_R,
        z_max,
        dz,
        z_save,
        False,
        valid_mask=valid_mask,
        t0=t0_gordon,
        gate_fs=0.0,
    )

    # Fit linear slope dOmega_c / dz and check endpoint shift rate
    z_arr = res["z"]
    om_c_arr = res["Omega_c_rad_s"]
    measured_rate = float(np.polyfit(z_arr, om_c_arr, 1)[0])
    rel_err = abs(measured_rate - gordon_rate) / abs(gordon_rate)
    assert rel_err < 0.15, (
        f"Measured SSFS rate {measured_rate:.4e} rad/(s*m) differs from Gordon "
        f"{gordon_rate:.4e} rad/(s*m) by {rel_err:.2%} >= 15 %."
    )

    # MUTATION: f_R = 0 -> centroid shift must be below 5 % of the Gordon value
    res_mut = gd.propagate(
        At0,
        t,
        omega0,
        D,
        p_none,
        gamma,
        0.0,
        h_R,
        z_max,
        dz,
        z_save,
        False,
        valid_mask=valid_mask,
        t0=t0_gordon,
        gate_fs=0.0,
    )
    shift_mut = abs(float(res_mut["Omega_c_rad_s"][-1] - res_mut["Omega_c_rad_s"][0]))
    shift_gordon = abs(gordon_rate * z_max)
    assert shift_mut < 0.05 * shift_gordon, (
        f"Mutation f_R=0 produced shift {shift_mut:.3e} >= 5 % of Gordon shift {shift_gordon:.3e}."
    )


def test_host_operator_taylor_consistency_and_mutation() -> None:
    """
    Verify for ``build_D('host', ...)`` on an arbitrary lossless Lorentz host that
    ``D(0) = 0``, ``dD/dOmega(0) = 0`` to round-off, and ``D''(0)`` matches
    ``host_model.taylor_coefficients(...)['beta2']`` to ``1e-6`` relative.
    """
    sources = gd.load_material_sources()
    lam_a_nm = float(sources["pump_case_A"]["wavelength_nm"])
    lam_b_nm = float(sources["pump_case_B"]["wavelength_nm_arxiv"])
    omega0 = 2.0 * pi * c / (lam_a_nm * nano)
    omega_ref_b = 2.0 * pi * c / (lam_b_nm * nano)

    # Build a two-pole lossless Lorentz host with UV and IR resonances straddling omega0
    host_dict = {
        "eps_inf": 2.0,
        "poles": [
            {
                "delta_eps": 3.0,
                "omega_0_rad_s": 3.0 * omega0,
                "gamma_rad_s": 0.0,
            },
            {
                "delta_eps": 0.5,
                "omega_0_rad_s": 0.25 * omega_ref_b,
                "gamma_rad_s": 0.0,
            },
        ],
    }
    dz = (2.0 * pi * c / omega0) / 80.0
    dt = host_model.grid_dt(dz, 4.0 * dz, 0.5)

    def kfun(w: np.ndarray | float) -> np.ndarray:
        return host_model.k_discrete(host_dict, w, dz, dt)

    tc = host_model.taylor_coefficients(kfun, omega0, rel_step=1.0e-3)
    beta2_expected = float(tc["beta2"])

    # Use the same 5-point stencil spacing h = 1e-3 * omega0 to evaluate D(0), D'(0), D''(0)
    h = 1.0e-3 * omega0
    Omega_stencil = np.array([-2.0 * h, -h, 0.0, h, 2.0 * h], dtype=float)
    D_vals, valid_mask = gd.build_D(
        "host",
        omega0,
        Omega_stencil,
        host=host_dict,
        dz=dz,
        dt=dt,
        absorber_alpha_per_mm=0.0,
    )
    D_real = np.real(D_vals)

    assert np.all(valid_mask), "Stencil around omega0 must be valid."

    # 1. D(0) == 0 to round-off
    d0 = float(D_real[2])
    assert abs(d0) < 1.0e-9, f"Expected D(0) = 0 to round-off, got {d0:.3e}."

    # 2. dD/dOmega(0) == 0 to round-off (5-point central difference)
    d1 = float((D_real[0] - 8.0 * D_real[1] + 8.0 * D_real[3] - D_real[4]) / (12.0 * h))
    scale_b1 = abs(float(tc["beta1"]))
    assert abs(d1) / scale_b1 < 1.0e-11, (
        f"Expected |dD/dOmega(0)| / |beta1| < 1e-11, got {abs(d1) / scale_b1:.3e}."
    )

    # 3. D''(0) == taylor_coefficients['beta2'] to 1e-6 relative
    d2 = float(
        (
            -D_real[0]
            + 16.0 * D_real[1]
            - 30.0 * D_real[2]
            + 16.0 * D_real[3]
            - D_real[4]
        )
        / (12.0 * h * h)
    )
    rel_err_b2 = abs(d2 - beta2_expected) / abs(beta2_expected)
    assert rel_err_b2 < 1.0e-6, (
        f"Expected D''(0) to match beta2 within 1e-6 relative, got {rel_err_b2:.3e}."
    )

    # MUTATION: continuous k(omega) instead of discrete k_d(omega) on a coarse grid fails the 1e-6 check
    dz_coarse = (2.0 * pi * c / omega0) / 12.0
    dt_coarse = host_model.grid_dt(dz_coarse, 4.0 * dz_coarse, 0.5)
    D_coarse, _ = gd.build_D(
        "host",
        omega0,
        Omega_stencil,
        host=host_dict,
        dz=dz_coarse,
        dt=dt_coarse,
        absorber_alpha_per_mm=0.0,
    )
    D_coarse_r = np.real(D_coarse)
    d2_discrete = float(
        (
            -D_coarse_r[0]
            + 16.0 * D_coarse_r[1]
            - 30.0 * D_coarse_r[2]
            + 16.0 * D_coarse_r[3]
            - D_coarse_r[4]
        )
        / (12.0 * h * h)
    )
    tc_cont = host_model.taylor_coefficients(
        lambda w: host_model.k_continuous(host_dict, w),
        omega0,
        rel_step=1.0e-3,
    )
    rel_diff_cont_vs_disc = abs(d2_discrete - float(tc_cont["beta2"])) / abs(
        d2_discrete
    )
    assert rel_diff_cont_vs_disc > 1.0e-3, (
        "Discrete vs continuous beta2 on a coarse grid must differ by > 1e-3 (failing 1e-6)."
    )


def test_target_dispersion_phonon_line_and_plotting_smoke(tmp_path: Path) -> None:
    """
    Smoke-test ``build_D('target')``, ``build_p('maxwell_1d')``, ``build_raman('phonon_line')``,
    and ``plot_gnlse.py`` end-to-end via ``tmp_path``.
    """
    sources = gd.load_material_sources()
    lam_a_nm = float(sources["pump_case_A"]["wavelength_nm"])
    omega0 = 2.0 * pi * c / (lam_a_nm * nano)

    # Check target dispersion operator D(0) == 0, D'(0) == 0, D''(0) == spline(omega0)
    spline, _, _ = gd.target_beta2_spline()
    b2_target = float(spline(omega0))
    d_target_tc = host_model.taylor_coefficients(
        lambda w: np.real(
            gd.build_D(
                "target",
                omega0,
                np.asarray(w, dtype=float) - omega0,
                absorber_alpha_per_mm=0.0,
            )[0]
        ),
        omega0,
    )
    assert abs(float(d_target_tc["beta0"])) < 1.0e-9
    assert abs(float(d_target_tc["beta1"])) < 1.0e-18
    assert abs(float(d_target_tc["beta2"]) - b2_target) / abs(b2_target) < 1.0e-5

    # Check phonon_line Raman kernel normalization on a window spanning multiple dephasing times
    n_t = 2**12
    t_win_ph = 4.0 * float(sources["raman_phonon_line"]["dephasing_time_ps"]) * pico
    dT = t_win_ph / n_t
    f_R_ph, h_R_ph, info_ph = gd.build_raman("phonon_line", n_t, dT, sources=sources)
    assert f_R_ph > 0.0
    assert info_ph["raw_integral"] > 0.0
    assert np.isclose(np.sum(h_R_ph) * dT, 1.0, rtol=1.0e-12)

    # End-to-end CLI + plotting smoke check on a minimal grid
    out_json = tmp_path / "gnlse_smoke.json"
    gd.main(
        [
            "--case",
            "all",
            "--raman",
            "melchert",
            "--n-t",
            str(n_t),
            "--z-max-a-mm",
            "0.5",
            "--z-max-b-mm",
            "0.5",
            "--dz-um",
            "50.0",
            "--dz-b-um",
            "50.0",
            "--z-save-mm",
            "0.1",
            "--trace-every-mm",
            "0.25",
            "--no-convergence",
            "--workers",
            "1",
            "--out",
            str(out_json),
        ]
    )
    assert out_json.is_file()

    fig_dir = tmp_path / "figures"
    saved_figs = pg.main(["--results", str(out_json), "--out", str(fig_dir)])
    assert saved_figs["caseA"] is not None and saved_figs["caseA"].is_file()
    assert saved_figs["caseB"] is not None and saved_figs["caseB"].is_file()
