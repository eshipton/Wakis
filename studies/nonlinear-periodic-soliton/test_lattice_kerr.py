# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Pytest suite isolating the exact 1D lattice equations of the Wakis FIT
Kerr/Raman update (`wakis.nonlinear.NonlinearMixin._one_step_nonlinear`):

- B0: Variable-projection complex multi-tone fitter (`fit_tones`) on a synthetic
  4-tone signal with a 3-tone mutation check.
- B1: Third-harmonic generation (`run_thg`) locked wave against the lattice
  Green function and wrong references (`lagged`, `continuous`, `fwd_only`,
  `eps_inf_norm`).
- B2: Fundamental self-phase modulation frequency shift (`run_spm`) against the
  exact lattice root (including cascaded third-harmonic back-action and the 2/3
  Raman weight) and the unidirectional FME/GNLSE roots.
- B3: Stimulated Raman probe gain and direct Raman state `S` beat
  (`run_raman_probe`) against the linearised coupled Stokes/anti-Stokes lattice
  dispersion relation and `H_d(-Omega)`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent
MAPPING_DIR = STUDY_DIR / "mapping_check"
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))
if str(MAPPING_DIR) not in sys.path:
    sys.path.insert(0, str(MAPPING_DIR))

import kerr_check as kc
import run_periodic_soliton as r
from lattice_kerr_check import (
    compute_chi3A2_soliton,
    fit_tones,
    run_raman_probe,
    run_spm,
    run_thg,
)


def _derived_params() -> dict:
    """Return the reference T0 = 15 fs derived parameters dictionary."""
    specs = dict(kc.SPECS)
    specs["T0_s"] = 15.0e-15
    return r.compute_derived_parameters(specs)


def test_fit_tones_synthetic() -> None:
    """
    Verify variable-projection `fit_tones` on a 4-tone synthetic signal plus noise.

    Constructs `y(t) = sum_{j=0}^3 b_j exp(i lam_j t) + noise` on `t in [0, 300 fs]`
    with two real frequencies, one growing complex frequency (`Im(lam) < 0`),
    and one decaying complex frequency (`Im(lam) > 0`), plus `1e-12` Gaussian
    noise. Verifies recovery of `lam` to `< 1e-9` relative error and checks that
    a 3-tone mutation fails with relative residual `> 1e-3`.
    """
    t = np.linspace(0.0, 300.0e-15, 600)
    lam_true = np.array(
        [
            2.0 * np.pi * 195.0e12 + 0.0j,
            -2.0 * np.pi * 135.0e12 + 0.0j,
            2.0 * np.pi * 78.0e12 - 1j * 3.2e12,
            -2.0 * np.pi * 52.0e12 + 1j * 2.8e12,
        ],
        dtype=complex,
    )
    b_true = np.array(
        [1.0 + 0.2j, -0.45 + 0.35j, 0.25 - 0.15j, 0.30 + 0.20j],
        dtype=complex,
    )
    y_clean = np.exp(1j * np.outer(t, lam_true)) @ b_true

    rng = np.random.default_rng(12345)
    noise = 1.0e-12 * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))
    y = y_clean + noise

    lam0 = lam_true * np.array([1.008, 0.992, 1.012, 0.989], dtype=complex)
    lam_fit, _, rel_res = fit_tones(t, y, lam0)

    rel_lam_err = float(np.max(np.abs(lam_fit - lam_true) / np.abs(lam_true)))
    assert rel_lam_err < 1.0e-9  # reason: noise level 1e-12 and well-separated tones
    assert rel_res < 1.0e-9  # reason: noise level 1e-12 and well-separated tones

    # Mutation check: omitting the 4th tone leaves its signal energy unmodelled
    _, _, rel_res_3tones = fit_tones(t, y, lam0[:3])
    assert (
        rel_res_3tones > 1.0e-3
    )  # reason: the missing tone carries > 1e-2 of the signal


def test_thg_locked_matches_lattice_green() -> None:
    """
    Verify locked third-harmonic amplitude `E_3` against the exact lattice Green function.

    Runs `SolverFIT3D` on a 1D periodic box for `120 fs` both with the dispersive
    Lorentz host (`host=True, chi3A2=1e-5`) and without (`host=False, chi3A2=1e-6`),
    and verifies that the measured locked wave matches `E3_pred['exact']` within
    `1e-3` while rejecting `lagged`, `continuous`, `eps_inf_norm`, and (with host)
    `fwd_only` by `> 1e-2`.
    """
    params = _derived_params()
    dt = float(params["dt_s"])
    n_steps = round(120.0e-15 / dt)

    for host, chi3A2 in ((True, 1.0e-5), (False, 1.0e-6)):
        res = run_thg(params, host=host, chi3A2=chi3A2, n_steps=n_steps)
        rel_err = res["rel_err"]

        assert (
            rel_err["exact"] < 1.0e-3
        )  # reason: neglected terms are O(chi3 A^2) ~ 1e-5 XPM/SPM residues and the fit error
        assert (
            rel_err["lagged"] > 1.0e-2
        )  # reason: explicit one-step-lagged update shifts phase by 3 * w1 * dt
        assert (
            rel_err["continuous"] > 1.0e-2
        )  # reason: continuum Green function omits lattice dispersion
        assert (
            rel_err["eps_inf_norm"] > 1.0e-2
        )  # reason: multiplying p3 by eps_inf mis-scales the nonlinear polarization
        if host:
            assert (
                rel_err["fwd_only"] > 1.0e-2
            )  # reason: forward-projected FME/GNLSE Green function omits (3K + k3) / (2 k3)
            assert (
                res["abs_E3_meas_over_fwd_only"] is not None
                and res["abs_E3_meas_over_fwd_only"] > 1.0
            )


def test_spm_shift_matches_lattice() -> None:
    """
    Verify single-mode SPM frequency shift at fixed `K` against the exact lattice root.

    Runs `run_spm` with `host=True`, `f_R in {0, 0.18}`, and
    `chi3A2 in {1e-4, chi3A2_soliton}`. Verifies that `|shift_meas / shift_ex - 1| < 1e-3`,
    that wrong references (`raman_weight_1` for `f_R = 0.18`, `no_three_quarters`,
    `eps_inf_norm`) fail by `> 1e-2`, and that at the soliton peak amplitude
    `chi3A2_soliton` the unidirectional Yee forward dispersion relation differs
    from the exact lattice root by `|shift_yee / shift_ex - 1| > 3e-3`.
    """
    params = _derived_params()
    dt = float(params["dt_s"])
    n_steps = round(200.0e-15 / dt)
    chi3A2_soliton = compute_chi3A2_soliton(params)

    results_by_case: dict[tuple[float, float], dict] = {}
    yee_over_ex_soliton: dict[float, float] = {}

    for f_R in (0.0, 0.18):
        for chi3A2 in (1.0e-4, chi3A2_soliton):
            res = run_spm(
                params,
                host=True,
                f_R=f_R,
                chi3A2=chi3A2,
                n_steps=n_steps,
            )
            results_by_case[(f_R, chi3A2)] = res

            assert (
                abs(res["shift_meas_over_shift_ex_minus_1"]) < 1.0e-3
            )  # reason: neglected O(A^6) cascaded terms and fit error, both below 1e-4 of the shift
            if f_R == 0.18:
                assert (
                    res["rel_err"]["raman_weight_1"] > 1.0e-2
                )  # reason: Raman weight 1 instead of 2/3 (1/2 + H_d(2w)/4)
            assert (
                res["rel_err"]["no_three_quarters"] > 1.0e-2
            )  # reason: omitting the 3/4 degenerate Kerr factor changes the shift by 1/3
            assert (
                res["rel_err"]["eps_inf_norm"] > 1.0e-2
            )  # reason: multiplying p1 by eps_inf mis-scales the Kerr shift

            if abs(chi3A2 - chi3A2_soliton) < 1.0e-12:
                yee_diff = float(res["shift_yee_over_shift_ex_minus_1"])
                yee_over_ex_soliton[f_R] = yee_diff
                assert (
                    abs(yee_diff) > 3.0e-3
                )  # reason: the forward relation drops the O(Delta eps^2) term, relative size ~ Delta eps/(4 n^2) ~ 7e-3 at this amplitude

    # Verify the small-amplitude Raman-to-Kerr shift ratio against 1 - f_R/3 + f_R Re(H_d(2w))/3
    res_fr0 = results_by_case[(0.0, 1.0e-4)]
    res_fr018 = results_by_case[(0.18, 1.0e-4)]
    gamma_ratio_meas = float(
        res_fr018["shift_meas_rad_s"] / res_fr0["shift_meas_rad_s"]
    )
    gamma_ratio_pred = float(res_fr018["gamma_ratio_pred"])
    assert abs(gamma_ratio_meas / gamma_ratio_pred - 1.0) < 1.0e-3


def test_raman_probe_gain_matches_lattice() -> None:
    """
    Verify stimulated Raman probe frequency/gain and direct `S`-beat amplitude for `Q = 3`.

    Runs `run_raman_probe` for `0.8 ps` with `chi3A2_pump = 0.02` and `Q = 3`.
    For each probe harmonic `q in {1, 2, 3}`, verifies that the complex Stokes
    frequency shift matches the coupled lattice prediction within `2e-3`, that
    `conj_H` predicts the opposite gain sign (`rel_err > 1`), and that the
    spatial Fourier mode `q * kappa` of `solver.get_raman_response(0)` matches
    `H_d(-Omega) * (A_p / 2) * (A_s + B)` within `1e-3` while rejecting the
    one-step-lagged reference `S_lagged` by `> 3e-3`.
    """
    params = _derived_params()
    dt = float(params["dt_s"])
    n_steps = round(0.8e-12 / dt)

    res = run_raman_probe(
        params,
        chi3A2_pump=0.02,
        Q=3,
        n_steps=n_steps,
    )

    for q in (1, 2, 3):
        probe = res["probes"][str(q)]
        assert (
            probe["rel_err"]["exact"] < 2.0e-3
        )  # reason: probe-squared and transient terms below 1e-4, fit error
        assert (
            probe["rel_err"]["conj_H"] > 1.0
        )  # reason: conj_H flips the Raman gain sign so Stokes becomes loss
        assert (
            probe["growth_rate_meas_s1"] > 0.0
            and probe["growth_rate_pred_s1"]["conj_H"] < 0.0
        )  # reason: Stokes mode grows while conj_H predicts damping
        assert (
            probe["S_beat_rel_err"]["exact"] < 1.0e-3
        )  # reason: exact centered-ADE transfer function H_d(-Omega)
        assert (
            probe["S_beat_rel_err"]["S_lagged"] > 3.0e-3
        )  # reason: Omega dt ~ 6e-3 rad
