# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Verification and mutation tests for the 1D field-resolved forward Maxwell
equation (FME) model in ``mapping_check/fwd_field.py``.
"""

from __future__ import annotations

import os
import sys

_STUDY_DIR = os.path.dirname(os.path.abspath(__file__))
_MAP_DIR = os.path.join(_STUDY_DIR, "mapping_check")
if _STUDY_DIR not in sys.path:
    sys.path.insert(0, _STUDY_DIR)
if _MAP_DIR not in sys.path:
    sys.path.insert(0, _MAP_DIR)

import fwd_field as ff
import kerr_check as kc
import numpy as np
import run_periodic_soliton as r
from scipy.constants import c
from scipy.fft import rfft


def _build_test_params(t0_fs: float = 15.0) -> dict:
    """Build derived parameters matching ``test_gnl_launch_linear_limit_and_mutation``."""
    return r.compute_derived_parameters(
        {
            "T0_s": float(t0_fs) * 1.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )


def test_fwd_linear_limit_and_mutation():
    """
    Verify linear FME propagation matches linear GNLSE to round-off and fails with continuous dispersion.

    Propagates a band-masked ``sech(T / T0)`` envelope over 1 pass with
    ``chi3_scale=0`` (~100 steps per pass) and compares ``E(L, T)`` with the
    linear ``solve_gnlse`` reference ``E_ref(L, T) = s * Re[A(L, T) * exp(i * (k0d * L - w0 * t))]``
    at ``t = T + beta1 * L``. Asserts relative L2 error ``< 1e-6`` for
    ``k_mode='discrete'`` and ``> 1e-3`` for the ``k_mode='continuous'`` mutation.
    """
    params = _build_test_params(15.0)
    setup_base = ff.fwd_setup(params)
    T = setup_base["T"]
    T0 = float(params["T0_s"])
    I0 = float(params["I0_w_m2"])
    E0 = float(params["E0_v_m"])
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    L = float(params["L_dom_m"])

    a0_raw = np.sqrt(I0) / np.cosh(T / T0) + 0.0j
    a0 = ff.envelope_mask(params, setup_base, a0_raw)

    # Choose dz_scale so solve_fwd_field takes ~100 steps per pass
    dz_scale = float(setup_base["steps_per_pass"]) / 100.0

    res_fwd = ff.solve_fwd_field(
        params,
        a0,
        chi3_scale=0.0,
        n_passes=1,
        dz_scale=dz_scale,
        k_mode="discrete",
    )
    e_fwd = res_fwd["pass_E"][0]

    res_gnl = r.solve_gnlse(
        params,
        A0_override=a0,
        gamma_override=0.0,
        n_passes=1,
        z_max=L,
        record_every_step=False,
    )
    a_final = res_gnl["A_final"]

    # Lab-frame carrier phase k0d * z - w0 * t with t = T + b1 * z in the moving frame
    s = E0 / np.sqrt(I0)
    t_lab = T + b1 * L
    e_ref = s * np.real(a_final * np.exp(1j * (k0d * L - w0 * t_lab)))

    rel_err = float(np.linalg.norm(e_fwd - e_ref) / np.linalg.norm(e_ref))
    # reason: both propagate the same discrete k_d exactly; only round-off remains
    assert rel_err < 1.0e-6

    res_mut = ff.solve_fwd_field(
        params,
        a0,
        chi3_scale=0.0,
        n_passes=1,
        dz_scale=dz_scale,
        k_mode="continuous",
    )
    e_mut = res_mut["pass_E"][0]
    rel_err_mut = float(np.linalg.norm(e_mut - e_ref) / np.linalg.norm(e_ref))
    # reason: k_d - k_cont is O((k dz)^2/24) ~ 1e-3 of k, about 0.1 rad over L
    assert rel_err_mut > 1.0e-3


def test_fwd_coupling_slope_is_shock_factor():
    """
    Verify ``d ln C / d ln omega`` at ``omega_0`` equals ``2 - n_g / n_0`` for ``'cont'`` and fails for ``'const_n'``.

    Compares :func:`coupling_log_slope` for ``coupling='cont'`` against the
    analytical 1D plane-wave shock factor ``2 - n_g / n_0`` (with ``n_g = c * beta_1``
    and ``n_0 = c * k_{0,d} / omega_0``) to ``< 1e-3``, and verifies that the
    ``coupling='const_n'`` control differs by ``> 0.5``.
    """
    params = _build_test_params(15.0)
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    n0 = c * k0d / w0
    n_g = c * b1
    shock_derived = 2.0 - n_g / n0

    slope_cont = ff.coupling_log_slope(params, "cont")
    # reason: central-difference error is O(1e-8)
    assert abs(slope_cont - shock_derived) < 1.0e-3

    slope_const_n = ff.coupling_log_slope(params, "const_n")
    # reason: its slope is 1, and this host has n_g/n0 > 2
    assert abs(slope_const_n - shock_derived) > 0.5


def test_fwd_kerr_matches_gnlse_long_pulse_and_mutation():
    """
    Verify instantaneous Kerr FME matches ``maxwell_1d + c5_disc`` GNLSE at ``T_0 = 60`` fs and fails under coupling mutation.

    Propagates an ``N = 1`` sech pulse at ``T_0 = 60`` fs with ``f_R = 0`` and
    ``coupling='cont'`` over 1 pass, comparing the Maxwell-style Hilbert peak
    intensity against ``solve_gnlse(nonlinear_prefactor='maxwell_1d',
    quintic_c5_m2_w=c5_disc)`` to ``< 3e-3``. Mutating ``coupling_scale = 4 / 3``
    produces a peak intensity gap ``> 2e-2``.
    """
    params = _build_test_params(60.0)
    derived, _ = kc.compute_kerr_derived(params)
    c5_disc = float(derived["c5_disc"])

    setup = ff.fwd_setup(params, coupling="cont")
    T = setup["T"]
    T0 = float(params["T0_s"])
    I0 = float(params["I0_w_m2"])
    a0 = np.sqrt(I0) / np.cosh(T / T0) + 0.0j

    res_u0 = ff.solve_fwd_field(
        params,
        a0,
        f_R=0.0,
        n_passes=1,
        coupling="cont",
    )
    ana_u0 = ff.maxwell_style_pass_analysis(params, res_u0["pass_E"][0], T)
    ipk_u0 = float(ana_u0["i_peak"])

    res_g0 = r.solve_gnlse(
        params,
        f_R=0.0,
        self_steepening=True,
        nonlinear_prefactor="maxwell_1d",
        quintic_c5_m2_w=c5_disc,
        A0_override=a0,
        n_passes=1,
        record_every_step=False,
    )
    ipk_g0 = float(res_g0["pass_i_peak_w_m2"][0])

    gap = ipk_u0 / ipk_g0 - 1.0
    # reason: envelope error O(1/(w0 T0)^2) ~ 2e-4 plus the third-harmonic ripple 2|r3| ~ 1.4e-3 in the Hilbert peak
    assert abs(gap) < 3.0e-3

    res_mut = ff.solve_fwd_field(
        params,
        a0,
        f_R=0.0,
        n_passes=1,
        coupling="cont",
        coupling_scale=4.0 / 3.0,
    )
    ana_mut = ff.maxwell_style_pass_analysis(
        params, res_mut["pass_E"][0], T, fc0_hz=ana_u0["fc0_hz"]
    )
    gap_mut = float(ana_mut["i_peak"]) / ipk_g0 - 1.0
    # reason: N^2 = 4/3 compresses the pulse by tens of percent within 0.7 L_D
    assert abs(gap_mut) > 2.0e-2


def test_fwd_raman_transfer():
    """
    Verify :func:`raman_response` DC mean and ``2 * omega_0`` transfer coefficient and fail under conjugation.

    Evaluates ``S = raman_response(cos(omega_0 * T), H_R)`` on the periodic ``T``
    grid, checks that ``mean(S) == 0.5`` to ``1e-12`` and that the ``rfft(S)``
    bin at ``2 * omega_0`` matches ``N_T * H_R(2 * omega_0) / 4`` to relative
    ``1e-9``. Replacing ``H_R`` by ``conj(H_R)`` misses the ``2 * omega_0``
    check by relative error ``> 1e-3``.
    """
    params = _build_test_params(15.0)
    setup = ff.fwd_setup(params)
    T = setup["T"]
    w_k = setup["w_k"]
    H_R = setup["H_R"]
    N_T = int(params["N_T"])
    w0 = float(params["omega0_rad_s"])

    e_cos = np.cos(w0 * T)
    s_t = ff.raman_response(e_cos, H_R)

    # reason: H_R(0) = 1
    assert abs(float(np.mean(s_t)) - 0.5) < 1.0e-12

    k_2w0 = int(np.argmin(np.abs(w_k - 2.0 * w0)))
    assert abs(float(w_k[k_2w0]) - 2.0 * w0) < 1.0e-6

    s_spec = rfft(s_t)
    expected_2w0 = 0.25 * N_T * H_R[k_2w0]
    rel_err = float(abs(s_spec[k_2w0] - expected_2w0) / abs(expected_2w0))
    # reason: E^2 = 1/2 + cos(2 w0 T)/2
    assert rel_err < 1.0e-9

    s_mut = ff.raman_response(e_cos, np.conj(H_R))
    s_mut_spec = rfft(s_mut)
    rel_err_mut = float(abs(s_mut_spec[k_2w0] - expected_2w0) / abs(expected_2w0))
    # reason: Im H_R(2 w0)/|H_R(2 w0)| is about 2.5e-2
    assert rel_err_mut > 1.0e-3


def test_bfme_off_is_bit_identical():
    """
    Verify default :func:`solve_fwd_field` is bit-identical to ``backward_locked=False`` and differs when enabled.

    Propagates a 15 fs ``sech(T / T0)`` pulse over 1 pass (~50 steps per pass)
    and asserts ``np.array_equal`` between default arguments and explicit
    ``backward_locked=False``, while ``backward_locked=True`` differs by
    relative L2 ``> 1e-6``.
    """
    params = _build_test_params(15.0)
    setup_base = ff.fwd_setup(params)
    T = setup_base["T"]
    T0 = float(params["T0_s"])
    I0 = float(params["I0_w_m2"])
    a0 = np.sqrt(I0) / np.cosh(T / T0) + 0.0j
    dz_scale = float(setup_base["steps_per_pass"]) / 50.0

    res_def = ff.solve_fwd_field(params, a0, n_passes=1, dz_scale=dz_scale)
    res_off = ff.solve_fwd_field(
        params,
        a0,
        n_passes=1,
        dz_scale=dz_scale,
        backward_locked=False,
    )
    assert np.array_equal(res_def["pass_E"][0], res_off["pass_E"][0])
    assert np.array_equal(res_def["E0_field"], res_off["E0_field"])

    res_on = ff.solve_fwd_field(
        params,
        a0,
        n_passes=1,
        dz_scale=dz_scale,
        backward_locked=True,
    )
    rel_diff = float(
        np.linalg.norm(res_on["pass_E"][0] - res_def["pass_E"][0])
        / np.linalg.norm(res_def["pass_E"][0])
    )
    # reason: B/F ~ Delta eps/(4n^2) ~ 1e-3..1e-2 at the soliton peak
    assert rel_diff > 1.0e-6


def test_bfme_cw_nonlinear_wavenumber():
    """
    Verify CW BFME nonlinear wavenumber matches exact ``k_d (sqrt(1 + Delta eps / n_d^2) - 1)`` and FME fails.

    Propagates a monochromatic CW wave ``E = a cos(omega_0 T)`` at ``omega_0``
    with ``chi^(3) a^2 = (8/3) n_0 n_2 I_0`` and ``f_cut_f0 = 2.0`` (masking out
    ``3 * omega_0``) over ``z = 0.05 / dk_exact`` with ``>= 200`` RK4IP steps.
    Asserts ``|dk_meas / dk_exact - 1| < 3e-4`` for ``backward_locked=True`` and
    ``> 3e-3`` for ``backward_locked=False``.
    """
    params = dict(_build_test_params(15.0))
    I0 = float(params["I0_w_m2"])
    E0 = float(params["E0_v_m"])
    n0 = float(params["n_f0"])
    n2 = float(params["n2_m2_w"])
    chi3 = float(params["chi3_m2_v2"])
    w0 = float(params["omega0_rad_s"])
    N_T = int(params["N_T"])

    a = float(np.sqrt((8.0 / 3.0) * n0 * n2 * I0 / chi3))
    a0_cw = np.full(N_T, a * np.sqrt(I0) / E0, dtype=complex)

    setup0 = ff.fwd_setup(params, coupling="cont", f_cut_f0=2.0)
    w_k = setup0["w_k"]
    k_w0 = int(np.argmin(np.abs(w_k - w0)))
    k_3w0 = int(np.argmin(np.abs(w_k - 3.0 * w0)))
    assert abs(float(w_k[k_w0]) - w0) < 1.0e-6
    assert not bool(setup0["mask"][k_3w0])

    kd_w0 = float(setup0["k_d"][k_w0])
    n_d = c * kd_w0 / w0
    delta_eps = 0.75 * chi3 * (a**2)
    dk_exact = kd_w0 * (float(np.sqrt(1.0 + delta_eps / (n_d**2))) - 1.0)

    z_prop = 0.05 / dk_exact
    params_cw = dict(params, L_dom_m=z_prop, n_passes=1)
    setup_cw = ff.fwd_setup(params_cw, coupling="cont", f_cut_f0=2.0)
    dz_scale = min(1.0, float(setup_cw["steps_per_pass"]) / 240.0)

    res_lin = ff.solve_fwd_field(
        params_cw,
        a0_cw,
        f_R=0.0,
        n_passes=1,
        coupling="cont",
        f_cut_f0=2.0,
        dz_scale=dz_scale,
        chi3_scale=0.0,
    )
    res_bfme = ff.solve_fwd_field(
        params_cw,
        a0_cw,
        f_R=0.0,
        n_passes=1,
        coupling="cont",
        f_cut_f0=2.0,
        dz_scale=dz_scale,
        backward_locked=True,
    )
    assert int(res_bfme["steps_per_pass"]) >= 200

    x_lin = rfft(res_lin["pass_E"][0])[k_w0]
    x_bfme = rfft(res_bfme["pass_E"][0])[k_w0]
    dk_meas_bfme = float(-np.angle(x_bfme / x_lin)) / z_prop

    # reason: with x = Delta eps/n_d^2 ~ 3e-2 the locked-B fixed point gives
    # k_d (x/2)/(1 + x/4), which differs from the sqrt by a relative x^2/16 ~ 6e-5; RK4 error negligible
    assert abs(dk_meas_bfme / dk_exact - 1.0) < 3.0e-4

    res_fme = ff.solve_fwd_field(
        params_cw,
        a0_cw,
        f_R=0.0,
        n_passes=1,
        coupling="cont",
        f_cut_f0=2.0,
        dz_scale=dz_scale,
        backward_locked=False,
    )
    x_fme = rfft(res_fme["pass_E"][0])[k_w0]
    dk_meas_fme = float(-np.angle(x_fme / x_lin)) / z_prop

    # reason: it is linear in Delta eps; the missing relative term is
    # Delta eps/(4 n_d^2), about 7e-3 at this amplitude
    assert abs(dk_meas_fme / dk_exact - 1.0) > 3.0e-3


def test_bfme_thg_locked_factor():
    """
    Verify BFME vs FME locked third-harmonic amplitude ratio equals ``2 k_3 / (3 k_1 + k_3)`` and fails against 1.

    Propagates a small-amplitude CW wave (``chi^(3) a^2 = 1e-6``) at ``omega_0``
    with ``f_cut_f0 = 4.0`` and ``coupling='cont'`` over 3 coherence lengths
    ``2 * pi / |dk_disc|``, fits the lab-frame ``3 * omega_0`` bin to
    ``L exp(-i 3 k_{0,d} z) + Fr exp(-i k_3 z)``, and asserts
    ``|(L_b / L_f) / (2 k_3 / (3 k_1 + k_3)) - 1| < 1e-3`` while
    ``|L_b / L_f - 1| > 1e-2``.
    """
    params = dict(_build_test_params(15.0))
    derived, _ = kc.compute_kerr_derived(params)
    k1 = float(derived["k1"])
    k3 = float(derived["k3"])
    dk_disc = float(derived["dk_disc"])
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    chi3 = float(params["chi3_m2_v2"])
    I0 = float(params["I0_w_m2"])
    E0 = float(params["E0_v_m"])
    N_T = int(params["N_T"])

    a = float(np.sqrt(1.0e-6 / chi3))
    a0_cw = np.full(N_T, a * np.sqrt(I0) / E0, dtype=complex)

    l_coh = 2.0 * np.pi / abs(dk_disc)
    n_samp = 24
    z_step = (3.0 * l_coh) / float(n_samp)
    params_thg = dict(params, L_dom_m=z_step, n_passes=n_samp)

    setup = ff.fwd_setup(params_thg, coupling="cont", f_cut_f0=4.0)
    g_b = ff.locked_backward_gain(params_thg, setup)
    w_k = setup["w_k"]
    k_3w0 = int(np.argmin(np.abs(w_k - 3.0 * w0)))
    assert abs(float(w_k[k_3w0]) / (3.0 * w0) - 1.0) < 1.0e-12
    assert bool(setup["mask"][k_3w0])
    assert abs(float(setup["K_lock"][k_3w0]) / (3.0 * k0d) - 1.0) < 1.0e-12
    assert float(g_b[k_3w0]) != 0.0

    res_f = ff.solve_fwd_field(
        params_thg,
        a0_cw,
        f_R=0.0,
        n_passes=n_samp,
        coupling="cont",
        f_cut_f0=4.0,
        backward_locked=False,
    )
    res_b = ff.solve_fwd_field(
        params_thg,
        a0_cw,
        f_R=0.0,
        n_passes=n_samp,
        coupling="cont",
        f_cut_f0=4.0,
        backward_locked=True,
    )

    z_arr = np.arange(0, n_samp + 1, dtype=float) * z_step
    fields_f = [res_f["E0_field"], *res_f["pass_E"]]
    fields_b = [res_b["E0_field"], *res_b["pass_E"]]

    x3_lab_f = np.array(
        [
            rfft(e_z)[k_3w0] * np.exp(-1j * 3.0 * w0 * b1 * z_val)
            for e_z, z_val in zip(fields_f, z_arr)
        ],
        dtype=complex,
    )
    x3_lab_b = np.array(
        [
            rfft(e_z)[k_3w0] * np.exp(-1j * 3.0 * w0 * b1 * z_val)
            for e_z, z_val in zip(fields_b, z_arr)
        ],
        dtype=complex,
    )

    basis = np.column_stack([np.exp(-1j * 3.0 * k0d * z_arr), np.exp(-1j * k3 * z_arr)])
    l_f, _ = np.linalg.lstsq(basis, x3_lab_f, rcond=None)[0]
    l_b, _ = np.linalg.lstsq(basis, x3_lab_b, rcond=None)[0]

    thg_bidir_factor = 2.0 * k3 / (3.0 * k1 + k3)
    ratio = l_b / l_f

    # reason: both are particular solutions of linear driven equations; the
    # only difference is the locked B term; corrections O(chi3 a^2) ~ 1e-6
    assert abs(ratio / thg_bidir_factor - 1.0) < 1.0e-3

    # reason: 2 k3/(3 k1 + k3) differs from 1 by about 0.13 for this host
    assert abs(ratio - 1.0) > 1.0e-2
