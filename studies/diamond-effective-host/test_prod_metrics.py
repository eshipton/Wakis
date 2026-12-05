"""Tests for prod_metrics: the shared Maxwell/BFME/GNLSE reducer must agree with analytic sech results."""

import numpy as np
from scipy.constants import femto, pi

import prod_metrics as pm


def _sech_inputs(n_t=16384, window_fs=4000.0, t0_fs=20.0, lam_nm=1035.0, delay_fs=0.0):
    dt = window_fs * femto / n_t
    tau = (np.arange(n_t) - n_t // 2) * dt
    omega0 = 2 * pi * 299792458.0 / (lam_nm * 1e-9)
    t0 = t0_fs * femto
    env = 1.0 / np.cosh((tau - delay_fs * femto) / t0)
    return dt, tau, omega0, t0, env


def test_real_field_and_envelope_paths_agree_with_analytic_sech():
    dt, tau, omega0, t0, env = _sech_inputs()
    kw = dict(omega0=omega0, t0=t0, w_zdw=1.2 * omega0)
    r_env = pm.reduce_snapshot(env.astype(complex), dt, tau, w_off=omega0, **kw)
    e_real = env * np.cos(omega0 * tau)
    r_real = pm.reduce_snapshot(pm.analytic_from_real(e_real), dt, tau, w_off=0.0, **kw)
    # -40 dB half-width of sech^2(pi t0 Omega / 2): Omega = 2 acosh(100) / (pi t0)
    half_width = 2.0 * np.arccosh(100.0) / (pi * t0)
    for r in (r_env, r_real):
        assert abs(r["P_peak"] - 1.0) < 1e-6
        assert abs(r["omega_c_rad_s"] / omega0 - 1.0) < 1e-6
        # binned edges: within one bin (5e-3 rad/fs) of the analytic edge
        tol = pm.OMEGA_BIN_RAD_FS / femto
        assert abs((omega0 - r["red_edge_rad_s"]) - half_width) < tol
        assert abs((r["blue_edge_rad_s"] - omega0) - half_width) < tol
        # spectral normalisation: input sech peak ESD = 1 (bin average slightly below 1)
        assert 0.98 < np.nanmax(r["esd_binned"]) <= 1.0 + 1e-9
        # temporal -40 dB support of sech^2: |tau| = t0 acosh(100)
        assert abs(-r["tau_lead_s"] - t0 * np.arccosh(100.0)) < 2 * dt
        assert abs(r["tau_trail_s"] - t0 * np.arccosh(100.0)) < 2 * dt
        assert not r["support_fills_window"]


def test_delay_and_wrapped_support_are_tracked():
    # pulse near the window edge: support must be found across the periodic wrap
    dt, tau, omega0, t0, env = _sech_inputs(delay_fs=1990.0)
    env = sum(1.0 / np.cosh((tau - d) / t0) for d in (1990.0 * femto, -2010.0 * femto))
    r = pm.reduce_snapshot(env.astype(complex), dt, tau, w_off=omega0, omega0=omega0, t0=t0, w_zdw=1.2 * omega0)
    assert abs(r["tau_trail_s"] - r["tau_lead_s"] - 2 * t0 * np.arccosh(100.0)) < 3 * dt


def test_centroid_detects_frequency_shift_and_mutation_fails():
    dt, tau, omega0, t0, env = _sech_inputs()
    shift = -0.1 / femto
    u = env * np.exp(-1j * shift * tau)
    r = pm.reduce_snapshot(u, dt, tau, w_off=omega0, omega0=omega0, t0=t0, w_zdw=1.2 * omega0)
    assert abs((r["omega_c_rad_s"] - omega0) - shift) < 1e-4 / femto
    # a wrong sign convention would report +0.1 rad/fs: this must be distinguishable
    assert abs((r["omega_c_rad_s"] - omega0) + shift) > 0.1 / femto
