# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Feasibility prototype (v2): periodic-z Kerr + Raman soliton propagation in 3D
FIT Maxwell (`SolverFIT3D`) versus a split-step Generalized Nonlinear
Schrodinger Equation (GNLSE) reference with exact discrete dispersion,
pulse-length sweep (`T0 = 15, 30, 60 fs`), and resolution check (`dx = 25 nm`
vs `12.5 nm`).

All physical parameters and outputs in this prototype study are illustrative.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Single-thread each worker process so 8 workers pack cleanly onto 8 vCPUs
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.fft import fft, fftfreq, ifft, irfft, rfft
from scipy.signal import hilbert
from scipy.signal.windows import tukey

import wakis
from wakis.dispersive import Lorentz
from wakis.estimate import estimate, preflight
from wakis.nonlinear import KerrMaterial, chi3_to_n2, field_from_intensity


def get_fixed_specs() -> dict[str, float | int | str | list[float] | None]:
    """
    Return the fixed illustrative physical and numerical input parameters.

    Returns
    -------
    dict
        Dictionary of fixed study inputs in SI units:
        - ``label`` : str, ``'illustrative'``
        - ``f0_hz`` : float, carrier frequency [Hz]
        - ``f_p_hz`` : float, Lorentz resonance frequency [Hz]
        - ``delta_eps`` : float, Lorentz oscillator strength [-]
        - ``gamma_p_rad_s`` : float, Lorentz damping rate [rad/s] (0 for lossless pole)
        - ``eps_inf`` : float, high-frequency relative permittivity [-]
        - ``chi3_m2_v2`` : float, Kerr susceptibility [m^2/V^2]
        - ``f_R_raman`` : float, Raman fraction [-]
        - ``tau_1_s`` : float, Raman vibrational period parameter [s]
        - ``tau_2_s`` : float, Raman damping time [s]
        - ``T0_s`` : float, default sech pulse duration parameter [s]
        - ``T0_sweep_fs`` : list of float, pulse durations in sweep [fs]
        - ``dx_m`` : float, baseline grid cell size along x, y, z [m]
        - ``dx_fine_m`` : float, 2x resolution grid cell size [m]
        - ``dx_transverse_m`` : float or None, optional transverse cell size along x and y [m]
        - ``Nx``, ``Ny`` : int, transverse physical cell counts [-]
        - ``courant`` : float, 3D CFL safety factor [-]
        - ``n_passes`` : int, number of periodic domain passes [-]
        - ``domain_ld_multiple`` : float, domain length in units of ``L_D`` [-]
        - ``box_t0_multiple`` : float or None, optional periodic box length in units of ``v_g * T0`` [-]
        - ``T_w_s`` : float, GNLSE periodic time window [s]
        - ``N_T`` : int, GNLSE temporal grid points [-]
        - ``ld_steps_gnlse`` : int, GNLSE steps per dispersion length ``L_D`` [-]
        - ``band_min_hz``, ``band_max_hz`` : float, spectral centroid band [Hz]
        - ``energy_gate_tol`` : float, lossless total energy drift gate [-]
    """
    return {
        "label": "illustrative",
        "f0_hz": 200.0e12,
        "f_p_hz": 120.0e12,
        "delta_eps": 3.0,
        "gamma_p_rad_s": 0.0,
        "eps_inf": 3.9375,
        "chi3_m2_v2": 2.4e-19,
        "f_R_raman": 0.18,
        "tau_1_s": 12.2e-15,
        "tau_2_s": 32.0e-15,
        "T0_s": 15.0e-15,
        "T0_sweep_fs": [15.0, 30.0, 60.0],
        "dx_m": 25.0e-9,
        "dx_fine_m": 12.5e-9,
        "dx_transverse_m": None,
        "Nx": 2,
        "Ny": 2,
        "courant": 0.9,
        "n_passes": 4,
        "domain_ld_multiple": 3.0,
        "box_t0_multiple": None,
        "T_w_s": 1000.0e-15,
        "N_T": 2**14,
        "ld_steps_gnlse": 2000,
        "band_min_hz": 120.0e12,
        "band_max_hz": 300.0e12,
        "energy_gate_tol": 1.0e-3,
    }


def continuous_lorentz_dispersion(
    omega: float,
    eps_inf: float,
    delta_eps: float,
    omega_p: float,
    gamma_p: float,
) -> tuple[float, float, float, float]:
    """
    Compute continuous propagation constant and derivatives for a Lorentz medium.

    Evaluates ``beta(omega) = (omega / c) * Re[sqrt(eps(omega))]`` and its first
    three derivatives ``(beta1, beta2, beta3)`` with respect to angular
    frequency ``omega`` [rad/s] analytically from::

        eps(omega) = eps_inf + delta_eps * omega_p^2 / (omega_p^2 - omega^2 + i * gamma_p * omega).

    Parameters
    ----------
    omega : float
        Angular frequency [rad/s].
    eps_inf : float
        Background high-frequency relative permittivity [-].
    delta_eps : float
        Lorentz pole oscillator strength [-].
    omega_p : float
        Lorentz pole resonance angular frequency [rad/s].
    gamma_p : float
        Lorentz pole damping rate [rad/s].

    Returns
    -------
    beta0 : float
        Continuous wavenumber ``beta(omega)`` [rad/m].
    beta1 : float
        Inverse group velocity ``d beta / d omega`` [s/m].
    beta2 : float
        Group-velocity dispersion ``d^2 beta / d omega^2`` [s^2/m].
    beta3 : float
        Third-order dispersion ``d^3 beta / d omega^3`` [s^3/m].
    """
    w = float(omega)
    s = float(delta_eps) * (float(omega_p) ** 2)
    denom = float(omega_p) ** 2 - w**2 + 1j * float(gamma_p) * w
    d1 = -2.0 * w + 1j * float(gamma_p)
    d2 = -2.0

    eps = float(eps_inf) + s / denom
    eps1 = -s * d1 / (denom**2)
    eps2 = s * (2.0 * (d1**2) / (denom**3) - d2 / (denom**2))
    eps3 = s * (-6.0 * (d1**3) / (denom**4) + 6.0 * d1 * d2 / (denom**3))

    n = np.sqrt(eps)
    n1 = 0.5 * eps1 / n
    n2 = 0.5 * eps2 / n - 0.25 * (eps1**2) / (eps**1.5)
    n3 = (
        0.5 * eps3 / n
        - 0.75 * eps1 * eps2 / (eps**1.5)
        + 0.375 * (eps1**3) / (eps**2.5)
    )

    beta0 = float(np.real((w / c) * n))
    beta1 = float(np.real((n + w * n1) / c))
    beta2 = float(np.real((2.0 * n1 + w * n2) / c))
    beta3 = float(np.real((3.0 * n2 + w * n3) / c))
    return beta0, beta1, beta2, beta3


def solve_discrete_k_grid(
    material: KerrMaterial,
    omega_grid: np.ndarray | float,
    dz: float,
    dt: float,
    omega_p: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve the 1D discrete Maxwell-Lorentz dispersion relation for ``k_d(omega)``.

    For 1D propagation along ``z``, the discrete FIT/Yee relation coupled to
    the lossless Lorentz ADE is::

        sin^2(k * dz / 2) / dz^2 = eps_d(omega, dt) * sin^2(omega * dt / 2) / (c * dt)^2

    with ``eps_d(omega, dt) = material.epsilon_linear_discrete(omega / (2*pi), dt)``.
    Within the propagating upper polariton passband (``omega > omega_p``,
    ``eps_d > 0``, ``0 < omega * dt < pi``, and ``rhs * dz^2 < 1``), brackets
    the root in ``(0, pi / dz)`` near the continuous wavenumber ``k_cont`` and
    polishes ``k_d(omega)`` with Newton iterations.

    Parameters
    ----------
    material : KerrMaterial
        Material carrying ``eps_inf`` and the linear Lorentz pole.
    omega_grid : ndarray or float
        Angular frequency array [rad/s].
    dz : float
        Longitudinal cell size [m].
    dt : float
        Maxwell time step [s].
    omega_p : float, optional
        Lorentz pole resonance frequency [rad/s] used to identify the upper
        polariton branch. Default ``0.0``.

    Returns
    -------
    k_d : ndarray
        Discrete wavenumber ``k_d(omega)`` [rad/m] on the propagating passband
        (zero outside the passband).
    passband : ndarray of bool
        Boolean mask indicating frequencies in the propagating passband.
    """
    omega_arr = np.atleast_1d(np.asarray(omega_grid, dtype=float))
    dz_f = float(dz)
    dt_f = float(dt)
    wp_f = float(omega_p)

    # Guard against exact division by zero at the lossless resonance omega == omega_p
    f_raw = omega_arr / (2.0 * np.pi)
    f_safe = np.where(f_raw > 1.0, f_raw, 1.0)
    if wp_f > 0.0:
        fp_hz = wp_f / (2.0 * np.pi)
        near_pole = np.abs(f_safe - fp_hz) < 1.0e5
        f_safe = np.where(near_pole, fp_hz + 1.0e5, f_safe)

    eps_d = np.real(
        np.asarray(material.epsilon_linear_discrete(f_safe, dt_f), dtype=complex)
    )
    sin_w = np.sin(0.5 * omega_arr * dt_f)
    rhs = eps_d * ((sin_w / (c * dt_f)) ** 2)

    passband = (
        (omega_arr > wp_f * (1.0 + 1.0e-7))
        & (eps_d > 1.0e-9)
        & (omega_arr * dt_f < np.pi)
        & (rhs * (dz_f**2) < 1.0 - 1.0e-12)
    )

    k_d = np.zeros_like(omega_arr, dtype=float)
    if np.any(passband):
        rhs_pb = rhs[passband]
        s_arg = np.clip(np.sqrt(np.maximum(rhs_pb, 0.0)) * dz_f, 0.0, 1.0 - 1.0e-15)
        # Initial bracketed guess from analytic inverse inside (0, pi / dz),
        # polished with Newton steps on g(k) = sin^2(k dz / 2) / dz^2 - rhs = 0
        k_val = (2.0 / dz_f) * np.arcsin(s_arg)
        for _ in range(6):
            sin_half = np.sin(0.5 * k_val * dz_f)
            cos_half = np.cos(0.5 * k_val * dz_f)
            res = (sin_half / dz_f) ** 2 - rhs_pb
            jac = (sin_half * cos_half) / dz_f
            step = np.divide(
                res, jac, out=np.zeros_like(res), where=np.abs(jac) > 1.0e-30
            )
            k_val = np.clip(k_val - step, 0.0, (np.pi - 1.0e-9) / dz_f)
        k_d[passband] = k_val

    return k_d, passband


def discrete_yee_dispersion(
    material: KerrMaterial,
    omega0: float,
    dz: float,
    dt: float,
    rel_step: float = 1.0e-3,
) -> tuple[float, float, float, float]:
    """
    Compute 1D Yee discrete wavenumber and dispersion derivatives along z.

    Solves the 1D Yee/FIT dispersion relation::

        sin^2(k * dz / 2) / dz^2 = eps_d(omega, dt) * sin^2(omega * dt / 2) / (c * dt)^2

    for ``k_d(omega)`` near ``omega0`` using :func:`solve_discrete_k_grid`
    and evaluates ``(beta1, beta2, beta3)`` at ``omega0`` via 5-point central
    finite differences.

    Parameters
    ----------
    material : KerrMaterial
        Material carrying ``eps_inf`` and the linear Lorentz pole.
    omega0 : float
        Carrier angular frequency [rad/s].
    dz : float
        Longitudinal grid spacing [m].
    dt : float
        Solver time step [s].
    rel_step : float, optional
        Relative frequency step ``d_omega / omega0`` [-] for finite differences.
        Default ``1.0e-3``.

    Returns
    -------
    k0_disc : float
        Discrete wavenumber ``k_d(omega0)`` [rad/m].
    beta1 : float
        Discrete ``dk_d / d omega`` at ``omega0`` [s/m].
    beta2 : float
        Discrete ``d^2 k_d / d omega^2`` at ``omega0`` [s^2/m].
    beta3 : float
        Discrete ``d^3 k_d / d omega^3`` at ``omega0`` [s^3/m].
    """
    dw = float(rel_step) * float(omega0)
    offsets = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * dw
    omegas = float(omega0) + offsets
    omega_p = float(material.poles[0].omega_0) if material.poles else 0.0
    k_vals, pb = solve_discrete_k_grid(material, omegas, dz, dt, omega_p=omega_p)
    if not np.all(pb):
        raise RuntimeError(
            "Carrier stencil frequencies fell outside discrete passband."
        )

    k_m2, k_m1, k_0, k_p1, k_p2 = k_vals
    beta1 = float((-k_p2 + 8.0 * k_p1 - 8.0 * k_m1 + k_m2) / (12.0 * dw))
    beta2 = float(
        (-k_p2 + 16.0 * k_p1 - 30.0 * k_0 + 16.0 * k_m1 - k_m2) / (12.0 * dw**2)
    )
    beta3 = float((k_p2 - 2.0 * k_p1 + 2.0 * k_m1 - k_m2) / (2.0 * dw**3))
    return float(k_0), beta1, beta2, beta3


def discrete_yee_impedance(
    omega: np.ndarray | float,
    k: np.ndarray | float,
    dx: float,
    dt: float,
) -> np.ndarray:
    """
    Compute the 1D discrete Yee wave impedance from the discrete Faraday law.

    Evaluates::

        Z_d(omega, k) = mu_0 * (dx / dt) * sin(omega * dt / 2) / sin(k * dx / 2)

    which approaches ``mu_0 * omega / k = Z_0 / n`` in the continuum limit
    ``dx, dt -> 0`` at fixed ``(omega, k)``.

    Parameters
    ----------
    omega : ndarray or float
        Angular frequency array or scalar [rad/s].
    k : ndarray or float
        Discrete wavenumber array or scalar [rad/m].
    dx : float
        Longitudinal cell size [m].
    dt : float
        Solver time step [s].

    Returns
    -------
    ndarray
        Discrete Yee wave impedance ``Z_d`` [Ohm].
    """
    w_arr = np.asarray(omega, dtype=float)
    k_arr = np.asarray(k, dtype=float)
    dx_f = float(dx)
    dt_f = float(dt)
    return np.asarray(
        mu_0 * (dx_f / dt_f) * np.sin(0.5 * w_arr * dt_f) / np.sin(0.5 * k_arr * dx_f),
        dtype=float,
    )


def spectral_launch_modes(
    params: dict,
    material: KerrMaterial,
    source: str = "temporal",
    z_e_phys: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Build periodic-box DFT modes ``(k_m, w_m, a_m, vg_m)`` for spectral Maxwell launch.

    For a periodic domain of length ``L = L_dom``, evaluates the discrete
    wavenumbers ``k_m = 2 * pi * m / L`` (``m = 1 .. Nz // 2``), inverts
    :func:`solve_discrete_k_grid` on the upper polariton passband to obtain
    ``w_m`` solving ``k_d(w_m) = k_m`` and group velocity
    ``vg_m = d w / d k_d``, verifies strict monotonicity on the upper branch,
    and computes mode amplitudes ``a_m`` for ``source in {'temporal', 'spatial'}``
    keeping only modes inside the passband with ``|a_m| > 1e-12 * max|a|``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    material : KerrMaterial
        Dispersive Kerr material carrying ``eps_inf`` and the Lorentz pole.
    source : {'temporal', 'spatial'}, optional
        Mode amplitude source:
        - ``'temporal'``: analytic transform ``E^(w)`` of
          ``E(z_c, t) = E0 * sech(t / T0) * cos(omega0 * t)`` with Jacobian
          ``a_m = (2 * vg(w_m) / L) * E^(w_m)`` [V/m].
        - ``'spatial'``: complex ``rfft`` coefficients (factor ``2 / Nz`` for
          ``m > 0``, phase referenced to ``z_c``) of the spatial snapshot
          ``ex_phys`` [V/m].
    z_e_phys : ndarray, optional
        Physical ``E_x`` edge coordinates ``z_e`` [m] of length ``Nz``. If
        ``None``, defaults to ``np.arange(Nz, dtype=float) * dx``.
        The optional key ``params['launch_k_shift_rad_m']`` [rad/m] (default 0)
        gives each box mode the frequency ``w_m`` solving
        ``k_d(w_m) + k_shift = k_m`` (uniform nonlinear wavenumber of a
        soliton, ``gamma * I0 / 2``), so the launch carries the Kerr shift.
        The optional key ``params['launch_mode_override']`` (mapping with keys
        ``'k_m'``, ``'w_m'``, ``'a_m'``, ``'vg_m'``), when not ``None``,
        returns copies of those precomputed mode arrays directly.

    Returns
    -------
    dict of str to ndarray
        Dictionary with keys:
        - ``'k_m'`` : ndarray, mode wavenumbers [rad/m]
        - ``'w_m'`` : ndarray, discrete mode angular frequencies [rad/s]
        - ``'a_m'`` : ndarray, mode amplitudes referenced to ``z_c`` [V/m]
        - ``'vg_m'`` : ndarray, discrete mode group velocities [m/s]

    Raises
    ------
    ValueError
        If ``source`` is not ``'temporal'`` or ``'spatial'``.
    RuntimeError
        If the discrete passband is empty or ``k_d(omega)`` is not strictly
        monotonic on the upper polariton branch.
    """
    if source not in ("temporal", "spatial"):
        raise ValueError(
            f"Unknown source={source!r}; expected 'temporal' or 'spatial'."
        )
    override = params.get("launch_mode_override")
    if override is not None:
        return {
            key: np.array(override[key], copy=True)
            for key in ("k_m", "w_m", "a_m", "vg_m")
        }

    Nz = int(params["Nz"])
    dx = float(params["dx_m"])
    dt = float(params["dt_s"])
    L_dom = float(params["L_dom_m"])
    omega0 = float(params["omega0_rad_s"])
    omega_p = (
        float(material.poles[0].omega_0)
        if material.poles
        else float(params.get("omega_p_rad_s", 0.0))
    )
    T0 = float(params["T0_s"])
    E0 = float(params["E0_v_m"])
    vg = float(params["vg_m_s"])
    k0 = float(params["k0_rad_m"])
    k_probe = int(params["k_probe"])

    w_min_scan = omega_p * (1.0 + 1.0e-7) if omega_p > 0.0 else 1.0e9
    w_max_scan = (np.pi - 1.0e-7) / dt
    w_scan = np.linspace(w_min_scan, w_max_scan, 8192)
    _, pb_scan = solve_discrete_k_grid(material, w_scan, dx, dt, omega_p=omega_p)
    idx_pb = np.flatnonzero(pb_scan)
    if idx_pb.size < 2:
        raise RuntimeError("Discrete upper-polariton passband is empty.")

    # Polish passband edges by bisection so low-k and high-k modes are bracketed
    lo_a = float(w_scan[max(0, int(idx_pb[0]) - 1)])
    lo_b = float(w_scan[int(idx_pb[0])])
    if not pb_scan[max(0, int(idx_pb[0]) - 1)]:
        for _ in range(60):
            mid = 0.5 * (lo_a + lo_b)
            _, pb_m = solve_discrete_k_grid(material, mid, dx, dt, omega_p=omega_p)
            if pb_m[0]:
                lo_b = mid
            else:
                lo_a = mid

    hi_a = float(w_scan[int(idx_pb[-1])])
    hi_b = float(w_scan[min(w_scan.size - 1, int(idx_pb[-1]) + 1)])
    if not pb_scan[min(w_scan.size - 1, int(idx_pb[-1]) + 1)]:
        for _ in range(60):
            mid = 0.5 * (hi_a + hi_b)
            _, pb_m = solve_discrete_k_grid(material, mid, dx, dt, omega_p=omega_p)
            if pb_m[0]:
                hi_a = mid
            else:
                hi_b = mid

    # Cosine-clustered grid in [lo_b, hi_a] resolves square-root singularities near k -> 0 and k -> pi/dx
    s_grid = np.linspace(0.0, np.pi, 65536)
    w_fine = 0.5 * (lo_b + hi_a) - 0.5 * (hi_a - lo_b) * np.cos(s_grid)
    k_fine, pb_fine = solve_discrete_k_grid(material, w_fine, dx, dt, omega_p=omega_p)
    w_pb = w_fine[pb_fine]
    k_pb = k_fine[pb_fine]

    if (
        w_pb.size < 2
        or not np.all(np.diff(w_pb) > 0.0)
        or not np.all(np.diff(k_pb) > 0.0)
    ):
        raise RuntimeError(
            "Discrete dispersion k_d(omega) is not strictly monotonic on the upper passband."
        )

    vg_pb = np.gradient(w_pb, k_pb)

    m_all = np.arange(1, Nz // 2 + 1, dtype=int)
    k_all = 2.0 * np.pi * m_all.astype(float) / L_dom
    in_pb = (k_all >= k_pb[0]) & (k_all <= k_pb[-1])
    m_pb = m_all[in_pb]
    k_m = k_all[in_pb]
    # Optional uniform nonlinear wavenumber shift (soliton launch): k_m = k_d(w_m) + k_shift
    k_shift = float(params.get("launch_k_shift_rad_m", 0.0))
    w_m = np.interp(k_m - k_shift, k_pb, w_pb)
    _, pb_check = solve_discrete_k_grid(material, w_m, dx, dt, omega_p=omega_p)
    m_pb = m_pb[pb_check]
    k_m = k_m[pb_check]
    w_m = w_m[pb_check]
    vg_m = np.interp(k_m - k_shift, k_pb, vg_pb)

    if source == "temporal":

        def _sech(x: np.ndarray) -> np.ndarray:
            ax = np.minimum(np.abs(x), 700.0)
            return 2.0 * np.exp(-ax) / (1.0 + np.exp(-2.0 * ax))

        e_hat = (
            0.5
            * np.pi
            * T0
            * E0
            * (
                _sech(0.5 * np.pi * (w_m - omega0) * T0)
                + _sech(0.5 * np.pi * (w_m + omega0) * T0)
            )
        )
        a_m = (2.0 * vg_m / L_dom) * e_hat
    else:
        z_e = (
            np.arange(Nz, dtype=float) * dx
            if z_e_phys is None
            else np.asarray(z_e_phys, dtype=float)
        )
        z_c = float(z_e[k_probe])
        dz_rel = (z_e - z_c + 0.5 * L_dom) % L_dom - 0.5 * L_dom
        ex_phys = (E0 / np.cosh(dz_rel / (vg * T0))) * np.cos(k0 * (z_e - z_c))
        x_rfft = rfft(ex_phys)
        a_m = (2.0 / float(Nz)) * np.conj(x_rfft[m_pb]) * np.exp(-1j * k_m * z_c)

    max_a = float(np.max(np.abs(a_m))) if a_m.size else 0.0
    keep = np.abs(a_m) > 1.0e-12 * max_a
    return {
        "k_m": k_m[keep],
        "w_m": w_m[keep],
        "a_m": a_m[keep],
        "vg_m": vg_m[keep],
    }


def envelope_spectrum(
    A: np.ndarray,
    T: np.ndarray,
    Omega: np.ndarray | float,
) -> np.ndarray:
    """
    Evaluate the envelope spectrum ``Atil(Omega) = sum_n A(T_n) exp(+i * Omega * T_n) * dT``.

    For arbitrary ``Omega``, computes the direct Riemann sum vectorised in
    chunks of at most 64 ``Omega`` values to bound working memory. When
    ``Omega`` equals the ``fftshift``-ordered FFT frequency grid of ``T``,
    evaluates the equivalent exact DFT identity
    ``N_T * dT * exp(+i * Omega * T[0]) * fftshift(ifft(A))``.

    Parameters
    ----------
    A : ndarray of complex
        Complex temporal envelope ``A(T)`` [W^(1/2)/m] of length ``N_T``.
    T : ndarray of float
        Uniform temporal grid ``T`` [s] of length ``N_T``.
    Omega : ndarray or float
        Angular frequency offset(s) ``omega - omega0`` [rad/s].

    Returns
    -------
    ndarray of complex
        Complex spectral envelope ``Atil(Omega)`` [W^(1/2)*s/m] with the shape
        of ``np.atleast_1d(Omega)``.
    """
    a_arr = np.asarray(A, dtype=complex)
    t_arr = np.asarray(T, dtype=float)
    omega_arr = np.atleast_1d(np.asarray(Omega, dtype=float))
    n_t = t_arr.size
    if n_t < 2 or omega_arr.size == 0:
        return np.zeros(omega_arr.shape, dtype=complex)
    dT = float(t_arr[n_t // 2 + 1] - t_arr[n_t // 2])

    if omega_arr.ndim == 1 and omega_arr.size == n_t:
        omega_fft_shift = np.fft.fftshift(2.0 * np.pi * fftfreq(n_t, d=dT))
        if np.allclose(omega_arr, omega_fft_shift, rtol=1.0e-12, atol=0.0):
            return (
                (n_t * dT)
                * np.exp(1j * omega_arr * float(t_arr[0]))
                * np.fft.fftshift(ifft(a_arr))
            )

    out = np.empty(omega_arr.shape, dtype=complex)
    omega_flat = omega_arr.ravel()
    out_flat = out.ravel()
    a_dt = a_arr * dT
    t_1j = 1j * t_arr
    chunk = 64
    for start in range(0, omega_flat.size, chunk):
        stop = min(start + chunk, omega_flat.size)
        out_flat[start:stop] = (
            np.exp(omega_flat[start:stop, None] * t_1j[None, :]) @ a_dt
        )
    return out


def ridge_phase_from_pair(
    params: dict,
    A_in: np.ndarray,
    A_out: np.ndarray,
    *,
    psi_ref: np.ndarray | None = None,
    power_floor: float = 1.0e-6,
) -> dict:
    """
    Extract the one-pass nonlinear phase ridge ``psi(Omega)`` [rad] from ``(A_in, A_out)``.

    Evaluates ``Ai = envelope_spectrum(A_in, T, Omega)`` and
    ``Ao = envelope_spectrum(A_out, T, Omega)`` on
    ``Omega = fftshift(2 * pi * fftfreq(N_T, dT))``, removes the linear
    discrete dispersion phase ``D(Omega) * L = [k_d(w0 + Omega) - k0d - Omega * b1] * L``
    on the upper polariton passband via
    ``raw = angle(Ao * conj(Ai) * exp(-1j * D * L))``, unwraps outward from
    ``i0 = argmin|Omega|`` across the contiguous region where both ``|Ai|^2``
    and ``|Ao|^2`` are at least ``power_floor`` times their respective maxima
    inside the passband, and extends constantly outside that region.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    A_in : ndarray of complex
        Input envelope ``A(0, T)`` [W^(1/2)/m] on the GNLSE ``T`` grid.
    A_out : ndarray of complex
        Output envelope ``A(L, T)`` [W^(1/2)/m] after one domain length ``L``.
    psi_ref : ndarray of float, optional
        Reference ridge phase ``psi_ref(Omega)`` [rad] on the same ``Omega``
        grid. When given, unwraps ``angle(exp(1j * (raw - psi_ref)))`` outward
        from ``i0`` and adds it to ``psi_ref``. Default ``None``.
    power_floor : float, optional
        Relative spectral power threshold ``|A_hat|^2 / max|A_hat|^2`` [-]
        defining the contiguous ridge region. Default ``1.0e-6``.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``'Omega_rad_s'`` : ndarray, shifted frequency offset grid [rad/s]
        - ``'psi_rad'`` : ndarray, unwrapped nonlinear phase ridge [rad]
        - ``'region_lo'`` : int, inclusive start index of contiguous region [-]
        - ``'region_hi'`` : int, exclusive stop index of contiguous region [-]
        - ``'psi_at_0_rad'`` : float, nonlinear phase ``psi(Omega[i0])`` [rad]
    """
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    L = float(params["L_dom_m"])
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
        chi3=float(params["chi3_m2_v2"]),
        f_R=0.0,
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )

    Omega = np.fft.fftshift(2.0 * np.pi * fftfreq(N_T, d=dT))
    Ai = envelope_spectrum(A_in, T, Omega)
    Ao = envelope_spectrum(A_out, T, Omega)

    k_d, pb = solve_discrete_k_grid(mat, w0 + Omega, dz, dt, omega_p=omega_p)
    D = np.zeros_like(Omega, dtype=float)
    D[pb] = k_d[pb] - k0d - Omega[pb] * b1

    raw = np.zeros_like(Omega, dtype=float)
    raw[pb] = np.angle(Ao[pb] * np.conj(Ai[pb]) * np.exp(-1j * D[pb] * L))

    p_i = np.abs(Ai) ** 2
    p_o = np.abs(Ao) ** 2
    floor = float(power_floor)
    valid = (
        (p_i >= floor * float(np.max(p_i))) & (p_o >= floor * float(np.max(p_o))) & pb
    )

    i0 = int(np.argmin(np.abs(Omega)))
    if not valid[i0]:
        raise RuntimeError(
            "Carrier frequency Omega=0 lies outside the valid power/passband region."
        )
    lo = i0
    while lo > 0 and valid[lo - 1]:
        lo -= 1
    hi = i0 + 1
    while hi < N_T and valid[hi]:
        hi += 1

    psi = np.empty_like(Omega, dtype=float)
    if psi_ref is None:
        psi_disp = np.empty(hi - lo, dtype=float)
        psi_disp[i0 - lo :] = np.unwrap(raw[i0:hi])
        psi_disp[: i0 - lo + 1] = np.unwrap(raw[lo : i0 + 1][::-1])[::-1]

        phi_oi = np.zeros_like(Omega, dtype=float)
        phi_oi[pb] = np.angle(Ao[pb] * np.conj(Ai[pb]))
        phi_unw = np.empty(hi - lo, dtype=float)
        phi_unw[i0 - lo :] = np.unwrap(phi_oi[i0:hi])
        phi_unw[: i0 - lo + 1] = np.unwrap(phi_oi[lo : i0 + 1][::-1])[::-1]
        psi_sol = (
            float(raw[i0])
            + (phi_unw - float(phi_oi[i0]))
            - (D[lo:hi] - float(D[i0])) * L
        )

        step_disp = (
            float(np.max(np.abs(np.angle(np.exp(1j * np.diff(raw[lo:hi]))))))
            if hi - lo > 1
            else 0.0
        )
        step_sol = (
            float(np.max(np.abs(np.angle(np.exp(1j * np.diff(phi_oi[lo:hi]))))))
            if hi - lo > 1
            else 0.0
        )
        psi[lo:hi] = psi_disp if step_disp <= step_sol else psi_sol
    else:
        psi_ref_arr = np.asarray(psi_ref, dtype=float)
        d = np.angle(np.exp(1j * (raw - psi_ref_arr)))
        d_unw = np.empty_like(Omega, dtype=float)
        d_unw[i0:hi] = np.unwrap(d[i0:hi])
        d_unw[lo : i0 + 1] = np.unwrap(d[lo : i0 + 1][::-1])[::-1]
        psi[lo:hi] = psi_ref_arr[lo:hi] + d_unw[lo:hi]

    psi[:lo] = psi[lo]
    psi[hi:] = psi[hi - 1]

    return {
        "Omega_rad_s": Omega,
        "psi_rad": psi,
        "region_lo": int(lo),
        "region_hi": int(hi),
        "psi_at_0_rad": float(psi[i0]),
    }


def modes_from_ridge(
    params: dict,
    material: KerrMaterial,
    A0: np.ndarray,
    Omega_ridge: np.ndarray,
    psi_ridge: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Build periodic-box Maxwell launch modes from an envelope ``A0`` and phase ridge ``psi_ridge``.

    Constructs the fine upper-polariton passband grid ``(w_pb, k_pb)``, forms
    the lab-frame nonlinear dispersion ``k_lab(w) = k_pb(w) + psi_ridge(w - w0) / L``,
    inverts ``k_lab(w_m) = 2 * pi * m / L`` for box modes ``m = 1 .. Nz // 2``,
    and computes complex mode amplitudes
    ``a_m = (E0 / sqrt(I0)) * conj(Atil0(w_m - w0)) * vg_m / L`` [V/m] keeping
    modes with ``|a_m| > 1e-12 * max|a_m|``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    material : KerrMaterial
        Dispersive Kerr material carrying ``eps_inf`` and the Lorentz pole.
    A0 : ndarray of complex
        Launch envelope ``A(0, T)`` [W^(1/2)/m] on the GNLSE ``T`` grid.
    Omega_ridge : ndarray of float
        Angular frequency offset grid ``Omega`` [rad/s] for ``psi_ridge``.
    psi_ridge : ndarray of float
        One-pass nonlinear phase ridge ``psi(Omega)`` [rad].

    Returns
    -------
    dict of str to ndarray
        Dictionary with keys ``'k_m'`` [rad/m], ``'w_m'`` [rad/s], ``'a_m'``
        (complex) [V/m], and ``'vg_m'`` [m/s].

    Raises
    ------
    RuntimeError
        If the discrete passband is empty or if ``k_pb`` or ``k_lab`` is not
        strictly increasing on the passband.
    """
    Nz = int(params["Nz"])
    dx = float(params["dx_m"])
    dt = float(params["dt_s"])
    L_dom = float(params["L_dom_m"])
    omega0 = float(params["omega0_rad_s"])
    omega_p = (
        float(material.poles[0].omega_0)
        if material.poles
        else float(params.get("omega_p_rad_s", 0.0))
    )
    E0 = float(params["E0_v_m"])
    I0 = float(params["I0_w_m2"])
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT

    w_min_scan = omega_p * (1.0 + 1.0e-7) if omega_p > 0.0 else 1.0e9
    w_max_scan = (np.pi - 1.0e-7) / dt
    w_scan = np.linspace(w_min_scan, w_max_scan, 8192)
    _, pb_scan = solve_discrete_k_grid(material, w_scan, dx, dt, omega_p=omega_p)
    idx_pb = np.flatnonzero(pb_scan)
    if idx_pb.size < 2:
        raise RuntimeError("Discrete upper-polariton passband is empty.")

    lo_a = float(w_scan[max(0, int(idx_pb[0]) - 1)])
    lo_b = float(w_scan[int(idx_pb[0])])
    if not pb_scan[max(0, int(idx_pb[0]) - 1)]:
        for _ in range(60):
            mid = 0.5 * (lo_a + lo_b)
            _, pb_m = solve_discrete_k_grid(material, mid, dx, dt, omega_p=omega_p)
            if pb_m[0]:
                lo_b = mid
            else:
                lo_a = mid

    hi_a = float(w_scan[int(idx_pb[-1])])
    hi_b = float(w_scan[min(w_scan.size - 1, int(idx_pb[-1]) + 1)])
    if not pb_scan[min(w_scan.size - 1, int(idx_pb[-1]) + 1)]:
        for _ in range(60):
            mid = 0.5 * (hi_a + hi_b)
            _, pb_m = solve_discrete_k_grid(material, mid, dx, dt, omega_p=omega_p)
            if pb_m[0]:
                hi_a = mid
            else:
                hi_b = mid

    s_grid = np.linspace(0.0, np.pi, 65536)
    w_fine = 0.5 * (lo_b + hi_a) - 0.5 * (hi_a - lo_b) * np.cos(s_grid)
    k_fine, pb_fine = solve_discrete_k_grid(material, w_fine, dx, dt, omega_p=omega_p)
    w_pb = w_fine[pb_fine]
    k_pb = k_fine[pb_fine]

    if (
        w_pb.size < 2
        or not np.all(np.diff(w_pb) > 0.0)
        or not np.all(np.diff(k_pb) > 0.0)
    ):
        raise RuntimeError(
            "Discrete dispersion k_d(omega) is not strictly monotonic on the upper passband."
        )

    omega_ridge_arr = np.asarray(Omega_ridge, dtype=float)
    psi_ridge_arr = np.asarray(psi_ridge, dtype=float)
    dw_pb = w_pb - omega0

    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    b2 = float(params["beta2_s2_m"])
    kd_ridge, pb_ridge = solve_discrete_k_grid(
        material, omega0 + omega_ridge_arr, dx, dt, omega_p=omega_p
    )
    d_ridge = np.zeros_like(omega_ridge_arr, dtype=float)
    d_ridge[pb_ridge] = kd_ridge[pb_ridge] - k0d - omega_ridge_arr[pb_ridge] * b1
    d_ho_ridge = np.zeros_like(omega_ridge_arr, dtype=float)
    d_ho_ridge[pb_ridge] = d_ridge[pb_ridge] - 0.5 * b2 * (
        omega_ridge_arr[pb_ridge] ** 2
    )

    i0_r = int(np.argmin(np.abs(omega_ridge_arr)))
    nonconst = np.flatnonzero(np.abs(np.diff(psi_ridge_arr)) > 0.0)
    if nonconst.size > 0 and pb_ridge[i0_r]:
        lo_r = int(nonconst[0])
        hi_r = int(nonconst[-1]) + 2
        while lo_r < i0_r and not pb_ridge[lo_r]:
            lo_r += 1
        while hi_r > i0_r + 1 and not pb_ridge[hi_r - 1]:
            hi_r -= 1
        d_seg = -d_ridge[lo_r:hi_r] * L_dom
        psi_seg = psi_ridge_arr[lo_r:hi_r] - float(psi_ridge_arr[i0_r])
        denom_seg = float(np.dot(d_seg, d_seg))
        alpha = (
            float(np.clip(np.dot(psi_seg, d_seg) / denom_seg, 0.0, 1.0))
            if denom_seg > 0.0
            else 0.0
        )
        d_ho_act = d_ho_ridge.copy()
        d_ho_act[:lo_r] = d_ho_ridge[lo_r]
        d_ho_act[hi_r:] = d_ho_ridge[hi_r - 1]
        d_ho_pb = (k_pb - k0d - dw_pb * b1) - 0.5 * b2 * (dw_pb**2)
        d_ho_pb_act = np.where(
            dw_pb < omega_ridge_arr[lo_r],
            d_ho_ridge[lo_r],
            np.where(
                dw_pb > omega_ridge_arr[hi_r - 1],
                d_ho_ridge[hi_r - 1],
                d_ho_pb,
            ),
        )
        psi_pb = (
            np.interp(
                dw_pb,
                omega_ridge_arr,
                psi_ridge_arr + alpha * d_ho_act * L_dom,
            )
            - alpha * d_ho_pb_act * L_dom
        )
    else:
        psi_pb = np.interp(dw_pb, omega_ridge_arr, psi_ridge_arr)

    k_lab = k_pb + psi_pb / L_dom
    if not np.all(np.diff(k_lab) > 0.0):
        raise RuntimeError(
            "Lab-frame nonlinear dispersion k_lab(omega) is not strictly increasing."
        )

    vg_lab = np.gradient(w_pb, k_lab)
    m_all = np.arange(1, Nz // 2 + 1, dtype=int)
    k_all = 2.0 * np.pi * m_all.astype(float) / L_dom
    in_pb = (k_all >= k_lab[0]) & (k_all <= k_lab[-1])
    k_m = k_all[in_pb]
    w_m = np.interp(k_m, k_lab, w_pb)
    vg_m = np.interp(k_m, k_lab, vg_lab)
    _, pb_check = solve_discrete_k_grid(material, w_m, dx, dt, omega_p=omega_p)
    k_m = k_m[pb_check]
    w_m = w_m[pb_check]
    vg_m = vg_m[pb_check]

    s_scale = E0 / np.sqrt(I0)
    dw_m = w_m - omega0
    max_omega_ridge = float(np.max(np.abs(omega_ridge_arr)))
    in_ridge = np.abs(dw_m) <= max_omega_ridge
    a_m = np.zeros(w_m.shape, dtype=complex)
    if np.any(in_ridge):
        atil0 = envelope_spectrum(A0, T, dw_m[in_ridge])
        a_m[in_ridge] = s_scale * np.conj(atil0) * vg_m[in_ridge] / L_dom

    max_a = float(np.max(np.abs(a_m))) if a_m.size else 0.0
    keep = np.abs(a_m) > 1.0e-12 * max_a
    return {
        "k_m": k_m[keep],
        "w_m": w_m[keep],
        "a_m": np.asarray(a_m[keep], dtype=complex),
        "vg_m": vg_m[keep],
    }


def gnlse_nonlinear_launch_modes(
    params: dict,
    A0: np.ndarray | None = None,
    *,
    gnlse_kwargs: dict | None = None,
    power_floor: float = 1.0e-6,
) -> dict:
    """
    Build GNLSE-consistent ("nonlinear-ridge") Maxwell launch modes over one pass.

    Propagates ``A0`` (default ``sqrt(I0) / cosh(T / T0)``) over one box length
    ``L = L_dom`` with :func:`solve_gnlse`, extracts the nonlinear phase ridge
    via :func:`ridge_phase_from_pair`, and constructs the corresponding periodic
    box modes via :func:`modes_from_ridge`.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    A0 : ndarray of complex, optional
        Initial temporal envelope ``A(0, T)`` [W^(1/2)/m] on the GNLSE ``T``
        grid. Defaults to ``sqrt(I0) / cosh(T / T0) + 0j``.
    gnlse_kwargs : dict, optional
        Additional keyword arguments forwarded to :func:`solve_gnlse`.
    power_floor : float, optional
        Relative spectral power threshold [-] for :func:`ridge_phase_from_pair`.
        Default ``1.0e-6``.

    Returns
    -------
    dict
        Dictionary containing ``'k_m'``, ``'w_m'``, ``'a_m'``, ``'vg_m'``,
        ``'ridge'``, ``'A0'``, and ``'A_L'``.
    """
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    I0 = float(params["I0_w_m2"])
    T0 = float(params["T0_s"])
    L = float(params["L_dom_m"])

    if A0 is None:
        a0_arr = np.sqrt(I0) / np.cosh(T / T0) + 0.0j
    else:
        a0_arr = np.asarray(A0, dtype=complex).copy()

    res = solve_gnlse(
        params,
        A0_override=a0_arr,
        n_passes=1,
        z_max=L,
        record_every_step=False,
        **(gnlse_kwargs or {}),
    )
    a_l = np.asarray(res["A_final"], dtype=complex)
    ridge = ridge_phase_from_pair(params, a0_arr, a_l, power_floor=float(power_floor))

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
    modes = modes_from_ridge(
        params, mat, a0_arr, ridge["Omega_rad_s"], ridge["psi_rad"]
    )
    return {
        **modes,
        "ridge": ridge,
        "A0": a0_arr,
        "A_L": a_l,
    }


def maxwell_envelope_on_gnlse_grid(
    sig_real: np.ndarray,
    t_s: np.ndarray,
    params: dict,
    zeta_m: float,
) -> np.ndarray:
    """
    Recover a complex Maxwell probe envelope on the GNLSE ``T`` grid with absolute timing.

    For a probe trace ``sig_real`` recorded at propagation distance ``zeta_m``
    [m] under ``E(zeta, t) = (E0 / sqrt(I0)) * Re[A(zeta, T) * exp(i * (k0d * zeta - w0 * t))]``
    with ``T = t - b1 * zeta``, extracts the Hilbert baseband envelope,
    conjugates, scales by ``(sqrt(I0) / E0) * exp(-1j * k0d * zeta_m)``, and
    interpolates real and imaginary parts from ``T_rec = t_s - b1 * zeta_m``
    onto ``T = (arange(N_T) - N_T // 2) * dT`` (zero outside).

    Parameters
    ----------
    sig_real : ndarray of float
        Real electric-field probe trace ``E(zeta_m, t)`` [V/m].
    t_s : ndarray of float
        Sample times ``t`` [s] corresponding to ``sig_real``.
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    zeta_m : float
        Propagation distance ``zeta`` [m] from the initial pulse center.

    Returns
    -------
    ndarray of complex
        Complex envelope ``A(zeta_m, T)`` [W^(1/2)/m] of shape ``(N_T,)``.
    """
    w0 = float(params["omega0_rad_s"])
    n0 = float(params["n_f0"])
    I0 = float(params["I0_w_m2"])
    E0 = float(params["E0_v_m"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT

    t_arr = np.asarray(t_s, dtype=float)
    zeta = float(zeta_m)
    _, env, _ = extract_hilbert_envelope(sig_real, t_arr, w0, n0)
    A = np.conj(env) * (np.sqrt(I0) / E0) * np.exp(-1j * k0d * zeta)
    T_rec = t_arr - b1 * zeta
    a_real = np.interp(T, T_rec, A.real, left=0.0, right=0.0)
    a_imag = np.interp(T, T_rec, A.imag, left=0.0, right=0.0)
    return a_real + 1j * a_imag


def align_envelope(
    A_ref: np.ndarray,
    A: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Spectrally shift and phase-align envelope ``A`` to ``A_ref`` on the GNLSE FFT grid.

    Shifts ``A`` in ``T`` spectrally on the periodic FFT grid by the exact
    non-integer ``|A|^2`` centroid difference so its intensity centroid matches
    that of ``A_ref``, then multiplies by ``exp(-1j * angle(vdot(A_ref, A_shift)))``.

    Parameters
    ----------
    A_ref : ndarray of complex
        Reference complex envelope ``A_ref(T)`` [W^(1/2)/m].
    A : ndarray of complex
        Target complex envelope ``A(T)`` [W^(1/2)/m] of the same length.

    Returns
    -------
    A_al : ndarray of complex
        Time- and phase-aligned complex envelope [W^(1/2)/m].
    info : dict of str to float
        Alignment diagnostics:
        - ``'shift_s'`` : float, applied centroid shift [s]
        - ``'phase_rad'`` : float, removed global phase offset [rad]
        - ``'residual'`` : float, relative L2 residual
          ``norm(A_al - A_ref) / norm(A_ref)`` [-]
    """
    a_ref = np.asarray(A_ref, dtype=complex)
    a_in = np.asarray(A, dtype=complex)
    n_t = a_ref.size
    t_w = float(get_fixed_specs()["T_w_s"])
    dT = t_w / float(n_t)
    T = (np.arange(n_t, dtype=float) - (n_t // 2)) * dT

    p_ref = np.abs(a_ref) ** 2
    p_in = np.abs(a_in) ** 2
    t_c_ref = float(np.sum(T * p_ref) / np.sum(p_ref))
    t_c_in = float(np.sum(T * p_in) / np.sum(p_in))
    shift_s = float(t_c_in - t_c_ref)

    omega_fft = 2.0 * np.pi * fftfreq(n_t, d=dT)
    a_shift = fft(ifft(a_in) * np.exp(-1j * omega_fft * shift_s))
    phase_rad = float(np.angle(np.vdot(a_ref, a_shift)))
    a_al = a_shift * np.exp(-1j * phase_rad)
    residual = float(np.linalg.norm(a_al - a_ref) / np.linalg.norm(a_ref))
    return a_al, {
        "shift_s": shift_s,
        "phase_rad": phase_rad,
        "residual": residual,
    }


def compute_derived_parameters(specs: dict | None = None) -> dict:
    """
    Compute all derived physical, dispersive, soliton, and grid parameters.

    Verifies that ``|n(f0) - 1.5| < 1e-9``, that ``|N - 1| < 1e-6``, and that
    discrete ``beta2`` is negative and within 5% of the continuous Lorentz value.

    Parameters
    ----------
    specs : dict, optional
        Fixed input specification dictionary (defaults to :func:`get_fixed_specs`).

    Returns
    -------
    dict
        Complete dictionary of fixed and derived parameters in SI units.

    Raises
    ------
    AssertionError
        If ``|n(f0) - 1.5| >= 1e-9`` or ``|N - 1| >= 1e-6``.
    RuntimeError
        If discrete ``beta2 >= 0`` or differs from continuous ``beta2`` by > 5%.
    """
    cfg = get_fixed_specs() if specs is None else {**get_fixed_specs(), **dict(specs)}

    f0 = float(cfg["f0_hz"])
    omega0 = 2.0 * np.pi * f0
    lam0 = c / f0

    f_p = float(cfg["f_p_hz"])
    omega_p = 2.0 * np.pi * f_p
    delta_eps = float(cfg["delta_eps"])
    gamma_p = float(cfg["gamma_p_rad_s"])
    eps_inf = float(cfg["eps_inf"])

    # Lossless Lorentz formula at f0: eps(f0) = eps_inf + delta_eps * omega_p^2 / (omega_p^2 - omega0^2)
    eps_f0_lossless = eps_inf + delta_eps * (omega_p**2) / (omega_p**2 - omega0**2)
    n0 = float(np.sqrt(eps_f0_lossless))
    assert abs(n0 - 1.5) < 1.0e-9, f"Expected |n(f0) - 1.5| < 1e-9, got n(f0)={n0:.12f}"

    dx = float(cfg["dx_m"])
    dxt_raw = cfg.get("dx_transverse_m")
    courant = float(cfg["courant"])
    if dxt_raw is None:
        dxt = dx
        dt = courant * dx / (c * np.sqrt(3.0))
    else:
        dxt = float(dxt_raw)
        dt = courant / (c * np.sqrt(2.0 / dxt**2 + 1.0 / dx**2))
    courant_1d = c * dt / dx

    pole = Lorentz(delta_eps=delta_eps, omega_0=omega_p, gamma=gamma_p)
    chi3 = float(cfg["chi3_m2_v2"])
    mat_probe = KerrMaterial(
        eps_inf=eps_inf,
        chi3=chi3,
        f_R=float(cfg["f_R_raman"]),
        tau_1=float(cfg["tau_1_s"]),
        tau_2=float(cfg["tau_2_s"]),
        poles=[pole],
    )
    if not mat_probe.is_stable(dt, courant=courant):
        raise RuntimeError(f"Timestep dt={dt:.4e} s is unstable for {mat_probe!r}.")

    n_f0_complex = np.sqrt(mat_probe.epsilon_linear(f0))

    k0_cont, beta1_cont, beta2_cont, beta3_cont = continuous_lorentz_dispersion(
        omega0, eps_inf, delta_eps, omega_p, gamma_p
    )
    k0_disc, beta1, beta2, beta3 = discrete_yee_dispersion(mat_probe, omega0, dx, dt)

    beta2_rel_diff = abs(beta2 - beta2_cont) / abs(beta2_cont)
    if beta2 >= 0.0 or beta2_rel_diff > 0.05:
        raise RuntimeError(
            f"Discrete beta2={beta2:.6e} s^2/m is not within 5% of continuous "
            f"beta2={beta2_cont:.6e} s^2/m (rel diff = {beta2_rel_diff:.2%})."
        )

    vg = 1.0 / beta1
    n_g = c * beta1
    vg_cont = 1.0 / beta1_cont
    ng_cont = c * beta1_cont

    n2 = float(chi3_to_n2(chi3, n0=n0))
    gamma_nl = (omega0 / c) * n2

    T0 = float(cfg["T0_s"])
    L_D = (T0**2) / abs(beta2)
    I0 = abs(beta2) / (gamma_nl * (T0**2))
    E0 = float(field_from_intensity(I0, n0=n0))
    L_NL = 1.0 / (gamma_nl * I0)
    N_soliton = float(np.sqrt(L_D / L_NL))
    assert abs(N_soliton - 1.0) < 1.0e-6, (
        f"Expected N=1 soliton within 1e-6, got N={N_soliton:.12f}"
    )

    Z0 = float(np.sqrt(mu_0 / epsilon_0))
    Z_med = Z0 / n0
    k0 = omega0 * n0 / c
    cells_per_wavelength_med = float((lam0 / n0) / dx)

    n_ref = int(cfg["n_passes"])
    domain_ld_multiple = float(cfg["domain_ld_multiple"])
    box_t0_raw = cfg.get("box_t0_multiple")
    if box_t0_raw is None:
        box_t0_multiple = None
        Nz = round(domain_ld_multiple * L_D / dx)
        n_passes = n_ref
    else:
        box_t0_multiple = float(box_t0_raw)
        m = box_t0_multiple
        D = domain_ld_multiple * n_ref * L_D
        n_box = int(np.floor(D / (m * vg * T0) / n_ref))
        n_passes = n_ref * max(1, n_box)
        Nz = round(D / n_passes / dx)

    L_dom = Nz * dx
    k_probe = Nz // 3
    z_probe = (k_probe + 0.5) * dx

    steps_per_pass = round((L_dom / vg) / dt)
    if box_t0_multiple is None:
        # Include 0.65 pass margin beyond n_passes * T_pass so the 4th pass window is complete
        total_steps = round((n_passes + 0.65) * (L_dom / vg) / dt)
    else:
        # Add a 4 T0 tail in box mode so the last analysis window fits after Raman delay
        total_steps = round(((n_passes + 0.65) * (L_dom / vg) + 4.0 * T0) / dt)

    N_T = int(cfg["N_T"])
    T_w = float(cfg["T_w_s"])
    dT = T_w / N_T
    ld_steps_gnlse = int(cfg["ld_steps_gnlse"])
    steps_per_pass_gnlse = int(np.ceil(L_dom / (L_D / ld_steps_gnlse)))
    dz_gnlse = L_dom / steps_per_pass_gnlse

    return {
        "label": "illustrative",
        "f0_hz": f0,
        "omega0_rad_s": omega0,
        "wavelength_m": lam0,
        "wavelength_um": lam0 * 1.0e6,
        "wavelength_medium_m": lam0 / n0,
        "cells_per_wavelength_in_medium": cells_per_wavelength_med,
        "f_p_hz": f_p,
        "omega_p_rad_s": omega_p,
        "delta_eps": delta_eps,
        "gamma_p_rad_s": gamma_p,
        "eps_inf": eps_inf,
        "eps_f0_lossless": float(eps_f0_lossless),
        "n_f0": n0,
        "n_f0_complex_real": float(np.real(n_f0_complex)),
        "n_f0_complex_imag": float(np.imag(n_f0_complex)),
        "n_f0_abs_error_from_1p5": abs(n0 - 1.5),
        "chi3_m2_v2": chi3,
        "n2_m2_w": n2,
        "f_R_raman": float(cfg["f_R_raman"]),
        "tau_1_s": float(cfg["tau_1_s"]),
        "tau_2_s": float(cfg["tau_2_s"]),
        "T0_s": T0,
        "T0_fs": T0 * 1.0e15,
        "dx_m": dx,
        "dx_transverse_m": dxt,
        "dy_m": dxt,
        "dz_m": dx,
        "dx_nm": dx * 1.0e9,
        "Nx": int(cfg["Nx"]),
        "Ny": int(cfg["Ny"]),
        "Nz": Nz,
        "total_cells": int(cfg["Nx"]) * int(cfg["Ny"]) * Nz,
        "courant": courant,
        "courant_1d": courant_1d,
        "dt_s": dt,
        "dt_fs": dt * 1.0e15,
        "k0_rad_m": k0,
        "k0_cont_rad_m": k0_cont,
        "k0_discrete_rad_m": k0_disc,
        "beta1_s_m": beta1,
        "beta2_s2_m": beta2,
        "beta3_s3_m": beta3,
        "beta1_cont_s_m": beta1_cont,
        "beta2_cont_s2_m": beta2_cont,
        "beta3_cont_s3_m": beta3_cont,
        "beta2_rel_diff_vs_cont": float(beta2_rel_diff),
        "vg_m_s": vg,
        "n_g": n_g,
        "vg_cont_m_s": vg_cont,
        "n_g_cont": ng_cont,
        "gamma_w_m": gamma_nl,
        "L_D_m": L_D,
        "L_NL_m": L_NL,
        "I0_w_m2": I0,
        "E0_v_m": E0,
        "N_soliton": N_soliton,
        "Z0_ohm": Z0,
        "Z_medium_ohm": Z_med,
        "domain_ld_multiple": domain_ld_multiple,
        "box_t0_multiple": box_t0_multiple,
        "n_passes_ref": n_ref,
        "L_dom_m": L_dom,
        "total_distance_m": n_passes * L_dom,
        "box_ld_effective": L_dom / L_D,
        "box_t0_effective": L_dom / (vg * T0),
        "k_probe": k_probe,
        "z_probe_m": z_probe,
        "n_passes": n_passes,
        "steps_per_pass": steps_per_pass,
        "total_steps": total_steps,
        "T_w_s": T_w,
        "N_T": N_T,
        "dT_s": dT,
        "dz_gnlse_m": dz_gnlse,
        "steps_per_pass_gnlse": steps_per_pass_gnlse,
        "total_steps_gnlse": n_passes * steps_per_pass_gnlse,
        "band_min_hz": float(cfg["band_min_hz"]),
        "band_max_hz": float(cfg["band_max_hz"]),
        "energy_gate_tol": float(cfg.get("energy_gate_tol", 1.0e-3)),
        "nl_ex_edges_only": bool(cfg.get("nl_ex_edges_only", False)),
        "pole_initialization": (
            "Quasi-static forward-wave ADE state: p^0 = Re[chi_d(f0, dt)] * E_x(z, 0) "
            "and p^(-1) = Re[chi_d(f0, dt)] * E_x(z + vg*dt, -dt) in group['lorentz']"
        ),
        "spectrum_definition": (
            "Positive-frequency power spectrum |S(f)|^2 of the real optical field "
            "E(t) = Re[A(t) exp(+i omega0 t)] in the band [120, 300] THz"
        ),
    }


def check_energy_gate(
    u_history: np.ndarray | list[float],
    u_0: float | None = None,
    *,
    tol: float = 1.0e-3,
    injected_loss: float = 0.0,
    label: str = "M0",
    enforce: bool = True,
) -> float:
    """
    Evaluate and assert the lossless total energy gate ``max |U(t)/U(0) - 1| < tol``.

    Parameters
    ----------
    u_history : array_like
        Time series of total stored energy ``U(t) = U_EM + U_Kerr + U_pole`` [J].
    u_0 : float, optional
        Initial total energy ``U(0)`` [J]. Defaults to ``u_history[0]``.
    tol : float, optional
        Maximum allowed relative energy drift [-]. Default ``1.0e-3``.
    injected_loss : float, optional
        Deliberate fractional energy loss injected across the history [-] for
        mutation testing (e.g. ``0.01`` for a 1% loss). Default ``0.0``.
    label : str, optional
        Run label for diagnostic printout. Default ``'M0'``.

    Returns
    -------
    float
        Measured maximum relative energy drift ``max |U(t)/U(0) - 1|`` [-].

    Raises
    ------
    AssertionError
        If ``max |U(t)/U(0) - 1| >= tol``.
    """
    u_arr = np.asarray(u_history, dtype=float).ravel()
    if u_arr.size == 0:
        raise ValueError("Empty energy history passed to check_energy_gate.")
    u_init = float(u_arr[0]) if u_0 is None else float(u_0)
    if u_init <= 0.0:
        raise ValueError(f"Initial energy U(0) must be positive, got {u_init}.")

    if float(injected_loss) != 0.0:
        loss_profile = np.linspace(1.0, 1.0 - float(injected_loss), u_arr.size)
        u_arr = u_arr * loss_profile

    max_rel_drift = float(np.max(np.abs(u_arr / u_init - 1.0)))
    print(
        f"[energy-gate {label}] max |U(t)/U(0) - 1| = {max_rel_drift:.6e} "
        f"(gate < {float(tol):.1e})"
    )
    if enforce:
        assert max_rel_drift < float(tol), (
            f"Energy gate failed for {label}: max |U(t)/U(0) - 1| = "
            f"{max_rel_drift:.6e} >= {float(tol):.1e}"
        )
    return max_rel_drift


def extract_hilbert_envelope(
    signal_real: np.ndarray,
    t_array: np.ndarray,
    omega0: float,
    n0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the analytic signal, complex envelope, and intensity of a real wave.

    Uses ``scipy.signal.hilbert`` to form the analytic signal ``z(t)``, removes
    the carrier ``exp(+i * omega0 * t)`` to obtain ``A(t) = z(t) * exp(-i * omega0 * t)``,
    and evaluates cycle-averaged intensity ``I(t) = 0.5 * c * eps_0 * n0 * |A(t)|^2``.

    Parameters
    ----------
    signal_real : ndarray
        Real electric field time series ``E(t)`` [V/m].
    t_array : ndarray
        Sample times ``t`` [s].
    omega0 : float
        Carrier angular frequency [rad/s].
    n0 : float
        Refractive index ``n(f0)`` [-].

    Returns
    -------
    analytic : ndarray of complex
        Analytic signal ``z(t)`` [V/m].
    envelope : ndarray of complex
        Complex baseband envelope ``A(t) = z(t) * exp(-i * omega0 * t)`` [V/m].
    intensity : ndarray of float
        Optical intensity ``I(t) = 0.5 * c * eps_0 * n0 * |A(t)|^2`` [W/m^2].
    """
    sig = np.asarray(signal_real, dtype=float)
    t = np.asarray(t_array, dtype=float)
    analytic = hilbert(sig)
    envelope = analytic * np.exp(-1j * float(omega0) * t)
    intensity = 0.5 * c * epsilon_0 * float(n0) * (np.abs(envelope) ** 2)
    return analytic, envelope, intensity


def gnlse_seed_from_maxwell(
    sig_real: np.ndarray,
    t_s: np.ndarray,
    params: dict,
) -> np.ndarray:
    """
    Build a complex GNLSE seed envelope ``A_0(T)`` [W^(1/2)/m] from a real Maxwell field trace.

    Extracts the Hilbert baseband envelope ``env(t) = z(t) * exp(-i * omega0 * t)``
    [V/m], conjugates and scales to ``A(t) = conj(env(t)) * sqrt(I0) / E0``
    [W^(1/2)/m] to match Agrawal's Fourier convention (``A_hat = ifft(A)``,
    ``f_axis = f0 + Omega / (2*pi)``), shifts time so the peak of ``|A|`` lies at
    ``T = 0``, and linearly interpolates the real and imaginary parts onto the
    GNLSE grid ``T = (arange(N_T) - N_T // 2) * dT`` (zero outside ``t_s``).

    Parameters
    ----------
    sig_real : ndarray
        Real electric field time series ``E(t)`` [V/m].
    t_s : ndarray
        Sample time coordinates ``t`` [s] corresponding to ``sig_real``.
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.

    Returns
    -------
    ndarray of complex
        Complex initial envelope ``A_0(T)`` [W^(1/2)/m] of length ``N_T`` on the
        GNLSE ``T`` grid with ``|A_0|^2`` in [W/m^2].
    """
    omega0 = float(params["omega0_rad_s"])
    n0 = float(params["n_f0"])
    I0 = float(params["I0_w_m2"])
    E0 = float(params["E0_v_m"])
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT

    t_arr = np.asarray(t_s, dtype=float)
    _, env, _ = extract_hilbert_envelope(sig_real, t_arr, omega0, n0)
    A = np.conj(env) * (np.sqrt(I0) / E0)
    pk_idx = int(np.argmax(np.abs(A)))
    t_rel = t_arr - float(t_arr[pk_idx])
    a_real = np.interp(T, t_rel, A.real, left=0.0, right=0.0)
    a_imag = np.interp(T, t_rel, A.imag, left=0.0, right=0.0)
    return a_real + 1j * a_imag


def compute_spectrum_and_centroid(
    signal_real: np.ndarray,
    dt: float,
    band_min_hz: float = 120.0e12,
    band_max_hz: float = 300.0e12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute the positive-frequency spectrum and spectral centroid of a real wave.

    Parameters
    ----------
    signal_real : ndarray
        Real electric-field waveform ``E(t)`` [V/m].
    dt : float
        Sample spacing [s].
    band_min_hz, band_max_hz : float, optional
        Frequency band [Hz] over which the centroid ``sum(f |S|^2) / sum(|S|^2)``
        is evaluated.

    Returns
    -------
    freqs_hz : ndarray
        Positive frequency axis [Hz].
    power_spec : ndarray
        Spectral power ``|rfft(E)|^2`` [V^2/m^2].
    f_centroid_hz : float
        Spectral centroid [Hz] within ``[band_min_hz, band_max_hz]``.
    """
    sig = np.asarray(signal_real, dtype=float)
    freqs_hz = np.fft.rfftfreq(sig.size, d=float(dt))
    spec = rfft(sig)
    power_spec = np.abs(spec) ** 2
    mask = (freqs_hz >= float(band_min_hz)) & (freqs_hz <= float(band_max_hz))
    denom = float(np.sum(power_spec[mask]))
    if denom <= 0.0:
        raise ValueError("Zero spectral energy in the centroid frequency band.")
    f_centroid_hz = float(np.sum(freqs_hz[mask] * power_spec[mask]) / denom)
    return freqs_hz, power_spec, f_centroid_hz


def normalized_sech2_overlap(
    intensity_profile: np.ndarray,
    t_rel: np.ndarray,
    T0: float,
) -> float:
    """
    Compute normalized shape overlap between an intensity profile and ``sech^2(t / T0)``.

    Parameters
    ----------
    intensity_profile : ndarray
        Measured intensity profile ``I(t)`` [W/m^2].
    t_rel : ndarray
        Time coordinates relative to the pulse peak ``t - t_peak`` [s].
    T0 : float
        Soliton duration parameter [s].

    Returns
    -------
    float
        Normalized inner product in ``[0, 1]`` [-].
    """
    prof = np.asarray(intensity_profile, dtype=float)
    ref = 1.0 / (np.cosh(np.asarray(t_rel, dtype=float) / float(T0)) ** 2)
    denom = float(np.linalg.norm(prof) * np.linalg.norm(ref))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(prof * ref) / denom)


def build_raman_kernel(
    material: KerrMaterial,
    N_T: int,
    dT: float,
) -> tuple[np.ndarray, float, float]:
    """
    Sample and normalize the causal Raman impulse response ``h_R(t)`` on the T grid.

    The time sampling is the GNLSE grid spacing ``dT = T_w / N_T`` [s], which
    is held identical across all pulse durations and spatial resolutions.

    Parameters
    ----------
    material : KerrMaterial
        Kerr material providing ``raman_impulse_response``.
    N_T : int
        Number of temporal grid points [-].
    dT : float
        Temporal grid spacing [s].

    Returns
    -------
    h_norm : ndarray
        Normalized causal impulse response [1/s] satisfying ``sum(h_norm) * dT == 1``.
    raw_integral : float
        Unnormalized discrete sum ``sum(h_raw) * dT`` [-].
    norm_integral : float
        Normalized discrete sum ``sum(h_norm) * dT`` [-].
    """
    tau_grid = np.arange(int(N_T), dtype=float) * float(dT)
    h_raw = np.asarray(material.raman_impulse_response(tau_grid), dtype=float)
    raw_integral = float(np.sum(h_raw) * float(dT))
    if raw_integral <= 0.0:
        raise ValueError(f"Invalid Raman impulse integral {raw_integral}.")
    h_norm = h_raw / raw_integral
    norm_integral = float(np.sum(h_norm) * float(dT))
    return h_norm, raw_integral, norm_integral


def nonlinear_prefactor_array(
    Omega: np.ndarray,
    omega0: float,
    mode: str,
    k_d_grid: np.ndarray | None = None,
    passband: np.ndarray | None = None,
    k0_disc: float | None = None,
) -> np.ndarray:
    """
    Compute the spectral nonlinear prefactor ``p(Omega)`` [-] for the GNLSE.

    For ``mode='shock'``, returns the standard self-steepening operator
    ``1 + Omega / omega0``. For ``mode='maxwell_1d'``, returns the unidirectional
    1D plane-wave coupling ``omega^2 * k0_disc / (omega0^2 * k_d(omega))`` on
    the propagating passband (with ``k_safe`` guarded by ``k0_disc`` where
    ``~passband`` or ``k_d_grid <= 0``) and ``1 + Omega / omega0`` outside the
    passband.

    Parameters
    ----------
    Omega : ndarray
        Angular frequency offset ``omega - omega0`` [rad/s].
    omega0 : float
        Carrier angular frequency [rad/s].
    mode : {'shock', 'maxwell_1d'}
        Nonlinear spectral prefactor mode.
    k_d_grid : ndarray, optional
        Discrete wavenumber ``k_d(omega)`` [rad/m] on the frequency grid
        (required for ``mode='maxwell_1d'``).
    passband : ndarray of bool, optional
        Boolean mask of propagating passband frequencies (required for
        ``mode='maxwell_1d'``).
    k0_disc : float, optional
        Discrete wavenumber ``k_d(omega0)`` [rad/m] at the carrier (required for
        ``mode='maxwell_1d'``).

    Returns
    -------
    ndarray
        Dimensionless spectral nonlinear prefactor array ``p(Omega)`` [-].

    Raises
    ------
    ValueError
        If ``mode`` is not ``'shock'`` or ``'maxwell_1d'``, or if required
        dispersive arguments are missing when ``mode == 'maxwell_1d'``.
    """
    Omega_arr = np.asarray(Omega, dtype=float)
    w0 = float(omega0)
    shock = 1.0 + Omega_arr / w0
    if mode == "maxwell_1d":
        if k_d_grid is None or passband is None or k0_disc is None:
            raise ValueError(
                "k_d_grid, passband, and k0_disc are required for mode='maxwell_1d'."
            )
        omega = w0 + Omega_arr
        k_safe = np.where(passband & (k_d_grid > 0.0), k_d_grid, k0_disc)
        shock = np.where(passband, omega**2 * k0_disc / (w0**2 * k_safe), shock)
    elif mode != "shock":
        raise ValueError(f"Unknown nonlinear_prefactor={mode!r}.")
    return shock


def solve_gnlse(
    params: dict,
    *,
    f_R: float = 0.0,
    raman_envelope_weight: float = 1.0,
    self_steepening: bool = True,
    dispersion_mode: str = "discrete",
    dz: float | None = None,
    z_max: float | None = None,
    n_passes: int | None = None,
    gamma_override: float | None = None,
    beta3_override: float | None = None,
    record_every_step: bool = True,
    nonlinear_prefactor: str = "shock",
    A0_override: np.ndarray | None = None,
    quintic_c5_m2_w: float = 0.0,
    prefactor_override: np.ndarray | None = None,
) -> dict:
    """
    Solve the 1D Generalized Nonlinear Schrodinger Equation (GNLSE) via Strang split-step.

    Integrates the envelope ``A(z, T)`` (where ``|A|^2 = I`` [W/m^2]) in the
    moving frame at ``v_g = 1 / k_1`` using Agrawal's Fourier convention
    ``A(T) = int A_hat(Omega) exp(-i * Omega * T) dOmega / (2*pi)``::

        dA/dz = L(A) + N(A),
        N(A) = i * gamma * [ R * A + (i / omega0) * d/dT (R * A) ],
        R(T) = (1 - f_R) * |A(T)|^2 + w_R * f_R * (h_R * |A|^2)(T).

    In the main variant (``dispersion_mode='discrete'``), the linear operator
    uses the exact 1D discrete Maxwell-Lorentz dispersion ``k_d(omega)`` at the
    corresponding Maxwell resolution ``(dz, dt)`` without Taylor truncation::

        L_hat(Omega) = i * [ k_d(omega0 + Omega) - k_d(omega0) - Omega * k_1 ].

    In the control variant (``dispersion_mode='taylor_b2'`` or ``beta3_override=0``),
    the linear operator uses only the second-order Taylor term::

        L_hat(Omega) = i * (beta2 / 2) * Omega^2

    with ``beta2`` obtained from the same discrete ``k_d``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    f_R : float, optional
        Raman fraction in ``[0, 1]`` [-]. Default ``0.0``.
    raman_envelope_weight : float, optional
        Envelope weight ``w_R`` [-] multiplying the delayed Raman convolution
        term ``f_R * (h_R * |A|^2)(T)``. Default ``1.0`` (standard GNLSE
        weighting); ``2.0 / 3.0`` corresponds to the cycle-averaged real-field
        Maxwell envelope when ``H_R(2 * omega0)`` is negligible.
    self_steepening : bool, optional
        Whether to include the ``(i / omega0) d(R A)/dT`` shock term. Default True.
    dispersion_mode : {'discrete', 'taylor_b2', 'taylor'}, optional
        Linear dispersion operator mode. Default ``'discrete'``.
    dz : float, optional
        Spatial step size [m]. Defaults to ``params['dz_gnlse_m']`` (``<= L_D / 2000``).
    z_max : float, optional
        Total propagation distance [m]. Defaults to ``n_passes * L_dom``.
    n_passes : int, optional
        Number of domain passes to record. Defaults to ``params['n_passes']``.
    gamma_override : float, optional
        Override for nonlinear coefficient ``gamma`` [m/W] (used in mutation tests).
    beta3_override : float, optional
        Override for third-order dispersion ``beta3`` [s^3/m]. When set to ``0.0``
        with ``dispersion_mode='discrete'``, switches to the Taylor ``beta2``-only
        control unless ``dispersion_mode`` is explicitly specified.
    record_every_step : bool, optional
        Whether to record ``fc(z)`` and ``I_peak(z)`` along ``z``. Default True.
    nonlinear_prefactor : {'shock', 'maxwell_1d'}, optional
        Spectral weight of the nonlinear term (needs ``self_steepening=True``).
        ``'shock'`` (default) uses ``1 + Omega / omega0``; ``'maxwell_1d'`` uses
        the unidirectional plane-wave coupling ``omega^2 k_0 / (omega0^2 k_d(omega))``,
        whose slope gives the shock time ``(2 - n_g / n_0) / omega0``.
    A0_override : ndarray of complex, optional
        Optional complex initial envelope ``A(0, T)`` [W^(1/2)/m] of length
        ``N_T`` on the GNLSE grid ``T = (arange(N_T) - N_T // 2) * dT`` (with
        ``|A|^2`` in [W/m^2]). When ``None`` (default), uses
        ``sqrt(I0) / cosh(T / T0)``.
    quintic_c5_m2_w : float, optional
        Coefficient ``c5`` [m^2/W] of an added instantaneous term
        ``R -> R + c5 * |A|^4`` (cascaded third-harmonic Kerr correction).
        Default ``0.0``.
    prefactor_override : ndarray, optional
        Spectral nonlinear prefactor ``p(Omega)`` [-] on the FFT grid, used
        instead of ``nonlinear_prefactor`` when given.

    Returns
    -------
    dict
        Dictionary with pass records, continuous z curves, spectrogram data,
        final envelope, and wall time.
    """
    t_start = time.perf_counter()

    f0 = float(params["f0_hz"])
    omega0 = float(params["omega0_rad_s"])
    n0 = float(params["n_f0"])
    T0 = float(params["T0_s"])
    I0 = float(params["I0_w_m2"])
    k0_disc = float(params["k0_discrete_rad_m"])
    k1_disc = float(params["beta1_s_m"])
    beta2 = float(params["beta2_s2_m"])
    beta3 = (
        float(params["beta3_s3_m"]) if beta3_override is None else float(beta3_override)
    )
    gamma = (
        float(params["gamma_w_m"]) if gamma_override is None else float(gamma_override)
    )
    L_dom = float(params["L_dom_m"])
    passes = int(params["n_passes"]) if n_passes is None else int(n_passes)

    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT

    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat_r = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=max(float(f_R), 0.18),
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )

    # Agrawal Fourier convention: forward (T -> Omega) is ifft, inverse (Omega -> T) is fft
    Omega = 2.0 * np.pi * fftfreq(N_T, d=dT)
    omega_grid = omega0 + Omega

    eff_mode = str(dispersion_mode).lower()
    if (
        beta3_override is not None
        and float(beta3_override) == 0.0
        and eff_mode == "discrete"
    ):
        eff_mode = "taylor_b2"

    k_d_grid, passband = solve_discrete_k_grid(
        mat_r,
        omega_grid,
        float(params["dz_m"]),
        float(params["dt_s"]),
        omega_p=float(params["omega_p_rad_s"]),
    )

    if eff_mode == "discrete":
        L_op = np.zeros_like(Omega, dtype=complex)
        L_op[passband] = 1j * (k_d_grid[passband] - k0_disc - Omega[passband] * k1_disc)
        L_op[~passband] = 1j * (
            0.5 * beta2 * (Omega[~passband] ** 2)
            + (1.0 / 6.0) * beta3 * (Omega[~passband] ** 3)
        )
        dealias = (passband & (np.abs(Omega) < 0.8 * omega0)).astype(float)
    elif eff_mode == "taylor_b2":
        L_op = 1j * (0.5 * beta2 * (Omega**2))
        dealias = (np.abs(Omega) < 0.8 * omega0).astype(float)
    elif eff_mode == "taylor":
        L_op = 1j * (0.5 * beta2 * (Omega**2) + (1.0 / 6.0) * beta3 * (Omega**3))
        dealias = (np.abs(Omega) < 0.8 * omega0).astype(float)
    else:
        raise ValueError(f"Unknown dispersion_mode={dispersion_mode!r}.")

    total_dist = (passes * L_dom) if z_max is None else float(z_max)
    dz_target = float(params["dz_gnlse_m"]) if dz is None else float(dz)
    steps_per_pass = max(1, round((total_dist / passes) / dz_target))
    total_steps = passes * steps_per_pass
    dz_actual = total_dist / total_steps

    h_norm, raw_int, norm_int = build_raman_kernel(mat_r, N_T, dT)
    H_R_rfft = rfft(h_norm * dT) if f_R > 0.0 else None

    # Positive-frequency axis matching real-field spectrum
    f_axis = f0 + Omega / (2.0 * np.pi)
    band_min = float(params["band_min_hz"])
    band_max = float(params["band_max_hz"])
    f_mask = (f_axis >= band_min) & (f_axis <= band_max)
    f_band = f_axis[f_mask]
    sort_idx = np.argsort(f_band)
    f_band_sorted = f_band[sort_idx]

    # Initial envelope A(0, T) = sqrt(I0) * sech(T / T0) unless overridden
    if A0_override is None:
        A0 = np.sqrt(I0) / np.cosh(T / T0) + 0.0j
    else:
        A0 = np.asarray(A0_override, dtype=complex)
        if A0.shape != (N_T,):
            raise ValueError(f"A0_override must have shape ({N_T},), got {A0.shape}.")
    A0_hat = ifft(A0)
    S0_band = (np.abs(A0_hat[f_mask]) ** 2)[sort_idx]
    fc_0 = float(np.sum(f_band_sorted * S0_band) / np.sum(S0_band))

    exp_half = np.exp(0.5 * dz_actual * L_op)
    exp_full = np.exp(dz_actual * L_op)
    shock = nonlinear_prefactor_array(
        Omega, omega0, nonlinear_prefactor, k_d_grid, passband, k0_disc
    )
    if prefactor_override is not None:
        shock = np.asarray(prefactor_override, dtype=float)
    nl_pref = 1j * gamma * dz_actual * (shock if self_steepening else 1.0) * dealias

    w_R = float(raman_envelope_weight)
    f_R_val = float(f_R)
    w_R_f_R = f_R if w_R == 1.0 else w_R * f_R_val
    total_dc_gain = float((1.0 - f_R_val) + w_R * f_R_val)
    f_env = float((w_R * f_R_val) / total_dc_gain) if total_dc_gain != 0.0 else 0.0

    c5 = float(quintic_c5_m2_w)

    def eval_R(A_t: np.ndarray) -> np.ndarray:
        I_t = A_t.real * A_t.real + A_t.imag * A_t.imag
        q_t = c5 * I_t * I_t if c5 != 0.0 else 0.0
        if f_R > 0.0:
            conv_I = irfft(rfft(I_t) * H_R_rfft, n=N_T)
            return (1.0 - f_R) * I_t + w_R_f_R * conv_I + q_t
        return I_t + q_t

    z_step_list = [0.0]
    df_step_list = [0.0]
    ipk_step_list = [float(I0)]

    pass_distances = []
    pass_fc_hz = []
    pass_df_thz = []
    pass_i_peak = []
    pass_overlap = []
    pass_t_peak_s = []
    pass_spectra = [S0_band / float(np.max(S0_band))]
    pass_intensities = []

    stride_record = max(1, total_steps // 400) if record_every_step else steps_per_pass

    A = A0.copy()
    A_hat = exp_half * A0_hat
    A = fft(A_hat)

    for step in range(1, total_steps + 1):
        is_pass_boundary = (step % steps_per_pass) == 0

        if not self_steepening:
            R_t = eval_R(A)
            A = A * np.exp(1j * gamma * dz_actual * R_t)
            A_hat = ifft(A) * dealias
        else:
            k1_hat = nl_pref * ifft(eval_R(A) * A)
            A_mid = fft(A_hat + 0.5 * k1_hat)
            k2_hat = nl_pref * ifft(eval_R(A_mid) * A_mid)
            A_hat = A_hat + k2_hat

        if is_pass_boundary:
            # Complete the Strang half-step at pass readout
            A_hat_out = exp_half * A_hat
            A_out = fft(A_hat_out)

            I_out = A_out.real * A_out.real + A_out.imag * A_out.imag
            pk_idx = int(np.argmax(I_out))
            i_pk = float(I_out[pk_idx])
            t_pk = float(T[pk_idx])
            # Periodic relative time around peak
            t_rel = (T - t_pk + 0.5 * T_w) % T_w - 0.5 * T_w
            ov = normalized_sech2_overlap(I_out, t_rel, T0)

            S_band = (np.abs(A_hat_out[f_mask]) ** 2)[sort_idx]
            fc = float(np.sum(f_band_sorted * S_band) / np.sum(S_band))
            df_thz = (fc - fc_0) * 1.0e-12

            pass_distances.append(float(step * dz_actual))
            pass_fc_hz.append(fc)
            pass_df_thz.append(float(df_thz))
            pass_i_peak.append(i_pk)
            pass_overlap.append(ov)
            pass_t_peak_s.append(t_pk)
            pass_spectra.append(S_band / float(np.max(S_band)))
            pass_intensities.append(I_out.copy())

            if step < total_steps:
                A_hat = exp_half * A_hat_out
                A = fft(A_hat)
            else:
                A_hat = A_hat_out
                A = A_out
        else:
            A_hat = exp_full * A_hat
            A = fft(A_hat)

        if (step % stride_record == 0) or is_pass_boundary:
            # Spectral power |A_hat|^2 is invariant under unitary exp(i * phi(Omega))
            S_cur = (np.abs(A_hat[f_mask]) ** 2)[sort_idx]
            fc_cur = float(np.sum(f_band_sorted * S_cur) / np.sum(S_cur))
            I_cur = A.real * A.real + A.imag * A.imag
            z_step_list.append(float(step * dz_actual))
            df_step_list.append(float((fc_cur - fc_0) * 1.0e-12))
            ipk_step_list.append(float(np.max(I_cur)))

    # Convert envelope A_out to equivalent real electric field E_eq = sqrt(2/(c*eps0*n0)) * A
    E_final = field_from_intensity(I0, n0=n0) * (A / np.sqrt(I0))

    return {
        "scheme": (
            f"Strang symmetric split-step ({eff_mode} dispersion) with 2-stage "
            "midpoint RK2 nonlinear sub-step and FFT spectral derivative"
            if self_steepening
            else f"Strang symmetric split-step ({eff_mode} dispersion) with exact "
            "exponential nonlinear sub-step"
        ),
        "dispersion_mode": eff_mode,
        "f_R": float(f_R),
        "raman_envelope_weight": w_R,
        "f_env": f_env,
        "total_dc_gain_factor": total_dc_gain,
        "self_steepening": bool(self_steepening),
        "N_T": N_T,
        "T_w_s": T_w,
        "dT_s": dT,
        "T_s": T,
        "dz_m": dz_actual,
        "steps_per_pass": steps_per_pass,
        "total_steps": total_steps,
        "raman_sum_h_dT_raw": raw_int,
        "raman_sum_h_dT_normalized": norm_int,
        "fc_0_hz": fc_0,
        "pass_distances_m": pass_distances,
        "pass_fc_hz": pass_fc_hz,
        "pass_df_thz": pass_df_thz,
        "pass_i_peak_w_m2": pass_i_peak,
        "pass_rel_drift": [float(ip / I0 - 1.0) for ip in pass_i_peak],
        "pass_max_abs_rel_drift": float(
            np.max(np.abs(np.asarray(pass_i_peak) / I0 - 1.0))
        ),
        "pass_shape_overlap": pass_overlap,
        "pass_t_peak_s": pass_t_peak_s,
        "freqs_band_hz": f_band_sorted,
        "pass_spectra_norm": pass_spectra,
        "pass_intensities": pass_intensities,
        "z_curve_m": z_step_list,
        "df_curve_thz": df_step_list,
        "ipk_curve_w_m2": ipk_step_list,
        "A_final": A,
        "E_final": E_final,
        "wall_time_s": float(time.perf_counter() - t_start),
    }


def _compute_lorentz_pole_energy(solver: wakis.SolverFIT3D) -> float:
    """
    Compute the stored energy ``U_pole`` [J] of the linear Lorentz pole across the domain.

    Uses the discrete ADE state variables ``(p_cur, p_old)`` stored in
    ``solver._nonlinear_groups[0]['lorentz'][0]`` where ``p = P / eps_0``::

        U_pole = sum_e w_e * dV_e * (P_dot_e^2 + omega_p^2 * P_e^2) / (2 * eps_0 * delta_eps * omega_p^2)

    with ``P_e = eps_0 * p_cur`` and ``P_dot_e = eps_0 * (p_cur - p_old) / dt``.
    """
    groups = getattr(solver, "_nonlinear_groups", None)
    if not groups:
        return 0.0
    itA = solver.grid.itA.toarray()
    dA = np.divide(1.0, itA, out=np.zeros_like(itA), where=itA != 0)
    vol_E_all = solver.grid.L.toarray() * dA

    u_pole = 0.0
    dt = float(solver.dt)
    for g in groups:
        idx = g["idx"]
        w_e = g["weight"]
        dv = vol_E_all[idx]
        mat = g["material"]
        for pole_obj, (_, _, _, p_cur, p_old) in zip(mat.poles, g["lorentz"]):
            omega_p = float(pole_obj.omega_0)
            delta_eps = float(pole_obj.delta_eps)
            if omega_p <= 0.0 or delta_eps <= 0.0:
                continue
            P_cur = epsilon_0 * p_cur
            P_old = epsilon_0 * p_old
            P_dot = (P_cur - P_old) / dt
            u_dens = (P_dot**2 + (omega_p**2) * (P_cur**2)) / (
                2.0 * epsilon_0 * delta_eps * (omega_p**2)
            )
            u_pole += float(np.sum(w_e * u_dens * dv))
    return u_pole


def _compute_backward_fraction(solver: wakis.SolverFIT3D, Z_med: float) -> float:
    """
    Compute the domain-integrated backward-wave energy fraction ``sum(E_b^2) / sum(E_f^2 + E_b^2)``.

    Slices the ``(Nx, Ny, Nz)`` physical cells ``[:solver.Nx - 1, :solver.Ny - 1, :solver.Nz - 1]``,
    interpolates ``H_y`` (located at ``z_e + dz/2``) onto the ``E_x`` nodes
    ``z_e`` using periodic averaging ``0.5 * (H_y[k] + H_y[k-1])``, and decomposes
    ``E_f = 0.5 * (E_x + Z * H_y)`` and ``E_b = 0.5 * (E_x - Z * H_y)``.
    """
    ex = np.asarray(
        solver.E[: solver.Nx - 1, : solver.Ny - 1, : solver.Nz - 1, "x"],
        dtype=float,
    )
    hy = np.asarray(
        solver.H[: solver.Nx - 1, : solver.Ny - 1, : solver.Nz - 1, "y"],
        dtype=float,
    )
    hy_at_e = 0.5 * (hy + np.roll(hy, 1, axis=2))
    e_f = 0.5 * (ex + float(Z_med) * hy_at_e)
    e_b = 0.5 * (ex - float(Z_med) * hy_at_e)
    denom = float(np.sum(e_f * e_f + e_b * e_b))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(e_b * e_b) / denom)


def _write_probe_checkpoint(
    ckpt_dir: str, f_R: float, probe: np.ndarray, step_num: int, total_steps: int
) -> None:
    """
    Write the probe time series recorded so far to ``ckpt_dir`` and print progress.

    The file is replaced atomically (write to a temporary name, then ``os.replace``)
    so an interrupted job never leaves a truncated checkpoint.
    """
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    name = f"maxwell_fR_{float(f_R):g}"
    tmp = d / f"{name}.tmp.npz"
    np.savez(
        tmp,
        probe=np.asarray(probe),
        step=int(step_num),
        total_steps=int(total_steps),
        f_R=float(f_R),
    )
    os.replace(tmp, d / f"{name}.npz")
    print(
        f"[progress {name}] step {step_num}/{total_steps} "
        f"({100.0 * step_num / total_steps:.1f} %)",
        flush=True,
    )


def steady_raman_state(
    material: KerrMaterial,
    dt: float,
    e2_at_time,
    t_hist_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrate the discrete Raman ADE over ``[-t_hist_s, 0]`` to obtain ``(S^0, S^(-1))``.

    Streams the exact second-order central-difference recursion used by
    ``SolverFIT3D._one_step_nonlinear``::

        S^(m+1) = alpha_r * S^m + xi_r * S^(m-1) + zeta_r * e2_at_time(t_m)

    with ``(alpha_r, xi_r, zeta_r) = material.raman_step_coefficients(dt)`` and
    ``t_m = m * dt`` for ``m = -M, -M + 1, ..., -1`` (where
    ``M = round(t_hist_s / dt)``), starting from ``S^(-M) = 0`` and
    ``S^(-M-1) = 0`` without allocating a time-history array.

    Index alignment check against ``wakis/nonlinear.py`` lines 1326-1333:
    At the start of solver step ``n = 0``, ``En = E^0`` is sampled at ``t = 0``
    and the solver advances ``s_new = alpha_r * s_cur + xi_r * s_old + zeta_r * |E^0|^2``
    to produce ``S^1`` (then sets ``g['raman'][3] = S^1, g['raman'][4] = S^0``).
    Therefore, prior to step ``n = 0``, ``s_cur = g['raman'][3]`` must hold
    ``S^0`` (at ``t = 0``, produced by the ``m = -1`` update driven by
    ``e2(-dt)``) and ``s_old = g['raman'][4]`` must hold ``S^(-1)`` (at
    ``t = -dt``, produced by the ``m = -2`` update driven by ``e2(-2*dt)``),
    matching the ``(p_0, p_m1)`` alignment of ``g['lorentz'][0]``.

    Parameters
    ----------
    material : KerrMaterial
        Kerr material providing ``raman_step_coefficients(dt)``.
    dt : float
        Solver time step [s].
    e2_at_time : callable
        Function ``e2_at_time(t_s) -> ndarray`` returning ``|E|^2`` [V^2/m^2]
        at time ``t_s`` [s], called once per step.
    t_hist_s : float
        Pre-history integration duration [s] (``>= 0``).

    Returns
    -------
    S0 : ndarray
        Steady-state Raman variable ``S^0`` [V^2/m^2] at ``t = 0`` for
        ``g['raman'][3]``.
    S_m1 : ndarray
        Steady-state Raman variable ``S^(-1)`` [V^2/m^2] at ``t = -dt`` for
        ``g['raman'][4]``.
    """
    dt_f = float(dt)
    t_hist_f = float(t_hist_s)
    if t_hist_f < 0.0:
        raise ValueError(f"t_hist_s must be >= 0, got {t_hist_s}.")
    n_steps = round(t_hist_f / dt_f)
    if n_steps == 0:
        z = np.zeros_like(np.asarray(e2_at_time(0.0), dtype=float))
        return z, z.copy()

    alpha_r, xi_r, zeta_r = material.raman_step_coefficients(dt_f)
    s_cur: np.ndarray | None = None
    s_old: np.ndarray | None = None
    for m in range(-n_steps, 0):
        e2_m = np.asarray(e2_at_time(m * dt_f), dtype=float)
        if s_cur is None:
            s_cur = np.zeros_like(e2_m)
            s_old = np.zeros_like(e2_m)
        s_new = alpha_r * s_cur + xi_r * s_old + zeta_r * e2_m
        s_old = s_cur
        s_cur = s_new
    assert s_cur is not None and s_old is not None
    return s_cur, s_old


def run_maxwell_pass_study(
    params: dict,
    *,
    f_R: float = 0.0,
    max_steps_override: int | None = None,
    enforce_energy_gate: bool = True,
    raman_init: str = "zero",
    launch: str = "snapshot",
    _reverse_k: bool = False,
) -> dict:
    """
    Run the 3D periodic-z FIT Maxwell soliton simulation for ``n_passes`` domain transits.

    Executes the mandatory Wakis resource estimate and ``n2-standard-8`` preflight
    check at the start of the run, initializes the forward wave ``(E_x, H_y)`` and
    Lorentz pole polarization state at ``t = 0`` centered at ``z_c = z_probe``,
    steps the solver through ``n_passes`` passes, records the probe time series
    at ``z_probe``, and computes all pass-by-pass envelope, spectral,
    backward-wave, and energy diagnostics. When ``f_R == 0.0``, asserts the
    lossless energy gate ``max |U(t)/U(0) - 1| < 1e-3``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    f_R : float, optional
        Raman fraction in ``[0, 1]`` [-]. Default ``0.0``.
    max_steps_override : int, optional
        Optional step limit used only in fast unit tests of the energy gate.
    enforce_energy_gate : bool, optional
        Whether to assert :func:`check_energy_gate` when ``f_R == 0.0``. Default True.
    raman_init : {'zero', 'steady'}, optional
        Initial condition for the delayed Raman state ``(S^0, S^(-1))`` [-] at
        ``t = 0`` and ``t = -dt``. ``'zero'`` (default) leaves ``S = 0``;
        ``'steady'`` pre-integrates the discrete Raman ADE under the launched
        forward wave over ``10 * T0 + 10 * tau_2`` via :func:`steady_raman_state`.
    launch : {'snapshot', 'spectral', 'spectral_hz0', 'spectral_pcarrier', 'spectral_spatial'}, optional
        Initial field and polarization launch mode:
        - ``'snapshot'`` (default): spatial sech snapshot with carrier-only
          impedance ``Z_0 / n_0`` at ``t = 0`` and carrier-only Lorentz pole state.
        - ``'spectral'``: temporal sech target at ``z_c`` with exact discrete Yee
          impedance ``Z_d(w_m, k_m)`` at ``t_H = -dt / 2`` and per-mode Lorentz
          pole state ``chi_d(w_m, dt)``.
        - ``'spectral_hz0'``: as ``'spectral'`` but ``H_y`` evaluated at ``t = 0``
          with constant medium impedance ``Z_0 / n_0``.
        - ``'spectral_pcarrier'``: as ``'spectral'`` but Lorentz pole state uses
          carrier-only ``Re chi_d(omega0, dt)`` multiplying ``E(z, 0)`` and
          ``E(z, -dt)`` from the mode sum.
        - ``'spectral_spatial'``: spatial sech ``rfft`` mode amplitudes with exact
          ``H_y`` (``Z_d`` and ``t_H = -dt / 2``) and per-mode Lorentz pole state.

    Returns
    -------
    dict
        Dictionary of Maxwell run diagnostics across all passes.
    """
    t_start = time.perf_counter()
    if raman_init not in ("zero", "steady"):
        raise ValueError(
            f"Unknown raman_init={raman_init!r}; expected 'zero' or 'steady'."
        )
    valid_launches = (
        "snapshot",
        "spectral",
        "spectral_hz0",
        "spectral_pcarrier",
        "spectral_spatial",
    )
    if launch not in valid_launches:
        raise ValueError(
            f"Unknown launch={launch!r}; expected one of {valid_launches}."
        )

    Nx = int(params["Nx"])
    Ny = int(params["Ny"])
    Nz = int(params["Nz"])
    dx = float(params["dx_m"])
    dxt = float(params.get("dx_transverse_m", dx))
    L_dom = float(params["L_dom_m"])
    dt = float(params["dt_s"])
    eps_inf = float(params["eps_inf"])
    omega0 = float(params["omega0_rad_s"])
    n0 = float(params["n_f0"])
    vg = float(params["vg_m_s"])
    T0 = float(params["T0_s"])
    I0 = float(params["I0_w_m2"])
    E0 = float(params["E0_v_m"])
    Z_med = float(params["Z_medium_ohm"])
    k0 = float(params["k0_rad_m"])
    k_probe = int(params["k_probe"])
    n_passes = int(params["n_passes"])
    total_steps = (
        int(params["total_steps"])
        if max_steps_override is None
        else int(max_steps_override)
    )
    steps_per_pass = int(params["steps_per_pass"])
    energy_gate_tol = float(params.get("energy_gate_tol", 1.0e-3))

    # Mandatory preflight check at the start of each Maxwell run
    est = estimate((Nx, Ny, Nz), steps=total_steps, cpml=False)
    problems = preflight(est, "n2-standard-8")
    if problems:
        raise MemoryError("Preflight check failed: " + "; ".join(problems))
    preflight_info = {
        "machine": "n2-standard-8",
        "cells": int(est.cells),
        "host_bytes": float(est.host_bytes),
        "gpu_bytes": float(est.gpu_bytes),
        "estimated_seconds": float(est.seconds),
        "setup_seconds": float(est.setup_seconds),
        "step_seconds": float(est.step_seconds),
        "problems": list(problems),
    }

    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat = KerrMaterial(
        eps_inf=eps_inf,
        chi3=float(params["chi3_m2_v2"]),
        f_R=float(f_R),
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
        method="newton",
    )

    # GridFIT3D takes primal node counts (Nx_cells + 1, Ny_cells + 1, Nz_cells + 1)
    Nx_nodes = Nx + 1
    Ny_nodes = Ny + 1
    Nz_nodes = Nz + 1
    grid = wakis.GridFIT3D(
        0.0,
        Nx * dxt,
        0.0,
        Ny * dxt,
        0.0,
        L_dom,
        Nx_nodes,
        Ny_nodes,
        Nz_nodes,
        verbose=0,
    )
    solver = wakis.SolverFIT3D(
        grid,
        dt=dt,
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[eps_inf, 1.0, 0.0],
        verbose=0,
    )
    if params.get("nl_ex_edges_only", False):
        # E_y, E_z stay exactly zero for this E_x plane wave: Kerr/Raman/Lorentz on E_x only (bitwise identical)
        solver._add_nonlinear_edges(mat, np.arange(solver.N), np.ones(solver.N))
    else:
        solver.add_nonlinear_material(mat, center=None, size=None)

    z_e_all = np.asarray(solver.z, dtype=float)
    z_e_phys = z_e_all[:Nz]
    z_h_phys = z_e_phys + 0.5 * dx
    z_c = float(z_e_phys[k_probe])

    def forward_envelope(z_coord: np.ndarray, t_val: float) -> np.ndarray:
        dz_rel = (z_coord - z_c - vg * t_val + 0.5 * L_dom) % L_dom - 0.5 * L_dom
        return E0 / np.cosh(dz_rel / (vg * T0))

    g = solver._nonlinear_groups[0]
    idx = g["idx"]
    i_idx = idx % Nx_nodes
    k_idx = (idx // (Nx_nodes * Ny_nodes)) % Nz_nodes
    k_phys = np.where(k_idx == Nz, 0, k_idx)
    is_active_ex = ((idx // solver.N) == 0) & (i_idx < Nx)
    z_edge = z_e_phys[k_phys]

    if launch == "snapshot" and not _reverse_k:
        ex_phys = forward_envelope(z_e_phys, 0.0) * np.cos(k0 * (z_e_phys - z_c))
        hy_phys = (forward_envelope(z_h_phys, 0.0) / Z_med) * np.cos(
            k0 * (z_h_phys - z_c)
        )

        # Populate periodic boundary copies at k = Nz and j = Ny to match _one_step_with_periodic
        ex_0 = np.zeros(Nz_nodes, dtype=float)
        ex_0[:Nz] = ex_phys
        ex_0[Nz] = ex_phys[0]

        hy_0 = np.zeros(Nz_nodes, dtype=float)
        hy_0[:Nz] = hy_phys
        hy_0[Nz] = 0.0

        for i in range(Nx):
            for j in range(Ny_nodes):
                solver.E[i, j, :, "x"] = ex_0
                solver.H[i, j, :, "y"] = hy_0

        # Initialize Lorentz pole state (p^0 at t=0, p^(-1) at t=-dt) from quasi-static forward wave
        chi_pole_f0 = float(np.real(pole.chi_discrete(omega0, dt)))
        p_0 = np.where(
            is_active_ex,
            chi_pole_f0 * forward_envelope(z_edge, 0.0) * np.cos(k0 * (z_edge - z_c)),
            0.0,
        )
        p_m1 = np.where(
            is_active_ex,
            chi_pole_f0
            * forward_envelope(z_edge, -dt)
            * np.cos(k0 * (z_edge - z_c) + omega0 * dt),
            0.0,
        )
        alpha, xi, zeta, _, _ = g["lorentz"][0]
        g["lorentz"][0] = (alpha, xi, zeta, p_0, p_m1)

        if raman_init == "steady" and float(f_R) > 0.0 and g["raman"] is not None:
            inv = g["inv"]
            n_cells = g["n_cells"]
            tau_2 = float(params["tau_2_s"])

            def e2_at_time(t_val: float) -> np.ndarray:
                e2_t = np.where(
                    is_active_ex,
                    (
                        forward_envelope(z_edge, t_val)
                        * np.cos(k0 * (z_edge - z_c) - omega0 * t_val)
                    )
                    ** 2,
                    0.0,
                )
                if mat.coupling == "cell":
                    e2_t = np.bincount(inv, weights=e2_t, minlength=n_cells)
                return e2_t

            t_hist_s = 10.0 * T0 + 10.0 * tau_2
            S0, S_m1 = steady_raman_state(mat, dt, e2_at_time, t_hist_s)
            g["raman"][3], g["raman"][4] = S0, S_m1
    else:
        ex_snap = forward_envelope(z_e_phys, 0.0) * np.cos(k0 * (z_e_phys - z_c))
        source = "spatial" if launch == "spectral_spatial" else "temporal"
        modes = spectral_launch_modes(params, mat, source, z_e_phys=z_e_phys)
        k_m = modes["k_m"]
        w_m = modes["w_m"]
        a_m = modes["a_m"]

        # Stored H at the start of step n = 0 holds H^(-1/2) at t_H = -dt / 2
        t_h = -0.5 * dt
        if _reverse_k:
            # Mutate k_m -> -k_m on the box modes c_m = a_m * exp(+i * k_m * z_c)
            phase_e = np.outer(z_e_phys + z_c, k_m)
            phase_h = np.outer(z_h_phys + z_c, k_m)
            z_d_m = discrete_yee_impedance(w_m, -k_m, dx, dt)
        else:
            phase_e = -np.outer(z_e_phys - z_c, k_m)
            phase_h = -np.outer(z_h_phys - z_c, k_m)
            z_d_m = discrete_yee_impedance(w_m, k_m, dx, dt)

        ex_phys = np.real(np.exp(1j * phase_e) @ a_m)
        if launch == "spectral_hz0":
            hy_phys = np.real(np.exp(1j * phase_h) @ (a_m / Z_med))
        else:
            hy_phys = np.real(
                np.exp(1j * (w_m[None, :] * t_h + phase_h)) @ (a_m / z_d_m)
            )

        if launch == "spectral_spatial" and not _reverse_k:
            x_snap_rfft = rfft(ex_snap)
            nyq_snap = (
                (float(np.real(x_snap_rfft[-1])) / float(Nz))
                * np.cos(np.pi * np.arange(Nz, dtype=float))
                if (Nz % 2 == 0)
                else 0.0
            )
            ex_snap_inband = ex_snap - float(np.mean(ex_snap)) - nyq_snap
            max_diff_target = float(np.max(np.abs(ex_phys - ex_snap_inband)))
            rel_err_target = max_diff_target / float(np.max(np.abs(ex_snap)))
            if rel_err_target >= 1.0e-9:
                raise RuntimeError(
                    f"spectral_spatial mode sum failed 1e-9 self-check: "
                    f"rel_err={rel_err_target:.3e} >= 1e-9."
                )
        else:
            max_diff_target = float(np.max(np.abs(ex_phys - ex_snap)))
            rel_err_target = max_diff_target / E0

        print(
            f"[launch {launch}] n_modes={len(k_m)} "
            f"max|E_mode_sum - target|={max_diff_target:.3e} V/m "
            f"(rel={rel_err_target:.3e})",
            flush=True,
        )

        ex_0 = np.zeros(Nz_nodes, dtype=float)
        ex_0[:Nz] = ex_phys
        ex_0[Nz] = ex_phys[0]

        hy_0 = np.zeros(Nz_nodes, dtype=float)
        hy_0[:Nz] = hy_phys
        hy_0[Nz] = 0.0

        for i in range(Nx):
            for j in range(Ny_nodes):
                solver.E[i, j, :, "x"] = ex_0
                solver.H[i, j, :, "y"] = hy_0

        if launch == "spectral_pcarrier":
            chi_pole_f0 = float(np.real(pole.chi_discrete(omega0, dt)))
            ex_m1_phys = np.real(np.exp(1j * (-w_m[None, :] * dt + phase_e)) @ a_m)
            p0_phys = chi_pole_f0 * ex_phys
            pm1_phys = chi_pole_f0 * ex_m1_phys
        else:
            chi_d_m = np.real(np.asarray(pole.chi_discrete(w_m, dt), dtype=complex))
            p0_phys = np.real(np.exp(1j * phase_e) @ (chi_d_m * a_m))
            pm1_phys = np.real(
                np.exp(1j * (-w_m[None, :] * dt + phase_e)) @ (chi_d_m * a_m)
            )

        p_0 = np.where(is_active_ex, p0_phys[k_phys], 0.0)
        p_m1 = np.where(is_active_ex, pm1_phys[k_phys], 0.0)
        alpha, xi, zeta, _, _ = g["lorentz"][0]
        g["lorentz"][0] = (alpha, xi, zeta, p_0, p_m1)

        if raman_init == "steady" and float(f_R) > 0.0 and g["raman"] is not None:
            inv = g["inv"]
            n_cells = g["n_cells"]
            tau_2 = float(params["tau_2_s"])
            c_zm = np.exp(1j * phase_e) * a_m[None, :]
            c_re = np.ascontiguousarray(np.real(c_zm))
            c_im = np.ascontiguousarray(np.imag(c_zm))
            batch_size = 256
            e2_cache: dict[int, np.ndarray] = {}

            def e2_at_time(t_val: float) -> np.ndarray:
                t_f = float(t_val)
                step_idx = round(t_f / dt)
                if abs(t_f - step_idx * dt) > 1.0e-6 * dt:
                    ex_t = c_re @ np.cos(w_m * t_f) - c_im @ np.sin(w_m * t_f)
                    e2_phys_t = ex_t * ex_t
                else:
                    if step_idx not in e2_cache:
                        e2_cache.clear()
                        s_end = min(1, step_idx + batch_size)
                        steps_arr = np.arange(step_idx, s_end, dtype=float)
                        wt = np.outer(w_m, steps_arr * dt)
                        ex_batch = c_re @ np.cos(wt) - c_im @ np.sin(wt)
                        e2_batch = ex_batch * ex_batch
                        for col_i, st in enumerate(range(step_idx, s_end)):
                            e2_cache[st] = e2_batch[:, col_i]
                    e2_phys_t = e2_cache[step_idx]
                e2_t = np.where(is_active_ex, e2_phys_t[k_phys], 0.0)
                if mat.coupling == "cell":
                    e2_t = np.bincount(inv, weights=e2_t, minlength=n_cells)
                return e2_t

            t_hist_s = 10.0 * T0 + 10.0 * tau_2
            S0, S_m1 = steady_raman_state(mat, dt, e2_at_time, t_hist_s)
            g["raman"][3], g["raman"][4] = S0, S_m1

    # Initial energies and backward-wave fraction at t = 0
    u_em_kerr_0 = float(solver.nonlinear_field_energy())
    u_pole_0 = _compute_lorentz_pole_energy(solver)
    u_total_0 = u_em_kerr_0 + u_pole_0
    bf_0 = _compute_backward_fraction(solver, Z_med)

    probe_ts = np.empty(total_steps, dtype=float)
    probe_flat_idx = k_probe * (Nx_nodes * Ny_nodes)

    pass_bf = []
    pass_u_total_drift = []
    pass_u_em_kerr_drift = []
    u_total_history = [u_total_0]
    max_bf = bf_0
    max_abs_u_total_drift = 0.0
    max_abs_u_em_kerr_drift = 0.0
    energy_check_stride = (
        1 if max_steps_override is not None else max(1, steps_per_pass // 10)
    )

    ckpt_dir = os.environ.get("CEM_CHECKPOINT_DIR")
    for n in range(total_steps):
        probe_ts[n] = solver.E.array[probe_flat_idx]
        solver.one_step()

        step_num = n + 1
        if ckpt_dir and step_num % steps_per_pass == 0:
            _write_probe_checkpoint(
                ckpt_dir, f_R, probe_ts[:step_num], step_num, total_steps
            )
        if (step_num % energy_check_stride == 0) or (step_num % steps_per_pass == 0):
            u_ek = float(solver.nonlinear_field_energy())
            u_p = _compute_lorentz_pole_energy(solver)
            u_tot = u_ek + u_p
            u_total_history.append(u_tot)
            drift_tot = u_tot / u_total_0 - 1.0
            drift_ek = u_ek / u_em_kerr_0 - 1.0
            max_abs_u_total_drift = max(max_abs_u_total_drift, abs(drift_tot))
            max_abs_u_em_kerr_drift = max(max_abs_u_em_kerr_drift, abs(drift_ek))
            bf_cur = _compute_backward_fraction(solver, Z_med)
            max_bf = max(max_bf, bf_cur)

            if (step_num % steps_per_pass == 0) and (len(pass_bf) < n_passes):
                pass_bf.append(float(bf_cur))
                pass_u_total_drift.append(float(drift_tot))
                pass_u_em_kerr_drift.append(float(drift_ek))

    run_label = (
        f"M0(T0={T0 * 1e15:.0f}fs,dx={dx * 1e9:.1f}nm)"
        if float(f_R) == 0.0
        else f"M1(T0={T0 * 1e15:.0f}fs,dx={dx * 1e9:.1f}nm,f_R={f_R})"
    )
    if float(f_R) == 0.0 and enforce_energy_gate:
        max_abs_u_total_drift = check_energy_gate(
            u_total_history,
            u_0=u_total_0,
            tol=energy_gate_tol,
            label=run_label,
            enforce=float(params["gamma_p_rad_s"]) == 0.0,
        )

    # Short-run early exit (used when unit testing the Maxwell energy gate)
    if max_steps_override is not None and total_steps < steps_per_pass:
        return {
            "f_R": float(f_R),
            "raman_init": raman_init,
            "launch": launch,
            "preflight": preflight_info,
            "probe_E_v_m": probe_ts,
            "probe_t_s": np.arange(total_steps, dtype=float) * dt,
            "u_total_history_J": u_total_history,
            "backward_fraction": {
                "t0": float(bf_0),
                "per_pass": pass_bf,
                "max": float(max_bf),
            },
            "energy_drift": {
                "U_total_0_J": float(u_total_0),
                "U_em_kerr_0_J": float(u_em_kerr_0),
                "U_pole_0_J": float(u_pole_0),
                "max_abs_rel_drift_total": float(max_abs_u_total_drift),
                "max_abs_rel_drift_em_kerr": float(max_abs_u_em_kerr_drift),
            },
            "wall_time_s": float(time.perf_counter() - t_start),
        }

    # Full-record analytic signal for locating pass arrival peaks
    t_full = np.arange(total_steps, dtype=float) * dt
    analytic_full = hilbert(probe_ts)
    env_abs_full = np.abs(analytic_full)

    # Separation half-width around each arrival peak (~0.45 * T_pass), padded to 2 * T_pass
    half_win = round(0.45 * steps_per_pass)
    win_len = 2 * half_win
    pad_len = 2 * steps_per_pass
    taper = tukey(win_len, alpha=0.15)

    # Initial pulse spectrum and centroid f_c(0) computed from the initial condition
    t_init_win = (np.arange(win_len, dtype=float) - half_win) * dt
    e_init_win = E0 / np.cosh(t_init_win / T0) * np.cos(omega0 * t_init_win) * taper
    e_init_pad = np.zeros(pad_len, dtype=float)
    e_init_pad[:win_len] = e_init_win
    band_min = float(params["band_min_hz"])
    band_max = float(params["band_max_hz"])
    f_axis_pad, s0_spec, fc_0 = compute_spectrum_and_centroid(
        e_init_pad, dt, band_min_hz=band_min, band_max_hz=band_max
    )
    f_mask = (f_axis_pad >= band_min) & (f_axis_pad <= band_max)
    f_band = f_axis_pad[f_mask]
    s0_band = s0_spec[f_mask]

    pass_distances = []
    pass_arrival_s = []
    pass_fc_hz = []
    pass_df_thz = []
    pass_i_peak = []
    pass_overlap = []
    pass_spectra = [s0_band / float(np.max(s0_band))]
    pass_t_rel = []
    pass_intensities = []

    prev_peak_idx = 0
    prev_step_delta = steps_per_pass
    pass1_window_e = np.array([], dtype=float)
    pass1_window_t = np.array([], dtype=float)

    for k in range(1, n_passes + 1):
        expected_idx = prev_peak_idx + prev_step_delta
        search_lo = max(half_win, expected_idx - int(0.40 * steps_per_pass))
        search_hi = min(
            total_steps - half_win - 1, expected_idx + int(0.45 * steps_per_pass)
        )
        local_idx = search_lo + int(np.argmax(env_abs_full[search_lo : search_hi + 1]))
        prev_step_delta = local_idx - prev_peak_idx
        prev_peak_idx = local_idx

        sl = slice(local_idx - half_win, local_idx + half_win)
        if k == 1:
            pass1_window_e = probe_ts[sl].copy()
            pass1_window_t = t_full[sl].copy()
        sig_win = probe_ts[sl] * taper
        t_win = t_full[sl]

        _, _, intensity_win = extract_hilbert_envelope(sig_win, t_win, omega0, n0)
        pk_local = int(np.argmax(intensity_win))
        i_pk = float(intensity_win[pk_local])
        t_pk = float(t_win[pk_local])
        t_rel = t_win - t_pk
        ov = normalized_sech2_overlap(intensity_win, t_rel, T0)

        sig_pad = np.zeros(pad_len, dtype=float)
        sig_pad[:win_len] = sig_win
        _, s_spec, fc_k = compute_spectrum_and_centroid(
            sig_pad, dt, band_min_hz=band_min, band_max_hz=band_max
        )
        s_band = s_spec[f_mask]

        pass_distances.append(float(k * L_dom))
        pass_arrival_s.append(t_pk)
        pass_fc_hz.append(fc_k)
        pass_df_thz.append(float((fc_k - fc_0) * 1.0e-12))
        pass_i_peak.append(i_pk)
        pass_overlap.append(ov)
        pass_spectra.append(s_band / float(np.max(s_band)))
        pass_t_rel.append(t_rel)
        pass_intensities.append(intensity_win)

    return {
        "f_R": float(f_R),
        "raman_init": raman_init,
        "launch": launch,
        "preflight": preflight_info,
        "fc_0_hz": fc_0,
        "pass_distances_m": pass_distances,
        "pass_arrival_s": pass_arrival_s,
        "pass_fc_hz": pass_fc_hz,
        "pass_df_thz": pass_df_thz,
        "pass_i_peak_w_m2": pass_i_peak,
        "pass_rel_drift": [float(ip / I0 - 1.0) for ip in pass_i_peak],
        "pass_max_abs_rel_drift": float(
            np.max(np.abs(np.asarray(pass_i_peak) / I0 - 1.0))
        ),
        "pass_shape_overlap": pass_overlap,
        "freqs_band_hz": f_band,
        "pass_spectra_norm": pass_spectra,
        "pass_t_rel": pass_t_rel,
        "pass_intensities": pass_intensities,
        "pass1_window_E_v_m": pass1_window_e,
        "pass1_window_t_s": pass1_window_t,
        "u_total_history_J": u_total_history,
        "backward_fraction": {
            "t0": float(bf_0),
            "per_pass": pass_bf,
            "max": float(max_bf),
        },
        "energy_drift": {
            "U_total_0_J": float(u_total_0),
            "U_em_kerr_0_J": float(u_em_kerr_0),
            "U_pole_0_J": float(u_pole_0),
            "rel_drift_total_per_pass": pass_u_total_drift,
            "max_abs_rel_drift_total": float(max_abs_u_total_drift),
            "final_rel_drift_total": float(pass_u_total_drift[-1]),
            "rel_drift_em_kerr_per_pass": pass_u_em_kerr_drift,
            "max_abs_rel_drift_em_kerr": float(max_abs_u_em_kerr_drift),
            "final_rel_drift_em_kerr": float(pass_u_em_kerr_drift[-1]),
        },
        "wall_time_s": float(time.perf_counter() - t_start),
    }


def _init_single_thread_worker() -> None:
    """Ensure worker process environment variables enforce single-threaded BLAS/OpenMP."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _execute_pool_task(task: dict) -> dict:
    """
    Execute a single Maxwell or GNLSE simulation task inside a worker process.

    Parameters
    ----------
    task : dict
        Task specification containing ``task_id``, ``kind`` (``'maxwell'`` or
        ``'gnlse'``), ``params``, and keyword arguments for the solver.

    Returns
    -------
    dict
        Completed task record including ``task_id``, ``result``, ``wall_time_s``,
        ``cpu_time_s``, and ``pid``.
    """
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    kind = task["kind"]
    params = task["params"]
    kwargs = dict(task.get("kwargs", {}))

    if kind == "maxwell":
        res = run_maxwell_pass_study(params, **kwargs)
        # Drop large per-pass time-domain windows not needed by summary.json or figures
        res.pop("pass_t_rel", None)
        res.pop("pass_intensities", None)
        res.pop("pass1_window_E_v_m", None)
        res.pop("pass1_window_t_s", None)
    elif kind == "gnlse":
        res = solve_gnlse(params, **kwargs)
        if not task.get("keep_arrays", False):
            res.pop("T_s", None)
            res.pop("pass_intensities", None)
            res.pop("A_final", None)
            res.pop("E_final", None)
    elif kind == "gnlse_conv":
        w_r_conv = float(kwargs.get("raman_envelope_weight", 1.0))
        c_res = solve_gnlse(
            params,
            f_R=params["f_R_raman"],
            raman_envelope_weight=w_r_conv,
            self_steepening=True,
            dispersion_mode="discrete",
            dz=params["dz_gnlse_m"],
            z_max=params["L_dom_m"],
            n_passes=1,
            record_every_step=False,
        )
        f_res = solve_gnlse(
            params,
            f_R=params["f_R_raman"],
            raman_envelope_weight=w_r_conv,
            self_steepening=True,
            dispersion_mode="discrete",
            dz=0.5 * params["dz_gnlse_m"],
            z_max=params["L_dom_m"],
            n_passes=1,
            record_every_step=False,
        )
        conv_env_rel_diff = float(
            np.max(np.abs(c_res["A_final"] - f_res["A_final"]))
            / np.max(np.abs(f_res["A_final"]))
        )
        conv_int_rel_diff = float(
            np.max(
                np.abs(np.abs(c_res["A_final"]) ** 2 - np.abs(f_res["A_final"]) ** 2)
            )
            / np.max(np.abs(f_res["A_final"]) ** 2)
        )
        res = {
            "distance_m": float(params["L_dom_m"]),
            "dz_coarse_m": float(c_res["dz_m"]),
            "dz_fine_m": float(f_res["dz_m"]),
            "max_rel_diff_envelope": conv_env_rel_diff,
            "max_rel_diff_intensity": conv_int_rel_diff,
            "wall_time_s": float(c_res["wall_time_s"] + f_res["wall_time_s"]),
        }
    else:
        raise ValueError(f"Unknown task kind: {kind!r}")

    wall_s = float(time.perf_counter() - t0_wall)
    cpu_s = float(time.process_time() - t0_cpu)
    return {
        "task_id": task["task_id"],
        "case_id": task["case_id"],
        "run_key": task["run_key"],
        "kind": kind,
        "pid": os.getpid(),
        "wall_time_s": wall_s,
        "cpu_time_s": cpu_s,
        "result": res,
    }


def format_ssfs_figure_title(
    t0_source: dict[str, dict] | list[float] | tuple[float, ...] | np.ndarray | float,
) -> str:
    """
    Build the ``fig_ssfs_vs_distance.png`` title naming the plotted ``T0`` values.

    Parameters
    ----------
    t0_source : dict or array_like or float
        Either the ``cases_out`` dictionary (keyed by ``case_id`` with
        ``case['parameters']['T0_fs']``) or a sequence/scalar of pulse duration
        parameters ``T0`` [fs].

    Returns
    -------
    str
        Figure title naming the plotted ``T0`` value(s) in [fs] and marked
        ``illustrative``.
    """
    if isinstance(t0_source, dict):
        raw_vals = []
        for c_data in t0_source.values():
            if isinstance(c_data, dict):
                if "parameters" in c_data and "T0_fs" in c_data["parameters"]:
                    raw_vals.append(float(c_data["parameters"]["T0_fs"]))
                elif "T0_fs" in c_data:
                    raw_vals.append(float(c_data["T0_fs"]))
    else:
        raw_vals = [
            float(v) for v in np.atleast_1d(np.asarray(t0_source, dtype=float)).ravel()
        ]

    unique_t0 = sorted(set(raw_vals))
    if not unique_t0:
        raise ValueError("No T0 values found to format SSFS figure title.")

    def _fmt_t0(val: float) -> str:
        return f"{val:.0f}" if float(val).is_integer() else f"{val:g}"

    t0_labels = [_fmt_t0(v) for v in unique_t0]
    if len(t0_labels) == 1:
        return f"Raman Self-Frequency Shift at $T_0 = {t0_labels[0]}$ fs (illustrative)"
    joined = ", ".join(t0_labels)
    return f"Raman Self-Frequency Shift for $T_0 = {joined}$ fs (illustrative)"


def make_figures(
    out_dir: Path,
    cases_out: dict[str, dict],
) -> tuple[Path, Path]:
    """
    Generate the two Brief v2 study figures in ``out_dir``.

    1. ``fig_spectrum_evolution.png``: two-panel spectrogram (wavelength [um] vs
       propagation distance [um]) comparing Maxwell FIT M1 vs GNLSE G1 at
       ``T0 = 30 fs`` on a shared colour scale (falls back to ``T0 = 15 fs`` in
       ``--sweep quick`` mode).
    2. ``fig_ssfs_vs_distance.png``: carrier frequency shift ``Delta f_c`` [THz]
       vs propagation distance [um] for the plotted ``T0`` values (Maxwell M1 and
       GNLSE G1), plus the Raman-off mutation curve (Maxwell M0 vs G1) together
       with its GNLSE partner G0 (both ``f_R = 0``), and Taylor ``beta2``-only /
       resolution comparison.

    Parameters
    ----------
    out_dir : Path
        Output directory for the PNG figures.
    cases_out : dict
        Completed case dictionaries keyed by ``case_id``.

    Returns
    -------
    fig1_path, fig2_path : Path
        Paths to the saved figures.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Select T0 = 30 fs (dx = 25 nm) for Figure 1 if available, else first case
    spec_case_id = (
        "T0_30fs_dx_25nm"
        if "T0_30fs_dx_25nm" in cases_out
        else next(iter(cases_out.keys()))
    )
    spec_case = cases_out[spec_case_id]
    spec_params = spec_case["parameters"]
    m1_spec = spec_case["runs"]["M1"]
    g1_spec = spec_case["runs"]["G1"]
    T0_spec_fs = float(spec_params["T0_fs"])
    L_dom_um = float(spec_params["L_dom_m"]) * 1.0e6
    n_passes = int(spec_params["n_passes"])
    z_passes_um = np.arange(0, n_passes + 1, dtype=float) * L_dom_um

    # Figure 1: Two-panel spectrogram (wavelength um vs distance um), M1 vs G1 at T0 = 30 fs
    fig1, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharex=True, sharey=True)
    vmin_db, vmax_db = -30.0, 0.0

    panels = [
        (
            axes[0],
            m1_spec,
            f"Maxwell FIT M1 ($T_0 = {T0_spec_fs:.0f}\\;\\mathrm{{fs}},\\;f_R = 0.18$, illustrative)",
        ),
        (
            axes[1],
            g1_spec,
            f"GNLSE G1 ($T_0 = {T0_spec_fs:.0f}\\;\\mathrm{{fs}},\\;f_R = 0.18$, exact $k_d$, illustrative)",
        ),
    ]

    mesh_handle = None
    for ax, res, title in panels:
        freqs = np.asarray(res["freqs_band_hz"], dtype=float)
        lam_um = (c / freqs) * 1.0e6
        order = np.argsort(lam_um)
        lam_sorted = lam_um[order]
        spec_mat = np.asarray(res["pass_spectra_norm"], dtype=float)[:, order]
        spec_db = 10.0 * np.log10(np.maximum(spec_mat, 1.0e-6))

        mesh_handle = ax.pcolormesh(
            z_passes_um,
            lam_sorted,
            spec_db.T,
            shading="gouraud",
            cmap="inferno",
            vmin=vmin_db,
            vmax=vmax_db,
        )
        ax.axhline(
            float(spec_params["wavelength_um"]),
            color="cyan",
            ls="--",
            lw=1.1,
            alpha=0.85,
            label=r"$\lambda_0 = 1.499\;\mu\mathrm{m}$",
        )
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(r"Propagation distance $z$ [$\mu\mathrm{m}$]")
        ax.set_ylim(1.25, 1.85)
        ax.grid(True, alpha=0.25, color="white", ls=":")

    axes[0].set_ylabel(r"Vacuum wavelength $\lambda$ [$\mu\mathrm{m}$]")
    axes[0].legend(loc="upper left", fontsize=8.8)

    fig1.suptitle(
        f"Periodic-z Kerr + Raman Soliton Spectrogram at $T_0 = {T0_spec_fs:.0f}\\;\\mathrm{{fs}}$ (illustrative)",
        fontsize=12.0,
    )
    fig1.tight_layout(rect=[0.0, 0.0, 0.90, 0.93])
    cbar_ax = fig1.add_axes([0.915, 0.14, 0.018, 0.74])
    cbar = fig1.colorbar(mesh_handle, cax=cbar_ax)
    cbar.set_label("Normalized spectral intensity [dB]")

    fig1_path = out_dir / "fig_spectrum_evolution.png"
    fig1.savefig(fig1_path, dpi=180)
    plt.close(fig1)

    # Figure 2: Delta f_c (THz) vs distance (um) for the plotted T0 values,
    # Maxwell M1 and GNLSE G1, plus f_R = 0 Maxwell M0 and GNLSE G0 partner curves
    fig2, ax2 = plt.subplots(figsize=(8.6, 5.2))
    palette = {
        "T0_15fs_dx_25nm": "#d62728",
        "T0_30fs_dx_25nm": "#1f77b4",
        "T0_60fs_dx_25nm": "#2ca02c",
    }
    plotted_t0_fs: list[float] = []

    for cid in ["T0_15fs_dx_25nm", "T0_30fs_dx_25nm", "T0_60fs_dx_25nm"]:
        if cid not in cases_out:
            continue
        c_data = cases_out[cid]
        t0_fs = float(c_data["parameters"]["T0_fs"])
        plotted_t0_fs.append(t0_fs)
        col = palette.get(cid, "#1f77b4")
        m1_c = c_data["runs"]["M1"]
        g1_c = c_data["runs"]["G1"]
        g1_b2_c = c_data["runs"]["G1_b2"]

        z_cont_um = np.asarray(g1_c["z_curve_m"], dtype=float) * 1.0e6
        z_pass_um = np.insert(
            np.asarray(m1_c["pass_distances_m"], dtype=float) * 1.0e6, 0, 0.0
        )
        df_m1_plot = np.insert(np.asarray(m1_c["pass_df_thz"], dtype=float), 0, 0.0)

        ax2.plot(
            z_cont_um,
            g1_c["df_curve_thz"],
            color=col,
            lw=2.0,
            label=f"GNLSE G1 ($T_0 = {t0_fs:.0f}\\;\\mathrm{{fs}}$, exact $k_d$)",
        )
        ax2.plot(
            z_pass_um,
            df_m1_plot,
            "o--",
            color=col,
            lw=1.4,
            ms=6.0,
            label=f"Maxwell M1 ($T_0 = {t0_fs:.0f}\\;\\mathrm{{fs}},\\;f_R = 0.18$)",
        )
        ax2.plot(
            np.asarray(g1_b2_c["z_curve_m"], dtype=float) * 1.0e6,
            g1_b2_c["df_curve_thz"],
            color=col,
            ls=":",
            lw=1.2,
            alpha=0.8,
            label=f"GNLSE G1_b2 ($T_0 = {t0_fs:.0f}\\;\\mathrm{{fs}}$, Taylor $\\beta_2$-only)",
        )

    if "T0_30fs_dx_12p5nm" in cases_out:
        c_fine = cases_out["T0_30fs_dx_12p5nm"]
        t0_fine_fs = float(c_fine["parameters"]["T0_fs"])
        plotted_t0_fs.append(t0_fine_fs)
        m1_f = c_fine["runs"]["M1"]
        z_f_um = np.insert(
            np.asarray(m1_f["pass_distances_m"], dtype=float) * 1.0e6, 0, 0.0
        )
        df_f_plot = np.insert(np.asarray(m1_f["pass_df_thz"], dtype=float), 0, 0.0)
        if "T0_30fs_dx_25nm" not in cases_out:
            g1_f = c_fine["runs"]["G1"]
            g1_b2_f = c_fine["runs"]["G1_b2"]
            ax2.plot(
                np.asarray(g1_f["z_curve_m"], dtype=float) * 1.0e6,
                g1_f["df_curve_thz"],
                color="#1f77b4",
                lw=2.0,
                label=f"GNLSE G1 ($T_0 = {t0_fine_fs:.0f}\\;\\mathrm{{fs}}$, exact $k_d$)",
            )
            ax2.plot(
                np.asarray(g1_b2_f["z_curve_m"], dtype=float) * 1.0e6,
                g1_b2_f["df_curve_thz"],
                color="#1f77b4",
                ls=":",
                lw=1.2,
                alpha=0.8,
                label=f"GNLSE G1_b2 ($T_0 = {t0_fine_fs:.0f}\\;\\mathrm{{fs}}$, Taylor $\\beta_2$-only)",
            )
        ax2.plot(
            z_f_um,
            df_f_plot,
            "^",
            color="#17becf",
            ms=6.5,
            label=r"Maxwell M1 ($T_0 = 30\;\mathrm{fs}$, 2x res $\Delta z = 12.5\;\mathrm{nm}$)",
        )

    # Mutation curve (M0 vs G1) and its GNLSE partner G0 (both f_R = 0)
    mut_case = cases_out[spec_case_id]
    m0_mut = mut_case["runs"]["M0"]
    g0_mut = mut_case["runs"]["G0"]
    t0_mut_fs = float(mut_case["parameters"]["T0_fs"])
    plotted_t0_fs.append(t0_mut_fs)
    if "z_curve_m" in g0_mut and "df_curve_thz" in g0_mut:
        z_g0_um = np.asarray(g0_mut["z_curve_m"], dtype=float) * 1.0e6
        df_g0_plot = np.asarray(g0_mut["df_curve_thz"], dtype=float)
    else:
        z_g0_um = np.insert(
            np.asarray(g0_mut["pass_distances_m"], dtype=float) * 1.0e6, 0, 0.0
        )
        df_g0_plot = np.insert(np.asarray(g0_mut["pass_df_thz"], dtype=float), 0, 0.0)
    ax2.plot(
        z_g0_um,
        df_g0_plot,
        "-",
        color="#7f7f7f",
        lw=1.8,
        label=f"GNLSE G0 ($T_0 = {t0_mut_fs:.0f}\\;\\mathrm{{fs}},\\;f_R = 0$)",
    )
    z_mut_um = np.insert(
        np.asarray(m0_mut["pass_distances_m"], dtype=float) * 1.0e6, 0, 0.0
    )
    df_m0_plot = np.insert(np.asarray(m0_mut["pass_df_thz"], dtype=float), 0, 0.0)
    ax2.plot(
        z_mut_um,
        df_m0_plot,
        "s-.",
        color="#333333",
        lw=1.5,
        ms=5.8,
        label=f"Mutation M0 ($T_0 = {t0_mut_fs:.0f}\\;\\mathrm{{fs}},\\;f_R = 0$ vs G1)",
    )

    ax2.set_xlabel(r"Propagation distance $z$ [$\mu\mathrm{m}$]")
    ax2.set_ylabel(r"Centroid frequency shift $\Delta f_c(z) = f_c(z) - f_c(0)$ [THz]")
    ax2.set_title(format_ssfs_figure_title(plotted_t0_fs))
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="lower left", fontsize=7.8, ncol=2)
    fig2.tight_layout()

    fig2_path = out_dir / "fig_ssfs_vs_distance.png"
    fig2.savefig(fig2_path, dpi=180)
    plt.close(fig2)

    return fig1_path, fig2_path


def _assemble_case_summary(
    case_id: str,
    resolution_label: str,
    params: dict,
    runs: dict[str, dict],
) -> tuple[dict, dict, list[dict]]:
    """
    Assemble per-case comparisons, ``sweep_table`` row, and per-``f_R`` records.

    Parameters
    ----------
    case_id : str
        Identifier such as ``'T0_30fs_dx_25nm'``.
    resolution_label : str
        Human-readable resolution tag (e.g. ``'1x (25.0 nm)'``).
    params : dict
        Derived parameters for this ``(T0, dx)`` configuration.
    runs : dict
        Completed run dictionaries ``M0``, ``M1``, ``G0``, ``G1``, ``G1ns``,
        ``G1_b2``, and ``conv``.

    Returns
    -------
    case_summary : dict
        Complete diagnostic dictionary for this case.
    table_row : dict
        Row dictionary for ``summary['sweep_table']``.
    f_r_rows : list of dict
        Two records (for ``f_R = 0.0`` and ``f_R = 0.18``) summarizing each
        Maxwell + GNLSE pair.
    """
    m0 = runs["M0"]
    m1 = runs["M1"]
    g0 = runs["G0"]
    g1 = runs["G1"]
    g1ns = runs["G1ns"]
    g1_b2 = runs["G1_b2"]
    conv = runs["conv"]

    df_m0 = np.asarray(m0["pass_df_thz"], dtype=float)
    df_m1 = np.asarray(m1["pass_df_thz"], dtype=float)
    df_g0 = np.asarray(g0["pass_df_thz"], dtype=float)
    df_g1 = np.asarray(g1["pass_df_thz"], dtype=float)
    df_g1ns = np.asarray(g1ns["pass_df_thz"], dtype=float)
    df_g1_b2 = np.asarray(g1_b2["pass_df_thz"], dtype=float)

    ipk_m0 = np.asarray(m0["pass_i_peak_w_m2"], dtype=float)
    ipk_g0 = np.asarray(g0["pass_i_peak_w_m2"], dtype=float)
    I0 = float(params["I0_w_m2"])

    rms_m1_g1 = float(np.sqrt(np.mean((df_m1 - df_g1) ** 2)))
    final_diff_m1_g1 = float(df_m1[-1] - df_g1[-1])

    rms_m1_g1ns = float(np.sqrt(np.mean((df_m1 - df_g1ns) ** 2)))
    final_diff_m1_g1ns = float(df_m1[-1] - df_g1ns[-1])

    rms_m1_g1_b2 = float(np.sqrt(np.mean((df_m1 - df_g1_b2) ** 2)))
    final_diff_m1_g1_b2 = float(df_m1[-1] - df_g1_b2[-1])

    rms_m0_g1 = float(np.sqrt(np.mean((df_m0 - df_g1) ** 2)))
    final_diff_m0_g1 = float(df_m0[-1] - df_g1[-1])
    mutation_ratio = float(rms_m0_g1 / max(rms_m1_g1, 1.0e-15))
    discriminates = bool(
        (rms_m0_g1 > 1.5 * rms_m1_g1)
        and (abs(final_diff_m0_g1) > 1.5 * abs(final_diff_m1_g1))
    )

    comparisons = {
        "a": {
            "description": "N=1, f_R=0: M0 vs G0 vs analytic initial I0 (illustrative)",
            "I0_w_m2": I0,
            "M0_max_abs_peak_rel_drift": m0["pass_max_abs_rel_drift"],
            "G0_max_abs_peak_rel_drift": g0["pass_max_abs_rel_drift"],
            "M0_vs_G0_max_rel_peak_diff": float(np.max(np.abs(ipk_m0 - ipk_g0) / I0)),
            "M0_peak_rel_drift_per_pass": m0["pass_rel_drift"],
            "G0_peak_rel_drift_per_pass": g0["pass_rel_drift"],
            "M0_shape_overlap_per_pass": m0["pass_shape_overlap"],
            "G0_shape_overlap_per_pass": g0["pass_shape_overlap"],
            "M0_min_shape_overlap": float(np.min(m0["pass_shape_overlap"])),
            "G0_min_shape_overlap": float(np.min(g0["pass_shape_overlap"])),
        },
        "b": {
            "description": (
                "f_R=0.18: Raman SSFS Delta f_c(z) M1 vs G1 (exact discrete k_d), "
                "G1_b2 (Taylor beta2-only control), and G1ns (self-steepening off)"
            ),
            "rms_diff_M1_vs_G1_thz": rms_m1_g1,
            "final_pass_diff_M1_vs_G1_thz": final_diff_m1_g1,
            "abs_final_pass_diff_M1_vs_G1_thz": abs(final_diff_m1_g1),
            "rms_diff_M1_vs_G1_b2_thz": rms_m1_g1_b2,
            "final_pass_diff_M1_vs_G1_b2_thz": final_diff_m1_g1_b2,
            "abs_final_pass_diff_M1_vs_G1_b2_thz": abs(final_diff_m1_g1_b2),
            "rms_diff_M1_vs_G1ns_thz": rms_m1_g1ns,
            "final_pass_diff_M1_vs_G1ns_thz": final_diff_m1_g1ns,
            "abs_final_pass_diff_M1_vs_G1ns_thz": abs(final_diff_m1_g1ns),
            "M1_final_df_thz": float(df_m1[-1]),
            "G1_final_df_thz": float(df_g1[-1]),
            "G1_b2_final_df_thz": float(df_g1_b2[-1]),
            "G1ns_final_df_thz": float(df_g1ns[-1]),
        },
        "c": {
            "description": (
                "Sensitivity/mutation check: M0 (Raman OFF in Maxwell) vs G1 (Raman ON in GNLSE)"
            ),
            "rms_diff_M0_vs_G1_thz": rms_m0_g1,
            "final_pass_diff_M0_vs_G1_thz": final_diff_m0_g1,
            "abs_final_pass_diff_M0_vs_G1_thz": abs(final_diff_m0_g1),
            "ratio_rms_c_over_b": mutation_ratio,
            "discriminates_raman": discriminates,
            "status": (
                "PASS: M0 vs G1 clearly disagrees with M1 vs G1"
                if discriminates
                else "FAIL: M0 vs G1 did not discriminate Raman SSFS"
            ),
        },
        "d": {
            "description": "Lossless pole energy drift (f_R=0 gate < 1e-3) and backward-wave fraction",
            "M0_energy_max_abs_rel_drift_total": m0["energy_drift"][
                "max_abs_rel_drift_total"
            ],
            "M0_energy_final_rel_drift_total": m0["energy_drift"][
                "final_rel_drift_total"
            ],
            "M0_energy_max_abs_rel_drift_em_kerr": m0["energy_drift"][
                "max_abs_rel_drift_em_kerr"
            ],
            "M0_energy_gate_pass": bool(
                m0["energy_drift"]["max_abs_rel_drift_total"] < 1.0e-3
            ),
            "M0_backward_fraction_t0": m0["backward_fraction"]["t0"],
            "M0_backward_fraction_max": m0["backward_fraction"]["max"],
            "M1_backward_fraction_t0": m1["backward_fraction"]["t0"],
            "M1_backward_fraction_max": m1["backward_fraction"]["max"],
        },
    }

    z_k_m = m1["pass_distances_m"]
    z_k_um = [float(z * 1.0e6) for z in z_k_m]

    case_wall_s = float(
        m0["wall_time_s"]
        + m1["wall_time_s"]
        + g0["wall_time_s"]
        + g1["wall_time_s"]
        + g1ns["wall_time_s"]
        + g1_b2["wall_time_s"]
        + conv["wall_time_s"]
    )

    table_row = {
        "case_id": case_id,
        "label": "illustrative",
        "T0": float(params["T0_fs"]),
        "T0_fs": float(params["T0_fs"]),
        "T0_s": float(params["T0_s"]),
        "resolution": resolution_label,
        "dx_nm": float(params["dx_nm"]),
        "dx_m": float(params["dx_m"]),
        "dt_fs": float(params["dt_fs"]),
        "dt_s": float(params["dt_s"]),
        "cells_per_wavelength_in_medium": float(
            params["cells_per_wavelength_in_medium"]
        ),
        "N_soliton": float(params["N_soliton"]),
        "beta2_discrete_s2_m": float(params["beta2_s2_m"]),
        "beta2_cont_s2_m": float(params["beta2_cont_s2_m"]),
        "f_R": [0.0, float(params["f_R_raman"])],
        "ssfs_rms_diff_M1_vs_G1": rms_m1_g1,
        "ssfs_rms_diff_M1_vs_G1_thz": rms_m1_g1,
        "final_diff": final_diff_m1_g1,
        "ssfs_final_diff_M1_vs_G1_thz": final_diff_m1_g1,
        "ssfs_abs_final_diff_M1_vs_G1_thz": abs(final_diff_m1_g1),
        "ssfs_rms_diff_M1_vs_G1_b2_thz": rms_m1_g1_b2,
        "ssfs_final_diff_M1_vs_G1_b2_thz": final_diff_m1_g1_b2,
        "ssfs_rms_diff_M1_vs_G1ns_thz": rms_m1_g1ns,
        "ssfs_final_diff_M1_vs_G1ns_thz": final_diff_m1_g1ns,
        "M1_final_df_thz": float(df_m1[-1]),
        "G1_final_df_thz": float(df_g1[-1]),
        "G1_b2_final_df_thz": float(df_g1_b2[-1]),
        "G1ns_final_df_thz": float(df_g1ns[-1]),
        "M0_final_df_thz": float(df_m0[-1]),
        "G0_final_df_thz": float(df_g0[-1]),
        "energy_drift": float(m0["energy_drift"]["max_abs_rel_drift_total"]),
        "energy_drift_M0_max_abs_rel": float(
            m0["energy_drift"]["max_abs_rel_drift_total"]
        ),
        "energy_drift_M1_max_abs_rel": float(
            m1["energy_drift"]["max_abs_rel_drift_total"]
        ),
        "energy_gate_pass": bool(
            m0["energy_drift"]["max_abs_rel_drift_total"] < 1.0e-3
        ),
        "backward_fraction": {
            "M0_t0": float(m0["backward_fraction"]["t0"]),
            "M0_max": float(m0["backward_fraction"]["max"]),
            "M1_t0": float(m1["backward_fraction"]["t0"]),
            "M1_max": float(m1["backward_fraction"]["max"]),
        },
        "backward_fraction_t0": float(m1["backward_fraction"]["t0"]),
        "backward_fraction_max": float(
            max(m0["backward_fraction"]["max"], m1["backward_fraction"]["max"])
        ),
        "mutation_rms_M0_vs_G1_thz": rms_m0_g1,
        "mutation_ratio": mutation_ratio,
        "mutation_discriminates": discriminates,
        "cells": int(params["total_cells"]),
        "Nx": int(params["Nx"]),
        "Ny": int(params["Ny"]),
        "Nz": int(params["Nz"]),
        "steps_per_pass": int(params["steps_per_pass"]),
        "steps": int(params["total_steps"]),
        "wall_time": case_wall_s,
        "wall_time_s": case_wall_s,
        "wall_time_breakdown_s": {
            "maxwell_M0": float(m0["wall_time_s"]),
            "maxwell_M1": float(m1["wall_time_s"]),
            "gnlse_G0": float(g0["wall_time_s"]),
            "gnlse_G1": float(g1["wall_time_s"]),
            "gnlse_G1ns": float(g1ns["wall_time_s"]),
            "gnlse_G1_b2": float(g1_b2["wall_time_s"]),
            "gnlse_convergence": float(conv["wall_time_s"]),
        },
        "preflight": m1["preflight"],
    }

    f_r_rows = [
        {
            "case_id": case_id,
            "T0_fs": float(params["T0_fs"]),
            "resolution": resolution_label,
            "dx_nm": float(params["dx_nm"]),
            "f_R": 0.0,
            "energy_drift": float(m0["energy_drift"]["max_abs_rel_drift_total"]),
            "energy_gate_pass": bool(
                m0["energy_drift"]["max_abs_rel_drift_total"] < 1.0e-3
            ),
            "backward_fraction_t0": float(m0["backward_fraction"]["t0"]),
            "backward_fraction_max": float(m0["backward_fraction"]["max"]),
            "M0_max_abs_peak_rel_drift": float(m0["pass_max_abs_rel_drift"]),
            "G0_max_abs_peak_rel_drift": float(g0["pass_max_abs_rel_drift"]),
            "mutation_rms_M0_vs_G1_thz": rms_m0_g1,
            "mutation_ratio": mutation_ratio,
            "cells": int(params["total_cells"]),
            "steps": int(params["total_steps"]),
            "wall_time_maxwell_s": float(m0["wall_time_s"]),
            "wall_time_gnlse_s": float(g0["wall_time_s"]),
            "preflight": m0["preflight"],
        },
        {
            "case_id": case_id,
            "T0_fs": float(params["T0_fs"]),
            "resolution": resolution_label,
            "dx_nm": float(params["dx_nm"]),
            "f_R": float(params["f_R_raman"]),
            "ssfs_rms_diff_M1_vs_G1_thz": rms_m1_g1,
            "ssfs_final_diff_M1_vs_G1_thz": final_diff_m1_g1,
            "ssfs_rms_diff_M1_vs_G1_b2_thz": rms_m1_g1_b2,
            "ssfs_final_diff_M1_vs_G1_b2_thz": final_diff_m1_g1_b2,
            "ssfs_rms_diff_M1_vs_G1ns_thz": rms_m1_g1ns,
            "ssfs_final_diff_M1_vs_G1ns_thz": final_diff_m1_g1ns,
            "energy_drift": float(m1["energy_drift"]["max_abs_rel_drift_total"]),
            "backward_fraction_t0": float(m1["backward_fraction"]["t0"]),
            "backward_fraction_max": float(m1["backward_fraction"]["max"]),
            "mutation_ratio": mutation_ratio,
            "cells": int(params["total_cells"]),
            "steps": int(params["total_steps"]),
            "wall_time_maxwell_s": float(m1["wall_time_s"]),
            "wall_time_gnlse_s": float(
                g1["wall_time_s"] + g1ns["wall_time_s"] + g1_b2["wall_time_s"]
            ),
            "preflight": m1["preflight"],
        },
    ]

    case_summary = {
        "case_id": case_id,
        "resolution": resolution_label,
        "parameters": params,
        "preflight": {
            "M0": m0["preflight"],
            "M1": m1["preflight"],
        },
        "timings_s": table_row["wall_time_breakdown_s"],
        "grid": {
            "Nx": params["Nx"],
            "Ny": params["Ny"],
            "Nz": params["Nz"],
            "total_cells": params["total_cells"],
            "dx_m": params["dx_m"],
            "dx_transverse_m": params["dx_transverse_m"],
            "dy_m": params["dy_m"],
            "dz_m": params["dz_m"],
            "dt_s": params["dt_s"],
            "courant_1d": params["courant_1d"],
            "cells_per_wavelength_in_medium": params["cells_per_wavelength_in_medium"],
            "box_t0_multiple": params["box_t0_multiple"],
            "box_t0_effective": params["box_t0_effective"],
            "n_passes": params["n_passes"],
            "steps_per_pass": params["steps_per_pass"],
            "total_steps": params["total_steps"],
            "L_dom_m": params["L_dom_m"],
            "z_probe_m": params["z_probe_m"],
        },
        "gnlse": {
            "scheme_main": g1["scheme"],
            "scheme_control_taylor_b2": g1_b2["scheme"],
            "N_T": g1["N_T"],
            "T_w_s": g1["T_w_s"],
            "dT_s": g1["dT_s"],
            "dz_m": g1["dz_m"],
            "dz_over_L_D": float(g1["dz_m"] / params["L_D_m"]),
            "steps_per_pass": g1["steps_per_pass"],
            "steps": g1["total_steps"],
            "raman_sum_h_dT_raw": g1["raman_sum_h_dT_raw"],
            "raman_sum_h_dT_normalized": g1["raman_sum_h_dT_normalized"],
            "convergence_check": conv,
        },
        "comparisons": comparisons,
        "backward_fraction": {
            "M0": m0["backward_fraction"],
            "M1": m1["backward_fraction"],
        },
        "energy_drift": {
            "formulation": (
                "U_total = U_EM + U_Kerr (from solver.nonlinear_field_energy()) + "
                "U_pole with U_pole = sum w_e dV_e (P_dot^2 + omega_p^2 P^2) / "
                "(2 eps_0 delta_eps omega_p^2), P = eps_0 p_cur, "
                "P_dot = eps_0 (p_cur - p_old) / dt"
            ),
            "M0": m0["energy_drift"],
            "M1": m1["energy_drift"],
        },
        "ssfs": {
            "pass_index": list(range(1, params["n_passes"] + 1)),
            "z_k_m": z_k_m,
            "z_k_um": z_k_um,
            "fc_0_hz": {
                "maxwell_M0": m0["fc_0_hz"],
                "maxwell_M1": m1["fc_0_hz"],
                "gnlse": g1["fc_0_hz"],
            },
            "Maxwell": {
                "M0_thz": df_m0.tolist(),
                "M1_thz": df_m1.tolist(),
            },
            "GNLSE": {
                "G0_thz": df_g0.tolist(),
                "G1_thz": df_g1.tolist(),
                "G1_b2_thz": df_g1_b2.tolist(),
                "G1ns_thz": df_g1ns.tolist(),
            },
            "continuous_z_um": [float(z * 1.0e6) for z in g1["z_curve_m"]],
            "continuous_G1_thz": g1["df_curve_thz"],
            "continuous_G1_b2_thz": g1_b2["df_curve_thz"],
            "continuous_G1ns_thz": g1ns["df_curve_thz"],
            "continuous_G0_thz": g0["df_curve_thz"],
        },
        "peak_drift": {
            "pass_index": list(range(1, params["n_passes"] + 1)),
            "z_k_um": z_k_um,
            "I0_w_m2": I0,
            "M0": {
                "I_peak_w_m2": m0["pass_i_peak_w_m2"],
                "rel_drift": m0["pass_rel_drift"],
                "max_abs_rel_drift": m0["pass_max_abs_rel_drift"],
            },
            "M1": {
                "I_peak_w_m2": m1["pass_i_peak_w_m2"],
                "rel_drift": m1["pass_rel_drift"],
                "max_abs_rel_drift": m1["pass_max_abs_rel_drift"],
            },
            "G0": {
                "I_peak_w_m2": g0["pass_i_peak_w_m2"],
                "rel_drift": g0["pass_rel_drift"],
                "max_abs_rel_drift": g0["pass_max_abs_rel_drift"],
            },
            "G1": {
                "I_peak_w_m2": g1["pass_i_peak_w_m2"],
                "rel_drift": g1["pass_rel_drift"],
                "max_abs_rel_drift": g1["pass_max_abs_rel_drift"],
            },
            "G1_b2": {
                "I_peak_w_m2": g1_b2["pass_i_peak_w_m2"],
                "rel_drift": g1_b2["pass_rel_drift"],
                "max_abs_rel_drift": g1_b2["pass_max_abs_rel_drift"],
            },
            "G1ns": {
                "I_peak_w_m2": g1ns["pass_i_peak_w_m2"],
                "rel_drift": g1ns["pass_rel_drift"],
                "max_abs_rel_drift": g1ns["pass_max_abs_rel_drift"],
            },
        },
        "runs": {
            "M0": m0,
            "M1": m1,
            "G0": g0,
            "G1": g1,
            "G1ns": g1ns,
            "G1_b2": g1_b2,
        },
    }
    return case_summary, table_row, f_r_rows


def run_study(
    out_dir: Path,
    specs: dict | None = None,
    *,
    sweep: str = "full",
    workers: int = 8,
    only_case: str | None = None,
    raman_envelope_weight: float = 1.0,
) -> dict:
    """
    Execute the Brief v2 periodic-z Kerr + Raman soliton feasibility study.

    Packs all independent Maxwell and GNLSE runs onto a worker pool of up to
    ``workers`` single-threaded processes, verifies the ``n2-standard-8``
    preflight check and lossless pole energy gate ``max |U(t)/U(0) - 1| < 1e-3``,
    and writes ``summary.json`` and the two PNG figures into ``out_dir``.

    Parameters
    ----------
    out_dir : Path
        Output directory for ``summary.json`` and figures.
    specs : dict, optional
        Optional specification override dictionary (defaults to :func:`get_fixed_specs`).
    sweep : {'full', 'quick'}, optional
        ``'full'`` runs ``T0 = 15, 30, 60 fs`` at ``dx = 25 nm`` plus the 2x
        resolution check ``T0 = 30 fs`` at ``dx = 12.5 nm``. ``'quick'`` runs
        ``T0 = 15 fs`` at ``dx = 25 nm`` only. Default ``'full'``.
    workers : int, optional
        Number of parallel worker processes. Default ``8``.
    only_case : str, optional
        Optional single ``case_id`` to run from the selected sweep.
    raman_envelope_weight : float, optional
        Raman envelope weight ``w_R`` [-] forwarded to :func:`solve_gnlse`.
        Default ``1.0``.

    Returns
    -------
    dict
        Summary payload written to ``summary.json``.
    """
    t_total_start = time.perf_counter()
    t_setup_start = time.perf_counter()

    base_cfg = (
        get_fixed_specs() if specs is None else {**get_fixed_specs(), **dict(specs)}
    )
    sweep_mode = str(sweep).lower()
    if sweep_mode not in {"full", "quick"}:
        raise ValueError(
            f"Unsupported sweep mode {sweep!r}; expected 'full' or 'quick'."
        )

    if sweep_mode == "full":
        case_configs = [
            ("T0_15fs_dx_25nm", "1x (25.0 nm)", 15.0e-15, float(base_cfg["dx_m"])),
            ("T0_30fs_dx_25nm", "1x (25.0 nm)", 30.0e-15, float(base_cfg["dx_m"])),
            ("T0_60fs_dx_25nm", "1x (25.0 nm)", 60.0e-15, float(base_cfg["dx_m"])),
            (
                "T0_30fs_dx_12p5nm",
                "2x (12.5 nm)",
                30.0e-15,
                float(base_cfg["dx_fine_m"]),
            ),
        ]
    else:
        case_configs = [
            ("T0_15fs_dx_25nm", "1x (25.0 nm)", 15.0e-15, float(base_cfg["dx_m"])),
        ]

    if only_case is not None:
        case_configs = [c for c in case_configs if c[0] == only_case]
        if not case_configs:
            raise ValueError(f"Case {only_case!r} is not in sweep {sweep_mode!r}.")

    case_params: dict[str, tuple[str, dict]] = {}
    tasks: list[dict] = []

    print(
        f"=== Wakis Periodic Soliton Study v2 (sweep={sweep_mode}, workers={workers}, illustrative) ==="
    )
    for case_id, res_label, t0_s, dx_m in case_configs:
        cfg_c = dict(base_cfg, T0_s=t0_s, dx_m=dx_m)
        p_c = compute_derived_parameters(cfg_c)
        case_params[case_id] = (res_label, p_c)

        # Preflight check on each configuration during setup as well as inside each Maxwell worker
        est_c = estimate(
            (p_c["Nx"], p_c["Ny"], p_c["Nz"]),
            steps=p_c["total_steps"],
            cpml=False,
        )
        probs_c = preflight(est_c, "n2-standard-8")
        if probs_c:
            raise MemoryError(
                f"Preflight check failed for {case_id}: " + "; ".join(probs_c)
            )
        print(
            f"[setup {case_id}] T0={p_c['T0_fs']:.0f} fs, dx={p_c['dx_nm']:.1f} nm "
            f"({p_c['cells_per_wavelength_in_medium']:.1f} cells/lambda_med), "
            f"dt_fs={p_c['dt_fs']:.4f} fs, courant_1d={p_c['courant_1d']:.4f}, "
            f"beta2_d={p_c['beta2_s2_m']:.4e} s^2/m, N={p_c['N_soliton']:.6f}, "
            f"L_D={p_c['L_D_m'] * 1e6:.2f} um, Nz={p_c['Nz']} (cells={p_c['total_cells']}), "
            f"n_passes={p_c['n_passes']}, box_t0_effective={p_c['box_t0_effective']:.2f}, "
            f"steps={p_c['total_steps']}, est RAM={est_c.host_bytes / 1e9:.2f} GB"
        )

        f_r_val = float(p_c["f_R_raman"])
        w_r_val = float(raman_envelope_weight)
        # Schedule heaviest Maxwell tasks first so 8 workers stay balanced
        tasks.append(
            {
                "task_id": f"{case_id}:M0",
                "case_id": case_id,
                "run_key": "M0",
                "kind": "maxwell",
                "priority": int(p_c["total_steps"]) * int(p_c["total_cells"]),
                "params": p_c,
                "kwargs": {"f_R": 0.0},
            }
        )
        tasks.append(
            {
                "task_id": f"{case_id}:M1",
                "case_id": case_id,
                "run_key": "M1",
                "kind": "maxwell",
                "priority": int(p_c["total_steps"]) * int(p_c["total_cells"]),
                "params": p_c,
                "kwargs": {"f_R": f_r_val},
            }
        )
        tasks.append(
            {
                "task_id": f"{case_id}:G0",
                "case_id": case_id,
                "run_key": "G0",
                "kind": "gnlse",
                "priority": 100,
                "params": p_c,
                "kwargs": {
                    "f_R": 0.0,
                    "raman_envelope_weight": w_r_val,
                    "self_steepening": True,
                    "dispersion_mode": "discrete",
                },
            }
        )
        tasks.append(
            {
                "task_id": f"{case_id}:G1",
                "case_id": case_id,
                "run_key": "G1",
                "kind": "gnlse",
                "priority": 100,
                "params": p_c,
                "kwargs": {
                    "f_R": f_r_val,
                    "raman_envelope_weight": w_r_val,
                    "self_steepening": True,
                    "dispersion_mode": "discrete",
                },
            }
        )
        tasks.append(
            {
                "task_id": f"{case_id}:G1ns",
                "case_id": case_id,
                "run_key": "G1ns",
                "kind": "gnlse",
                "priority": 100,
                "params": p_c,
                "kwargs": {
                    "f_R": f_r_val,
                    "raman_envelope_weight": w_r_val,
                    "self_steepening": False,
                    "dispersion_mode": "discrete",
                },
            }
        )
        tasks.append(
            {
                "task_id": f"{case_id}:G1_b2",
                "case_id": case_id,
                "run_key": "G1_b2",
                "kind": "gnlse",
                "priority": 100,
                "params": p_c,
                "kwargs": {
                    "f_R": f_r_val,
                    "raman_envelope_weight": w_r_val,
                    "self_steepening": True,
                    "dispersion_mode": "taylor_b2",
                },
            }
        )
        tasks.append(
            {
                "task_id": f"{case_id}:conv",
                "case_id": case_id,
                "run_key": "conv",
                "kind": "gnlse_conv",
                "priority": 50,
                "params": p_c,
                "kwargs": {"raman_envelope_weight": w_r_val},
            }
        )

    # Sort descending by priority so longest Maxwell runs start immediately across the pool
    tasks.sort(key=lambda item: item["priority"], reverse=True)
    t_setup = float(time.perf_counter() - t_setup_start)

    cpu_count = int(os.cpu_count() or 1)
    n_workers = max(1, min(int(workers), len(tasks)))
    t_pool_start = time.perf_counter()

    completed_records: list[dict] = []
    if n_workers == 1:
        _init_single_thread_worker()
        for t_spec in tasks:
            rec = _execute_pool_task(t_spec)
            completed_records.append(rec)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_single_thread_worker,
        ) as pool:
            completed_records = list(pool.map(_execute_pool_task, tasks))

    phase_wall_s = float(time.perf_counter() - t_pool_start)
    sum_task_wall_s = float(sum(r["wall_time_s"] for r in completed_records))
    sum_task_cpu_s = float(sum(r["cpu_time_s"] for r in completed_records))
    eff_speedup = sum_task_wall_s / max(phase_wall_s, 1.0e-12)
    worker_pids = sorted({int(r["pid"]) for r in completed_records})

    parallel_stats = {
        "cpu_count": cpu_count,
        "workers_requested": int(workers),
        "workers_used": n_workers,
        "unique_worker_pids": worker_pids,
        "num_tasks": len(completed_records),
        "phase_wall_time_s": phase_wall_s,
        "sum_task_wall_times_s": sum_task_wall_s,
        "sum_task_cpu_times_s": sum_task_cpu_s,
        "effective_parallel_speedup": eff_speedup,
        "cpu_utilization_fraction_of_workers": float(eff_speedup / max(n_workers, 1)),
        "cpu_utilization_fraction_of_machine": float(eff_speedup / max(cpu_count, 1)),
        "single_thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "1"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", "1"),
        },
    }
    print(
        f"[parallel] Completed {len(completed_records)} tasks on {n_workers} workers "
        f"(cpu_count={cpu_count}) in {phase_wall_s:.2f} s wall "
        f"(sum task wall={sum_task_wall_s:.2f} s, speedup={eff_speedup:.2f}x)."
    )

    runs_by_case: dict[str, dict[str, dict]] = {
        cid: {} for cid, _, _, _ in case_configs
    }
    for rec in completed_records:
        runs_by_case[rec["case_id"]][rec["run_key"]] = rec["result"]

    cases_out: dict[str, dict] = {}
    sweep_table: list[dict] = []
    sweep_runs_by_f_r: list[dict] = []

    print(
        "\n=== Sweep Summary Table (illustrative parameters, gamma_p = 0 lossless pole) ==="
    )
    print(
        f"{'Case':<20} {'T0[fs]':>6} {'dx[nm]':>6} {'c/lam':>6} "
        f"{'RMS(M1,G1)[THz]':>16} {'Fin(M1-G1)[THz]':>16} {'RMS(M1,G1_b2)':>14} "
        f"{'max|dU/U0|(M0)':>15} {'BF_max':>10} {'MutRatio':>9} {'Wall[s]':>8}"
    )
    for case_id, res_label, _, _ in case_configs:
        _, p_c = case_params[case_id]
        case_sum, row, fr_rows = _assemble_case_summary(
            case_id, res_label, p_c, runs_by_case[case_id]
        )
        cases_out[case_id] = case_sum
        sweep_table.append(row)
        sweep_runs_by_f_r.extend(fr_rows)
        print(
            f"{case_id:<20} {row['T0_fs']:6.1f} {row['dx_nm']:6.1f} "
            f"{row['cells_per_wavelength_in_medium']:6.1f} "
            f"{row['ssfs_rms_diff_M1_vs_G1_thz']:16.4f} "
            f"{row['ssfs_final_diff_M1_vs_G1_thz']:+16.4f} "
            f"{row['ssfs_rms_diff_M1_vs_G1_b2_thz']:14.4f} "
            f"{row['energy_drift']:15.3e} "
            f"{row['backward_fraction_max']:10.3e} "
            f"{row['mutation_ratio']:9.2f} "
            f"{row['wall_time_s']:8.2f}"
        )

    fig1_path, fig2_path = make_figures(out_dir, cases_out)

    # Strip in-memory raw run dicts from cases_out before JSON serialization
    cases_json = {}
    for cid, cdict in cases_out.items():
        c_copy = dict(cdict)
        c_copy.pop("runs", None)
        cases_json[cid] = c_copy

    # Resolution check block (T0 = 30 fs at 25 nm vs 12.5 nm)
    resolution_check = {}
    if "T0_30fs_dx_25nm" in cases_out and "T0_30fs_dx_12p5nm" in cases_out:
        r_1x = next(r for r in sweep_table if r["case_id"] == "T0_30fs_dx_25nm")
        r_2x = next(r for r in sweep_table if r["case_id"] == "T0_30fs_dx_12p5nm")
        resolution_check = {
            "description": (
                "T0 = 30 fs resolution check: 1x (dx = 25 nm, ~40 cells/lambda_med) "
                "vs 2x (dx = 12.5 nm, ~80 cells/lambda_med), illustrative"
            ),
            "1x_25nm": {
                "dx_nm": r_1x["dx_nm"],
                "dt_fs": r_1x["dt_fs"],
                "cells_per_wavelength_in_medium": r_1x[
                    "cells_per_wavelength_in_medium"
                ],
                "beta2_discrete_s2_m": r_1x["beta2_discrete_s2_m"],
                "ssfs_rms_diff_M1_vs_G1_thz": r_1x["ssfs_rms_diff_M1_vs_G1_thz"],
                "ssfs_final_diff_M1_vs_G1_thz": r_1x["ssfs_final_diff_M1_vs_G1_thz"],
                "energy_drift_M0_max_abs_rel": r_1x["energy_drift_M0_max_abs_rel"],
                "backward_fraction_t0": r_1x["backward_fraction_t0"],
                "backward_fraction_max": r_1x["backward_fraction_max"],
                "cells": r_1x["cells"],
                "steps": r_1x["steps"],
                "wall_time_s": r_1x["wall_time_s"],
            },
            "2x_12p5nm": {
                "dx_nm": r_2x["dx_nm"],
                "dt_fs": r_2x["dt_fs"],
                "cells_per_wavelength_in_medium": r_2x[
                    "cells_per_wavelength_in_medium"
                ],
                "beta2_discrete_s2_m": r_2x["beta2_discrete_s2_m"],
                "ssfs_rms_diff_M1_vs_G1_thz": r_2x["ssfs_rms_diff_M1_vs_G1_thz"],
                "ssfs_final_diff_M1_vs_G1_thz": r_2x["ssfs_final_diff_M1_vs_G1_thz"],
                "energy_drift_M0_max_abs_rel": r_2x["energy_drift_M0_max_abs_rel"],
                "backward_fraction_t0": r_2x["backward_fraction_t0"],
                "backward_fraction_max": r_2x["backward_fraction_max"],
                "cells": r_2x["cells"],
                "steps": r_2x["steps"],
                "wall_time_s": r_2x["wall_time_s"],
            },
        }

    # Reference case for top-level keys (T0 = 30 fs at 25 nm in full sweep, else first case)
    ref_cid = (
        "T0_30fs_dx_25nm"
        if "T0_30fs_dx_25nm" in cases_json
        else next(iter(cases_json.keys()))
    )
    ref_case = cases_json[ref_cid]
    t_total = float(time.perf_counter() - t_total_start)

    summary = {
        "label": "illustrative",
        "sweep_mode": sweep_mode,
        "reference_case_id": ref_cid,
        "sweep_table": sweep_table,
        "sweep_runs_by_f_R": sweep_runs_by_f_r,
        "resolution_check": resolution_check,
        "parallel_execution": parallel_stats,
        "raman_sampling": {
            "dT_s": ref_case["parameters"]["dT_s"],
            "dT_fs": float(ref_case["parameters"]["dT_s"] * 1.0e15),
            "N_T": ref_case["parameters"]["N_T"],
            "T_w_s": ref_case["parameters"]["T_w_s"],
            "raman_sum_h_dT_raw": ref_case["gnlse"]["raman_sum_h_dT_raw"],
            "raman_sum_h_dT_normalized": ref_case["gnlse"]["raman_sum_h_dT_normalized"],
            "note": (
                "h_R from KerrMaterial.raman_impulse_response sampled on the GNLSE T "
                "grid with dT = T_w / N_T = 0.06103515625 fs and normalized so "
                "sum(h_R) * dT = 1; identical discrete h_R used across every T0 and "
                "every spatial resolution."
            ),
        },
        "cases": cases_json,
        "parameters": ref_case["parameters"],
        "timings_s": {
            "setup": t_setup,
            "parallel_pool_wall": phase_wall_s,
            "sum_tasks_wall": sum_task_wall_s,
            **ref_case["timings_s"],
            "total": t_total,
        },
        "grid": ref_case["grid"],
        "gnlse": ref_case["gnlse"],
        "comparisons": ref_case["comparisons"],
        "backward_fraction": ref_case["backward_fraction"],
        "energy_drift": ref_case["energy_drift"],
        "ssfs": ref_case["ssfs"],
        "peak_drift": ref_case["peak_drift"],
        "figures": {
            "spectrum_evolution": str(fig1_path),
            "ssfs_vs_distance": str(fig2_path),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[done] Wrote {summary_path}, {fig1_path}, and {fig2_path} in {t_total:.2f} s."
    )
    return summary


def run_gnlse_raman_check(
    out_dir: Path,
    specs: dict | None = None,
    *,
    t0_values_fs: tuple[float, ...] | list[float] = (15.0, 30.0),
    w_r_items: tuple[tuple[str, float], ...] = (("1.0", 1.0), ("2/3", 2.0 / 3.0)),
    dz_override: float | None = None,
    n_passes_override: int | None = None,
    workers: int = 4,
) -> dict:
    """
    Run the GNLSE-only Raman envelope weight check and write ``gnlse_raman_check.json``.

    For each ``T0`` in ``t0_values_fs`` (default ``{15 fs, 30 fs}``) at
    ``dx = 25 nm`` and ``f_R = 0.18``, integrates GNLSE G1 (self-steepening on,
    exact discrete dispersion ``k_d(omega)``) with ``w_R = 1.0`` and
    ``w_R = 2/3`` over the same domain passes and distances as the sweep,
    without running Maxwell.

    Parameters
    ----------
    out_dir : Path
        Output directory where ``gnlse_raman_check.json`` is written.
    specs : dict, optional
        Optional specification override dictionary (defaults to :func:`get_fixed_specs`).
    t0_values_fs : sequence of float, optional
        Pulse durations ``T0`` [fs] to evaluate. Default ``(15.0, 30.0)``.
    w_r_items : sequence of (str, float), optional
        Pairs of ``(label, w_R)`` Raman envelope weights [-]. Default
        ``(('1.0', 1.0), ('2/3', 2.0 / 3.0))``.
    dz_override : float, optional
        Optional GNLSE spatial step override [m] for fast unit tests.
    n_passes_override : int, optional
        Optional pass count override [-] for fast unit tests.
    workers : int, optional
        Maximum parallel worker processes. Default ``4``.

    Returns
    -------
    dict
        Payload written to ``out_dir / 'gnlse_raman_check.json'``.
    """
    t_start = time.perf_counter()
    base_cfg = (
        get_fixed_specs() if specs is None else {**get_fixed_specs(), **dict(specs)}
    )
    dx_m = float(base_cfg["dx_m"])
    f_r_val = float(base_cfg["f_R_raman"])

    weights_meta: dict[str, dict] = {}
    for w_label, w_val in w_r_items:
        w_f = float(w_val)
        dc_gain = float((1.0 - f_r_val) + w_f * f_r_val)
        f_env = float((w_f * f_r_val) / dc_gain) if dc_gain != 0.0 else 0.0
        weights_meta[w_label] = {
            "w_R": w_f,
            "raman_envelope_weight": w_f,
            "f_R": f_r_val,
            "f_env": f_env,
            "total_dc_gain_factor": dc_gain,
            "dc_gain_factor": dc_gain,
        }

    print("=== Wakis GNLSE Raman Envelope Weight Check (GNLSE only, illustrative) ===")

    params_by_t0: dict[float, dict] = {}
    tasks: list[dict] = []
    for t0_fs in t0_values_fs:
        t0_f = float(t0_fs)
        p_c = compute_derived_parameters(
            {**base_cfg, "T0_s": t0_f * 1.0e-15, "dx_m": dx_m}
        )
        params_by_t0[t0_f] = p_c
        t0_tag = f"T0_{round(t0_f)}fs" if t0_f.is_integer() else f"T0_{t0_f:g}fs"
        for w_label, w_val in w_r_items:
            w_f = float(w_val)
            tasks.append(
                {
                    "task_id": f"{t0_tag}:w_R={w_label}",
                    "case_id": t0_tag,
                    "run_key": w_label,
                    "kind": "gnlse",
                    "params": p_c,
                    "kwargs": {
                        "f_R": f_r_val,
                        "raman_envelope_weight": w_f,
                        "self_steepening": True,
                        "dispersion_mode": "discrete",
                        "dz": dz_override,
                        "n_passes": n_passes_override,
                        "record_every_step": False,
                    },
                }
            )

    n_workers = (
        1
        if dz_override is not None
        else max(1, min(int(workers), len(tasks), int(os.cpu_count() or 1)))
    )
    if n_workers == 1:
        _init_single_thread_worker()
        completed = [_execute_pool_task(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_single_thread_worker,
        ) as pool:
            completed = list(pool.map(_execute_pool_task, tasks))

    results_map: dict[tuple[str, str], dict] = {
        (rec["case_id"], rec["run_key"]): rec["result"] for rec in completed
    }

    cases_dict: dict[str, dict] = {}
    top_t0_keys: dict[str, dict] = {}
    flat_runs: list[dict] = []

    for t0_fs in t0_values_fs:
        t0_f = float(t0_fs)
        p_c = params_by_t0[t0_f]
        t0_tag = f"T0_{round(t0_f)}fs" if t0_f.is_integer() else f"T0_{t0_f:g}fs"
        t0_short = f"{round(t0_f)}fs" if t0_f.is_integer() else f"{t0_f:g}fs"

        per_w: dict[str, dict] = {}
        for w_label, w_val in w_r_items:
            w_f = float(w_val)
            res = results_map[(t0_tag, w_label)]
            z_k_m = [float(z) for z in res["pass_distances_m"]]
            z_k_um = [float(z * 1.0e6) for z in z_k_m]
            delta_fc_thz = [float(df) for df in res["pass_df_thz"]]
            final_thz = float(delta_fc_thz[-1])
            dc_gain = float(res["total_dc_gain_factor"])
            f_env = float(res["f_env"])

            entry = {
                "T0_fs": t0_f,
                "T0_s": float(p_c["T0_s"]),
                "dx_nm": float(p_c["dx_nm"]),
                "dx_m": float(p_c["dx_m"]),
                "f_R": f_r_val,
                "w_R": w_f,
                "w_R_label": str(w_label),
                "raman_envelope_weight": w_f,
                "f_env": f_env,
                "total_dc_gain_factor": dc_gain,
                "dc_gain_factor": dc_gain,
                "dispersion_mode": str(res["dispersion_mode"]),
                "self_steepening": bool(res["self_steepening"]),
                "n_passes": len(z_k_um),
                "L_D_m": float(p_c["L_D_m"]),
                "L_D_um": float(p_c["L_D_m"] * 1.0e6),
                "L_dom_m": float(p_c["L_dom_m"]),
                "L_dom_um": float(p_c["L_dom_m"] * 1.0e6),
                "z_k_m": z_k_m,
                "z_k_um": z_k_um,
                "delta_fc_thz": delta_fc_thz,
                "final_thz": final_thz,
                "fc_0_hz": float(res["fc_0_hz"]),
                "pass_fc_hz": [float(fc) for fc in res["pass_fc_hz"]],
                "pass_i_peak_w_m2": [float(ip) for ip in res["pass_i_peak_w_m2"]],
                "pass_shape_overlap": [float(ov) for ov in res["pass_shape_overlap"]],
                "dz_gnlse_m": float(res["dz_m"]),
                "total_steps_gnlse": int(res["total_steps"]),
                "wall_time_s": float(res["wall_time_s"]),
            }
            per_w[w_label] = entry
            per_w[f"w_R_{w_label}"] = entry
            flat_runs.append(entry)
            print(
                f"[{t0_tag} w_R={w_label}] f_env={f_env:.6f}, "
                f"dc_gain={dc_gain:.6f}, final_thz={final_thz:+.6f} THz, "
                f"delta_fc_thz={[round(x, 6) for x in delta_fc_thz]} "
                f"({entry['wall_time_s']:.2f} s)"
            )

        first_entry = next(iter(per_w.values()))
        t0_block: dict = {
            "T0_fs": t0_f,
            "T0_s": float(p_c["T0_s"]),
            "dx_nm": float(p_c["dx_nm"]),
            "f_R": f_r_val,
            "L_D_um": float(p_c["L_D_m"] * 1.0e6),
            "L_dom_um": float(p_c["L_dom_m"] * 1.0e6),
            "z_k_um": first_entry["z_k_um"],
            "weights": {w_label: per_w[w_label] for w_label, _ in w_r_items},
            **per_w,
        }
        if "1.0" in per_w and "2/3" in per_w:
            df_1 = np.asarray(per_w["1.0"]["delta_fc_thz"], dtype=float)
            df_23 = np.asarray(per_w["2/3"]["delta_fc_thz"], dtype=float)
            ratios = np.divide(
                df_23,
                df_1,
                out=np.zeros_like(df_23),
                where=np.abs(df_1) > 1.0e-30,
            )
            t0_block["ratio_delta_fc_2_3_over_1_0"] = [float(r) for r in ratios]
            t0_block["ratio_final_2_3_over_1_0"] = float(ratios[-1])

        cases_dict[t0_tag] = t0_block
        top_t0_keys[t0_tag] = t0_block
        top_t0_keys[t0_short] = t0_block

    payload = {
        "label": "illustrative",
        "mode": "gnlse_raman_check",
        "f_R": f_r_val,
        "dx_nm": float(dx_m * 1.0e9),
        "T0_values_fs": [float(t) for t in t0_values_fs],
        "w_R_values": [float(w) for _, w in w_r_items],
        "weights": weights_meta,
        **top_t0_keys,
        "cases": cases_dict,
        "runs": flat_runs,
        "wall_time_s": float(time.perf_counter() - t_start),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gnlse_raman_check.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {out_path} in {payload['wall_time_s']:.2f} s.")
    return payload


def main() -> None:
    """CLI entry point for the periodic-z Kerr + Raman soliton feasibility study."""
    default_out = Path(__file__).resolve().parent / "results"
    parser = argparse.ArgumentParser(
        description=(
            "Periodic-z Kerr + Raman soliton feasibility study v2 "
            "(illustrative parameters)."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help="Output directory for summary.json and figures (default: results/).",
    )
    parser.add_argument(
        "--sweep",
        choices=["full", "quick"],
        default="full",
        help="Sweep mode: 'full' (T0=15,30,60 fs + 2x res check) or 'quick' (T0=15 fs only).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel worker processes (default: 8).",
    )
    parser.add_argument(
        "--case",
        default=None,
        help=(
            "Run only one sweep case by id, e.g. T0_30fs_dx_12p5nm (default: all cases "
            "of the sweep). Use one case per Batch job."
        ),
    )
    parser.add_argument(
        "--gnlse-raman-check",
        action="store_true",
        help=(
            "Run only the GNLSE Raman envelope weight check (w_R = 1.0 vs 2/3 at "
            "T0 = 15, 30 fs, dx = 25 nm, f_R = 0.18) and write gnlse_raman_check.json."
        ),
    )
    parser.add_argument(
        "--box-t0-multiple",
        type=float,
        default=None,
        help=(
            "Periodic box length in units of vg * T0 "
            "(default: None, uses domain_ld_multiple * L_D)."
        ),
    )
    parser.add_argument(
        "--dx-transverse-nm",
        type=float,
        default=None,
        help="Transverse cell size along x and y in nm (default: None, uses dx).",
    )
    parser.add_argument(
        "--courant",
        type=float,
        default=None,
        help="Vacuum 3D Courant number (default: fixed spec value).",
    )
    parser.add_argument(
        "--nx-transverse",
        type=int,
        default=None,
        help="Transverse physical cell count along both x and y (sets Nx and Ny).",
    )
    parser.add_argument(
        "--nl-ex-edges-only",
        action="store_true",
        help="Register the nonlinear/Lorentz material on E_x edges only (same result, faster).",
    )
    parser.add_argument(
        "--energy-gate-tol",
        type=float,
        default=None,
        help="Lossless M0 energy gate tolerance (default: fixed spec value 1e-3).",
    )
    args = parser.parse_args()
    specs: dict = {"nl_ex_edges_only": True} if args.nl_ex_edges_only else {}
    if args.energy_gate_tol is not None:
        specs["energy_gate_tol"] = float(args.energy_gate_tol)
    if args.box_t0_multiple is not None:
        specs["box_t0_multiple"] = float(args.box_t0_multiple)
    if args.dx_transverse_nm is not None:
        specs["dx_transverse_m"] = float(args.dx_transverse_nm) * 1.0e-9
    if args.courant is not None:
        specs["courant"] = float(args.courant)
    if args.nx_transverse is not None:
        specs["Nx"] = int(args.nx_transverse)
        specs["Ny"] = int(args.nx_transverse)

    if args.gnlse_raman_check:
        run_gnlse_raman_check(args.out, specs=specs or None, workers=args.workers)
        return
    run_study(
        args.out,
        specs=specs or None,
        sweep=args.sweep,
        workers=args.workers,
        only_case=args.case,
    )


if __name__ == "__main__":
    main()
