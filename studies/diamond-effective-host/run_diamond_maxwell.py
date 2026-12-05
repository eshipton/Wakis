# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Wakis FIT 3D Maxwell driver for the diamond effective host study.

Provides:
- Multi-pole exact discrete spectral launch of a forward-propagating hyperbolic
  secant pulse on a periodic Yee/FIT grid.
- Linear dispersion verification against the fitted discrete dispersion
  relation ``k_d(omega)`` (and comparison with the continuous relation
  ``k_c(omega)``), Group Velocity Dispersion (GVD) and Third-Order Dispersion
  (TOD) extraction via cubic spline, and multi-pole electromagnetic + ADE
  energy conservation.
- Nonlinear Kerr + Raman propagation smoke test, per-pass Hilbert envelope and
  spectral centroid tracking, and wall-clock performance measurement.
- Production configuration and cost model generator
  (``production_configs.json``).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.constants import c, epsilon_0, femto, mega, milli, nano, pi, tera
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

_STUDY_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STUDY_DIR.parents[1]
_SOLITON_STUDY_DIR = _REPO_ROOT / "studies" / "nonlinear-periodic-soliton"
for _p in (str(_STUDY_DIR), str(_SOLITON_STUDY_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import host_model  # noqa: E402
import wakis  # noqa: E402
from run_periodic_soliton import (  # noqa: E402
    discrete_yee_impedance,
    extract_hilbert_envelope,
)
from wakis.dispersive import Lorentz  # noqa: E402
from wakis.estimate import estimate as wakis_estimate  # noqa: E402
from wakis.estimate import preflight as wakis_preflight  # noqa: E402
from wakis.nonlinear import KerrMaterial  # noqa: E402

DEFAULT_SOURCES_PATH = _STUDY_DIR / "sources" / "material_sources.json"
DEFAULT_PROD_Z_MM = (3.0, 6.0)


def sech(x: np.ndarray | float) -> np.ndarray:
    """
    Numerically stable hyperbolic secant ``sech(x) = 1 / cosh(x)`` [-].

    Parameters
    ----------
    x : ndarray or float
        Dimensionless argument ``x`` [-].

    Returns
    -------
    ndarray
        Hyperbolic secant ``sech(x)`` [-].
    """
    abs_x = np.abs(np.asarray(x, dtype=float))
    exp_neg = np.exp(-abs_x)
    return 2.0 * exp_neg / (1.0 + exp_neg * exp_neg)


def dk_discrete_domega(
    host: dict[str, Any],
    omega: np.ndarray | float,
    dz: float,
    dt: float,
) -> np.ndarray:
    """
    Exact analytical derivative ``dk_d / domega`` [s/m] of ``host_model.k_discrete``.

    Differentiates ``(2/dz) arcsin(sqrt(eps_c(W)) W dz / (2 c))`` with respect
    to ``omega`` using ``W = (2/dt) sin(omega dt / 2)``.

    Parameters
    ----------
    host : dict
        Host model dictionary containing ``eps_inf`` [-] and ``poles``.
    omega : ndarray or float
        Angular frequency ``omega`` [rad/s].
    dz : float
        Longitudinal cell size ``dz`` [m].
    dt : float
        Time step ``dt`` [s].

    Returns
    -------
    ndarray
        Inverse group velocity ``dk_d / domega`` [s/m].
    """
    w = np.asarray(omega, dtype=float)
    w_warped = (2.0 / dt) * np.sin(0.5 * w * dt)
    dw_domega = np.cos(0.5 * w * dt)
    eps = host_model.eps_continuous(host, w_warped)
    deps_dw = np.zeros_like(w_warped)
    for pole in host["poles"]:
        w0 = float(pole["omega_0_rad_s"])
        deps_dw = deps_dw + (
            2.0
            * float(pole["delta_eps"])
            * w0**2
            * w_warped
            / (w0**2 - w_warped**2) ** 2
        )
    sqrt_eps = np.sqrt(np.where(eps > 0.0, eps, np.nan))
    s_arg = sqrt_eps * w_warped * dz / (2.0 * c)
    ds_dw = (dz / (2.0 * c)) * (sqrt_eps + 0.5 * w_warped * deps_dw / sqrt_eps)
    denom = np.sqrt(np.where(1.0 - s_arg**2 > 0.0, 1.0 - s_arg**2, np.nan))
    return (2.0 / dz) * (ds_dw * dw_domega) / denom


def find_main_propagating_branch(
    host: dict[str, Any],
    omega_pump: float,
    dz: float,
    dt: float,
    *,
    fine_grid_points: int = 4096,
    bracket_eps_rel: float = 1.0e-7,
) -> dict[str, Any]:
    """
    Locate and validate the main propagating branch of ``k_discrete`` containing the pump.

    The main branch is bounded below by the upper edge of the polariton stop
    band of the nearest pole below ``omega_pump`` (where ``eps_c(W) = 0``; or
    ``omega = 0`` if no pole lies below the pump) and above by the nearest pole
    resonance or the spatial/temporal Yee grid cutoff (where
    ``sqrt(eps_c(W)) W dz / (2 c) = 1`` or ``omega = pi / dt``). Verifies on a
    fine frequency grid of ``fine_grid_points`` points that ``k_d(omega)`` is
    finite and strictly increasing across the entire branch.

    Parameters
    ----------
    host : dict
        Host dispersion dictionary with ``eps_inf`` [-] and ``poles``.
    omega_pump : float
        Pump carrier angular frequency ``omega_0`` [rad/s].
    dz : float
        Longitudinal cell size ``dz`` [m].
    dt : float
        Time step ``dt`` [s].
    fine_grid_points : int, optional
        Number of uniform frequency samples used to verify strict monotonicity
        of ``k_d(omega)`` [-]. Default ``4096``.
    bracket_eps_rel : float, optional
        Relative interior padding from the exact singular/cutoff branch
        endpoints [-]. Default ``1.0e-7``.

    Returns
    -------
    dict
        Dictionary with ``omega_lo_rad_s``, ``omega_hi_rad_s`` [rad/s],
        ``k_lo_rad_m``, ``k_hi_rad_m`` [rad/m], ``omega_fine_rad_s``, and
        ``k_fine_rad_m``.

    Raises
    ------
    RuntimeError
        If the pump is not in a propagating region or if ``k_d(omega)`` is not
        strictly increasing across the main branch.
    """
    k_pump = float(host_model.k_discrete(host, np.asarray(omega_pump), dz, dt))
    if not np.isfinite(k_pump) or k_pump <= 0.0:
        raise RuntimeError(
            f"Pump frequency omega_pump={omega_pump:.6e} rad/s is not on a "
            f"propagating branch (k_d={k_pump})."
        )

    w_nyquist = pi / dt
    w_max_warped = 2.0 / dt
    grid_poles_below: list[float] = []
    grid_poles_above: list[float] = []
    for pole in host["poles"]:
        w0_pole = float(pole["omega_0_rad_s"])
        if w0_pole < w_max_warped:
            w_grid = (2.0 / dt) * float(np.arcsin(0.5 * w0_pole * dt))
            if w_grid < omega_pump:
                grid_poles_below.append(w_grid)
            elif w_grid > omega_pump:
                grid_poles_above.append(w_grid)

    if grid_poles_below:
        w_pole_lo = max(grid_poles_below)
        w_left = w_pole_lo * (1.0 + bracket_eps_rel)
        w_zero = float(
            brentq(
                lambda w: float(
                    host_model.eps_continuous(
                        host, np.asarray((2.0 / dt) * np.sin(0.5 * w * dt))
                    )
                ),
                w_left,
                omega_pump,
            )
        )
        omega_lo = w_zero + bracket_eps_rel * (omega_pump - w_zero)
    else:
        omega_lo = bracket_eps_rel * omega_pump

    w_pole_hi = min(grid_poles_above) if grid_poles_above else w_nyquist
    w_right = min(w_pole_hi, w_nyquist) * (1.0 - bracket_eps_rel)

    def _cutoff_residual(w: float) -> float:
        w_warped = (2.0 / dt) * np.sin(0.5 * w * dt)
        eps_val = float(host_model.eps_continuous(host, np.asarray(w_warped)))
        if eps_val <= 0.0:
            return -1.0
        return float(np.sqrt(eps_val) * w_warped * dz / (2.0 * c) - 1.0)

    if _cutoff_residual(w_right) >= 0.0:
        w_cut = float(brentq(_cutoff_residual, omega_pump, w_right))
        omega_hi = w_cut - bracket_eps_rel * (w_cut - omega_pump)
    else:
        omega_hi = w_right

    omega_fine = np.linspace(omega_lo, omega_hi, int(fine_grid_points))
    k_fine = host_model.k_discrete(host, omega_fine, dz, dt)
    if not np.all(np.isfinite(k_fine)):
        raise RuntimeError("Non-finite k_d values encountered on the main branch.")
    dk_fine = np.diff(k_fine)
    if not np.all(dk_fine > 0.0):
        raise RuntimeError(
            f"k_d(omega) is not strictly increasing on the main branch "
            f"[{omega_lo:.6e}, {omega_hi:.6e}] rad/s (min dk={np.min(dk_fine):.3e})."
        )

    return {
        "omega_lo_rad_s": float(omega_fine[0]),
        "omega_hi_rad_s": float(omega_fine[-1]),
        "k_lo_rad_m": float(k_fine[0]),
        "k_hi_rad_m": float(k_fine[-1]),
        "omega_fine_rad_s": omega_fine,
        "k_fine_rad_m": k_fine,
    }


def _sech_squared_integral_complement(u: float) -> float:
    """
    Evaluate ``int_u^infty sech^2(x) dx = 1 - tanh(u) = 2 / (exp(2 u) + 1)`` [-].

    Avoids catastrophic cancellation for large positive ``u`` by evaluating
    ``2 exp(-2 u) / (1 + exp(-2 u))``.

    Parameters
    ----------
    u : float
        Lower integration limit ``u`` [-].

    Returns
    -------
    float
        Integral value ``1 - tanh(u)`` [-].
    """
    if u >= 0.0:
        exp_neg = float(np.exp(-2.0 * u))
        return 2.0 * exp_neg / (1.0 + exp_neg)
    exp_pos = float(np.exp(2.0 * u))
    return 2.0 / (exp_pos + 1.0)


def compute_outside_main_branch_fraction(
    omega_lo: float,
    omega_hi: float,
    omega0: float,
    t0_s: float,
) -> float:
    """
    Compute the fraction of the analytic sech pulse spectral energy outside ``[omega_lo, omega_hi]``.

    Uses the exact antiderivative ``int sech^2(u) du = tanh(u)`` in the
    dimensionless frequency variable ``u = (pi / 2) (omega - omega_0) T_0`` on
    ``omega in [0, infty)`` in a cancellation-free exponential form.

    Parameters
    ----------
    omega_lo : float
        Lower edge of the main propagating branch [rad/s].
    omega_hi : float
        Upper edge of the main propagating branch [rad/s].
    omega0 : float
        Pump carrier angular frequency [rad/s].
    t0_s : float
        Sech pulse duration parameter ``T_0`` [s].

    Returns
    -------
    float
        Fraction of target spectral energy on ``[0, infty)`` lying outside
        ``[omega_lo, omega_hi]`` [-].
    """
    scale = 0.5 * pi * t0_s
    u_zero = -scale * omega0
    u_lo = scale * (omega_lo - omega0)
    u_hi = scale * (omega_hi - omega0)

    total_int = _sech_squared_integral_complement(u_zero)
    below_int = _sech_squared_integral_complement(
        u_zero
    ) - _sech_squared_integral_complement(u_lo)
    above_int = _sech_squared_integral_complement(u_hi)
    return float(max(0.0, (below_int + above_int) / total_int))


def build_multipole_spectral_launch(
    host: dict[str, Any],
    *,
    L: float,
    Nz: int,
    dz: float,
    dt: float,
    omega0: float,
    t0_s: float,
    E0: float,
    amp_cutoff_rel: float = 1.0e-12,
    fine_grid_points: int = 4096,
    launch_check_t0_halfwidth: float = 6.0,
    launch_check_points: int = 2049,
) -> dict[str, Any]:
    """
    Construct the exact discrete box-mode spectral launch for a multi-pole Lorentz host.

    Matches the ``'temporal'`` mode of ``spectral_launch_modes`` in
    ``run_periodic_soliton.py``:
    - Box modes ``k_m = 2 * pi * m / L`` inside the main propagating branch of
      ``host_model.k_discrete``.
    - Exact dispersion inversion ``k_d(omega_m) = k_m`` via ``scipy.optimize.brentq``.
    - Group velocity ``v_g(omega_m) = 1 / (dk_d / domega)`` at ``omega_m``.
    - Analytic spectrum of ``E(z_c, t) = E_0 sech(t / T_0) cos(omega_0 t)``:
      ``a_m = (2 v_g(omega_m) / L) * (pi T_0 E_0 / 2) * [sech(pi (omega_m - omega_0) T_0 / 2)
      + sech(pi (omega_m + omega_0) T_0 / 2)]``.

    Parameters
    ----------
    host : dict
        Unmutated host dictionary from the host JSON.
    L : float
        Periodic box length ``L = Nz * dz`` [m].
    Nz : int
        Number of longitudinal grid cells [-].
    dz : float
        Longitudinal cell size [m].
    dt : float
        Time step [s].
    omega0 : float
        Pump carrier angular frequency [rad/s].
    t0_s : float
        Sech duration parameter ``T_0`` [s].
    E0 : float
        Peak launch electric field amplitude ``E_0`` [V/m].
    amp_cutoff_rel : float, optional
        Relative mode amplitude cutoff ``|a_m| < amp_cutoff_rel * max|a|`` [-].
        Default ``1.0e-12``.
    fine_grid_points : int, optional
        Number of points for main-branch monotonicity verification [-].
        Default ``4096``.
    launch_check_t0_halfwidth : float, optional
        Half-width of the temporal self-check window at ``z_c`` in units of
        ``T_0`` [-]. Default ``6.0``.
    launch_check_points : int, optional
        Number of temporal samples in the launch self-check [-].
        Default ``2049``.

    Returns
    -------
    dict
        Dictionary of launched box-mode indices, wavenumbers, frequencies,
        group velocities, amplitudes, dropped energy fraction, outside-branch
        fraction, and launch self-check relative error.
    """
    branch = find_main_propagating_branch(
        host, omega0, dz, dt, fine_grid_points=fine_grid_points
    )
    omega_fine = branch["omega_fine_rad_s"]
    k_fine = branch["k_fine_rad_m"]

    m_all = np.arange(1, Nz // 2 + 1, dtype=int)
    k_all = 2.0 * pi * m_all.astype(float) / L
    in_branch = (k_all >= branch["k_lo_rad_m"]) & (k_all <= branch["k_hi_rad_m"])
    m_branch = m_all[in_branch]
    k_branch = k_all[in_branch]

    w_branch = np.empty_like(k_branch)
    idx_hi = np.searchsorted(k_fine, k_branch, side="right")
    idx_hi = np.clip(idx_hi, 1, len(k_fine) - 1)
    idx_lo = idx_hi - 1
    for i, km in enumerate(k_branch):
        w_lo_i = float(omega_fine[idx_lo[i]])
        w_hi_i = float(omega_fine[idx_hi[i]])
        w_branch[i] = float(
            brentq(
                lambda w: float(
                    host_model.k_discrete(host, np.asarray(w), dz, dt) - km
                ),
                w_lo_i,
                w_hi_i,
            )
        )

    vg_branch = 1.0 / dk_discrete_domega(host, w_branch, dz, dt)
    e_hat_branch = (
        0.5
        * pi
        * t0_s
        * E0
        * (
            sech(0.5 * pi * (w_branch - omega0) * t0_s)
            + sech(0.5 * pi * (w_branch + omega0) * t0_s)
        )
    )
    a_branch = (2.0 * vg_branch / L) * e_hat_branch

    max_abs_a = float(np.max(np.abs(a_branch)))
    keep_mask = np.abs(a_branch) >= float(amp_cutoff_rel) * max_abs_a
    energy_all = float(np.sum(np.abs(a_branch) ** 2))
    energy_dropped = float(np.sum(np.abs(a_branch[~keep_mask]) ** 2))
    dropped_fraction = energy_dropped / energy_all if energy_all > 0.0 else 0.0

    outside_fraction = compute_outside_main_branch_fraction(
        branch["omega_lo_rad_s"], branch["omega_hi_rad_s"], omega0, t0_s
    )

    m_keep = m_branch[keep_mask]
    k_keep = k_branch[keep_mask]
    w_keep = w_branch[keep_mask]
    vg_keep = vg_branch[keep_mask]
    a_keep = a_branch[keep_mask].astype(np.complex128)

    t_check = np.linspace(
        -float(launch_check_t0_halfwidth) * t0_s,
        float(launch_check_t0_halfwidth) * t0_s,
        int(launch_check_points),
    )
    e_mode_sum_zc = np.real(np.exp(1j * np.outer(t_check, w_keep)) @ a_keep)
    e_target_zc = E0 * sech(t_check / t0_s) * np.cos(omega0 * t_check)
    launch_rel_err = float(np.max(np.abs(e_mode_sum_zc - e_target_zc)) / abs(E0))

    return {
        "m": m_keep,
        "k_m_rad_m": k_keep,
        "w_m_rad_s": w_keep,
        "vg_m_m_s": vg_keep,
        "a_m": a_keep,
        "n_main_branch_modes": int(len(m_branch)),
        "n_launched_modes": int(len(m_keep)),
        "n_dropped_modes": int(np.sum(~keep_mask)),
        "dropped_spectral_energy_fraction": float(dropped_fraction),
        "outside_main_branch_fraction": float(outside_fraction),
        "launch_max_rel_err_at_zc": float(launch_rel_err),
        "branch": {
            "omega_lo_rad_s": branch["omega_lo_rad_s"],
            "omega_hi_rad_s": branch["omega_hi_rad_s"],
            "k_lo_rad_m": branch["k_lo_rad_m"],
            "k_hi_rad_m": branch["k_hi_rad_m"],
        },
    }


def apply_multipole_field_and_ade_state(
    solver: wakis.SolverFIT3D,
    poles_lorentz: list[Lorentz],
    launch: dict[str, Any],
    *,
    z_e: np.ndarray,
    z_h: np.ndarray,
    z_c: float,
    dz: float,
    dt: float,
) -> None:
    """
    Write the exact multi-mode initial condition into ``E_x``, ``H_y``, and all ADE Lorentz poles.

    Sets ``E_x(z, t = 0)``, ``H_y(z + dz/2, t = -dt/2)`` via the discrete Yee
    impedance ``Z_d(omega_m, k_m)``, and for every Lorentz pole ``j`` sets both
    ``p_j^0 = p_j(z, t = 0)`` and ``p_j^{-1} = p_j(z, t = -dt)`` using each
    pole's exact discrete susceptibility ``Lorentz.chi_discrete(omega_m, dt)``
    in the corresponding ``g["lorentz"][j] = (alpha, xi, zeta, p_0, p_m1)``
    state tuple.

    Parameters
    ----------
    solver : wakis.SolverFIT3D
        Initialized Wakis 3D FIT solver with nonlinear/dispersive material
        registered.
    poles_lorentz : list of Lorentz
        Lorentz pole objects in the same order as ``g["lorentz"]``.
    launch : dict
        Output of :func:`build_multipole_spectral_launch`.
    z_e : ndarray
        Cell-center longitudinal coordinates ``z`` for ``E_x`` and ``p_j`` [m].
    z_h : ndarray
        Staggered longitudinal coordinates ``z + dz / 2`` for ``H_y`` [m].
    z_c : float
        Initial pulse center coordinate ``z_c`` [m].
    dz : float
        Longitudinal cell size ``dz`` [m].
    dt : float
        Time step ``dt`` [s].
    """
    k_m = launch["k_m_rad_m"]
    w_m = launch["w_m_rad_s"]
    a_m = launch["a_m"]

    dz_e = z_e - z_c
    dz_h = z_h - z_c
    exp_e = np.exp(-1j * np.outer(dz_e, k_m))
    exp_h = np.exp(-1j * np.outer(dz_h, k_m))

    z_imp = discrete_yee_impedance(w_m, k_m, dz, dt)
    ex_0_1d = np.real(exp_e @ a_m)
    hy_half_1d = np.real(exp_h @ ((a_m / z_imp) * np.exp(-0.5j * w_m * dt)))

    p0_1d_list: list[np.ndarray] = []
    pm1_1d_list: list[np.ndarray] = []
    for pole in poles_lorentz:
        chi_d = np.real(np.asarray(pole.chi_discrete(w_m, dt), dtype=complex))
        p_amp = chi_d * a_m
        p0_1d_list.append(np.real(exp_e @ p_amp))
        pm1_1d_list.append(np.real(exp_e @ (p_amp * np.exp(-1j * w_m * dt))))

    nx_nodes, ny_nodes, nz_nodes = solver.Nx, solver.Ny, solver.Nz
    nx = nx_nodes - 1
    nz = nz_nodes - 1

    ex_0 = np.zeros(nz_nodes, dtype=float)
    ex_0[:nz] = ex_0_1d
    ex_0[nz] = ex_0_1d[0]

    hy_0 = np.zeros(nz_nodes, dtype=float)
    hy_0[:nz] = hy_half_1d
    hy_0[nz] = 0.0

    for i_x in range(nx):
        for j_y in range(ny_nodes):
            solver.E[i_x, j_y, :, "x"] = ex_0
            solver.H[i_x, j_y, :, "y"] = hy_0

    for g in getattr(solver, "_nonlinear_groups", ()):
        idx = g["idx"]
        i_idx = idx % nx_nodes
        k_idx = (idx // (nx_nodes * ny_nodes)) % nz_nodes
        k_phys = np.where(k_idx == nz, 0, k_idx)
        is_active_ex = ((idx // solver.N) == 0) & (i_idx < nx)
        for j_pole in range(len(poles_lorentz)):
            p_0 = np.where(is_active_ex, p0_1d_list[j_pole][k_phys], 0.0)
            p_m1 = np.where(is_active_ex, pm1_1d_list[j_pole][k_phys], 0.0)
            alpha, xi, zeta, _, _ = g["lorentz"][j_pole]
            g["lorentz"][j_pole] = (alpha, xi, zeta, p_0, p_m1)


def compute_all_lorentz_poles_energy(
    solver: wakis.SolverFIT3D,
    poles_lorentz: list[Lorentz],
) -> float:
    """
    Compute the discrete ADE stored energy summed over all lossless Lorentz poles [J].

    Generalizes ``_compute_lorentz_pole_energy`` from ``run_periodic_soliton.py``
    to an arbitrary number of lossless Lorentz poles using the exact second-order
    leapfrog energy invariant with ``p = P / eps_0``::

        U_pole,j = sum_e w_e dV_e (eps_0 / (2 delta_eps_j omega_{0,j}^2))
                   * [ ((p_cur - p_old) / dt)^2 + omega_{0,j}^2 p_cur p_old ].

    Parameters
    ----------
    solver : wakis.SolverFIT3D
        Active Wakis 3D FIT solver.
    poles_lorentz : list of Lorentz
        List of lossless Lorentz poles matching ``g["lorentz"]``.

    Returns
    -------
    float
        Total ADE stored energy across all Lorentz poles [J].
    """
    groups = getattr(solver, "_nonlinear_groups", None)
    if not groups or not poles_lorentz:
        return 0.0
    it_a = solver.grid.itA.toarray()
    d_a = np.divide(1.0, it_a, out=np.zeros_like(it_a), where=it_a != 0)
    vol_e_all = solver.grid.L.toarray() * d_a

    dt = float(solver.dt)
    u_total = 0.0
    for g in groups:
        idx = g["idx"]
        w_e = g["weight"]
        dv = vol_e_all[idx]
        lorentz_states = g.get("lorentz")
        if not lorentz_states:
            continue
        for pole, (_, _, _, p_cur, p_old) in zip(poles_lorentz, lorentz_states):
            de_p = float(pole.delta_eps)
            w0_p = float(pole.omega_0)
            if de_p <= 0.0 or w0_p <= 0.0:
                continue
            dp_dt = (p_cur - p_old) / dt
            u_dens = (
                0.5
                * epsilon_0
                / (de_p * (w0_p**2))
                * (dp_dt**2 + (w0_p**2) * p_cur * p_old)
            )
            u_total += float(np.sum(w_e * u_dens * dv))
    return u_total


def compute_total_energy(
    solver: wakis.SolverFIT3D,
    poles_lorentz: list[Lorentz],
) -> float:
    """
    Compute total electromagnetic + Kerr + multi-pole Lorentz ADE energy ``U(t)`` [J].

    Parameters
    ----------
    solver : wakis.SolverFIT3D
        Active Wakis 3D FIT solver.
    poles_lorentz : list of Lorentz
        List of Lorentz poles in the material.

    Returns
    -------
    float
        Total energy ``U(t)`` [J].
    """
    return float(
        solver.nonlinear_field_energy()
        + compute_all_lorentz_poles_energy(solver, poles_lorentz)
    )


def select_checked_mode_indices(
    a_m: np.ndarray,
    n_check: int = 48,
    check_stride: int = 4,
) -> np.ndarray:
    """
    Select mode indices for the linear dispersion check.

    Combines the ``n_check`` launched modes with the largest ``|a_m|`` and
    every ``check_stride``-th remaining launched mode across the main branch.

    Parameters
    ----------
    a_m : ndarray
        Complex mode amplitudes of all launched modes [V/m].
    n_check : int, optional
        Number of highest-amplitude modes to include [-]. Default ``48``.
    check_stride : int, optional
        Stride across remaining modes in the main branch [-]. Default ``4``.

    Returns
    -------
    ndarray of int
        Sorted 1D array of selected indices into the launched mode arrays [-].
    """
    n_modes = len(a_m)
    n_top = min(int(n_check), n_modes)
    top_idx = np.argsort(np.abs(a_m))[::-1][:n_top]
    top_set = set(int(i) for i in top_idx)
    remaining = [i for i in range(n_modes) if i not in top_set]
    stride = max(1, int(check_stride))
    rem_strided = remaining[::stride]
    return np.array(sorted(top_set.union(rem_strided)), dtype=int)


def invert_k_continuous_for_modes(
    host: dict[str, Any],
    k_modes: np.ndarray,
    w_guess: np.ndarray,
    *,
    bracket_scale: float = 0.25,
    upper_bound_multiple: float = 4.0,
    pole_pad_rel: float = 1.0e-6,
) -> np.ndarray:
    """
    Invert the continuous dispersion ``host_model.k_continuous(host, w) = k_m`` for each mode.

    Parameters
    ----------
    host : dict
        Unmutated host dispersion dictionary.
    k_modes : ndarray
        Target wavenumbers ``k_m`` [rad/m].
    w_guess : ndarray
        Discrete mode frequencies ``w_m`` [rad/s] used to bracket each root.
    bracket_scale : float, optional
        Initial fractional bracket half-width around ``w_guess`` [-].
        Default ``0.25``.
    upper_bound_multiple : float, optional
        Upper frequency multiple of ``w_guess`` when no pole lies above ``w_guess``
        [-]. Default ``4.0``.
    pole_pad_rel : float, optional
        Relative padding from continuous pole frequencies [-].
        Default ``1.0e-6``.

    Returns
    -------
    ndarray
        Continuous frequencies ``w_cont,m`` [rad/s] satisfying
        ``k_continuous(host, w_cont,m) = k_m`` (or ``NaN`` if outside the
        continuous propagating branch).
    """
    w_cont = np.full_like(k_modes, np.nan, dtype=float)
    poles_w0 = sorted(float(p["omega_0_rad_s"]) for p in host["poles"])
    for i, (km, wg) in enumerate(zip(k_modes, w_guess)):
        poles_below = [p for p in poles_w0 if p < wg]
        poles_above = [p for p in poles_w0 if p > wg]
        w_min_bound = max(poles_below) if poles_below else 0.0
        w_max_bound = (
            min(poles_above) if poles_above else wg * float(upper_bound_multiple)
        )

        w_lo = max(
            w_min_bound * (1.0 + float(pole_pad_rel)),
            wg * (1.0 - float(bracket_scale)),
        )
        w_hi = min(
            w_max_bound * (1.0 - float(pole_pad_rel)),
            wg * (1.0 + float(bracket_scale)),
        )

        while w_lo > w_min_bound * (1.0 + float(pole_pad_rel)) and not np.isfinite(
            host_model.k_continuous(host, np.asarray(w_lo))
        ):
            w_lo = 0.5 * (w_lo + wg)

        f_lo = float(host_model.k_continuous(host, np.asarray(w_lo)) - km)
        f_hi = float(host_model.k_continuous(host, np.asarray(w_hi)) - km)
        if np.isfinite(f_lo) and np.isfinite(f_hi) and f_lo * f_hi <= 0.0:
            w_cont[i] = float(
                brentq(
                    lambda w: float(host_model.k_continuous(host, np.asarray(w)) - km),
                    w_lo,
                    w_hi,
                )
            )
    return w_cont


def build_production_configs(
    *,
    smoke_sec_per_step: float,
    smoke_sec_per_cell_step: float,
    smoke_cells: int,
    smoke_n_poles: int,
    smoke_tag: str,
    prod_host_paths: list[Path],
    raman_json_arg: Path | None,
    sources_data: dict[str, Any],
    prod_z_mm_list: list[float],
    prod_box_t0_multiple: float,
    dx_transverse_nm: float,
    nx_transverse: int,
    nl_ex_edges_only: bool,
    courant: float,
    machine: str,
    out_dir: Path,
) -> dict[str, Any]:
    """
    Generate the production run configurations and cost model dictionary.

    Parameters
    ----------
    smoke_sec_per_step : float
        Measured wall-clock seconds per time step in the smoke run [s/step].
    smoke_sec_per_cell_step : float
        Measured wall-clock seconds per ``(cell * step)`` in the smoke run
        [s/(cell*step)].
    smoke_cells : int
        Total cell count in the smoke run [-].
    smoke_n_poles : int
        Number of Lorentz poles in the smoke run [-].
    smoke_tag : str
        Tag of the smoke run.
    prod_host_paths : list of Path
        Host JSON paths for production runs (e.g. dz = 25 nm and 12.5 nm).
    raman_json_arg : Path or None
        Raman JSON path supplied to the CLI, used as fallback if a host-matched
        Raman JSON is not next to a production host JSON.
    sources_data : dict
        Parsed ``material_sources.json`` dictionary.
    prod_z_mm_list : list of float
        Propagation distances ``z_max`` [mm] for production runs.
    prod_box_t0_multiple : float
        Box length multiple ``m`` in ``L = round(m v_g T_0 / dz) dz`` [-].
    dx_transverse_nm : float
        Transverse cell size [nm].
    nx_transverse : int
        Transverse cell count ``Nx = Ny`` [-].
    nl_ex_edges_only : bool
        Whether ``--nl-ex-edges-only`` is set.
    courant : float
        Courant number [-].
    machine : str
        Machine profile name for ``wakis.estimate``.
    out_dir : Path
        Output directory for production runs.

    Returns
    -------
    dict
        Production configuration payload written to ``production_configs.json``.
    """
    t0_s = float(sources_data["pump_case_A"]["t0_fs"]) * femto
    variants = ["melchert", "phonon_line"]
    configs: list[dict[str, Any]] = []

    for host_path in prod_host_paths:
        h_data = json.loads(host_path.read_text(encoding="utf-8"))
        dz = float(h_data["grid"]["dz_m"])
        dz_nm = float(h_data["grid"]["dz_nm"])
        dt = float(h_data["grid"]["dt_s"])
        vg = 1.0 / float(h_data["pump"]["discrete"]["beta1"])
        n_poles_prod = len(h_data["host"]["poles"])

        candidate_raman = host_path.parent / f"diamond_raman_{host_path.stem}.json"
        if candidate_raman.exists():
            r_path = candidate_raman
        elif raman_json_arg is not None:
            r_path = raman_json_arg
        else:
            r_path = candidate_raman

        nz_prod = int(round(float(prod_box_t0_multiple) * vg * t0_s / dz))
        l_prod = nz_prod * dz
        nx_prod = int(nx_transverse)
        ny_prod = int(nx_transverse)
        cells_prod = nx_prod * ny_prod * nz_prod
        steps_per_pass_prod = int(round((l_prod / vg) / dt))
        pole_scale = (
            float(n_poles_prod) / float(smoke_n_poles) if smoke_n_poles > 0 else 1.0
        )

        for variant in variants:
            for z_mm in prod_z_mm_list:
                z_max_m = float(z_mm) * milli
                steps_prod = int(round(z_max_m / vg / dt))
                n_passes_prod = max(1, int(round(steps_prod / steps_per_pass_prod)))
                est_prod = wakis_estimate(
                    (nx_prod, ny_prod, nz_prod),
                    steps=steps_prod,
                    cpml=False,
                )
                measured_rate_s = (
                    float(smoke_sec_per_cell_step)
                    * float(cells_prod)
                    * float(steps_prod)
                    * pole_scale
                )
                dz_label = (
                    f"{int(dz_nm)}nm"
                    if float(dz_nm).is_integer()
                    else f"{dz_nm:g}nm".replace(".", "p")
                )
                z_label = (
                    f"{int(z_mm)}mm"
                    if float(z_mm).is_integer()
                    else f"{z_mm:g}mm".replace(".", "p")
                )
                prod_tag = f"prod_dz{dz_label}_{variant}_z{z_label}"
                nl_flag = " --nl-ex-edges-only" if nl_ex_edges_only else ""
                cmd = (
                    f"python run_diamond_maxwell.py"
                    f" --host-json {host_path}"
                    f" --raman-json {r_path}"
                    f" --mode nonlinear"
                    f" --raman-variant {variant}"
                    f" --box-t0-multiple {prod_box_t0_multiple:g}"
                    f" --dx-transverse-nm {dx_transverse_nm:g}"
                    f" --nx-transverse {nx_transverse}"
                    f"{nl_flag}"
                    f" --courant {courant:g}"
                    f" --z-max-mm {z_mm:g}"
                    f" --machine {machine}"
                    f" --tag {prod_tag}"
                    f" --out {out_dir}"
                )
                configs.append(
                    {
                        "tag": prod_tag,
                        "host_json": str(host_path),
                        "raman_json": str(r_path),
                        "mode": "nonlinear",
                        "raman_variant": variant,
                        "dz_nm": dz_nm,
                        "dz_m": dz,
                        "dt_s": dt,
                        "z_max_mm": float(z_mm),
                        "z_max_m": z_max_m,
                        "box_t0_multiple": float(prod_box_t0_multiple),
                        "L_m": l_prod,
                        "Nx": nx_prod,
                        "Ny": ny_prod,
                        "Nz": nz_prod,
                        "cells": int(cells_prod),
                        "steps": int(steps_prod),
                        "n_passes": int(n_passes_prod),
                        "n_poles": int(n_poles_prod),
                        "pole_scale_vs_smoke": float(pole_scale),
                        "wakis_estimate_seconds": float(est_prod.seconds),
                        "estimate_seconds": float(est_prod.seconds),
                        "measured_rate_seconds": float(measured_rate_s),
                        "measured_seconds": float(measured_rate_s),
                        "host_bytes": int(est_prod.host_bytes),
                        "gpu_bytes": int(est_prod.gpu_bytes),
                        "memory_bytes": int(est_prod.host_bytes),
                        "memory_mb": float(est_prod.host_bytes / mega),
                        "memory": {
                            "host_bytes": int(est_prod.host_bytes),
                            "gpu_bytes": int(est_prod.gpu_bytes),
                            "host_mb": float(est_prod.host_bytes / mega),
                        },
                        "command_line": cmd,
                        "command": cmd,
                        "cmd": cmd,
                    }
                )

    return {
        "smoke_reference": {
            "tag": smoke_tag,
            "sec_per_step": float(smoke_sec_per_step),
            "sec_per_cell_step": float(smoke_sec_per_cell_step),
            "cells": int(smoke_cells),
            "n_poles": int(smoke_n_poles),
        },
        "prod_box_t0_multiple": float(prod_box_t0_multiple),
        "prod_z_mm": [float(z) for z in prod_z_mm_list],
        "raman_variants": variants,
        "configs": configs,
        "production_configs": configs,
        "runs": configs,
    }


def run_diamond_maxwell(
    *,
    host_json: Path,
    raman_json: Path | None,
    mode: str,
    raman_variant: str = "melchert",
    box_t0_multiple: float = 23.0,
    dx_transverse_nm: float = 1000.0,
    nx_transverse: int = 1,
    nl_ex_edges_only: bool = True,
    courant: float = 0.9,
    n_passes: int = 4,
    z_max_mm: float | None = None,
    machine: str = "n2-standard-8",
    mutate_ir_pole_scale: float = 1.0,
    write_production_configs: bool = False,
    prod_host_json: list[Path] | None = None,
    prod_z_mm: list[float] | None = None,
    prod_box_t0_multiple: float = 100.0,
    n_check: int = 48,
    check_stride: int = 4,
    tol_omega_rel: float = 1.0e-6,
    tol_beta2_rel: float = 0.01,
    tol_energy: float = 1.0e-6,
    tol_dt_rel: float = 1.0e-12,
    tol_launch_rel: float = 1.0e-6,
    amp_cutoff_rel: float = 1.0e-12,
    e0_linear_v_m: float = 1.0,
    probe_z_fraction: float = 1.0 / 3.0,
    warmup_steps: int = 50,
    fine_grid_points: int = 4096,
    launch_check_t0_halfwidth: float = 6.0,
    launch_check_points: int = 2049,
    energy_samples: int = 200,
    sources_json: Path = DEFAULT_SOURCES_PATH,
    tag: str = "smoke",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Execute a linear or nonlinear Wakis FIT Maxwell simulation on the diamond effective host.

    Parameters
    ----------
    host_json : Path
        Path to the fitted diamond host JSON file.
    raman_json : Path or None
        Path to the diamond Raman JSON file (required for ``mode='nonlinear'``).
    mode : {'linear', 'nonlinear'}
        Simulation mode.
    raman_variant : {'melchert', 'phonon_line', 'none'}, optional
        Raman parameter variant in nonlinear mode. Default ``'melchert'``.
    box_t0_multiple : float, optional
        Periodic box length multiple ``m`` in ``L = round(m v_g T_0 / dz) dz`` [-].
        Default ``23.0``.
    dx_transverse_nm : float, optional
        Transverse grid spacing along x and y [nm]. Default ``1000.0``.
    nx_transverse : int, optional
        Transverse cell count ``Nx = Ny`` [-]. Default ``1``.
    nl_ex_edges_only : bool, optional
        If True, register the nonlinear/Lorentz material on ``E_x`` edges only.
        Default ``True``.
    courant : float, optional
        Vacuum 3D Courant factor [-]. Default ``0.9``.
    n_passes : int, optional
        Number of periodic box transits in linear mode [-]. Default ``4``.
    z_max_mm : float or None, optional
        Propagation distance ``z_max`` [mm] in nonlinear mode (defaults to
        ``pump_case_A.z_max_mm`` from ``material_sources.json`` if None).
    machine : str, optional
        Machine profile for mandatory ``wakis.estimate.preflight`` check.
        Default ``'n2-standard-8'``.
    mutate_ir_pole_scale : float, optional
        Factor multiplying the lowest-frequency Lorentz pole ``omega_0`` in the
        Maxwell solver material ONLY (analytical predictions retain the
        unmutated host JSON) [-]. Default ``1.0``.
    write_production_configs : bool, optional
        If True, write ``production_configs.json`` in ``out_dir``.
        Default ``False``.
    prod_host_json : list of Path or None, optional
        Host JSON files for ``production_configs.json``.
    prod_z_mm : list of float or None, optional
        Propagation distances [mm] for ``production_configs.json``.
    prod_box_t0_multiple : float, optional
        Box multiple for ``production_configs.json`` [-]. Default ``100.0``.
    n_check : int, optional
        Number of highest-amplitude modes checked in linear mode [-].
        Default ``48``.
    check_stride : int, optional
        Stride over remaining main-branch modes in linear mode [-].
        Default ``4``.
    tol_omega_rel : float, optional
        Relative frequency error tolerance in linear mode [-].
        Default ``1.0e-6``.
    tol_beta2_rel : float, optional
        Relative ``beta_2(omega_0)`` error tolerance in linear mode [-].
        Default ``0.01``.
    tol_energy : float, optional
        Relative total energy drift tolerance in linear mode [-].
        Default ``1.0e-6``.
    tol_dt_rel : float, optional
        Relative tolerance between recomputed CLI ``dt`` and host JSON ``dt``
        [-]. Default ``1.0e-12``.
    tol_launch_rel : float, optional
        Relative error tolerance for the mode-sum launch self-check at ``z_c``
        [-]. Default ``1.0e-6``.
    amp_cutoff_rel : float, optional
        Relative mode amplitude cutoff ``|a_m| < amp_cutoff_rel * max|a|`` [-].
        Default ``1.0e-12``.
    e0_linear_v_m : float, optional
        Peak launch electric field ``E_0`` in linear mode [V/m]. Default ``1.0``.
    probe_z_fraction : float, optional
        Fractional probe position ``z_probe / L`` in nonlinear mode [-].
        Default ``1.0 / 3.0``.
    warmup_steps : int, optional
        Number of initial time steps excluded from the steady-state step rate
        timing [-]. Default ``50``.
    fine_grid_points : int, optional
        Number of frequency grid points used to verify strict monotonicity of
        ``k_d`` on the main branch [-]. Default ``4096``.
    launch_check_t0_halfwidth : float, optional
        Half-width of the launch self-check window in units of ``T_0`` [-].
        Default ``6.0``.
    launch_check_points : int, optional
        Number of temporal samples in the launch self-check [-].
        Default ``2049``.
    sources_json : Path, optional
        Path to ``material_sources.json``.
    tag : str, optional
        Run tag for output filename ``maxwell_<tag>.json``.
    out_dir : Path or None, optional
        Output directory (if None, files are not written to disk).

    Returns
    -------
    dict
        Complete simulation output payload dictionary.
    """
    host_path = Path(host_json)
    host_data = json.loads(host_path.read_text(encoding="utf-8"))
    sources_data = json.loads(Path(sources_json).read_text(encoding="utf-8"))

    raman_data: dict[str, Any] | None = None
    if raman_json is not None and Path(raman_json).exists():
        raman_data = json.loads(Path(raman_json).read_text(encoding="utf-8"))
    elif mode == "nonlinear":
        raise ValueError("A valid --raman-json path is required when --mode=nonlinear.")

    dz = float(host_data["grid"]["dz_m"])
    dt_host = float(host_data["grid"]["dt_s"])
    dxt = float(dx_transverse_nm) * nano
    dt_cli = float(host_model.grid_dt(dz, dxt, float(courant)))
    dt_rel_diff = abs(dt_cli - dt_host) / abs(dt_host)
    if dt_rel_diff > float(tol_dt_rel):
        raise ValueError(
            f"CLI recomputed dt={dt_cli:.16e} s differs from host JSON "
            f"dt={dt_host:.16e} s by relative error {dt_rel_diff:.3e} > {tol_dt_rel:.3e}."
        )
    dt = dt_host

    host_dict = host_data["host"]
    eps_inf = float(host_dict["eps_inf"])
    omega0 = float(host_data["pump"]["omega_0_rad_s"])
    beta1_disc = float(host_data["pump"]["discrete"]["beta1"])
    vg = 1.0 / beta1_disc
    t0_s = float(sources_data["pump_case_A"]["t0_fs"]) * femto

    nz = int(round(float(box_t0_multiple) * vg * t0_s / dz))
    l_box = nz * dz
    nx = int(nx_transverse)
    ny = int(nx_transverse)
    steps_per_pass = int(round((l_box / vg) / dt))

    if mode == "linear":
        n_passes_actual = int(n_passes)
        total_steps = int(round(float(n_passes_actual) * (l_box / vg) / dt))
        z_max_m = float(n_passes_actual) * l_box
    elif mode == "nonlinear":
        if z_max_mm is not None:
            z_max_m = float(z_max_mm) * milli
        else:
            z_max_m = float(sources_data["pump_case_A"]["z_max_mm"]) * milli
        total_steps = int(round(z_max_m / vg / dt))
        n_passes_actual = max(1, int(round(total_steps / steps_per_pass)))
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'linear' or 'nonlinear'.")

    # Mandatory preflight before every Maxwell run
    est = wakis_estimate((nx, ny, nz), steps=total_steps, cpml=False)
    problems = wakis_preflight(est, machine)
    if problems:
        raise RuntimeError(
            f"Wakis preflight failed for machine={machine!r}: {problems}"
        )
    estimate_dict = {
        "machine": str(machine),
        "cells": int(est.cells),
        "host_bytes": int(est.host_bytes),
        "gpu_bytes": int(est.gpu_bytes),
        "seconds": float(est.seconds),
        "setup_seconds": float(est.setup_seconds),
        "step_seconds": float(est.step_seconds),
        "breakdown": dict(est.breakdown),
        "problems": list(problems),
    }

    # Build Maxwell material poles (with optional IR pole mutation in Maxwell ONLY)
    raw_poles = host_dict["poles"]
    idx_ir_pole = int(np.argmin([float(p["omega_0_rad_s"]) for p in raw_poles]))
    poles_lorentz: list[Lorentz] = []
    for j_pole, pole in enumerate(raw_poles):
        scale = float(mutate_ir_pole_scale) if j_pole == idx_ir_pole else 1.0
        poles_lorentz.append(
            Lorentz(
                delta_eps=float(pole["delta_eps"]),
                omega_0=float(pole["omega_0_rad_s"]) * scale,
                gamma=float(pole.get("gamma_rad_s", 0.0)),
            )
        )

    if mode == "linear":
        chi3_val = 0.0
        f_r_val = 0.0
        tau_1_val = float(sources_data["raman_melchert"]["tau_1_fs"]) * femto
        tau_2_val = float(sources_data["raman_melchert"]["tau_2_fs"]) * femto
        e0_val = float(e0_linear_v_m)
    else:
        assert raman_data is not None
        e0_val = float(raman_data["kerr"]["E0_V_per_m"])
        if raman_variant in ("melchert", "phonon_line"):
            v_block = raman_data["variants"][raman_variant]
            chi3_val = float(v_block["chi3_m2_per_V2"])
            f_r_val = float(v_block["envelope_mapping"]["f_maxwell"])
            tau_1_val = float(v_block["tau_1_s"])
            tau_2_val = float(v_block["tau_2_s"])
        elif raman_variant == "none":
            chi3_val = float(raman_data["kerr"]["chi3_kerr_only_m2_per_V2"])
            f_r_val = 0.0
            tau_1_val = float(sources_data["raman_melchert"]["tau_1_fs"]) * femto
            tau_2_val = float(sources_data["raman_melchert"]["tau_2_fs"]) * femto
        else:
            raise ValueError(
                f"Unknown raman_variant={raman_variant!r}; expected "
                f"'melchert', 'phonon_line', or 'none'."
            )

    mat = KerrMaterial(
        eps_inf=eps_inf,
        chi3=chi3_val,
        f_R=f_r_val,
        tau_1=tau_1_val,
        tau_2=tau_2_val,
        poles=poles_lorentz,
        method="newton",
    )

    grid = wakis.GridFIT3D(
        0.0,
        nx * dxt,
        0.0,
        ny * dxt,
        0.0,
        l_box,
        nx + 1,
        ny + 1,
        nz + 1,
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
    if nl_ex_edges_only:
        solver._add_nonlinear_edges(mat, np.arange(solver.N), np.ones(solver.N))
    else:
        solver.add_nonlinear_material(mat, center=None, size=None)

    z_e_all = np.asarray(solver.z, dtype=float)
    z_e = z_e_all[:nz]
    z_h = z_e + 0.5 * dz
    z_c = float(z_e[nz // 2])

    launch = build_multipole_spectral_launch(
        host_dict,
        L=l_box,
        Nz=nz,
        dz=dz,
        dt=dt,
        omega0=omega0,
        t0_s=t0_s,
        E0=e0_val,
        amp_cutoff_rel=amp_cutoff_rel,
        fine_grid_points=fine_grid_points,
        launch_check_t0_halfwidth=launch_check_t0_halfwidth,
        launch_check_points=launch_check_points,
    )
    apply_multipole_field_and_ade_state(
        solver,
        poles_lorentz,
        launch,
        z_e=z_e,
        z_h=z_h,
        z_c=z_c,
        dz=dz,
        dt=dt,
    )

    u_0 = compute_total_energy(solver, poles_lorentz)

    # Mode-specific buffers
    if mode == "linear":
        sel_idx = select_checked_mode_indices(
            launch["a_m"], n_check=n_check, check_stride=check_stride
        )
        m_sel = launch["m"][sel_idx]
        k_sel = launch["k_m_rad_m"][sel_idx]
        w_disc_sel = launch["w_m_rad_s"][sel_idx]
        a_sel = launch["a_m"][sel_idx]
        proj_basis = np.exp(1j * np.outer(z_e - z_c, k_sel))
        c_m_t = np.empty((total_steps + 1, len(sel_idx)), dtype=np.complex128)
        ex_row_0 = np.asarray(solver.E[0, 0, :nz, "x"], dtype=float)
        c_m_t[0] = ex_row_0 @ proj_basis

        energy_stride = max(1, total_steps // int(energy_samples))
        u_trace: list[float] = [u_0]
        first_pass_end = min(total_steps, steps_per_pass)
        last_pass_start = max(0, total_steps - steps_per_pass)
        max_ex_first_pass = float(np.max(np.abs(ex_row_0)))
        max_ex_last_pass = 0.0
    else:
        k_probe = int(round(float(probe_z_fraction) * nz)) % nz
        z_probe_m = float(z_e[k_probe])
        probe_ex_t = np.empty(total_steps + 1, dtype=float)
        ex_row_0 = np.asarray(solver.E[0, 0, :nz, "x"], dtype=float)
        probe_ex_t[0] = float(ex_row_0[k_probe])
        has_nan_or_inf = bool(not np.all(np.isfinite(ex_row_0)))
        max_abs_e_global = float(np.max(np.abs(ex_row_0)))
        pass_energies: list[float] = [u_0]
        pass_max_abs_e: list[float] = [max_abs_e_global]

    n_warm = min(int(warmup_steps), max(0, total_steps - 1))
    t_loop_start = time.perf_counter()
    t_post_warmup = t_loop_start

    for step in range(1, total_steps + 1):
        if step == n_warm + 1:
            t_post_warmup = time.perf_counter()
        solver.one_step()
        ex_row = np.asarray(solver.E[0, 0, :nz, "x"], dtype=float)

        if mode == "linear":
            c_m_t[step] = ex_row @ proj_basis
            abs_max = float(np.max(np.abs(ex_row)))
            if step <= first_pass_end and abs_max > max_ex_first_pass:
                max_ex_first_pass = abs_max
            if step >= last_pass_start and abs_max > max_ex_last_pass:
                max_ex_last_pass = abs_max
            if step % energy_stride == 0 or step == total_steps:
                u_trace.append(compute_total_energy(solver, poles_lorentz))
        else:
            probe_ex_t[step] = float(ex_row[k_probe])
            if not np.all(np.isfinite(ex_row)):
                has_nan_or_inf = True
            abs_max = float(np.max(np.abs(ex_row)))
            if abs_max > max_abs_e_global:
                max_abs_e_global = abs_max
            if step % steps_per_pass == 0 or step == total_steps:
                pass_energies.append(compute_total_energy(solver, poles_lorentz))
                pass_max_abs_e.append(abs_max)

    t_loop_end = time.perf_counter()
    total_wall_s = float(t_loop_end - t_loop_start)
    timed_steps = max(1, total_steps - n_warm)
    post_warmup_wall_s = float(t_loop_end - t_post_warmup)
    sec_per_step = post_warmup_wall_s / float(timed_steps)
    cells_total = nx * ny * nz
    sec_per_cell_step = sec_per_step / float(cells_total)

    timing_block = {
        "warmup_steps": int(n_warm),
        "timed_steps": int(timed_steps),
        "total_steps": int(total_steps),
        "cells": int(cells_total),
        "n_poles": int(len(poles_lorentz)),
        "total_wall_seconds": total_wall_s,
        "post_warmup_wall_seconds": post_warmup_wall_s,
        "sec_per_step": float(sec_per_step),
        "sec_per_cell_step": float(sec_per_cell_step),
        "ns_per_cell_step": float(sec_per_cell_step / nano),
    }

    launch_summary = {
        "E0_V_per_m": float(e0_val),
        "t0_s": float(t0_s),
        "t0_fs": float(t0_s / femto),
        "omega_0_rad_s": float(omega0),
        "n_main_branch_modes": int(launch["n_main_branch_modes"]),
        "n_launched_modes": int(launch["n_launched_modes"]),
        "n_dropped_modes": int(launch["n_dropped_modes"]),
        "dropped_spectral_energy_fraction": float(
            launch["dropped_spectral_energy_fraction"]
        ),
        "outside_main_branch_fraction": float(launch["outside_main_branch_fraction"]),
        "launch_max_rel_err_at_zc": float(launch["launch_max_rel_err_at_zc"]),
        "max_rel_err_at_zc": float(launch["launch_max_rel_err_at_zc"]),
        "launch_passed": bool(
            launch["launch_max_rel_err_at_zc"] <= float(tol_launch_rel)
        ),
        "branch": launch["branch"],
    }

    result: dict[str, Any] = {
        "tag": str(tag),
        "mode": str(mode),
        "host_json": str(host_path),
        "raman_json": str(raman_json) if raman_json is not None else None,
        "raman_variant": str(raman_variant),
        "mutate_ir_pole_scale": float(mutate_ir_pole_scale),
        "grid": {
            "Nx": int(nx),
            "Ny": int(ny),
            "Nz": int(nz),
            "cells": int(cells_total),
            "dz_m": float(dz),
            "dz_nm": float(dz / nano),
            "dx_transverse_m": float(dxt),
            "dx_transverse_nm": float(dx_transverse_nm),
            "L_m": float(l_box),
            "L_mm": float(l_box / milli),
            "box_t0_multiple": float(box_t0_multiple),
            "courant": float(courant),
            "dt_s": float(dt),
            "dt_cli_s": float(dt_cli),
            "dt_rel_diff": float(dt_rel_diff),
            "vg_m_s": float(vg),
            "steps_per_pass": int(steps_per_pass),
            "total_steps": int(total_steps),
            "n_passes": int(n_passes_actual),
            "nl_ex_edges_only": bool(nl_ex_edges_only),
        },
        "estimate": estimate_dict,
        "preflight": estimate_dict,
        "timing": timing_block,
        "sec_per_step": float(sec_per_step),
        "sec_per_cell_step": float(sec_per_cell_step),
        "launch": launch_summary,
    }

    if mode == "linear":
        t_arr = np.arange(total_steps + 1, dtype=float) * dt
        t_mean = float(np.mean(t_arr))
        dt_centered = t_arr - t_mean
        denom_t = float(np.dot(dt_centered, dt_centered))
        phases = np.unwrap(np.angle(c_m_t), axis=0)
        slopes = (dt_centered @ phases) / denom_t
        w_meas = np.abs(slopes)

        w_cont_sel = invert_k_continuous_for_modes(host_dict, k_sel, w_disc_sel)
        rel_err_disc = np.abs(w_meas - w_disc_sel) / w_disc_sel
        rel_err_cont = np.abs(w_meas - w_cont_sel) / np.where(
            np.isfinite(w_cont_sel), w_cont_sel, np.nan
        )
        max_rel_err_omega_disc = float(np.max(rel_err_disc))
        max_rel_err_omega_cont = float(np.nanmax(rel_err_cont))

        top_n = min(int(n_check), len(launch["a_m"]))
        top_amp_threshold = float(np.sort(np.abs(launch["a_m"]))[::-1][top_n - 1])
        top_mask_sel = np.abs(a_sel) >= top_amp_threshold
        max_rel_err_omega_top = float(np.max(rel_err_disc[top_mask_sel]))

        band_lo_nm = float(host_data["band"]["band_lo_nm"])
        band_hi_nm = float(host_data["band"]["band_hi_nm"])
        w_band_lo = 2.0 * pi * c / (band_hi_nm * nano)
        w_band_hi = 2.0 * pi * c / (band_lo_nm * nano)
        in_fit_band = (w_meas >= w_band_lo) & (w_meas <= w_band_hi)
        w_band_modes = w_meas[in_fit_band]
        k_band_modes = k_sel[in_fit_band]
        sort_order = np.argsort(w_band_modes)
        cs_kw = CubicSpline(w_band_modes[sort_order], k_band_modes[sort_order])
        beta0_meas = float(cs_kw(omega0))
        beta1_meas = float(cs_kw(omega0, 1))
        beta2_meas = float(cs_kw(omega0, 2))
        beta3_meas = float(cs_kw(omega0, 3))

        pump_disc = host_data["pump"]["discrete"]
        beta2_host = float(pump_disc["beta2"])
        beta3_host = float(pump_disc["beta3"])
        rel_err_beta2 = abs(beta2_meas - beta2_host) / abs(beta2_host)
        rel_err_beta3 = abs(beta3_meas - beta3_host) / abs(beta3_host)

        u_arr = np.asarray(u_trace, dtype=float)
        max_rel_energy_drift = float(np.max(np.abs(u_arr / u_0 - 1.0)))
        ex_growth_ratio = (
            float(max_ex_last_pass / max_ex_first_pass)
            if max_ex_first_pass > 0.0
            else 0.0
        )

        omega_passed = bool(max_rel_err_omega_disc <= float(tol_omega_rel))
        beta2_passed = bool(rel_err_beta2 <= float(tol_beta2_rel))
        energy_passed = bool(max_rel_energy_drift <= float(tol_energy))
        launch_passed = bool(launch_summary["launch_passed"])
        all_passed = bool(
            omega_passed and beta2_passed and energy_passed and launch_passed
        )

        result["linear"] = {
            "n_checked_modes": int(len(sel_idx)),
            "n_fit_band_modes": int(np.sum(in_fit_band)),
            "m_checked": [int(m) for m in m_sel],
            "k_m_rad_m": [float(k) for k in k_sel],
            "w_meas_rad_s": [float(w) for w in w_meas],
            "w_discrete_rad_s": [float(w) for w in w_disc_sel],
            "w_continuous_rad_s": [
                float(w) if np.isfinite(w) else None for w in w_cont_sel
            ],
            "rel_err_omega_discrete": [float(e) for e in rel_err_disc],
            "rel_err_omega_continuous": [
                float(e) if np.isfinite(e) else None for e in rel_err_cont
            ],
            "max_rel_err_omega_discrete": max_rel_err_omega_disc,
            "max_rel_err_omega": max_rel_err_omega_disc,
            "max_rel_err_omega_top_modes": max_rel_err_omega_top,
            "max_rel_err_omega_continuous": max_rel_err_omega_cont,
            "discrete_vs_continuous_improvement_ratio": (
                float(max_rel_err_omega_cont / max_rel_err_omega_disc)
                if max_rel_err_omega_disc > 0.0
                else 0.0
            ),
            "beta0_meas_rad_m": beta0_meas,
            "beta1_meas_s_m": beta1_meas,
            "beta2_meas_s2_m": beta2_meas,
            "beta2_meas": beta2_meas,
            "beta3_meas_s3_m": beta3_meas,
            "beta3_meas": beta3_meas,
            "beta2_host_discrete_s2_m": beta2_host,
            "beta2_host": beta2_host,
            "beta3_host_discrete_s3_m": beta3_host,
            "beta3_host": beta3_host,
            "rel_err_beta2": float(rel_err_beta2),
            "rel_err_beta3": float(rel_err_beta3),
            "u0_j": float(u_0),
            "U0_J": float(u_0),
            "max_rel_energy_drift": max_rel_energy_drift,
            "max_ex_first_pass_v_m": float(max_ex_first_pass),
            "max_ex_last_pass_v_m": float(max_ex_last_pass),
            "max_ex_growth_ratio_last_over_first": ex_growth_ratio,
            "growth_ratio_last_over_first": ex_growth_ratio,
        }
        result["check"] = {
            "passed": all_passed,
            "omega_passed": omega_passed,
            "beta2_passed": beta2_passed,
            "energy_passed": energy_passed,
            "launch_passed": launch_passed,
            "tol_omega_rel": float(tol_omega_rel),
            "tol_beta2_rel": float(tol_beta2_rel),
            "tol_energy": float(tol_energy),
            "tol_launch_rel": float(tol_launch_rel),
            "max_rel_err_omega_discrete": max_rel_err_omega_disc,
            "max_rel_err_omega": max_rel_err_omega_disc,
            "max_rel_err_omega_continuous": max_rel_err_omega_cont,
            "rel_err_beta2": float(rel_err_beta2),
            "rel_err_beta3": float(rel_err_beta3),
            "max_rel_energy_drift": max_rel_energy_drift,
            "launch_max_rel_err_at_zc": float(launch["launch_max_rel_err_at_zc"]),
            "max_ex_growth_ratio_last_over_first": ex_growth_ratio,
        }
        result["pass"] = result["check"]
    else:
        lam_red_m = float(host_data["inputs"]["lambda_red_guard_nm"]) * nano
        lam_blue_m = float(host_data["inputs"]["lambda_blue_guard_nm"]) * nano
        f_lo_hz = c / lam_red_m
        f_hi_hz = c / lam_blue_m

        pass_hilbert_peaks: list[float] = []
        pass_centroid_hz: list[float] = []
        pass_centroid_shift_thz: list[float] = []
        pass_z_mm: list[float] = []

        for p_idx in range(n_passes_actual):
            i_start = p_idx * steps_per_pass
            i_end = min(total_steps + 1, (p_idx + 1) * steps_per_pass)
            if i_end <= i_start:
                continue
            seg = probe_ex_t[i_start:i_end]
            peak_idx = int(np.argmax(np.abs(seg)))
            seg_centered = np.roll(seg, len(seg) // 2 - peak_idx)
            t_seg = np.arange(len(seg_centered), dtype=float) * dt
            n0_disc = float(host_data["pump"]["discrete"]["n0"])
            _, env_complex, _ = extract_hilbert_envelope(
                seg_centered, t_seg, omega0, n0_disc
            )
            pass_hilbert_peaks.append(float(np.max(np.abs(env_complex))))

            spec = np.fft.rfft(seg_centered)
            freqs_hz = np.fft.rfftfreq(len(seg_centered), d=dt)
            in_guard = (freqs_hz >= f_lo_hz) & (freqs_hz <= f_hi_hz)
            weights = np.abs(spec[in_guard]) ** 2
            w_sum = float(np.sum(weights))
            f_c = (
                float(np.sum(freqs_hz[in_guard] * weights) / w_sum)
                if w_sum > 0.0
                else float(omega0 / (2.0 * pi))
            )
            pass_centroid_hz.append(f_c)
            f0_ref = pass_centroid_hz[0]
            pass_centroid_shift_thz.append(float((f_c - f0_ref) / tera))
            pass_z_mm.append(float(((p_idx + 1) * l_box) / milli))

        u_arr = np.asarray(pass_energies, dtype=float)
        u_rel_drift = (u_arr - u_0) / u_0
        max_rel_energy_drift = float(np.max(np.abs(u_rel_drift)))
        max_e_over_e0 = float(max_abs_e_global / abs(e0_val))

        result["nonlinear"] = {
            "raman_variant": str(raman_variant),
            "chi3_m2_per_V2": float(chi3_val),
            "f_Maxwell": float(f_r_val),
            "tau_1_s": float(tau_1_val),
            "tau_2_s": float(tau_2_val),
            "E0_V_per_m": float(e0_val),
            "z_max_mm": float(z_max_m / milli),
            "z_probe_m": z_probe_m,
            "k_probe_index": int(k_probe),
            "has_nan_or_inf": bool(has_nan_or_inf),
            "finite_fields": bool(not has_nan_or_inf),
            "max_abs_E_V_per_m": float(max_abs_e_global),
            "max_abs_E_over_E0": max_e_over_e0,
            "u0_j": float(u_0),
            "max_rel_energy_drift": max_rel_energy_drift,
            "pass_z_mm": pass_z_mm,
            "pass_hilbert_envelope_peak_V_per_m": pass_hilbert_peaks,
            "pass_hilbert_envelope_peak_over_E0": [
                float(p / abs(e0_val)) for p in pass_hilbert_peaks
            ],
            "pass_spectrum_centroid_hz": pass_centroid_hz,
            "pass_spectrum_centroid_thz": [float(fc / tera) for fc in pass_centroid_hz],
            "pass_spectrum_centroid_shift_thz": pass_centroid_shift_thz,
            "pass_energy_j": [float(u) for u in pass_energies],
            "pass_rel_energy_drift": [float(d) for d in u_rel_drift],
            "pass_max_abs_E_over_E0": [float(m / abs(e0_val)) for m in pass_max_abs_e],
        }
        result["check"] = {
            "passed": bool(
                (not has_nan_or_inf)
                and launch_summary["launch_passed"]
                and max_e_over_e0 > 0.0
            ),
            "finite_fields": bool(not has_nan_or_inf),
            "launch_passed": bool(launch_summary["launch_passed"]),
            "max_abs_E_over_E0": max_e_over_e0,
            "max_rel_energy_drift": max_rel_energy_drift,
        }
        result["pass"] = result["check"]

    if write_production_configs:
        if prod_host_json:
            resolved_prod_hosts = [Path(p) for p in prod_host_json]
        else:
            cand_25 = host_path.parent / "host_melchert_fig1_discrete_dz25nm.json"
            cand_12p5 = host_path.parent / "host_melchert_fig1_discrete_dz12p5nm.json"
            if cand_25.exists() and cand_12p5.exists():
                resolved_prod_hosts = [cand_25, cand_12p5]
            else:
                resolved_prod_hosts = [host_path]

        resolved_z_mm = (
            [float(z) for z in prod_z_mm]
            if prod_z_mm is not None
            else list(DEFAULT_PROD_Z_MM)
        )
        prod_payload = build_production_configs(
            smoke_sec_per_step=sec_per_step,
            smoke_sec_per_cell_step=sec_per_cell_step,
            smoke_cells=cells_total,
            smoke_n_poles=len(poles_lorentz),
            smoke_tag=tag,
            prod_host_paths=resolved_prod_hosts,
            raman_json_arg=Path(raman_json) if raman_json is not None else None,
            sources_data=sources_data,
            prod_z_mm_list=resolved_z_mm,
            prod_box_t0_multiple=prod_box_t0_multiple,
            dx_transverse_nm=dx_transverse_nm,
            nx_transverse=nx_transverse,
            nl_ex_edges_only=nl_ex_edges_only,
            courant=courant,
            machine=machine,
            out_dir=out_dir if out_dir is not None else host_path.parent,
        )
        result["production_configs"] = prod_payload
        if out_dir is not None:
            out_dir_path = Path(out_dir)
            out_dir_path.mkdir(parents=True, exist_ok=True)
            prod_path = out_dir_path / "production_configs.json"
            prod_path.write_text(
                json.dumps(prod_payload, indent=2) + "\n", encoding="utf-8"
            )

    if out_dir is not None:
        out_dir_path = Path(out_dir)
        out_dir_path.mkdir(parents=True, exist_ok=True)
        out_file = out_dir_path / f"maxwell_{tag}.json"
        out_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if mode == "nonlinear":
            # Raw probe trace for Maxwell-vs-BFME/GNLSE post-processing (E_x(z_probe, n dt), V/m)
            np.savez_compressed(
                out_dir_path / f"maxwell_{tag}_probe.npz",
                ex_v_m=probe_ex_t,
                dt_s=dt,
                z_probe_m=z_probe_m,
                box_length_m=l_box,
            )

    return result


def _parse_z_mm_list(raw_items: list[str] | None) -> list[float]:
    """
    Parse comma- or space-separated ``--prod-z-mm`` CLI tokens into floats [mm].

    Parameters
    ----------
    raw_items : list of str or None
        Raw string tokens from ``argparse``.

    Returns
    -------
    list of float
        Parsed propagation distances [mm].
    """
    if not raw_items:
        return list(DEFAULT_PROD_Z_MM)
    vals: list[float] = []
    for item in raw_items:
        for part in str(item).split(","):
            stripped = part.strip()
            if stripped:
                vals.append(float(stripped))
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    """
    Build the CLI ``ArgumentParser`` for ``run_diamond_maxwell.py``.

    Returns
    -------
    argparse.ArgumentParser
        Configured command-line argument parser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Wakis FIT 3D Maxwell driver for the diamond effective host: "
            "linear k_d check, nonlinear smoke, and production cost model."
        )
    )
    parser.add_argument(
        "--host-json",
        type=Path,
        required=True,
        help="Path to the fitted host JSON file.",
    )
    parser.add_argument(
        "--raman-json",
        type=Path,
        default=None,
        help="Path to the diamond Raman JSON file (built with this host).",
    )
    parser.add_argument(
        "--mode",
        choices=["linear", "nonlinear"],
        required=True,
        help="Simulation mode: 'linear' or 'nonlinear'.",
    )
    parser.add_argument(
        "--raman-variant",
        choices=["melchert", "phonon_line", "none"],
        default="melchert",
        help="Raman variant for nonlinear mode (default: melchert).",
    )
    parser.add_argument(
        "--box-t0-multiple",
        type=float,
        default=23.0,
        help="Periodic box length multiple m in L = round(m vg T0 / dz) dz (default: 23).",
    )
    parser.add_argument(
        "--dx-transverse-nm",
        type=float,
        default=1000.0,
        help="Transverse cell size along x and y in nm (default: 1000).",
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
        default=False,
        help="Register the nonlinear/Lorentz material on E_x edges only.",
    )
    parser.add_argument(
        "--courant",
        type=float,
        default=0.9,
        help="Vacuum 3D Courant number (default: 0.9).",
    )
    parser.add_argument(
        "--n-passes",
        type=int,
        default=4,
        help="Number of periodic box transits in linear mode (default: 4).",
    )
    parser.add_argument(
        "--z-max-mm",
        type=float,
        default=None,
        help="Propagation distance z_max in mm for nonlinear mode.",
    )
    parser.add_argument(
        "--machine",
        type=str,
        default="n2-standard-8",
        help="Machine profile for wakis.estimate.preflight (default: n2-standard-8).",
    )
    parser.add_argument(
        "--mutate-ir-pole-scale",
        type=float,
        default=1.0,
        help="Multiply lowest-frequency pole omega_0 by this scale in Maxwell material ONLY (default: 1.0).",
    )
    parser.add_argument(
        "--write-production-configs",
        action="store_true",
        default=False,
        help="Write production_configs.json in --out directory.",
    )
    parser.add_argument(
        "--prod-host-json",
        action="extend",
        nargs="+",
        type=Path,
        default=None,
        help="Host JSON path(s) for production_configs.json (repeatable).",
    )
    parser.add_argument(
        "--prod-z-mm",
        action="extend",
        nargs="+",
        type=str,
        default=None,
        help="Propagation distance(s) in mm for production_configs.json (default: 3,6).",
    )
    parser.add_argument(
        "--prod-box-t0-multiple",
        type=float,
        default=100.0,
        help="Box multiple for production_configs.json (default: 100).",
    )
    parser.add_argument(
        "--n-check",
        type=int,
        default=48,
        help="Number of largest-|a_m| modes to check in linear mode (default: 48).",
    )
    parser.add_argument(
        "--check-stride",
        type=int,
        default=4,
        help="Stride for remaining modes across the main branch (default: 4).",
    )
    parser.add_argument(
        "--tol-omega-rel",
        type=float,
        default=1.0e-6,
        help="Relative tolerance for linear mode frequency check (default: 1e-6).",
    )
    parser.add_argument(
        "--tol-beta2-rel",
        type=float,
        default=0.01,
        help="Relative tolerance for linear mode beta2(w0) check (default: 0.01).",
    )
    parser.add_argument(
        "--tol-energy",
        type=float,
        default=1.0e-6,
        help="Relative tolerance for linear mode total energy conservation (default: 1e-6).",
    )
    parser.add_argument(
        "--tol-dt-rel",
        type=float,
        default=1.0e-12,
        help="Relative tolerance between CLI dt and host JSON dt (default: 1e-12).",
    )
    parser.add_argument(
        "--tol-launch-rel",
        type=float,
        default=1.0e-6,
        help="Relative tolerance for launch mode sum self-check at z_c (default: 1e-6).",
    )
    parser.add_argument(
        "--amp-cutoff-rel",
        type=float,
        default=1.0e-12,
        help="Relative amplitude cutoff for launched box modes (default: 1e-12).",
    )
    parser.add_argument(
        "--e0-linear-v-m",
        type=float,
        default=1.0,
        help="Peak electric field E0 [V/m] in linear mode (default: 1.0).",
    )
    parser.add_argument(
        "--probe-z-fraction",
        type=float,
        default=1.0 / 3.0,
        help="Fractional probe coordinate z_probe / L in nonlinear mode (default: 1/3).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=50,
        help="Warm-up steps excluded from step-rate timing (default: 50).",
    )
    parser.add_argument(
        "--fine-grid-points",
        type=int,
        default=4096,
        help="Number of fine grid points for main-branch verification (default: 4096).",
    )
    parser.add_argument(
        "--launch-check-t0-halfwidth",
        type=float,
        default=6.0,
        help="Half-width in T0 units for launch self-check at z_c (default: 6.0).",
    )
    parser.add_argument(
        "--launch-check-points",
        type=int,
        default=2049,
        help="Number of time samples in launch self-check at z_c (default: 2049).",
    )
    parser.add_argument(
        "--energy-samples",
        type=int,
        default=200,
        help="Approximate number of energy samples recorded in linear mode (default: 200).",
    )
    parser.add_argument(
        "--sources-json",
        type=Path,
        default=DEFAULT_SOURCES_PATH,
        help="Path to material_sources.json.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        required=True,
        help="Run tag for output file DIR/maxwell_<tag>.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for maxwell_<tag>.json (and production_configs.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """
    CLI entry point for ``run_diamond_maxwell.py``.

    Parameters
    ----------
    argv : list of str or None, optional
        Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns
    -------
    dict
        Simulation output payload dictionary.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    prod_z_mm = _parse_z_mm_list(args.prod_z_mm)
    return run_diamond_maxwell(
        host_json=args.host_json,
        raman_json=args.raman_json,
        mode=args.mode,
        raman_variant=args.raman_variant,
        box_t0_multiple=args.box_t0_multiple,
        dx_transverse_nm=args.dx_transverse_nm,
        nx_transverse=args.nx_transverse,
        nl_ex_edges_only=args.nl_ex_edges_only,
        courant=args.courant,
        n_passes=args.n_passes,
        z_max_mm=args.z_max_mm,
        machine=args.machine,
        mutate_ir_pole_scale=args.mutate_ir_pole_scale,
        write_production_configs=args.write_production_configs,
        prod_host_json=args.prod_host_json,
        prod_z_mm=prod_z_mm,
        prod_box_t0_multiple=args.prod_box_t0_multiple,
        n_check=args.n_check,
        check_stride=args.check_stride,
        tol_omega_rel=args.tol_omega_rel,
        tol_beta2_rel=args.tol_beta2_rel,
        tol_energy=args.tol_energy,
        tol_dt_rel=args.tol_dt_rel,
        tol_launch_rel=args.tol_launch_rel,
        amp_cutoff_rel=args.amp_cutoff_rel,
        e0_linear_v_m=args.e0_linear_v_m,
        probe_z_fraction=args.probe_z_fraction,
        warmup_steps=args.warmup_steps,
        fine_grid_points=args.fine_grid_points,
        launch_check_t0_halfwidth=args.launch_check_t0_halfwidth,
        launch_check_points=args.launch_check_points,
        energy_samples=args.energy_samples,
        sources_json=args.sources_json,
        tag=args.tag,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
