# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Exact 1D lattice references for the Wakis FIT Kerr/Raman update.

Isolates, one physical mechanism at a time, whether the 3D FIT nonlinear
update (:meth:`wakis.nonlinear.NonlinearMixin._one_step_nonlinear`) realises
the exact discrete lattice dispersion, Green function, and auxiliary
differential equation (ADE) transfer functions on a 1D periodic box:

- **(T1) Third-harmonic generation (THG)**: locked harmonic wave at ``(3*w1, 3*K)``
  driven by a single forward pump mode ``(w1, K)``, including instantaneous
  cross-phase modulation ``D_xpm(3*w1, 3*K)`` by the pump.
- **(T2) Self-phase modulation (SPM)**: nonlinear frequency shift of a single
  spatial mode at fixed ``K`` for ``f_R in {0, 0.18, 1}``, including cascaded
  third-harmonic back-action and the ``2/3`` Raman envelope weight
  ``1/2 + H_d(2*w)/4``, compared against the exact lattice root and the
  unidirectional (FME/GNLSE) roots ``G_yee`` and ``G_cont``.
- **(T3) Stimulated Raman probe gain and direct Raman state S**: linearised
  coupled Stokes/anti-Stokes lattice dispersion relation around a Raman-only
  (``f_R = 1``) pump and direct comparison of the spatial Fourier modes of
  ``solver.get_raman_response(0)`` against ``H_d(-Omega) * (A_p / 2) * (A_s + B)``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq, least_squares

STUDY_DIR = Path(__file__).resolve().parent.parent
MAPPING_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))
if str(MAPPING_DIR) not in sys.path:
    sys.path.insert(0, str(MAPPING_DIR))

import kerr_check as kc
import run_periodic_soliton as r

import wakis
from wakis.dispersive import Lorentz
from wakis.estimate import estimate, preflight
from wakis.nonlinear import KerrMaterial, chi3_to_n2

THG_REFS = ("exact", "lagged", "continuous", "fwd_only", "eps_inf_norm")
SPM_REFS = (
    "exact",
    "yee_fwd",
    "cont_fwd",
    "raman_weight_1",
    "no_three_quarters",
    "eps_inf_norm",
)
RAMAN_PROBE_REFS = ("exact", "conj_H", "continuous_H", "stokes_only")
RAMAN_S_REFS = ("exact", "S_lagged")


def _init_worker() -> None:
    """Pin each worker process to a single BLAS/OpenMP thread."""
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


def lattice_W(omega: np.ndarray | complex, dt: float) -> np.ndarray | complex:
    """
    Discrete leapfrog time-derivative symbol ``W(w) = (2 / dt) * sin(w * dt / 2)``.

    Parameters
    ----------
    omega : ndarray, float, or complex
        Angular frequency ``w`` [rad/s].
    dt : float
        Time step ``dt`` [s].

    Returns
    -------
    ndarray or complex
        Discrete frequency symbol ``W(w)`` [rad/s].
    """
    dt_f = float(dt)
    return (2.0 / dt_f) * np.sin(0.5 * np.asarray(omega) * dt_f)


def lattice_Q(K: np.ndarray | float, dz: float) -> np.ndarray | float:
    """
    Discrete Yee spatial-derivative symbol ``Q(K) = (2 / dz) * sin(K * dz / 2)``.

    Parameters
    ----------
    K : ndarray or float
        Spatial wavenumber ``K`` [rad/m].
    dz : float
        Grid cell size ``dz`` [m].

    Returns
    -------
    ndarray or float
        Discrete wavenumber symbol ``Q(K)`` [rad/m].
    """
    dz_f = float(dz)
    return (2.0 / dz_f) * np.sin(0.5 * np.asarray(K, dtype=float) * dz_f)


def eps_d_complex(
    mat: KerrMaterial,
    omega: np.ndarray | complex,
    dt: float,
) -> np.ndarray | complex:
    """
    Evaluate the discrete linear relative permittivity ``eps_d(w)`` for real or complex ``w``.

    Matches ``mat.epsilon_linear_discrete(w / (2*pi), dt)`` on the real axis and
    extends it analytically into the complex ``w`` plane via::

        eps_d(w) = eps_inf + sum_p delta_eps_p * omega_0p^2 / (
            omega_0p^2 - W(w)^2 + i * gamma_p * sin(w * dt) / dt
        ).

    Parameters
    ----------
    mat : KerrMaterial
        Kerr material carrying ``eps_inf`` and optional Lorentz poles.
    omega : ndarray, float, or complex
        Angular frequency ``w`` [rad/s] (real or complex).
    dt : float
        Time step ``dt`` [s].

    Returns
    -------
    ndarray or complex
        Discrete relative permittivity ``eps_d(w)`` [-].
    """
    scalar = np.ndim(omega) == 0
    w_arr = np.asarray(omega, dtype=complex)
    dt_f = float(dt)
    W = lattice_W(w_arr, dt_f)
    sin_w = np.sin(w_arr * dt_f) / dt_f
    eps = np.full_like(w_arr, float(mat.eps_inf), dtype=complex)
    for pole in mat.poles:
        num = float(pole.delta_eps) * (float(pole.omega_0) ** 2)
        den = (float(pole.omega_0) ** 2) - (W**2) + 1j * float(pole.gamma) * sin_w
        eps = eps + num / den
    if scalar:
        return complex(eps.item())
    return eps


def H_d_complex(
    mat: KerrMaterial,
    omega: np.ndarray | complex,
    dt: float,
    *,
    ref: str = "exact",
) -> np.ndarray | complex:
    """
    Evaluate the discrete Raman transfer function ``H_d(w)`` for real or complex ``w``.

    Matches ``mat.raman_susceptibility_discrete(w, dt)`` on the real axis and
    extends it analytically into the complex ``w`` plane via::

        H_d(w) = Omega_R^2 / (Omega_R^2 - W(w)^2 + 2i * Gamma_R * sin(w * dt) / dt),

    with ``Omega_R^2 = 1/tau_1^2 + 1/tau_2^2`` and ``Gamma_R = 1/tau_2``.

    Parameters
    ----------
    mat : KerrMaterial
        Kerr material carrying ``tau_1`` and ``tau_2`` [s].
    omega : ndarray, float, or complex
        Angular frequency ``w`` [rad/s] (real or complex).
    dt : float
        Time step ``dt`` [s].
    ref : {'exact', 'conj_H', 'continuous_H'}, optional
        Transfer-function variant:
        - ``'exact'``: exact discrete centered-ADE transfer function ``H_d(w)``.
        - ``'conj_H'``: wrong sign of damping (conjugate on real frequencies,
          ``+2i * Gamma_R -> -2i * Gamma_R``).
        - ``'continuous_H'``: continuum Raman transfer function ``H_R(w)``.

    Returns
    -------
    ndarray or complex
        Raman susceptibility transfer function ``H(w)`` [-].
    """
    if ref not in ("exact", "conj_H", "continuous_H"):
        raise ValueError(f"Unknown H_d ref={ref!r}.")
    scalar = np.ndim(omega) == 0
    w_arr = np.asarray(omega, dtype=complex)
    if mat.tau_1 == 0.0 or mat.tau_2 == 0.0:
        out = np.ones_like(w_arr, dtype=complex)
        return complex(out.item()) if scalar else out

    dt_f = float(dt)
    om_r2 = (1.0 / float(mat.tau_1) ** 2) + (1.0 / float(mat.tau_2) ** 2)
    gam_r = 1.0 / float(mat.tau_2)

    if ref == "continuous_H":
        out = om_r2 / (om_r2 - (w_arr**2) + 2j * gam_r * w_arr)
    else:
        W = lattice_W(w_arr, dt_f)
        sin_w = np.sin(w_arr * dt_f) / dt_f
        sign = -1.0 if ref == "conj_H" else 1.0
        out = om_r2 / (om_r2 - (W**2) + sign * 2j * gam_r * sin_w)

    if scalar:
        return complex(out.item())
    return out


# ---------------------------------------------------------------------------
# A1-A5: Solver builder, material factory, mode launcher, recorder, tone fitter
# ---------------------------------------------------------------------------


def build_periodic_solver(
    params: dict,
    Nz: int,
    mat: KerrMaterial,
    *,
    n_steps: int = 1,
) -> tuple[wakis.SolverFIT3D, dict]:
    """
    Build a 1D periodic ``SolverFIT3D`` box along ``z`` with Kerr material on ``E_x`` edges.

    Constructs a ``GridFIT3D`` with ``Nx = Ny = 1`` transverse cell of width
    ``params['dx_transverse_m']`` (defaulting to ``kerr_check.SPECS['dx_transverse_m']``),
    longitudinal cell size ``dz = params['dz_m']``, and time step ``dt = params['dt_s']``,
    preflighted with :func:`wakis.estimate.estimate` and :func:`wakis.estimate.preflight`
    against ``'n2-standard-8'``. Registers ``mat`` on the ``E_x`` edges via
    ``solver._add_nonlinear_edges(mat, np.arange(solver.N), np.ones(solver.N))``.

    Parameters
    ----------
    params : dict
        Derived simulation parameters dictionary containing ``dz_m`` [m] and
        ``dt_s`` [s].
    Nz : int
        Number of physical longitudinal cells along ``z`` [-].
    mat : KerrMaterial
        Nonlinear Kerr/Raman/Lorentz material to register on ``E_x`` edges.
    n_steps : int, optional
        Planned step count passed to :func:`wakis.estimate.estimate` [-].
        Default ``1``.

    Returns
    -------
    solver : wakis.SolverFIT3D
        Configured 3D FIT solver with periodic boundary conditions.
    info : dict
        Geometry and index mapping dictionary with keys:
        - ``'Nx'``, ``'Ny'``, ``'Nz'`` : int, cell counts [-]
        - ``'Nx_nodes'``, ``'Ny_nodes'``, ``'Nz_nodes'`` : int, primal node counts [-]
        - ``'dz'`` : float, longitudinal grid spacing [m]
        - ``'dt'`` : float, time step [s]
        - ``'dxt'`` : float, transverse cell width [m]
        - ``'L'`` : float, periodic box length ``Nz * dz`` [m]
        - ``'z_e'`` : ndarray, ``Nz`` physical ``E_x`` node positions [m]
        - ``'z_h'`` : ndarray, ``Nz`` physical ``H_y`` dual positions [m]
        - ``'ex_line_flat'`` : ndarray, flat ``E_x`` indices at ``(i=0, j=0, k=0..Nz-1)`` [-]
        - ``'group_idx'`` : ndarray, active nonlinear group edge indices ``g['idx']`` [-]
        - ``'k_phys'`` : ndarray, physical ``k in 0..Nz-1`` for each edge in ``g['idx']`` [-]
        - ``'is_active_ex'`` : ndarray of bool, active ``E_x`` mask over ``g['idx']`` [-]
        - ``'pos_line_in_group'`` : ndarray, indices in ``g['idx']`` corresponding to ``ex_line_flat`` [-]
        - ``'preflight'`` : dict, resource estimate metadata
    """
    Nx = 1
    Ny = 1
    Nz_int = int(Nz)
    dz = float(params.get("dz_m", params.get("dx_m")))
    dt = float(params["dt_s"])
    dxt_raw = params.get("dx_transverse_m", kc.SPECS.get("dx_transverse_m"))
    dxt = float(kc.SPECS["dx_transverse_m"] if dxt_raw is None else dxt_raw)
    L = Nz_int * dz

    steps_est = max(int(n_steps), int(params.get("total_steps", 1)), 1)
    est = estimate((Nx, Ny, Nz_int), steps=steps_est, cpml=False)
    problems = preflight(est, "n2-standard-8")
    if problems:
        raise MemoryError("Preflight check failed: " + "; ".join(problems))
    preflight_info = {
        "machine": "n2-standard-8",
        "cells": int(est.cells),
        "host_bytes": float(est.host_bytes),
        "gpu_bytes": float(est.gpu_bytes),
        "estimated_seconds": float(est.seconds),
        "problems": list(problems),
    }

    Nx_nodes = Nx + 1
    Ny_nodes = Ny + 1
    Nz_nodes = Nz_int + 1
    grid = wakis.GridFIT3D(
        0.0,
        Nx * dxt,
        0.0,
        Ny * dxt,
        0.0,
        L,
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
        bg=[float(mat.eps_inf), 1.0, 0.0],
        verbose=0,
    )
    solver._add_nonlinear_edges(mat, np.arange(solver.N), np.ones(solver.N))

    z_e = np.asarray(solver.z[:Nz_int], dtype=float)
    z_h = z_e + 0.5 * dz
    stride_k = Nx_nodes * Ny_nodes
    ex_line_flat = np.arange(Nz_int, dtype=int) * stride_k

    g = solver._nonlinear_groups[0]
    idx = np.asarray(g["idx"], dtype=int)
    i_idx = idx % Nx_nodes
    k_idx = (idx // stride_k) % Nz_nodes
    k_phys = np.where(k_idx == Nz_int, 0, k_idx)
    is_active_ex = ((idx // solver.N) == 0) & (i_idx < Nx)
    pos_line_in_group = np.searchsorted(idx, ex_line_flat)

    info = {
        "Nx": Nx,
        "Ny": Ny,
        "Nz": Nz_int,
        "Nx_nodes": Nx_nodes,
        "Ny_nodes": Ny_nodes,
        "Nz_nodes": Nz_nodes,
        "dz": dz,
        "dt": dt,
        "dxt": dxt,
        "L": L,
        "z_e": z_e,
        "z_h": z_h,
        "ex_line_flat": ex_line_flat,
        "group_idx": idx,
        "k_phys": k_phys,
        "is_active_ex": is_active_ex,
        "pos_line_in_group": pos_line_in_group,
        "preflight": preflight_info,
    }
    return solver, info


def make_material(
    params: dict,
    *,
    host: bool = True,
    f_R: float = 0.0,
    chi3: float | None = None,
) -> KerrMaterial:
    """
    Construct the dispersive or non-dispersive :class:`wakis.nonlinear.KerrMaterial`.

    Parameters
    ----------
    params : dict
        Derived simulation parameters dictionary from
        :func:`run_periodic_soliton.compute_derived_parameters`.
    host : bool, optional
        If ``True`` (default), include the lossless Lorentz pole
        ``Lorentz(delta_eps, omega_p, gamma_p)`` with background ``eps_inf``.
        If ``False``, return a pole-free material with ``eps_inf = n0^2`` where
        ``n0 = params['n_f0']`` (matching the linear refractive index at ``w0``).
    f_R : float, optional
        Delayed Raman fraction in ``[0, 1]`` [-]. Default ``0.0``.
    chi3 : float or None, optional
        Cubic susceptibility ``chi^(3)`` [m^2/V^2]. Defaults to
        ``params['chi3_m2_v2']``.

    Returns
    -------
    KerrMaterial
        Configured Kerr material instance using ``method='newton'``.
    """
    chi3_val = float(params["chi3_m2_v2"]) if chi3 is None else float(chi3)
    tau_1 = float(params["tau_1_s"])
    tau_2 = float(params["tau_2_s"])
    if host:
        pole = Lorentz(
            delta_eps=float(params["delta_eps"]),
            omega_0=float(params["omega_p_rad_s"]),
            gamma=float(params["gamma_p_rad_s"]),
        )
        return KerrMaterial(
            eps_inf=float(params["eps_inf"]),
            chi3=chi3_val,
            f_R=float(f_R),
            tau_1=tau_1,
            tau_2=tau_2,
            poles=[pole],
            method="newton",
        )

    n0 = float(params["n_f0"])
    return KerrMaterial(
        eps_inf=n0 * n0,
        chi3=chi3_val,
        f_R=float(f_R),
        tau_1=tau_1,
        tau_2=tau_2,
        poles=[],
        method="newton",
    )


def launch_modes(
    solver: wakis.SolverFIT3D,
    info: dict,
    mat: KerrMaterial,
    modes: list[tuple[int, float, complex]],
    *,
    raman: str = "steady",
) -> None:
    """
    Initialize ``E_x``, ``H_y``, Lorentz polarization, and Raman state from Fourier modes.

    For ``modes = [(m_j, w_j, a_j), ...]`` with ``K_j = 2*pi*m_j / L`` and
    real field convention ``E_x(z, t) = Re(sum_j a_j exp(i*(w_j*t - K_j*z)))``:

    - Sets ``E_x`` at ``t = 0`` and ``H_y`` at ``t = -dt/2`` using the exact
      discrete Yee wave impedance :func:`run_periodic_soliton.discrete_yee_impedance`,
      including periodic boundary copies at ``k = Nz`` and across ``i, j``.
    - Sets the Lorentz auxiliary state ``(p^0, p^(-1))`` at ``t = 0`` and
      ``t = -dt`` using ``Re(pole.chi_discrete(w_j, dt))`` for each mode.
    - When ``mat.f_R > 0`` and ``raman == 'steady'``, sets the Raman auxiliary
      state ``(S^0, S^(-1))`` at ``t = 0`` and ``t = -dt`` to the exact steady
      lattice response of the launched linear field::

          E^2 = (1/2) sum_{i,j} Re(a_i a_j exp(i*(theta_i + theta_j)))
              + (1/2) sum_{i,j} Re(a_i conj(a_j) exp(i*(theta_i - theta_j))),

      with each sum/difference term multiplied by ``H_d(w_i +- w_j, dt)``, and
      initializes ``g['p_nl']`` at ``t = 0`` consistently with ``E^0`` and ``S^0``.

    Parameters
    ----------
    solver : wakis.SolverFIT3D
        Periodic 1D solver from :func:`build_periodic_solver`.
    info : dict
        Solver geometry and index mapping dictionary from :func:`build_periodic_solver`.
    mat : KerrMaterial
        Registered Kerr material.
    modes : list of (int, float, complex)
        List of ``(m, w, a_complex)`` tuples where ``m`` is the integer box
        harmonic [-], ``w`` is the angular frequency [rad/s], and ``a_complex``
        is the complex mode amplitude [V/m] in the half convention.
    raman : {'steady', 'zero'}, optional
        Initial condition for the Raman state when ``mat.f_R > 0``.
        Default ``'steady'``.
    """
    if raman not in ("steady", "zero"):
        raise ValueError(f"Unknown raman={raman!r}; expected 'steady' or 'zero'.")

    Nx = int(info["Nx"])
    Ny_nodes = int(info["Ny_nodes"])
    Nz = int(info["Nz"])
    Nz_nodes = int(info["Nz_nodes"])
    dz = float(info["dz"])
    dt = float(info["dt"])
    L = float(info["L"])
    z_e = info["z_e"]
    z_h = info["z_h"]
    k_phys = info["k_phys"]
    is_active_ex = info["is_active_ex"]

    solver.reset_nonlinear_state()
    if not modes:
        return

    m_arr = np.array([int(m) for m, _, _ in modes], dtype=int)
    w_arr = np.array([float(w) for _, w, _ in modes], dtype=float)
    a_arr = np.array([complex(a) for _, _, a in modes], dtype=complex)
    K_arr = 2.0 * np.pi * m_arr.astype(float) / L

    phase_e = -np.outer(z_e, K_arr)
    phase_h = -np.outer(z_h, K_arr)
    z_d = r.discrete_yee_impedance(w_arr, K_arr, dz, dt)

    t_h = -0.5 * dt
    ex_phys = np.real(np.exp(1j * phase_e) @ a_arr)
    hy_phys = np.real(np.exp(1j * (w_arr[None, :] * t_h + phase_h)) @ (a_arr / z_d))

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

    g = solver._nonlinear_groups[0]
    for p_idx, pole in enumerate(mat.poles):
        chi_d = np.real(np.asarray(pole.chi_discrete(w_arr, dt), dtype=complex))
        p0_phys = np.real(np.exp(1j * phase_e) @ (chi_d * a_arr))
        pm1_phys = np.real(
            np.exp(1j * (-w_arr[None, :] * dt + phase_e)) @ (chi_d * a_arr)
        )
        p_0 = np.where(is_active_ex, p0_phys[k_phys], 0.0)
        p_m1 = np.where(is_active_ex, pm1_phys[k_phys], 0.0)
        alpha, xi, zeta, _, _ = g["lorentz"][p_idx]
        g["lorentz"][p_idx] = (alpha, xi, zeta, p_0, p_m1)

    s0_phys = np.zeros(Nz, dtype=float)
    sm1_phys = np.zeros(Nz, dtype=float)
    if float(mat.f_R) > 0.0 and g["raman"] is not None and raman == "steady":
        n_m = m_arr.size
        for i_m in range(n_m):
            for j_m in range(n_m):
                w_sum = w_arr[i_m] + w_arr[j_m]
                K_sum = K_arr[i_m] + K_arr[j_m]
                c_sum = 0.5 * a_arr[i_m] * a_arr[j_m] * H_d_complex(mat, w_sum, dt)
                th_sum = -K_sum * z_e
                s0_phys += np.real(c_sum * np.exp(1j * th_sum))
                sm1_phys += np.real(c_sum * np.exp(1j * (-w_sum * dt + th_sum)))

                w_dif = w_arr[i_m] - w_arr[j_m]
                K_dif = K_arr[i_m] - K_arr[j_m]
                c_dif = (
                    0.5 * a_arr[i_m] * np.conj(a_arr[j_m]) * H_d_complex(mat, w_dif, dt)
                )
                th_dif = -K_dif * z_e
                s0_phys += np.real(c_dif * np.exp(1j * th_dif))
                sm1_phys += np.real(c_dif * np.exp(1j * (-w_dif * dt + th_dif)))

        g["raman"][3] = np.where(is_active_ex, s0_phys[k_phys], 0.0)
        g["raman"][4] = np.where(is_active_ex, sm1_phys[k_phys], 0.0)

    chi3_inst = (1.0 - float(mat.f_R)) * float(mat.chi3_eff)
    chi3_ram = float(mat.f_R) * float(mat.chi3_eff)
    p_nl_0_phys = (chi3_inst * (ex_phys**2) + chi3_ram * s0_phys) * ex_phys
    g["p_nl"] = np.where(is_active_ex, p_nl_0_phys[k_phys], 0.0)
    g["initialized"] = True


def _resolve_wavenumbers(
    modes_spec: tuple | list | np.ndarray, L: float, Nz: int
) -> np.ndarray:
    """Convert mode indices ``m`` or wavenumbers ``K`` into ``K_m = 2*pi*m/L`` [rad/m]."""
    arr = np.asarray(list(modes_spec))
    if arr.size == 0:
        return np.zeros(0, dtype=float)
    if np.issubdtype(arr.dtype, np.integer) or np.all(
        (np.abs(arr) <= Nz) & (np.abs(arr - np.round(arr)) < 1.0e-12)
    ):
        return 2.0 * np.pi * np.round(arr).astype(float) / float(L)
    return arr.astype(float)


def run_record(
    solver: wakis.SolverFIT3D,
    info: dict,
    n_steps: int,
    modes_K: list | tuple | np.ndarray,
    *,
    record_S_modes: list | tuple | np.ndarray = (),
    every: int = 1,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Step the solver and record spatial Fourier mode coefficients of ``E_x`` (and ``S``).

    Evaluates::

        c_m(t_n) = (1 / Nz) * sum_{k=0}^{Nz-1} E_x(z_k, t_n) * exp(+i * K_m * z_k),

    which isolates the ``exp(-i * K_m * z)`` spatial harmonic so that a forward wave
    ``Re(a * exp(i * (w * t - K_m * z)))`` produces ``c_m(t) = (a / 2) * exp(i * w * t)``.

    Parameters
    ----------
    solver : wakis.SolverFIT3D
        Initialized solver from :func:`build_periodic_solver`.
    info : dict
        Geometry and index dictionary from :func:`build_periodic_solver`.
    n_steps : int
        Total time steps to advance [-].
    modes_K : sequence of int or float
        Requested spatial modes specified as integer harmonic numbers ``m``
        (with ``K_m = 2*pi*m/L``) or wavenumbers ``K_m`` [rad/m].
    record_S_modes : sequence of int or float, optional
        Optional spatial modes of the Raman state ``S = solver.get_raman_response(0)``
        to record alongside ``E_x``. Default ``()``.
    every : int, optional
        Recording stride in steps [-]. Default ``1``.

    Returns
    -------
    t : ndarray
        Recorded time instants ``t_n = n * dt`` [s] of shape ``(n_rec,)``.
    c_E : ndarray of complex
        Complex mode amplitudes of ``E_x`` [V/m] of shape ``(len(modes_K), n_rec)``.
    c_S : ndarray of complex, optional
        Complex mode amplitudes of ``S`` [V^2/m^2] of shape
        ``(len(record_S_modes), n_rec)``, returned only when ``record_S_modes``
        is non-empty.
    """
    Nz = int(info["Nz"])
    dt = float(info["dt"])
    L = float(info["L"])
    z_e = info["z_e"]
    pos_line = info["pos_line_in_group"]
    n_steps_int = int(n_steps)
    every_int = max(1, int(every))

    K_E = _resolve_wavenumbers(modes_K, L, Nz)
    K_S = _resolve_wavenumbers(record_S_modes, L, Nz)
    want_S = K_S.size > 0

    exp_E = np.exp(1j * np.outer(K_E, z_e)) / float(Nz)
    exp_S = np.exp(1j * np.outer(K_S, z_e)) / float(Nz) if want_S else None

    n_rec = n_steps_int // every_int + 1
    t_rec = np.empty(n_rec, dtype=float)
    c_E = np.empty((K_E.size, n_rec), dtype=complex)
    c_S = np.empty((K_S.size, n_rec), dtype=complex) if want_S else None

    t_rec[0] = 0.0
    ex_line = np.asarray(solver.E[0, 0, :Nz, "x"], dtype=float)
    c_E[:, 0] = exp_E @ ex_line
    if want_S and c_S is not None and exp_S is not None:
        s_line = solver.get_raman_response(0)[pos_line]
        c_S[:, 0] = exp_S @ s_line

    rec_idx = 1
    for step in range(1, n_steps_int + 1):
        solver.one_step()
        if step % every_int == 0:
            t_rec[rec_idx] = step * dt
            ex_line = np.asarray(solver.E[0, 0, :Nz, "x"], dtype=float)
            c_E[:, rec_idx] = exp_E @ ex_line
            if want_S and c_S is not None and exp_S is not None:
                s_line = solver.get_raman_response(0)[pos_line]
                c_S[:, rec_idx] = exp_S @ s_line
            rec_idx += 1

    if want_S and c_S is not None:
        return t_rec, c_E, c_S
    return t_rec, c_E


def fit_tones(
    t: np.ndarray,
    y: np.ndarray,
    lam0: list[complex | float] | np.ndarray,
    *,
    fixed: list[int] | tuple[int, ...] | set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Fit ``y(t) ~ sum_j b_j * exp(i * lam_j * t)`` by variable-projection least squares.

    Rescales ``t`` internally to ``tau = (t - t[0]) / (t[-1] - t[0])`` in ``[0, 1]``
    for conditioning, solves for the linear amplitudes ``b_j`` via QR/least-squares
    at each evaluation of the free complex frequencies ``lam_j`` (where ``Re(lam_j)``
    is the angular frequency [rad/s] and ``Im(lam_j)`` is minus the exponential
    growth rate [1/s]), and optimizes the free ``lam_j`` using Levenberg-Marquardt
    (:func:`scipy.optimize.least_squares`) with an analytical Kaufman/Golub-Pereyra
    projected Jacobian.

    Parameters
    ----------
    t : ndarray
        Sample times ``t`` [s] of shape ``(N,)``.
    y : ndarray of complex
        Complex signal values ``y(t)`` of shape ``(N,)``.
    lam0 : sequence of complex or float
        Initial guesses for the complex frequencies ``lam_j`` [rad/s].
    fixed : sequence of int or None, optional
        Indices ``j`` whose frequency ``lam_j`` is held fixed at ``lam0[j]``.
        Default ``None`` (all tones free).

    Returns
    -------
    lam : ndarray of complex
        Fitted complex frequencies ``lam_j`` [rad/s] of shape ``(M,)``.
    b : ndarray of complex
        Fitted complex amplitudes ``b_j`` referenced to ``t = 0`` of shape ``(M,)``.
    rel_res : float
        Relative L2 residual ``||y - y_fit||_2 / ||y||_2`` [-].
    """
    t_arr = np.asarray(t, dtype=float)
    y_arr = np.asarray(y, dtype=complex)
    lam_init = np.asarray(lam0, dtype=complex).copy()
    m_tones = lam_init.size
    if t_arr.ndim != 1 or y_arr.ndim != 1 or t_arr.size != y_arr.size:
        raise ValueError("t and y must be 1D arrays of equal length.")
    if t_arr.size < m_tones:
        raise ValueError(
            f"Need at least len(lam0)={m_tones} samples, got {t_arr.size}."
        )

    t0 = float(t_arr[0])
    span = float(t_arr[-1] - t0)
    if span <= 0.0:
        raise ValueError("Time array t must have positive span t[-1] - t[0] > 0.")
    tau = (t_arr - t0) / span
    lam_s_init = lam_init * span

    fixed_set = set() if fixed is None else {int(idx) for idx in fixed}
    free_idx = np.array(
        [idx for idx in range(m_tones) if idx not in fixed_set], dtype=int
    )

    def _unpack(p: np.ndarray) -> np.ndarray:
        lam_s = lam_s_init.copy()
        if free_idx.size > 0:
            n_f = free_idx.size
            lam_s[free_idx] = p[:n_f] + 1j * p[n_f:]
        return lam_s

    def _res_and_jac(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lam_s = _unpack(p)
        V = np.exp(1j * np.outer(tau, lam_s))
        b_s, _, _, _ = np.linalg.lstsq(V, y_arr, rcond=None)
        r_c = V @ b_s - y_arr
        res = np.empty(2 * r_c.size, dtype=float)
        res[0::2] = r_c.real
        res[1::2] = r_c.imag

        n_f = free_idx.size
        J = np.empty((2 * r_c.size, 2 * n_f), dtype=float)
        Q_mat, _ = np.linalg.qr(V, mode="reduced")
        for k_pos, j_col in enumerate(free_idx):
            dphi_j = (1j * tau) * V[:, j_col]
            d_re = dphi_j * b_s[j_col]
            d_re = d_re - Q_mat @ (Q_mat.conj().T @ d_re)
            d_im = 1j * d_re
            J[0::2, k_pos] = d_re.real
            J[1::2, k_pos] = d_re.imag
            J[0::2, n_f + k_pos] = d_im.real
            J[1::2, n_f + k_pos] = d_im.imag
        return res, J

    if free_idx.size > 0:
        p0 = np.concatenate([lam_s_init[free_idx].real, lam_s_init[free_idx].imag])
        sol = least_squares(
            lambda p: _res_and_jac(p)[0],
            p0,
            jac=lambda p: _res_and_jac(p)[1],
            method="lm",
            ftol=1.0e-14,
            xtol=1.0e-14,
            gtol=1.0e-14,
            max_nfev=400,
        )
        lam_s_opt = _unpack(sol.x)
    else:
        lam_s_opt = lam_s_init

    V_opt = np.exp(1j * np.outer(tau, lam_s_opt))
    b_scaled, _, _, _ = np.linalg.lstsq(V_opt, y_arr, rcond=None)
    y_fit = V_opt @ b_scaled

    lam_full = lam_s_opt / span
    b_full = b_scaled * np.exp(-1j * lam_full * t0)
    y_norm = float(np.linalg.norm(y_arr))
    rel_res = float(np.linalg.norm(y_arr - y_fit) / max(y_norm, 1.0e-300))
    return lam_full, b_full, rel_res


# ---------------------------------------------------------------------------
# A6: Closed-form lattice prediction functions
# ---------------------------------------------------------------------------


def lattice_D(
    mat: KerrMaterial,
    w: np.ndarray | complex,
    K: np.ndarray | float,
    dt: float,
    dz: float,
) -> np.ndarray | complex:
    """
    Evaluate the linear 1D FIT lattice dispersion operator ``D(w, K)``.

    Computes::

        D(w, K) = c^2 * Q(K)^2 - W(w)^2 * eps_d(w),

    which is even in both ``w`` and ``K`` for a lossless host.

    Parameters
    ----------
    mat : KerrMaterial
        Material carrying ``eps_inf`` and optional Lorentz poles.
    w : ndarray, float, or complex
        Angular frequency ``w`` [rad/s].
    K : ndarray or float
        Spatial wavenumber ``K`` [rad/m].
    dt : float
        Time step ``dt`` [s].
    dz : float
        Grid spacing ``dz`` [m].

    Returns
    -------
    ndarray or complex
        Dispersion operator value ``D(w, K)`` [1/s^2].
    """
    Q = lattice_Q(K, dz)
    W = lattice_W(w, dt)
    eps_d = eps_d_complex(mat, w, dt)
    return (c**2) * (Q**2) - (W**2) * eps_d


def branch_frequencies(
    mat: KerrMaterial,
    K: float,
    dt: float,
    dz: float,
) -> list[float]:
    """
    Compute all positive real roots ``w > 0`` of the linear dispersion ``D(w, K) = 0``.

    Returns one root without the Lorentz host, or two roots ``[w_lower, w_upper]``
    satisfying ``w_lower < omega_p < w_upper`` with the lossless single-pole host.

    Parameters
    ----------
    mat : KerrMaterial
        Material carrying ``eps_inf`` and optional lossless Lorentz pole.
    K : float
        Spatial wavenumber ``K`` [rad/m].
    dt : float
        Time step ``dt`` [s].
    dz : float
        Grid spacing ``dz`` [m].

    Returns
    -------
    list of float
        Sorted positive real branch angular frequencies [rad/s].
    """
    dt_f = float(dt)
    dz_f = float(dz)
    K_abs = abs(float(K))
    w_max = (np.pi - 1.0e-7) / dt_f

    if not mat.poles:
        if K_abs == 0.0:
            return [0.0]
        arg = (
            c
            * abs(float(lattice_Q(K_abs, dz_f)))
            * dt_f
            / (2.0 * np.sqrt(float(mat.eps_inf)))
        )
        if arg >= 1.0:
            raise ValueError(
                f"Wavenumber K={K_abs:.3e} rad/m exceeds non-dispersive Nyquist limit."
            )
        return [float((2.0 / dt_f) * np.arcsin(arg))]

    pole = mat.poles[0]
    wp = float(pole.omega_0)
    delta_eps = float(pole.delta_eps)
    eps_inf = float(mat.eps_inf)
    w_cut_cont = wp * np.sqrt(1.0 + delta_eps / eps_inf)
    w_cut = float(
        (2.0 / dt_f) * np.arcsin(np.clip(0.5 * w_cut_cont * dt_f, 0.0, 1.0 - 1.0e-15))
    )
    if K_abs == 0.0:
        return [w_cut]

    def _disp_real(w_val: float) -> float:
        return float(np.real(lattice_D(mat, w_val, K_abs, dt_f, dz_f)))

    w_pole_lat = float(
        (2.0 / dt_f) * np.arcsin(np.clip(0.5 * wp * dt_f, 0.0, 1.0 - 1.0e-15))
    )
    w_lower = brentq(
        _disp_real,
        1.0e-7 * w_pole_lat,
        w_pole_lat * (1.0 - 1.0e-9),
        xtol=1.0e-14,
        rtol=1.0e-14,
    )
    w_upper = brentq(
        _disp_real,
        w_cut * (1.0 + 1.0e-9),
        w_max,
        xtol=1.0e-14,
        rtol=1.0e-14,
    )
    return [float(w_lower), float(w_upper)]


def thg_locked_pred(
    mat: KerrMaterial,
    w1: float,
    K: float,
    A_c: complex,
    dt: float,
    dz: float,
    *,
    ref: str = "exact",
) -> complex:
    """
    Closed-form complex amplitude ``E3_pred`` of the locked third harmonic at ``(3*w1, 3*K)``.

    Evaluates::

        p3 = chi3 * [(1 - f_R) + f_R * H_d(2*w1)] * A_c^3 / 4,
        D_xpm(3*w1, 3*K) = c^2 * Q(3*K)^2 - W(3*w1)^2 * [
            eps_d(3*w1) + (3/2) * chi3 * (1 - f_R) * |A_c|^2
        ],
        E3_pred = W(3*w1)^2 * p3 / D_xpm(3*w1, 3*K),

    along with the deliberately wrong comparison references ``'lagged'``,
    ``'continuous'``, ``'fwd_only'``, and ``'eps_inf_norm'``.

    Parameters
    ----------
    mat : KerrMaterial
        Kerr material.
    w1 : float
        Fundamental angular frequency ``w1`` [rad/s].
    K : float
        Fundamental spatial wavenumber ``K`` [rad/m].
    A_c : complex or float
        Measured complex fundamental amplitude ``A_c`` [V/m] in the half convention.
    dt : float
        Time step ``dt`` [s].
    dz : float
        Grid spacing ``dz`` [m].
    ref : {'exact', 'lagged', 'continuous', 'fwd_only', 'eps_inf_norm'}, optional
        Reference formula selector. Default ``'exact'``.

    Returns
    -------
    complex
        Predicted locked third-harmonic complex amplitude ``E3`` [V/m].
    """
    if ref not in THG_REFS:
        raise ValueError(f"Unknown thg ref={ref!r}; expected one of {THG_REFS}.")

    w1_f = float(w1)
    K_f = float(K)
    dt_f = float(dt)
    dz_f = float(dz)
    A_comp = complex(A_c)
    A_abs2 = float(np.abs(A_comp) ** 2)
    chi3 = float(mat.chi3)
    f_R = float(mat.f_R)

    H2 = H_d_complex(mat, 2.0 * w1_f, dt_f)
    p3 = chi3 * ((1.0 - f_R) + f_R * H2) * (A_comp**3) / 4.0
    if ref == "eps_inf_norm":
        p3 = p3 * float(mat.eps_inf)

    w3 = 3.0 * w1_f
    K3 = 3.0 * K_f
    xpm_shift = 1.5 * chi3 * (1.0 - f_R) * A_abs2

    if ref == "continuous":
        eps_cont_3 = float(
            np.real(np.asarray(mat.epsilon_linear(w3 / (2.0 * np.pi)), dtype=complex))
        )
        D_cont = (c**2) * (K3**2) - (w3**2) * (eps_cont_3 + xpm_shift)
        return complex((w3**2) * p3 / D_cont)

    if ref == "fwd_only":
        omega_p = float(mat.poles[0].omega_0) if mat.poles else 0.0
        k3_arr, pb = r.solve_discrete_k_grid(mat, w3, dz_f, dt_f, omega_p=omega_p)
        if not np.all(pb) or float(k3_arr[0]) <= 0.0:
            raise ValueError(f"3*w1={w3:.3e} rad/s lies outside discrete passband.")
        k3 = float(k3_arr[0])
        return complex(((w3**2) / (2.0 * k3 * (c**2))) * p3 / (K3 - k3))

    W3_sq = float(lattice_W(w3, dt_f) ** 2)
    Q3_sq = float(lattice_Q(K3, dz_f) ** 2)
    eps_d3 = float(np.real(eps_d_complex(mat, w3, dt_f)))
    D_xpm = (c**2) * Q3_sq - W3_sq * (eps_d3 + xpm_shift)
    e3_exact = complex(W3_sq * p3 / D_xpm)

    if ref == "lagged":
        return complex(e3_exact * np.exp(-1j * w3 * dt_f))
    return e3_exact


def _spm_p1_over_A(
    mat: KerrMaterial,
    w: float,
    K: float,
    A: float,
    dt: float,
    dz: float,
    ref: str,
) -> float:
    """Evaluate ``Re(p1(w) / A)`` for :func:`spm_root`."""
    chi3 = float(mat.chi3)
    f_R = float(mat.f_R)
    A_f = float(A)
    A2 = A_f * A_f

    H2 = H_d_complex(mat, 2.0 * w, dt)
    H2m = H_d_complex(mat, -2.0 * w, dt)
    p3 = chi3 * ((1.0 - f_R) + f_R * H2) * (A_f**3) / 4.0

    w3 = 3.0 * w
    K3 = 3.0 * K
    W3_sq = float(lattice_W(w3, dt) ** 2)
    Q3_sq = float(lattice_Q(K3, dz) ** 2)
    eps_d3 = float(np.real(eps_d_complex(mat, w3, dt)))
    D_xpm = (c**2) * Q3_sq - W3_sq * (eps_d3 + 1.5 * chi3 * (1.0 - f_R) * A2)
    E3 = W3_sq * p3 / D_xpm

    inst_coeff = 1.0 if ref == "no_three_quarters" else 0.75
    p1_inst = chi3 * (1.0 - f_R) * inst_coeff * ((A_f**3) + A2 * E3)

    if ref == "raman_weight_1":
        p1_ram = chi3 * f_R * 0.75 * (A_f**3)
    else:
        p1_ram = (
            chi3
            * f_R
            * ((A_f**3) * (0.5 + 0.25 * H2) + A2 * E3 * (0.5 * H2 + 0.25 * H2m))
        )

    p1 = p1_inst + p1_ram
    if ref == "eps_inf_norm":
        p1 = p1 * float(mat.eps_inf)
    return float(np.real(p1 / A_f))


def spm_root(
    mat: KerrMaterial,
    K: float,
    A: float,
    dt: float,
    dz: float,
    *,
    ref: str = "exact",
) -> float:
    """
    Solve the nonlinear SPM dispersion relation at fixed ``K`` and real amplitude ``A``.

    For ``ref='exact'`` (and mutation refs ``'raman_weight_1'``,
    ``'no_three_quarters'``, ``'eps_inf_norm'``), finds the real root ``w`` near
    the linear upper-branch root ``w_lin`` of::

        F_ex(w) = c^2 * Q(K)^2 - W(w)^2 * [eps_d(w) + Re(p1(w) / A)] = 0.

    For the unidirectional forward-model references ``'yee_fwd'`` and
    ``'cont_fwd'``, solves::

        K - k_d(w) - G(w) * Re(p1(w) / A) = 0,

    with ``G_yee(w) = W(w)^2 / (c^2 * (2/dz) * sin(k_d(w) * dz))`` and
    ``G_cont(w) = w^2 / (2 * k_d(w) * c^2)``.

    Parameters
    ----------
    mat : KerrMaterial
        Kerr material.
    K : float
        Spatial wavenumber ``K`` [rad/m].
    A : float
        Real fundamental wave amplitude ``A`` [V/m].
    dt : float
        Time step ``dt`` [s].
    dz : float
        Grid spacing ``dz`` [m].
    ref : {'exact', 'yee_fwd', 'cont_fwd', 'raman_weight_1', 'no_three_quarters', 'eps_inf_norm'}, optional
        Dispersion relation variant. Default ``'exact'``.

    Returns
    -------
    float
        Nonlinear angular frequency root ``w`` [rad/s].
    """
    if ref not in SPM_REFS:
        raise ValueError(f"Unknown spm ref={ref!r}; expected one of {SPM_REFS}.")

    K_f = float(K)
    A_f = float(A)
    dt_f = float(dt)
    dz_f = float(dz)
    w_lin = branch_frequencies(mat, K_f, dt_f, dz_f)[-1]
    if A_f == 0.0:
        return w_lin

    omega_p = float(mat.poles[0].omega_0) if mat.poles else 0.0

    def _residual(w_val: float) -> float:
        p1_over_a = _spm_p1_over_A(mat, w_val, K_f, A_f, dt_f, dz_f, ref)
        if ref in ("yee_fwd", "cont_fwd"):
            k_arr, pb = r.solve_discrete_k_grid(mat, w_val, dz_f, dt_f, omega_p=omega_p)
            if not np.all(pb) or float(k_arr[0]) <= 0.0:
                raise ValueError(
                    f"Frequency w={w_val:.3e} rad/s fell outside passband."
                )
            kd = float(k_arr[0])
            if ref == "yee_fwd":
                W_sq = float(lattice_W(w_val, dt_f) ** 2)
                G_val = W_sq / ((c**2) * (2.0 / dz_f) * np.sin(kd * dz_f))
            else:
                G_val = (w_val**2) / (2.0 * kd * (c**2))
            return float(K_f - kd - G_val * p1_over_a)

        W_sq = float(lattice_W(w_val, dt_f) ** 2)
        Q_sq = float(lattice_Q(K_f, dz_f) ** 2)
        eps_d = float(np.real(eps_d_complex(mat, w_val, dt_f)))
        return float((c**2) * Q_sq - W_sq * (eps_d + p1_over_a))

    w_lo = 0.85 * w_lin
    w_hi = min(1.05 * w_lin, 0.99 * (np.pi / dt_f))
    return float(brentq(_residual, w_lo, w_hi, xtol=1.0e-14, rtol=1.0e-14))


def raman_pump_frequency_pred(
    mat: KerrMaterial,
    K_p: float,
    A_p: float,
    dt: float,
    dz: float,
) -> float:
    """
    Solve ``c^2 * Q(K_p)^2 - W(w)^2 * [eps_d(w) + Re(chi3 * A_p^2 * (1/2 + H_d(2*w)/4))] = 0``.

    Parameters
    ----------
    mat : KerrMaterial
        Raman-only (``f_R = 1``) Kerr material.
    K_p : float
        Pump wavenumber ``K_p`` [rad/m].
    A_p : float
        Real pump amplitude ``A_p`` [V/m].
    dt : float
        Time step ``dt`` [s].
    dz : float
        Grid spacing ``dz`` [m].

    Returns
    -------
    float
        Predicted nonlinear pump angular frequency ``w_p`` [rad/s].
    """
    K_f = float(K_p)
    dt_f = float(dt)
    dz_f = float(dz)
    X = float(mat.chi3) * (float(A_p) ** 2)
    w_lin = branch_frequencies(mat, K_f, dt_f, dz_f)[-1]
    Q_sq = float(lattice_Q(K_f, dz_f) ** 2)

    def _res(w_val: float) -> float:
        W_sq = float(lattice_W(w_val, dt_f) ** 2)
        eps_d = float(np.real(eps_d_complex(mat, w_val, dt_f)))
        H2 = H_d_complex(mat, 2.0 * w_val, dt_f)
        nl_term = X * float(np.real(0.5 + 0.25 * H2))
        return float((c**2) * Q_sq - W_sq * (eps_d + nl_term))

    return float(brentq(_res, 0.85 * w_lin, 1.05 * w_lin, xtol=1.0e-14, rtol=1.0e-14))


def raman_probe_roots(
    mat: KerrMaterial,
    K_p: float,
    w_p: float,
    A_p: float,
    q_kappa: float,
    dt: float,
    dz: float,
    *,
    ref: str = "exact",
) -> dict[str, complex | float]:
    """
    Solve the linearised coupled Stokes/anti-Stokes Raman lattice dispersion relation.

    For perturbations ``A_s * exp(i*(theta_p - phi)) + B * exp(i*(-theta_p - phi))``
    with ``phi = Omega * t - q*kappa * z``, ``K_s = K_p - q*kappa``, and
    ``K_a = K_p + q*kappa``, solves ``det(Omega) = 0`` for the coupled 2x2 system::

        D(w_p - Omega, K_s) * A_s = W(w_p - Omega)^2 * p_s,
        D(-w_p - Omega, -K_a) * B = W(-w_p - Omega)^2 * p_b,

    by complex Newton iteration starting from the linear Stokes root
    ``Omega_lin_s = w_p - w_lin(K_s)``. Also computes the uncoupled Stokes-only
    root and the anti-Stokes-like root started from ``w_lin(K_a) - w_p``.

    Parameters
    ----------
    mat : KerrMaterial
        Raman-only (``f_R = 1``) Kerr material.
    K_p : float
        Pump wavenumber ``K_p`` [rad/m].
    w_p : float
        Pump angular frequency ``w_p`` [rad/s].
    A_p : float
        Pump real amplitude ``A_p`` [V/m].
    q_kappa : float
        Probe wavenumber offset ``q * kappa`` [rad/m].
    dt : float
        Time step ``dt`` [s].
    dz : float
        Grid spacing ``dz`` [m].
    ref : {'exact', 'conj_H', 'continuous_H', 'stokes_only'}, optional
        Reference model selector. Default ``'exact'``.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``'Omega_pred'`` : complex, Stokes-like root ``Omega`` [rad/s]
        - ``'Omega_stokes_only'`` : complex, uncoupled Stokes-only root [rad/s]
        - ``'Omega_anti_stokes'`` : complex, anti-Stokes-like root [rad/s]
        - ``'Omega_lin_s'`` : float, linear Stokes frequency offset ``w_p - w_lin(K_s)`` [rad/s]
        - ``'Omega_lin_a'`` : float, linear anti-Stokes offset ``w_lin(K_a) - w_p`` [rad/s]
    """
    if ref not in RAMAN_PROBE_REFS:
        raise ValueError(
            f"Unknown raman_probe ref={ref!r}; expected one of {RAMAN_PROBE_REFS}."
        )

    K_p_f = float(K_p)
    w_p_f = float(w_p)
    qk_f = float(q_kappa)
    dt_f = float(dt)
    dz_f = float(dz)

    K_s = K_p_f - qk_f
    K_a = K_p_f + qk_f
    w_lin_s = branch_frequencies(mat, K_s, dt_f, dz_f)[-1]
    w_lin_a = branch_frequencies(mat, K_a, dt_f, dz_f)[-1]
    om_lin_s = w_p_f - w_lin_s
    om_lin_a = w_lin_a - w_p_f

    X = float(mat.chi3) * (float(A_p) ** 2)
    h_ref = "exact" if ref == "stokes_only" else ref
    H2 = H_d_complex(mat, 2.0 * w_p_f, dt_f, ref=h_ref)
    H2m = H_d_complex(mat, -2.0 * w_p_f, dt_f, ref=h_ref)

    def _det_val(om: complex, *, coupled: bool) -> complex:
        om_c = complex(om)
        ws = w_p_f - om_c
        wb = -w_p_f - om_c
        Ds = lattice_D(mat, ws, K_s, dt_f, dz_f)
        Ws2 = lattice_W(ws, dt_f) ** 2
        H = H_d_complex(mat, -om_c, dt_f, ref=h_ref)
        Hs = H_d_complex(mat, 2.0 * w_p_f - om_c, dt_f, ref=h_ref)
        m11 = Ds - Ws2 * X * (0.5 * H + 0.5 * Hs + 0.5)
        if not coupled:
            return complex(m11)
        Db = lattice_D(mat, wb, -K_a, dt_f, dz_f)
        Wb2 = lattice_W(wb, dt_f) ** 2
        Hb = H_d_complex(mat, -2.0 * w_p_f - om_c, dt_f, ref=h_ref)
        m22 = Db - Wb2 * X * (0.5 * H + 0.5 * Hb + 0.5)
        m12 = -Ws2 * X * (0.5 * H + 0.25 * H2)
        m21 = -Wb2 * X * (0.5 * H + 0.25 * H2m)
        return complex(m11 * m22 - m12 * m21)

    def _newton_solve(om0: complex, *, coupled: bool) -> complex:
        om = complex(om0)
        for _ in range(40):
            f0 = _det_val(om, coupled=coupled)
            step_h = max(abs(om) * 1.0e-7, 1.0e6)
            df = (
                _det_val(om + step_h, coupled=coupled)
                - _det_val(om - step_h, coupled=coupled)
            ) / (2.0 * step_h)
            if abs(df) < 1.0e-60:
                break
            delta = f0 / df
            om -= delta
            if abs(delta) < 1.0e-13 * max(abs(om), 1.0):
                break
        return complex(om)

    om_stokes_only = _newton_solve(om_lin_s, coupled=False)
    om_coupled = _newton_solve(om_lin_s, coupled=True)
    om_anti = _newton_solve(om_lin_a, coupled=True)
    om_pred = om_stokes_only if ref == "stokes_only" else om_coupled

    return {
        "Omega_pred": om_pred,
        "Omega_stokes_only": om_stokes_only,
        "Omega_anti_stokes": om_anti,
        "Omega_lin_s": float(om_lin_s),
        "Omega_lin_a": float(om_lin_a),
    }


def raman_S_beat_pred(
    mat: KerrMaterial,
    Omega: complex,
    A_p: complex,
    A_s: complex,
    B: complex,
    dt: float,
    *,
    ref: str = "exact",
) -> complex:
    """
    Predict the ``exp(-i * phi)`` Raman state beat amplitude ``H_d(-Omega) * (A_p/2) * (A_s + B)``.

    Parameters
    ----------
    mat : KerrMaterial
        Kerr material carrying Raman parameters ``tau_1``, ``tau_2``.
    Omega : complex
        Complex Stokes frequency shift ``Omega`` [rad/s].
    A_p : float or complex
        Pump amplitude ``A_p`` [V/m].
    A_s : complex
        Fitted Stokes perturbation amplitude ``A_s`` [V/m] (phase-referenced to pump).
    B : complex
        Fitted conjugate anti-Stokes perturbation amplitude ``B`` [V/m]
        (phase-referenced to pump).
    dt : float
        Time step ``dt`` [s].
    ref : {'exact', 'S_lagged'}, optional
        Reference selector:
        - ``'exact'``: ``H_d(-Omega) * (A_p / 2) * (A_s + B)``
        - ``'S_lagged'``: multiplied by ``exp(+1j * Omega * dt)`` (S driven one step late).

    Returns
    -------
    complex
        Predicted complex tone amplitude of the spatial mode ``q*kappa`` of ``S``
        at frequency ``-Omega`` [V^2/m^2].
    """
    if ref not in RAMAN_S_REFS:
        raise ValueError(
            f"Unknown raman_S_beat ref={ref!r}; expected one of {RAMAN_S_REFS}."
        )
    om_c = complex(Omega)
    dt_f = float(dt)
    H_val = H_d_complex(mat, -om_c, dt_f, ref="exact")
    s_exact = complex(H_val * (0.5 * float(np.abs(A_p))) * (complex(A_s) + complex(B)))
    if ref == "S_lagged":
        return complex(s_exact * np.exp(1j * om_c * dt_f))
    return s_exact


# ---------------------------------------------------------------------------
# A7: Test drivers returning JSON-serialisable dicts
# ---------------------------------------------------------------------------


def _c_to_pair(val: complex) -> list[float]:
    """Serialize a complex scalar as ``[real, imag]``."""
    v = complex(val)
    return [float(v.real), float(v.imag)]


def _medium_wavelength_w0(params: dict, mat: KerrMaterial) -> float:
    """Compute the upper-branch medium wavelength ``lambda_med`` [m] at ``w0``."""
    dz = float(params.get("dz_m", params.get("dx_m")))
    dt = float(params["dt_s"])
    w0 = float(params["omega0_rad_s"])
    if mat.poles:
        omega_p = float(mat.poles[0].omega_0)
        k0_arr, pb = r.solve_discrete_k_grid(mat, w0, dz, dt, omega_p=omega_p)
        if not np.all(pb) or float(k0_arr[0]) <= 0.0:
            raise RuntimeError("Carrier frequency w0 lies outside discrete passband.")
        k0_d = float(k0_arr[0])
    else:
        sin_w = np.sin(0.5 * w0 * dt)
        arg = np.sqrt(float(mat.eps_inf)) * sin_w * dz / (c * dt)
        k0_d = float((2.0 / dz) * np.arcsin(arg))
    return float(2.0 * np.pi / k0_d)


def compute_chi3A2_soliton(params: dict) -> float:
    """
    Compute ``chi3A2_soliton = (8/3) * n0 * n2 * I0`` [-] from ``params``.

    Parameters
    ----------
    params : dict
        Derived simulation parameters dictionary.

    Returns
    -------
    float
        Dimensionless Kerr strength ``chi3 * A^2`` at the ``N = 1`` soliton peak [-].
    """
    n0 = float(params["n_f0"])
    chi3 = float(params["chi3_m2_v2"])
    n2 = float(params.get("n2_m2_w") or chi3_to_n2(chi3, n0=n0))
    I0 = float(params["I0_w_m2"])
    return float((8.0 / 3.0) * n0 * n2 * I0)


def run_thg(
    params: dict,
    *,
    host: bool,
    chi3A2: float,
    m: int = 4,
    Nz: int | None = None,
    n_steps: int | None = None,
) -> dict:
    """
    Run the (T1) third-harmonic generation lattice check on ``SolverFIT3D``.

    Launches a single forward mode at harmonic ``m`` (with ``f_R = 0`` and
    amplitude ``A = sqrt(chi3A2 / chi3)``), records ``c_m(t)`` and ``c_{3m}(t)``
    every step, fits ``c_m`` with free branch tones to extract ``(w1, A_c)``,
    fits ``c_{3m}`` with fixed driven tones ``{3*w1, w1, -w1, -3*w1}`` and free
    homogeneous tones at ``+-branch_frequencies(3*K)``, and compares the locked
    harmonic ``E3_meas = 2 * b(3*w1)`` against all references in :data:`THG_REFS`.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from
        :func:`run_periodic_soliton.compute_derived_parameters`.
    host : bool
        Whether to include the dispersive Lorentz host pole.
    chi3A2 : float
        Dimensionless drive strength ``chi3 * A^2`` [-].
    m : int, optional
        Fundamental spatial mode index [-]. Default ``4``.
    Nz : int or None, optional
        Longitudinal cell count [-]. Defaults to ``round(m * lambda_med / dz)``.
    n_steps : int or None, optional
        Number of solver steps [-]. Defaults to ``round(300 fs / dt)``.

    Returns
    -------
    dict
        JSON-serialisable dictionary of measured and predicted THG quantities.
    """
    t_start = time.perf_counter()
    dz = float(params.get("dz_m", params.get("dx_m")))
    dt = float(params["dt_s"])
    mat = make_material(params, host=host, f_R=0.0)
    lam_med = _medium_wavelength_w0(params, mat)

    m_int = int(m)
    Nz_val = round(m_int * lam_med / dz) if Nz is None else int(Nz)
    n_steps_val = round(300.0e-15 / dt) if n_steps is None else int(n_steps)

    solver, info = build_periodic_solver(params, Nz_val, mat, n_steps=n_steps_val)
    L = float(info["L"])
    K = 2.0 * np.pi * m_int / L
    branches_1 = branch_frequencies(mat, K, dt, dz)
    w_u = branches_1[-1]

    A_launch = float(np.sqrt(float(chi3A2) / float(mat.chi3)))
    launch_modes(solver, info, mat, [(m_int, w_u, complex(A_launch))], raman="steady")
    t_rec, c_E = run_record(solver, info, n_steps_val, [m_int, 3 * m_int])

    if host:
        w_l = branches_1[0]
        lam0_1 = [w_u, -w_u, w_l, -w_l]
    else:
        lam0_1 = [w_u, -w_u]

    lam_1, b_1, res_1 = fit_tones(t_rec, c_E[0], lam0_1)
    w1_meas = float(np.real(lam_1[0]))
    A_c = complex(2.0 * b_1[0])
    A_meas = float(np.abs(A_c))

    branches_3 = branch_frequencies(mat, 3.0 * K, dt, dz)
    free_3: list[float] = []
    for w_b in reversed(branches_3):
        free_3.extend([w_b, -w_b])
    lam0_3 = [3.0 * w1_meas, w1_meas, -w1_meas, -3.0 * w1_meas, *free_3]
    _lam_3, b_3, res_3 = fit_tones(t_rec, c_E[1], lam0_3, fixed=[0, 1, 2, 3])
    E3_meas = complex(2.0 * b_3[0])

    E3_pred_complex: dict[str, complex] = {}
    rel_err: dict[str, float] = {}
    for ref in THG_REFS:
        if ref == "fwd_only" and not host:
            continue
        pred = thg_locked_pred(mat, w1_meas, K, A_c, dt, dz, ref=ref)
        E3_pred_complex[ref] = pred
        rel_err[ref] = float(np.abs(E3_meas / pred - 1.0))

    W3_sq = float(lattice_W(3.0 * w1_meas, dt) ** 2)
    Q3_sq = float(lattice_Q(3.0 * K, dz) ** 2)
    eps_d3 = float(np.real(eps_d_complex(mat, 3.0 * w1_meas, dt)))
    D_xpm = float(
        (c**2) * Q3_sq - W3_sq * (eps_d3 + 1.5 * float(mat.chi3) * (A_meas**2))
    )

    k3_val: float | None = None
    ratio_fwd: float | None = None
    if host:
        omega_p = float(mat.poles[0].omega_0)
        k3_arr, _ = r.solve_discrete_k_grid(mat, 3.0 * w1_meas, dz, dt, omega_p=omega_p)
        k3_val = float(k3_arr[0])
        ratio_fwd = float(np.abs(E3_meas) / np.abs(E3_pred_complex["fwd_only"]))

    return {
        "test": "thg",
        "host": bool(host),
        "chi3A2": float(chi3A2),
        "m": m_int,
        "Nz": Nz_val,
        "n_steps": n_steps_val,
        "K_rad_m": float(K),
        "w_lin_rad_s": float(w_u),
        "w1_rad_s": w1_meas,
        "A_launch_v_m": A_launch,
        "A_v_m": A_meas,
        "A_c_v_m": _c_to_pair(A_c),
        "D_xpm_s2": D_xpm,
        "k3_rad_m": k3_val,
        "E3_meas_v_m": _c_to_pair(E3_meas),
        "E3_pred_v_m": {k: _c_to_pair(v) for k, v in E3_pred_complex.items()},
        "rel_err": rel_err,
        "abs_E3_meas_over_fwd_only": ratio_fwd,
        "fit_residuals": {
            "fundamental": float(res_1),
            "third_harmonic": float(res_3),
        },
        "elapsed_s": float(time.perf_counter() - t_start),
    }


def run_spm(
    params: dict,
    *,
    host: bool,
    f_R: float,
    chi3A2: float,
    m: int = 4,
    Nz: int | None = None,
    n_steps: int | None = None,
) -> dict:
    """
    Run the (T2) fundamental SPM frequency shift lattice check on ``SolverFIT3D``.

    Launches a single forward mode at harmonic ``m`` with ``raman='steady'``,
    steps the solver for ``n_steps`` (default ``round(600 fs / dt)``), discards
    the first ``100 fs`` (or ``min(100 fs, 0.4 * T_total)`` for very short runs),
    fits ``c_m(t)`` to extract ``w_meas`` and ``A_meas = |2 * b(+)|``, and
    compares ``shift_meas = w_meas - w_lin`` against :func:`spm_root` across
    all references in :data:`SPM_REFS`.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from
        :func:`run_periodic_soliton.compute_derived_parameters`.
    host : bool
        Whether to include the dispersive Lorentz host pole.
    f_R : float
        Delayed Raman fraction in ``[0, 1]`` [-].
    chi3A2 : float
        Dimensionless Kerr strength ``chi3 * A^2`` [-].
    m : int, optional
        Fundamental spatial mode index [-]. Default ``4``.
    Nz : int or None, optional
        Longitudinal cell count [-]. Defaults to ``round(m * lambda_med / dz)``.
    n_steps : int or None, optional
        Number of solver steps [-]. Defaults to ``round(600 fs / dt)``.

    Returns
    -------
    dict
        JSON-serialisable dictionary of measured and predicted SPM frequency shifts.
    """
    t_start = time.perf_counter()
    dz = float(params.get("dz_m", params.get("dx_m")))
    dt = float(params["dt_s"])
    mat = make_material(params, host=host, f_R=f_R)
    lam_med = _medium_wavelength_w0(params, mat)

    m_int = int(m)
    Nz_val = round(m_int * lam_med / dz) if Nz is None else int(Nz)
    n_steps_val = round(600.0e-15 / dt) if n_steps is None else int(n_steps)

    solver, info = build_periodic_solver(params, Nz_val, mat, n_steps=n_steps_val)
    L = float(info["L"])
    K = 2.0 * np.pi * m_int / L
    branches = branch_frequencies(mat, K, dt, dz)
    w_lin = branches[-1]

    A_launch = float(np.sqrt(float(chi3A2) / float(mat.chi3)))
    launch_modes(solver, info, mat, [(m_int, w_lin, complex(A_launch))], raman="steady")
    t_rec, c_E = run_record(solver, info, n_steps_val, [m_int])

    t_discard = min(100.0e-15, 0.5 * float(t_rec[-1]))
    i0 = round(t_discard / dt)
    t_fit = t_rec[i0:]
    y_fit = c_E[0, i0:]

    if host:
        w_l = branches[0]
        lam0 = [w_lin, -w_lin, w_l, -w_l]
    else:
        lam0 = [w_lin, -w_lin]

    lam_1, b_1, res_1 = fit_tones(t_fit, y_fit, lam0)
    w_meas = float(np.real(lam_1[0]))
    A_meas = float(np.abs(2.0 * b_1[0]))

    roots_pred: dict[str, float] = {}
    shifts_pred: dict[str, float] = {}
    for ref in SPM_REFS:
        w_r = spm_root(mat, K, A_meas, dt, dz, ref=ref)
        roots_pred[ref] = w_r
        shifts_pred[ref] = float(w_r - w_lin)

    w_ex = roots_pred["exact"]
    w_yee = roots_pred["yee_fwd"]
    w_cont = roots_pred["cont_fwd"]
    shift_meas = float(w_meas - w_lin)
    shift_ex = shifts_pred["exact"]
    shift_yee = shifts_pred["yee_fwd"]
    shift_cont = shifts_pred["cont_fwd"]

    rel_err_refs = {
        ref: float(abs(shift_meas / shifts_pred[ref] - 1.0)) for ref in SPM_REFS
    }

    H2_lin = H_d_complex(mat, 2.0 * w_lin, dt)
    gamma_ratio_pred = float(
        1.0 - float(f_R) / 3.0 + (float(f_R) / 3.0) * float(np.real(H2_lin))
    )

    return {
        "test": "spm",
        "host": bool(host),
        "f_R": float(f_R),
        "chi3A2": float(chi3A2),
        "m": m_int,
        "Nz": Nz_val,
        "n_steps": n_steps_val,
        "K_rad_m": float(K),
        "A_launch_v_m": A_launch,
        "A_meas_v_m": A_meas,
        "w_lin_rad_s": float(w_lin),
        "w_meas_rad_s": w_meas,
        "w_ex_rad_s": w_ex,
        "w_yee_rad_s": w_yee,
        "w_cont_rad_s": w_cont,
        "roots_rad_s": roots_pred,
        "shift_meas_rad_s": shift_meas,
        "shift_ex_rad_s": shift_ex,
        "shift_yee_rad_s": shift_yee,
        "shift_cont_rad_s": shift_cont,
        "shift_meas_over_shift_ex_minus_1": float(shift_meas / shift_ex - 1.0),
        "shift_yee_over_shift_ex_minus_1": float(shift_yee / shift_ex - 1.0),
        "shift_cont_over_shift_ex_minus_1": float(shift_cont / shift_ex - 1.0),
        "rel_err": rel_err_refs,
        "gamma_ratio_pred": gamma_ratio_pred,
        "fit_residual": float(res_1),
        "elapsed_s": float(time.perf_counter() - t_start),
    }


def run_raman_probe(
    params: dict,
    *,
    chi3A2_pump: float,
    Q: int = 8,
    probe_rel: float = 1.0e-4,
    Nz: int | None = None,
    n_steps: int | None = None,
) -> dict:
    """
    Run the (T3) stimulated Raman probe gain and direct ``S``-beat check on ``SolverFIT3D``.

    With dispersive host on and ``f_R = 1``, sets ``m_p = 4 * Q`` (so ``m_p = 32``
    for ``Q = 8``, giving ``L ~ 32 um``, and ``m_p = 12`` for ``Q = 3`` so the probe
    offsets ``q * kappa`` span the Raman gain curve around ``Omega_R ~ 1 / tau_1``)
    unless ``Nz`` is explicitly provided, launches the pump at ``m_p`` together
    with weak Stokes probes at ``m_p - q`` (``q = 1..Q``) of amplitude
    ``probe_rel * A_p`` and zero anti-Stokes at ``m_p + q`` with ``raman='steady'``,
    records ``c`` at ``m_p``, ``m_p - q``, ``m_p + q`` and ``S`` modes at ``q``,
    and fits after ``300 fs`` to compare ``Omega_meas``, ``Im(Omega_meas)``, and
    the direct ``S``-beat amplitude against :func:`raman_probe_roots` and
    :func:`raman_S_beat_pred`.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from
        :func:`run_periodic_soliton.compute_derived_parameters`.
    chi3A2_pump : float
        Dimensionless pump strength ``chi3 * A_p^2`` [-].
    Q : int, optional
        Number of Stokes probe harmonics ``q = 1..Q`` [-]. Default ``8``.
    probe_rel : float, optional
        Relative initial Stokes probe amplitude ``|A_s(0)| / A_p`` [-].
        Default ``1e-4``.
    Nz : int or None, optional
        Optional longitudinal cell count [-]. When ``None``, defaults to
        ``round(m_p * lambda_med / dz)`` with ``m_p = 4 * Q`` (``m_p = 32`` for
        ``Q = 8``).
    n_steps : int or None, optional
        Number of solver steps [-]. Defaults to ``round(1.8 ps / dt)``.

    Returns
    -------
    dict
        JSON-serialisable dictionary of per-mode Raman gain and ``S``-beat results.
    """
    t_start = time.perf_counter()
    dz = float(params.get("dz_m", params.get("dx_m")))
    dt = float(params["dt_s"])
    mat = make_material(params, host=True, f_R=1.0)
    lam_med = _medium_wavelength_w0(params, mat)

    Q_int = int(Q)
    if Nz is None:
        m_p = 4 * Q_int
        Nz_val = round(m_p * lam_med / dz)
    else:
        Nz_val = int(Nz)
        m_p = max(Q_int + 1, round(Nz_val * dz / lam_med))

    n_steps_val = round(1.8e-12 / dt) if n_steps is None else int(n_steps)
    solver, info = build_periodic_solver(params, Nz_val, mat, n_steps=n_steps_val)
    L = float(info["L"])
    kappa = 2.0 * np.pi / L
    K_p = m_p * kappa

    w_l_p, w_u_p = branch_frequencies(mat, K_p, dt, dz)
    A_p_launch = float(np.sqrt(float(chi3A2_pump) / float(mat.chi3)))
    w_p_pred_launch = raman_pump_frequency_pred(mat, K_p, A_p_launch, dt, dz)

    modes_launch: list[tuple[int, float, complex]] = [(m_p, w_u_p, complex(A_p_launch))]
    for q in range(1, Q_int + 1):
        m_s = m_p - q
        w_s_lin = branch_frequencies(mat, m_s * kappa, dt, dz)[-1]
        modes_launch.append((m_s, w_s_lin, complex(float(probe_rel) * A_p_launch)))

    launch_modes(solver, info, mat, modes_launch, raman="steady")

    modes_E = (
        [m_p]
        + [m_p - q for q in range(1, Q_int + 1)]
        + [m_p + q for q in range(1, Q_int + 1)]
    )
    modes_S = list(range(1, Q_int + 1))
    t_rec, c_E, c_S = run_record(
        solver, info, n_steps_val, modes_E, record_S_modes=modes_S
    )

    t_discard = min(300.0e-15, 0.4 * float(t_rec[-1]))
    i0 = round(t_discard / dt)
    t_fit = t_rec[i0:]

    lam_p, b_p, res_p = fit_tones(t_fit, c_E[0, i0:], [w_u_p, -w_u_p, w_l_p, -w_l_p])
    w_p_meas = float(np.real(lam_p[0]))
    A_p_c = complex(2.0 * b_p[0])
    A_p_meas = float(np.abs(A_p_c))
    phi_p = float(np.angle(A_p_c))
    w_p_pred = raman_pump_frequency_pred(mat, K_p, A_p_meas, dt, dz)

    probes_out: dict[str, dict] = {}
    for q in range(1, Q_int + 1):
        q_kappa = q * kappa
        K_s = (m_p - q) * kappa
        K_a = (m_p + q) * kappa
        w_l_s, w_u_s = branch_frequencies(mat, K_s, dt, dz)
        w_l_a, w_u_a = branch_frequencies(mat, K_a, dt, dz)

        roots_by_ref = {
            ref: raman_probe_roots(
                mat, K_p, w_p_meas, A_p_meas, q_kappa, dt, dz, ref=ref
            )
            for ref in RAMAN_PROBE_REFS
        }
        om_s_ex = complex(roots_by_ref["exact"]["Omega_pred"])
        om_a_ex = complex(roots_by_ref["exact"]["Omega_anti_stokes"])
        om_lin_s = float(roots_by_ref["exact"]["Omega_lin_s"])
        om_lin_a = float(roots_by_ref["exact"]["Omega_lin_a"])

        c_ms = c_E[q, i0:]
        c_ma = c_E[Q_int + q, i0:]
        s_q = c_S[q - 1, i0:]

        lam0_s = [w_p_meas - om_s_ex, w_p_meas - om_a_ex, -w_u_s, w_l_s, -w_l_s]
        lam_s, b_s, res_s = fit_tones(t_fit, c_ms, lam0_s, fixed=[1])
        om_meas = complex(w_p_meas - lam_s[0])

        lam0_b = [-w_p_meas - om_meas, -w_p_meas - om_a_ex, w_u_a, -w_l_a, w_l_a]
        _, b_b, res_b = fit_tones(t_fit, np.conj(c_ma), lam0_b, fixed=[0, 1])

        lam0_sq = [
            -om_meas,
            -om_a_ex,
            np.conj(om_meas),
            np.conj(om_a_ex),
            -w_p_meas - w_u_s,
            -w_p_meas + w_l_s,
            -w_p_meas - w_l_s,
            w_p_meas + w_u_a,
            w_p_meas - w_l_a,
            w_p_meas + w_l_a,
        ]
        _, b_sq, res_sq = fit_tones(
            t_fit, np.conj(s_q), lam0_sq, fixed=list(range(len(lam0_sq)))
        )

        A_s_ref = complex(2.0 * b_s[0] * np.exp(-1j * phi_p))
        B_ref = complex(2.0 * b_b[0] * np.exp(+1j * phi_p))
        S_meas = complex(b_sq[0])

        S_pred = {
            s_ref: raman_S_beat_pred(
                mat, om_meas, A_p_meas, A_s_ref, B_ref, dt, ref=s_ref
            )
            for s_ref in RAMAN_S_REFS
        }
        S_rel_err = {
            s_ref: float(np.abs(S_meas / S_pred[s_ref] - 1.0)) for s_ref in RAMAN_S_REFS
        }

        rel_err_om = {
            ref: float(
                np.abs(
                    (om_meas - om_lin_s)
                    / (complex(roots_by_ref[ref]["Omega_pred"]) - om_lin_s)
                    - 1.0
                )
            )
            for ref in RAMAN_PROBE_REFS
        }

        probes_out[str(q)] = {
            "q": q,
            "q_kappa_rad_m": float(q_kappa),
            "Omega_lin_s_rad_s": om_lin_s,
            "Omega_lin_a_rad_s": om_lin_a,
            "Omega_meas_rad_s": _c_to_pair(om_meas),
            "Omega_pred_rad_s": {
                ref: _c_to_pair(complex(roots_by_ref[ref]["Omega_pred"]))
                for ref in RAMAN_PROBE_REFS
            },
            "Omega_stokes_only_rad_s": _c_to_pair(
                complex(roots_by_ref["exact"]["Omega_stokes_only"])
            ),
            "Omega_anti_stokes_rad_s": _c_to_pair(om_a_ex),
            "rel_err": rel_err_om,
            "growth_rate_meas_s1": float(om_meas.imag),
            "growth_rate_pred_s1": {
                ref: float(complex(roots_by_ref[ref]["Omega_pred"]).imag)
                for ref in RAMAN_PROBE_REFS
            },
            "A_s_fit_v_m": _c_to_pair(A_s_ref),
            "B_fit_v_m": _c_to_pair(B_ref),
            "S_beat_meas_v2_m2": _c_to_pair(S_meas),
            "S_beat_pred_v2_m2": {
                s_ref: _c_to_pair(S_pred[s_ref]) for s_ref in RAMAN_S_REFS
            },
            "S_beat_rel_err": S_rel_err,
            "fit_residuals": {
                "stokes": float(res_s),
                "anti_stokes": float(res_b),
                "S_mode": float(res_sq),
            },
        }

    return {
        "test": "raman",
        "chi3A2_pump": float(chi3A2_pump),
        "Q": Q_int,
        "probe_rel": float(probe_rel),
        "m_p": m_p,
        "Nz": Nz_val,
        "L_m": L,
        "n_steps": n_steps_val,
        "K_p_rad_m": float(K_p),
        "A_p_launch_v_m": A_p_launch,
        "A_p_meas_v_m": A_p_meas,
        "w_p_lin_rad_s": float(w_u_p),
        "w_p_pred_launch_rad_s": float(w_p_pred_launch),
        "w_p_pred_rad_s": float(w_p_pred),
        "w_p_meas_rad_s": w_p_meas,
        "w_p_shift_rel_err": float(abs((w_p_meas - w_u_p) / (w_p_pred - w_u_p) - 1.0)),
        "pump_fit_residual": float(res_p),
        "probes": probes_out,
        "elapsed_s": float(time.perf_counter() - t_start),
    }


# ---------------------------------------------------------------------------
# A8: CLI and parallel task runner
# ---------------------------------------------------------------------------


def _run_task(task: dict) -> tuple[str, dict]:
    """Worker entrypoint for a single configuration."""
    kind = task["kind"]
    params = task["params"]
    if kind == "thg":
        res = run_thg(
            params,
            host=task["host"],
            chi3A2=task["chi3A2"],
            n_steps=task.get("n_steps"),
        )
        return task["key"], res
    if kind == "spm":
        res = run_spm(
            params,
            host=task["host"],
            f_R=task["f_R"],
            chi3A2=task["chi3A2"],
            n_steps=task.get("n_steps"),
        )
        return task["key"], res
    if kind == "raman":
        res = run_raman_probe(
            params,
            chi3A2_pump=task["chi3A2_pump"],
            Q=task["Q"],
            n_steps=task.get("n_steps"),
        )
        return task["key"], res
    raise ValueError(f"Unknown task kind={kind!r}.")


def build_summary_table(results: dict[str, dict]) -> list[dict]:
    """
    Build a summary table (one row per configuration) and enrich SPM ``gamma_ratio_meas``.

    Parameters
    ----------
    results : dict of str to dict
        Mapping from configuration key to its result dictionary.

    Returns
    -------
    list of dict
        List of summary row dictionaries with key relative errors.
    """
    spm_small_fr0_shift: float | None = None
    for res in results.values():
        if (
            res.get("test") == "spm"
            and res.get("host")
            and res.get("f_R") == 0.0
            and abs(float(res.get("chi3A2", 0.0)) - 1.0e-4) < 1.0e-12
        ):
            spm_small_fr0_shift = float(res["shift_meas_rad_s"])
            break

    summary: list[dict] = []
    for key, res in results.items():
        kind = res["test"]
        if kind == "thg":
            row = {
                "config": key,
                "test": "thg",
                "host": res["host"],
                "chi3A2": res["chi3A2"],
                "rel_err_exact": res["rel_err"]["exact"],
                "rel_err_lagged": res["rel_err"]["lagged"],
                "rel_err_continuous": res["rel_err"]["continuous"],
                "rel_err_eps_inf_norm": res["rel_err"]["eps_inf_norm"],
                "rel_err_fwd_only": res["rel_err"].get("fwd_only"),
                "abs_E3_meas_over_fwd_only": res["abs_E3_meas_over_fwd_only"],
                "elapsed_s": res["elapsed_s"],
            }
            summary.append(row)
        elif kind == "spm":
            gamma_ratio_meas: float | None = None
            gamma_ratio_rel_err: float | None = None
            if (
                spm_small_fr0_shift is not None
                and res["host"]
                and abs(float(res["chi3A2"]) - 1.0e-4) < 1.0e-12
            ):
                gamma_ratio_meas = float(res["shift_meas_rad_s"] / spm_small_fr0_shift)
                gamma_ratio_rel_err = float(
                    abs(gamma_ratio_meas / float(res["gamma_ratio_pred"]) - 1.0)
                )
                res["gamma_ratio_meas"] = gamma_ratio_meas
                res["gamma_ratio_rel_err"] = gamma_ratio_rel_err

            row = {
                "config": key,
                "test": "spm",
                "host": res["host"],
                "f_R": res["f_R"],
                "chi3A2": res["chi3A2"],
                "rel_err_exact": res["rel_err"]["exact"],
                "shift_yee_over_ex_m1": res["shift_yee_over_shift_ex_minus_1"],
                "shift_cont_over_ex_m1": res["shift_cont_over_shift_ex_minus_1"],
                "rel_err_raman_weight_1": res["rel_err"]["raman_weight_1"],
                "rel_err_no_three_quarters": res["rel_err"]["no_three_quarters"],
                "rel_err_eps_inf_norm": res["rel_err"]["eps_inf_norm"],
                "gamma_ratio_meas": gamma_ratio_meas,
                "gamma_ratio_pred": res["gamma_ratio_pred"],
                "elapsed_s": res["elapsed_s"],
            }
            summary.append(row)
        elif kind == "raman":
            probes = res["probes"]
            max_ex = max(p["rel_err"]["exact"] for p in probes.values())
            min_cj = min(p["rel_err"]["conj_H"] for p in probes.values())
            max_s_ex = max(p["S_beat_rel_err"]["exact"] for p in probes.values())
            min_s_lag = min(p["S_beat_rel_err"]["S_lagged"] for p in probes.values())
            row = {
                "config": key,
                "test": "raman",
                "Q": res["Q"],
                "chi3A2_pump": res["chi3A2_pump"],
                "w_p_shift_rel_err": res["w_p_shift_rel_err"],
                "max_rel_err_exact": float(max_ex),
                "min_rel_err_conj_H": float(min_cj),
                "max_S_beat_rel_err_exact": float(max_s_ex),
                "min_S_beat_rel_err_lagged": float(min_s_lag),
                "elapsed_s": res["elapsed_s"],
            }
            summary.append(row)
    return summary


def print_summary_table(summary: list[dict]) -> None:
    """Print a human-readable summary table to stdout."""
    print("\n=== Lattice Kerr/Raman Check Summary ===")
    header = (
        f"{'config':<34} {'test':<6} {'rel_err_exact':>14} "
        f"{'key_wrong_ref':>14} {'aux_metric':>14} {'time_s':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in summary:
        kind = row["test"]
        if kind == "thg":
            ex = f"{row['rel_err_exact']:.3e}"
            wr = f"lag={row['rel_err_lagged']:.2e}"
            ratio = row.get("abs_E3_meas_over_fwd_only")
            aux = f"|E3/fwd|={ratio:.4f}" if ratio is not None else "no-host"
        elif kind == "spm":
            ex = f"{row['rel_err_exact']:.3e}"
            if float(row["f_R"]) > 0.0:
                wr = f"ram1={row['rel_err_raman_weight_1']:.2e}"
            else:
                wr = f"no3/4={row['rel_err_no_three_quarters']:.2e}"
            aux = f"yee={row['shift_yee_over_ex_m1']:+.2e}"
        else:
            ex = f"{row['max_rel_err_exact']:.3e}"
            wr = f"conjH={row['min_rel_err_conj_H']:.2e}"
            aux = f"S_ex={row['max_S_beat_rel_err_exact']:.2e}"
        print(
            f"{row['config']:<34} {kind:<6} {ex:>14} {wr:>14} {aux:>14} "
            f"{row['elapsed_s']:>8.2f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``lattice_kerr_check.py``."""
    parser = argparse.ArgumentParser(
        description="Exact 1D lattice references for the Wakis FIT Kerr/Raman update."
    )
    parser.add_argument(
        "--tests",
        type=str,
        default="thg,spm,raman",
        help="Comma-separated list of tests to run: thg,spm,raman.",
    )
    parser.add_argument(
        "--t0-fs",
        type=float,
        default=15.0,
        help="Reference pulse duration T0 [fs] used to build derived params.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of worker processes.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use short records for smoke verification.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(MAPPING_DIR / "lattice_out"),
        help="Output directory for JSON results.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Output filename tag (writes lattice_<tag>.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    """Run requested CLI configurations in parallel and write ``lattice_<tag>.json``."""
    t_wall0 = time.perf_counter()
    args = parse_args(argv)
    requested = [tok.strip().lower() for tok in args.tests.split(",") if tok.strip()]
    for tok in requested:
        if tok not in ("thg", "spm", "raman"):
            raise ValueError(f"Unknown test={tok!r}; expected from thg,spm,raman.")

    specs = dict(kc.SPECS)
    specs["T0_s"] = float(args.t0_fs) * 1.0e-15
    params = r.compute_derived_parameters(specs)
    dt = float(params["dt_s"])
    chi3A2_soliton = compute_chi3A2_soliton(params)

    n_steps_thg = round(120.0e-15 / dt) if args.quick else None
    n_steps_spm = round(200.0e-15 / dt) if args.quick else None
    n_steps_raman = round(0.8e-12 / dt) if args.quick else None
    q_raman = 3 if args.quick else 8

    tasks: list[dict] = []
    if "thg" in requested:
        tasks.append(
            {
                "key": "thg_hostTrue_chi3A2_1e-05",
                "kind": "thg",
                "params": params,
                "host": True,
                "chi3A2": 1.0e-5,
                "n_steps": n_steps_thg,
            }
        )
        tasks.append(
            {
                "key": "thg_hostFalse_chi3A2_1e-06",
                "kind": "thg",
                "params": params,
                "host": False,
                "chi3A2": 1.0e-6,
                "n_steps": n_steps_thg,
            }
        )

    if "spm" in requested:
        for f_R_val in (0.0, 0.18, 1.0):
            for label, c_val in (
                ("1e-04", 1.0e-4),
                ("0.03", 0.03),
                ("soliton", chi3A2_soliton),
            ):
                tasks.append(
                    {
                        "key": f"spm_hostTrue_fR{f_R_val:g}_chi3A2_{label}",
                        "kind": "spm",
                        "params": params,
                        "host": True,
                        "f_R": f_R_val,
                        "chi3A2": c_val,
                        "n_steps": n_steps_spm,
                    }
                )
        tasks.append(
            {
                "key": "spm_hostFalse_fR0_chi3A2_1e-04",
                "kind": "spm",
                "params": params,
                "host": False,
                "f_R": 0.0,
                "chi3A2": 1.0e-4,
                "n_steps": n_steps_spm,
            }
        )

    if "raman" in requested:
        tasks.append(
            {
                "key": f"raman_chi3A2_0.02_Q{q_raman}",
                "kind": "raman",
                "params": params,
                "chi3A2_pump": 0.02,
                "Q": q_raman,
                "n_steps": n_steps_raman,
            }
        )

    results: dict[str, dict] = {}
    max_workers = max(1, min(int(args.workers), len(tasks)))
    if max_workers == 1:
        _init_worker()
        for t_item in tasks:
            k_out, r_out = _run_task(t_item)
            results[k_out] = r_out
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers, initializer=_init_worker
        ) as pool:
            futs = [pool.submit(_run_task, t_item) for t_item in tasks]
            for fut in concurrent.futures.as_completed(futs):
                k_out, r_out = fut.result()
                results[k_out] = r_out

    ordered_results = {t_item["key"]: results[t_item["key"]] for t_item in tasks}
    summary = build_summary_table(ordered_results)
    wall_s = float(time.perf_counter() - t_wall0)

    params_subset = {
        k: float(params[k])
        for k in (
            "dt_s",
            "dz_m",
            "chi3_m2_v2",
            "eps_inf",
            "delta_eps",
            "omega_p_rad_s",
            "gamma_p_rad_s",
            "tau_1_s",
            "tau_2_s",
            "omega0_rad_s",
            "f0_hz",
            "n_f0",
            "I0_w_m2",
        )
        if k in params and params[k] is not None
    }
    params_subset["chi3A2_soliton"] = chi3A2_soliton

    tag = args.tag or ("quick" if args.quick else f"t0_{args.t0_fs:g}fs")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"lattice_{tag}.json"

    payload = {
        "tag": tag,
        "quick": bool(args.quick),
        "t0_fs": float(args.t0_fs),
        "params": params_subset,
        "configurations": ordered_results,
        "timings_s": {
            "wall_s": wall_s,
            "per_config_s": {
                k: float(v["elapsed_s"]) for k, v in ordered_results.items()
            },
        },
        "summary": summary,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_summary_table(summary)
    print(f"\nWrote {out_path} in {wall_s:.2f} s.")
    return payload


if __name__ == "__main__":
    main()
