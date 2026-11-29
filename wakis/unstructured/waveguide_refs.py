# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Analytical and mode-matching waveguide S-parameter references.

Provides:
* Closed-form S-matrix of a homogeneous dielectric/magnetic slab filling a
  rectangular waveguide cross-section (`slab_s_matrix`);
* Closed-form modal overlap integrals between a rectangular waveguide and a
  one-sided H-plane aperture (`iris_coupling_matrix`);
* Mode-matching reference S-matrix with Richardson extrapolation for a thick
  inductive (H-plane) iris in a rectangular waveguide (`iris_s_matrix_mm`).

Conventions follow `wakis.unstructured.ports3d`: time dependence
``exp(+j omega t)`` so a forward-travelling wave in ``+zeta`` varies as
``exp(-j beta zeta)``.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import c as C0
from scipy.constants import mu_0

__all__ = [
    "iris_coupling_matrix",
    "iris_s_matrix_mm",
    "slab_s_matrix",
]


def slab_s_matrix(
    f_hz: float,
    a_m: float,
    eps_r: float,
    mu_r: float,
    d1_m: float,
    t_m: float,
    d2_m: float,
) -> np.ndarray:
    """
    Closed-form TE10 S-matrix of a full-cross-section dielectric/magnetic slab.

    For a rectangular waveguide of width ``a_m`` [m] with a lossless slab of
    relative permittivity ``eps_r``, relative permeability ``mu_r`` and
    thickness ``t_m`` [m] located at distance ``d1_m`` [m] from port 1 and
    ``d2_m`` [m] from port 2, the TE10 wave impedances and propagation
    constants are::

        kc = pi / a,   beta0 = sqrt(k0^2 - kc^2),   beta1 = sqrt(eps_r mu_r k0^2 - kc^2)
        Z0 = omega mu_0 / beta0,   Z1 = omega mu_0 mu_r / beta1
        G  = (Z1 - Z0) / (Z1 + Z0),   P = exp(-j beta1 t)
        s11 = G (1 - P^2) / (1 - G^2 P^2),   s21 = P (1 - G^2) / (1 - G^2 P^2)

    shifted to the port reference planes by ``exp(-j beta0 d_p)``.

    Parameters
    ----------
    f_hz : float
        Operating frequency [Hz].
    a_m : float
        Waveguide broad-wall width ``a`` [m].
    eps_r : float
        Slab relative permittivity (dimensionless).
    mu_r : float
        Slab relative permeability (dimensionless).
    d1_m : float
        Distance from port 1 to the slab front face [m].
    t_m : float
        Slab thickness along the propagation axis [m].
    d2_m : float
        Distance from the slab back face to port 2 [m].

    Returns
    -------
    s : ndarray of complex, shape (2, 2)
        Two-port scattering matrix at the port planes.
    """
    f = float(f_hz)
    a = float(a_m)
    if f <= 0.0 or a <= 0.0:
        raise ValueError("f_hz and a_m must be positive")
    omega = 2.0 * np.pi * f
    k0 = omega / C0
    kc = np.pi / a
    if k0 <= kc:
        raise ValueError(
            f"TE10 mode is below cutoff in the empty guide (k0={k0:.3f} <= kc={kc:.3f} 1/m)"
        )
    beta0 = np.sqrt(k0**2 - kc**2)
    k1_sq = float(eps_r) * float(mu_r) * (k0**2) - kc**2
    beta1 = np.sqrt(k1_sq) if k1_sq >= 0.0 else -1j * np.sqrt(-k1_sq)

    z0 = omega * mu_0 / beta0
    z1 = omega * mu_0 * float(mu_r) / beta1
    g = (z1 - z0) / (z1 + z0)
    p = np.exp(-1j * beta1 * float(t_m))
    den = 1.0 - (g**2) * (p**2)
    s11 = g * (1.0 - p**2) / den
    s21 = p * (1.0 - g**2) / den

    d1 = float(d1_m)
    d2 = float(d2_m)
    s = np.empty((2, 2), dtype=complex)
    s[0, 0] = s11 * np.exp(-2j * beta0 * d1)
    s[1, 1] = s11 * np.exp(-2j * beta0 * d2)
    s[1, 0] = s21 * np.exp(-1j * beta0 * (d1 + d2))
    s[0, 1] = s[1, 0]
    return s


def iris_coupling_matrix(
    a_m: float,
    x1_m: float,
    m_max: int,
    n_max: int | None = None,
) -> np.ndarray:
    """
    Closed-form modal coupling matrix ``C_mn = int_{x1}^{a} phi_m(x) psi_n(x) dx``.

    Here ``phi_m(x) = sqrt(2 / a) sin(m pi x / a)`` (``m = 1..m_max``) are the
    main-guide TE_m0 transverse modes on ``[0, a]`` and
    ``psi_n(x) = sqrt(2 / w) sin(n pi (x - x1) / w)`` (``n = 1..n_max``,
    ``w = a - x1``) are the aperture TE_n0 modes on ``[x1, a]``::

        C_mn = (2 / sqrt(a w)) * Bn sin(Am x1) / (Bn^2 - Am^2)   if Am != Bn
             = (2 / sqrt(a w)) * (w / 2) cos(Am x1)              if Am == Bn

    with ``Am = m pi / a`` and ``Bn = n pi / w``.

    Parameters
    ----------
    a_m : float
        Main waveguide width ``a`` [m].
    x1_m : float
        Iris obstacle width ``x1`` [m] (aperture spans ``[x1, a]``).
    m_max : int
        Number of main-guide modes ``M``.
    n_max : int, optional
        Number of aperture modes ``N`` (defaults to ``max(1, round(M * w / a))``).

    Returns
    -------
    c_mat : ndarray of float, shape (m_max, n_max)
        Modal overlap matrix (dimensionless).
    """
    a = float(a_m)
    x1 = float(x1_m)
    w = a - x1
    if a <= 0.0 or w <= 0.0 or x1 < 0.0:
        raise ValueError("Require 0 <= x1_m < a_m with a_m > 0")
    m_cnt = int(m_max)
    n_cnt = max(1, round(m_cnt * w / a)) if n_max is None else int(n_max)
    if m_cnt <= 0 or n_cnt <= 0:
        raise ValueError("Mode counts m_max and n_max must be positive")

    m_idx = np.arange(1, m_cnt + 1, dtype=float)[:, None]
    n_idx = np.arange(1, n_cnt + 1, dtype=float)[None, :]
    am = m_idx * (np.pi / a)
    bn = n_idx * (np.pi / w)

    pref = 2.0 / np.sqrt(a * w)
    diff_sq = bn**2 - am**2
    eq = np.abs(am - bn) <= 1e-11 * np.maximum(am, bn)
    safe_diff_sq = np.where(eq, 1.0, diff_sq)

    c_neq = pref * bn * np.sin(am * x1) / safe_diff_sq
    c_eq = pref * (0.5 * w) * np.cos(am * x1)
    return np.where(eq, c_eq, c_neq)


def _iris_mm_solve_pair(
    k0: float,
    a: float,
    w: float,
    t: float,
    d1: float,
    d2: float,
    c_mat: np.ndarray,
) -> tuple[complex, complex]:
    """
    Solve the 1D H-plane mode-matching linear system for excitation from port 1.

    Returns ``(S11, S21)`` at the port planes ``z = -d1`` and ``z = t + d2``.
    """
    m_cnt, n_cnt = c_mat.shape
    m_idx = np.arange(1, m_cnt + 1, dtype=float)
    n_idx = np.arange(1, n_cnt + 1, dtype=float)

    km_sq = (m_idx * np.pi / a) ** 2 - k0**2
    gamma = np.where(
        km_sq >= 0.0,
        np.sqrt(np.maximum(km_sq, 0.0)),
        1j * np.sqrt(np.maximum(-km_sq, 0.0)),
    )

    kn_sq = (n_idx * np.pi / w) ** 2 - k0**2
    g = np.where(
        kn_sq >= 0.0,
        np.sqrt(np.maximum(kn_sq, 0.0)),
        1j * np.sqrt(np.maximum(-kn_sq, 0.0)),
    )

    # Port reflections: matched on mode 1 (G_1 = 0), magnetic wall on m >= 2
    g1 = np.exp(-2.0 * gamma * d1)
    g1[0] = 0.0
    g3 = np.exp(-2.0 * gamma * d2)
    g3[0] = 0.0

    s_vec = np.zeros(m_cnt, dtype=complex)
    s_vec[0] = np.exp(-gamma[0] * d1)

    exp_gt = np.exp(-g * t)

    # Assemble dense system for [B (M), P (N), Q (N), T (M)]
    n_tot = 2 * m_cnt + 2 * n_cnt
    mat = np.zeros((n_tot, n_tot), dtype=complex)
    rhs = np.zeros(n_tot, dtype=complex)

    i_b = slice(0, m_cnt)
    i_p = slice(m_cnt, m_cnt + n_cnt)
    i_q = slice(m_cnt + n_cnt, m_cnt + 2 * n_cnt)
    i_t = slice(m_cnt + 2 * n_cnt, n_tot)

    # Row block 1 (M): (1 + G1_m) B_m - sum_n C_mn (P_n + e^{-g_n t} Q_n) = -s_m
    mat[i_b, i_b] = np.diag(1.0 + g1)
    mat[i_b, i_p] = -c_mat
    mat[i_b, i_q] = -c_mat * exp_gt[None, :]
    rhs[i_b] = -s_vec

    # Row block 2 (N): sum_m C_mn gamma_m (1 - G1_m) B_m + g_n P_n - g_n e^{-g_n t} Q_n
    #                  = sum_m C_mn gamma_m s_m
    r2 = slice(m_cnt, m_cnt + n_cnt)
    mat[r2, i_b] = c_mat.T * (gamma * (1.0 - g1))[None, :]
    mat[r2, i_p] = np.diag(g)
    mat[r2, i_q] = -np.diag(g * exp_gt)
    rhs[r2] = c_mat.T @ (gamma * s_vec)

    # Row block 3 (M): (1 + G3_m) T_m - sum_n C_mn (e^{-g_n t} P_n + Q_n) = 0
    r3 = slice(m_cnt + n_cnt, 2 * m_cnt + n_cnt)
    mat[r3, i_p] = -c_mat * exp_gt[None, :]
    mat[r3, i_q] = -c_mat
    mat[r3, i_t] = np.diag(1.0 + g3)

    # Row block 4 (N): sum_m C_mn gamma_m (G3_m - 1) T_m + g_n e^{-g_n t} P_n - g_n Q_n = 0
    r4 = slice(2 * m_cnt + n_cnt, n_tot)
    mat[r4, i_p] = np.diag(g * exp_gt)
    mat[r4, i_q] = -np.diag(g)
    mat[r4, i_t] = c_mat.T * (gamma * (g3 - 1.0))[None, :]

    sol = np.linalg.solve(mat, rhs)
    b1 = sol[0]
    t1 = sol[m_cnt + 2 * n_cnt]
    s11 = complex(b1 * np.exp(-gamma[0] * d1))
    s21 = complex(t1 * np.exp(-gamma[0] * d2))
    return s11, s21


def _iris_mm_raw(
    k0: float,
    a: float,
    x1: float,
    t: float,
    d1: float,
    d2: float,
    m_modes: int,
) -> tuple[np.ndarray, int]:
    """Compute unextrapolated (2, 2) mode-matching S-matrix for ``m_modes``."""
    w = a - x1
    n_modes_ap = max(1, round(m_modes * w / a))
    c_mat = iris_coupling_matrix(a, x1, m_modes, n_modes_ap)
    s11, s21 = _iris_mm_solve_pair(k0, a, w, t, d1, d2, c_mat)
    s22, s12 = _iris_mm_solve_pair(k0, a, w, t, d2, d1, c_mat)
    s = np.array([[s11, s12], [s21, s22]], dtype=complex)
    return s, n_modes_ap


def iris_s_matrix_mm(
    f_hz: float,
    a_m: float,
    x1_m: float,
    t_m: float,
    d1_m: float,
    d2_m: float,
    n_modes: int = 576,
    richardson: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Mode-matching TE10 S-matrix of a one-sided thick inductive (H-plane) iris.

    Solves the truncated boundary-value problem where the port at ``z = -d1_m``
    and the port at ``z = t_m + d2_m`` absorb the fundamental TE10 mode and
    present a natural magnetic wall (``n x H = 0``) to all higher modes
    ``m >= 2``, with mode ratio ``N = max(1, round(M * (a - x1) / a))``
    (Mittra, Itoh & Li 1972).

    Parameters
    ----------
    f_hz : float
        Operating frequency [Hz].
    a_m : float
        Waveguide broad-wall width ``a`` [m].
    x1_m : float
        Iris PEC block width ``x1`` [m] (aperture width ``w = a - x1``).
    t_m : float
        Iris thickness ``t`` [m].
    d1_m : float
        Distance from port 1 to the iris front face [m].
    d2_m : float
        Distance from the iris back face to port 2 [m].
    n_modes : int, optional
        Number of main-guide modes ``M`` (default 576; must be even when
        ``richardson=True``).
    richardson : bool, optional
        If True (default), apply second-order Richardson extrapolation
        ``S_M + (S_M - S_{M/2}) / 3`` at fixed ``N / M``.

    Returns
    -------
    s : ndarray of complex, shape (2, 2)
        Two-port scattering matrix at the port planes.
    info : dict
        ``M``, ``N``, ``max_diff`` (``max |S_M - S_{M/2}|``), and ``err_est``
        (``max |S_M - S_{M/2}| / 3``, the error estimate of ``S_M``).
    """
    f = float(f_hz)
    a = float(a_m)
    x1 = float(x1_m)
    t = float(t_m)
    d1 = float(d1_m)
    d2 = float(d2_m)
    m_cnt = int(n_modes)
    if f <= 0.0 or a <= 0.0 or t < 0.0:
        raise ValueError("Require f_hz > 0, a_m > 0, and t_m >= 0")
    if m_cnt < 1:
        raise ValueError("n_modes must be at least 1")
    omega = 2.0 * np.pi * f
    k0 = omega / C0
    if k0 <= np.pi / a:
        raise ValueError("TE10 mode is below cutoff in the main waveguide")

    s_m, n_ap = _iris_mm_raw(k0, a, x1, t, d1, d2, m_cnt)
    if not richardson:
        info = {
            "M": m_cnt,
            "N": n_ap,
            "richardson": False,
            "max_diff": float("nan"),
            "err_est": float("nan"),
        }
        return s_m, info

    if m_cnt < 2 or (m_cnt % 2) != 0:
        raise ValueError("n_modes must be an even integer >= 2 when richardson=True")
    m_half = m_cnt // 2
    s_half, n_half = _iris_mm_raw(k0, a, x1, t, d1, d2, m_half)
    diff = float(np.max(np.abs(s_m - s_half)))
    err_est = diff / 3.0
    s_extrap = s_m + (s_m - s_half) / 3.0
    info = {
        "M": m_cnt,
        "N": n_ap,
        "M_half": m_half,
        "N_half": n_half,
        "richardson": True,
        "max_diff": diff,
        "err_est": err_est,
        "s_unextrapolated": s_m,
        "s_half": s_half,
    }
    return s_extrap, info
