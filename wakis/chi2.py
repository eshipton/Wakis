# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Second-order nonlinear susceptibility (``chi^(2)``) tensor algebra and
continuum/discrete analytical reference formulas.

Conventions
-----------
* Time-harmonic phasor convention: ``exp(+i omega t)``.
* Second-order nonlinear polarization in SI units::

      P_i = epsilon_0 * sum_{j, k} chi2_{i j k} E_j E_k,

  with ``chi2`` in ``[m/V]`` and contracted nonlinear optical coefficient
  ``d = chi2 / 2`` in ``[m/V]``.
* Voigt contraction index ``l = 1..6`` (0-based ``0..5``) maps symmetric field
  pairs ``(j, k)`` as::

      l : 0 <-> xx, 1 <-> yy, 2 <-> zz, 3 <-> yz, 4 <-> xz, 5 <-> xy,

  with pair vector ``(EE) = (Ex^2, Ey^2, Ez^2, 2 Ey Ez, 2 Ex Ez, 2 Ex Ey)`` so
  that ``P_i / epsilon_0 = 2 * sum_l d_{i l} (EE)_l`` and
  ``chi2_{i j k} = 2 * d_{i, l(j, k)}``.
* Crystal-to-grid rotation matrix ``R`` has crystal axes as its columns in the
  grid coordinate frame::

      rotate_chi2(chi2, R)_{i j k} = sum_{a, b, c} R_{i a} R_{j b} R_{k c} chi2_{a b c}.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.constants import c, epsilon_0

from .nonlinear import KerrMaterial

logger = logging.getLogger(__name__)

__all__ = [
    "Chi2Material",
    "PeriodicPoling",
    "c",
    "chi2_critical_field_V_per_m",
    "chi2_to_d",
    "chi2_to_voigt",
    "coherence_length_m",
    "d_eff_m_per_V",
    "d_to_chi2",
    "epsilon_0",
    "fit_axis_wavenumber_rad_per_m",
    "kleinman_defect",
    "nonlinear_polarization_over_eps0",
    "pockels_delta_n",
    "pockels_r_m_per_V",
    "point_group_d",
    "qpm_fourier_coefficient",
    "qpm_period_m",
    "rotate_chi2",
    "shg_coupling_per_V",
    "shg_depleted_efficiency",
    "shg_depletion_length_m",
    "shg_discrete_couplings_per_V",
    "shg_lattice_green_sum_m",
    "shg_undepleted_amplitude_V_per_m",
    "symmetrize_chi2",
    "voigt_to_chi2",
]


def _as_finite_float_array(val, name):
    """Convert input to a finite float ndarray or raise ValueError."""
    arr = np.asarray(val, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite array or scalar.")
    return arr


def _validate_chi2_tensor(chi2, name="chi2"):
    """Validate and return a finite (3, 3, 3) float ndarray."""
    arr = _as_finite_float_array(chi2, name)
    if arr.shape != (3, 3, 3):
        raise ValueError(f"{name} must have shape (3, 3, 3), got {arr.shape}.")
    return arr


def d_to_chi2(d):
    """
    Convert nonlinear optical coefficient ``d`` [m/V] to ``chi^(2) = 2 d`` [m/V].

    Parameters
    ----------
    d : float or array_like
        Nonlinear coefficient ``d`` [m/V].

    Returns
    -------
    chi2 : float or ndarray
        Second-order susceptibility ``chi^(2) = 2 * d`` [m/V].
    """
    d_arr = _as_finite_float_array(d, "d")
    out = 2.0 * d_arr
    return float(out) if d_arr.ndim == 0 else out


def chi2_to_d(chi2):
    """
    Convert second-order susceptibility ``chi^(2)`` [m/V] to ``d = chi^(2) / 2`` [m/V].

    Parameters
    ----------
    chi2 : float or array_like
        Second-order susceptibility ``chi^(2)`` [m/V].

    Returns
    -------
    d : float or ndarray
        Nonlinear optical coefficient ``d = chi^(2) / 2`` [m/V].
    """
    chi_arr = _as_finite_float_array(chi2, "chi2")
    out = 0.5 * chi_arr
    return float(out) if chi_arr.ndim == 0 else out


def voigt_to_chi2(d_il):
    """
    Expand a Voigt-contracted ``d_{i l}`` matrix of shape ``(3, 6)`` [m/V] to ``chi^(2)`` of shape ``(3, 3, 3)`` [m/V].

    Uses ``chi2_{i j k} = 2 * d_{i, l(j, k)}`` with 0-based Voigt indices
    ``0 <-> xx, 1 <-> yy, 2 <-> zz, 3 <-> yz/zy, 4 <-> xz/zx, 5 <-> xy/yx``.

    Parameters
    ----------
    d_il : array_like, shape (3, 6)
        Contracted second-order nonlinear tensor ``d_{i l}`` [m/V].

    Returns
    -------
    chi2 : ndarray, shape (3, 3, 3)
        Full third-rank susceptibility tensor ``chi^(2)_{i j k}`` [m/V],
        symmetric under ``j <-> k``.
    """
    d_arr = _as_finite_float_array(d_il, "d_il")
    if d_arr.shape != (3, 6):
        raise ValueError(f"d_il must have shape (3, 6), got {d_arr.shape}.")
    voigt_map = (
        (0, 5, 4),
        (5, 1, 3),
        (4, 3, 2),
    )
    chi2 = np.empty((3, 3, 3), dtype=float)
    for j in range(3):
        for k in range(3):
            chi2[:, j, k] = 2.0 * d_arr[:, voigt_map[j][k]]
    return chi2


def chi2_to_voigt(chi2):
    """
    Contract a ``(3, 3, 3)`` susceptibility tensor ``chi^(2)`` [m/V] to Voigt ``d_{i l}`` of shape ``(3, 6)`` [m/V].

    Parameters
    ----------
    chi2 : array_like, shape (3, 3, 3)
        Full third-rank susceptibility tensor ``chi^(2)_{i j k}`` [m/V].

    Returns
    -------
    d_il : ndarray, shape (3, 6)
        Voigt-contracted matrix ``d_{i l} = chi^(2)_{i j k} / 2`` [m/V].
    """
    chi_arr = _validate_chi2_tensor(chi2)
    d_il = np.empty((3, 6), dtype=float)
    d_il[:, 0] = 0.5 * chi_arr[:, 0, 0]
    d_il[:, 1] = 0.5 * chi_arr[:, 1, 1]
    d_il[:, 2] = 0.5 * chi_arr[:, 2, 2]
    d_il[:, 3] = 0.25 * (chi_arr[:, 1, 2] + chi_arr[:, 2, 1])
    d_il[:, 4] = 0.25 * (chi_arr[:, 0, 2] + chi_arr[:, 2, 0])
    d_il[:, 5] = 0.25 * (chi_arr[:, 0, 1] + chi_arr[:, 1, 0])
    return d_il


def symmetrize_chi2(chi2):
    """
    Return the fully (Kleinman) symmetric part of ``chi^(2)`` averaged over all 6 index permutations.

    Parameters
    ----------
    chi2 : array_like, shape (3, 3, 3)
        Third-rank susceptibility tensor ``chi^(2)_{i j k}`` [m/V].

    Returns
    -------
    chi2_sym : ndarray, shape (3, 3, 3)
        Fully symmetric susceptibility tensor [m/V].
    """
    chi_arr = _validate_chi2_tensor(chi2)
    perms = (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    )
    return sum(np.transpose(chi_arr, p) for p in perms) / 6.0


def kleinman_defect(chi2):
    """
    Compute the relative Kleinman symmetry defect ``max|chi2 - sym(chi2)| / max|chi2|`` [-].

    Returns ``0.0`` when ``chi2`` is identically zero.

    Parameters
    ----------
    chi2 : array_like, shape (3, 3, 3)
        Third-rank susceptibility tensor ``chi^(2)_{i j k}`` [m/V].

    Returns
    -------
    defect : float
        Dimensionless relative deviation from full permutation symmetry [-].
    """
    chi_arr = _validate_chi2_tensor(chi2)
    denom = float(np.max(np.abs(chi_arr)))
    if denom == 0.0:
        return 0.0
    sym = symmetrize_chi2(chi_arr)
    return float(np.max(np.abs(chi_arr - sym)) / denom)


def rotate_chi2(chi2, R):
    """
    Transform ``chi^(2)`` from the crystal frame to the grid frame using orthogonal matrix ``R``.

    Columns of ``R`` are the crystal unit axes expressed in the grid coordinate
    frame::

        chi2_grid[i, j, k] = sum_{a, b, c} R[i, a] R[j, b] R[k, c] chi2_crystal[a, b, c].

    Parameters
    ----------
    chi2 : array_like, shape (3, 3, 3)
        Susceptibility tensor in the crystal frame [m/V].
    R : array_like, shape (3, 3)
        Orthogonal transformation matrix ``R`` [-] satisfying ``R.T @ R = I``.

    Returns
    -------
    chi2_rot : ndarray, shape (3, 3, 3)
        Susceptibility tensor in the grid frame [m/V].
    """
    chi_arr = _validate_chi2_tensor(chi2)
    r_arr = _as_finite_float_array(R, "R")
    if r_arr.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {r_arr.shape}.")
    if not np.allclose(r_arr.T @ r_arr, np.eye(3), rtol=1e-5, atol=1e-5):
        raise ValueError("R must be an orthogonal (3, 3) matrix with R.T @ R = I.")
    return np.einsum("ia,jb,kc,abc->ijk", r_arr, r_arr, r_arr, chi_arr)


def nonlinear_polarization_over_eps0(chi2, E):
    """
    Evaluate ``P^{(2)}_i / epsilon_0 = sum_{j, k} chi2_{i j k} E_j E_k`` [V/m].

    Parameters
    ----------
    chi2 : array_like, shape (3, 3, 3)
        Second-order susceptibility tensor ``chi^(2)_{i j k}`` [m/V].
    E : array_like, shape (3,) or (..., 3)
        Electric field vector(s) ``E`` [V/m].

    Returns
    -------
    P_over_eps0 : ndarray, shape (3,) or (..., 3)
        Normalized second-order polarization ``P^{(2)} / epsilon_0`` [V/m].
    """
    chi_arr = _validate_chi2_tensor(chi2)
    e_arr = _as_finite_float_array(E, "E")
    if e_arr.ndim < 1 or e_arr.shape[-1] != 3:
        raise ValueError(
            f"E must have last dimension of size 3 (shape (..., 3)), got {e_arr.shape}."
        )
    return np.einsum("ijk,...j,...k->...i", chi_arr, e_arr, e_arr)


def _normalize_polarization_vector(vec, name):
    """Validate and normalize a 3-vector or batch of 3-vectors along axis -1."""
    arr = _as_finite_float_array(vec, name)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(
            f"{name} must have last dimension of size 3 (shape (..., 3)), got {arr.shape}."
        )
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError(f"{name} must have non-zero Euclidean norm.")
    return arr / norms


def d_eff_m_per_V(chi2, e_out, e_in1, e_in2=None):
    """
    Scalar effective nonlinear coefficient ``d_eff = (1/2) sum_{i,j,k} chi2_{i j k} e_out_i e_in1_j e_in2_k`` [m/V].

    All polarization direction vectors are normalized to unit length before
    contraction. When ``e_in2`` is omitted, ``e_in2 = e_in1`` (type-I / SHG).

    Parameters
    ----------
    chi2 : array_like, shape (3, 3, 3)
        Second-order susceptibility tensor ``chi^(2)_{i j k}`` [m/V].
    e_out : array_like, shape (3,) or (..., 3)
        Output wave polarization direction vector [-].
    e_in1 : array_like, shape (3,) or (..., 3)
        First input wave polarization direction vector [-].
    e_in2 : array_like, shape (3,) or (..., 3), optional
        Second input wave polarization direction vector [-]. Defaults to ``e_in1``.

    Returns
    -------
    d_eff : float or ndarray
        Effective nonlinear coefficient ``d_eff`` [m/V].
    """
    chi_arr = _validate_chi2_tensor(chi2)
    u_out = _normalize_polarization_vector(e_out, "e_out")
    u_in1 = _normalize_polarization_vector(e_in1, "e_in1")
    u_in2 = u_in1 if e_in2 is None else _normalize_polarization_vector(e_in2, "e_in2")
    out = 0.5 * np.einsum("ijk,...i,...j,...k->...", chi_arr, u_out, u_in1, u_in2)
    return float(out) if out.ndim == 0 else out


def chi2_critical_field_V_per_m(eps_r, chi2):
    """
    Sufficient electric-field bound ``E_crit = min(eps_r) / (2 * ||chi2||_F)`` [V/m] for monotonicity of ``D(E)``.

    Guarantees positive definiteness of the instantaneous Jacobian
    ``dD_i / dE_j = epsilon_0 (eps_{r, i j} + 2 sum_k chi2_{i j k} E_k)``
    for all ``|E| < E_crit``.

    Parameters
    ----------
    eps_r : float or array_like
        Linear relative permittivity ``eps_r > 0`` [-] (scalar or array of
        principal/grid values).
    chi2 : array_like, shape (3, 3, 3)
        Second-order susceptibility tensor ``chi^(2)_{i j k}`` [m/V].

    Returns
    -------
    E_crit : float
        Critical electric field magnitude [V/m].
    """
    eps_arr = _as_finite_float_array(eps_r, "eps_r")
    if np.any(eps_arr <= 0.0):
        raise ValueError("eps_r must be strictly positive.")
    chi_arr = _validate_chi2_tensor(chi2)
    frob = float(np.linalg.norm(chi_arr))
    if frob == 0.0:
        raise ValueError(
            "chi2 tensor must be non-zero to define a finite critical field."
        )
    return float(np.min(eps_arr) / (2.0 * frob))


def point_group_d(group, **coeffs):
    """
    Construct the ``(3, 6)`` Voigt ``d_{i l}`` tensor [m/V] for crystal point groups.

    Supported crystal classes:

    * ``"3m"``: non-zero ``d15 = d24``, ``d16 = d21 = -d22``, ``d22``,
      ``d31 = d32``, ``d33``. Missing ``d15`` defaults to ``d31``; missing
      ``d24`` defaults to ``d32`` (or ``d15`` when ``d15`` is given and
      ``d32`` is omitted).
    * ``"-43m"``: non-zero ``d14 = d25 = d36`` (only ``d14`` is accepted as a
      keyword).
    * ``"mm2"``: non-zero ``d15``, ``d24``, ``d31``, ``d32``, ``d33`` (missing
      ``d15`` defaults to ``d31``; missing ``d24`` defaults to ``d32``).
    * ``"6mm"`` and ``"4mm"``: ``mm2`` structure with ``d15 = d24`` and
      ``d31 = d32``. Missing ``d15`` defaults to ``d31``; missing ``d24``
      defaults to ``d15``.

    Parameters
    ----------
    group : {"3m", "-43m", "mm2", "6mm", "4mm"}
        Crystal point group symbol (Hermann-Mauguin notation).
    **coeffs : float
        Contracted tensor elements ``d_{i l}`` [m/V] permitted by the group.

    Returns
    -------
    d_il : ndarray, shape (3, 6)
        Voigt-contracted nonlinear tensor ``d_{i l}`` [m/V].
    """
    allowed_by_group = {
        "3m": {"d15", "d16", "d21", "d22", "d24", "d31", "d32", "d33"},
        "-43m": {"d14"},
        "mm2": {"d15", "d24", "d31", "d32", "d33"},
        "6mm": {"d15", "d24", "d31", "d32", "d33"},
        "4mm": {"d15", "d24", "d31", "d32", "d33"},
    }
    if not isinstance(group, str) or group not in allowed_by_group:
        raise ValueError(
            f"Unknown point group {group!r}. Supported groups: {sorted(allowed_by_group)}."
        )

    allowed = allowed_by_group[group]
    unknown = set(coeffs) - allowed
    if unknown:
        raise ValueError(
            f"Unknown or disallowed coefficient keyword(s) {sorted(unknown)} for point group {group!r}."
        )

    clean_coeffs = {}
    for k, v in coeffs.items():
        val = float(v)
        if not np.isfinite(val):
            raise ValueError(f"Coefficient {k} must be finite, got {v}.")
        clean_coeffs[k] = val

    d_il = np.zeros((3, 6), dtype=float)

    if group == "-43m":
        d14 = clean_coeffs.get("d14", 0.0)
        d_il[0, 3] = d14
        d_il[1, 4] = d14
        d_il[2, 5] = d14
        return d_il

    if group == "3m":
        if "d22" in clean_coeffs:
            d22 = clean_coeffs["d22"]
        elif "d21" in clean_coeffs:
            d22 = -clean_coeffs["d21"]
        elif "d16" in clean_coeffs:
            d22 = -clean_coeffs["d16"]
        else:
            d22 = 0.0
        d16 = clean_coeffs.get("d16", -d22)
        d21 = clean_coeffs.get("d21", -d22)

        d31 = clean_coeffs.get("d31", clean_coeffs.get("d32", 0.0))
        d32 = clean_coeffs.get("d32", d31)
        d15 = clean_coeffs.get("d15", d31)
        if "d24" in clean_coeffs:
            d24 = clean_coeffs["d24"]
        elif "d32" in clean_coeffs:
            d24 = d32
        elif "d15" in clean_coeffs:
            d24 = d15
        else:
            d24 = d32
        d33 = clean_coeffs.get("d33", 0.0)

        d_il[0, 4] = d15
        d_il[0, 5] = d16
        d_il[1, 0] = d21
        d_il[1, 1] = d22
        d_il[1, 3] = d24
        d_il[2, 0] = d31
        d_il[2, 1] = d32
        d_il[2, 2] = d33
        return d_il

    if group == "mm2":
        d31 = clean_coeffs.get("d31", 0.0)
        d32 = clean_coeffs.get("d32", 0.0)
        d33 = clean_coeffs.get("d33", 0.0)
        d15 = clean_coeffs.get("d15", d31)
        d24 = clean_coeffs.get("d24", d32)
        d_il[0, 4] = d15
        d_il[1, 3] = d24
        d_il[2, 0] = d31
        d_il[2, 1] = d32
        d_il[2, 2] = d33
        return d_il

    # group in {"6mm", "4mm"}
    d31 = clean_coeffs.get("d31", clean_coeffs.get("d32", 0.0))
    d32 = clean_coeffs.get("d32", d31)
    d33 = clean_coeffs.get("d33", 0.0)
    d15 = clean_coeffs.get("d15", d31)
    d24 = clean_coeffs.get("d24", d15)
    d_il[0, 4] = d15
    d_il[1, 3] = d24
    d_il[2, 0] = d31
    d_il[2, 1] = d32
    d_il[2, 2] = d33
    return d_il


def qpm_fourier_coefficient(order, duty):
    """
    Quasi-phase-matching (QPM) square-grating Fourier coefficient ``g_m = 2 / (m pi) sin(m pi D)`` [-].

    Parameters
    ----------
    order : int or array_like of int
        QPM harmonic order ``m >= 1``.
    duty : float or array_like
        Domain-inversion duty cycle ``D`` in ``[0, 1]`` [-].

    Returns
    -------
    g_m : float or ndarray
        Fourier amplitude factor ``g_m`` [-].
    """
    if np.asarray(order).dtype == bool:
        raise ValueError("order must be a positive integer, not bool.")
    order_arr = _as_finite_float_array(order, "order")
    if np.any(order_arr < 1.0) or not np.all(np.equal(order_arr, np.floor(order_arr))):
        raise ValueError("order must be a positive integer (order >= 1).")
    duty_arr = _as_finite_float_array(duty, "duty")
    if np.any((duty_arr < 0.0) | (duty_arr > 1.0)):
        raise ValueError("duty must lie in [0, 1].")
    out = (2.0 / (order_arr * np.pi)) * np.sin(order_arr * np.pi * duty_arr)
    return float(out) if out.ndim == 0 else out


def coherence_length_m(k1_rad_per_m, k2_rad_per_m):
    """
    SHG coherence length ``L_c = pi / |k_2 - 2 k_1|`` [m].

    Parameters
    ----------
    k1_rad_per_m : float or array_like
        Fundamental wavenumber ``k_1`` [rad/m].
    k2_rad_per_m : float or array_like
        Second-harmonic wavenumber ``k_2`` [rad/m].

    Returns
    -------
    L_c : float or ndarray
        Coherence length ``L_c`` [m].
    """
    k1_arr = _as_finite_float_array(k1_rad_per_m, "k1_rad_per_m")
    k2_arr = _as_finite_float_array(k2_rad_per_m, "k2_rad_per_m")
    dk = np.abs(k2_arr - 2.0 * k1_arr)
    if np.any(dk == 0.0):
        raise ValueError("Phase mismatch |k2 - 2*k1| must be non-zero.")
    out = np.pi / dk
    return float(out) if out.ndim == 0 else out


def qpm_period_m(k1_rad_per_m, k2_rad_per_m, order=1):
    """
    Quasi-phase-matching grating period ``Lambda = 2 * order * L_c = 2 * pi * order / |k_2 - 2 k_1|`` [m].

    Parameters
    ----------
    k1_rad_per_m : float or array_like
        Fundamental wavenumber ``k_1`` [rad/m].
    k2_rad_per_m : float or array_like
        Second-harmonic wavenumber ``k_2`` [rad/m].
    order : int or array_like of int, optional
        QPM grating order ``m >= 1``. Default ``1``.

    Returns
    -------
    period_m : float or ndarray
        QPM poling period ``Lambda`` [m].
    """
    if np.asarray(order).dtype == bool:
        raise ValueError("order must be a positive integer, not bool.")
    order_arr = _as_finite_float_array(order, "order")
    if np.any(order_arr < 1.0) or not np.all(np.equal(order_arr, np.floor(order_arr))):
        raise ValueError("order must be a positive integer (order >= 1).")
    lc = coherence_length_m(k1_rad_per_m, k2_rad_per_m)
    out = 2.0 * order_arr * lc
    return float(out) if np.ndim(out) == 0 else out


def shg_coupling_per_V(omega, chi2_eff, n):
    """
    Continuum SHG envelope coupling coefficient ``kappa = omega * chi2_eff / (2 * n * c)`` [1/V].

    Since ``chi2_eff = 2 * d_eff``, this equals ``omega * d_eff / (n * c)``.

    Parameters
    ----------
    omega : float or array_like
        Fundamental angular frequency ``omega > 0`` [rad/s].
    chi2_eff : float or array_like
        Effective second-order susceptibility ``chi^(2)_eff = 2 * d_eff`` [m/V].
    n : float or array_like
        Refractive index ``n > 0`` [-].

    Returns
    -------
    kappa : float or ndarray
        Coupling coefficient ``kappa`` [1/V].
    """
    omega_arr = _as_finite_float_array(omega, "omega")
    chi_arr = _as_finite_float_array(chi2_eff, "chi2_eff")
    n_arr = _as_finite_float_array(n, "n")
    if np.any(omega_arr <= 0.0):
        raise ValueError("omega must be strictly positive.")
    if np.any(n_arr <= 0.0):
        raise ValueError("Refractive index n must be strictly positive.")
    out = omega_arr * chi_arr / (2.0 * n_arr * c)
    return float(out) if out.ndim == 0 else out


def shg_undepleted_amplitude_V_per_m(E1, L_m, kappa_sh, delta_k_rad_per_m=0.0):
    """
    Undepleted-pump SHG electric-field amplitude ``|E_2(L)| = |kappa_sh| * E_1^2 * L * |sinc(Delta k * L / 2)|`` [V/m].

    Here ``sinc(x) = sin(x) / x`` with ``sinc(0) = 1``.

    Parameters
    ----------
    E1 : float or array_like
        Fundamental electric-field amplitude ``E_1 >= 0`` [V/m].
    L_m : float or array_like
        Interaction length ``L >= 0`` [m].
    kappa_sh : float or array_like
        Second-harmonic coupling coefficient ``kappa_sh`` [1/V].
    delta_k_rad_per_m : float or array_like, optional
        Wavevector mismatch ``Delta k = k_2 - 2 k_1`` [rad/m]. Default ``0.0``.

    Returns
    -------
    E2 : float or ndarray
        Generated second-harmonic field amplitude ``|E_2(L)|`` [V/m].
    """
    e1_arr = _as_finite_float_array(E1, "E1")
    l_arr = _as_finite_float_array(L_m, "L_m")
    kap_arr = _as_finite_float_array(kappa_sh, "kappa_sh")
    dk_arr = _as_finite_float_array(delta_k_rad_per_m, "delta_k_rad_per_m")
    if np.any(e1_arr < 0.0):
        raise ValueError("E1 amplitude must be non-negative.")
    if np.any(l_arr < 0.0):
        raise ValueError("Interaction length L_m must be non-negative.")
    half_phase = 0.5 * dk_arr * l_arr
    # np.sinc(u) evaluates sin(pi * u) / (pi * u)
    sinc_val = np.sinc(half_phase / np.pi)
    out = np.abs(kap_arr) * (e1_arr**2) * l_arr * np.abs(sinc_val)
    return float(out) if out.ndim == 0 else out


def shg_depletion_length_m(E1, kappa_fund, kappa_sh):
    """
    Phase-matched SHG nonlinear depletion length ``L_NL = 1 / (sqrt(kappa_fund * kappa_sh) * E_1)`` [m].

    Parameters
    ----------
    E1 : float or array_like
        Initial fundamental field amplitude ``E_1 > 0`` [V/m].
    kappa_fund : float or array_like
        Fundamental coupling coefficient ``kappa_fund`` [1/V].
    kappa_sh : float or array_like
        Second-harmonic coupling coefficient ``kappa_sh`` [1/V].

    Returns
    -------
    L_NL : float or ndarray
        Depletion length ``L_NL`` [m].
    """
    e1_arr = _as_finite_float_array(E1, "E1")
    k1_arr = _as_finite_float_array(kappa_fund, "kappa_fund")
    k2_arr = _as_finite_float_array(kappa_sh, "kappa_sh")
    if np.any(e1_arr <= 0.0):
        raise ValueError("E1 must be strictly positive.")
    prod = k1_arr * k2_arr
    if np.any(prod <= 0.0):
        raise ValueError("kappa_fund * kappa_sh must be strictly positive.")
    out = 1.0 / (np.sqrt(prod) * e1_arr)
    return float(out) if out.ndim == 0 else out


def shg_depleted_efficiency(length_m, length_nl_m):
    """
    Exact phase-matched depleted-pump SHG conversion efficiency ``eta = tanh^2(L / L_NL)`` [-].

    Parameters
    ----------
    length_m : float or array_like
        Propagation distance ``L >= 0`` [m].
    length_nl_m : float or array_like
        Nonlinear depletion length ``L_NL > 0`` [m].

    Returns
    -------
    eta : float or ndarray
        Power/photon-flux conversion efficiency ``tanh^2(L / L_NL)`` [-].
    """
    l_arr = _as_finite_float_array(length_m, "length_m")
    lnl_arr = _as_finite_float_array(length_nl_m, "length_nl_m")
    if np.any(l_arr < 0.0):
        raise ValueError("length_m must be non-negative.")
    if np.any(lnl_arr <= 0.0):
        raise ValueError("length_nl_m must be strictly positive.")
    out = np.tanh(l_arr / lnl_arr) ** 2
    return float(out) if out.ndim == 0 else out


def pockels_delta_n(chi2_eff, E_b, n):
    """
    Exact electro-optic (Pockels) refractive-index shift ``Delta n = sqrt(n^2 + 2 * chi2_eff * E_b) - n`` [-].

    To first order in ``E_b``, ``Delta n = chi2_eff * E_b / n = -n^3 * r_eff * E_b / 2``.

    Parameters
    ----------
    chi2_eff : float or array_like
        Effective second-order susceptibility ``chi^(2)_eff`` [m/V].
    E_b : float or array_like
        Applied bias electric field ``E_b`` [V/m].
    n : float or array_like
        Unperturbed refractive index ``n > 0`` [-].

    Returns
    -------
    delta_n : float or ndarray
        Electro-optic refractive-index shift ``Delta n`` [-].
    """
    chi_arr = _as_finite_float_array(chi2_eff, "chi2_eff")
    eb_arr = _as_finite_float_array(E_b, "E_b")
    n_arr = _as_finite_float_array(n, "n")
    if np.any(n_arr <= 0.0):
        raise ValueError("Refractive index n must be strictly positive.")
    radicand = n_arr**2 + 2.0 * chi_arr * eb_arr
    if np.any(radicand <= 0.0):
        raise ValueError(
            "Effective permittivity n^2 + 2 * chi2_eff * E_b must be strictly positive."
        )
    out = np.sqrt(radicand) - n_arr
    return float(out) if out.ndim == 0 else out


def pockels_r_m_per_V(chi2_eff, n_i, n_j):
    """
    Linear electro-optic (Pockels) coefficient ``r = -2 * chi2_eff / (n_i^2 * n_j^2)`` [m/V].

    Parameters
    ----------
    chi2_eff : float or array_like
        Effective second-order susceptibility ``chi^(2)_eff`` [m/V].
    n_i : float or array_like
        Principal refractive index ``n_i > 0`` [-].
    n_j : float or array_like
        Principal refractive index ``n_j > 0`` [-].

    Returns
    -------
    r : float or ndarray
        Pockels coefficient ``r`` [m/V].
    """
    chi_arr = _as_finite_float_array(chi2_eff, "chi2_eff")
    ni_arr = _as_finite_float_array(n_i, "n_i")
    nj_arr = _as_finite_float_array(n_j, "n_j")
    if np.any(ni_arr <= 0.0) or np.any(nj_arr <= 0.0):
        raise ValueError("Refractive indices n_i and n_j must be strictly positive.")
    out = -2.0 * chi_arr / (ni_arr**2 * nj_arr**2)
    return float(out) if out.ndim == 0 else out


def fit_axis_wavenumber_rad_per_m(omega, eps_r, dt_s, dz_m):
    """
    Exact 1D leapfrog FIT/FDTD axial wavenumber ``k = (2 / dz) * arcsin(sqrt(eps_r) * dz / (c * dt) * sin(omega * dt / 2))`` [rad/m].

    Parameters
    ----------
    omega : float or array_like
        Angular frequency ``omega > 0`` [rad/s].
    eps_r : float or array_like
        Relative permittivity ``eps_r > 0`` [-].
    dt_s : float or array_like
        Time step ``dt > 0`` [s].
    dz_m : float or array_like
        Grid spacing ``dz > 0`` [m].

    Returns
    -------
    k_rad_per_m : float or ndarray
        Discrete axial wavenumber ``k`` [rad/m].
    """
    omega_arr = _as_finite_float_array(omega, "omega")
    eps_arr = _as_finite_float_array(eps_r, "eps_r")
    dt_arr = _as_finite_float_array(dt_s, "dt_s")
    dz_arr = _as_finite_float_array(dz_m, "dz_m")
    if np.any(omega_arr <= 0.0):
        raise ValueError("omega must be strictly positive.")
    if np.any(eps_arr <= 0.0):
        raise ValueError("eps_r must be strictly positive.")
    if np.any(dt_arr <= 0.0):
        raise ValueError("dt_s must be strictly positive.")
    if np.any(dz_arr <= 0.0):
        raise ValueError("dz_m must be strictly positive.")
    if np.any(omega_arr * dt_arr >= np.pi):
        raise ValueError("omega * dt_s must be < pi (below Nyquist limit).")

    arg = (np.sqrt(eps_arr) * dz_arr / (c * dt_arr)) * np.sin(0.5 * omega_arr * dt_arr)
    if np.any(np.abs(arg) > 1.0):
        raise ValueError(
            "Discrete dispersion argument exceeds 1 in magnitude (evanescent or Courant-unstable)."
        )
    out = (2.0 / dz_arr) * np.arcsin(arg)
    return float(out) if out.ndim == 0 else out


def shg_discrete_couplings_per_V(omega, k_fund, k_sh, chi2_eff, dt_s, dz_m):
    """
    Discrete 1D leapfrog slowly-varying-envelope SHG coupling coefficients ``(kappa_fund, kappa_sh)`` [1/V].

    With discrete prefactor::

        pre(Omega, k) = (2 * sin^2(Omega * dt / 2) / (c * dt)^2) * (dz / sin(k * dz)),

    returns ``kappa_fund = pre(omega, k_fund) * chi2_eff`` and
    ``kappa_sh = pre(2 * omega, k_sh) * chi2_eff / 2``.

    Parameters
    ----------
    omega : float or array_like
        Fundamental angular frequency ``omega > 0`` [rad/s].
    k_fund : float or array_like
        Discrete fundamental wavenumber ``k_fund > 0`` [rad/m].
    k_sh : float or array_like
        Discrete second-harmonic wavenumber ``k_sh > 0`` [rad/m].
    chi2_eff : float or array_like
        Effective second-order susceptibility ``chi^(2)_eff`` [m/V].
    dt_s : float or array_like
        Time step ``dt > 0`` [s].
    dz_m : float or array_like
        Grid spacing ``dz > 0`` [m].

    Returns
    -------
    kappa_fund : float or ndarray
        Discrete fundamental coupling coefficient [1/V].
    kappa_sh : float or ndarray
        Discrete second-harmonic coupling coefficient [1/V].
    """
    omega_arr = _as_finite_float_array(omega, "omega")
    k1_arr = _as_finite_float_array(k_fund, "k_fund")
    k2_arr = _as_finite_float_array(k_sh, "k_sh")
    chi_arr = _as_finite_float_array(chi2_eff, "chi2_eff")
    dt_arr = _as_finite_float_array(dt_s, "dt_s")
    dz_arr = _as_finite_float_array(dz_m, "dz_m")

    if np.any(omega_arr <= 0.0):
        raise ValueError("omega must be strictly positive.")
    if np.any(k1_arr <= 0.0) or np.any(k2_arr <= 0.0):
        raise ValueError("Wavenumbers k_fund and k_sh must be strictly positive.")
    if np.any(dt_arr <= 0.0):
        raise ValueError("dt_s must be strictly positive.")
    if np.any(dz_arr <= 0.0):
        raise ValueError("dz_m must be strictly positive.")

    sin_k1_dz = np.sin(k1_arr * dz_arr)
    sin_k2_dz = np.sin(k2_arr * dz_arr)
    if np.any(np.abs(sin_k1_dz) < 1e-14) or np.any(np.abs(sin_k2_dz) < 1e-14):
        raise ValueError("sin(k * dz_m) must be non-zero.")

    pre_fund = (
        2.0
        * (np.sin(0.5 * omega_arr * dt_arr) ** 2)
        / ((c * dt_arr) ** 2)
        * (dz_arr / sin_k1_dz)
    )
    pre_sh = (
        2.0
        * (np.sin(omega_arr * dt_arr) ** 2)
        / ((c * dt_arr) ** 2)
        * (dz_arr / sin_k2_dz)
    )
    kap_fund = pre_fund * chi_arr
    kap_sh = 0.5 * pre_sh * chi_arr
    if kap_fund.ndim == 0 and kap_sh.ndim == 0:
        return float(kap_fund), float(kap_sh)
    return kap_fund, kap_sh


def shg_lattice_green_sum_m(k_fund, k_sh, dz_m, m):
    """
    Discrete 1D SHG lattice Green's-function sum ``S_m`` [m] at slab node ``m``.

    Evaluates the exact 1D lattice Green's-function sum relating the steady-state
    second-harmonic complex amplitude ``a_{2, m}`` to the fundamental amplitude
    ``a_{1, m}`` via ``a_{2, m} / a_{1, m}^2 = -i * kappa_sh * S_m``::

        S_m = dz * [ (1 - exp(-i * dk * dz * (m + 1))) / (1 - exp(-i * dk * dz))
                     + exp(-i * sig) / (1 - exp(-i * sig)) ],
        dk = k_sh - 2 * k_fund,
        sig = (k_sh + 2 * k_fund) * dz,

    where ``m >= 0`` is the 0-based slab node index at coordinate
    ``z_m = (m + 1/2) * dz`` (``m = 0`` is the first slab node). The first term
    is the forward sum over source nodes ``j = 0..m`` and the second term is the
    Abel-summed backward (bound-wave) sum over source nodes ``j > m``.

    Assumptions:

    * Undepleted pump.
    * Uniform fundamental amplitude ``|a_1|`` across the slab.
    * Second harmonic sees a homogeneous medium across the entry face (index
      matched at ``2 * omega``).
    * Continuous-wave steady state.
    * Slab exit face not yet reached (reflection-free window).

    Parameters
    ----------
    k_fund : float or array_like
        Discrete fundamental wavenumber ``k_1 > 0`` [rad/m].
    k_sh : float or array_like
        Discrete second-harmonic wavenumber ``k_2 > 0`` [rad/m].
    dz_m : float or array_like
        Grid spacing ``dz > 0`` [m].
    m : int or array_like of int
        Non-negative slab node index ``m >= 0`` [-] at ``z_m = (m + 1/2) * dz_m``.

    Returns
    -------
    S_m : complex or ndarray of complex
        Complex lattice Green's-function sum ``S_m`` [m].
    """
    k1_arr = _as_finite_float_array(k_fund, "k_fund")
    k2_arr = _as_finite_float_array(k_sh, "k_sh")
    dz_arr = _as_finite_float_array(dz_m, "dz_m")
    if np.asarray(m).dtype == bool:
        raise ValueError("m must be a non-negative integer, not bool.")
    m_arr = _as_finite_float_array(m, "m")

    if np.any(k1_arr <= 0.0) or np.any(k2_arr <= 0.0):
        raise ValueError("Wavenumbers k_fund and k_sh must be strictly positive.")
    if np.any(dz_arr <= 0.0):
        raise ValueError("dz_m must be strictly positive.")
    if np.any(m_arr < 0.0) or not np.all(np.equal(m_arr, np.floor(m_arr))):
        raise ValueError("m must be a non-negative integer (m >= 0).")

    dk = k2_arr - 2.0 * k1_arr
    sig = (k2_arr + 2.0 * k1_arr) * dz_arr
    denom_fwd = 1.0 - np.exp(-1j * dk * dz_arr)
    denom_bwd = 1.0 - np.exp(-1j * sig)
    if np.any(np.abs(denom_fwd) < 1e-14) or np.any(np.abs(denom_bwd) < 1e-14):
        raise ValueError("1 - exp(-i * (k_sh +- 2 * k_fund) * dz_m) must be non-zero.")

    fwd = (1.0 - np.exp(-1j * dk * dz_arr * (m_arr + 1.0))) / denom_fwd
    bwd = np.exp(-1j * sig) / denom_bwd
    out = dz_arr * (fwd + bwd)
    return complex(out) if out.ndim == 0 else out


class PeriodicPoling:
    """
    Periodic ``+-1`` domain poling (quasi-phase matching) along one grid axis.

    Models a periodic square-wave sign profile ``s(u) in {-1, +1}`` with period
    ``P = period_m`` [m], duty cycle ``D = duty`` [-], and phase origin
    ``origin_m`` [m] along coordinate axis ``axis``::

        s(x) = +1  for  origin_m + m * P <= x < origin_m + (m + D) * P,
        s(x) = -1  for  origin_m + (m + D) * P <= x < origin_m + (m + 1) * P,

    for every integer ``m``.

    Parameters
    ----------
    period_m : float
        Poling period ``P > 0`` [m].
    duty : float, optional
        Fraction ``0 < D < 1`` [-] of each period with sign ``+1``. Default ``0.5``.
    axis : {'x', 'y', 'z', 0, 1, 2}, optional
        Grid axis along which the poling varies. Default ``'z'``.
    origin_m : float, optional
        Coordinate origin [m] of the ``+1`` domain start. Default ``0.0``.

    Attributes
    ----------
    period_m : float
        Poling period ``P`` [m].
    duty : float
        Duty cycle ``D`` [-].
    axis : str or int
        Axis specifier passed at construction.
    axis_index : int
        Integer axis index in ``{0, 1, 2}``.
    origin_m : float
        Coordinate origin [m].
    """

    def __init__(self, period_m, duty=0.5, axis="z", origin_m=0.0):
        p = float(period_m)
        if period_m is True or period_m is False or not np.isfinite(p) or p <= 0.0:
            raise ValueError(f"period_m must be finite and > 0, got {period_m!r}.")

        d = float(duty)
        if duty is True or duty is False or not np.isfinite(d) or not (0.0 < d < 1.0):
            raise ValueError(f"duty must satisfy 0 < duty < 1, got {duty!r}.")

        o = float(origin_m)
        if origin_m is True or origin_m is False or not np.isfinite(o):
            raise ValueError(f"origin_m must be finite, got {origin_m!r}.")

        axis_map = {"x": 0, "y": 1, "z": 2, 0: 0, 1: 1, 2: 2}
        if axis is True or axis is False or axis not in axis_map:
            raise ValueError(f"axis must be 'x', 'y', 'z', 0, 1, or 2, got {axis!r}.")
        ax_idx = axis_map[axis]

        self.period_m = p
        self.duty = d
        self.axis = axis
        self.axis_index = ax_idx
        self.origin_m = o

    def _antiderivative(self, coord_m):
        """Continuous antiderivative ``Prim(x)`` [m] of the ``+-1`` square wave."""
        u = coord_m - self.origin_m
        n = np.floor(u / self.period_m)
        r = u - n * self.period_m
        dp = self.duty * self.period_m
        g = np.where(r < dp, r, 2.0 * dp - r)
        return n * self.period_m * (2.0 * self.duty - 1.0) + g

    def __call__(self, x_m, y_m, z_m):
        """
        Evaluate the ``+-1`` poling sign at coordinates ``(x_m, y_m, z_m)``.

        Parameters
        ----------
        x_m, y_m, z_m : array_like
            Cartesian coordinates [m] (broadcast to a common shape).

        Returns
        -------
        s : ndarray of float
            Poling sign in ``{-1.0, +1.0}`` [-].
        """
        bx, by, bz = np.broadcast_arrays(
            np.asarray(x_m, dtype=float),
            np.asarray(y_m, dtype=float),
            np.asarray(z_m, dtype=float),
        )
        coord = (bx, by, bz)[self.axis_index]
        if not np.all(np.isfinite(coord)):
            raise ValueError("Coordinates passed to PeriodicPoling must be finite.")
        u = coord - self.origin_m
        n = np.floor(u / self.period_m)
        r = u - n * self.period_m
        return np.asarray(
            np.where(r < self.duty * self.period_m, 1.0, -1.0), dtype=float
        )

    def cell_average(self, lo_m, hi_m):
        """
        Exact mean of the ``+-1`` square wave over intervals ``[lo_m, hi_m]``.

        Parameters
        ----------
        lo_m, hi_m : array_like
            Lower and upper interval bounds [m] along ``axis`` (``lo_m < hi_m``
            elementwise).

        Returns
        -------
        mean : ndarray of float
            Exact interval mean ``(Prim(hi_m) - Prim(lo_m)) / (hi_m - lo_m)``
            in ``[-1, 1]`` [-].
        """
        lo, hi = np.broadcast_arrays(
            np.asarray(lo_m, dtype=float),
            np.asarray(hi_m, dtype=float),
        )
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("lo_m and hi_m must be finite.")
        if np.any(lo >= hi):
            raise ValueError("cell_average requires lo_m < hi_m elementwise.")
        return np.asarray(
            (self._antiderivative(hi) - self._antiderivative(lo)) / (hi - lo),
            dtype=float,
        )

    def __repr__(self):
        return (
            f"PeriodicPoling(period_m={self.period_m!r}, duty={self.duty!r}, "
            f"axis={self.axis!r}, origin_m={self.origin_m!r})"
        )


class Chi2Material(KerrMaterial):
    """
    Second-order (``chi^(2)``) and optional third-order Kerr/Raman (``chi^(3)``)
    nonlinear optical material for `SolverFIT3D`.

    Models the instantaneous second-order constitutive relation in SI units
    alongside optional linear dispersive poles, static conductivity, instantaneous
    electronic Kerr nonlinearity, delayed Raman response, domain poling, and a
    prescribed low-frequency / electro-optic bias field::

        D_i(t) = epsilon_0 eps_inf,i E_i(t) + P_lin,i(t) + P_NL,i(t),
        P_NL,i(t) / epsilon_0 = s(r) sum_{j, k} chi2_{i j k} E_j(t) E_k(t)
                                + 2 s(r) sum_{j, k} chi2_eo_{i j k} E_j(t) E_b,k g(t)
                                + chi^(3) [ (1 - f_R) |E(t)|^2 + f_R S(t) ] E_i(t),

    where ``chi^(2) = 2 d`` [m/V] in the grid frame is obtained by rotating the
    crystal-frame susceptibility tensor with orthogonal matrix ``R`` whose columns
    are the crystal axes in the grid coordinate system.

    Parameters
    ----------
    eps_inf : float or array_like of shape (3,), optional
        High-frequency relative permittivity ``eps_inf > 0`` [-], either a scalar
        or three principal values in the crystal frame. Birefringent principal
        values require ``rotation`` to be a signed axis permutation. Default ``1.0``.
    chi3 : float, optional
        Isotropic third-order susceptibility ``chi^(3)`` [m^2/V^2]. Default ``0.0``.
    d_pm_per_V : array_like of shape (3, 6), optional
        Voigt-contracted second-order nonlinear optical tensor ``d_{i l}`` [pm/V]
        in the crystal frame (converted via ``chi2 = 2 * d * 1e-12`` [m/V]).
        Specify either ``d_pm_per_V`` or ``chi2_m_per_V``, not both.
    chi2_m_per_V : array_like of shape (3, 3, 3), optional
        Third-rank second-order susceptibility tensor ``chi^(2)_{i j k}`` [m/V]
        in the crystal frame. Specify either ``d_pm_per_V`` or ``chi2_m_per_V``,
        not both.
    rotation : array_like of shape (3, 3), optional
        Crystal-to-grid orthogonal rotation matrix ``R`` [-] whose columns are the
        crystal unit axes expressed in the grid coordinate frame. Defaults to the
        ``3 x 3`` identity matrix.
    kleinman : {'raise', 'symmetrize'}, optional
        Policy for enforcing full permutation (Kleinman) symmetry of ``chi^(2)``
        required for energy conservation of an instantaneous ``chi^(2)`` medium:
        - ``'raise'`` (default): raise `ValueError` if
          ``kleinman_defect(chi2) > 1e-9``.
        - ``'symmetrize'``: replace the tensor by ``symmetrize_chi2(chi2)`` and log
          the removed asymmetric fraction.
    stencil : {'octant', 'edge'}, optional
        Spatial discretization stencil for ``chi^(2)`` coupling:
        - ``'octant'`` (default): full tensor coupling via cell-octant corner
          averaging (`coupling='octant'`).
        - ``'edge'``: per-edge diagonal coupling keeping only ``chi2_xxx``,
          ``chi2_yyy``, ``chi2_zzz`` in the grid frame (`coupling='edge'`).
    poling : None, PeriodicPoling, or callable, optional
        Spatial poling sign profile ``s(r) in [-1, 1]`` [-]. Either ``None``
        (uniform ``+1``), a :class:`PeriodicPoling` instance (exact cell-averaged
        poling), or a callable ``s(x_m, y_m, z_m)`` evaluated at cell centres.
        Default ``None``.
    bias_field_V_per_m : array_like of shape (3,), optional
        Prescribed uniform bias electric field ``E_b`` [V/m] in the grid frame
        (requires ``stencil='octant'``). Default ``None``.
    bias_envelope : callable, optional
        Dimensionless time envelope ``g(t_s)`` [-] multiplying ``bias_field_V_per_m``
        at time ``t_s`` [s]. Default ``None`` (constant ``1.0``).
    chi2_eo_m_per_V : array_like of shape (3, 3, 3), optional
        Electro-optic susceptibility tensor ``chi^(2)_eo`` [m/V] in the crystal
        frame, symmetric in its first two indices within ``1e-12`` relative.
        Rotated into the grid frame like ``chi2_m_per_V``; defaults to
        ``chi2_grid_m_per_V``.
    max_sweeps : int, optional
        Maximum outer fixed-point / Newton sweeps per time step for the octant
        solver (``>= 1``). Default ``50``.
    **kerr_kwargs
        Additional keyword arguments forwarded to :class:`~wakis.nonlinear.KerrMaterial`
        (``n2`` [m^2/W], ``f_R`` [-], ``tau_1`` [s], ``tau_2`` [s], ``omega_R`` [rad/s],
        ``gamma_R`` [rad/s], ``poles``, ``sigma`` [S/m], ``method`` [str],
        ``max_iter`` [int], ``tol`` [-], ``cpml_taper_cells`` [int],
        ``degeneracy_factor`` [-], ``name`` [str]).

    Attributes
    ----------
    eps_inf : float
        Minimum principal high-frequency relative permittivity ``min(eps_inf)`` [-].
    eps_inf_axes_grid : ndarray, shape (3,)
        High-frequency relative permittivity along each grid axis ``(x, y, z)`` [-].
    chi2_crystal_m_per_V : ndarray, shape (3, 3, 3)
        Second-order susceptibility tensor in the crystal frame [m/V].
    rotation : ndarray, shape (3, 3)
        Crystal-to-grid orthogonal rotation matrix ``R`` [-].
    chi2_grid_m_per_V : ndarray, shape (3, 3, 3)
        Second-order susceptibility tensor in the grid frame [m/V].
    chi2_aaa_m_per_V : ndarray, shape (3,)
        Diagonal per-axis susceptibilities
        ``[chi2_xxx, chi2_yyy, chi2_zzz]`` in the grid frame [m/V].
    stencil : str
        Selected spatial stencil (``'edge'`` or ``'octant'``).
    poling : None, PeriodicPoling, or callable
        Domain poling specification.
    bias_field_V_per_m : ndarray of shape (3,) or None
        Prescribed grid-frame bias electric field [V/m], or ``None``.
    bias_envelope : callable or None
        Time envelope ``g(t_s)`` [-] for the bias field.
    chi2_eo_grid_m_per_V : ndarray, shape (3, 3, 3)
        Electro-optic susceptibility tensor in the grid frame [m/V].
    max_sweeps : int
        Maximum octant sweeps per step.
    """

    def __init__(
        self,
        eps_inf=1.0,
        chi3=0.0,
        *,
        d_pm_per_V=None,
        chi2_m_per_V=None,
        rotation=None,
        kleinman="raise",
        stencil="octant",
        poling=None,
        bias_field_V_per_m=None,
        bias_envelope=None,
        chi2_eo_m_per_V=None,
        max_sweeps=50,
        **kerr_kwargs,
    ):
        if d_pm_per_V is not None and chi2_m_per_V is not None:
            raise ValueError(
                "Specify either d_pm_per_V (chi2 = 2 d) or chi2_m_per_V, not both."
            )
        if d_pm_per_V is None and chi2_m_per_V is None:
            raise ValueError(
                "One of d_pm_per_V (in pm/V) or chi2_m_per_V (in m/V) is required."
            )

        if d_pm_per_V is not None:
            d_arr = _as_finite_float_array(d_pm_per_V, "d_pm_per_V")
            tensor = voigt_to_chi2(1.0e-12 * d_arr)
        else:
            tensor = _validate_chi2_tensor(chi2_m_per_V).copy()

        if kleinman == "symmetrize":
            defect = kleinman_defect(tensor)
            tensor = symmetrize_chi2(tensor)
            if defect > 0.0:
                logger.info(
                    "Chi2Material(kleinman='symmetrize'): removed relative Kleinman "
                    "asymmetry fraction %.3e.",
                    defect,
                )
        elif kleinman == "raise":
            defect = kleinman_defect(tensor)
            if defect > 1.0e-9:
                raise ValueError(
                    f"chi2 tensor violates Kleinman (full permutation) symmetry by {defect:.3e} (relative). "
                    "An instantaneous chi2 that is not fully symmetric is an active medium "
                    "(it does not conserve energy). Pass kleinman='symmetrize' or use the dispersive model."
                )
        else:
            raise ValueError(
                f"Unknown kleinman policy {kleinman!r}; expected 'raise' or 'symmetrize'."
            )

        self.chi2_crystal_m_per_V = tensor
        self.rotation = (
            np.eye(3, dtype=float)
            if rotation is None
            else _as_finite_float_array(rotation, "rotation").copy()
        )
        self.chi2_grid_m_per_V = rotate_chi2(tensor, self.rotation)

        if stencil not in ("edge", "octant"):
            raise ValueError(
                f"Unknown stencil {stencil!r}; expected 'edge' or 'octant'."
            )

        if stencil == "edge":
            chi_max = float(np.max(np.abs(self.chi2_grid_m_per_V)))
            off_diag = self.chi2_grid_m_per_V.copy()
            off_diag[0, 0, 0] = 0.0
            off_diag[1, 1, 1] = 0.0
            off_diag[2, 2, 2] = 0.0
            v = float(np.max(np.abs(off_diag)))
            if v > 1.0e-12 * chi_max:
                raise ValueError(
                    "stencil='edge' keeps only chi2_xxx, chi2_yyy, chi2_zzz; "
                    f"the tensor in the grid frame has cross-component terms up to {v:.3e} m/V. "
                    "Use stencil='octant'."
                )

        eps_arr = np.asarray(eps_inf, dtype=float)
        if eps_inf is True or eps_inf is False:
            raise ValueError(f"eps_inf must be > 0, got {eps_inf!r}.")
        if eps_arr.ndim == 0:
            eps_val = float(eps_arr)
            if not np.isfinite(eps_val) or eps_val <= 0.0:
                raise ValueError(f"eps_inf must be > 0, got {eps_inf!r}.")
            eps_crys = np.full(3, eps_val, dtype=float)
        elif eps_arr.shape == (3,):
            if not np.all(np.isfinite(eps_arr)) or np.any(eps_arr <= 0.0):
                raise ValueError(
                    f"eps_inf principal values must be finite and > 0, got {eps_inf!r}."
                )
            eps_crys = eps_arr.copy()
        else:
            raise ValueError(
                f"eps_inf must be a positive scalar or a 3-vector of principal values, got shape {eps_arr.shape}."
            )

        if not np.all(eps_crys == eps_crys[0]):
            abs_r = np.abs(self.rotation)
            near_zero = abs_r <= 1.0e-12
            near_one = np.abs(abs_r - 1.0) <= 1.0e-12
            is_perm = (
                bool(np.all(near_zero | near_one))
                and bool(np.all(np.sum(near_one, axis=0) == 1))
                and bool(np.all(np.sum(near_one, axis=1) == 1))
            )
            if not is_perm:
                raise NotImplementedError(
                    "Birefringent eps_inf needs the crystal axes on the grid axes (rotation must be a signed "
                    "permutation); rotated linear birefringence requires the merged tensor solve (planned)."
                )
            eps_axes_grid = np.array(
                [
                    eps_crys[int(np.argmax(np.abs(self.rotation[a, :])))]
                    for a in range(3)
                ],
                dtype=float,
            )
        else:
            eps_axes_grid = np.full(3, float(eps_crys[0]), dtype=float)

        eps_inf_min = float(np.min(eps_crys))

        if (
            poling is not None
            and not isinstance(poling, PeriodicPoling)
            and not callable(poling)
        ):
            raise TypeError(
                f"poling must be None, a PeriodicPoling, or a callable, got {type(poling).__name__}."
            )
        self.poling = poling

        if bias_field_V_per_m is not None:
            if stencil == "edge":
                raise ValueError(
                    "A prescribed bias (bias_field_V_per_m) requires stencil='octant'; "
                    "the per-edge stencil keeps only chi2_xxx, chi2_yyy, chi2_zzz."
                )
            bias_arr = _as_finite_float_array(bias_field_V_per_m, "bias_field_V_per_m")
            if bias_arr.shape != (3,):
                raise ValueError(
                    f"bias_field_V_per_m must have shape (3,), got {bias_arr.shape}."
                )
            self.bias_field_V_per_m = bias_arr.copy()
        else:
            self.bias_field_V_per_m = None

        if bias_envelope is not None and not callable(bias_envelope):
            raise TypeError(
                f"bias_envelope must be callable or None, got {type(bias_envelope).__name__}."
            )
        self.bias_envelope = bias_envelope

        if chi2_eo_m_per_V is None:
            self.chi2_eo_grid_m_per_V = self.chi2_grid_m_per_V.copy()
        else:
            eo_crys = _validate_chi2_tensor(
                chi2_eo_m_per_V, name="chi2_eo_m_per_V"
            ).copy()
            eo_max = float(np.max(np.abs(eo_crys)))
            if eo_max > 0.0:
                asym = float(
                    np.max(np.abs(eo_crys - np.transpose(eo_crys, (1, 0, 2))))
                )
                if asym > 1.0e-12 * eo_max:
                    raise ValueError(
                        "chi2_eo_m_per_V must be symmetric in its first two indices "
                        f"within 1e-12 relative, got {asym / eo_max:.3e}."
                    )
            self.chi2_eo_grid_m_per_V = rotate_chi2(eo_crys, self.rotation)

        if (
            max_sweeps is True
            or max_sweeps is False
            or int(max_sweeps) != max_sweeps
            or int(max_sweeps) < 1
        ):
            raise ValueError(
                f"max_sweeps must be an integer >= 1, got {max_sweeps!r}."
            )
        self.max_sweeps = int(max_sweeps)

        method = kerr_kwargs.pop("method", "newton")
        if method != "newton":
            raise ValueError(
                "chi2 media support method='newton' only: 'explicit_ade' is not "
                "time-centred and injects energy; 'fixed_point' is superseded by the octant sweeps."
            )

        coupling = kerr_kwargs.pop("coupling", stencil)
        if coupling != stencil:
            raise ValueError(
                "chi2 media support coupling='edge' (stencil='edge') or "
                f"coupling='octant' (stencil='octant') only, got {coupling!r}."
            )

        super().__init__(
            eps_inf=eps_inf_min,
            chi3=chi3,
            method="newton",
            coupling=stencil,
            **kerr_kwargs,
        )

        self.eps_inf_axes_grid = eps_axes_grid
        self.stencil = stencil
        self.chi2_aaa_m_per_V = np.array(
            [
                self.chi2_grid_m_per_V[0, 0, 0],
                self.chi2_grid_m_per_V[1, 1, 1],
                self.chi2_grid_m_per_V[2, 2, 2],
            ],
            dtype=float,
        )

    @property
    def has_chi2(self):
        """True if any component of ``chi2_grid_m_per_V`` is non-zero."""
        return bool(np.any(self.chi2_grid_m_per_V != 0.0))

    @property
    def has_structure_shortcut(self):
        """
        True iff the octant update reduces to the per-edge closed form (spec 4.2).

        Holds when every off-diagonal ``chi2_grid[a, j, k]`` with ``(j, k) != (a, a)``
        is zero, ``chi3_eff == 0``, and any prescribed bias has a diagonal
        ``sum_k chi2_eo_grid[a, b, k] E_b,k`` contraction (zero for ``b != a``).
        """
        off = self.chi2_grid_m_per_V.copy()
        off[0, 0, 0] = 0.0
        off[1, 1, 1] = 0.0
        off[2, 2, 2] = 0.0
        if np.any(off != 0.0) or self.chi3_eff != 0.0:
            return False
        if self.bias_field_V_per_m is not None:
            g_mat = np.sum(
                self.chi2_eo_grid_m_per_V * self.bias_field_V_per_m[None, None, :],
                axis=2,
            )
            off_g = g_mat - np.diag(np.diag(g_mat))
            if np.any(off_g != 0.0):
                return False
        return True

    def bias_matrix(self, t_s=0.0):
        """
        Evaluate the dimensionless electro-optic bias matrix ``G(t_s)`` at time ``t_s`` [s].

        Parameters
        ----------
        t_s : float, optional
            Simulation time [s]. Default ``0.0``.

        Returns
        -------
        G : ndarray of shape (3, 3) or None
            ``G_{a b} = sum_k chi2_eo_grid[a, b, k] * bias_field_V_per_m[k] * g(t_s)`` [-],
            or ``None`` if ``bias_field_V_per_m`` is ``None``.
        """
        if self.bias_field_V_per_m is None:
            return None
        g_val = (
            1.0
            if self.bias_envelope is None
            else float(self.bias_envelope(float(t_s)))
        )
        if not np.isfinite(g_val):
            raise ValueError(
                f"bias_envelope({t_s!r}) returned non-finite value {g_val!r}."
            )
        return np.sum(
            self.chi2_eo_grid_m_per_V
            * (self.bias_field_V_per_m * g_val)[None, None, :],
            axis=2,
        )

    def critical_field_V_per_m(self):
        """
        Sufficient electric-field bound ``E_crit = eps_inf / (2 * ||chi2||_F)`` [V/m]
        for monotonicity of ``D(E)``.

        Returns
        -------
        E_crit : float
            Critical electric field magnitude [V/m].
        """
        return chi2_critical_field_V_per_m(self.eps_inf, self.chi2_grid_m_per_V)

    def is_stable(self, dt, courant=1.0, max_E=0.0):
        """
        Verify whether timestep ``dt`` [s] resolves linear/Raman poles and satisfies
        the frozen-coefficient CFL condition under ``chi^(2)`` and ``chi^(3)``.

        Under the frozen-coefficient small-signal approximation around a background
        electric field of magnitude ``|E| <= max_E`` [V/m], the small-signal
        differential relative permittivity ``(1 / epsilon_0) dD / dE`` is lowered
        by up to ``2 * ||chi^(2)||_F * |E|`` on one half-cycle for either sign of
        ``chi^(2)`` (and by ``3 * (1 - f_R) * |chi^(3)| * |E|^2`` when
        ``chi^(3) < 0``), raising the local wave speed to ``c / sqrt(eps_min)``.

        Parameters
        ----------
        dt : float
            Solver timestep ``dt`` [s].
        courant : float, optional
            Vacuum Courant number ``c * dt * sqrt(sum_i 1 / dx_i^2)`` [-].
            Default ``1.0``.
        max_E : float, optional
            Expected peak electric-field magnitude ``max_E >= 0`` [V/m] for the
            frozen-coefficient CFL and monotonicity check. Default ``0.0``.

        Returns
        -------
        stable : bool
            True if ``dt`` and ``courant`` satisfy linear, Raman, and
            amplitude-dependent ``chi^(2)``/``chi^(3)`` stability bounds.
        """
        if not KerrMaterial.is_stable(self, dt, courant=courant, max_E=max_E):
            return False
        max_e = float(max_E)
        if max_e > 0.0:
            frob_chi2 = float(np.sqrt(np.sum(self.chi2_grid_m_per_V**2)))
            eps_min = (
                self.eps_inf
                - 2.0 * frob_chi2 * max_e
                + 3.0 * (1.0 - self.f_R) * min(self.chi3_eff, 0.0) * (max_e**2)
            )
            if eps_min <= 0.0 or courant > np.sqrt(eps_min) * (1.0 + 1.0e-12):
                return False
        return True

    def __repr__(self):
        label = f"{self.name}: " if self.name else ""
        frob = float(np.sqrt(np.sum(self.chi2_grid_m_per_V**2)))
        return (
            f"Chi2Material({label}eps_inf={self.eps_inf:.6g}, "
            f"||chi2||_F={frob:.6g} m/V, chi3={self.chi3:.6g}, "
            f"stencil={self.stencil!r})"
        )
