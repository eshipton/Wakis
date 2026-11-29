# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Mie scattering by a perfectly conducting (PEC) sphere.

Implements the PEC limit (``|m| -> inf``) of the Lorenz-Mie series following
Bohren & Huffman (1983), chapter 4, with the Wiscombe (1980) truncation rule:

.. math::

    a_n(x) = \\frac{\\psi_n'(x)}{\\xi_n'(x)}, \\qquad
    b_n(x) = \\frac{\\psi_n(x)}{\\xi_n(x)}, \\qquad n = 1, \\dots, N,

where :math:`\\psi_n(x) = x j_n(x)`, :math:`\\chi_n(x) = -x y_n(x)` and
:math:`\\xi_n(x) = \\psi_n(x) - i \\chi_n(x)` are the Riccati-Bessel functions.

References
----------
C. F. Bohren, D. R. Huffman, Absorption and Scattering of Light by Small
Particles, Wiley (1983), 10.1002/9783527618156 (ch. 4; PEC limit taken in
this brief).
W. J. Wiscombe, Improved Mie scattering algorithms, Appl. Opt. 19(9), 1505
(1980), 10.1364/AO.19.001505.
"""

import numpy as np
from scipy.constants import c as c0
from scipy.special import spherical_jn, spherical_yn

__all__ = [
    "pec_sphere_coefficients",
    "pec_sphere_efficiencies",
    "pec_sphere_rcs_m2",
]


def _n_stop(x):
    """Default series truncation N = floor(x + 4 x^(1/3) + 2) + 10."""
    return int(np.floor(x + 4.0 * x ** (1.0 / 3.0) + 2.0)) + 10


def _backscatter_sum(n, a, b):
    """Complex backscattering modal sum sum_n (2n + 1) (-1)^n (a_n - b_n)."""
    return np.sum((2 * n + 1) * (-1.0) ** n * (a - b))


def pec_sphere_coefficients(x, n_terms=None):
    """
    Mie scattering coefficients ``a_n`` and ``b_n`` of a PEC sphere.

    Computed in the Bohren & Huffman ``exp(-i w t)`` convention from
    Riccati-Bessel functions :math:`\\psi_n(x) = x j_n(x)`,
    :math:`\\chi_n(x) = -x y_n(x)` and :math:`\\xi_n = \\psi_n - i \\chi_n`:
    :math:`a_n = \\psi_n'(x) / \\xi_n'(x)` and
    :math:`b_n = \\psi_n(x) / \\xi_n(x)`.

    Parameters
    ----------
    x : float
        Size parameter ``k a`` [dimensionless], with ``k`` the vacuum
        wavenumber [rad/m] and ``a`` the sphere radius [m]. Must be positive.
    n_terms : int, optional
        Number of multipole terms ``N``. Default is
        ``floor(x + 4 x^(1/3) + 2) + 10``.

    Returns
    -------
    a, b : ndarray of complex
        Electric and magnetic multipole coefficients for ``n = 1 ... N``
        [dimensionless].
    """
    x = float(x)
    if x <= 0.0:
        raise ValueError("Size parameter x must be > 0.")
    n_stop = _n_stop(x) if n_terms is None else int(n_terms)
    if n_stop < 1:
        raise ValueError("n_terms must be >= 1.")
    n = np.arange(1, n_stop + 1)
    jn = spherical_jn(n, x)
    jnp = spherical_jn(n, x, derivative=True)
    yn = spherical_yn(n, x)
    ynp = spherical_yn(n, x, derivative=True)
    psi = x * jn
    psip = jn + x * jnp
    chi = -x * yn
    chip = -(yn + x * ynp)
    xi = psi - 1j * chi
    xip = psip - 1j * chip
    return psip / xip, psi / xi


def _efficiencies_scalar(x):
    """Scalar helper returning (q_ext, q_sca, q_back) at size parameter x."""
    a, b = pec_sphere_coefficients(x)
    n = np.arange(1, a.size + 1)
    w = 2 * n + 1
    q_sca = float(2.0 / x**2 * np.sum(w * (np.abs(a) ** 2 + np.abs(b) ** 2)))
    q_ext = float(2.0 / x**2 * np.sum(w * (a.real + b.real)))
    q_back = float(np.abs(_backscatter_sum(n, a, b)) ** 2 / x**2)
    return q_ext, q_sca, q_back


def pec_sphere_efficiencies(x):
    """
    Extinction, scattering and monostatic backscattering efficiencies of a PEC sphere.

    Each efficiency is the corresponding cross section divided by the geometric
    cross section :math:`\\pi a^2`. In particular,
    :math:`Q_{\\mathrm{back}} = \\sigma_{\\mathrm{back}} / (\\pi a^2)`.

    Parameters
    ----------
    x : float or array_like
        Size parameter(s) ``k a`` [dimensionless].

    Returns
    -------
    q_ext, q_sca, q_back : float or ndarray
        Extinction, scattering and backscattering efficiencies [dimensionless],
        matching the shape of ``x``.
    """
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.array([_efficiencies_scalar(float(xi)) for xi in x_arr.ravel()])
    out = out.T.reshape(3, *x_arr.shape)
    if np.ndim(x) == 0:
        return tuple(float(v[0]) for v in out)
    return tuple(out)


def pec_sphere_rcs_m2(radius_m, freq_hz):
    """
    Monostatic co-polarised radar cross section (RCS) of a PEC sphere in vacuum.

    Parameters
    ----------
    radius_m : float
        Sphere radius ``a`` [m]. Must be positive.
    freq_hz : float or array_like
        Frequency or frequencies ``f`` [Hz].

    Returns
    -------
    ndarray
        Monostatic radar cross section
        :math:`\\sigma = Q_{\\mathrm{back}}(2\\pi f a / c_0) \\pi a^2` [m^2].
    """
    radius_m = float(radius_m)
    if radius_m <= 0.0:
        raise ValueError("radius_m must be > 0.")
    freq_arr = np.asarray(freq_hz, dtype=float)
    x = 2.0 * np.pi * freq_arr * radius_m / c0
    _, _, q_back = pec_sphere_efficiencies(x)
    return np.asarray(q_back, dtype=float) * (np.pi * radius_m**2)
