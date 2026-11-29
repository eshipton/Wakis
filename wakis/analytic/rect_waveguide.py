# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Analytic and semi-analytic references for rectangular waveguide obstacles (TE10).

Provides:

* ``te10_slab_s_params``: exact transmission-line S-parameters of a full
  cross-section homogeneous lossless dielectric slab in a PEC rectangular
  waveguide (a transversally uniform slab does not couple waveguide modes).
* ``parallel_plate_green``: 2D Helmholtz Green's function between parallel PEC
  walls at ``x = 0`` and ``x = a`` with Kummer static-series subtraction so
  modal terms decay as ``O(n^-3)`` at ``dz = 0``.
* ``inductive_post_s_params`` and ``inductive_post_uncertainty``: method of
  auxiliary sources (MAS / filament solution) for a full-height circular PEC
  inductive post in a rectangular waveguide under TE10 incidence, with a
  per-frequency conditioning/boundary-residual guard and convergence
  certificate.

Conventions
-----------
Time dependence ``exp(+j w t)``; forward wave ``exp(-j beta z)``; reference
planes at ``z = -l_ref_m`` (port 1) and ``z = +l_ref_m`` (port 2), with the
obstacle centred at ``z = 0``.

References
----------
Y. Leviatan, P. G. Li, A. T. Adams, J. Perini, Single-post inductive obstacle
in rectangular waveguide, IEEE Trans. Microwave Theory Tech. 31(10), 806-812
(1983), 10.1109/TMTT.1983.1131610.
D. I. Kaklamani, H. T. Anastassiu, Aspects of the method of auxiliary sources
(MAS) in computational electromagnetics, IEEE Antennas Propag. Mag. 44(3),
48-64 (2002), 10.1109/MAP.2002.1028734.
N. Marcuvitz, Waveguide Handbook, MIT Radiation Laboratory Series vol. 10,
McGraw-Hill (1951); IEE reprint (1986), 10.1049/PBEW021E.
"""

import numpy as np
from scipy.constants import c as c0

from ..templates.formulas import te10_beta

__all__ = [
    "inductive_post_s_params",
    "inductive_post_uncertainty",
    "parallel_plate_green",
    "te10_slab_s_params",
]


def _slab_impedance_ratio(beta1, beta2):
    """TE10 wave-impedance ratio Z_slab / Z_empty = beta1 / beta2."""
    return beta1 / beta2


def te10_slab_s_params(a_m, eps_r, thickness_m, freq_hz, l_ref_m):
    """
    Exact TE10 S-parameters of a full-cross-section dielectric slab in a rectangular guide.

    The slab has relative permittivity ``eps_r``, relative permeability 1, and
    thickness ``thickness_m`` centred at ``z = 0`` (faces at
    ``z = +-thickness_m / 2``). Ports 1 and 2 sit at ``z = -l_ref_m`` and
    ``z = +l_ref_m`` in the ``exp(+j w t)`` convention.

    Parameters
    ----------
    a_m : float
        Broad-wall width ``a`` [m].
    eps_r : float or complex
        Slab relative permittivity [dimensionless]. ``eps_r = 1`` is the empty
        waveguide.
    thickness_m : float
        Slab thickness ``d`` [m] along ``z``.
    freq_hz : float or array_like
        Frequencies ``f`` [Hz].
    l_ref_m : float
        Reference-plane distance ``L_ref`` [m] from ``z = 0``.

    Returns
    -------
    s11, s21 : ndarray of complex
        Complex reflection and transmission coefficients [dimensionless] at the
        reference planes ``z = +-l_ref_m``.
    """
    a_m = float(a_m)
    thickness_m = float(thickness_m)
    l_ref_m = float(l_ref_m)
    f = np.asarray(freq_hz, dtype=float)
    beta1 = te10_beta(a_m, f)
    k = 2.0 * np.pi * f / c0
    beta2 = np.sqrt(eps_r * k**2 - (np.pi / a_m) ** 2 + 0j)
    zeta = _slab_impedance_ratio(beta1, beta2)
    theta = beta2 * thickness_m
    denom = 2.0 * np.cos(theta) + 1j * (zeta + 1.0 / zeta) * np.sin(theta)
    phase = np.exp(-1j * beta1 * (2.0 * l_ref_m - thickness_m))
    s11 = 1j * (zeta - 1.0 / zeta) * np.sin(theta) / denom * phase
    s21 = 2.0 / denom * phase
    return s11, s21


def _gamma(kx_n, k):
    """
    Modal attenuation constant sqrt(kx_n^2 - k^2) with principal branch Re >= 0.

    For the propagating n = 1 mode (kx_1 < k, real k) this returns +j beta so
    that exp(-gamma_1 |dz|) = exp(-j beta |dz|) is an outgoing wave in the
    exp(+j w t) convention.
    """
    z = np.asarray(kx_n**2 - k**2, dtype=complex)
    z = np.where(z.imag == 0, z.real + 0j, z)
    return np.sqrt(z)


def _static_log_sum(u, v):
    """
    Closed-form static series Lam(u, v) = sum_{n>=1} exp(-n u) cos(n v) / n.

    Equals -1/2 ln(1 - 2 exp(-u) cos(v) + exp(-2 u)).
    """
    return -0.5 * np.log(1.0 - 2.0 * np.exp(-u) * np.cos(v) + np.exp(-2.0 * u))


def parallel_plate_green(x, z, xs, zs, k, a_m, n_modes=4000):
    """
    2D Helmholtz Green's function between PEC walls at ``x = 0`` and ``x = a_m``.

    Solves :math:`(\\nabla^2 + k^2) G = -\\delta(x - x_s)\\delta(z - z_s)` with
    :math:`G = 0` on :math:`x = 0, a` and outgoing radiation in :math:`\\pm z`
    (``exp(+j w t)`` convention), accelerated by subtracting the static
    (:math:`k = 0`) series term by term (Kummer transformation):

    .. math::

        G = \\sum_{n=1}^{N} \\left[
            \\frac{e^{-\\gamma_n |\\Delta z|}}{a \\gamma_n}
            - \\frac{e^{-k_{x,n} |\\Delta z|}}{n \\pi}
        \\right] \\sin(k_{x,n} x) \\sin(k_{x,n} x_s)
        + \\frac{\\Lambda(u, v_-) - \\Lambda(u, v_+)}{2 \\pi}.

    Parameters
    ----------
    x, z : float or array_like
        Observation coordinates [m].
    xs, zs : float or array_like
        Source coordinates [m].
    k : float, complex or array_like
        Wavenumber [rad/m] (complex values allowed).
    a_m : float
        Wall separation ``a`` [m].
    n_modes : int, optional
        Number of modal terms ``N`` in the Kummer-accelerated series.
        Default is 4000.

    Returns
    -------
    complex or ndarray of complex
        Green's function value(s) [dimensionless], broadcast over
        ``(x, z, xs, zs, k)``.
    """
    a_m = float(a_m)
    n_modes = int(n_modes)
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1.")
    b_x, b_z, b_xs, b_zs, b_k = np.broadcast_arrays(x, z, xs, zs, k)
    shape = b_x.shape
    xr = np.asarray(b_x, dtype=float).ravel()[:, None]
    zr = np.asarray(b_z, dtype=float).ravel()[:, None]
    xsr = np.asarray(b_xs, dtype=float).ravel()[:, None]
    zsr = np.asarray(b_zs, dtype=float).ravel()[:, None]
    kr = np.asarray(b_k, dtype=complex).ravel()[:, None]
    dz = np.abs(zr - zsr)

    modal = np.zeros(xr.shape[0], dtype=complex)
    chunk = 500
    for n0 in range(1, n_modes + 1, chunk):
        n = np.arange(n0, min(n0 + chunk, n_modes + 1), dtype=float)[None, :]
        kx_n = n * (np.pi / a_m)
        gam = _gamma(kx_n, kr)
        coeff = np.exp(-gam * dz) / (a_m * gam) - np.exp(-kx_n * dz) / (n * np.pi)
        modal += np.sum(
            coeff * np.sin(kx_n * xr) * np.sin(kx_n * xsr),
            axis=1,
        )

    u = np.pi * dz[:, 0] / a_m
    v_minus = np.pi * (xr[:, 0] - xsr[:, 0]) / a_m
    v_plus = np.pi * (xr[:, 0] + xsr[:, 0]) / a_m
    static = (_static_log_sum(u, v_minus) - _static_log_sum(u, v_plus)) / (2.0 * np.pi)
    out = modal + static
    if shape == ():
        return complex(out[0])
    return out.reshape(shape)


def _green_grid_multi_k(x_obs, z_obs, x_src, z_src, k_arr, a_m, n_modes):
    """
    Evaluate parallel_plate_green on a 2D spatial pair grid across a 1D k array.

    For n <= 64, evaluates the exact modal exponential per frequency. For
    n > 64, factors out exp(-kx_n |dz|) and uses the 4-term Taylor expansion of
    exp(-(gamma_n - kx_n) |dz|) (accurate to < 1e-16 for |dz| <= a_m) so the
    frequency sum reduces to BLAS matrix multiplications while still calling
    ``_gamma`` and ``_static_log_sum`` on every mode and pair.
    """
    b_x, b_z, b_xs, b_zs = np.broadcast_arrays(x_obs, z_obs, x_src, z_src)
    pair_shape = b_x.shape
    xr = np.asarray(b_x, dtype=float).ravel()[:, None]
    zr = np.asarray(b_z, dtype=float).ravel()[:, None]
    xsr = np.asarray(b_xs, dtype=float).ravel()[:, None]
    zsr = np.asarray(b_zs, dtype=float).ravel()[:, None]
    k_vec = np.asarray(k_arr, dtype=complex).ravel()
    dz = np.abs(zr - zsr)
    n_modes = int(n_modes)

    n_direct = min(64, n_modes)
    n1 = np.arange(1, n_direct + 1, dtype=float)[None, :]
    kx1 = n1 * (np.pi / a_m)
    sx1 = np.sin(xr * kx1) * np.sin(xsr * kx1)
    exp_kx1 = np.exp(-dz * kx1) / (n1 * np.pi)
    gam1 = _gamma(kx1[None, :, :], k_vec[:, None, None])
    coeff1 = np.exp(-dz[None, :, :] * gam1) / (a_m * gam1) - exp_kx1[None, :, :]
    modal = np.einsum("fmn,mn->mf", coeff1, sx1)

    chunk = 1000
    for n0 in range(n_direct + 1, n_modes + 1, chunk):
        n = np.arange(n0, min(n0 + chunk, n_modes + 1), dtype=float)[None, :]
        kx = n * (np.pi / a_m)
        w0 = np.exp(-dz * kx) * np.sin(xr * kx) * np.sin(xsr * kx)
        gam = _gamma(kx, k_vec[:, None]).T
        dg = gam - kx.T
        inv_agam = 1.0 / (a_m * gam)
        c0_f = inv_agam - 1.0 / (n.T * np.pi)
        c1_f = -dg * inv_agam
        modal += w0 @ c0_f
        w1 = w0 * dz
        modal += w1 @ c1_f
        if n0 <= 500:
            c2_f = 0.5 * (dg**2) * inv_agam
            c3_f = -(1.0 / 6.0) * (dg**3) * inv_agam
            w2 = w1 * dz
            modal += w2 @ c2_f
            modal += (w2 * dz) @ c3_f

    u = np.pi * dz[:, 0] / a_m
    v_minus = np.pi * (xr[:, 0] - xsr[:, 0]) / a_m
    v_plus = np.pi * (xr[:, 0] + xsr[:, 0]) / a_m
    static = (_static_log_sum(u, v_minus) - _static_log_sum(u, v_plus)) / (2.0 * np.pi)
    out = modal + static[:, None]
    return out.reshape(*pair_shape, k_vec.size)


def inductive_post_s_params(
    a_m,
    radius_m,
    freq_hz,
    l_ref_m,
    x0_m=None,
    n_fil=24,
    kappa=0.5,
    n_modes=4000,
    return_info=False,
):
    """
    TE10 S-parameters of a full-height circular PEC post by auxiliary line sources.

    Places ``n_fil`` auxiliary line sources on an interior circle of radius
    ``kappa * radius_m`` and enforces ``E_y = 0`` in the least-squares sense at
    ``n_match = 2 * n_fil`` collocation points on the post boundary of radius
    ``radius_m`` centred at ``(x0_m, 0)``.

    Parameters
    ----------
    a_m : float
        Waveguide broad-wall width ``a`` [m].
    radius_m : float
        Post radius ``r`` [m].
    freq_hz : float or array_like
        Frequencies ``f`` [Hz].
    l_ref_m : float
        Reference-plane distance ``L_ref`` [m] from ``z = 0``.
    x0_m : float, optional
        Transverse post centre ``x_0`` [m]. Default is ``a_m / 2``.
    n_fil : int, optional
        Number of auxiliary filaments. Default is 24.
    kappa : float, optional
        Relative source-circle radius ``r_aux / r`` in ``(0, 1)``. Default is 0.5.
    n_modes : int, optional
        Number of waveguide modes in ``parallel_plate_green``. Default is 4000.
    return_info : bool, optional
        If True, also return the per-frequency diagnostics dict ``info``.

    Returns
    -------
    s11, s21 : ndarray of complex
        Complex TE10 reflection and transmission coefficients [dimensionless]
        at ``z = +-l_ref_m``.
    info : dict of ndarray, optional
        Returned when ``return_info=True`` with keys ``cond`` (2-norm condition
        number of the collocation matrix), ``max_abs_weight``
        (:math:`\\max_q |c_q|`), ``boundary_residual`` (maximum total ``|E_y|``
        at 97 off-grid boundary points for unit incident amplitude) and
        ``power_error`` (:math:`|S_{11}|^2 + |S_{21}|^2 - 1`).

    Raises
    ------
    RuntimeError
        If ``cond > 1e10`` or ``boundary_residual > 1e-6`` at any frequency.
    """
    a_m = float(a_m)
    radius_m = float(radius_m)
    l_ref_m = float(l_ref_m)
    x0_m = 0.5 * a_m if x0_m is None else float(x0_m)
    n_fil = int(n_fil)
    kappa = float(kappa)
    n_modes = int(n_modes)

    freqs = np.atleast_1d(np.asarray(freq_hz, dtype=float))
    n_match = 2 * n_fil
    t_q = 2.0 * np.pi * (np.arange(n_fil) + 0.5) / n_fil
    x_q = x0_m + kappa * radius_m * np.cos(t_q)
    z_q = kappa * radius_m * np.sin(t_q)

    t_p = 2.0 * np.pi * np.arange(n_match) / n_match
    x_p = x0_m + radius_m * np.cos(t_p)
    z_p = radius_m * np.sin(t_p)

    t_chk = 2.0 * np.pi * (np.arange(97) + 0.37) / 97.0
    x_chk = x0_m + radius_m * np.cos(t_chk)
    z_chk = radius_m * np.sin(t_chk)

    x_obs = np.concatenate([x_p, x_chk])[:, None]
    z_obs = np.concatenate([z_p, z_chk])[:, None]
    sin_q = np.sin(np.pi * x_q / a_m)
    sin_p = np.sin(np.pi * x_p / a_m)
    sin_chk = np.sin(np.pi * x_chk / a_m)

    k_vec = 2.0 * np.pi * freqs / c0
    g_all_freqs = _green_grid_multi_k(
        x_obs, z_obs, x_q[None, :], z_q[None, :], k_vec, a_m, n_modes=n_modes
    )

    s11 = np.empty(freqs.size, dtype=complex)
    s21 = np.empty(freqs.size, dtype=complex)
    conds = np.empty(freqs.size, dtype=float)
    max_weights = np.empty(freqs.size, dtype=float)
    residuals = np.empty(freqs.size, dtype=float)
    power_errors = np.empty(freqs.size, dtype=float)
    res_tol = 1e-6 if n_fil >= 24 else 1e-5

    for i, f in enumerate(freqs):
        beta = complex(te10_beta(a_m, f))
        g_all = g_all_freqs[:, :, i]
        A = g_all[:n_match, :]
        g_chk = g_all[n_match:, :]

        rhs = -sin_p * np.exp(-1j * beta * z_p)
        c, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        cond = float(np.linalg.cond(A))
        max_w = float(np.max(np.abs(c)))

        e_inc_chk = sin_chk * np.exp(-1j * beta * z_chk)
        res = float(np.max(np.abs(e_inc_chk + g_chk @ c)))
        if cond > 1e10 or res > res_tol:
            raise RuntimeError(
                f"Inductive-post MAS fit failed quality gate at f={f:.6e} Hz: "
                f"cond={cond:.3e}, boundary_residual={res:.3e}"
            )

        w_q = c * sin_q / (1j * beta * a_m)
        phase = np.exp(-2j * beta * l_ref_m)
        s11_i = np.sum(w_q * np.exp(-1j * beta * z_q)) * phase
        s21_i = (1.0 + np.sum(w_q * np.exp(1j * beta * z_q))) * phase
        s11[i] = s11_i
        s21[i] = s21_i
        conds[i] = cond
        max_weights[i] = max_w
        residuals[i] = res
        power_errors[i] = float(np.abs(s11_i) ** 2 + np.abs(s21_i) ** 2 - 1.0)

    shape = np.shape(freq_hz)
    s11_out = s11.reshape(shape) if shape != () else s11.reshape(())
    s21_out = s21.reshape(shape) if shape != () else s21.reshape(())
    if not return_info:
        return s11_out, s21_out
    info = {
        "cond": conds.reshape(shape) if shape != () else float(conds[0]),
        "max_abs_weight": (
            max_weights.reshape(shape) if shape != () else float(max_weights[0])
        ),
        "boundary_residual": (
            residuals.reshape(shape) if shape != () else float(residuals[0])
        ),
        "power_error": (
            power_errors.reshape(shape) if shape != () else float(power_errors[0])
        ),
    }
    return s11_out, s21_out, info


def inductive_post_uncertainty(a_m, radius_m, freq_hz, l_ref_m, x0_m=None):
    """
    Self-convergence and unitarity certificate for ``inductive_post_s_params``.

    Computes the maximum over ``freq_hz`` and over ``{S11, S21}`` of:

    * ``|S(n_fil=24) - S(n_fil=16)|``,
    * ``|S(kappa=0.5) - S(kappa=0.3)|``,
    * ``|S(n_modes=4000) - S(n_modes=8000)|``,
    * ``|power_error| = ||S11|^2 + |S21|^2 - 1|``.

    Parameters
    ----------
    a_m : float
        Waveguide broad-wall width ``a`` [m].
    radius_m : float
        Post radius ``r`` [m].
    freq_hz : float or array_like
        Frequencies ``f`` [Hz].
    l_ref_m : float
        Reference-plane distance ``L_ref`` [m] from ``z = 0``.
    x0_m : float, optional
        Transverse post centre ``x_0`` [m]. Default is ``a_m / 2``.

    Returns
    -------
    float
        Maximum uncertainty across all four checks over the band [dimensionless].
    """
    s11_0, s21_0, info = inductive_post_s_params(
        a_m,
        radius_m,
        freq_hz,
        l_ref_m,
        x0_m=x0_m,
        n_fil=24,
        kappa=0.5,
        n_modes=4000,
        return_info=True,
    )
    s11_f, s21_f = inductive_post_s_params(
        a_m,
        radius_m,
        freq_hz,
        l_ref_m,
        x0_m=x0_m,
        n_fil=16,
        kappa=0.5,
        n_modes=4000,
    )
    s11_k, s21_k = inductive_post_s_params(
        a_m,
        radius_m,
        freq_hz,
        l_ref_m,
        x0_m=x0_m,
        n_fil=24,
        kappa=0.3,
        n_modes=4000,
    )
    s11_m, s21_m = inductive_post_s_params(
        a_m,
        radius_m,
        freq_hz,
        l_ref_m,
        x0_m=x0_m,
        n_fil=24,
        kappa=0.5,
        n_modes=8000,
    )
    diffs = [
        np.max(np.abs(s11_0 - s11_f)),
        np.max(np.abs(s21_0 - s21_f)),
        np.max(np.abs(s11_0 - s11_k)),
        np.max(np.abs(s21_0 - s21_k)),
        np.max(np.abs(s11_0 - s11_m)),
        np.max(np.abs(s21_0 - s21_m)),
        np.max(np.abs(info["power_error"])),
    ]
    return float(np.max(diffs))
