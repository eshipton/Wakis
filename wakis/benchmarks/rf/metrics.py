# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Accuracy metrics and de-embedding helpers for the RF benchmark suite.

* ``rcs_error_db``: maximum absolute decibel error
  :math:`\\max_f |10 \\log_{10}(\\sigma(f) / \\sigma_{\\mathrm{ref}}(f))|` over the
  band for monostatic co-polarised radar cross section.
* ``s_error_abs``: maximum complex modulus error
  :math:`\\max_f \\max(|S_{11} - S_{11,\\mathrm{ref}}|, |S_{21} - S_{21,\\mathrm{ref}}|)`
  at the case reference planes.
* ``rcs_from_farfield``: monostatic radar cross section
  :math:`\\sigma = 4 \\pi |F|^2 / |E_{\\mathrm{inc}}|^2` from the far-field
  pattern :math:`F = R e^{j k R} E_{\\mathrm{sca}}`.
* ``deembed_s``: shift the port 1 and port 2 reference planes along ``+z`` by
  ``dz1_m`` and ``dz2_m`` with propagation constant ``beta`` in the
  ``exp(+j w t)`` convention.
"""

import numpy as np

__all__ = [
    "deembed_s",
    "rcs_error_db",
    "rcs_from_farfield",
    "s_error_abs",
]


def rcs_error_db(rcs, rcs_ref):
    """
    Maximum absolute monostatic RCS error [dB] over the frequency band.

    Parameters
    ----------
    rcs : array_like
        Simulated monostatic co-polarised RCS :math:`\\sigma(f)` [m^2].
    rcs_ref : array_like
        Reference monostatic co-polarised RCS :math:`\\sigma_{\\mathrm{ref}}(f)` [m^2].

    Returns
    -------
    float
        :math:`\\max_f |10 \\log_{10}(\\sigma(f) / \\sigma_{\\mathrm{ref}}(f))|` [dB].
        Returns ``inf`` if any entry is non-finite or non-positive.
    """
    rcs_arr = np.asarray(rcs, dtype=float)
    ref_arr = np.asarray(rcs_ref, dtype=float)
    if rcs_arr.shape != ref_arr.shape:
        raise ValueError(
            f"RCS shape {rcs_arr.shape} does not match reference shape {ref_arr.shape}."
        )
    if (
        not (np.all(np.isfinite(rcs_arr)) and np.all(np.isfinite(ref_arr)))
        or np.any(rcs_arr <= 0.0)
        or np.any(ref_arr <= 0.0)
    ):
        return float("inf")
    return float(np.max(np.abs(10.0 * np.log10(rcs_arr / ref_arr))))


def s_error_abs(s11, s21, s11_ref, s21_ref):
    """
    Complex maximum-norm error of ``(S11, S21)`` over the frequency band.

    Parameters
    ----------
    s11, s21 : array_like of complex
        Simulated complex reflection and transmission coefficients [dimensionless].
    s11_ref, s21_ref : array_like of complex
        Reference complex reflection and transmission coefficients [dimensionless].

    Returns
    -------
    float
        :math:`\\max_f \\max(|S_{11}(f) - S_{11,\\mathrm{ref}}(f)|,
        |S_{21}(f) - S_{21,\\mathrm{ref}}(f)|)` [dimensionless]. Returns ``inf``
        if any entry is non-finite.
    """
    s11_arr = np.asarray(s11, dtype=complex)
    s21_arr = np.asarray(s21, dtype=complex)
    s11_ref_arr = np.asarray(s11_ref, dtype=complex)
    s21_ref_arr = np.asarray(s21_ref, dtype=complex)
    if s11_arr.shape != s11_ref_arr.shape or s21_arr.shape != s21_ref_arr.shape:
        raise ValueError(
            f"S-parameter shapes {(s11_arr.shape, s21_arr.shape)} do not match "
            f"reference shapes {(s11_ref_arr.shape, s21_ref_arr.shape)}."
        )
    if not (
        np.all(np.isfinite(s11_arr))
        and np.all(np.isfinite(s21_arr))
        and np.all(np.isfinite(s11_ref_arr))
        and np.all(np.isfinite(s21_ref_arr))
    ):
        return float("inf")
    diff = np.maximum(np.abs(s11_arr - s11_ref_arr), np.abs(s21_arr - s21_ref_arr))
    return float(np.max(diff))


def rcs_from_farfield(e_far_vs, e_inc_vs_per_m):
    """
    Radar cross section from the ``r``-independent far-field pattern.

    Parameters
    ----------
    e_far_vs : complex or array_like of complex
        Far-field pattern :math:`F = R e^{j k R} E_{\\mathrm{sca}}` [V s], as
        returned by ``Near2FarMonitor.get_farfield(theta, phi)``.
    e_inc_vs_per_m : complex or array_like of complex
        Incident electric-field spectrum :math:`E_{\\mathrm{inc}}(f)` [V s / m],
        as returned by ``TFSFSource.incident_fields(freqs)[0]``.

    Returns
    -------
    float or ndarray
        Radar cross section :math:`\\sigma = 4 \\pi |F|^2 / |E_{\\mathrm{inc}}|^2`
        [m^2].
    """
    f_arr = np.asarray(e_far_vs, dtype=complex)
    e_inc = np.asarray(e_inc_vs_per_m, dtype=complex)
    if f_arr.ndim > e_inc.ndim and f_arr.shape == e_inc.shape + (1,) * (
        f_arr.ndim - e_inc.ndim
    ):
        f_arr = f_arr.reshape(e_inc.shape)
    sigma = 4.0 * np.pi * np.abs(f_arr) ** 2 / np.abs(e_inc) ** 2
    if np.ndim(e_far_vs) == 0 and np.ndim(e_inc_vs_per_m) == 0:
        return float(sigma)
    return np.asarray(sigma, dtype=float)


def deembed_s(s11, s21, beta, dz1_m, dz2_m):
    """
    Shift port reference planes along ``+z`` in the ``exp(+j w t)`` convention.

    Moving port 1 from :math:`z_1` to :math:`z_1 + \\Delta z_1` and port 2 from
    :math:`z_2` to :math:`z_2 + \\Delta z_2` along ``+z`` transforms the mode
    amplitudes as :math:`a_+(z + \\Delta z) = a_+(z) e^{-j \\beta \\Delta z}` and
    :math:`a_-(z + \\Delta z) = a_-(z) e^{+j \\beta \\Delta z}`, so:

    .. math::

        S_{11} \\mapsto S_{11} e^{+2 j \\beta \\Delta z_1}, \\qquad
        S_{21} \\mapsto S_{21} e^{-j \\beta (\\Delta z_2 - \\Delta z_1)}.

    Parameters
    ----------
    s11, s21 : array_like of complex
        Complex reflection and transmission coefficients at the monitor planes
        [dimensionless].
    beta : float or array_like
        Propagation constant :math:`\\beta(f)` [rad/m].
    dz1_m, dz2_m : float
        Signed shifts :math:`\\Delta z_1 = z_{1,\\mathrm{ref}} - z_1` and
        :math:`\\Delta z_2 = z_{2,\\mathrm{ref}} - z_2` [m] along ``+z``.

    Returns
    -------
    s11_de, s21_de : ndarray of complex
        De-embedded S-parameters [dimensionless].
    """
    s11_arr = np.asarray(s11, dtype=complex)
    s21_arr = np.asarray(s21, dtype=complex)
    beta_arr = np.asarray(beta)
    dz1 = float(dz1_m)
    dz2 = float(dz2_m)
    s11_de = s11_arr * np.exp(2j * beta_arr * dz1)
    s21_de = s21_arr * np.exp(-1j * beta_arr * (dz2 - dz1))
    return s11_de, s21_de
