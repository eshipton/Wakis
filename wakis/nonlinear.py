# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Kerr (chi^(3)) nonlinear media, delayed Raman response, and Lugiato-Lefever
microcomb solvers for the FIT time-domain solver.

Constitutive Relation and Wakis Phasor Convention
-------------------------------------------------
In a centrosymmetric optical medium with instantaneous electronic Kerr
nonlinearity and optional delayed nuclear (Raman) vibrational response, the
electric displacement field ``D(r, t)`` [C/m^2] is related to the real electric
field ``E(r, t)`` [V/m] by (Taflove & Hagness 2005 [1], Ch. 9; Joseph & Taflove
1997 [2]; Goorjian & Taflove 1992 [3]; Blow & Wood 1989 [4])::

    D(r, t) = eps_0 eps_inf E(r, t) + P_lin(r, t) + P_NL(r, t),
    P_NL(r, t) = eps_0 chi^(3) [ (1 - f_R) |E(r, t)|^2 + f_R S(r, t) ] E(r, t),

where:

* ``eps_inf`` [-] is the high-frequency relative permittivity (background
  refractive index ``n_0 = sqrt(eps_inf)`` in the absence of linear poles),
* ``chi^(3)`` [m^2/V^2] is the isotropic third-order susceptibility,
* ``f_R`` in ``[0, 1]`` is the fractional delayed Raman contribution (``f_R = 0``
  for purely instantaneous Kerr response), and
* ``S(r, t) = int_0^infty h_R(tau) |E(r, t - tau)|^2 d tau`` [V^2/m^2] is the
  causal Raman nuclear response driven by the Lorentz auxiliary differential
  equation (ADE)::

      d^2 S / dt^2 + 2 Gamma_R dS/dt + Omega_R^2 S = Omega_R^2 |E(r, t)|^2,

  with ``Gamma_R = 1 / tau_2`` [rad/s], ``Omega_R = sqrt(1/tau_1^2 + 1/tau_2^2)``
  [rad/s], and impulse response
  ``h_R(t) = ((tau_1^2 + tau_2^2) / (tau_1 tau_2^2)) exp(-t/tau_2) sin(t/tau_1) Theta(t)``
  normalized to ``int_0^infty h_R(t) dt = 1``.

Relation between ``chi^(3)`` and ``n_2`` (the 3/4 factor for real fields)
-------------------------------------------------------------------------
In Wakis's ``exp(+i omega t)`` engineering phasor convention, a monochromatic
linearly polarized optical wave ``E(z, t) = Re[E_tilde(z) exp(+i omega t)] =
|E_tilde| cos(omega t + phi)`` satisfies::

    E^3(z, t) = |E_tilde|^3 [ (3/4) cos(omega t + phi) + (1/4) cos(3 omega t + 3 phi) ]
              = Re[ (3/4) |E_tilde|^2 E_tilde exp(+i omega t)
                  + (1/4) E_tilde^3 exp(+3 i omega t) ].

The fundamental-frequency nonlinear polarization phasor is therefore
``P_tilde_NL(omega) = (3/4) eps_0 chi^(3) |E_tilde|^2 E_tilde``, producing an
effective permittivity ``eps_eff(omega) = n_0^2 + (3/4) chi^(3) |E_tilde|^2``
and refractive-index shift ``Delta n_NL = (3 chi^(3)) / (8 n_0) |E_tilde|^2``.
Equating ``Delta n_NL = n_2 I`` with the cycle-averaged intensity
``I = (1/2) c eps_0 n_0 |E_tilde|^2`` [W/m^2] gives (Boyd 2020 [5]; Agrawal
2019 [6])::

    n_2 = (3 chi^(3)) / (4 c eps_0 n_0^2)   [m^2/W],
    chi^(3) = (4/3) c eps_0 n_0^2 n_2       [m^2/V^2].

Time-Level Centering and Per-Edge Discretization
------------------------------------------------
On the staggered FIT leapfrog grid with timestep ``dt``:

* Dual magnetic field ``H^(n+1/2)`` lives at half-integer times ``t^(n+1/2)``.
* Primary electric field ``E^n``, linear polarizations ``P_lin^n``, Raman state
  ``S^n``, and nonlinear polarization ``P_NL^n`` are collocated at integer times
  ``t^n = n dt``.
* Within step ``n -> n+1``:
  1. ``S^(n+1)`` and any linear Lorentz poles ``p_lin^(n+1)`` are advanced from
     ``(t^n, t^(n-1))`` via explicit second-order central differences centred
     at ``t^n``.
  2. Ampère's law integrated over ``[t^n, t^(n+1)]`` yields the local algebraic
     equation on each nonlinear edge ``e`` with fill fraction ``w_e``::

         a_e E_e^(n+1) + b_e |E^(n+1)|_e^2 E_e^(n+1) = r_e^(n+1),

     where ``a_e = eps_lin,e + w_e chi^(3) f_R S_e^(n+1)`` and
     ``b_e = w_e chi^(3) (1 - f_R)``.
  3. Three time-stepping update schemes are supported (`method` parameter):
     - ``'newton'`` (default): vectorized per-edge (or per-cell isotropic)
       Newton-Raphson cubic solve converging quadratically to machine round-off
       in 3-5 iterations (Taflove & Hagness 2005 [1], Sec. 9.5).
     - ``'fixed_point'``: Picard fixed-point iteration
       ``E^(m+1) = r / (a + b |E^(m)|^2)`` (Joseph & Taflove 1997 [2]).
     - ``'explicit_ade'``: explicit predictor-corrector ``P_NL`` auxiliary
       differential equation update.

chi2 (per-edge)
---------------
For a `Chi2Material` with ``stencil='edge'``, the instantaneous second-order
susceptibility along primary edge axis ``a in {x, y, z}`` adds a quadratic term
to the same per-edge displacement update::

    eps_s (E* - E^n) + ... = (eps_e + w chi2_aaa E + w (1 - f_R) chi3 E^2 + ...) E

in ``D``-form, solved per edge in closed quadratic form when the instantaneous
Kerr coefficient vanishes or via Newton iteration alongside ``chi^(3)``. This
per-edge stencil has two fundamental limits: first, it retains no
cross-component tensor terms (only ``chi2_xxx``, ``chi2_yyy``, ``chi2_zzz`` in
the grid frame are coupled); second, the instantaneous ``chi^(2)`` model
requires Kleinman (full permutation) symmetry so that the polarization derives
from an electromagnetic energy potential and conserves energy.

References
----------
[1] A. Taflove and S. C. Hagness, *Computational Electrodynamics: The
    Finite-Difference Time-Domain Method*, 3rd ed., Artech House, Ch. 9 (2005).
[2] R. M. Joseph and A. Taflove, "FDTD Maxwell's equations models for nonlinear
    electrodynamics and optics," *IEEE Trans. Antennas Propag.* 45(3), 364-374
    (1997), doi:10.1109/8.558652.
[3] P. M. Goorjian and A. Taflove, "Direct time integration of Maxwell's
    equations in nonlinear dispersive media for propagation and scattering of
    femtosecond electromagnetic solitons," *Opt. Lett.* 17(3), 180-182 (1992),
    doi:10.1364/OL.17.000180.
[4] K. J. Blow and D. Wood, "Theoretical description of transient stimulated
    Raman scattering in optical fibers," *IEEE J. Quantum Electron.* 25(12),
    2665-2673 (1989), doi:10.1109/3.40655.
[5] R. W. Boyd, *Nonlinear Optics*, 4th ed., Academic Press (2020).
[6] G. P. Agrawal, *Nonlinear Fiber Optics*, 6th ed., Academic Press (2019).
[7] L. A. Lugiato and R. Lefever, "Spatial dissipative structures in passive
    optical systems," *Phys. Rev. Lett.* 58(21), 2209-2211 (1987),
    doi:10.1103/PhysRevLett.58.2209.
[8] Y. K. Chembo and C. R. Menyuk, "Spatiotemporal Lugiato-Lefever formalism for
    Kerr-comb generation in whispering-gallery-mode resonators," *Phys. Rev. A*
    87(5), 053852 (2013), doi:10.1103/PhysRevA.87.053852.
[9] T. Herr et al., "Temporal solitons in optical microresonators," *Nat.
    Photonics* 8(2), 145-152 (2014), doi:10.1038/nphoton.2013.343.
[10] T. J. Kippenberg, A. L. Gaeta, M. Lipson, and M. L. Gorodetsky,
     "Dissipative Kerr solitons in optical microresonators," *Science*
     361(6402), eaan8083 (2018), doi:10.1126/science.aan8083.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps_0

from .dispersive import DispersiveMaterial, _ade_coefficients, _restrict_group
from .step_registry import Phase, StepContext, StepModule

__all__ = [
    "KerrMaterial",
    "NonlinearMaterial",
    "NonlinearMixin",
    "NonlinearModule",
    "SOREF_BENNETT_1550NM",
    "chi3_to_n2",
    "effective_nonlinear_volume",
    "field_from_intensity",
    "kerr_cavity_frequency_shift",
    "lle_cw_bistability",
    "lle_soliton_analytic",
    "n2_to_chi3",
    "optical_intensity",
    "solve_lle",
    "spm_phase_shift",
    "thg_conversion_efficiency",
]


def _resolve_n0(eps_r=1.0, n0=None):
    """Resolve background refractive index ``n_0`` from ``n0`` or ``eps_r``."""
    if n0 is not None:
        n_val = float(n0)
        if n_val <= 0.0:
            raise ValueError(f"Refractive index n0 must be > 0, got {n0}.")
        return n_val
    eps_val = float(eps_r)
    if eps_val <= 0.0:
        raise ValueError(f"Relative permittivity eps_r must be > 0, got {eps_r}.")
    return float(np.sqrt(eps_val))


def chi3_to_n2(chi3, eps_r=1.0, *, n0=None, factor=0.75):
    """
    Convert third-order susceptibility ``chi^(3)`` [m^2/V^2] to Kerr index ``n_2`` [m^2/W].

    For a monochromatic real electric field ``E(t) = Re[E_0 exp(+i omega t)]``
    with cycle-averaged optical intensity ``I = 0.5 * c * eps_0 * n_0 * |E_0|^2``,
    the fundamental-frequency nonlinear polarization is
    ``P_NL(omega) = factor * eps_0 * chi^(3) * |E_0|^2 * E_0`` with
    ``factor = 3/4 = 0.75`` from ``cos^3(theta) = (3/4) cos(theta) + (1/4) cos(3 theta)``.
    Equating ``Delta n = (factor * chi^(3) / (2 * n_0)) |E_0|^2 = n_2 * I`` yields::

        n_2 = factor * chi^(3) / (c * eps_0 * n_0^2)
            = (3 / 4) * chi^(3) / (c * eps_0 * n_0^2).

    Parameters
    ----------
    chi3 : float or array_like
        Third-order susceptibility ``chi^(3)`` [m^2/V^2].
    eps_r : float, optional
        Linear relative permittivity ``n_0^2`` [-], ``> 0``. Default ``1.0``.
    n0 : float, optional
        Linear refractive index ``n_0`` [-], ``> 0``. Overrides ``eps_r`` if given.
    factor : float, optional
        Real-field degeneracy factor (``3/4 = 0.75`` for linearly polarized
        optical fields). Exposed for sensitivity and mutation testing.

    Returns
    -------
    n2 : float or ndarray
        Nonlinear Kerr refractive index ``n_2`` [m^2/W].
    """
    n_bg = _resolve_n0(eps_r=eps_r, n0=n0)
    chi3_arr = np.asarray(chi3, dtype=float)
    out = float(factor) * chi3_arr / (c_light * eps_0 * n_bg**2)
    return float(out) if chi3_arr.ndim == 0 else out


def n2_to_chi3(n2, eps_r=1.0, *, n0=None, factor=0.75):
    """
    Convert Kerr index ``n_2`` [m^2/W] to third-order susceptibility ``chi^(3)`` [m^2/V^2].

    Inverts :func:`chi3_to_n2`::

        chi^(3) = (1 / factor) * c * eps_0 * n_0^2 * n_2
                = (4 / 3) * c * eps_0 * n_0^2 * n_2.

    Parameters
    ----------
    n2 : float or array_like
        Nonlinear Kerr refractive index ``n_2`` [m^2/W].
    eps_r : float, optional
        Linear relative permittivity ``n_0^2`` [-], ``> 0``. Default ``1.0``.
    n0 : float, optional
        Linear refractive index ``n_0`` [-], ``> 0``. Overrides ``eps_r`` if given.
    factor : float, optional
        Real-field degeneracy factor (default ``3/4 = 0.75``).

    Returns
    -------
    chi3 : float or ndarray
        Third-order susceptibility ``chi^(3)`` [m^2/V^2].
    """
    if float(factor) == 0.0:
        raise ValueError("factor must be non-zero.")
    n_bg = _resolve_n0(eps_r=eps_r, n0=n0)
    n2_arr = np.asarray(n2, dtype=float)
    out = (c_light * eps_0 * n_bg**2 / float(factor)) * n2_arr
    return float(out) if n2_arr.ndim == 0 else out


def optical_intensity(E_amp, eps_r=1.0, *, n0=None):
    """
    Cycle-averaged optical intensity ``I = 0.5 * c * eps_0 * n_0 * |E_0|^2`` [W/m^2].

    Parameters
    ----------
    E_amp : float or array_like
        Peak electric-field amplitude ``|E_0|`` [V/m].
    eps_r : float, optional
        Linear relative permittivity ``n_0^2`` [-]. Default ``1.0``.
    n0 : float, optional
        Linear refractive index ``n_0`` [-]. Overrides ``eps_r`` if given.

    Returns
    -------
    I : float or ndarray
        Cycle-averaged optical intensity [W/m^2].
    """
    n_bg = _resolve_n0(eps_r=eps_r, n0=n0)
    e_arr = np.asarray(E_amp)
    out = 0.5 * c_light * eps_0 * n_bg * np.abs(e_arr) ** 2
    return float(out) if e_arr.ndim == 0 else out


def field_from_intensity(intensity, eps_r=1.0, *, n0=None):
    """
    Peak electric-field amplitude ``|E_0| = sqrt(2 * I / (c * eps_0 * n_0))`` [V/m].

    Parameters
    ----------
    intensity : float or array_like
        Cycle-averaged optical intensity ``I`` [W/m^2], ``>= 0``.
    eps_r : float, optional
        Linear relative permittivity ``n_0^2`` [-]. Default ``1.0``.
    n0 : float, optional
        Linear refractive index ``n_0`` [-]. Overrides ``eps_r`` if given.

    Returns
    -------
    E_amp : float or ndarray
        Peak electric-field amplitude [V/m].
    """
    n_bg = _resolve_n0(eps_r=eps_r, n0=n0)
    i_arr = np.asarray(intensity, dtype=float)
    if np.any(i_arr < 0.0):
        raise ValueError("intensity must be >= 0.")
    out = np.sqrt(2.0 * i_arr / (c_light * eps_0 * n_bg))
    return float(out) if i_arr.ndim == 0 else out


def spm_phase_shift(
    intensity_or_E0,
    length,
    wavelength,
    *,
    n2=None,
    chi3=None,
    eps_r=1.0,
    n0=None,
    input_is_field=False,
    factor=0.75,
):
    """
    Analytic 1D self-phase modulation (SPM) nonlinear phase shift ``Delta Phi_NL`` [rad].

    For a monochromatic wave at vacuum wavelength ``lambda_0`` (wavenumber
    ``k_0 = 2 * pi / lambda_0``) propagating a distance ``L`` through a Kerr
    medium with ``Delta n_NL = n_2 * I = (3 * chi^(3) / (8 * n_0)) * |E_0|^2``::

        Delta Phi_NL = k_0 * n_2 * I * L
                     = (factor / (2 * n_0)) * k_0 * chi^(3) * |E_0|^2 * L.

    Parameters
    ----------
    intensity_or_E0 : float or array_like
        Optical intensity ``I`` [W/m^2] (default) or peak electric field ``|E_0|``
        [V/m] when ``input_is_field=True``.
    length : float
        Propagation length ``L`` [m], ``>= 0``.
    wavelength : float
        Vacuum wavelength ``lambda_0`` [m], ``> 0``.
    n2 : float, optional
        Nonlinear Kerr index [m^2/W]. Either ``n2`` or ``chi3`` must be provided.
    chi3 : float, optional
        Third-order susceptibility ``chi^(3)`` [m^2/V^2].
    eps_r : float, optional
        Linear relative permittivity ``n_0^2`` [-]. Default ``1.0``.
    n0 : float, optional
        Linear refractive index ``n_0`` [-]. Overrides ``eps_r`` if given.
    input_is_field : bool, optional
        If True, interpret ``intensity_or_E0`` as peak field ``|E_0|`` [V/m].
        Default False.
    factor : float, optional
        Real-field degeneracy factor (default ``3/4 = 0.75``).

    Returns
    -------
    delta_phi : float or ndarray
        Nonlinear phase shift ``Delta Phi_NL`` [rad].
    """
    L = float(length)
    lam = float(wavelength)
    if L < 0.0:
        raise ValueError(f"length must be >= 0, got {L}.")
    if lam <= 0.0:
        raise ValueError(f"wavelength must be > 0, got {lam}.")
    n_bg = _resolve_n0(eps_r=eps_r, n0=n0)
    if n2 is None and chi3 is None:
        raise ValueError("Provide either `n2` or `chi3`.")
    if n2 is None:
        n2_val = chi3_to_n2(chi3, n0=n_bg, factor=factor)
    else:
        n2_val = float(n2) * (float(factor) / 0.75)

    val_arr = np.asarray(intensity_or_E0, dtype=float)
    if input_is_field:
        intensity = optical_intensity(val_arr, n0=n_bg)
    else:
        intensity = val_arr
    k0 = 2.0 * np.pi / lam
    out = n2_val * k0 * intensity * L
    return float(out) if val_arr.ndim == 0 else out


def thg_conversion_efficiency(
    intensity_or_E0,
    length,
    wavelength,
    chi3,
    *,
    n1=1.0,
    n3=None,
    delta_k=None,
    input_is_field=False,
    factor_thg=0.25,
):
    """
    Undepleted-pump analytical third-harmonic generation (THG) efficiency in a slab.

    For a fundamental pump wave ``E_1(z, t) = Re[E_1(0) exp(i(omega_1 t - k_1 z))]``
    entering a nonlinear slab of thickness ``L``, the ``cos(3 omega_1 t)``
    component of ``E_1^3`` has amplitude ``factor_thg * E_1^3`` with
    ``factor_thg = 1/4 = 0.25``. Solving the slowly varying envelope equation
    with phase mismatch ``Delta k = k_3 - 3 k_1 = (3 omega_1 / c) (n_3 - n_1)``
    in the undepleted-pump approximation yields::

        |E_3(L)| = (3 * factor_thg * omega_1 * |chi^(3)| / (2 * n_3 * c))
                   * |E_1(0)|^3 * L * |sinc(Delta k * L / 2)|
                 = (3 * omega_1 * |chi^(3)| / (8 * n_3 * c))
                   * |E_1(0)|^3 * L * |sinc(Delta k * L / 2)|,

        eta_THG = I_3(L) / I_1(0) = (n_3 / n_1) * (|E_3(L)| / |E_1(0)|)^2,

    where ``sinc(x) = sin(x) / x``.

    Parameters
    ----------
    intensity_or_E0 : float or array_like
        Pump optical intensity ``I_1(0)`` [W/m^2] (default) or peak pump field
        ``|E_1(0)|`` [V/m] when ``input_is_field=True``.
    length : float or array_like
        Nonlinear slab thickness ``L`` [m], ``>= 0``.
    wavelength : float
        Fundamental vacuum wavelength ``lambda_1`` [m], ``> 0``.
    chi3 : float
        Third-order susceptibility ``chi^(3)`` [m^2/V^2].
    n1 : float, optional
        Refractive index at the fundamental frequency ``omega_1`` [-]. Default ``1.0``.
    n3 : float, optional
        Refractive index at the third harmonic ``3 * omega_1`` [-]. Defaults to ``n1``.
    delta_k : float, optional
        Explicit wavevector mismatch ``Delta k = k_3 - 3 * k_1`` [rad/m]. If
        None, computed as ``(6 * pi / wavelength) * (n3 - n1)``.
    input_is_field : bool, optional
        If True, interpret ``intensity_or_E0`` as ``|E_1(0)|`` [V/m]. Default False.
    factor_thg : float, optional
        Third-harmonic degeneracy factor from ``cos^3(theta)`` (default ``1/4 = 0.25``).

    Returns
    -------
    dict
        Dictionary with keys:
        - ``'efficiency'``: power conversion efficiency ``I_3(L) / I_1(0)`` [-],
        - ``'field_ratio'``: field amplitude ratio ``|E_3(L)| / |E_1(0)|`` [-],
        - ``'E3_amp'``: generated third-harmonic peak field ``|E_3(L)|`` [V/m],
        - ``'I3'``: generated third-harmonic intensity ``I_3(L)`` [W/m^2],
        - ``'delta_k'``: phase mismatch ``Delta k`` [rad/m],
        - ``'sinc_sq'``: phase-matching factor ``sinc^2(Delta k * L / 2)`` [-].
    """
    lam1 = float(wavelength)
    if lam1 <= 0.0:
        raise ValueError(f"wavelength must be > 0, got {lam1}.")
    n1_val = float(n1)
    n3_val = n1_val if n3 is None else float(n3)
    if n1_val <= 0.0 or n3_val <= 0.0:
        raise ValueError("Refractive indices n1 and n3 must be > 0.")

    omega_1 = 2.0 * np.pi * c_light / lam1
    dk = (
        3.0 * omega_1 * (n3_val - n1_val) / c_light
        if delta_k is None
        else float(delta_k)
    )

    L_arr = np.asarray(length, dtype=float)
    val_arr = np.asarray(intensity_or_E0, dtype=float)
    if input_is_field:
        e1_amp = np.abs(val_arr)
        i1_val = optical_intensity(e1_amp, n0=n1_val)
    else:
        i1_val = val_arr
        e1_amp = field_from_intensity(i1_val, n0=n1_val)

    # np.sinc(x) computes sin(pi * x) / (pi * x)
    half_phase = 0.5 * dk * L_arr
    sinc_val = np.sinc(half_phase / np.pi)
    sinc_sq = sinc_val**2

    prefactor = (
        3.0 * float(factor_thg) * omega_1 * abs(float(chi3)) / (2.0 * n3_val * c_light)
    )
    e3_amp = prefactor * (e1_amp**3) * L_arr * np.abs(sinc_val)
    with np.errstate(divide="ignore", invalid="ignore"):
        field_ratio = np.where(e1_amp > 0.0, e3_amp / e1_amp, 0.0)
    eta = (n3_val / n1_val) * (field_ratio**2)
    i3_val = eta * i1_val

    scalar = (L_arr.ndim == 0) and (val_arr.ndim == 0)
    if scalar:
        return {
            "efficiency": float(eta),
            "field_ratio": float(field_ratio),
            "E3_amp": float(e3_amp),
            "I3": float(i3_val),
            "delta_k": float(dk),
            "sinc_sq": float(sinc_sq),
        }
    return {
        "efficiency": eta,
        "field_ratio": field_ratio,
        "E3_amp": e3_amp,
        "I3": i3_val,
        "delta_k": float(dk),
        "sinc_sq": sinc_sq,
    }


def effective_nonlinear_volume(e_field_sq, dV, eps_r=1.0, nl_mask=None):
    """
    Compute the effective nonlinear mode volume ``V_eff,NL`` [m^3] of a cavity mode.

    Defined from the modal electric-field intensity profile ``|E(r)|^2`` as
    (Kippenberg et al. 2018 [10]; Herr et al. 2014 [9])::

        V_eff,NL = ( int eps_r(r) |E(r)|^2 dV )^2
                   / ( int_{Omega_NL} eps_r(r)^2 |E(r)|^4 dV ).

    For a 1D standing-wave Fabry-Perot mode ``E(z) = E_0 sin(m pi z / L)`` in a
    uniform cavity of physical volume ``V_phys = A * L``,
    ``int_0^L sin^2 dz = L/2`` and ``int_0^L sin^4 dz = 3 L / 8``, giving
    ``V_eff,NL = (2/3) V_phys``.

    Parameters
    ----------
    e_field_sq : array_like
        Squared electric-field magnitude ``|E(r)|^2`` [V^2/m^2] on the mesh.
    dV : float or array_like
        Cell or edge volume weights [m^3].
    eps_r : float or array_like, optional
        Relative permittivity ``eps_r(r)`` [-]. Default ``1.0``.
    nl_mask : array_like of bool or float, optional
        Mask or fill-fraction weights in ``[0, 1]`` selecting the nonlinear
        region ``Omega_NL``. Default is the entire domain.

    Returns
    -------
    V_eff : float
        Effective nonlinear mode volume [m^3].
    """
    e2 = np.asarray(e_field_sq, dtype=float)
    vol = np.asarray(dV, dtype=float)
    eps = np.asarray(eps_r, dtype=float)
    w_nl = 1.0 if nl_mask is None else np.asarray(nl_mask, dtype=float)

    num_integral = float(np.sum(eps * e2 * vol))
    den_integral = float(np.sum(w_nl * (eps**2) * (e2**2) * vol))
    if den_integral <= 0.0:
        raise ValueError("Nonlinear mode overlap denominator is zero.")
    return float((num_integral**2) / den_integral)


def kerr_cavity_frequency_shift(
    omega_0,
    chi3,
    *,
    e_field=None,
    dV=None,
    eps_r=1.0,
    nl_mask=None,
    stored_energy=None,
    V_eff=None,
    E_peak=None,
    cavity_dim=1,
    travelling_wave=False,
    factor=0.375,
):
    """
    First-order perturbation-theory Kerr resonance shift ``Delta omega_NL`` [rad/s].

    For a cavity mode with real field ``E(r, t) = Re[E_tilde(r) exp(+i omega t)]``,
    the fundamental-frequency permittivity perturbation is
    ``Delta eps_r(r) = (3/4) chi^(3)(r) |E_tilde(r)|^2``. First-order cavity
    perturbation theory gives::

        Delta omega_NL / omega_0
            = - (1 / 2) * (int Delta eps_r(r) |E_tilde(r)|^2 dV)
                        / (int eps_r(r) |E_tilde(r)|^2 dV)
            = - (3 / 8) * (int_{Omega_NL} chi^(3)(r) |E_tilde(r)|^4 dV)
                        / (int eps_r(r) |E_tilde(r)|^2 dV)
            = - (3 * chi^(3) * U) / (4 * eps_0 * n_0^4 * V_eff,NL)
            = - (c * n_2 * U) / (n_0^2 * V_eff,NL),

    where ``U = (1/2) int eps_0 eps_r(r) |E_tilde(r)|^2 dV`` [J] is the stored
    electromagnetic energy of the mode.

    In a homogeneous ``D``-dimensional standing-wave cavity (``D = 1, 2, 3``)
    with ``E_tilde(r) = E_peak prod_{j=1}^D sin(k_j x_j)`` and uniform
    ``eps_r = n_0^2``, the spatial overlap ratio is
    ``(int sin^4 dx) / (int sin^2 dx) = (3/4)^D`` (or ``(3/4)^(D-1)`` for a
    unidirectional azimuthal travelling wave along one periodic coordinate),
    giving::

        Delta omega_NL / omega_0 = - (3/8) * (3/4)^D * (chi^(3) / eps_r) * E_peak^2
                                 = - (9/32) * (chi^(3) / eps_r) * E_peak^2   (for D = 1).

    Parameters
    ----------
    omega_0 : float
        Unperturbed cold-cavity angular resonance frequency [rad/s], ``> 0``.
    chi3 : float or array_like
        Third-order susceptibility ``chi^(3)`` [m^2/V^2].
    e_field : array_like, optional
        Modal electric-field profile ``E_tilde(r)`` [V/m] on the grid.
    dV : float or array_like, optional
        Cell/edge volume weights [m^3] when ``e_field`` is provided.
    eps_r : float or array_like, optional
        Relative permittivity ``eps_r`` [-]. Default ``1.0``.
    nl_mask : array_like, optional
        Nonlinear region mask or edge weights when ``e_field`` is provided.
    stored_energy : float or array_like, optional
        Total electromagnetic energy ``U`` [J] stored in the mode (used together
        with ``V_eff``).
    V_eff : float, optional
        Effective nonlinear mode volume ``V_eff,NL`` [m^3] (used together with
        ``stored_energy``).
    E_peak : float or array_like, optional
        Peak standing-wave electric field amplitude [V/m] for an analytical
        ``cavity_dim``-dimensional sin-mode cavity.
    cavity_dim : int, optional
        Number of standing-wave sine dimensions ``D`` in ``{0, 1, 2, 3}`` when
        ``E_peak`` is used. Default ``1`` (1D Fabry-Perot cavity).
    travelling_wave : bool, optional
        If True with ``E_peak``, reduce the number of standing-wave factors of
        ``3/4`` by one (e.g. a 1D ring WGM travelling wave has spatial ratio 1,
        and a 2D ring WGM with radial standing profile has one transverse factor).
    factor : float, optional
        Temporal perturbation factor ``(1/2) * (3/4) = 3/8 = 0.375``. Exposed
        for mutation testing.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``'delta_omega'``: angular frequency shift ``Delta omega_NL`` [rad/s],
        - ``'delta_f'``: frequency shift ``Delta f_NL = Delta omega_NL / (2 pi)`` [Hz],
        - ``'rel_shift'``: fractional shift ``Delta omega_NL / omega_0`` [-],
        - ``'V_eff'``: effective nonlinear mode volume [m^3] if computed or given,
        - ``'stored_energy'``: stored modal energy ``U`` [J] if computed or given.
    """
    w0 = float(omega_0)
    fac = float(factor)

    if e_field is not None:
        e_arr = np.asarray(e_field)
        e2 = np.abs(e_arr) ** 2
        vol = 1.0 if dV is None else np.asarray(dV, dtype=float)
        eps_arr = np.asarray(eps_r, dtype=float)
        w_nl = 1.0 if nl_mask is None else np.asarray(nl_mask, dtype=float)
        chi3_arr = np.asarray(chi3, dtype=float)

        denom = float(np.sum(eps_arr * e2 * vol))
        numer = np.sum(w_nl * chi3_arr * (e2**2) * vol)
        rel_shift = -fac * numer / denom
        v_eff_val = effective_nonlinear_volume(e2, vol, eps_r=eps_arr, nl_mask=w_nl)
        u_val = 0.5 * eps_0 * denom
    elif stored_energy is not None and V_eff is not None:
        u_val = np.asarray(stored_energy, dtype=float)
        v_eff_val = float(V_eff)
        eps_sc = float(eps_r)
        chi3_sc = float(chi3)
        # Since fac = 3/8 and U = 0.5 * eps_0 * int eps_r |E|^2 dV:
        # -fac * chi3 * int |E|^4 / int eps_r |E|^2 = -(2 * fac) * chi3 * U / (eps_0 * eps_r^2 * V_eff)
        rel_shift = -(2.0 * fac) * chi3_sc * u_val / (eps_0 * (eps_sc**2) * v_eff_val)
    elif E_peak is not None:
        e_pk = np.asarray(E_peak, dtype=float)
        eps_sc = float(eps_r)
        chi3_sc = float(chi3)
        n_sw = max(0, int(cavity_dim) - (1 if travelling_wave else 0))
        spatial_ratio = (0.75) ** n_sw
        rel_shift = -fac * spatial_ratio * (chi3_sc / eps_sc) * (e_pk**2)
        v_eff_val = None
        u_val = None
    else:
        raise ValueError(
            "Provide either `e_field`, `(stored_energy, V_eff)`, or `E_peak`."
        )

    d_omega = w0 * rel_shift
    d_f = d_omega / (2.0 * np.pi)
    if np.ndim(rel_shift) == 0:
        rel_shift = float(rel_shift)
        d_omega = float(d_omega)
        d_f = float(d_f)
    return {
        "delta_omega": d_omega,
        "delta_f": d_f,
        "rel_shift": rel_shift,
        "V_eff": v_eff_val,
        "stored_energy": u_val if u_val is None or np.ndim(u_val) > 0 else float(u_val),
    }


DEFAULT_CPML_TAPER_CELLS = 20

SOREF_BENNETT_1550NM = {
    "fc_alpha_e_cm2": 8.5e-18,
    "fc_alpha_h_cm2": 6.0e-18,
    "fc_dn_e_cm3": 8.8e-22,
    "fc_dn_h_coeff": 8.5e-18,
    "fc_dn_h_exp": 0.8,
}
"""Soref & Bennett (1987) free-carrier coefficients of silicon at 1550 nm, as quoted in
Lin, Painter & Agrawal, Opt. Express 15, 16604 (2007), Eqs. (18)-(19):
``Delta n = -(8.8e-22 N_e + 8.5e-18 N_h^0.8)``, ``Delta alpha [1/cm] = 8.5e-18 N_e + 6.0e-18 N_h``
(``N`` in cm^-3). Pass as ``KerrMaterial(..., **SOREF_BENNETT_1550NM)``."""
"""
Default length [cells] of the raised-cosine ramp of the chi2/chi3 weights before a
CPML entrance. The backward second harmonic launched where the nonlinearity ends is
proportional to the Fourier transform of the ramp's derivative at
``dk = k2 + 2 k1`` (about ``2 k2``); for a raised cosine of length ``l`` it is
``|cos(dk l / 2)| / |1 - (dk l / pi)^2|`` times the hard-clip value, i.e. 1/15 at
``l`` = one harmonic wavelength (20 cells at 20 cells per harmonic wavelength).
"""


class NonlinearMaterial(list):
    """
    Base class for nonlinear optical materials in `SolverFIT3D`.

    Like `DispersiveMaterial` and `GainMaterial`, a `NonlinearMaterial` instance
    is also a 3-element list ``[eps_inf, 1.0, 0.0]`` so it can be passed wherever
    Wakis expects a static material triple ``[eps_r, mu_r, sigma]``.
    """

    is_nonlinear = True
    has_electric = True
    has_magnetic = False
    is_mu_anisotropic = False

    def __init__(self, eps_inf=1.0, sigma=0.0, name=None):
        if float(eps_inf) <= 0.0:
            raise ValueError(f"eps_inf must be > 0, got {eps_inf}.")
        if float(sigma) < 0.0:
            raise ValueError(f"sigma must be >= 0, got {sigma}.")
        self.eps_inf = float(eps_inf)
        self.sigma = float(sigma)
        self.name = name
        super().__init__([self.eps_inf, 1.0, 0.0])

    @property
    def n0(self):
        """High-frequency linear refractive index ``sqrt(eps_inf)`` [-]."""
        return float(np.sqrt(self.eps_inf))


class KerrMaterial(NonlinearMaterial):
    """
    Instantaneous Kerr (``chi^(3)``) and delayed Raman nonlinear material for `SolverFIT3D`.

    Models the constitutive relation (Taflove & Hagness 2005 [1], Ch. 9; Joseph
    & Taflove 1997 [2])::

        D(t) = eps_0 eps_inf E(t) + P_lin(t)
               + eps_0 chi^(3) [ (1 - f_R) |E(t)|^2 + f_R S(t) ] E(t),

    where ``S(t)`` is the delayed Raman vibrational response obeying::

        d^2 S / dt^2 + 2 Gamma_R dS/dt + Omega_R^2 S = Omega_R^2 |E(t)|^2.

    Parameters
    ----------
    eps_inf : float, optional
        High-frequency relative permittivity ``eps_inf > 0`` [-]. Default ``1.0``.
    chi3 : float, optional
        Isotropic third-order nonlinear susceptibility ``chi^(3)`` [m^2/V^2].
        Default ``0.0``.
    n2 : float, optional
        Intensity-dependent Kerr refractive index ``n_2`` [m^2/W]. If provided,
        sets ``chi3 = (4/3) * c * eps_0 * eps_inf * n2``. Cannot be specified
        simultaneously with a non-zero ``chi3``.
    f_R : float, optional
        Fractional Raman contribution in ``[0, 1]`` [-]. Default ``0.0`` (purely
        instantaneous electronic Kerr response; ``f_R = 0.18`` for silica).
    tau_1 : float, optional
        Raman vibrational period parameter ``tau_1`` [s], ``> 0`` (Blow & Wood
        1989 [4]; ``12.2 fs`` for silica). Default ``12.2e-15``.
    tau_2 : float, optional
        Raman damping lifetime ``tau_2`` [s], ``> 0`` (``32.0 fs`` for silica).
        Default ``32.0e-15``.
    omega_R : float, optional
        Explicit Raman oscillator frequency ``Omega_R`` [rad/s], ``> 0``.
        Overrides ``sqrt(1/tau_1^2 + 1/tau_2^2)`` if given.
    gamma_R : float, optional
        Explicit Raman damping coefficient ``Gamma_R`` [rad/s], ``>= 0`` in
        ``d^2 S/dt^2 + 2 Gamma_R dS/dt + Omega_R^2 S = Omega_R^2 |E|^2``.
        Overrides ``1 / tau_2`` if given.
    poles : sequence of Pole, optional
        Optional linear dispersive poles (`Lorentz`, `Drude`, `Debye` from
        `wakis.dispersive`). Default ``()``.
    sigma : float, optional
        Static electric conductivity [S/m], ``>= 0``. Default ``0.0``.
    method : {'newton', 'fixed_point', 'explicit_ade'}, optional
        Time-domain nonlinear E-field update algorithm:
        - ``'newton'`` (default): per-edge cubic Newton-Raphson solver,
        - ``'fixed_point'``: Picard fixed-point iteration,
        - ``'explicit_ade'``: explicit predictor-corrector ``P_NL`` ADE update.
    max_iter : int, optional
        Maximum iterations per step for ``'newton'`` or ``'fixed_point'``.
        Default ``6``.
    tol : float, optional
        Relative convergence tolerance for ``'newton'`` or ``'fixed_point'``.
        Default ``1e-13``.
    coupling : {'edge', 'cell', 'octant'}, optional
        Whether ``|E|^2`` in the instantaneous Kerr update is evaluated per edge
        (``'edge'``, default), summed over ``E_x^2 + E_y^2 + E_z^2`` of the three
        edges leaving each node (``'cell'``, first order), or averaged over the 8
        corner octants of the primary cells around each edge (``'octant'``,
        second order, energy conserving; ``method='newton'`` only).
    cpml_taper_cells : int or None, optional
        Length [cells] of the raised-cosine ramp that takes the ``chi^(2)`` and
        ``chi^(3)`` weights from 1 to 0 at the entrance of a CPML layer (the
        layer itself is linear). ``None`` uses `DEFAULT_CPML_TAPER_CELLS`; ``0``
        is the hard clip (abrupt end of the nonlinearity at the entrance).
        Only CPML faces whose layer the material enters (some sample strictly
        inside the layer) are tapered; a structure that ends at or before the
        CPML entrance keeps its full nonlinearity.
    degeneracy_factor : float, optional
        Multiplier on the instantaneous ``chi^(3)`` term (default ``1.0``; set to
        ``4.0 / 3.0`` to simulate dropping the ``3/4`` real-field factor in
        mutation checks).
    beta_tpa : float, optional
        Two-photon absorption coefficient ``beta_TPA`` [m/W] (``dI/dz = -beta I^2``
        for a plane wave). Represented in the real-field update as the cubic
        conduction current ``J_TPA = kappa E^3`` with
        ``kappa = (2/3) beta_TPA (eps_0 c n_0)^2`` [A m/V^3], whose cycle average
        at the fundamental equals the ``Im chi^(3)`` loss (see `tpa_kappa`).
        Default ``0.0``. Requires ``coupling='edge'`` and ``method='newton'``.
    carrier_lifetime : float or None, optional
        Effective free-carrier lifetime ``tau_c`` [s]. When > 0, a per-edge
        electron-hole pair density ``N`` [1/m^3] obeys
        ``dN/dt = p_TPA / (2 hbar omega) - N / tau_c`` driven by the discrete
        TPA dissipation ``p_TPA`` and adds free-carrier absorption and
        dispersion (`fc_delta_alpha`, `fc_delta_n`). ``None`` or ``0`` disables
        free carriers. Default ``None``.
    wavelength : float or None, optional
        Vacuum wavelength [m] of the pump; sets the photon energy
        ``hbar omega = h c / wavelength`` in the carrier generation rate.
        Required when ``carrier_lifetime > 0``.
    fc_alpha_e_cm2, fc_alpha_h_cm2 : float, optional
        Free-electron / free-hole absorption coefficients in
        ``Delta alpha [1/cm] = a_e N_e + a_h N_h`` (``N`` in cm^-3), Soref &
        Bennett form. Default ``0.0``; `SOREF_BENNETT_1550NM` holds the 1550 nm
        values.
    fc_dn_e_cm3, fc_dn_h_coeff, fc_dn_h_exp : float, optional
        Free-carrier index change ``Delta n = -(d_e N_e + d_h N_h^p)`` (``N`` in
        cm^-3). Defaults ``0.0, 0.0, 0.8``. TPA creates pairs, ``N_e = N_h = N``.
    name : str, optional
        Optional material name.
    """

    def __init__(
        self,
        eps_inf=1.0,
        chi3=0.0,
        *,
        n2=None,
        f_R=0.0,
        tau_1=12.2e-15,
        tau_2=32.0e-15,
        omega_R=None,
        gamma_R=None,
        poles=(),
        sigma=0.0,
        method="newton",
        max_iter=6,
        tol=1e-13,
        coupling="edge",
        degeneracy_factor=1.0,
        name=None,
        cpml_taper_cells=None,
        beta_tpa=0.0,
        carrier_lifetime=None,
        wavelength=None,
        fc_alpha_e_cm2=0.0,
        fc_alpha_h_cm2=0.0,
        fc_dn_e_cm3=0.0,
        fc_dn_h_coeff=0.0,
        fc_dn_h_exp=0.8,
    ):
        super().__init__(eps_inf=eps_inf, sigma=sigma, name=name)
        if n2 is not None:
            if float(chi3) != 0.0:
                raise ValueError("Specify either `chi3` or `n2`, not both.")
            chi3 = n2_to_chi3(n2, eps_r=self.eps_inf)
        self.chi3 = float(chi3)
        self.degeneracy_factor = float(degeneracy_factor)
        self.chi3_eff = self.chi3 * self.degeneracy_factor

        self.f_R = float(f_R)
        if not (0.0 <= self.f_R <= 1.0):
            raise ValueError(f"f_R must be in [0, 1], got {self.f_R}.")

        self.tau_1 = float(tau_1)
        self.tau_2 = float(tau_2)
        if self.tau_1 <= 0.0 or self.tau_2 <= 0.0:
            raise ValueError("Raman time constants tau_1 and tau_2 must be > 0.")

        if omega_R is not None:
            self.omega_R = float(omega_R)
        else:
            self.omega_R = float(np.sqrt(1.0 / self.tau_1**2 + 1.0 / self.tau_2**2))
        if gamma_R is not None:
            self.gamma_R = float(gamma_R)
        else:
            self.gamma_R = float(1.0 / self.tau_2)
        if self.omega_R <= 0.0:
            raise ValueError(f"omega_R must be > 0, got {self.omega_R}.")
        if self.gamma_R < 0.0:
            raise ValueError(f"gamma_R must be >= 0, got {self.gamma_R}.")

        self.poles = tuple(poles)
        self._linear_dispersive = (
            DispersiveMaterial(self.eps_inf, list(self.poles), sigma=self.sigma)
            if (self.poles or self.sigma > 0.0)
            else None
        )

        method_clean = str(method).strip().lower()
        if method_clean not in ("newton", "fixed_point", "explicit_ade"):
            raise ValueError(
                f"Unknown nonlinear update method {method!r}; expected "
                "'newton', 'fixed_point', or 'explicit_ade'."
            )
        self.method = method_clean
        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        self.tol = float(tol)

        coupling_clean = str(coupling).strip().lower()
        if coupling_clean not in ("edge", "cell", "octant"):
            raise ValueError(
                f"Unknown coupling mode {coupling!r}; expected 'edge', 'cell' or 'octant'."
            )
        if coupling_clean == "octant" and self.method != "newton":
            raise ValueError("coupling='octant' supports method='newton' only.")
        self.coupling = coupling_clean

        taper = DEFAULT_CPML_TAPER_CELLS if cpml_taper_cells is None else cpml_taper_cells
        if int(taper) != taper or int(taper) < 0:
            raise ValueError(
                f"cpml_taper_cells must be a non-negative integer, got {cpml_taper_cells!r}."
            )
        self.cpml_taper_cells = int(taper)

        self.beta_tpa = float(beta_tpa)
        if self.beta_tpa < 0.0:
            raise ValueError(f"beta_tpa must be >= 0 (passive), got {beta_tpa}.")
        tau_c = 0.0 if carrier_lifetime is None else float(carrier_lifetime)
        if tau_c < 0.0:
            raise ValueError(f"carrier_lifetime must be >= 0, got {carrier_lifetime}.")
        self.carrier_lifetime = tau_c
        self.wavelength = None if wavelength is None else float(wavelength)
        self.fc_alpha_e_cm2 = float(fc_alpha_e_cm2)
        self.fc_alpha_h_cm2 = float(fc_alpha_h_cm2)
        if self.fc_alpha_e_cm2 < 0.0 or self.fc_alpha_h_cm2 < 0.0:
            raise ValueError("free-carrier absorption coefficients must be >= 0 (passive).")
        self.fc_dn_e_cm3 = float(fc_dn_e_cm3)
        self.fc_dn_h_coeff = float(fc_dn_h_coeff)
        self.fc_dn_h_exp = float(fc_dn_h_exp)
        if self.carrier_lifetime > 0.0:
            if self.beta_tpa == 0.0:
                raise ValueError("free carriers are generated by TPA: set beta_tpa > 0.")
            if self.wavelength is None or self.wavelength <= 0.0:
                raise ValueError(
                    "carrier_lifetime > 0 needs the pump `wavelength` [m] (photon energy)."
                )
        if self.has_tpa and self.poles and self.wavelength is None:
            raise ValueError(
                "beta_tpa with linear poles needs the pump `wavelength` [m]: kappa and the "
                "free-carrier terms use the linear index n(wavelength), not sqrt(eps_inf)."
            )
        if self.has_tpa and (self.coupling != "edge" or self.method != "newton"):
            raise ValueError(
                "beta_tpa / free carriers support coupling='edge' with method='newton' only."
            )

    @property
    def has_tpa(self):
        """True if two-photon absorption is active (``beta_tpa > 0``)."""
        return bool(self.beta_tpa > 0.0)

    @property
    def has_free_carriers(self):
        """True if TPA-generated free carriers are tracked (``carrier_lifetime > 0``)."""
        return bool(self.carrier_lifetime > 0.0 and self.beta_tpa > 0.0)

    @property
    def n_pump(self):
        """Linear index at the pump ``Re sqrt(eps_lin(c / wavelength))`` (``sqrt(eps_inf)`` without wavelength)."""
        if self.wavelength is None:
            return self.n0
        return float(np.real(np.sqrt(self.epsilon_linear(c_light / self.wavelength))))

    @property
    def tpa_kappa(self):
        """
        Cubic TPA conductance ``kappa = (2/3) beta_TPA (eps_0 c n_0)^2`` [A m/V^3], ``n_0 = n_pump``.

        For ``E = E_0 cos(omega t)``, ``<kappa E^4> = (3/8) kappa E_0^4 = beta_TPA I^2``
        with ``I = (1/2) c eps_0 n_0 E_0^2``; equivalently the fundamental-frequency
        phasor of ``kappa E^3`` is ``(3/4) kappa |E|^2 E = i omega eps_0 (-i Im chi3_equiv)
        (3/4)|E|^2 E`` with ``Im chi3 = kappa / (eps_0 omega)``, i.e.
        ``beta = 3 omega Im chi3 / (2 eps_0 c^2 n_0^2)`` (Lin et al. 2007, Eq. 8).
        """
        return (2.0 / 3.0) * self.beta_tpa * (eps_0 * c_light * self.n_pump) ** 2

    @property
    def photon_energy_J(self):
        """Pump photon energy ``hbar omega = h c / wavelength`` [J] (``None`` if unset)."""
        if self.wavelength is None:
            return None
        from scipy.constants import h as h_planck

        return h_planck * c_light / self.wavelength

    def fc_delta_alpha(self, N_m3):
        """Free-carrier power absorption ``Delta alpha`` [1/m] for pair density ``N`` [1/m^3]."""
        n_cm3 = np.asarray(N_m3, dtype=float) * 1e-6
        return (self.fc_alpha_e_cm2 + self.fc_alpha_h_cm2) * n_cm3 * 100.0

    def fc_delta_n(self, N_m3):
        """Free-carrier index change ``Delta n`` [-] for pair density ``N`` [1/m^3]."""
        n_cm3 = np.maximum(np.asarray(N_m3, dtype=float), 0.0) * 1e-6
        return -(self.fc_dn_e_cm3 * n_cm3 + self.fc_dn_h_coeff * n_cm3**self.fc_dn_h_exp)

    def tpa_steady_state_density(self, intensity):
        """CW steady-state pair density ``N = beta I^2 tau_c / (2 hbar omega)`` [1/m^3]."""
        I = np.asarray(intensity, dtype=float)
        return self.beta_tpa * I**2 * self.carrier_lifetime / (2.0 * self.photon_energy_J)

    @property
    def n2(self):
        """Intensity-dependent Kerr refractive index ``n_2`` [m^2/W] at ``n_0 = sqrt(eps_inf)``."""
        return chi3_to_n2(self.chi3_eff, eps_r=self.eps_inf)

    @property
    def has_raman(self):
        """True if delayed Raman response is active (``f_R > 0`` and ``chi3 != 0``)."""
        return bool(self.f_R > 0.0 and self.chi3_eff != 0.0)

    def epsilon_linear(self, f):
        """
        Continuous linear relative permittivity ``eps_lin(f)`` in ``exp(+i w t)`` convention.

        Parameters
        ----------
        f : float or array_like
            Frequency [Hz].

        Returns
        -------
        eps : complex or ndarray
            Linear complex relative permittivity [-].
        """
        if self._linear_dispersive is not None:
            return self._linear_dispersive.epsilon(f)
        f_arr = np.asarray(f, dtype=float)
        out = np.full_like(f_arr, self.eps_inf, dtype=complex)
        return complex(out) if f_arr.ndim == 0 else out

    def epsilon_linear_discrete(self, f, dt):
        """
        Discrete linear relative permittivity ``eps_lin,d(f, dt)`` at timestep ``dt`` [s].
        """
        if self._linear_dispersive is not None:
            return self._linear_dispersive.epsilon_discrete(f, dt)
        f_arr = np.asarray(f, dtype=float)
        out = np.full_like(f_arr, self.eps_inf, dtype=complex)
        return complex(out) if f_arr.ndim == 0 else out

    epsilon = epsilon_linear
    epsilon_discrete = epsilon_linear_discrete

    def epsilon_kerr(self, f, E_amp=0.0, *, intensity=None, factor=0.75):
        """
        Effective continuous-wave relative permittivity including the Kerr shift.

        For a monochromatic wave of peak amplitude ``|E_0|`` (or intensity ``I``),
        ``eps_eff(f) = eps_lin(f) + factor * chi^(3) * |E_0|^2`` with ``factor = 3/4``
        (since both the instantaneous fraction ``1 - f_R`` and the DC component of
        the Raman response ``f_R * H_R(0) = f_R`` contribute to the CW index shift).
        """
        eps_lin = self.epsilon_linear(f)
        if intensity is not None:
            n_real = (
                float(np.real(np.sqrt(eps_lin)))
                if np.ndim(eps_lin) == 0
                else np.real(np.sqrt(eps_lin))
            )
            e2 = 2.0 * np.asarray(intensity, dtype=float) / (c_light * eps_0 * n_real)
        else:
            e2 = np.abs(np.asarray(E_amp)) ** 2
        return eps_lin + float(factor) * self.chi3_eff * e2

    def raman_impulse_response(self, t):
        """
        Causal delayed Raman impulse response ``h_R(t)`` [1/s] for time ``t`` [s].

        Satisfies ``d^2 h_R/dt^2 + 2 Gamma_R dh_R/dt + Omega_R^2 h_R = Omega_R^2 delta(t)``
        and ``int_0^infty h_R(t) dt = 1``::

            h_R(t) = (Omega_R^2 / omega_d) exp(-Gamma_R t) sin(omega_d t) Theta(t),

        where ``omega_d = sqrt(Omega_R^2 - Gamma_R^2) = 1 / tau_1``.
        """
        t_arr = np.asarray(t, dtype=float)
        scalar = t_arr.ndim == 0
        t_pos = np.maximum(t_arr, 0.0)
        disc = self.omega_R**2 - self.gamma_R**2
        if disc > 0.0:
            omega_d = np.sqrt(disc)
            h = (
                (self.omega_R**2 / omega_d)
                * np.exp(-self.gamma_R * t_pos)
                * np.sin(omega_d * t_pos)
            )
        elif disc == 0.0:
            h = (self.omega_R**2) * t_pos * np.exp(-self.gamma_R * t_pos)
        else:
            kappa_d = np.sqrt(-disc)
            h = (
                (self.omega_R**2 / kappa_d)
                * np.exp(-self.gamma_R * t_pos)
                * np.sinh(kappa_d * t_pos)
            )
        h = np.where(t_arr >= 0.0, h, 0.0)
        return float(h) if scalar else h

    def raman_susceptibility(self, omega):
        """
        Continuous Raman transfer function ``H_R(omega)`` [-] in ``exp(+i w t)`` convention::

            H_R(omega) = Omega_R^2 / (Omega_R^2 - omega^2 + 2 i Gamma_R omega).
        """
        w = np.asarray(omega, dtype=float)
        out = (self.omega_R**2) / (self.omega_R**2 - w**2 + 2j * self.gamma_R * w)
        return complex(out) if w.ndim == 0 else out

    def raman_susceptibility_discrete(self, omega, dt):
        """
        Discrete ADE Raman transfer function ``H_{R,d}(omega, dt)`` [-] at timestep ``dt`` [s].
        """
        dt = float(dt)
        w = np.asarray(omega, dtype=float)
        w_tilde_sq = (2.0 / dt * np.sin(0.5 * w * dt)) ** 2
        damping = 2j * self.gamma_R * np.sin(w * dt) / dt
        out = (self.omega_R**2) / (self.omega_R**2 - w_tilde_sq + damping)
        return complex(out) if w.ndim == 0 else out

    chi_raman = raman_susceptibility
    chi_raman_discrete = raman_susceptibility_discrete

    def raman_step_coefficients(self, dt):
        """
        Second-order central-difference coefficients ``(alpha_R, xi_R, zeta_R)``
        for ``S^(n+1) = alpha_R S^n + xi_R S^(n-1) + zeta_R |E^n|^2``.
        """
        dt = float(dt)
        den = 1.0 + self.gamma_R * dt
        alpha_r = (2.0 - (self.omega_R * dt) ** 2) / den
        xi_r = (self.gamma_R * dt - 1.0) / den
        zeta_r = ((self.omega_R * dt) ** 2) / den
        return float(alpha_r), float(xi_r), float(zeta_r)

    def is_stable(self, dt, courant=1.0, max_E=0.0):
        """
        Verify whether timestep ``dt`` [s] resolves linear/Raman poles and hyperbolicity.

        Parameters
        ----------
        dt : float
            Solver timestep [s].
        courant : float, optional
            Vacuum Courant number ``c * dt * sqrt(sum 1/dx_i^2)``. Default ``1.0``.
        max_E : float, optional
            Expected peak electric field [V/m] to check hyperbolicity
            ``eps_inf + 3 * (1 - f_R) * chi^(3) * max_E^2 > 0`` for self-defocusing
            media (``chi^(3) < 0``). Default ``0.0``.

        Returns
        -------
        bool
        """
        dt = float(dt)
        if dt <= 0.0:
            return False
        if self.has_raman and self.omega_R * dt >= 2.0:
            return False
        if self._linear_dispersive is not None:
            if not self._linear_dispersive.is_stable(dt, courant=courant):
                return False
        else:
            if courant > np.sqrt(self.eps_inf) * (1.0 + 1e-12):
                return False
        if max_E > 0.0 and self.chi3_eff < 0.0:
            eps_diff = self.eps_inf + 3.0 * (1.0 - self.f_R) * self.chi3_eff * (
                float(max_E) ** 2
            )
            if eps_diff <= 0.0 or courant > np.sqrt(eps_diff):
                return False
        return True

    def __repr__(self):
        label = f"{self.name}: " if self.name else ""
        return (
            f"KerrMaterial({label}eps_inf={self.eps_inf:.6g}, "
            f"chi3={self.chi3:.6g}, f_R={self.f_R:.6g}, method={self.method!r})"
        )


_last_solver_iters: int = 0

_TPA_ROW_KEYS = ("dv", "fc_N", "fc_deps", "tpa_abs", "fca_abs", "fc_shat", "E_prev")


def _xp(*arrays):
    """Return ``cupy`` if any argument is a CUDA device array, else ``numpy``."""
    for a in arrays:
        if a is not None and hasattr(a, "__cuda_array_interface__"):
            import cupy as cp

            return cp
    return np


def _count_bad(bad_mask, owned, reduce_max, xp) -> int:
    """Return count of True entries on ``owned`` rows, reduced across MPI ranks if ``reduce_max`` is given."""
    if owned is not None:
        bad_mask = bad_mask[owned]
    n_local = int(xp.count_nonzero(bad_mask)) if bad_mask.size else 0
    if reduce_max is not None:
        return int(reduce_max(float(n_local)))
    return n_local


def _max_abs_owned(arr, owned, reduce_max, xp) -> float:
    """Return ``max|arr[owned]|`` (``0.0`` if empty), reduced with ``reduce_max`` if given."""
    sub = arr[owned] if owned is not None else arr
    val = float(xp.max(xp.abs(sub))) if sub.size else 0.0
    if reduce_max is not None:
        return float(reduce_max(val))
    return val


def _solve_cubic_kerr_edge(
    a, b, rhs, E_init, max_iter=6, tol=1e-13, owned=None, reduce_max=None
):
    """
    Solve ``a * E + b * E^3 = rhs`` elementwise via Newton-Raphson for real fields.
    """
    global _last_solver_iters
    xp = _xp(rhs, E_init, a, b)
    if xp.iscomplexobj(rhs) or xp.iscomplexobj(E_init):
        raise NotImplementedError(
            "Kerr nonlinear updates require real-valued fields (float64/float32); "
            "complex-dtype fields are not supported because applying |E|^2 E to a "
            "complex phasor overpredicts SPM by 4/3 and omits 3*omega THG."
        )

    # Real fields: f(E) = a * E + b * E^3 - rhs = 0, f'(E) = a + 3 * b * E^2
    e2_init = E_init * E_init
    denom0 = a + b * e2_init
    E = xp.where(denom0 > 1e-30, rhs / denom0, rhs / a)
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        e2 = E * E
        deriv = a + 3.0 * b * e2
        if owned is None and reduce_max is None:
            if xp.any(deriv <= 0.0):
                raise FloatingPointError(
                    "Non-hyperbolic Kerr state encountered (a + 3 * b * E^2 <= 0); "
                    "reduce field amplitude or check self-defocusing chi3 < 0 limit."
                )
        elif _count_bad(deriv <= 0.0, owned, reduce_max, xp) > 0:
            raise FloatingPointError(
                "Non-hyperbolic Kerr state encountered (a + 3 * b * E^2 <= 0); "
                "reduce field amplitude or check self-defocusing chi3 < 0 limit."
            )
        f_val = (a + b * e2) * E - rhs
        dE = f_val / deriv
        E = E - dE
        if owned is None and reduce_max is None:
            if xp.max(xp.abs(dE)) <= tol * (xp.max(xp.abs(E)) + 1e-30):
                break
        else:
            max_de = _max_abs_owned(dE, owned, reduce_max, xp)
            max_e = _max_abs_owned(E, owned, reduce_max, xp)
            if max_de <= tol * (max_e + 1e-30):
                break
    _last_solver_iters = n_iter
    return E


def _solve_local_poly(
    c3, c2, a, rhs, E_init, max_iter=6, tol=1e-13, owned=None, reduce_max=None
):
    """
    Solve ``c3 * E^3 + c2 * E^2 + a * E = rhs`` elementwise for real arrays.
    """
    global _last_solver_iters
    xp = _xp(rhs, E_init, c3, c2, a)
    if xp.iscomplexobj(rhs) or xp.iscomplexobj(E_init):
        raise NotImplementedError(
            "Kerr nonlinear updates require real-valued fields (float64/float32); "
            "complex-dtype fields are not supported because applying |E|^2 E to a "
            "complex phasor overpredicts SPM by 4/3 and omits 3*omega THG."
        )

    rhs_arr = xp.asarray(rhs)
    out_dtype = rhs_arr.dtype if np.issubdtype(rhs_arr.dtype, np.floating) else float
    shape = rhs_arr.shape
    rhs_f = xp.asarray(rhs_arr, dtype=out_dtype)
    c3_arr = xp.broadcast_to(xp.asarray(c3, dtype=out_dtype), shape)
    c2_arr = xp.broadcast_to(xp.asarray(c2, dtype=out_dtype), shape)
    a_arr = xp.broadcast_to(xp.asarray(a, dtype=out_dtype), shape)
    e_init_arr = xp.broadcast_to(xp.asarray(E_init, dtype=out_dtype), shape)

    out = xp.empty(shape, dtype=out_dtype)
    _last_solver_iters = 0
    if owned is None and reduce_max is None:
        if rhs_f.size == 0:
            return out

        quad_mask = c3_arr == 0.0
        if xp.any(quad_mask):
            a_q = a_arr[quad_mask]
            c2_q = c2_arr[quad_mask]
            rhs_q = rhs_f[quad_mask]
            disc = a_q * a_q + 4.0 * c2_q * rhs_q
            bad_q = disc <= 0.0
            if xp.any(bad_q):
                n = int(xp.count_nonzero(bad_q))
                raise FloatingPointError(
                    f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n} edges "
                    "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
                )
            out[quad_mask] = (2.0 * rhs_q) / (a_q + xp.sqrt(disc))

        newton_mask = ~quad_mask
        if xp.any(newton_mask):
            a_n = a_arr[newton_mask]
            c2_n = c2_arr[newton_mask]
            c3_n = c3_arr[newton_mask]
            rhs_n = rhs_f[newton_mask]
            E = e_init_arr[newton_mask].copy()
            n_iter = 0
            for _ in range(max_iter):
                n_iter += 1
                deriv = a_n + (2.0 * c2_n + 3.0 * c3_n * E) * E
                bad_n = deriv <= 0.0
                if xp.any(bad_n):
                    n = int(xp.count_nonzero(bad_n))
                    raise FloatingPointError(
                        f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n} edges "
                        "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
                    )
                f_val = (a_n + (c2_n + c3_n * E) * E) * E - rhs_n
                dE = f_val / deriv
                E = E - dE
                if xp.max(xp.abs(dE)) <= tol * (xp.max(xp.abs(E)) + 1e-30):
                    break
            _last_solver_iters = n_iter
            out[newton_mask] = E

        return out

    owned_arr = (
        xp.broadcast_to(xp.asarray(owned, dtype=bool), shape)
        if owned is not None
        else None
    )
    quad_mask = c3_arr == 0.0
    a_q = a_arr[quad_mask]
    c2_q = c2_arr[quad_mask]
    rhs_q = rhs_f[quad_mask]
    disc = a_q * a_q + 4.0 * c2_q * rhs_q
    bad_q = disc <= 0.0
    own_q = owned_arr[quad_mask] if owned_arr is not None else None
    n_bad_q = _count_bad(bad_q, own_q, reduce_max, xp)
    if n_bad_q > 0:
        raise FloatingPointError(
            f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n_bad_q} edges "
            "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
        )
    if a_q.size:
        out[quad_mask] = (2.0 * rhs_q) / (a_q + xp.sqrt(disc))

    newton_mask = ~quad_mask
    has_newton_local = float(bool(xp.any(newton_mask))) if newton_mask.size else 0.0
    has_newton = (
        (reduce_max(has_newton_local) > 0.0)
        if reduce_max is not None
        else bool(has_newton_local)
    )
    if has_newton:
        a_n = a_arr[newton_mask]
        c2_n = c2_arr[newton_mask]
        c3_n = c3_arr[newton_mask]
        rhs_n = rhs_f[newton_mask]
        E = e_init_arr[newton_mask].copy()
        own_n = owned_arr[newton_mask] if owned_arr is not None else None
        n_iter = 0
        for _ in range(max_iter):
            n_iter += 1
            deriv = a_n + (2.0 * c2_n + 3.0 * c3_n * E) * E
            bad_n = deriv <= 0.0
            n_bad_n = _count_bad(bad_n, own_n, reduce_max, xp)
            if n_bad_n > 0:
                raise FloatingPointError(
                    f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n_bad_n} edges "
                    "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
                )
            f_val = (a_n + (c2_n + c3_n * E) * E) * E - rhs_n
            dE = f_val / deriv
            E = E - dE
            max_de = _max_abs_owned(dE, own_n, reduce_max, xp)
            max_e = _max_abs_owned(E, own_n, reduce_max, xp)
            if max_de <= tol * (max_e + 1e-30):
                break
        _last_solver_iters = n_iter
        if E.size:
            out[newton_mask] = E

    return out


def _solve_cubic_kerr_cell(
    a, b, rhs, E_init, inv, n_cells, max_iter=6, tol=1e-13, owned=None, reduce_max=None
):
    """
    Solve ``(a_e + b_e * u_{cell(e)}) * E_e = rhs_e`` where ``u_c = sum_{e in c} |E_e|^2``.
    """
    global _last_solver_iters
    xp = _xp(rhs, E_init, a, b)
    inv_xp = inv if xp is np else xp.asarray(inv)
    e2_init = xp.abs(E_init) ** 2
    u_cell = xp.bincount(inv_xp, weights=e2_init, minlength=n_cells)
    if owned is not None:
        owned_arr = xp.asarray(owned, dtype=bool)
        if owned_arr.shape == u_cell.shape:
            own_cell = owned_arr
            own_edge = owned_arr[inv_xp]
        else:
            own_edge = owned_arr
            own_cell = (
                xp.bincount(inv_xp, weights=owned_arr.astype(float), minlength=n_cells)
                > 0.0
            )
    else:
        own_cell = None
        own_edge = None
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        u_edge = u_cell[inv_xp]
        denom = a + b * u_edge
        if owned is None and reduce_max is None:
            if xp.any(denom <= 0.0):
                raise FloatingPointError(
                    "Non-hyperbolic Kerr cell state encountered (a + b * |E|^2 <= 0)."
                )
        elif _count_bad(denom <= 0.0, own_edge, reduce_max, xp) > 0:
            raise FloatingPointError(
                "Non-hyperbolic Kerr cell state encountered (a + b * |E|^2 <= 0)."
            )
        E = rhs / denom
        e2 = xp.abs(E) ** 2
        f_cell = u_cell - xp.bincount(inv_xp, weights=e2, minlength=n_cells)
        df_du = 1.0 + xp.bincount(
            inv_xp, weights=2.0 * b * e2 / denom, minlength=n_cells
        )
        if owned is None and reduce_max is None:
            if xp.any(df_du <= 0.0):
                raise FloatingPointError(
                    "Non-hyperbolic Kerr Jacobian encountered in cell-coupled solve."
                )
        elif _count_bad(df_du <= 0.0, own_cell, reduce_max, xp) > 0:
            raise FloatingPointError(
                "Non-hyperbolic Kerr Jacobian encountered in cell-coupled solve."
            )
        du = f_cell / df_du
        u_cell = xp.maximum(0.0, u_cell - du)
        if owned is None and reduce_max is None:
            if xp.max(xp.abs(du)) <= tol * (xp.max(u_cell) + 1e-30):
                break
        else:
            max_du = _max_abs_owned(du, own_cell, reduce_max, xp)
            max_u = _max_abs_owned(u_cell, own_cell, reduce_max, xp)
            if max_du <= tol * (max_u + 1e-30):
                break
    _last_solver_iters = n_iter
    return rhs / (a + b * u_cell[inv_xp])


def _solve_fixed_point_kerr(
    a,
    b,
    rhs,
    E_init,
    max_iter=6,
    tol=1e-13,
    inv=None,
    n_cells=0,
    owned=None,
    reduce_max=None,
):
    """Picard fixed-point iteration ``E^(m+1) = rhs / (a + b * |E^(m)|^2)``."""
    global _last_solver_iters
    xp = _xp(rhs, E_init, a, b)
    inv_xp = None if inv is None else (inv if xp is np else xp.asarray(inv))
    E = E_init.copy()
    n_iter = 0
    for _ in range(max_iter):
        n_iter += 1
        e2 = xp.abs(E) ** 2
        if inv_xp is not None:
            e2 = xp.bincount(inv_xp, weights=e2, minlength=n_cells)[inv_xp]
        denom = a + b * e2
        if owned is None and reduce_max is None:
            if xp.any(denom <= 0.0):
                raise FloatingPointError(
                    "Non-hyperbolic Kerr state encountered in fixed-point iteration."
                )
        elif _count_bad(denom <= 0.0, owned, reduce_max, xp) > 0:
            raise FloatingPointError(
                "Non-hyperbolic Kerr state encountered in fixed-point iteration."
            )
        E_next = rhs / denom
        if owned is None and reduce_max is None:
            diff = xp.max(xp.abs(E_next - E))
            E = E_next
            if diff <= tol * (xp.max(xp.abs(E)) + 1e-30):
                break
        else:
            dE = E_next - E
            E = E_next
            max_de = _max_abs_owned(dE, owned, reduce_max, xp)
            max_e = _max_abs_owned(E, owned, reduce_max, xp)
            if max_de <= tol * (max_e + 1e-30):
                break
    _last_solver_iters = n_iter
    return E


class _NonlinearMpiDescriptor:
    """Return ``'iterative'`` on the class or when octant groups exist, else ``'replica'``."""

    def __get__(self, instance, owner=None):
        if instance is None:
            return "iterative"
        groups = getattr(instance.solver, "_nonlinear_groups", None) or ()
        if any(g.get("stencil") == "octant" for g in groups):
            return "iterative"
        return "replica"


class NonlinearModule(StepModule):
    """
    Step-registry module for ``chi^(2)``, Kerr (``chi^(3)``), and delayed Raman nonlinear media.

    ``mpi`` is ``"iterative"`` because octant-coupled groups exchange ghost
    ``E`` before each Jacobi sweep via ``solver._nonlinear_sweep_exchange`` and
    reduce their stopping residual over owned rows via
    ``solver._mpi_allreduce_max`` (while ``"edge"`` and ``"cell"`` groups are
    edge-local and reduce their Newton / fixed-point stopping residual over
    owned rows) so every rank performs the same number of iterations as the
    serial run.

    Parameters
    ----------
    solver : SolverFIT3D
        Owning FIT solver instance holding ``_nonlinear_groups``.
    """

    name = "nonlinear"
    phase = Phase.E_CONSTITUTIVE
    order = 40
    field = "E"
    owner_policy = "paint"
    star_policy = "own"
    backends = frozenset({"numpy", "cupy"})
    mpi = _NonlinearMpiDescriptor()
    halo = ("E",)
    is_linear = False
    runs_inline = False
    needs_clock = False
    supports: ClassVar[dict] = {
        "tete": "scheme='tete' does not support nonlinear materials; use scheme='yee'.",
        "fused": (
            "Nonlinear media do not support the fused GPU step (fused=True) yet; "
            "use fused=False."
        ),
        "complex_fields": (
            "Nonlinear media require real-valued fields (float64/float32); "
            "complex-dtype fields are not supported because applying |E|^2 E to a "
            "complex phasor overpredicts SPM by 4/3 and omits 3*omega THG."
        ),
        "bloch": (
            "Nonlinear media require real-valued fields (float64/float32); "
            "complex-dtype fields are not supported because applying |E|^2 E to a "
            "complex phasor overpredicts SPM by 4/3 and omits 3*omega THG."
        ),
        "legacy_tfsf": (
            "Nonlinear media are not supported with the legacy beam TFSF/PML block; use CPML."
        ),
        "adjoint": "tangent-linear transpose not implemented (spec 5.3, M7)",
    }
    rejects: ClassVar[dict] = {}

    def __init__(self, solver):
        self.solver = solver

    def rows(self) -> np.ndarray:
        """Return sorted unique host ``int64`` flat row indices across all nonlinear groups."""
        groups = getattr(self.solver, "_nonlinear_groups", None) or ()
        parts = [
            np.asarray(g["idx_host"], dtype=np.int64)
            for g in groups
            if len(g["idx_host"])
        ]
        if not parts:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(parts))

    def restrict(self, lost_rows: np.ndarray) -> None:
        """Relinquish ``lost_rows`` to a later owner by restricting nonlinear groups."""
        lost = np.asarray(lost_rows, dtype=np.int64)
        if lost.size == 0:
            return
        groups = getattr(self.solver, "_nonlinear_groups", None)
        if not groups:
            return
        for group in groups:
            keep = ~np.isin(group["idx_host"], lost)
            if not keep.all():
                _restrict_nonlinear_group(group, keep, solver=self.solver)
        if not getattr(self.solver, "use_mpi", False):
            self.solver._nonlinear_groups = [
                g for g in groups if g["idx_host"].size > 0
            ]
        self.solver._rebuild_nonlinear_owned()

    def capture(self, ctx: StepContext):
        """Capture per-group level-``n`` electric field values ``E^n`` [V/m] before the base step."""
        groups = getattr(self.solver, "_nonlinear_groups", None) or ()
        return [
            None if g["same_eps"] else self.solver.E.array[g["idx"]].copy()
            for g in groups
        ]

    def apply(self, ctx: StepContext) -> None:
        """Apply the nonlinear Kerr/Raman E update using captured ``ctx.old[self]``."""
        self.solver._nl_step = ctx.n
        self.solver._apply_nonlinear_groups(ctx.old[self])
        self.solver._nl_step = ctx.n + 1

    def fused_hooks(self, fused) -> tuple | None:
        """Return ``None`` (nonlinear media do not support the fused GPU step)."""
        return None

    def state(self) -> dict:
        """Return mapping ``key -> live_array`` across all nonlinear groups without copying."""
        out = {}
        groups = getattr(self.solver, "_nonlinear_groups", None) or ()
        for i, g in enumerate(groups):
            out[f"g{i}.p_nl"] = g["p_nl"]
            for k, (_, _, _, p, p_old) in enumerate(g["lorentz"]):
                out[f"g{i}.lorentz_{k}_p"] = p
                out[f"g{i}.lorentz_{k}_p_old"] = p_old
            for k, (_, _, p_deb) in enumerate(g["debye"]):
                out[f"g{i}.debye_{k}_p"] = p_deb
            if g["raman"] is not None:
                out[f"g{i}.raman_s"] = g["raman"][3]
                out[f"g{i}.raman_s_old"] = g["raman"][4]
            for key in ("fc_N", "fc_deps", "tpa_abs", "fca_abs", "fc_shat", "E_prev"):
                if key in g:
                    out[f"g{i}.{key}"] = g[key]
        return out

    def set_state(self, state: dict) -> None:
        """Copy values from ``state`` into the live auxiliary arrays of each nonlinear group."""
        xp = getattr(getattr(self.solver, "E", None), "xp", np)
        if xp is not np:
            state = {k: xp.asarray(v) for k, v in state.items()}
        super().set_state(state)
        for g in getattr(self.solver, "_nonlinear_groups", None) or ():
            init_loc = bool(xp.any(g["p_nl"] != 0.0)) if g["p_nl"].size else False
            if getattr(self.solver, "use_mpi", False):
                init_loc = bool(self.solver._mpi_allreduce_max(float(init_loc)) > 0.0)
            g["initialized"] = init_loc
            if "E_prev" in g:
                started = bool(xp.any(g["E_prev"] != 0.0)) if g["E_prev"].size else False
                if getattr(self.solver, "use_mpi", False):
                    started = bool(self.solver._mpi_allreduce_max(float(started)) > 0.0)
                g["tpa_started"] = started

    def reset(self) -> None:
        """Zero all auxiliary nonlinear polarizations, Raman states, and linear poles in place."""
        self.solver._last_nonlinear_sweeps = 0
        self.solver._nl_step = 0
        self.solver._warned_many_sweeps = False
        for g in getattr(self.solver, "_nonlinear_groups", None) or ():
            g["p_nl"].fill(0.0)
            g["initialized"] = False
            if g["raman"] is not None:
                g["raman"][3].fill(0.0)
                g["raman"][4].fill(0.0)
            for _, _, _, p, p_old in g["lorentz"]:
                p.fill(0.0)
                p_old.fill(0.0)
            for _, _, p_deb in g["debye"]:
                p_deb.fill(0.0)
            for key in ("fc_N", "fc_deps", "tpa_abs", "fca_abs", "fc_shat", "E_prev"):
                if key in g:
                    g[key].fill(0.0)
                    g["tpa_started"] = False

    def memory_bytes(self) -> dict:
        """
        Return live memory usage [B] of the nonlinear module.

        Returns
        -------
        dict
            Dictionary with keys:

            * ``"host"``: summed ``nbytes`` of live host `state()` arrays [B],
            * ``"device"``: summed ``nbytes`` of live device `state()` arrays [B],
            * ``"transient"``: per-step field capture buffer size [B],
            * ``"static"``: exact summed ``nbytes`` of every distinct (by ``id``)
              non-`state()` array reachable in ``solver._nonlinear_groups`` [B],
            * ``"scratch"``: calibrated peak per-step temporary allocation [B]
              from `estimate_bytes` for the live group configuration.
        """
        base = super().memory_bytes()
        state_ids = {id(a) for a in self.state().values()}
        seen_static = {}

        def _walk(val):
            if hasattr(val, "nbytes") and hasattr(val, "dtype"):
                obj_id = id(val)
                if obj_id not in state_ids:
                    seen_static[obj_id] = int(val.nbytes)
            elif isinstance(val, (list, tuple)):
                for item in val:
                    _walk(item)

        groups = getattr(self.solver, "_nonlinear_groups", None) or ()
        scratch_total = 0
        dtype = getattr(self.solver, "dtype", np.float64)
        for g in groups:
            for v in g.values():
                _walk(v)
            mat = g["material"]
            eb = self.estimate_bytes(
                int(g["idx_host"].size),
                dtype=dtype,
                n_lorentz=len(g["lorentz"]),
                n_debye=len(g["debye"]),
                raman=g["raman"] is not None,
                coupling=mat.coupling,
                n_cells=int(g["n_cells"]),
                same_eps=bool(g["same_eps"]),
                chi2=(g.get("chi2_aaa") is not None or g.get("stencil") == "octant"),
                chi3=mat.chi3_eff != 0.0,
            )
            scratch_total += int(eb["scratch"])

        base["static"] = int(sum(seen_static.values()))
        base["scratch"] = int(scratch_total)
        return base

    @classmethod
    def estimate_bytes(cls, n_rows: int, dtype="float64", **params) -> dict:
        """
        Estimate memory usage [B] for ``n_rows`` nonlinear electric edges.

        Formula
        -------
        * State arrays (``"host"``): ``(1 + 2 * (n_lorentz + n_drude) + n_debye)
          * n_rows * itemsize + 2 * n_raman * 8`` [B], where
          ``n_raman = n_cells`` (when ``coupling="cell"``) or ``n_rows`` (when
          ``coupling="edge"`` or ``"octant"``) if ``raman=True`` else ``0``.
        * Static group arrays (``"static"``): for ``coupling`` in ``{"edge",
          "cell"}``, ``(16 + (5 + int(chi2)) * itemsize) * n_rows + 8 * n_cells
          + 24 * (n_lorentz + n_drude) + 16 * n_debye`` [B]; for
          ``coupling="octant"``, ``(152 + 21 * itemsize) * n_rows + 8 * n_cells
          + 216 + 24 * (n_lorentz + n_drude) + 16 * n_debye`` [B] (adding
          ``comp`` ``int64[n_rows]``, ``nb_b`` and ``nb_c`` ``int64[n_rows, 8]``,
          ``w2`` and ``w3`` ``dtype[n_rows, 8]``, and ``chi2_grid``
          ``float64[3, 3, 3]``).
        * Per-step capture (``"transient"``): ``0`` if ``same_eps=True`` else
          ``n_rows * itemsize`` [B].
        * Per-step temporary peak (``"scratch"``): calibrated slope from
          ``studies/chi2-backends/calibrate_nonlinear.py`` scaled by
          ``n_rows * (itemsize / 8)`` [B] for ``"edge"``/``"cell"``, or
          ``(10 * n_rows + 48 * min(n_rows, 200_000)) * itemsize`` [B] for the
          chunked octant gather (assuming ``chunk_rows = 200_000``).

        Parameters
        ----------
        n_rows : int
            Number of owned electric edges.
        dtype : data-type, optional
            Field data type (default ``"float64"``).
        **params
            ``n_lorentz`` (int, default 0), ``n_drude`` (int, default 0),
            ``n_debye`` (int, default 0), ``raman`` (bool, default False),
            ``coupling`` (str, default ``"cell"``), ``n_cells`` (int, optional),
            ``same_eps`` (bool, default False), ``chi2`` (bool, default False),
            ``chi3`` (bool, default True).

        Returns
        -------
        dict
            ``{"host": int, "device": int, "transient": int, "static": int, "scratch": int}`` [B].
        """
        n = int(n_rows)
        itemsize = int(np.dtype(dtype).itemsize)
        n_lor = int(params.get("n_lorentz", 0)) + int(params.get("n_drude", 0))
        n_deb = int(params.get("n_debye", 0))
        raman = bool(params.get("raman", False))
        coupling = str(params.get("coupling", "cell"))
        chi2 = bool(params.get("chi2", False))
        chi3 = bool(params.get("chi3", True))
        if "n_cells" in params and params["n_cells"] is not None:
            n_cells = int(params["n_cells"])
        else:
            n_cells = max(1, round(n / 3.0)) if n > 0 else 0
        raman_elems = (n_cells if coupling == "cell" else n) if raman else 0
        state_b = (1 + 2 * n_lor + n_deb) * n * itemsize + 2 * raman_elems * 8
        same_eps = bool(params.get("same_eps", False))

        if n <= 0:
            static_b = 0
            scratch_b = 0
        elif coupling == "octant":
            static_per_row = (
                _NL_STATIC_OCTANT_INT64_BYTES_PER_ROW
                + (_NL_STATIC_BASE_FLOATS + _NL_STATIC_OCTANT_FLOATS) * itemsize
            )
            static_b = (
                static_per_row * n
                + _NL_STATIC_INT64_BYTES_PER_CELL * n_cells
                + 216
                + 24 * n_lor
                + 16 * n_deb
            )
            if same_eps:
                scratch_b = 0
            else:
                m_chunk = min(n, 200_000)
                scratch_b = (10 * n + 48 * m_chunk) * itemsize
        else:
            static_per_row = (
                _NL_STATIC_INT64_BYTES_PER_ROW
                + (_NL_STATIC_BASE_FLOATS + (_NL_STATIC_CHI2_FLOATS if chi2 else 0))
                * itemsize
            )
            static_b = (
                static_per_row * n
                + _NL_STATIC_INT64_BYTES_PER_CELL * n_cells
                + 24 * n_lor
                + 16 * n_deb
            )
            if same_eps:
                scratch_b = 0
            else:
                kind_key = _nl_calibration_key(
                    chi2=chi2, chi3=chi3, raman=raman, coupling=coupling
                )
                scratch_b = round(
                    _NL_SCRATCH_BYTES_PER_ROW[kind_key] * (itemsize / 8.0) * n
                )

        return {
            "host": state_b,
            "device": 0,
            "transient": 0 if same_eps else n * itemsize,
            "static": int(static_b),
            "scratch": int(scratch_b),
        }

    @classmethod
    def estimate_seconds(cls, n_rows: int, **params) -> float:
        """
        Estimate single-core CPU runtime [s/step] for ``n_rows`` nonlinear electric edges.

        Calibrated by ``studies/chi2-backends/calibrate_nonlinear.py`` across
        ``21x19x23``, ``33x31x35``, and ``51x49x53`` grids with ``OMP_NUM_THREADS=1``.

        Parameters
        ----------
        n_rows : int
            Number of owned electric edges.
        **params
            ``chi2`` (bool, default False), ``chi3`` (bool, default True),
            ``raman`` (bool, default False), ``coupling`` (str, default ``"cell"``),
            ``same_eps`` (bool, default False).

        Returns
        -------
        float
            Estimated wall-clock time per step [s].
        """
        n = int(n_rows)
        if n <= 0 or bool(params.get("same_eps", False)):
            return 0.0
        chi2 = bool(params.get("chi2", False))
        chi3 = bool(params.get("chi3", True))
        raman = bool(params.get("raman", False))
        coupling = str(params.get("coupling", "cell"))
        kind_key = _nl_calibration_key(
            chi2=chi2, chi3=chi3, raman=raman, coupling=coupling
        )
        base_sec = float(_NL_STEP_SECONDS_PER_ROW[kind_key] * n)
        if coupling == "octant":
            return float(_OCTANT_TIME_FACTOR * base_sec)
        return base_sec

    def transpose(self, stepper) -> object | None:
        """Return ``None`` (tangent-linear transpose arrives in milestone M7)."""
        return None


# Calibrated by `studies/chi2-backends/calibrate_nonlinear.py` on Linux x86_64 CPU
# (OMP_NUM_THREADS=1, float64) across 21x19x23, 33x31x35, and 51x49x53 grids
# (15,718, 64,444, and 241,924 nonlinear E rows) and 5 configurations:
# `chi2_edge`, `chi2_only`, `kerr_edge`, `kerr_edge_raman`, `kerr_cell_raman_debye`.
_NL_STATIC_INT64_BYTES_PER_ROW = 16  # idx_host + inv (int64)
_NL_STATIC_OCTANT_INT64_BYTES_PER_ROW = (
    152  # idx_host + inv + comp (24 B) + nb_b + nb_c (128 B)
)
_NL_STATIC_INT64_BYTES_PER_CELL = 8  # cells (int64)
_NL_STATIC_BASE_FLOATS = 5  # weight, eps_s, eps_e, a1, den
_NL_STATIC_CHI2_FLOATS = 1  # chi2_aaa
_NL_STATIC_OCTANT_FLOATS = 16  # w2 (8) + w3 (8)
# UNCALIBRATED (spec 3.5): ~3 Jacobi sweeps x 16 octant gathers vs edge update
_OCTANT_TIME_FACTOR = 48.0

_NL_SCRATCH_BYTES_PER_ROW = {
    "chi2_edge": 138.5937,
    "chi2_only": 97.5931,
    "kerr_edge": 96.0000,
    "kerr_edge_raman": 111.5938,
    "kerr_cell_raman_debye": 112.5824,
}

_NL_STEP_SECONDS_PER_ROW = {  # Batch run cm3-val-cpu (n2-standard-8, 1 thread), post-merge code
    "chi2_edge": 112.053e-9,
    "chi2_only": 57.971e-9,
    "kerr_edge": 60.213e-9,
    "kerr_edge_raman": 82.433e-9,
    "kerr_cell_raman_debye": 129.067e-9,
}


def _nl_calibration_key(*, chi2: bool, chi3: bool, raman: bool, coupling: str) -> str:
    """Select the calibrated configuration key for `NonlinearModule` models."""
    if chi2:
        return "chi2_only" if not chi3 else "chi2_edge"
    if coupling == "cell":
        return "kerr_cell_raman_debye" if raman else "kerr_edge"
    return "kerr_edge_raman" if raman else "kerr_edge"


class NonlinearMixin:
    """
    `SolverFIT3D` mixin for Kerr (``chi^(3)``) and delayed Raman nonlinear media.

    Wraps ``self.one_step`` once on first registration so that all CPU/MPI/MKL/CPML/TFSF
    stepper variants are supported with minimal hooks in `SolverFIT3D`.
    """

    def add_nonlinear_material(
        self, material, center=(0.0, 0.0, 0.0), size=(0.0, 0.0, 0.0)
    ):
        """
        Fill a box region (or entire domain when ``center=None, size=None``) with a
        `NonlinearMaterial` (`KerrMaterial`).

        Primary ``E`` edges strictly inside the box receive fill weight ``1.0``;
        tangential ``E`` edges lying on a box boundary face receive weight ``0.5``
        (arithmetic interface averaging with the background medium). Later calls
        override earlier ones on shared edges.

        Parameters
        ----------
        material : KerrMaterial
            Nonlinear optical material model.
        center, size : tuple of 3 float or None, optional
            Centre and extent ``(x, y, z)`` [m] of the box. If both are ``None``,
            all non-PEC edges in the domain receive unit weight.

        Raises
        ------
        TypeError
            If ``material`` is not a `NonlinearMaterial`.
        NotImplementedError
            If the solver uses ``use_gpu=True``, ``fused=True``, or
            ``scheme='tete'``.
        ValueError
            If the solver timestep ``dt`` violates stability for the material.
        """
        if not isinstance(material, NonlinearMaterial):
            raise TypeError(
                f"material must be a NonlinearMaterial (e.g. KerrMaterial), "
                f"got {type(material).__name__}."
            )
        if material.coupling == "octant":
            from .chi2_octant import box_cell_fill, cell_poling

            if not (center is None and size is None):
                if center is None:
                    center = (0.0, 0.0, 0.0)
                if size is None:
                    size = (0.0, 0.0, 0.0)
            cells, fill = box_cell_fill(self, center, size)
            sign = cell_poling(
                self, cells, getattr(material, "poling", None), center, size
            )
            self._add_nonlinear_octant(material, cells, fill, sign, eps_bg=None)
            return
        if center is None and size is None:
            idx_e = np.arange(3 * self.N, dtype=int)
            w_e = np.ones(3 * self.N, dtype=float)
        else:
            if center is None:
                center = (0.0, 0.0, 0.0)
            if size is None:
                size = (0.0, 0.0, 0.0)
            idx_e, w_e = self._box_edges(center, size, dual=False)
        self._add_nonlinear_edges(material, idx_e, w_e)

    def _global_cell_shape(self):
        """Global primary-cell counts ``(Nx - 1, Ny - 1, NZ - 1)`` (``NZ`` = global z nodes)."""
        nz_glob = int(self.NZ) if getattr(self, "use_mpi", False) else int(self.Nz)
        return int(self.Nx) - 1, int(self.Ny) - 1, nz_glob - 1

    def _local_from_global_cells(self, cells_global):
        """
        Map global flat primary-cell ids to this rank's local flat ids.

        Returns ``(cells_local, keep)``: ``keep`` selects the input cells whose two
        z nodes both lie in this rank's local z nodes (ghost layers included, as for
        the box path, which builds its cells from the same local grid).
        """
        nx, ny = int(self.Nx), int(self.Ny)
        nxy = nx * ny
        ck, rest = np.divmod(cells_global, nxy)
        if not getattr(self, "use_mpi", False):
            return cells_global.copy(), np.ones(cells_global.size, dtype=bool)
        z_glob, z_loc = self._mpi_rank_z_slices(self.rank)
        offset = int(z_glob.start) - int(z_loc.start)
        ck_local = ck - offset
        keep = (ck_local >= 0) & (ck_local <= int(self.Nz) - 2)
        return rest[keep] + nxy * ck_local[keep], keep

    def add_nonlinear_cells(
        self, material, cells, fill=None, sign=None, *, eps_bg=None
    ):
        """
        Place an octant-coupled nonlinear material on an arbitrary set of primary cells.

        This is the general entry point behind `add_nonlinear_material` (boxes),
        `add_nonlinear_shape` (extruded polygons and other shapes with a ``fill``
        method) and STL solids: each primary cell ``c`` carries a volume fill
        fraction ``f_c`` and a mean domain-poling sign ``s_c``, and the octant
        stencil turns them into the per-edge linear fill ``sum_o f_c V_o / W_e``
        and the signed ``chi^(2)`` / unsigned ``chi^(3)`` octant weights
        (`wakis.chi2_octant.octant_weights`). CPML tapering, MPI ownership, GPU
        transfer, overlap resolution with earlier nonlinear or dispersive groups
        and the step-registry hook are the same as for boxes.

        Parameters
        ----------
        material : NonlinearMaterial
            `Chi2Material` with ``stencil='octant'`` or `KerrMaterial` with
            ``coupling='octant'``.
        cells : array_like of int, shape (n_cells,)
            Global flat primary-cell indices ``i + Nx * j + Nx * Ny * k`` with
            ``0 <= i <= Nx - 2``, ``0 <= j <= Ny - 2`` and ``0 <= k <= NZ - 2``,
            where ``Nx``, ``Ny`` are the node counts and ``NZ`` the global z node
            count (``solver.NZ`` under MPI, ``solver.Nz`` serially). Cell
            ``(i, j, k)`` spans the nodes ``[x_i, x_{i+1}] x [y_j, y_{j+1}] x
            [z_k, z_{k+1}]``. Indices must be unique. Under MPI every rank passes the
            same global arrays and keeps the cells of its own z slab (ghost layer
            included).
        fill : float or array_like of float, shape (n_cells,), optional
            Volume fill fraction ``f_c in [0, 1]`` [-] of the material in each cell
            (values within 1e-12 outside the interval are clipped).
            Default ``None`` (``1.0`` for every cell). The rest of the cell is the
            background permittivity ``eps_bg``.
        sign : float or array_like of float, shape (n_cells,), optional
            Mean domain-poling sign ``s_c in [-1, 1]`` [-] of the material part of
            each cell (``chi^(2)`` is multiplied by it; ``chi^(3)`` and the linear
            permittivity are not). Default ``None``: the exact cell mean of
            ``material.poling`` over the whole cell (`wakis.chi2_octant.cell_poling`),
            or ``1.0`` when ``material.poling`` is ``None``.
        eps_bg : float or None, optional
            Relative permittivity [-] mixed with the material in partially filled
            edges. Default ``None``: the permittivity currently in ``solver.ieps`` on
            each edge.

        Raises
        ------
        TypeError
            If ``material`` is not a `NonlinearMaterial` or ``cells`` is not integer.
        ValueError
            If the material is not octant-coupled, ``cells`` has duplicates or ids
            outside the global cell range, ``fill`` / ``sign`` have the wrong length,
            are not finite or lie outside ``[0, 1]`` / ``[-1, 1]``, or ``dt`` is
            unstable for the material.
        NotImplementedError
            For ``fused=True``, ``scheme='tete'`` or complex-valued fields.

        Notes
        -----
        A cell listed twice in one call is rejected; cells shared by two calls are
        resolved as in `add_nonlinear_material`: the later call owns the shared E
        edges. Cells with ``fill == 0`` are ignored.
        """
        if not isinstance(material, NonlinearMaterial):
            raise TypeError(
                f"material must be a NonlinearMaterial (e.g. Chi2Material), "
                f"got {type(material).__name__}."
            )
        if getattr(material, "coupling", None) != "octant":
            raise ValueError(
                "add_nonlinear_cells needs an octant-coupled material "
                "(Chi2Material(stencil='octant') or KerrMaterial(coupling='octant')); "
                f"got coupling={getattr(material, 'coupling', None)!r}. Use "
                "add_nonlinear_material for 'edge'/'cell' coupled boxes."
            )
        cells_in = np.asarray(cells)
        if cells_in.ndim != 1:
            raise ValueError(
                f"cells must be a 1-D array of flat cell ids, got shape {cells_in.shape}."
            )
        if cells_in.size and not np.issubdtype(cells_in.dtype, np.integer):
            raise TypeError(
                f"cells must be integer flat cell ids, got dtype {cells_in.dtype}."
            )
        cells_g = cells_in.astype(np.int64, copy=False)
        n = cells_g.size
        mx, my, mz = self._global_cell_shape()
        if n:
            nxy = int(self.Nx) * int(self.Ny)
            ck, rest = np.divmod(cells_g, nxy)
            cj, ci = np.divmod(rest, int(self.Nx))
            bad = (cells_g < 0) | (ci > mx - 1) | (cj > my - 1) | (ck > mz - 1)
            if np.any(bad):
                raise ValueError(
                    f"{int(np.count_nonzero(bad))} cell ids lie outside the global "
                    f"primary-cell range (i <= {mx - 1}, j <= {my - 1}, k <= {mz - 1}); "
                    "ids are i + Nx*j + Nx*Ny*k with node counts Nx, Ny."
                )
            if np.unique(cells_g).size != n:
                raise ValueError("cells contains duplicate ids.")

        def _per_cell(values, name, lo, hi, default):
            if values is None:
                return (
                    None if default is None else np.full(n, default, dtype=np.float64)
                )
            arr = np.asarray(values, dtype=np.float64)
            if arr.ndim == 0:
                arr = np.full(n, float(arr), dtype=np.float64)
            if arr.shape != (n,):
                raise ValueError(
                    f"{name} must be a scalar or have shape ({n},) like cells, "
                    f"got {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be finite.")
            # round-off margin 1e-12 (e.g. fills from area ratios), then clip
            if np.any(arr < lo - 1e-12) or np.any(arr > hi + 1e-12):
                raise ValueError(f"{name} must lie in [{lo:g}, {hi:g}].")
            return np.clip(arr, lo, hi)

        fill_g = _per_cell(fill, "fill", 0.0, 1.0, 1.0)
        sign_g = _per_cell(sign, "sign", -1.0, 1.0, None)

        cells_l, keep = self._local_from_global_cells(cells_g)
        fill_l = fill_g[keep]
        if sign_g is None:
            from .chi2_octant import cell_poling

            sign_l = cell_poling(
                self, cells_l, getattr(material, "poling", None), center=None, size=None
            )
        else:
            sign_l = sign_g[keep]
        self._add_nonlinear_octant(material, cells_l, fill_l, sign_l, eps_bg=eps_bg)

    def add_nonlinear_shape(self, material, shape, *, eps_bg=None):
        """
        Place an octant-coupled nonlinear material inside a solid shape.

        The volume fill fraction of every primary cell is computed by the
        shape's own ``fill`` method, the same sub-cell rule `assign_materials`
        uses for the linear permittivity (`PolySlab`: analytic overlap along z,
        ``n_sub x n_sub`` in-plane supersampling, ``n_sub = shape.n_sub_assign``,
        default 16), including periodic images on periodic axes. The poling sign of
        each cell is the exact mean of ``material.poling`` over the part of the
        cell inside the shape's bounding box (`wakis.chi2_octant.cell_poling`).
        The cells are then registered with `add_nonlinear_cells`.

        Parameters
        ----------
        material : NonlinearMaterial
            `Chi2Material` with ``stencil='octant'`` or `KerrMaterial` with
            ``coupling='octant'``.
        shape : object
            Solid with ``bounds`` (``(lo, hi)`` corners [m]) and
            ``fill(X, Y, Z, hx, hy, hz, n_sub)`` returning the volume fraction of
            the cell centred at ``(X, Y, Z)`` [m] with sides ``(hx, hy, hz)`` [m],
            e.g. `wakis.templates.photonics.PolySlab` (extruded polygon, optional
            sidewall angle and holes). Its ``material`` attribute is ignored.
        eps_bg : float or None, optional
            As in `add_nonlinear_cells`.

        Raises
        ------
        TypeError
            If ``shape`` has no ``fill`` method (use `add_nonlinear_material` for
            axis-aligned boxes).

        Notes
        -----
        The poling sign is averaged over the cell clipped to the bounding box, so
        it is exact along the poling axis when the shape is a prism along that axis
        (a `PolySlab` poled along z). In cut cells of sloped or curved walls the
        transverse clipping is to the box, not to the wall (first order there).
        """
        if not isinstance(material, NonlinearMaterial):
            raise TypeError(
                f"material must be a NonlinearMaterial (e.g. Chi2Material), "
                f"got {type(material).__name__}."
            )
        if getattr(material, "coupling", None) != "octant":
            raise ValueError(
                "add_nonlinear_shape needs an octant-coupled material "
                "(Chi2Material(stencil='octant') or KerrMaterial(coupling='octant')); "
                f"got coupling={getattr(material, 'coupling', None)!r}."
            )
        if not callable(getattr(shape, "fill", None)):
            raise TypeError(
                f"shape must provide fill(X, Y, Z, hx, hy, hz, n_sub) (e.g. PolySlab), "
                f"got {type(shape).__name__}; use add_nonlinear_material for boxes."
            )
        from .chi2_octant import cell_poling
        from .templates.shapes import _periodic_fill

        use_mpi = bool(getattr(self, "use_mpi", False))
        nodes = (
            np.asarray(self.grid.x, dtype=np.float64),
            np.asarray(self.grid.y, dtype=np.float64),
            np.asarray(self.grid.z, dtype=np.float64),
        )
        z_glob = np.asarray(self.Z, dtype=np.float64) if use_mpi else nodes[2]
        glob = (nodes[0], nodes[1], z_glob)
        periodic = [
            str(self.bc_low[d]).lower() in ("periodic", "bloch") for d in range(3)
        ]
        shifts = [
            (0.0, -(g[-1] - g[0]), g[-1] - g[0]) if periodic[d] else (0.0,)
            for d, g in enumerate(glob)
        ]
        tol = 1e-6 * min(float(np.min(np.diff(n_))) for n_ in nodes)
        lo, hi = (np.asarray(b, dtype=np.float64).reshape(3) for b in shape.bounds)
        # Cell ranges that can overlap the bounding box (all cells on periodic axes)
        ranges = []
        for d in range(3):
            n_ = nodes[d]
            if periodic[d]:
                ranges.append(np.arange(n_.size - 1))
            else:
                ranges.append(
                    np.flatnonzero((n_[1:] >= lo[d] - tol) & (n_[:-1] <= hi[d] + tol))
                )
        nx, ny = int(self.Nx), int(self.Ny)
        if min(r.size for r in ranges) == 0:
            cells_l = np.zeros(0, dtype=np.int64)
            fill_l = np.zeros(0, dtype=np.float64)
        else:
            centres = [
                0.5 * (nodes[d][r] + nodes[d][r + 1]) for d, r in enumerate(ranges)
            ]
            widths = [nodes[d][r + 1] - nodes[d][r] for d, r in enumerate(ranges)]
            X, Y, Z = np.meshgrid(*centres, indexing="ij")
            HX, HY, HZ = np.meshgrid(*widths, indexing="ij")
            f3 = np.broadcast_to(
                _periodic_fill(shape, (X, Y, Z), (HX, HY, HZ), shifts, tol), X.shape
            )
            a, b, c = np.nonzero(f3 > 0.0)
            fill_l = np.clip(f3[a, b, c], 0.0, 1.0).astype(np.float64)
            cells_l = (
                ranges[0][a].astype(np.int64)
                + nx * ranges[1][b].astype(np.int64)
                + nx * ny * ranges[2][c].astype(np.int64)
            )
            order = np.argsort(cells_l)
            cells_l, fill_l = cells_l[order], fill_l[order]

        sign_l = cell_poling(
            self,
            cells_l,
            getattr(material, "poling", None),
            center=0.5 * (lo + hi),
            size=hi - lo,
        )
        self._add_nonlinear_octant(material, cells_l, fill_l, sign_l, eps_bg=eps_bg)

    def _stl_octant_cells(self, key):
        """Return sorted 1-D flat primary-cell indices inside STL solid ``key``."""
        cx, cy, cz = self.Nx - 1, self.Ny - 1, self.Nz - 1
        if cx <= 0 or cy <= 0 or cz <= 0:
            return np.empty(0, dtype=np.int64)
        cell_data = getattr(getattr(self.grid, "grid", None), "cell_data", None)
        if cell_data is not None and key in cell_data:
            arr = np.asarray(cell_data[key], dtype=bool)
            if arr.size == self.Nx * self.Ny * self.Nz:
                cell_mask = arr.reshape((self.Nx, self.Ny, self.Nz), order="F")[
                    :cx, :cy, :cz
                ]
            else:
                cell_mask = arr.reshape((cx, cy, cz), order="F")
        else:
            import pyvista as pv

            surf = self.grid.read_stl(key)
            x = np.asarray(self.x, dtype=float)
            y = np.asarray(self.y, dtype=float)
            z = np.asarray(self.z, dtype=float)
            mx = 0.5 * (x[:-1] + x[1:])
            my = 0.5 * (y[:-1] + y[1:])
            mz = 0.5 * (z[:-1] + z[1:])
            ref = pv.RectilinearGrid(mx, my, mz)
            try:
                classified = ref.select_interior_points(surf, method="signed_distance")
            except RuntimeError:
                classified = ref.select_interior_points(
                    surf, method="signed_distance", check_surface=False
                )
            cell_mask = np.asarray(
                classified.point_data["selected_points"], dtype=bool
            ).reshape((cx, cy, cz), order="F")
        ii, jj, kk = np.nonzero(cell_mask)
        cells = (
            ii.astype(np.int64)
            + np.int64(self.Nx) * jj.astype(np.int64)
            + np.int64(self.Nx * self.Ny) * kk.astype(np.int64)
        )
        return np.sort(cells)

    def _apply_stl_nonlinear(self):
        """
        Attach nonlinear updates to STL solids whose material is a `NonlinearMaterial`.

        For ``coupling="octant"``, a per-cell 0/1 inside mask of the STL solid is
        used (from ``grid.grid.cell_data[key]`` when present, otherwise evaluated
        at primary cell centres with PyVista's ``select_interior_points`` inside
        test, which is first-order accurate at the STL surface), with background
        permittivity ``eps_bg = 1.0`` and cell poling from `cell_poling`.
        """
        for key, material in self.grid.stl_materials.items():
            if not isinstance(material, NonlinearMaterial):
                continue
            if material.coupling == "octant":
                from .chi2_octant import cell_poling

                cells = self._stl_octant_cells(key)
                fill = np.ones(cells.size, dtype=np.float64)
                sign = cell_poling(
                    self,
                    cells,
                    getattr(material, "poling", None),
                    center=None,
                    size=None,
                )
                self._add_nonlinear_octant(
                    material, cells, fill, sign, eps_bg=1.0
                )
                continue
            fraction = self.grid.primal_masks[key].toarray().astype(float)
            idx = np.flatnonzero(fraction)
            self._add_nonlinear_edges(material, idx, fraction[idx], eps_bg=1.0)

    def _check_nonlinear_supported_and_stable(self, material):
        if not isinstance(material, NonlinearMaterial):
            raise TypeError("material must be a NonlinearMaterial")
        if getattr(self, "scheme", "yee") == "tete":
            raise NotImplementedError(
                "scheme='tete' does not support nonlinear materials; use scheme='yee'."
            )
        fused = getattr(self, "_fused_step", None)
        if getattr(self, "fused", False) or (
            fused is not None and self.one_step is fused
        ):
            raise NotImplementedError(
                "Nonlinear media do not support the fused GPU step (fused=True) yet; "
                "use fused=False."
            )
        bc_all = tuple(getattr(self, "bc_low", ())) + tuple(
            getattr(self, "bc_high", ())
        )
        k_bloch = getattr(self, "k_bloch", None)
        has_bloch = any(str(b).lower() == "bloch" for b in bc_all) or (
            k_bloch is not None and np.any(np.asarray(k_bloch) != 0.0)
        )
        if (
            has_bloch
            or np.issubdtype(getattr(self, "dtype", float), np.complexfloating)
            or np.iscomplexobj(self.E.array)
        ):
            raise NotImplementedError(
                "Nonlinear media require real-valued fields (float64/float32); "
                "complex-dtype fields are not supported because applying |E|^2 E to a "
                "complex phasor overpredicts SPM by 4/3 and omits 3*omega THG."
            )
        if getattr(self, "source_type", "direct") == "tfsf" and (
            not (
                getattr(self, "activate_cpml", False)
                or getattr(self, "_global_cpml", False)
            )
            or not getattr(self, "injection_done", True)
        ):
            raise NotImplementedError(
                "Nonlinear media are not supported with the legacy beam TFSF/PML block; use CPML."
            )
        courant = (
            c_light
            * self.dt
            * np.sqrt(
                np.sum([1.0 / np.min(d) ** 2 for d in (self.dx, self.dy, self.dz)])
            )
        )
        if not material.is_stable(self.dt, courant=courant):
            raise ValueError(
                f"dt={self.dt:.3e} s is unstable for {material!r}; pass a "
                "smaller `dt` or `cfln` to SolverFIT3D (see KerrMaterial.is_stable)."
            )

    def _nl_owned_row_mask(self, idx):
        """
        Boolean mask of the flat E rows ``idx`` that this rank owns (all True serially).

        Under MPI a row is owned when its node plane lies in this rank's owned z
        range (`_mpi_rank_z_slices`); ghost-plane rows are owned by a neighbour, so
        counts reduced over ranks must use owned rows only.
        """
        idx = np.asarray(idx, dtype=np.int64)
        if not getattr(self, "use_mpi", False):
            return np.ones(idx.size, dtype=bool)
        _, z_local = self._mpi_rank_z_slices(self.rank)
        own_z = np.zeros(self.Nz, dtype=bool)
        own_z[z_local] = True
        return own_z[(idx % self.N) // (self.Nx * self.Ny)]

    def _rebuild_nonlinear_owned(self):
        """Rebuild per-group ``(owned_rows, owned_cells)`` masks on the solver."""
        groups = getattr(self, "_nonlinear_groups", None) or ()
        if not groups or not getattr(self, "use_mpi", False):
            self._nonlinear_owned = None
            return
        xp = getattr(getattr(self, "E", None), "xp", np)
        _, z_local = self._mpi_rank_z_slices(self.rank)
        own_z = np.zeros(self.Nz, dtype=bool)
        own_z[z_local] = True
        nxy = self.Nx * self.Ny
        owned = []
        for g in groups:
            idx_h = np.asarray(g["idx_host"], dtype=np.int64)
            cells_h = np.asarray(g["cells"], dtype=np.int64)
            own_r = own_z[(idx_h % self.N) // nxy]
            own_c = own_z[cells_h // nxy]
            if xp is not np:
                own_r = xp.asarray(own_r)
                own_c = xp.asarray(own_c)
            owned.append((own_r, own_c))
        self._nonlinear_owned = owned

    def _install_nonlinear_stepper(self):
        """Wrap ``self.one_step`` once with ``_one_step_nonlinear``."""
        if getattr(self, "_nonlinear_installed", False):
            if (
                self.step_registry.composer != "legacy"
                and getattr(self, "_nonlinear_module", None) is not None
            ):
                self.step_registry.register(self._nonlinear_module)
            return
        if not hasattr(self, "_nonlinear_groups"):
            self._nonlinear_groups = []
        if self.step_registry.composer == "legacy":
            if (
                getattr(self, "activate_abc", False)
                and self.one_step == self._one_step_with_abc
            ):
                self._one_step_nonnl = self._one_step_backend
                self._one_step_backend = self._one_step_nonlinear
            else:
                self._one_step_nonnl = self.one_step
                self.one_step = self._one_step_nonlinear
        else:
            self._nonlinear_module = self.step_registry.register(NonlinearModule(self))
        self._nonlinear_installed = True

    def _cpml_inside_mask(self, idx):
        """
        Return boolean mask of ``idx`` whose E sample lies strictly inside a CPML layer.

        An electric edge along axis ``a`` has its sample at the cell midpoint
        ``0.5 * (x_a[i_a] + x_a[i_a + 1])`` along ``a`` and at the primal node
        coordinates along the two transverse axes. It is strictly inside a CPML
        face when its coordinate along the face normal lies beyond the inner
        CPML boundary node ``n_pml`` from that domain boundary (outside by more
        than ``1e-6`` of the boundary cell width). Samples on the CPML interface
        plane itself are not inside. Under MPI, global ``grid.Z`` coordinates
        and pre-decomposition z boundary conditions are used for the z faces.
        """
        inside = np.zeros(idx.size, dtype=bool)
        if not (
            getattr(self, "activate_cpml", False)
            or getattr(self, "_global_cpml", False)
            or any(
                str(x).lower() == "cpml"
                for x in (*getattr(self, "bc_low", ()), *getattr(self, "bc_high", ()))
            )
        ):
            return inside
        n_pml = int(getattr(self, "n_pml", 0))
        if n_pml <= 0:
            return inside

        n = self.N
        comp = idx // n
        flat = idx % n
        ijk = (
            flat % self.Nx,
            (flat // self.Nx) % self.Ny,
            flat // (self.Nx * self.Ny),
        )
        local_axes = (
            np.asarray(self.x, dtype=float),
            np.asarray(self.y, dtype=float),
            np.asarray(self.z, dtype=float),
        )
        log_solver = getattr(getattr(self, "logger", None), "solver", {}) or {}
        log_lo = log_solver.get("bc_low")
        log_hi = log_solver.get("bc_high")

        for d in range(3):
            bc_lo = str(self.bc_low[d]).lower()
            bc_hi = str(self.bc_high[d]).lower()
            if d == 2 and bc_lo == "mpi" and log_lo is not None:
                bc_lo = str(log_lo[2]).lower()
            if d == 2 and bc_hi == "mpi" and log_hi is not None:
                bc_hi = str(log_hi[2]).lower()
            if bc_lo != "cpml" and bc_hi != "cpml":
                continue

            nodes_loc = local_axes[d]
            mid_loc = 0.5 * (nodes_loc[:-1] + nodes_loc[1:])
            ind_d = ijk[d]
            coord = np.where(
                comp == d,
                mid_loc[np.minimum(ind_d, len(mid_loc) - 1)],
                nodes_loc[ind_d],
            )

            if d == 2 and getattr(self.grid, "Z", None) is not None:
                nodes_glob = np.asarray(self.grid.Z, dtype=float)
            else:
                nodes_glob = nodes_loc

            tol = 1e-6 * (nodes_glob[1] - nodes_glob[0])
            if bc_lo == "cpml":
                inside |= coord < nodes_glob[n_pml] - tol
            if bc_hi == "cpml":
                inside |= coord > nodes_glob[-1 - n_pml] + tol

        return inside

    def _cpml_taper_points(self, coords, n_cells, only_reached=False):
        """
        Evaluate the raised-cosine CPML taper factor ``t`` in ``[0, 1]`` at sample coordinates.

        For each axis ``d`` with an active CPML face (low and/or high; under MPI
        using the pre-decomposition ``z`` boundary conditions and global
        ``grid.Z`` node coordinates), the signed distance [m] into the physical
        domain from the CPML entrance node is ``dist = c_d - nodes[n_pml]`` (low
        face) or ``dist = nodes[-1 - n_pml] - c_d`` (high face), with entrance
        cell width ``h = nodes[n_pml + 1] - nodes[n_pml]`` (low) or
        ``nodes[-1 - n_pml] - nodes[-2 - n_pml]`` (high) [m], ramp length
        ``l = n_cells * h`` [m], and tolerance ``tol = 1e-6 * h`` [m]. Per CPML
        face, ``t_f = 1`` for ``dist >= -tol`` and ``0`` otherwise when
        ``n_cells == 0``; for ``n_cells > 0``, ``t_f = 1`` for
        ``dist >= l - tol``, ``0`` for ``dist <= tol``, and
        ``0.5 * (1 - cos(pi * dist / l))`` in between. The returned factor is
        the product of ``t_f`` over all active CPML faces, or, with
        ``only_reached=True`` and ``n_cells > 0``, over the faces whose layer
        some sample enters (``dist < -tol``; under MPI the reach flags are
        OR-reduced over ranks, so every rank must then call this
        collectively); ``1`` when no CPML is active.

        Parameters
        ----------
        coords : tuple of 3 array_like
            Sample coordinates ``(cx, cy, cz)`` [m] as 1-D arrays of equal length.
        n_cells : int
            Taper length in cells [cells], ``>= 0``.
        only_reached : bool, optional
            Taper only the faces whose CPML layer the samples enter (default
            ``False``: every active face).

        Returns
        -------
        t : ndarray of float64
            Dimensionless taper factor in ``[0, 1]`` [-], shape ``(len(cx),)``.
        """
        c_axes = tuple(np.asarray(c, dtype=np.float64).ravel() for c in coords)
        if len(c_axes) != 3 or not (
            c_axes[0].shape == c_axes[1].shape == c_axes[2].shape
        ):
            raise ValueError(
                "coords must be a 3-tuple of 1-D arrays (cx, cy, cz) of equal length."
            )
        t = np.ones(c_axes[0].shape, dtype=np.float64)
        n_cells = int(n_cells)
        if not (
            getattr(self, "activate_cpml", False)
            or getattr(self, "_global_cpml", False)
            or any(
                str(x).lower() == "cpml"
                for x in (*getattr(self, "bc_low", ()), *getattr(self, "bc_high", ()))
            )
        ):
            return t
        n_pml = int(getattr(self, "n_pml", 0))
        use_mpi = bool(
            getattr(self, "use_mpi", False) and getattr(self.grid, "use_mpi", False)
        )
        # Under MPI every rank must reach the reach-flag Allreduce below, even
        # with zero local samples.
        if n_pml <= 0 or (t.size == 0 and not (use_mpi and only_reached)):
            return t

        local_axes = (
            np.asarray(self.x, dtype=np.float64),
            np.asarray(self.y, dtype=np.float64),
            np.asarray(self.z, dtype=np.float64),
        )
        log_solver = getattr(getattr(self, "logger", None), "solver", {}) or {}
        log_lo = log_solver.get("bc_low")
        log_hi = log_solver.get("bc_high")

        faces = []  # (signed distance into the physical domain [m], entrance cell width [m])
        for d in range(3):
            bc_lo = str(self.bc_low[d]).lower()
            bc_hi = str(self.bc_high[d]).lower()
            if d == 2 and bc_lo == "mpi" and log_lo is not None:
                bc_lo = str(log_lo[2]).lower()
            if d == 2 and bc_hi == "mpi" and log_hi is not None:
                bc_hi = str(log_hi[2]).lower()
            if bc_lo != "cpml" and bc_hi != "cpml":
                continue

            if d == 2 and getattr(self.grid, "Z", None) is not None:
                nodes = np.asarray(self.grid.Z, dtype=np.float64)
            else:
                nodes = local_axes[d]

            c_d = c_axes[d]
            if bc_lo == "cpml":
                faces.append(
                    (c_d - nodes[n_pml], float(nodes[n_pml + 1] - nodes[n_pml]))
                )
            if bc_hi == "cpml":
                faces.append(
                    (
                        nodes[-1 - n_pml] - c_d,
                        float(nodes[-1 - n_pml] - nodes[-2 - n_pml]),
                    )
                )

        # A face is tapered only if the material enters its CPML layer (some
        # sample strictly inside): a structure that ends at or before the
        # entrance keeps its own facet and full nonlinearity (X5 scope).
        reach = [
            int(not only_reached or n_cells == 0 or bool(np.any(dist < -1e-6 * h)))
            for dist, h in faces
        ]
        if use_mpi and only_reached and n_cells > 0 and faces:
            reach = [int(r) for r in self.comm.allreduce(np.asarray(reach))]

        for (dist, h), r in zip(faces, reach):
            if not r:
                continue
            tol = 1e-6 * h
            if n_cells == 0:
                t_f = np.where(dist >= -tol, 1.0, 0.0)
            else:
                ell = n_cells * h
                t_f = np.where(
                    dist >= ell - tol,
                    1.0,
                    np.where(
                        dist <= tol,
                        0.0,
                        0.5 * (1.0 - np.cos(np.pi * dist / ell)),
                    ),
                )
            t = t * t_f

        return t

    def _cpml_taper_rows(self, idx, n_cells, only_reached=False):
        """
        Evaluate the raised-cosine CPML taper factor ``t`` in ``[0, 1]`` on flat electric rows.

        Each electric edge along axis ``a`` is sampled at the primary cell
        midpoint ``0.5 * (x_a[i_a] + x_a[i_a + 1])`` [m] along ``a`` and at the
        primal node coordinates [m] along the two transverse axes (matching
        `_cpml_inside_mask`).

        Parameters
        ----------
        idx : array_like of int
            Flat electric-field indices ``comp * N + i + Nx * j + Nx * Ny * k``.
        n_cells : int
            Taper length in cells [cells], ``>= 0``.

        Returns
        -------
        t : ndarray of float64
            Dimensionless taper factor in ``[0, 1]`` [-], shape ``(len(idx),)``.
        """
        idx_arr = np.asarray(idx, dtype=np.int64).ravel()
        if idx_arr.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return self._cpml_taper_points((empty, empty, empty), n_cells, only_reached)
        n = self.N
        comp = idx_arr // n
        flat = idx_arr % n
        ijk = (
            flat % self.Nx,
            (flat // self.Nx) % self.Ny,
            flat // (self.Nx * self.Ny),
        )
        local_axes = (
            np.asarray(self.x, dtype=np.float64),
            np.asarray(self.y, dtype=np.float64),
            np.asarray(self.z, dtype=np.float64),
        )
        coords = []
        for d in range(3):
            nodes_loc = local_axes[d]
            mid_loc = 0.5 * (nodes_loc[:-1] + nodes_loc[1:])
            ind_d = ijk[d]
            coords.append(
                np.where(
                    comp == d,
                    mid_loc[np.minimum(ind_d, len(mid_loc) - 1)],
                    nodes_loc[ind_d],
                )
            )
        return self._cpml_taper_points(tuple(coords), n_cells, only_reached)

    def _cpml_taper_cells(self, cells, n_cells, only_reached=False):
        """
        Evaluate the raised-cosine CPML taper factor ``t`` in ``[0, 1]`` at primary cell centres.

        Parameters
        ----------
        cells : array_like of int
            Flat primary-cell indices ``ci + Nx * cj + Nx * Ny * ck`` (1-D) or
            cell index triples ``(ci, cj, ck)`` of shape ``(m, 3)``.
        n_cells : int
            Taper length in cells [cells], ``>= 0``.

        Returns
        -------
        t : ndarray of float64
            Dimensionless taper factor in ``[0, 1]`` [-], shape ``(len(cells),)``.
        """
        cells_arr = np.asarray(cells, dtype=np.int64)
        if cells_arr.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return self._cpml_taper_points((empty, empty, empty), n_cells, only_reached)
        if cells_arr.ndim == 2 and cells_arr.shape[1] == 3:
            ijk = (cells_arr[:, 0], cells_arr[:, 1], cells_arr[:, 2])
        else:
            flat = cells_arr.ravel()
            ijk = (
                flat % self.Nx,
                (flat // self.Nx) % self.Ny,
                flat // (self.Nx * self.Ny),
            )
        local_axes = (
            np.asarray(self.x, dtype=np.float64),
            np.asarray(self.y, dtype=np.float64),
            np.asarray(self.z, dtype=np.float64),
        )
        coords = []
        for d in range(3):
            nodes_loc = local_axes[d]
            mid_loc = 0.5 * (nodes_loc[:-1] + nodes_loc[1:])
            ind_d = ijk[d]
            coords.append(mid_loc[np.minimum(ind_d, len(mid_loc) - 1)])
        return self._cpml_taper_points(tuple(coords), n_cells, only_reached)

    def _conformal_cut_mask(self, idx):
        """
        Return boolean mask of kept nonlinear rows ``idx`` lying in conformal cut cells.

        When ``grid.conformal`` is ``'pec'`` or ``'all'``, a kept primary electric
        edge ``e`` in ``idx`` is defined as **cut** if either:

        1. its open primary edge length ``L_open[e]`` (after PEC clipping) is
           strictly between ``1e-9 * L_full[e]`` and ``(1 - 1e-9) * L_full[e]``, or
        2. in ``conformal='all'``, the dual-cell volume / dual-face fill fraction
           ``f[e]`` of any conformal dielectric solid is strictly between ``1e-9``
           and ``1 - 1e-9``.
        """
        cut = np.zeros(idx.size, dtype=bool)
        if getattr(self.grid, "conformal", False) not in ("pec", "all"):
            return cut

        L_full = np.asarray(self.grid.L.array)[idx]
        L_open = np.asarray(self.L.array)[idx]
        cut |= (L_open > 1e-9 * L_full) & (L_open < (1.0 - 1e-9) * L_full)

        geo_cache = getattr(self.grid, "_conformal_geometry", None) or {}
        for geo in geo_cache.values():
            for frac_list in getattr(geo, "fractions", {}).values():
                f_flat = np.concatenate(
                    [np.asarray(f).ravel(order="F") for f in frac_list]
                )[idx]
                cut |= (f_flat > 1e-9) & (f_flat < 1.0 - 1e-9)

        return cut

    def _nonlinear_group_to_device(self, group):
        """Move the per-row arrays of ``group`` to the field's device (``idx_host`` stays on the host)."""
        xp = self.E.xp
        for key in ("idx", "weight", "eps_s", "eps_e", "a1", "den", "inv", "p_nl"):
            group[key] = xp.asarray(group[key])
        if group.get("stencil") == "octant":
            for key in ("comp", "nb_b", "nb_c", "w2", "w3"):
                group[key] = xp.asarray(group[key])
        if group.get("nl_weight") is not None:
            group["nl_weight"] = xp.asarray(group["nl_weight"])
        for key in _TPA_ROW_KEYS:
            if key in group:
                group[key] = xp.asarray(group[key])
        if group["chi2_aaa"] is not None:
            group["chi2_aaa"] = xp.asarray(group["chi2_aaa"])
        group["lorentz"] = [
            tuple(xp.asarray(x) if isinstance(x, np.ndarray) else x for x in entry)
            for entry in group["lorentz"]
        ]
        group["debye"] = [
            tuple(xp.asarray(x) if isinstance(x, np.ndarray) else x for x in entry)
            for entry in group["debye"]
        ]
        if group["raman"] is not None:
            group["raman"] = [
                xp.asarray(x) if isinstance(x, np.ndarray) else x
                for x in group["raman"]
            ]

    def _build_nonlinear_group(
        self, material, idx, weight, eps_bg, ieps, nl_weight=None
    ):
        """Construct a single nonlinear group dictionary for ``idx`` and ``weight``."""
        eps_s = 1.0 / (eps_0 * ieps[idx])
        bg = eps_s if eps_bg is None else np.full_like(eps_s, float(eps_bg))
        w_arr = np.asarray(weight, dtype=self.dtype)
        nl_w = None if nl_weight is None else np.asarray(nl_weight, dtype=self.dtype)
        eps_axes = getattr(material, "eps_inf_axes_grid", None)
        if eps_axes is not None and not (
            eps_axes[0] == eps_axes[1] == eps_axes[2]
        ):
            eps_inf_row = np.asarray(eps_axes, dtype=self.dtype)[idx // self.N]
            eps_e = (1.0 - w_arr) * bg + w_arr * eps_inf_row
        else:
            eps_e = (1.0 - w_arr) * bg + w_arr * material.eps_inf

        lorentz_cf, debye_cf = _ade_coefficients(material, self.dt)
        beta_sum = w_arr * sum(beta for _, beta in debye_cf)
        s_hat = 0.5 * w_arr * material.sigma * self.dt / eps_0

        cells, inv = np.unique(idx % self.N, return_inverse=True)
        n_cells = cells.size
        zeros_e = np.zeros(idx.size, dtype=self.dtype)
        zeros_real = np.zeros(
            n_cells if material.coupling == "cell" else idx.size, dtype=float
        )

        if hasattr(material, "chi2_aaa_m_per_V") and material.has_chi2:
            chi2_aaa = np.asarray(
                material.chi2_aaa_m_per_V[idx // self.N], dtype=self.dtype
            )
        else:
            chi2_aaa = None

        has_tpa = bool(getattr(material, "has_tpa", False))
        if has_tpa and chi2_aaa is not None:
            raise NotImplementedError(
                "beta_tpa / free carriers are not combined with chi2 materials yet."
            )
        same_eps = bool(
            chi2_aaa is None
            and material.chi3_eff == 0.0
            and not has_tpa
            and not lorentz_cf
            and not debye_cf
            and material.sigma == 0.0
            and np.allclose(eps_e, eps_s, rtol=0.0, atol=1e-15)
        )
        if getattr(self, "use_mpi", False):
            same_eps = bool(self._mpi_allreduce_max(float(not same_eps)) == 0.0)

        raman_state = None
        if material.has_raman:
            alpha_r, xi_r, zeta_r = material.raman_step_coefficients(self.dt)
            raman_state = [
                alpha_r,
                xi_r,
                zeta_r,
                zeros_real.copy(),
                zeros_real.copy(),
            ]

        return {
            "material": material,
            "stencil": material.coupling,
            "idx_host": idx,
            "idx": idx,
            "weight": w_arr,
            "nl_weight": nl_w,
            "eps_s": np.asarray(eps_s, dtype=self.dtype),
            "eps_e": np.asarray(eps_e, dtype=self.dtype),
            "a1": np.asarray(eps_e - s_hat - beta_sum, dtype=self.dtype),
            "den": np.asarray(eps_e + s_hat + beta_sum, dtype=self.dtype),
            "lorentz": [(*cf, zeros_e.copy(), zeros_e.copy()) for cf in lorentz_cf],
            "debye": [(*cf, zeros_e.copy()) for cf in debye_cf],
            "p_nl": zeros_e.copy(),
            "chi2_aaa": chi2_aaa,
            "raman": raman_state,
            "cells": cells,
            "inv": inv,
            "n_cells": n_cells,
            "same_eps": same_eps,
            "initialized": False,
            **(self._tpa_group_arrays(material, idx) if has_tpa else {}),
        }

    def _tpa_group_arrays(self, material, idx):
        """Per-edge state for two-photon / free-carrier absorption (see `KerrMaterial`)."""
        itA = self.grid.itA.toarray()
        dA = np.divide(1.0, itA, out=np.zeros_like(itA), where=itA != 0)
        dv = (self.grid.L.toarray() * dA)[idx]
        z = np.zeros(idx.size, dtype=self.dtype)
        return {
            "tpa_k_hat": 0.5 * float(self.dt) * material.tpa_kappa / eps_0,
            "dv": np.asarray(dv, dtype=self.dtype),
            "fc_N": z.copy(),
            "fc_deps": z.copy(),
            "tpa_abs": z.copy(),
            "fca_abs": z.copy(),
            "fc_shat": z.copy(),
            "E_prev": z.copy(),
            "tpa_started": False,
        }

    def _build_nonlinear_octant_group(
        self, material, idx, comp, nb_b, nb_c, w2, w3, weight, eps_bg, ieps
    ):
        """Construct an octant-coupled nonlinear group dictionary."""
        eps_s = 1.0 / (eps_0 * ieps[idx])
        bg = eps_s if eps_bg is None else np.full_like(eps_s, float(eps_bg))
        w_arr = np.asarray(weight, dtype=self.dtype)
        comp_arr = np.asarray(comp, dtype=np.int64)
        eps_axes = np.asarray(
            getattr(material, "eps_inf_axes_grid", (material.eps_inf,) * 3),
            dtype=self.dtype,
        )
        eps_e = (1.0 - w_arr) * bg + w_arr * eps_axes[comp_arr]

        lorentz_cf, debye_cf = _ade_coefficients(material, self.dt)
        beta_sum = w_arr * sum(beta for _, beta in debye_cf)
        s_hat = 0.5 * w_arr * material.sigma * self.dt / eps_0

        cells_u, inv = np.unique(idx % self.N, return_inverse=True)
        n_cells = cells_u.size
        zeros_e = np.zeros(idx.size, dtype=self.dtype)
        zeros_real = np.zeros(idx.size, dtype=float)

        if hasattr(material, "chi2_grid_m_per_V"):
            chi2_grid = np.asarray(
                material.chi2_grid_m_per_V, dtype=np.float64
            ).copy()
        else:
            chi2_grid = np.zeros((3, 3, 3), dtype=np.float64)

        raman_state = None
        if material.has_raman:
            alpha_r, xi_r, zeta_r = material.raman_step_coefficients(self.dt)
            raman_state = [
                alpha_r,
                xi_r,
                zeta_r,
                zeros_real.copy(),
                zeros_real.copy(),
            ]

        return {
            "material": material,
            "stencil": "octant",
            "idx_host": idx,
            "idx": idx,
            "comp": comp_arr,
            "nb_b": np.asarray(nb_b, dtype=np.int64),
            "nb_c": np.asarray(nb_c, dtype=np.int64),
            "w2": np.asarray(w2, dtype=self.dtype),
            "w3": np.asarray(w3, dtype=self.dtype),
            "chi2_grid": chi2_grid,
            "weight": w_arr,
            "nl_weight": None,
            "eps_s": np.asarray(eps_s, dtype=self.dtype),
            "eps_e": np.asarray(eps_e, dtype=self.dtype),
            "a1": np.asarray(eps_e - s_hat - beta_sum, dtype=self.dtype),
            "den": np.asarray(eps_e + s_hat + beta_sum, dtype=self.dtype),
            "lorentz": [(*cf, zeros_e.copy(), zeros_e.copy()) for cf in lorentz_cf],
            "debye": [(*cf, zeros_e.copy()) for cf in debye_cf],
            "p_nl": zeros_e.copy(),
            "chi2_aaa": None,
            "raman": raman_state,
            "cells": cells_u,
            "inv": inv,
            "n_cells": n_cells,
            "same_eps": False,
            "initialized": False,
        }

    def _prepare_nonlinear_registration(self, idx):
        """Run shared TFSF/lumped/conformal checks and restrict overlapping earlier groups."""
        import warnings

        from .step_registry import StepCompositionError

        tfsf_j_rows = getattr(self, "_tfsf_j_rows", None)
        if tfsf_j_rows is not None and tfsf_j_rows.size > 0:
            shared_tfsf = np.intersect1d(
                np.unique(np.asarray(idx, dtype=np.int64)), tfsf_j_rows
            )
            if shared_tfsf.size > 0:
                raise StepCompositionError(
                    f"TFSF injection surface crosses a nonlinear medium ({shared_tfsf.size} edges); "
                    "move the surface into the linear background."
                )

        lumped_rows = getattr(self, "_lumped_e_rows", None)
        if lumped_rows is not None and lumped_rows.size > 0:
            shared_lumped = np.intersect1d(
                np.unique(np.asarray(idx, dtype=np.int64)), lumped_rows
            )
            if shared_lumped.size > 0:
                raise StepCompositionError(
                    f"lumped element and nonlinear cannot share E rows ({shared_lumped.size} edges); "
                    "move the element out of the nonlinear medium."
                )

        cut_mask = self._conformal_cut_mask(idx)
        n_cut = int(np.count_nonzero(cut_mask))
        if getattr(self, "use_mpi", False) and getattr(self.grid, "use_mpi", False):
            n_cut = int(
                self.comm.allreduce(
                    int(np.count_nonzero(cut_mask & self._nl_owned_row_mask(idx)))
                )
            )
        if n_cut > 0:
            warnings.warn(
                f"{n_cut} nonlinear edges lie in conformal cut cells: they use the "
                "solver's dual volume and the cell fill only (first order there).",
                UserWarning,
                stacklevel=2,
            )

        if not hasattr(self, "_nonlinear_groups"):
            self._nonlinear_groups = []

        new_index = len(self._nonlinear_groups)
        for old_index, group in enumerate(self._nonlinear_groups):
            old = ~np.isin(group["idx_host"], idx)
            if not old.all():
                if self.step_registry.composer != "legacy":
                    self.step_registry.warn_overlap(
                        f"nonlinear[{new_index}]",
                        f"nonlinear[{old_index}]",
                        int(np.count_nonzero(~old)),
                    )
                _restrict_nonlinear_group(group, old, solver=self)
        # Registry composer: overlap with dispersive groups (a registered paint
        # owner) is resolved by StepRegistry.register (later wins + warning).
        if self.step_registry.composer == "legacy":
            for group in getattr(self, "_dispersive_groups", ()):
                old = ~np.isin(group["idx_host"], idx)
                if not old.all():
                    _restrict_group(group, old, self.E.xp)

    def _add_nonlinear_octant(self, material, cells, fill, sign, eps_bg=None):
        if getattr(material, "has_tpa", False):
            raise NotImplementedError("beta_tpa needs coupling='edge'.")
        """Register primary ``cells`` with ``fill`` and ``sign`` for an octant nonlinear material."""
        import warnings

        from .chi2_octant import octant_weights

        self._check_nonlinear_supported_and_stable(material)

        tp = self._cpml_taper_cells(cells, material.cpml_taper_cells, only_reached=True)
        tab = octant_weights(self, cells, fill, sign, cell_taper=tp)
        rows = tab["idx"]

        ieps = np.asarray(
            self.ieps.array.get()
            if hasattr(self.ieps.array, "get")
            else self.ieps.array
        )
        L = np.asarray(
            self.L.array.get() if hasattr(self.L.array, "get") else self.L.array
        )
        valid = (ieps[rows] != 0.0) & (L[rows] > 0.0)
        idx = rows[valid]
        comp = tab["comp"][valid]
        nb_b = tab["nb_b"][valid]
        nb_c = tab["nb_c"][valid]
        w2 = tab["w2"][valid]
        w3 = tab["w3"][valid]
        weight = tab["weight"][valid]

        use_mpi = bool(getattr(self, "use_mpi", False))
        if idx.size == 0 and not use_mpi:
            return

        self._prepare_nonlinear_registration(idx)

        has_nl = (material.chi3_eff != 0.0) or getattr(material, "has_tpa", False) or (
            hasattr(material, "chi2_grid_m_per_V") and material.has_chi2
        )
        inside = (
            self._cpml_inside_mask(idx) if has_nl else np.zeros(idx.size, dtype=bool)
        )
        n_local = int(np.count_nonzero(inside))
        n_clipped = (
            int(
                self.comm.allreduce(
                    int(np.count_nonzero(inside & self._nl_owned_row_mask(idx)))
                )
            )
            if (
                getattr(self, "use_mpi", False) and getattr(self.grid, "use_mpi", False)
            )
            else n_local
        )
        if n_clipped > 0:
            warnings.warn(
                f"{n_clipped} nonlinear edges lie inside CPML layers: their chi2 and "
                "chi3 are set to zero there (eps_inf and poles kept).",
                UserWarning,
                stacklevel=2,
            )

        if (n_clipped if use_mpi else n_local) == 0:
            idx_nl, comp_nl = idx, comp
            nb_b_nl, nb_c_nl = nb_b, nb_c
            w2_nl, w3_nl, weight_nl = w2, w3, weight
            has_nl_group = True
            has_lin_group = False
        else:
            outside = ~inside
            lost_in = idx[inside]
            idx_nl = idx[outside]
            comp_nl = comp[outside]
            nb_b_nl = nb_b[outside].copy()
            nb_c_nl = nb_c[outside].copy()
            w2_nl = w2[outside].copy()
            w3_nl = w3[outside].copy()
            weight_nl = weight[outside]
            if lost_in.size > 0 and idx_nl.size > 0:
                bad_oct = np.isin(nb_b_nl, lost_in) | np.isin(nb_c_nl, lost_in)
                w2_nl[bad_oct] = 0.0
                w3_nl[bad_oct] = 0.0
                nb_b_nl[bad_oct] = -1
                nb_c_nl[bad_oct] = -1
            has_nl_group = bool(use_mpi or np.any(outside))
            has_lin_group = True

        new_groups = []
        if has_nl_group:
            new_groups.append(
                self._build_nonlinear_octant_group(
                    material,
                    idx_nl,
                    comp_nl,
                    nb_b_nl,
                    nb_c_nl,
                    w2_nl,
                    w3_nl,
                    weight_nl,
                    eps_bg,
                    ieps,
                )
            )
        if has_lin_group:
            linear_mat = KerrMaterial(
                eps_inf=material.eps_inf,
                chi3=0.0,
                poles=material.poles,
                sigma=material.sigma,
                method=material.method,
                max_iter=material.max_iter,
                tol=material.tol,
                coupling="edge",
                name=material.name,
            )
            if hasattr(material, "eps_inf_axes_grid"):
                linear_mat.eps_inf_axes_grid = material.eps_inf_axes_grid
            new_groups.append(
                self._build_nonlinear_group(
                    linear_mat, idx[inside], weight[inside], eps_bg, ieps
                )
            )

        if getattr(self, "use_gpu", False):
            for group in new_groups:
                self._nonlinear_group_to_device(group)

        if use_mpi:
            self._nonlinear_groups = list(self._nonlinear_groups) + new_groups
        else:
            self._nonlinear_groups = [
                g for g in self._nonlinear_groups if g["idx_host"].size > 0
            ] + new_groups
        self._rebuild_nonlinear_owned()
        self._install_nonlinear_stepper()
        from . import tensor_averaging

        tensor_averaging.refresh_exclusion(self)

    def _add_nonlinear_edges(self, material, idx, weight, eps_bg=None):
        """
        Register flat E indices ``idx`` with fill fractions ``weight`` for a nonlinear material.

        Notes
        -----
        * **CPML clipping and taper**: electric edges whose sample position lies
          strictly inside an active CPML layer (beyond node ``n_pml`` from a CPML
          boundary face) have their ``chi^(2)`` and ``chi^(3)`` (instantaneous
          and Raman) susceptibilities set to zero while retaining ``eps_inf``,
          ``sigma``, and linear dispersive poles in a separate linear group,
          emitting one `UserWarning` with the clipped edge count. When
          ``material.cpml_taper_cells > 0``, kept nonlinear edges within
          ``cpml_taper_cells`` cells of a CPML entrance have their ``chi^(2)``
          and ``chi^(3)`` weights multiplied by a raised-cosine taper ``t`` in
          ``[0, 1]`` (stored in ``group["nl_weight"] = weight * t`` while
          ``group["weight"]`` and ``eps_e`` are unchanged) and emit one
          `UserWarning` with the tapered edge count. For ``coupling="cell"``,
          when a Yee cell straddles the CPML interface plane, its edges strictly
          inside the CPML layer go to the linear group while its edges on or
          outside the interface remain in the nonlinear group (a first-order
          boundary effect on the cell-summed ``|E|^2`` at the CPML entrance).
        * **Conformal cut cells**: when ``grid.conformal`` is ``'pec'`` or
          ``'all'``, a kept nonlinear edge ``e`` is defined as *cut* if its open
          primary edge length satisfies ``1e-9 * L_full[e] < L_open[e] <
          (1 - 1e-9) * L_full[e]`` or, in ``conformal='all'``, any conformal
          dielectric dual-cell fill fraction satisfies ``1e-9 < f[e] < 1 - 1e-9``.
          Cut edges use the solver's conformal ``W_e`` and the cell fill fraction
          only (first-order accuracy there) and emit one `UserWarning` with the
          cut edge count.
        """
        import warnings

        self._check_nonlinear_supported_and_stable(material)

        ieps = np.asarray(
            self.ieps.array.get()
            if hasattr(self.ieps.array, "get")
            else self.ieps.array
        )
        L = np.asarray(
            self.L.array.get() if hasattr(self.L.array, "get") else self.L.array
        )
        keep = (weight > 0.0) & (ieps[idx] != 0.0) & (L[idx] > 0.0)
        idx, weight = idx[keep], weight[keep]
        use_mpi = bool(getattr(self, "use_mpi", False))
        # Under MPI every rank keeps the group (possibly empty) so that all ranks
        # issue the same collective calls in the nonlinear update.
        if idx.size == 0 and not use_mpi:
            return

        self._prepare_nonlinear_registration(idx)

        has_nl = (material.chi3_eff != 0.0) or getattr(material, "has_tpa", False) or (
            hasattr(material, "chi2_aaa_m_per_V") and material.has_chi2
        )
        inside = (
            self._cpml_inside_mask(idx) if has_nl else np.zeros(idx.size, dtype=bool)
        )
        n_local = int(np.count_nonzero(inside))
        n_clipped = (
            int(
                self.comm.allreduce(
                    int(np.count_nonzero(inside & self._nl_owned_row_mask(idx)))
                )
            )
            if (
                getattr(self, "use_mpi", False) and getattr(self.grid, "use_mpi", False)
            )
            else n_local
        )
        if n_clipped > 0:
            warnings.warn(
                f"{n_clipped} nonlinear edges lie inside CPML layers: their chi2 and "
                "chi3 are set to zero there (eps_inf and poles kept).",
                UserWarning,
                stacklevel=2,
            )

        n_taper = int(getattr(material, "cpml_taper_cells", 0))
        if (n_clipped if use_mpi else n_local) == 0:
            idx_nl, weight_nl = idx, weight
            has_nl_group = True
            has_lin_group = False
        else:
            outside = ~inside
            idx_nl, weight_nl = idx[outside], weight[outside]
            # Under MPI both groups exist on every rank (possibly empty)
            has_nl_group = bool(use_mpi or np.any(outside))
            has_lin_group = True

        new_groups = []
        if has_nl_group:
            if has_nl and n_taper > 0:
                # Evaluate on all rows (inside ones included) so that a face counts
                # as reached when the material enters its CPML layer.
                t_nl = self._cpml_taper_rows(idx, n_taper, only_reached=True)
                if idx_nl.size != idx.size:
                    t_nl = t_nl[~inside]
                m_local = int(np.count_nonzero(t_nl < 1.0))
                m_taper = (
                    int(
                        self.comm.allreduce(
                            int(
                                np.count_nonzero(
                                    (t_nl < 1.0) & self._nl_owned_row_mask(idx_nl)
                                )
                            )
                        )
                    )
                    if (
                        getattr(self, "use_mpi", False)
                        and getattr(self.grid, "use_mpi", False)
                    )
                    else m_local
                )
            else:
                t_nl = None
                m_taper = 0
            nl_weight = (
                np.asarray(weight_nl, dtype=self.dtype)
                * np.asarray(t_nl, dtype=self.dtype)
                if m_taper > 0
                else None
            )
            if m_taper > 0:
                warnings.warn(
                    f"{m_taper} nonlinear edges lie in the {n_taper}-cell CPML taper: "
                    "their chi2 and chi3 weights ramp to zero at the CPML entrance (raised cosine).",
                    UserWarning,
                    stacklevel=2,
                )
            new_groups.append(
                self._build_nonlinear_group(
                    material, idx_nl, weight_nl, eps_bg, ieps, nl_weight=nl_weight
                )
            )
        if has_lin_group:
            linear_mat = KerrMaterial(
                eps_inf=material.eps_inf,
                chi3=0.0,
                poles=material.poles,
                sigma=material.sigma,
                method=material.method,
                max_iter=material.max_iter,
                tol=material.tol,
                coupling=material.coupling,
                name=material.name,
            )
            if hasattr(material, "eps_inf_axes_grid"):
                linear_mat.eps_inf_axes_grid = material.eps_inf_axes_grid
            new_groups.append(
                self._build_nonlinear_group(
                    linear_mat, idx[inside], weight[inside], eps_bg, ieps
                )
            )

        if getattr(self, "use_gpu", False):
            for group in new_groups:
                self._nonlinear_group_to_device(group)

        if use_mpi:
            self._nonlinear_groups = list(self._nonlinear_groups) + new_groups
        else:
            self._nonlinear_groups = [
                g for g in self._nonlinear_groups if g["idx_host"].size > 0
            ] + new_groups
        self._rebuild_nonlinear_owned()
        self._install_nonlinear_stepper()
        from . import tensor_averaging

        tensor_averaging.refresh_exclusion(self)

    def _nonlinear_sweep_exchange(self):
        """Exchange electric-field MPI ghost layers before an octant Jacobi sweep."""
        if getattr(self, "use_mpi", False) and getattr(self.grid, "use_mpi", False):
            self._mpi_communicate(self.E)

    def _one_step_nonlinear(self):
        """Run the underlying FIT step and apply the nonlinear Kerr/Raman E update."""
        groups = getattr(self, "_nonlinear_groups", None)
        if not groups:
            self._one_step_nonnl()
            return

        E_n = [None if g["same_eps"] else self.E.array[g["idx"]].copy() for g in groups]
        self._one_step_nonnl()
        self._nl_step = int(getattr(self, "_nl_step", 0))
        self._apply_nonlinear_groups(E_n)
        self._nl_step += 1

    def _apply_nonlinear_groups(self, E_n):
        """Apply the post-step nonlinear Kerr/Raman E update across ``_nonlinear_groups``."""
        self._last_nonlinear_sweeps = 0
        groups = getattr(self, "_nonlinear_groups", None)
        if not groups:
            return
        E = self.E.array
        xp = self.E.xp
        use_mpi = bool(getattr(self, "use_mpi", False))
        if use_mpi:
            owned_list = getattr(self, "_nonlinear_owned", None)
            if (
                owned_list is None
                or len(owned_list) != len(groups)
                or any(
                    len(orow) != len(g["idx_host"])
                    for (orow, _), g in zip(owned_list, groups)
                )
            ):
                self._rebuild_nonlinear_owned()
                owned_list = self._nonlinear_owned
            reduce_max = self._mpi_allreduce_max
        else:
            owned_list = None
            reduce_max = None

        for group_idx, (g, En) in enumerate(zip(groups, E_n)):
            if g["same_eps"]:
                # Exact bit-for-bit linear pass-through when chi3 == 0 and eps_e == eps_s
                continue
            own_rows, own_cells = (
                owned_list[group_idx] if owned_list is not None else (None, None)
            )

            mat = g["material"]
            w = g["weight"]
            wn = w if g.get("nl_weight") is None else g["nl_weight"]
            inv = g["inv"]
            n_cells = g["n_cells"]

            # Linear curl + source + CPML/TFSF contribution:
            # (E* - E^n) * eps_s = (dt / eps_0) * (curl H^(n+1/2) - J^(n+1/2) + CPML)
            acc_lin = (E[g["idx"]] - En) * g["eps_s"] + g["a1"] * En

            for k, (alpha, xi, zeta, p, p_old) in enumerate(g["lorentz"]):
                p_new = alpha * p + xi * p_old + zeta * En
                acc_lin = acc_lin - w * (p_new - p)
                g["lorentz"][k] = (alpha, xi, zeta, p_new, p)

            for kappa, _, p_deb in g["debye"]:
                acc_lin = acc_lin - w * (kappa - 1.0) * p_deb

            if g.get("stencil") == "octant":
                import warnings

                from . import chi2_octant
                from .chi2_octant import octant_coefficients, octant_diagonal

                chi3_inst = (1.0 - mat.f_R) * mat.chi3_eff
                chi3_ram = mat.f_R * mat.chi3_eff
                w3sum = xp.sum(g["w3"], axis=1)

                need_en_full = (g["raman"] is not None) or (not g["initialized"])
                if need_en_full:
                    E_n_full = xp.zeros(E.shape, dtype=E.dtype)
                    if g["idx"].size > 0:
                        E_n_full[g["idx"]] = En
                else:
                    E_n_full = None

                if g["raman"] is not None:
                    alpha_r, xi_r, zeta_r, s_cur, s_old = g["raman"]
                    s_n = s_cur
                    zero_chi2 = np.zeros((3, 3, 3), dtype=np.float64)
                    c1_m, _ = octant_coefficients(E_n_full, g, zero_chi2, 1.0)
                    num_m = w3sum * (En * En) + c1_m
                    safe_w3 = xp.where(w3sum > 0.0, w3sum, xp.ones_like(w3sum))
                    m_e = xp.where(w3sum > 0.0, num_m / safe_w3, xp.zeros_like(En))
                    s_new = alpha_r * s_cur + xi_r * s_old + zeta_r * m_e
                    g["raman"][3], g["raman"][4] = s_new, s_cur
                    s_np1 = s_new
                else:
                    s_n = 0.0
                    s_np1 = 0.0

                n_step = int(getattr(self, "_nl_step", 0))
                dt_f = float(self.dt)
                t_n = n_step * dt_f
                t_np1 = (n_step + 1) * dt_f
                G_n = mat.bias_matrix(t_n) if hasattr(mat, "bias_matrix") else None
                G_np1 = (
                    mat.bias_matrix(t_np1) if hasattr(mat, "bias_matrix") else None
                )

                c2, c3 = octant_diagonal(g, g["chi2_grid"], chi3_inst)
                A = g["den"] + w3sum * chi3_ram * s_np1

                if not g["initialized"]:
                    g["initialized"] = True
                    has_p_nl = (
                        bool(xp.any(g["p_nl"] != 0.0)) if g["p_nl"].size else False
                    )
                    if use_mpi:
                        has_p_nl = bool(reduce_max(float(has_p_nl)) > 0.0)
                    if not has_p_nl:
                        c1_n, c0_n = octant_coefficients(
                            E_n_full, g, g["chi2_grid"], chi3_inst, G_n
                        )
                        A_n = g["den"] + w3sum * chi3_ram * s_n
                        slope0 = A_n + c1_n + (2.0 * c2 + 3.0 * c3 * En) * En
                        bad0 = slope0 <= 0.0
                        if not use_mpi:
                            if xp.any(bad0):
                                n_bad0 = int(xp.count_nonzero(bad0))
                                raise FloatingPointError(
                                    f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n_bad0} edges "
                                    "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
                                )
                        else:
                            n_bad0 = _count_bad(bad0, own_rows, reduce_max, xp)
                            if n_bad0 > 0:
                                raise FloatingPointError(
                                    f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n_bad0} edges "
                                    "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
                                )
                        g["p_nl"] = (
                            ((c3 * En + c2) * En + c1_n) * En
                            + c0_n
                            + w3sum * chi3_ram * s_n * En
                        )

                R = acc_lin + g["p_nl"]

                chi2_g = np.asarray(g["chi2_grid"], dtype=np.float64)
                diag_only = True
                for a_ax in range(3):
                    for j_ax in range(3):
                        for k_ax in range(3):
                            if (
                                j_ax != a_ax or k_ax != a_ax
                            ) and chi2_g[a_ax, j_ax, k_ax] != 0.0:
                                diag_only = False
                                break
                bias_diag_only = True
                if G_np1 is not None:
                    g_arr = np.asarray(G_np1, dtype=np.float64)
                    for j_ax in range(3):
                        for k_ax in range(3):
                            if j_ax != k_ax and g_arr[j_ax, k_ax] != 0.0:
                                bias_diag_only = False
                                break

                if (
                    chi2_octant.STRUCTURE_SHORTCUT
                    and diag_only
                    and mat.chi3_eff == 0.0
                    and bias_diag_only
                ):
                    if G_np1 is not None:
                        g_diag = xp.asarray(
                            np.diag(np.asarray(G_np1, dtype=np.float64)),
                            dtype=E.dtype,
                        )
                        c1 = 2.0 * g_diag[g["comp"]] * xp.sum(g["w2"], axis=1)
                    else:
                        c1 = 0.0
                    E_new = _solve_local_poly(
                        c3,
                        c2,
                        A + c1,
                        R,
                        En,
                        max_iter=mat.max_iter,
                        tol=mat.tol,
                        owned=own_rows,
                        reduce_max=reduce_max,
                    )
                    sweeps = 0
                    if own_rows is not None:
                        E[g["idx"][own_rows]] = E_new[own_rows]
                    else:
                        E[g["idx"]] = E_new
                else:
                    E_cur = acc_lin / A
                    if own_rows is not None:
                        E[g["idx"][own_rows]] = E_cur[own_rows]
                    else:
                        E[g["idx"]] = E_cur
                    max_sweeps = int(getattr(mat, "max_sweeps", 50))
                    tol_eff = max(
                        float(mat.tol), 50.0 * float(np.finfo(E.dtype).eps)
                    )
                    sweeps = 0
                    converged = False
                    r = 0.0
                    for _ in range(max_sweeps):
                        self._nonlinear_sweep_exchange()
                        c1, c0 = octant_coefficients(
                            E, g, g["chi2_grid"], chi3_inst, G_np1
                        )
                        E_new = _solve_local_poly(
                            c3,
                            c2,
                            A + c1,
                            R - c0,
                            E_cur,
                            max_iter=mat.max_iter,
                            tol=mat.tol,
                            owned=own_rows,
                            reduce_max=reduce_max,
                        )
                        if own_rows is None and reduce_max is None:
                            num_r = (
                                float(xp.max(xp.abs(E_new - E_cur)))
                                if E_new.size
                                else 0.0
                            )
                            den_r = (
                                float(xp.max(xp.abs(E_new))) if E_new.size else 0.0
                            )
                        else:
                            num_r = _max_abs_owned(
                                E_new - E_cur, own_rows, reduce_max, xp
                            )
                            den_r = _max_abs_owned(
                                E_new, own_rows, reduce_max, xp
                            )
                        r = num_r / (den_r + 1e-30)
                        if own_rows is not None:
                            E[g["idx"][own_rows]] = E_new[own_rows]
                        else:
                            E[g["idx"]] = E_new
                        E_cur = E_new
                        sweeps += 1
                        if r <= tol_eff:
                            converged = True
                            break
                    if sweeps > 12 and not getattr(
                        self, "_warned_many_sweeps", False
                    ):
                        self._warned_many_sweeps = True
                        warnings.warn(
                            f"chi2/chi3 octant solver needed {sweeps} sweeps (> 12) to converge.",
                            UserWarning,
                            stacklevel=2,
                        )
                    if not converged:
                        delta_arr = (
                            xp.abs(c1)
                            + 2.0 * xp.abs(c2 * E_new)
                            + 3.0 * xp.abs(c3 * E_new * E_new)
                        ) / A
                        if own_rows is None and reduce_max is None:
                            d = (
                                float(xp.max(xp.abs(delta_arr)))
                                if delta_arr.size
                                else 0.0
                            )
                        else:
                            d = _max_abs_owned(
                                delta_arr, own_rows, reduce_max, xp
                            )
                        raise FloatingPointError(
                            f"chi2/chi3 octant sweeps did not converge in {max_sweeps} sweeps "
                            f"(last relative change {r:.3e}); nonlinear strength delta = {d:.3e} is too large."
                        )

                nl_prev = R - g["den"] * E_new
                for k, (kappa, beta, p_deb) in enumerate(g["debye"]):
                    g["debye"][k] = (
                        kappa,
                        beta,
                        kappa * p_deb + beta * (E_new + En),
                    )
                g["p_nl"] = nl_prev
                self._last_nonlinear_sweeps += sweeps
                continue

            chi2_aaa = g["chi2_aaa"]
            has_tpa = "tpa_k_hat" in g
            if mat.chi3_eff == 0.0 and chi2_aaa is None and not has_tpa:
                E_new = acc_lin / g["den"]
                for k, (kappa, beta, p_deb) in enumerate(g["debye"]):
                    g["debye"][k] = (kappa, beta, kappa * p_deb + beta * (E_new + En))
                E[g["idx"]] = E_new
                continue

            # Advance delayed Raman vibrational variable S^(n+1) centered at t^n
            if g["raman"] is not None:
                alpha_r, xi_r, zeta_r, s_cur, s_old = g["raman"]
                e2_n = xp.abs(En) ** 2
                if mat.coupling == "cell":
                    e2_n = xp.bincount(inv, weights=e2_n, minlength=n_cells)
                s_new = alpha_r * s_cur + xi_r * s_old + zeta_r * e2_n
                g["raman"][3], g["raman"][4] = s_new, s_cur
                s_edge = s_new[inv] if mat.coupling == "cell" else s_new
            else:
                s_edge = 0.0

            chi3_inst = (1.0 - mat.f_R) * mat.chi3_eff
            chi3_ram = mat.f_R * mat.chi3_eff
            if chi2_aaa is not None:
                c2 = wn * chi2_aaa
                c3 = wn * chi3_inst
                if not g["initialized"]:
                    g["initialized"] = True
                    if not use_mpi:
                        if xp.any(En != 0.0) and not xp.any(g["p_nl"] != 0.0):
                            slope0 = g["den"] + 2.0 * c2 * En + 3.0 * c3 * (En**2)
                            bad0 = slope0 <= 0.0
                            if xp.any(bad0):
                                n = int(xp.count_nonzero(bad0))
                                raise FloatingPointError(
                                    f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n} edges "
                                    "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
                                )
                            g["p_nl"] = (chi2_aaa * En + chi3_inst * (En**2)) * En
                    else:
                        has_en = bool(
                            En.size
                            and xp.any(En != 0.0)
                            and not xp.any(g["p_nl"] != 0.0)
                        )
                        if has_en:
                            slope0 = g["den"] + 2.0 * c2 * En + 3.0 * c3 * (En**2)
                            bad0 = slope0 <= 0.0
                        else:
                            bad0 = xp.zeros(En.shape, dtype=bool)
                        n_bad0 = _count_bad(bad0, own_rows, reduce_max, xp)
                        if n_bad0 > 0:
                            raise FloatingPointError(
                                f"Non-monotone D(E) in the chi2/chi3 update: local slope <= 0 on {n_bad0} edges "
                                "(|E| above eps_r / (2 |chi2|)); reduce the field or check units (d vs chi2, pm/V vs m/V)."
                            )
                        if has_en:
                            g["p_nl"] = (chi2_aaa * En + chi3_inst * (En**2)) * En
                a = g["den"] + wn * chi3_ram * s_edge
                rhs = acc_lin + wn * g["p_nl"]
                E_new = _solve_local_poly(
                    c3,
                    c2,
                    a,
                    rhs,
                    En,
                    max_iter=mat.max_iter,
                    tol=mat.tol,
                    owned=own_rows,
                    reduce_max=reduce_max,
                )
                self._last_nonlinear_sweeps += _last_solver_iters
                p_nl_new = (
                    chi2_aaa * E_new + chi3_inst * (E_new**2) + chi3_ram * s_edge
                ) * E_new
            else:
                if not g["initialized"]:
                    g["initialized"] = True
                    if xp.any(En != 0.0) and not xp.any(g["p_nl"] != 0.0):
                        e2_init = xp.abs(En) ** 2
                        if mat.coupling == "cell":
                            e2_init = xp.bincount(
                                inv, weights=e2_init, minlength=n_cells
                            )[inv]
                        g["p_nl"] = chi3_inst * e2_init * En
                b_edge = wn * chi3_inst
                a_edge = g["den"] + wn * chi3_ram * s_edge
                rhs = acc_lin + wn * g["p_nl"]
                if has_tpa:
                    # Close the previous interval [t^(n-1), t^n] with the final (post-boundary,
                    # post-exchange) fields: absorbed energy and N^n.
                    if g["tpa_started"]:
                        self._advance_free_carriers(g, mat, En, wn)
                    # Two-photon absorption J = kappa E^3 and free-carrier absorption
                    # J = sigma_fc(N) E, both centred at t^(n+1/2) (trapezoidal), and the
                    # free-carrier permittivity change in D-form (eps + w deps) E.
                    k_hat = wn * g["tpa_k_hat"]
                    fc_deps_new, s_fc = self._free_carrier_coefficients(mat, g["fc_N"])
                    s_fc = wn * s_fc
                    a_edge = a_edge + s_fc + wn * fc_deps_new
                    b_edge = b_edge + k_hat
                    rhs = rhs + wn * g["fc_deps"] * En - s_fc * En - k_hat * En**3

                if mat.method == "newton":
                    if mat.coupling == "cell" and chi3_inst != 0.0:
                        E_new = _solve_cubic_kerr_cell(
                            a_edge,
                            b_edge,
                            rhs,
                            En,
                            inv,
                            n_cells,
                            max_iter=mat.max_iter,
                            tol=mat.tol,
                            owned=own_cells,
                            reduce_max=reduce_max,
                        )
                        self._last_nonlinear_sweeps += _last_solver_iters
                    elif chi3_inst != 0.0 or has_tpa:
                        E_new = _solve_cubic_kerr_edge(
                            a_edge,
                            b_edge,
                            rhs,
                            En,
                            max_iter=mat.max_iter,
                            tol=mat.tol,
                            owned=own_rows,
                            reduce_max=reduce_max,
                        )
                        self._last_nonlinear_sweeps += _last_solver_iters
                    else:
                        E_new = rhs / a_edge
                    e2_new = xp.abs(E_new) ** 2
                    if mat.coupling == "cell":
                        e2_new = xp.bincount(inv, weights=e2_new, minlength=n_cells)[
                            inv
                        ]
                    p_nl_new = (chi3_inst * e2_new + chi3_ram * s_edge) * E_new

                elif mat.method == "fixed_point":
                    E_new = _solve_fixed_point_kerr(
                        a_edge,
                        b_edge,
                        rhs,
                        En,
                        max_iter=mat.max_iter,
                        tol=mat.tol,
                        inv=inv if mat.coupling == "cell" else None,
                        n_cells=n_cells,
                        owned=own_rows,
                        reduce_max=reduce_max,
                    )
                    self._last_nonlinear_sweeps += _last_solver_iters
                    e2_new = xp.abs(E_new) ** 2
                    if mat.coupling == "cell":
                        e2_new = xp.bincount(inv, weights=e2_new, minlength=n_cells)[
                            inv
                        ]
                    p_nl_new = (chi3_inst * e2_new + chi3_ram * s_edge) * E_new

                else:  # 'explicit_ade'
                    # Linear predictor E_pred followed by explicit P_NL^(n+1) update
                    e2_n_edge = xp.abs(En) ** 2
                    if mat.coupling == "cell":
                        e2_n_edge = xp.bincount(
                            inv, weights=e2_n_edge, minlength=n_cells
                        )[inv]
                    denom_pred = a_edge + b_edge * e2_n_edge
                    if not use_mpi:
                        if xp.any(denom_pred <= 0.0):
                            raise FloatingPointError(
                                "Non-hyperbolic Kerr state encountered in explicit_ade predictor."
                            )
                    elif _count_bad(denom_pred <= 0.0, own_rows, reduce_max, xp) > 0:
                        raise FloatingPointError(
                            "Non-hyperbolic Kerr state encountered in explicit_ade predictor."
                        )
                    E_pred = rhs / denom_pred
                    e2_pred = xp.abs(E_pred) ** 2
                    if mat.coupling == "cell":
                        e2_pred = xp.bincount(inv, weights=e2_pred, minlength=n_cells)[
                            inv
                        ]
                    p_nl_new = (chi3_inst * e2_pred + chi3_ram * s_edge) * E_pred
                    E_new = (acc_lin - wn * (p_nl_new - g["p_nl"])) / g["den"]

            for k, (kappa, beta, p_deb) in enumerate(g["debye"]):
                g["debye"][k] = (kappa, beta, kappa * p_deb + beta * (E_new + En))

            if has_tpa:
                g["E_prev"] = En.copy()
                if mat.has_free_carriers:
                    g["fc_shat"] = s_fc
                    g["fc_deps"] = fc_deps_new
                g["tpa_started"] = True

            g["p_nl"] = p_nl_new
            E[g["idx"]] = E_new

        if getattr(self, "use_mpi", False) and self.step_registry.composer == "legacy":
            self._mpi_communicate(self.E)

    def _free_carrier_coefficients(self, mat, N):
        """Return ``(Delta eps, sigma_hat)`` on each edge for pair density ``N`` [1/m^3].

        ``Delta eps = (n_0 + Delta n)^2 - n_0^2`` (Soref-Bennett ``Delta n``) and
        ``sigma_hat = dt sigma_fc / (2 eps_0)`` with ``sigma_fc = Delta alpha c eps_0 n_0``
        (the conductivity whose plane-wave power loss rate is ``Delta alpha``).
        """
        xp = _xp(N)
        if not mat.has_free_carriers:
            return 0.0, 0.0
        n_cm3 = xp.maximum(N, 0.0) * 1e-6
        dn = -(mat.fc_dn_e_cm3 * n_cm3 + mat.fc_dn_h_coeff * n_cm3**mat.fc_dn_h_exp)
        n0 = mat.n_pump
        deps = (n0 + dn) ** 2 - n0**2
        alpha = (mat.fc_alpha_e_cm2 + mat.fc_alpha_h_cm2) * n_cm3 * 100.0
        s_hat = 0.5 * float(self.dt) * alpha * c_light * n0
        return deps, s_hat

    def _tpa_interval_energy(self, g, mat, E1, wn):
        """Energy densities [J/m^3] dissipated by TPA (per material volume) and FCA (per edge
        volume, weighted) over ``[t^(n-1), t^n]`` from ``E^(n-1) = g["E_prev"]`` and ``E^n = E1``.

        Both are the exact discrete work ``dt J^(n-1/2) (E^n + E^(n-1)) / 2`` of the trapezoidal
        currents, so ``W_n + absorbed`` is conserved with the leapfrog energy
        ``W_n = (1/2) eps E^n.E^n + (1/2) mu H^(n-1/2).H^(n+1/2)``.
        """
        E0 = g["E_prev"]
        u_tpa = (2.0 * eps_0) * g["tpa_k_hat"] * 0.25 * (E1**3 + E0**3) * (E1 + E0)
        u_fca = (2.0 * eps_0) * g["fc_shat"] * 0.25 * (E1 + E0) ** 2 if mat.has_free_carriers else None
        return u_tpa, u_fca

    def _advance_free_carriers(self, g, mat, E1, wn):
        """Book-keep absorbed energy and advance ``dN/dt = p_TPA / (2 hbar omega) - N / tau``."""
        u_tpa, u_fca = self._tpa_interval_energy(g, mat, E1, wn)
        g["tpa_abs"] += wn * u_tpa * g["dv"]
        if not mat.has_free_carriers:
            return
        g["fca_abs"] += u_fca * g["dv"]  # fc_shat already carries the weight
        h = 0.5 * float(self.dt) / mat.carrier_lifetime
        gen = u_tpa / (2.0 * mat.photon_energy_J)  # pairs per m^3 of material in the interval
        g["fc_N"] = (g["fc_N"] * (1.0 - h) + gen) / (1.0 + h)

    def get_free_carrier_density(self, group=0):
        """Per-edge TPA-generated electron-hole pair density ``N`` [1/m^3] of ``group``."""
        g = self._nonlinear_groups[group]
        if "fc_N" not in g:
            raise ValueError("this nonlinear group has no TPA / free-carrier state.")
        return g["fc_N"]

    def get_nonlinear_absorbed_energy(self):
        """
        Cumulative energy [J] absorbed by two-photon and free-carrier absorption.

        Returns
        -------
        dict
            ``{"tpa": W_TPA, "fca": W_FCA}`` summed over owned rows of every group
            (MPI-reduced). Each step adds ``dt J^(n+1/2) (E^(n+1) + E^n) / 2 dV``,
            the exact discrete work of the trapezoidal currents, so
            ``field energy + W_TPA + W_FCA`` is conserved to round-off up to the
            leapfrog energy definition.
        """
        tot = {"tpa": 0.0, "fca": 0.0}
        groups = getattr(self, "_nonlinear_groups", None) or ()
        use_mpi = bool(getattr(self, "use_mpi", False))
        if use_mpi:
            owned = getattr(self, "_nonlinear_owned", None)
            if owned is None or len(owned) != len(groups):
                self._rebuild_nonlinear_owned()
                owned = self._nonlinear_owned
        for gi, g in enumerate(groups):
            if "tpa_abs" not in g:
                continue
            mat = g["material"]
            wn = g["weight"] if g.get("nl_weight") is None else g["nl_weight"]
            pend = {"tpa_abs": 0.0, "fca_abs": 0.0}
            if g.get("tpa_started"):
                u_tpa, u_fca = self._tpa_interval_energy(g, mat, self.E.array[g["idx"]], wn)
                pend["tpa_abs"] = wn * u_tpa * g["dv"]
                if u_fca is not None:
                    pend["fca_abs"] = u_fca * g["dv"]
            for key, name in (("tpa_abs", "tpa"), ("fca_abs", "fca")):
                arr = g[key] + pend[key]
                if use_mpi and owned[gi][0] is not None:
                    o = owned[gi][0]
                    xp = _xp(arr)
                    arr = arr[o if xp is np else xp.asarray(o)]
                tot[name] += float(arr.sum())
        if use_mpi:
            tot = {k: self._mpi_allreduce_sum(v) for k, v in tot.items()}
        return tot

    def get_nonlinear_sweep_count(self) -> int:
        """
        Return the total number of nonlinear iterations performed by the last step.

        Summed over all registered nonlinear groups (groups updated in closed
        form or linearly contribute 0). Returns ``0`` before the first step.

        Returns
        -------
        int
            Total iteration count of the last nonlinear update.
        """
        return int(getattr(self, "_last_nonlinear_sweeps", 0))

    def get_nonlinear_polarization(self, group=0):
        """
        Return the nonlinear polarization ``P_NL`` [C/m^2] on edges of ``group``.

        For ``edge``/``cell`` groups, ``p_nl`` stores the unweighted nonlinear
        displacement ``N^ / w_e`` so ``P_NL = eps_0 * p_nl``. For ``octant``
        groups, ``p_nl`` stores the weighted displacement ``N^`` and this method
        returns ``eps_0 * p_nl / weight`` (``0`` where ``weight == 0``).
        """
        groups = getattr(self, "_nonlinear_groups", None)
        if not groups:
            raise RuntimeError(
                "No nonlinear material has been registered on this solver."
            )
        g = groups[group]
        if g.get("stencil") == "octant":
            xp = self.E.xp
            w = g["weight"]
            p = g["p_nl"]
            safe_w = xp.where(w > 0.0, w, xp.ones_like(w))
            return eps_0 * xp.where(w > 0.0, p / safe_w, xp.zeros_like(p))
        return eps_0 * g["p_nl"].copy()

    def get_raman_response(self, group=0):
        """
        Return the delayed Raman state ``S`` [V^2/m^2] of ``group`` (or zeros if ``f_R == 0``).
        """
        groups = getattr(self, "_nonlinear_groups", None)
        if not groups:
            raise RuntimeError(
                "No nonlinear material has been registered on this solver."
            )
        g = groups[group]
        if g["raman"] is None:
            return self.E.xp.zeros(g["idx"].size, dtype=float)
        return g["raman"][3].copy()

    def nonlinear_field_energy(self):
        """
        Total electromagnetic energy [J] including the ``chi^(2)`` and Kerr ``chi^(3)``
        nonlinear electric energy density::

            w_e(E) = (1/2) eps_0 eps_e |E|^2 + (2/3) eps_0 w_e chi2_aaa E^3
                     + (3/4) eps_0 w_e (1 - f_R) chi^(3) |E|^4.
        """
        w_lin = float(self.field_energy())
        groups = getattr(self, "_nonlinear_groups", None)
        if not groups:
            return w_lin

        itA = self.grid.itA.toarray()
        dA = np.divide(1.0, itA, out=np.zeros_like(itA), where=itA != 0)
        vol_E = self.grid.L.toarray() * dA
        xp = self.E.xp
        use_mpi = bool(getattr(self, "use_mpi", False))
        if use_mpi:
            _, z_local = self._mpi_rank_z_slices(self.rank)
            own_z = np.zeros(self.Nz, dtype=bool)
            own_z[z_local] = True
            own_mask = np.broadcast_to(
                own_z[None, None, :, None], (self.Nx, self.Ny, self.Nz, 3)
            ).reshape(-1, order="F")
            vol_E = np.where(own_mask, vol_E, 0.0)
        if xp is not np:
            vol_E = xp.asarray(vol_E)
        E_arr = self.E.array
        w_extra = 0.0
        for g in groups:
            idx = g["idx"]
            if idx.size == 0:
                continue
            mat = g["material"]
            wn = g["weight"] if g.get("nl_weight") is None else g["nl_weight"]
            dv = vol_E[idx]
            e_edge = E_arr[idx]
            e2 = xp.abs(e_edge) ** 2
            # Correct linear permittivity difference if eps_e != eps_s
            w_extra += float(xp.sum(0.5 * eps_0 * (g["eps_e"] - g["eps_s"]) * e2 * dv))
            if g.get("stencil") == "octant":
                from .chi2_octant import octant_displacement

                chi3_inst = (1.0 - mat.f_R) * mat.chi3_eff
                zero_chi2 = np.zeros((3, 3, 3), dtype=np.float64)
                n_cur = (
                    int(self.step_registry.n_steps)
                    if getattr(self, "step_registry", None) is not None
                    and self.step_registry.composer != "legacy"
                    else int(getattr(self, "_nl_step", 0))
                )
                t_cur = n_cur * float(self.dt)
                G_cur = (
                    mat.bias_matrix(t_cur) if hasattr(mat, "bias_matrix") else None
                )
                n2 = octant_displacement(E_arr, g, g["chi2_grid"], 0.0, None)
                n3 = (
                    octant_displacement(E_arr, g, zero_chi2, chi3_inst, None)
                    if chi3_inst != 0.0
                    else 0.0
                )
                nb = (
                    octant_displacement(E_arr, g, zero_chi2, 0.0, G_cur)
                    if G_cur is not None
                    else 0.0
                )
                w_extra += float(
                    xp.sum(
                        eps_0 * dv * e_edge * (n2 / 3.0 + n3 / 4.0 + nb / 2.0)
                    )
                )
                continue
            chi2_aaa = g.get("chi2_aaa")
            if chi2_aaa is not None:
                w_extra += float(
                    xp.sum((2.0 / 3.0) * eps_0 * wn * chi2_aaa * (e_edge**3) * dv)
                )
            chi3_inst = (1.0 - mat.f_R) * mat.chi3_eff
            if chi3_inst != 0.0:
                w_extra += float(xp.sum(0.75 * eps_0 * wn * chi3_inst * (e2**2) * dv))
        if use_mpi:
            w_extra = self._mpi_allreduce_sum(w_extra)
        return w_lin + w_extra

    def reset_nonlinear_state(self):
        """Zero all auxiliary nonlinear polarizations, Raman states, and linear poles."""
        self._last_nonlinear_sweeps = 0
        self._nl_step = 0
        self._warned_many_sweeps = False
        for g in getattr(self, "_nonlinear_groups", ()):
            g["p_nl"].fill(0.0)
            g["initialized"] = False
            if g["raman"] is not None:
                g["raman"][3].fill(0.0)
                g["raman"][4].fill(0.0)
            g["lorentz"] = [(a, x, z, 0 * p, 0 * q) for a, x, z, p, q in g["lorentz"]]
            g["debye"] = [(k, b, 0 * p) for k, b, p in g["debye"]]
            for key in ("fc_N", "fc_deps", "tpa_abs", "fca_abs", "fc_shat", "E_prev"):
                if key in g:
                    g[key].fill(0.0)
                    g["tpa_started"] = False


def _restrict_nonlinear_group(group, keep, solver=None):
    """Drop edges of a nonlinear group where ``keep`` is False and rebuild cell mapping."""
    import warnings

    xp = _xp(group["idx"], group["p_nl"])
    keep_dev = keep if xp is np else xp.asarray(keep)
    if group.get("stencil") == "octant":
        lost = group["idx_host"][~keep]
        nb_b_h = np.asarray(
            group["nb_b"].get() if hasattr(group["nb_b"], "get") else group["nb_b"]
        )[keep].copy()
        nb_c_h = np.asarray(
            group["nb_c"].get() if hasattr(group["nb_c"], "get") else group["nb_c"]
        )[keep].copy()
        w2_h = np.asarray(
            group["w2"].get() if hasattr(group["w2"], "get") else group["w2"]
        )[keep].copy()
        w3_h = np.asarray(
            group["w3"].get() if hasattr(group["w3"], "get") else group["w3"]
        )[keep].copy()
        if lost.size > 0 and nb_b_h.size > 0:
            bad_oct = np.isin(nb_b_h, lost) | np.isin(nb_c_h, lost)
        else:
            bad_oct = np.zeros(nb_b_h.shape, dtype=bool)
        live_before = (w2_h != 0.0) | (w3_h != 0.0)
        n_clipped_oct = int(np.count_nonzero(bad_oct & live_before))
        if n_clipped_oct > 0:
            warnings.warn(
                f"{n_clipped_oct} octants of a nonlinear crystal touch rows of another owner and were removed "
                "(first-order loss of nonlinear weight at that face).",
                UserWarning,
                stacklevel=2,
            )
        w2_h[bad_oct] = 0.0
        w3_h[bad_oct] = 0.0
        nb_b_h[bad_oct] = -1
        nb_c_h[bad_oct] = -1
        group["comp"] = group["comp"][keep_dev]
        group["nb_b"] = nb_b_h if xp is np else xp.asarray(nb_b_h)
        group["nb_c"] = nb_c_h if xp is np else xp.asarray(nb_c_h)
        group["w2"] = w2_h if xp is np else xp.asarray(w2_h)
        group["w3"] = w3_h if xp is np else xp.asarray(w3_h)
    group["idx_host"] = group["idx_host"][keep]
    group["idx"] = group["idx"][keep_dev]
    for key in ("weight", "eps_s", "eps_e", "a1", "den", "p_nl"):
        group[key] = group[key][keep_dev]
    if group.get("nl_weight") is not None:
        group["nl_weight"] = group["nl_weight"][keep_dev]
    for key in _TPA_ROW_KEYS:
        if key in group:
            group[key] = group[key][keep_dev]
    if group.get("chi2_aaa") is not None:
        group["chi2_aaa"] = group["chi2_aaa"][keep_dev]
    group["lorentz"] = [
        (
            a[keep_dev] if hasattr(a, "ndim") and a.ndim > 0 else a,
            x[keep_dev] if hasattr(x, "ndim") and x.ndim > 0 else x,
            z[keep_dev] if hasattr(z, "ndim") and z.ndim > 0 else z,
            p[keep_dev],
            q[keep_dev],
        )
        for a, x, z, p, q in group["lorentz"]
    ]
    group["debye"] = [
        (
            k[keep_dev] if hasattr(k, "ndim") and k.ndim > 0 else k,
            b[keep_dev] if hasattr(b, "ndim") and b.ndim > 0 else b,
            p[keep_dev],
        )
        for k, b, p in group["debye"]
    ]
    inv_host = group["inv"].get() if hasattr(group["inv"], "get") else group["inv"]
    if group["idx_host"].size == 0:
        group["cells"] = np.empty(0, dtype=np.int64)
        group["inv"] = xp.empty(0, dtype=np.int64)
        group["n_cells"] = 0
        if group["raman"] is not None:
            group["raman"][3] = group["raman"][3][:0]
            group["raman"][4] = group["raman"][4][:0]
        return
    cell_of_kept = group["cells"][inv_host[keep]]
    new_cells, new_inv = np.unique(cell_of_kept, return_inverse=True)
    old_cell_mask = np.isin(group["cells"], new_cells)
    group["cells"] = new_cells
    group["inv"] = new_inv if xp is np else xp.asarray(new_inv)
    group["n_cells"] = new_cells.size
    if group["raman"] is not None:
        for i in range(3):
            c = group["raman"][i]
            if hasattr(c, "ndim") and c.ndim > 0:
                mask_c = (
                    (old_cell_mask if xp is np else xp.asarray(old_cell_mask))
                    if group["material"].coupling == "cell"
                    else keep_dev
                )
                group["raman"][i] = c[mask_c]
        if group["material"].coupling == "cell":
            old_cell_dev = old_cell_mask if xp is np else xp.asarray(old_cell_mask)
            group["raman"][3] = group["raman"][3][old_cell_dev]
            group["raman"][4] = group["raman"][4][old_cell_dev]
        else:
            group["raman"][3] = group["raman"][3][keep_dev]
            group["raman"][4] = group["raman"][4][keep_dev]


# ---------------------------------------------------------------------------
# Lugiato-Lefever Equation (LLE) solvers and analytic microcomb theory
# ---------------------------------------------------------------------------


def lle_cw_bistability(zeta_0, f_pump):
    """
    Solve the homogeneous CW steady state ``I_0 [1 + (zeta_0 - I_0)^2] = f^2`` of the LLE.

    Parameters
    ----------
    zeta_0 : float or array_like
        Normalized pump-cavity detuning ``zeta_0 = 2 (omega_0 - omega_p) / kappa`` [-].
    f_pump : float
        Normalized external pump amplitude ``f`` [-], ``>= 0``.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``'zeta_0'``: detuning array,
        - ``'lower_branch'``: lowest real root ``I_0`` at each ``zeta_0`` (always exists),
        - ``'middle_branch'``: unstable middle root (``np.nan`` outside bistable range),
        - ``'upper_branch'``: upper CW root (``np.nan`` when single-valued),
        - ``'zeta_bistable_min'``, ``'zeta_bistable_max'``: analytical spinodal bounds
          where three real roots exist (for ``f^2 > 8 / (3 sqrt(3))``),
        - ``'zeta_cw_max'``: resonance tip ``zeta_max^CW = f^2`` where ``I_{0,max} = f^2``.
    """
    f2 = float(f_pump) ** 2
    z_arr = np.atleast_1d(np.asarray(zeta_0, dtype=float))
    lower = np.empty_like(z_arr)
    middle = np.full_like(z_arr, np.nan)
    upper = np.full_like(z_arr, np.nan)

    for idx, z in enumerate(z_arr):
        # I^3 - 2*z*I^2 + (1 + z^2)*I - f^2 = 0
        roots = np.roots([1.0, -2.0 * z, 1.0 + z * z, -f2])
        real_roots = np.sort(np.real(roots[np.abs(np.imag(roots)) < 1e-9]))
        lower[idx] = real_roots[0]
        if real_roots.size >= 3:
            middle[idx] = real_roots[1]
            upper[idx] = real_roots[2]

    return {
        "zeta_0": float(z_arr[0]) if np.ndim(zeta_0) == 0 else z_arr,
        "lower_branch": float(lower[0]) if np.ndim(zeta_0) == 0 else lower,
        "middle_branch": float(middle[0]) if np.ndim(zeta_0) == 0 else middle,
        "upper_branch": float(upper[0]) if np.ndim(zeta_0) == 0 else upper,
        "zeta_cw_max": float(f2),
        "mi_threshold_f": 1.0,
        "bistability_threshold_f2": float(8.0 / (3.0 * np.sqrt(3.0))),
    }


def lle_soliton_analytic(phi, zeta_0, d2, f_pump, *, factor_max=None):
    """
    Analytical single dissipative Kerr soliton (DKS) profile and ``sech^2`` spectrum.

    From Herr et al., *Nat. Photonics* **8**, 145 (2014) [9], Eqs. (6)-(7), and
    Kippenberg et al., *Science* **361**, eaan8083 (2018) [10], for the
    dimensionless LLE::

        dPsi/dtau = -(1 + i zeta_0) Psi + i (d_2 / 2) d^2 Psi / dphi^2 + i |Psi|^2 Psi + f,

    a single stationary bright soliton on the low-intensity CW background
    ``Psi_bg`` exists for ``zeta_min(f) < zeta_0 <= zeta_max(f) = (pi^2 / 8) f^2``
    and is approximated by::

        Psi(phi) = Psi_bg + sqrt(2 zeta_0) exp(i phi_0) sech(phi / Delta phi_sol),
        Delta phi_sol = sqrt(d_2 / (2 zeta_0)),
        cos(phi_0) = sqrt(8 zeta_0) / (pi f),

    with comb-line spectral envelope (for ``mu != 0``)::

        |Psi_mu|^2 = (d_2 / 4) sech^2( (pi * mu / 2) * sqrt(d_2 / (2 zeta_0)) ).

    Parameters
    ----------
    phi : array_like
        Azimuthal angle grid in ``[-pi, pi)`` [rad].
    zeta_0 : float
        Normalized red detuning ``zeta_0 = 2 (omega_0 - omega_p) / kappa > 0`` [-].
    d2 : float
        Normalized anomalous second-order dispersion ``d_2 = 2 D_2 / kappa > 0`` [-].
    f_pump : float
        Normalized pump amplitude ``f`` [-], ``> 0``.
    factor_max : float, optional
        Prefactor in ``zeta_max = factor_max * f^2`` (default ``pi^2 / 8 = 1.23370055``).
        Exposed for mutation testing.

    Returns
    -------
    dict
        Analytical soliton waveform, spectrum, existence bounds, and widths.
    """
    z0 = float(zeta_0)
    d2_val = float(d2)
    f_val = float(f_pump)
    if z0 <= 0.0:
        raise ValueError(f"Soliton requires red detuning zeta_0 > 0, got {z0}.")
    if d2_val <= 0.0:
        raise ValueError(
            f"Bright DKS requires anomalous dispersion d2 > 0, got {d2_val}."
        )
    if f_val <= 0.0:
        raise ValueError(f"f_pump must be > 0, got {f_val}.")

    fac_max = float(np.pi**2 / 8.0) if factor_max is None else float(factor_max)
    zeta_max = fac_max * (f_val**2)

    phi_arr = np.asarray(phi, dtype=float)
    n_phi = phi_arr.size
    mu = np.fft.fftshift(np.fft.fftfreq(n_phi, d=1.0 / n_phi))

    # Low-intensity CW background root on the lower bistable branch
    cw = lle_cw_bistability(z0, f_val)
    i_bg = float(cw["lower_branch"])
    psi_bg = f_val / (1.0 + 1j * (z0 - i_bg))

    delta_phi = float(np.sqrt(d2_val / (2.0 * z0)))
    amp_peak = float(np.sqrt(2.0 * z0))
    cos_phi0 = np.clip(np.sqrt(8.0 * z0) / (np.pi * f_val), -1.0, 1.0)
    phi_0 = float(np.arccos(cos_phi0))

    sech_phi = 1.0 / np.cosh(phi_arr / delta_phi)
    psi_sol = psi_bg + amp_peak * np.exp(1j * phi_0) * sech_phi

    alpha_mu = float(0.5 * np.pi * delta_phi)
    sech_mu = 1.0 / np.cosh(np.clip(alpha_mu * mu, -300.0, 300.0))
    spec_sech2 = 0.25 * d2_val * (sech_mu**2)

    # 3 dB (half-maximum) full spectral width in mode numbers mu:
    # sech^2(alpha_mu * mu_hwhm) = 1/2  =>  mu_fwhm = 2 * arccosh(sqrt(2)) / alpha_mu
    arccosh_sqrt2 = float(np.log(1.0 + np.sqrt(2.0)))
    fwhm_mu = float(2.0 * arccosh_sqrt2 / alpha_mu)
    fwhm_phi = float(2.0 * arccosh_sqrt2 * delta_phi)

    return {
        "phi": phi_arr,
        "psi": psi_sol,
        "psi_bg": complex(psi_bg),
        "amplitude_peak": amp_peak,
        "phase_0": phi_0,
        "delta_phi_sol": delta_phi,
        "fwhm_phi": fwhm_phi,
        "mu": mu,
        "spectrum_sech2": spec_sech2,
        "alpha_mu": alpha_mu,
        "fwhm_mu": fwhm_mu,
        "zeta_max": zeta_max,
        "in_existence_range": bool(z0 <= zeta_max),
    }


def solve_lle(
    d2,
    f_pump,
    zeta_0,
    *,
    n_modes=256,
    dtau=0.01,
    n_steps=4000,
    psi_init=None,
    d_int_norm=None,
    tau_R=0.0,
    record_every=0,
    seed=42,
    noise_amp=1e-4,
):
    """
    Integrate the dimensionless Lugiato-Lefever equation (LLE) via symmetric
    split-step Fourier (Strang splitting) with exact exponential linear propagator.

    Solves (Herr et al. 2014 [9], Eq. 6; Chembo & Menyuk 2013 [8])::

        dPsi/dtau = -(1 + i zeta_0(tau)) Psi
                    - i D_int,norm(mu) Psi
                    + i |Psi|^2 Psi
                    - i tau_R Psi d(|Psi|^2)/dphi
                    + f,

    where ``D_int,norm(mu) = (1/2) d_2 mu^2 + ...`` in azimuthal mode number ``mu``.

    Parameters
    ----------
    d2 : float
        Normalized second-order dispersion ``d_2 = 2 D_2 / kappa`` [-].
    f_pump : float
        Normalized pump amplitude ``f`` [-].
    zeta_0 : float or callable or array_like
        Normalized detuning ``zeta_0 = 2 (omega_0 - omega_p) / kappa`` [-].
        May be a constant float, a callable ``zeta_0(tau)``, or a 1D array of
        length ``n_steps`` for a laser detuning scan.
    n_modes : int, optional
        Number of azimuthal grid points / Fourier modes (even integer). Default ``256``.
    dtau : float, optional
        Dimensionless timestep ``Delta tau = (kappa / 2) Delta t``. Default ``0.01``.
    n_steps : int, optional
        Number of integration steps. Default ``4000``.
    psi_init : array_like, optional
        Initial intracavity envelope ``Psi(phi, 0)`` of shape ``(n_modes,)``.
        If None, initializes to small complex noise of amplitude ``noise_amp``.
    d_int_norm : array_like, optional
        Explicit normalized integrated dispersion ``D_int(mu) / (kappa / 2)`` on
        the unshifted FFT mode order ``np.fft.fftfreq(n_modes, d=1/n_modes)``.
        If None, uses ``0.5 * d2 * mu^2``.
    tau_R : float, optional
        Normalized Raman shock time ``tau_R`` [-]. Default ``0.0``.
    record_every : int, optional
        If ``> 0``, store snapshots every ``record_every`` steps. Default ``0``.
    seed : int, optional
        Random seed for default initial noise. Default ``42``.
    noise_amp : float, optional
        Noise amplitude when ``psi_init`` is None. Default ``1e-4``.

    Returns
    -------
    dict
        Dictionary containing:
        - ``'phi'``: azimuthal coordinate array in ``[-pi, pi)`` [rad],
        - ``'mu'``: fftshifted mode indices ``[-n_modes/2, ..., n_modes/2 - 1]``,
        - ``'psi'``: final field ``Psi(phi)`` of shape ``(n_modes,)``,
        - ``'spectrum'``: fftshifted modal power spectrum ``|Psi_mu|^2``,
        - ``'tau'``: time array of recorded steps,
        - ``'zeta_trace'``: detuning ``zeta_0`` at every step,
        - ``'power_trace'``: mean intracavity power ``mean(|Psi|^2)`` at every step,
        - ``'peak_trace'``: peak intracavity intensity ``max(|Psi|^2)`` at every step,
        - ``'snapshots'``: recorded ``Psi`` snapshots if ``record_every > 0``.
    """
    n_phi = int(n_modes)
    dt = float(dtau)
    nt = int(n_steps)
    f_val = float(f_pump)

    phi = np.linspace(-np.pi, np.pi, n_phi, endpoint=False)
    mu_fft = np.fft.fftfreq(n_phi, d=1.0 / n_phi)
    mu_shifted = np.fft.fftshift(mu_fft)

    if d_int_norm is None:
        disp_mu = 0.5 * float(d2) * (mu_fft**2)
    else:
        disp_mu = np.asarray(d_int_norm, dtype=float)
        if disp_mu.shape != (n_phi,):
            raise ValueError(
                f"Expected d_int_norm of shape ({n_phi},), got {disp_mu.shape}."
            )

    if psi_init is None:
        rng = np.random.default_rng(seed)
        psi = noise_amp * (rng.standard_normal(n_phi) + 1j * rng.standard_normal(n_phi))
    else:
        psi = np.asarray(psi_init, dtype=np.complex128).copy()

    if callable(zeta_0):
        zeta_arr = np.array(
            [float(zeta_0((k + 0.5) * dt)) for k in range(nt)], dtype=float
        )
        const_zeta = False
    elif np.ndim(zeta_0) == 0:
        z_const = float(zeta_0)
        zeta_arr = np.full(nt, z_const, dtype=float)
        const_zeta = True
    else:
        zeta_arr = np.asarray(zeta_0, dtype=float)
        if zeta_arr.shape != (nt,):
            raise ValueError(
                f"Expected zeta_0 array of length {nt}, got {zeta_arr.shape}."
            )
        const_zeta = False

    def _linear_op(z_val):
        op = -1.0 - 1j * (z_val + disp_mu)
        exp_half = np.exp(0.5 * dt * op)
        op0 = op[0]
        pump_half = f_val * n_phi * (exp_half[0] - 1.0) / op0
        return exp_half, pump_half

    if const_zeta:
        exp_half_cached, pump_half_cached = _linear_op(zeta_arr[0])

    power_trace = np.empty(nt, dtype=float)
    peak_trace = np.empty(nt, dtype=float)
    snapshots = []
    tau_snaps = []

    for step in range(nt):
        if const_zeta:
            exp_half, pump_half = exp_half_cached, pump_half_cached
        else:
            exp_half, pump_half = _linear_op(zeta_arr[step])

        # First linear half-step in Fourier space
        psi_hat = np.fft.fft(psi)
        psi_hat *= exp_half
        psi_hat[0] += pump_half
        psi = np.fft.ifft(psi_hat)

        # Full nonlinear step in real space
        abs2 = np.abs(psi) ** 2
        if tau_R != 0.0:
            d_abs2_dphi = np.real(np.fft.ifft(1j * mu_fft * np.fft.fft(abs2)))
            nl_phase = (abs2 - float(tau_R) * d_abs2_dphi) * dt
        else:
            nl_phase = abs2 * dt
        psi *= np.exp(1j * nl_phase)

        # Second linear half-step in Fourier space
        psi_hat = np.fft.fft(psi)
        psi_hat *= exp_half
        psi_hat[0] += pump_half
        psi = np.fft.ifft(psi_hat)

        abs2_end = np.abs(psi) ** 2
        power_trace[step] = float(np.mean(abs2_end))
        peak_trace[step] = float(np.max(abs2_end))

        if record_every > 0 and ((step + 1) % record_every == 0 or step == nt - 1):
            snapshots.append(psi.copy())
            tau_snaps.append((step + 1) * dt)

    psi_modes = np.fft.fftshift(np.fft.fft(psi) / n_phi)
    spectrum = np.abs(psi_modes) ** 2

    return {
        "phi": phi,
        "mu": mu_shifted,
        "psi": psi,
        "psi_modes": psi_modes,
        "spectrum": spectrum,
        "zeta_trace": zeta_arr,
        "power_trace": power_trace,
        "peak_trace": peak_trace,
        "tau_snapshots": np.asarray(tau_snaps, dtype=float),
        "snapshots": np.asarray(snapshots)
        if snapshots
        else np.empty((0, n_phi), dtype=np.complex128),
    }
