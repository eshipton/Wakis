# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Physics core of Tutorial 3.11 (Kerr sidebands: two-tone four-wave mixing and third-harmonic generation).

A 1D plane-wave FIT run in bulk fused silica driven by two CW tones, a pump at ``f_p = 4 df`` (1550 nm) and a
signal at ``f_s = 3 df`` (2067 nm), with ``df = f_p / 4``. Every mixing product of an instantaneous chi3 then sits
on the comb ``q df``: the idler ``2 f_p - f_s = 5 df`` (1240 nm), the lower sideband ``2 f_s - f_p = 2 df``
(3100 nm), the third harmonic ``3 f_p = 12 df`` (516.7 nm) and higher cascades. A lock-in over an integer number
of ``1 / df`` periods separates them exactly.

Material data (cited; no other physical constants enter):

* linear dispersion: Malitson (1965) three-term Sellmeier of fused silica, ``dispersive_lib["fused silica"]``
  (each term a lossless Lorentz pole, so the ADE reproduces the Sellmeier index in the continuum);
* Kerr index: ``n2 = 1.9e-20 m^2/W`` at 1028 nm (Moyses et al., ACS Omega 11, 48111 (2026), nonlinear ellipse
  rotation, electronic response, thermal contributions excluded), used at 1550 nm (the measured n2 falls with
  wavelength from 343 to 1028 nm; no 1550 nm value in that paper), converted with
  ``chi3 = (4/3) c eps0 n0^2 n2`` at the pump index (`wakis.nonlinear.n2_to_chi3`).

Conventions: real field ``E_x(z, t) = Re[sum_q a_q(z) exp(+i q dw t)]`` (Wakis exp(+i w t)), so a forward wave is
``a_q ~ exp(-i k_q z)``. Polarization ``P = eps0 chi3 E^3`` (isotropic medium, one linear polarization: only
``chi3_xxxx`` enters). Its phasor at ``q`` is ``eps0 p_q`` with, for the processes of this tutorial,

* idler ``2 f_p - f_s``: ``p_5 = (3/4) chi3 a_4^2 conj(a_3)`` (3 orderings of (p, p, s*), times 1/8 from three
  half-amplitudes, times 2 for Re),
* lower sideband ``2 f_s - f_p``: ``p_2 = (3/4) chi3 a_3^2 conj(a_4)``,
* third harmonic: ``p_12 = (1/4) chi3 a_4^3`` (one ordering),
* SPM / XPM: ``(3/4) chi3 |a_4|^2 a_4`` and ``(6/4) chi3 |a_3|^2 a_4``.

The general projection :func:`polarization_phasors` (``chi3 e(t)^3`` sampled over one ``1 / df`` period and
Fourier-projected) contains all of these factors without writing any of them down; the explicit formulas are
used to audit it.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.constants import c, epsilon_0, mu_0

from wakis.chi2 import fit_axis_wavenumber_rad_per_m
from wakis.dispersive import Lorentz, dispersive_lib
from wakis.nonlinear import n2_to_chi3

# ---------------------------------------------------------------------------------------------------
# Material and tone plan
# ---------------------------------------------------------------------------------------------------
MATERIAL_NAME = "fused silica"  # Malitson, JOSA 55, 1205 (1965)
LAMBDA_P_M = 1.55e-6  # pump vacuum wavelength [m]
F_P_HZ = c / LAMBDA_P_M
N_COMB = 4  # f_p = N_COMB * df
DF_HZ = F_P_HZ / N_COMB
Q_P, Q_S, Q_I, Q_L, Q_THG = (
    4,
    3,
    5,
    2,
    12,
)  # pump, signal, idler 2p-s, lower sideband 2s-p, 3 f_p
Q_MAX = 15  # highest comb line recorded and carried by the coupled-amplitude reference
N2_M2_W = 1.9e-20  # Moyses et al. 2026, fused silica at 1028 nm
N2_M2_W_514 = 2.3e-20  # same paper, 514 nm
N2_M2_W_343 = 2.7e-20  # same paper, 343 nm
N2_REL_UNC = 0.3 / 1.9  # quoted 1-sigma of the 1028 nm value
# Time step: the coupled Yee + Lorentz ADE with eps_inf = 1 and the 68 nm Malitson pole is von Neumann stable
# (DispersiveMaterial.is_stable) only for dt <~ T_p / 105 at 20-40 cpw, so dt = T_p / 120 for cpw <= 40, and
# T_p / (3 cpw) above (1D Courant number c dt / dz <= 0.48 at every resolution).
STEPS_PER_PERIOD = 120


def silica():
    """Library ``DispersiveMaterial`` of fused silica (Malitson 1965, three lossless Lorentz poles)."""
    return dispersive_lib[MATERIAL_NAME]


def index(f_hz):
    """Continuum refractive index of fused silica at ``f_hz`` [Hz]."""
    return float(np.sqrt(np.real(silica().epsilon(float(f_hz)))))


def chi3_m2_V2(n2_m2_W=N2_M2_W):
    """``chi3_xxxx`` [m^2/V^2] from ``n2`` with the pump index (factor 3/4)."""
    return float(n2_to_chi3(n2_m2_W, n0=index(F_P_HZ)))


def field_from_intensity(i_w_m2, q):
    """Phasor amplitude [V/m] of a plane wave of intensity ``i_w_m2`` [W/m^2] at comb line ``q``."""
    return float(np.sqrt(2.0 * i_w_m2 / (c * epsilon_0 * index(q * DF_HZ))))


def intensity(a_v_m, q):
    """Cycle-averaged intensity [W/m^2] of a phasor ``a`` at comb line ``q`` (continuum index)."""
    return 0.5 * c * epsilon_0 * index(q * DF_HZ) * np.abs(a_v_m) ** 2


# ---------------------------------------------------------------------------------------------------
# Lattice (FIT + ADE) and continuum dispersion
# ---------------------------------------------------------------------------------------------------
def default_steps_per_period(cpw):
    """``max(STEPS_PER_PERIOD, 3 cpw)`` steps per pump period."""
    return max(STEPS_PER_PERIOD, 3 * int(cpw))


def grid_steps(cpw, steps_per_period=None):
    """``(dz, dt)`` [m, s] for ``cpw`` cells per pump wavelength in silica and ``steps_per_period`` steps per
    pump period (default :func:`default_steps_per_period`)."""
    spp = (
        default_steps_per_period(cpw)
        if steps_per_period is None
        else int(steps_per_period)
    )
    dz = LAMBDA_P_M / (index(F_P_HZ) * float(cpw))
    dt = 1.0 / (F_P_HZ * spp)
    return dz, dt


def lattice_eps(q, dt):
    """Relative permittivity of the time-discrete Lorentz ADE at comb line ``q``."""
    return float(np.real(silica().epsilon_discrete(q * DF_HZ, dt)))


def lattice_k(q, dz, dt):
    """Exact 1D leapfrog wavenumber [rad/m] at comb line ``q`` (NaN above the lattice cut-off)."""
    try:
        return float(
            fit_axis_wavenumber_rad_per_m(
                2 * np.pi * q * DF_HZ, lattice_eps(q, dt), dt, dz
            )
        )
    except ValueError:
        return float("nan")


def continuum_k(q):
    """Continuum wavenumber [rad/m] at comb line ``q``."""
    return 2 * np.pi * q * DF_HZ * index(q * DF_HZ) / c


def lattice_coupling(q, dz, dt):
    """Lattice coupling ``tan(k dz / 2) / (eps_d dz)`` [rad/m] (``dk / d eps``; continuum ``w / (2 n c)``)."""
    k = lattice_k(q, dz, dt)
    return float(np.tan(0.5 * k * dz) / (lattice_eps(q, dt) * dz))


def continuum_coupling(q):
    """Continuum coupling ``w / (2 n c)`` [rad/m]."""
    return 2 * np.pi * q * DF_HZ / (2.0 * index(q * DF_HZ) * c)


def lattice_group_velocity(q, dz, dt):
    """Group velocity ``dw/dk`` [m/s] of the lattice at comb line ``q`` (central difference)."""
    h = 1e-4
    kp, km = lattice_k(q * (1 + h), dz, dt), lattice_k(q * (1 - h), dz, dt)
    return float(2 * np.pi * 2 * h * q * DF_HZ / (kp - km))


def mismatches(cpw=None, steps_per_period=None):
    """Phase mismatches [rad/m] ``dk_idler = 2 k_p - k_s - k_i``, ``dk_low = 2 k_s - k_p - k_l``,
    ``dk_thg = 3 k_p - k_3`` on the lattice (``cpw`` given) or in the continuum (``cpw=None``)."""
    if cpw is None:
        k = continuum_k
    else:
        dz, dt = grid_steps(cpw, steps_per_period)

        def k(q):
            return lattice_k(q, dz, dt)

    return {
        "dk_idler": 2 * k(Q_P) - k(Q_S) - k(Q_I),
        "dk_low": 2 * k(Q_S) - k(Q_P) - k(Q_L),
        "dk_thg": 3 * k(Q_P) - k(Q_THG),
    }


# ---------------------------------------------------------------------------------------------------
# Undepleted analytic results (continuum SVEA) for the write-up and tests
# ---------------------------------------------------------------------------------------------------
def sinc_length(dk, z):
    """``|sin(dk z / 2) / (dk / 2)|`` [m] (= ``z`` at ``dk = 0``)."""
    z = np.asarray(z, dtype=float)
    return np.abs(z * np.sinc(dk * z / (2 * np.pi)))


def idler_svea(a_p, a_s, z, chi3=None, dk=None):
    """Undepleted, unphase-modulated idler amplitude ``|a_i(z)|`` [V/m] (continuum SVEA)::

    |a_i| = (w_i / (2 n_i c)) (3/4) chi3 |a_p|^2 |a_s| |sin(dk z/2) / (dk/2)|
    """
    chi3 = chi3_m2_V2() if chi3 is None else chi3
    dk = mismatches()["dk_idler"] if dk is None else dk
    return (
        continuum_coupling(Q_I)
        * 0.75
        * chi3
        * abs(a_p) ** 2
        * abs(a_s)
        * sinc_length(dk, z)
    )


def thg_svea(a_p, z, chi3=None, dk=None):
    """Undepleted ``|a_3(z)|`` [V/m] = ``(3 w / (2 n_3 c)) (1/4) chi3 |a_p|^3 |sin(dk z/2)/(dk/2)|``."""
    chi3 = chi3_m2_V2() if chi3 is None else chi3
    dk = mismatches()["dk_thg"] if dk is None else dk
    return continuum_coupling(Q_THG) * 0.25 * chi3 * abs(a_p) ** 3 * sinc_length(dk, z)


def idler_power_ratio_svea(i_p, i_s, z, n2=N2_M2_W, dk=None):
    """Idler-to-signal intensity ratio ``I_i(z) / I_s(0)`` (continuum SVEA) from :func:`idler_svea`.

    Up to index ratios of order 1 % this is ``(k_i n2 I_p L_eff)^2`` with ``L_eff = |sin(dk z/2)/(dk/2)|``,
    the plane-wave form of the fibre result ``(gamma P_p L_eff)^2``, ``gamma = n2 w / (c A_eff)``.
    """
    a_p = field_from_intensity(i_p, Q_P)
    a_s = field_from_intensity(i_s, Q_S)
    chi3 = chi3_m2_V2(n2)
    a_i = idler_svea(a_p, a_s, z, chi3=chi3, dk=dk)
    return intensity(a_i, Q_I) / i_s


# ---------------------------------------------------------------------------------------------------
# Nonlinear polarization of the comb
# ---------------------------------------------------------------------------------------------------
def polarization_phasors(a, chi3, n_t=128, q_max=Q_MAX):
    """Phasors ``p_q`` (``P_NL = eps0 Re sum p_q exp(i q dw t)``) of ``chi3 e^3`` for comb amplitudes ``a``.

    Parameters
    ----------
    a : complex ndarray, shape (q_max + 1, ...)
        ``a[q]`` [V/m] for ``q = 0..q_max`` (``a[0]`` ignored); trailing axes are independent points.
    chi3 : float
        [m^2/V^2].
    n_t : int
        Samples per ``1 / df`` period (> 6 q_max, no aliasing of the cubic).

    Returns
    -------
    complex ndarray, same shape as ``a``: ``p[q]`` [V/m] (``p[0] = 0``).
    """
    a = np.asarray(a, dtype=complex)
    spec = np.zeros((n_t,) + a.shape[1:], dtype=complex)
    spec[1 : q_max + 1] = 0.5 * a[1 : q_max + 1] * n_t
    spec[n_t - q_max :] = np.conj(spec[q_max:0:-1])
    e = np.real(np.fft.ifft(spec, axis=0))
    pt = chi3 * e**3
    P = np.fft.fft(pt, axis=0) * (2.0 / n_t)
    out = np.zeros_like(a)
    out[1 : q_max + 1] = P[1 : q_max + 1]
    return out


def explicit_drivers(a, chi3):
    """Explicit textbook phasors [V/m] of the three generated lines (audit of the degeneracy factors)."""
    return {
        Q_I: 0.75 * chi3 * a[Q_P] ** 2 * np.conj(a[Q_S]),
        Q_L: 0.75 * chi3 * a[Q_S] ** 2 * np.conj(a[Q_P]),
        Q_THG: 0.25 * chi3 * a[Q_P] ** 3,
    }


# ---------------------------------------------------------------------------------------------------
# Lattice Green's function of the 1D leapfrog line (forward + backward sums), driven by measured p_j
# ---------------------------------------------------------------------------------------------------
def lattice_green_response(p, k, coupling, dz, extend=True):
    """Field ``a_m = -i coupling * dz * sum_j p_j exp(-i k |m - j| dz)`` [V/m] driven by ``p_j`` on nodes ``j``.

    The exact steady-state response of the 1D Yee + ADE line to a polarization phasor ``eps0 p_j`` on each node
    (Tutorial 3.2's SHG lattice sum, written for an arbitrary drive profile), assuming the generated line sees
    the same medium on both sides of the driven region. Evaluated in O(N) with running sums.

    With ``extend`` the drive is continued beyond the last node ``J`` as the plane wave
    ``p_J exp(-i K (j - J) dz)`` (``K`` from the phase step of the last two nodes) and the backward sum over that
    tail is Abel-summed, as in Tutorial 3.2: the crystal continues past the analysed region, and cutting the
    drive there would remove the backward bound wave (``~dk / (k + K)`` of the forward wave: 2.5 % for the third
    harmonic at 20 cpw) at every node.
    """
    p = np.asarray(p, dtype=complex)
    n = len(p)
    ph = np.exp(-1j * k * dz)
    fwd = np.zeros(n, dtype=complex)
    bwd = np.zeros(n, dtype=complex)
    acc = 0.0 + 0.0j
    for m in range(n):  # O(N) recursion, N <= 1e5 nodes
        acc = acc * ph + p[m]
        fwd[m] = acc
    acc = 0.0 + 0.0j
    if extend and n >= 2 and abs(p[-2]) > 0:
        step = p[-1] / p[-2]
        step /= abs(step)  # exp(-i K dz)
        rho = step * ph
        acc = p[-1] * rho / (1.0 - rho)  # Abel sum of the tail, seen from node J
    bwd[-1] = acc
    for m in range(n - 2, -1, -1):
        acc = (acc + p[m + 1]) * ph
        bwd[m] = acc
    return -1j * coupling * dz * (fwd + bwd)


# ---------------------------------------------------------------------------------------------------
# Coupled-amplitude reference (independent of the FIT run except for its input amplitudes)
# ---------------------------------------------------------------------------------------------------
def coupled_amplitudes(a0, z_out, chi3, k, coupling, h_max=None, n_t=128):
    """Integrate the forward coupled-amplitude equations of the whole comb (SVEA, all chi3 products).

    ``d b_q / dz = -i K_q p_q(z) exp(+i k_q z)`` with ``a_q = b_q exp(-i k_q z)`` and ``p_q`` the projection of
    ``chi3 e^3`` (:func:`polarization_phasors`): SPM, XPM, FWM cascades and THG at once, on the dispersion
    ``k_q`` and couplings ``K_q`` supplied (lattice or continuum). RK4 in the interaction picture.

    Parameters
    ----------
    a0 : complex ndarray (Q_MAX + 1,)
        Input amplitudes [V/m] at ``z = 0``.
    z_out : ndarray
        Increasing output positions [m] (>= 0).
    k, coupling : ndarray (Q_MAX + 1,)
        Wavenumbers [rad/m] and couplings [rad/m] per line; NaN lines (above cut-off) are frozen at zero.

    Returns
    -------
    complex ndarray (len(z_out), Q_MAX + 1) of ``a_q(z)``.
    """
    k = np.nan_to_num(np.asarray(k, dtype=float))
    kap = np.nan_to_num(np.asarray(coupling, dtype=float))
    valid = (k > 0) & (kap > 0)
    k = np.where(valid, k, 0.0)
    kap = np.where(valid, kap, 0.0)
    if h_max is None:
        # the fastest phase in the integrand is the largest mismatch, |3 k_p - k_3| ~ 2e5 rad/m
        h_max = 0.05 / max(abs(3 * k[Q_P] - k[Q_THG]), 1.0)
    b = np.asarray(a0, dtype=complex).copy()
    out = np.zeros((len(z_out), len(b)), dtype=complex)

    def rhs(z, bb):
        a = bb * np.exp(-1j * k * z)
        p = polarization_phasors(a, chi3, n_t=n_t, q_max=len(bb) - 1)
        return -1j * kap * p * np.exp(1j * k * z)

    z = 0.0
    for i, zo in enumerate(z_out):
        while z < zo - 1e-15:
            h = min(h_max, zo - z)
            k1 = rhs(z, b)
            k2 = rhs(z + 0.5 * h, b + 0.5 * h * k1)
            k3 = rhs(z + 0.5 * h, b + 0.5 * h * k2)
            k4 = rhs(z + h, b + h * k3)
            b = b + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            z += h
        out[i] = b * np.exp(-1j * k * z)
    return out


# ---------------------------------------------------------------------------------------------------
# FIT run
# ---------------------------------------------------------------------------------------------------
def layout(cpw, length_m, n_avg_df=4, steps_per_period=None):
    """Grid / time-window plan of :func:`run_fit` (no allocation).

    The lock-in window (``n_avg_df`` periods of ``1 / df``) starts after the slowest comb line's front and the
    source ramp have passed the deepest analysed node, and ends before the exit-face reflection of the fastest
    line returns to it.
    """
    spp = (
        default_steps_per_period(cpw)
        if steps_per_period is None
        else int(steps_per_period)
    )
    dz, dt = grid_steps(cpw, spp)
    qs = [q for q in range(1, Q_MAX + 1) if np.isfinite(lattice_k(q, dz, dt))]
    vg = [lattice_group_velocity(q, dz, dt) for q in qs if q <= Q_THG]
    vp = [2 * np.pi * q * DF_HZ / lattice_k(q, dz, dt) for q in qs]
    v_slow, v_fast = min(vg + vp), max(vg + vp)
    ramp_s = (
        4.0 / DF_HZ
    )  # sin^2 ramp: its spectral tails must not leak onto the weak q = 1, 2 lines
    t_arr = length_m / v_slow + 2.0 * ramp_s
    spdf = N_COMB * spp  # steps per 1/df period (integer)
    n_start = int(np.ceil(t_arr * DF_HZ)) + 1  # in 1/df periods
    n_tot = n_start + int(n_avg_df)
    t_end = n_tot / DF_HZ
    n_cryst = int(np.ceil(0.5 * (length_m + v_fast * t_end) / dz)) + 30
    l_cryst = n_cryst * dz
    assert t_end < (2.0 * l_cryst - length_m) / v_fast
    n_pre, n_post = 30, 24
    n_z = n_pre + n_cryst + n_post
    return {
        "dz_m": dz,
        "dt_s": dt,
        "n_z": n_z,
        "n_pre": n_pre,
        "n_cryst": n_cryst,
        "n_post": n_post,
        "n_steps": n_tot * spdf,
        "n_win": int(n_avg_df) * spdf,
        "steps_per_df_period": spdf,
        "steps_per_period": spp,
        "ramp_s": ramp_s,
        "m_max": int(np.floor(length_m / dz)),
        "q_valid": qs,
    }


def preflight_run(cpw, length_m, machine="n2-standard-4", **kw):
    """`wakis.estimate` + `preflight` for one run; returns the Estimate (raises if it does not fit)."""
    from wakis.estimate import estimate, preflight

    lay = layout(cpw, length_m, **kw)
    est = estimate(
        (1, 1, lay["n_z"]),
        steps=lay["n_steps"],
        cpml=True,
        dispersive_edges=lay["n_cryst"],
        n_poles=3,
        nonlinear_edges=lay["n_cryst"],
    )
    preflight(est, machine)
    return est, lay


def run_fit(
    cpw=20,
    length_m=0.5e-3,
    e_p_V_m=3.0e8,
    e_s_V_m=1.5e8,
    chi3=None,
    degeneracy_factor=1.0,
    n_avg_df=4,
    steps_per_period=None,
    max_profile_points=1500,
    store_full=False,
):
    """Drive pump + signal CW plane waves into a semi-infinite fused-silica crystal and lock in on ``q df``.

    Parameters
    ----------
    cpw : int
        Cells per pump wavelength in silica (the third harmonic has ``cpw / 3``).
    length_m : float
        Depth of the analysed region [m].
    e_p_V_m, e_s_V_m : float
        Pump and signal amplitudes [V/m] launched by the current sheet (in the linear entry medium).
    chi3 : float, optional
        ``chi3_xxxx`` [m^2/V^2] (default from ``N2_M2_W``); ``0`` for the linear control.
    degeneracy_factor : float
        Multiplier on chi3 inside the FIT update only (mutation: 4/3 = "drop the 3/4").
    n_avg_df : int
        Lock-in window in periods of ``1 / df`` (>= 2, Hann weighted).
    steps_per_period : int, optional
        Steps per pump period (default :func:`default_steps_per_period`; doubling it halves dt).
    store_full : bool
        Keep the full-resolution complex profiles (for tests and the analysis); otherwise they are decimated.

    Returns
    -------
    dict (JSON-serialisable unless ``store_full``) with inputs, layout, lattice numbers, lock-in profiles.
    """
    import wakis
    from wakis.nonlinear import KerrMaterial
    from wakis.sources import CurrentSource, CustomSource

    t0 = time.perf_counter()
    chi3 = chi3_m2_V2() if chi3 is None else float(chi3)
    lay = layout(cpw, length_m, n_avg_df, steps_per_period)
    dz, dt = lay["dz_m"], lay["dt_s"]
    n_z, n_pre, n_cryst = lay["n_z"], lay["n_pre"], lay["n_cryst"]
    lib = silica()
    poles = [Lorentz(p.delta_eps, p.omega_0, p.gamma) for p in lib.poles]
    mat = KerrMaterial(
        eps_inf=lib.eps_inf,
        chi3=chi3,
        poles=poles,
        method="newton",
        degeneracy_factor=degeneracy_factor,
    )
    eps_bg = lattice_eps(
        Q_P, dt
    )  # entry medium index-matched to silica at the pump (lattice)
    z_min = (-n_pre + 0.5) * dz
    z_max = z_min + n_z * dz
    l_cryst = n_cryst * dz
    grid = wakis.GridFIT3D(
        -0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_min, z_max, 2, 2, n_z + 1, verbose=0
    )
    solver = wakis.SolverFIT3D(
        grid,
        dt=dt,
        bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"],
        n_pml=12,
        bg=[eps_bg, 1.0, 0.0],
        verbose=0,
    )
    solver.add_nonlinear_material(
        mat, center=(0.0, 0.0, 0.5 * l_cryst), size=(2.0e-6, 2.0e-6, l_cryst)
    )
    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps_bg))
    w_p, w_s = 2 * np.pi * Q_P * DF_HZ, 2 * np.pi * Q_S * DF_HZ
    ramp = lay["ramp_s"]

    def waveform(t):
        r = np.sin(0.5 * np.pi * np.clip(t / ramp, 0.0, 1.0)) ** 2
        return r * (e_p_V_m * np.sin(w_p * t) + e_s_V_m * np.sin(w_s * t))

    sheet = CurrentSource(
        CustomSource(waveform),
        component="x",
        center=(0.0, 0.0, -15 * dz),
        size=(1.0e-6, 1.0e-6, 0.0),
        amplitude=2.0 / z_wave,
    )
    ks = np.arange(n_z, dtype=int)
    idx = ks * solver.Nx * solver.Ny
    q = np.arange(Q_MAX + 1)
    n_win, n_steps = lay["n_win"], lay["n_steps"]
    n_0 = n_steps - n_win
    acc = np.zeros((Q_MAX + 1, n_z), dtype=complex)
    dw = 2 * np.pi * DF_HZ
    for n in range(n_steps):
        sheet.update(solver, n * dt)
        solver.one_step()
        if n >= n_0:
            t_e = (n + 1) * dt
            w_hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * (n - n_0) / n_win))
            acc += (w_hann * np.exp(-1j * q * dw * t_e))[:, None] * np.asarray(
                solver.E.array[idx]
            )[None, :]
    # periodic Hann window over n_avg_df >= 2 periods of 1/df: zero response at the other comb lines (2+ bins
    # away), and a 1/q^3 instead of 1/q leakage of the slow, non-periodic field that the lossless 9.9 um
    # Malitson pole keeps ringing inside the crystal after the switch-on (measured: 3e-3 of the idler with a
    # 2-period rectangular window, see the Limits section)
    a_all = 2.0 * acc / (0.5 * n_win)
    a_all[0] *= 0.5
    m = np.arange(n_cryst)
    a = a_all[:, n_pre + m]  # crystal nodes, z_m = (m + 1/2) dz
    k_lat = np.array([lattice_k(qq, dz, dt) if qq > 0 else 0.0 for qq in q])
    kap_lat = np.array(
        [
            lattice_coupling(qq, dz, dt)
            if qq > 0 and np.isfinite(k_lat[qq])
            else np.nan
            for qq in q
        ]
    )
    res = {
        "inputs": {
            "cpw": int(cpw),
            "length_m": float(length_m),
            "e_p_V_m": float(e_p_V_m),
            "e_s_V_m": float(e_s_V_m),
            "chi3_m2_V2": chi3,
            "degeneracy_factor": float(degeneracy_factor),
            "n_avg_df": int(n_avg_df),
            "steps_per_period": int(lay["steps_per_period"]),
        },
        "layout": {
            k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
            for k, v in lay.items()
        },
        "lattice_k_rad_m": np.nan_to_num(k_lat, nan=-1.0).tolist(),
        "lattice_coupling_rad_m": np.nan_to_num(kap_lat, nan=-1.0).tolist(),
        "eps_bg": eps_bg,
        "wall_time_s": float(time.perf_counter() - t0),
    }
    if store_full:
        res["_a"] = a
    m_keep = min(n_cryst, lay["m_max"] + 1)
    stride = max(1, int(np.ceil(m_keep / max_profile_points)))
    sel = slice(0, m_keep, stride)
    res["profile"] = {
        "z_m": ((m[sel] + 0.5) * dz).tolist(),
        "re": a[:, sel].real.tolist(),
        "im": a[:, sel].imag.tolist(),
    }
    res["metrics"] = analyse(a, res)
    return res


# ---------------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------------
def analyse(a, res, chi3_ref=None):
    """Compare the lock-in profiles ``a[q, m]`` with the lattice Green prediction and the coupled amplitudes.

    ``chi3_ref`` is the susceptibility of the references (default: the run's nominal chi3, so that the
    degeneracy mutation of the FIT update is *not* followed by the references).
    """
    inp, lay = res["inputs"], res["layout"]
    chi3 = inp["chi3_m2_V2"] if chi3_ref is None else chi3_ref
    dz = lay["dz_m"]
    m_max = min(lay["m_max"], a.shape[1] - 1)
    k_lat = np.asarray(res["lattice_k_rad_m"])
    kap = np.asarray(res["lattice_coupling_rad_m"])
    z = (np.arange(a.shape[1]) + 0.5) * dz
    sl = slice(0, m_max + 1)
    # drive only the steady-state nodes (beyond m_max the lock-in sees the switch-on transient)
    p_full = polarization_phasors(a[:, sl], chi3)
    p_expl = explicit_drivers(a[:, sl], chi3)
    out = {"m_max": int(m_max), "z_max_m": float(z[m_max])}
    pred = {}
    for name, qq in (("idler", Q_I), ("low", Q_L), ("thg", Q_THG)):
        green_full = lattice_green_response(p_full[qq], k_lat[qq], kap[qq], dz)
        green_expl = lattice_green_response(p_expl[qq], k_lat[qq], kap[qq], dz)
        pred[name] = green_full
        amp = np.abs(a[qq, sl])
        ref = np.abs(green_full)
        big = ref > 0.2 * ref.max() if ref.max() > 0 else np.zeros_like(ref, bool)
        out[name] = {
            "q": qq,
            "abs_end_V_m": float(amp[-1]),
            "abs_max_V_m": float(amp.max()),
            "green_abs_end_V_m": float(ref[-1]),
            "rel_err_green_max": float(np.max(np.abs(amp[big] - ref[big]) / ref[big]))
            if big.any()
            else None,
            "rel_err_green_end": float(abs(amp[-1] - ref[-1]) / ref[-1])
            if ref[-1] > 0
            else None,
            "rel_err_green_norm_max": float(np.max(np.abs(amp - ref)) / ref.max())
            if ref.max() > 0
            else None,
            "rel_diff_explicit_vs_full_end": float(
                abs(abs(green_expl[-1]) - ref[-1]) / ref[-1]
            )
            if ref[-1] > 0
            else None,
        }
    # coupled-amplitude reference from the measured input comb at the first crystal node
    z_ca = z[sl][:: max(1, (m_max + 1) // 400)]
    ca = coupled_amplitudes(a[:, 0], z_ca - z[0], chi3, k_lat, kap)
    for name, qq in (("idler", Q_I), ("low", Q_L), ("thg", Q_THG)):
        fit_s = np.abs(a[qq, sl][:: max(1, (m_max + 1) // 400)])
        ref = np.abs(ca[:, qq])
        big = ref > 0.2 * ref.max() if ref.max() > 0 else np.zeros_like(ref, bool)
        out[name]["rel_err_coupled_max"] = (
            float(np.max(np.abs(fit_s[big] - ref[big]) / ref[big]))
            if big.any()
            else None
        )
        out[name]["rel_err_coupled_norm_max"] = (
            float(np.max(np.abs(fit_s - ref)) / ref.max()) if ref.max() > 0 else None
        )
        out[name]["coupled_abs_end_V_m"] = float(ref[-1])
    out["pump_abs_mean_V_m"] = float(np.mean(np.abs(a[Q_P, sl])))
    out["signal_abs_mean_V_m"] = float(np.mean(np.abs(a[Q_S, sl])))
    out["pump_ripple"] = float(
        np.max(np.abs(a[Q_P, sl])) / np.min(np.abs(a[Q_P, sl])) - 1.0
    )
    out["lattice_mismatch_rad_m"] = {
        "dk_idler": float(2 * k_lat[Q_P] - k_lat[Q_S] - k_lat[Q_I]),
        "dk_low": float(2 * k_lat[Q_S] - k_lat[Q_P] - k_lat[Q_L]),
        "dk_thg": float(3 * k_lat[Q_P] - k_lat[Q_THG]),
    }
    out["continuum_mismatch_rad_m"] = {k: float(v) for k, v in mismatches().items()}
    # Kerr phase of the pump vs the linear lattice phase (SPM + XPM): slope of unwrapped phase
    ph = np.unwrap(np.angle(a[Q_P, sl]))
    slope = np.polyfit(z[sl], ph, 1)[0]
    out["pump_k_measured_rad_m"] = float(-slope)
    out["pump_k_shift_rad_m"] = float(-slope - k_lat[Q_P])
    out["pump_k_shift_theory_rad_m"] = float(
        kap[Q_P]
        * chi3
        * (0.75 * out["pump_abs_mean_V_m"] ** 2 + 1.5 * out["signal_abs_mean_V_m"] ** 2)
    )
    out["coupled_z_m"] = z_ca.tolist()
    out["coupled_abs"] = {
        name: np.abs(ca[:, qq]).tolist()
        for name, qq in (("idler", Q_I), ("low", Q_L), ("thg", Q_THG))
    }
    stride = max(1, int(np.ceil((m_max + 1) / 1500)))
    out["green_abs"] = {name: np.abs(v[::stride]).tolist() for name, v in pred.items()}
    return out


def profile_arrays(res):
    """``z [m], a [q, m] (complex)`` from a stored result."""
    p = res["profile"]
    return np.asarray(p["z_m"]), np.asarray(p["re"]) + 1j * np.asarray(p["im"])


def power_law_slope(x, y):
    """Least-squares slope of ``log y`` vs ``log x``."""
    return float(
        np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)[0]
    )
