# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Shared model for Tutorial 3.5 (quasi-phase-matched SHG in periodically poled lithium niobate).

Used by the notebook (``qpm_shg.py``), the Batch sweeps (``run_sweeps.py``) and the test
``tests/test_tut_03_05_qpm_shg.py``, so that every number in the tutorial comes from one code path.

Physics set-up (1D, normal incidence along ``z``)
--------------------------------------------------
* Fundamental 1064 nm, second harmonic 532 nm, both polarised along the crystal c axis, which is
  placed along the grid ``x`` axis (type-0, ``e + e -> e``). Only ``d33`` acts for this
  polarisation, so the grid tensor keeps ``chi2_xxx = 2 d33`` only.
* Congruent LiNbO3 extraordinary index: Zelmon, Small & Jundt, JOSA B 14, 3319 (1997),
  doi:10.1364/JOSAB.14.003319 (refractiveindex.info entry ``LiNbO3/Zelmon-e``, 21 C, 0.4-5 um).
* ``d33 = 25.2 pm/V`` at 1064 nm: Shoji et al., JOSA B 14, 2268 (1997), doi:10.1364/JOSAB.14.002268.
* The time-domain solver needs a pole model of n(omega). A Sellmeier term ``B l^2/(l^2 - C)`` is
  exactly a lossless Lorentz pole (``delta_eps = B``, ``omega0 = 2 pi c / sqrt(C)``), so Zelmon's
  three-term law is integrated as three ADE poles with ``eps_inf = 1``: no fit, and the only
  difference from the Sellmeier law is the O(dt^2) time discretisation of the ADE.
* The SH is read with a lock-in on every node of one ``(x, y)`` column and compared with the exact
  1D lattice Green's-function sum (``wakis.chi2.shg_lattice_green_sum_m`` generalised to a
  per-edge poling sign ``s_j`` read back from the solver's octant tables).
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import brentq

import wakis
from wakis.chi2 import (
    Chi2Material,
    PeriodicPoling,
    fit_axis_wavenumber_rad_per_m,
    qpm_fourier_coefficient,
    shg_coupling_per_V,
    shg_discrete_couplings_per_V,
)
from wakis.dispersive import Lorentz
from wakis.sources import ContinuousSource, CurrentSource

# ----------------------------------------------------------------------------------------------
# Material data (cited; see module docstring)
# ----------------------------------------------------------------------------------------------
WAVELENGTH_FUND_M = 1.064e-6
"""Fundamental vacuum wavelength [m] (Nd:YAG line)."""

ZELMON_E_CLN = ((2.9804, 0.02047), (0.5981, 0.0666), (8.9543, 416.08))
"""Zelmon 1997 congruent LiNbO3 n_e Sellmeier terms (B_i, C_i [um^2]): n^2 - 1 = sum B l^2/(l^2 - C)."""

D33_PM_PER_V = 25.2
"""d33 of congruent LiNbO3 at 1064 nm [pm/V], Shoji et al. 1997."""


def n_e_zelmon(wavelength_m):
    """Extraordinary index of congruent LiNbO3 at 21 C (Zelmon et al. 1997) [-]."""
    lam2 = (np.asarray(wavelength_m, dtype=float) * 1e6) ** 2
    n2 = 1.0 + sum(b * lam2 / (lam2 - cc) for b, cc in ZELMON_E_CLN)
    return np.sqrt(n2)


def group_index_zelmon(wavelength_m, rel_step=1e-4):
    """Group index ``n_g = n - lambda dn/dlambda`` from Zelmon's Sellmeier (centred difference) [-]."""
    lam = np.asarray(wavelength_m, dtype=float)
    h = rel_step * lam
    dn = (n_e_zelmon(lam + h) - n_e_zelmon(lam - h)) / (2.0 * h)
    return n_e_zelmon(lam) - lam * dn


def zelmon_poles():
    """
    Zelmon's Sellmeier written as three lossless Lorentz poles (exact, no fit).

    Each term ``B l^2 / (l^2 - C)`` equals ``B w0^2 / (w0^2 - w^2)`` with ``w0 = 2 pi c / sqrt(C)``,
    so ``eps(w) = 1 + sum_i B_i w0_i^2 / (w0_i^2 - w^2)``: the ADE update of
    :class:`wakis.dispersive.Lorentz` integrates the Sellmeier law itself.

    Returns
    -------
    dict
        ``eps_inf = 1``, ``poles = [(delta_eps, omega0), ...]`` and the Sellmeier targets.
    """
    lam1 = WAVELENGTH_FUND_M
    poles = [(float(b), float(2.0 * np.pi * c / (np.sqrt(cc) * 1e-6))) for b, cc in ZELMON_E_CLN]
    return {
        "eps_inf": 1.0,
        "poles": poles,
        "n1_sellmeier": float(n_e_zelmon(lam1)),
        "n2_sellmeier": float(n_e_zelmon(0.5 * lam1)),
        "ng1_sellmeier": float(group_index_zelmon(lam1)),
        "ng2_sellmeier": float(group_index_zelmon(0.5 * lam1)),
    }




def model_eps(omega, fit):
    """Continuum permittivity of the pole model (equals Zelmon's Sellmeier) [-]."""
    w = np.asarray(omega, dtype=float)
    return fit["eps_inf"] + sum(de * w0**2 / (w0**2 - w**2) for de, w0 in fit["poles"])


def continuum_coherence(wavelength_fund_m=WAVELENGTH_FUND_M):
    """Sellmeier ``Delta k``, ``L_c`` and first-order period ``Lambda`` (continuum, Zelmon) [SI]."""
    lam1 = float(wavelength_fund_m)
    n1, n2 = float(n_e_zelmon(lam1)), float(n_e_zelmon(0.5 * lam1))
    dk = 4.0 * np.pi * (n2 - n1) / lam1
    return {"n1": n1, "n2": n2, "dk": dk, "Lc": np.pi / dk, "period_m1": 2.0 * np.pi / dk}


# ----------------------------------------------------------------------------------------------
# Grid design
# ----------------------------------------------------------------------------------------------
def grid_design(cpw=20, courant=0.95, wavelength_fund_m=WAVELENGTH_FUND_M, fit=None):
    """
    Choose ``dz``, ``dt`` and the discrete wavenumbers for ``cpw`` cells per SH wavelength in LN.

    ``dt`` is an integer fraction of the fundamental period (clean lock-in) with
    ``c dt <= courant * dz``.
    """
    fit = zelmon_poles() if fit is None else fit
    lam1 = float(wavelength_fund_m)
    f0 = c / lam1
    omega = 2.0 * np.pi * f0
    dz = (0.5 * lam1 / fit["n2_sellmeier"]) / float(cpw)
    mat = make_material(fit, poling=None)
    dx = 1.0e-6 / 3.0  # transverse spacing of the 4 x 4 node periodic column
    steps_per_period = int(np.ceil(c / (f0 * courant * dz)))
    # The ADE of the far-UV Sellmeier pole (eps_inf = 1) limits dt more than the CFL condition:
    # shorten dt until KerrMaterial.is_stable accepts it.
    while True:
        dt = 1.0 / (f0 * steps_per_period)
        vac_courant = c * dt * np.sqrt(1.0 / dz**2 + 2.0 / dx**2)
        if vac_courant < 1.0 and mat.is_stable(dt, courant=vac_courant):
            break
        steps_per_period += 1
    eps1 = float(np.real(mat.epsilon_discrete(f0, dt)))
    eps2 = float(np.real(mat.epsilon_discrete(2.0 * f0, dt)))
    k1 = fit_axis_wavenumber_rad_per_m(omega, eps1, dt, dz)
    k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps2, dt, dz)
    eps1_c = model_eps(omega, fit)
    eps2_c = model_eps(2.0 * omega, fit)
    k1_c = omega * np.sqrt(eps1_c) / c
    k2_c = 2.0 * omega * np.sqrt(eps2_c) / c
    return {
        "cpw": float(cpw),
        "f0": f0,
        "omega": omega,
        "dz": dz,
        "dt": dt,
        "steps_per_period": steps_per_period,
        "eps1": eps1,
        "eps2": eps2,
        "k1": k1,
        "k2": k2,
        "dk": k2 - 2.0 * k1,
        "Lc": np.pi / (k2 - 2.0 * k1),
        "k1_cont": k1_c,
        "k2_cont": k2_c,
        "dk_cont": k2_c - 2.0 * k1_c,
        "Lc_cont": np.pi / (k2_c - 2.0 * k1_c),
        "fit": fit,
    }


def discrete_dk(wavelength_fund_m, design, fit):
    """Grid ``Delta k = k_2 - 2 k_1`` [rad/m] at a launched wavelength on a fixed (``dz``, ``dt``) design."""
    f = c / float(wavelength_fund_m)
    w = 2.0 * np.pi * f
    mat = make_material(fit, poling=None)
    e1 = float(np.real(mat.epsilon_discrete(f, design["dt"])))
    e2 = float(np.real(mat.epsilon_discrete(2.0 * f, design["dt"])))
    k1 = fit_axis_wavenumber_rad_per_m(w, e1, design["dt"], design["dz"])
    k2 = fit_axis_wavenumber_rad_per_m(2.0 * w, e2, design["dt"], design["dz"])
    return k2 - 2.0 * k1


def make_material(fit, poling=None, chi2_xxx=None, pole_override=None, eps_inf_override=None):
    """Chi2Material for PPLN (c axis along grid x, only chi2_xxx = 2 d33 kept)."""
    chi = np.zeros((3, 3, 3))
    chi[0, 0, 0] = 2.0 * D33_PM_PER_V * 1e-12 if chi2_xxx is None else chi2_xxx
    poles = (
        [Lorentz(delta_eps=de, omega_0=w0, gamma=0.0) for de, w0 in fit["poles"]]
        if pole_override is None
        else pole_override
    )
    return Chi2Material(
        eps_inf=fit["eps_inf"] if eps_inf_override is None else eps_inf_override,
        chi2_m_per_V=chi,
        poles=poles,
        stencil="octant",
        poling=poling,
    )


def phase_matched_material(design, chi2_xxx=None):
    """
    Hypothetical index-matched crystal: n(w) as LN but discrete ``Delta k = 0`` on this grid.

    A lossless pole at ``1.5 w`` raises eps(w) and lowers eps(2w) (it sits between the two
    frequencies), which is the only passive way to make the discrete index at 2w equal the one
    at w. ``eps_inf`` and the pole strength are solved so that ``k1`` equals the LN value and
    ``k2 = 2 k1`` on the grid.
    """
    f0, dt, dz, omega = design["f0"], design["dt"], design["dz"], design["omega"]
    w_r = 1.5 * omega
    k1_target = design["k1"]

    def ks(eps_inf, de):
        m = Chi2Material(
            eps_inf=eps_inf,
            chi2_m_per_V=_diag(1e-12),
            poles=[Lorentz(delta_eps=de, omega_0=w_r, gamma=0.0)],
            stencil="octant",
        )
        e1 = float(np.real(m.epsilon_discrete(f0, dt)))
        e2 = float(np.real(m.epsilon_discrete(2 * f0, dt)))
        return (
            fit_axis_wavenumber_rad_per_m(omega, e1, dt, dz),
            fit_axis_wavenumber_rad_per_m(2 * omega, e2, dt, dz),
            e1,
            e2,
        )

    def solve_eps_inf(de):
        return brentq(lambda ei: ks(ei, de)[0] - k1_target, 1.0, 8.0, xtol=1e-15)

    def dk_of(de):
        ei = solve_eps_inf(de)
        k1, k2, _, _ = ks(ei, de)
        return k2 - 2 * k1

    de = brentq(dk_of, 0.0, 0.2, xtol=1e-16)
    ei = solve_eps_inf(de)
    k1, k2, e1, e2 = ks(ei, de)
    pole = [Lorentz(delta_eps=de, omega_0=w_r, gamma=0.0)]
    chi = np.zeros((3, 3, 3))
    chi[0, 0, 0] = 2.0 * D33_PM_PER_V * 1e-12 if chi2_xxx is None else chi2_xxx
    mat = Chi2Material(eps_inf=ei, chi2_m_per_V=chi, poles=pole, stencil="octant")
    return mat, {"eps_inf": ei, "delta_eps": de, "omega_r": w_r, "k1": k1, "k2": k2, "eps1": e1, "eps2": e2}


def _diag(v):
    chi = np.zeros((3, 3, 3))
    chi[0, 0, 0] = v
    return chi


# ----------------------------------------------------------------------------------------------
# Lattice (discrete coupled-wave) prediction with a per-edge poling sign
# ----------------------------------------------------------------------------------------------
def lattice_prediction(s, k1, k2, dz, kappa_sh, a1, wall_weight=None):
    """
    Exact undepleted 1D lattice SH amplitude for per-edge signs ``s_j`` (crystal edges j = 0..J-1).

    ``a2_m = -i kappa_sh a1_m^2 dz [ sum_{j<=m} s_j e^{-i dk dz (m-j)} + B_m ]`` with the backward
    (bound-wave) sum ``B_m = sum_{j>m} s_j e^{-i sig (j-m)}``, ``sig = (k2 + 2 k1) dz``, Abel-summed by
    parts so only domain walls contribute beyond the first term. For a uniform ``s = 1`` this is
    ``wakis.chi2.shg_lattice_green_sum_m``. ``wall_weight(w, m)`` (array of wall edge indices ``w`` ahead
    of node ``m``) returns the fraction in [0, 1] of each wall's backward contribution that the lock-in window
    sees (it is switched on by the pump front reaching the wall); ``None`` counts every wall fully.
    """
    s = np.asarray(s, dtype=float)
    n = s.size
    dk = k2 - 2.0 * k1
    sig = (k2 + 2.0 * k1) * dz
    j = np.arange(n)
    # forward: F_m = sum_{j<=m} s_j e^{-i dk dz (m - j)} = e^{-i dk dz m} cumsum(s_j e^{+i dk dz j})
    fwd = np.exp(-1j * dk * dz * j) * np.cumsum(s * np.exp(1j * dk * dz * j))
    # backward by parts: B_m = [s_{m+1} q + sum_{j>m+1} (s_j - s_{j-1}) q^{j-m}] / (1 - q), q = e^{-i sig}
    q = np.exp(-1j * sig)
    ds = np.diff(s, prepend=s[0])  # ds[j] = s_j - s_{j-1}
    wall = np.flatnonzero(np.abs(ds) > 1e-9)
    bwd = np.zeros(n, dtype=complex)
    s_next = np.append(s[1:], 0.0)
    bwd += s_next * q
    if wall.size:
        for m in range(n):
            w = wall[wall > m + 1]
            if w.size:
                wt = 1.0 if wall_weight is None else wall_weight(w, m)
                bwd[m] += np.sum(wt * ds[w] * q ** (w - m).astype(float))
    bwd /= 1.0 - q
    return -1j * kappa_sh * a1**2 * dz * (fwd + bwd)


def edge_signs_from_solver(solver, n_pre, n_cryst):
    """
    Effective per-edge poling sign ``s_e = sum_o w2[e, o]`` of the E_x edges on column (0, 0).

    This is what the octant stencil actually multiplies ``chi2_xxx`` by (cell-averaged sign,
    fill fraction, half from each adjacent cell along z).
    """
    nx, ny = solver.Nx, solver.Ny
    s = np.zeros(n_cryst)
    for g in solver._nonlinear_groups:
        if "w2" not in g:
            continue
        idx = np.asarray(g["idx_host"])
        w2 = np.asarray(g["w2"].get() if hasattr(g["w2"], "get") else g["w2"])
        comp = idx // solver.N
        rest = idx % solver.N
        i, jj, k = rest % nx, (rest // nx) % ny, rest // (nx * ny)
        sel = (comp == 0) & (i == 0) & (jj == 0)
        kk = k[sel] - n_pre
        ok = (kk >= 0) & (kk < n_cryst)
        s[kk[ok]] = w2[sel][ok].sum(axis=1)
    return s


def edge_signs_analytic(period_m, duty, dz_m, n_edges, staircase=False, origin_m=0.0, crystal_length_m=None):
    """
    Per-edge poling sign the octant stencil uses, computed without a solver (uniform grid, crystal from z = 0).

    Cells ``[m dz, (m+1) dz]`` get the exact mean of the square wave (:meth:`PeriodicPoling.cell_average`)
    or, with ``staircase=True``, its value at the cell centre. The E edge at node ``m`` averages its two
    neighbouring cells (half volume each), with no crystal for ``z < 0`` (and for ``z > crystal_length_m``
    if given; the end face must then sit on a node).
    """
    pp = PeriodicPoling(period_m, duty=duty, axis="z", origin_m=origin_m)
    m = np.arange(n_edges)
    lo, hi = m * dz_m, (m + 1) * dz_m
    if staircase:
        s_c = pp(0.0, 0.0, 0.5 * (lo + hi))
    else:
        s_c = pp.cell_average(lo, hi)
    if crystal_length_m is not None:
        s_c = np.where(hi <= crystal_length_m + 1e-9 * dz_m, s_c, 0.0)
    s_prev = np.concatenate([[0.0], s_c[:-1]])
    return 0.5 * (s_prev + s_c)


def grating_coefficient(s_edge, dk, dz_m, length_m):
    """
    Discrete QPM Fourier factor ``|sum_{z_m <= L} s_m e^{i dk z_m}| dz / L`` [-] (``-> 2/(m pi) sin(m pi D)``).

    For a crystal of length ``L`` pass edge signs built with ``crystal_length_m=L`` in
    :func:`edge_signs_analytic`: the first and last edges then carry the half fill of the two faces
    (trapezoid rule), so the end points add no O(dz/L) bias.
    """
    s_edge = np.asarray(s_edge, dtype=float)
    z = np.arange(s_edge.size) * dz_m
    sel = z <= length_m + 1e-9 * dz_m
    return float(np.abs(np.sum(s_edge[sel] * np.exp(1j * dk * z[sel]))) * dz_m / length_m)


def square_wave_coefficient(period_m, duty, dk, length_m, origin_m=0.0):
    """
    Continuum SVEA factor ``|int_0^L s(z) e^{i dk z} dz| / L`` [-] of the exact square wave (walls exactly placed).

    Integrated domain by domain in closed form; the reference for the wall-representation study.
    """
    walls = [0.0]
    k = 0
    while True:
        for frac in (duty, 1.0):
            zw = origin_m + (k + frac) * period_m
            if zw >= length_m:
                walls.append(length_m)
                break
            walls.append(zw)
        else:
            k += 1
            continue
        break
    walls = np.asarray(walls)
    a, b = walls[:-1], walls[1:]
    signs = np.where(np.arange(a.size) % 2 == 0, 1.0, -1.0)
    if dk == 0.0:
        val = np.sum(signs * (b - a))
    else:
        val = np.sum(signs * (np.exp(1j * dk * b) - np.exp(1j * dk * a)) / (1j * dk))
    return float(abs(val) / length_m)


def sinc2_fwhm_x():
    """Half-width ``x_h`` of ``sinc^2(x) = 1/2`` (``sinc x = sin x / x``); FWHM in ``x`` is ``2 x_h``."""
    return float(brentq(lambda x: (np.sin(x) / x) ** 2 - 0.5, 1.0, 2.0, xtol=1e-15))


# ----------------------------------------------------------------------------------------------
# One FIT run
# ----------------------------------------------------------------------------------------------
def run_shg(
    cpw=20,
    n_lc=10.0,
    poling="qpm",
    order=1,
    duty=0.5,
    period_m=None,
    period_scale=1.0,
    period_source="grid",
    wavelength_fund_m=WAVELENGTH_FUND_M,
    design_wavelength_m=None,
    e_drive_V_per_m=1.0e7,
    n_avg=8,
    extra_periods=8,
    courant=0.95,
    staircase=False,
    fit=None,
    keep_profiles=True,
    probe_length_m=None,
    return_raw=False,
):
    """
    Run one 1D CW SHG simulation in a (semi-infinite within the window) PPLN crystal.

    Parameters
    ----------
    cpw : float
        Cells per SH wavelength in LN (``dz = lambda_2 / (n_2 cpw)``).
    n_lc : float
        Probe length in grid coherence lengths (the SH is read on ``0 <= z <= n_lc L_c``).
    poling : {'qpm', 'none', 'pm'}
        Periodic poling, uniform crystal, or the hypothetical index-matched crystal.
    order, duty : int, float
        QPM order m and duty cycle D.
    period_m : float or None
        Explicit poling period [m]; else ``period_scale * 2 m L_c`` with ``L_c`` from ``period_source``.
    period_source : {'grid', 'model', 'sellmeier'}
        Coherence length used for the design: discrete (what this grid sees), continuum Lorentz
        model, or Zelmon Sellmeier.
    wavelength_fund_m : float
        Fundamental wavelength actually launched [m].
    design_wavelength_m : float or None
        Wavelength the grid and period are designed for (default: ``wavelength_fund_m``). Used by
        the wavelength-tuning sweep: grid and period fixed, launched wavelength varied.
    probe_length_m : float or None
        Probe length [m]; overrides ``n_lc`` (used to fix a physical length across resolutions).
    staircase : bool
        Poling as a callable sampled at cell centres (staircased walls) instead of
        :class:`PeriodicPoling` (exact sub-cell averages).
    """
    t0 = time.perf_counter()
    lam_d = wavelength_fund_m if design_wavelength_m is None else design_wavelength_m
    fit = zelmon_poles() if fit is None else fit
    des = grid_design(cpw, courant=courant, wavelength_fund_m=lam_d, fit=fit)
    dz, dt = des["dz"], des["dt"]

    # Launched frequency (may differ from the design one in the wavelength sweep); keep dt fixed.
    f0 = c / wavelength_fund_m
    omega = 2.0 * np.pi * f0
    period_t = 1.0 / f0

    lc_design = {"grid": des["Lc"], "model": des["Lc_cont"], "sellmeier": continuum_coherence(lam_d)["Lc"]}[
        period_source
    ]

    if poling == "pm":
        mat, pm_info = phase_matched_material(des)
        mat_lin = mat
    else:
        pm_info = None
        if poling == "qpm":
            per = float(period_m) if period_m is not None else period_scale * 2.0 * order * lc_design
            if staircase:
                pp = PeriodicPoling(per, duty=duty, axis="z", origin_m=0.0)
                pol = lambda x, y, z, _pp=pp: _pp(x, y, z)  # noqa: E731  (cell-centre sampling)
            else:
                pol = PeriodicPoling(per, duty=duty, axis="z", origin_m=0.0)
        elif poling == "none":
            per, pol = None, None
        else:
            raise ValueError(f"unknown poling {poling!r}")
        mat = make_material(fit, poling=pol)
        mat_lin = mat

    eps1 = float(np.real(mat_lin.epsilon_discrete(f0, dt)))
    eps2 = float(np.real(mat_lin.epsilon_discrete(2.0 * f0, dt)))
    k1 = fit_axis_wavenumber_rad_per_m(omega, eps1, dt, dz)
    k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps2, dt, dz)
    dk = k2 - 2.0 * k1
    chi2 = float(mat.chi2_aaa_m_per_V[0])
    _, kappa_sh = shg_discrete_couplings_per_V(omega, k1, k2, chi2, dt, dz)

    # group velocities (discrete) for timing
    def vg(f):
        df = 1e-4 * f
        ep = float(np.real(mat_lin.epsilon_discrete(f + df, dt)))
        em = float(np.real(mat_lin.epsilon_discrete(f - df, dt)))
        kp = fit_axis_wavenumber_rad_per_m(2 * np.pi * (f + df), ep, dt, dz)
        km = fit_axis_wavenumber_rad_per_m(2 * np.pi * (f - df), em, dt, dz)
        return 4 * np.pi * df / (kp - km)

    vg1, vg2 = vg(f0), vg(2 * f0)
    vp1, vp2 = omega / k1, 2 * omega / k2
    v_min = min(vg1, vg2, vp1, vp2)
    v_max = max(vg1, vg2, vp1, vp2)

    lc_ref = des["Lc"]  # probe span in grid coherence lengths of the design grid
    if probe_length_m is not None:
        n_lc = float(probe_length_m) / lc_ref
    z_probe = n_lc * lc_ref
    t_arr = z_probe / v_min
    n_start = int(np.ceil(t_arr / period_t)) + int(extra_periods)
    n_tot = n_start + int(n_avg)
    t_end = n_tot * period_t
    steps_pp = period_t / dt
    n_steps = int(round(n_tot * steps_pp))
    n_win = int(round(n_avg * steps_pp))

    n_pre, n_post, n_pml = 30, 24, 12
    n_cryst = int(np.ceil(0.5 * (z_probe + v_max * t_end) / dz)) + 30
    n_z = n_pre + n_cryst + n_post
    z_min = (-n_pre) * dz
    z_max = z_min + n_z * dz
    l_cryst = n_cryst * dz

    grid = wakis.GridFIT3D(-0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_min, z_max, 4, 4, n_z + 1, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        dt=dt,
        bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"],
        n_pml=n_pml,
        bg=[eps2, 1.0, 0.0],
        verbose=0,
    )
    solver.add_nonlinear_material(mat, center=(0.0, 0.0, 0.5 * l_cryst), size=(2.0e-6, 2.0e-6, l_cryst))

    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps2))
    sheet = CurrentSource(
        ContinuousSource(frequency=f0, ramp_time=4.0 / f0),
        component="x",
        center=(0.0, 0.0, -15 * dz),
        size=(1.0e-6, 1.0e-6, 0.0),
        amplitude=2.0 * e_drive_V_per_m / z_wave,
    )

    # nodes k = n_pre + m sit at z = m dz, m = 0..n_cryst; lock-in on m in [0, m_probe]
    m_probe = int(np.floor(z_probe / dz)) + 1
    ks_ = n_pre + np.arange(m_probe + 1)
    idx = ks_ * solver.Nx * solver.Ny
    z_nodes = grid.z[ks_] - grid.z[n_pre]

    n0 = n_steps - n_win
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_win) / n_win))
    wsum = win.sum()
    c1 = np.zeros(idx.size, complex)
    c2 = np.zeros(idx.size, complex)
    for n in range(n_steps):
        sheet.update(solver, n * dt)
        solver.one_step()
        if n >= n0:
            t_e = (n + 1) * dt
            e = solver.E.array[idx]
            w = win[n - n0]
            c1 += w * e * np.exp(-1j * omega * t_e)
            c2 += w * e * np.exp(-2j * omega * t_e)
    a1 = 2.0 * c1 / wsum
    a2 = 2.0 * c2 / wsum

    # per-edge signs and the lattice prediction
    s_edge = edge_signs_from_solver(solver, n_pre, n_cryst)
    t_start = n0 * dt
    # Backward wall terms are switched on by the pump front: the source envelope r(t)^2 (sin^2 ramp of
    # ContinuousSource, squared because P ~ a1^2) reaches wall z_w after the entry delay plus z_w / vg1, and
    # its backward SH reaches node z_m after a further (z_w - z_m) / vg2. The lock-in sees the Hann-weighted
    # mean of that envelope over the window.
    t_win = (np.arange(n0, n_steps) + 1) * dt
    t_entry = 15 * dz * np.sqrt(eps2) / c
    ramp = 4.0 / f0

    def env2(tau):
        return np.sin(0.5 * np.pi * np.clip(tau / ramp, 0.0, 1.0)) ** 4

    td_grid = np.linspace(t_win[0] - 2 * ramp, t_win[-1] + 1e-30, 400)
    frac_grid = np.array([np.sum(win * env2(t_win - td)) / wsum for td in td_grid])

    def wall_weight(w, m):
        td = t_entry + w * dz / vg1 + (w - m) * dz / vg2
        return np.interp(td, td_grid, frac_grid, left=1.0, right=0.0)

    pred = lattice_prediction(s_edge, k1, k2, dz, kappa_sh, 1.0, wall_weight=wall_weight)[: idx.size] * a1**2
    pred_all = lattice_prediction(s_edge, k1, k2, dz, kappa_sh, 1.0, wall_weight=None)[: idx.size] * a1**2

    # metrics on 0.5 L_c <= z <= n_lc L_c
    sel = (z_nodes >= 0.5 * lc_ref) & (z_nodes <= n_lc * lc_ref)
    err = float(np.max(np.abs(a2[sel] - pred[sel])) / np.max(np.abs(pred[sel])))
    err_abs = float(np.max(np.abs(np.abs(a2[sel]) - np.abs(pred[sel]))) / np.max(np.abs(pred[sel])))
    # same comparison without the causal switch-on of the backward wall terms (all walls fully on)
    err_all = float(np.max(np.abs(a2[sel] - pred_all[sel])) / np.max(np.abs(pred_all[sel])))
    # continuum square-wave expectation at the probe end (SVEA, exact walls): |int_0^L s e^{i dk z} dz| / L
    # forward grating factor of the solver's own edge signs over [0, z_end], trapezoid weight 1/2 on the end edge
    # (exact for an end node inside a domain; the entrance edge already carries its half fill)
    m_e = int(np.argmin(np.abs(z_nodes - n_lc * lc_ref)))
    s_tr = s_edge[: m_e + 1].copy()
    s_tr[-1] *= 0.5
    g_fwd_edges = grating_coefficient(s_tr, dk, dz, float(z_nodes[m_e]))
    g_square = (
        square_wave_coefficient(per, duty, dk, float(z_nodes[int(np.argmin(np.abs(z_nodes - n_lc * lc_ref)))]))
        if poling == "qpm"
        else None
    )
    a1_ripple = float(np.max(np.abs(a1)) / np.min(np.abs(a1)) - 1.0)
    # normalised growth g(z) = |a2| / (kappa_sh |a1|^2 z): 1 for phase matching, 2/(m pi) sin(m pi D) for QPM
    norm = np.abs(a2) / (kappa_sh * np.abs(a1) ** 2 * np.maximum(z_nodes, dz))
    m_end = int(np.argmin(np.abs(z_nodes - n_lc * lc_ref)))
    g_end = float(norm[m_end])
    # least-squares slope of |a2|/(kappa |a1|^2) vs z over the probe range (removes ripple bias)
    y = np.abs(a2) / (kappa_sh * np.abs(a1) ** 2)
    slope = float(np.polyfit(z_nodes[sel], y[sel], 1)[0])

    # Bound-wave (backward SH) scale of one domain wall relative to the largest forward amplitude:
    # |ds| dz / |1 - e^{-i sig}| with |ds| = 2, divided by max |pred| / (kappa |a1|^2). The SVEA ignores
    # it; the causal lattice sum includes it except for the one wall whose contribution switches on
    # inside the lock-in window, so this is the error floor of the comparison.
    sig = (k2 + 2.0 * k1) * dz
    wall_scale = float(
        2.0 * dz / abs(1.0 - np.exp(-1j * sig)) / (np.max(np.abs(pred[sel])) / (kappa_sh * np.mean(np.abs(a1)) ** 2))
    )

    out = {
        "inputs": {
            "cpw": float(cpw),
            "n_lc": float(n_lc),
            "poling": poling,
            "order": int(order),
            "duty": float(duty),
            "period_m": None if poling != "qpm" else float(per),
            "period_scale": float(period_scale),
            "period_source": period_source,
            "wavelength_fund_m": float(wavelength_fund_m),
            "design_wavelength_m": float(lam_d),
            "e_drive_V_per_m": float(e_drive_V_per_m),
            "n_avg": int(n_avg),
            "staircase": bool(staircase),
            "courant": float(courant),
        },
        "dz": float(dz),
        "dt": float(dt),
        "k1": float(k1),
        "k2": float(k2),
        "dk": float(dk),
        "Lc_grid": float(np.pi / abs(dk)) if dk != 0 else None,
        "Lc_design_grid": float(des["Lc"]),
        "Lc_model": float(des["Lc_cont"]),
        "Lc_sellmeier": float(continuum_coherence(lam_d)["Lc"]),
        "kappa_sh": float(kappa_sh),
        "kappa_sh_cont": float(shg_coupling_per_V(omega, chi2, np.sqrt(eps2))),
        "n_z": int(n_z),
        "n_cryst": int(n_cryst),
        "n_steps": int(n_steps),
        "pm_info": pm_info,
        "summary": {
            "rel_err_lattice": err,
            "rel_err_lattice_abs": err_abs,
            "rel_err_lattice_all_walls_on": err_all,
            "g_square_wave_svea": g_square,
            "g_forward_edges": g_fwd_edges,
            "bound_wave_wall_scale": wall_scale,
            "a1_ripple": a1_ripple,
            "g_end": g_end,
            "slope_norm": slope,
            "abs_a2_end": float(np.abs(a2[m_end])),
            "abs_a1_mean": float(np.mean(np.abs(a1))),
            "g1_theory": float(abs(qpm_fourier_coefficient(order, duty))) if poling == "qpm" else None,
            "wall_time_s": float(time.perf_counter() - t0),
        },
    }
    if keep_profiles:
        out["profile"] = {
            "z": z_nodes.tolist(),
            "a1_re": a1.real.tolist(),
            "a1_im": a1.imag.tolist(),
            "a2_re": a2.real.tolist(),
            "a2_im": a2.imag.tolist(),
            "pred_re": pred.real.tolist(),
            "pred_im": pred.imag.tolist(),
            "s_edge": s_edge[: idx.size].tolist(),
        }
    if return_raw:
        out["_raw"] = {"s_edge_full": s_edge, "a1": a1, "a2": a2, "pred": pred, "pred_all": pred_all}
    return out
