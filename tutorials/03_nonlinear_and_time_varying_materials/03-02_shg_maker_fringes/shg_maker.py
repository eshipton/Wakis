# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Physics core of Tutorial 3.2 (second-harmonic generation and Maker fringes).

Imported by the notebook (``shg_maker_fringes.py``), the Batch runner (``run_batch.py``), the figure
script (``make_figures.py``) and the tests (``tests/test_tut_03_02_shg_maker_fringes.py``).

The simulation is the 1D Maker-fringe set-up of ``studies/chi2-maker/maker_diagnostics.py`` (and of
``tests/test_141_chi2_edge.py::test_maker_fringes_dispersive_slab``) with the toy Lorentz crystal replaced by
congruent lithium niobate:

* linear dispersion: the extraordinary Sellmeier fit of Zelmon et al. (1997) from the Wakis material library
  (``dispersive_lib["linbo3 e"]``; each Sellmeier term is a lossless Lorentz pole, so the ADE reproduces the
  Sellmeier index exactly in the continuum);
* nonlinearity: ``d33 = 25.2 pm/V`` and ``d31 = 4.6 pm/V`` at 1.064 um (Shoji et al. 1997, SHG values for
  congruent LiNbO3), point group 3m, x-cut plate with the c axis along the grid x axis.

Conventions: phasors ``exp(+i omega t)`` (Wakis), ``chi2 = 2 d``, lock-in amplitudes ``a_n(z)`` with
``E_x(z, t) = Re[a_1 exp(i omega t) + a_2 exp(2 i omega t)] + ...``.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.constants import c, epsilon_0, mu_0

from wakis.chi2 import (
    coherence_length_m,
    d_eff_m_per_V,
    fit_axis_wavenumber_rad_per_m,
    point_group_d,
    rotate_chi2,
    shg_coupling_per_V,
    shg_discrete_couplings_per_V,
    shg_lattice_green_sum_m,
    shg_undepleted_amplitude_V_per_m,
    voigt_to_chi2,
)
from wakis.dispersive import Lorentz, dispersive_lib

# ---------------------------------------------------------------------------------------------------
# Material data (cited; no other physical constants enter the tutorial)
# ---------------------------------------------------------------------------------------------------
LAMBDA1_M = 1.064e-6  # Nd:YAG fundamental wavelength [m]; SH at 532 nm
MATERIAL_NAME = "linbo3 e"  # Zelmon et al., JOSA B 14, 3319 (1997), congruent LiNbO3, extraordinary
D33_PM_PER_V = 25.2  # Shoji et al., JOSA B 14, 2268 (1997), congruent LiNbO3, SHG at 1.064 um
D31_PM_PER_V = 4.6  # same source and wavelength
# dt = T1 / (4 cpw): 1D Courant number c dt / dz = n1 / 4 = 0.54 at every resolution. The study's T1 / (3 cpw)
# (Courant 0.72) fails the coupled Yee + Lorentz ADE stability check of the three-pole LiNbO3 model at 20 cpw.
STEPS_PER_PERIOD_PER_CPW = 4


def linbo3_material():
    """Return the library ``DispersiveMaterial`` for extraordinary congruent LiNbO3 (Zelmon 1997)."""
    return dispersive_lib[MATERIAL_NAME]


def linbo3_d_voigt_pm_per_V():
    """Crystal-frame 3m Voigt tensor ``d_il`` [pm/V] (Kleinman: ``d15 = d24 = d31 = d32``; ``d22`` omitted)."""
    return point_group_d("3m", d33=D33_PM_PER_V, d31=D31_PM_PER_V)


def linbo3_chi2_crystal_m_per_V():
    """Crystal-frame ``chi2_ijk = 2 d_{i,l(jk)}`` [m/V]."""
    return voigt_to_chi2(1.0e-12 * linbo3_d_voigt_pm_per_V())


def rotation_about_z(phi_rad):
    """Proper rotation by ``phi_rad`` [rad] about the grid z (propagation) axis."""
    cph, sph = np.cos(phi_rad), np.sin(phi_rad)
    return np.array([[cph, -sph, 0.0], [sph, cph, 0.0], [0.0, 0.0, 1.0]])


def xcut_rotation(phi_rad=0.0):
    """
    Crystal-to-grid rotation ``R`` (columns = crystal axes in the grid frame) of an x-cut plate.

    The beam travels along grid z = crystal -x; for ``phi_rad = 0`` the c axis (crystal z) lies along grid
    x and crystal y along grid y. ``phi_rad`` turns the plate about the beam axis.
    """
    r0 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    return rotation_about_z(phi_rad) @ r0


def d_eff_closed_form_m_per_V(phi_rad):
    """
    Closed-form ``d_eff`` [m/V] of the rotated x-cut plate for a grid-x polarized pump.

    Returns ``(d_par, d_cross)``: the harmonic polarised along grid x (parallel) and along grid y (crossed).
    With Kleinman symmetry ``d24 = d32 = d31`` and the c axis at angle ``phi`` from x::

        d_par   = d33 cos^3 phi + 3 d31 cos phi sin^2 phi
        d_cross = (d33 - 2 d31) sin phi cos^2 phi + d31 sin^3 phi
    """
    cph, sph = np.cos(phi_rad), np.sin(phi_rad)
    d33, d31 = 1.0e-12 * D33_PM_PER_V, 1.0e-12 * D31_PM_PER_V
    d_par = d33 * cph**3 + 3.0 * d31 * cph * sph**2
    d_cross = (d33 - 2.0 * d31) * sph * cph**2 + d31 * sph**3
    return d_par, d_cross


def d_eff_from_tensor_m_per_V(phi_rad, transpose_mutant=False):
    """``(d_par, d_cross)`` [m/V] from ``rotate_chi2`` + ``d_eff_m_per_V`` (mutant: ``R^T`` instead of ``R``)."""
    rot = xcut_rotation(phi_rad)
    if transpose_mutant:
        rot = rot.T
    chi_grid = rotate_chi2(linbo3_chi2_crystal_m_per_V(), rot)
    ex, ey = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    return d_eff_m_per_V(chi_grid, ex, ex), d_eff_m_per_V(chi_grid, ey, ex)


# ---------------------------------------------------------------------------------------------------
# Continuum and lattice wavenumbers
# ---------------------------------------------------------------------------------------------------
def grid_steps(cpw):
    """Return ``(dz, dt)`` [m, s] for ``cpw`` cells per fundamental wavelength inside the crystal."""
    mat = linbo3_material()
    f0 = c / LAMBDA1_M
    n1 = float(np.sqrt(np.real(mat.epsilon(f0))))
    dz = LAMBDA1_M / (n1 * float(cpw))
    dt = 1.0 / (f0 * STEPS_PER_PERIOD_PER_CPW * float(cpw))
    return dz, dt


def wavenumbers(cpw=None):
    """
    Continuum (``cpw=None``) or FIT-lattice wavenumbers of the fundamental and the harmonic.

    Returns a dict with ``eps1, eps2`` (continuum or discrete-time ADE permittivity), ``k1, k2`` [rad/m],
    ``dk = k2 - 2 k1`` [rad/m] and ``lc = pi / |dk|`` [m]; for the lattice also ``dz, dt``.
    """
    mat = linbo3_material()
    f0 = c / LAMBDA1_M
    omega = 2.0 * np.pi * f0
    if cpw is None:
        eps1 = float(np.real(mat.epsilon(f0)))
        eps2 = float(np.real(mat.epsilon(2.0 * f0)))
        k1 = omega * np.sqrt(eps1) / c
        k2 = 2.0 * omega * np.sqrt(eps2) / c
        out = {}
    else:
        dz, dt = grid_steps(cpw)
        eps1 = float(np.real(mat.epsilon_discrete(f0, dt)))
        eps2 = float(np.real(mat.epsilon_discrete(2.0 * f0, dt)))
        k1 = fit_axis_wavenumber_rad_per_m(omega, eps1, dt, dz)
        k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps2, dt, dz)
        out = {"dz": dz, "dt": dt}
    out.update(
        {
            "eps1": eps1,
            "eps2": eps2,
            "k1": float(k1),
            "k2": float(k2),
            "dk": float(k2 - 2.0 * k1),
            "lc": coherence_length_m(k1, k2),
        }
    )
    return out


def continuum_green_sum_m(k1, k2, z_m):
    """
    Continuum limit of the lattice sum ``S_m``: the full 1D Green's-function solution [m].

    ``S(z) = (1 - exp(-i dk z)) / (i dk) + 1 / (i (k2 + 2 k1))``: forward-generated harmonic (Maker term)
    plus the backward-generated bound-wave term that the slowly-varying-envelope approximation drops.
    ``a_2(z) / a_1(z)^2 = -i kappa_sh S(z)``.
    """
    z = np.asarray(z_m, dtype=float)
    dk = k2 - 2.0 * k1
    return (1.0 - np.exp(-1j * dk * z)) / (1j * dk) + 1.0 / (1j * (k2 + 2.0 * k1))


# ---------------------------------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------------------------------
def _discrete_group_velocity(mat, f_hz, dt, dz):
    """1D leapfrog group velocity ``d omega / d k`` [m/s] by central difference (as in the study)."""
    df = 1.0e-4 * f_hz
    eps_p = float(np.real(mat.epsilon_discrete(f_hz + df, dt)))
    eps_m = float(np.real(mat.epsilon_discrete(f_hz - df, dt)))
    k_p = fit_axis_wavenumber_rad_per_m(2.0 * np.pi * (f_hz + df), eps_p, dt, dz)
    k_m = fit_axis_wavenumber_rad_per_m(2.0 * np.pi * (f_hz - df), eps_m, dt, dz)
    return float(4.0 * np.pi * df / (k_p - k_m))


def preflight_cells(cpw, n_lc=4.5, n_avg=6):
    """Return ``(n_z, n_steps)`` of :func:`run_maker` without allocating anything."""
    return _layout(cpw, n_lc, n_avg)[:2]


def _layout(cpw, n_lc, n_avg):
    lat = wavenumbers(cpw)
    dz, dt = lat["dz"], lat["dt"]
    mat = linbo3_material()
    f0 = c / LAMBDA1_M
    omega = 2.0 * np.pi * f0
    vg1 = _discrete_group_velocity(mat, f0, dt, dz)
    vg2 = _discrete_group_velocity(mat, 2.0 * f0, dt, dz)
    vp1, vp2 = omega / lat["k1"], 2.0 * omega / lat["k2"]
    z_max_probe = n_lc * lat["lc"]
    t_arr = z_max_probe / min(vg1, vg2, vp1, vp2)
    n_start_per = int(np.ceil(t_arr * f0)) + 8
    n_tot_per = n_start_per + int(n_avg)
    t_end = n_tot_per / f0
    n_pre, n_post = 30, 24
    n_cryst = int(np.ceil(0.5 * (z_max_probe + max(vp1, vp2) * t_end) / dz)) + 30
    l_cryst = n_cryst * dz
    t_refl = (2.0 * l_cryst - z_max_probe) / max(vp1, vp2, vg1, vg2)
    assert t_end < t_refl, "exit-face reflection would reach the probes inside the lock-in window"
    n_z = n_pre + n_cryst + n_post
    steps_per_period = STEPS_PER_PERIOD_PER_CPW * int(cpw)
    return n_z, n_tot_per * steps_per_period, lat, n_pre, n_cryst, n_post, n_tot_per, steps_per_period


def run_maker(
    cpw=40,
    e_drive_V_per_m=5.0e7,
    chi2_eff_m_per_V=None,
    n_lc=4.5,
    n_avg=6,
    stencil="edge",
    max_profile_points=1500,
):
    """
    Drive a CW 1064 nm plane wave into a semi-infinite x-cut LiNbO3 crystal and lock in on ``w`` and ``2w``.

    Parameters
    ----------
    cpw : int
        Cells per fundamental wavelength inside the crystal (the harmonic has ``cpw / 2``).
    e_drive_V_per_m : float
        Incident fundamental amplitude [V/m] launched by the current sheet.
    chi2_eff_m_per_V : float, optional
        ``chi2_xxx`` [m/V] in the grid frame; default ``2 d_eff`` of the x-cut plate (``= 2 d33``).
    n_lc : float
        Depth of the analysed region in (lattice) coherence lengths.
    n_avg : int
        Lock-in window length in fundamental periods (rectangular window, as in the study baseline).
    stencil : {"edge", "octant"}
        ``"edge"`` uses the diagonal tensor ``chi2_xxx``; ``"octant"`` uses the full rotated 3m tensor.
    max_profile_points : int
        The stored ``a1, a2`` profiles are decimated to at most this many crystal nodes (the summary
        metrics are computed on every node before decimation).

    Returns
    -------
    dict
        JSON-serialisable inputs, lattice/continuum parameters, profiles, a field snapshot and metrics.
    """
    import wakis
    from wakis.chi2 import Chi2Material
    from wakis.sources import ContinuousSource, CurrentSource

    t0 = time.perf_counter()
    n_z, n_steps, lat, n_pre, n_cryst, n_post, n_tot_per, spp = _layout(cpw, n_lc, n_avg)
    dz, dt = lat["dz"], lat["dt"]
    f0 = c / LAMBDA1_M
    omega = 2.0 * np.pi * f0
    lib = linbo3_material()
    poles = [Lorentz(p.delta_eps, p.omega_0, p.gamma) for p in lib.poles]

    d_par, _ = d_eff_from_tensor_m_per_V(0.0)
    if chi2_eff_m_per_V is None:
        chi2_eff_m_per_V = 2.0 * d_par
    if stencil == "edge":
        chi = np.zeros((3, 3, 3))
        chi[0, 0, 0] = chi2_eff_m_per_V
        mat = Chi2Material(eps_inf=lib.eps_inf, chi2_m_per_V=chi, poles=poles, stencil="edge")
    else:
        scale = chi2_eff_m_per_V / (2.0 * d_par)
        mat = Chi2Material(
            eps_inf=lib.eps_inf,
            chi2_m_per_V=scale * linbo3_chi2_crystal_m_per_V(),
            rotation=xcut_rotation(0.0),
            poles=poles,
            stencil="octant",
        )

    eps2 = lat["eps2"]
    z_min = (-n_pre + 0.5) * dz
    z_max = z_min + n_z * dz
    l_cryst = n_cryst * dz
    grid = wakis.GridFIT3D(-0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_min, z_max, 4, 4, n_z + 1, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        dt=dt,
        bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"],
        n_pml=12,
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

    m_max = int(np.floor(n_lc * lat["lc"] / dz))
    ks = np.arange(n_z, dtype=int)
    idx = ks * solver.Nx * solver.Ny
    n_win = int(n_avg) * spp
    n_0 = n_steps - n_win
    c1 = np.zeros(n_z, dtype=complex)
    c2 = np.zeros(n_z, dtype=complex)
    for n in range(n_steps):
        sheet.update(solver, n * dt)
        solver.one_step()
        if n >= n_0:
            t_e = (n + 1) * dt
            e_vals = np.asarray(solver.E.array[idx])
            c1 += e_vals * np.exp(-1j * omega * t_e)
            c2 += e_vals * np.exp(-2j * omega * t_e)
    a1_all = 2.0 * c1 / n_win
    a2_all = 2.0 * c2 / n_win
    snap = np.asarray(solver.E.array[idx]).copy()
    t_snap = n_steps * dt
    z_all = np.asarray(grid.z[ks])

    m = np.arange(m_max + 1)
    a1 = a1_all[n_pre + m]
    a2 = a2_all[n_pre + m]
    z = (m + 0.5) * dz
    res = {
        "inputs": {
            "cpw": int(cpw),
            "e_drive_V_per_m": float(e_drive_V_per_m),
            "chi2_eff_m_per_V": float(chi2_eff_m_per_V),
            "n_lc": float(n_lc),
            "n_avg": int(n_avg),
            "stencil": stencil,
        },
        "lattice": {k: float(v) for k, v in lat.items()},
        "continuum": {k: float(v) for k, v in wavenumbers(None).items()},
        "n_z": int(n_z),
        "n_steps": int(n_steps),
        "n_pre": int(n_pre),
        "wall_time_s": float(time.perf_counter() - t0),
    }
    res["metrics"] = analyse(res, m, a1, a2)
    stride = max(1, int(np.ceil(len(m) / max_profile_points)))
    sel = slice(0, None, stride)
    res["profile"] = {
        "m": m[sel].tolist(),
        "z_m": z[sel].tolist(),
        "a1_re": a1.real[sel].tolist(),
        "a1_im": a1.imag[sel].tolist(),
        "a2_re": a2.real[sel].tolist(),
        "a2_im": a2.imag[sel].tolist(),
    }
    s_stride = max(1, int(np.ceil(n_z / max_profile_points)))
    res["snapshot"] = {
        "t_s": float(t_snap),
        "z_m": z_all[::s_stride].tolist(),
        "ex_V_per_m": snap[::s_stride].tolist(),
        "a1_re": a1_all.real[::s_stride].tolist(),
        "a1_im": a1_all.imag[::s_stride].tolist(),
        "a2_re": a2_all.real[::s_stride].tolist(),
        "a2_im": a2_all.imag[::s_stride].tolist(),
        "crystal_z_m": [0.0, float(l_cryst)],
        "source_z_m": float(-15 * dz),
    }
    return res


# ---------------------------------------------------------------------------------------------------
# Theory predictions and checks
# ---------------------------------------------------------------------------------------------------
def kappas(res, chi2_eff_m_per_V=None):
    """Return ``(kappa_lattice, kappa_continuum)`` [1/V] for a result dict (optionally another ``chi2``)."""
    chi = res["inputs"]["chi2_eff_m_per_V"] if chi2_eff_m_per_V is None else chi2_eff_m_per_V
    lat, con = res["lattice"], res["continuum"]
    omega = 2.0 * np.pi * c / LAMBDA1_M
    _, kap_lat = shg_discrete_couplings_per_V(omega, lat["k1"], lat["k2"], chi, lat["dt"], lat["dz"])
    kap_con = shg_coupling_per_V(omega, chi, np.sqrt(con["eps2"]))
    return kap_lat, kap_con


def predictions(res, m, a1, chi2_eff_m_per_V=None):
    """
    Predicted ``|a2|`` [V/m] at slab nodes ``m`` from the measured ``a1``: lattice Green sum, continuum full
    Green function, continuum SVEA (``shg_undepleted_amplitude_V_per_m``).
    """
    lat, con = res["lattice"], res["continuum"]
    kap_lat, kap_con = kappas(res, chi2_eff_m_per_V)
    m = np.asarray(m)
    z = (m + 0.5) * lat["dz"]
    lattice = np.abs(kap_lat * a1**2 * shg_lattice_green_sum_m(lat["k1"], lat["k2"], lat["dz"], m))
    cont_full = np.abs(kap_con * np.abs(a1) ** 2 * continuum_green_sum_m(con["k1"], con["k2"], z))
    cont_svea = shg_undepleted_amplitude_V_per_m(np.abs(a1), z, kap_con, con["dk"])
    return {"z": z, "lattice": lattice, "continuum": cont_full, "svea": cont_svea}


def fringe_minima_m(z, y, z_guesses, half_width):
    """Sub-cell minima of ``y(z)`` near each guess: parabola through the samples within ``half_width``."""
    out = []
    for zg in z_guesses:
        win = np.abs(z - zg) <= 2.0 * half_width
        if np.count_nonzero(win) < 5:
            continue
        i0 = np.flatnonzero(win)[np.argmin(y[win])]
        sel = slice(max(0, i0 - 3), i0 + 4)
        if i0 - 3 < 0 or i0 + 4 > len(z):
            continue
        p = np.polyfit(z[sel] - z[i0], y[sel], 2)
        if p[0] <= 0.0:
            continue
        out.append(float(z[i0] - p[1] / (2.0 * p[0])))
    return out


def analyse(res, m, a1, a2):
    """Scalar checks of one run (all nodes, before decimation)."""
    pred = predictions(res, m, a1)
    z = pred["z"]
    lc_lat = res["lattice"]["lc"]
    lc_con = res["continuum"]["lc"]
    amp = np.abs(a2)
    mask = pred["lattice"] > 0.2 * np.max(pred["lattice"])
    rel_lat = np.abs(amp - pred["lattice"]) / pred["lattice"]
    near = np.abs(z - lc_lat) <= res["lattice"]["dz"]
    kap_lat, _ = kappas(res)
    mut = predictions(res, m, a1, chi2_eff_m_per_V=0.5 * res["inputs"]["chi2_eff_m_per_V"])["lattice"]
    rel_mut = np.abs(amp - mut) / mut
    # Fringe minima of simulation and lattice theory near 2 Lc and 4 Lc (lattice Lc as the guess)
    hw = 0.1 * lc_lat
    guesses = [2.0 * lc_lat, 4.0 * lc_lat]
    zmin_sim = fringe_minima_m(z, amp, guesses, hw)
    zmin_lat = fringe_minima_m(z, pred["lattice"], guesses, hw)
    out = {
        "rel_err_lattice_max": float(np.max(rel_lat[mask])),
        "rel_err_lattice_near_lc": float(np.max(rel_lat[near])),
        "rel_err_continuum_near_lc": float(
            np.max(np.abs(amp[near] - pred["continuum"][near]) / pred["continuum"][near])
        ),
        "rel_err_svea_near_lc": float(np.max(np.abs(amp[near] - pred["svea"][near]) / pred["svea"][near])),
        "rel_err_mutant_half_chi2_near_lc": float(np.max(rel_mut[near])),
        "lc_lattice_m": float(lc_lat),
        "lc_continuum_m": float(lc_con),
        "lc_rel_diff_lattice_vs_continuum": float(lc_lat / lc_con - 1.0),
        "fringe_minima_sim_m": zmin_sim,
        "fringe_minima_lattice_m": zmin_lat,
        "a1_abs_mean_V_per_m": float(np.mean(np.abs(a1))),
        "a1_ripple": float(np.max(np.abs(a1)) / np.min(np.abs(a1)) - 1.0),
        "a2_abs_at_lc_V_per_m": float(np.mean(amp[near])),
        "a2_abs_max_V_per_m": float(np.max(amp)),
        "kappa_lattice_per_V": float(kap_lat),
    }
    if len(zmin_sim) == 2 and len(zmin_lat) == 2:
        p_sim = zmin_sim[1] - zmin_sim[0]
        out["fringe_period_sim_m"] = p_sim
        out["fringe_period_lattice_theory_m"] = zmin_lat[1] - zmin_lat[0]
        out["period_rel_err_vs_2lc_lattice"] = float(p_sim / (2.0 * lc_lat) - 1.0)
        out["period_rel_err_vs_2lc_continuum"] = float(p_sim / (2.0 * lc_con) - 1.0)
    return out


def profile_arrays(res):
    """Return ``m, z, a1, a2`` (complex) from a result dict's stored profile."""
    p = res["profile"]
    a1 = np.asarray(p["a1_re"]) + 1j * np.asarray(p["a1_im"])
    a2 = np.asarray(p["a2_re"]) + 1j * np.asarray(p["a2_im"])
    return np.asarray(p["m"]), np.asarray(p["z_m"]), a1, a2


def power_law_slope(x, y):
    """Least-squares slope of ``log y`` against ``log x``."""
    return float(np.polyfit(np.log(np.asarray(x)), np.log(np.asarray(y)), 1)[0])
