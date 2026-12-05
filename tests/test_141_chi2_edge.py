# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Per-edge second-order nonlinear susceptibility (``Chi2Material(..., stencil='edge')``)
validation suite (milestone C-M1):

1. ``test_maker_fringes_dispersive_slab``: Maker fringes (amplitude, fringe zero,
   and lock-in phase) in a dispersive crystal with a lossless Lorentz pole.
2. ``test_qpm_growth_alternating_domains``: quasi-phase-matched (QPM) linear SHG
   growth across 15 domain boundaries with alternating ``+chi2_xxx`` / ``-chi2_xxx``
   domains vs unpoled control.
3. ``test_pockels_frequency_shift_both_signs``: small-signal electro-optic (Pockels)
   standing-wave frequency shift under ``+E_b`` and ``-E_b`` static bias fields.
4. ``test_shg_self_convergence_second_order``: second-order ``O(h^2)`` Richardson
   self-convergence of the complex SHG lock-in ratio ``r(h) = a_2 / a_1^2`` across
   ``20, 40, 80`` cells per fundamental wavelength at fixed Courant number.
5. ``test_energy_defect_identity_per_edge``: exact one-step staggered discrete energy
   variation identity ``W^{n+1} - W^n`` on a 3D periodic grid with non-zero
   ``(chi2_xxx, chi2_yyy, chi2_zzz)`` and ``chi3``.
6. ``test_amplitude_dependent_cfl``: frozen-coefficient amplitude-dependent CFL
   stability boundary ``nu <= sqrt(eps - 2 chi2 E_b)`` on a periodic cubic box with
   Nyquist modes.
7. Composition tests:
   - ``test_dispersive_chi2_weak_limit_scales_with_amplitude``
   - ``test_kerr_chi2_dispersive_groups_compose_in_one_step``
   - ``test_chi2_paints_over_dispersive_rows``
8. ``test_chi2_guards``: constructor and solver guard checks.

Grid convention note
--------------------
On this tree, ``GridFIT3D(xmin, xmax, ymin, ymax, zmin, zmax, Nx, Ny, Nz)`` counts
**primal nodes** ``(Nx, Ny, Nz)``, producing ``(Nx - 1, Ny - 1, Nz - 1)`` physical
cells of widths ``dx = (xmax - xmin) / (Nx - 1)``, etc., with a zero-length terminal
slot ``L = 0`` at index ``Nx - 1`` (and ``Ny - 1``, ``Nz - 1``). Therefore, to obtain
an odd transverse physical cell count ``n_xy >= 3`` (e.g. ``3 x 3`` cells) and ``n_z``
axial cells, we pass ``Nx = n_xy + 1, Ny = n_xy + 1, Nz = n_z + 1``.

Nonlinear susceptibility values ``chi2`` are scaled up for test economy so that the
dimensionless nonlinearity parameter ``delta = 2 * chi2 * E / eps_r`` reaches the
target physical regime in compact domains.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import brentq, least_squares

import wakis
from wakis.chi2 import (
    Chi2Material,
    fit_axis_wavenumber_rad_per_m,
    shg_coupling_per_V,
    shg_discrete_couplings_per_V,
    shg_lattice_green_sum_m,
)
from wakis.dispersive import DispersiveMaterial, Lorentz
from wakis.nonlinear import KerrMaterial
from wakis.sources import ContinuousSource, CurrentSource


def _diag_chi2(xxx: float, yyy: float = 0.0, zzz: float = 0.0) -> np.ndarray:
    """Return a diagonal ``(3, 3, 3)`` susceptibility tensor [m/V]."""
    chi = np.zeros((3, 3, 3), dtype=float)
    chi[0, 0, 0] = xxx
    chi[1, 1, 1] = yyy
    chi[2, 2, 2] = zzz
    return chi


def _start_periodic(solvers, amplitude: float, seed: int) -> np.ndarray:
    """
    Consume the first-step initialization with zero fields, then assign the same
    random electric field ``E^0`` (zeroed on ``L == 0`` terminal slots) and reset
    nonlinear state on every solver.
    """
    for s in solvers:
        s.one_step()
    rng = np.random.default_rng(seed)
    e0 = amplitude * rng.uniform(-1.0, 1.0, solvers[0].E.array.shape[0])
    e0[np.asarray(solvers[0].L.array) == 0.0] = 0.0
    for s in solvers:
        s.E.array[:] = e0
        s.H.array[:] = 0.0
        if getattr(s, "_nonlinear_groups", None):
            s.reset_nonlinear_state()
    return solvers[0].E.array.copy()


def _discrete_group_velocity(
    mat: Chi2Material, f_hz: float, dt: float, dz: float
) -> float:
    """
    Compute the 1D leapfrog discrete group velocity ``v_g = d omega / d k`` [m/s]
    around frequency ``f_hz`` [Hz] by centred finite difference on
    ``fit_axis_wavenumber_rad_per_m``.
    """
    df = 1.0e-4 * f_hz
    eps_p = float(np.real(mat.epsilon_discrete(f_hz + df, dt)))
    eps_m = float(np.real(mat.epsilon_discrete(f_hz - df, dt)))
    k_p = fit_axis_wavenumber_rad_per_m(2.0 * np.pi * (f_hz + df), eps_p, dt, dz)
    k_m = fit_axis_wavenumber_rad_per_m(2.0 * np.pi * (f_hz - df), eps_m, dt, dz)
    return float((4.0 * np.pi * df) / (k_p - k_m))


def test_maker_fringes_dispersive_slab():
    """
    Validate undepleted SHG Maker fringes across a dispersive ``Chi2Material`` slab.

    What is checked
    ---------------
    * Discrete permittivity of the lossless Lorentz pole (``gamma = 0``) has
      negligible imaginary part at both ``omega`` and ``2 * omega``.
    * Discrete coherence length ``L_c = pi / |Delta k|`` lies in ``[40, 120]`` cells,
      and all ``E_x`` edges in the half-cell-aligned crystal slab have fill weight
      ``w = 1``.
    * Lock-in second-harmonic amplitude ``|a_2(z_m)|`` agrees within ``5e-3`` (0.5 %)
      with the exact 1D lattice Green's-function law ``pred = -i kappa_sh a_1^2 S_m``
      at the probe planes nearest ``z = L_c``.
    * Control: the slowly-varying-envelope approximation (SVEA) reference has
      relative error ``>= 1.5e-2`` at the planes near ``L_c`` (the ``5e-3`` gate
      resolves the backward-generated bound-wave term omitted by SVEA).
    * The Maker-fringe zero extracted from a parabolic fit of ``|a_2(z)|`` across a
      dense set of planes near ``2 L_c`` agrees within 1 % with ``2 L_c``.
    * The lock-in phase residual ``|arg(a_2 / pred)|`` is ``<= 0.01 rad`` on all
      planes with ``z < 2 L_c`` and ``|a_2| > 0.2 * max(|a_2|)``.

    Reference
    ---------
    Discrete 1D lattice Green's-function SHG law in a medium index-matched at
    ``2 * omega`` across the entry face ``z = 0``:
    ``a_{2, m} / a_{1, m}^2 = -i kappa_sh S_m`` at slab node ``m``
    (``z_m = (m + 1/2) dz``), where
    ``S_m = dz * [ (1 - exp(-i Delta k dz (m + 1))) / (1 - exp(-i Delta k dz))
    + exp(-i sig) / (1 - exp(-i sig)) ]`` with ``Delta k = k_2 - 2 k_1`` and
    ``sig = (k_2 + 2 k_1) dz`` (:func:`~wakis.chi2.shg_lattice_green_sum_m`).

    Why the threshold
    -----------------
    The SVEA law ``kappa_sh |a_1|^2 |sin(Delta k z / 2)| / (|Delta k| / 2)`` drops
    the backward-generated (bound-wave) part of the 1D lattice Green's function; at
    ``z = L_c`` this causes a resolution-independent model discrepancy of
    ``~ Delta k / (2 (k_2 + 2 k_1)) = 2.0439e-2`` (not a discretisation error)
    between SVEA and the full 1D boundary-value solution, yielding a measured SVEA
    relative error of ``1.9660e-2`` and phase residual ``3.8743e-2 rad``. Using the
    exact lattice sum ``S_m`` removes the bound-wave model error and lowers the
    measured amplitude residual near ``z = L_c`` to ``1.0712e-4`` (gated at
    ``<= 5e-3``) and max phase residual to ``1.1048e-3 rad`` (gated at ``<= 0.01 rad``),
    while the SVEA control is gated at ``>= 1.5e-2`` and the fringe zero is gated at
    ``<= 1 %``.

    Control / mutation caught
    -------------------------
    Asserts that the SVEA reference fails the ``5e-3`` amplitude gate with relative
    error ``>= 1.5e-2`` near ``z = L_c``, reports the continuum ``Delta k`` alongside
    the discrete ``Delta k``, and verifies that the ``d``-for-``chi^(2)`` mutant
    (half the harmonic amplitude) is rejected against the lattice reference.
    """
    f0 = 200.0e12
    omega = 2.0 * np.pi * f0
    eps_inf = 2.25
    f_pole = 3.0 * f0
    w_pole = 2.0 * np.pi * f_pole
    delta_eps = 0.790
    # chi2 is scaled up for test economy; delta = 2 * chi2 * E_drive / eps1 ~ 1.3e-3
    chi2_val = 4.0e-11

    eps1_cont_approx = eps_inf + delta_eps / (1.0 - (f0 / f_pole) ** 2)
    dz = c / (f0 * np.sqrt(eps1_cont_approx) * 40.0)
    steps_per_period = 120
    dt = 1.0 / (f0 * steps_per_period)

    mat = Chi2Material(
        eps_inf=eps_inf,
        chi2_m_per_V=_diag_chi2(chi2_val),
        poles=[Lorentz(delta_eps=delta_eps, omega_0=w_pole, gamma=0.0)],
        stencil="edge",
    )
    eps1_c = mat.epsilon_discrete(f0, dt)
    eps2_c = mat.epsilon_discrete(2.0 * f0, dt)
    assert abs(np.imag(eps1_c)) < 1.0e-14
    assert abs(np.imag(eps2_c)) < 1.0e-14

    eps1 = float(np.real(eps1_c))
    eps2 = float(np.real(eps2_c))
    k1 = fit_axis_wavenumber_rad_per_m(omega, eps1, dt, dz)
    k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps2, dt, dz)
    dk = k2 - 2.0 * k1
    lc = np.pi / abs(dk)
    assert 40.0 * dz <= lc <= 120.0 * dz
    _, kappa_sh = shg_discrete_couplings_per_V(omega, k1, k2, chi2_val, dt, dz)

    # Continuum phase mismatch for reporting
    dk_cont = float(
        (2.0 * omega / c)
        * (np.sqrt(np.real(mat.epsilon(2.0 * f0))) - np.sqrt(np.real(mat.epsilon(f0))))
    )

    vg1 = _discrete_group_velocity(mat, f0, dt, dz)
    vg2 = _discrete_group_velocity(mat, 2.0 * f0, dt, dz)
    vp1 = omega / k1
    vp2 = (2.0 * omega) / k2

    z_max_probe = 2.0 * lc
    t_arr = z_max_probe / min(vg1, vg2, vp1, vp2)
    n_start_per = int(np.ceil(t_arr * f0)) + 8
    n_avg_per = 6
    n_tot_per = n_start_per + n_avg_per
    t_start = n_start_per / f0
    t_end = n_tot_per / f0
    assert t_start > t_arr

    n_pre = 30
    n_cryst = int(np.ceil(0.5 * (z_max_probe + max(vp1, vp2) * t_end) / dz)) + 30
    n_post = 24
    n_z = n_pre + n_cryst + n_post
    # Place primal z nodes at half-integer multiples of dz so z = 0 and z = l_cryst
    # fall midway between node planes; every E_x edge inside has fill weight 1.
    z_min = (-n_pre + 0.5) * dz
    z_max = z_min + n_z * dz
    l_cryst = n_cryst * dz
    t_refl_cryst = (2.0 * l_cryst - z_max_probe) / max(vp1, vp2, vg1, vg2)
    assert t_end < t_refl_cryst

    # Nx = 4, Ny = 4 primal nodes -> 3 x 3 odd transverse physical cells
    grid = wakis.GridFIT3D(
        -0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_min, z_max, 4, 4, n_z + 1, verbose=0
    )
    solver = wakis.SolverFIT3D(
        grid,
        dt=dt,
        bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"],
        n_pml=12,
        bg=[eps2, 1.0, 0.0],
        verbose=0,
    )
    solver.add_nonlinear_material(
        mat, center=(0.0, 0.0, 0.5 * l_cryst), size=(2.0e-6, 2.0e-6, l_cryst)
    )

    grp = solver._nonlinear_groups[0]
    n_tot_nodes = grid.Nx * grid.Ny * grid.Nz
    ex_mask = (grp["idx_host"] // n_tot_nodes) == 0
    assert np.all(grp["weight"][ex_mask] == 1.0)

    e_drive = 5.0e7
    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps2))
    sheet = CurrentSource(
        ContinuousSource(frequency=f0, ramp_time=4.0 / f0),
        component="x",
        center=(0.0, 0.0, -15 * dz),
        size=(1.0e-6, 1.0e-6, 0.0),
        amplitude=2.0 * e_drive / z_wave,
    )

    m_lc = round(lc / dz)
    m_2lc = round(2.0 * lc / dz)
    span_ms = [
        round(frac * lc / dz) for frac in (0.3, 0.55, 0.8, 1.0, 1.2, 1.45, 1.7, 2.0)
    ]
    dense_2lc_ms = list(range(m_2lc - 4, m_2lc + 5))
    m_list = sorted(set(span_ms + [m_lc - 1, m_lc] + dense_2lc_ms))
    assert len(span_ms) >= 6
    probe_ks = np.array([n_pre + m for m in m_list], dtype=int)
    z_probes = grid.z[probe_ks]
    idx_probes = probe_ks * solver.Nx * solver.Ny

    n_steps = n_tot_per * steps_per_period
    n_win = n_avg_per * steps_per_period
    n_0 = n_steps - n_win
    c1 = np.zeros(len(probe_ks), dtype=complex)
    c2 = np.zeros(len(probe_ks), dtype=complex)

    for n in range(n_steps):
        sheet.update(solver, n * dt)
        solver.one_step()
        if n >= n_0:
            t_e = (n + 1) * dt
            e_vals = solver.E.array[idx_probes]
            c1 += e_vals * np.exp(-1j * omega * t_e)
            c2 += e_vals * np.exp(-2j * omega * t_e)

    a1 = 2.0 * c1 / n_win
    a2 = 2.0 * c2 / n_win
    s_m = shg_lattice_green_sum_m(k1, k2, dz, m_list)
    s_m_lc_scalar = shg_lattice_green_sum_m(k1, k2, dz, m_lc)
    assert isinstance(s_m_lc_scalar, complex)
    assert np.isclose(s_m_lc_scalar, s_m[m_list.index(m_lc)], rtol=1.0e-15, atol=0.0)
    pred = -1j * kappa_sh * (a1**2) * s_m
    pred_a2 = np.abs(pred)
    pred_a2_svea = (
        kappa_sh
        * (np.abs(a1) ** 2)
        * np.abs(np.sin(0.5 * dk * z_probes))
        / (0.5 * abs(dk))
    )

    idx_near_lc = [i for i in range(len(m_list)) if abs(z_probes[i] - lc) <= dz]
    assert len(idx_near_lc) >= 1
    rel_err_lc = float(
        np.max(
            np.abs(np.abs(a2[idx_near_lc]) - pred_a2[idx_near_lc])
            / pred_a2[idx_near_lc]
        )
    )
    rel_err_svea = float(
        np.max(
            np.abs(np.abs(a2[idx_near_lc]) - pred_a2_svea[idx_near_lc])
            / pred_a2_svea[idx_near_lc]
        )
    )

    idx_near_2lc = [i for i, m in enumerate(m_list) if abs(m - m_2lc) <= 3]
    poly = np.polyfit(z_probes[idx_near_2lc], np.abs(a2[idx_near_2lc]), 2)
    assert poly[0] > 0.0
    z_zero_fit = float(-poly[1] / (2.0 * poly[0]))
    rel_err_zero = abs(z_zero_fit - 2.0 * lc) / (2.0 * lc)

    max_a2 = float(np.max(np.abs(a2)))
    phase_residuals = [
        float(abs(np.angle(a2[i] / pred[i])))
        for i, z_p in enumerate(z_probes)
        if z_p < 2.0 * lc and abs(a2[i]) > 0.2 * max_a2
    ]
    phase_residuals_svea = [
        float(
            abs(
                np.angle(
                    (a2[i] / (a1[i] ** 2)) * np.exp(1j * (0.5 * np.pi + 0.5 * dk * z_p))
                )
            )
        )
        for i, z_p in enumerate(z_probes)
        if z_p < 2.0 * lc and abs(a2[i]) > 0.2 * max_a2
    ]
    assert len(phase_residuals) >= 5
    max_phase_res = max(phase_residuals)
    max_phase_res_svea = max(phase_residuals_svea)
    print(
        f"maker_fringes: rel_err_lattice={rel_err_lc:.4e}, rel_err_svea={rel_err_svea:.4e}, "
        f"max_phase_res_lattice={max_phase_res:.4e} rad, max_phase_res_svea={max_phase_res_svea:.4e} rad"
    )

    assert rel_err_lc <= 5.0e-3, (
        f"Maker fringe peak relative error vs lattice {rel_err_lc:.4e} > 5e-3 "
        f"(discrete dk={dk:.4e} rad/m, continuum dk={dk_cont:.4e} rad/m)"
    )
    assert rel_err_svea >= 1.5e-2, (
        f"SVEA control relative error {rel_err_svea:.4e} < 1.5e-2 near Lc"
    )
    assert rel_err_zero <= 0.01, (
        f"Maker fringe zero fit {z_zero_fit:.6e} m vs 2*Lc={2.0 * lc:.6e} m "
        f"(rel_err={rel_err_zero:.4e}, discrete dk={dk:.4e}, continuum dk={dk_cont:.4e})"
    )
    assert max_phase_res <= 0.01, (
        f"Max lock-in phase residual vs lattice {max_phase_res:.4e} rad > 0.01 rad "
        f"(discrete dk={dk:.4e}, continuum dk={dk_cont:.4e})"
    )

    # Mutation check: d-for-chi2 mutant law (half the amplitude) is rejected
    assert not np.allclose(
        np.abs(a2[idx_near_lc]), 0.5 * pred_a2[idx_near_lc], rtol=0.3
    )


def test_qpm_growth_alternating_domains():
    """
    Validate first-order quasi-phase-matched (QPM) SHG growth across alternating
    ``+chi2_xxx`` / ``-chi2_xxx`` domains of exact discrete coherence length.

    What is checked
    ---------------
    * Starting from a dispersive Lorentz-pole crystal, ``L_{c,disc}`` is rounded to
      an integer number of cells ``m_dom`` and the pole strength ``delta_eps`` is
      tuned via scalar root finding (``brentq``) so that ``pi / Delta k_disc``
      equals ``m_dom * dz`` to machine precision.
    * At domain boundaries ``N = 3..15``, the lock-in harmonic amplitude ``|a_2|``
      agrees within 2 % with ``g_1 * kappa_sh * |a_1|^2 * z``, where ``g_1`` is
      evaluated directly from the registered nonlinear groups' ``idx_host``,
      ``weight``, and ``sign(chi2_aaa)`` on one ``(x, y)`` column up to ``z``.
    * An unpoled crystal (all ``+chi2_xxx``) of the same length yields ``|a_2|``
      at ``N = 11`` at least 5 times smaller than the periodically poled crystal.

    Reference
    ---------
    Discrete QPM growth law ``|a_2(z)| = g_1 kappa_sh |a_1|^2 z`` with grating
    Fourier factor ``g_1 = |sum_j s_j w_j exp(-i Delta k z_j)| / N_cells -> 2 / pi``.

    Why the threshold
    -----------------
    The 2 % relative tolerance accommodates the small SVEA boundary term across
    ``N = 3..15`` coherence lengths while separating ``g_1 ~ 2/pi`` from both the
    ``d``-for-``chi^(2)`` factor-of-2 error and the unpoled Maker-fringe oscillation.

    Control / mutation caught
    -------------------------
    Unpoled control crystal has ``|a_2(N=11)|`` suppressed by ``~ 1 / 11`` relative
    to the QPM crystal (gated at ``>= 5x``), and the ``d``-for-``chi^(2)`` mutant
    prediction (half amplitude) is rejected.
    """
    f0 = 200.0e12
    omega = 2.0 * np.pi * f0
    eps_inf = 2.25
    f_pole = 2.6 * f0
    w_pole = 2.0 * np.pi * f_pole
    # chi2 scaled up for test economy; delta = 2 * chi2 * E_drive / eps1 ~ 1.1e-3
    chi2_val = 4.0e-11

    def make_mat(de: float, sign: float = 1.0) -> Chi2Material:
        return Chi2Material(
            eps_inf=eps_inf,
            chi2_m_per_V=_diag_chi2(sign * chi2_val),
            poles=[Lorentz(delta_eps=de, omega_0=w_pole, gamma=0.0)],
            stencil="edge",
        )

    de_init = 1.45
    eps1_init = eps_inf + de_init / (1.0 - (f0 / f_pole) ** 2)
    dz = c / (f0 * np.sqrt(eps1_init) * 40.0)
    steps_per_period = 80
    dt = 1.0 / (f0 * steps_per_period)

    mat_init = make_mat(de_init)
    k1_init = fit_axis_wavenumber_rad_per_m(
        omega, float(np.real(mat_init.epsilon_discrete(f0, dt))), dt, dz
    )
    k2_init = fit_axis_wavenumber_rad_per_m(
        2.0 * omega, float(np.real(mat_init.epsilon_discrete(2.0 * f0, dt))), dt, dz
    )
    m_dom = round(np.pi / ((k2_init - 2.0 * k1_init) * dz))
    l_dom = m_dom * dz

    def dk_residual(de: float) -> float:
        m = make_mat(de)
        e1 = float(np.real(m.epsilon_discrete(f0, dt)))
        e2 = float(np.real(m.epsilon_discrete(2.0 * f0, dt)))
        k1_d = fit_axis_wavenumber_rad_per_m(omega, e1, dt, dz)
        k2_d = fit_axis_wavenumber_rad_per_m(2.0 * omega, e2, dt, dz)
        return float((k2_d - 2.0 * k1_d) - np.pi / l_dom)

    delta_eps = float(brentq(dk_residual, 0.2, 5.0, xtol=1.0e-14))
    mat_pos = make_mat(delta_eps, +1.0)
    mat_neg = make_mat(delta_eps, -1.0)

    eps1 = float(np.real(mat_pos.epsilon_discrete(f0, dt)))
    eps2 = float(np.real(mat_pos.epsilon_discrete(2.0 * f0, dt)))
    k1 = fit_axis_wavenumber_rad_per_m(omega, eps1, dt, dz)
    k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps2, dt, dz)
    dk = k2 - 2.0 * k1
    assert np.isclose(np.pi / dk, l_dom, rtol=1.0e-12, atol=0.0)
    _, kappa_sh = shg_discrete_couplings_per_V(omega, k1, k2, chi2_val, dt, dz)

    vg1 = _discrete_group_velocity(mat_pos, f0, dt, dz)
    vg2 = _discrete_group_velocity(mat_pos, 2.0 * f0, dt, dz)
    vp1 = omega / k1
    vp2 = (2.0 * omega) / k2

    z15 = 15 * l_dom
    t_arr = z15 / min(vg1, vg2, vp1, vp2)
    n_start_per = int(np.ceil(t_arr * f0)) + 5
    n_avg_per = 4
    n_tot_per = n_start_per + n_avg_per
    t_start = n_start_per / f0
    t_end = n_tot_per / f0
    assert t_start > t_arr

    n_domains = (
        int(np.ceil(0.5 * (15 * m_dom + (max(vp1, vp2) * t_end) / dz) / m_dom)) + 1
    )
    l_cryst = n_domains * l_dom
    t_refl = (2.0 * l_cryst - z15) / max(vp1, vp2, vg1, vg2)
    assert t_end < t_refl

    n_pre = 30
    n_post = 24
    n_z = n_pre + n_domains * m_dom + n_post
    z_min = (-n_pre + 0.5) * dz
    z_max = z_min + n_z * dz
    e_drive = 5.0e7
    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps2))

    # Domain boundaries N = 3..15 sit at z = N * l_dom, midway between k_lo and k_hi
    ns_gate = list(range(3, 16))
    probe_ks_lo = np.array([n_pre + n_d * m_dom - 1 for n_d in ns_gate], dtype=int)
    probe_ks_hi = np.array([n_pre + n_d * m_dom for n_d in ns_gate], dtype=int)

    def run_qpm(poled: bool):
        grid = wakis.GridFIT3D(
            -0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_min, z_max, 4, 4, n_z + 1, verbose=0
        )
        solver = wakis.SolverFIT3D(
            grid,
            dt=dt,
            bc_low=["periodic", "periodic", "cpml"],
            bc_high=["periodic", "periodic", "cpml"],
            n_pml=12,
            bg=[eps2, 1.0, 0.0],
            verbose=0,
        )
        for d in range(n_domains):
            mat = (mat_pos if (d % 2 == 0) else mat_neg) if poled else mat_pos
            z_c = (d + 0.5) * l_dom
            solver.add_nonlinear_material(
                mat, center=(0.0, 0.0, z_c), size=(2.0e-6, 2.0e-6, l_dom)
            )
        sheet = CurrentSource(
            ContinuousSource(frequency=f0, ramp_time=4.0 / f0),
            component="x",
            center=(0.0, 0.0, -15 * dz),
            size=(1.0e-6, 1.0e-6, 0.0),
            amplitude=2.0 * e_drive / z_wave,
        )
        idx_lo = probe_ks_lo * solver.Nx * solver.Ny
        idx_hi = probe_ks_hi * solver.Nx * solver.Ny
        n_steps = n_tot_per * steps_per_period
        n_win = n_avg_per * steps_per_period
        n_0 = n_steps - n_win
        c1_lo = np.zeros(len(ns_gate), dtype=complex)
        c2_lo = np.zeros(len(ns_gate), dtype=complex)
        c1_hi = np.zeros(len(ns_gate), dtype=complex)
        c2_hi = np.zeros(len(ns_gate), dtype=complex)
        for n in range(n_steps):
            sheet.update(solver, n * dt)
            solver.one_step()
            if n >= n_0:
                t_e = (n + 1) * dt
                e1_f = np.exp(-1j * omega * t_e)
                e2_f = np.exp(-2j * omega * t_e)
                c1_lo += solver.E.array[idx_lo] * e1_f
                c2_lo += solver.E.array[idx_lo] * e2_f
                c1_hi += solver.E.array[idx_hi] * e1_f
                c2_hi += solver.E.array[idx_hi] * e2_f
        a1_mid = 0.5 * (np.abs(2.0 * c1_lo / n_win) + np.abs(2.0 * c1_hi / n_win))
        a2_mid = 0.5 * (np.abs(2.0 * c2_lo / n_win) + np.abs(2.0 * c2_hi / n_win))
        return solver, grid, a1_mid, a2_mid

    solver_poled, grid_poled, a1_poled, a2_poled = run_qpm(poled=True)
    _, _, _, a2_unpoled = run_qpm(poled=False)

    # Extract registered E_x edges on column (i=0, j=0) directly from _nonlinear_groups
    nx, ny, nz = grid_poled.Nx, grid_poled.Ny, grid_poled.Nz
    n_tot_nodes = nx * ny * nz
    col_edges = []
    for grp in solver_poled._nonlinear_groups:
        for idx, w, chi2_x in zip(grp["idx_host"], grp["weight"], grp["chi2_aaa"]):
            if int(idx) // n_tot_nodes == 0:
                i, j, k = np.unravel_index(
                    int(idx) % n_tot_nodes, (nx, ny, nz), order="F"
                )
                if i == 0 and j == 0:
                    assert w == 1.0
                    col_edges.append(
                        (float(grid_poled.z[k]), float(w), float(np.sign(chi2_x)))
                    )

    max_rel_err = 0.0
    g1_ratio = 0.0
    for idx_n, n_dom in enumerate(ns_gate):
        z_b = n_dom * l_dom
        edges_up_to_z = [
            (z_j, w_j, s_j) for (z_j, w_j, s_j) in col_edges if 0.0 <= z_j <= z_b
        ]
        n_cells = n_dom * m_dom
        assert len(edges_up_to_z) == n_cells
        g1 = (
            abs(
                sum(
                    s_j * w_j * np.exp(-1j * dk * z_j)
                    for (z_j, w_j, s_j) in edges_up_to_z
                )
            )
            / n_cells
        )
        g1_ratio = float(g1 / (2.0 / np.pi))
        pred = g1 * kappa_sh * (a1_poled[idx_n] ** 2) * z_b
        rel_err = abs(a2_poled[idx_n] - pred) / pred
        max_rel_err = max(max_rel_err, float(rel_err))
        assert rel_err <= 0.02, (
            f"QPM N={n_dom}: |a2|={a2_poled[idx_n]:.4e} vs pred={pred:.4e} "
            f"(rel_err={rel_err:.4e}, g1/(2/pi)={g1_ratio:.6f})"
        )
        # Mutation check: d-for-chi2 mutant prediction (0.5 * pred) is rejected
        assert not np.isclose(a2_poled[idx_n], 0.5 * pred, rtol=0.3)

    idx_11 = ns_gate.index(11)
    poled_over_unpoled = float(a2_poled[idx_11] / a2_unpoled[idx_11])
    assert poled_over_unpoled >= 5.0, (
        f"QPM N=11 poled/unpoled ratio {poled_over_unpoled:.2f} < 5.0 "
        f"(g1/(2/pi)={g1_ratio:.6f}, max_rel_err={max_rel_err:.4e})"
    )


def test_pockels_frequency_shift_both_signs():
    """
    Validate the small-signal electro-optic (Pockels) standing-wave frequency shift
    around a uniform static bias field ``+-E_b`` in a 3D periodic box.

    What is checked
    ---------------
    * A weak standing wave ``e cos(k z)`` (``e / E_b = 1e-4 <= 1e-3``, 32 cells per
      wavelength) superposed on a uniform static bias ``+-E_b`` (with
      ``delta = 2 chi2 E_b / eps = 0.01``) oscillates at the biased discrete leapfrog
      frequency ``omega(+-E_b)``.
    * Both frequency shifts ``omega(+E_b) - omega(0)`` and ``omega(-E_b) - omega(0)``
      agree with the exact discrete dispersion relation within ``3e-3`` relative.

    Reference
    ---------
    Exact 1D leapfrog dispersion relation with frozen small-signal permittivity
    ``eps_eff = eps +- 2 chi2_xxx E_b``:
    ``sin(k dz / 2) = sqrt(eps_eff) (dz / (c dt)) sin(omega dt / 2)``.

    Why the threshold
    -----------------
    With ``e / E_b = 1e-4``, higher-order harmonic distortion of the standing wave is
    ``O((e / E_b) * delta) ~ 1e-6``, allowing the linear Pockels shift ``O(delta)`` to
    be extracted to ``< 1e-6`` relative error (well within the ``3e-3`` gate).

    Control / mutation caught
    -------------------------
    Verifies opposite signs of the shift for ``+E_b`` and ``-E_b`` and rejects the
    ``d``-for-``chi^(2)`` mutant reference (half the frequency shift).
    """
    eps_r = 4.0
    # chi2 scaled up for test economy; delta = 2 * chi2 * E_b / eps_r = 0.01
    chi2_val = 4.0e-11
    delta = 0.01
    e_b = delta * eps_r / (2.0 * chi2_val)
    e_wave = 1.0e-4 * e_b

    n_xy = 3
    n_z = 32  # 32 cells per wavelength >= 20 for mode m = 1
    dz = 20.0e-9
    lz = n_z * dz
    m_mode = 1
    k_val = 2.0 * np.pi * m_mode / lz

    grid = wakis.GridFIT3D(
        0.0, n_xy * dz, 0.0, n_xy * dz, 0.0, lz, n_xy + 1, n_xy + 1, n_z + 1, verbose=0
    )
    mat = Chi2Material(eps_inf=eps_r, chi2_m_per_V=_diag_chi2(chi2_val), stencil="edge")

    def measure_frequency(bias_field: float) -> tuple[float, float]:
        solver = wakis.SolverFIT3D(
            grid,
            cfln=0.5,
            bc_low=["periodic", "periodic", "periodic"],
            bc_high=["periodic", "periodic", "periodic"],
            bg=[eps_r, 1.0, 0.0],
            verbose=0,
        )
        solver.add_nonlinear_material(mat, center=None, size=None)
        solver.one_step()
        solver.E.array[:] = 0.0
        solver.H.array[:] = 0.0
        z_nodes = grid.z
        profile = bias_field + e_wave * np.cos(k_val * z_nodes)
        for i in range(n_xy):
            for j in range(n_xy + 1):
                solver.E[i, j, :, "x"] = profile
        solver.E.array[np.asarray(solver.L.array) == 0.0] = 0.0
        solver.reset_nonlinear_state()

        dt = solver.dt
        eps_eff = eps_r + 2.0 * chi2_val * bias_field
        w_ref = float(
            (2.0 / dt)
            * np.arcsin((c * dt / (dz * np.sqrt(eps_eff))) * np.sin(0.5 * k_val * dz))
        )
        n_steps = round(20.0 * (2.0 * np.pi / w_ref) / dt)
        cos_kz = np.cos(k_val * z_nodes[:n_z])
        p = np.empty(n_steps + 1, dtype=float)
        p[0] = float(np.sum((solver.E[1, 1, :n_z, "x"] - bias_field) * cos_kz))
        for n in range(1, n_steps + 1):
            solver.one_step()
            p[n] = float(np.sum((solver.E[1, 1, :n_z, "x"] - bias_field) * cos_kz))

        t_arr = np.arange(n_steps + 1, dtype=float) * dt
        p_norm = p / p[0]
        res = least_squares(
            lambda params: params[0] * np.cos(params[1] * t_arr + params[2]) - p_norm,
            x0=[1.0, w_ref, 0.0],
            xtol=1.0e-15,
            ftol=1.0e-15,
            gtol=1.0e-15,
        )
        return float(res.x[1]), w_ref

    w0_fit, w0_ref = measure_frequency(0.0)
    wp_fit, wp_ref = measure_frequency(+e_b)
    wm_fit, wm_ref = measure_frequency(-e_b)

    dw_p_fit, dw_p_ref = wp_fit - w0_fit, wp_ref - w0_ref
    dw_m_fit, dw_m_ref = wm_fit - w0_fit, wm_ref - w0_ref
    assert dw_p_ref < 0.0 < dw_m_ref

    rel_err_p = abs(dw_p_fit - dw_p_ref) / abs(dw_p_ref)
    rel_err_m = abs(dw_m_fit - dw_m_ref) / abs(dw_m_ref)
    assert rel_err_p <= 3.0e-3, f"+E_b Pockels shift rel_err={rel_err_p:.4e} > 3e-3"
    assert rel_err_m <= 3.0e-3, f"-E_b Pockels shift rel_err={rel_err_m:.4e} > 3e-3"

    # Control / mutation check: d-for-chi2 mutant reference (half the shift) is rejected
    assert not np.isclose(dw_p_fit, 0.5 * dw_p_ref, rtol=0.2)
    assert not np.isclose(dw_m_fit, 0.5 * dw_m_ref, rtol=0.2)


def test_shg_self_convergence_second_order():
    """
    Validate second-order ``O(h^2)`` self-convergence of the SHG lock-in ratio
    ``r(h) = a_2 / a_1^2`` at 20, 40, and 80 cells per fundamental wavelength.

    What is checked
    ---------------
    * At each resolution ``N_lam in {20, 40, 80}`` with fixed Courant number
      (``dt`` proportional to ``dz``) and a fixed physical probe position ``10 * lambda_1``
      into a nondispersive crystal (``eps_r = 4``, ``delta = 1e-3``), the discrete
      coupled-wave law holds within 2 %.
    * The Richardson self-convergence order
      ``p = log2(|r_20 - r_40| / |r_40 - r_80|)`` lies in ``[1.7, 2.3]``.
    * Also computes and reports the continuum error against
      ``r_c = -i kappa_{sh,c} z`` and its observed convergence order.

    Reference
    ---------
    Second-order central leapfrog FIT + time-centred D-form nonlinear update
    ``r(h) = r_c + c_2 h^2 + O(h^4)``.

    Why the threshold
    -----------------
    A genuine second-order time-centred scheme yields ``p ~ 2.0`` (within ``[1.7, 2.3]``),
    whereas any first-order time-lagged ``chi^(2)`` update introduces an ``O(omega dt) = O(h)``
    defect that lowers ``p`` to ``~ 1.0``.

    Control / mutation caught
    -------------------------
    Verifies that a first-order time-lagged ``chi^(2)`` phase defect
    ``r_lagged(h) = r(h) * exp(-i omega dt)`` gives ``p_lagged < 1.7`` and fails the
    ``[1.7, 2.3]`` convergence order gate.
    """
    f0 = 200.0e12
    omega = 2.0 * np.pi * f0
    eps_r = 4.0
    lam1 = c / (f0 * np.sqrt(eps_r))
    # chi2 scaled up for test economy; delta = 2 * chi2 * E_drive / eps_r = 1e-3
    chi2_val = 4.0e-11
    e_drive = 5.0e7
    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps_r))
    mat = Chi2Material(eps_inf=eps_r, chi2_m_per_V=_diag_chi2(chi2_val), stencil="edge")

    ratios = {}
    dts = {}
    disc_errs = {}
    phase_errs = {}
    cont_errs = {}

    for n_ppw in (20, 40, 80):
        dz = lam1 / n_ppw
        steps_per_period = 4 * n_ppw  # fixed Courant ratio c * dt / dz = 0.5
        dt = 1.0 / (steps_per_period * f0)
        dts[n_ppw] = dt

        n_pre = 2 * n_ppw
        n_cryst = 18 * n_ppw
        n_post = 2 * n_ppw
        n_z = n_pre + n_cryst + n_post
        z_lo = -n_pre * dz

        # Nx = 4, Ny = 4 primal nodes -> 3 x 3 odd transverse physical cells
        grid = wakis.GridFIT3D(
            -0.5e-6,
            0.5e-6,
            -0.5e-6,
            0.5e-6,
            z_lo,
            z_lo + n_z * dz,
            4,
            4,
            n_z + 1,
            verbose=0,
        )
        solver = wakis.SolverFIT3D(
            grid,
            dt=dt,
            bc_low=["periodic", "periodic", "cpml"],
            bc_high=["periodic", "periodic", "cpml"],
            n_pml=10,
            bg=[eps_r, 1.0, 0.0],
            verbose=0,
        )
        l_cryst = n_cryst * dz
        solver.add_nonlinear_material(
            mat, center=(0.0, 0.0, 0.5 * l_cryst), size=(2.0e-6, 2.0e-6, l_cryst)
        )
        sheet = CurrentSource(
            ContinuousSource(frequency=f0, ramp_time=4.0 / f0),
            component="x",
            center=(0.0, 0.0, -1.0 * lam1),
            size=(1.0e-6, 1.0e-6, 0.0),
            amplitude=2.0 * e_drive / z_wave,
        )

        k_probe = n_pre + 10 * n_ppw
        z_p = float(solver.z[k_probe])
        assert np.isclose(z_p, 10.0 * lam1, rtol=1.0e-12, atol=0.0)

        k1 = fit_axis_wavenumber_rad_per_m(omega, eps_r, dt, dz)
        k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps_r, dt, dz)
        vp = max(omega / k1, (2.0 * omega) / k2)
        t_arr = (z_p + 1.0 * lam1) / (c / np.sqrt(eps_r))
        n_acc = 4 * steps_per_period
        n_t = 22 * steps_per_period
        t_start = (n_t - n_acc) * dt
        t_end = n_t * dt
        t_refl = (1.0 * lam1 + 2.0 * l_cryst - z_p) / vp
        assert t_start > t_arr
        assert t_end < t_refl

        idx = k_probe * solver.Nx * solver.Ny
        c1 = 0.0j
        c2 = 0.0j
        for n in range(n_t):
            sheet.update(solver, n * dt)
            solver.one_step()
            if n >= n_t - n_acc:
                t_e = (n + 1) * dt
                e_val = solver.E.array[idx]
                c1 += e_val * np.exp(-1j * omega * t_e)
                c2 += e_val * np.exp(-2j * omega * t_e)

        a1 = 2.0 * c1 / n_acc
        a2 = 2.0 * c2 / n_acc
        r_h = a2 / (a1**2)
        ratios[n_ppw] = r_h

        _, kappa_sh = shg_discrete_couplings_per_V(omega, k1, k2, chi2_val, dt, dz)
        dk = k2 - 2.0 * k1
        pred_a2 = kappa_sh * (abs(a1) ** 2) * abs(np.sin(0.5 * dk * z_p) / (0.5 * dk))
        disc_errs[n_ppw] = abs(abs(a2) - pred_a2) / pred_a2
        assert disc_errs[n_ppw] <= 0.02
        # Phase against the discrete law (spec 2.7, lock-in form): a one-step time lag of the
        # chi2 polarisation would shift it by 2 omega dt (>= 0.157 rad at these resolutions).
        r_disc = (
            -1j
            * kappa_sh
            * np.sin(0.5 * dk * z_p)
            / (0.5 * dk)
            * np.exp(-0.5j * dk * z_p)
        )
        phase_errs[n_ppw] = float(abs(np.angle(r_h / r_disc)))
        assert phase_errs[n_ppw] < 0.05, (n_ppw, phase_errs[n_ppw])

        kappa_c = shg_coupling_per_V(omega, chi2_val, np.sqrt(eps_r))
        r_c = -1j * kappa_c * z_p
        cont_errs[n_ppw] = float(abs(r_h - r_c) / abs(r_c))

    p_self = float(np.log2(abs(ratios[20] - ratios[40]) / abs(ratios[40] - ratios[80])))
    p_cont_20_40 = float(np.log2(cont_errs[20] / cont_errs[40]))
    p_cont_40_80 = float(np.log2(cont_errs[40] / cont_errs[80]))
    summary_msg = (
        f"p_self={p_self:.4f}; disc_errs={disc_errs}; phase_errs={phase_errs}; "
        f"cont_errs={cont_errs}; p_cont=({p_cont_20_40:.4f}, {p_cont_40_80:.4f})"
    )
    print(summary_msg)
    assert 1.7 <= p_self <= 2.3, summary_msg

    # Mutation check: a first-order (time-lagged by dt) chi2 update accumulates an
    # O(omega * dt * z_p / lam1) = O(h) error that drops the self-convergence order below 1.7
    r_lag = {
        n: ratios[n] * np.exp(-1j * omega * dts[n] * (z_p / lam1)) for n in (20, 40, 80)
    }
    p_lag = float(np.log2(abs(r_lag[20] - r_lag[40]) / abs(r_lag[40] - r_lag[80])))
    assert not (1.7 <= p_lag <= 2.3), (
        f"First-order lagged mutant order {p_lag:.4f} was not rejected"
    )


def test_energy_defect_identity_per_edge():
    """
    Validate the exact one-step staggered discrete energy identity on a 3D periodic
    grid with non-zero ``(chi2_xxx, chi2_yyy, chi2_zzz)`` and ``chi3``.

    What is checked
    ---------------
    * Linear control (``chi2 = chi3 = 0``): staggered leapfrog energy ``W^n`` from
      the test's own non-double-counted periodic quadrature is conserved to ``1e-12``
      relative over 200 steps.
    * Nonlinear run (``chi2_xxx != chi2_yyy != chi2_zzz != 0``, ``chi3 != 0``):
      ``|W^{n+1} - W^n - identity_rhs| <= 1e-11 * W^n`` on every step over 200 steps,
      while ``max |identity_rhs| > 1e-6 * W^0``.
    * In-test mutation: multiplying the registered group's ``chi2_aaa`` array by
      ``0.5`` (using ``d`` in place of ``chi^(2)``) while keeping ``chi^(2)`` in the
      energy functional over 20 steps causes the max relative identity residual
      (measured ``2.9380e-4``) to exceed ``1e3 * 1e-11`` (1000x the ``1e-11``
      identity gate).

    Reference
    ---------
    Exact one-step periodic leapfrog energy variation (spec section 2.4):
    ``W^{n+1} - W^n = eps_0 sum_e V_e w_e [ (1/6) chi2_aaa dE^3 + (1/2) chi3 E_bar dE^3 ]``
    with ``dE = E^{n+1} - E^n`` and ``E_bar = (E^{n+1} + E^n) / 2``.

    Why the threshold
    -----------------
    The identity holds algebraically to Newton solver / IEEE-754 round-off
    (``~ 1e-15 * W``), gated at ``1e-11 * W`` while the nonlinear defect term itself
    exceeds ``1e-6 * W``.

    Control / mutation caught
    -------------------------
    Catches double-counting of periodic terminal copy rows, missing cubic/quartic
    energy terms, and the factor-of-2 ``d``-vs-``chi^(2)`` mutation on ``chi2_aaa``.
    """
    eps_r = 4.0
    cell = 20.0e-9
    # 5 x 6 x 7 physical cells -> Nx = 6, Ny = 7, Nz = 8 primal nodes
    grid = wakis.GridFIT3D(
        0.0, 5 * cell, 0.0, 6 * cell, 0.0, 7 * cell, 6, 7, 8, verbose=0
    )

    def make_solver(material=None):
        s = wakis.SolverFIT3D(
            grid,
            cfln=0.5,
            bc_low=["periodic", "periodic", "periodic"],
            bc_high=["periodic", "periodic", "periodic"],
            bg=[eps_r, 1.0, 0.0],
            verbose=0,
        )
        if material is not None:
            s.add_nonlinear_material(material, center=None, size=None)
        return s

    # Independent periodic cell-volume quadrature from solver.L, solver.itA, solver.tL, solver.iA
    # (solver zeroes dual lengths tL and inverse dual areas itA on terminal periodic copy planes,
    # preventing double counting of periodic boundary rows).
    def quadrature_volumes(s):
        l_arr = s.L.toarray()
        ita_arr = s.itA.toarray()
        tl_arr = s.tL.toarray()
        ia_arr = s.iA.toarray()
        v_e = l_arr * np.divide(
            1.0, ita_arr, out=np.zeros_like(ita_arr), where=ita_arr != 0.0
        )
        v_h = tl_arr * np.divide(
            1.0, ia_arr, out=np.zeros_like(ia_arr), where=ia_arr != 0.0
        )
        return v_e, v_h

    def init_periodic(s, amp: float, seed: int, v_e_arr: np.ndarray) -> None:
        s.one_step()
        rng = np.random.default_rng(seed)
        e0 = amp * rng.uniform(-1.0, 1.0, s.E.array.shape[0])
        e0[v_e_arr == 0.0] = 0.0
        s.E.array[:] = e0
        s.H.array[:] = 0.0
        ex, ey, ez = s.E.to_matrix("x"), s.E.to_matrix("y"), s.E.to_matrix("z")
        ey[-1, :, :] = ey[0, :, :]
        ez[-1, :, :] = ez[0, :, :]
        ex[:, -1, :] = ex[:, 0, :]
        ez[:, -1, :] = ez[:, 0, :]
        ex[:, :, -1] = ex[:, :, 0]
        ey[:, :, -1] = ey[:, :, 0]
        if getattr(s, "_nonlinear_groups", None):
            s.reset_nonlinear_state()

    # 1. Linear control (chi2 = chi3 = 0)
    s_lin = make_solver(None)
    v_e, v_h = quadrature_volumes(s_lin)
    amp = 2.5e9
    init_periodic(s_lin, amp, seed=23, v_e_arr=v_e)
    e_lin = [s_lin.E.array.copy()]
    h_lin = [s_lin.H.array.copy()]
    for _ in range(201):
        s_lin.one_step()
        e_lin.append(s_lin.E.array.copy())
        h_lin.append(s_lin.H.array.copy())

    w_lin = [
        float(
            0.5 * mu_0 * np.sum(v_h * h_lin[n + 1] * h_lin[n])
            + 0.5 * epsilon_0 * eps_r * np.sum(v_e * (e_lin[n] ** 2))
        )
        for n in range(201)
    ]
    w0_lin = w_lin[0]
    assert w0_lin > 0.0
    max_lin_drift = max(abs(w - w0_lin) / w0_lin for w in w_lin)
    assert max_lin_drift <= 1.0e-12

    # 2. Nonlinear chi2 + chi3 energy defect identity over 200 steps
    chi = _diag_chi2(4.0e-11, -2.5e-11, 3.2e-11)
    chi3 = 2.0e-21
    mat = Chi2Material(eps_inf=eps_r, chi2_m_per_V=chi, chi3=chi3, stencil="edge")
    s_nl = make_solver(mat)
    init_periodic(s_nl, amp, seed=23, v_e_arr=v_e)

    n_nodes = s_nl.N
    chi2_full = np.repeat([chi[0, 0, 0], chi[1, 1, 1], chi[2, 2, 2]], n_nodes)
    w_full = np.zeros(3 * n_nodes, dtype=float)
    grp = s_nl._nonlinear_groups[0]
    w_full[grp["idx_host"]] = grp["weight"]

    def compute_w(e_vec, h_minus, h_plus):
        e_density = epsilon_0 * (
            0.5 * eps_r * (e_vec**2)
            + (2.0 / 3.0) * w_full * chi2_full * (e_vec**3)
            + 0.75 * w_full * chi3 * (e_vec**4)
        )
        return float(
            0.5 * mu_0 * np.sum(v_h * h_plus * h_minus) + np.sum(v_e * e_density)
        )

    e_nl = [s_nl.E.array.copy()]
    h_nl = [s_nl.H.array.copy()]
    for _ in range(201):
        s_nl.one_step()
        e_nl.append(s_nl.E.array.copy())
        h_nl.append(s_nl.H.array.copy())

    w_nl = [compute_w(e_nl[n], h_nl[n], h_nl[n + 1]) for n in range(201)]
    w_init = w_nl[0]
    identity_gate = 1.0e-11
    max_rel_defect = 0.0
    max_rel_rhs = 0.0

    for n in range(200):
        de = e_nl[n + 1] - e_nl[n]
        ebar = 0.5 * (e_nl[n + 1] + e_nl[n])
        identity_rhs = float(
            epsilon_0
            * np.sum(
                v_e
                * w_full
                * ((1.0 / 6.0) * chi2_full * (de**3) + 0.5 * chi3 * ebar * (de**3))
            )
        )
        rel_defect = abs((w_nl[n + 1] - w_nl[n]) - identity_rhs) / abs(w_nl[n])
        rel_rhs = abs(identity_rhs) / abs(w_init)
        max_rel_defect = max(max_rel_defect, rel_defect)
        max_rel_rhs = max(max_rel_rhs, rel_rhs)
        assert rel_defect <= identity_gate

    assert max_rel_rhs > 1.0e-6

    # 3. In-test mutation: multiply registered group's chi2_aaa by 0.5 while test's W keeps chi2
    s_mut = make_solver(mat)
    init_periodic(s_mut, amp, seed=23, v_e_arr=v_e)
    s_mut._nonlinear_groups[0]["chi2_aaa"] = (
        0.5 * s_mut._nonlinear_groups[0]["chi2_aaa"]
    )
    e_mut = [s_mut.E.array.copy()]
    h_mut = [s_mut.H.array.copy()]
    for _ in range(21):
        s_mut.one_step()
        e_mut.append(s_mut.E.array.copy())
        h_mut.append(s_mut.H.array.copy())

    w_mut = [compute_w(e_mut[n], h_mut[n], h_mut[n + 1]) for n in range(21)]
    mut_max_rel_res = 0.0
    for n in range(20):
        de_m = e_mut[n + 1] - e_mut[n]
        ebar_m = 0.5 * (e_mut[n + 1] + e_mut[n])
        rhs_m = float(
            epsilon_0
            * np.sum(
                v_e
                * w_full
                * (
                    (1.0 / 6.0) * chi2_full * (de_m**3)
                    + 0.5 * chi3 * ebar_m * (de_m**3)
                )
            )
        )
        rel_res_m = abs((w_mut[n + 1] - w_mut[n]) - rhs_m) / abs(w_mut[n])
        mut_max_rel_res = max(mut_max_rel_res, rel_res_m)

    print(
        f"energy_defect_identity: max_rel_defect={max_rel_defect:.4e}, "
        f"mut_max_rel_res={mut_max_rel_res:.4e}"
    )
    assert mut_max_rel_res > 1.0e3 * identity_gate


def test_amplitude_dependent_cfl():
    """
    Validate the frozen-coefficient amplitude-dependent CFL stability boundary
    ``nu = c dt sqrt(3 / dx^2) <= sqrt(eps - 2 chi2 E_b)`` on a 6x6x6 periodic box.

    What is checked
    ---------------
    * On an even ``6 x 6 x 6`` periodic cubic grid (supporting the Nyquist mode) with
      ``chi2_xxx = chi2_yyy = chi2_zzz = chi``, ``eps = 4``, and uniform static bias
      ``E = (-E_b, -E_b, -E_b)`` where ``2 chi E_b / eps = 0.3`` (``eps_eff = 2.8``)
      plus a ``1e-6`` random perturbation:
      - At ``nu = 0.95 * sqrt(eps_eff)``: ``max|E - E_bias|`` stays below ``10x`` its
        initial value over 300 steps.
      - At ``nu = 1.05 * sqrt(eps_eff)`` (still below the linear limit ``sqrt(eps) = 2``):
        the perturbation grows by ``> 1e3`` within 300 steps before any
        ``FloatingPointError``.
      - Control: the same ``dt`` (``nu = 1.05 * sqrt(eps_eff)``) with ``+E_b``
        (``eps_eff = eps + 2 chi E_b = 5.2``) stays bounded (``< 10x``) over 300 steps.
      - Consistency: ``material.is_stable(dt, courant=nu, max_E=sqrt(3) * E_b)`` is
        ``False`` for the unstable configuration.

    Reference
    ---------
    Frozen-coefficient leapfrog stability condition ``nu <= sqrt(eps_eff)`` with
    ``eps_eff = eps + 2 chi2_aaa E_b``.

    Why the threshold
    -----------------
    At ``nu = 1.05 * sqrt(eps_eff)``, the 3D Nyquist mode has amplification factor
    ``|lambda| ~ 1.05 + sqrt(1.05^2 - 1) ~ 1.37`` per step, growing by ``> 1e3`` in
    ``~ 22`` steps while the stable runs oscillate with bounded standing-wave factor
    ``< 10``.

    Control / mutation caught
    -------------------------
    Reversing the bias sign to ``+E_b`` raises ``eps_eff`` and stabilizes the same
    ``dt``, proving the instability is driven by the ``chi^(2)`` effective
    permittivity shift rather than linear CFL violation.
    """
    eps_r = 4.0
    chi = 4.0e-11
    delta = 0.3
    e_b = delta * eps_r / (2.0 * chi)
    eps_eff = eps_r - 2.0 * chi * e_b

    n_cell = 6  # even cell count per axis -> 7 primal nodes
    dx = 20.0e-9
    grid = wakis.GridFIT3D(
        0.0,
        n_cell * dx,
        0.0,
        n_cell * dx,
        0.0,
        n_cell * dx,
        n_cell + 1,
        n_cell + 1,
        n_cell + 1,
        verbose=0,
    )
    mat = Chi2Material(
        eps_inf=eps_r, chi2_m_per_V=_diag_chi2(chi, chi, chi), stencil="edge"
    )

    def run_cfl_case(
        nu: float, sign_bias: float, seed: int = 42
    ) -> tuple[float, float]:
        dt = float(nu * dx / (c * np.sqrt(3.0)))
        solver = wakis.SolverFIT3D(
            grid,
            dt=dt,
            bc_low=["periodic", "periodic", "periodic"],
            bc_high=["periodic", "periodic", "periodic"],
            bg=[eps_r, 1.0, 0.0],
            verbose=0,
        )
        solver.add_nonlinear_material(mat, center=None, size=None)
        solver.one_step()

        rng = np.random.default_rng(seed)
        bias_val = sign_bias * e_b
        active_mask = np.asarray(solver.L.array) > 0.0
        solver.E.array[:] = 0.0
        solver.H.array[:] = 0.0
        for comp in ("x", "y", "z"):
            pert = (1.0e-6 * e_b) * rng.uniform(-1.0, 1.0, (n_cell, n_cell, n_cell))
            arr = np.empty((n_cell + 1, n_cell + 1, n_cell + 1), dtype=float)
            arr[:n_cell, :n_cell, :n_cell] = bias_val + pert
            arr[n_cell, :, :] = arr[0, :, :]
            arr[:, n_cell, :] = arr[:, 0, :]
            arr[:, :, n_cell] = arr[:, :, 0]
            solver.E[:, :, :, comp] = arr
        solver.E.array[~active_mask] = 0.0
        solver.reset_nonlinear_state()

        init_dev = float(np.max(np.abs(solver.E.array[active_mask] - bias_val)))
        max_growth = 1.0
        for _ in range(300):
            solver.one_step()
            dev = float(np.max(np.abs(solver.E.array[active_mask] - bias_val)))
            growth = dev / init_dev
            max_growth = max(max_growth, growth)
            if max_growth > 1.0e3:
                break
        return max_growth, dt

    nu_stable = 0.95 * np.sqrt(eps_eff)
    nu_unstable = 1.05 * np.sqrt(eps_eff)
    assert nu_unstable < np.sqrt(eps_r)

    growth_stable, _ = run_cfl_case(nu_stable, -1.0)
    growth_unstable, dt_unstable = run_cfl_case(nu_unstable, -1.0)
    growth_control, _ = run_cfl_case(nu_unstable, +1.0)

    assert growth_stable < 10.0, f"Stable CFL run grew by {growth_stable:.3f}x >= 10x"
    assert growth_unstable > 1.0e3, (
        f"Unstable CFL run grew by only {growth_unstable:.3e}x <= 1e3"
    )
    assert growth_control < 10.0, (
        f"+E_b control CFL run grew by {growth_control:.3f}x >= 10x"
    )
    assert not mat.is_stable(dt_unstable, courant=nu_unstable, max_E=np.sqrt(3.0) * e_b)


def test_dispersive_chi2_weak_limit_scales_with_amplitude():
    """
    Validate weak-limit quadratic scaling of a dispersive ``Chi2Material`` slab
    relative to a linear dispersive ``KerrMaterial(chi3=0)`` slab with the same pole.

    What is checked
    ---------------
    * Propagating a continuous-wave pulse through a ``Chi2Material`` slab with a
      Lorentz pole vs a ``KerrMaterial(chi3=0)`` slab with the identical pole gives a
      relative max electric-field difference ``> 1e-8`` that doubles (ratio in
      ``[1.9, 2.1]``) when the drive amplitude doubles.

    Reference
    ---------
    Perturbation expansion ``E = E^(1) + E^(2) + ...`` where ``E^(1) propto A`` and
    ``E^(2) propto chi^(2) A^2``, so ``max|E - E_lin| / max|E_lin| propto A``.

    Why the threshold
    -----------------
    At ``delta ~ 1e-6``, the relative ``chi^(2)`` correction is ``~ 1.3e-6 >> 1e-8``
    (well above floating-point round-off) while depletion is ``O(delta^2) ~ 1e-12``,
    giving a doubling ratio within ``1e-4`` of ``2.0`` (gated in ``[1.9, 2.1]``).

    Control / mutation caught
    -------------------------
    Catches missing dispersive-pole integration on ``Chi2Material`` (which would make
    the difference ``O(1)`` and amplitude-independent, ratio ``~ 1.0``) or pure
    ``chi^(3)`` scaling (which would give ratio ``~ 4.0``).
    """
    f0 = 200.0e12
    eps_inf = 2.25
    pole = Lorentz(delta_eps=1.2, omega_0=2.0 * np.pi * 3.0 * f0, gamma=0.0)
    chi2_val = 4.0e-11
    mat_chi2 = Chi2Material(
        eps_inf=eps_inf, chi2_m_per_V=_diag_chi2(chi2_val), poles=[pole], stencil="edge"
    )
    mat_lin = KerrMaterial(eps_inf=eps_inf, chi3=0.0, poles=[pole], coupling="edge")

    dz = 20.0e-9
    n_z = 80
    grid = wakis.GridFIT3D(
        -0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, 0.0, n_z * dz, 4, 4, n_z + 1, verbose=0
    )
    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps_inf))

    def relative_diff_for_amplitude(amp: float) -> float:
        s_nl = wakis.SolverFIT3D(
            grid,
            cfln=0.5,
            bc_low=["periodic", "periodic", "cpml"],
            bc_high=["periodic", "periodic", "cpml"],
            n_pml=10,
            bg=[eps_inf, 1.0, 0.0],
            verbose=0,
        )
        s_lin = wakis.SolverFIT3D(
            grid,
            cfln=0.5,
            bc_low=["periodic", "periodic", "cpml"],
            bc_high=["periodic", "periodic", "cpml"],
            n_pml=10,
            bg=[eps_inf, 1.0, 0.0],
            verbose=0,
        )
        center = (0.0, 0.0, 40 * dz)
        size = (2.0e-6, 2.0e-6, 30 * dz)
        s_nl.add_nonlinear_material(mat_chi2, center=center, size=size)
        s_lin.add_nonlinear_material(mat_lin, center=center, size=size)

        src_nl = CurrentSource(
            ContinuousSource(frequency=f0, ramp_time=2.0 / f0),
            component="x",
            center=(0.0, 0.0, 15 * dz),
            size=(1.0e-6, 1.0e-6, 0.0),
            amplitude=2.0 * amp / z_wave,
        )
        src_lin = CurrentSource(
            ContinuousSource(frequency=f0, ramp_time=2.0 / f0),
            component="x",
            center=(0.0, 0.0, 15 * dz),
            size=(1.0e-6, 1.0e-6, 0.0),
            amplitude=2.0 * amp / z_wave,
        )
        for n in range(150):
            t = n * s_nl.dt
            src_nl.update(s_nl, t)
            src_lin.update(s_lin, t)
            s_nl.one_step()
            s_lin.one_step()
        return float(
            np.max(np.abs(s_nl.E.array - s_lin.E.array)) / np.max(np.abs(s_lin.E.array))
        )

    diff_1 = relative_diff_for_amplitude(1.0e6)
    diff_2 = relative_diff_for_amplitude(2.0e6)
    ratio = diff_2 / diff_1

    assert diff_1 > 1.0e-8
    assert diff_2 > 1.0e-8
    assert 1.9 <= ratio <= 2.1, (
        f"Weak-limit scaling ratio {ratio:.6f} not in [1.9, 2.1]"
    )
    # Control / mutation check: amplitude-independent (1.0) or cubic Kerr (4.0) ratios rejected
    assert not np.isclose(ratio, 1.0, rtol=0.2)
    assert not np.isclose(ratio, 4.0, rtol=0.2)


def test_kerr_chi2_dispersive_groups_compose_in_one_step():
    """
    Validate one-step composition of disjoint ``KerrMaterial``, ``Chi2Material``,
    and ``DispersiveMaterial`` regions in the same periodic box.

    What is checked
    ---------------
    * In a ``5 x 6 x 7`` physical-cell periodic box holding disjoint ``DispersiveMaterial``,
      ``KerrMaterial``, and ``Chi2Material(chi2 + chi3)`` boxes initialized from the same
      random ``E^n``, after one step:
      - On each nonlinear group's rows, the per-edge D-form algebraic identity holds
        to ``<= 1e-11`` relative.
      - On all rows outside the nonlinear groups (including the ``DispersiveMaterial``
        rows), ``E^{n+1}`` equals bitwise a twin solver containing only the
        ``DispersiveMaterial`` box.

    Reference
    ---------
    Per-edge D-form update ``eps_e (E_1 - E_0) + w chi2_aaa (E_1^2 - E_0^2) +
    w chi3 (E_1^3 - E_0^3) = eps_s (E_* - E_0)``.

    Why the threshold
    -----------------
    The local polynomial solver satisfies the D-form equation to ``<= 1e-11`` relative,
    and rows outside ``_nonlinear_groups`` are untouched by ``_apply_nonlinear_groups``
    (bitwise identical).

    Control / mutation caught
    -------------------------
    Verifies that omitting the ``chi^(2)`` or ``chi^(3)`` term on the nonlinear group
    rows violates the ``1e-11`` identity by ``> 1e-3``.
    """
    cell = 20.0e-9
    eps_r = 4.0
    # 5 x 6 x 7 physical cells -> 6, 7, 8 primal nodes
    grid = wakis.GridFIT3D(
        0.0, 5 * cell, 0.0, 6 * cell, 0.0, 7 * cell, 6, 7, 8, verbose=0
    )
    s_comp = wakis.SolverFIT3D(
        grid,
        cfln=0.5,
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[eps_r, 1.0, 0.0],
        verbose=0,
    )
    s_twin = wakis.SolverFIT3D(
        grid,
        cfln=0.5,
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[eps_r, 1.0, 0.0],
        verbose=0,
    )

    disp_mat = DispersiveMaterial(
        eps_inf=eps_r,
        poles=[Lorentz(delta_eps=1.0, omega_0=2.0 * np.pi * 200.0e12, gamma=0.0)],
    )
    kerr_mat = KerrMaterial(eps_inf=eps_r, chi3=3.0e-21, coupling="edge")
    chi2_mat = Chi2Material(
        eps_inf=eps_r,
        chi2_m_per_V=_diag_chi2(4.0e-11, -2.0e-11, 3.0e-11),
        chi3=2.0e-21,
        stencil="edge",
    )

    s_comp.add_dispersive_material(
        disp_mat,
        center=(2.5 * cell, 3.0 * cell, 1.0 * cell),
        size=(3.0 * cell, 4.0 * cell, 1.0 * cell),
    )
    s_twin.add_dispersive_material(
        disp_mat,
        center=(2.5 * cell, 3.0 * cell, 1.0 * cell),
        size=(3.0 * cell, 4.0 * cell, 1.0 * cell),
    )
    s_comp.add_nonlinear_material(
        kerr_mat,
        center=(2.5 * cell, 3.0 * cell, 3.0 * cell),
        size=(3.0 * cell, 4.0 * cell, 1.0 * cell),
    )
    s_comp.add_nonlinear_material(
        chi2_mat,
        center=(2.5 * cell, 3.0 * cell, 5.0 * cell),
        size=(3.0 * cell, 4.0 * cell, 1.0 * cell),
    )

    disp_rows = set(s_comp._dispersive_groups[0]["idx_host"].tolist())
    kerr_rows = set(s_comp._nonlinear_groups[0]["idx_host"].tolist())
    chi2_rows = set(s_comp._nonlinear_groups[1]["idx_host"].tolist())
    assert len(disp_rows) > 0 and len(kerr_rows) > 0 and len(chi2_rows) > 0
    assert disp_rows.isdisjoint(kerr_rows)
    assert disp_rows.isdisjoint(chi2_rows)
    assert kerr_rows.isdisjoint(chi2_rows)

    e0 = _start_periodic([s_comp, s_twin], amplitude=2.0e9, seed=19)
    s_comp.one_step()
    s_twin.one_step()
    e1 = s_comp.E.array
    e_star = s_twin.E.array

    for grp in s_comp._nonlinear_groups:
        rows = grp["idx_host"]
        w = grp["weight"]
        chi2_a = 0.0 if grp["chi2_aaa"] is None else grp["chi2_aaa"]
        chi3_v = grp["material"].chi3
        eps_s = grp["eps_s"]
        eps_e = grp["eps_e"]
        rhs = eps_s * (e_star[rows] - e0[rows])
        lhs = (
            eps_e * (e1[rows] - e0[rows])
            + w * chi2_a * (e1[rows] ** 2 - e0[rows] ** 2)
            + w * chi3_v * (e1[rows] ** 3 - e0[rows] ** 3)
        )
        scale = float(np.max(np.abs(rhs)))
        assert scale > 0.0
        assert float(np.max(np.abs(lhs - rhs)) / scale) <= 1.0e-11
        # Control / mutation check: linear lhs alone disagrees by > 1e-3
        assert (
            float(np.max(np.abs(eps_e * (e1[rows] - e0[rows]) - rhs)) / scale) > 1.0e-3
        )

    outside_mask = np.ones(e0.size, dtype=bool)
    outside_mask[list(kerr_rows | chi2_rows)] = False
    assert np.array_equal(e1[outside_mask], e_star[outside_mask])


def test_chi2_paints_over_dispersive_rows():
    """
    Validate that registering a ``Chi2Material`` box overlapping half of an existing
    ``DispersiveMaterial`` box removes the overlapped rows from ``_dispersive_groups``
    and applies the ``Chi2Material`` permittivity and nonlinearity on those rows.

    What is checked
    ---------------
    * After adding a ``DispersiveMaterial`` box and then a ``Chi2Material`` box
      overlapping half of it:
      - No row of ``solver._nonlinear_groups[0]['idx_host']`` remains in any
        ``solver._dispersive_groups[*]['idx_host']``.
      - On the ``Chi2Material`` rows, the one-step D-form identity holds to ``<= 1e-11``
        with the ``Chi2Material``'s relative permittivity ``eps_inf = 5.5``.

    Reference
    ---------
    Last-writer-wins edge ownership in ``_add_nonlinear_edges`` and per-edge D-form
    update with ``eps_e = (1 - w) eps_s + w eps_inf``.

    Why the threshold
    -----------------
    Exact algebraic identity on the painted rows holds to ``~ 1e-15`` relative
    (gated at ``1e-11``), whereas using the old dispersive/background permittivity
    ``eps_r = 4.0`` fails by ``> 1e-1``.

    Control / mutation caught
    -------------------------
    Catches duplicate update of overlapped rows by both ``_dispersive_groups`` and
    ``_nonlinear_groups``, as well as failure to apply ``chi2_mat.eps_inf``.
    """
    cell = 20.0e-9
    eps_bg = 4.0
    eps_chi2 = 5.5
    grid = wakis.GridFIT3D(
        0.0, 5 * cell, 0.0, 6 * cell, 0.0, 7 * cell, 6, 7, 8, verbose=0
    )
    s_nl = wakis.SolverFIT3D(
        grid,
        cfln=0.5,
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[eps_bg, 1.0, 0.0],
        verbose=0,
    )
    s_lin = wakis.SolverFIT3D(
        grid,
        cfln=0.5,
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[eps_bg, 1.0, 0.0],
        verbose=0,
    )

    disp_mat = DispersiveMaterial(
        eps_inf=eps_bg,
        poles=[Lorentz(delta_eps=1.5, omega_0=2.0 * np.pi * 200.0e12, gamma=0.0)],
    )
    chi2_mat = Chi2Material(
        eps_inf=eps_chi2,
        chi2_m_per_V=_diag_chi2(4.0e-11, -2.0e-11, 3.0e-11),
        chi3=2.0e-21,
        stencil="edge",
    )

    s_nl.add_dispersive_material(
        disp_mat,
        center=(2.5 * cell, 3.0 * cell, 2.5 * cell),
        size=(3.0 * cell, 4.0 * cell, 3.0 * cell),
    )
    n_disp_before = int(s_nl._dispersive_groups[0]["idx_host"].size)
    s_nl.add_nonlinear_material(
        chi2_mat,
        center=(2.5 * cell, 3.0 * cell, 4.0 * cell),
        size=(3.0 * cell, 4.0 * cell, 3.0 * cell),
    )

    chi2_rows = set(s_nl._nonlinear_groups[0]["idx_host"].tolist())
    assert len(chi2_rows) > 0
    for d_grp in s_nl._dispersive_groups:
        disp_rows_after = set(d_grp["idx_host"].tolist())
        assert disp_rows_after.isdisjoint(chi2_rows)
        assert len(disp_rows_after) < n_disp_before

    e0 = _start_periodic([s_nl, s_lin], amplitude=2.0e9, seed=29)
    s_nl.one_step()
    s_lin.one_step()

    grp = s_nl._nonlinear_groups[0]
    rows = grp["idx_host"]
    w = grp["weight"]
    eps_s = grp["eps_s"]
    eps_e = grp["eps_e"]
    assert np.allclose(eps_e[w == 1.0], eps_chi2, rtol=0.0, atol=1.0e-14)

    e1 = s_nl.E.array[rows]
    e_star = s_lin.E.array[rows]
    e0_r = e0[rows]
    rhs = eps_s * (e_star - e0_r)
    lhs = (
        eps_e * (e1 - e0_r)
        + w * grp["chi2_aaa"] * (e1**2 - e0_r**2)
        + w * chi2_mat.chi3 * (e1**3 - e0_r**3)
    )
    scale = float(np.max(np.abs(rhs)))
    assert scale > 0.0
    assert float(np.max(np.abs(lhs - rhs)) / scale) <= 1.0e-11

    # Mutation check: evaluating lhs with background eps_bg instead of eps_e fails
    lhs_wrong_eps = (
        eps_bg * (e1 - e0_r)
        + w * grp["chi2_aaa"] * (e1**2 - e0_r**2)
        + w * chi2_mat.chi3 * (e1**3 - e0_r**3)
    )
    assert float(np.max(np.abs(lhs_wrong_eps - rhs)) / scale) > 1.0e-1


def test_chi2_guards():
    """
    Validate ``Chi2Material`` constructor and ``SolverFIT3D`` registration guards.

    What is checked
    ---------------
    * Omitting both ``d_pm_per_V`` and ``chi2_m_per_V`` raises ``ValueError``.
    * Passing ``kleinman='allow'`` raises ``ValueError``.
    * Passing ``coupling='cell'`` raises ``ValueError``.
    * Registering ``Chi2Material(..., stencil='edge')`` on a solver with
      ``scheme='tete'`` raises ``NotImplementedError``.

    Reference
    ---------
    Input validation contracts in ``wakis/chi2.py`` and ``wakis/nonlinear.py``.

    Why the threshold
    -----------------
    Invalid configurations must fail fast with descriptive exceptions before any
    time-stepping occurs.

    Control / mutation caught
    -------------------------
    Verifies that a valid ``Chi2Material(..., stencil='edge')`` succeeds on the
    default ``scheme='yee'`` solver on the same grid.
    """
    chi_valid = _diag_chi2(4.0e-11)

    with pytest.raises(ValueError, match="One of d_pm_per_V"):
        Chi2Material(eps_inf=4.0, stencil="edge")

    with pytest.raises(ValueError, match="kleinman"):
        Chi2Material(
            eps_inf=4.0, chi2_m_per_V=chi_valid, kleinman="allow", stencil="edge"
        )

    with pytest.raises(ValueError, match="coupling='edge'"):
        Chi2Material(
            eps_inf=4.0, chi2_m_per_V=chi_valid, coupling="cell", stencil="edge"
        )

    mat = Chi2Material(eps_inf=4.0, chi2_m_per_V=chi_valid, stencil="edge")
    cell = 20.0e-9
    # 3 x 3 x 3 physical cells -> 4, 4, 4 primal nodes; dx = dy = 2 * dz satisfies tete magic step
    grid = wakis.GridFIT3D(
        0.0, 6 * cell, 0.0, 6 * cell, 0.0, 3 * cell, 4, 4, 4, verbose=0
    )
    solver_tete = wakis.SolverFIT3D(
        grid,
        scheme="tete",
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[4.0, 1.0, 0.0],
        verbose=0,
    )
    with pytest.raises(NotImplementedError, match="scheme='tete'"):
        solver_tete.add_nonlinear_material(mat, center=None, size=None)

    # Control: scheme='yee' on the same grid accepts the material
    solver_yee = wakis.SolverFIT3D(
        grid,
        scheme="yee",
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[4.0, 1.0, 0.0],
        verbose=0,
    )
    solver_yee.add_nonlinear_material(mat, center=None, size=None)
    assert len(solver_yee._nonlinear_groups) == 1

    with pytest.raises(ValueError, match="non-negative integer"):
        shg_lattice_green_sum_m(1.0e7, 2.1e7, 20.0e-9, -1)
    with pytest.raises(ValueError, match="non-negative integer"):
        shg_lattice_green_sum_m(1.0e7, 2.1e7, 20.0e-9, 1.5)
    with pytest.raises(ValueError, match="not bool"):
        shg_lattice_green_sum_m(1.0e7, 2.1e7, 20.0e-9, True)
    with pytest.raises(ValueError, match="strictly positive"):
        shg_lattice_green_sum_m(0.0, 2.1e7, 20.0e-9, 5)
    with pytest.raises(ValueError, match="strictly positive"):
        shg_lattice_green_sum_m(1.0e7, 2.1e7, 0.0, 5)
    with pytest.raises(ValueError, match="non-zero"):
        shg_lattice_green_sum_m(1.0e7, 2.0e7, 20.0e-9, 5)
