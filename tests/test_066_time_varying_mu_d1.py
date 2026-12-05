# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Regression tests for D1: time-varying permeability ``mu_r(t)`` and magnetic
conductivity ``sigma_m(t)`` applied at the ``H^(n+1/2)`` constitutive level
before ``_update_E`` advances ``E^(n+1)``.
"""

import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from wakis import GridFIT3D, SolverFIT3D
from wakis.time_varying import StepProfile, TimeVaryingMaterial


def _make_1d_solver(nz=45, lz=1.8, eps_init=2.25, mu_init=1.0, cfln=0.2):
    """
    Build a 1D periodic ``SolverFIT3D`` along ``z`` (``Ex``, ``Hy`` polarization).

    Parameters
    ----------
    nz : int, optional
        Number of primal cells along ``z`` [-]. Default is 45.
    lz : float, optional
        Domain length along ``z`` [m]. Default is 1.8.
    eps_init : float, optional
        Initial relative permittivity ``eps_r`` [-]. Default is 2.25.
    mu_init : float, optional
        Initial relative permeability ``mu_r`` [-]. Default is 1.0.
    cfln : float, optional
        Courant number [-]. Default is 0.2.

    Returns
    -------
    SolverFIT3D
        Configured 1D periodic solver instance.
    """
    grid = GridFIT3D(
        -0.05,
        0.05,
        -0.05,
        0.05,
        0.0,
        lz,
        2,
        2,
        nz + 1,
        verbose=0,
    )
    return SolverFIT3D(
        grid,
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[eps_init, mu_init],
        cfln=cfln,
        verbose=0,
    )


def _seed_travelling_wave(solver, k_z, eps_r, mu_r=1.0, amp=1.0):
    """
    Seed a forward-travelling Yee eigenmode along ``+z`` at ``t = 0``
    (``E^0`` [V/m], ``H^(-1/2)`` [A/m]).

    Parameters
    ----------
    solver : SolverFIT3D
        Target 1D periodic solver instance.
    k_z : float
        Spatial wavenumber along ``z`` [rad/m].
    eps_r : float
        Relative permittivity [-].
    mu_r : float, optional
        Relative permeability [-]. Default is 1.0.
    amp : float, optional
        Electric field amplitude [V/m]. Default is 1.0.

    Returns
    -------
    z_e : ndarray
        Primal electric-node coordinates along ``z`` [m].
    omega_disc : float
        Discrete Yee angular frequency [rad/s].
    z_imp : float
        Wave impedance [Ohm].
    """
    dz = float(solver.grid.dz[0])
    n_cells = solver.Nz - 1
    dt = float(solver.dt)
    z_e_all = np.arange(solver.Nz) * dz
    z_h = (np.arange(n_cells) + 0.5) * dz

    v_p = c_light / np.sqrt(eps_r * mu_r)
    sin_arg = v_p * dt / dz * np.sin(0.5 * k_z * dz)
    omega_disc = 2.0 / dt * np.arcsin(sin_arg)
    eta_0 = np.sqrt(mu_0 / eps_0)
    z_imp = eta_0 * np.sqrt(mu_r / eps_r)

    solver.E[:, :, :, "x"] = amp * np.cos(k_z * z_e_all)
    solver.H[:, :, :n_cells, "y"] = (amp / z_imp) * np.cos(
        k_z * z_h + 0.5 * omega_disc * dt
    )
    return z_e_all[:n_cells], omega_disc, z_imp


@pytest.mark.parametrize("mu_s,mu", [(1.0, 2.0), (2.0, 1.0)])
def test_mu_switch_keeps_discrete_mode_recurrence(mu_s, mu):
    """
    After an abrupt permeability step ``mu_s -> mu`` at ``t_switch = (n_s + 0.5) * dt``,
    ``H^(n+1/2)`` must be updated with ``mu(t^(n+1/2))`` before ``_update_E`` uses it
    to advance ``E^(n+1)``. For steps ``n >= n_s + 3`` (all three levels on ``mu``),
    the spatial Fourier mode amplitude ``a_n`` satisfies the exact constant-``mu``
    Yee recurrence ``a_{n+1} + a_{n-1} = 2 cos(omega2_disc * dt) a_n`` with unit-modulus
    characteristic roots ``|z| = 1``.
    """
    nz = 45
    lz = 1.8
    eps_r = 2.25
    cfln = 0.2
    mode_m = 3
    n_s = 20
    n_steps = 150

    solver = _make_1d_solver(nz=nz, lz=lz, eps_init=eps_r, mu_init=mu_s, cfln=cfln)
    dz = float(solver.grid.dz[0])
    dt = float(solver.dt)
    k_z = 2.0 * np.pi * mode_m / lz
    z_e, _, _ = _seed_travelling_wave(solver, k_z, eps_r=eps_r, mu_r=mu_s, amp=1.0)

    t_switch = (n_s + 0.5) * dt
    mat = TimeVaryingMaterial(mu_r=StepProfile(mu_s, mu, t_switch=t_switch))
    solver.add_time_varying_material(mat)

    basis = np.exp(-1j * k_z * z_e)
    a_hist = []
    for _ in range(n_steps):
        solver.one_step()
        ex = solver.E[0, 0, :nz, "x"].copy()
        a_hist.append((2.0 / nz) * np.sum(ex * basis))

    a_arr = np.asarray(a_hist)
    v2 = c_light / np.sqrt(eps_r * mu)
    omega2_disc = (2.0 / dt) * np.arcsin((v2 * dt / dz) * np.sin(0.5 * k_z * dz))
    c_theo = float(np.cos(omega2_disc * dt))

    # All three levels (n-1, n, n+1) lie in the post-switch mu regime for n >= n_s + 3
    a_sub = a_arr[n_s + 3 :]
    lhs = a_sub[2:] + a_sub[:-2]
    rhs = 2.0 * a_sub[1:-1]
    c_fit = float(np.real(np.vdot(rhs, lhs) / np.vdot(rhs, rhs)))
    rel_residual = float(
        np.linalg.norm(lhs - 2.0 * c_fit * a_sub[1:-1]) / np.linalg.norm(a_sub[1:-1])
    )

    assert np.sign(c_fit) == np.sign(c_theo)
    assert c_fit == pytest.approx(c_theo, abs=1e-10)
    assert rel_residual < 1e-10
    assert abs(c_fit) <= 1.0

    roots = np.roots([1.0, -2.0 * c_fit, 1.0])
    np.testing.assert_allclose(np.abs(roots), 1.0, rtol=0.0, atol=1e-12)

    # Also verify unconstrained 2-parameter autoregressive roots have |z| = 1
    design = np.column_stack([a_sub[1:-1], a_sub[:-2]])
    p_fit, _, _, _ = np.linalg.lstsq(design, a_sub[2:], rcond=None)
    ar_roots = np.roots([1.0, -p_fit[0], -p_fit[1]])
    np.testing.assert_allclose(np.abs(ar_roots), 1.0, rtol=0.0, atol=1e-12)
