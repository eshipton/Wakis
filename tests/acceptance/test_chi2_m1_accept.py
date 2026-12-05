"""
LOCKED acceptance tests, chi(2) milestone M1: per-edge chi2 inside the single nonlinear owner.

Written by the coordinator from notes/specs/chi2_spec.md (sections 2.1, 2.5, 2.7, 4.1, 4.4); the coding
agent must not edit this file. Expected values are algebraic identities of the scheme or the discrete
second-harmonic law derived in the spec. This file was NOT executed when it was written.
"""

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

import wakis
from wakis.chi2 import (
    Chi2Material,
    fit_axis_wavenumber_rad_per_m,
    shg_discrete_couplings_per_V,
)
from wakis.nonlinear import KerrMaterial
from wakis.sources import ContinuousSource, CurrentSource


def _diag_chi2(xxx, yyy, zzz):
    chi = np.zeros((3, 3, 3))
    chi[0, 0, 0], chi[1, 1, 1], chi[2, 2, 2] = xxx, yyy, zzz
    return chi


def _box(material=None, eps_r=4.0):
    cell = 20.0e-9
    grid = wakis.GridFIT3D(0.0, 5 * cell, 0.0, 6 * cell, 0.0, 7 * cell, 5, 6, 7, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        cfln=0.5,
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[eps_r, 1.0, 0.0],
        verbose=0,
    )
    if material is not None:
        solver.add_nonlinear_material(material, center=None, size=None)
    return solver


def _start(solvers, amplitude, seed):
    """Consume the first-step set-up with zero fields, then give every solver the same random E."""
    for s in solvers:
        s.one_step()
    rng = np.random.default_rng(seed)
    e0 = amplitude * rng.uniform(-1.0, 1.0, solvers[0].E.array.shape[0])
    # Rows of zero-extent terminal storage (edge length L = 0, e.g. x-edges on the last node plane) are not
    # edges: the solver keeps them at zero, so the initial state must too (spec 9.2, coordinator note 1).
    e0[np.asarray(solvers[0].L.array) == 0.0] = 0.0
    # Periodic terminal-plane rows are images of plane 0 (`_one_step_with_periodic`), not independent
    # edges: the initial state must respect them, since the composed step now runs inside the periodic
    # wrapper (step registry M3, D4) and the images are refreshed after the constitutive update.
    solvers[0].E.array[:] = e0
    ex, ey, ez = (solvers[0].E.to_matrix(c) for c in "xyz")
    ey[-1, :, :], ez[-1, :, :] = ey[0, :, :], ez[0, :, :]
    ex[:, -1, :], ez[:, -1, :] = ex[:, 0, :], ez[:, 0, :]
    ex[:, :, -1], ey[:, :, -1] = ex[:, :, 0], ey[:, :, 0]
    e0 = solvers[0].E.array.copy()
    for s in solvers:
        s.E.array[:] = e0
        s.H.array[:] = 0.0
        if getattr(s, "_nonlinear_groups", None):
            s.reset_nonlinear_state()
    return solvers[0].E.array.copy()


def test_zero_chi2_is_bitwise_the_linear_solver():
    eps_r = 4.0
    zero = Chi2Material(eps_inf=eps_r, chi2_m_per_V=np.zeros((3, 3, 3)), stencil="edge")
    live = Chi2Material(eps_inf=eps_r, chi2_m_per_V=_diag_chi2(4.0e-11, 4.0e-11, 4.0e-11), stencil="edge")
    lin, nl0, nl1 = _box(None, eps_r), _box(zero, eps_r), _box(live, eps_r)
    _start([lin, nl0, nl1], 2.5e9, seed=7)
    for _ in range(10):
        lin.one_step()
        nl0.one_step()
        nl1.one_step()
    assert np.array_equal(lin.E.array, nl0.E.array)
    assert np.array_equal(lin.H.array, nl0.H.array)
    # control: a non-zero chi2 changes the field (the comparison above can fail)
    assert np.max(np.abs(lin.E.array - nl1.E.array)) > 1e-4 * np.max(np.abs(lin.E.array))


def test_single_step_solves_the_per_edge_quadratic_plus_cubic_law():
    eps_r = 4.0
    chi = _diag_chi2(4.0e-11, -2.0e-11, 3.0e-11)
    chi3 = 2.0e-21
    amp = 2.5e9  # 2 chi2 E / eps_r = 0.05 and 3 chi3 E^2 / eps_r = 0.009 at the largest field
    mat = Chi2Material(eps_inf=eps_r, chi2_m_per_V=chi, chi3=chi3, stencil="edge")
    lin, nl = _box(None, eps_r), _box(mat, eps_r)
    e0 = _start([lin, nl], amp, seed=3)
    lin.one_step()
    nl.one_step()
    e_star, e1 = lin.E.array, nl.E.array
    n = e0.size // 3
    chi_a = np.repeat([chi[0, 0, 0], chi[1, 1, 1], chi[2, 2, 2]], n)
    rhs = eps_r * (e_star - e0)  # Delta D / eps0 delivered by the curl update
    lhs = eps_r * (e1 - e0) + chi_a * (e1**2 - e0**2) + chi3 * (e1**3 - e0**3)
    scale = eps_r * np.max(np.abs(e_star - e0))
    assert scale > 0.0
    assert np.max(np.abs(lhs - rhs)) <= 1e-11 * scale
    # the nonlinear terms matter at this amplitude:
    assert np.max(np.abs(eps_r * (e1 - e0) - rhs)) > 1e-3 * scale
    # mutation: d used where chi2 is expected (factor 2 in the quadratic term)
    lhs_mut = eps_r * (e1 - e0) + 0.5 * chi_a * (e1**2 - e0**2) + chi3 * (e1**3 - e0**3)
    assert np.max(np.abs(lhs_mut - rhs)) > 1e-3 * scale
    # mutation: wrong sign of the quadratic term
    lhs_sgn = eps_r * (e1 - e0) - chi_a * (e1**2 - e0**2) + chi3 * (e1**3 - e0**3)
    assert np.max(np.abs(lhs_sgn - rhs)) > 1e-3 * scale


def test_chi3_only_chi2_material_equals_kerr_edge():
    eps_r, chi3, amp = 4.0, 2.0e-21, 2.5e9
    a = _box(KerrMaterial(eps_inf=eps_r, chi3=chi3, coupling="edge"), eps_r)
    b = _box(Chi2Material(eps_inf=eps_r, chi2_m_per_V=np.zeros((3, 3, 3)), chi3=chi3, stencil="edge"), eps_r)
    _start([a, b], amp, seed=5)
    for _ in range(20):
        a.one_step()
        b.one_step()
    ref = np.max(np.abs(a.E.array))
    assert ref > 0.0
    assert np.max(np.abs(a.E.array - b.E.array)) <= 1e-12 * ref


def test_constructor_guards_units_and_rotation():
    lonely = np.zeros((3, 3, 3))
    lonely[2, 0, 0] = 1.0e-11  # chi2_zxx without chi2_xxz, chi2_xzx
    with pytest.raises(ValueError, match="Kleinman"):
        Chi2Material(eps_inf=4.0, chi2_m_per_V=lonely, stencil="edge")
    cross = np.zeros((3, 3, 3))
    for p in ((2, 0, 0), (0, 2, 0), (0, 0, 2)):
        cross[p] = 1.0e-11
    with pytest.raises(ValueError, match="stencil='edge'"):
        Chi2Material(eps_inf=4.0, chi2_m_per_V=cross, stencil="edge")
    d = np.zeros((3, 6))
    d[2, 2] = 25.0  # d33 in pm/V
    with pytest.raises(ValueError, match="not both"):
        Chi2Material(eps_inf=4.0, chi2_m_per_V=cross, d_pm_per_V=d, stencil="edge")
    with pytest.raises(ValueError, match="newton"):
        Chi2Material(eps_inf=4.0, d_pm_per_V=d, stencil="edge", method="explicit_ade")
    m = Chi2Material(eps_inf=4.0, d_pm_per_V=d, stencil="edge")
    assert m.chi2_grid_m_per_V[2, 2, 2] == pytest.approx(50.0e-12, rel=1e-14)  # chi2 = 2 d
    # crystal z axis along grid x: columns of R are the crystal axes in the grid frame
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    m_rot = Chi2Material(eps_inf=4.0, d_pm_per_V=d, rotation=R, stencil="edge")
    assert m_rot.chi2_grid_m_per_V[0, 0, 0] == pytest.approx(50.0e-12, rel=1e-14)
    assert abs(m_rot.chi2_grid_m_per_V[2, 2, 2]) < 1e-24
    # scalar bound of the monotonic range, eps_r / (2 * Frobenius norm)
    e_crit = 4.0 / (2 * 50.0e-12)
    assert m.critical_field_V_per_m() == pytest.approx(e_crit, rel=1e-14)
    # amplitude-dependent stability: eps_min = eps_r - 2 |chi2| max_E, courant <= sqrt(eps_min)
    assert m.is_stable(1.0e-18, courant=1.5)  # sqrt(4) = 2
    assert m.is_stable(1.0e-18, courant=1.0, max_E=0.5 * e_crit)  # eps_min = 2, sqrt = 1.41
    assert not m.is_stable(1.0e-18, courant=1.5, max_E=0.5 * e_crit)
    assert not m.is_stable(1.0e-18, courant=0.1, max_E=1.01 * e_crit)
    # kleinman='symmetrize' removes the Kleinman error; the symmetrized tensor then has cross terms
    with pytest.raises(ValueError, match="stencil='edge'"):
        Chi2Material(eps_inf=4.0, chi2_m_per_V=lonely, kleinman="symmetrize", stencil="edge")
    # the default stencil is 'octant' (implemented in C-M2b; this line asserted NotImplementedError before)
    assert Chi2Material(eps_inf=4.0, d_pm_per_V=d).stencil == "octant"


def test_state_beyond_the_monotonic_range_raises():
    eps_r, chi = 4.0, 4.0e-11
    mat = Chi2Material(eps_inf=eps_r, chi2_m_per_V=_diag_chi2(chi, chi, chi), stencil="edge")
    nl = _box(mat, eps_r)
    _start([nl], 3.0 * eps_r / (2 * chi), seed=11)  # fields up to 3 E_crit, both signs
    with pytest.raises(FloatingPointError, match="Non-monotone"):
        nl.one_step()


def test_local_polynomial_solver_roots_and_guards():
    from wakis.nonlinear import _solve_local_poly

    rng = np.random.default_rng(2)
    a = rng.uniform(1.0, 5.0, 400)
    c2 = rng.uniform(-1.0, 1.0, 400)
    zero = np.zeros(400)
    # quadratic branch, targets inside the monotonic range |E| < a / (2 |c2|): the root connected to rhs / a
    e_true = rng.uniform(-0.45, 0.45, 400) * a / np.maximum(np.abs(c2), 1e-3)
    rhs = a * e_true + c2 * e_true**2
    np.testing.assert_allclose(_solve_local_poly(zero, c2, a, rhs, zero), e_true, rtol=1e-12)
    # c2 = 0 is the linear solve (no 0/0)
    np.testing.assert_allclose(_solve_local_poly(zero, zero, a, rhs, zero), rhs / a, rtol=1e-15)
    # cubic branch (monotone everywhere: (2 c2)^2 < 12 a c3), Newton from a nearby value
    c2s = 0.1 * c2
    c3 = rng.uniform(0.05, 0.5, 400)
    e_t = rng.uniform(-1.0, 1.0, 400)
    rhs3 = a * e_t + c2s * e_t**2 + c3 * e_t**3
    e3 = _solve_local_poly(c3, c2s, a, rhs3, e_t + 0.1, max_iter=20, tol=1e-14)
    np.testing.assert_allclose(e3, e_t, rtol=0, atol=1e-11)
    # mixed array: closed form where c3 == 0, Newton elsewhere
    mixed = np.where(np.arange(400) % 2 == 0, 0.0, c3)
    rhs_m = a * e_t + c2s * e_t**2 + mixed * e_t**3
    e_m = _solve_local_poly(mixed, c2s, a, rhs_m, e_t + 0.1, max_iter=20, tol=1e-14)
    np.testing.assert_allclose(e_m, e_t, rtol=0, atol=1e-11)
    # guards: no real root on the physical branch (a^2 + 4 c2 rhs = -3); NumPy alone would return NaN
    with pytest.raises(FloatingPointError, match="Non-monotone"):
        _solve_local_poly(np.zeros(1), np.ones(1), np.ones(1), np.array([-1.0]), np.zeros(1))
    # ... and a non-positive slope a + 2 c2 E + 3 c3 E^2 on the Newton branch
    with pytest.raises(FloatingPointError, match="Non-monotone"):
        _solve_local_poly(np.array([1.0e-3]), np.ones(1), np.ones(1), np.array([-0.2]), np.array([-0.6]))


def test_nonlinear_field_energy_has_the_cubic_and_quartic_terms():
    # Uniform E_x, H = 0, whole domain nonlinear with weight 1: the volume cancels in the ratio
    #   (W_total - W_linear) / W_linear = (4/3) chi2 E / eps_r + (3/2) chi3 E^2 / eps_r
    # from w = eps0 [ eps_r E^2 / 2 + (2/3) chi2 E^3 + (3/4) chi3 E^4 ]  (spec 2.4).
    eps_r, chi, chi3, e_x = 4.0, 4.0e-11, 1.0e-20, 1.5e9
    mat = Chi2Material(eps_inf=eps_r, chi2_m_per_V=_diag_chi2(chi, 0.0, 0.0), chi3=chi3, stencil="edge")
    nl = _box(mat, eps_r)
    nl.one_step()
    n = nl.E.array.shape[0] // 3
    ratios = []
    for sign in (1.0, -1.0):
        nl.E.array[:] = 0.0
        nl.E.array[:n] = sign * e_x
        nl.H.array[:] = 0.0
        w_lin = float(nl.field_energy())
        w_tot = float(nl.nonlinear_field_energy())
        assert w_lin > 0.0
        expected = (4.0 / 3.0) * chi * sign * e_x / eps_r + 1.5 * chi3 * e_x**2 / eps_r
        ratios.append((w_tot - w_lin) / w_lin)
        assert ratios[-1] == pytest.approx(expected, rel=1e-10)
    # the cubic term is odd in E (0.02 of the linear energy here): the two signs differ by twice that
    assert ratios[0] - ratios[1] == pytest.approx((8.0 / 3.0) * chi * e_x / eps_r, rel=1e-10)


def test_two_steps_carry_chi2_kerr_and_raman_polarisation():
    # Step 2 reads the polarisation stored at the end of step 1 (chi2, instantaneous Kerr and Raman parts).
    eps_r = 4.0
    chi = _diag_chi2(4.0e-11, -2.0e-11, 3.0e-11)
    chi3, f_r, amp = 1.0e-20, 0.18, 2.5e9
    dt = _box(None, eps_r).dt
    mat = Chi2Material(
        eps_inf=eps_r,
        chi2_m_per_V=chi,
        chi3=chi3,
        f_R=f_r,
        omega_R=0.5 / dt,  # fast Raman oscillator so that S is not negligible after one step
        gamma_R=0.05 / dt,
        stencil="edge",
    )
    lin, nl = _box(None, eps_r), _box(mat, eps_r)
    e_prev = _start([lin, nl], amp, seed=13)
    rows = np.asarray(nl._nonlinear_groups[0]["idx_host"])
    chi_a = np.repeat([chi[0, 0, 0], chi[1, 1, 1], chi[2, 2, 2]], e_prev.size // 3)[rows]
    s_prev = np.zeros(rows.size)  # reset_nonlinear_state() zeroes the Raman state

    def p_over_eps0(e, s):
        return (chi_a * e + (1.0 - f_r) * chi3 * e**2 + f_r * chi3 * s) * e

    for step in range(2):
        lin.E.array[:] = nl.E.array
        lin.H.array[:] = nl.H.array
        lin.one_step()
        nl.one_step()
        e_old, e_star, e_new = e_prev[rows], lin.E.array[rows], nl.E.array[rows]
        s_new = np.asarray(nl.get_raman_response(0), dtype=float)
        assert s_new.shape == rows.shape
        rhs = eps_r * (e_star - e_old)
        lhs = eps_r * (e_new - e_old) + p_over_eps0(e_new, s_new) - p_over_eps0(e_old, s_prev)
        scale = np.max(np.abs(rhs))
        assert scale > 0.0
        assert np.max(np.abs(lhs - rhs)) <= 1e-11 * scale, step
        # every term matters (the identity can fail): Raman and Kerr parts are far above the tolerance
        assert np.max(np.abs(f_r * chi3 * s_new * e_new)) > 1e-6 * scale
        assert np.max(np.abs((1.0 - f_r) * chi3 * e_new**3)) > 1e-6 * scale
        e_prev, s_prev = nl.E.array.copy(), s_new


def test_undepleted_shg_matches_the_discrete_coupled_wave_law():
    f0 = 200.0e12
    omega = 2 * np.pi * f0
    eps_r = 4.0
    dz = c / f0 / np.sqrt(eps_r) / 40.0  # 40 cells per fundamental, 20 per harmonic wavelength
    steps_per_period = 200
    dt = 1.0 / (steps_per_period * f0)
    chi2 = 4.0e-11
    e_drive = 5.0e7  # 2 chi2 E / eps_r = 1e-3: undepleted
    n_probe = 400  # cells from the crystal face to the probe
    z_lo, n_z = -120 * dz, 1020
    grid = wakis.GridFIT3D(-0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_lo, z_lo + n_z * dz, 3, 3, n_z, verbose=0)
    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps_r))

    def run(chi_val):
        solver = wakis.SolverFIT3D(
            grid,
            dt=dt,
            bc_low=["periodic", "periodic", "cpml"],
            bc_high=["periodic", "periodic", "cpml"],
            n_pml=12,
            bg=[eps_r, 1.0, 0.0],
            verbose=0,
        )
        if chi_val != 0.0:
            mat = Chi2Material(eps_inf=eps_r, chi2_m_per_V=_diag_chi2(chi_val, 0.0, 0.0), stencil="edge")
            # crystal from z = 0 to 880 cells: its far end and the CPML cannot return to the probe in time
            solver.add_nonlinear_material(mat, center=(0.0, 0.0, 440 * dz), size=(2.0e-6, 2.0e-6, 880 * dz))
        sheet = CurrentSource(
            ContinuousSource(frequency=f0, ramp_time=4.0 / f0),
            component="x",
            center=(0.0, 0.0, -40 * dz),
            size=(1.0e-6, 1.0e-6, 0.0),
            amplitude=2.0 * e_drive / z_wave,
        )
        k_probe = int(np.argmin(np.abs(solver.z - n_probe * dz)))
        idx = k_probe * solver.Nx * solver.Ny  # E_x at (0, 0, k_probe)
        n_acc = 4 * steps_per_period
        n_t = 26 * steps_per_period  # 11 periods of transit, 4 of ramp, margin; reflections arrive after 35
        c1 = 0.0j
        c2 = 0.0j
        for n in range(n_t):
            sheet.update(solver, n * dt)
            solver.one_step()
            if n >= n_t - n_acc:
                t_e = (n + 1) * dt
                c1 += solver.E.array[idx] * np.exp(-1j * omega * t_e)
                c2 += solver.E.array[idx] * np.exp(-2j * omega * t_e)
        return 2 * c1 / n_acc, 2 * c2 / n_acc, float(solver.z[k_probe])

    a1, a2, z_p = run(chi2)
    a1_lin, a2_lin, _ = run(0.0)
    k1 = fit_axis_wavenumber_rad_per_m(omega, eps_r, dt, dz)
    k2 = fit_axis_wavenumber_rad_per_m(2 * omega, eps_r, dt, dz)
    _, kappa_sh = shg_discrete_couplings_per_V(omega, k1, k2, chi2, dt, dz)
    dk = k2 - 2 * k1
    predicted = kappa_sh * abs(a1) ** 2 * abs(np.sin(dk * z_p / 2) / (dk / 2))
    assert abs(a1) == pytest.approx(e_drive, rel=0.05)  # the drive is what the test says it is
    assert abs(a2) == pytest.approx(predicted, rel=2e-2)
    # phase of the harmonic relative to the squared fundamental: -pi/2 - dk z / 2 (spec 2.7, lock-in convention)
    phase = np.angle(a2 / a1**2 * np.exp(1j * (np.pi / 2 + dk * z_p / 2)))
    assert abs(phase) < 0.05
    # control: without chi2 there is no harmonic
    assert abs(a2_lin) < 1e-3 * predicted
    # mutation: d used as chi2 (half the amplitude, a quarter of the power)
    assert not np.isclose(abs(a2), 0.5 * predicted, rtol=0.3)
