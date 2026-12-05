"""
LOCKED acceptance tests, chi(2) milestone M0 (tensor algebra and analytic references).

Written by the coordinator from notes/specs/chi2_spec.md; the coding agent must not edit this
file. Every expected value is derived in the spec (Sections 1, 2, 7) or is an exact algebraic
identity. No solver is used.
"""

import numpy as np
import pytest
from scipy.constants import c, epsilon_0

from wakis.chi2 import (
    chi2_critical_field_V_per_m,
    chi2_to_d,
    chi2_to_voigt,
    coherence_length_m,
    d_eff_m_per_V,
    d_to_chi2,
    fit_axis_wavenumber_rad_per_m,
    kleinman_defect,
    nonlinear_polarization_over_eps0,
    pockels_delta_n,
    pockels_r_m_per_V,
    point_group_d,
    qpm_fourier_coefficient,
    qpm_period_m,
    rotate_chi2,
    shg_coupling_per_V,
    shg_depleted_efficiency,
    shg_depletion_length_m,
    shg_discrete_couplings_per_V,
    shg_undepleted_amplitude_V_per_m,
    symmetrize_chi2,
    voigt_to_chi2,
)


def _rotation(axis, angle_rad):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * (K @ K)


def test_d_chi2_factor_two_and_voigt_map():
    rng = np.random.default_rng(11)
    d = rng.standard_normal((3, 6)) * 1e-12
    chi = voigt_to_chi2(d)
    assert chi.shape == (3, 3, 3)
    np.testing.assert_allclose(chi, np.transpose(chi, (0, 2, 1)), rtol=0, atol=0)
    # chi2 = 2 d, Voigt l = 1..6 <-> xx, yy, zz, yz, xz, xy
    assert chi[2, 0, 2] == pytest.approx(2 * d[2, 4], rel=1e-15)
    assert chi[2, 2, 0] == pytest.approx(2 * d[2, 4], rel=1e-15)
    assert chi[0, 0, 1] == pytest.approx(2 * d[0, 5], rel=1e-15)
    assert chi[1, 1, 2] == pytest.approx(2 * d[1, 3], rel=1e-15)
    np.testing.assert_allclose(chi2_to_voigt(chi), d, rtol=1e-14)
    np.testing.assert_allclose(chi2_to_d(d_to_chi2(d)), d, rtol=1e-15)
    np.testing.assert_allclose(d_to_chi2(d), 2 * d, rtol=1e-15)
    # P_i / eps0 = 2 sum_l d_il (EE)_l with (EE) = (Ex^2, Ey^2, Ez^2, 2 Ey Ez, 2 Ex Ez, 2 Ex Ey)
    E = rng.standard_normal(3) * 1e7
    EE = np.array([E[0] ** 2, E[1] ** 2, E[2] ** 2, 2 * E[1] * E[2], 2 * E[0] * E[2], 2 * E[0] * E[1]])
    np.testing.assert_allclose(nonlinear_polarization_over_eps0(chi, E), 2 * d @ EE, rtol=1e-13)
    # mutation: using d where chi2 is expected is a factor 2 (4x in SHG power)
    wrong = nonlinear_polarization_over_eps0(chi2_to_d(chi), E)
    assert not np.allclose(wrong, 2 * d @ EE, rtol=0.3)


def test_kleinman_defect_and_symmetrization():
    d_k = point_group_d("3m", d31=-4.0e-12, d22=2.0e-12, d33=-25.0e-12)  # d15 defaults to d31
    assert kleinman_defect(voigt_to_chi2(d_k)) < 1e-15
    d_nk = point_group_d("3m", d31=-4.0e-12, d15=-5.0e-12, d22=2.0e-12, d33=-25.0e-12)
    chi_nk = voigt_to_chi2(d_nk)
    assert kleinman_defect(chi_nk) > 1e-3
    chi_s = symmetrize_chi2(chi_nk)
    for perm in ((1, 0, 2), (2, 1, 0), (0, 2, 1), (1, 2, 0), (2, 0, 1)):
        np.testing.assert_allclose(chi_s, np.transpose(chi_s, perm), rtol=0, atol=1e-27)
    assert kleinman_defect(chi_s) < 1e-15
    # energy argument of the spec (D2): E . dP is an exact differential iff chi2 is fully symmetric.
    # Closed loop in E space: the work  oint E . dP  vanishes for chi_s and not for chi_nk.
    t = np.linspace(0.0, 2 * np.pi, 20001)
    path = 1e7 * np.stack([0.6 + np.cos(t), 0.3 * np.sin(2 * t), np.sin(t)])  # off-centre loop

    def loop_work(chi):
        P = np.einsum("ijk,jt,kt->it", chi, path, path)
        dP = np.gradient(P, t, axis=1)
        return np.trapezoid(np.sum(path * dP, axis=0), t)

    scale = np.max(np.abs(chi_nk)) * 1e21
    assert abs(loop_work(chi_s)) < 1e-6 * scale
    assert abs(loop_work(chi_nk)) > 1e-3 * scale


def test_rotation_is_a_tensor_transformation():
    rng = np.random.default_rng(5)
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3))) * 1e-11
    R1 = _rotation([1.0, 2.0, -0.5], 0.7)
    R2 = _rotation([-0.3, 0.4, 1.0], -1.9)
    np.testing.assert_allclose(rotate_chi2(chi, np.eye(3)), chi, rtol=1e-15)
    np.testing.assert_allclose(
        rotate_chi2(rotate_chi2(chi, R2), R1), rotate_chi2(chi, R1 @ R2), rtol=1e-12, atol=1e-26
    )
    # P_grid(E_grid) = R P_crystal(R^T E_grid): columns of R are the crystal axes in the grid frame
    E = rng.standard_normal(3) * 1e7
    lhs = nonlinear_polarization_over_eps0(rotate_chi2(chi, R1), E)
    rhs = R1 @ nonlinear_polarization_over_eps0(chi, R1.T @ E)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-12)
    # mutation: rotating with R^T instead of R (wrong direction) must be detected
    bad = nonlinear_polarization_over_eps0(rotate_chi2(chi, R1.T), E)
    assert not np.allclose(bad, rhs, rtol=1e-3)
    # full symmetry survives rotation
    assert kleinman_defect(rotate_chi2(chi, R1)) < 1e-12


@pytest.mark.parametrize(
    "group, coeffs, generators",
    [
        ("3m", dict(d31=-4.0e-12, d22=2.0e-12, d33=-25.0e-12),
         [_rotation([0, 0, 1], 2 * np.pi / 3), np.diag([-1.0, 1.0, 1.0])]),
        ("-43m", dict(d14=100.0e-12),
         [np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), _rotation([1, 1, 1], 2 * np.pi / 3)]),
        ("mm2", dict(d31=2.0e-12, d32=4.0e-12, d33=15.0e-12),
         [np.diag([-1.0, 1.0, 1.0]), np.diag([1.0, -1.0, 1.0])]),
        ("6mm", dict(d31=-5.0e-12, d33=10.0e-12),
         [_rotation([0, 0, 1], np.pi / 3), np.diag([-1.0, 1.0, 1.0])]),
    ],
)  # fmt: skip
def test_point_group_tensors_are_invariant_under_their_generators(group, coeffs, generators):
    chi = voigt_to_chi2(point_group_d(group, **coeffs))
    assert np.max(np.abs(chi)) > 0
    for g in generators:
        np.testing.assert_allclose(rotate_chi2(chi, g), chi, rtol=0, atol=1e-12 * np.max(np.abs(chi)))
    # mutation: flipping the sign of a single contracted element breaks the symmetry
    d_mut = point_group_d(group, **coeffs)
    l_i, l_l = np.argwhere(d_mut != 0)[0]
    d_mut[l_i, l_l] *= -1.0
    chi_mut = voigt_to_chi2(d_mut)
    assert any(
        np.max(np.abs(rotate_chi2(chi_mut, g) - chi_mut)) > 1e-3 * np.max(np.abs(chi)) for g in generators
    ) or kleinman_defect(chi_mut) > 1e-3


def test_d_eff_projections():
    d = point_group_d("3m", d31=-4.0e-12, d22=2.0e-12, d33=-25.0e-12)
    chi = voigt_to_chi2(d)
    x, y, z = np.eye(3)
    assert d_eff_m_per_V(chi, z, z) == pytest.approx(-25.0e-12, rel=1e-14)
    assert d_eff_m_per_V(chi, z, x) == pytest.approx(-4.0e-12, rel=1e-14)
    assert d_eff_m_per_V(chi, x, x, z) == pytest.approx(-4.0e-12, rel=1e-14)  # d15 = d31 (Kleinman)
    assert d_eff_m_per_V(chi, y, y) == pytest.approx(2.0e-12, rel=1e-14)
    # fundamental polarised at angle th from z in the x-z plane, SH read along z:
    th = np.deg2rad(35.0)
    e1 = np.array([np.sin(th), 0.0, np.cos(th)])
    expected = -25.0e-12 * np.cos(th) ** 2 + -4.0e-12 * np.sin(th) ** 2
    assert d_eff_m_per_V(chi, z, e1) == pytest.approx(expected, rel=1e-13)
    # ... and along x: 2 d15 sin cos (the factor 2 of the cross term)
    assert d_eff_m_per_V(chi, x, e1) == pytest.approx(2 * -4.0e-12 * np.sin(th) * np.cos(th), rel=1e-13)


def test_critical_field_bound():
    # scalar case: D = eps0 (eps_r E + chi E^2) is monotone for |E| < eps_r / (2 |chi|)
    chi = np.zeros((3, 3, 3))
    chi[2, 2, 2] = 5.0e-11
    assert chi2_critical_field_V_per_m(4.84, chi) == pytest.approx(4.84 / (2 * 5.0e-11), rel=1e-14)
    # tensor case: the returned field is a lower bound (never above the true loss of convexity)
    rng = np.random.default_rng(3)
    chi_t = symmetrize_chi2(rng.standard_normal((3, 3, 3))) * 1e-11
    e_crit = chi2_critical_field_V_per_m(np.array([4.0, 4.0, 5.0]), chi_t)
    for _ in range(200):
        n = rng.standard_normal(3)
        n /= np.linalg.norm(n)
        jac = np.diag([4.0, 4.0, 5.0]) + 2 * np.einsum("ijk,k->ij", chi_t, 0.999 * e_crit * n)
        assert np.linalg.eigvalsh(jac)[0] > 0


def test_qpm_and_shg_reference_formulas():
    assert qpm_fourier_coefficient(1, 0.5) == pytest.approx(2 / np.pi, rel=1e-15)
    assert abs(qpm_fourier_coefficient(2, 0.5)) < 1e-15
    assert qpm_fourier_coefficient(3, 0.5) == pytest.approx(-2 / (3 * np.pi), rel=1e-14)
    assert qpm_fourier_coefficient(1, 0.3) == pytest.approx(2 / np.pi * np.sin(0.3 * np.pi), rel=1e-15)
    lam1 = 1.55e-6
    n1, n2 = 2.14, 2.18
    k1, k2 = 2 * np.pi * n1 / lam1, 2 * np.pi * n2 / (lam1 / 2)
    lc = coherence_length_m(k1, k2)
    assert lc == pytest.approx(lam1 / (4 * (n2 - n1)), rel=1e-12)
    assert qpm_period_m(k1, k2) == pytest.approx(2 * lc, rel=1e-15)
    assert qpm_period_m(k1, k2, order=3) == pytest.approx(6 * lc, rel=1e-15)

    omega = 2 * np.pi * c / lam1
    chi_eff = 2 * 20.0e-12  # chi2 = 2 d
    E1 = 3.0e7
    kap2 = shg_coupling_per_V(omega, chi_eff, n2)
    assert kap2 == pytest.approx(omega * 20.0e-12 / (n2 * c), rel=1e-14)  # = omega d / (n c)
    L = 0.37 * lc
    dk = k2 - 2 * k1
    E2 = shg_undepleted_amplitude_V_per_m(E1, L, kap2, delta_k_rad_per_m=dk)
    assert E2 == pytest.approx(kap2 * E1**2 * abs(np.sin(dk * L / 2) / (dk / 2)), rel=1e-12)
    # intensity form: I2 = 2 w^2 d^2 I1^2 L^2 sinc^2 / (eps0 c^3 n1^2 n2)
    I1 = 0.5 * epsilon_0 * c * n1 * E1**2
    I2 = 0.5 * epsilon_0 * c * n2 * E2**2
    sinc2 = (np.sin(dk * L / 2) / (dk * L / 2)) ** 2
    assert I2 == pytest.approx(
        2 * omega**2 * (20.0e-12) ** 2 * I1**2 * L**2 * sinc2 / (epsilon_0 * c**3 * n1**2 * n2), rel=1e-12
    )
    # zero of the Maker fringe at L = 2 Lc, maximum 2 kappa E1^2 / |dk| at L = Lc
    assert shg_undepleted_amplitude_V_per_m(E1, 2 * lc, kap2, dk) < 1e-9 * kap2 * E1**2 * lc
    assert shg_undepleted_amplitude_V_per_m(E1, lc, kap2, dk) == pytest.approx(2 * kap2 * E1**2 / abs(dk), rel=1e-12)

    kap1 = shg_coupling_per_V(omega, chi_eff, n1)
    l_nl = shg_depletion_length_m(E1, kap1, kap2)
    assert l_nl == pytest.approx(np.sqrt(n1 * n2) * lam1 / (2 * np.pi * 20.0e-12 * E1), rel=1e-12)
    assert shg_depleted_efficiency(l_nl, l_nl) == pytest.approx(np.tanh(1.0) ** 2, rel=1e-15)
    # small-signal limit of tanh^2 reproduces the undepleted law in photon-flux units:
    # (kap1 / kap2) |A2|^2 / |A1|^2 = tanh^2(L / L_NL) -> (L / L_NL)^2
    Ls = 1e-3 * l_nl
    lhs = (kap1 / kap2) * shg_undepleted_amplitude_V_per_m(E1, Ls, kap2) ** 2 / E1**2
    assert lhs == pytest.approx(shg_depleted_efficiency(Ls, l_nl), rel=1e-5)


def test_discrete_dispersion_and_couplings_converge_to_continuum_at_second_order():
    lam1 = 1.55e-6
    omega = 2 * np.pi * c / lam1
    eps_r = 4.6
    n = np.sqrt(eps_r)
    chi_eff = 4.0e-11
    errs_k, errs_c = [], []
    for cells_per_wavelength in (20.0, 40.0, 80.0):
        dz = lam1 / n / cells_per_wavelength
        dt = 0.5 * dz * n / c  # Courant number 0.5 in the medium
        k1 = fit_axis_wavenumber_rad_per_m(omega, eps_r, dt, dz)
        k2 = fit_axis_wavenumber_rad_per_m(2 * omega, eps_r, dt, dz)
        # exact discrete dispersion relation of the 1D leapfrog:
        lhs = np.sin(omega * dt / 2) ** 2 * eps_r / (c * dt) ** 2
        assert lhs == pytest.approx(np.sin(k1 * dz / 2) ** 2 / dz**2, rel=1e-12)
        errs_k.append(abs(k1 - omega * n / c) / (omega * n / c))
        kap1, kap2 = shg_discrete_couplings_per_V(omega, k1, k2, chi_eff, dt, dz)
        errs_c.append(abs(kap2 - shg_coupling_per_V(omega, chi_eff, n)) / shg_coupling_per_V(omega, chi_eff, n))
        # discrete slowly-varying-amplitude coefficients (spec D7), exact expressions:
        pre1 = 2 * np.sin(omega * dt / 2) ** 2 / (c * dt) ** 2 * dz / np.sin(k1 * dz)
        pre2 = 2 * np.sin(omega * dt) ** 2 / (c * dt) ** 2 * dz / np.sin(k2 * dz)
        assert kap1 == pytest.approx(pre1 * chi_eff, rel=1e-12)
        assert kap2 == pytest.approx(pre2 * chi_eff / 2, rel=1e-12)
    for errs in (errs_k, errs_c):
        orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
        assert np.all(orders > 1.8) and np.all(orders < 2.2), orders
    assert errs_c[1] < 0.02


def test_pockels_relations():
    n = 2.2
    chi = 6.0e-11
    E_b = 1.0e6
    dn = pockels_delta_n(chi, E_b, n)
    assert dn == pytest.approx(np.sqrt(n * n + 2 * chi * E_b) - n, rel=1e-15)
    assert dn == pytest.approx(chi * E_b / n, rel=1e-4)  # first order: the factor 2 of the cross term
    assert pockels_delta_n(chi, -E_b, n) == pytest.approx(-dn, rel=1e-4)
    r = pockels_r_m_per_V(chi, n, n)
    assert r == pytest.approx(-2 * chi / n**4, rel=1e-15)
    assert -0.5 * n**3 * r * E_b == pytest.approx(dn, rel=1e-4)  # Delta n = -n^3 r E / 2
