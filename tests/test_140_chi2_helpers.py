# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Unit tests for `wakis.chi2` (second-order susceptibility tensor algebra and
continuum/discrete analytical reference functions).
"""

import numpy as np
import pytest
from scipy.constants import c, epsilon_0

import wakis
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


def _axis_angle_rotation(axis, angle_rad):
    """Return a (3, 3) proper rotation matrix from axis and angle [rad]."""
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    skew = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
        dtype=float,
    )
    return (
        np.eye(3) + np.sin(angle_rad) * skew + (1.0 - np.cos(angle_rad)) * (skew @ skew)
    )


def test_package_export_and_d_chi2_scaling():
    """Verify `wakis.chi2` export, physical constants, and scalar/array d <-> chi2 scaling."""
    assert hasattr(wakis, "chi2")
    assert wakis.chi2.c == c
    assert wakis.chi2.epsilon_0 == epsilon_0

    val = 1.25e-11
    assert d_to_chi2(val) == pytest.approx(2.0 * val, rel=1e-15)
    assert chi2_to_d(2.0 * val) == pytest.approx(val, rel=1e-15)
    assert isinstance(d_to_chi2(val), float)
    assert isinstance(chi2_to_d(val), float)

    arr = np.array([[-1.0, 2.5], [0.0, 4.0]]) * 1e-12
    np.testing.assert_allclose(d_to_chi2(arr), 2.0 * arr, rtol=1e-15)
    np.testing.assert_allclose(chi2_to_d(d_to_chi2(arr)), arr, rtol=1e-15)

    # Mutation check: factor-of-2 direction between d and chi2 must not be inverted
    assert not np.isclose(d_to_chi2(val), 0.5 * val, rtol=1e-2, atol=0.0)
    assert not np.isclose(chi2_to_d(val), 2.0 * val, rtol=1e-2, atol=0.0)


def test_voigt_round_trip_and_pair_ordering():
    """Verify Voigt round-trip for random tensors and exact l = 0..5 <-> xx, yy, zz, yz, xz, xy map."""
    rng = np.random.default_rng(42)
    for _ in range(10):
        d = rng.standard_normal((3, 6)) * 1e-11
        chi = voigt_to_chi2(d)
        assert chi.shape == (3, 3, 3)
        np.testing.assert_allclose(chi, np.transpose(chi, (0, 2, 1)), rtol=0, atol=0)
        np.testing.assert_allclose(chi2_to_voigt(chi), d, rtol=1e-15, atol=1e-27)

    # For an arbitrary (not necessarily j<->k symmetric) tensor, voigt_to_chi2(chi2_to_voigt(chi))
    # extracts the j<->k symmetric part:
    chi_raw = rng.standard_normal((3, 3, 3)) * 1e-11
    chi_jk_sym = 0.5 * (chi_raw + np.transpose(chi_raw, (0, 2, 1)))
    np.testing.assert_allclose(
        voigt_to_chi2(chi2_to_voigt(chi_raw)), chi_jk_sym, rtol=1e-14, atol=1e-26
    )

    # Verify each Voigt column l = 0..5 individually
    expected_pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    for l_idx, (j_idx, k_idx) in enumerate(expected_pairs):
        d_basis = np.zeros((3, 6))
        d_basis[0, l_idx] = 3.5e-12
        chi_b = voigt_to_chi2(d_basis)
        assert chi_b[0, j_idx, k_idx] == pytest.approx(7.0e-12, rel=1e-15)
        assert chi_b[0, k_idx, j_idx] == pytest.approx(7.0e-12, rel=1e-15)
        expected_nnz = 1 if j_idx == k_idx else 2
        assert int(np.count_nonzero(chi_b)) == expected_nnz

    # Mutation check: mechanical Voigt order (xx, yy, zz, xy, yz, xz) instead of
    # optical order (xx, yy, zz, yz, xz, xy) would put l=3 at (0, 1) instead of (1, 2).
    d_yz = np.zeros((3, 6))
    d_yz[0, 3] = 1.0e-12
    chi_yz = voigt_to_chi2(d_yz)
    assert chi_yz[0, 1, 2] == pytest.approx(2.0e-12, rel=1e-15)
    assert chi_yz[0, 0, 1] == 0.0


def test_symmetrize_and_kleinman_defect_identities():
    """Verify Kleinman symmetrization idempotence, zero-tensor handling, and exact defect value."""
    zero_chi = np.zeros((3, 3, 3))
    assert kleinman_defect(zero_chi) == 0.0
    np.testing.assert_array_equal(symmetrize_chi2(zero_chi), zero_chi)

    # Single j<->k symmetric pair at (0, 1, 2) and (0, 2, 1) with amplitude 3:
    # 6-permutation average gives (3 + 3 + 0 + 0 + 0 + 0) / 6 = 1 at all 6 permutations of (0,1,2),
    # so max|chi - sym| / max|chi| = |3 - 1| / 3 = 2/3.
    chi_single = np.zeros((3, 3, 3))
    chi_single[0, 1, 2] = 3.0e-12
    chi_single[0, 2, 1] = 3.0e-12
    assert kleinman_defect(chi_single) == pytest.approx(2.0 / 3.0, rel=1e-15)

    sym = symmetrize_chi2(chi_single)
    assert kleinman_defect(sym) < 1e-15
    np.testing.assert_allclose(symmetrize_chi2(sym), sym, rtol=1e-15, atol=1e-27)

    # Mutation check: a tensor whose 6-permutation sum vanishes has defect 1.0, not 0.0
    chi_anti = np.zeros((3, 3, 3))
    chi_anti[0, 1, 1] = 2.0e-12
    chi_anti[1, 0, 1] = -1.0e-12
    chi_anti[1, 1, 0] = -1.0e-12
    assert kleinman_defect(chi_anti) == pytest.approx(1.0, rel=1e-15)


def test_point_group_4mm_and_explicit_overrides():
    """Verify 4mm symmetry generators, Kleinman defaults, and explicit non-Kleinman overrides."""
    d_4mm = point_group_d("4mm", d31=-6.0e-12, d33=18.0e-12)
    assert d_4mm.shape == (3, 6)
    assert d_4mm[2, 0] == pytest.approx(-6.0e-12, rel=1e-15)
    assert d_4mm[2, 1] == pytest.approx(-6.0e-12, rel=1e-15)
    assert d_4mm[0, 4] == pytest.approx(-6.0e-12, rel=1e-15)
    assert d_4mm[1, 3] == pytest.approx(-6.0e-12, rel=1e-15)
    assert d_4mm[2, 2] == pytest.approx(18.0e-12, rel=1e-15)

    chi_4mm = voigt_to_chi2(d_4mm)
    assert kleinman_defect(chi_4mm) < 1e-15
    c4z = _axis_angle_rotation([0.0, 0.0, 1.0], 0.5 * np.pi)
    mirror_x = np.diag([-1.0, 1.0, 1.0])
    for gen in (c4z, mirror_x):
        np.testing.assert_allclose(
            rotate_chi2(chi_4mm, gen), chi_4mm, rtol=0, atol=1e-26
        )

    # Non-Kleinman 4mm: d15 = d24 != d31 = d32 still obeys 4mm spatial symmetry
    d_4mm_nk = point_group_d("4mm", d31=-6.0e-12, d15=-4.5e-12, d33=18.0e-12)
    assert d_4mm_nk[0, 4] == pytest.approx(-4.5e-12, rel=1e-15)
    assert d_4mm_nk[1, 3] == pytest.approx(-4.5e-12, rel=1e-15)
    chi_4mm_nk = voigt_to_chi2(d_4mm_nk)
    assert kleinman_defect(chi_4mm_nk) > 1e-2
    for gen in (c4z, mirror_x):
        np.testing.assert_allclose(
            rotate_chi2(chi_4mm_nk, gen), chi_4mm_nk, rtol=0, atol=1e-26
        )

    # Mutation check: breaking d15 == d24 breaks C4z invariance
    d_broken = point_group_d(
        "4mm", d31=-6.0e-12, d15=-4.5e-12, d24=-2.0e-12, d33=18.0e-12
    )
    chi_broken = voigt_to_chi2(d_broken)
    assert np.max(np.abs(rotate_chi2(chi_broken, c4z) - chi_broken)) > 1e-12

    # Explicit overrides in mm2 and 3m
    d_mm2 = point_group_d(
        "mm2", d15=1.0e-12, d24=2.0e-12, d31=3.0e-12, d32=4.0e-12, d33=5.0e-12
    )
    assert d_mm2[0, 4] == pytest.approx(1.0e-12)
    assert d_mm2[1, 3] == pytest.approx(2.0e-12)
    assert d_mm2[2, 0] == pytest.approx(3.0e-12)
    assert d_mm2[2, 1] == pytest.approx(4.0e-12)
    assert d_mm2[2, 2] == pytest.approx(5.0e-12)

    d_3m = point_group_d("3m", d21=-3.0e-12, d32=-7.0e-12, d33=-20.0e-12)
    assert d_3m[1, 1] == pytest.approx(3.0e-12)
    assert d_3m[0, 5] == pytest.approx(-3.0e-12)
    assert d_3m[2, 0] == pytest.approx(-7.0e-12)
    assert d_3m[0, 4] == pytest.approx(-7.0e-12)
    assert d_3m[1, 3] == pytest.approx(-7.0e-12)


def test_batched_fields_and_array_broadcasting():
    """Verify batched E fields, unnormalized/batched d_eff vectors, and array broadcasting."""
    rng = np.random.default_rng(19)
    d = point_group_d("3m", d31=-4.0e-12, d22=2.0e-12, d33=-25.0e-12)
    chi = voigt_to_chi2(d)

    # Batched nonlinear_polarization_over_eps0 for shapes (N, 3) and (M, N, 3)
    e_batch_2d = rng.standard_normal((7, 3)) * 1e6
    p_batch_2d = nonlinear_polarization_over_eps0(chi, e_batch_2d)
    assert p_batch_2d.shape == (7, 3)
    for idx in range(7):
        np.testing.assert_allclose(
            p_batch_2d[idx],
            nonlinear_polarization_over_eps0(chi, e_batch_2d[idx]),
            rtol=1e-14,
        )

    e_batch_3d = rng.standard_normal((3, 4, 3)) * 1e6
    p_batch_3d = nonlinear_polarization_over_eps0(chi, e_batch_3d)
    assert p_batch_3d.shape == (3, 4, 3)
    np.testing.assert_allclose(
        p_batch_3d[2, 1],
        nonlinear_polarization_over_eps0(chi, e_batch_3d[2, 1]),
        rtol=1e-14,
    )

    # d_eff_m_per_V normalizes input polarization vectors and supports batched vectors
    e_out = np.array([1.0, 2.0, 3.0])
    e_in1 = np.array([-2.0, 0.5, 1.5])
    e_in2 = np.array([0.5, -1.0, 2.0])
    deff_unit = d_eff_m_per_V(chi, e_out, e_in1, e_in2)
    deff_scaled = d_eff_m_per_V(chi, 4.5 * e_out, 2.0 * e_in1, 7.0 * e_in2)
    assert deff_scaled == pytest.approx(deff_unit, rel=1e-14)
    # Mutation check: without normalization, scaling vectors by (4.5, 2.0, 7.0) would multiply by 63
    assert not np.isclose(deff_scaled, 4.5 * 2.0 * 7.0 * deff_unit, rtol=1e-2, atol=0.0)

    e_in_batch = rng.standard_normal((5, 3))
    e_out_batch = rng.standard_normal((5, 3))
    deff_batch = d_eff_m_per_V(chi, e_out_batch, e_in_batch)
    assert deff_batch.shape == (5,)
    for idx in range(5):
        assert deff_batch[idx] == pytest.approx(
            d_eff_m_per_V(chi, e_out_batch[idx], e_in_batch[idx]), rel=1e-14
        )

    # chi2_critical_field_V_per_m with multidimensional eps_r array
    eps_grid = np.array([[3.5, 4.2], [2.8, 5.1]])
    e_crit_grid = chi2_critical_field_V_per_m(eps_grid, chi)
    assert e_crit_grid == pytest.approx(
        chi2_critical_field_V_per_m(2.8, chi), rel=1e-15
    )

    # Broadcasting across continuum and discrete reference functions
    orders = np.array([1, 2, 3])
    duties = np.array([0.25, 0.5, 0.75])
    g_arr = qpm_fourier_coefficient(orders, duties)
    assert g_arr.shape == (3,)
    for m_val, d_val, g_val in zip(orders, duties, g_arr):
        assert g_val == pytest.approx(
            qpm_fourier_coefficient(int(m_val), float(d_val)), rel=1e-15
        )

    k1 = np.array([8.0e6, 8.5e6])
    k2 = np.array([16.2e6, 17.4e6])
    lc_arr = coherence_length_m(k1, k2)
    lam_arr = qpm_period_m(k1, k2, order=np.array([1, 3]))
    np.testing.assert_allclose(lc_arr, np.pi / np.abs(k2 - 2.0 * k1), rtol=1e-15)
    np.testing.assert_allclose(lam_arr, 2.0 * np.array([1, 3]) * lc_arr, rtol=1e-15)

    lengths = np.linspace(0.0, 1.0e-3, 5)
    kap = shg_coupling_per_V(1.2e15, 4.0e-11, np.array([2.0, 2.2]))
    assert kap.shape == (2,)
    amp_arr = shg_undepleted_amplitude_V_per_m(
        1.0e7, lengths, kap[0], delta_k_rad_per_m=100.0
    )
    assert amp_arr.shape == (5,)
    assert amp_arr[0] == 0.0

    lnl_arr = shg_depletion_length_m(np.array([1.0e7, 2.0e7]), kap[0], kap[1])
    assert lnl_arr.shape == (2,)
    assert lnl_arr[0] == pytest.approx(2.0 * lnl_arr[1], rel=1e-15)

    eta_arr = shg_depleted_efficiency(lengths, lnl_arr[0])
    assert eta_arr.shape == (5,)
    np.testing.assert_allclose(eta_arr, np.tanh(lengths / lnl_arr[0]) ** 2, rtol=1e-15)

    eb_arr = np.array([-1.0e6, 0.0, 1.0e6])
    dn_arr = pockels_delta_n(4.0e-11, eb_arr, 2.1)
    assert dn_arr.shape == (3,)
    assert dn_arr[1] == 0.0

    r_arr = pockels_r_m_per_V(4.0e-11, np.array([2.0, 2.2]), np.array([2.1, 2.3]))
    assert r_arr.shape == (2,)


def test_continuum_and_discrete_identities_and_mutations():
    """Verify phase-matched limits, anisotropic Pockels tensor elements, and discrete SHG identities."""
    omega = 1.5e15
    chi_eff = 3.6e-11
    n_val = 2.0
    kap = shg_coupling_per_V(omega, chi_eff, n_val)
    e1 = 2.5e7
    length = 4.0e-4

    # Phase-matched (delta_k = 0) undepleted amplitude equals |kappa| * E1^2 * L
    e2_pm = shg_undepleted_amplitude_V_per_m(e1, length, kap)
    assert e2_pm == pytest.approx(abs(kap) * e1**2 * length, rel=1e-15)
    # Continuity at delta_k -> 0
    e2_near = shg_undepleted_amplitude_V_per_m(e1, length, kap, delta_k_rad_per_m=1e-6)
    assert e2_near == pytest.approx(e2_pm, rel=1e-12)

    # Anisotropic Pockels coefficient r_{ij} = -2 chi2_eff / (n_i^2 n_j^2)
    n_i, n_j = 2.1, 2.3
    r_ij = pockels_r_m_per_V(chi_eff, n_i, n_j)
    assert r_ij == pytest.approx(-2.0 * chi_eff / (n_i**2 * n_j**2), rel=1e-15)
    assert not np.isclose(
        r_ij, pockels_r_m_per_V(chi_eff, n_i, n_i), rtol=1e-2, atol=0.0
    )

    # Discrete dispersion and couplings in a non-dispersive medium (eps_r = n^2):
    # At equal refractive index and Courant < 1, k_fund > omega * n / c and
    # kap_fund / kap_sh -> 1 as dz, dt -> 0.
    eps_r = n_val**2
    dz = 1.0e-8
    dt = 0.4 * dz * n_val / c
    k1 = fit_axis_wavenumber_rad_per_m(omega, eps_r, dt, dz)
    k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps_r, dt, dz)
    assert k1 > omega * n_val / c
    kap_fund, kap_sh = shg_discrete_couplings_per_V(omega, k1, k2, chi_eff, dt, dz)
    assert kap_fund == pytest.approx(kap, rel=5e-3)
    assert kap_sh == pytest.approx(kap, rel=5e-3)
    # Mutation check: omitting the 1/2 factor in kap_sh would make kap_sh ~ 2 * kap_fund
    assert not np.isclose(kap_sh, 2.0 * kap_fund, rtol=0.2, atol=0.0)


def test_argument_validation_raises_value_error():
    """Verify that invalid shapes, unknown groups/keywords, and unphysical parameters raise ValueError."""
    valid_chi = np.zeros((3, 3, 3))
    valid_chi[2, 2, 2] = 2.0e-11

    # Tensor shape and finiteness checks
    with pytest.raises(ValueError):
        voigt_to_chi2(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        voigt_to_chi2(np.full((3, 6), np.nan))
    with pytest.raises(ValueError):
        chi2_to_voigt(np.zeros((3, 6)))
    with pytest.raises(ValueError):
        symmetrize_chi2(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        kleinman_defect(np.full((3, 3, 3), np.inf))
    with pytest.raises(ValueError):
        d_to_chi2(np.array([]))
    with pytest.raises(ValueError):
        chi2_to_d(np.nan)

    # Rotation matrix validation
    with pytest.raises(ValueError):
        rotate_chi2(valid_chi, np.eye(2))
    with pytest.raises(ValueError):
        rotate_chi2(valid_chi, 2.0 * np.eye(3))
    with pytest.raises(ValueError):
        rotate_chi2(valid_chi, np.zeros((3, 3)))

    # Polarization and d_eff vector validation
    with pytest.raises(ValueError):
        nonlinear_polarization_over_eps0(valid_chi, np.zeros(4))
    with pytest.raises(ValueError):
        nonlinear_polarization_over_eps0(valid_chi, np.zeros((3, 4)))
    with pytest.raises(ValueError):
        nonlinear_polarization_over_eps0(valid_chi, 1.0)
    with pytest.raises(ValueError):
        d_eff_m_per_V(valid_chi, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        d_eff_m_per_V(valid_chi, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        d_eff_m_per_V(valid_chi, [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        d_eff_m_per_V(valid_chi, [1.0, 0.0], [1.0, 0.0, 0.0])

    # Critical field validation
    with pytest.raises(ValueError):
        chi2_critical_field_V_per_m(0.0, valid_chi)
    with pytest.raises(ValueError):
        chi2_critical_field_V_per_m(-2.0, valid_chi)
    with pytest.raises(ValueError):
        chi2_critical_field_V_per_m([4.0, -1.0], valid_chi)
    with pytest.raises(ValueError):
        chi2_critical_field_V_per_m(4.0, np.zeros((3, 3, 3)))

    # Point group validation
    with pytest.raises(ValueError):
        point_group_d("m3m", d14=1.0e-12)
    with pytest.raises(ValueError):
        point_group_d(32)
    with pytest.raises(ValueError):
        point_group_d("-43m", d25=1.0e-12)
    with pytest.raises(ValueError):
        point_group_d("-43m", d36=1.0e-12)
    with pytest.raises(ValueError):
        point_group_d("3m", d14=1.0e-12)
    with pytest.raises(ValueError):
        point_group_d("mm2", d22=1.0e-12)
    with pytest.raises(ValueError):
        point_group_d("6mm", d16=1.0e-12)
    with pytest.raises(ValueError):
        point_group_d("4mm", d14=1.0e-12)
    with pytest.raises(ValueError):
        point_group_d("-43m", d14=np.nan)

    # Continuum reference validation
    with pytest.raises(ValueError):
        qpm_fourier_coefficient(0, 0.5)
    with pytest.raises(ValueError):
        qpm_fourier_coefficient(-1, 0.5)
    with pytest.raises(ValueError):
        qpm_fourier_coefficient(1.5, 0.5)
    with pytest.raises(ValueError):
        qpm_fourier_coefficient(True, 0.5)
    with pytest.raises(ValueError):
        qpm_fourier_coefficient(1, -0.1)
    with pytest.raises(ValueError):
        qpm_fourier_coefficient(1, 1.1)

    with pytest.raises(ValueError):
        coherence_length_m(5.0e6, 10.0e6)
    with pytest.raises(ValueError):
        qpm_period_m(5.0e6, 10.0e6)
    with pytest.raises(ValueError):
        qpm_period_m(5.0e6, 11.0e6, order=0)
    with pytest.raises(ValueError):
        qpm_period_m(5.0e6, 11.0e6, order=1.5)
    with pytest.raises(ValueError):
        qpm_period_m(5.0e6, 11.0e6, order=False)

    with pytest.raises(ValueError):
        shg_coupling_per_V(0.0, 1.0e-11, 2.0)
    with pytest.raises(ValueError):
        shg_coupling_per_V(1.0e15, 1.0e-11, 0.0)
    with pytest.raises(ValueError):
        shg_coupling_per_V(1.0e15, 1.0e-11, -1.5)

    with pytest.raises(ValueError):
        shg_undepleted_amplitude_V_per_m(-1.0, 1.0e-3, 1.0e-4)
    with pytest.raises(ValueError):
        shg_undepleted_amplitude_V_per_m(1.0e6, -1.0e-3, 1.0e-4)

    with pytest.raises(ValueError):
        shg_depletion_length_m(0.0, 1.0e-4, 1.0e-4)
    with pytest.raises(ValueError):
        shg_depletion_length_m(1.0e6, 0.0, 1.0e-4)
    with pytest.raises(ValueError):
        shg_depletion_length_m(1.0e6, 1.0e-4, -1.0e-4)

    with pytest.raises(ValueError):
        shg_depleted_efficiency(-1.0e-3, 1.0e-2)
    with pytest.raises(ValueError):
        shg_depleted_efficiency(1.0e-3, 0.0)

    with pytest.raises(ValueError):
        pockels_delta_n(1.0e-11, 1.0e6, 0.0)
    with pytest.raises(ValueError):
        pockels_delta_n(-1.0, 10.0, 1.0)
    with pytest.raises(ValueError):
        pockels_r_m_per_V(1.0e-11, 0.0, 2.0)
    with pytest.raises(ValueError):
        pockels_r_m_per_V(1.0e-11, 2.0, -1.0)

    # Discrete reference validation
    with pytest.raises(ValueError):
        fit_axis_wavenumber_rad_per_m(0.0, 4.0, 1.0e-16, 1.0e-7)
    with pytest.raises(ValueError):
        fit_axis_wavenumber_rad_per_m(1.0e15, 0.0, 1.0e-16, 1.0e-7)
    with pytest.raises(ValueError):
        fit_axis_wavenumber_rad_per_m(1.0e15, 4.0, 0.0, 1.0e-7)
    with pytest.raises(ValueError):
        fit_axis_wavenumber_rad_per_m(1.0e15, 4.0, 1.0e-16, 0.0)
    # Nyquist violation: omega * dt >= pi
    with pytest.raises(ValueError):
        fit_axis_wavenumber_rad_per_m(np.pi / 1.0e-15, 4.0, 1.0e-15, 1.0e-6)
    # Evanescent / Courant violation: sqrt(eps_r) * dz / (c * dt) * sin(omega * dt / 2) > 1
    with pytest.raises(ValueError):
        fit_axis_wavenumber_rad_per_m(2.0e15, 16.0, 1.0e-16, 1.0e-6)

    with pytest.raises(ValueError):
        shg_discrete_couplings_per_V(0.0, 1.0e7, 2.0e7, 1.0e-11, 1.0e-16, 1.0e-8)
    with pytest.raises(ValueError):
        shg_discrete_couplings_per_V(1.0e15, 0.0, 2.0e7, 1.0e-11, 1.0e-16, 1.0e-8)
    with pytest.raises(ValueError):
        shg_discrete_couplings_per_V(1.0e15, 1.0e7, 2.0e7, 1.0e-11, 0.0, 1.0e-8)
    with pytest.raises(ValueError):
        shg_discrete_couplings_per_V(1.0e15, 1.0e7, 2.0e7, 1.0e-11, 1.0e-16, 0.0)
    with pytest.raises(ValueError):
        shg_discrete_couplings_per_V(
            1.0e15, np.pi / 1.0e-8, 2.0e7, 1.0e-11, 1.0e-16, 1.0e-8
        )
