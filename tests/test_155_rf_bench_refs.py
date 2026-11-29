# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Verification of the analytic and semi-analytic references for the RF benchmark
suite (`wakis.analytic.pec_sphere` and `wakis.analytic.rect_waveguide`).

Tests M1-M7 (PEC sphere), W1-W5 (waveguide dielectric slab), G1-G2 (parallel-
plate Green's function), and P1-P6 (waveguide inductive post by auxiliary line
sources). Every test prints the measured quantities it asserts on.
"""

import numpy as np
from scipy.constants import c as c0
from scipy.optimize import brentq
from scipy.special import hankel2

from wakis.analytic.mie import mie_efficiencies
from wakis.analytic.pec_sphere import (
    pec_sphere_coefficients,
    pec_sphere_efficiencies,
    pec_sphere_rcs_m2,
)
from wakis.analytic.rect_waveguide import (
    inductive_post_s_params,
    inductive_post_uncertainty,
    parallel_plate_green,
    te10_slab_s_params,
)
from wakis.templates.formulas import slab_reflection_transmission, te10_beta


def test_m1_pec_sphere_rayleigh_limit():
    """
    M1: Rayleigh limit x in {1e-3, 1e-2, 3e-2}: q_back -> 9 x^4 and
    q_sca -> (10/3) x^4 within relative error x^2, and slope 4 in log10.
    """
    xs = np.array([1e-3, 1e-2, 3e-2])
    _, q_sca, q_back = pec_sphere_efficiencies(xs)
    rel_back = np.abs(q_back / (9.0 * xs**4) - 1.0)
    rel_sca = np.abs(q_sca / ((10.0 / 3.0) * xs**4) - 1.0)
    slope = np.log10(q_back[1] / q_back[0])
    print(
        f"M1 Rayleigh: rel_back={rel_back.tolist()}, rel_sca={rel_sca.tolist()}, "
        f"slope={slope:.6f}"
    )
    assert np.all(rel_back <= xs**2), (rel_back, xs**2)
    assert np.all(rel_sca <= xs**2), (rel_sca, xs**2)
    assert abs(slope - 4.0) <= 1e-3, slope


def test_m2_pec_sphere_lossless_identity():
    """
    M2: Lossless identity q_ext = q_sca to 1e-12 relative for
    x in {0.37, 1.03, 2.9, 7.3, 31}.
    """
    xs = np.array([0.37, 1.03, 2.9, 7.3, 31.0])
    q_ext, q_sca, _ = pec_sphere_efficiencies(xs)
    rel = np.abs(q_ext - q_sca) / q_sca
    print(f"M2 lossless max_rel={rel.max():.3e}, rel={rel.tolist()}")
    assert np.all(rel <= 1e-12), rel


def test_m3_pec_sphere_independent_mie_limit():
    """
    M3: Independent path via mie_efficiencies(1j * M, x)[3] for M in {1e3, 1e4}
    and x in {0.5, 1.03, 2.3, 3.0}: relative deviation d <= 10 / M and
    d(1e3) / d(1e4) in [9, 11] (1/|m| surface-impedance law).
    """
    xs = np.array([0.5, 1.03, 2.3, 3.0])
    _, _, q_pec = pec_sphere_efficiencies(xs)
    q_1e3 = np.asarray(mie_efficiencies(1j * 1e3, xs)[3])
    q_1e4 = np.asarray(mie_efficiencies(1j * 1e4, xs)[3])
    d_1e3 = np.abs(q_1e3 - q_pec) / q_pec
    d_1e4 = np.abs(q_1e4 - q_pec) / q_pec
    ratio = d_1e3 / d_1e4
    print(
        f"M3 Mie limit: max_d(1e3)={d_1e3.max():.3e}, max_d(1e4)={d_1e4.max():.3e}, "
        f"ratios={ratio.tolist()}"
    )
    assert np.all(d_1e3 <= 10.0 / 1e3), d_1e3
    assert np.all(d_1e4 <= 10.0 / 1e4), d_1e4
    assert np.all((ratio >= 9.0) & (ratio <= 11.0)), ratio


def test_m4_pec_sphere_optical_limit():
    """
    M4: Optical limit: max |q_back - 1| over 501 points in [20, 30], [40, 60],
    [150, 200] decreases monotonically and is <= 1e-2 on [150, 200].
    """
    intervals = [(20.0, 30.0), (40.0, 60.0), (150.0, 200.0)]
    max_devs = []
    for lo, hi in intervals:
        xs = np.linspace(lo, hi, 501)
        _, _, q_back = pec_sphere_efficiencies(xs)
        max_devs.append(float(np.max(np.abs(q_back - 1.0))))
    print(f"M4 optical limit max |q_back - 1|: {max_devs}")
    assert max_devs[0] > max_devs[1] > max_devs[2], max_devs
    assert max_devs[2] <= 1e-2, max_devs[2]


def test_m5_pec_sphere_truncation():
    """
    M5: Series truncation: default n_terms vs n_terms + 10 agrees to <= 1e-12
    relative for x in {0.5, 3.0, 31.0}.
    """
    xs = [0.5, 3.0, 31.0]
    rels = []
    for x in xs:
        a0, b0 = pec_sphere_coefficients(x)
        n0 = np.arange(1, a0.size + 1)
        qb0 = np.abs(np.sum((2 * n0 + 1) * (-1.0) ** n0 * (a0 - b0))) ** 2 / x**2

        a1, b1 = pec_sphere_coefficients(x, n_terms=a0.size + 10)
        n1 = np.arange(1, a1.size + 1)
        qb1 = np.abs(np.sum((2 * n1 + 1) * (-1.0) ** n1 * (a1 - b1))) ** 2 / x**2
        rels.append(float(abs(qb0 - qb1) / qb1))
    print(f"M5 truncation relative diffs: {rels}")
    assert max(rels) <= 1e-12, rels


def test_m6_pec_sphere_scale_invariance():
    """
    M6: Units / scale invariance: pec_sphere_rcs_m2(s * a, f / s) ==
    s^2 * pec_sphere_rcs_m2(a, f) to 1e-12 relative for s = 1e-3.
    """
    a_m = 0.05
    s = 1e-3
    xs = np.linspace(0.5, 3.0, 26)
    freqs = xs * c0 / (2.0 * np.pi * a_m)
    rcs_base = pec_sphere_rcs_m2(a_m, freqs)
    rcs_scaled = pec_sphere_rcs_m2(s * a_m, freqs / s)
    rel = np.max(np.abs(rcs_scaled - s**2 * rcs_base) / (s**2 * rcs_base))
    print(f"M6 scale invariance max_rel={rel:.3e}")
    assert rel <= 1e-12, rel


def test_m7_pec_sphere_band_structure():
    """
    M7: On the sphere-rcs band (x = 0.5 ... 3.0, 26 points), the maximum of
    q_back is interior and > 1, the minimum after it is < 1; prints both
    locations and the max dB error caused by a 1% radius change.
    """
    a_m = 0.05
    xs = np.linspace(0.5, 3.0, 26)
    freqs = xs * c0 / (2.0 * np.pi * a_m)
    _, _, q_back = pec_sphere_efficiencies(xs)
    i_max = int(np.argmax(q_back))
    i_min_after = i_max + int(np.argmin(q_back[i_max:]))
    rcs_ref = pec_sphere_rcs_m2(a_m, freqs)
    rcs_1pct = pec_sphere_rcs_m2(1.01 * a_m, freqs)
    sens_1pct_db = float(np.max(np.abs(10.0 * np.log10(rcs_1pct / rcs_ref))))
    print(
        f"M7 band: max q_back={q_back[i_max]:.6f} at x={xs[i_max]:.2f} "
        f"(f={freqs[i_max] / 1e9:.4f} GHz), min after={q_back[i_min_after]:.6f} "
        f"at x={xs[i_min_after]:.2f} (f={freqs[i_min_after] / 1e9:.4f} GHz), "
        f"1pct_radius_err_db={sens_1pct_db:.4f} dB"
    )
    assert 0 < i_max < len(xs) - 1, i_max
    assert q_back[i_max] > 1.0, q_back[i_max]
    assert i_min_after > i_max and q_back[i_min_after] < 1.0, (
        i_min_after,
        q_back[i_min_after],
    )


def test_w1_slab_unitarity():
    """
    W1: Slab unitarity ||S11|^2 + |S21|^2 - 1| <= 1e-13 over 8.2..12.4 GHz for
    (eps_r, d) = (2.5, 12 mm) and (4.0, 7.3 mm).
    """
    a_m = 22.86e-3
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    for eps_r, d_m in ((2.5, 12e-3), (4.0, 7.3e-3)):
        s11, s21 = te10_slab_s_params(a_m, eps_r, d_m, freqs, l_ref_m)
        err = float(np.max(np.abs(np.abs(s11) ** 2 + np.abs(s21) ** 2 - 1.0)))
        print(f"W1 unitarity (eps_r={eps_r}, d={d_m * 1e3:.1f} mm): max_err={err:.3e}")
        assert err <= 1e-13, err


def test_w2_slab_half_wave_zero():
    """
    W2: Half-wave resonance f* in 8.2..12.4 GHz where beta2(f*) d = pi gives
    |S11(f*)| <= 1e-12.
    """
    a_m = 22.86e-3
    eps_r = 2.5
    d_m = 0.012
    l_ref_m = 0.020

    def phase_res(f):
        k = 2.0 * np.pi * f / c0
        beta2 = np.sqrt(eps_r * k**2 - (np.pi / a_m) ** 2)
        return float(beta2 * d_m - np.pi)

    f_star = brentq(phase_res, 8.2e9, 12.4e9)
    s11, s21 = te10_slab_s_params(a_m, eps_r, d_m, f_star, l_ref_m)
    print(
        f"W2 half-wave f*={f_star / 1e9:.6f} GHz, |S11(f*)|={abs(s11):.3e}, |S21(f*)|={abs(s21):.6f}"
    )
    assert abs(s11) <= 1e-12, abs(s11)


def test_w3_slab_independent_airy_equivalence():
    """
    W3: Independent path: |S11|^2 and |S21|^2 equal R, T of
    slab_reflection_transmission((beta2/beta1)^2, d, beta1 c0 / (2 pi)) to 1e-12.
    """
    a_m = 22.86e-3
    eps_r = 2.5
    d_m = 0.012
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    s11, s21 = te10_slab_s_params(a_m, eps_r, d_m, freqs, l_ref_m)
    beta1 = te10_beta(a_m, freqs).real
    k = 2.0 * np.pi * freqs / c0
    beta2 = np.sqrt(eps_r * k**2 - (np.pi / a_m) ** 2)
    r_airy, t_airy = slab_reflection_transmission(
        (beta2 / beta1) ** 2, d_m, beta1 * c0 / (2.0 * np.pi)
    )
    err_r = float(np.max(np.abs(np.abs(s11) ** 2 - r_airy)))
    err_t = float(np.max(np.abs(np.abs(s21) ** 2 - t_airy)))
    print(f"W3 Airy equivalence: err_R={err_r:.3e}, err_T={err_t:.3e}")
    assert max(err_r, err_t) <= 1e-12, (err_r, err_t)


def test_w4_thin_slab_limit_and_sign():
    """
    W4: Thin slab d = 1e-5 m, L_ref = 0: |S11 - S11_thin| <= 2 |S11_thin|^2
    with S11_thin = -j (eps_r - 1) k^2 d / (2 beta1).
    """
    a_m = 22.86e-3
    eps_r = 2.5
    d_m = 1e-5
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    s11, _ = te10_slab_s_params(a_m, eps_r, d_m, freqs, 0.0)
    beta1 = te10_beta(a_m, freqs)
    k = 2.0 * np.pi * freqs / c0
    s11_thin = -1j * (eps_r - 1.0) * k**2 * d_m / (2.0 * beta1)
    diff = np.abs(s11 - s11_thin)
    bound = 2.0 * np.abs(s11_thin) ** 2
    print(f"W4 thin slab: max_diff={diff.max():.3e}, max_bound={bound.max():.3e}")
    assert np.all(diff <= bound), (diff.max(), bound.max())


def test_w5_empty_guide_limit():
    """
    W5: Empty guide eps_r = 1: |S11| <= 1e-15 and S21 = exp(-2 j beta L_ref)
    to 1e-13.
    """
    a_m = 22.86e-3
    d_m = 0.012
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    s11, s21 = te10_slab_s_params(a_m, 1.0, d_m, freqs, l_ref_m)
    beta1 = te10_beta(a_m, freqs)
    s21_ref = np.exp(-2j * beta1 * l_ref_m)
    err_11 = float(np.max(np.abs(s11)))
    err_21 = float(np.max(np.abs(s21 - s21_ref)))
    print(f"W5 empty guide: max|S11|={err_11:.3e}, max|S21-ref|={err_21:.3e}")
    assert err_11 <= 1e-15, err_11
    assert err_21 <= 1e-13, err_21


def test_g1_parallel_plate_green_against_images():
    """
    G1: Green's function against the image series at complex k a = 4 - 0.5j
    (m = -400 ... 400) for three point pairs, one with dz = 0: rel diff <= 1e-10.
    """
    a_m = 22.86e-3
    k = (4.0 - 0.5j) / a_m
    pairs = [
        (0.31 * a_m, 0.15 * a_m, 0.62 * a_m, -0.05 * a_m),
        (0.25 * a_m, 0.0, 0.71 * a_m, 0.0),
        (0.48 * a_m, 0.22 * a_m, 0.19 * a_m, -0.11 * a_m),
    ]
    m = np.arange(-400, 401, dtype=float)
    rels = []
    for x, z, xs, zs in pairs:
        g_mod = parallel_plate_green(x, z, xs, zs, k, a_m, n_modes=4000)
        rho_p = np.hypot(x - (xs + 2.0 * m * a_m), z - zs)
        rho_m = np.hypot(x - (-xs + 2.0 * m * a_m), z - zs)
        g_img = np.sum((hankel2(0, k * rho_p) - hankel2(0, k * rho_m)) / (4j))
        rels.append(float(abs(g_mod - g_img) / abs(g_img)))
    print(f"G1 Green vs images rel diffs: {rels}")
    assert max(rels) <= 1e-10, rels


def test_g2_parallel_plate_green_kummer_tail_bound():
    """
    G2: Kummer truncation bound at 10 GHz for dz = 0:
    |G(N=4000) - G(N=8000)| <= (k a)^2 / (4 pi^3 N^2).
    """
    a_m = 22.86e-3
    k = 2.0 * np.pi * 10e9 / c0
    x, z, xs, zs = 0.25 * a_m, 0.0, 0.71 * a_m, 0.0
    n_modes = 4000
    g4 = parallel_plate_green(x, z, xs, zs, k, a_m, n_modes=n_modes)
    g8 = parallel_plate_green(x, z, xs, zs, k, a_m, n_modes=2 * n_modes)
    diff = float(abs(g4 - g8))
    bound = float((k * a_m) ** 2 / (4.0 * np.pi**3 * n_modes**2))
    print(f"G2 tail diff={diff:.3e} <= bound={bound:.3e}")
    assert diff <= bound, (diff, bound)


def test_p1_post_unitarity():
    """P1: Post unitarity <= 1e-9 over 8.2..12.4 GHz."""
    a_m = 22.86e-3
    r_m = 1.5e-3
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    _, _, info = inductive_post_s_params(a_m, r_m, freqs, l_ref_m, return_info=True)
    max_pwr = float(np.max(np.abs(info["power_error"])))
    print(f"P1 post: max_power_err={max_pwr:.3e}")
    assert max_pwr <= 1e-9, max_pwr


def test_p2_post_boundary_residual():
    """P2: Post boundary residual <= 1e-6 over 8.2..12.4 GHz."""
    a_m = 22.86e-3
    r_m = 1.5e-3
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    _, _, info = inductive_post_s_params(a_m, r_m, freqs, l_ref_m, return_info=True)
    max_res = float(np.max(info["boundary_residual"]))
    print(f"P2 post: max_boundary_residual={max_res:.3e}")
    assert max_res <= 1e-6, max_res


def test_p3_post_reference_certificate():
    """P3: Reference certificate inductive_post_uncertainty <= 1e-9."""
    a_m = 22.86e-3
    r_m = 1.5e-3
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    cert = inductive_post_uncertainty(a_m, r_m, freqs, l_ref_m)
    print(f"P3 post: certificate={cert:.3e}")
    assert cert <= 1e-9, cert


def test_p4_post_symmetry_and_inductive_signs():
    """
    P4: Symmetric lossless obstacle at z = 0 planes: |Re(S11 conj(S21))| <= 1e-9,
    and inductive signs Re(S11) < 0, Im(S11) > 0, Im(S21) > 0 across the band.
    """
    a_m = 22.86e-3
    r_m = 1.5e-3
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    s11, s21 = inductive_post_s_params(a_m, r_m, freqs, 0.0)
    orth = float(np.max(np.abs(np.real(s11 * np.conj(s21)))))
    print(
        f"P4 post z=0: max|Re(S11*conj(S21))|={orth:.3e}, "
        f"max(Re S11)={s11.real.max():.3e}, min(Im S11)={s11.imag.min():.3e}, "
        f"min(Im S21)={s21.imag.min():.3e}"
    )
    assert orth <= 1e-9, orth
    assert np.all(s11.real < 0.0), s11.real
    assert np.all(s11.imag > 0.0), s11.imag
    assert np.all(s21.imag > 0.0), s21.imag


def test_p5_post_mirror_symmetry():
    """
    P5: Mirror symmetry: posts at x0 = 0.37 a and 0.63 a give identical S to
    1e-10 and unitarity <= 1e-9.
    """
    a_m = 22.86e-3
    r_m = 1.5e-3
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    s11_a, s21_a, info_a = inductive_post_s_params(
        a_m, r_m, freqs, l_ref_m, x0_m=0.37 * a_m, return_info=True
    )
    s11_b, s21_b, info_b = inductive_post_s_params(
        a_m, r_m, freqs, l_ref_m, x0_m=0.63 * a_m, return_info=True
    )
    diff = float(max(np.max(np.abs(s11_a - s11_b)), np.max(np.abs(s21_a - s21_b))))
    pwr = float(
        max(
            np.max(np.abs(info_a["power_error"])),
            np.max(np.abs(info_b["power_error"])),
        )
    )
    print(f"P5 mirror: max_diff={diff:.3e}, max_power_err={pwr:.3e}")
    assert diff <= 1e-10, diff
    assert pwr <= 1e-9, pwr


def test_p6_post_conditioning_and_radius_monotonicity():
    """
    P6: Conditioning cond <= 1e10 and max_abs_weight <= 10 over the band;
    |S11| at 10 GHz increases strictly with post radius over {0.5, 1.0, 1.5, 2.5} mm.
    """
    a_m = 22.86e-3
    l_ref_m = 0.020
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    _, _, info = inductive_post_s_params(a_m, 1.5e-3, freqs, l_ref_m, return_info=True)
    max_cond = float(np.max(info["cond"]))
    max_weight = float(np.max(info["max_abs_weight"]))

    radii_m = [0.5e-3, 1.0e-3, 1.5e-3, 2.5e-3]
    s11_mags = [
        float(np.abs(inductive_post_s_params(a_m, r, 10e9, l_ref_m)[0]))
        for r in radii_m
    ]
    print(
        f"P6 conditioning: max_cond={max_cond:.3e}, max_weight={max_weight:.3e}, "
        f"|S11|(10 GHz)={s11_mags}"
    )
    assert max_cond <= 1e10, max_cond
    assert max_weight <= 10.0, max_weight
    assert all(s11_mags[i] < s11_mags[i + 1] for i in range(len(s11_mags) - 1)), (
        s11_mags
    )
