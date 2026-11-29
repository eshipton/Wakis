# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Verification tests for common-pole vector fitting (`wakis.vectorfit`).
"""

import numpy as np
from scipy.optimize import brentq, linear_sum_assignment

from wakis.sparameters import read_touchstone
from wakis.vectorfit import RationalModel, vector_fit, vector_fit_auto


def _match_relative_error(poles_est, poles_ref):
    """Optimal relative pole matching error between two pole sets."""
    p_est = np.asarray(poles_est, dtype=complex).ravel()
    p_ref = np.asarray(poles_ref, dtype=complex).ravel()
    denom = np.maximum(np.abs(p_ref)[None, :], np.finfo(float).tiny)
    cost = np.abs(p_est[:, None] - p_ref[None, :]) / denom
    r_idx, c_idx = linear_sum_assignment(cost)
    return float(np.max(cost[r_idx, c_idx]))


def _synthetic_seven_pole_model():
    """Build a 2-port 7-pole (3 conjugate pairs + 1 real pole) symmetric model."""
    rng = np.random.default_rng(5)
    f_pairs_ghz = np.array([1.15, 2.75, 4.65])
    q_pairs = np.array([35.0, 60.0, 45.0])
    pos_poles = [
        2.0 * np.pi * f * 1e9 * (-1.0 / (2.0 * q) + 1j)
        for f, q in zip(f_pairs_ghz, q_pairs)
    ]
    real_pole = -2.0 * np.pi * 2.1e9

    poles = [real_pole]
    residues = []

    r0 = rng.uniform(-1e9, 1e9, size=(2, 2))
    r0 = 0.5 * (r0 + r0.T)
    residues.append(r0.astype(complex))

    for p in pos_poles:
        re_mat = rng.uniform(-1e9, 1e9, size=(2, 2))
        re_mat = 0.5 * (re_mat + re_mat.T)
        im_mat = rng.uniform(-1e9, 1e9, size=(2, 2))
        im_mat = 0.5 * (im_mat + im_mat.T)
        r_mat = re_mat + 1j * im_mat
        poles.append(p)
        poles.append(np.conj(p))
        residues.append(r_mat)
        residues.append(np.conj(r_mat))

    d_mat = np.array([[0.12, -0.04], [-0.04, 0.15]], dtype=float)
    freqs_hz = np.linspace(0.05e9, 6.0e9, 211)
    model = RationalModel(
        poles_rad_s=np.asarray(poles, dtype=complex),
        residues=np.asarray(residues, dtype=complex),
        d=d_mat,
        z0_ohm=50.0,
    )
    return model, freqs_hz


def _ladder_network():
    """
    5-pole lossy LC ladder network (Z0 = 50 Ohm, port 1 to port 2).

    Returns `(freqs_hz, S_abcd, exact_poles_rad_s, eval_abcd_fn)` where `S_abcd`
    is computed by the ABCD chain and `exact_poles_rad_s` are the eigenvalues
    of the 5x5 Kirchhoff state matrix of the doubly terminated network.
    """
    z0 = 50.0
    c1, rc1 = 1.2e-12, 4.0
    l1, rl1 = 6.8e-9, 1.5
    c2, rc2, rp = 2.2e-12, 4.0, 1000.0
    l2, rl2 = 5.6e-9, 1.5
    c3, rc3 = 1.0e-12, 4.0

    def eval_abcd(freqs):
        f_arr = np.atleast_1d(np.asarray(freqs, dtype=float))
        s = 2j * np.pi * f_arr
        n_f = s.size
        zero = np.zeros(n_f, dtype=complex)
        one = np.ones(n_f, dtype=complex)

        # Avoid division by zero at s == 0: 1 / (R + 1/(s C)) = s C / (1 + s R C)
        y1 = (s * c1) / (1.0 + s * rc1 * c1)
        z2 = rl1 + s * l1
        y3 = (s * c2) / (1.0 + s * rc2 * c2) + 1.0 / rp
        z4 = rl2 + s * l2
        y5 = (s * c3) / (1.0 + s * rc3 * c3)

        m1 = np.array([[one, zero], [y1, one]])
        m2 = np.array([[one, z2], [zero, one]])
        m3 = np.array([[one, zero], [y3, one]])
        m4 = np.array([[one, z4], [zero, one]])
        m5 = np.array([[one, zero], [y5, one]])

        abcd = m1
        for m_next in (m2, m3, m4, m5):
            abcd = np.einsum("ijk,jlk->ilk", abcd, m_next)

        a, b = abcd[0, 0], abcd[0, 1]
        c_el, d = abcd[1, 0], abcd[1, 1]
        denom = a + b / z0 + c_el * z0 + d
        s11 = (a + b / z0 - c_el * z0 - d) / denom
        s21 = 2.0 / denom
        s12 = 2.0 * (a * d - b * c_el) / denom
        s22 = (-a + b / z0 - c_el * z0 + d) / denom
        return np.stack([[s11, s12], [s21, s22]], axis=0).transpose(2, 0, 1)

    # Independent 5x5 Kirchhoff state matrix for state x = [v1, v2, v3, i1, i2]
    req1 = z0 + rc1
    req2 = rp + rc2
    req3 = z0 + rc3
    rpar1 = (z0 * rc1) / req1
    rpar2 = (rp * rc2) / req2
    rpar3 = (z0 * rc3) / req3

    a_state = np.array(
        [
            [-1.0 / (c1 * req1), 0.0, 0.0, -z0 / (c1 * req1), 0.0],
            [0.0, -1.0 / (c2 * req2), 0.0, rp / (c2 * req2), -rp / (c2 * req2)],
            [0.0, 0.0, -1.0 / (c3 * req3), 0.0, z0 / (c3 * req3)],
            [
                z0 / (l1 * req1),
                -rp / (l1 * req2),
                0.0,
                -(rl1 + rpar1 + rpar2) / l1,
                rpar2 / l1,
            ],
            [
                0.0,
                rp / (l2 * req2),
                -z0 / (l2 * req3),
                rpar2 / l2,
                -(rl2 + rpar2 + rpar3) / l2,
            ],
        ],
        dtype=float,
    )
    exact_poles = np.linalg.eigvals(a_state)
    freqs_hz = np.linspace(0.05e9, 6.0e9, 211)
    s_abcd = eval_abcd(freqs_hz)
    return freqs_hz, s_abcd, exact_poles, eval_abcd


def test_v1_exact_rational_recovery():
    """
    V1: Exact 7-pole 2-port rational data is recovered to 1e-8 in poles and
    1e-10 in S, and satisfies conjugate symmetry evaluate(-f) == conj(evaluate(f)).
    """
    true_model, freqs_hz = _synthetic_seven_pole_model()
    s_exact = true_model.evaluate(freqs_hz)

    fit = vector_fit(freqs_hz, s_exact, n_poles=7)
    pole_rel_err = _match_relative_error(fit.poles_rad_s, true_model.poles_rad_s)
    s_max_err = float(np.max(np.abs(fit.evaluate(freqs_hz) - s_exact)))
    realness_err = float(
        np.max(np.abs(fit.evaluate(-freqs_hz) - np.conj(fit.evaluate(freqs_hz))))
    )

    print(
        f"V1: pole_rel_err={pole_rel_err:.3e}, s_max_err={s_max_err:.3e}, "
        f"realness_err={realness_err:.3e}"
    )
    assert pole_rel_err <= 1e-8
    assert s_max_err <= 1e-10
    assert realness_err <= 1e-13


def test_v2_ladder_poles_and_conditioning():
    """
    V2: 5-pole ladder network poles match the 5x5 Kirchhoff state-matrix
    eigenvalues to 1e-6 relative, max S error <= 1e-8, scaled condition
    number <= 1e8, brute-force analytic sigma_max <= 1 - 1e-3 up to 60 GHz,
    and is_passive() is True with no violation band.
    """
    freqs_hz, s_abcd, exact_poles, eval_abcd = _ladder_network()
    f_dense = np.linspace(0.0, 60.0e9, 20001)
    s_dense_ana = eval_abcd(f_dense)
    sigma_max_ana = float(np.max(np.linalg.svd(s_dense_ana, compute_uv=False)))

    fit = vector_fit(freqs_hz, s_abcd, n_poles=5)
    pole_rel_err = _match_relative_error(fit.poles_rad_s, exact_poles)
    max_err = fit.fit_info["max_error"]
    cond = fit.fit_info["cond"]
    violations = fit.passivity_violations()
    passive = fit.is_passive()

    print(
        f"V2: pole_rel_err={pole_rel_err:.3e}, max_error={max_err:.3e}, "
        f"cond={cond:.3e}, sigma_max_ana={sigma_max_ana:.6f}, "
        f"is_passive={passive}, n_violations={len(violations)}"
    )
    assert sigma_max_ana <= 1.0 - 1e-3
    assert pole_rel_err <= 1e-6
    assert max_err <= 1e-8
    assert cond <= 1e8
    assert passive is True
    assert len(violations) == 0


def test_v3_rc_load_convention():
    """
    V3: One-port shunt RC load (C = 2 pF || 50 Ohm on Z0 = 50 Ohm) has
    S11(s) = -1 + (2/tau) / (s + 2/tau) with s = 2j*pi*f and tau = Z0*C.
    """
    z0 = 50.0
    c_load = 2.0e-12
    tau = z0 * c_load
    freqs_hz = np.linspace(0.05e9, 6.0e9, 61)
    s = 2j * np.pi * freqs_hz
    s11 = -(s * tau) / (2.0 + s * tau)

    fit = vector_fit(freqs_hz, s11, n_poles=1, z0_ohm=z0)
    pole_expected = -2.0 / tau
    res_expected = 2.0 / tau
    d_expected = -1.0

    pole_rel = abs(fit.poles_rad_s[0] - pole_expected) / abs(pole_expected)
    res_rel = abs(fit.residues[0, 0, 0] - res_expected) / abs(res_expected)
    d_rel = abs(fit.d[0, 0] - d_expected) / abs(d_expected)

    print(f"V3: pole_rel={pole_rel:.3e}, res_rel={res_rel:.3e}, d_rel={d_rel:.3e}")
    assert pole_rel <= 1e-8
    assert res_rel <= 1e-8
    assert d_rel <= 1e-8


def test_v4_order_selection_with_noise():
    """
    V4: Automatic order selection on noisy ladder data (seeds 31..35, noise
    std 1e-4 per real/imag entry) chooses 5 <= n_poles <= 7 with held-out
    RMS <= 3e-4, while an under-fitted n_poles=2 control has held-out RMS >= 3e-3.
    """
    freqs_hz, s_abcd, _, _ = _ladder_network()
    tol = 3e-4
    selected_orders = []
    heldout_errors = []
    control_errors = []

    for seed in range(31, 36):
        rng = np.random.default_rng(seed)
        noise = 1e-4 * (
            rng.standard_normal(s_abcd.shape) + 1j * rng.standard_normal(s_abcd.shape)
        )
        s_noisy = s_abcd + noise
        model = vector_fit_auto(freqs_hz, s_noisy, tol=tol)
        n_sel = int(model.poles_rad_s.size)
        h_rms = float(model.fit_info["heldout_rms"])

        ctrl = vector_fit(freqs_hz[0::2], s_noisy[0::2], n_poles=2)
        ctrl_rms = float(
            np.sqrt(np.mean(np.abs(ctrl.evaluate(freqs_hz[1::2]) - s_noisy[1::2]) ** 2))
        )

        selected_orders.append(n_sel)
        heldout_errors.append(h_rms)
        control_errors.append(ctrl_rms)
        print(
            f"V4 seed={seed}: n_poles={n_sel}, heldout_rms={h_rms:.3e}, "
            f"ctrl_n2_rms={ctrl_rms:.3e}"
        )
        assert 5 <= n_sel <= 7
        assert h_rms <= tol
        assert ctrl_rms >= 3e-3


def test_p1_state_space_realization():
    """
    P1: Real state-space realization C(sI - A)^-1 B + D matches direct
    pole-residue evaluation to 1e-12 on the 7-pole 2-port model.
    """
    model, freqs_hz = _synthetic_seven_pole_model()
    s_direct = model.evaluate(freqs_hz)
    a_mat, b_mat, c_mat, d_mat = model.to_state_space()

    assert a_mat.dtype == float
    assert b_mat.dtype == float
    assert c_mat.dtype == float
    assert d_mat.dtype == float

    eye = np.eye(a_mat.shape[0], dtype=complex)
    s_vals = 2j * np.pi * freqs_hz
    s_ss = np.empty_like(s_direct)
    for k, sk in enumerate(s_vals):
        s_ss[k] = c_mat @ np.linalg.solve(sk * eye - a_mat, b_mat) + d_mat

    max_diff = float(np.max(np.abs(s_ss - s_direct)))
    print(f"P1: state_space_max_diff={max_diff:.3e}")
    assert max_diff <= 1e-12


def _scaled_nonpassive_ladder_model():
    """Build the V2 ladder model and scale it so peak sigma_max is 1.04."""
    freqs_hz, s_abcd, _, _ = _ladder_network()
    fit = vector_fit(freqs_hz, s_abcd, n_poles=5)
    f_dense = np.linspace(0.0, 60.0e9, 20001)
    sig_dense = np.linalg.svd(fit.evaluate(f_dense), compute_uv=False)[:, 0]
    idx_pk = int(np.argmax(sig_dense))
    f_lo = float(f_dense[max(0, idx_pk - 1)])
    f_hi = float(f_dense[min(f_dense.size - 1, idx_pk + 1)])
    f_fine = np.linspace(f_lo, f_hi, 1001)
    sig_fine = np.linalg.svd(fit.evaluate(f_fine), compute_uv=False)[:, 0]
    peak_sigma = float(np.max(sig_fine))
    alpha = 1.04 / peak_sigma

    scaled = RationalModel(
        poles_rad_s=fit.poles_rad_s.copy(),
        residues=fit.residues * alpha,
        d=fit.d * alpha,
        z0_ohm=fit.z0_ohm,
        fit_info=dict(fit.fit_info),
    )
    return fit, scaled, freqs_hz, f_dense


def test_p2_hamiltonian_crossings_and_violation_bands():
    """
    P2: On the V2 ladder model scaled to peak sigma_max = 1.04, Hamiltonian
    singular-value crossings match brute-force brentq crossings of all sorted
    singular values in count and to 1e-6 relative, and the violation band
    contains the brute-force peak of sigma_max.
    """
    _, scaled, _, f_dense = _scaled_nonpassive_ladder_model()
    ham_crossings = scaled.singular_value_crossings_hz()

    s_grid = scaled.evaluate(f_dense)
    sigmas_grid = np.linalg.svd(s_grid, compute_uv=False)
    n_ports = sigmas_grid.shape[1]

    bf_crossings = []
    for i in range(n_ports):
        diff_i = sigmas_grid[:, i] - 1.0
        sign_changes = np.where(diff_i[:-1] * diff_i[1:] <= 0.0)[0]
        for idx in sign_changes:
            fa, fb = float(f_dense[idx]), float(f_dense[idx + 1])

            def _obj(f_val, sv_idx=i):
                s_pt = scaled.evaluate([f_val])[0]
                sv = np.linalg.svd(s_pt, compute_uv=False)
                return float(sv[sv_idx] - 1.0)

            root = brentq(_obj, fa, fb, xtol=1e-6, rtol=1e-12)
            bf_crossings.append(float(root))

    bf_crossings = np.sort(np.asarray(bf_crossings, dtype=float))
    assert ham_crossings.size >= 1
    assert ham_crossings.size == bf_crossings.size

    rel_err = float(
        np.max(np.abs(ham_crossings - bf_crossings) / np.maximum(bf_crossings, 1.0))
    )
    bf_peak_idx = int(np.argmax(sigmas_grid[:, 0]))
    bf_peak_f = float(f_dense[bf_peak_idx])
    bf_peak_sigma = float(sigmas_grid[bf_peak_idx, 0])

    violations = scaled.passivity_violations()
    assert len(violations) >= 1
    contains_peak = any(f_lo <= bf_peak_f <= f_hi for f_lo, f_hi, _, _ in violations)

    print(
        f"P2: n_crossings={ham_crossings.size}, crossings_hz={ham_crossings}, "
        f"rel_err={rel_err:.3e}, bf_peak_f={bf_peak_f:.6e}, "
        f"bf_peak_sigma={bf_peak_sigma:.6f}, violations={violations}"
    )
    assert rel_err <= 1e-6
    assert contains_peak


def test_p3_passivity_enforcement():
    """
    P3: Passivity enforcement on the scaled V2 model yields a passive model
    (is_passive() True and brute-force sigma_max <= 1 on 20001 points) using
    residue_perturbation, with smaller in-band RMS change than the uniform
    scaling baseline, and leaves an already passive model unchanged.
    """
    passive_orig, scaled, freqs_hz, f_dense = _scaled_nonpassive_ladder_model()
    margin = 1e-3
    enforced, info = scaled.enforce_passivity(freqs_hz, margin=margin)

    assert enforced.is_passive() is True
    sig_dense_after = float(
        np.max(np.linalg.svd(enforced.evaluate(f_dense), compute_uv=False))
    )
    assert sig_dense_after <= 1.0
    assert info["method"] == "residue_perturbation"

    scale_baseline = 1.0 / (info["sigma_peak_before"] * (1.0 + margin))
    s_orig = scaled.evaluate(freqs_hz)
    s_baseline = s_orig * scale_baseline
    rms_baseline = float(np.sqrt(np.mean(np.abs(s_baseline - s_orig) ** 2)))
    rms_pert = float(info["rms_change"])
    ratio = rms_pert / rms_baseline

    unchanged, info_passive = passive_orig.enforce_passivity(freqs_hz, margin=margin)
    assert np.array_equal(unchanged.poles_rad_s, passive_orig.poles_rad_s)
    assert np.array_equal(unchanged.residues, passive_orig.residues)
    assert np.array_equal(unchanged.d, passive_orig.d)
    assert info_passive["rms_change"] == 0.0

    print(
        f"P3: method={info['method']}, n_iter={info['n_iter']}, "
        f"sigma_peak_before={info['sigma_peak_before']:.6f}, "
        f"sigma_peak_after={info['sigma_peak_after']:.6f}, "
        f"sig_dense_after={sig_dense_after:.6f}, "
        f"rms_pert={rms_pert:.3e}, rms_baseline={rms_baseline:.3e}, ratio={ratio:.4f}"
    )
    assert rms_pert < rms_baseline


def test_x1_touchstone_and_npz_roundtrip(tmp_path):
    """
    X1: Touchstone export/import reproduces model evaluation to 1e-10, and
    NPZ save/load round-trip is exact.
    """
    model, freqs_hz = _synthetic_seven_pole_model()
    ts_path = tmp_path / "model.s2p"
    npz_path = tmp_path / "model.npz"

    model.write_touchstone(ts_path, freqs_hz, comment="vectorfit test")
    f_read, s_read, z0_read = read_touchstone(ts_path)
    s_eval = model.evaluate(freqs_hz)
    ts_err = float(np.max(np.abs(s_read - s_eval)))

    model.save(npz_path)
    loaded = RationalModel.load(npz_path)
    npz_pole_diff = float(np.max(np.abs(loaded.poles_rad_s - model.poles_rad_s)))
    npz_res_diff = float(np.max(np.abs(loaded.residues - model.residues)))
    npz_d_diff = float(np.max(np.abs(loaded.d - model.d)))

    print(
        f"X1: ts_err={ts_err:.3e}, npz_diffs=({npz_pole_diff:.3e}, "
        f"{npz_res_diff:.3e}, {npz_d_diff:.3e})"
    )
    np.testing.assert_allclose(f_read, freqs_hz)
    assert z0_read == model.z0_ohm
    assert ts_err <= 1e-10
    assert npz_pole_diff == 0.0
    assert npz_res_diff == 0.0
    assert npz_d_diff == 0.0
