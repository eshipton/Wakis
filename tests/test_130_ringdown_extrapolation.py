# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Tests for time-domain ring-down extrapolation (`wakis.ringdown`) and adaptive
stopping in `wakis.sparameters.s_matrix`.
"""

import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0
from scipy.signal import lfilter

import wakis
from wakis.lumped import LumpedPort, _dtft
from wakis.ringdown import (
    RingdownModel,
    RingdownStopper,
    decimation_factor,
    dtft,
    extrapolated_dtft,
    fit_ringdown,
)
from wakis.sources import GaussianSource
from wakis.sparameters import s_matrix


def _sy_signal(n_samples=6007):
    """
    Synthetic 5-mode + 1 real-pole ring-down signal SY and its exact infinite
    discrete Fourier spectrum.
    """
    dt_s = 2e-12
    t_first_s = 0.5 * dt_s
    t_s = t_first_s + np.arange(n_samples, dtype=float) * dt_s

    f_modes_hz = np.array([4.06e9, 5.83e9, 6.96e9, 7.96e9, 8.12e9])
    q_modes = np.array([310.0, 870.0, 240.0, 1300.0, 520.0])
    g_modes_hz = f_modes_hz / (2.0 * q_modes)
    F_pos_hz = f_modes_hz + 1j * g_modes_hz
    a_pos = np.array(
        [
            1.0 + 0.0j,
            0.6 * np.exp(0.7j),
            0.8 * np.exp(-1.9j),
            0.5 * np.exp(2.2j),
            0.7 * np.exp(0.3j),
        ]
    )
    g0_hz = 2e8
    F_real_hz = np.array([1j * g0_hz])
    a_real = np.array([0.3 + 0.0j])

    F_all_hz = np.concatenate([F_pos_hz, -F_pos_hz.conj(), F_real_hz])
    a_all = np.concatenate([a_pos, a_pos.conj(), a_real])

    x = 2.0 * np.sum(
        a_pos[None, :] * np.exp(2j * np.pi * t_s[:, None] * F_pos_hz[None, :]), axis=1
    ).real + 0.3 * np.exp(-2.0 * np.pi * g0_hz * t_s)

    freqs_hz = np.linspace(3.5e9, 8.5e9, 501)
    fmax_hz = 9.5e9

    theta = 2j * np.pi * (F_all_hz[None, :] - freqs_hz[:, None]) * dt_s
    num = a_all[None, :] * np.exp(
        2j * np.pi * (F_all_hz[None, :] - freqs_hz[:, None]) * t_first_s
    )
    exact_spec = dt_s * np.sum(num / (1.0 - np.exp(theta)), axis=1)
    peak = float(np.max(np.abs(exact_spec)))

    return {
        "x": x,
        "t_s": t_s,
        "t_first_s": t_first_s,
        "dt_s": dt_s,
        "freqs_hz": freqs_hz,
        "fmax_hz": fmax_hz,
        "F_all_hz": F_all_hz,
        "a_all": a_all,
        "F_pos_hz": F_pos_hz,
        "a_pos": a_pos,
        "exact_spec": exact_spec,
        "peak": peak,
    }


def test_i1_dtft_chunked():
    """
    I1: Chunked `dtft` (chunk=97) matches the direct outer-product kernel sum
    and `wakis.lumped._dtft` to 1e-13 relative on N = 1013 samples and 31
    frequencies.
    """
    rng = np.random.default_rng(7)
    n_samples = 1013
    dt_s = 2e-12
    t_first_s = 0.5 * dt_s
    t_s = t_first_s + np.arange(n_samples, dtype=float) * dt_s
    signal = rng.normal(size=n_samples)
    freqs_hz = np.linspace(1e9, 9e9, 31)

    spec_chunk = dtft(signal, t_first_s, dt_s, freqs_hz, chunk=97)
    spec_direct = (np.exp(-2j * np.pi * np.outer(freqs_hz, t_s)) @ signal) * dt_s
    spec_lumped = _dtft(signal, t_s, freqs_hz)

    rel_direct = float(
        np.linalg.norm(spec_chunk - spec_direct) / np.linalg.norm(spec_direct)
    )
    rel_lumped = float(
        np.linalg.norm(spec_chunk - spec_lumped) / np.linalg.norm(spec_lumped)
    )
    print(f"I1: rel_direct={rel_direct:.3e}, rel_lumped={rel_lumped:.3e}")
    assert rel_direct <= 1e-13
    assert rel_lumped <= 1e-13


def test_i2_tail_and_energy_against_bruteforce():
    """
    I2: `RingdownModel.tail` and `tail_energy` of a hand-built 7-pole model
    (3 conjugate pairs + 1 real pole, decay times between 50 and 5000 samples,
    t_ref != 0, samples at (n + 1/2) dt) match brute-force sums over samples
    until |u|^n < 1e-17 to 1e-12 relative.
    """
    dt_s = 2e-12
    f_pair_hz = np.array([4.3e9, 6.1e9, 7.8e9])
    tau_pair_samples = np.array([65.0, 420.0, 3500.0])
    g_pair_hz = 1.0 / (2.0 * np.pi * tau_pair_samples * dt_s)
    F_pos = f_pair_hz + 1j * g_pair_hz
    c_pos = np.array([0.8 * np.exp(0.4j), 0.5 * np.exp(-1.1j), 0.3 * np.exp(1.7j)])

    tau_real_samples = 180.0
    g_real_hz = 1.0 / (2.0 * np.pi * tau_real_samples * dt_s)
    F_all = np.concatenate([F_pos, -F_pos.conj(), [1j * g_real_hz]])
    c_all = np.concatenate([c_pos, c_pos.conj(), [0.4 + 0.0j]])

    t_ref_s = 123.5 * dt_s
    n_start = 411
    t_tail_s = (n_start + 0.5) * dt_s

    model = RingdownModel(
        complex_frequency_hz=F_all,
        amplitude=c_all,
        t_ref_s=t_ref_s,
        dt_s=dt_s,
        decimation=1,
        rcond=1e-10,
        n_fit=200,
        n_select=100,
        n_heldout=100,
        eps_fit=0.0,
        eps_select=0.0,
        eps_heldout=0.0,
        candidates=[],
    )

    u_abs_max = float(np.max(np.abs(np.exp(2j * np.pi * F_all * dt_s))))
    n_brute = int(np.ceil(np.log(1e-17) / np.log(u_abs_max))) + 10
    t_brute = t_tail_s + np.arange(n_brute, dtype=float) * dt_s
    x_brute = model(t_brute)

    freqs_hz = np.linspace(3.5e9, 8.5e9, 43)
    tail_brute = dtft(x_brute, t_tail_s, dt_s, freqs_hz)
    tail_closed = model.tail(freqs_hz, t_tail_s)
    rel_tail = float(
        np.linalg.norm(tail_closed - tail_brute) / np.linalg.norm(tail_brute)
    )

    energy_brute = float(dt_s * np.sum(np.abs(x_brute) ** 2))
    energy_closed = model.tail_energy(t_tail_s)
    rel_energy = abs(energy_closed - energy_brute) / energy_brute

    print(
        f"I2: n_brute={n_brute}, rel_tail={rel_tail:.3e}, rel_energy={rel_energy:.3e}"
    )
    assert rel_tail <= 1e-12
    assert rel_energy <= 1e-12


def test_i3_cut_point_independence():
    """
    I3: For SY with exact poles in a `RingdownModel`, `dtft(x[:N1]) + tail(N1)`
    equals `dtft(x[:N2]) + tail(N2)` to 1e-9 of peak for (N1, N2) = (3001, 6007).
    """
    sy = _sy_signal(6007)
    n1, n2 = 3001, 6007
    t_ref_s = sy["t_first_s"]
    c_ref = sy["a_all"] * np.exp(2j * np.pi * sy["F_all_hz"] * t_ref_s)
    model = RingdownModel(
        complex_frequency_hz=sy["F_all_hz"],
        amplitude=c_ref,
        t_ref_s=t_ref_s,
        dt_s=sy["dt_s"],
        decimation=1,
        rcond=1e-10,
        n_fit=1500,
        n_select=750,
        n_heldout=750,
        eps_fit=0.0,
        eps_select=0.0,
        eps_heldout=0.0,
        candidates=[],
    )

    t_tail_1 = sy["t_first_s"] + n1 * sy["dt_s"]
    t_tail_2 = sy["t_first_s"] + n2 * sy["dt_s"]
    spec1 = dtft(
        sy["x"][:n1], sy["t_first_s"], sy["dt_s"], sy["freqs_hz"]
    ) + model.tail(sy["freqs_hz"], t_tail_1)
    spec2 = dtft(
        sy["x"][:n2], sy["t_first_s"], sy["dt_s"], sy["freqs_hz"]
    ) + model.tail(sy["freqs_hz"], t_tail_2)
    rel_diff = float(np.max(np.abs(spec1 - spec2)) / sy["peak"])
    print(f"I3: cut_point_rel_diff={rel_diff:.3e}")
    assert rel_diff <= 1e-9


def test_i4_decimation_invariance():
    """
    I4: Poles fitted on SY (N = 3001) with alias_margin = 2 and alias_margin = 4
    use distinct decimation factors and agree to 1e-8 relative.
    """
    sy = _sy_signal(3001)
    m2 = fit_ringdown(
        sy["x"], sy["t_first_s"], sy["dt_s"], sy["fmax_hz"], alias_margin=2.0
    )
    m4 = fit_ringdown(
        sy["x"], sy["t_first_s"], sy["dt_s"], sy["fmax_hz"], alias_margin=4.0
    )
    assert m2.decimation != m4.decimation
    assert m2.complex_frequency_hz.size == m4.complex_frequency_hz.size
    rel_pole_diff = float(
        np.max(
            np.abs(m2.complex_frequency_hz - m4.complex_frequency_hz)
            / np.abs(m2.complex_frequency_hz)
        )
    )
    print(
        f"I4: D2={m2.decimation}, D4={m4.decimation}, rel_pole_diff={rel_pole_diff:.3e}"
    )
    assert rel_pole_diff <= 1e-8


def test_t1a_exact_ringdown():
    """
    T1a: On exact SY (N = 6007, n_free = 0), every true pole (both signs) is
    matched to 1e-9 relative, extrapolated spectrum error <= 1e-9 of peak,
    truncated spectrum error >= 0.1, and imaginary part of the model at sample
    times <= 1e-8 of its real part (rms).
    """
    sy = _sy_signal(6007)
    x_ext, x_trunc, model = extrapolated_dtft(
        sy["x"], sy["t_first_s"], sy["dt_s"], sy["freqs_hz"], 0, sy["fmax_hz"]
    )

    pole_errs = [
        float(np.min(np.abs(model.complex_frequency_hz - f_true)) / np.abs(f_true))
        for f_true in sy["F_all_hz"]
    ]
    max_pole_err = max(pole_errs)
    ext_err = float(np.max(np.abs(x_ext - sy["exact_spec"])) / sy["peak"])
    trunc_err = float(np.max(np.abs(x_trunc - sy["exact_spec"])) / sy["peak"])

    y_samples = model(sy["t_s"])
    imag_real_rms = float(
        np.linalg.norm(y_samples.imag) / np.linalg.norm(y_samples.real)
    )

    print(
        f"T1a: max_pole_err={max_pole_err:.3e}, ext_err={ext_err:.3e}, "
        f"trunc_err={trunc_err:.3e}, imag_real_rms={imag_real_rms:.3e}"
    )
    assert max_pole_err <= 1e-9
    assert ext_err <= 1e-9
    assert trunc_err >= 0.1
    assert imag_real_rms <= 1e-8


def test_t1b_noisy_ringdown():
    """
    T1b: On SY + white noise (sigma = 1e-4 max|x|, seeds 11-15, N = 12011),
    extrapolated error <= 5e-3 of peak, effectivity ratio err / est <= 5, and
    truncated control error >= 0.1 for every seed.
    """
    sy = _sy_signal(12011)
    sigma = 1e-4 * float(np.max(np.abs(sy["x"])))
    t_tail_s = sy["t_first_s"] + sy["x"].size * sy["dt_s"]

    errors = []
    ratios = []
    for seed in (11, 12, 13, 14, 15):
        rng = np.random.default_rng(seed)
        x_noisy = sy["x"] + rng.normal(0.0, sigma, size=sy["x"].size)
        x_ext, x_trunc, model = extrapolated_dtft(
            x_noisy, sy["t_first_s"], sy["dt_s"], sy["freqs_hz"], 0, sy["fmax_hz"]
        )
        ext_err = float(np.max(np.abs(x_ext - sy["exact_spec"])) / sy["peak"])
        trunc_err = float(np.max(np.abs(x_trunc - sy["exact_spec"])) / sy["peak"])
        err_est = float(
            model.eps_heldout
            * np.max(model.tail_amplified(sy["freqs_hz"], t_tail_s))
            / sy["peak"]
        )
        ratio = ext_err / err_est
        errors.append(ext_err)
        ratios.append(ratio)
        print(
            f"T1b seed={seed}: ext_err={ext_err:.4e}, err_est={err_est:.4e}, "
            f"ratio={ratio:.3f}, trunc_err={trunc_err:.4e}"
        )
        assert ext_err <= 5e-3
        assert ratio <= 5.0
        assert trunc_err >= 0.1
    assert decimation_factor(sy["dt_s"], sy["fmax_hz"]) >= 1


def test_t3_heldout_unseen_burst():
    """
    T3: On a 3-mode exact ring-down (L = 6007) with an unmodelled burst added
    only in the held-out window, eps_select <= 1e-8 while eps_heldout is within
    10% of ||burst|| / ||x|| on the held-out window.
    """
    sy = _sy_signal(6007)
    L = 6007
    t_s = sy["t_s"]
    F3 = sy["F_pos_hz"][:3]
    a3 = sy["a_pos"][:3]
    x_clean = (
        2.0
        * np.sum(
            a3[None, :] * np.exp(2j * np.pi * t_s[:, None] * F3[None, :]), axis=1
        ).real
    )

    n_heldout = L // 4
    idx_b = L - n_heldout
    t_b = t_s[idx_b]
    f_b = 6.4e9
    tau_b = 400.0 * sy["dt_s"]
    burst = (
        0.5
        * np.exp(-(t_s[idx_b:] - t_b) / tau_b)
        * np.cos(2.0 * np.pi * f_b * (t_s[idx_b:] - t_b))
    )
    x = x_clean.copy()
    x[idx_b:] += burst

    expected_heldout = float(np.linalg.norm(burst) / np.linalg.norm(x[idx_b:]))
    model = fit_ringdown(x, sy["t_first_s"], sy["dt_s"], sy["fmax_hz"])
    rel_diff = abs(model.eps_heldout - expected_heldout) / expected_heldout
    print(
        f"T3: eps_select={model.eps_select:.3e}, eps_heldout={model.eps_heldout:.4e}, "
        f"expected={expected_heldout:.4e}, rel_diff={rel_diff:.3e}"
    )
    assert model.eps_select <= 1e-8
    assert rel_diff <= 0.10


class _PortStub:
    """Lightweight port stub with growing sample lists for synthetic stopper tests."""

    def __init__(self, impedance=50.0):
        self.impedance = float(impedance)
        self.V_rec = []
        self.I_s_rec = []
        self.t_rec = []


def _t4_synthetic_twoport(n_samples=40000):
    """
    Synthetic 2-port signals V_1, V_2 from causal discrete convolution of a
    Gaussian current source with a 4-mode impulse response h_i[m].
    """
    dt_s = 2e-12
    z0_ohm = 50.0
    src = GaussianSource(6e9, 1.5e9)
    t_s = (np.arange(n_samples, dtype=float) + 0.5) * dt_s
    i_s = np.asarray(src(t_s), dtype=float) / z0_ohm

    f_hz = np.array([4.1e9, 5.8e9, 7.0e9, 7.9e9])
    q_modes = np.array([180.0, 290.0, 190.0, 590.0])
    g_hz = f_hz / (2.0 * q_modes)
    F_hz = f_hz + 1j * g_hz
    u = np.exp(2j * np.pi * F_hz * dt_s)

    c1 = (
        np.array([3.0, 4.0 * np.exp(1.1j), 2.0 * np.exp(-0.4j), 5.0 * np.exp(2.0j)])
        * 1e-3
    )
    c2 = (
        np.array([2.0 * np.exp(0.5j), 3.0 * np.exp(-2.2j), 4.0, 2.0 * np.exp(1.3j)])
        * 1e-3
    )

    v1 = np.zeros(n_samples, dtype=float)
    v2 = np.zeros(n_samples, dtype=float)
    for ck, uk in zip(c1, u):
        v1 += 2.0 * lfilter([ck], [1.0, -uk], i_s).real
    for ck, uk in zip(c2, u):
        v2 += 2.0 * lfilter([ck], [1.0, -uk], i_s).real

    freqs_hz = np.linspace(3.5e9, 8.5e9, 201)
    z_inv = np.exp(-2j * np.pi * freqs_hz[:, None] * dt_s)
    h1_f = np.sum(c1[None, :] / (1.0 - u[None, :] * z_inv), axis=1) + np.sum(
        c1.conj()[None, :] / (1.0 - u.conj()[None, :] * z_inv), axis=1
    )
    h2_f = np.sum(c2[None, :] / (1.0 - u[None, :] * z_inv), axis=1) + np.sum(
        c2.conj()[None, :] / (1.0 - u.conj()[None, :] * z_inv), axis=1
    )
    s_exact = np.column_stack([2.0 * h1_f / z0_ohm - 1.0, 2.0 * h2_f / z0_ohm])

    return {
        "dt_s": dt_s,
        "z0_ohm": z0_ohm,
        "t_s": t_s,
        "i_s": i_s,
        "v1": v1,
        "v2": v2,
        "freqs_hz": freqs_hz,
        "s_exact": s_exact,
        "fmax_hz": 10.5e9,
    }


def test_t4_stopper_synthetic_twoport():
    """
    T4: `RingdownStopper` on an exact synthetic two-port stops before 20000
    steps with max |S - exact| <= 1e-6 while truncation at n_stop is wrong by
    >= 0.1 and incremental Fourier sums agree with `dtft` to 1e-12; with noise
    1e-5 max|V| (seeds 21-25) it stops before 20000 with error <= 3e-3.
    """
    data = _t4_synthetic_twoport(40000)
    p1 = _PortStub(data["z0_ohm"])
    p2 = _PortStub(data["z0_ohm"])
    stopper = RingdownStopper(
        [p1, p2],
        driven=0,
        freqs_hz=data["freqs_hz"],
        fmax_hz=data["fmax_hz"],
        passive=False,
        energy_closure_min=None,
    )

    n_stop = None
    for n in range(40000):
        t_n = float(data["t_s"][n])
        p1.t_rec.append(t_n)
        p2.t_rec.append(t_n)
        p1.I_s_rec.append(float(data["i_s"][n]))
        p2.I_s_rec.append(0.0)
        p1.V_rec.append(float(data["v1"][n]))
        p2.V_rec.append(float(data["v2"][n]))
        if stopper(None, n):
            n_stop = n
            break

    if n_stop is None:
        print("T4 clean: n_stop=None (did not stop in 40000 steps)")
    assert n_stop is not None and n_stop < 20000
    s_ext = stopper.s_column()
    err_clean = float(np.max(np.abs(s_ext - data["s_exact"])))

    t_first_s = float(data["t_s"][0])
    dt_s = data["dt_s"]
    x1_ref = dtft(p1.V_rec, t_first_s, dt_s, data["freqs_hz"])
    x2_ref = dtft(p2.V_rec, t_first_s, dt_s, data["freqs_hz"])
    is_ref = dtft(p1.I_s_rec, t_first_s, dt_s, data["freqs_hz"])
    inc_err = max(
        float(np.linalg.norm(stopper._X[0] - x1_ref) / np.linalg.norm(x1_ref)),
        float(np.linalg.norm(stopper._X[1] - x2_ref) / np.linalg.norm(x2_ref)),
        float(np.linalg.norm(stopper._I_s - is_ref) / np.linalg.norm(is_ref)),
    )

    s_trunc = stopper._truncated_s_column()
    err_trunc = float(np.max(np.abs(s_trunc - data["s_exact"])))
    print(
        f"T4 clean: n_stop={n_stop}, err_clean={err_clean:.3e}, "
        f"err_trunc={err_trunc:.3e}, inc_err={inc_err:.3e}"
    )
    assert err_clean <= 1e-6
    assert err_trunc >= 0.1
    assert inc_err <= 1e-12

    v_scale = 1e-5 * float(max(np.max(np.abs(data["v1"])), np.max(np.abs(data["v2"]))))
    for seed in (21, 22, 23, 24, 25):
        rng = np.random.default_rng(seed)
        v1_noisy = data["v1"] + rng.normal(0.0, v_scale, size=data["v1"].size)
        v2_noisy = data["v2"] + rng.normal(0.0, v_scale, size=data["v2"].size)
        p1_n = _PortStub(data["z0_ohm"])
        p2_n = _PortStub(data["z0_ohm"])
        stopper_n = RingdownStopper(
            [p1_n, p2_n],
            driven=0,
            freqs_hz=data["freqs_hz"],
            fmax_hz=data["fmax_hz"],
            passive=False,
            energy_closure_min=None,
        )
        n_stop_seed = None
        for n in range(40000):
            t_n = float(data["t_s"][n])
            p1_n.t_rec.append(t_n)
            p2_n.t_rec.append(t_n)
            p1_n.I_s_rec.append(float(data["i_s"][n]))
            p2_n.I_s_rec.append(0.0)
            p1_n.V_rec.append(float(v1_noisy[n]))
            p2_n.V_rec.append(float(v2_noisy[n]))
            if stopper_n(None, n):
                n_stop_seed = n
                break
        assert n_stop_seed is not None and n_stop_seed < 20000
        err_seed = float(np.max(np.abs(stopper_n.s_column() - data["s_exact"])))
        print(f"T4 noisy seed={seed}: n_stop={n_stop_seed}, err={err_seed:.4e}")
        assert err_seed <= 3e-3


def test_t5_energy_guard():
    """
    T5: With a stub solver returning k times the exact remaining port energy
    from a 200000-sample record, k = 1 stops with energy_closure within 1% of 1,
    whereas k = 10 never stops in 40000 steps (closure ~ 0.1 < 0.5) and
    `converged` is False.
    """
    data = _t4_synthetic_twoport(200000)
    inst_energy = data["dt_s"] * (data["v1"] ** 2 + data["v2"] ** 2) / data["z0_ohm"]
    rem_energy = np.cumsum(inst_energy[::-1])[::-1]

    class _EnergySolverStub:
        def __init__(self, scale):
            self.scale = float(scale)
            self.dt = data["dt_s"]
            self.current_n = 0

        def field_energy(self):
            return self.scale * float(rem_energy[self.current_n + 1])

    results = {}
    for k_scale in (1.0, 10.0):
        p1 = _PortStub(data["z0_ohm"])
        p2 = _PortStub(data["z0_ohm"])
        solver_stub = _EnergySolverStub(k_scale)
        stopper = RingdownStopper(
            [p1, p2],
            driven=0,
            freqs_hz=data["freqs_hz"],
            fmax_hz=data["fmax_hz"],
            passive=False,
            energy_closure_min=0.5,
        )
        stopped_at = None
        for n in range(40000):
            solver_stub.current_n = n
            t_n = float(data["t_s"][n])
            p1.t_rec.append(t_n)
            p2.t_rec.append(t_n)
            p1.I_s_rec.append(float(data["i_s"][n]))
            p2.I_s_rec.append(0.0)
            p1.V_rec.append(float(data["v1"][n]))
            p2.V_rec.append(float(data["v2"][n]))
            if stopper(solver_stub, n):
                stopped_at = n
                break
        stopper.finalize(solver_stub)
        results[k_scale] = (stopped_at, stopper.info)

    stop_k1, info_k1 = results[1.0]
    closure_k1 = info_k1["history"][-1]["energy_closure"]
    stop_k10, info_k10 = results[10.0]
    closure_k10 = info_k10["history"][-1]["energy_closure"]
    print(
        f"T5: k=1 stop={stop_k1}, closure={closure_k1:.6f}; "
        f"k=10 stop={stop_k10}, converged={info_k10['converged']}, closure={closure_k10:.6f}"
    )
    assert stop_k1 is not None and info_k1["converged"] is True
    assert abs(closure_k1 - 1.0) <= 0.01
    assert stop_k10 is None and info_k10["converged"] is False
    assert closure_k10 < 0.5


def _line_params():
    """Parameters of the parallel-plate TEM line from test_022_lumped_ports.py."""
    eta0 = float(np.sqrt(mu_0 / epsilon_0))
    dz = 2e-3
    gap, width = 10e-3, 40e-3
    z_line = eta0 * gap / width
    freqs = np.linspace(1e9, 5e9, 5)
    src = GaussianSource(frequency=3e9, fwidth=1.5e9)
    return {
        "dz": dz,
        "gap": gap,
        "width": width,
        "z_line": z_line,
        "freqs": freqs,
        "src": src,
        "nt_max": 4000,
    }


def _line_solver():
    """Create the parallel-plate TEM line solver."""
    p = _line_params()
    grid = wakis.GridFIT3D(
        0.0,
        p["gap"],
        -p["width"] / 2.0,
        p["width"] / 2.0,
        -0.06,
        0.06,
        6,
        3,
        61,
        verbose=0,
    )
    return wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "periodic", "cpml"],
        bc_high=["pec", "periodic", "cpml"],
        n_pml=10,
        verbose=0,
    )


def _gap(z, **kwargs):
    """Sheet of x edges spanning the plate gap over the full width at z."""
    p = _line_params()
    return dict(
        component="x",
        center=(p["gap"] / 2.0, 0.0, z),
        size=(p["gap"], p["width"], 0.0),
        **kwargs,
    )


def test_h1_emsolve_stop_condition_hook():
    """
    H1: `emsolve(stop_condition=lambda s, n: n == 122)` stops with
    `solver.Nt == 123` and 123 recorded port samples; without `stop_condition`
    the run records all Nt samples.
    """
    p = _line_params()
    solver_stop = _line_solver()
    port_stop = LumpedPort(p["src"], **_gap(0.0))
    solver_stop.emsolve(250, source=port_stop, stop_condition=lambda s, n: n == 122)

    solver_full = _line_solver()
    port_full = LumpedPort(p["src"], **_gap(0.0))
    solver_full.emsolve(250, source=port_full)

    print(
        f"H1: solver_stop.Nt={solver_stop.Nt}, len(t_rec)={len(port_stop.t_rec)}, "
        f"solver_full.Nt={solver_full.Nt}"
    )
    assert solver_stop.Nt == 123
    assert len(port_stop.t_rec) == 123
    assert solver_full.Nt == 250
    assert len(port_full.t_rec) == 250


def test_i5_power_wave_identities():
    """
    I5: On a 600-step run of the TEM line, `a == sqrt(Z0) dtft(I_s) / 2` and
    `b == V / sqrt(Z0) - a` match `LumpedPort.power_waves` to 1e-12 relative.
    """
    p = _line_params()
    z0 = 50.0
    solver = _line_solver()
    port = LumpedPort(p["src"], **_gap(0.0, impedance=z0))
    solver.emsolve(600, source=port)

    a_ref, b_ref = port.power_waves(p["freqs"])
    t_first_s = float(port.t_rec[0])
    dt_s = float(solver.dt)
    v_f = dtft(port.V_rec, t_first_s, dt_s, p["freqs"])
    is_f = dtft(port.I_s_rec, t_first_s, dt_s, p["freqs"])
    a_ident = 0.5 * np.sqrt(z0) * is_f
    b_ident = v_f / np.sqrt(z0) - a_ident

    rel_a = float(np.linalg.norm(a_ident - a_ref) / np.linalg.norm(a_ref))
    rel_b = float(np.linalg.norm(b_ident - b_ref) / np.linalg.norm(b_ref))
    print(f"I5: rel_a={rel_a:.3e}, rel_b={rel_b:.3e}")
    assert rel_a <= 1e-12
    assert rel_b <= 1e-12


def test_l1_low_q_open_line_no_harm():
    """
    L1: On the low-Q open two-port line, `s_matrix` with `extrapolate=True,
    stop_when_energy_decayed=1e-6` matches the legacy `s_matrix` call to 1e-10
    and takes the exact same number of steps.
    """
    p = _line_params()
    n_cells, z0 = 10, 50.0
    ports = [
        LumpedPort(**_gap(-n_cells * p["dz"] / 2.0, impedance=z0)),
        LumpedPort(**_gap(n_cells * p["dz"] / 2.0, impedance=z0)),
    ]

    legacy_steps = []

    def _legacy_factory():
        s = _line_solver()
        legacy_steps.append(s)
        return s

    s_leg = s_matrix(
        _legacy_factory,
        ports,
        p["src"],
        p["nt_max"],
        p["freqs"],
        stop_when_energy_decayed=1e-6,
    )
    nt_leg = [s.Nt for s in legacy_steps]

    s_ext, infos = s_matrix(
        _line_solver,
        ports,
        p["src"],
        p["nt_max"],
        p["freqs"],
        extrapolate=True,
        return_info=True,
        stop_when_energy_decayed=1e-6,
    )
    nt_ext = [info["n_steps"] for info in infos]
    max_diff = float(np.max(np.abs(s_ext - s_leg)))
    print(f"L1: nt_leg={nt_leg}, nt_ext={nt_ext}, max_diff={max_diff:.3e}")
    assert nt_ext == nt_leg
    assert max_diff <= 1e-10


def _cavity_setup(impedance_ohm=5e3):
    """
    PEC rectangular cavity bed C (62 x 6 x 46 mm, 31 x 3 x 23 cells) with two
    full-height y-directed LumpedPorts at (14, 3, 10) mm and (38, 3, 32) mm.
    """
    a_m, b_m, d_m = 62e-3, 6e-3, 46e-3
    nx, ny, nz = 31, 3, 23

    def solver_factory():
        grid = wakis.GridFIT3D(
            0.0, a_m, 0.0, b_m, 0.0, d_m, nx + 1, ny + 1, nz + 1, verbose=0
        )
        return wakis.SolverFIT3D(
            grid,
            bc_low=["pec", "pec", "pec"],
            bc_high=["pec", "pec", "pec"],
            verbose=0,
        )

    p1_pos = (14e-3, 3e-3, 10e-3)
    p2_pos = (38e-3, 3e-3, 32e-3)
    ports = [
        LumpedPort(
            component="y",
            center=p1_pos,
            size=(0.0, b_m, 0.0),
            impedance=float(impedance_ohm),
        ),
        LumpedPort(
            component="y",
            center=p2_pos,
            size=(0.0, b_m, 0.0),
            impedance=float(impedance_ohm),
        ),
    ]
    src = GaussianSource(6e9, 1.5e9)
    freqs_hz = np.linspace(3.5e9, 8.5e9, 201)
    dt_s = float(solver_factory().dt)
    fmax_hz = max(float(np.max(freqs_hz)), float(src.frequency + 3.0 * src.fwidth))
    return {
        "a_m": a_m,
        "b_m": b_m,
        "d_m": d_m,
        "p_coords": [p1_pos, p2_pos],
        "r_ohm": float(impedance_ohm),
        "solver_factory": solver_factory,
        "ports": ports,
        "src": src,
        "freqs_hz": freqs_hz,
        "dt_s": dt_s,
        "fmax_hz": fmax_hz,
        "n_ref": 300000,
    }


@pytest.fixture(scope="module")
def cavity_bed_results():
    """
    Run the PEC cavity bed C once for the slow test suite (reference 300k,
    convergence check 225k, adaptive extrapolated run, and truncated control).
    """
    cfg = _cavity_setup(5e3)
    n_ref = cfg["n_ref"]
    s_ref = s_matrix(
        cfg["solver_factory"], cfg["ports"], cfg["src"], n_ref, cfg["freqs_hz"]
    )
    s_225k = s_matrix(
        cfg["solver_factory"], cfg["ports"], cfg["src"], 225000, cfg["freqs_hz"]
    )
    s_ext, infos = s_matrix(
        cfg["solver_factory"],
        cfg["ports"],
        cfg["src"],
        n_ref,
        cfg["freqs_hz"],
        extrapolate=True,
        return_info=True,
    )
    n_trunc = max(info["n_steps"] for info in infos)
    s_trunc = s_matrix(
        cfg["solver_factory"], cfg["ports"], cfg["src"], n_trunc, cfg["freqs_hz"]
    )
    return {
        "cfg": cfg,
        "s_ref": s_ref,
        "s_225k": s_225k,
        "s_ext": s_ext,
        "infos": infos,
        "n_trunc": n_trunc,
        "s_trunc": s_trunc,
    }


@pytest.mark.slow
def test_c1_reference_converged(cavity_bed_results):
    """
    C1: Legacy cavity S-matrix at Nt = 225000 differs from Nt = 300000 by at
    most 1e-4.
    """
    diff = float(
        np.max(np.abs(cavity_bed_results["s_225k"] - cavity_bed_results["s_ref"]))
    )
    print(f"C1: max |S_225k - S_ref| = {diff:.4e}")
    assert diff <= 1e-4


@pytest.mark.slow
def test_c2_cavity_adaptive_extrapolation(cavity_bed_results):
    """
    C2: Both adaptive runs converge in <= N_ref / 10 steps with max |S_ext - S_ref|
    <= 3e-3, while plain truncation at the same step count has error >= 0.1 and
    the maximum tail fraction is >= 0.2.
    """
    res = cavity_bed_results
    n_ref = res["cfg"]["n_ref"]
    infos = res["infos"]
    n_steps = [info["n_steps"] for info in infos]
    converged = [info["converged"] for info in infos]
    err_ext = float(np.max(np.abs(res["s_ext"] - res["s_ref"])))
    err_trunc = float(np.max(np.abs(res["s_trunc"] - res["s_ref"])))
    max_tail_frac = max(float(np.max(info["tail_fraction"])) for info in infos)

    print(
        f"C2: converged={converged}, n_steps={n_steps}, err_ext={err_ext:.4e}, "
        f"err_trunc={err_trunc:.4e}, max_tail_frac={max_tail_frac:.4f}"
    )
    assert all(converged)
    assert all(ns <= n_ref // 10 for ns in n_steps)
    assert max_tail_frac >= 0.2
    assert err_ext <= 3e-3
    assert err_trunc >= 0.1


@pytest.mark.slow
def test_c3_c6_unitarity_and_reciprocity(cavity_bed_results):
    """
    C3 & C6: Lossless cavity extrapolated S satisfies unitarity
    |sum_i |S_ij|^2 - 1| <= 5e-3 for every frequency and column (while
    truncated S violates unitarity by >= 0.05) and reciprocity
    |S_12 - S_21| <= 3e-3.
    """
    s_ext = cavity_bed_results["s_ext"]
    s_trunc = cavity_bed_results["s_trunc"]

    col_power_ext = np.sum(np.abs(s_ext) ** 2, axis=1)
    unitarity_defect_ext = float(np.max(np.abs(col_power_ext - 1.0)))

    col_power_trunc = np.sum(np.abs(s_trunc) ** 2, axis=1)
    unitarity_defect_trunc = float(np.max(np.abs(col_power_trunc - 1.0)))

    reciprocity_diff = float(np.max(np.abs(s_ext[:, 0, 1] - s_ext[:, 1, 0])))
    print(
        f"C3/C6: unitarity_ext={unitarity_defect_ext:.4e}, "
        f"unitarity_trunc={unitarity_defect_trunc:.4e}, "
        f"reciprocity={reciprocity_diff:.4e}"
    )
    assert unitarity_defect_ext <= 5e-3
    assert unitarity_defect_trunc >= 0.05
    assert reciprocity_diff <= 3e-3


@pytest.mark.slow
def test_c4_energy_closure_at_stop(cavity_bed_results):
    """
    C4: At the stopping check of each cavity run, |energy_closure - 1| is bounded
    by pi * fmax_hz * dt + 0.02.
    """
    cfg = cavity_bed_results["cfg"]
    bound = float(np.pi * cfg["fmax_hz"] * cfg["dt_s"] + 0.02)
    closures = [
        float(info["history"][-1]["energy_closure"])
        for info in cavity_bed_results["infos"]
    ]
    print(f"C4: closures={closures}, bound={bound:.4f}")
    for cl in closures:
        assert abs(cl - 1.0) <= bound


@pytest.mark.slow
def test_c5_fitted_poles_vs_perturbation_theory(cavity_bed_results):
    """
    C5: For every in-band TM_m0p cavity mode, the nearest fitted pole of port 1
    in run 1 agrees with the analytical resonant frequency f_mp to 1e-2 relative
    and the perturbation-theory quality factor Q_mp to 3e-2 relative.
    """
    cfg = cavity_bed_results["cfg"]
    a_m, b_m, d_m = cfg["a_m"], cfg["b_m"], cfg["d_m"]
    r_ohm = cfg["r_ohm"]
    f_lo = float(np.min(cfg["freqs_hz"]))
    f_hi = float(np.max(cfg["freqs_hz"]))

    poles_p1 = cavity_bed_results["infos"][0]["poles"][0]["complex_frequency_hz"]
    pos_mask = poles_p1.real > 0.0
    f_fit_all = poles_p1.real[pos_mask]
    q_fit_all = f_fit_all / (2.0 * poles_p1.imag[pos_mask])

    in_band_modes = []
    for m in range(1, 10):
        for p in range(1, 10):
            f_mp = 0.5 * c_light * float(np.sqrt((m / a_m) ** 2 + (p / d_m) ** 2))
            if f_lo <= f_mp <= f_hi:
                coupling = sum(
                    float(
                        np.sin(m * np.pi * xp / a_m) ** 2
                        * np.sin(p * np.pi * zp / d_m) ** 2
                    )
                    for xp, _, zp in cfg["p_coords"]
                )
                q_mp = float(
                    np.pi
                    * f_mp
                    * epsilon_0
                    * a_m
                    * d_m
                    * r_ohm
                    / (2.0 * b_m * coupling)
                )
                in_band_modes.append((m, p, f_mp, q_mp))

    assert len(in_band_modes) > 0
    for m, p, f_mp, q_mp in in_band_modes:
        idx = int(np.argmin(np.abs(f_fit_all - f_mp)))
        f_fit = float(f_fit_all[idx])
        q_fit = float(q_fit_all[idx])
        rel_f = abs(f_fit / f_mp - 1.0)
        rel_q = abs(q_fit / q_mp - 1.0)
        print(
            f"C5 TM_{m}0{p}: f_mp={f_mp / 1e9:.4f} GHz, f_fit={f_fit / 1e9:.4f} GHz "
            f"(rel_f={rel_f:.4e}); Q_mp={q_mp:.2f}, Q_fit={q_fit:.2f} (rel_q={rel_q:.4e})"
        )
        assert rel_f <= 1e-2
        assert rel_q <= 3e-2


@pytest.mark.slow
def test_e1_echo_line_energy_guard():
    """
    E1: On a 1.10 m PEC-shorted TEM delay line (580 cells), the energy closure
    is < 0.5 at every check before the round-trip echo time t_echo = 2 * 1.10 / c,
    the adaptive run with the guard enabled stops only after t_echo with
    max |S11 - S11_ref| <= 3e-3, and the guard-disabled outcome is reported.
    """
    p = _line_params()
    z_min, z_max = -0.06, 1.10
    nz = 580
    z0_port = p["z_line"] / 2.0
    freqs_hz = np.linspace(1e9, 5e9, 41)
    src = GaussianSource(3e9, 1.5e9)
    nt_ref = 60000

    def echo_solver_factory():
        grid = wakis.GridFIT3D(
            0.0,
            p["gap"],
            -p["width"] / 2.0,
            p["width"] / 2.0,
            z_min,
            z_max,
            6,
            3,
            nz + 1,
            verbose=0,
        )
        return wakis.SolverFIT3D(
            grid,
            bc_low=["pec", "periodic", "cpml"],
            bc_high=["pec", "periodic", "pec"],
            n_pml=10,
            verbose=0,
        )

    ports = [LumpedPort(**_gap(0.0, impedance=z0_port))]
    dt_s = float(echo_solver_factory().dt)
    t_echo_s = 2.0 * z_max / c_light

    s_ref = s_matrix(echo_solver_factory, ports, src, nt_ref, freqs_hz)

    s_guard_on, infos_on = s_matrix(
        echo_solver_factory,
        ports,
        src,
        nt_ref,
        freqs_hz,
        extrapolate={"min_fit_samples": 40},
        return_info=True,
        stop_when_energy_decayed=1e-8,
    )
    info_on = infos_on[0]
    n_steps_on = info_on["n_steps"]
    err_on = float(np.max(np.abs(s_guard_on - s_ref)))
    pre_echo_closures = [
        h["energy_closure"]
        for h in info_on["history"]
        if (h["n"] + 1) * dt_s < t_echo_s
    ]

    s_guard_off, infos_off = s_matrix(
        echo_solver_factory,
        ports,
        src,
        nt_ref,
        freqs_hz,
        extrapolate={"min_fit_samples": 40, "energy_closure_min": None},
        return_info=True,
        stop_when_energy_decayed=1e-8,
    )
    info_off = infos_off[0]
    n_steps_off = info_off["n_steps"]
    err_off = float(np.max(np.abs(s_guard_off - s_ref)))

    print(
        f"E1: t_echo={t_echo_s * 1e9:.3f} ns (step ~{t_echo_s / dt_s:.0f}); "
        f"guard_on: n_steps={n_steps_on} (t={n_steps_on * dt_s * 1e9:.3f} ns), "
        f"err={err_on:.4e}, pre_echo_closures={pre_echo_closures}; "
        f"guard_off: n_steps={n_steps_off} (t={n_steps_off * dt_s * 1e9:.3f} ns), "
        f"err={err_off:.4e}"
    )
    assert len(pre_echo_closures) > 0
    assert all(cl < 0.5 for cl in pre_echo_closures)
    assert n_steps_on * dt_s > t_echo_s
    assert err_on <= 3e-3
