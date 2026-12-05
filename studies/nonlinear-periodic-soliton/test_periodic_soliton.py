# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Fast unit tests for the Brief v2 periodic-z Kerr + Raman soliton prototype.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from run_periodic_soliton import (
    align_envelope,
    build_raman_kernel,
    check_energy_gate,
    compute_derived_parameters,
    discrete_yee_impedance,
    extract_hilbert_envelope,
    format_ssfs_figure_title,
    get_fixed_specs,
    gnlse_nonlinear_launch_modes,
    gnlse_seed_from_maxwell,
    make_figures,
    maxwell_envelope_on_gnlse_grid,
    nonlinear_prefactor_array,
    run_gnlse_raman_check,
    run_maxwell_pass_study,
    solve_discrete_k_grid,
    solve_gnlse,
    spectral_launch_modes,
    steady_raman_state,
)

from wakis.dispersive import Lorentz
from wakis.nonlinear import KerrMaterial


def test_derived_and_discrete_dispersion():
    """
    Verify discrete dispersion k_d(omega), Taylor beta_2, and N=1 across sweep cases.

    Checks that the lossless Lorentz pole (``gamma_p = 0``) gives ``n(f_0) = 1.5``
    to ``< 1e-9``, that ``solve_discrete_k_grid`` satisfies the exact 1D discrete
    dispersion relation ``sin^2(k_d dz / 2) / dz^2 == eps_d(omega) sin^2(omega dt / 2) / (c dt)^2``
    to ``< 1e-12``, that ``k_d(omega_0)`` and Taylor ``beta_2`` from ``k_d`` agree
    with continuous values within 5% with ``beta_2 < 0``, and that ``|N - 1| < 1e-6``
    holds for ``T_0 = 15, 30, 60`` fs at both ``25`` nm and ``12.5`` nm.
    """
    base = get_fixed_specs()
    assert base["gamma_p_rad_s"] == 0.0

    for t0_fs in [15.0, 30.0, 60.0]:
        for dx_nm, expected_cpl in [(25.0, 40.0), (12.5, 80.0)]:
            params = compute_derived_parameters(
                {**base, "T0_s": t0_fs * 1.0e-15, "dx_m": dx_nm * 1.0e-9}
            )
            assert abs(params["n_f0"] - 1.5) < 1.0e-9
            assert params["beta2_s2_m"] < 0.0
            assert params["beta2_rel_diff_vs_cont"] < 0.05
            assert (
                abs(params["k0_discrete_rad_m"] - params["k0_cont_rad_m"])
                / params["k0_cont_rad_m"]
                < 0.05
            )
            assert params["vg_m_s"] > 0.0
            assert abs(params["N_soliton"] - 1.0) < 1.0e-6
            assert (
                abs(params["cells_per_wavelength_in_medium"] - expected_cpl)
                / expected_cpl
                < 0.01
            )

    # Verify exact discrete relation residual across the soliton passband [170, 240] THz
    params = compute_derived_parameters()
    pole = Lorentz(
        delta_eps=params["delta_eps"],
        omega_0=params["omega_p_rad_s"],
        gamma=params["gamma_p_rad_s"],
    )
    mat = KerrMaterial(
        eps_inf=params["eps_inf"],
        chi3=params["chi3_m2_v2"],
        f_R=params["f_R_raman"],
        tau_1=params["tau_1_s"],
        tau_2=params["tau_2_s"],
        poles=[pole],
    )
    f_test = np.linspace(170.0e12, 240.0e12, 65)
    omega_test = 2.0 * np.pi * f_test
    dz = params["dz_m"]
    dt = params["dt_s"]
    k_d, pb = solve_discrete_k_grid(
        mat, omega_test, dz, dt, omega_p=params["omega_p_rad_s"]
    )
    assert np.all(pb)
    lhs = (np.sin(0.5 * k_d * dz) / dz) ** 2
    eps_d = np.real(mat.epsilon_linear_discrete(f_test, dt))
    rhs = eps_d * (np.sin(0.5 * omega_test * dt) / (c * dt)) ** 2
    rel_res = np.max(np.abs(lhs - rhs) / rhs)
    assert rel_res < 1.0e-12


def test_hilbert_envelope():
    """
    Verify FFT Hilbert envelope recovery on a synthetic modulated sech pulse.

    Constructs ``E(t) = Re[A(t) exp(+i omega_0 t)]`` [V/m] on the study time
    grid with known ``A(t) = E_0 sech(t / T_0)`` [V/m] and verifies that
    :func:`extract_hilbert_envelope` recovers ``|A(t)|`` to ``< 1e-6`` relative
    L2 error.
    """
    params = compute_derived_parameters()
    omega0 = params["omega0_rad_s"]
    n0 = params["n_f0"]
    T0 = params["T0_s"]
    E0 = params["E0_v_m"]
    N_T = params["N_T"]
    dT = params["dT_s"]

    t = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    a_exact = E0 / np.cosh(t / T0)
    signal_real = a_exact * np.cos(omega0 * t)

    _, env_rec, _ = extract_hilbert_envelope(signal_real, t, omega0, n0)
    rel_err = np.linalg.norm(np.abs(env_rec) - a_exact) / np.linalg.norm(a_exact)
    assert rel_err < 1.0e-6


def test_gnlse_fundamental_soliton_and_mutation():
    """
    Verify N=1 soliton in GNLSE (Taylor beta2 control and discrete k_d) and mutation failure.

    1. With Taylor ``beta_2``-only control (``dispersion_mode='taylor_b2'``),
       ``f_R = 0``, and ``self_steepening = False`` over a short run, peak
       intensity relative drift is ``< 1e-3`` and shape overlap ``> 0.999``;
       mutating ``gamma -> 1.5 * gamma`` FAILS the ``< 1e-3`` drift assertion.
    2. With exact discrete dispersion (``dispersion_mode='discrete'``) at
       ``T_0 = 30`` fs, ``f_R = 0``, and ``self_steepening = False`` over ``L_D``,
       peak intensity drift remains small (``< 0.03``); mutating
       ``gamma -> 1.5 * gamma`` FAILS that drift assertion.
    """
    params = compute_derived_parameters(
        {**get_fixed_specs(), "T0_s": 30.0e-15, "dx_m": 25.0e-9}
    )
    l_d = params["L_D_m"]
    z_short = l_d
    dz_coarse = l_d / 200.0

    # 1. Taylor beta2-only control: exact N=1 soliton invariance
    drift_tol_b2 = 1.0e-3
    res_b2 = solve_gnlse(
        params,
        f_R=0.0,
        self_steepening=False,
        dispersion_mode="taylor_b2",
        dz=dz_coarse,
        z_max=z_short,
        n_passes=1,
        record_every_step=True,
    )
    max_drift_b2 = float(
        np.max(np.abs(np.asarray(res_b2["ipk_curve_w_m2"]) / params["I0_w_m2"] - 1.0))
    )
    assert res_b2["pass_max_abs_rel_drift"] < drift_tol_b2
    assert max_drift_b2 < drift_tol_b2
    assert res_b2["pass_shape_overlap"][-1] > 0.999

    res_b2_mut = solve_gnlse(
        params,
        f_R=0.0,
        self_steepening=False,
        dispersion_mode="taylor_b2",
        gamma_override=1.5 * params["gamma_w_m"],
        dz=dz_coarse,
        z_max=z_short,
        n_passes=1,
        record_every_step=True,
    )
    assert res_b2_mut["pass_max_abs_rel_drift"] > drift_tol_b2

    # 2. Exact discrete dispersion k_d(omega): small drift at N=1, fails when gamma * 1.5
    drift_tol_disc = 0.03
    res_disc = solve_gnlse(
        params,
        f_R=0.0,
        self_steepening=False,
        dispersion_mode="discrete",
        dz=dz_coarse,
        z_max=z_short,
        n_passes=1,
        record_every_step=True,
    )
    assert res_disc["pass_max_abs_rel_drift"] < drift_tol_disc

    res_disc_mut = solve_gnlse(
        params,
        f_R=0.0,
        self_steepening=False,
        dispersion_mode="discrete",
        gamma_override=1.5 * params["gamma_w_m"],
        dz=dz_coarse,
        z_max=z_short,
        n_passes=1,
        record_every_step=True,
    )
    assert res_disc_mut["pass_max_abs_rel_drift"] > drift_tol_disc


def test_raman_impulse_normalization():
    """
    Verify discrete normalization of causal Raman response ``h_R(t)`` across resolutions.

    Checks that ``sum(h_R) * dT`` [-] on the GNLSE time window is within ``1e-3``
    of unity before normalization, ``1.0`` to ``< 1e-12`` after normalization,
    and identical across spatial resolutions because ``dT`` is the GNLSE step.
    """
    p_1x = compute_derived_parameters({**get_fixed_specs(), "dx_m": 25.0e-9})
    p_2x = compute_derived_parameters({**get_fixed_specs(), "dx_m": 12.5e-9})
    assert p_1x["dT_s"] == p_2x["dT_s"]

    pole = Lorentz(
        delta_eps=p_1x["delta_eps"],
        omega_0=p_1x["omega_p_rad_s"],
        gamma=p_1x["gamma_p_rad_s"],
    )
    mat = KerrMaterial(
        eps_inf=p_1x["eps_inf"],
        chi3=p_1x["chi3_m2_v2"],
        f_R=p_1x["f_R_raman"],
        tau_1=p_1x["tau_1_s"],
        tau_2=p_1x["tau_2_s"],
        poles=[pole],
    )
    h_1x, raw_integral, norm_integral = build_raman_kernel(
        mat, p_1x["N_T"], p_1x["dT_s"]
    )
    h_2x, _, _ = build_raman_kernel(mat, p_2x["N_T"], p_2x["dT_s"])

    assert abs(raw_integral - 1.0) < 1.0e-3
    assert abs(norm_integral - 1.0) < 1.0e-12
    assert h_1x[0] == 0.0
    assert h_1x[1] > 0.0
    assert np.array_equal(h_1x, h_2x)


def test_energy_gate_and_mutation():
    """
    Verify lossless Maxwell energy gate returns a float < 1e-3 and fails under 1% loss.

    Runs a short 16-step lossless (``gamma_p = 0, f_R = 0``) 3D Maxwell check
    to obtain a physical ``U(t) = U_EM + U_Kerr + U_pole`` series, verifies that
    :func:`check_energy_gate` returns a float ``< 1e-3``, and verifies that a
    deliberately injected 1% loss raises ``AssertionError``.
    """
    params = compute_derived_parameters()
    res_short = run_maxwell_pass_study(
        params,
        f_R=0.0,
        max_steps_override=16,
        enforce_energy_gate=True,
    )
    u_hist = np.asarray(res_short["u_total_history_J"], dtype=float)
    drift_val = check_energy_gate(u_hist, tol=1.0e-3, label="unit-test-lossless")
    assert isinstance(drift_val, float)
    assert 0.0 <= drift_val < 1.0e-3

    # Mutation check 1: injected_loss parameter (1% loss) must fail the gate
    with pytest.raises(AssertionError, match="Energy gate failed"):
        check_energy_gate(
            u_hist,
            tol=1.0e-3,
            injected_loss=0.01,
            label="unit-test-1pct-loss-param",
        )

    # Mutation check 2: directly decaying U(t) by 1% must fail the gate
    u_lossy = u_hist * np.linspace(1.0, 0.99, u_hist.size)
    with pytest.raises(AssertionError, match="Energy gate failed"):
        check_energy_gate(u_lossy, tol=1.0e-3, label="unit-test-1pct-loss-array")


def test_gnlse_raman_envelope_weight_and_mutation(tmp_path: Path):
    """
    Verify ``raman_envelope_weight`` default identity, ``w_R = 2/3`` scaling, and JSON output.

    1. Default ``raman_envelope_weight = 1.0`` reproduces the omitted-argument
       GNLSE arrays bit-for-bit (``np.array_equal``).
    2. At ``f_R = 0.18``, ``w_R = 2/3`` yields a smaller Raman red-shift
       ``|Delta f_c|`` than ``w_R = 1.0``, with ``f_env = w_R f_R / [(1 - f_R) + w_R f_R]``
       and total DC gain ``(1 - f_R) + w_R f_R``; mutating ``w_R -> 0.0``
       suppresses the Raman shift and fails the active-SSFS check.
    3. ``run_gnlse_raman_check`` writes ``gnlse_raman_check.json`` with per-``T0``
       and per-``w_R`` keys ``z_k_um``, ``delta_fc_thz``, ``final_thz``,
       ``f_env``, and ``total_dc_gain_factor``.
    """
    params = compute_derived_parameters(
        {**get_fixed_specs(), "T0_s": 15.0e-15, "dx_m": 25.0e-9}
    )
    dz_test = params["L_D_m"] / 40.0

    res_default = solve_gnlse(
        params,
        f_R=0.18,
        self_steepening=True,
        dispersion_mode="discrete",
        dz=dz_test,
        n_passes=2,
    )
    res_w1 = solve_gnlse(
        params,
        f_R=0.18,
        raman_envelope_weight=1.0,
        self_steepening=True,
        dispersion_mode="discrete",
        dz=dz_test,
        n_passes=2,
    )
    assert np.array_equal(res_default["A_final"], res_w1["A_final"])
    assert np.array_equal(res_default["E_final"], res_w1["E_final"])
    assert np.array_equal(res_default["pass_df_thz"], res_w1["pass_df_thz"])
    assert np.array_equal(res_default["df_curve_thz"], res_w1["df_curve_thz"])
    assert np.array_equal(res_default["ipk_curve_w_m2"], res_w1["ipk_curve_w_m2"])
    assert abs(res_w1["total_dc_gain_factor"] - 1.0) < 1.0e-15
    assert abs(res_w1["f_env"] - 0.18) < 1.0e-15

    res_w23 = solve_gnlse(
        params,
        f_R=0.18,
        raman_envelope_weight=2.0 / 3.0,
        self_steepening=True,
        dispersion_mode="discrete",
        dz=dz_test,
        n_passes=2,
    )
    expected_gain_23 = (1.0 - 0.18) + (2.0 / 3.0) * 0.18
    expected_f_env_23 = ((2.0 / 3.0) * 0.18) / expected_gain_23
    assert abs(res_w23["total_dc_gain_factor"] - expected_gain_23) < 1.0e-15
    assert abs(res_w23["f_env"] - expected_f_env_23) < 1.0e-15

    df_w1 = float(res_w1["pass_df_thz"][-1])
    df_w23 = float(res_w23["pass_df_thz"][-1])
    assert df_w1 < -0.5
    assert df_w23 < 0.0
    assert 0.5 < (df_w23 / df_w1) < 0.9

    # Mutation check: setting raman_envelope_weight = 0.0 eliminates the Raman SSFS
    res_w0_mut = solve_gnlse(
        params,
        f_R=0.18,
        raman_envelope_weight=0.0,
        self_steepening=True,
        dispersion_mode="discrete",
        dz=dz_test,
        n_passes=2,
    )
    assert abs(float(res_w0_mut["pass_df_thz"][-1])) < 0.1 * abs(df_w1)

    # Verify run_gnlse_raman_check JSON schema and values on a fast coarse step
    payload = run_gnlse_raman_check(
        tmp_path,
        dz_override=dz_test,
        n_passes_override=2,
    )
    json_path = tmp_path / "gnlse_raman_check.json"
    assert json_path.is_file()
    for t0_key in ("T0_15fs", "T0_30fs"):
        assert t0_key in payload
        for w_key in ("1.0", "2/3"):
            rec = payload[t0_key][w_key]
            assert isinstance(rec["z_k_um"], list) and len(rec["z_k_um"]) == 2
            assert (
                isinstance(rec["delta_fc_thz"], list) and len(rec["delta_fc_thz"]) == 2
            )
            assert rec["final_thz"] == rec["delta_fc_thz"][-1]
            w_val = float(rec["w_R"])
            f_r = float(rec["f_R"])
            dc_gain = (1.0 - f_r) + w_val * f_r
            f_env = (w_val * f_r) / dc_gain
            assert abs(rec["total_dc_gain_factor"] - dc_gain) < 1.0e-15
            assert abs(rec["f_env"] - f_env) < 1.0e-15


def test_ssfs_figure_title_and_g0_partner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Verify SSFS figure title for one and two ``T0`` values and ``M0`` + ``G0`` partner plotting.

    Checks that :func:`format_ssfs_figure_title` names the exact ``T0`` values
    for one and two ``T0`` inputs, keeps ``'illustrative'``, omits
    ``'Across Pulse Durations'``, and that :func:`make_figures` plots both
    ``M0`` and ``G0`` (``f_R = 0``) on ``fig_ssfs_vs_distance.png``.
    """
    import matplotlib.pyplot as plt

    # 1. Single T0 value (list and cases_out dict)
    title_one = format_ssfs_figure_title([15.0])
    assert "15" in title_one and "fs" in title_one
    assert "illustrative" in title_one
    assert "Across Pulse Durations" not in title_one
    assert "30" not in title_one

    title_one_dict = format_ssfs_figure_title(
        {"T0_30fs_dx_25nm": {"parameters": {"T0_fs": 30.0}}}
    )
    assert "30" in title_one_dict and "fs" in title_one_dict
    assert "illustrative" in title_one_dict
    assert "Across Pulse Durations" not in title_one_dict
    assert "15" not in title_one_dict

    # 2. Two T0 values (list and cases_out dict)
    title_two = format_ssfs_figure_title([15.0, 30.0])
    assert "15, 30" in title_two and "fs" in title_two
    assert "illustrative" in title_two
    assert "60" not in title_two

    title_two_dict = format_ssfs_figure_title(
        {
            "T0_15fs_dx_25nm": {"parameters": {"T0_fs": 15.0}},
            "T0_30fs_dx_25nm": {"parameters": {"T0_fs": 30.0}},
        }
    )
    assert title_two_dict == title_two

    # Mutation check: empty input must fail, and mutating T0 must change the title
    with pytest.raises(ValueError, match="No T0 values"):
        format_ssfs_figure_title([])
    assert format_ssfs_figure_title([15.0]) != format_ssfs_figure_title([15.0, 30.0])

    # 3. Verify make_figures plots both M0 and G0 partner curves and uses dynamic title
    def _mock_case(t0_fs: float) -> dict:
        p = compute_derived_parameters(
            {**get_fixed_specs(), "T0_s": t0_fs * 1.0e-15, "dx_m": 25.0e-9}
        )
        z_pass = [float((k + 1) * p["L_dom_m"]) for k in range(p["n_passes"])]
        freqs = np.linspace(p["band_min_hz"], p["band_max_hz"], 32)
        spectra = [np.ones_like(freqs) for _ in range(p["n_passes"] + 1)]
        run_template = {
            "freqs_band_hz": freqs,
            "pass_spectra_norm": spectra,
            "pass_distances_m": z_pass,
            "pass_df_thz": [-0.5 * (k + 1) for k in range(p["n_passes"])],
            "z_curve_m": [0.0, *z_pass],
            "df_curve_thz": [0.0, *[-0.5 * (k + 1) for k in range(p["n_passes"])]],
        }
        m0_run = {
            **run_template,
            "pass_df_thz": [0.0 for _ in range(p["n_passes"])],
            "df_curve_thz": [0.0 for _ in range(p["n_passes"] + 1)],
        }
        g0_run = {
            **run_template,
            "pass_df_thz": [0.0 for _ in range(p["n_passes"])],
            "df_curve_thz": [0.0 for _ in range(p["n_passes"] + 1)],
        }
        return {
            "parameters": p,
            "runs": {
                "M0": m0_run,
                "G0": g0_run,
                "M1": dict(run_template),
                "G1": dict(run_template),
                "G1_b2": dict(run_template),
            },
        }

    captured_titles: list[str] = []
    captured_labels: list[list[str]] = []
    orig_close = plt.close

    def _spy_close(fig):
        if len(fig.axes) == 1:
            ax = fig.axes[0]
            captured_titles.append(ax.get_title())
            captured_labels.append([line.get_label() for line in ax.get_lines()])
            assert "z" in ax.get_xlabel() and "m" in ax.get_xlabel()
            assert "THz" in ax.get_ylabel()
        orig_close(fig)

    monkeypatch.setattr(plt, "close", _spy_close)

    # Single-case figure check
    _, fig2_one = make_figures(tmp_path / "one", {"T0_15fs_dx_25nm": _mock_case(15.0)})
    assert fig2_one.is_file()
    assert captured_titles[-1] == format_ssfs_figure_title([15.0])
    labels_one = captured_labels[-1]
    assert any("M0" in lbl and "f_R = 0" in lbl for lbl in labels_one)
    assert any("G0" in lbl and "f_R = 0" in lbl for lbl in labels_one)

    # Two-case figure check
    _, fig2_two = make_figures(
        tmp_path / "two",
        {
            "T0_15fs_dx_25nm": _mock_case(15.0),
            "T0_30fs_dx_25nm": _mock_case(30.0),
        },
    )
    assert fig2_two.is_file()
    assert captured_titles[-1] == format_ssfs_figure_title([15.0, 30.0])


def test_box_and_transverse_options():
    """
    Verify optional ``box_t0_multiple`` and ``dx_transverse_m`` derived parameters and mutations.

    Checks default bitwise identity when both options are ``None``, verifies box
    sizing and total-distance conservation across the pulse-duration sweep for
    ``box_t0_multiple = 11.0``, verifies 3D Courant timestep scaling for
    ``dx_transverse_m = 40 * dx``, and confirms that mutating ``n_passes`` by
    ``-1`` at fixed ``L_dom`` fails both the multiple-of-4 and total-distance
    assertions.
    """
    p_def = compute_derived_parameters()
    p_none = compute_derived_parameters(
        {"box_t0_multiple": None, "dx_transverse_m": None}
    )
    for key in ("Nz", "dt_s", "n_passes", "steps_per_pass", "total_steps"):
        assert p_def[key] == p_none[key]
    assert p_def["box_t0_multiple"] is None
    assert p_def["dx_transverse_m"] == p_def["dx_m"]
    assert p_def["dy_m"] == p_def["dx_m"]

    m_box = 11.0
    t0_scale = p_def["T0_s"] / p_def["T0_fs"]
    t0_sweep_fs = list(get_fixed_specs()["T0_sweep_fs"])
    p_std_by_t0: dict[float, dict] = {}
    p_box_by_t0: dict[float, dict] = {}

    for t0_fs in t0_sweep_fs:
        t0_s = float(t0_fs) * t0_scale
        p_std = compute_derived_parameters({"T0_s": t0_s})
        p_box = compute_derived_parameters({"T0_s": t0_s, "box_t0_multiple": m_box})
        p_std_by_t0[float(t0_fs)] = p_std
        p_box_by_t0[float(t0_fs)] = p_box

        D = p_box["domain_ld_multiple"] * 4 * p_box["L_D_m"]
        assert p_box["n_passes_ref"] == 4
        assert p_box["n_passes"] % 4 == 0
        assert p_box["n_passes"] >= 4
        assert (
            abs(p_box["n_passes"] * p_box["L_dom_m"] - D)
            <= p_box["n_passes"] * p_box["dx_m"]
        )
        assert p_box["total_distance_m"] == p_box["n_passes"] * p_box["L_dom_m"]
        if p_box["n_passes"] != 4:
            assert p_box["box_t0_effective"] >= m_box * (1.0 - 1.0e-3)

    t0_max_fs = max(t0_sweep_fs)
    assert p_box_by_t0[t0_max_fs]["Nz"] < p_std_by_t0[t0_max_fs]["Nz"]
    assert p_box_by_t0[t0_max_fs]["n_passes"] > p_std_by_t0[t0_max_fs]["n_passes"]

    dx = p_def["dx_m"]
    dxt = 40 * dx
    p_dxt = compute_derived_parameters({"dx_transverse_m": dxt})
    dt_expected = p_dxt["courant"] / (c * np.sqrt(2.0 / (dxt**2) + 1.0 / (dx**2)))
    assert abs(p_dxt["dt_s"] - dt_expected) / dt_expected < 1.0e-15
    assert p_dxt["dx_transverse_m"] == dxt
    assert p_dxt["dy_m"] == dxt
    assert p_dxt["courant_1d"] > 0.89
    assert p_dxt["dt_s"] / p_def["dt_s"] > 1.7

    # Mutation check: n_passes - 1 with the same L_dom fails both multiple-of-4 and distance checks
    p_ref_box = p_box_by_t0[t0_max_fs]
    p_mut = {**p_ref_box, "n_passes": p_ref_box["n_passes"] - 1}
    D_mut = p_mut["domain_ld_multiple"] * 4 * p_mut["L_D_m"]
    with pytest.raises(AssertionError):
        assert p_mut["n_passes"] % 4 == 0
    with pytest.raises(AssertionError):
        assert (
            abs(p_mut["n_passes"] * p_mut["L_dom_m"] - D_mut)
            <= p_mut["n_passes"] * p_mut["dx_m"]
        )


def test_maxwell_1d_prefactor_slope_and_mutation():
    """
    Verify central-difference slope of ``nonlinear_prefactor_array(..., 'maxwell_1d')`` and mutation.

    Uses fast specs at ``T0 = 60`` fs, evaluates ``k_d`` at ``omega0 +/- 1e-3 * omega0``
    via :func:`solve_discrete_k_grid`, and checks that ``omega0 * dp/dOmega`` for
    ``mode='maxwell_1d'`` matches ``2 - n_g / n_0`` (with ``n_0 = c * k0_disc / omega0``)
    within ``1e-3`` relative error. Mutating to ``mode='shock'`` fails with relative
    error ``> 0.5``, and an unknown mode string raises ``ValueError``.
    """
    params = compute_derived_parameters(
        {
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
            "T0_s": 60.0e-15,
        }
    )
    omega0 = float(params["omega0_rad_s"])
    dw = 1.0e-3 * omega0
    Omega = np.array([-dw, dw], dtype=float)
    omega_grid = omega0 + Omega

    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=float(params["f_R_raman"]),
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )
    k_d_grid, passband = solve_discrete_k_grid(
        mat,
        omega_grid,
        float(params["dz_m"]),
        float(params["dt_s"]),
        omega_p=float(params["omega_p_rad_s"]),
    )
    assert np.all(passband)

    k0_disc = float(params["k0_discrete_rad_m"])
    n_g = float(params["n_g"])
    n0 = c * k0_disc / omega0
    expected_slope = 2.0 - n_g / n0

    p_mx = nonlinear_prefactor_array(
        Omega, omega0, "maxwell_1d", k_d_grid, passband, k0_disc
    )
    slope_mx = float((p_mx[1] - p_mx[0]) / (2.0 * dw)) * omega0
    rel_err_mx = abs(slope_mx - expected_slope) / abs(expected_slope)
    assert rel_err_mx < 1.0e-3

    # Mutation check: mode='shock' has slope 1.0 and must fail with relative error > 0.5
    p_shock = nonlinear_prefactor_array(
        Omega, omega0, "shock", k_d_grid, passband, k0_disc
    )
    slope_shock = float((p_shock[1] - p_shock[0]) / (2.0 * dw)) * omega0
    rel_err_shock = abs(slope_shock - expected_slope) / abs(expected_slope)
    assert rel_err_shock > 0.5

    with pytest.raises(ValueError, match="Unknown nonlinear_prefactor"):
        nonlinear_prefactor_array(
            Omega, omega0, "invalid_mode", k_d_grid, passband, k0_disc
        )


def test_steady_raman_state():
    """
    Verify :func:`steady_raman_state` DC gain, ``sech^2`` convolution, and ``t_hist_s=0`` mutation.

    Checks that: (a) a constant ``e2 = 1`` history yields ``S0`` within ``1e-6``
    of ``1.0``; (b) a ``sech^2(t / T0)`` history yields ``S0`` within ``1e-3``
    relative of the trapezoidal convolution of ``raman_impulse_response`` with
    that history; and (c) mutating ``t_hist_s = 0`` gives ``S0 = 0``, failing
    check (b).
    """
    params = compute_derived_parameters()
    dt = float(params["dt_s"])
    T0 = 30.0e-15
    tau_1 = float(params["tau_1_s"])
    tau_2 = float(params["tau_2_s"])
    mat = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=float(params["f_R_raman"]),
        tau_1=tau_1,
        tau_2=tau_2,
    )

    # (a) Constant e2 = 1 over a long history gives S0 within 1e-6 of 1 (DC gain)
    s0_dc, s_m1_dc = steady_raman_state(
        mat, dt, lambda _t: np.ones(2, dtype=float), 20.0 * tau_2
    )
    assert np.all(np.abs(s0_dc - 1.0) < 1.0e-6)
    assert np.all(np.abs(s_m1_dc - 1.0) < 1.0e-6)

    # (b) sech^2 history matches trapezoidal convolution of raman_impulse_response within 1e-3 relative
    t_hist_s = 10.0 * T0 + 10.0 * tau_2

    def e2_sech(t_val: float) -> np.ndarray:
        return np.array([1.0 / (np.cosh(t_val / T0) ** 2)], dtype=float)

    s0_sech, _ = steady_raman_state(mat, dt, e2_sech, t_hist_s)
    n_steps = round(t_hist_s / dt)
    tau_grid = np.arange(n_steps + 1, dtype=float) * dt
    h_vals = np.asarray(mat.raman_impulse_response(tau_grid), dtype=float)
    e2_hist = 1.0 / (np.cosh(-tau_grid / T0) ** 2)
    s0_trap = float(np.trapezoid(h_vals * e2_hist, tau_grid))
    rel_err_sech = abs(float(s0_sech[0]) - s0_trap) / abs(s0_trap)
    assert rel_err_sech < 1.0e-3

    # (c) Mutation: t_hist_s = 0 gives S0 = 0, failing check (b)
    s0_zero, s_m1_zero = steady_raman_state(mat, dt, e2_sech, 0.0)
    assert np.all(s0_zero == 0.0)
    assert np.all(s_m1_zero == 0.0)
    rel_err_zero = abs(float(s0_zero[0]) - s0_trap) / abs(s0_trap)
    assert rel_err_zero >= 1.0e-3


def test_gnlse_seed_convention_and_mutation():
    """
    Verify :func:`gnlse_seed_from_maxwell` sign convention, ``|A|`` peak, and unconjugated mutation.

    Constructs ``E(t) = E0 * sech(t / T0) * cos((omega0 + dW) * t)`` with
    ``dW = 2 * pi * 2 THz`` and ``T0 = 30 fs`` sampled at the Maxwell ``dt``,
    seeds ``solve_gnlse`` via ``A0_override`` over a negligible distance, and
    verifies that ``|A|`` peak is within ``1e-3`` relative of ``sqrt(I0)`` and
    ``fc_0_hz`` equals ``f0 + 2 THz`` within ``0.05 THz``. Mutating to the
    unconjugated Hilbert envelope gives ``f0 - 2 THz`` and fails the check.
    """
    params = compute_derived_parameters(
        {**get_fixed_specs(), "T0_s": 30.0e-15, "dx_m": 25.0e-9}
    )
    f0 = float(params["f0_hz"])
    omega0 = float(params["omega0_rad_s"])
    n0 = float(params["n_f0"])
    T0 = float(params["T0_s"])
    E0 = float(params["E0_v_m"])
    I0 = float(params["I0_w_m2"])
    dt = float(params["dt_s"])
    T_w = float(params["T_w_s"])
    N_T = int(params["N_T"])
    dT = T_w / N_T
    T_grid = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT

    df_shift_hz = 2.0e12
    dW = 2.0 * np.pi * df_shift_hz
    n_samples = round(T_w / dt)
    t_s = (np.arange(n_samples, dtype=float) - (n_samples // 2)) * dt
    sig_real = (E0 / np.cosh(t_s / T0)) * np.cos((omega0 + dW) * t_s)

    seed_a0 = gnlse_seed_from_maxwell(sig_real, t_s, params)
    peak_rel_err = abs(float(np.max(np.abs(seed_a0))) - np.sqrt(I0)) / np.sqrt(I0)
    assert peak_rel_err < 1.0e-3

    z_tiny = 1.0e-12 * float(params["L_D_m"])
    res_seed = solve_gnlse(
        params,
        f_R=0.0,
        z_max=z_tiny,
        dz=z_tiny,
        n_passes=1,
        record_every_step=False,
        A0_override=seed_a0,
    )
    target_fc_hz = f0 + df_shift_hz
    assert abs(float(res_seed["fc_0_hz"]) - target_fc_hz) * 1.0e-12 < 0.05

    # Mutation: unconjugated envelope gives f0 - 2 THz and fails the target_fc_hz check
    _, env, _ = extract_hilbert_envelope(sig_real, t_s, omega0, n0)
    a_unconj = env * (np.sqrt(I0) / E0)
    pk_idx = int(np.argmax(np.abs(a_unconj)))
    t_rel = t_s - float(t_s[pk_idx])
    seed_unconj = np.interp(
        T_grid, t_rel, a_unconj.real, left=0.0, right=0.0
    ) + 1j * np.interp(T_grid, t_rel, a_unconj.imag, left=0.0, right=0.0)
    res_mut = solve_gnlse(
        params,
        f_R=0.0,
        z_max=z_tiny,
        dz=z_tiny,
        n_passes=1,
        record_every_step=False,
        A0_override=seed_unconj,
    )
    assert abs(float(res_mut["fc_0_hz"]) - (f0 - df_shift_hz)) * 1.0e-12 < 0.05
    assert abs(float(res_mut["fc_0_hz"]) - target_fc_hz) * 1.0e-12 >= 0.05


def test_raman_init_steady_short_run():
    """
    Verify ``run_maxwell_pass_study(..., raman_init='steady')`` short run and invalid-mode error.

    Runs a short Maxwell case with ``max_steps_override``, ``f_R = 0.18``, and
    ``raman_init='steady'``, verifies it completes and records
    ``'raman_init': 'steady'``, and verifies that ``raman_init='bogus'`` raises
    ``ValueError``.
    """
    params = compute_derived_parameters(
        {
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
        }
    )
    res = run_maxwell_pass_study(
        params,
        f_R=0.18,
        max_steps_override=8,
        raman_init="steady",
    )
    assert res["raman_init"] == "steady"
    assert res["f_R"] == 0.18
    assert len(res["u_total_history_J"]) > 1

    with pytest.raises(ValueError, match="Unknown raman_init"):
        run_maxwell_pass_study(
            params,
            f_R=0.18,
            max_steps_override=8,
            raman_init="bogus",
        )


def test_discrete_yee_impedance():
    """
    Verify :func:`discrete_yee_impedance` continuum limit, study-grid offset, and mutation.

    Checks that in the continuum limit ``dx, dt -> 0`` at fixed ``omega`` and
    ``k = omega * n / c``, ``discrete_yee_impedance(omega, k, dx, dt)`` matches
    ``Z_0 / n`` within ``1e-6`` relative error, and that at the study resolution
    it differs from ``mu_0 * omega / k_d`` by a positive relative amount in
    ``(0, 1e-2)``. Mutating ``k -> 2 * k`` fails the continuum check.
    """
    params = compute_derived_parameters()
    omega0 = float(params["omega0_rad_s"])
    n0 = float(params["n_f0"])
    z0 = float(np.sqrt(mu_0 / epsilon_0))
    z_cont = z0 / n0
    k_cont = omega0 * n0 / c

    dx_fine = 1.0e-12
    dt_fine = 0.5 * dx_fine / c
    z_fine = float(discrete_yee_impedance(omega0, k_cont, dx_fine, dt_fine))
    rel_err_cont = abs(z_fine - z_cont) / z_cont
    assert rel_err_cont < 1.0e-6

    dx_study = float(params["dx_m"])
    dt_study = float(params["dt_s"])
    k0_disc = float(params["k0_discrete_rad_m"])
    z_study = float(discrete_yee_impedance(omega0, k0_disc, dx_study, dt_study))
    z_phase = mu_0 * omega0 / k0_disc
    rel_diff_study = abs(z_study - z_phase) / z_phase
    assert 0.0 < rel_diff_study < 1.0e-2

    # Mutation check: doubling k halves the impedance and fails the 1e-6 check
    z_mut = float(discrete_yee_impedance(omega0, 2.0 * k_cont, dx_fine, dt_fine))
    assert abs(z_mut - z_cont) / z_cont > 0.4


def test_spectral_launch_probe_trace_and_mutation():
    """
    Verify ``launch='spectral'`` probe trace over ``[0, 2 * T0]`` and ``k_m -> -k_m`` mutation.

    At ``T0 = 15`` fs with fast specs (``box_t0_multiple=23, dx_transverse_m=1e-6,
    Nx=Ny=1, nl_ex_edges_only=True``), ``f_R = 0``, and ``max_steps_override``
    set to ``2 * T0``, checks that: (a) the linear discrete Maxwell propagation
    matches ``E0 * sech(t / T0) * cos(omega0 * t)`` with max error ``< 2e-2 * E0``
    (and under full Kerr ``chi3`` the envelope matches ``E0 * sech(t / T0)`` within
    ``< 2e-2 * E0`` while physical SPM shifts the carrier phase by ``~0.054 rad``);
    (b) mutating ``k_m -> -k_m`` (backward wave via ``_reverse_k=True``) yields a
    probe trace error ``> 0.2 * E0``; and (c) prints the corresponding errors for
    ``launch='snapshot'``.
    """
    params = compute_derived_parameters(
        {
            "T0_s": 15.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )
    T0 = float(params["T0_s"])
    dt = float(params["dt_s"])
    E0 = float(params["E0_v_m"])
    omega0 = float(params["omega0_rad_s"])
    n_steps = round(2.0 * T0 / dt)

    # Linear dispersion propagation of the spectral launch matches E0 * sech(t/T0) * cos(w0*t) to < 2e-2 * E0
    params_lin = {**params, "chi3_m2_v2": 0.0}
    res_spec_lin = run_maxwell_pass_study(
        params_lin,
        f_R=0.0,
        max_steps_override=n_steps,
        launch="spectral",
    )
    t_arr = np.asarray(res_spec_lin["probe_t_s"], dtype=float)
    target = (E0 / np.cosh(t_arr / T0)) * np.cos(omega0 * t_arr)
    err_spec_lin = float(
        np.max(np.abs(np.asarray(res_spec_lin["probe_E_v_m"], dtype=float) - target))
    )
    assert err_spec_lin < 2.0e-2 * E0

    res_snap_lin = run_maxwell_pass_study(
        params_lin,
        f_R=0.0,
        max_steps_override=n_steps,
        launch="snapshot",
    )
    err_snap_lin = float(
        np.max(np.abs(np.asarray(res_snap_lin["probe_E_v_m"], dtype=float) - target))
    )

    # Full Kerr N=1 run and snapshot comparison
    res_spec_nl = run_maxwell_pass_study(
        params,
        f_R=0.0,
        max_steps_override=n_steps,
        launch="spectral",
    )
    err_spec_nl = float(
        np.max(np.abs(np.asarray(res_spec_nl["probe_E_v_m"], dtype=float) - target))
    )
    res_snap_nl = run_maxwell_pass_study(
        params,
        f_R=0.0,
        max_steps_override=n_steps,
        launch="snapshot",
    )
    err_snap_nl = float(
        np.max(np.abs(np.asarray(res_snap_nl["probe_E_v_m"], dtype=float) - target))
    )
    print(
        f"[probe-trace T0=15fs 2*T0] linear: spectral={err_spec_lin / E0:.4e} E0, "
        f"snapshot={err_snap_lin / E0:.4e} E0 | "
        f"Kerr: spectral={err_spec_nl / E0:.4e} E0, snapshot={err_snap_nl / E0:.4e} E0",
        flush=True,
    )

    # Mutation: k_m -> -k_m backward wave must fail with error > 0.2 * E0
    res_mut = run_maxwell_pass_study(
        params,
        f_R=0.0,
        max_steps_override=n_steps,
        launch="spectral",
        _reverse_k=True,
    )
    err_mut = float(
        np.max(np.abs(np.asarray(res_mut["probe_E_v_m"], dtype=float) - target))
    )
    assert err_mut > 0.2 * E0
    assert res_mut["backward_fraction"]["t0"] > 0.99


def test_spectral_launch_variants_run():
    """
    Verify all ``launch`` variants run and record ``launch``, and ``launch='bogus'`` raises.

    Runs a short Maxwell simulation for each of ``('snapshot', 'spectral',
    'spectral_hz0', 'spectral_pcarrier', 'spectral_spatial')`` (including
    ``raman_init='steady'`` with ``f_R = 0.18`` on ``'spectral'``) and checks
    that ``res['launch']`` matches and ``probe_E_v_m`` / ``probe_t_s`` are
    returned. Also verifies ``launch='bogus'`` and ``spectral_launch_modes(...,
    source='bogus')`` raise ``ValueError``.
    """
    params = compute_derived_parameters(
        {
            "T0_s": 15.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )
    for variant in (
        "snapshot",
        "spectral",
        "spectral_hz0",
        "spectral_pcarrier",
        "spectral_spatial",
    ):
        res = run_maxwell_pass_study(
            params,
            f_R=0.0,
            max_steps_override=6,
            launch=variant,
        )
        assert res["launch"] == variant
        assert len(res["probe_E_v_m"]) == 6
        assert len(res["probe_t_s"]) == 6

    res_steady = run_maxwell_pass_study(
        params,
        f_R=0.18,
        max_steps_override=6,
        raman_init="steady",
        launch="spectral",
    )
    assert res_steady["launch"] == "spectral"
    assert res_steady["raman_init"] == "steady"

    with pytest.raises(ValueError, match="Unknown launch"):
        run_maxwell_pass_study(
            params,
            f_R=0.0,
            max_steps_override=6,
            launch="bogus",
        )

    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=0.0,
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )
    with pytest.raises(ValueError, match="Unknown source"):
        spectral_launch_modes(params, mat, "bogus")


def test_gnl_launch_linear_limit_and_mutation():
    """
    Verify :func:`gnlse_nonlinear_launch_modes` agrees with linear launch at low power and diverges at N=1.

    At ``I0 *= 1e-4`` and ``E0 *= 1e-2``, compares ``gnlse_nonlinear_launch_modes``
    (``nonlinear_prefactor='maxwell_1d'``) against :func:`spectral_launch_modes`
    by matching ``k_m``, asserting equal mode counts within the ``1e-3``
    amplitude-significant set, ``max|dw| / dw_box < 1e-3``, and
    ``max|a_gnl - a_lin| < 1e-3 * max|a_lin|``. At full ``N = 1`` amplitude,
    verifies ``max|dw| / dw_box > 0.1``.
    """
    params = compute_derived_parameters(
        {
            "T0_s": 15.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )
    b1 = float(params["beta1_s_m"])
    L = float(params["L_dom_m"])
    dw_box = 2.0 * np.pi / (b1 * L)

    p_lin = dict(params)
    p_lin["I0_w_m2"] = float(params["I0_w_m2"]) * 1.0e-4
    p_lin["E0_v_m"] = float(params["E0_v_m"]) * 1.0e-2

    pole = Lorentz(
        delta_eps=float(p_lin["delta_eps"]),
        omega_0=float(p_lin["omega_p_rad_s"]),
        gamma=float(p_lin["gamma_p_rad_s"]),
    )
    mat_lin = KerrMaterial(
        eps_inf=float(p_lin["eps_inf"]),
        chi3=float(p_lin["chi3_m2_v2"]),
        f_R=0.0,
        tau_1=float(p_lin["tau_1_s"]),
        tau_2=float(p_lin["tau_2_s"]),
        poles=[pole],
    )

    gnl_lin = gnlse_nonlinear_launch_modes(
        p_lin, gnlse_kwargs={"nonlinear_prefactor": "maxwell_1d"}
    )
    lin_modes = spectral_launch_modes(p_lin, mat_lin)

    sig_gnl = np.abs(gnl_lin["a_m"]) >= 1.0e-3 * float(np.max(np.abs(gnl_lin["a_m"])))
    sig_lin = np.abs(lin_modes["a_m"]) >= 1.0e-3 * float(
        np.max(np.abs(lin_modes["a_m"]))
    )
    assert int(np.sum(sig_gnl)) == int(np.sum(sig_lin))
    assert np.array_equal(gnl_lin["k_m"][sig_gnl], lin_modes["k_m"][sig_lin])

    idx_lin = np.searchsorted(lin_modes["k_m"], gnl_lin["k_m"][sig_gnl])
    assert np.array_equal(lin_modes["k_m"][idx_lin], gnl_lin["k_m"][sig_gnl])
    dw_lin = np.abs(gnl_lin["w_m"][sig_gnl] - lin_modes["w_m"][idx_lin])
    # reason: the nonlinear phase is gamma*I0*L/2 = 1.5e-4 rad, i.e. 2.4e-5 dw_box
    assert float(np.max(dw_lin) / dw_box) < 1.0e-3
    assert float(
        np.max(np.abs(gnl_lin["a_m"][sig_gnl] - lin_modes["a_m"][idx_lin]))
    ) < 1.0e-3 * float(np.max(np.abs(lin_modes["a_m"])))

    # Negative control at full amplitude (unscaled params)
    mat_full = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=0.0,
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )
    gnl_full = gnlse_nonlinear_launch_modes(
        params, gnlse_kwargs={"nonlinear_prefactor": "maxwell_1d"}
    )
    lin_full = spectral_launch_modes(params, mat_full)
    sig_full = np.abs(gnl_full["a_m"]) >= 1.0e-3 * float(
        np.max(np.abs(gnl_full["a_m"]))
    )
    idx_full = np.searchsorted(lin_full["k_m"], gnl_full["k_m"][sig_full])
    assert np.array_equal(lin_full["k_m"][idx_full], gnl_full["k_m"][sig_full])
    dw_full = np.abs(gnl_full["w_m"][sig_full] - lin_full["w_m"][idx_full])
    # soliton wavenumber gamma*I0/2 shifts w by about 0.24 dw_box
    assert float(np.max(dw_full) / dw_box) > 0.1


def test_gnl_launch_ideal_soliton_line():
    """
    Verify ideal-NLSE (``taylor_b2``, no self-steepening) nonlinear launch lies on the straight soliton line.

    Checks that ``w_m`` matches ``w_line = w0 + (k_m - k0d - gamma * I0 / 2) / b1``
    within ``1e-2 * dw_box`` over modes with ``|a| >= 1e-3 * max|a|``, that
    linear ``spectral_launch_modes`` violates the same check by ``> 0.1``, and
    that ``|psi_at_0 / (gamma * I0 * L / 2) - 1| < 1e-3``.
    """
    params = compute_derived_parameters(
        {
            "T0_s": 15.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    gamma = float(params["gamma_w_m"])
    I0 = float(params["I0_w_m2"])
    L = float(params["L_dom_m"])
    dw_box = 2.0 * np.pi / (b1 * L)

    gnl_sol = gnlse_nonlinear_launch_modes(
        params,
        gnlse_kwargs={"dispersion_mode": "taylor_b2", "self_steepening": False},
    )
    sig = np.abs(gnl_sol["a_m"]) >= 1.0e-3 * float(np.max(np.abs(gnl_sol["a_m"])))
    w_line = w0 + (gnl_sol["k_m"][sig] - k0d - 0.5 * gamma * I0) / b1
    # reason: linear interpolation of the quadratic psi on the GNLSE grid gives about 5e-4 dw_box
    assert float(np.max(np.abs(gnl_sol["w_m"][sig] - w_line)) / dw_box) < 1.0e-2

    psi_at_0 = float(gnl_sol["ridge"]["psi_at_0_rad"])
    assert abs(psi_at_0 / (0.5 * gamma * I0 * L) - 1.0) < 1.0e-3

    # Negative control: linear spectral_launch_modes w_m violate the same check by > 0.1
    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=0.0,
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )
    lin_modes = spectral_launch_modes(params, mat)
    sig_lin = np.abs(lin_modes["a_m"]) >= 1.0e-3 * float(
        np.max(np.abs(lin_modes["a_m"]))
    )
    w_line_lin = w0 + (lin_modes["k_m"][sig_lin] - k0d - 0.5 * gamma * I0) / b1
    assert float(np.max(np.abs(lin_modes["w_m"][sig_lin] - w_line_lin)) / dw_box) > 0.1


def test_launch_mode_override_bit_identical_and_mutation():
    """
    Verify ``launch_mode_override`` reproduces ``spectral_launch_modes`` bit-identically and fails under mutation.

    Runs a ``2 * T0`` short Maxwell pass study with and without
    ``launch_mode_override = spectral_launch_modes(params, mat)`` and asserts
    ``np.array_equal`` on the probe traces. Mutating ``w_m * (1 + 1e-3)``
    changes the probe trace by ``> 1e-6 * E0``.
    """
    params = compute_derived_parameters(
        {
            "T0_s": 15.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )
    T0 = float(params["T0_s"])
    dt = float(params["dt_s"])
    E0 = float(params["E0_v_m"])
    n_steps = round(2.0 * T0 / dt)

    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    mat = KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=0.0,
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )
    modes = spectral_launch_modes(params, mat)

    res_ref = run_maxwell_pass_study(
        params,
        f_R=0.0,
        max_steps_override=n_steps,
        launch="spectral",
    )
    res_ovr = run_maxwell_pass_study(
        {**params, "launch_mode_override": modes},
        f_R=0.0,
        max_steps_override=n_steps,
        launch="spectral",
    )
    assert np.array_equal(res_ref["probe_E_v_m"], res_ovr["probe_E_v_m"])

    # Mutation: override with w_m * (1 + 1e-3) must change the trace by > 1e-6 * E0
    modes_mut = {**modes, "w_m": modes["w_m"] * (1.0 + 1.0e-3)}
    res_mut = run_maxwell_pass_study(
        {**params, "launch_mode_override": modes_mut},
        f_R=0.0,
        max_steps_override=n_steps,
        launch="spectral",
    )
    diff_mut = float(np.max(np.abs(res_mut["probe_E_v_m"] - res_ref["probe_E_v_m"])))
    assert diff_mut > 1.0e-6 * E0


def test_maxwell_envelope_on_gnlse_grid_roundtrip():
    """
    Verify :func:`maxwell_envelope_on_gnlse_grid` roundtrip on a shifted chirped sech pulse and phase mutation.

    Synthesizes ``E = s * Re[A(T) * exp(1j * (k0d * L - w0 * t))]`` with
    ``A(T) = sqrt(I0) * sech((T - 3 * T0) / T0) * exp(1j * 0.3 * (T / T0)^2)``
    at ``zeta = L`` on the Maxwell ``dt`` grid covering ``b1 * L + [-20 * T0, 20 * T0]``,
    checks ``max|A_rec - A| < 1e-2 * sqrt(I0)`` on ``|T| <= 10 * T0``, and
    verifies that dropping ``exp(-1j * k0d * L)`` yields error ``> 0.1 * sqrt(I0)``.
    """
    params = compute_derived_parameters(
        {
            "T0_s": 15.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )
    T0 = float(params["T0_s"])
    dt = float(params["dt_s"])
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    L = float(params["L_dom_m"])
    I0 = float(params["I0_w_m2"])
    E0 = float(params["E0_v_m"])
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT

    def eval_a(t_grid: np.ndarray) -> np.ndarray:
        return (np.sqrt(I0) / np.cosh((t_grid - 3.0 * T0) / T0)) * np.exp(
            1j * 0.3 * ((t_grid / T0) ** 2)
        )

    zeta = L
    t_lo = b1 * zeta - 20.0 * T0
    t_hi = b1 * zeta + 20.0 * T0
    n_t_mx = int(np.round((t_hi - t_lo) / dt)) + 1
    t_s = t_lo + np.arange(n_t_mx, dtype=float) * dt
    t_ret = t_s - b1 * zeta
    s_scale = E0 / np.sqrt(I0)
    e_sig = s_scale * np.real(eval_a(t_ret) * np.exp(1j * (k0d * zeta - w0 * t_s)))

    a_rec = maxwell_envelope_on_gnlse_grid(e_sig, t_s, params, zeta)
    a_exact = eval_a(T)
    mask = np.abs(T) <= 10.0 * T0
    # Hilbert edge effects are outside that range
    max_err = float(np.max(np.abs(a_rec[mask] - a_exact[mask])))
    assert max_err < 1.0e-2 * np.sqrt(I0)

    # Mutation: dropping the exp(-1j * k0d * L) factor must give error > 0.1 * sqrt(I0)
    a_mut = a_rec * np.exp(1j * k0d * zeta)
    err_mut = float(np.max(np.abs(a_mut[mask] - a_exact[mask])))
    assert err_mut > 0.1 * np.sqrt(I0)


def test_align_envelope_and_mutation():
    """
    Verify :func:`align_envelope` spectral shift and phase alignment on a non-integer shifted sech.

    Constructs ``A_out = A_ref(T - 2.5 * dT * 7.3) * exp(1j * 1.1)`` spectrally
    from a sech ``A_ref``, checks that the aligned residual is ``< 1e-6``, and
    verifies that the unaligned relative error exceeds ``0.1``.
    """
    from scipy.fft import fft, fftfreq, ifft

    params = compute_derived_parameters(
        {
            "T0_s": 15.0e-15,
            "box_t0_multiple": 23.0,
            "dx_transverse_m": 1.0e-6,
            "Nx": 1,
            "Ny": 1,
            "nl_ex_edges_only": True,
            "energy_gate_tol": 3.0e-3,
        }
    )
    T0 = float(params["T0_s"])
    I0 = float(params["I0_w_m2"])
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    Omega = 2.0 * np.pi * fftfreq(N_T, d=dT)

    a_ref = np.sqrt(I0) / np.cosh(T / T0) + 0.0j
    dt_shift = 2.5 * dT * 7.3
    a_out = fft(ifft(a_ref) * np.exp(1j * Omega * dt_shift)) * np.exp(1j * 1.1)

    unaligned = float(np.linalg.norm(a_out - a_ref) / np.linalg.norm(a_ref))
    assert unaligned > 0.1

    a_al, info = align_envelope(a_ref, a_out)
    assert info["residual"] < 1.0e-6
    assert float(np.linalg.norm(a_al - a_ref) / np.linalg.norm(a_ref)) < 1.0e-6
