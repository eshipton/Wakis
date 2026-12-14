"""Tests for Tutorial 3.10: supercontinuum generation (soliton fission, dispersive waves, Raman shift, coherence).

Every check states the mutation that makes it fail. The theory checks run the model functions; the result checks read
``data/summary.json`` (written by ``summarize.py`` from the Cloud Batch runs) and compare quantities from independent
code paths: the full-Maxwell FIT probe traces against the GNLSE on the same discrete host dispersion, and measured
dispersive-wave and Raman-shift values against closed-form phase-matching and moment-equation predictions.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-10_supercontinuum"
)


def _sm():
    spec = importlib.util.spec_from_file_location("tut310_sc_model", TUT_DIR / "sc_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary():
    return json.loads((TUT_DIR / "data" / "summary.json").read_text())


# --- theory ---------------------------------------------------------------------------------------------------
def test_phase_matching_solver_recovers_cubic_dispersion_root():
    """
    For ``D = beta2 Omega^2/2 + beta3 Omega^3/6`` the linear DW root is ``Omega = -3 beta2/beta3`` exactly and the
    nonlinear term ``gamma P/2`` moves it further from the pump. Mutation: dropping the factor 1/2 of the soliton
    phase (``gamma P`` instead of ``gamma P / 2``) moves the root by > 5 nm and fails the second check.
    """
    sm = _sm()
    b2, b3 = sm.betas_si()[0], sm.betas_si()[1]
    betas = np.array([b2, b3])
    root = sm.dw_phase_matching(lambda W: sm.d_taylor(W, betas), lambda W: sm.d1_taylor(W, betas), 0.0, 0.0)
    expected = float(sm.lam_nm(-3.0 * b2 / b3))
    assert len(root) == 1 and abs(root[0] - expected) < 1e-3
    gp = 0.11 * 1e4
    r_half = sm.dw_phase_matching(lambda W: sm.d_taylor(W, betas), lambda W: sm.d1_taylor(W, betas), 0.0, gp)[0]
    # closed form: beta2 W^2/2 + beta3 W^3/6 = gamma P / 2 solved by Newton from the linear root
    W = -3.0 * b2 / b3
    for _ in range(50):
        W -= (b2 * W**2 / 2 + b3 * W**3 / 6 - gp / 2) / (b2 * W + b3 * W**2 / 2)
    assert abs(r_half - float(sm.lam_nm(W))) < 1e-3
    r_mut = sm.dw_phase_matching(lambda W: sm.d_taylor(W, betas), lambda W: sm.d1_taylor(W, betas), 0.0, 2 * gp)[0]
    assert abs(r_mut - float(sm.lam_nm(W))) > 5.0


def test_odd_order_flip_mirrors_the_dispersive_wave_frequency():
    """
    Flipping beta3, beta5, ... maps D(Omega) -> D(-Omega), so the phase-matched DW moves to the mirror frequency
    on the red side (1e-6 relative). Mutation: flipping only beta3 (not beta5..beta9) breaks the mirror by > 1 %.
    """
    sm = _sm()
    b = sm.betas_si()
    bm = b.copy()
    bm[1::2] *= -1.0
    gp = sm.GAMMA_W_M * sm.P0_W
    blue = sm.dw_phase_matching(sm.d_taylor, sm.d1_taylor, 0.0, gp)[0]
    red = sm.dw_phase_matching(lambda W: sm.d_taylor(W, bm), lambda W: sm.d1_taylor(W, bm), 0.0, gp)
    om_blue = float(sm.omega_of_lam(blue))
    om_red = [float(sm.omega_of_lam(x)) for x in red]
    assert min(abs(o + om_blue) for o in om_red) < 1e-6 * sm.OMEGA0
    b3only = b.copy()
    b3only[1] *= -1.0
    red3 = sm.dw_phase_matching(lambda W: sm.d_taylor(W, b3only), lambda W: sm.d1_taylor(W, b3only), 0.0, gp)
    assert min((abs(float(sm.omega_of_lam(x)) + om_blue) for x in red3), default=1e99) > 1e-2 * abs(om_blue)


def test_gordon_rate_reduces_to_first_moment_law_for_long_solitons():
    """
    The full-response Raman shift rate tends to ``-(8/15)|beta2| T_R / ts^4`` when ``ts >> tau1, tau2``
    (1 ps: 0.1 %), and is *smaller* than it for ts = 10 fs, where the Raman gain peak (13 THz) lies outside the
    soliton bandwidth's linear-slope region. Mutation: 8/15 -> 1/2 in the first-moment law fails the 0.1 % check.
    """
    sm = _sm()
    b2 = sm.betas_si()[0]
    tr = sm.raman_first_moment_s()
    full = sm.gordon_rate(1e-12, b2)
    assert abs(full / sm.ssfs_rate_rad_s_per_m(1e-12, b2, tr) - 1.0) < 1e-3
    assert abs(full / (-(1.0 / 2.0) * abs(b2) * tr / 1e-12**4) - 1.0) > 1e-3
    assert abs(sm.gordon_rate(10e-15, b2)) < abs(sm.ssfs_rate_rad_s_per_m(10e-15, b2, tr))


def test_one_photon_per_mode_noise_and_pulse_photon_number():
    """
    The seeded noise carries exactly one photon per positive-frequency mode of the window, and the benchmark pulse
    carries 2.39e9 photons (Melchert & Demircan 2022 quote C_ph ~ 2.4e9). Mutation: noise amplitude without the
    square root (|A| = hbar omega / T) gives ~1e-34 photons per mode and fails.
    """
    sm = _sm()
    from scipy.constants import hbar

    t, dT = sm.time_grid()
    n_t = len(t)
    T = n_t * dT
    om = sm.OMEGA0 + 2 * np.pi * np.fft.fftfreq(n_t, d=dT)
    pos = om > 0
    dn = sm.one_photon_per_mode_noise(n_t, dT, np.random.default_rng(1))
    photons = T * np.abs(dn[pos]) ** 2 / (hbar * om[pos])
    assert np.allclose(photons, 1.0, rtol=1e-12)
    mutated = T * (hbar * om[pos] / T) ** 2 / (hbar * om[pos])
    assert not np.allclose(mutated, 1.0, rtol=1e-2)
    aw = np.fft.ifft(np.sqrt(sm.P0_W) / np.cosh(t / (sm.T0_FS * 1e-15)))
    c_ph = np.sum(T * np.abs(aw[pos]) ** 2 / (hbar * om[pos]))
    assert abs(c_ph / 2.4e9 - 1.0) < 0.01


def test_g12_is_one_for_identical_shots_and_small_for_random_phases():
    """
    |g12| over pairs i != j (Dudley & Coen 2002): 1 for identical spectra, near 0 (< 0.02 mean) for 200 shots with
    independent random phases. Mutation: the square root of the pair sum (a bug this test caught during
    development) returns 1/|A| instead of 1 for identical shots and fails the first check.
    """
    sm = _sm()
    rng = np.random.default_rng(3)
    a = 3.0 * (rng.normal(size=64) + 1j * rng.normal(size=64))
    same = np.tile(a, (50, 1))
    assert np.allclose(sm.g12(same), 1.0, atol=1e-12)
    rnd = np.abs(a) * np.exp(2j * np.pi * rng.uniform(size=(200, 64)))
    assert np.mean(sm.g12(rnd)) < 0.02
    m = same.shape[0]
    cross = (np.abs(same.sum(axis=0)) ** 2 - (np.abs(same) ** 2).sum(axis=0)) / (m * (m - 1))
    g_bug = np.sqrt(np.abs(cross)) / np.mean(np.abs(same) ** 2, axis=0)
    assert not np.allclose(g_bug, 1.0, atol=1e-2)


def test_host_fit_matches_pcf_on_its_grid_but_not_on_the_continuous_relation():
    """
    The committed host of the dz = 18 nm grid reproduces the PCF integrated dispersion within the stated phase error
    (<= 5 rad per fission length over 520-1300 nm) and beta3 within 2 %; the *same* host evaluated with the
    continuous relation has beta2 off by more than a factor 2 (grid dispersion is not optional).
    Mutation: using the continuous relation in the D check fails it by orders of magnitude.
    """
    sm = _sm()
    hd = json.loads((TUT_DIR / "data" / "hosts" / "host_dz18.json").read_text())
    h, dz, dt = hd["host"], hd["grid"]["dz_m"], hd["grid"]["dt_s"]
    lam = np.linspace(520, 1300, 200)
    W = sm.omega_of_lam(lam)
    lf = sm.soliton_numbers()["L_fiss_m"]
    err = np.max(np.abs(sm.host_D(h, W, dz, dt) - sm.d_taylor(W))) * lf
    assert err <= 5.0
    s = sm.host_summary(h, dz, dt)
    assert abs(s["beta3_ratio"] - 1.0) < 0.02
    sc = sm.host_summary(h, dz, dt, discrete=False)
    assert sc["beta2_ratio"] > 2.0
    err_c = np.max(np.abs(sm.host_D(h, W, dz, dt, discrete=False) - sm.d_taylor(W))) * lf
    assert err_c > 20 * err


# --- results (data/summary.json from the Cloud Batch runs) -----------------------------------------------------------
def test_fit_agrees_with_gnlse_on_the_same_discrete_dispersion():
    """
    Full Maxwell (FIT, 3 cm) against the GNLSE on the host's discrete dispersion: same fission sample, peak power within
    1 %, dispersive-wave centroid and Raman-shifted soliton within 2 nm, Raman shift within 5 %, spectra within 0.5 dB rms
    (median over all distances) and 1.5 dB (worst). The tolerances sit above the measured envelope-model residual
    (0.34 / 0.92 dB) and well below what any wrong ingredient produces. Mutation: the GNLSE on the *continuous*
    relation of the same host (wrong grid model) misses by > 10 dB and fissions > 1 mm earlier.
    """
    f = _summary()["fit"]["main"]
    r = f["refs"]["dz18"]
    assert f["finite"]
    assert abs(f["z_fiss_m"] - r["z_fiss_m"]) <= 1.2e-4  # one probe spacing (L/4 = 0.114 mm)
    assert abs(f["P_fiss_W"] / r["P_fiss_W"] - 1.0) < 0.01
    assert abs(f["dw_centroid_late_nm"] - r["dw_centroid_late_nm"]) < 2.0
    assert abs(f["soliton_lam_end_nm"] - r["soliton_lam_end_nm"]) < 2.0
    assert abs(f["ssfs_shift_THz_measured"] / r["ssfs_shift_THz_measured"] - 1.0) < 0.05
    assert r["rms_dB_median"] < 0.5 and r["rms_dB_max"] < 1.5
    bad = f["refs"]["dz18_cont"]
    assert bad["rms_dB_median"] > 10.0
    assert abs(bad["z_fiss_m"] - f["z_fiss_m"]) > 1e-3


def test_fission_and_dispersive_wave_follow_the_closed_form_estimates():
    """
    PCF benchmark (GNLSE): fission within 10 % of L_D/N, peak power at fission within 10 % of the ideal first soliton
    (2N - 1)^2 P0 / N^2, and the dispersive-wave centroid (2-5 cm) inside the phase-matching bracket between the soliton
    with P1 and the linear limit. Mutation: phase matching with beta2 alone (no higher orders) has no root at all.
    """
    sm = _sm()
    s = _summary()
    th, b = s["theory"], s["bench"]
    assert abs(b["z_fiss_m"] / th["L_fiss_m"] - 1.0) < 0.10
    assert abs(b["P_fiss_W"] / th["P1_W"] - 1.0) < 0.10
    assert th["dw_P1_nm"][0] < b["dw_centroid_2_5cm_nm"] < th["dw_linear_nm"][0]
    only_b2 = np.array([sm.betas_si()[0]])
    assert sm.dw_phase_matching(lambda W: sm.d_taylor(W, only_b2), lambda W: sm.d1_taylor(W, only_b2), 0.0,
                                th["P1_W"] * sm.GAMMA_W_M) == []


def test_clean_soliton_dispersive_wave_matches_phase_matching():
    """
    N = 1, 10 fs soliton at 835 nm, no Raman, 2 cm: its dispersive wave lies within 1 nm (about four spectral bins of
    the 7 ps window) of the phase-matching prediction with the launch power. Mutation: the linear condition
    (gamma P / 2 dropped) predicts a wavelength more than 4 nm away and fails.
    """
    m = _summary()["gnlse_mutations"]["n1"]
    assert abs(m["dw_blue_nm"] - m["dw_pm_P0_nm"][0]) < 1.0
    assert abs(m["dw_blue_nm"] - m["dw_pm_linear_nm"][0]) > 4.0


def test_odd_order_flip_mirrors_the_simulated_dispersive_wave():
    """
    Without self-steepening and Raman the GNLSE is symmetric under D(Omega) -> D(-Omega), t -> -t: the simulated red
    dispersive wave sits at the mirror frequency of the blue one to machine precision. With self-steepening the mirror
    is broken by > 1 % (the check can tell the two apart).
    """
    m = _summary()["gnlse_mutations"]
    assert m["mirror_rel_err_noshock"] < 1e-12
    assert m["mirror_rel_err_shock"] > 1e-2
    assert m["n1_b3flip"]["energy_frac_red"] > 5 * m["n1_b3flip"]["energy_frac_blue"]
    assert m["n1"]["energy_frac_blue"] > 5 * m["n1"]["energy_frac_red"]


def test_raman_shift_follows_the_moment_equation():
    """
    Tracked soliton of the PCF benchmark: from 5 to 15 cm the moment-equation prediction along the measured FWHM
    duration matches the shift within 5 %; from 2 to 5 cm the shift lies between the FWHM- and power-based predictions;
    without Raman the soliton moves less than 5 THz over 2-5 cm. Mutation: integrating the first-moment law
    (8/15 |beta2| T_R / t_s^4) along the same path instead of the full response misses the 5-15 cm shift by 17 %
    (> 10 %, three times the tolerance).
    """
    sm = _sm()
    ss = _summary()["bench"]["ssfs"]
    late = ss["0.05-0.15"]
    assert abs(late["gordon_fwhm_THz"] / late["measured_THz"] - 1.0) < 0.05
    early = ss["0.02-0.05"]
    lo, hi = sorted([early["gordon_fwhm_THz"], early["gordon_power_THz"]])
    assert lo <= early["measured_THz"] <= hi
    assert abs(ss["raman0_0.02-0.05_measured_THz"]) < 5.0 < abs(early["measured_THz"])
    rows = [r for r in json.loads((TUT_DIR / "data" / "gnlse" / "bench.json").read_text())["track"]
            if 0.05 - 1e-9 <= r["z_m"] <= 0.15 + 1e-9]
    tr = sm.raman_first_moment_s()
    om = rows[0]["omega_c"] - sm.OMEGA0
    om0 = om
    for r0, r1 in zip(rows[:-1], rows[1:]):
        ts = 0.5 * (r0["ts_s"] + r1["ts_s"])
        om += sm.ssfs_rate_rad_s_per_m(ts, float(sm.d2_taylor(np.array([om]))[0]), tr) * (r1["z_m"] - r0["z_m"])
    first_moment_THz = (om - om0) / (2 * np.pi) / 1e12
    assert abs(first_moment_THz / late["measured_THz"] - 1.0) > 0.10


def test_switching_off_kerr_or_raman_removes_their_signatures():
    """
    FIT with chi3 = 0 keeps the input spectrum (< 1e-4 dB) and the energy (< 1e-9); GNLSE with gamma = 0 keeps the
    -20 dB span; f_R = 0 removes the Raman shift in both models (FIT soliton > 30 nm bluer at 2.96 cm) and FIT still
    agrees with its GNLSE reference (< 0.5 dB median). Mutation: comparing the Raman-free FIT run with the full GNLSE
    reference instead gives a soliton offset > 30 nm.
    """
    s = _summary()
    ko = s["fit"]["kerr_off"]
    assert ko["max_abs_dB_change_first_last_above_m40"] < 1e-4
    assert abs(ko["energy_rel_change_max"]) < 1e-9
    g0 = s["gnlse_mutations"]["gamma0"]
    assert g0["span_minus20dB_end_nm"] == g0["span_minus20dB_in_nm"]
    ro, main = s["fit"]["raman_off"], s["fit"]["main"]
    assert main["soliton_lam_end_nm"] - ro["soliton_lam_end_nm"] > 30.0
    assert ro["refs"]["dz18_raman0"]["rms_dB_median"] < 0.5
    assert abs(ro["soliton_lam_end_nm"] - main["refs"]["dz18"]["soliton_lam_end_nm"]) > 30.0


def test_gnlse_benchmark_is_converged():
    """
    Halving the step changes the 15 cm spectrum by < 0.05 dB rms and doubling the time points by < 0.5 dB rms (above
    -40 dB); the photon number drifts < 1e-5. Mutation: comparing the 5 cm and 15 cm spectra of the same run (a real
    change) gives > 3 dB and fails the same threshold.
    """
    s = _summary()
    c = s["bench_convergence"]
    assert c["bench_dz2"]["0.150"] < 0.05
    assert c["bench_nt2"]["0.150"] < 0.5
    assert s["bench"]["C_ph_max_rel_drift"] < 1e-5
    b = json.loads((TUT_DIR / "data" / "gnlse" / "bench.json").read_text())["spectra_dB"]
    a5, a15 = np.array(b["0.050"]), np.array(b["0.150"])
    m = np.maximum(a5, a15) > -40.0
    assert np.sqrt(np.mean((a5[m] - a15[m]) ** 2)) > 3.0


def test_coherence_drops_with_pump_duration():
    """
    200 seeds per duration: <|g12|> > 0.98 for t0 = 28.4 fs (N = 8.7), < 0.3 for 56.7 and 85.0 fs, decreasing with
    duration; the two half-ensembles agree within 0.02 (sampling error). Mutation: a sqrt-of-pair-sum estimator (the bug
    caught by ``test_g12_is_one_for_identical_shots_and_small_for_random_phases``) is not 1 for identical shots.
    """
    co = _summary()["coherence"]
    g = [co[k]["g12_mean_weighted"] for k in ("28.4", "56.7", "85.0")]
    assert g[0] > 0.98 and g[1] < 0.3 and g[2] < 0.3 and g[0] > g[1] > g[2]
    for k in co:
        h = co[k]["g12_mean_halves"]
        assert abs(h[0] - h[1]) < 0.02


def test_fit_convergence_in_cell_size_and_time_step():
    """
    1.2 cm convergence set (each host refitted on its own grid): fission within 0.15 mm and 2 % in power, the
    dispersive-wave centroid within 1.5 nm and the soliton within 1.5 nm across dz = 18, 12, 9 nm and dt / 2; the
    FIT-versus-GNLSE residual is below 0.25 dB rms median and shrinks from 18 to 9 nm cells. Mutation: the
    continuous-relation control (``dz18_cont``) moves fission by > 2 mm and fails the same checks.
    """
    f = _summary()["fit"]
    runs = ["dz18_short", "dt_half_short", "dz12_short", "dz9_short"]
    zf = [f[r]["z_fiss_m"] for r in runs]
    pf = [f[r]["P_fiss_W"] for r in runs]
    dw = [f[r]["dw_centroid_late_nm"] for r in runs]
    sol = [f[r]["soliton_lam_end_nm"] for r in runs]
    assert max(zf) - min(zf) < 1.5e-4
    assert max(pf) / min(pf) - 1.0 < 0.02
    assert max(dw) - min(dw) < 1.5 and max(sol) - min(sol) < 1.5
    rms = {r: list(f[r]["refs"].values())[0]["rms_dB_median"] for r in runs}
    assert max(rms.values()) < 0.25
    assert rms["dz9_short"] < rms["dz12_short"] < rms["dz18_short"]
    bad = f["main"]["refs"]["dz18_cont"]
    assert abs(bad["z_fiss_m"] - f["dz18_short"]["z_fiss_m"]) > 2e-3
