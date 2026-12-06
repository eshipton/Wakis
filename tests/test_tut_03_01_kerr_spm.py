"""Tests for Tutorial 3.1: Kerr self-phase modulation.

Three layers, each with a mutation that makes it fail:

1. conventions (chi3 <-> n2 with the 3/4 factor, intensity) and the analytic SPM peak count;
2. a live, small FIT run (seconds): measured nonlinear phase vs ``k0 n2 I L``, against the envelope model, with
   the "drop the 3/4" and "flip the sign of chi3" mutations run through the solver;
3. the committed Batch summary behind the tutorial figures (phase, spectra, convergence order, third harmonic).
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.constants import c, epsilon_0

from wakis.nonlinear import chi3_to_n2, field_from_intensity, n2_to_chi3, optical_intensity

REPO_ROOT = Path(__file__).resolve().parents[1]
TUT_DIR = REPO_ROOT / "tutorials" / "03_nonlinear_and_time_varying_materials" / "03-01_kerr_spm"


def _load(name):
    """Import a tutorial module by name (registered in sys.modules so dataclasses and pickling work)."""
    if str(TUT_DIR) not in sys.path:
        sys.path.insert(0, str(TUT_DIR))
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def sim():
    return _load("spm_sim")


@pytest.fixture(scope="module")
def summary():
    return json.loads((TUT_DIR / "data" / "summary.json").read_text())


# --------------------------------------------------------------------------------------------- 1
def test_chi3_n2_convention_and_three_quarter_factor():
    """n2 = (3/4) chi3 / (c eps0 n0^2); dropping the 3/4 changes n2 by exactly 4/3."""
    chi3, n0 = 2.0e-19, 1.457
    n2 = chi3_to_n2(chi3, n0=n0)
    assert n2 == pytest.approx(0.75 * chi3 / (c * epsilon_0 * n0**2), rel=1e-14)
    assert n2_to_chi3(n2, n0=n0) == pytest.approx(chi3, rel=1e-14)
    # mutation: the complex-phasor mistake (no 3/4) is 4/3 too large and must not pass the identity above
    assert chi3_to_n2(chi3, n0=n0, factor=1.0) / n2 == pytest.approx(4.0 / 3.0, rel=1e-14)
    e0 = 2.3e8
    i0 = optical_intensity(e0, n0=n0)
    assert i0 == pytest.approx(0.5 * c * epsilon_0 * n0 * e0**2, rel=1e-14)
    assert field_from_intensity(i0, n0=n0) == pytest.approx(e0, rel=1e-14)
    # delta n = n2 I equals the cycle average of the cubic polarization, 3 chi3 E0^2 / (8 n0)
    assert n2 * i0 == pytest.approx(3 * chi3 * e0**2 / (8 * n0), rel=1e-12)


def test_analytic_spm_peak_count_matches_agrawal(sim):
    """Dispersionless SPM of a Gaussian: the spectrum has M = round(phi/pi + 1/2) peaks at phi = 0.5pi ... 4.5pi."""
    t0 = 200e-15
    dt = 2e-15
    t = (np.arange(8192) - 4096) * dt
    a = np.exp(-0.5 * (t / t0) ** 2) * np.exp(1j * sim.OMEGA0_RAD_S * t)
    counts = {}
    for p in (0.5, 1.5, 2.5, 3.5, 4.5):
        phi = p * np.pi
        f, P = sim.envelope_spectrum(sim.analytic_spm_signal(a, phi), dt, n_pad=2**17)
        pk, _ = sim.spectral_peaks(f, P, sim.F0_HZ, sim.spm_half_band_hz(phi, t0))
        counts[p] = len(pk)
        assert len(pk) == sim.agrawal_peak_count(phi) == round(p + 0.5)
        # outermost peaks sit inside the maximum chirp 0.86 phi / T0 (Agrawal Sec. 4.1)
        if len(pk) > 1:
            assert np.max(np.abs(pk - sim.F0_HZ)) < 0.86 * phi / (2 * np.pi * t0)
    # mutation: a 4/3-too-large phase (dropped 3/4) changes the count at 3.5 pi (4 -> 5 peaks)
    phi_bad = 3.5 * np.pi * 4 / 3
    f, P = sim.envelope_spectrum(sim.analytic_spm_signal(a, phi_bad), dt, n_pad=2**17)
    pk, _ = sim.spectral_peaks(f, P, sim.F0_HZ, sim.spm_half_band_hz(phi_bad, t0))
    assert len(pk) != counts[3.5]


# --------------------------------------------------------------------------------------------- 2
LIVE = dict(length_m=0.3e-3, t0_s=100e-15, cells_per_wavelength=20)


@pytest.fixture(scope="module")
def live_runs(sim):
    lin = sim.run_fit(sim.RunConfig(0.0, name="lin", **LIVE))
    out = {}
    for name, p, kw in (
        ("phi1.5", 1.5, {}),
        ("phi2.5", 2.5, {}),
        ("phi3.5", 3.5, {}),
        ("drop34", 2.5, {"degeneracy_factor": 4.0 / 3.0}),
        ("sign", 2.5, {"chi3_sign": -1.0}),
    ):
        nl = sim.run_fit(sim.RunConfig(p * np.pi, name=name, **LIVE, **kw))
        out[name] = sim.analyze_pair(lin, nl, gnlse_steps=300, store_arrays=False)
    return out


def _within_budget(a):
    """|phi_FIT / (k0 n2 I L) - 1| against the budget of the live grid (see the tutorial, Section 6).

    Budget at 20 cells/lambda, T0 = 100 fs, L = 0.3 mm: Kerr-coupling discretization ~ +1.1 %, SPM-GVD coupling
    ~ 0.5 phi L / L_D <= 0.8 %, cascaded THG -r_b <= 2.5 %; 4 % covers their sum. The 4/3 mutation is +33 %.
    """
    return abs(a["phase_over_theory"]["fit"] - 1.0) < 0.04


@pytest.mark.slow  # live_runs fixture: six 1D FIT runs, ~3 min on a Batch VM
def test_live_nonlinear_phase_scales_with_intensity(live_runs):
    good = [live_runs[k] for k in ("phi1.5", "phi2.5", "phi3.5")]
    for a in good:
        assert a["phase_rad"]["fit"] > 0
        assert _within_budget(a), a["phase_over_theory"]
        # the residual against the envelope model is the cascaded third harmonic, -r_b (Section 6.2)
        resid = a["phase_rad"]["fit"] / a["phase_rad"]["full_envelope"] - 1.0
        rb = a["bound_th_ratio_predicted_discrete"]
        assert abs(resid + rb) < 0.35 * rb + 0.002, (resid, rb)
        # the leading edge is red-shifted for n2 > 0
        assert a["leading_edge_freq_offset_hz"] < 0
    ratios = [a["phase_rad"]["fit"] / a["peak_intensity_w_m2"] for a in good]
    assert np.ptp(ratios) / np.mean(ratios) < 0.03  # linear in I up to the cascaded term (< 2.5 %)


@pytest.mark.slow  # live_runs fixture: six 1D FIT runs, ~3 min on a Batch VM
def test_live_mutations_fail_the_phase_check(live_runs):
    drop = live_runs["drop34"]
    assert not _within_budget(drop)
    assert drop["phase_over_theory"]["fit"] == pytest.approx(4.0 / 3.0, rel=0.06)
    sign = live_runs["sign"]
    assert not _within_budget(sign)
    assert sign["phase_rad"]["fit"] < 0
    assert sign["leading_edge_freq_offset_hz"] > 0


# --------------------------------------------------------------------------------------------- 3
SWEEP = ("0.5", "1.5", "2.5", "3.5", "4.5")


def test_committed_phase_vs_intensity(summary):
    pairs = [summary["pairs"][f"spm_phi{p}pi_cpw40"] for p in SWEEP]
    for a in pairs:
        # budget at 40 cpw, T0 = 200 fs, L = 0.9 mm (Section 6): discretization ~0.3 %, SPM-GVD <= 1.5 %,
        # cascaded THG <= 1.5 %
        assert abs(a["phase_over_theory"]["fit"] - 1.0) < 0.035
        resid = a["phase_rad"]["fit"] / a["phase_rad"]["full_envelope"] - 1.0
        rb = a["bound_th_ratio_predicted_discrete"]
        assert abs(resid + rb) < 0.25 * rb + 0.001, (a["name"], resid, rb)
    drop = summary["pairs"]["mut_drop34_phi2.5pi"]
    sign = summary["pairs"]["mut_sign_phi2.5pi"]
    assert abs(drop["phase_over_theory"]["fit"] - 1.0) > 0.25
    assert sign["phase_over_theory"]["fit"] < -0.9


def test_committed_spm_spectra(summary):
    for p in SWEEP:
        a = summary["pairs"][f"spm_phi{p}pi_cpw40"]
        fit, ana, env = (a["spectra"][k] for k in ("fit", "analytic", "full_envelope"))
        assert fit["n_peaks"] == ana["n_peaks"] == a["agrawal_peak_count"], (p, fit["n_peaks"], ana["n_peaks"])
        if fit["n_peaks"] < 2:
            continue
        # outer-peak separation: envelope model within 2 % (cascaded THG + discretization), textbook within 6 %
        assert fit["outer_separation_hz"] / env["outer_separation_hz"] == pytest.approx(1.0, abs=0.02)
        assert fit["outer_separation_hz"] / ana["outer_separation_hz"] == pytest.approx(1.0, abs=0.06)
        # every FIT peak has an envelope-model partner within 3 % of the outer half-separation
        pf, pe = np.array(fit["peaks_offset_hz"]), np.array(env["peaks_offset_hz"])
        assert np.max(np.abs(pf - pe)) < 0.03 * 0.5 * env["outer_separation_hz"]
    drop = summary["pairs"]["mut_drop34_phi2.5pi"]["spectra"]
    ref = summary["pairs"]["spm_phi2.5pi_cpw40"]["spectra"]["analytic"]
    assert abs(drop["fit"]["outer_separation_hz"] / ref["outer_separation_hz"] - 1) > 0.15


def test_committed_convergence_order(summary):
    mf = _load("make_figures")
    T = mf.convergence_table(summary)
    assert len(T) == 6
    p, y_inf = mf.richardson(T)
    assert 1.6 < p < 2.4, p
    err = np.abs(T[:, 1] - y_inf)
    assert np.all(np.diff(err) < 0)  # monotone with resolution


def test_committed_third_harmonic_and_self_steepening(summary):
    pairs = [summary["pairs"][f"spm_phi{p}pi_cpw40"] for p in SWEEP]
    meas = np.array([a["bound_th_ratio_measured"] for a in pairs])
    pred = np.array([a["bound_th_ratio_predicted_discrete"] for a in pairs])
    dn = np.array([a["delta_n_peak"] for a in pairs])
    assert np.all(np.abs(meas / pred - 1) < 0.15)
    slope = np.polyfit(np.log(dn[1:]), np.log(meas[1:]), 1)[0]
    assert slope == pytest.approx(1.0, abs=0.1)  # |E3|/|E1| ~ |E1|^2 ~ I
    for a in pairs[2:]:
        assert a["peak_delay_fit_s"] > 0
        assert a["peak_delay_fit_s"] == pytest.approx(a["peak_delay_full_envelope_s"], rel=0.2)


def test_artifacts_exist():
    for f in (
        "kerr_spm.ipynb",
        "data/summary.json",
        "figures/00_setup_table.md",
        "figures/01_setup_schematic.png",
        "figures/02_grid_and_discrete_dispersion.png",
        "figures/03_field_snapshot.png",
        "figures/04_nonlinear_phase_vs_intensity.png",
        "figures/05_spm_spectra.png",
        "figures/06_convergence.png",
        "figures/07_full_field_thg_and_self_steepening.png",
        "figures/08_spm_chirp_time_domain.png",
        "figures/09_dispersive_case.png",
    ):
        p = TUT_DIR / f
        assert p.is_file(), f
        if p.suffix == ".png":
            assert p.stat().st_size > 20_000, f
    assert (TUT_DIR / "data" / "summary.json").stat().st_size < 4_000_000
