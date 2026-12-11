"""Tests for Tutorial 3.12: two-photon and free-carrier absorption in silicon.

1. Live (seconds, 10 cells per wavelength): a short 1D run with TPA + Kerr + Soref-Bennett carriers agrees with
   the independent coupled-amplitude reference (fluence, envelope, carrier density, blue shift), and the
   Delta n sign mutation and the hbar*w mutation fail the same checks.
2. Artifact layer: the committed Batch summary (``data/summary.json``) shows the inverse-intensity law, second-order
   convergence, an exact energy balance, failing mutations and a converged device-scale TPA area, within the
   tolerances stated in the notebook.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-12_si_tpa_fca"
)
DATA = TUT_DIR / "data"


@pytest.fixture(scope="module")
def sim():
    sys.path.insert(0, str(TUT_DIR))
    import tpa_sim

    return tpa_sim


@pytest.fixture(scope="module")
def summary():
    p = DATA / "summary.json"
    if not p.exists():
        pytest.skip("summary.json not committed")
    return json.loads(p.read_text())


def _short(sim, **kw):
    base = dict(cells_per_wavelength=10, t0_s=20e-15, probe1_m=8e-6, probe2_m=16e-6, peak_intensity_w_m2=4e15,
                n2_m2_w=sim.N2_M2_W, carrier_lifetime_s=sim.CARRIER_LIFETIME_S, free_carriers=True)
    base.update(kw)
    cfg = sim.RunConfig(**base)
    an, _ = sim.analyse(sim.run_fit(cfg), n2=sim.N2_M2_W, tau_c=sim.CARRIER_LIFETIME_S)
    return an


# ---------------------------------------------------------------------------------------------------------
# 1. live
# ---------------------------------------------------------------------------------------------------------
def test_live_fit_matches_coupled_amplitude_and_mutations_fail(sim):
    """
    Physical run: fluence within 1.5 %, envelope L2 within 4 %, N within 3 % of the reference, blue shift of the
    same sign and within 30 %. Mutations (Delta n sign flipped; photon energy halved) break at least one check.
    """
    ok = _short(sim)
    assert abs(ok["rel_err_fluence"]) < 0.015
    assert ok["envelope_rel_l2"] < 0.04
    assert abs(ok["N2_rel_err_end"]) < 0.03
    assert ok["centroid_shift_ref_hz"] > 0
    assert ok["centroid_shift_fit_hz"] == pytest.approx(ok["centroid_shift_ref_hz"], rel=0.3)

    bad = _short(sim, sign_dn=-1.0)
    assert bad["centroid_shift_fit_hz"] < 0 or bad["envelope_rel_l2"] > 0.1
    bad = _short(sim, wavelength_factor=2.0)
    assert abs(bad["N2_rel_err_end"]) > 0.5


# ---------------------------------------------------------------------------------------------------------
# 2. artifacts
# ---------------------------------------------------------------------------------------------------------
def test_inverse_intensity_law(summary):
    """Peak 1/T is linear in I1 with slope beta*dL (beta within 2 %); fluence within 0.5 % of the closed form
    (the residual is the grid's linear dispersion at 20 cells per wavelength, see the convergence test)."""
    A = summary["analyses"]
    names = [f"tpa_I{I:.1e}" for I in summary["constants"]["i_sweep_w_m2"]]
    I1 = np.array([A[n]["peak_I1_w_m2"] for n in names])
    I2 = np.array([A[n]["peak_I2_w_m2"] for n in names])
    dL = A[names[0]]["delta_L_m"]
    slope = np.polyfit(I1, I1 / I2, 1)[0] / dL
    assert slope == pytest.approx(summary["constants"]["beta_tpa_m_w"], rel=0.02)
    for n in names:
        assert A[n]["fluence_T_fit"] == pytest.approx(A[n]["fluence_T_closed"], rel=5e-3)


def test_energy_balance_closes(summary):
    """TPA + FCA with Delta n = 0: imbalance below 1e-12 of the initial energy, > 10 % absorbed."""
    e = summary["analyses"]["energy_fca"]["energy"]
    assert abs(e["imbalance_rel"]) < 1e-12
    assert (e["tpa_J"] + e["fca_J"]) / e["initial_J"] > 0.1
    assert e["fca_J"] > 0


def test_second_order_convergence(summary):
    """
    TPA-only fluence transmission converges to the continuum closed form at order >= 1.8 (10-40 cells per
    wavelength); against the spectral reference (same grid dispersion) the error stays below 2e-4 (TPA only) and
    1e-2 (with Kerr and carriers) on every grid, i.e. the nonlinear update error is below those floors.
    """
    A = summary["analyses"]
    cpws = summary["constants"]["cpw_conv"]

    def nm(tag, c):
        return f"{tag}_cpw{c}" if c != 20 else f"{tag}_I2.0e+15"

    e = [abs(A[nm("tpa", c)]["fluence_T_fit"] / A[nm("tpa", c)]["fluence_T_closed"] - 1) for c in cpws]
    p = -np.polyfit(np.log(cpws), np.log(e), 1)[0]
    assert p > 1.8, (p, e)
    assert max(A[nm("tpa", c)]["intensity_rel_l2"] for c in cpws) < 2e-4
    assert max(A[nm("fc", c)]["intensity_rel_l2"] for c in cpws) < 1e-2


def test_dispersionless_host_does_not_converge(summary):
    """The constant-index host (phase-matched third harmonic) gets worse when refined: 20 -> 40 cells per lambda."""
    A = summary["analyses"]
    assert A["fc_nodisp_cpw40"]["intensity_rel_l2"] > 1.5 * A["fc_nodisp"]["intensity_rel_l2"]
    assert A["fc_nodisp_cpw40"]["intensity_rel_l2"] > 2 * A["fc_cpw40"]["intensity_rel_l2"]


def test_spectral_reference_beats_envelope_model(summary):
    """With Kerr (self-steepening) and carriers (frequency shift) the envelope model is >= 5x further from FIT."""
    A = summary["analyses"]
    for nm in ("kerr_only", "tpa_kerr", "fc_I2.0e+15"):
        assert A[nm]["envelope_model_rel_l2"] > 5 * A[nm]["envelope_rel_l2"], nm


def test_device_area_and_cw_curve(summary):
    """A_TPA changes < 2 % between 20 and 10 nm meshes; the TPA-only ODE equals its closed form; FCA clamps P_out."""
    D = summary["device"]
    a20, a10 = (m["a_tpa_m2"] for m in D["modes"])
    assert abs(a20 / a10 - 1) < 0.02
    assert 0.03e-12 < a10 < 0.3e-12
    assert D["max_rel_err_tpa_vs_closed"] < 1e-6
    p_fc = np.array(D["p_out_tpa_fca_w"])
    assert abs(p_fc[-1] / p_fc[-6] - 1) < 1e-2  # clamped: 5x more input, < 1 % more output
    assert np.all(p_fc <= np.array(D["p_out_tpa_w"]) * (1 + 1e-9))
