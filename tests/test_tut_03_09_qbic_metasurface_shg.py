"""Tests for Tutorial 3.9: second-harmonic generation at a quasi-BIC of a slanted TiO2 grating on x-cut LN.

Three layers, each with a mutation that makes it fail:

1. Analytic layer: the x-cut 3m tensor in the grid frame (only chi_zzz = 2 d33 couples a TE pump to a TE
   second harmonic), the temporal coupled-mode laws (detuning line shape, critical coupling, pulse factor).
2. Solver layer (unit cells of ~1000 cells, a few seconds each): the full-period PolySlab fill (a bug fixed in
   this tutorial), the identity of the linear and chi2 (octant) permittivities, the BIC at alpha = 0, and the
   chi2 time-domain SH field against the reciprocity overlap built from linear runs.
3. Artifact layer: the committed Batch summaries (Q ~ alpha^-2, eta ~ P^2, eta ~ Q^2, detuning, mutations,
   overlap agreement at 20 cells per wavelength).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import epsilon_0

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-09_qbic_metasurface_shg"
)


@pytest.fixture(scope="module")
def qm():
    sys.path.insert(0, str(TUT_DIR))
    import qbic_model

    return qbic_model


@pytest.fixture(scope="module")
def qa(qm):
    import qbic_analysis

    return qbic_analysis


def _summary():
    return json.loads((TUT_DIR / "data" / "summary.json").read_text())


# ------------------------------------------------------------------------------------------------
# 1. Analytic layer
# ------------------------------------------------------------------------------------------------
def test_xcut_frame_only_d33_couples_te(qm):
    """
    Grid z = crystal Z (the wires run along the optic axis): chi_zzz = 2 d33 and chi_xzz = chi_yzz = 0, so a
    TE pump (E_z only) drives only a TE (P_z) second harmonic through d33.

    Mutation: Tutorial 3.8's rotation (optic axis on grid x) gives chi_zzz = -2 d22 and the test fails.
    """
    from wakis.chi2 import rotate_chi2

    chi = rotate_chi2(qm.chi2_crystal(20.0, 4.0, 2.0), qm.R_GRID)
    assert np.isclose(np.linalg.det(qm.R_GRID), 1.0)
    assert chi[2, 2, 2] == pytest.approx(2 * 20.0e-12, rel=1e-12)
    assert abs(chi[0, 2, 2]) < 1e-25 and abs(chi[1, 2, 2]) < 1e-25
    chi_38 = rotate_chi2(qm.chi2_crystal(20.0, 4.0, 2.0), qm.tm.R_XCUT)
    assert abs(chi_38[2, 2, 2] - 2 * 20.0e-12) > 1e-12


def test_tcmt_laws(qa):
    """
    Detuning: |a|^4 = 1/(1 + delta^2)^2 halves the SH at delta = 0.6436 HWHM. Critical coupling: eta(Q_rad)
    with a non-radiative Q_nr peaks at Q_rad = Q_nr with A Q_nr^2 / 16. Pulse factor -> 1/sqrt(2) for a pulse
    much longer than the photon lifetime, and falls when the lifetime approaches the pulse.

    Mutation: an exponent 1 instead of 2 in the detuning law gives 0.707 at 0.6436 HWHM.
    """
    d_half = np.sqrt(np.sqrt(2.0) - 1.0)
    assert qa.tcmt_detuning(d_half) == pytest.approx(0.5, rel=1e-12)
    q = np.logspace(2, 6, 4001)
    eta = qa.tcmt_eta_vs_q(q, 1.0, q_nr=3000.0)
    assert q[np.argmax(eta)] == pytest.approx(3000.0, rel=5e-3)
    assert eta.max() == pytest.approx(3000.0**2 / 16, rel=1e-4)
    f0 = 1.7e14
    assert qa.tcmt_pulse_factor(20.0, f0, 7e-12) == pytest.approx(2**-0.5, rel=1e-3)
    assert qa.tcmt_pulse_factor(100.0, f0, 7e-12) < qa.tcmt_pulse_factor(20.0, f0, 7e-12)
    assert qa.tcmt_pulse_factor(2e4, f0, 7e-12) < 0.5


# ------------------------------------------------------------------------------------------------
# 2. Solver layer
# ------------------------------------------------------------------------------------------------
def test_full_period_polyslab_fills_boundary_cells(qm):
    """
    A PolySlab exactly one period wide must fill the cells that straddle the periodic boundary.

    Before the fix in `wakis.templates.shapes._periodic_fill` the in-plane images were dropped for such a solid
    and the boundary column of the film was half filled (fill 0.5; mutation: restore that branch).
    """
    from wakis.templates.photonics import PolySlab
    from wakis.templates.shapes import _periodic_fill

    p = qm.PERIOD_M
    slab = PolySlab([[-p / 2, 0.0], [p / 2, 0.0], [p / 2, qm.H_LN_M], [-p / 2, qm.H_LN_M]], -1.0, 1.0, 4.5)
    x = np.linspace(-p / 2, p / 2, 12)[:3]
    h = np.full(3, x[1] - x[0])
    f = _periodic_fill(slab, (x, np.full(3, 0.3e-6), np.zeros(3)), (h, h, h), [(0.0, -p, p), (0.0,), (0.0, -1.0, 1.0)], 1e-15)
    assert np.allclose(f, 1.0, atol=1e-12)


def test_linear_and_octant_paths_identical(qm):
    """
    The linear build (LN painted with assign_materials) and the chi2 build (LN placed with
    `add_nonlinear_shape`, octant stencil) give the same permittivity on every LN E_z edge, interfaces
    included, so that the pump resonance of the chi2 run is the one found by the linear ring-down.

    Mutation: building the chi2 path without the half-film extensions of the neighbours (octant background
    = air-mixed edge) changes the interface edges by > 0.2.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s_lin, meta, _ = qm.build(10.0, cpw=8)
        s_nl, _, _ = qm.build(10.0, cpw=8, chi2={"d33": 20.0, "d31": 4.0, "d22": 2.0})
    g = s_nl._nonlinear_groups[0]
    idx, comp = np.asarray(g["idx_host"]), np.asarray(g["comp"])
    sel = comp == 2
    eps_lin = 1.0 / (np.asarray(s_lin.ieps.toarray())[idx[sel]] * epsilon_0)
    eps_oct = np.asarray(g["eps_e"])[sel]
    assert sel.sum() > 50
    assert np.max(np.abs(eps_lin - eps_oct)) < 1e-9


def test_bic_and_quasi_bic_q(qm):
    """
    alpha = 0: the TE10 mode is a symmetry-protected BIC (Q limited only by the ring-down length, > 1e6);
    alpha = 20 deg opens it (finite Q between 1e3 and 1e5). Coarse 8-cpw cell, ~2 s per run.

    Mutation: alpha = 20 deg in the first run gives Q < 1e5 and the BIC assertion fails.
    """
    import run_studies as rs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = qm.run_ringdown(0.0, cpw=8, ring_periods=300, fwidth_frac=0.04)
        r20 = qm.run_ringdown(20.0, cpw=8, ring_periods=300, fwidth_frac=0.04)
    assert rs.pick_te10(r0)[1] > 1e6
    assert 1e3 < rs.pick_te10(r20)[1] < 1e5


@pytest.mark.slow
def test_td_shg_matches_reciprocity_overlap(qm, qa, tmp_path, monkeypatch):
    """
    chi2 time-domain SH field on the substrate plane vs the reciprocity overlap built from a linear pump run
    and a linear reciprocal run at 2 omega (alpha = 28 deg, 10 cpw = 5 cells per SH wavelength in LN, ~25 s).

    Tolerance 0.25 in amplitude and 0.2 rad in phase: at 10 cpw the two discretisations of the nonlinear
    source (octant corner average vs edge-local E^2) differ by O(h), measured 0.09 here and ~4x less at 20 cpw
    (data layer). Mutation: dropping the 1/2 of P(2w) = eps0 chi E^2 / 2 in the overlap doubles it.
    """
    import run_studies as rs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = qm.run_ringdown(28.0, cpw=10, ring_periods=400, fwidth_frac=0.04)
        f, q = rs.pick_te10(r)
        d = qm.d_pm_V()
        case = dict(alpha_deg=28.0, f_res=f, q=q, cpw=10, chi2={k: d[k] for k in ("d33", "d31", "d22")}, e_inc=1e5, overlap=True)
        orig = qm.run_cw

        def run_cw10(**kw):
            kw.update(settle_tau=6.0, window_periods=20)
            return orig(**kw)

        monkeypatch.setattr(qm, "run_cw", run_cw10)
        for role in ("td", "lin", "recT", "recR"):
            assert rs._cw_task(("t28", role, case, qm.N_PER_DEFAULT, tmp_path))[1].startswith("ok")
    orig_load = qa.load_run
    monkeypatch.setattr(qa, "load_run", lambda c, role, base=tmp_path: orig_load(c, role, base))
    o = qa.overlap_prediction("t28")
    assert abs(o["y_trans"]["ratio_abs"] - 1.0) < 0.25
    assert abs(o["y_trans"]["phase_diff_rad"]) < 0.2
    assert o["pump_field_rel_diff"] < 1e-4


# ------------------------------------------------------------------------------------------------
# 3. Artifact layer (committed Batch summaries)
# ------------------------------------------------------------------------------------------------
def test_q_alpha_law_and_convergence():
    """
    Q of the q-BIC at 20 cpw follows Q0 / sin^2(alpha): free log-log slope within 0.1 of -2 for alpha <= 10 deg,
    and every point within 15 % of the fitted Q0 / sin^2 law up to 28 deg (measured 9.5 % at 28 deg: the next order
    of perturbation theory).
    The alpha = 0 BIC has Q > 1e9 (limited by the ring-down record). Q(5 deg) at 20 cpw is within 2 % of 40 cpw
    and the BIC wavelength shifts fall at second order (ratio of 20->40 and 30->40 shifts within 15 % of 3.86).

    Mutation: a Q list from a symmetric cell (Q independent of alpha) gives slope 0 and fails.
    """
    L = _summary()["linear"]
    qa_ = L["q_alpha"]
    assert abs(qa_["slope_alpha_le_10"] + 2.0) < 0.1
    a = np.deg2rad(qa_["alpha_deg"])
    law = qa_["Q0_sin2"] / np.sin(a) ** 2
    assert np.max(np.abs(np.asarray(qa_["Q"]) / law - 1.0)) < 0.15
    cv = L["convergence"]
    assert min(cv["a0"]["Q"]) > 1e9
    q5 = dict(zip(cv["a5"]["cpw"], cv["a5"]["Q"]))
    assert abs(q5[20] / q5[40] - 1.0) < 0.02
    lam = dict(zip(cv["a5"]["cpw"], cv["a5"]["lam_nm"]))
    ratio = (lam[20] - lam[40]) / (lam[30] - lam[40])
    expected = (1 / 20**2 - 1 / 40**2) / (1 / 30**2 - 1 / 40**2)
    assert abs(ratio / expected - 1.0) < 0.15


def test_shg_laws_from_chi2_runs():
    """
    The chi2 time-domain runs (20 cpw, CW, steady state) obey the undepleted resonant laws:

    * I_2w ~ I_w^p with |p - 2| < 0.01 over a decade of pump intensity (depletion is ~1e-8 here; a
      field-dependent error of the implicit chi2 solve would bend the slope);
    * eta ~ Q^p over alpha = 7..20 deg with |p - 2| < 0.15 (the overlap factor A = eta/Q^2 varies by 4 %);
    * the |E|^4 law: eta(delta)/eta(0) equals (U(delta)/U(0))^2, U the pump energy in the film of the same run,
      within 0.06 relative at 0.5-4 half widths (measured 0.046, at -4 HWHM where the film background matters);
    * the pump line U(delta) is centred on the retuned resonance within 0.05 half width (measured 0.001) and its
      width is within 15 % of the ring-down width (measured 11 % broader: an open question, see the notebook).

    Mutation: replacing the SH intensities by the pump intensities makes the power slope 1.
    """
    sh = _summary()["shg"]
    assert abs(sh["power_law"]["slope"] - 2.0) < 0.01
    assert abs(sh["eta_vs_q"]["slope"] - 2.0) < 0.15
    det = sh["detuning"]
    assert det["eta_over_U2_max_dev"] < 0.06
    assert abs(det["U_lorentz_center_hwhm"]) < 0.05
    assert abs(det["U_lorentz_width_hwhm"] - 1.0) < 0.15


def test_tensor_and_symmetry_mutations():
    """
    Mutations of the physics, run as separate chi2 jobs at alpha = 10 deg:

    * d31 = d22 = 0: the SH is unchanged (only d33 couples TE to TE), |ratio - 1| < 1e-3;
    * d33 = 0 and d = 0: the SH falls below 1e-4 of the full tensor (numerical floor);
    * alpha = 0 (true BIC, pumped at its frequency): the pump cannot couple, the SH falls to the non-resonant
      film background, < 5 % of the q-BIC value.

    Mutation: swapping the d33-only and d33-zero results fails both of the first two assertions.
    """
    mu = _summary()["shg"]["mutations"]
    assert abs(mu["a10_d33only"] - 1.0) < 1e-3
    assert mu["a10_d33zero"] < 1e-4
    assert mu["a10_dzero"] < 1e-4
    assert mu["a0_over_a10"] < 0.05


def test_warm_start_equals_full_chi2_run():
    """
    alpha = 5 and 7 deg (Q >= 1e5) are run with a linear warm start (chi2 attached after the pump reached steady
    state, then 400 periods). At alpha = 10 deg the warm-started SH equals the full chi2 run within 1 % in
    intensity (undepleted: the pump does not care when chi2 is switched on).

    Mutation: attaching chi2 only 20 periods before the window (SH not settled) breaks the 1 % agreement.
    """
    runs = _summary()["shg"]["runs"]
    assert abs(runs["a10_warm"]["I_sh_sub0_W_m2"] / runs["a10"]["I_sh_sub0_W_m2"] - 1.0) < 0.01


def test_reciprocity_overlap_matches_td_at_20_cpw():
    """
    For every resonant case, the zero-order SH field on both monitor planes from the reciprocity overlap of two
    linear runs agrees with the chi2 time-domain field within 2 % in amplitude and 0.02 rad in phase (measured
    ~0.2 % and < 3 mrad at 20 cpw, against 9 % at 10 cpw in the solver-layer test: the two discretisations of the
    nonlinear source converge to each other).

    Mutation: the overlap without the 1/2 of P(2w) (see mutation_check.py) is off by a factor 2.
    """
    ov = _summary()["shg"]["overlap"]
    cases = [c for c in ("a5", "a7", "a10", "a14", "a20") if c in ov]
    assert len(cases) == 5
    for c in cases:
        for key in ("y_trans", "y_refl"):
            assert abs(ov[c][key]["ratio_abs"] - 1.0) < 0.02, (c, key)
            assert abs(ov[c][key]["phase_diff_rad"]) < 0.02, (c, key)


def test_fano_line_q_equals_ringdown_q():
    """
    Two independent linear measurements of the q-BIC: the Q of a Fano fit (Tutorial 7.3's Koshelev Eq. 1 fit)
    to the resolved zero-order transmission line and the harminv ring-down Q agree within 2 % at alpha = 14,
    20, 28 deg (measured < 0.4 %; the residual is the finite frequency window).

    Mutation: fitting the whole window at 28 deg locks onto the TE20 dip (Q_Fano ~ 1.4e3) and fails.
    """
    fano = _summary()["linear"]["fano"]
    assert len(fano) == 3
    for v in fano.values():
        assert abs(v["rel_diff"]) < 0.02
