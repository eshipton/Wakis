"""Tests for Tutorial 3.5: quasi-phase-matched second-harmonic generation with periodic poling.

Three layers, each with a mutation that makes it fail:

1. Analytic layer (no solver): the Sellmeier-as-Lorentz-poles identity, the second-order convergence of
   the grid coherence length, the sinc^2 FWHM constant, and the QPM Fourier coefficient of the sub-cell
   poling the octant stencil sees (vs a staircased poling).
2. FIT layer (small 1D runs, 10 cells per SH wavelength, 4 coherence lengths, ~2 s each): SH growth
   against the exact lattice coupled-wave sum, QPM / phase-matched ratio (2/pi)^2, the bounded unpoled
   Maker oscillation, and the two mutants of the brief (period off by one coherence length; poling not
   flipped).
3. Artifact layer: the committed Batch summaries (tuning curve, duty cycle, orders, convergence) agree
   with theory within the tolerances stated in the notebook, and the figures exist.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from wakis.chi2 import qpm_fourier_coefficient, qpm_period_m, shg_lattice_green_sum_m

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-05_qpm_shg"
)


def lattice_tolerance(summary):
    """
    Tolerance of FIT vs the causal lattice sum for one run.

    * 10 % of one wall's bound-wave term: the switch-on of each wall's backward SH is modelled from the
      source ramp and the group delays only (front reshaping neglected).
    * 2 x the pump ripple in the crystal: the lattice sum assumes a uniform |a1| (SH ~ a1^2).
    * 3e-4 lock-in floor: transient and window leakage, measured at 1e-4..2.5e-4 for a 6-period rectangular
      window in studies/chi2-maker (we use an 8-period Hann window, which is not worse).
    """
    lockin_floor = 3e-4
    return 0.1 * summary["bound_wave_wall_scale"] + 2 * summary["a1_ripple"] + lockin_floor


@pytest.fixture(scope="module")
def qm():
    sys.path.insert(0, str(TUT_DIR))
    import qpm_model

    return qpm_model


@pytest.fixture(scope="module")
def fit(qm):
    return qm.zelmon_poles()


# ------------------------------------------------------------------------------------------------
# 1. Analytic layer
# ------------------------------------------------------------------------------------------------
def test_sellmeier_poles_and_grid_coherence_length(qm, fit):
    """
    Zelmon's Sellmeier equals the three-pole Lorentz model exactly, and the grid coherence length
    converges to the Sellmeier one at second order in dz.

    Mutation: a first-order scheme would give an error ratio of 2 per halving (gate requires 3.5..4.5);
    swapping the pole wavelengths (C_i -> C_i * 1.01) breaks the identity by >1e-3.
    """
    lam = np.linspace(0.45e-6, 1.2e-6, 50)
    w = 2 * np.pi * 2.99792458e8 / lam
    n_model = np.sqrt(qm.model_eps(w, fit))
    assert np.max(np.abs(n_model - qm.n_e_zelmon(lam))) < 1e-12
    bad = dict(fit, poles=[(b, w0 / np.sqrt(1.01)) for b, w0 in fit["poles"]])
    assert np.max(np.abs(np.sqrt(qm.model_eps(w, bad)) - qm.n_e_zelmon(lam))) > 1e-3

    cc = qm.continuum_coherence()
    k1 = 2 * np.pi * cc["n1"] / qm.WAVELENGTH_FUND_M
    k2 = 4 * np.pi * cc["n2"] / qm.WAVELENGTH_FUND_M
    assert np.isclose(qpm_period_m(k1, k2), cc["period_m1"], rtol=1e-12)

    errs = [abs(qm.grid_design(cpw, fit=fit)["Lc"] / cc["Lc"] - 1) for cpw in (40, 80, 160)]
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    assert all(3.5 < r < 4.5 for r in ratios), ratios


def test_fwhm_constant_and_poling_fourier_coefficient(qm, fit):
    """
    sinc^2 FWHM in u = dK L/(2 pi) is 0.8859 (derived by root finding, not assumed); the sub-cell edge signs
    reproduce g_1 = (2/pi) sin(pi D) to O((dz/Lambda)^2), the staircase only to O(dz/Lambda).

    Mutations: no sign flip (s = +1 everywhere) gives g_1 ~ 0; a period of 3 L_c gives |g| < 0.25.
    """
    x_h = qm.sinc2_fwhm_x()
    assert abs(2 * x_h / np.pi - 0.8859) < 1e-4
    assert abs((np.sin(x_h) / x_h) ** 2 - 0.5) < 1e-12

    des = qm.grid_design(20, fit=fit)
    dz, dk, lc = des["dz"], des["dk"], des["Lc"]
    L = 10 * lc
    n_e = int(L / dz) + 2
    for duty in (0.2, 0.5, 0.7):
        g = qm.grating_coefficient(qm.edge_signs_analytic(2 * lc, duty, dz, n_e), dk, dz, L)
        # residual: finite length (10 L_c, not an integer number of periods for D != 0.5 walls) and
        # the O((dk dz)^2) sampling factor; both < 1 % here
        assert abs(g / qpm_fourier_coefficient(1, duty) - 1) < 0.01, (duty, g)

    # commensurate period (integer cells), D = 0.3: staircase duty error is first order
    M = 2 * round(lc / dz)
    per = M * dz
    dkc = 2 * np.pi / per
    gth = qpm_fourier_coefficient(1, 0.3)
    Lp = 5 * per  # whole number of periods: isolates the wall representation
    e_sub = abs(qm.grating_coefficient(qm.edge_signs_analytic(per, 0.3, dz, n_e, crystal_length_m=Lp), dkc, dz, Lp) / gth - 1)
    e_st = abs(
        qm.grating_coefficient(qm.edge_signs_analytic(per, 0.3, dz, n_e, staircase=True, crystal_length_m=Lp), dkc, dz, Lp) / gth - 1
    )
    assert e_sub < 1e-4
    assert e_st > 10 * e_sub
    assert e_st <= np.pi / np.tan(0.3 * np.pi) / (2 * M) * 1.05  # worst-case wall offset dz/2

    assert qm.grating_coefficient(np.ones(n_e), dk, dz, L) < 0.08  # mutation: no sign flip
    g3 = qm.grating_coefficient(qm.edge_signs_analytic(3 * lc, 0.5, dz, n_e), dk, dz, L)
    assert g3 < 0.25  # mutation: period off by one coherence length

    # uniform signs: the generalised lattice sum reduces to wakis.chi2.shg_lattice_green_sum_m
    s = np.ones(400)
    pred = qm.lattice_prediction(s, des["k1"], des["k2"], dz, 1.0, 1.0, wall_weight=None)
    ref = -1j * shg_lattice_green_sum_m(des["k1"], des["k2"], dz, np.arange(400))
    # the last node has no crystal beyond it (finite array), the closed form assumes a semi-infinite slab
    assert np.max(np.abs(pred[:-1] - ref[:-1])) < 1e-9 * np.max(np.abs(ref))


# ------------------------------------------------------------------------------------------------
# 2. FIT layer
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fit_runs(qm, fit):
    kw = dict(cpw=10, n_lc=4.0, fit=fit, keep_profiles=False)
    return {
        "qpm": qm.run_shg(poling="qpm", **kw),
        "pm": qm.run_shg(poling="pm", **kw),
        "none": qm.run_shg(poling="none", **kw),
        "mut_3lc": qm.run_shg(poling="qpm", period_scale=1.5, **kw),
    }


def test_fit_qpm_growth_matches_lattice_sum(fit_runs):
    """
    FIT lock-in SH amplitude on every node 0.5 L_c..4 L_c agrees with the causal lattice sum built from the
    solver's own octant edge signs.

    Error budget: the lattice sum is exact for the forward SH; the backward (bound-wave) term of each domain
    wall, 2 dz / |1 - exp(-i (k2 + 2 k1) dz)| relative to the forward amplitude (``bound_wave_wall_scale``,
    physics the SVEA drops), is switched on when the pump front reaches the wall. The prediction weights each
    wall by the Hann-window mean of the delayed source envelope (group delays vg1, vg2). Tolerance:
    :func:`lattice_tolerance`.

    Mutations: (a) counting every wall as fully on (no switch-on model) misses the tolerance by > 2x;
    (b) the mutant run (period 3 L_c) differs from the QPM amplitude by > 50 %.
    """
    r = fit_runs["qpm"]["summary"]
    tol = lattice_tolerance(r)
    assert r["rel_err_lattice"] <= tol, r
    assert r["rel_err_lattice_all_walls_on"] > 2 * tol, r
    for name in ("none", "pm"):
        rr = fit_runs[name]["summary"]
        # no walls (uniform crystal): only the pump-front Abel tail and lock-in leakage remain
        assert rr["rel_err_lattice"] <= 2e-3, (name, rr)
    # undepleted pump: fundamental amplitude flat to 1e-4 inside the LN crystal
    assert r["a1_ripple"] < 1e-4
    mut = fit_runs["mut_3lc"]["summary"]["abs_a2_end"]
    assert abs(mut / r["abs_a2_end"] - 1) > 0.5


def test_fit_qpm_over_phase_matched_ratio(fit_runs):
    """
    At z = 4 L_c (a wall) the QPM amplitude normalised by kappa_2 |a1|^2 z is 2/pi and the phase-matched one
    is 1, so the power ratio is (2/pi)^2 = 0.405.

    Tolerance: same bound-wave floor as above (twice, one per run).
    Mutations: unpoled (poling not flipped) and Lambda = 3 L_c fail the same 2/pi gate by > 30 %.
    """
    q = fit_runs["qpm"]["summary"]
    p = fit_runs["pm"]["summary"]
    tol = q["bound_wave_wall_scale"]
    assert abs(q["g_end"] / (2 / np.pi) - 1) < tol
    assert abs(p["g_end"] - 1) < tol
    ratio = (q["g_end"] / p["g_end"]) ** 2
    assert abs(ratio / (2 / np.pi) ** 2 - 1) < 2 * tol, ratio
    for mut in ("none", "mut_3lc"):
        # the same gate applied to the mutants fails by far more than its tolerance
        g_mut = fit_runs[mut]["summary"]["g_end"]
        assert abs(g_mut / (2 / np.pi) - 1) > 0.3, (mut, g_mut)


def test_fit_unpoled_maker_oscillation_is_bounded(fit_runs):
    """
    Without poling the SH never exceeds kappa_2 |a1|^2 * 2/dk = kappa_2 |a1|^2 * 2 L_c/pi (Maker fringe
    maximum); at z = 4 L_c (an even number of L_c) it is back to ~0.
    """
    r = fit_runs["none"]
    lc = r["Lc_grid"]
    g_end = r["summary"]["g_end"]  # |a2| / (kappa |a1|^2 z) at z = 4 L_c
    assert g_end * 4 * lc < 0.05 * (2 * lc / np.pi)


# ------------------------------------------------------------------------------------------------
# 3. Artifact layer (committed Batch summaries)
# ------------------------------------------------------------------------------------------------
def _load(name):
    p = TUT_DIR / "data" / f"{name}.json"
    if not p.exists():
        pytest.skip(f"missing {p}")
    return json.loads(p.read_text())


def test_batch_growth_and_duty_and_orders(qm):
    """
    20 cells per SH wavelength: FIT vs lattice within :func:`lattice_tolerance` (as in the FIT layer); QPM/PM
    ratio 2/pi within one wall's bound-wave term (the SVEA ratio ignores it); duty sin(pi D) and the m = 2, 3 coefficients against the exact square-wave
    SVEA factor at the probe end (which tends to (2/(m pi)) |sin(m pi D)| over whole periods).
    """
    g = {r["name"]: r for r in _load("growth")["runs"]}
    q, p = g["qpm_m1"]["summary"], g["ideal_pm"]["summary"]
    assert q["rel_err_lattice"] <= lattice_tolerance(q)
    assert abs(q["g_end"] / p["g_end"] / (2 / np.pi) - 1) < q["bound_wave_wall_scale"]
    assert g["unpoled"]["summary"]["abs_a2_end"] < 0.1 * q["abs_a2_end"]
    for mut in ("mutant_period_3Lc", "mutant_period_Lc"):
        assert g[mut]["summary"]["abs_a2_end"] < 0.35 * q["abs_a2_end"]

    for grp in ("duty", "orders"):
        for r in _load(grp)["runs"]:
            sm = r["summary"]
            assert sm["rel_err_lattice"] <= lattice_tolerance(sm), r["name"]
            m, d = r["inputs"]["order"], r["inputs"]["duty"]
            gth = abs(qpm_fourier_coefficient(m, d))
            # the solver's edge signs reproduce the exact square wave (sub-cell walls)
            assert abs(sm["g_forward_edges"] - sm["g_square_wave_svea"]) < 1e-3 * (2 / np.pi), r["name"]
            # FIT vs the SVEA law: differs by the bound waves of the walls ahead (each ~2e-3 of the forward
            # amplitude at 10-12 L_c, partial sums of a few walls), gate 1 % of the first-order g
            assert abs(sm["g_end"] - sm["g_square_wave_svea"]) <= 0.01 * (2 / np.pi), r["name"]
            # mutation: the opposite law (cos instead of sin) is rejected wherever the two differ
            wrong = abs(2 / (m * np.pi) * np.cos(m * np.pi * d))
            if abs(wrong - gth) > 0.05:
                assert abs(sm["g_end"] - wrong) > 0.03, r["name"]


def test_batch_tuning_curve_width(qm):
    """
    Period tuning: FIT points follow the lattice grating sum of the actual finite domains within 0.01 (power,
    normalised), and the FWHM equals 4 x_h Lambda^2 / (2 pi L) = 0.886 Lambda^2 / L within 2 % (points every 0.2
    half-widths: linear-interpolation error of the half crossing < 1 %). The ideal sinc^2 differs from the
    finite-domain sum by up to ~0.07 in the wings (the crystal end is not on a period boundary when Lambda is
    detuned), which is why the pointwise gate uses the lattice sum.

    Mutation: a d-for-chi2 factor of 2 or a wrong L would change the width by > 5 %.
    """
    tp = _load("tuning_period")["runs"]
    r0 = tp[0]
    L = r0["inputs"]["n_lc"] * r0["Lc_design_grid"]
    dz, dk = r0["dz"], r0["dk"]
    per0 = 2 * np.pi / dk
    per = np.array([r["inputs"]["period_m"] for r in tp])
    y = np.array([(r["summary"]["g_end"] / (2 / np.pi)) ** 2 for r in tp])
    o = np.argsort(per)
    per, y = per[o], y[o]
    n_e = int(L / dz) + 2
    lat = np.array(
        [(qm.grating_coefficient(qm.edge_signs_analytic(p, 0.5, dz, n_e), dk, dz, L) / (2 / np.pi)) ** 2 for p in per]
    )
    assert np.max(np.abs(y - lat)) < 0.01
    sys.path.insert(0, str(TUT_DIR))
    import make_figures as mf

    fwhm = mf._fwhm(per, y)
    fwhm_th = 4 * qm.sinc2_fwhm_x() / L * per0**2 / (2 * np.pi)
    assert abs(fwhm / fwhm_th - 1) < 0.02, (fwhm, fwhm_th)
    assert abs(2 * fwhm / fwhm_th - 1) > 0.05 and abs(0.5 * fwhm / fwhm_th - 1) > 0.05

    # wavelength acceptance (grid and period fixed): FIT vs the grid-dispersion theory, from the figure script
    dn_path = TUT_DIR / "figures" / "derived_numbers.json"
    if not dn_path.exists():
        pytest.skip("figures/derived_numbers.json missing (run make_figures.py)")
    t = json.loads(dn_path.read_text())["tuning"]
    assert t["lambda_max_dev_from_lattice"] < 0.01
    assert abs(t["lambda_fwhm_fit_m"] / t["lambda_fwhm_grid_theory_m"] - 1) < 0.02
    # the continuum (Zelmon) width differs by the grid error of the group-velocity mismatch: > 5 %
    assert abs(t["lambda_fwhm_zelmon_m"] / t["lambda_fwhm_grid_theory_m"] - 1) > 0.05


def test_batch_convergence_and_figures():
    """Lattice agreement at every resolution, sub-cell walls beat staircase walls, and the figures exist."""
    cv = {r["name"]: r for r in _load("convergence")["runs"]}
    for name, r in cv.items():
        if name.startswith("grid_"):
            assert r["summary"]["rel_err_lattice"] <= lattice_tolerance(r["summary"]), name
    # physically designed grating: efficiency rises towards 2/pi with resolution
    gs = [cv[f"sellmeier_cpw{c}"]["summary"]["g_end"] for c in (10, 20, 40)]
    assert gs[0] < gs[1] < gs[2] <= 2 / np.pi * 1.01
    wl = {r["name"]: r for r in _load("walls")["runs"]}
    for c in (10, 20, 40):
        e = {}
        for kind in ("subcell", "staircase"):
            sm = wl[f"cpw{c}_{kind}"]["summary"]
            e[kind] = abs(sm["g_forward_edges"] / sm["g_square_wave_svea"] - 1)
            # the solver integrates exactly these edge signs
            assert sm["rel_err_lattice"] <= lattice_tolerance(sm), (c, kind)
        # sub-cell walls: O(M^-2) sampling error only; staircase: first-order duty rounding (D = 0.1)
        assert e["subcell"] < 1e-3, (c, e)
        assert e["staircase"] > 3 * e["subcell"], (c, e)
    figs = sorted(p.name for p in (TUT_DIR / "figures").glob("*.png"))
    for f in (
        "01_setup_schematic.png",
        "02_mesh_domain_walls.png",
        "03_sh_growth_unpoled_qpm_pm.png",
        "04_tuning_curves.png",
        "05_duty_cycle_and_orders.png",
        "06_convergence.png",
    ):
        assert f in figs
        assert (TUT_DIR / "figures" / f).stat().st_size > 20_000
