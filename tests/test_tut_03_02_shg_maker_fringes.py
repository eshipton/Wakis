"""Tests for Tutorial 3.2: second-harmonic generation and Maker fringes in x-cut LiNbO3.

Every check has a mutation that makes it fail (stated in each docstring). Tolerances: the lattice law has no
discretisation error, so simulation-vs-lattice gates are set by the lock-in window floor measured in
``studies/chi2-maker`` (1e-4 for a 6-period rectangular window; gated at 5e-3 as in test_141); continuum gates
use the measured O(h^2) grid error of the phase mismatch.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-02_shg_maker_fringes"
)


def _sm():
    spec = importlib.util.spec_from_file_location("tut32_shg_maker", TUT_DIR / "shg_maker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _summary():
    return json.loads((TUT_DIR / "data" / "summary.json").read_text())


def test_deff_rotation_matches_closed_form_and_transpose_mutant_fails():
    """
    ``rotate_chi2`` + ``d_eff_m_per_V`` of the rotated x-cut LiNbO3 plate equal the closed forms
    ``d_par = d33 c^3 + 3 d31 c s^2`` and ``d_cross = (d33 - 2 d31) s c^2 + d31 s^3`` (1e-12 relative).
    Mutation: rotating with ``R^T`` instead of ``R`` misses by more than 1 pm/V.
    """
    from wakis.chi2 import kleinman_defect, rotate_chi2

    sm = _sm()
    chi_c = sm.linbo3_chi2_crystal_m_per_V()
    assert kleinman_defect(chi_c) < 1e-14
    scale = 1e-12 * sm.D33_PM_PER_V
    misses = []
    for phi in np.deg2rad([-150.0, -70.0, -30.0, 0.0, 25.0, 80.0, 135.0]):
        got = np.array(sm.d_eff_from_tensor_m_per_V(phi))
        ref = np.array(sm.d_eff_closed_form_m_per_V(phi))
        assert np.max(np.abs(got - ref)) <= 1e-12 * scale
        mut = np.array(sm.d_eff_from_tensor_m_per_V(phi, transpose_mutant=True))
        misses.append(np.max(np.abs(mut - ref)))
    assert min(misses) > 1e-12  # the R^T mutant misses by > 1 pm/V at every angle
    # c axis along x: the x-polarised pump drives only chi'_xxx = 2 d33 (edge stencil is exact)
    chi_g = rotate_chi2(chi_c, sm.xcut_rotation(0.0))
    assert np.isclose(chi_g[0, 0, 0], 2.0 * scale, rtol=1e-14)
    assert np.all(np.abs(chi_g[1:, 0, 0]) <= 1e-14 * scale)


def test_live_maker_fringes_match_lattice_not_continuum():
    """
    20 cpw live run (seconds): |a2| near z = Lc within 5e-3 of the lattice Green sum, fringe period (minima near
    2 Lc and 4 Lc) within 1 % of 2 Lc^lat and more than 5 % away from the continuum 2 Lc (measured -28 %).
    Mutations: the factor-2 slip ``chi2 = d`` in the theory (prediction halved) and in the simulation
    (``Chi2Material`` given d33 instead of 2 d33) both miss the lattice law by more than 40 %.
    """
    sm = _sm()
    res = sm.run_maker(cpw=20)
    met = res["metrics"]
    print({k: v for k, v in met.items() if not isinstance(v, list)})
    assert met["a1_ripple"] < 1e-3
    assert met["rel_err_lattice_near_lc"] <= 5e-3
    assert abs(met["period_rel_err_vs_2lc_lattice"]) <= 1e-2
    assert abs(met["period_rel_err_vs_2lc_continuum"]) >= 5e-2
    assert met["rel_err_mutant_half_chi2_near_lc"] >= 0.4

    d33 = 1e-12 * sm.D33_PM_PER_V
    bad = sm.run_maker(cpw=20, chi2_eff_m_per_V=d33, n_lc=1.3)
    m, _, a1, a2 = sm.profile_arrays(bad)
    pred = sm.predictions(bad, m, a1, chi2_eff_m_per_V=2.0 * d33)["lattice"]
    near = np.abs((m + 0.5) * bad["lattice"]["dz"] - bad["lattice"]["lc"]) <= 2 * bad["lattice"]["dz"]
    assert np.max(np.abs(np.abs(a2[near]) - pred[near]) / pred[near]) >= 0.4


def test_live_sh_power_is_quadratic_in_pump():
    """
    Undepleted regime: P2 ~ P1^2 at z = Lc over a factor 100 in pump power, slope 2 within 2e-3.
    Mutation: a slope-1 law (or any non-quadratic coupling) fails the 2e-3 gate.
    """
    sm = _sm()
    p1, p2 = [], []
    for e in (5e6, 5e7, 5e7 / np.sqrt(10.0)):
        r = sm.run_maker(cpw=20, e_drive_V_per_m=e, n_lc=1.3)
        p1.append(r["metrics"]["a1_abs_mean_V_per_m"] ** 2)
        p2.append(r["metrics"]["a2_abs_at_lc_V_per_m"] ** 2)
    slope = sm.power_law_slope(p1, p2)
    assert abs(slope - 2.0) <= 2e-3, slope
    assert abs(sm.power_law_slope(p1, p1) - 2.0) > 0.5  # the gate rejects a linear law


def test_batch_convergence_lattice_floor_and_continuum_order():
    """
    Batch sweep (data/summary.json, job tut32-shg-*): at every cpw in 20..160 the simulation matches the
    lattice law (<= 5e-3 near Lc, period vs 2 Lc^lat <= 1e-3); the period vs 2 Lc^cont error falls with observed
    order in [1.8, 2.2]; pump slope 2 within 2e-3; octant (full x-cut tensor) vs edge within 1e-3; the study
    baseline reproduces (lattice <= 5e-3, SVEA control >= 1.5e-2).
    Mutation: a continuum gate (period vs 2 Lc^cont <= 1e-2) fails below 160 cpw.
    """
    s = _summary()
    conv = s["convergence"]
    cpw = np.array([r["cpw"] for r in conv], float)
    for r in conv:
        assert r["rel_err_lattice_near_lc"] <= 5e-3, r["cpw"]
        assert abs(r["period_rel_err_vs_2lc_lattice"]) <= 1e-3, r["cpw"]
    err_c = np.array([abs(r["period_rel_err_vs_2lc_continuum"]) for r in conv])
    order = -np.polyfit(np.log(cpw), np.log(err_c), 1)[0]
    assert 1.8 <= order <= 2.2, order
    assert np.all(np.diff(err_c) < 0)
    assert np.sum(err_c > 1e-2) >= 3
    assert abs(s["pump_slope_P2_vs_P1"] - 2.0) <= 2e-3
    assert s["octant_vs_edge_a2_max_rel_diff"] <= 1e-3
    assert s["study_baseline"]["rel_err_lc_lattice"] <= 5e-3
    assert s["study_baseline"]["rel_err_lc_svea"] >= 1.5e-2


def test_analytic_lattice_coherence_length_converges_second_order():
    """
    Lattice vs continuum coherence length (no simulation): observed order between cpw 80 and 160 in [1.9, 2.1].
    Mutation: using the continuum k for both sides gives zero difference (the gate needs > 1e-3 at 80 cpw).
    """
    sm = _sm()
    con = sm.wavenumbers(None)["lc"]
    e80 = abs(sm.wavenumbers(80)["lc"] / con - 1.0)
    e160 = abs(sm.wavenumbers(160)["lc"] / con - 1.0)
    assert e80 > 1e-3
    assert 1.9 <= np.log2(e80 / e160) <= 2.1


@pytest.mark.parametrize(
    "name",
    [
        "01_setup_schematic.png",
        "02_mesh.png",
        "03_field_snapshot.png",
        "04_maker_fringes.png",
        "05_pump_scaling.png",
        "06_convergence.png",
        "07_deff_rotation.png",
        "08_pump_depletion.png",
    ],
)
def test_figures_committed(name):
    """Every tutorial figure exists and is not empty."""
    assert (TUT_DIR / "figures" / name).stat().st_size > 20_000


def test_notebook_paired_and_executed():
    """The .ipynb is paired with the .py and carries executed outputs."""
    nb = json.loads((TUT_DIR / "shg_maker_fringes.ipynb").read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c.get("execution_count") for c in code)
    assert any(c.get("outputs") for c in code)
