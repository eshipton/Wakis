"""Tests for Tutorial 3.13: Kerr optical bistability in a photonic-crystal microcavity.

1. Coupled-mode theory (milliseconds): the steady-state cubic, its turning points, the sqrt(3) threshold and the
   time-domain CMT reproduce the closed forms, and mutated formulas fail.
2. Live FIT (seconds): the Kerr frequency shift of the cavity predicted by first-order perturbation theory from the
   FIT mode profile agrees with the shift FIT itself produces at a fixed stored energy, and the wrong perturbation
   factor fails.
3. Artifact layer: the committed Batch summary (``data/summary.json``) shows the hysteresis loop at
   ``delta = -3``, no loop at ``delta = -1``, ``P_0`` measured by FIT equal to the CMT prediction from the mode
   volume, grid and time-step convergence, and failing material mutations.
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
    / "03-13_phc_bistability"
)
DATA = TUT_DIR / "data"


@pytest.fixture(scope="module")
def sim():
    sys.path.insert(0, str(TUT_DIR))
    import phc_sim

    return phc_sim


@pytest.fixture(scope="module")
def summary():
    p = DATA / "summary.json"
    if not p.exists():
        pytest.skip("summary.json not committed")
    return json.loads(p.read_text())


# ---------------------------------------------------------------------------------------------------------
# 1. coupled-mode theory
# ---------------------------------------------------------------------------------------------------------
def test_cmt_turning_points_closed_form(sim):
    """
    For delta = -3 the turning points are p = (6 -+ sqrt(6)) / 3 and P_in = p (1 + (delta + p)^2); they
    are stationary points of P_in(p) and the cubic has three positive roots strictly between them.
    Mutation: the textbook-looking but wrong threshold p = -delta / 3 is not stationary.
    """
    th = sim.cmt_thresholds(-3.0)
    p_lo, p_hi = (6 - np.sqrt(6)) / 3, (6 + np.sqrt(6)) / 3
    assert th["p_out_lo"] == pytest.approx(p_lo, rel=1e-12)
    assert th["p_out_hi"] == pytest.approx(p_hi, rel=1e-12)

    def pin(p):
        return p * (1 + (-3 + p) ** 2)

    for p in (p_lo, p_hi):
        assert abs(pin(p + 1e-6) - pin(p - 1e-6)) / 2e-6 < 1e-6
    assert abs(pin(1.0 + 1e-6) - pin(1.0 - 1e-6)) / 2e-6 > 0.5  # mutation p = -delta/3 = 1
    mid = 0.5 * (th["P_in_up"] + th["P_in_down"])
    assert len(sim.cmt_steady(mid, -3.0)[0]) == 3
    assert len(sim.cmt_steady(1.05 * th["P_in_up"], -3.0)[0]) == 1
    assert len(sim.cmt_steady(0.95 * th["P_in_down"], -3.0)[0]) == 1


def test_cmt_sqrt3_threshold(sim):
    """Bistability exists for |delta| > sqrt(3) only (on the red side for positive n2); at |delta| = sqrt(3)
    the two turning points merge. Mutation: delta = -1.7 (just below) has no turning points."""
    assert sim.cmt_thresholds(-1.0) is None
    assert sim.cmt_thresholds(-1.7) is None
    assert sim.cmt_thresholds(+3.0) is None  # blue side, positive Kerr: monostable
    th = sim.cmt_thresholds(-np.sqrt(3) - 1e-6)
    assert th["P_in_up"] == pytest.approx(th["P_in_down"], rel=1e-2)
    assert th["P_in_up"] == pytest.approx(8 / (3 * np.sqrt(3)), rel=1e-2)  # P_in at the cusp


def test_cmt_dynamics_switching_delay_scales_as_rate_two_thirds(sim):
    """A swept bistable switch is a slow passage through a saddle-node bifurcation: the switching powers overshoot
    the steady turning points by an amount proportional to (sweep rate)^(2/3). Triangles of 500 and 2000 tau per
    half: offset ratio 4^(2/3) = 2.52 (within 5 %), and the rate -> 0 extrapolation hits the steady thresholds
    within 0.5 %. Low-power transmission is the Lorentzian 1 / (1 + delta^2). Mutation: Kerr sign flipped on the
    red side gives no jump at all."""
    tau, P0, delta = 1.0, 1.0, -3.0
    th = sim.cmt_thresholds(delta)
    off = {}
    for t_ramp in (500.0, 2000.0):
        t = np.linspace(0, 2 * t_ramp, int(200 * t_ramp) + 1)
        pin = 7.0 * np.where(t < t_ramp, t / t_ramp, 2 - t / t_ramp)
        pout = sim.cmt_dynamics(t, pin, tau, delta, P0, n_sub=1)
        dp = np.gradient(pout, t)
        up = t < t_ramp
        off[t_ramp] = (
            pin[up][np.argmax(dp[up])] - th["P_in_up"],
            th["P_in_down"] - pin[~up][np.argmin(dp[~up])],
        )
    for k in (0, 1):
        ratio = off[500.0][k] / off[2000.0][k]
        assert ratio == pytest.approx(4 ** (2 / 3), rel=0.05)
        extrap = off[2000.0][k] - (off[500.0][k] - off[2000.0][k]) / (4 ** (2 / 3) - 1)
        assert abs(extrap) < 0.005 * th["P_in_up"]
    lo = up & (pin > 0.01) & (pin < 0.05)
    assert np.median(pout[lo] / pin[lo]) == pytest.approx(1 / (1 + delta**2), rel=0.02)
    mut = sim.cmt_dynamics(t, pin, tau, delta, P0, sign=-1.0, n_sub=1)
    assert np.max(np.abs(np.diff(mut))) < 0.01 * np.max(np.abs(np.diff(pout)))


# ---------------------------------------------------------------------------------------------------------
# 2. live FIT: the Kerr coefficient of a cavity mode
# ---------------------------------------------------------------------------------------------------------
def test_live_kerr_shift_matches_perturbation_theory(sim):
    """
    Uniform Kerr medium in a PEC box (TM_11, 15 cells per side): the FIT frequency shift per stored energy equals
    first-order perturbation theory (3/8 factor) within 0.3 %. Mutations: the factor without the 3/4 cycle average
    (1/2) and the "V_eff = physical volume" shortcut (factor (3/8) (4/3)^2, i.e. ignoring the (3/4)^2 standing-wave
    overlap) both miss by more than 20 %.
    """
    r = sim.uniform_box_kappa(n_cells=15)
    assert r["ratio"] == pytest.approx(1.0, abs=3e-3)
    assert r["rel_shift"] < 0  # positive chi3 red-shifts
    for bad in (0.5, 0.375 * (4 / 3) ** 2):
        assert abs(r["kappa_fit"] / (r["kappa_pred"] * bad / 0.375) - 1.0) > 0.2


def test_live_linear_rods_in_ieps_equal_octant_group(sim):
    """
    The linear rods are written into ``ieps`` with the octant edge rule ``eps = 1 + w (eps_Si - 1)`` instead of a
    ``chi3 = 0`` octant group (22 % faster per step). The two must give the same fields (relative 1e-10 after
    300 steps of a CW source). Mutation: the node fill taken from one cell instead of the 4-cell mean differs
    by more than 1e-3.
    """
    from wakis.nonlinear import KerrMaterial

    case = sim.Case(cells_per_a=8, nx_half=4, n_rows=3, n_barrier=1, rd_over_a=0.3)
    rods = [r[:3] + (False,) for r in sim.rods(case)]

    def run(mode):
        solver, geo = sim.build(case, [] if mode != "ieps" else rods)
        x, y = geo["x"], geo["y"]
        fl, _ = sim.cell_fill(x, y, rods)
        if mode == "group":
            ii, jj = np.nonzero(fl > 0)
            solver.add_nonlinear_cells(KerrMaterial(eps_inf=sim.EPS_SI, chi3=0.0, coupling="octant"),
                                       (ii + x.size * jj).astype(np.int64), fill=fl[ii, jj])
        elif mode == "mutant":
            w = np.zeros((x.size, y.size))
            w[:-1, :-1] = fl
            for k in range(solver.Nz):
                solver.ieps[:, :, k, "z"] = 1.0 / (sim.EPS0 * (1.0 + w * (sim.EPS_SI - 1.0)))
            solver.update_tensors("ieps")
        prof = sim.source_profile(geo)
        vw = sim.Views(solver, sim.src_index(case, geo), prof)
        f = 0.36 * sim.C0 / sim.A_M
        for n in range(300):
            vw.set_source(np.sin(2 * np.pi * f * (n + 0.5) * solver.dt))
            solver.one_step()
        return np.array(vw.ez())

    a, b, m = run("ieps"), run("group"), run("mutant")
    assert np.max(np.abs(a - b)) < 1e-10 * np.max(np.abs(b))
    assert np.max(np.abs(m - b)) > 1e-3 * np.max(np.abs(b))


# ---------------------------------------------------------------------------------------------------------
# 3. artifact layer (committed Batch summary)
# ---------------------------------------------------------------------------------------------------------
LOOP_RUNS = ("cpw10", "cpw15", "main", "dt_half")


def test_kerr_coefficient_from_ringdown_matches_mode_volume(summary):
    """kappa from the FIT ring-down slope equals the mode-volume prediction within 3 % at every resolution, and the
    intercept is the linear omega_0 within 1e-4. Mutations of the prediction (factor 1/2, no (3/4)^2 overlap) miss
    by more than 20 % (ideal misses 25 % and 44 %), far outside the 3 % band."""
    for n in LOOP_RUNS:
        rd = summary[n]["ringdown"]
        assert rd["kappa_over_pred"] == pytest.approx(1.0, abs=0.03), n
        assert abs(rd["omega0_fit_over_lin"] - 1.0) < 1e-4, n
        for bad in (0.5 / 0.375, (4 / 3) ** 2):
            assert abs(rd["kappa_over_pred"] / bad - 1.0) > 0.2


def test_hysteresis_loop_matches_cmt_without_fitting(summary):
    """delta = -3: FIT jumps (largest change of P_out in one tau > 0.3 of its maximum) and the loop is open
    (> 0.4 of max P_out); the no-fit time-domain CMT predicts the switching powers (first crossing of the
    mid-branch level) within 8 % and the trajectory
    within 8 % rms; the P0 fitted to the FIT trajectory is within 10 % of the mode-volume prediction. Mutation:
    the wrong perturbation factors (1/2, or no (3/4)^2 overlap) would put the fitted P0 more than 20 % off."""
    for n in LOOP_RUNS:
        s = summary[n]
        assert s["jump_per_tau"] > 0.3 and s["loop_open_max"] > 0.4, n
        for k in ("P_in_up", "P_in_down"):
            assert s["fit_cross"][k] == pytest.approx(s["cmt_cross"][k], rel=0.08), (n, k)
        assert s["rms_pred_over_max"] < 0.08, n
        assert s["P0_fit_over_pred"] == pytest.approx(1.0, abs=0.10), n
        for bad in (0.375 / 0.5, 9 / 16):
            assert abs(s["P0_fit_over_pred"] / bad - 1.0) > 0.2, n


def test_convergence_grid_and_time_step(summary):
    """Halving dt changes P0_fit by < 2 % and kappa_rd by < 0.5 %; the grid moves P0_fit by < 5 % between 16 and
    23 cells per wavelength; f0 and Q drift with the grid (the reason every run extracts its own)."""
    a, b = summary["cpw10"], summary["dt_half"]
    assert b["P0_fit_over_pred"] == pytest.approx(a["P0_fit_over_pred"], rel=0.02)
    assert b["ringdown"]["kappa_over_pred"] == pytest.approx(a["ringdown"]["kappa_over_pred"], rel=0.005)
    m, c15 = summary["main"], summary["cpw15"]
    assert m["P0_fit_over_pred"] == pytest.approx(c15["P0_fit_over_pred"], rel=0.05)
    assert m["cpw_si"] > 20 and c15["cpw_si"] > 15


def test_below_sqrt3_and_mutations(summary):
    """delta = -1: no jump (< 0.2) in FIT and CMT. chi3 = 0: Lorentzian transmission 1/(1 + delta^2) within 3 %, no
    jump, and the physical CMT misses it (rms > 0.5). n2 -> -n2 at delta = -3: no jump, physical CMT misses
    (rms > 0.5), own-sign CMT fits (< 3 %). n2 < 0 at delta = +3: the loop returns (jump > 0.3)."""
    d1 = summary["delta_m1"]
    assert d1["jump_per_tau"] < 0.2 and d1["cmt_jump_per_tau"] < 0.2
    z = summary["mut_chi3_zero"]
    assert z["T_low"] == pytest.approx(z["T_lorentz"], rel=0.03)
    assert z["jump_per_tau"] < 0.1 and z["rms_pred_over_max"] > 0.5
    ms = summary["mut_n2_sign"]
    assert ms["jump_per_tau"] < 0.1 and ms["rms_pred_over_max"] > 0.5 and ms["rms_run_sign_over_max"] < 0.03
    assert summary["mut_n2_sign_blue"]["jump_per_tau"] > 0.3


def test_mirror_symmetry_and_sweep_rate_law(summary):
    """n2 < 0 at delta = +3 switches at the same input powers as n2 > 0 at delta = -3 (CMT: exact mirror) within 5 %.
    Sweep 3x slower (90 tau per half): the up-switch overshoot over the steady turning point shrinks by the
    saddle-node factor 3^(2/3) = 2.08 within 15 %, and by the time-domain CMT factor within 10 %. Mutation: a linear
    (rate^1) law would predict a factor 3, outside the band."""
    red, blue = summary["cpw10"], summary["mut_n2_sign_blue"]
    for k in ("P_in_up", "P_in_down"):
        assert blue["fit_cross"][k] == pytest.approx(red["fit_cross"][k], rel=0.05), k
    r = red["P0_fit_over_pred"]
    up = red["steady_thresholds"]["P_in_up"]
    fit = {n: summary[n]["fit_cross"]["P_in_up"] / r - up for n in ("cpw10", "slow")}
    cmt = {n: summary[n]["cmt_cross"]["P_in_up"] - up for n in ("cpw10", "slow")}
    ratio = fit["cpw10"] / fit["slow"]
    assert ratio == pytest.approx(3 ** (2 / 3), rel=0.15)
    assert ratio == pytest.approx(cmt["cpw10"] / cmt["slow"], rel=0.10)
    assert abs(ratio / 3.0 - 1.0) > 0.15
