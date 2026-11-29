# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Slow end-to-end verification of the Wakis Cartesian RF benchmark arms
(`SphereCartesianArm` and `WaveguideCartesianArm`) through `run_task`.

A single module-scoped fixture runs all required simulations once in a
`ProcessPoolExecutor` (`spawn`, at most 6 workers) with `timing_valid=False`.
Tests A1-A9 verify physical convergence, staircase vs conformal accuracy,
empty-box scattered-field floor, DFT window decay floor, waveguide port return
loss, power balance, and record/preflight invariants.
"""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from wakis.benchmarks.rf.cases import get_rf_case
from wakis.benchmarks.rf.runner import run_task


def _run_fixture_item(spec):
    """Worker entry point for running one simulation specification."""
    key, case_name, arm_name, rung, kwargs = spec
    rec = run_task(
        case_name,
        arm_name,
        rung,
        repeat=0,
        timing_valid=False,
        **kwargs,
    )
    return key, rec


@pytest.fixture(scope="module")
def arm_records():
    """Run all A1-A9 simulation tasks once in a spawn process pool."""
    specs = [
        ("sphere_conf_r0", "sphere-rcs", "wakis-cart-conformal", 0, {}),
        ("sphere_conf_r1", "sphere-rcs", "wakis-cart-conformal", 1, {}),
        ("sphere_conf_r2", "sphere-rcs", "wakis-cart-conformal", 2, {}),
        ("sphere_stair_r1", "sphere-rcs", "wakis-cart-staircase", 1, {}),
        (
            "sphere_empty_r0",
            "sphere-rcs",
            "wakis-cart-conformal",
            0,
            {"empty": True},
        ),
        (
            "sphere_conf_r0_1e8",
            "sphere-rcs",
            "wakis-cart-conformal",
            0,
            {"energy_decay": 1e-8},
        ),
        ("empty_wg_r1", "wr90-empty", "wakis-cart-conformal", 1, {}),
        ("slab_conf_r0", "wr90-slab", "wakis-cart-conformal", 0, {}),
        ("slab_conf_r1", "wr90-slab", "wakis-cart-conformal", 1, {}),
        ("slab_conf_r2", "wr90-slab", "wakis-cart-conformal", 2, {}),
        (
            "slab_conf_r0_1e8",
            "wr90-slab",
            "wakis-cart-conformal",
            0,
            {"energy_decay": 1e-8},
        ),
        ("post_conf_r0", "wr90-post", "wakis-cart-conformal", 0, {}),
        ("post_conf_r1", "wr90-post", "wakis-cart-conformal", 1, {}),
        ("post_stair_r1", "wr90-post", "wakis-cart-staircase", 1, {}),
    ]
    n_workers = min(6, max(1, int(os.environ.get("RFBENCH_TEST_WORKERS", "2"))))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=ctx, max_tasks_per_child=1
    ) as pool:
        results = dict(pool.map(_run_fixture_item, specs))
    return results


@pytest.mark.slow
def test_a1_sphere_rcs_conformal_convergence(arm_records):
    """
    A1: sphere-rcs, conformal, q in {6, 8, 11}:
    error(11) < error(6) / 1.3 and error(11) <= 1.0 dB.
    """
    e6 = float(arm_records["sphere_conf_r0"]["metrics"]["error"])
    e8 = float(arm_records["sphere_conf_r1"]["metrics"]["error"])
    e11 = float(arm_records["sphere_conf_r2"]["metrics"]["error"])
    ratio = e6 / e11
    print(
        f"A1 sphere-rcs conformal: err(q=6)={e6:.4f} dB, err(q=8)={e8:.4f} dB, "
        f"err(q=11)={e11:.4f} dB, ratio={ratio:.4f}"
    )
    assert e11 < e6 / 1.3, (e6, e8, e11, ratio)
    assert e11 <= 1.0, e11


@pytest.mark.slow
def test_a2_sphere_rcs_staircase_vs_conformal(arm_records):
    """
    A2: sphere-rcs staircase at q = 8 has a larger error than conformal at q = 8.
    """
    e_conf = float(arm_records["sphere_conf_r1"]["metrics"]["error"])
    e_stair = float(arm_records["sphere_stair_r1"]["metrics"]["error"])
    print(f"A2 sphere-rcs q=8: conformal={e_conf:.4f} dB, staircase={e_stair:.4f} dB")
    assert e_stair > e_conf, (e_stair, e_conf)


@pytest.mark.slow
def test_a3_sphere_rcs_empty_control(arm_records):
    """
    A3: sphere-rcs control, q = 6, empty=True: max rcs <= 1e-4 times the
    minimum reference RCS in the band.
    """
    rec = arm_records["sphere_empty_r0"]
    rcs_empty = np.asarray(rec["metrics"]["spectra"]["rcs_m2"], dtype=float)
    rcs_ref = get_rf_case("sphere-rcs").reference_values()["rcs_m2"]
    max_empty = float(np.max(rcs_empty))
    bound = float(1e-4 * np.min(rcs_ref))
    print(
        f"A3 empty sphere control: max_rcs={max_empty:.3e} m^2 <= bound={bound:.3e} m^2"
    )
    assert max_empty <= bound, (max_empty, bound)


@pytest.mark.slow
def test_a4_sphere_rcs_window_floor(arm_records):
    """
    A4: sphere-rcs window floor at q = 6: energy_decay 1e-6 vs 1e-8 changes
    the error by <= 0.05 dB.
    """
    e_1e6 = float(arm_records["sphere_conf_r0"]["metrics"]["error"])
    e_1e8 = float(arm_records["sphere_conf_r0_1e8"]["metrics"]["error"])
    diff = abs(e_1e6 - e_1e8)
    print(
        f"A4 sphere window floor q=6: err(1e-6)={e_1e6:.5f} dB, "
        f"err(1e-8)={e_1e8:.5f} dB, diff={diff:.5f} dB"
    )
    assert diff <= 0.05, (e_1e6, e_1e8, diff)


@pytest.mark.slow
def test_a5_wr90_empty_control(arm_records):
    """
    A5: wr90-empty at q = 20: error <= 0.05 and max |S11| <= 0.01.
    """
    rec = arm_records["empty_wg_r1"]
    err = float(rec["metrics"]["error"])
    sp = rec["metrics"]["spectra"]
    s11 = np.asarray(sp["s11_real"]) + 1j * np.asarray(sp["s11_imag"])
    max_s11 = float(np.max(np.abs(s11)))
    print(f"A5 wr90-empty q=20: error={err:.5f}, max|S11|={max_s11:.5f}")
    assert err <= 0.05, err
    assert max_s11 <= 0.01, max_s11


@pytest.mark.slow
def test_a6_wr90_slab_convergence(arm_records):
    """
    A6: wr90-slab, q in {13, 20, 31}: error(31) < error(13) / 2 and
    error(31) <= 0.05.
    """
    e13 = float(arm_records["slab_conf_r0"]["metrics"]["error"])
    e20 = float(arm_records["slab_conf_r1"]["metrics"]["error"])
    e31 = float(arm_records["slab_conf_r2"]["metrics"]["error"])
    ratio = e13 / e31
    print(
        f"A6 wr90-slab: err(q=13)={e13:.5f}, err(q=20)={e20:.5f}, "
        f"err(q=31)={e31:.5f}, ratio={ratio:.4f}"
    )
    assert e31 < e13 / 2.0, (e13, e20, e31, ratio)
    assert e31 <= 0.05, e31


@pytest.mark.slow
def test_a7_wr90_post_convergence_and_power_balance(arm_records):
    """
    A7: wr90-post: conformal error(20) < error(13); staircase error(20) >
    conformal error(20); power_balance_max <= 0.05 at q = 20.
    """
    e13_conf = float(arm_records["post_conf_r0"]["metrics"]["error"])
    e20_conf = float(arm_records["post_conf_r1"]["metrics"]["error"])
    e20_stair = float(arm_records["post_stair_r1"]["metrics"]["error"])
    pwr_20 = float(
        arm_records["post_conf_r1"]["metrics"]["diagnostics"]["power_balance_max"]
    )
    print(
        f"A7 wr90-post: conf(13)={e13_conf:.5f}, conf(20)={e20_conf:.5f}, "
        f"stair(20)={e20_stair:.5f}, pwr_balance(20)={pwr_20:.5f}"
    )
    assert e20_conf < e13_conf, (e13_conf, e20_conf)
    assert e20_stair > e20_conf, (e20_stair, e20_conf)
    assert pwr_20 <= 0.05, pwr_20


@pytest.mark.slow
def test_a8_wr90_slab_window_floor(arm_records):
    """
    A8: wr90-slab window floor at q = 13: decay 1e-6 vs 1e-8 changes the error
    by <= 0.005.
    """
    e_1e6 = float(arm_records["slab_conf_r0"]["metrics"]["error"])
    e_1e8 = float(arm_records["slab_conf_r0_1e8"]["metrics"]["error"])
    diff = abs(e_1e6 - e_1e8)
    print(
        f"A8 wr90-slab window floor q=13: err(1e-6)={e_1e6:.6f}, "
        f"err(1e-8)={e_1e8:.6f}, diff={diff:.6f}"
    )
    assert diff <= 0.005, (e_1e6, e_1e8, diff)


@pytest.mark.slow
def test_a9_record_and_cost_invariants(arm_records):
    """
    A9: Every record has the required cost keys of section 8.2, total_s > 0,
    cells == product(preflight['cells']), gate_pass == (error <= gate),
    synthetic is False, and preflight estimate present.
    """
    required_cost_keys = {
        "setup_s",
        "solve_s",
        "post_s",
        "total_s",
        "cells",
        "unknowns",
        "steps",
        "dt_s",
        "peak_rss_bytes",
        "baseline_rss_bytes",
        "n_solves",
        "backend",
        "threads",
        "info",
    }
    for key, rec in arm_records.items():
        if key == "sphere_empty_r0":
            continue
        assert "error" not in rec, (key, rec.get("error"))
        cost = rec["cost"]
        assert required_cost_keys.issubset(cost.keys()), (
            key,
            required_cost_keys - set(cost.keys()),
        )
        assert float(cost["total_s"]) > 0.0, (key, cost["total_s"])
        pf = rec["preflight"]
        assert "host_bytes" in pf and "fits" in pf, (key, pf)
        planned_cells = int(np.prod(pf["cells"]))
        assert int(cost["cells"]) == planned_cells, (
            key,
            cost["cells"],
            planned_cells,
        )
        assert int(cost["unknowns"]) == 3 * planned_cells
        m = rec["metrics"]
        assert bool(m["gate_pass"]) == bool(float(m["error"]) <= float(m["gate"])), (
            key,
            m["error"],
            m["gate"],
            m["gate_pass"],
        )
        assert rec["synthetic"] is False, key
    print(
        f"A9 verified cost and preflight invariants on {len(arm_records) - 1} records."
    )
