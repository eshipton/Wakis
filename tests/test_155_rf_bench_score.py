# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Verification of `wakis.benchmarks.rf` cases, metrics, scoring, external solver
protocol, privacy/preflight/import boundaries, and batch planning.

Tests H1-H9 and T-S1 through T-S8. All test doubles are defined in this file,
produce ``"synthetic": true`` records with deterministic synthetic times
``t = 1e-6 * q**4``, and every test prints the values it asserts on.
"""

import ast
import getpass
import json
import math
import os
import random
import socket
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wakis.analytic.pec_sphere import pec_sphere_rcs_m2
from wakis.analytic.rect_waveguide import (
    te10_slab_s_params,
)
from wakis.benchmarks.rf import metrics as rf_metrics
from wakis.benchmarks.rf.cases import (
    SCORED,
    SUITE_VERSION,
    get_rf_case,
    list_rf_cases,
)
from wakis.benchmarks.rf.external import ExternalArm
from wakis.benchmarks.rf.metrics import (
    deembed_s,
    rcs_error_db,
    s_error_abs,
)
from wakis.benchmarks.rf.runner import preflight_task, run_task
from wakis.benchmarks.rf.score import (
    certified_rung,
    compare_scores,
    dumps,
    interp_to_target,
    make_reference,
    pinned_times,
    score_records,
    suite_score,
    time_to_accuracy,
)
from wakis.benchmarks.runner import Arm
from wakis.sparameters import read_touchstone, write_touchstone
from wakis.templates.formulas import te10_beta


def _synthetic_record(
    case_name,
    arm_name,
    rung,
    q,
    error,
    gate,
    repeat=0,
    time_scale=1.0,
    machine_type="n2-standard-4",
    cpu="Intel Xeon",
    synthetic=True,
    timing_valid=True,
):
    """Build a synthetic rfbench-record/1 dictionary with t = time_scale * 1e-6 * q**4."""
    jitter = math.exp(0.01 * repeat) if repeat != 0 else 1.0
    t_total = float(time_scale * 1e-6 * (float(q) ** 4) * jitter)
    return {
        "schema": "rfbench-record/1",
        "suite_version": SUITE_VERSION,
        "case": case_name,
        "arm": arm_name,
        "rung": int(rung),
        "resolution": int(q),
        "repeat": int(repeat),
        "metrics": {
            "metric": "s_max_abs" if case_name != "sphere-rcs" else "rcs_max_abs_db",
            "error": float(error),
            "error_unit": "dB" if case_name == "sphere-rcs" else "abs",
            "gate": float(gate),
            "gate_pass": bool(np.isfinite(error) and error <= gate),
        },
        "cost": {
            "setup_s": 0.2 * t_total,
            "solve_s": 0.7 * t_total,
            "post_s": 0.1 * t_total,
            "total_s": t_total,
            "cells": int(q**3),
            "unknowns": int(3 * q**3),
            "steps": int(10 * q),
            "dt_s": 1e-12,
            "peak_rss_bytes": 1024 * 1024,
            "baseline_rss_bytes": 512 * 1024,
            "n_solves": 1,
            "backend": "cpu",
            "threads": 1,
            "info": {},
        },
        "machine": {"machine_type": machine_type, "cpu": cpu},
        "commit": "test",
        "preflight": {"fits": True, "problems": []},
        "synthetic": bool(synthetic),
        "timing_valid": bool(timing_valid),
        "import_s": 0.01,
        "wall_s": t_total + 0.01,
    }


def _synthetic_ladder(
    arm_name,
    time_scale=1.0,
    err_scale=1.0,
    n_repeats=3,
    synthetic=True,
    timing_valid=True,
    machine_type="n2-standard-4",
    cpu="Intel Xeon",
):
    """Build synthetic ladder records across SCORED cases."""
    recs = []
    for c_name in SCORED:
        c_obj = get_rf_case(c_name)
        for r_idx, q in enumerate(c_obj.ladder):
            # Error decreases as (q_0 / q)^2 from 2 * gate so ladder brackets the gate
            q0 = float(c_obj.ladder[0])
            err = float(err_scale * 2.0 * c_obj.gate * (q0 / float(q)) ** 2)
            for rep in range(n_repeats):
                recs.append(
                    _synthetic_record(
                        c_name,
                        arm_name,
                        r_idx,
                        q,
                        err,
                        c_obj.gate,
                        repeat=rep,
                        time_scale=time_scale,
                        machine_type=machine_type,
                        cpu=cpu,
                        synthetic=synthetic,
                        timing_valid=timing_valid,
                    )
                )
    return recs


def test_h1_registry_and_reference_uncertainties():
    """
    H1: 3 active, 1 control, 4 staged; staged cases raise ValueError('staged');
    to_dict() round-trips through JSON; reference_uncertainty() <= gate / 100.
    """
    active = list_rf_cases(status="active")
    control = list_rf_cases(status="control")
    staged = list_rf_cases(status="staged")
    print(f"H1 registry: active={active}, control={control}, staged={staged}")
    assert len(active) == 3 and set(active) == set(SCORED)
    assert control == ["wr90-empty"]
    assert len(staged) == 4 and set(staged) == {
        "microstrip-line",
        "hairpin-filter",
        "patch-antenna",
        "patch-thin-substrate",
    }

    for s_name in staged:
        sc = get_rf_case(s_name)
        assert sc.geometry is None
        with pytest.raises(ValueError, match="staged"):
            sc.evaluate({})
        with pytest.raises(ValueError, match="staged"):
            sc.reference_values()
        with pytest.raises(ValueError, match="staged"):
            preflight_task(sc, "wakis-cart-conformal", 0)
        with pytest.raises(ValueError, match="staged"):
            run_task(sc, "wakis-cart-conformal", 0)

    for c_name in active + control:
        c = get_rf_case(c_name)
        d = c.to_dict()
        assert json.loads(json.dumps(d)) == d
        unc = c.reference_uncertainty()
        ratio = unc / c.gate
        print(
            f"H1 {c_name}: uncertainty={unc:.3e}, gate={c.gate}, unc/gate={ratio:.3e}"
        )
        assert unc <= c.gate / 100.0, (c_name, unc, c.gate)


def test_h2_evaluate_reference_nan_shape_and_gate_boundary():
    """
    H2: Reference as result gives error <= 1e-12 and passes; NaN gives inf and
    fails; wrong shape raises ValueError; error == gate passes and
    gate * (1 + 1e-9) fails.
    """
    for c_name in list_rf_cases(status="active") + list_rf_cases(status="control"):
        c = get_rf_case(c_name)
        ref = c.reference_values()
        ev = c.evaluate(ref)
        print(f"H2 {c_name} self-eval: error={ev['error']:.3e}, pass={ev['gate_pass']}")
        assert ev["error"] <= 1e-12
        assert ev["gate_pass"] is True

        # NaN handling
        bad = {k: v.copy() for k, v in ref.items()}
        first_key = next(iter(bad))
        bad[first_key][0] = np.nan
        ev_nan = c.evaluate(bad)
        assert np.isinf(ev_nan["error"]) and ev_nan["gate_pass"] is False

        # Wrong shape
        with pytest.raises(ValueError):
            c.evaluate({k: v[:-1] for k, v in ref.items()})

    # Boundary at gate and gate * (1 + 1e-9) on wr90-empty (where S11_ref == 0)
    empty = get_rf_case("wr90-empty")
    ref_empty = empty.reference_values()
    at_gate = {
        "s11": np.full_like(ref_empty["s11"], empty.gate),
        "s21": ref_empty["s21"].copy(),
    }
    above_gate = {
        "s11": np.full_like(ref_empty["s11"], empty.gate * (1.0 + 1e-9)),
        "s21": ref_empty["s21"].copy(),
    }
    ev_at = empty.evaluate(at_gate)
    ev_above = empty.evaluate(above_gate)
    print(
        f"H2 boundary: at_gate=({ev_at['error']:.9f}, {ev_at['gate_pass']}), "
        f"above_gate=({ev_above['error']:.9f}, {ev_above['gate_pass']})"
    )
    assert ev_at["gate_pass"] is True
    assert ev_above["gate_pass"] is False


def test_h3_metrics_rcs_farfield_and_deembedding():
    """
    H3: sigma * 2 gives 10 log10(2) dB; rcs_from_farfield of
    F = E_inc * sqrt(sigma / (4 pi)) returns sigma; deembed_s round-trips and
    maps empty guide between two plane pairs.
    """
    sigma = np.array([1.0e-3, 2.5e-3, 8.0e-3])
    expected_db = 10.0 * math.log10(2.0)
    err_db = rcs_error_db(2.0 * sigma, sigma)
    e_inc = np.array([1.0 + 0.5j, 2.0 - 1.0j, -0.7 + 1.3j])
    f_pat = e_inc * np.sqrt(sigma / (4.0 * np.pi))
    sigma_rec = rf_metrics.rcs_from_farfield(f_pat, e_inc)

    a_m = 22.86e-3
    freqs = np.linspace(8.2e9, 12.4e9, 43)
    beta = te10_beta(a_m, freqs)
    s11_a, s21_a = te10_slab_s_params(a_m, 2.5, 0.012, freqs, 0.015)
    s11_b, s21_b = deembed_s(s11_a, s21_a, beta, 0.003, -0.004)
    s11_rt, s21_rt = deembed_s(s11_b, s21_b, beta, -0.003, 0.004)
    rt_err = s_error_abs(s11_rt, s21_rt, s11_a, s21_a)

    # Empty guide mapped from L_ref = 0.015 m to L_ref = 0.020 m (port 1 moves -5 mm, port 2 moves +5 mm)
    e11_15, e21_15 = te10_slab_s_params(a_m, 1.0, 0.0, freqs, 0.015)
    e11_20, e21_20 = te10_slab_s_params(a_m, 1.0, 0.0, freqs, 0.020)
    de11, de21 = deembed_s(e11_15, e21_15, beta, -0.005, 0.005)
    empty_map_err = s_error_abs(de11, de21, e11_20, e21_20)
    print(
        f"H3 metrics: err_db={err_db:.6f} (expected {expected_db:.6f}), "
        f"farfield_err={np.max(np.abs(sigma_rec - sigma)):.3e}, "
        f"rt_err={rt_err:.3e}, empty_map_err={empty_map_err:.3e}"
    )
    assert abs(err_db - expected_db) <= 1e-12
    assert np.max(np.abs(sigma_rec - sigma)) <= 1e-15
    assert rt_err <= 1e-14
    assert empty_map_err <= 1e-14


def test_h4_wrong_solvers_fail_and_near_misses_pass():
    """
    H4: Sphere with radius 1.05 a fails and 1.005 a passes; slab and post
    conjugated fail while their |S| in dB is unchanged; reference planes
    shifted by 1.143e-3 m fail and by 5e-5 m pass.
    """
    sphere = get_rf_case("sphere-rcs")
    a_m = sphere.geometry["radius_m"]
    freqs_s = np.asarray(sphere.freqs_hz, dtype=float)
    ev_105 = sphere.evaluate({"rcs_m2": pec_sphere_rcs_m2(1.05 * a_m, freqs_s)})
    ev_1005 = sphere.evaluate({"rcs_m2": pec_sphere_rcs_m2(1.005 * a_m, freqs_s)})
    print(
        f"H4 sphere radius: 1.05a -> err={ev_105['error']:.4f} dB (pass={ev_105['gate_pass']}), "
        f"1.005a -> err={ev_1005['error']:.4f} dB (pass={ev_1005['gate_pass']})"
    )
    assert ev_105["gate_pass"] is False
    assert ev_1005["gate_pass"] is True

    for c_name in ("wr90-slab", "wr90-post"):
        c = get_rf_case(c_name)
        ref = c.reference_values()
        conj_res = {"s11": np.conj(ref["s11"]), "s21": np.conj(ref["s21"])}
        ev_conj = c.evaluate(conj_res)
        # Magnitude in dB difference is identically zero
        mag_db_diff = float(
            np.max(
                np.abs(20.0 * np.log10(np.abs(conj_res["s21"]) / np.abs(ref["s21"])))
            )
        )
        freqs_w = np.asarray(c.freqs_hz, dtype=float)
        beta = te10_beta(c.geometry["a_m"], freqs_w)
        s11_bad, s21_bad = deembed_s(ref["s11"], ref["s21"], beta, 1.143e-3, 1.143e-3)
        s11_ok, s21_ok = deembed_s(ref["s11"], ref["s21"], beta, 5e-5, 5e-5)
        ev_shift_bad = c.evaluate({"s11": s11_bad, "s21": s21_bad})
        ev_shift_ok = c.evaluate({"s11": s11_ok, "s21": s21_ok})
        print(
            f"H4 {c_name}: conj_err={ev_conj['error']:.4f} (pass={ev_conj['gate_pass']}, "
            f"mag_db_diff={mag_db_diff:.3e}), shift_1.143mm={ev_shift_bad['error']:.4f} "
            f"(pass={ev_shift_bad['gate_pass']}), shift_50um={ev_shift_ok['error']:.4f} "
            f"(pass={ev_shift_ok['gate_pass']})"
        )
        assert mag_db_diff <= 1e-15
        assert ev_conj["gate_pass"] is False
        assert ev_shift_bad["gate_pass"] is False
        assert ev_shift_ok["gate_pass"] is True


def test_h5_external_solver_protocol_and_touchstone_roundtrip(tmp_path):
    """
    H5: External path through fake_external_solver.py in a subprocess:
    --defect none reproduces truth to 1e-9 and passes; --defect conj fails gate;
    truth on wrong frequencies raises; failing tool gives error record and no
    score; random non-reciprocal 2-port and 3-port survive write -> tool -> read
    to 1e-10.
    """
    fake_script = str(
        Path(__file__).resolve().parent.parent
        / "studies"
        / "rf-bench"
        / "external"
        / "fake_external_solver.py"
    )
    slab = get_rf_case("wr90-slab")
    ref = slab.reference_values()
    freqs = np.asarray(slab.freqs_hz, dtype=float)
    s_mat = np.zeros((freqs.size, 2, 2), dtype=complex)
    s_mat[:, 0, 0] = ref["s11"]
    s_mat[:, 1, 0] = ref["s21"]
    s_mat[:, 0, 1] = ref["s21"]
    s_mat[:, 1, 1] = ref["s11"]
    truth_s2p = tmp_path / "truth.s2p"
    write_touchstone(str(truth_s2p), freqs, s_mat)

    arm_ok = ExternalArm(
        "ext-ok",
        [sys.executable, fake_script, "--truth", str(truth_s2p), "--defect", "none"],
    )
    res_ok = arm_ok.run(slab, 20)
    ev_ok = slab.evaluate(res_ok)
    assert res_ok.get("synthetic") is True
    assert ev_ok["error"] <= 1e-9 and ev_ok["gate_pass"] is True

    arm_conj = ExternalArm(
        "ext-conj",
        [sys.executable, fake_script, "--truth", str(truth_s2p), "--defect", "conj"],
    )
    ev_conj = slab.evaluate(arm_conj.run(slab, 20))
    assert ev_conj["gate_pass"] is False

    # Wrong frequencies in truth file
    wrong_s2p = tmp_path / "wrong_freqs.s2p"
    write_touchstone(str(wrong_s2p), freqs * 1.01, s_mat)
    arm_wrong_f = ExternalArm(
        "ext-wrong-f",
        [sys.executable, fake_script, "--truth", str(wrong_s2p)],
    )
    with pytest.raises(ValueError, match="frequencies"):
        arm_wrong_f.run(slab, 20)

    # Failing tool -> error record and no score
    arm_fail = ExternalArm(
        "ext-fail",
        [sys.executable, fake_script, "--truth", str(truth_s2p), "--fail"],
    )
    rec_fail = run_task(slab, arm_fail, 0)
    assert "error" in rec_fail and "metrics" not in rec_fail

    ref_data = make_reference(
        _synthetic_ladder("ref-arm"), "ref-arm", allow_synthetic=True
    )
    good_recs = [
        r for r in _synthetic_ladder("ext-fail") if r["case"] != "wr90-slab"
    ] + [rec_fail]
    sc_fail = score_records(
        good_recs, ref_data, "ext-fail", mode="ladder", allow_synthetic=True
    )
    assert sc_fail["score"] is None and sc_fail["complete"] is False

    # Non-reciprocal 2-port and 3-port round-trip through write -> fake tool -> read
    rng = np.random.default_rng(155)
    case_json = tmp_path / "case_dummy.json"
    case_json.write_text(json.dumps(slab.to_dict()))
    for n_ports in (2, 3):
        s_rand = rng.standard_normal((11, n_ports, n_ports)) + 1j * rng.standard_normal(
            (11, n_ports, n_ports)
        )
        f_rand = np.linspace(8e9, 12e9, 11)
        in_p = tmp_path / f"rand.s{n_ports}p"
        out_d = tmp_path / f"out_{n_ports}"
        write_touchstone(str(in_p), f_rand, s_rand)
        subprocess.run(
            [
                sys.executable,
                fake_script,
                "--case-json",
                str(case_json),
                "--out",
                str(out_d),
                "--truth",
                str(in_p),
            ],
            check=True,
        )
        f_back, s_back, _ = read_touchstone(str(out_d / f"result.s{n_ports}p"))
        diff_s = float(np.max(np.abs(s_back - s_rand)))
        print(
            f"H5 {n_ports}-port non-reciprocal round-trip max_diff={diff_s:.3e}, "
            f"ok_err={ev_ok['error']:.3e}, conj_err={ev_conj['error']:.4f}"
        )
        assert np.max(np.abs(f_back - f_rand)) <= 1e-3
        assert diff_s <= 1e-10


def test_ts1_score_against_self():
    """T-S1: A result scored against itself gives 1000 to 1e-12 relative."""
    ref_t = {"sphere-rcs": 10.0, "wr90-slab": 20.0, "wr90-post": 40.0}
    s_self = suite_score(ref_t, ref_t)
    print(f"T-S1 self score={s_self['score']:.12f}")
    assert abs(s_self["score"] - 1000.0) / 1000.0 <= 1e-12


def test_ts2_score_times_doubled():
    """T-S2: All times doubled halves the score to 500."""
    ref_t = {"sphere-rcs": 10.0, "wr90-slab": 20.0, "wr90-post": 40.0}
    s_double = suite_score({k: 2.0 * v for k, v in ref_t.items()}, ref_t)
    print(f"T-S2 doubled times score={s_double['score']:.12f}")
    assert abs(s_double["score"] - 500.0) / 500.0 <= 1e-12


def test_ts3_score_reference_invariance():
    """
    T-S3: Reference invariance: for two arms and two different reference sets
    the ratio of their scores is the same to 1e-12 (inputs: times (1, 4) and
    (2, 2), references (1, 1) and (1, 10)); expected values from
    statistics.geometric_mean. MU6.
    """
    cases_2 = ("c1", "c2")
    t_arm1 = {"c1": 1.0, "c2": 4.0}
    t_arm2 = {"c1": 2.0, "c2": 2.0}
    ref_a = {"c1": 1.0, "c2": 1.0}
    ref_b = {"c1": 1.0, "c2": 10.0}

    s1_a = suite_score(t_arm1, ref_a, cases=cases_2)["score"]
    s2_a = suite_score(t_arm2, ref_a, cases=cases_2)["score"]
    s1_b = suite_score(t_arm1, ref_b, cases=cases_2)["score"]
    s2_b = suite_score(t_arm2, ref_b, cases=cases_2)["score"]

    exp_s1_a = 1000.0 * statistics.geometric_mean([1.0 / 1.0, 1.0 / 4.0])
    exp_s2_a = 1000.0 * statistics.geometric_mean([1.0 / 2.0, 1.0 / 2.0])
    exp_s1_b = 1000.0 * statistics.geometric_mean([1.0 / 1.0, 10.0 / 4.0])
    exp_s2_b = 1000.0 * statistics.geometric_mean([1.0 / 2.0, 10.0 / 2.0])

    ratio_a = s1_a / s2_a
    ratio_b = s1_b / s2_b
    print(f"T-S3 invariance: ratio_a={ratio_a:.12f}, ratio_b={ratio_b:.12f}")
    assert abs(s1_a - exp_s1_a) <= 1e-12
    assert abs(s2_a - exp_s2_a) <= 1e-12
    assert abs(s1_b - exp_s1_b) <= 1e-12
    assert abs(s2_b - exp_s2_b) <= 1e-12
    assert abs(ratio_a - ratio_b) <= 1e-12


def test_ts4_score_incomplete_when_case_fails():
    """
    T-S4: One case failing its gate sets score=None, complete=False,
    partial_score present, and reason recorded in invalid.
    """
    ref_t = {"sphere-rcs": 10.0, "wr90-slab": 20.0, "wr90-post": 40.0}
    t_partial = {"sphere-rcs": 10.0, "wr90-slab": 20.0, "wr90-post": None}
    s_part = suite_score(t_partial, ref_t)
    print(
        f"T-S4 partial: score={s_part['score']}, complete={s_part['complete']}, "
        f"partial_score={s_part['partial_score']}, invalid={s_part['invalid']}"
    )
    assert s_part["score"] is None
    assert s_part["complete"] is False
    assert abs(s_part["partial_score"] - 1000.0) <= 1e-12
    assert "wr90-post" in s_part["invalid"]


def test_ts5_determinism_and_synthetic_cli_guard(tmp_path):
    """
    T-S5: Shuffling records with 5 seeds yields byte-identical dumps(score);
    run_rf_bench.py score --allow-synthetic with two PYTHONHASHSEED values
    writes byte-identical files containing "synthetic": true; without the flag
    exits non-zero and writes nothing.
    """
    recs = _synthetic_ladder("arm-a")
    ref = make_reference(recs, "arm-a", allow_synthetic=True)
    baseline = dumps(
        score_records(recs, ref, "arm-a", mode="ladder", allow_synthetic=True)
    )
    for seed in (1, 2, 3, 4, 5):
        shuffled = list(recs)
        random.Random(seed).shuffle(shuffled)
        cand = dumps(
            score_records(shuffled, ref, "arm-a", mode="ladder", allow_synthetic=True)
        )
        assert cand == baseline

    recs_file = tmp_path / "records.json"
    ref_file = tmp_path / "ref.json"
    recs_file.write_text(dumps({"records": recs}))
    ref_file.write_text(dumps(ref))

    cli = str(
        Path(__file__).resolve().parent.parent
        / "studies"
        / "rf-bench"
        / "run_rf_bench.py"
    )
    out_no_flag = tmp_path / "score_no_flag.json"
    proc_no = subprocess.run(
        [
            sys.executable,
            cli,
            "score",
            "--records",
            str(recs_file),
            "--reference",
            str(ref_file),
            "--arm",
            "arm-a",
            "--out",
            str(out_no_flag),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_no.returncode != 0
    assert not out_no_flag.exists()

    bytes_list = []
    for seed in ("11", "99999"):
        out_p = tmp_path / f"score_{seed}.json"
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc_ok = subprocess.run(
            [
                sys.executable,
                cli,
                "score",
                "--records",
                str(recs_file),
                "--reference",
                str(ref_file),
                "--arm",
                "arm-a",
                "--out",
                str(out_p),
                "--allow-synthetic",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ok.returncode == 0, proc_ok.stderr
        raw = out_p.read_bytes()
        bytes_list.append(raw)
        parsed = json.loads(raw.decode())
        assert parsed.get("synthetic") is True
    print(f"T-S5 determinism byte length={len(bytes_list[0])}")
    assert bytes_list[0] == bytes_list[1]


def test_ts6_time_to_accuracy_and_non_monotone_ladder():
    """
    T-S6: Power-law err = C q^-p, t = D q^4 interpolates to
    D (C / target)^(4/p) to 1e-12; an accidentally good coarse rung is not
    certified there (MU8); finest rung above target -> not_reached; all below ->
    upper_bound; non-increasing times raise ValueError.
    """
    c_coef = 2.0
    p_exp = 2.0
    d_coef = 1e-6
    target = 0.05
    qs = [4, 6, 8, 12]
    recs = []
    for i, q in enumerate(qs):
        err = c_coef * (q ** (-p_exp))
        rec = _synthetic_record("wr90-slab", "arm-p", i, q, err, target)
        t_val = d_coef * (q**4)
        rec["cost"]["setup_s"] = 0.2 * t_val
        rec["cost"]["solve_s"] = 0.7 * t_val
        rec["cost"]["post_s"] = 0.1 * t_val
        rec["cost"]["total_s"] = t_val
        recs.append(rec)

    tta = time_to_accuracy(recs, target)
    expected_tta = d_coef * ((c_coef / target) ** (4.0 / p_exp))
    rel = abs(tta["tta_s"] - expected_tta) / expected_tta
    print(
        f"T-S6 power-law tta={tta['tta_s']:.9e}, expected={expected_tta:.9e}, rel={rel:.3e}"
    )
    assert tta["kind"] == "interpolated"
    assert rel <= 1e-12

    # Non-monotone ladder: rung 0 passes by luck, rung 1 fails, rung 2 and 3 pass
    nm_errs = [0.03, 0.10, 0.04, 0.02]
    nm_recs = [
        _synthetic_record("wr90-slab", "arm-nm", i, q, e, target)
        for i, (q, e) in enumerate(zip(qs, nm_errs))
    ]
    c_rung = certified_rung(nm_recs, target)
    tta_nm = time_to_accuracy(nm_recs, target)
    t_r1 = 1e-6 * (qs[1] ** 4)
    t_r2 = 1e-6 * (qs[2] ** 4)
    print(
        f"T-S6 non-monotone: certified_rung={c_rung}, tta_nm={tta_nm['tta_s']:.6e} "
        f"in ({t_r1:.6e}, {t_r2:.6e})"
    )
    assert c_rung == 2
    assert tta_nm["kind"] == "interpolated"
    assert t_r1 < tta_nm["tta_s"] < t_r2

    # Not reached
    nr_recs = [
        _synthetic_record("wr90-slab", "arm-nr", i, q, 0.2, target)
        for i, q in enumerate(qs)
    ]
    assert time_to_accuracy(nr_recs, target) == {
        "tta_s": None,
        "kind": "not_reached",
        "ln_tta_se": None,
    }

    # Upper bound (all pass)
    ub_recs = [
        _synthetic_record("wr90-slab", "arm-ub", i, q, 0.01, target)
        for i, q in enumerate(qs)
    ]
    tta_ub = time_to_accuracy(ub_recs, target)
    assert tta_ub["kind"] == "upper_bound"
    assert abs(tta_ub["tta_s"] - 1e-6 * (qs[0] ** 4)) <= 1e-15

    # Non-positive bracketing times raise ValueError
    with pytest.raises(ValueError, match="positive"):
        interp_to_target([1.0, 0.0, 2.0, 4.0], [0.125, 0.056, 0.031, 0.014], target)


def test_ts9_non_monotone_times_never_passing_and_passing():
    """
    T-S9: Staircase records pattern (non-monotone rung times where rung 1 and
    rung 2 are faster than rung 0, never passing the gate) produces an
    incomplete score (score=None, complete=False, invalid reason
    'gate never passed') without raising; a ladder with non-monotone times that
    does pass interpolates between the bracketing rungs and produces a complete
    score.
    """
    ref_recs = _synthetic_ladder("wakis-cart-conformal")
    ref = make_reference(ref_recs, "wakis-cart-conformal", allow_synthetic=True)

    # 1. Staircase pattern: sphere-rcs has non-monotone times (rung 1 & 2 faster
    #    than rung 0) and never passes 0.5 dB; wr90-post is non-convergent and
    #    never passes 0.05; wr90-slab passes.
    stair_recs = []
    sphere = get_rf_case("sphere-rcs")
    sphere_times = [53.475, 44.905, 44.277, 92.350, 271.927]
    sphere_errs = [14.6937, 13.1838, 7.5355, 5.6520, 3.7860]
    for r_idx, (q, t_s, err) in enumerate(
        zip(sphere.ladder, sphere_times, sphere_errs)
    ):
        for rep in range(3):
            rec = _synthetic_record(
                "sphere-rcs",
                "wakis-cart-staircase",
                r_idx,
                q,
                err,
                sphere.gate,
                repeat=rep,
            )
            rec["cost"]["setup_s"] = 0.2 * t_s
            rec["cost"]["solve_s"] = 0.7 * t_s
            rec["cost"]["post_s"] = 0.1 * t_s
            rec["cost"]["total_s"] = t_s
            stair_recs.append(rec)

    post = get_rf_case("wr90-post")
    post_times = [3.151, 7.730, 34.858, 163.558, 494.188]
    post_errs = [0.4791, 0.2609, 0.2207, 0.0813, 0.1067]
    for r_idx, (q, t_s, err) in enumerate(zip(post.ladder, post_times, post_errs)):
        for rep in range(3):
            rec = _synthetic_record(
                "wr90-post",
                "wakis-cart-staircase",
                r_idx,
                q,
                err,
                post.gate,
                repeat=rep,
            )
            rec["cost"]["setup_s"] = 0.2 * t_s
            rec["cost"]["solve_s"] = 0.7 * t_s
            rec["cost"]["post_s"] = 0.1 * t_s
            rec["cost"]["total_s"] = t_s
            stair_recs.append(rec)

    for rec in _synthetic_ladder("wakis-cart-staircase"):
        if rec["case"] == "wr90-slab":
            stair_recs.append(rec)

    sc_stair = score_records(
        stair_recs,
        ref,
        "wakis-cart-staircase",
        mode="ladder",
        allow_synthetic=True,
    )
    print(
        f"T-S9 staircase incomplete: score={sc_stair['score']}, "
        f"complete={sc_stair['complete']}, partial={sc_stair['partial_score']:.2f}, "
        f"invalid={sc_stair['invalid']}"
    )
    assert sc_stair["score"] is None
    assert sc_stair["complete"] is False
    assert sc_stair["partial_score"] is not None
    assert sc_stair["invalid"].get("sphere-rcs") == "gate never passed"
    assert sc_stair["invalid"].get("wr90-post") == "gate never passed"
    assert "wr90-slab" in sc_stair["ratios"]

    # 2. Non-monotone times that DO pass the gate: rung 1 faster than rung 0,
    #    gate crossed between rung 1 and rung 2.
    pass_recs = _synthetic_ladder("arm-nm-pass")
    for rec in pass_recs:
        if rec["case"] == "sphere-rcs" and rec["rung"] == 0:
            # Make rung 0 slower than rung 1 while crossing is between rung 1 and 2
            t_slow = 200.0 * 1e-6 * (float(sphere.ladder[1]) ** 4)
            rec["cost"]["setup_s"] = 0.2 * t_slow
            rec["cost"]["solve_s"] = 0.7 * t_slow
            rec["cost"]["post_s"] = 0.1 * t_slow
            rec["cost"]["total_s"] = t_slow

    sc_ref = score_records(
        ref_recs,
        ref,
        "wakis-cart-conformal",
        mode="ladder",
        allow_synthetic=True,
    )
    sc_pass = score_records(
        pass_recs,
        ref,
        "arm-nm-pass",
        mode="ladder",
        allow_synthetic=True,
    )
    print(
        f"T-S9 non-monotone passing: score={sc_pass['score']:.4f} "
        f"(ref={sc_ref['score']:.4f}), complete={sc_pass['complete']}, "
        f"invalid={sc_pass['invalid']}"
    )
    assert sc_pass["complete"] is True
    assert sc_pass["score"] is not None
    assert abs(sc_pass["score"] - sc_ref["score"]) <= 1e-12
    assert sc_pass["invalid"] == {}


def test_ts7_compare_scores_resolution_rules():
    """
    T-S7: z just below 2 is UNRESOLVED, just above 2 resolves; R < 3 is
    UNRESOLVED; different suite_version raises ValueError.
    """
    ref_meta = {"arm": "ref", "machine": {"machine_type": "n2", "cpu": "Xeon"}}
    se = 0.03
    denom = math.hypot(se, se)
    s_base = {
        "suite_version": SUITE_VERSION,
        "reference": ref_meta,
        "score": 1000.0,
        "ln_score_se": se,
        "n_repeats": 3,
    }
    s_below = dict(s_base, score=1000.0 * math.exp(-1.99 * denom))
    s_above = dict(s_base, score=1000.0 * math.exp(-2.01 * denom))
    s_low_r = dict(s_above, n_repeats=2)

    c_below = compare_scores(s_base, s_below)
    c_above = compare_scores(s_base, s_above)
    c_low_r = compare_scores(s_base, s_low_r)
    print(
        f"T-S7 compare_scores: z_below={c_below['z']:.4f} ({c_below['verdict']}), "
        f"z_above={c_above['z']:.4f} ({c_above['verdict']}), "
        f"low_r=({c_low_r['verdict']})"
    )
    assert c_below["verdict"] == "UNRESOLVED"
    assert c_above["verdict"] == "a"
    assert c_low_r["verdict"] == "UNRESOLVED"

    with pytest.raises(ValueError, match="suite_version"):
        compare_scores(s_base, dict(s_base, suite_version="0.0"))


def test_ts8_make_reference_and_pinned_times_guards():
    """
    T-S8: make_reference refuses synthetic records, timing_valid=False, mixed
    machines, and R < 3; pinned_times flags result drift.
    """
    with pytest.raises(ValueError, match="synthetic"):
        make_reference(_synthetic_ladder("a", synthetic=True), "a")

    with pytest.raises(ValueError, match="timing_valid"):
        make_reference(_synthetic_ladder("a", synthetic=False, timing_valid=False), "a")

    mixed = _synthetic_ladder("a", synthetic=False)
    mixed[0]["machine"] = {"machine_type": "n2-standard-8", "cpu": "AMD"}
    with pytest.raises(ValueError, match="single"):
        make_reference(mixed, "a")

    with pytest.raises(ValueError, match="n_repeats"):
        make_reference(_synthetic_ladder("a", synthetic=False, n_repeats=2), "a")

    valid_recs = _synthetic_ladder("a", synthetic=False)
    ref = make_reference(valid_recs, "a")
    drifted = [dict(r, metrics=dict(r["metrics"])) for r in valid_recs]
    for r in drifted:
        if r["case"] == "wr90-slab":
            r["metrics"]["error"] *= 1.001
    pt = pinned_times(drifted, ref)
    print(f"T-S8 pinned_times invalid={pt['invalid']}")
    assert pt["invalid"].get("wr90-slab") == "result drift"


def test_h6_h7_privacy_and_preflight_skip():
    """
    H6: JSON of a failing and a passing record contains none of getuser(),
        gethostname(), or Path.home().
    H7: With a machine dict of 1e6 bytes RAM, run_task skips without building
        or running the arm.
    """
    built = []

    class _DummyArm(Arm):
        name = "dummy-arm"

        def supports(self, case):
            return True

        def resolutions(self, case):
            return list(case.ladder)

        def plan(self, case, q):
            return {
                "cells": (10, 10, 10),
                "steps_est": 10,
                "conformal": False,
                "interface_cells": 0,
                "n_solves": 1,
            }

        def run(self, case, q):
            built.append(q)
            ref = case.reference_values()
            return {
                **ref,
                "cost": {
                    "setup_s": 0.01,
                    "solve_s": 0.02,
                    "post_s": 0.01,
                    "total_s": 0.04,
                    "cells": 1000,
                    "unknowns": 3000,
                    "steps": 10,
                    "dt_s": 1e-12,
                    "peak_rss_bytes": 1024,
                    "baseline_rss_bytes": 1024,
                    "n_solves": 1,
                    "backend": "cpu",
                    "threads": 1,
                    "info": {},
                },
            }

    class _FailArm(_DummyArm):
        name = "fail-arm"

        def run(self, case, q):
            raise RuntimeError("boom")

    # H7: 1 MB RAM -> skipped, _DummyArm.run not called
    rec_skip = run_task("wr90-slab", _DummyArm(), 0, machine={"ram": 1e6, "gpu": 0})
    print(
        f"H7 skip: skipped={rec_skip.get('skipped')}, reason={rec_skip.get('reason')}"
    )
    assert rec_skip.get("skipped") is True
    assert "RAM" in rec_skip.get("reason", "")
    assert built == []

    # H6: privacy check on passing and failing records
    rec_pass = run_task("wr90-slab", _DummyArm(), 0, machine={"ram": 64e9, "gpu": 0})
    rec_fail = run_task("wr90-slab", _FailArm(), 0, machine={"ram": 64e9, "gpu": 0})
    forbidden = {
        getpass.getuser(),
        socket.gethostname(),
        str(Path.home()),
    }
    forbidden = {s for s in forbidden if s and len(s) > 1}
    for label, rec in (("pass", rec_pass), ("fail", rec_fail)):
        text = dumps(rec)
        for token in forbidden:
            assert token not in text, (label, token)
    print(
        f"H6 privacy verified on passing and failing records (checked {len(forbidden)} tokens)."
    )


def test_h8_static_import_and_leakage_boundaries():
    """
    H8: Every import in wakis/benchmarks/rf/**, wakis/analytic/pec_sphere.py
    and wakis/analytic/rect_waveguide.py resolves to stdlib, numpy, scipy,
    matplotlib, pyvista or wakis; fake_external_solver.py imports no wakis;
    no file under wakis/benchmarks/rf/arms/ contains pec_sphere,
    rect_waveguide, inductive_post or te10_slab.
    """
    root = Path(__file__).resolve().parent.parent
    rf_dir = root / "wakis" / "benchmarks" / "rf"
    target_files = [
        root / "wakis" / "analytic" / "pec_sphere.py",
        root / "wakis" / "analytic" / "rect_waveguide.py",
        *sorted(rf_dir.rglob("*.py")),
    ]
    allowed_roots = set(sys.stdlib_module_names) | {
        "numpy",
        "scipy",
        "matplotlib",
        "pyvista",
        "wakis",
    }
    for path in target_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in allowed_roots, (path, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                assert top in allowed_roots, (path, node.module)

    fake_path = root / "studies" / "rf-bench" / "external" / "fake_external_solver.py"
    fake_tree = ast.parse(fake_path.read_text(), filename=str(fake_path))
    for node in ast.walk(fake_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("wakis"), alias.name
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("wakis"), node.module

    arms_dir = rf_dir / "arms"
    forbidden_tokens = ("pec_sphere", "rect_waveguide", "inductive_post", "te10_slab")
    arm_files = sorted(arms_dir.glob("*.py"))
    assert len(arm_files) >= 2
    for arm_file in arm_files:
        content = arm_file.read_text()
        for tok in forbidden_tokens:
            assert tok not in content, (arm_file, tok)
    print(f"H8 static checks passed across {len(target_files)} files.")


def test_h9_batch_plan_output():
    """
    H9: batch-plan prints one line per (case, arm, rung) of the active and
    control cases, unique valid job names (<= 63 chars, [a-z0-9-]), no staged
    case, and the run command of section 8.4.
    """
    cli = str(
        Path(__file__).resolve().parent.parent
        / "studies"
        / "rf-bench"
        / "run_rf_bench.py"
    )
    proc = subprocess.run(
        [
            sys.executable,
            cli,
            "batch-plan",
            "--arms",
            "wakis-cart-conformal",
            "wakis-cart-staircase",
            "--repeats",
            "3",
            "--worktree",
            "wt-w5-bench",
            "--prefix",
            "rfb1",
            "--machine",
            "n2-standard-4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    expected_count = (
        sum(
            len(get_rf_case(c).ladder)
            for c in list_rf_cases(status="active") + list_rf_cases(status="control")
        )
        * 2
    )
    print(f"H9 batch-plan lines={len(lines)} (expected {expected_count})")
    assert len(lines) == expected_count

    job_names = []
    for line in lines:
        assert line.startswith("bin/batch-run ")
        parts = line.split()
        jname = parts[1]
        job_names.append(jname)
        assert len(jname) <= 63, jname
        assert all(ch in "abcdefghijklmnopqrstuvwxyz0123456789-" for ch in jname), jname
        for staged in list_rf_cases(status="staged"):
            assert staged not in line
        assert "python studies/rf-bench/run_rf_bench.py run" in line
        assert "--repeats 3 --out rfb_out" in line
    assert len(set(job_names)) == len(job_names)
