# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Mutation verification harness for the RF benchmark suite (`studies/rf-bench/run_mutations.py`).

Monkeypatches named helpers in the reference and scoring modules at call time,
runs the target pytest cases in-process, prints a summary table
(``mutation | target tests | predicted | observed``), and exits with status 1
if any mutation predicted to be caught (`FAIL`) passes (`PASS`).
"""

import contextlib
import io
import math
import sys

import numpy as np
import pytest

from wakis.analytic import pec_sphere, rect_waveguide
from wakis.benchmarks.rf import cases as rf_cases
from wakis.benchmarks.rf import external as rf_external
from wakis.benchmarks.rf import metrics as rf_metrics
from wakis.benchmarks.rf import score as rf_score


def _conj_read_sparams(orig_fn):
    def _wrapped(path):
        f, s11, s21 = orig_fn(path)
        return f, np.conj(s11), np.conj(s21)

    return _wrapped


def _first_crossing_interp(cost, err, target):
    """Mutated interp_to_target that interpolates at the first crossing instead of the last."""
    cost, err = np.asarray(cost, float), np.asarray(err, float)
    order = np.argsort(cost)
    cost, err = cost[order], err[order]
    below = np.flatnonzero(err <= target)
    if below.size == 0:
        return np.nan
    j = int(below[0])
    if j == 0:
        return -float(cost[0])
    lc0, lc1 = np.log(cost[j - 1]), np.log(cost[j])
    le0, le1 = np.log(err[j - 1]), np.log(max(err[j], 1e-300))
    t = (np.log(target) - le0) / (le1 - le0)
    return float(np.exp(lc0 + t * (lc1 - lc0)))


def _rcs_without_4pi(e_far_vs, e_inc_vs_per_m):
    """Mutated rcs_from_farfield missing the 4 pi factor."""
    f_arr = np.asarray(e_far_vs, dtype=complex)
    e_inc = np.asarray(e_inc_vs_per_m, dtype=complex)
    if f_arr.ndim > e_inc.ndim and f_arr.shape == e_inc.shape + (1,) * (
        f_arr.ndim - e_inc.ndim
    ):
        f_arr = f_arr.reshape(e_inc.shape)
    sigma = np.abs(f_arr) ** 2 / np.abs(e_inc) ** 2
    if np.ndim(e_far_vs) == 0 and np.ndim(e_inc_vs_per_m) == 0:
        return float(sigma)
    return np.asarray(sigma, dtype=float)


def _run_pytest_node(node_id):
    """Run a single pytest node in-process and return 'PASS' or 'FAIL'."""
    rf_cases._REF_VALUE_CACHE.clear()
    rf_cases._REF_UNC_CACHE.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = pytest.main([node_id, "-q", "-p", "no:cacheprovider"])
    return "PASS" if code == 0 else "FAIL"


def main():
    refs_test = "tests/test_155_rf_bench_refs.py"
    score_test = "tests/test_155_rf_bench_score.py"
    orig_gamma = rect_waveguide._gamma
    orig_static_log_sum = rect_waveguide._static_log_sum
    orig_read_sparams = rf_external._read_sparams

    mutations = [
        {
            "id": "MU1",
            "desc": "_backscatter_sum with (a_n + b_n)",
            "target": (
                pec_sphere,
                "_backscatter_sum",
                lambda n, a, b: np.sum((2 * n + 1) * (-1.0) ** n * (a + b)),
            ),
            "checks": [
                (f"{refs_test}::test_m1_pec_sphere_rayleigh_limit", "M1", "FAIL"),
                (
                    f"{refs_test}::test_m3_pec_sphere_independent_mie_limit",
                    "M3",
                    "FAIL",
                ),
            ],
        },
        {
            "id": "MU2",
            "desc": "_backscatter_sum without (-1)^n",
            "target": (
                pec_sphere,
                "_backscatter_sum",
                lambda n, a, b: np.sum((2 * n + 1) * (a - b)),
            ),
            "checks": [
                (f"{refs_test}::test_m1_pec_sphere_rayleigh_limit", "M1", "PASS"),
                (
                    f"{refs_test}::test_m3_pec_sphere_independent_mie_limit",
                    "M3",
                    "FAIL",
                ),
                (f"{refs_test}::test_m4_pec_sphere_optical_limit", "M4", "FAIL"),
            ],
        },
        {
            "id": "MU3",
            "desc": "_static_log_sum with opposite sign",
            "target": (
                rect_waveguide,
                "_static_log_sum",
                lambda u, v: -orig_static_log_sum(u, v),
            ),
            "checks": [
                (
                    f"{refs_test}::test_g1_parallel_plate_green_against_images",
                    "G1",
                    "FAIL",
                ),
                (
                    f"{refs_test}::test_g2_parallel_plate_green_kummer_tail_bound",
                    "G2",
                    "PASS",
                ),
            ],
        },
        {
            "id": "MU4",
            "desc": "_gamma conjugated (incoming waves)",
            "target": (
                rect_waveguide,
                "_gamma",
                lambda kx_n, k: np.conj(orig_gamma(kx_n, k)),
            ),
            "checks": [
                (
                    f"{refs_test}::test_g1_parallel_plate_green_against_images",
                    "G1",
                    "FAIL",
                ),
                (f"{refs_test}::test_p1_post_unitarity", "P1", "FAIL"),
                (
                    f"{refs_test}::test_p4_post_symmetry_and_inductive_signs",
                    "P4",
                    "FAIL",
                ),
            ],
        },
        {
            "id": "MU5",
            "desc": "_slab_impedance_ratio inverted",
            "target": (
                rect_waveguide,
                "_slab_impedance_ratio",
                lambda beta1, beta2: beta2 / beta1,
            ),
            "checks": [
                (f"{refs_test}::test_w4_thin_slab_limit_and_sign", "W4", "FAIL"),
                (f"{refs_test}::test_w1_slab_unitarity", "W1", "PASS"),
                (
                    f"{refs_test}::test_w3_slab_independent_airy_equivalence",
                    "W3",
                    "PASS",
                ),
            ],
        },
        {
            "id": "MU6",
            "desc": "_mean_log_ratio as ln of arithmetic mean",
            "target": (
                rf_score,
                "_mean_log_ratio",
                lambda ratios: math.log(
                    sum(float(r) for r in ratios) / len(list(ratios))
                ),
            ),
            "checks": [
                (f"{score_test}::test_ts3_score_reference_invariance", "T-S3", "FAIL"),
                (f"{score_test}::test_ts1_score_against_self", "T-S1", "PASS"),
                (f"{score_test}::test_ts2_score_times_doubled", "T-S2", "PASS"),
            ],
        },
        {
            "id": "MU7",
            "desc": "_gate_pass always True",
            "target": (
                rf_cases,
                "_gate_pass",
                lambda error, gate: True,
            ),
            "checks": [
                (
                    f"{score_test}::test_h2_evaluate_reference_nan_shape_and_gate_boundary",
                    "H2",
                    "FAIL",
                ),
                (
                    f"{score_test}::test_h4_wrong_solvers_fail_and_near_misses_pass",
                    "H4",
                    "FAIL",
                ),
            ],
        },
        {
            "id": "MU8",
            "desc": "score.interp_to_target replaced by first-crossing rule",
            "target": (
                rf_score,
                "interp_to_target",
                _first_crossing_interp,
            ),
            "checks": [
                (
                    f"{score_test}::test_ts6_time_to_accuracy_and_non_monotone_ladder",
                    "T-S6",
                    "FAIL",
                ),
            ],
        },
        {
            "id": "MU9",
            "desc": "_read_sparams conjugating",
            "target": (
                rf_external,
                "_read_sparams",
                _conj_read_sparams(orig_read_sparams),
            ),
            "checks": [
                (
                    f"{score_test}::test_h5_external_solver_protocol_and_touchstone_roundtrip",
                    "H5",
                    "FAIL",
                ),
            ],
        },
        {
            "id": "MU10",
            "desc": "rcs_from_farfield without 4 pi",
            "target": (
                rf_metrics,
                "rcs_from_farfield",
                _rcs_without_4pi,
            ),
            "checks": [
                (
                    f"{score_test}::test_h3_metrics_rcs_farfield_and_deembedding",
                    "H3",
                    "FAIL",
                ),
            ],
        },
    ]

    print("mutation | target tests | predicted | observed")
    print("-" * 72)
    any_uncaught = False
    for m in mutations:
        mod, attr, replacement = m["target"]
        orig_val = getattr(mod, attr)
        setattr(mod, attr, replacement)
        try:
            labels = []
            preds = []
            obss = []
            for node_id, label, pred in m["checks"]:
                obs = _run_pytest_node(node_id)
                labels.append(label)
                preds.append(f"{label}:{pred}")
                obss.append(f"{label}:{obs}")
                if pred == "FAIL" and obs != "FAIL":
                    any_uncaught = True
            print(
                f"{m['id']} ({m['desc']}) | {', '.join(labels)} | "
                f"{', '.join(preds)} | {', '.join(obss)}"
            )
        finally:
            setattr(mod, attr, orig_val)
            rf_cases._REF_VALUE_CACHE.clear()
            rf_cases._REF_UNC_CACHE.clear()

    return 1 if any_uncaught else 0


if __name__ == "__main__":
    sys.exit(main())
