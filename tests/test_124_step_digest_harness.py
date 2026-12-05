"""
Sensitivity controls and scenario smoke tests for the step-digest A/B harness
(spec section 4.2 item 3 and milestone M0).
"""

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from tests.composition import scenarios
from wakis import SolverFIT3D

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_COMPARE_SCRIPT = _REPO_ROOT / "studies" / "step-registry" / "compare_step_digests.py"


def _conftest_plugin(request):
    """Return the active `tests/conftest.py` plugin registered with pytest."""
    for plugin in request.config.pluginmanager.get_plugins():
        if hasattr(plugin, "_solver_record") and hasattr(plugin, "_TRACKED_SOLVERS"):
            return plugin
    raise RuntimeError("Step-digest conftest plugin is not registered")


def _run_with_digest_tracking(request, outdir, fn):
    """
    Execute `fn()` under isolated `--step-digest` tracking and return the
    written JSON digest payload without affecting the outer pytest session.
    """
    plugin = _conftest_plugin(request)
    saved_tracked = [
        [entry[0], entry[1], list(entry[2])] for entry in plugin._TRACKED_SOLVERS
    ]
    saved_digests = dict(plugin._STEP_DIGESTS)
    plugin._TRACKED_SOLVERS[:] = []
    plugin._STEP_DIGESTS.clear()
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(SolverFIT3D, "__init__", SolverFIT3D.__init__)
            mp.setattr(SolverFIT3D, "reset_fields", SolverFIT3D.reset_fields)
            mp.setattr(request.config.option, "step_digest", str(outdir))
            if SolverFIT3D.__init__.__name__ != "tracking_init":
                plugin.pytest_configure(request.config)
            fn()
            plugin.pytest_runtest_teardown(request.node)
            plugin.pytest_sessionfinish(request.session)
    finally:
        plugin._TRACKED_SOLVERS[:] = saved_tracked
        plugin._STEP_DIGESTS.clear()
        plugin._STEP_DIGESTS.update(saved_digests)

    files = sorted(pathlib.Path(outdir).glob("*.json"))
    assert len(files) == 1
    with open(files[0], encoding="utf-8") as handle:
        return json.load(handle)


def test_ulp_perturbation_changes_canonical_digest(request):
    """Perturbing one entry of E by 1 ULP (`np.nextafter`) changes the canonical digest."""
    plugin = _conftest_plugin(request)
    solver, elements, _ = scenarios.dispersive_e(include_module=False)
    scenarios.step_scenario(solver, elements, n_steps=5)

    before = plugin._solver_record(solver)
    # Control: without perturbation the record is identical
    assert plugin._solver_record(solver) == before

    nonzero_indices = np.flatnonzero(solver.E.array != 0.0)
    idx = int(nonzero_indices[len(nonzero_indices) // 2])
    old_val = float(solver.E.array[idx])
    new_val = float(np.nextafter(old_val, np.inf))
    assert new_val != old_val
    solver.E.array[idx] = new_val

    after = plugin._solver_record(solver)
    assert after["E"] != before["E"]
    assert after["E_raw"] != before["E_raw"]
    assert after["H"] == before["H"]


def test_signed_zero_preserves_canonical_and_changes_raw_digest(request, tmp_path):
    """Changing one entry from +0.0 to -0.0 preserves canonical digest and changes raw digest."""
    plugin = _conftest_plugin(request)
    solver, elements, _ = scenarios.dispersive_e(include_module=False)
    scenarios.step_scenario(solver, elements, n_steps=5)

    solver.E.array[0] = +0.0
    assert np.copysign(1.0, float(solver.E.array[0])) == 1.0
    rec_pos = plugin._solver_record(solver)

    solver.E.array[0] = -0.0
    assert np.copysign(1.0, float(solver.E.array[0])) == -1.0
    rec_neg = plugin._solver_record(solver)

    assert rec_pos["E"] == rec_neg["E"]
    assert rec_pos["E_raw"] != rec_neg["E_raw"]
    assert rec_pos["H"] == rec_neg["H"]

    # Raw-only difference is reported by compare_step_digests.py and does not fail the run
    dir_a = tmp_path / "pos"
    dir_b = tmp_path / "neg"
    dir_a.mkdir()
    dir_b.mkdir()
    nodeid = "tests/test_124_step_digest_harness.py::signed_zero"
    with open(dir_a / "digest.json", "w", encoding="utf-8") as f:
        json.dump({nodeid: [rec_pos]}, f)
    with open(dir_b / "digest.json", "w", encoding="utf-8") as f:
        json.dump({nodeid: [rec_neg]}, f)

    out_json = tmp_path / "summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(dir_a),
            str(dir_b),
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    with open(out_json, encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["exit_code"] == 0
    assert summary["n_different"] == 0
    assert summary["n_missing"] == 0
    assert summary["n_raw_only"] == 1
    assert summary["raw_only"] == [nodeid]


def test_auxiliary_array_perturbation_changes_aux_digest(request):
    """Perturbing one entry of one auxiliary group array changes the `aux` digest."""
    plugin = _conftest_plugin(request)
    solver, elements, _ = scenarios.dispersive_e(include_module=True)
    scenarios.step_scenario(solver, elements, n_steps=5)

    before = plugin._solver_record(solver)
    assert before["n_aux_arrays"] > 0
    assert plugin._solver_record(solver)["aux"] == before["aux"]

    # Perturb one entry of the first Lorentz polarization array by 1 ULP
    p_arr = solver._dispersive_groups[0]["lorentz"][0][3]
    nonzero = np.flatnonzero(p_arr != 0.0)
    idx = int(nonzero[0])
    p_arr[idx] = np.nextafter(p_arr[idx], np.inf)

    after = plugin._solver_record(solver)
    assert after["aux"] != before["aux"]
    assert after["aux_raw"] != before["aux_raw"]
    assert after["E"] == before["E"]
    assert after["H"] == before["H"]


def test_non_dict_group_object_with_array_attribute_digests_and_tracks_changes(request):
    """
    A non-dict group object in `_dispersive_groups` (and a bare `object()`)
    digests without raising, hashes its array attributes, and records an error
    dict instead of propagating when a solver's fields are invalid.
    """
    plugin = _conftest_plugin(request)
    solver, _, _ = scenarios.dispersive_e(include_module=False)
    rec_empty = plugin._solver_record(solver)
    assert rec_empty["n_aux_arrays"] == 0

    class _PlainGroup:
        def __init__(self):
            self.pole_state = np.array([1.25, -0.5, 3.75], dtype=np.float64)
            self.tag = "non_array_metadata"

    grp = _PlainGroup()
    solver._dispersive_groups = [grp, object()]

    before = plugin._solver_record(solver)
    assert "error" not in before
    assert before["n_aux_arrays"] == 1
    assert before["aux"] != rec_empty["aux"]
    assert plugin._solver_record(solver)["aux"] == before["aux"]

    # Control: mutating the array attribute changes the aux digest
    grp.pole_state[1] = np.nextafter(grp.pole_state[1], np.inf)
    after = plugin._solver_record(solver)
    assert after["aux"] != before["aux"]
    assert after["aux_raw"] != before["aux_raw"]
    assert after["E"] == before["E"]

    # Error-capture control: a broken solver returns {"error": ..., "cells": [...]}
    solver.E = None
    err_rec = plugin._solver_record(solver)
    assert set(err_rec) == {"error", "cells"}
    assert err_rec["cells"] == before["cells"]
    assert err_rec["error"].startswith("AttributeError:")


def test_compare_step_digests_nested_subdirectories_and_empty_side(request, tmp_path):
    """
    `compare_step_digests.py` recursively loads `*.json` files nested in
    subdirectories and exits with code 2 when any side is empty or missing.
    """
    plugin = _conftest_plugin(request)
    solver, _, _ = scenarios.dispersive_e(include_module=False)
    rec_base = plugin._solver_record(solver)
    solver.E.array[0] = np.nextafter(solver.E.array[0], np.inf)
    rec_diff = plugin._solver_record(solver)
    assert rec_diff["E"] != rec_base["E"]

    nodeid = "tests/test_nested.py::test_case"
    nested_a = tmp_path / "tree_a" / "shard_0" / "nested"
    nested_b = tmp_path / "tree_b" / "shard_0" / "nested"
    nested_a.mkdir(parents=True)
    nested_b.mkdir(parents=True)

    file_a = nested_a / "digest-main-rank0.json"
    file_b = nested_b / "digest-main-rank0.json"
    file_a.write_text(json.dumps({nodeid: [rec_base]}), encoding="utf-8")
    file_b.write_text(json.dumps({nodeid: [rec_base]}), encoding="utf-8")

    out_ok = tmp_path / "nested_ok.json"
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(tmp_path / "tree_a"),
            str(tmp_path / "tree_b"),
            "--out",
            str(out_ok),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    summary_ok = json.loads(out_ok.read_text(encoding="utf-8"))
    assert summary_ok["n_tests"] == 1
    assert summary_ok["n_equal"] == 1
    assert summary_ok["exit_code"] == 0

    # Control: perturbing the nested file on side B causes exit code 1
    file_b.write_text(json.dumps({nodeid: [rec_diff]}), encoding="utf-8")
    out_diff = tmp_path / "nested_diff.json"
    proc_diff = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(tmp_path / "tree_a"),
            str(tmp_path / "tree_b"),
            "--out",
            str(out_diff),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_diff.returncode == 1
    summary_diff = json.loads(out_diff.read_text(encoding="utf-8"))
    assert summary_diff["n_different"] == 1
    assert summary_diff["different"] == [nodeid]
    assert summary_diff["exit_code"] == 1

    # Empty sides must fail with exit code 2
    empty_a = tmp_path / "empty_a"
    empty_b = tmp_path / "empty_b"
    empty_a.mkdir()
    empty_b.mkdir()
    out_empty = tmp_path / "empty_summary.json"
    proc_empty = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(empty_a),
            str(empty_b),
            "--out",
            str(out_empty),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_empty.returncode == 2
    assert "ERROR" in proc_empty.stderr
    summary_empty = json.loads(out_empty.read_text(encoding="utf-8"))
    assert summary_empty["exit_code"] == 2
    assert summary_empty["n_tests"] == 0

    # One non-empty side and one empty side must also fail with exit code 2
    proc_one_empty = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(tmp_path / "tree_a"),
            str(empty_b),
            "--out",
            str(tmp_path / "one_empty.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_one_empty.returncode == 2

    # Missing directory must also fail with exit code 2
    proc_missing_dir = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(tmp_path / "no_such_dir"),
            str(tmp_path / "tree_b"),
            "--out",
            str(tmp_path / "missing_dir.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing_dir.returncode == 2


def test_compare_step_digests_planted_difference_and_missing_test(request, tmp_path):
    """
    `compare_step_digests.py` on two directories with one planted difference
    and one missing test exits with code 1 and reports both node ids.
    """
    plugin = _conftest_plugin(request)
    solver, elements, _ = scenarios.dispersive_e(include_module=True)
    scenarios.step_scenario(solver, elements, n_steps=5)
    rec_base = plugin._solver_record(solver)

    solver.E.array[0] = np.nextafter(solver.E.array[0], np.inf)
    rec_perturbed = plugin._solver_record(solver)
    assert rec_perturbed["E"] != rec_base["E"]

    node_equal = "tests/test_suite.py::test_equal"
    node_diff = "tests/test_suite.py::test_planted_diff"
    node_missing = "tests/test_suite.py::test_planted_missing"

    dir_a = tmp_path / "side_a"
    dir_b = tmp_path / "side_b"
    dir_a.mkdir()
    dir_b.mkdir()

    with open(dir_a / "digest-main-rank0.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                node_equal: [rec_base],
                node_diff: [rec_base],
                node_missing: [rec_base],
            },
            f,
        )
    with open(dir_b / "digest-main-rank0.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                node_equal: [rec_base],
                node_diff: [rec_perturbed],
            },
            f,
        )

    summary_path = tmp_path / "summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(dir_a),
            str(dir_b),
            "--out",
            str(summary_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["exit_code"] == 1
    assert summary["n_tests"] == 3
    assert summary["n_equal"] == 1
    assert summary["n_different"] == 1
    assert summary["n_missing"] == 1
    assert summary["n_raw_only"] == 0
    assert summary["different"] == [node_diff]
    assert summary["missing"] == [node_missing]
    assert summary["raw_only"] == []

    # Control: allowing both node ids clears the failure
    allow_file = tmp_path / "allow.txt"
    allow_file.write_text(
        f"{node_diff}  # planted difference\n{node_missing}  # planted missing\n",
        encoding="utf-8",
    )
    summary_allow_path = tmp_path / "summary_allow.json"
    proc_allow = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            str(dir_a),
            str(dir_b),
            "--allow",
            str(allow_file),
            "--out",
            str(summary_allow_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_allow.returncode == 0
    with open(summary_allow_path, encoding="utf-8") as f:
        summary_allow = json.load(f)
    assert summary_allow["exit_code"] == 0
    assert summary_allow["n_different"] == 0
    assert summary_allow["n_missing"] == 0
    assert summary_allow["n_equal"] == 1

    # Also verify --selftest mode
    selftest_path = tmp_path / "selftest.json"
    proc_self = subprocess.run(
        [
            sys.executable,
            str(_COMPARE_SCRIPT),
            "--selftest",
            "--out",
            str(selftest_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_self.returncode == 0
    with open(selftest_path, encoding="utf-8") as f:
        selftest = json.load(f)
    assert selftest["n_different"] == 1
    assert selftest["n_missing"] == 1
    assert selftest["exit_code"] == 1


def test_five_step_solver_digested_twice_gives_equal_digests(request, tmp_path):
    """A 5-step solver digested twice produces identical records."""

    def build_and_step_five():
        solver, elements, _ = scenarios.dispersive_e(include_module=True)
        scenarios.step_scenario(solver, elements, n_steps=5)

    data_a = _run_with_digest_tracking(request, tmp_path / "run_a", build_and_step_five)
    data_b = _run_with_digest_tracking(request, tmp_path / "run_b", build_and_step_five)
    assert data_a == data_b
    records = data_a[request.node.nodeid]
    assert len(records) == 1

    # Control: a 6-step solver must produce a different digest
    def build_and_step_six():
        solver, elements, _ = scenarios.dispersive_e(include_module=True)
        scenarios.step_scenario(solver, elements, n_steps=6)

    data_c = _run_with_digest_tracking(request, tmp_path / "run_c", build_and_step_six)
    assert data_c[request.node.nodeid][0]["E"] != records[0]["E"]


def test_solver_reset_before_teardown_leaves_one_pre_reset_record(request, tmp_path):
    """Calling `reset_fields()` during a test stores the pre-reset digest in `before_resets`."""
    plugin = _conftest_plugin(request)
    captured = {}

    def run_with_reset():
        solver, elements, _ = scenarios.dispersive_e(include_module=True)
        scenarios.step_scenario(solver, elements, n_steps=5)
        captured["pre_reset"] = plugin._solver_record(solver)
        solver.reset_fields()
        captured["post_reset"] = plugin._solver_record(solver)

    data = _run_with_digest_tracking(request, tmp_path / "reset_run", run_with_reset)
    records = data[request.node.nodeid]
    assert len(records) == 1
    record = records[0]
    assert len(record["before_resets"]) == 1
    assert record["before_resets"][0] == captured["pre_reset"]
    assert record["E"] == captured["post_reset"]["E"]
    assert record["E"] != captured["pre_reset"]["E"]


@pytest.mark.parametrize("name,builder", list(scenarios.SCENARIOS.items()))
def test_scenario_builders_run_seven_steps_finite_and_change_fields(
    request, name, builder
):
    """
    Every scenario builder in `tests/composition/scenarios.py` runs 7 steps with
    finite E and H, and changes E or H relative to the same builder with the
    module left out.
    """
    plugin = _conftest_plugin(request)
    solver_on, elements_on, description = builder(include_module=True)
    solver_off, elements_off, _ = builder(include_module=False)
    assert isinstance(description, str) and description

    scenarios.step_scenario(solver_on, elements_on, n_steps=7)
    scenarios.step_scenario(solver_off, elements_off, n_steps=7)

    assert np.all(np.isfinite(solver_on.E.array)), f"{name}: non-finite E"
    assert np.all(np.isfinite(solver_on.H.array)), f"{name}: non-finite H"

    e_equal = np.array_equal(solver_on.E.array, solver_off.E.array)
    h_equal = np.array_equal(solver_on.H.array, solver_off.H.array)
    assert not (e_equal and h_equal), f"{name}: module did not change E or H"

    rec_on = plugin._solver_record(solver_on)
    rec_off = plugin._solver_record(solver_off)
    assert rec_on["E"] != rec_off["E"] or rec_on["H"] != rec_off["H"]


def test_step_digest_json_records_canonical_magnitude_fields(request, tmp_path):
    """
    `--step-digest` writes `E_l2`, `H_l2`, `J_l2`, `aux_l2`, `E_maxabs`,
    `H_maxabs` (and `M_l2` only when `M` exists) as plain floats, including `NaN`.
    """
    holder = {}

    def build_and_step():
        solver, elements, _ = scenarios.dispersive_e(include_module=True)
        scenarios.step_scenario(solver, elements, n_steps=5)
        holder["solver"] = solver

    payload = _run_with_digest_tracking(request, tmp_path / "mag_out", build_and_step)
    rec = payload[request.node.nodeid][0]
    solver = holder["solver"]

    expected_e_l2 = float(np.linalg.norm(solver.E.array.astype(np.float64).ravel()))
    expected_h_l2 = float(np.linalg.norm(solver.H.array.astype(np.float64).ravel()))
    expected_j_l2 = float(np.linalg.norm(solver.J.array.astype(np.float64).ravel()))
    expected_e_max = float(np.max(np.abs(solver.E.array.astype(np.float64))))
    expected_h_max = float(np.max(np.abs(solver.H.array.astype(np.float64))))

    assert isinstance(rec["E_l2"], float)
    assert rec["E_l2"] == pytest.approx(expected_e_l2, rel=1e-15)
    assert rec["H_l2"] == pytest.approx(expected_h_l2, rel=1e-15)
    assert rec["J_l2"] == pytest.approx(expected_j_l2, rel=1e-15)
    assert rec["E_maxabs"] == pytest.approx(expected_e_max, rel=1e-15)
    assert rec["H_maxabs"] == pytest.approx(expected_h_max, rel=1e-15)
    assert rec["aux_l2"] > 0.0
    assert "M_l2" not in rec
    assert not any(k.endswith(("_l2_raw", "_maxabs_raw")) for k in rec)

    # NaN in a field array serializes as JSON NaN and reloads as float('nan')
    def build_with_nan():
        s_nan, _, _ = scenarios.dispersive_e(include_module=False)
        s_nan.E.array[0] = np.nan

    nan_payload = _run_with_digest_tracking(
        request, tmp_path / "mag_nan", build_with_nan
    )
    nan_rec = nan_payload[request.node.nodeid][0]
    assert np.isnan(nan_rec["E_l2"])
    assert np.isnan(nan_rec["E_maxabs"])


def test_compare_step_digests_mag_rel_diff_1e16_not_canonical_mismatch(tmp_path):
    """
    Two synthetic digest sides with identical digests and `E_l2` differing by
    1e-16 relative report `max_rel_mag_diff` around 1e-16 and no canonical mismatch.
    """
    compare_script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "studies"
        / "step-registry"
        / "compare_step_digests.py"
    )
    nodeid = "tests/test_synthetic.py::test_mag_1e16"
    base_e_l2 = 500.0
    rel_eps = 1e-16

    rec_a = {
        "cells": [8, 8, 8],
        "E": "deadbeef",
        "E_raw": "deadbeef",
        "H": "cafebabe",
        "H_raw": "cafebabe",
        "J": "00000000",
        "J_raw": "00000000",
        "aux": "11111111",
        "aux_raw": "11111111",
        "E_l2": base_e_l2,
        "H_l2": 12.5,
        "J_l2": 0.0,
        "aux_l2": 3.25,
        "E_maxabs": 40.0,
        "H_maxabs": 2.0,
        "n_aux_arrays": 1,
        "before_resets": [],
    }
    rec_b = dict(rec_a)
    rec_b["E_l2"] = base_e_l2 - base_e_l2 * rel_eps

    dir_a = tmp_path / "side_a"
    dir_b = tmp_path / "side_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "digest.json").write_text(json.dumps({nodeid: [rec_a]}), encoding="utf-8")
    (dir_b / "digest.json").write_text(json.dumps({nodeid: [rec_b]}), encoding="utf-8")

    out_path = tmp_path / "summary_1e16.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(compare_script),
            str(dir_a),
            str(dir_b),
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    summary = json.loads(out_path.read_text(encoding="utf-8"))

    assert summary["exit_code"] == 0
    assert summary["n_different"] == 0
    assert summary["different"] == []
    assert summary["n_equal"] == 1
    assert summary["n_raw_only"] == 0
    assert summary["max_rel_mag_diff"][nodeid] == pytest.approx(
        rel_eps, rel=0.5, abs=0.0
    )
    assert summary["max_rel_mag_diff"][nodeid] > 0.0
    assert summary["mag_diff_keys"][nodeid] == "E_l2"


def test_compare_step_digests_mag_rel_diff_1e3_and_stdout_ranking(tmp_path):
    """
    Two synthetic digest sides differing by 1e-3 relative in `E_l2` report
    `max_rel_mag_diff` of 1e-3, pick the maximum across keys, and print a
    descending table of canonical mismatches to stdout.
    """
    compare_script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "studies"
        / "step-registry"
        / "compare_step_digests.py"
    )
    node_small = "tests/test_synthetic.py::test_mag_1e3"
    node_large = "tests/test_synthetic.py::test_mag_2e1"
    base_e_l2 = 250.0

    base_rec = {
        "cells": [8, 8, 8],
        "E": "aaa111",
        "E_raw": "aaa111",
        "H": "bbb222",
        "H_raw": "bbb222",
        "J": "ccc333",
        "J_raw": "ccc333",
        "aux": "ddd444",
        "aux_raw": "ddd444",
        "E_l2": base_e_l2,
        "H_l2": 50.0,
        "J_l2": 0.0,
        "aux_l2": 1.0,
        "E_maxabs": 25.0,
        "H_maxabs": 5.0,
        "n_aux_arrays": 1,
        "before_resets": [],
    }
    rec_small_b = dict(base_rec)
    rec_small_b["E"] = "aaa111_diff"
    rec_small_b["E_raw"] = "aaa111_diff"
    rec_small_b["E_l2"] = base_e_l2 * (1.0 - 1e-3)
    rec_small_b["H_l2"] = 50.0 * (1.0 - 1e-6)

    rec_large_b = dict(base_rec)
    rec_large_b["H"] = "bbb222_diff"
    rec_large_b["H_raw"] = "bbb222_diff"
    rec_large_b["H_l2"] = 50.0 * (1.0 - 0.2)

    dir_a = tmp_path / "side_a"
    dir_b = tmp_path / "side_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "digest.json").write_text(
        json.dumps({node_small: [base_rec], node_large: [base_rec]}),
        encoding="utf-8",
    )
    (dir_b / "digest.json").write_text(
        json.dumps({node_small: [rec_small_b], node_large: [rec_large_b]}),
        encoding="utf-8",
    )

    out_path = tmp_path / "summary_1e3.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(compare_script),
            str(dir_a),
            str(dir_b),
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    summary = json.loads(out_path.read_text(encoding="utf-8"))

    assert summary["exit_code"] == 1
    assert summary["n_different"] == 2
    assert summary["max_rel_mag_diff"][node_small] == pytest.approx(1e-3, rel=1e-6)
    assert summary["mag_diff_keys"][node_small] == "E_l2"
    assert summary["max_rel_mag_diff"][node_large] == pytest.approx(0.2, rel=1e-6)
    assert summary["mag_diff_keys"][node_large] == "H_l2"

    # Stdout table must list node_large (0.2) before node_small (1e-3)
    pos_large = proc.stdout.find(node_large)
    pos_small = proc.stdout.find(node_small)
    assert pos_large != -1 and pos_small != -1
    assert pos_large < pos_small


def test_compare_step_digests_mag_missing_key_does_not_crash(tmp_path):
    """
    A missing magnitude key on one side does not crash `compare_step_digests.py`
    and reports `inf` for that key without triggering a canonical digest failure.
    """
    compare_script = (
        pathlib.Path(__file__).resolve().parents[1]
        / "studies"
        / "step-registry"
        / "compare_step_digests.py"
    )
    node_missing_key = "tests/test_synthetic.py::test_mag_missing_key"
    node_no_mag = "tests/test_synthetic.py::test_mag_none_present"

    rec_full = {
        "cells": [6, 6, 6],
        "E": "aaa",
        "E_raw": "aaa",
        "H": "bbb",
        "H_raw": "bbb",
        "J": "ccc",
        "J_raw": "ccc",
        "aux": "ddd",
        "aux_raw": "ddd",
        "E_l2": 10.0,
        "H_l2": 5.0,
        "J_l2": 0.0,
        "aux_l2": 1.0,
        "E_maxabs": 2.0,
        "n_aux_arrays": 1,
        "before_resets": [],
    }
    rec_partial = dict(rec_full)
    del rec_partial["E_maxabs"]

    rec_bare = {
        "cells": [6, 6, 6],
        "E": "aaa",
        "E_raw": "aaa",
        "H": "bbb",
        "H_raw": "bbb",
        "J": "ccc",
        "J_raw": "ccc",
        "aux": "ddd",
        "aux_raw": "ddd",
        "n_aux_arrays": 1,
        "before_resets": [],
    }

    dir_a = tmp_path / "side_a"
    dir_b = tmp_path / "side_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "digest.json").write_text(
        json.dumps({node_missing_key: [rec_full], node_no_mag: [rec_bare]}),
        encoding="utf-8",
    )
    (dir_b / "digest.json").write_text(
        json.dumps({node_missing_key: [rec_partial], node_no_mag: [rec_bare]}),
        encoding="utf-8",
    )

    out_path = tmp_path / "summary_missing_key.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(compare_script),
            str(dir_a),
            str(dir_b),
            "--out",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    summary = json.loads(out_path.read_text(encoding="utf-8"))

    assert summary["exit_code"] == 0
    assert summary["n_different"] == 0
    assert np.isinf(summary["max_rel_mag_diff"][node_missing_key])
    assert summary["mag_diff_keys"][node_missing_key] == "E_maxabs"
    assert summary["max_rel_mag_diff"][node_no_mag] == 0.0
    assert summary["mag_diff_keys"][node_no_mag] is None
