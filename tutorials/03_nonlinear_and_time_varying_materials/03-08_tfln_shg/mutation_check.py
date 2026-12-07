# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Mutation evidence for ``tests/test_tut_03_08_tfln_shg.py``: apply each mutation to ``tfln_model.py`` (or the test
data), run the test it targets, and record that it FAILS; then restore the file. Run from the repository root:

    python tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg/mutation_check.py

Writes ``data/mutation_check.json`` (test, mutation, outcome). A mutation that still passes is reported as
``SURVIVED`` and the script exits with status 1.
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = HERE / "tfln_model.py"
TEST = ROOT / "tests" / "test_tut_03_08_tfln_shg.py"

MUTATIONS = [
    (
        "test_solve_modes_neff_target",
        "solve_modes ignores neff_target",
        ROOT / "wakis" / "mode_solver.py",
        "    if neff_target is None:\n        sigma",
        "    if True:\n        sigma",
    ),
    (
        "test_cmt_efficiency_plane_wave_limit",
        "eta without the 1/2",
        MODEL,
        "return (0.5 * omega_pump * epsilon_0 * abs(ovl)) ** 2",
        "return (omega_pump * epsilon_0 * abs(ovl)) ** 2",
    ),
    (
        "test_cmt_efficiency_plane_wave_limit",
        "d = chi2 instead of chi2/2 in the overlap",
        MODEL,
        "d = 0.5 * np.asarray(chi2)",
        "d = 1.0 * np.asarray(chi2)",
    ),
    (
        "test_xcut_tensor_in_grid_frame",
        "identity crystal-to-grid rotation",
        MODEL,
        "R_XCUT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])",
        "R_XCUT = np.eye(3)",
    ),
    (
        "test_miller_scaling",
        "Miller with chi = n instead of n^2 - 1",
        MODEL,
        "chi_in = (e1 - 1.0) if comp == \"33\" else (o1 - 1.0)\n        return (e2 - 1.0) * chi_in**2",
        "chi_in = np.sqrt(e1) if comp == \"33\" else np.sqrt(o1)\n        return np.sqrt(e2) * chi_in**2",
    ),
    (
        "test_te00_selection_and_bounds",
        "take the first SH mode instead of the TE00 test",
        MODEL,
        "        te0 = [p for p in pairs if is_te00(p[1])]",
        "        te0 = pairs[:1]",
    ),
    (
        "test_cross_section_equals_3d_plane",
        "cross-section with 2 cells of 1.5 h along z",
        MODEL,
        "nx + 1,\n            ny + 1,\n            4,",
        "nx + 1,\n            ny + 1,\n            3,",
    ),
    (
        "test_td_matches_cmt_and_converges",
        "CMT coupling without the 1/2",
        MODEL,
        "return -1j * 0.5 * omega * epsilon_0 * ovl * np.exp(-1j * dbeta * zp)",
        "return -1j * omega * epsilon_0 * ovl * np.exp(-1j * dbeta * zp)",
    ),
    (
        "test_td_matches_cmt_and_converges",
        "wrong sign of the mismatch phase under the CMT integral",
        MODEL,
        "seg = (np.exp(1j * dbeta * zr) - np.exp(1j * dbeta * zl)) / (1j * dbeta)",
        "seg = (np.exp(-1j * dbeta * zr) - np.exp(-1j * dbeta * zl)) / (-1j * dbeta)",
    ),
    (
        "test_td_tuning_follows_cmt",
        "5 % error in the phase mismatch",
        MODEL,
        "dbeta = r[\"beta_2w\"] - 2 * r[\"beta_w\"]",
        "dbeta = 1.05 * (r[\"beta_2w\"] - 2 * r[\"beta_w\"])",
    ),
]


def run_test(name):
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"{TEST}::{name}"]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).returncode


def main():
    rows = []
    for test, label, path, old, new in MUTATIONS:
        src = path.read_text()
        if src.count(old) != 1:
            rows.append({"test": test, "mutation": label, "outcome": "NOT APPLIED (pattern not unique)"})
            continue
        base = run_test(test)
        try:
            path.write_text(src.replace(old, new))
            mutated = run_test(test)
        finally:
            path.write_text(src)
        outcome = "KILLED" if (base == 0 and mutated != 0) else ("SURVIVED" if mutated == 0 else "BASE FAILS")
        rows.append({"test": test, "mutation": label, "outcome": outcome})
        print(f"{outcome:9s} {test}: {label}", flush=True)
    (HERE / "data" / "mutation_check.json").write_text(json.dumps(rows, indent=1))
    sys.exit(0 if all(r["outcome"] == "KILLED" for r in rows) else 1)


if __name__ == "__main__":
    main()
