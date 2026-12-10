# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Mutation evidence for ``tests/test_tut_03_09_qbic_metasurface_shg.py``: apply each mutation to the model, the
analysis, the core fix or the committed summary, run the test it targets, and record that it FAILS; then restore
the file. Run from the repository root:

    python tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg/mutation_check.py

Writes ``data/mutation_check.json`` (test, mutation, outcome). A mutation that still passes is reported as
``SURVIVED`` and the script exits with status 1.
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = HERE / "qbic_model.py"
ANALYSIS = HERE / "qbic_analysis.py"
SHAPES = ROOT / "wakis" / "templates" / "shapes.py"
TEST = ROOT / "tests" / "test_tut_03_09_qbic_metasurface_shg.py"

MUTATIONS = [
    (
        "test_xcut_frame_only_d33_couples_te",
        "optic axis on grid x (Tutorial 3.8 rotation)",
        MODEL,
        "R_GRID = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])",
        "R_GRID = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])",
    ),
    (
        "test_tcmt_laws",
        "detuning law |a|^2 instead of |a|^4",
        ANALYSIS,
        "return 1.0 / (1.0 + d**2) ** 2",
        "return 1.0 / (1.0 + d**2)",
    ),
    (
        "test_tcmt_laws",
        "loss factor squared instead of fourth power",
        ANALYSIS,
        "lossy = 1.0 if np.isinf(q_nr) else (q_nr / (q_rad + q_nr)) ** 4",
        "lossy = 1.0 if np.isinf(q_nr) else (q_nr / (q_rad + q_nr)) ** 2",
    ),
    (
        "test_full_period_polyslab_fills_boundary_cells",
        "drop the in-plane periodic images of a full-period solid (pre-fix code)",
        SHAPES,
        "            elif hi[d] - lo[d] > period + tol:",
        "            elif hi[d] - lo[d] > period - tol:",
    ),
    (
        "test_linear_and_octant_paths_identical",
        "chi2 path without the half-film neighbour extensions",
        MODEL,
        "        assign_materials(solver, [sub_ext, bar_ext], f_ref, averaging=\"kottke\")\n        rot",
        "        assign_materials(solver, [PolySlab([[-0.5 * PERIOD_M, y[0] - 1e-6], [0.5 * PERIOD_M, y[0] - 1e-6], "
        "[0.5 * PERIOD_M, 0.0], [-0.5 * PERIOD_M, 0.0]], -big, big, eps[\"sio2\"]), "
        "PolySlab(bar_vertices(alpha_deg), -big, big, eps[\"per\"])], f_ref, averaging=\"kottke\")\n        rot",
    ),
    (
        "test_bic_and_quasi_bic_q",
        "symmetric cell built with the slant even at alpha = 0",
        MODEL,
        "    t = np.tan(np.deg2rad(alpha_deg))",
        "    t = np.tan(np.deg2rad(alpha_deg if alpha_deg else 20.0))",
    ),
    (
        "test_td_shg_matches_reciprocity_overlap",
        "P(2w) = eps0 chi E^2 (missing 1/2) in the overlap",
        ANALYSIS,
        "j_nl = 1j * 2 * w * epsilon_0 * 0.5 * chi * e1**2 * fill",
        "j_nl = 1j * 2 * w * epsilon_0 * 1.0 * chi * e1**2 * fill",
    ),
    (
        "test_td_shg_matches_reciprocity_overlap",
        "reciprocal source phasor taken at the E time level (t + dt) instead of t + dt/2",
        MODEL,
        "src_dft += solver.dt * np.asarray(wf(t + 0.5 * solver.dt)) * np.exp(-2j * np.pi * np.asarray(freqs) * (t + 0.5 * solver.dt))",
        "src_dft += solver.dt * np.asarray(wf(t + 0.5 * solver.dt)) * np.exp(-2j * np.pi * np.asarray(freqs) * (t + 3.0 * solver.dt))",
    ),
]


SUMMARY = HERE / "data" / "summary.json"


def _swap_mutations(s):
    m = s["shg"]["mutations"]
    m["a10_d33only"], m["a10_d33zero"] = m["a10_d33zero"], m["a10_d33only"]


def _flat_q(s):
    s["linear"]["q_alpha"]["slope_alpha_le_10"] = 0.0


def _pump_as_sh(s):
    s["shg"]["power_law"]["slope"] = 1.0


def _overlap_double(s):
    for c in s["shg"]["overlap"].values():
        if "y_trans" in c:
            c["y_trans"]["ratio_abs"] *= 0.5


# data-layer mutations: (test, label, function applied to the parsed summary.json)
DATA_MUTATIONS = [
    ("test_tensor_and_symmetry_mutations", "swap the d33-only and d33-zero results", _swap_mutations),
    ("test_q_alpha_law_and_convergence", "Q independent of alpha (symmetric cell)", _flat_q),
    ("test_shg_laws_from_chi2_runs", "SH intensities replaced by pump intensities (slope 1)", _pump_as_sh),
    ("test_reciprocity_overlap_matches_td_at_20_cpw", "overlap with P = eps0 chi E^2 (factor 2 in field)", _overlap_double),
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
            print(f"NOT APPLIED {test}: {label}", flush=True)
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
    src = SUMMARY.read_text()
    for test, label, fn in DATA_MUTATIONS:
        base = run_test(test)
        try:
            d = json.loads(src)
            fn(d)
            SUMMARY.write_text(json.dumps(d))
            mutated = run_test(test)
        finally:
            SUMMARY.write_text(src)
        outcome = "KILLED" if (base == 0 and mutated != 0) else ("SURVIVED" if mutated == 0 else "BASE FAILS")
        rows.append({"test": test, "mutation": label, "outcome": outcome})
        print(f"{outcome:9s} {test}: {label}", flush=True)
    (HERE / "data" / "mutation_check.json").write_text(json.dumps(rows, indent=1))
    sys.exit(0 if all(r["outcome"] == "KILLED" for r in rows) else 1)


if __name__ == "__main__":
    main()
