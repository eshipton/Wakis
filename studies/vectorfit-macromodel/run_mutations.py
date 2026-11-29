# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Mutation verification suite for `wakis.vectorfit` and
`tests/test_131_vectorfit_passivity.py`.

Each mutation monkeypatches a single mathematical operation in `wakis.vectorfit`
in-process, runs its target tests via `pytest.main([..., "-q", "-p",
"no:cacheprovider"])`, prints `mutation | targets | predicted | observed`, and
exits with status 1 if the unmutated control fails or any mutation is not caught.
"""

import io
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout

import numpy as np
import pytest

import wakis.vectorfit as vf

TEST_FILE = "tests/test_131_vectorfit_passivity.py"


@contextmanager
def _patch_attr(obj, name, replacement):
    orig = getattr(obj, name)
    setattr(obj, name, replacement)
    try:
        yield
    finally:
        setattr(obj, name, orig)


@contextmanager
def _mutation_mb1():
    """MB1: Flip sign of the bottom-left C^T Q^-1 C block in Hamiltonian M."""
    orig = vf._hamiltonian_matrix

    def _flipped_hamiltonian(a_mat, b_mat, c_mat, d_mat):
        m_mat = orig(a_mat, b_mat, c_mat, d_mat).copy()
        n_x = a_mat.shape[0]
        m_mat[n_x:, :n_x] *= -1.0
        return m_mat

    with _patch_attr(vf, "_hamiltonian_matrix", _flipped_hamiltonian):
        yield


@contextmanager
def _mutation_mb2():
    """MB2: enforce_passivity returns its input unchanged."""

    def _noop_enforce(self, freqs_hz, margin=1e-3, max_iter=50, n_band=21):
        sigma_peak = self._global_sigma_peak(freqs_hz)
        info = {
            "method": "residue_perturbation",
            "n_iter": 0,
            "rms_change": 0.0,
            "max_change": 0.0,
            "sigma_peak_before": float(sigma_peak),
            "sigma_peak_after": float(sigma_peak),
        }
        return self, info

    with _patch_attr(vf.RationalModel, "enforce_passivity", _noop_enforce):
        yield


@contextmanager
def _mutation_mb3():
    """MB3: Partner residue in conjugate pair is not conjugated."""
    with _patch_attr(vf, "_partner_residue", lambda res: res):
        yield


@contextmanager
def _mutation_mb4():
    """MB4: Remove Euclidean column normalization before least-squares solve."""

    def _unscaled(mat):
        return mat, np.ones(mat.shape[1], dtype=float)

    with _patch_attr(vf, "_normalize_columns", _unscaled):
        yield


@contextmanager
def _mutation_mb5():
    """MB5: Swap roles of B and C for complex-conjugate pairs ([2 I; 0] on output)."""

    def _swapped_pair_blocks(res_real, res_imag, n_ports):
        eye = np.eye(n_ports, dtype=float)
        zeros = np.zeros((n_ports, n_ports), dtype=float)
        b_pair = np.vstack([res_real, res_imag])
        c_pair = np.hstack([2.0 * eye, zeros])
        return b_pair, c_pair

    with _patch_attr(vf, "_pair_state_space_blocks", _swapped_pair_blocks):
        yield


@contextmanager
def _mutation_mb6():
    """MB6: Use s = j*f instead of s = 2j*pi*f."""
    with _patch_attr(vf, "_laplace_s", lambda f: 1j * np.asarray(f, dtype=float)):
        yield


MUTATIONS = [
    (
        "MB1_hamiltonian_cqc_sign_flip",
        _mutation_mb1,
        ["test_p2_hamiltonian_crossings_and_violation_bands"],
        "C^T Q^-1 C sign flipped -> imaginary crossings shifted/lost in P2",
    ),
    (
        "MB2_enforce_passivity_noop",
        _mutation_mb2,
        ["test_p3_passivity_enforcement"],
        "enforce_passivity returns input -> is_passive() False (sigma_peak=1.04 > 1) in P3",
    ),
    (
        "MB3_partner_residue_unconjugated",
        _mutation_mb3,
        ["test_v1_exact_rational_recovery"],
        "partner residue not conjugated -> realness evaluate(-f)==conj(evaluate(f)) fails in V1",
    ),
    (
        "MB4_no_column_scaling",
        _mutation_mb4,
        ["test_v2_ladder_poles_and_conditioning"],
        "unscaled Cauchy vs constant columns (~1/|s| ~ 1e-10) -> cond >= 1e9 > 1e8 in V2",
    ),
    (
        "MB5_pair_b_c_swapped",
        _mutation_mb5,
        ["test_p1_state_space_realization"],
        "[2I; 0] on C instead of B flips sign of Im(R) term -> state-space mismatch in P1",
    ),
    (
        "MB6_s_without_two_pi",
        _mutation_mb6,
        ["test_v2_ladder_poles_and_conditioning", "test_v3_rc_load_convention"],
        "s = j*f instead of 2j*pi*f -> fitted poles off by factor 2*pi in V2, V3",
    ),
]


def _run_pytest_nodes(nodes):
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        rc = int(pytest.main([*nodes, "-q", "-s", "-p", "no:cacheprovider"]))
    return rc, buf.getvalue()


def _extract_observation(output, targets_caught):
    prefixes = (
        "V1: pole",
        "V2: pole",
        "V3: pole",
        "P1: state",
        "P2: n_",
        "P3: method",
        "E   assert ",
    )
    diag_lines = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefixes):
            diag_lines.append(stripped)
    status = "CAUGHT" if all(targets_caught) else "MISSED"
    detail = "; ".join(diag_lines[:3]) if diag_lines else "assertion failed"
    return f"{status} ({detail})"


def main():
    print("mutation | targets | predicted | observed")
    print("-" * 110)

    rc_ctrl, out_ctrl = _run_pytest_nodes([TEST_FILE])
    ctrl_obs = "ALL PASSED (rc=0)" if rc_ctrl == 0 else f"CONTROL FAILED (rc={rc_ctrl})"
    print(f"control_unmutated | all (8 tests) | all pass (rc=0) | {ctrl_obs}")
    if rc_ctrl != 0:
        print(out_ctrl)
        return 1

    all_caught = True
    for name, ctx_fn, target_tests, predicted in MUTATIONS:
        targets_caught = []
        combined_out = []
        with ctx_fn():
            for t_name in target_tests:
                node = f"{TEST_FILE}::{t_name}"
                rc, out = _run_pytest_nodes([node])
                targets_caught.append(rc != 0)
                combined_out.append(out)

        if not all(targets_caught):
            all_caught = False
        obs = _extract_observation("\n".join(combined_out), targets_caught)
        target_str = ", ".join(target_tests)
        print(f"{name} | {target_str} | {predicted} | {obs}")

    return 0 if all_caught else 1


if __name__ == "__main__":
    sys.exit(main())
