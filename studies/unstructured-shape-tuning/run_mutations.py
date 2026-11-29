# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Mutation verification script for `wakis.unstructured.shape` and
`wakis.unstructured.tuning` (§6 of Brief W5-2).

Monkeypatches private helpers at call time and runs the target tests in
`tests/test_132_unstructured_shape_tuning.py` in-process via `pytest.main`.
Prints a summary table `mutation | target tests | predicted | observed` and
exits with code 1 if any mutation is not caught.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from wakis.unstructured import shape, tuning

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEST_FILE = os.path.join(ROOT, "tests", "test_132_unstructured_shape_tuning.py")

_ORIG_GRAM_DERIVATIVE = shape._gram_derivative
_ORIG_ADJOINT_FIELD = shape.ShapeProblem._adjoint_field
_ORIG_STIFFNESS_WEIGHT = shape._stiffness_weight
_ORIG_ASSEMBLE_SECOND = shape.ShapeProblem.assemble_second_derivative


def _mu1_zero_volume_derivative(vol, D):
    """MU1: _volume_derivative returns zeros."""
    return np.zeros_like(vol)


def _mu2_flip_gram_derivative(g, D):
    """MU2: _gram_derivative with the opposite sign."""
    return -_ORIG_GRAM_DERIVATIVE(g, D)


def _mu3_conjugate_adjoint_field(self, lu, q):
    """MU3: _adjoint_field returns the complex conjugate."""
    return np.conj(_ORIG_ADJOINT_FIELD(self, lu, q))


def _mu4_no_interior_solve(L, mask, values):
    """MU4: _extend_interior returns the Dirichlet data with zeros elsewhere."""
    return np.where(np.asarray(mask, dtype=bool), np.asarray(values, dtype=float), 0.0)


def _mu5_flip_stiffness_exponent(vol, stiffen):
    """MU5: _stiffness_weight with the exponent sign flipped."""
    return _ORIG_STIFFNESS_WEIGHT(vol, -float(stiffen))


def _mu6_pick_argmin_expansion(residuals):
    """MU6: _pick_expansion returns argmin instead of argmax."""
    return int(np.argmin(residuals))


def _mu7_zero_second_order_terms(dp, terms2):
    """MU7: _second_order_terms returns zeros."""
    K2_hat, M2_hat = terms2
    return np.zeros_like(K2_hat[0, 0]), np.zeros_like(M2_hat[0, 0])


def _mu8_subtract_port_term(self, f_hz, K, M):
    """MU8: ShapeProblem.system_matrix with the port term subtracted."""
    w = 2.0 * np.pi * float(f_hz)
    Y = self.port_admittance(f_hz)
    port_term = self._W_csc @ sp.diags(1j * w * Y) @ self._W_csc.T
    return (K - (w**2) * M - port_term).tocsc()


def _mu9_zero_mixed_second_derivative(self, vel_a, vel_b, nodes_m=None):
    """MU9: assemble_second_derivative returns zero matrices when vel_a is not vel_b."""
    if vel_a is not vel_b:
        K0, M0 = self.assemble(nodes_m=nodes_m)
        return 0.0 * K0, 0.0 * M0
    return _ORIG_ASSEMBLE_SECOND(self, vel_a, vel_b, nodes_m=nodes_m)


MUTATIONS = [
    (
        "MU1",
        (shape, "_volume_derivative"),
        _mu1_zero_volume_derivative,
        [
            "test_e2_element_first_derivative_vs_complex_step",
            "test_e3_derivative_identities",
        ],
        "dMe and dKe lose dvol term: E2 fails by O(1); E3 dilation fails",
    ),
    (
        "MU2",
        (shape, "_gram_derivative"),
        _mu2_flip_gram_derivative,
        ["test_e2_element_first_derivative_vs_complex_step"],
        "dGam sign flipped: E2 fails by O(1)",
    ),
    (
        "MU3",
        (shape.ShapeProblem, "_adjoint_field"),
        _mu3_conjugate_adjoint_field,
        ["test_g1_direct_vs_adjoint_and_identities"],
        "adjoint field conjugated: G1 fails by O(1) on resonance flank",
    ),
    (
        "MU4",
        (shape, "_extend_interior"),
        _mu4_no_interior_solve,
        ["test_v1_laplace_affine_and_constant_reproduction"],
        "no interior Laplace solve: V1 fails by size of affine field",
    ),
    (
        "MU5",
        (shape, "_stiffness_weight"),
        _mu5_flip_stiffness_exponent,
        ["test_v3_local_bisection_stiffening"],
        "small elements softened: V3 Frobenius gradient ratio > 1",
    ),
    (
        "MU6",
        (tuning, "_pick_expansion"),
        _mu6_pick_argmin_expansion,
        ["test_t0_nominal_band_convergence"],
        "argmin picks converged centre frequency: converged=False, T0 fails",
    ),
    (
        "MU7",
        (tuning, "_second_order_terms"),
        _mu7_zero_second_order_terms,
        [
            "test_t3_matrix_truncation_order",
            "test_t1_resonance_tracking_and_structure",
        ],
        "matrix model first order O(dp^2): T3 slope ~ 2; T1 at |k|=2",
    ),
    (
        "MU8",
        (shape.ShapeProblem, "system_matrix"),
        _mu8_subtract_port_term,
        [
            "test_c2_unitarity_and_reciprocity",
            "test_c1_empty_guide_phase_convention",
        ],
        "port term subtracted (A -> conj A): C2 unitarity and C1 fail by O(1)",
    ),
    (
        "MU9",
        (shape.ShapeProblem, "assemble_second_derivative"),
        _mu9_zero_mixed_second_derivative,
        ["test_e4_mixed_second_derivative_vs_fd"],
        "off-diagonal second derivative zeroed: E4 fails with rel error 1",
    ),
]


def _extract_failure_summary(output: str) -> str:
    """Extract a concise one-line failure reason from pytest output."""
    for line in output.splitlines():
        s = line.strip()
        if s.startswith(("E   AssertionError:", "E   ValueError:")):
            msg = re.sub(r"^E\s+", "", s)
            return msg[:90]
    for line in output.splitlines():
        s = line.strip()
        if s.startswith("E   assert "):
            return re.sub(r"^E\s+", "", s)[:90]
    for line in output.splitlines():
        s = line.strip()
        if s.startswith("E   "):
            return re.sub(r"^E\s+", "", s)[:90]
    return "non-zero exit"


def main() -> int:
    rows = []
    all_caught = True

    for mu_id, (target_obj, attr_name), patch_fn, tests, predicted in MUTATIONS:
        orig_fn = getattr(target_obj, attr_name)
        setattr(target_obj, attr_name, patch_fn)
        observed_parts = []
        caught_this_mu = False
        try:
            for tname in tests:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    code = int(
                        pytest.main(
                            [
                                f"{TEST_FILE}::{tname}",
                                "-q",
                                "--tb=short",
                                "-p",
                                "no:cacheprovider",
                            ]
                        )
                    )
                out = buf.getvalue()
                if code == 0:
                    observed_parts.append(f"{tname}: SURVIVED (exit 0)")
                else:
                    caught_this_mu = True
                    reason = _extract_failure_summary(out)
                    observed_parts.append(f"{tname}: KILLED ({reason})")
        finally:
            setattr(target_obj, attr_name, orig_fn)

        if not caught_this_mu:
            all_caught = False
        rows.append(
            (
                mu_id,
                ", ".join(tests),
                predicted,
                "; ".join(observed_parts),
            )
        )

    header = ("mutation", "target tests", "predicted", "observed")
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(4)]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    print(fmt.format(*header))
    print(sep)
    for r in rows:
        print(fmt.format(*r))

    if not all_caught:
        print("\nERROR: One or more mutations survived!", file=sys.stderr)
        return 1
    print(f"\nAll {len(rows)} mutations caught.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
