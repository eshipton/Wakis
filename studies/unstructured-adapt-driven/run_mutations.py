# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Mutation verification script for driven S-parameter adaptive refinement (§6 of Brief W5-1).

Monkeypatches the named helpers of `wakis.unstructured.adapt`,
`wakis.unstructured.adapt_driven`, `wakis.unstructured.freqdomain`, and
`wakis.unstructured.waveguide_refs` at call time and runs the target tests in
`tests/test_124_unstructured_adapt_driven.py` in-process via `pytest.main`.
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
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from wakis.unstructured import adapt, adapt_driven, freqdomain, waveguide_refs
from wakis.unstructured.improve import constraint_faces
from wakis.unstructured.mesh import SimplexMesh

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TEST_FILE = os.path.join(ROOT, "tests", "test_124_unstructured_adapt_driven.py")


def _md1_ascending_dorfler(eta2):
    """MD1: Sort error indicators ascending instead of descending in dorfler_mark."""
    return np.argsort(eta2, kind="stable")


_ORIG_BISECT = adapt_driven.bisect


def _md2_move_old_nodes_bisect(mesh, marked, *args, **kwargs):
    """
    MD2: After real bisection, move every old node that lies on no constraint
    face by 0.05 * (shortest input edge) * uniform(-1, 1) and rebuild SimplexMesh.
    """
    new_mesh, info = _ORIG_BISECT(mesh, marked, *args, **kwargs)
    n_old = mesh.n_nodes
    cf = constraint_faces(mesh)
    cf_nodes = np.unique(mesh.faces[cf].ravel())
    free_old = np.ones(n_old, dtype=bool)
    free_old[cf_nodes] = False
    idx_move = np.flatnonzero(free_old)
    if idx_move.size > 0:
        h_min_in = float(np.min(mesh.edge_length))
        rng = np.random.default_rng(0)
        nodes = new_mesh.nodes.copy()
        nodes[idx_move] += (
            0.05 * h_min_in * rng.uniform(-1.0, 1.0, size=(idx_move.size, 3))
        )
        new_mesh = SimplexMesh(nodes, new_mesh.cells, new_mesh.cell_tags)
    return new_mesh, info


def _md3a_no_hf_face_weights(h_F, mu_F, k0_sq, eps_F):
    """MD3a: Drop face diameter h_F from face residual weights."""
    ones = np.ones_like(h_F)
    return ones * mu_F, ones * (k0_sq / eps_F)


def _md3b_opposite_port_sign(n_cross_h, i_net_a, e_t_q, omega):
    """MD3b: Flip the sign of the modal current data term in the port residual."""
    return n_cross_h - 1j * omega * mu_0 * i_net_a * e_t_q


def _md4_conjugate_system(K, M1, wyw, omega):
    """MD4: Return K - omega^2 M1 - j omega wyw = conj(A) (RHS unchanged)."""
    return K - (omega**2) * M1 - 1j * omega * wyw


def _md5_tm_admittance(beta, omega, _mu_r):
    """MD5: Return omega * eps_0 / beta (TM formula instead of TE admittance)."""
    return float(omega * eps_0 / beta)


_ORIG_COUPLING = waveguide_refs.iris_coupling_matrix


def _md6_zero_resonant_coupling(a_m, x1_m, m_max, n_max=None):
    """MD6: Set Am == Bn resonant entries of iris_coupling_matrix to 0."""
    c_mat = _ORIG_COUPLING(a_m, x1_m, m_max, n_max).copy()
    a = float(a_m)
    w = a - float(x1_m)
    m_cnt, n_cnt = c_mat.shape
    am = np.arange(1, m_cnt + 1, dtype=float)[:, None] * (np.pi / a)
    bn = np.arange(1, n_cnt + 1, dtype=float)[None, :] * (np.pi / w)
    eq = np.abs(am - bn) <= 1e-11 * np.maximum(am, bn)
    c_mat[eq] = 0.0
    return c_mat


_ORIG_DELTA_S_CONV = adapt_driven.delta_s_converged


def _md8_ignore_min_converged(
    values,
    tol,
    min_passes=2,
    min_converged_passes=2,
):
    """MD8: Ignore min_converged_passes (always check only the last 1 pass)."""
    return _ORIG_DELTA_S_CONV(
        values, tol, min_passes=min_passes, min_converged_passes=1
    )


MUTATIONS = [
    (
        "MD1",
        (adapt, "_dorfler_order"),
        _md1_ascending_dorfler,
        ["test_a1_adaptive_vs_uniform"],
        "ascending Dorfler marks low-indicator cells -> A1 (b1), (b3) fail",
    ),
    (
        "MD2",
        (adapt_driven, "bisect"),
        _md2_move_old_nodes_bisect,
        ["test_n1_nesting", "test_n2_ds_identity"],
        "perturbing old interior nodes breaks N1 bitwise nesting and N2 dS identity",
    ),
    (
        "MD3a",
        (adapt_driven, "_drv_face_weights"),
        _md3a_no_hf_face_weights,
        ["test_i1_scaling"],
        "dropping h_F breaks I1 cellwise scaling by factor s",
    ),
    (
        "MD3b",
        (adapt_driven, "_drv_port_residual"),
        _md3b_opposite_port_sign,
        ["test_i2_port_term"],
        "wrong sign on port data term gives O(h) ratio ~ 0.5 > 0.25 in I2",
    ),
    (
        "MD4",
        (freqdomain, "_drv_system"),
        _md4_conjugate_system,
        ["test_d1_empty_guide"],
        "conj(A) gives S11 -> -2 and S21 -> -exp(+j beta L) -> D1 power/convention fail",
    ),
    (
        "MD5",
        (freqdomain, "_te_admittance"),
        _md5_tm_admittance,
        ["test_d1_empty_guide"],
        "TM admittance mismatches port -> D1 h-halving convergence ratio ~ 1 fails",
    ),
    (
        "MD6",
        (waveguide_refs, "iris_coupling_matrix"),
        _md6_zero_resonant_coupling,
        ["test_m1_coupling"],
        "zeroing Am == Bn entries fails M1 at (m=9, n=5)",
    ),
    (
        "MD8",
        (adapt_driven, "delta_s_converged"),
        _md8_ignore_min_converged,
        ["test_c0_delta_s_converged"],
        "ignoring min_converged_passes fails C0 at prefix of length 3",
    ),
]


def _extract_failure_summary(output: str) -> str:
    """Extract a concise one-line failure reason from pytest output."""
    for line in output.splitlines():
        s = line.strip()
        if s.startswith(("E   AssertionError:", "E   ValueError:")):
            msg = re.sub(r"^E\s+", "", s)
            return msg[:95]
    for line in output.splitlines():
        s = line.strip()
        if s.startswith("E   "):
            return re.sub(r"^E\s+", "", s)[:95]
    return "non-zero exit"


def main() -> int:
    rows = []
    all_caught = True

    for mu_id, (target_obj, attr_name), patch_fn, tests, predicted in MUTATIONS:
        orig_fn = getattr(target_obj, attr_name)
        setattr(target_obj, attr_name, patch_fn)
        observed_parts = []
        caught_this_mu = True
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
                                "-m",
                                "slow or not slow",
                                "-p",
                                "no:cacheprovider",
                            ]
                        )
                    )
                out = buf.getvalue()
                if code == 0:
                    caught_this_mu = False
                    observed_parts.append(f"{tname}: SURVIVED (exit 0)")
                else:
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
