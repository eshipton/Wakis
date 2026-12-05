# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Pytest and mutation suite for the multi-pole diamond effective host BFME/FME
reference solver (``bfme_diamond.py``).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import rfft

_STUDY_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STUDY_DIR.parents[1]
_SOLITON_DIR = _REPO_ROOT / "studies" / "nonlinear-periodic-soliton"
_MAPPING_DIR = _SOLITON_DIR / "mapping_check"

for _p in (str(_STUDY_DIR), str(_MAPPING_DIR), str(_SOLITON_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bfme_diamond as bd  # noqa: E402
import fwd_field as ff  # noqa: E402
import host_model  # noqa: E402
import run_periodic_soliton as r  # noqa: E402

TEST_N_T = 2**12
TEST_T_WINDOW_PS = 4.0
TEST_N_PASSES = 1
TEST_Z_MAX_MM_ONE_PASS = 0.2
PATCH_REL_TOL = 1.0e-12
LINEAR_REL_L2_TOL = 1.0e-6
MUTATION_MIN_REL_L2 = 1.0e-3
ROUNDOFF_TOL = 1.0e-12
LOCKED_BACKWARD_MIN_RATIO = 10.0


def test_diamond_host_patch_and_restore() -> None:
    """
    Verify that ``diamond_host_patch`` matches ``host_model.k_discrete`` on the mask and restores originals on exit.

    Checks that inside ``diamond_host_patch``:
    - ``fwd_setup(params)['k_d']`` equals ``host_model.k_discrete`` on ``setup['mask']``
      to ``< 1e-12`` relative;
    - all host Lorentz poles are attached to the patched ``KerrMaterial``;
    - lower-branch frequencies below the IR pole are excluded from ``passband``;
    and after exiting the ``with`` block, ``fwd_field._build_kerr_material`` and
    ``run_periodic_soliton.solve_discrete_k_grid`` are restored (``is`` identity check).
    """
    orig_build = ff._build_kerr_material
    orig_solve_k = r.solve_discrete_k_grid

    params = bd.build_params(
        n_t=TEST_N_T,
        t_window_ps=TEST_T_WINDOW_PS,
        n_passes=TEST_N_PASSES,
    )
    assert "provenance" in params and isinstance(params["provenance"], dict)
    assert len(params["host"]["poles"]) >= 2

    params_none = bd.build_params(
        variant="none",
        n_t=TEST_N_T,
        t_window_ps=TEST_T_WINDOW_PS,
        n_passes=TEST_N_PASSES,
    )
    assert params_none["f_R_raman"] == 0.0

    with bd.diamond_host_patch(
        params["host"],
        f_R=params["f_R_raman"],
        tau_1=params["tau_1_s"],
        tau_2=params["tau_2_s"],
        chi3=params["chi3_m2_v2"],
    ) as patch_info:
        assert ff._build_kerr_material is not orig_build
        assert r.solve_discrete_k_grid is not orig_solve_k

        mat = ff._build_kerr_material(params)
        assert len(mat.poles) == len(params["host"]["poles"])

        setup = ff.fwd_setup(params)
        mask = setup["mask"]
        k_d = setup["k_d"]
        w_k = setup["w_k"]
        assert np.any(mask)

        k_ref = host_model.k_discrete(
            params["host"],
            w_k[mask],
            params["dz_m"],
            params["dt_s"],
        )
        rel_err = float(np.max(np.abs(k_d[mask] - k_ref) / np.abs(k_ref)))
        assert rel_err < PATCH_REL_TOL

        # Frequencies below the IR pole lie on the lower polariton branch and must be excluded
        w_ir_max = float(patch_info["w_ir_max_rad_s"])
        below_ir = (w_k > 0.0) & (w_k < 0.5 * w_ir_max)
        if np.any(below_ir):
            assert not np.any(mask[below_ir])
            assert np.all(k_d[below_ir] == 0.0)

    assert ff._build_kerr_material is orig_build
    assert r.solve_discrete_k_grid is orig_solve_k


def test_linear_limit_and_continuous_k_mutation() -> None:
    """
    Verify exact linear FME propagation (``chi3 = 0``) to ``< 1e-6`` and mutation ``> 1e-3`` with ``k_continuous``.

    Propagates the launch pulse over one box pass ``L`` with ``chi3 = 0`` and
    compares the FME spectrum against ``exp(-i (k_d - omega * beta1) L)`` applied
    to the masked launch spectrum. Then mutates ``k_d`` to
    ``host_model.k_continuous`` (both via ``k_mode='continuous'`` and via an
    explicit patch of ``solve_discrete_k_grid``) and asserts that the relative
    L2 error exceeds ``1e-3``.
    """
    params = bd.build_params(
        n_t=TEST_N_T,
        t_window_ps=TEST_T_WINDOW_PS,
        n_passes=TEST_N_PASSES,
    )
    params["chi3_m2_v2"] = 0.0

    res_lin = bd.run_bfme(params, backward_locked=False)

    with bd.diamond_host_patch(
        params["host"],
        f_R=params["f_R_raman"],
        tau_1=params["tau_1_s"],
        tau_2=params["tau_2_s"],
        chi3=0.0,
    ):
        setup = ff.fwd_setup(params)

    mask = setup["mask"]
    k_d = setup["k_d"]
    w_k = setup["w_k"]
    b1 = float(params["beta1_s_m"])
    L = float(params["L_dom_m"])

    X0 = rfft(res_lin["E0_field"]) * mask
    prop_factor = np.where(
        mask,
        np.exp(-1j * (k_d - w_k * b1) * L),
        0.0j,
    )
    X_exact = X0 * prop_factor
    X_num = rfft(res_lin["pass_E"][0])

    rel_err_disc = float(np.linalg.norm(X_num - X_exact) / np.linalg.norm(X_exact))
    assert rel_err_disc < LINEAR_REL_L2_TOL

    # Mutation 1: k_mode="continuous" in fwd_setup
    res_cont_mode = bd.run_bfme(
        params,
        backward_locked=False,
        k_mode="continuous",
    )
    X_cont_mode = rfft(res_cont_mode["pass_E"][0])
    rel_err_cont_mode = float(
        np.linalg.norm(X_cont_mode - X_exact) / np.linalg.norm(X_exact)
    )
    assert rel_err_cont_mode > MUTATION_MIN_REL_L2

    # Mutation 2: second patch replacing k_d by host_model.k_continuous
    with bd.diamond_host_patch(
        params["host"],
        f_R=params["f_R_raman"],
        tau_1=params["tau_1_s"],
        tau_2=params["tau_2_s"],
        chi3=0.0,
    ):
        patched_disc = r.solve_discrete_k_grid

        def _mutated_k_continuous(material, omega_grid, dz, dt, omega_p=0.0):
            _, pb = patched_disc(material, omega_grid, dz, dt, omega_p=omega_p)
            w_arr = np.atleast_1d(np.asarray(omega_grid, dtype=float))
            with np.errstate(divide="ignore", invalid="ignore"):
                k_c = np.asarray(
                    host_model.k_continuous(params["host"], w_arr),
                    dtype=float,
                )
            pb_c = pb & np.isfinite(k_c) & (k_c > 0.0)
            return np.where(pb_c, k_c, 0.0), pb_c

        r.solve_discrete_k_grid = _mutated_k_continuous
        setup_mut = ff.fwd_setup(params)
        T = setup_mut["T"]
        A0 = (
            np.sqrt(float(params["I0_w_m2"])) * bd.sech(T / float(params["T0_s"]))
            + 0.0j
        )
        sol_mut = ff.solve_fwd_field(
            params,
            A0,
            f_R=params["f_R_raman"],
            coupling="yee",
            backward_locked=False,
            dz_scale=params["dz_scale"],
            n_passes=TEST_N_PASSES,
        )

    X_cont_patch = rfft(sol_mut["pass_E"][0])
    rel_err_cont_patch = float(
        np.linalg.norm(X_cont_patch - X_exact) / np.linalg.norm(X_exact)
    )
    assert rel_err_cont_patch > MUTATION_MIN_REL_L2


def test_locked_backward_term() -> None:
    """
    Verify that BFME and FME match to round-off at ``chi3 = 0`` and differ by ``> 10x`` at real ``chi3``.

    Runs one pass of BFME (``backward_locked=True``) and FME (``backward_locked=False``)
    first at ``chi3 = 0`` and then at the physical ``chi3`` from the Raman JSON,
    reports the relative pass-1 envelope peak difference, and asserts that the
    nonlinear difference exceeds ``10x`` the ``chi3 = 0`` difference.
    """
    params_zero = bd.build_params(
        n_t=TEST_N_T,
        t_window_ps=TEST_T_WINDOW_PS,
        n_passes=TEST_N_PASSES,
    )
    params_zero["chi3_m2_v2"] = 0.0

    res_bfme_0 = bd.run_bfme(params_zero, backward_locked=True)
    res_fme_0 = bd.run_bfme(params_zero, backward_locked=False)

    e_bfme_0 = res_bfme_0["pass_E"][0]
    e_fme_0 = res_fme_0["pass_E"][0]
    field_rel_diff_0 = float(
        np.linalg.norm(e_bfme_0 - e_fme_0) / np.linalg.norm(e_fme_0)
    )
    peak_rel_diff_0 = float(
        abs(res_bfme_0["envelope_peak"][0] - res_fme_0["envelope_peak"][0])
        / abs(res_fme_0["envelope_peak"][0])
    )
    assert field_rel_diff_0 <= ROUNDOFF_TOL
    assert peak_rel_diff_0 <= ROUNDOFF_TOL

    params_nl = bd.build_params(
        n_t=TEST_N_T,
        t_window_ps=TEST_T_WINDOW_PS,
        n_passes=TEST_N_PASSES,
    )
    res_bfme_nl = bd.run_bfme(params_nl, backward_locked=True)
    res_fme_nl = bd.run_bfme(params_nl, backward_locked=False)

    pk_bfme = float(res_bfme_nl["envelope_peak"][0])
    pk_fme = float(res_fme_nl["envelope_peak"][0])
    signed_rel_diff_nl = (pk_bfme - pk_fme) / pk_fme
    peak_rel_diff_nl = abs(signed_rel_diff_nl)

    print(
        f"Pass-1 envelope peak relative difference (BFME - FME) / FME = "
        f"{signed_rel_diff_nl:+.6e} (|rel_diff| = {peak_rel_diff_nl:.6e}, "
        f"chi3=0 rel_diff = {peak_rel_diff_0:.6e})"
    )

    floor_ref = max(peak_rel_diff_0, float(np.finfo(float).eps))
    assert peak_rel_diff_nl > LOCKED_BACKWARD_MIN_RATIO * floor_ref


def test_cli_output_and_none_variant(tmp_path: Path) -> None:
    """
    Smoke-test the ``bfme_diamond.py`` CLI writing ``DIR/bfme_<tag>.json``.

    Verifies that provenance, per-run pass arrays, the ``BFME - FME`` envelope
    peak difference, and ``f_R = 0`` for variant ``'none'`` are written to disk.
    """
    out_path = bd.main(
        [
            "--variants",
            "melchert,none",
            "--z-max-mm",
            str(TEST_Z_MAX_MM_ONE_PASS),
            "--n-t",
            str(TEST_N_T),
            "--t-window-ps",
            str(TEST_T_WINDOW_PS),
            "--no-backward-locked-too",
            "--workers",
            "1",
            "--tag",
            "pytest_smoke",
            "--out",
            str(tmp_path),
        ]
    )
    assert out_path == tmp_path / "bfme_pytest_smoke.json"
    assert out_path.exists()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert "provenance" in payload
    assert payload["variants"]["none"]["f_R"] == 0.0
    assert payload["params"]["none"]["f_R_raman"] == 0.0

    mel_block = payload["variants"]["melchert"]
    assert len(mel_block["bfme"]["z_m"]) == TEST_N_PASSES
    assert len(mel_block["fme"]["z_m"]) == TEST_N_PASSES
    diff_pk = mel_block["bfme_minus_fme"]["envelope_peak_diff"]
    assert len(diff_pk) == TEST_N_PASSES
    assert abs(diff_pk[0]) > 0.0
