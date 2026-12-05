# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# SPDX-License-Identifier: Apache-2.0         #
# ########################################### #

"""Data-consistency and figure-generation tests for Tutorial 3.3 (diamond Raman soliton).

Verifies probe geometry, reduced trajectory archive consistency, model-ladder
telescoping, envelope-to-Maxwell Raman fraction mapping, discrete host shock
factor, and selective figure generation for Tutorial 3.3. Each positive check is
paired with a mutation test verifying that the assertion helper fails when its
inputs or formulas are perturbed.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import constants as const

REPO_ROOT = Path(__file__).resolve().parent.parent
TUT_DIR = (
    REPO_ROOT
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-03_soliton_maxwell_gnlse"
)
DATA_DIR = TUT_DIR / "data"
MAKE_FIGURES_PATH = TUT_DIR / "make_figures.py"

MELCHERT_RUN_TAGS = (
    "prod_dz25_melchert_z3",
    "prod_dz25_melchert_z6",
    "prod_dz12p5_melchert_z3",
    "prod_dz12p5_melchert_z6",
)

TABLE_TO_REDUCED_RUN = {
    "maxwell": "maxwell_z3",
    "gnlse_std": "gnlse_dz25_melchert_standard",
    "gnlse_mx1d": "gnlse_dz25_melchert_maxwell_1d",
    "fme": "fme_dz25_melchert_box100",
    "bfme": "bfme_dz25_melchert_box100",
    "bfme_fcut4": "bfme_dz25_melchert_box100_fcut4",
}

LADDER_MODEL_ORDER = (
    "gnlse_std",
    "gnlse_mx1d",
    "fme",
    "bfme",
    "bfme_fcut4",
    "maxwell",
)

LADDER_STEP_NAMES = (
    "shock 1 → p(Ω)",
    "envelope → real field (FME)",
    "+ locked backward (BFME)",
    "+ forward THG",
    "residual → Maxwell FIT",
)


@pytest.fixture(autouse=True, scope="module")
def _linked_study_data() -> None:
    """Copy the study files listed in ``data/links.json`` into the tutorial ``data/`` folder."""
    spec = importlib.util.spec_from_file_location("tutorial_data", TUT_DIR / "tutorial_data.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.link_study_data(DATA_DIR)


def _load_json(path: Path) -> dict[str, Any]:
    """Load and parse a UTF-8 JSON file.

    Parameters
    ----------
    path : Path
        Filesystem path to the JSON file.

    Returns
    -------
    dict
        Parsed JSON object.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def _load_make_figures_module():
    """Dynamically load Tutorial 3.3 ``make_figures.py`` as a module.

    Returns
    -------
    module
        Loaded Python module object for ``make_figures.py``.
    """
    spec = importlib.util.spec_from_file_location(
        "tut_03_03_make_figures", MAKE_FIGURES_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_probe_distances(
    metrics: dict[str, Any],
    metas_by_tag: dict[str, dict[str, Any]],
    pass_offset_fraction: float = 5.0 / 6.0,
) -> None:
    """Assert that recorded probe distances match ``(p + 5/6) L`` on the FIT grid.

    In the periodic box of length ``L = Nz * dz``, the pulse is launched at
    ``z_c = (Nz // 2) * dz`` and sampled at ``k_probe = Nz // 3``, so pass ``p``
    travels ``((k_probe - Nz // 2) mod Nz) * dz + p * L``, which equals
    ``(p + 5/6) L`` up to integer-node rounding (at most ``0.5 * dz``) and
    matches the discrete grid formula to ``1e-9`` mm.

    Parameters
    ----------
    metrics : dict
        Loaded ``prod_comparison_metrics.json`` dictionary.
    metas_by_tag : dict
        Mapping from run tag to loaded ``maxwell_<tag>.json`` metadata.
    pass_offset_fraction : float, optional
        Fractional box transit before the first probe pass (default ``5/6``).
    """
    for tag, meta in metas_by_tag.items():
        probe_z_mm = np.asarray(metrics["runs"][tag]["probe_z_mm"], dtype=float)
        grid = meta["grid"]
        l_mm = float(grid["L_m"]) * 1e3
        dz_mm = float(grid["dz_m"]) * 1e3
        nz = int(float(grid["Nz"]))
        k_probe = int(float(meta["nonlinear"]["k_probe_index"]))

        passes = np.arange(probe_z_mm.size, dtype=float)
        cont_expected_mm = (passes + pass_offset_fraction) * l_mm

        k_offset = (k_probe - (nz // 2)) % nz
        if abs((k_offset / nz) - pass_offset_fraction) > (1.0 / nz):
            raise AssertionError(
                f"{tag}: fractional probe offset {pass_offset_fraction} does not "
                f"match discrete grid offset {k_offset}/{nz}"
            )

        if np.max(np.abs(probe_z_mm - cont_expected_mm)) > 0.5 * dz_mm + 1e-9:
            raise AssertionError(
                f"{tag}: probe_z_mm deviates from (p + {pass_offset_fraction}) L "
                f"by {np.max(np.abs(probe_z_mm - cont_expected_mm))} mm"
            )

        grid_expected_mm = k_offset * dz_mm + passes * l_mm
        max_grid_err_mm = float(np.max(np.abs(probe_z_mm - grid_expected_mm)))
        if max_grid_err_mm >= 1e-9:
            raise AssertionError(
                f"{tag}: discrete probe_z_mm mismatch {max_grid_err_mm:.3e} mm >= 1e-9 mm"
            )


def assert_reduced_npz_consistency(
    reduced_arrays: dict[str, np.ndarray],
    table_3mm: dict[str, dict[str, Any]],
) -> None:
    """Assert that ``prod_reduced.npz`` soliton centres match the 3 mm summary table.

    Parameters
    ----------
    reduced_arrays : dict
        Dictionary of arrays loaded from ``prod_reduced.npz``.
    table_3mm : dict
        ``M["tables"]["prod_dz25_melchert_z3"]["3mm"]`` dictionary.
    """
    # Last probe of Maxwell box-100 (maxwell_z3)
    mx_wc_last = float(reduced_arrays["maxwell_z3__omega_c_rad_s"][-1])
    mx_lam_last_nm = (2.0 * np.pi * const.c / mx_wc_last) * 1e9
    mx_table_nm = float(table_3mm["maxwell"]["soliton_centre_nm"])
    if abs(mx_lam_last_nm - mx_table_nm) >= 1e-6:
        raise AssertionError(
            f"Maxwell box-100 last-probe soliton centre {mx_lam_last_nm} nm != "
            f"table {mx_table_nm} nm"
        )

    for table_key, run_prefix in TABLE_TO_REDUCED_RUN.items():
        z_mm_arr = np.asarray(reduced_arrays[f"{run_prefix}__z_m"], dtype=float) * 1e3
        wc_arr = np.asarray(reduced_arrays[f"{run_prefix}__omega_c_rad_s"], dtype=float)
        lam_nm_arr = (2.0 * np.pi * const.c / wc_arr) * 1e9

        target_z_mm = float(table_3mm[table_key]["z_mm"])
        target_lam_nm = float(table_3mm[table_key]["soliton_centre_nm"])

        idx = int(np.argmin(np.abs(z_mm_arr - target_z_mm)))
        z_diff_um = abs(float(z_mm_arr[idx]) - target_z_mm) * 1e3
        if z_diff_um > 2.0:
            raise AssertionError(
                f"{table_key}: nearest z in npz differs by {z_diff_um:.3f} µm > 2 µm"
            )

        lam_diff_nm = abs(float(lam_nm_arr[idx]) - target_lam_nm)
        if lam_diff_nm >= 1e-6:
            raise AssertionError(
                f"{table_key}: npz soliton centre {lam_nm_arr[idx]} nm differs from "
                f"table {target_lam_nm} nm by {lam_diff_nm:.3e} nm"
            )


def compute_ladder_steps_nm(table_3mm: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Compute the five signed soliton-centre steps across the diamond model ladder.

    Parameters
    ----------
    table_3mm : dict
        ``M["tables"]["prod_dz25_melchert_z3"]["3mm"]`` dictionary.

    Returns
    -------
    dict
        Mapping from step label to signed wavelength change [nm].
    """
    centres_nm = [
        float(table_3mm[model_key]["soliton_centre_nm"])
        for model_key in LADDER_MODEL_ORDER
    ]
    return {
        step_name: float(centres_nm[i + 1] - centres_nm[i])
        for i, step_name in enumerate(LADDER_STEP_NAMES)
    }


def assert_ladder_telescopes(
    steps_nm: dict[str, float],
    table_3mm: dict[str, dict[str, Any]],
) -> None:
    """Assert that the five model-ladder steps telescope to ``maxwell - gnlse_std``.

    Parameters
    ----------
    steps_nm : dict
        Mapping of the five model-ladder step labels to wavelength deltas [nm].
    table_3mm : dict
        ``M["tables"]["prod_dz25_melchert_z3"]["3mm"]`` dictionary.
    """
    if len(steps_nm) != len(LADDER_STEP_NAMES):
        raise AssertionError(
            f"Expected {len(LADDER_STEP_NAMES)} ladder steps, got {len(steps_nm)}"
        )

    expected_steps = compute_ladder_steps_nm(table_3mm)
    for name, exp_val in expected_steps.items():
        if name not in steps_nm:
            raise AssertionError(f"Missing ladder step {name!r}")
        if abs(float(steps_nm[name]) - exp_val) >= 1e-9:
            raise AssertionError(
                f"Step {name!r}: {steps_nm[name]} nm != expected {exp_val} nm"
            )

    total_step_nm = sum(float(v) for v in steps_nm.values())
    endpoint_diff_nm = float(table_3mm["maxwell"]["soliton_centre_nm"]) - float(
        table_3mm["gnlse_std"]["soliton_centre_nm"]
    )
    if abs(total_step_nm - endpoint_diff_nm) >= 1e-9:
        raise AssertionError(
            f"Ladder sum {total_step_nm} nm != endpoint difference {endpoint_diff_nm} nm"
        )


def evaluate_f_maxwell(f_env: float, re_h2: float) -> float:
    """Evaluate the envelope-to-Maxwell Raman fraction mapping formula.

    Computes ``f_Maxwell = 3 * f_env / (2 + f_env * (1 - Re H_R(2 * omega_0)))``.

    Parameters
    ----------
    f_env : float
        Envelope Raman fraction ``f_R`` [-].
    re_h2 : float
        Real part of the normalized Raman susceptibility at ``2 * omega_0`` [-].

    Returns
    -------
    float
        Maxwell Raman fraction ``f_Maxwell`` [-].
    """
    return (3.0 * f_env) / (2.0 + f_env * (1.0 - re_h2))


def assert_raman_envelope_mapping(
    raman_json: dict[str, Any],
    prod_meta_json: dict[str, Any],
    re_h2_override: float | None = None,
) -> None:
    """Assert that the Raman mapping formula reproduces ``f_Maxwell`` to ``1e-9``.

    Parameters
    ----------
    raman_json : dict
        Loaded ``diamond_raman_host_melchert_fig1_discrete_dz25nm.json``.
    prod_meta_json : dict
        Loaded ``maxwell_prod_dz25_melchert_z3.json``.
    re_h2_override : float, optional
        Optional override for ``Re H_R(2 * omega_0)`` used in mutation testing.
    """
    mel = raman_json["melchert"]
    f_env = float(mel["f_R_target"])
    f_mx_map = float(mel["envelope_mapping"]["f_maxwell"])
    f_mx_prod = float(prod_meta_json["nonlinear"]["f_Maxwell"])

    if re_h2_override is not None:
        re_h2 = float(re_h2_override)
    else:
        h2_block = mel["H_R_2omega0"]
        candidates = [
            float(h2_block["continuous"]["real"]),
            float(h2_block["discrete"]["real"]),
        ]
        re_h2 = min(
            candidates,
            key=lambda h_val: abs(evaluate_f_maxwell(f_env, h_val) - f_mx_map),
        )

    f_calc = evaluate_f_maxwell(f_env, re_h2)
    if abs(f_calc - f_mx_map) >= 1e-9:
        raise AssertionError(
            f"Formula f_Maxwell={f_calc:.12f} differs from envelope_mapping.f_maxwell={f_mx_map:.12f}"
        )
    if abs(f_calc - f_mx_prod) >= 1e-9:
        raise AssertionError(
            f"Formula f_Maxwell={f_calc:.12f} differs from nonlinear.f_Maxwell={f_mx_prod:.12f}"
        )


def assert_shock_factor(
    host_json: dict[str, Any],
    metrics_json: dict[str, Any],
    raman_json: dict[str, Any],
    invert_ratio: bool = False,
) -> None:
    """Assert that ``2 - n_g / n_0`` matches the comparison metrics and Raman JSON.

    Parameters
    ----------
    host_json : dict
        Loaded ``host_melchert_fig1_discrete_dz25nm.json``.
    metrics_json : dict
        Loaded ``prod_comparison_metrics.json``.
    raman_json : dict
        Loaded ``diamond_raman_host_melchert_fig1_discrete_dz25nm.json``.
    invert_ratio : bool, optional
        When True, replaces ``n_g / n_0`` with ``n_0 / n_g`` for mutation testing.
    """
    disc = host_json["pump"]["discrete"]
    n0 = float(disc["n0"])
    ng = float(disc["ng"])
    ratio = (n0 / ng) if invert_ratio else (ng / n0)
    s_calc = 2.0 - ratio

    s_metrics = float(metrics_json["hosts"]["25"]["shock_factor_2_minus_ng_over_n0"])
    s_raman = float(raman_json["self_steepening"]["s_host"])

    if abs(s_calc - s_metrics) >= 1e-12:
        raise AssertionError(f"Shock factor {s_calc:.15f} != metrics {s_metrics:.15f}")
    if abs(s_calc - s_raman) >= 1e-12:
        raise AssertionError(
            f"Shock factor {s_calc:.15f} != raman self_steepening.s_host {s_raman:.15f}"
        )


def test_probe_distances_and_mutation() -> None:
    """Check 1: Probe distances equal ``(p + 5/6) L``; mutation ``(p + 1) L`` fails."""
    metrics = _load_json(DATA_DIR / "diamond/prod_comparison_metrics.json")
    metas = {
        tag: _load_json(DATA_DIR / f"diamond/maxwell_meta/maxwell_{tag}.json")
        for tag in MELCHERT_RUN_TAGS
    }
    assert_probe_distances(metrics, metas, pass_offset_fraction=5.0 / 6.0)

    with pytest.raises(AssertionError):
        assert_probe_distances(metrics, metas, pass_offset_fraction=1.0)


def test_reduced_npz_consistency_and_mutation() -> None:
    """Check 2: ``prod_reduced.npz`` soliton centres match 3 mm table; +1 nm fails."""
    metrics = _load_json(DATA_DIR / "diamond/prod_comparison_metrics.json")
    table_3mm = metrics["tables"]["prod_dz25_melchert_z3"]["3mm"]
    with np.load(DATA_DIR / "diamond/prod_reduced.npz") as npz:
        arrays = {k: np.asarray(npz[k]) for k in npz.files}

    assert_reduced_npz_consistency(arrays, table_3mm)

    perturbed_table = {k: dict(v) for k, v in table_3mm.items()}
    perturbed_table["maxwell"]["soliton_centre_nm"] = (
        float(table_3mm["maxwell"]["soliton_centre_nm"]) + 1.0
    )
    with pytest.raises(AssertionError):
        assert_reduced_npz_consistency(arrays, perturbed_table)


def test_ladder_telescopes_and_mutation() -> None:
    """Check 3: Five model-ladder steps sum to ``maxwell - gnlse_std``; dropping one fails."""
    metrics = _load_json(DATA_DIR / "diamond/prod_comparison_metrics.json")
    table_3mm = metrics["tables"]["prod_dz25_melchert_z3"]["3mm"]
    steps = compute_ladder_steps_nm(table_3mm)

    assert_ladder_telescopes(steps, table_3mm)

    dropped = dict(steps)
    dropped.pop(LADDER_STEP_NAMES[2])
    with pytest.raises(AssertionError):
        assert_ladder_telescopes(dropped, table_3mm)

    corrupted = dict(steps)
    corrupted[LADDER_STEP_NAMES[2]] = 0.0
    with pytest.raises(AssertionError):
        assert_ladder_telescopes(corrupted, table_3mm)


def test_raman_envelope_mapping_and_mutation() -> None:
    """Check 4: Envelope-to-Maxwell Raman mapping matches to ``1e-9``; ``H2 = 0`` fails."""
    raman_json = _load_json(
        DATA_DIR / "diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json"
    )
    prod_meta = _load_json(
        DATA_DIR / "diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json"
    )
    assert_raman_envelope_mapping(raman_json, prod_meta)

    f_env = float(raman_json["melchert"]["f_R_target"])
    f_h2_zero = evaluate_f_maxwell(f_env, 0.0)
    f_actual = float(prod_meta["nonlinear"]["f_Maxwell"])
    assert abs(f_h2_zero - f_actual) > 1e-5

    with pytest.raises(AssertionError):
        assert_raman_envelope_mapping(raman_json, prod_meta, re_h2_override=0.0)


def test_shock_factor_and_mutation() -> None:
    """Check 5: Discrete host shock factor ``2 - n_g/n_0`` matches to ``1e-12``; inverted fails."""
    host_json = _load_json(DATA_DIR / "diamond/host_melchert_fig1_discrete_dz25nm.json")
    metrics_json = _load_json(DATA_DIR / "diamond/prod_comparison_metrics.json")
    raman_json = _load_json(
        DATA_DIR / "diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json"
    )

    assert_shock_factor(host_json, metrics_json, raman_json, invert_ratio=False)

    with pytest.raises(AssertionError):
        assert_shock_factor(host_json, metrics_json, raman_json, invert_ratio=True)


def test_make_figures_smoke(tmp_path: Path) -> None:
    """Check 6: ``make_figures.main`` renders the 5 new figures and writes ladder steps."""
    mf = _load_make_figures_module()
    rc = mf.main(
        [
            "--out",
            str(tmp_path),
            "--only",
            "01_diamond",
            "03_diamond",
            "04_diamond",
            "11_lattice",
            "12_diamond",
        ]
    )
    assert rc == 0

    expected_pngs = (
        "01_diamond_host_dispersion.png",
        "03_diamond_maxwell_vs_references.png",
        "04_diamond_host_limit_and_raman_variants.png",
        "11_lattice_exactness_and_bfme.png",
        "12_diamond_model_ladder.png",
    )
    for png_name in expected_pngs:
        png_path = tmp_path / png_name
        assert png_path.is_file(), f"Missing generated figure {png_name}"
        assert png_path.stat().st_size > 0

    derived_path = tmp_path / "derived_numbers.json"
    assert derived_path.is_file()
    derived = _load_json(derived_path)
    assert "diamond_ladder_steps_nm" in derived
    assert "diamond_ladder_z_mm" in derived

    metrics = _load_json(DATA_DIR / "diamond/prod_comparison_metrics.json")
    table_3mm = metrics["tables"]["prod_dz25_melchert_z3"]["3mm"]
    assert_ladder_telescopes(derived["diamond_ladder_steps_nm"], table_3mm)
