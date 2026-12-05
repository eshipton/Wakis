# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Evolution-data driver for Tutorial 3.3 (3D periodic-box FIT Maxwell versus
1D split-step GNLSE across soliton order and pulse duration arms).

Runs the configured ``(arm, run)`` pairs in a single-threaded worker pool using
the unmodified study functions in
``studies/nonlinear-periodic-soliton/run_periodic_soliton.py`` and the physical
mapping constants in
``studies/nonlinear-periodic-soliton/mapping_check/kerr_check.py``, writing
``evolution_<arm>.npz`` and ``evolution_<arm>.json`` per arm.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

_TUT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TUT_DIR.parents[2]
_STUDY_DIR = _REPO_ROOT / "studies" / "nonlinear-periodic-soliton"
_MAPPING_DIR = _STUDY_DIR / "mapping_check"

if str(_STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDY_DIR))
if str(_MAPPING_DIR) not in sys.path:
    sys.path.insert(0, str(_MAPPING_DIR))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import run_periodic_soliton as rps
from kerr_check import FEFF, FR, GSCALE, SPECS, _init_worker
from scipy.constants import femto, micro

from wakis.estimate import estimate, preflight

DEFAULT_ARMS = ("N1_T30", "N2_T60", "N3_T60")
DEFAULT_OUT_DIR = _TUT_DIR / "data" / "evolution"


def get_arm_configs() -> dict[str, dict]:
    """
    Build the dictionary of evolution tutorial arm configurations.

    Reads the baseline Raman fraction from :func:`rps.get_fixed_specs` and uses
    the physical Raman mapping constants ``(FR, FEFF, GSCALE)`` imported from
    ``kerr_check``.

    Returns
    -------
    dict of str to dict
        Mapping from arm name (``'N1_T30'``, ``'N2_T60'``, ``'N3_T60'``,
        ``'smoke'``) to its specification dictionary with keys:
        - ``'name'`` : str, arm identifier
        - ``'T0_fs'`` : float, initial sech pulse duration parameter ``T0`` [fs]
        - ``'a'`` : float, launch intensity scale factor ``a = N^2`` [-]
        - ``'spec_overrides'`` : dict, additional overrides passed to
          :func:`rps.compute_derived_parameters`
        - ``'runs'`` : list of dict, ordered run configurations in the arm
    """
    fixed_specs = rps.get_fixed_specs()
    f_r_raman = float(fixed_specs["f_R_raman"])
    if f_r_raman != float(FR):
        raise RuntimeError(
            f"Mismatch between get_fixed_specs()['f_R_raman']={f_r_raman} and kerr_check.FR={FR}."
        )

    run_m0 = {
        "name": "M0",
        "kind": "maxwell",
        "f_R": float(0),
        "raman_init": "zero",
        "launch": "spectral",
        "gamma_scale": None,
        "raman_envelope_weight": None,
        "nonlinear_prefactor": None,
    }
    run_m1 = {
        "name": "M1",
        "kind": "maxwell",
        "f_R": f_r_raman,
        "raman_init": "steady",
        "launch": "spectral",
        "gamma_scale": None,
        "raman_envelope_weight": None,
        "nonlinear_prefactor": None,
    }
    run_g0_mx = {
        "name": "G0_mx",
        "kind": "gnlse",
        "f_R": float(0),
        "raman_init": None,
        "launch": None,
        "gamma_scale": float(1),
        "raman_envelope_weight": float(1),
        "nonlinear_prefactor": "maxwell_1d",
    }
    run_gmap_mx = {
        "name": "Gmap_mx",
        "kind": "gnlse",
        "f_R": float(FEFF),
        "raman_init": None,
        "launch": None,
        "gamma_scale": float(GSCALE),
        "raman_envelope_weight": float(1),
        "nonlinear_prefactor": "maxwell_1d",
    }

    return {
        "N1_T30": {
            "name": "N1_T30",
            "T0_fs": float(30),
            "a": float(1),
            "spec_overrides": {},
            "runs": [dict(run_m0), dict(run_m1), dict(run_g0_mx), dict(run_gmap_mx)],
        },
        "N2_T60": {
            "name": "N2_T60",
            "T0_fs": float(60),
            "a": float(4),
            "spec_overrides": {"n_passes": 2},
            "runs": [dict(run_m1), dict(run_gmap_mx)],
        },
        "N3_T60": {
            "name": "N3_T60",
            "T0_fs": float(60),
            "a": float(9),
            "spec_overrides": {"n_passes": 2},
            "runs": [dict(run_m1), dict(run_gmap_mx)],
        },
        "smoke": {
            "name": "smoke",
            "T0_fs": float(15),
            "a": float(1),
            "spec_overrides": {"n_passes": 1},
            "runs": [dict(run_m1), dict(run_gmap_mx)],
        },
    }


def build_arm_parameters(arm_cfg: dict) -> dict:
    """
    Compute derived physical and numerical parameters for an evolution arm.

    Calls :func:`rps.compute_derived_parameters` with ``SPECS`` and
    ``T0_s = T0_fs * femto`` (plus any ``arm_cfg['spec_overrides']``), scales
    ``I0_w_m2`` by ``a`` and ``E0_v_m`` by ``sqrt(a)`` identically to
    ``kerr_check.run_kerr_check``, and sets the GNLSE temporal window to the
    periodic-box group transit time ``T_w = L_dom_m / vg_m_s`` with ``N_T``
    chosen as the smallest power of two such that ``T_w / N_T`` does not exceed
    the default ``T_w_s / N_T``.

    In :func:`rps.compute_derived_parameters`, ``dT_s = T_w_s / N_T`` is the
    only derived parameter that depends on ``T_w_s`` and ``N_T`` (while
    ``L_NL_m`` and ``N_soliton`` depend on ``I0_w_m2``); ``dT_s`` is recomputed
    here as ``T_w / N_T``, and both default and used window quantities are
    recorded in the returned dictionary.

    Parameters
    ----------
    arm_cfg : dict
        Arm configuration dictionary from :func:`get_arm_configs`.

    Returns
    -------
    dict
        Complete derived parameter dictionary in SI units including default and
        box-matched GNLSE window parameters.
    """
    t0_fs = float(arm_cfg["T0_fs"])
    a_scale = float(arm_cfg["a"])
    overrides = dict(arm_cfg["spec_overrides"])

    base_params = rps.compute_derived_parameters(
        {
            **SPECS,
            "T0_s": t0_fs * femto,
            **overrides,
        }
    )
    params = dict(base_params)
    params["I0_w_m2"] = float(params["I0_w_m2"]) * a_scale
    params["E0_v_m"] = float(params["E0_v_m"]) * float(np.sqrt(a_scale))

    t_w_default_s = float(params["T_w_s"])
    n_t_default = int(params["N_T"])
    dt_default_s = t_w_default_s / float(n_t_default)

    t_w_s = float(params["L_dom_m"]) / float(params["vg_m_s"])
    n_t = 1
    while t_w_s / float(n_t) > dt_default_s:
        n_t *= 2
    dt_s = t_w_s / float(n_t)

    params["T_w_default_s"] = t_w_default_s
    params["N_T_default"] = n_t_default
    params["dT_default_s"] = dt_default_s
    params["T_w_s"] = t_w_s
    params["T_w_used_s"] = t_w_s
    params["N_T"] = n_t
    params["N_T_used"] = n_t
    params["dT_s"] = dt_s
    params["dT_used_s"] = dt_s
    # Higher-order solitons shed a Raman-shifted soliton whose group delay
    # outgrows the default 4 T0 tail; extra passes (half the pass count) keep the last pass-search
    # window inside the recorded probe trace.
    if a_scale > 1.0:
        params["total_steps_default"] = int(params["total_steps"])
        params["total_steps"] = int(params["total_steps"]) + int(
            params["steps_per_pass"]
        ) * max(1, int(params["n_passes"]) // 2)
    params["steps"] = int(params["total_steps"])
    params["amp_scale"] = a_scale
    params["N_launch"] = float(np.sqrt(a_scale))
    return params


def compute_preflight_summary(params: dict) -> dict[str, object]:
    """
    Compute the Wakis resource estimate and ``n2-standard-8`` preflight summary.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`build_arm_parameters`.

    Returns
    -------
    dict of str to object
        Serializable preflight dictionary matching the structure produced inside
        :func:`rps.run_maxwell_pass_study`.
    """
    nx = int(params["Nx"])
    ny = int(params["Ny"])
    nz = int(params["Nz"])
    total_steps = int(params["total_steps"])
    est = estimate((nx, ny, nz), steps=total_steps, cpml=False)
    problems = preflight(est, "n2-standard-8")
    return {
        "machine": "n2-standard-8",
        "cells": int(est.cells),
        "host_bytes": float(est.host_bytes),
        "gpu_bytes": float(est.gpu_bytes),
        "estimated_seconds": float(est.seconds),
        "setup_seconds": float(est.setup_seconds),
        "step_seconds": float(est.step_seconds),
        "problems": list(problems),
    }


def _stack_or_pad_windows(windows: list[np.ndarray]) -> tuple[np.ndarray, bool]:
    """
    Stack per-pass 1D window arrays into a 2D array, padding with NaN if lengths differ.

    Parameters
    ----------
    windows : list of ndarray
        Per-pass 1D arrays of length ``n_win``.

    Returns
    -------
    stacked : ndarray
        2D float array of shape ``(n_passes, n_win)``.
    nan_padded : bool
        ``False`` when all windows have identical length, ``True`` if NaN padding
        was required.
    """
    arrs = [np.asarray(w, dtype=float).ravel() for w in windows]
    lengths = [a.size for a in arrs]
    if len(set(lengths)) <= 1:
        return np.stack(arrs, axis=0), False
    max_len = max(lengths)
    out = np.full((len(arrs), max_len), np.nan, dtype=float)
    for idx, a in enumerate(arrs):
        out[idx, : a.size] = a
    return out, True


def _execute_evolution_job(job: dict) -> dict:
    """
    Execute a single ``(arm, run)`` Maxwell or GNLSE simulation in a worker process.

    Parameters
    ----------
    job : dict
        Job specification dictionary containing ``arm_name``, ``run_cfg``, and
        ``params``.

    Returns
    -------
    dict
        Completed job dictionary with ``arm_name``, ``run_name``, ``kind``,
        ``arrays`` (for the ``.npz`` archive), and ``meta`` (for the ``.json``
        metadata file).
    """
    arm_name = str(job["arm_name"])
    run_cfg = dict(job["run_cfg"])
    params = dict(job["params"])
    run_name = str(run_cfg["name"])
    kind = str(run_cfg["kind"])

    if kind == "maxwell":
        f_r = float(run_cfg["f_R"])
        raman_init = str(run_cfg["raman_init"])
        launch = str(run_cfg["launch"])
        res = rps.run_maxwell_pass_study(
            params,
            f_R=f_r,
            raman_init=raman_init,
            launch=launch,
        )
        t_rel_2d, pad_t = _stack_or_pad_windows(res["pass_t_rel"])
        intens_2d, pad_i = _stack_or_pad_windows(res["pass_intensities"])
        nan_padded = bool(pad_t or pad_i)

        arrays = {
            f"{run_name}__pass_distances_m": np.asarray(
                res["pass_distances_m"], dtype=float
            ),
            f"{run_name}__pass_df_thz": np.asarray(res["pass_df_thz"], dtype=float),
            f"{run_name}__pass_i_peak_w_m2": np.asarray(
                res["pass_i_peak_w_m2"], dtype=float
            ),
            f"{run_name}__freqs_band_hz": np.asarray(res["freqs_band_hz"], dtype=float),
            f"{run_name}__pass_spectra_norm": np.asarray(
                res["pass_spectra_norm"], dtype=float
            ),
            f"{run_name}__pass_arrival_s": np.asarray(
                res["pass_arrival_s"], dtype=float
            ),
            f"{run_name}__pass_t_rel_s": t_rel_2d,
            f"{run_name}__pass_intensity_w_m2": intens_2d,
        }
        bf = res["backward_fraction"]
        ed = res["energy_drift"]
        pf = res["preflight"]
        meta = {
            "name": run_name,
            "kind": "maxwell",
            "f_R": f_r,
            "raman_init": str(res["raman_init"]),
            "launch": str(res["launch"]),
            "gamma_scale": None,
            "raman_envelope_weight": None,
            "nonlinear_prefactor": None,
            "fc_0_hz": float(res["fc_0_hz"]),
            "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
            "pass_arrival_s": [float(x) for x in res["pass_arrival_s"]],
            "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
            "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
            "window_nan_padded": nan_padded,
            "n_win": int(t_rel_2d.shape[1]),
            "backward_fraction": {
                "t0": float(bf["t0"]),
                "per_pass": [float(x) for x in bf["per_pass"]],
                "max": float(bf["max"]),
            },
            "energy_drift": {
                "U_total_0_J": float(ed["U_total_0_J"]),
                "U_em_kerr_0_J": float(ed["U_em_kerr_0_J"]),
                "U_pole_0_J": float(ed["U_pole_0_J"]),
                "rel_drift_total_per_pass": [
                    float(x) for x in ed["rel_drift_total_per_pass"]
                ],
                "max_abs_rel_drift_total": float(ed["max_abs_rel_drift_total"]),
                "final_rel_drift_total": float(ed["final_rel_drift_total"]),
                "rel_drift_em_kerr_per_pass": [
                    float(x) for x in ed["rel_drift_em_kerr_per_pass"]
                ],
                "max_abs_rel_drift_em_kerr": float(ed["max_abs_rel_drift_em_kerr"]),
                "final_rel_drift_em_kerr": float(ed["final_rel_drift_em_kerr"]),
            },
            "preflight": {
                "machine": str(pf["machine"]),
                "cells": int(pf["cells"]),
                "host_bytes": float(pf["host_bytes"]),
                "gpu_bytes": float(pf["gpu_bytes"]),
                "estimated_seconds": float(pf["estimated_seconds"]),
                "setup_seconds": float(pf["setup_seconds"]),
                "step_seconds": float(pf["step_seconds"]),
                "problems": list(pf["problems"]),
            },
            "wall_time_s": float(res["wall_time_s"]),
        }
        return {
            "arm_name": arm_name,
            "run_name": run_name,
            "kind": kind,
            "arrays": arrays,
            "meta": meta,
        }

    if kind == "gnlse":
        f_r = float(run_cfg["f_R"])
        gamma_scale = float(run_cfg["gamma_scale"])
        raman_weight = float(run_cfg["raman_envelope_weight"])
        nl_prefactor = str(run_cfg["nonlinear_prefactor"])
        gamma_override = gamma_scale * float(params["gamma_w_m"])

        res = rps.solve_gnlse(
            params,
            f_R=f_r,
            raman_envelope_weight=raman_weight,
            gamma_override=gamma_override,
            nonlinear_prefactor=nl_prefactor,
            record_every_step=True,
        )
        arrays = {
            f"{run_name}__pass_distances_m": np.asarray(
                res["pass_distances_m"], dtype=float
            ),
            f"{run_name}__pass_df_thz": np.asarray(res["pass_df_thz"], dtype=float),
            f"{run_name}__pass_i_peak_w_m2": np.asarray(
                res["pass_i_peak_w_m2"], dtype=float
            ),
            f"{run_name}__freqs_band_hz": np.asarray(res["freqs_band_hz"], dtype=float),
            f"{run_name}__pass_spectra_norm": np.asarray(
                res["pass_spectra_norm"], dtype=float
            ),
            f"{run_name}__T_s": np.asarray(res["T_s"], dtype=float),
            f"{run_name}__pass_intensity_w_m2": np.asarray(
                res["pass_intensities"], dtype=float
            ),
            f"{run_name}__pass_t_peak_s": np.asarray(res["pass_t_peak_s"], dtype=float),
            f"{run_name}__z_curve_m": np.asarray(res["z_curve_m"], dtype=float),
            f"{run_name}__df_curve_thz": np.asarray(res["df_curve_thz"], dtype=float),
            f"{run_name}__ipk_curve_w_m2": np.asarray(
                res["ipk_curve_w_m2"], dtype=float
            ),
        }
        meta = {
            "name": run_name,
            "kind": "gnlse",
            "f_R": f_r,
            "raman_init": None,
            "launch": None,
            "gamma_scale": gamma_scale,
            "gamma_override_w_m": gamma_override,
            "raman_envelope_weight": raman_weight,
            "nonlinear_prefactor": nl_prefactor,
            "record_every_step": True,
            "N_T": int(res["N_T"]),
            "T_w_s": float(res["T_w_s"]),
            "dT_s": float(res["dT_s"]),
            "dz_m": float(res["dz_m"]),
            "steps_per_pass": int(res["steps_per_pass"]),
            "total_steps": int(res["total_steps"]),
            "fc_0_hz": float(res["fc_0_hz"]),
            "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
            "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
            "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
            "pass_t_peak_s": [float(x) for x in res["pass_t_peak_s"]],
            "wall_time_s": float(res["wall_time_s"]),
        }
        return {
            "arm_name": arm_name,
            "run_name": run_name,
            "kind": kind,
            "arrays": arrays,
            "meta": meta,
        }

    raise ValueError(f"Unknown run kind={kind!r} for arm={arm_name!r}.")


def _get_git_commit_hash() -> str | None:
    """
    Return the current ``git rev-parse HEAD`` commit hash if available.

    Returns
    -------
    str or None
        40-character hexadecimal git commit hash, or ``None`` if git fails.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = proc.stdout.strip()
    return commit if commit else None


def _serialize_scalar_params(params: dict) -> dict[str, float | int | str | bool]:
    """
    Extract every scalar entry (``float``, ``int``, ``str``, ``bool``) from ``params``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`build_arm_parameters`.

    Returns
    -------
    dict of str to (float, int, str, or bool)
        JSON-serializable dictionary of scalar parameters.
    """
    out: dict[str, float | int | str | bool] = {}
    for key, val in params.items():
        if isinstance(val, (bool, np.bool_)):
            out[str(key)] = bool(val)
        elif isinstance(val, (int, np.integer)):
            out[str(key)] = int(val)
        elif isinstance(val, (float, np.floating)):
            out[str(key)] = float(val)
        elif isinstance(val, str):
            out[str(key)] = str(val)
    return out


def _write_arm_outputs(
    out_dir: Path,
    arm_cfg: dict,
    params: dict,
    completed_runs: dict[str, dict],
    total_wall_s: float,
    workers: int,
    git_commit: str | None,
) -> tuple[Path, Path]:
    """
    Write ``evolution_<arm>.npz`` and ``evolution_<arm>.json`` for a completed arm.

    Parameters
    ----------
    out_dir : Path
        Destination directory.
    arm_cfg : dict
        Arm configuration dictionary from :func:`get_arm_configs`.
    params : dict
        Derived parameter dictionary from :func:`build_arm_parameters`.
    completed_runs : dict of str to dict
        Completed run records keyed by ``run_name``.
    total_wall_s : float
        Elapsed wall time [s] since the start of the driver invocation.
    workers : int
        Worker process count [-].
    git_commit : str or None
        Repository ``HEAD`` commit hash.

    Returns
    -------
    npz_path, json_path : tuple of Path
        Paths to the written ``.npz`` and ``.json`` files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_name = str(arm_cfg["name"])
    t0_fs = float(arm_cfg["T0_fs"])
    a_scale = float(arm_cfg["a"])
    n_launch = float(np.sqrt(a_scale))

    npz_arrays: dict[str, np.ndarray] = {}
    run_list_meta: list[dict] = []
    runs_meta: dict[str, dict] = {}
    wall_times_s: dict[str, float] = {}
    energy_drift_by_run: dict[str, dict] = {}
    backward_fraction_by_run: dict[str, dict] = {}
    preflight_dict: dict[str, object] | None = None
    any_nan_padded = False

    for run_spec in arm_cfg["runs"]:
        r_name = str(run_spec["name"])
        rec = completed_runs[r_name]
        npz_arrays.update(rec["arrays"])
        meta = dict(rec["meta"])
        runs_meta[r_name] = meta
        wall_times_s[r_name] = float(meta["wall_time_s"])

        run_list_entry = {
            "name": r_name,
            "kind": str(meta["kind"]),
            "f_R": float(meta["f_R"]),
            "raman_init": meta["raman_init"],
            "launch": meta["launch"],
            "gamma_scale": meta["gamma_scale"],
            "raman_envelope_weight": meta["raman_envelope_weight"],
            "nonlinear_prefactor": meta["nonlinear_prefactor"],
            "wall_time_s": float(meta["wall_time_s"]),
        }
        if meta["kind"] == "maxwell":
            run_list_entry["window_nan_padded"] = bool(meta["window_nan_padded"])
            any_nan_padded = any_nan_padded or bool(meta["window_nan_padded"])
            energy_drift_by_run[r_name] = meta["energy_drift"]
            backward_fraction_by_run[r_name] = meta["backward_fraction"]
            preflight_dict = meta["preflight"]
        run_list_meta.append(run_list_entry)

    if preflight_dict is None:
        preflight_dict = compute_preflight_summary(params)

    scalar_params = _serialize_scalar_params(params)

    npz_path = out_dir / f"evolution_{arm_name}.npz"
    json_path = out_dir / f"evolution_{arm_name}.json"

    np.savez(npz_path, **npz_arrays)

    payload = {
        "arm": arm_name,
        "arm_name": arm_name,
        "T0_fs": t0_fs,
        "a": a_scale,
        "N_launch": n_launch,
        "run_list": run_list_meta,
        "runs": runs_meta,
        "params": scalar_params,
        "T_w_default_s": float(params["T_w_default_s"]),
        "T_w_used_s": float(params["T_w_s"]),
        "N_T_default": int(params["N_T_default"]),
        "N_T_used": int(params["N_T"]),
        "dT_default_s": float(params["dT_default_s"]),
        "dT_used_s": float(params["dT_s"]),
        "window_nan_padded": bool(any_nan_padded),
        "wall_time_s": wall_times_s,
        "arm_sum_wall_time_s": float(sum(wall_times_s.values())),
        "total_wall_time_s": float(total_wall_s),
        "energy_drift": energy_drift_by_run,
        "backward_fraction": backward_fraction_by_run,
        "preflight": preflight_dict,
        "cpu_count": os.cpu_count(),
        "workers": int(workers),
        "git_commit": git_commit,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return npz_path, json_path


def print_arms_list(arm_names: list[str] | None = None) -> None:
    """
    Print derived grid/step counts and Wakis preflight estimates without running solvers.

    Parameters
    ----------
    arm_names : list of str, optional
        Arm names to list. When ``None``, lists all defined arms in
        :func:`get_arm_configs`.
    """
    all_configs = get_arm_configs()
    names = list(all_configs.keys()) if arm_names is None else list(arm_names)
    for name in names:
        if name not in all_configs:
            raise ValueError(
                f"Unknown arm {name!r}; available arms: {list(all_configs.keys())}."
            )
        cfg = all_configs[name]
        params = build_arm_parameters(cfg)
        pf = compute_preflight_summary(params)
        run_desc = ", ".join(f"{r['name']}({r['kind']})" for r in cfg["runs"])
        print(
            f"Arm {name}: T0={params['T0_fs']:g} fs, a={cfg['a']:g}, "
            f"N_launch={params['N_launch']:g}, Nz={params['Nz']}, "
            f"n_passes={params['n_passes']}, steps={params['steps']}, "
            f"total_steps={params['total_steps']}, "
            f"L_dom={params['L_dom_m'] / micro:.3f} um, "
            f"T_w={params['T_w_s'] / femto:.3f} fs (default {params['T_w_default_s'] / femto:.1f} fs), "
            f"N_T={params['N_T']} (default {params['N_T_default']}), "
            f"preflight(cells={pf['cells']}, host_bytes={pf['host_bytes']:.0f}, "
            f"est_s={pf['estimated_seconds']:.2f}, problems={pf['problems']}), "
            f"runs=[{run_desc}]",
            flush=True,
        )


def run_evolution(
    arm_names: list[str],
    out_dir: Path,
    workers: int | None = None,
) -> dict[str, tuple[Path, Path]]:
    """
    Execute all ``(arm, run)`` pairs in a single process pool, most expensive first.

    Parameters
    ----------
    arm_names : list of str
        Ordered list of arm names to execute.
    out_dir : Path
        Output directory for ``evolution_<arm>.npz`` and ``evolution_<arm>.json``.
    workers : int, optional
        Number of worker processes [-]. Defaults to :func:`os.cpu_count`.

    Returns
    -------
    dict of str to tuple of Path
        Mapping from arm name to ``(npz_path, json_path)``.
    """
    t_start = time.perf_counter()
    all_configs = get_arm_configs()
    for name in arm_names:
        if name not in all_configs:
            raise ValueError(
                f"Unknown arm {name!r}; available arms: {list(all_configs.keys())}."
            )

    n_workers = int(workers) if workers is not None else int(os.cpu_count() or 1)
    git_commit = _get_git_commit_hash()

    arm_params: dict[str, dict] = {}
    jobs: list[dict] = []
    for name in arm_names:
        cfg = all_configs[name]
        params = build_arm_parameters(cfg)
        arm_params[name] = params
        for run_cfg in cfg["runs"]:
            jobs.append(
                {
                    "arm_name": name,
                    "run_cfg": run_cfg,
                    "params": params,
                }
            )

    # Schedule most expensive jobs first: Maxwell before GNLSE, largest Nz * total_steps
    # (60 fs) first, Raman steady-state M1 before M0, and higher amplitude scale first
    jobs.sort(
        key=lambda j: (
            0 if j["run_cfg"]["kind"] == "maxwell" else 1,
            -int(j["params"]["Nz"]) * int(j["params"]["total_steps"]),
            -float(j["run_cfg"]["f_R"]),
            -float(j["params"]["amp_scale"]),
        )
    )

    completed_by_arm: dict[str, dict[str, dict]] = {name: {} for name in arm_names}
    written_paths: dict[str, tuple[Path, Path]] = {}

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
    ) as pool:
        pending = {pool.submit(_execute_evolution_job, job) for job in jobs}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                arm_name = str(res["arm_name"])
                run_name = str(res["run_name"])
                meta = res["meta"]
                wt = float(meta["wall_time_s"])
                df_final = float(meta["pass_df_thz"][-1])
                print(
                    f"[{arm_name} {run_name}] final df={df_final:+.5f} THz ({wt:.2f} s)",
                    flush=True,
                )
                completed_by_arm[arm_name][run_name] = res

                expected_runs = all_configs[arm_name]["runs"]
                if len(completed_by_arm[arm_name]) == len(expected_runs):
                    elapsed = float(time.perf_counter() - t_start)
                    written_paths[arm_name] = _write_arm_outputs(
                        out_dir=out_dir,
                        arm_cfg=all_configs[arm_name],
                        params=arm_params[arm_name],
                        completed_runs=completed_by_arm[arm_name],
                        total_wall_s=elapsed,
                        workers=n_workers,
                        git_commit=git_commit,
                    )

    total_wall_s = float(time.perf_counter() - t_start)
    for name in arm_names:
        written_paths[name] = _write_arm_outputs(
            out_dir=out_dir,
            arm_cfg=all_configs[name],
            params=arm_params[name],
            completed_runs=completed_by_arm[name],
            total_wall_s=total_wall_s,
            workers=n_workers,
            git_commit=git_commit,
        )
    return written_paths


def _parse_arm_names(raw_arms: str) -> list[str]:
    """
    Parse a comma-separated string of arm names into a non-empty list.

    Parameters
    ----------
    raw_arms : str
        Comma-separated arm names (e.g. ``'N1_T30,N2_T60,N3_T60'``).

    Returns
    -------
    list of str
        Parsed arm identifiers.
    """
    names = [part.strip() for part in str(raw_arms).split(",") if part.strip()]
    if not names:
        raise ValueError("At least one arm name must be specified via --arms.")
    return names


def main() -> None:
    """CLI entry point for Tutorial 3.3 evolution data generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Tutorial 3.3 evolution-data driver comparing 3D periodic-box FIT "
            "Maxwell and 1D split-step GNLSE."
        )
    )
    parser.add_argument(
        "--arms",
        type=str,
        default=None,
        help="Comma-separated list of arms to run (default: N1_T30,N2_T60,N3_T60).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for evolution_<arm>.{{npz,json}} (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help="Number of worker processes in ProcessPoolExecutor (default: os.cpu_count()).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List arms, derived Nz/n_passes/total_steps, and preflight estimates without running.",
    )
    args = parser.parse_args()

    if args.list:
        arm_list = _parse_arm_names(args.arms) if args.arms is not None else None
        print_arms_list(arm_list)
        return

    arm_names = (
        _parse_arm_names(args.arms) if args.arms is not None else list(DEFAULT_ARMS)
    )
    run_evolution(
        arm_names=arm_names,
        out_dir=Path(args.out),
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
