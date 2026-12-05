# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Spectral Maxwell launch ablation (spectral, spectral_hz0, spectral_pcarrier,
spectral_spatial) and unseeded GNLSE comparison driver using fast periodic-box
specifications and a single process pool.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import run_periodic_soliton as r

SPECS = {
    "box_t0_multiple": 23.0,
    "dx_transverse_m": 1.0e-6,
    "Nx": 1,
    "Ny": 1,
    "nl_ex_edges_only": True,
    "energy_gate_tol": 3.0e-3,
}
FR = 0.18
FEFF = 2.0 * FR / (3.0 - FR)
GSCALE = 1.0 - FR / 3.0

LAUNCH_VARIANTS = (
    "spectral",
    "spectral_hz0",
    "spectral_pcarrier",
    "spectral_spatial",
)

MAXWELL_JOBS = {
    f"{m_tag}_{launch}": (f_r, r_init, launch)
    for launch in LAUNCH_VARIANTS
    for m_tag, (f_r, r_init) in (("M0", (0.0, "zero")), ("M1", (FR, "steady")))
}

UNSEEDED_VARIANTS = {
    "G0": (0.0, 1.0, "shock"),
    "Gmap": (FEFF, GSCALE, "shock"),
    "G0_mx": (0.0, 1.0, "maxwell_1d"),
    "Gmap_mx": (FEFF, GSCALE, "maxwell_1d"),
}


def _init_worker() -> None:
    """Enforce single-threaded BLAS/OpenMP in worker processes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _run_maxwell_job(
    params: dict,
    name: str,
    f_r: float,
    raman_init: str,
    launch: str,
) -> tuple[str, str, dict]:
    """
    Execute one Maxwell pass study run and return serializable diagnostics.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    name : str
        Run identifier (e.g. ``'M0_spectral'`` or ``'M1_spectral'``).
    f_r : float
        Raman fraction [-].
    raman_init : {'zero', 'steady'}
        Raman state initialization mode.
    launch : {'spectral', 'spectral_hz0', 'spectral_pcarrier', 'spectral_spatial'}
        Maxwell initial field and polarization launch variant.

    Returns
    -------
    kind : str
        ``'maxwell'``.
    name : str
        Run identifier.
    payload : dict
        Serializable dictionary with pass frequency shifts [THz], distances [m],
        peak intensities [W/m^2], backward-wave fraction (t0 and max) [-],
        energy drift [-], and wall time [s].
    """
    res = r.run_maxwell_pass_study(
        params,
        f_R=f_r,
        raman_init=raman_init,
        launch=launch,
    )
    bf = res["backward_fraction"]
    ed = res["energy_drift"]
    out = {
        "f_R": float(f_r),
        "raman_init": str(res["raman_init"]),
        "launch": str(res["launch"]),
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
        "backward_fraction": {
            "t0": float(bf["t0"]),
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
        "wall_time_s": float(res["wall_time_s"]),
    }
    return "maxwell", name, out


def _run_gnlse_job(
    params: dict,
    name: str,
    f_r: float,
    gamma_scale: float,
    prefactor: str,
) -> tuple[str, str, dict]:
    """
    Execute an unseeded GNLSE reference run.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    name : str
        Run identifier.
    f_r : float
        GNLSE Raman fraction [-].
    gamma_scale : float
        Multiplier applied to ``params['gamma_w_m']`` [-].
    prefactor : {'shock', 'maxwell_1d'}
        Spectral nonlinear prefactor mode.

    Returns
    -------
    kind : str
        ``'gnlse_unseeded'``.
    name : str
        Run identifier.
    payload : dict
        Serializable dictionary with pass frequency shifts [THz], distances [m],
        peak intensities [W/m^2], and wall time [s].
    """
    gamma_override = float(gamma_scale) * float(params["gamma_w_m"])
    res = r.solve_gnlse(
        params,
        f_R=f_r,
        raman_envelope_weight=1.0,
        gamma_override=gamma_override,
        nonlinear_prefactor=prefactor,
        record_every_step=False,
    )
    out = {
        "f_R": float(f_r),
        "gamma_scale": float(gamma_scale),
        "raman_envelope_weight": 1.0,
        "nonlinear_prefactor": prefactor,
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
        "wall_time_s": float(res["wall_time_s"]),
    }
    return "gnlse_unseeded", name, out


def run_launch_check(t0_fs: float, out_dir: Path, workers: int = 12) -> Path:
    """
    Run spectral Maxwell launch ablations (M0, M1) and unseeded GNLSE in one pool.

    Parameters
    ----------
    t0_fs : float
        Soliton duration parameter ``T0`` [fs].
    out_dir : Path
        Directory where ``launch_T0_<t0>fs.json`` is written.
    workers : int, optional
        Process pool worker count [-]. Default ``12``.

    Returns
    -------
    Path
        Path to the written JSON file.
    """
    t_start = time.perf_counter()
    t0_f = float(t0_fs)
    params = r.compute_derived_parameters({**SPECS, "T0_s": t0_f * 1.0e-15})

    maxwell_out: dict[str, dict] = {}
    gnlse_unseeded_out: dict[str, dict] = {}
    pass_df_summary: dict[str, list[float]] = {}
    timings_s: dict[str, float] = {}

    with ProcessPoolExecutor(
        max_workers=int(workers), initializer=_init_worker
    ) as pool:
        pending = set()
        for m_name, (f_r, r_init, launch) in MAXWELL_JOBS.items():
            pending.add(
                pool.submit(_run_maxwell_job, params, m_name, f_r, r_init, launch)
            )
        for g_name, (f_r, gs, pref) in UNSEEDED_VARIANTS.items():
            pending.add(pool.submit(_run_gnlse_job, params, g_name, f_r, gs, pref))

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                kind, name, data = fut.result()
                df_list = data["pass_df_thz"]
                wt = data["wall_time_s"]
                pass_df_summary[name] = df_list
                timings_s[name] = wt
                print(
                    f"T0={t0_f:g} {name}: final {df_list[-1]:+.5f} THz ({wt:.1f} s)",
                    flush=True,
                )
                if kind == "maxwell":
                    maxwell_out[name] = data
                elif kind == "gnlse_unseeded":
                    gnlse_unseeded_out[name] = data

    timings_s["total_wall_s"] = float(time.perf_counter() - t_start)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"launch_T0_{t0_f:g}fs.json"
    payload = {
        "t0_fs": t0_f,
        "specs": SPECS,
        "f_R": FR,
        "f_R_eff": FEFF,
        "gamma_scale": GSCALE,
        "raman_envelope_weight": 1.0,
        "launch_variants": list(LAUNCH_VARIANTS),
        "n_passes": int(params["n_passes"]),
        "L_dom_m": float(params["L_dom_m"]),
        "maxwell": maxwell_out,
        "gnlse_unseeded": gnlse_unseeded_out,
        "pass_df_thz": pass_df_summary,
        "timings_s": timings_s,
    }
    out_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    """CLI entry point for the spectral Maxwell launch ablation check."""
    parser = argparse.ArgumentParser(
        description="Spectral Maxwell launch ablations (M0, M1) and unseeded GNLSE comparison."
    )
    parser.add_argument(
        "--t0-fs",
        type=float,
        required=True,
        help="Pulse duration T0 in fs (e.g. 15, 30, 60).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("mapping_out"),
        help="Output directory for launch_T0_<t0>fs.json (default: mapping_out).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Number of worker processes in the shared pool (default: 12).",
    )
    args = parser.parse_args()
    run_launch_check(args.t0_fs, args.out, workers=args.workers)


if __name__ == "__main__":
    main()
