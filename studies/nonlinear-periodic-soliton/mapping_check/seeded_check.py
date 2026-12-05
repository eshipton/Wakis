# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Maxwell (M0, M1z, M1s) and unseeded/pass-1-seeded GNLSE comparison driver
using fast periodic-box specifications and a single process pool.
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

import numpy as np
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

MAXWELL_JOBS = {
    "M0": (0.0, "zero"),
    "M1z": (FR, "zero"),
    "M1s": (FR, "steady"),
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
) -> tuple[str, str, dict]:
    """
    Execute one Maxwell pass study run and return serializable diagnostics.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    name : str
        Run identifier (``'M0'``, ``'M1z'``, or ``'M1s'``).
    f_r : float
        Raman fraction [-].
    raman_init : {'zero', 'steady'}
        Raman state initialization mode.

    Returns
    -------
    kind : str
        ``'maxwell'``.
    name : str
        Run identifier.
    payload : dict
        Serializable dictionary with pass frequency shifts [THz], distances [m],
        peak intensities [W/m^2], untapered pass-1 window arrays, and timing [s].
    """
    res = r.run_maxwell_pass_study(params, f_R=f_r, raman_init=raman_init)
    out = {
        "f_R": float(f_r),
        "raman_init": str(res["raman_init"]),
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass1_window_E_v_m": np.asarray(
            res["pass1_window_E_v_m"], dtype=float
        ).tolist(),
        "pass1_window_t_s": np.asarray(res["pass1_window_t_s"], dtype=float).tolist(),
        "wall_time_s": float(res["wall_time_s"]),
    }
    if "pass_i_peak_w_m2" in res:
        out["pass_i_peak_w_m2"] = [float(x) for x in res["pass_i_peak_w_m2"]]
    return "maxwell", name, out


def _run_gnlse_job(
    params: dict,
    kind: str,
    name: str,
    f_r: float,
    gamma_scale: float,
    prefactor: str,
    a0_override: np.ndarray | None = None,
    z_max: float | None = None,
    n_passes: int | None = None,
    seed_source: str | None = None,
) -> tuple[str, str, dict]:
    """
    Execute an unseeded or Maxwell-seeded GNLSE run.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    kind : {'gnlse_unseeded', 'gnlse_seeded'}
        Task category.
    name : str
        Run identifier.
    f_r : float
        GNLSE Raman fraction [-].
    gamma_scale : float
        Multiplier applied to ``params['gamma_w_m']`` [-].
    prefactor : {'shock', 'maxwell_1d'}
        Spectral nonlinear prefactor mode.
    a0_override : ndarray of complex, optional
        Complex initial envelope ``A_0(T)`` [W^(1/2)/m] on the GNLSE grid.
    z_max : float, optional
        Total propagation distance [m].
    n_passes : int, optional
        Number of passes to record [-].
    seed_source : str, optional
        Source Maxwell run identifier when seeded.

    Returns
    -------
    kind : str
        Task category.
    name : str
        Run identifier.
    payload : dict
        Serializable dictionary with pass frequency shifts [THz], distances [m],
        peak intensities [W/m^2], and wall time [s].
    """
    gamma_override = (
        None
        if gamma_scale == 1.0 and seed_source == "M0"
        else float(gamma_scale) * float(params["gamma_w_m"])
    )
    res = r.solve_gnlse(
        params,
        f_R=f_r,
        raman_envelope_weight=1.0,
        gamma_override=gamma_override,
        nonlinear_prefactor=prefactor,
        record_every_step=False,
        A0_override=a0_override,
        z_max=z_max,
        n_passes=n_passes,
    )
    out = {
        "f_R": float(f_r),
        "gamma_scale": float(gamma_scale),
        "raman_envelope_weight": 1.0,
        "nonlinear_prefactor": prefactor,
        "seed_source": seed_source,
        "fc_0_hz": float(res["fc_0_hz"]),
        "pass_distances_m": [float(x) for x in res["pass_distances_m"]],
        "pass_df_thz": [float(x) for x in res["pass_df_thz"]],
        "pass_i_peak_w_m2": [float(x) for x in res["pass_i_peak_w_m2"]],
        "wall_time_s": float(res["wall_time_s"]),
    }
    return kind, name, out


def run_seeded_check(t0_fs: float, out_dir: Path, workers: int = 12) -> Path:
    """
    Run M0/M1z/M1s Maxwell, unseeded GNLSE, and pass-1-seeded GNLSE in one pool.

    Parameters
    ----------
    t0_fs : float
        Soliton duration parameter ``T0`` [fs].
    out_dir : Path
        Directory where ``seeded_T0_<t0>fs.json`` is written.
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
    n_passes_seed = int(params["n_passes"]) - 1
    z_max_seed = float(n_passes_seed) * float(params["L_dom_m"])

    maxwell_out: dict[str, dict] = {}
    gnlse_unseeded_out: dict[str, dict] = {}
    gnlse_seeded_out: dict[str, dict] = {}
    pass_df_summary: dict[str, list[float]] = {}
    timings_s: dict[str, float] = {}

    with ProcessPoolExecutor(
        max_workers=int(workers), initializer=_init_worker
    ) as pool:
        pending = set()
        for m_name, (f_r, r_init) in MAXWELL_JOBS.items():
            pending.add(pool.submit(_run_maxwell_job, params, m_name, f_r, r_init))
        for g_name, (f_r, gs, pref) in UNSEEDED_VARIANTS.items():
            pending.add(
                pool.submit(
                    _run_gnlse_job,
                    params,
                    "gnlse_unseeded",
                    g_name,
                    f_r,
                    gs,
                    pref,
                )
            )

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
                    seed_a0 = r.gnlse_seed_from_maxwell(
                        np.asarray(data["pass1_window_E_v_m"], dtype=float),
                        np.asarray(data["pass1_window_t_s"], dtype=float),
                        params,
                    )
                    if name == "M0":
                        f_r_seed = 0.0
                        gs_seed = 1.0
                    else:
                        f_r_seed = FEFF
                        gs_seed = GSCALE
                    for pref in ("shock", "maxwell_1d"):
                        seed_name = f"G_seed_{name}_{pref}"
                        pending.add(
                            pool.submit(
                                _run_gnlse_job,
                                params,
                                "gnlse_seeded",
                                seed_name,
                                f_r_seed,
                                gs_seed,
                                pref,
                                seed_a0,
                                z_max_seed,
                                n_passes_seed,
                                name,
                            )
                        )
                elif kind == "gnlse_unseeded":
                    gnlse_unseeded_out[name] = data
                elif kind == "gnlse_seeded":
                    gnlse_seeded_out[name] = data

    timings_s["total_wall_s"] = float(time.perf_counter() - t_start)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"seeded_T0_{t0_f:g}fs.json"
    payload = {
        "t0_fs": t0_f,
        "specs": SPECS,
        "f_R": FR,
        "f_R_eff": FEFF,
        "gamma_scale": GSCALE,
        "raman_envelope_weight": 1.0,
        "n_passes": int(params["n_passes"]),
        "n_passes_seeded": n_passes_seed,
        "L_dom_m": float(params["L_dom_m"]),
        "z_max_seeded_m": z_max_seed,
        "maxwell": maxwell_out,
        "gnlse_unseeded": gnlse_unseeded_out,
        "gnlse_seeded": gnlse_seeded_out,
        "pass_df_thz": pass_df_summary,
        "timings_s": timings_s,
    }
    out_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    """CLI entry point for the Maxwell pass-1 seeded GNLSE check."""
    parser = argparse.ArgumentParser(
        description="Maxwell (M0, M1z, M1s) and seeded/unseeded GNLSE comparison."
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
        help="Output directory for seeded_T0_<t0>fs.json (default: mapping_out).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Number of worker processes in the shared pool (default: 12).",
    )
    args = parser.parse_args()
    run_seeded_check(args.t0_fs, args.out, workers=args.workers)


if __name__ == "__main__":
    main()
