# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Calibrate memory (`static`, `scratch`) and step time (`estimate_seconds`) for `NonlinearModule`.

Measures across five nonlinear material configurations (`chi2_edge`, `chi2_only`,
`kerr_edge`, `kerr_edge_raman`, `kerr_cell_raman_debye`) and three grid sizes
(~2e4, ~8e4, ~3e5 nonlinear E rows; distinct from the held-out 31 x 27 x 35
acceptance grid and avoiding power-of-two dimensions):

1. Exact `state` (`host` / `device`) and `static` byte counts from `mod.memory_bytes()`.
2. Peak `tracemalloc` allocation [B] during one warmed-up `_apply_nonlinear_groups` call.
3. Median wall-clock time [s] over 15 calls after 3 warm-up calls (`OMP_NUM_THREADS=1`,
   or CuPy CUDA events when `--gpu` is active).

Fits linear models ``a + b * n_rows`` by least squares and prints the table of
measurements and fitted coefficients. Writes JSON only when ``--out PATH.json``
is given.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import tracemalloc

import numpy as np

import wakis
from wakis.chi2 import Chi2Material
from wakis.dispersive import Debye, Lorentz
from wakis.nonlinear import KerrMaterial

GRID_SIZES_FULL = [
    (21, 19, 23),  # ~1.6e4 nonlinear rows
    (33, 31, 35),  # ~6.4e4 nonlinear rows
    (51, 49, 53),  # ~2.4e5 nonlinear rows
]

GRID_SIZES_QUICK = [
    (13, 11, 15),
    (19, 17, 21),
    (25, 23, 27),
]

CONFIG_NAMES = [
    "chi2_edge",
    "chi2_only",
    "kerr_edge",
    "kerr_edge_raman",
    "kerr_cell_raman_debye",
]


def _diag_chi2(val: float) -> np.ndarray:
    t = np.zeros((3, 3, 3), dtype=float)
    t[0, 0, 0] = val
    t[1, 1, 1] = val
    t[2, 2, 2] = val
    return t


def _make_material(kind: str):
    """Return `(material, params_dict)` for configuration `kind`."""
    if kind == "chi2_edge":
        mat = Chi2Material(
            eps_inf=2.2,
            chi3=1.0e-4,
            chi2_m_per_V=_diag_chi2(1.0e-4),
            poles=[Lorentz(delta_eps=0.4, omega_0=2.0 * np.pi * 1.5e9, gamma=2.0e8)],
            stencil="edge",
        )
        params = {
            "coupling": "edge",
            "chi2": True,
            "chi3": True,
            "n_lorentz": 1,
            "n_debye": 0,
            "raman": False,
        }
    elif kind == "chi2_only":
        mat = Chi2Material(
            eps_inf=2.2,
            chi3=0.0,
            chi2_m_per_V=_diag_chi2(1.0e-4),
            stencil="edge",
        )
        params = {
            "coupling": "edge",
            "chi2": True,
            "chi3": False,
            "n_lorentz": 0,
            "n_debye": 0,
            "raman": False,
        }
    elif kind == "kerr_edge":
        mat = KerrMaterial(
            eps_inf=2.1,
            chi3=1.0e-4,
            coupling="edge",
        )
        params = {
            "coupling": "edge",
            "chi2": False,
            "chi3": True,
            "n_lorentz": 0,
            "n_debye": 0,
            "raman": False,
        }
    elif kind == "kerr_edge_raman":
        mat = KerrMaterial(
            eps_inf=2.1,
            chi3=1.0e-4,
            f_R=0.18,
            omega_R=2.0 * np.pi * 1.5e9,
            gamma_R=2.0 * np.pi * 4.0e8,
            coupling="edge",
        )
        params = {
            "coupling": "edge",
            "chi2": False,
            "chi3": True,
            "n_lorentz": 0,
            "n_debye": 0,
            "raman": True,
        }
    elif kind == "kerr_cell_raman_debye":
        mat = KerrMaterial(
            eps_inf=2.1,
            chi3=1.0e-4,
            f_R=0.18,
            omega_R=2.0 * np.pi * 1.5e9,
            gamma_R=2.0 * np.pi * 4.0e8,
            poles=[Debye(delta_eps=0.3, tau=1.2e-10)],
            coupling="cell",
        )
        params = {
            "coupling": "cell",
            "chi2": False,
            "chi3": True,
            "n_lorentz": 0,
            "n_debye": 1,
            "raman": True,
        }
    else:
        raise ValueError(f"Unknown configuration {kind!r}.")
    return mat, params


def measure_point(
    kind: str,
    grid_shape: tuple[int, int, int],
    *,
    use_gpu: bool = False,
    n_warmup: int = 3,
    n_repeats: int = 15,
) -> dict:
    """Measure memory and runtime on one `(kind, grid_shape)` configuration."""
    os.environ["WAKIS_STEP_COMPOSER"] = "registry"
    nx, ny, nz = grid_shape
    grid = wakis.GridFIT3D(-0.15, 0.15, -0.15, 0.15, -0.15, 0.15, nx, ny, nz, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        cfln=0.4,
        use_gpu=use_gpu,
        verbose=0,
    )
    mat, params = _make_material(kind)
    solver.add_nonlinear_material(mat, center=(0.0, 0.0, 0.0), size=(0.26, 0.22, 0.30))
    mod = next(m for m in solver.step_registry.modules() if m.name == "nonlinear")
    n_rows = int(mod.rows().size)
    n_cells = int(sum(g["n_cells"] for g in solver._nonlinear_groups))

    rng = np.random.default_rng(3)
    e_init = 1.0e1 * rng.uniform(-1.0, 1.0, solver.E.array.size)
    if use_gpu:
        import cupy as cp

        solver.E.array[:] = cp.asarray(e_init)
    else:
        solver.E.array[:] = e_init

    solver.one_step()

    mem = mod.memory_bytes()
    state_bytes = int(mem["host"] + mem["device"])
    device_bytes = int(mem["device"])
    static_bytes = int(mem["static"])

    e_n = [
        None if g["same_eps"] else solver.E.array[g["idx"]].copy()
        for g in solver._nonlinear_groups
    ]
    tracemalloc.start()
    tracemalloc.reset_peak()
    solver._apply_nonlinear_groups(e_n)
    scratch_bytes = int(tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()

    for _ in range(n_warmup):
        solver._apply_nonlinear_groups(e_n)

    times = []
    if use_gpu:
        import cupy as cp

        cp.cuda.Stream.null.synchronize()
        for _ in range(n_repeats):
            start_ev = cp.cuda.Event()
            end_ev = cp.cuda.Event()
            start_ev.record()
            solver._apply_nonlinear_groups(e_n)
            end_ev.record()
            end_ev.synchronize()
            times.append(float(cp.cuda.get_elapsed_time(start_ev, end_ev)) * 1.0e-3)
    else:
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            solver._apply_nonlinear_groups(e_n)
            times.append(time.perf_counter() - t0)

    median_sec = float(np.median(times))
    del solver, grid, e_n
    gc.collect()

    return {
        "kind": kind,
        "grid": list(grid_shape),
        "backend": "gpu" if use_gpu else "cpu",
        "n_rows": n_rows,
        "n_cells": n_cells,
        "state_bytes": state_bytes,
        "device_bytes": device_bytes,
        "static_bytes": static_bytes,
        "scratch_bytes": scratch_bytes,
        "median_seconds": median_sec,
        "params": params,
    }


def fit_linear(rows: list[int], values: list[float]) -> dict:
    """Least-squares fit of ``y = a + b * n_rows``."""
    x = np.asarray(rows, dtype=float)
    y = np.asarray(values, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = intercept + slope * x
    max_rel_err = float(np.max(np.abs(pred - y) / np.maximum(np.abs(y), 1e-30)))
    return {
        "a": float(intercept),
        "b": float(slope),
        "max_rel_err": max_rel_err,
    }


def run_calibration(*, quick: bool = False, use_gpu: bool = False) -> dict:
    """Run the calibration sweep and return measurements and linear fits."""
    grid_sizes = GRID_SIZES_QUICK if quick else GRID_SIZES_FULL
    n_repeats = 7 if quick else 15
    backends = ["cpu"]
    if use_gpu:
        try:
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() > 0:
                backends.append("gpu")
            else:
                print("[skip] --gpu requested, but no CUDA device was found.")
        except (ImportError, RuntimeError) as exc:
            print(f"[skip] --gpu requested, but CuPy is unavailable: {exc}")

    results = {"measurements": [], "fits": {}}
    for backend in backends:
        gpu_flag = backend == "gpu"
        backend_fits = {}
        skipped_backend = False
        for kind in CONFIG_NAMES:
            pts = []
            for gs in grid_sizes:
                try:
                    pt = measure_point(
                        kind,
                        gs,
                        use_gpu=gpu_flag,
                        n_warmup=3,
                        n_repeats=n_repeats,
                    )
                except NotImplementedError as exc:
                    print(f"[skip] backend={backend} skipped: {exc}")
                    skipped_backend = True
                    break
                pts.append(pt)
                results["measurements"].append(pt)
            if skipped_backend:
                break

            rows = [p["n_rows"] for p in pts]
            cells = [p["n_cells"] for p in pts]
            statics = [p["static_bytes"] for p in pts]
            scratches = [p["scratch_bytes"] for p in pts]
            secs = [p["median_seconds"] for p in pts]

            backend_fits[kind] = {
                "n_rows": rows,
                "n_cells": cells,
                "static": fit_linear(rows, statics),
                "scratch": fit_linear(rows, scratches),
                "seconds": fit_linear(rows, secs),
                "scratch_per_row_each": [s / r for s, r in zip(scratches, rows)],
                "static_minus_8ncells_per_row": [
                    (st - 8 * c) / r for st, c, r in zip(statics, cells, rows)
                ],
                "ns_per_row_each": [1e9 * t / r for t, r in zip(secs, rows)],
            }
        if not skipped_backend and backend_fits:
            results["fits"][backend] = backend_fits
    return results


def _print_summary(results: dict) -> None:
    print(
        f"{'Backend':<7} {'Kind':<22} {'Grid':<14} {'n_rows':>8} {'n_cells':>8} "
        f"{'static [B]':>12} {'scratch [B]':>12} {'scratch/row':>11} {'median [ms]':>11} {'ns/row':>8}"
    )
    print("-" * 122)
    for m in results["measurements"]:
        g_str = f"{m['grid'][0]}x{m['grid'][1]}x{m['grid'][2]}"
        nr = m["n_rows"]
        print(
            f"{m['backend']:<7} {m['kind']:<22} {g_str:<14} {nr:>8d} {m['n_cells']:>8d} "
            f"{m['static_bytes']:>12d} {m['scratch_bytes']:>12d} "
            f"{m['scratch_bytes'] / nr:>11.2f} {1e3 * m['median_seconds']:>11.3f} "
            f"{1e9 * m['median_seconds'] / nr:>8.2f}"
        )

    print("\nFitted linear models (y = a + b * n_rows):")
    print(
        f"{'Backend':<7} {'Kind':<22} {'static b [B/row]':>18} {'(static-8*nc)/row':>18} "
        f"{'scratch a [B]':>14} {'scratch b [B/row]':>18} {'time a [s]':>12} {'time b [ns/row]':>16}"
    )
    print("-" * 132)
    for backend, kinds in results["fits"].items():
        for kind, f in kinds.items():
            st_exact = f["static_minus_8ncells_per_row"][0]
            print(
                f"{backend:<7} {kind:<22} {f['static']['b']:>18.4f} {st_exact:>18.2f} "
                f"{f['scratch']['a']:>14.1f} {f['scratch']['b']:>18.4f} "
                f"{f['seconds']['a']:>12.3e} {1e9 * f['seconds']['b']:>16.3f}"
            )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate NonlinearModule static/scratch bytes and step time."
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional path to write JSON calibration results.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a quick calibration on smaller grids.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Also run GPU calibration on CuPy if available.",
    )
    args = parser.parse_args(argv)

    results = run_calibration(quick=args.quick, use_gpu=args.gpu)
    _print_summary(results)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
