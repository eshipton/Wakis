# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
CPU calibration study for auxiliary-material and tensor-averaging memory terms
in `wakis.estimate`.

For each auxiliary module (`nonlinear`, `gain`, `gain_semiconductor`,
`time_varying`, `plasma`, `tensor_averaging`) and three 3D grid sizes (default
32^3, 48^3, and 64^3), spawns a fresh Python subprocess to:

1. Call ``tracemalloc.start()`` before building the grid and solver.
2. Build the `GridFIT3D`, `SolverFIT3D`, and the auxiliary module from the
   public API, record ``build_peak_traced_bytes``, then call
   ``tracemalloc.reset_peak()`` right before stepping.
3. Run a few time steps and record ``peak_traced_bytes`` from
   ``tracemalloc.get_traced_memory()`` [bytes] (plus ``ru_maxrss_bytes`` as an
   extra OS RSS diagnostic field), then compute per case:
   - ``measured_step_aux_bytes = peak_traced_bytes(module) - peak_traced_bytes(baseline)``
   - ``measured_setup_aux_bytes = build_peak_traced_bytes(module) - build_peak_traced_bytes(baseline)``
4. Compute ``predicted_aux_bytes`` directly from the built solver via
   ``estimate_from_solver(solver, safety=1.0)`` with the module active minus
   the same call with that module's count zeroed via keyword override, along
   with ``ratio_step_pred_over_meas = predicted_aux_bytes / measured_step_aux_bytes``
   and (for ``tensor_averaging`` when ``measured_setup_aux_bytes > 0``)
   ``ratio_setup_pred_over_meas = predicted_aux_bytes / measured_setup_aux_bytes``,
   and record the exact counts held by the solver's groups/operators alongside
   ``nominal_count`` for reference.

Writes ``studies/estimate-aux-calibration/summary.json`` when executed.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from wakis.estimate import (
    MACHINES,
    Estimate,
    preflight,
)

MODULES = (
    "nonlinear",
    "gain",
    "gain_semiconductor",
    "time_varying",
    "plasma",
    "tensor_averaging",
)

TENSOR_UNMODELLED_NOTE = (
    "Measured tensor_averaging memory exceeds the per-tensor-cell model "
    "(_TENSOR_BYTES = 768 B/cell steady + _TENSOR_TRANSIENT = 984 B/cell "
    "transient) because of arrays in wakis/tensor_averaging.py that are not "
    "in the per-cell model: "
    "(1) full-grid (3 * solver.N,) float64 arrays in TensorOperator._inputs, "
    "assemble, and _finish: self.W (wakis/tensor_averaging.py:242, 401), "
    'self._assembled["ieps"] (wakis/tensor_averaging.py:232, 290), and '
    "_inputs temporaries L, itA, and np.where denominator "
    "(wakis/tensor_averaging.py:236-242); "
    "(2) multi-octant assembly buffers in TensorOperator._cells and "
    "TensorOperator._assemble: cells = self._cells() candidate cell stacks "
    "(wakis/tensor_averaging.py:168-196, 302), per-octant flats, wraps, "
    "_lookup(f) outputs, vgeo, diag, t, O, lam, rel, ph "
    "(wakis/tensor_averaging.py:317-363), recs_a, recs_b, and complex128 "
    "recs_w accumulated over all 8 octants x 3 pairs = up to 24 records/cell "
    "(wakis/tensor_averaging.py:310, 364-366), concatenated copies ea, eb, cw "
    "(wakis/tensor_averaging.py:372-374), _unique_rows temporaries key, uniq, "
    "inv, out (wakis/tensor_averaging.py:67-93, 376), and complex128 coef "
    "(wakis/tensor_averaging.py:377-380); "
    "(3) coupled-pair and CSR arrays in TensorOperator._finish: self.pair_a, "
    "self.pair_b, self.pair_coef (wakis/tensor_averaging.py:400) and S, ra, "
    "rb, vals_ab, vals_ba, coo_matrix, self.Kp_host "
    "(wakis/tensor_averaging.py:402-415), which in a 3D volume block hold up "
    "to 12 unique off-diagonal edge pairs (24 symmetric CSR nonzeros) per "
    "interior cell rather than 3 single-octant pairs (6 CSR nonzeros); and "
    "(4) MaterialGrid(smoothing='tensor') setup objects retained in the "
    "harness frame (design.flat_idx, design.P, 3 gradient CSR matrices "
    "design.G, design._terms, and solver.iDeps)."
)

WORKER = r"""
import json
import resource
import sys
import tracemalloc
import numpy as np
from scipy.constants import epsilon_0

import wakis
from wakis.estimate import (
    _TENSOR_BYTES,
    _TENSOR_TRANSIENT,
    estimate_from_solver,
)
from wakis.gain import FourLevelGain
from wakis.gain_semiconductor import SemiconductorGain
from wakis.inverse import MaterialGrid
from wakis.materials import Lorentz
from wakis.nonlinear import KerrMaterial
from wakis.plasma import cold_plasma
from wakis.time_varying import StepProfile, TimeVaryingDrude, TimeVaryingMaterial

module, n_str, dtype_name, steps_str = sys.argv[1:5]
n = int(n_str)
steps = int(steps_str)
dtype = getattr(np, dtype_name)


def peak_rss_bytes():
    scale = 1024 if sys.platform == "linux" else 1
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale


center = (0.5, 0.5, 0.5)
size = (0.8, 0.8, 0.8)
box_fraction = float(size[0] * size[1] * size[2])
aux_arg = None

tracemalloc.start()

grid = wakis.GridFIT3D(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, n, n, n, verbose=0)
solver = wakis.SolverFIT3D(
    grid,
    bc_low=["pec", "pec", "pec"],
    bc_high=["pec", "pec", "pec"],
    dtype=dtype,
    verbose=0,
)

if module == "baseline":
    pass
elif module == "nonlinear":
    dt_nl = float(solver.dt)
    pole = Lorentz(delta_eps=0.3, omega_0=2.0 * np.pi * 1.0e9, gamma=1.0e8)
    mat = KerrMaterial(
        eps_inf=2.25,
        chi3=1.0e-18,
        poles=[pole],
        f_R=0.18,
        tau_1=10.0 * dt_nl,
        tau_2=30.0 * dt_nl,
    )
    solver.add_nonlinear_material(mat, center=center, size=size)
    aux_arg = "nonlinear_edges"
elif module == "gain":
    omega_0 = 2.0 * np.pi * 1.0e9
    gamma = 2.0 * np.pi * 0.1e9
    n_total = 1.0e20
    kappa = 0.5 * epsilon_0 * omega_0**2 / n_total
    mat = FourLevelGain(
        omega_a=omega_0,
        gamma_a=gamma,
        tau_21=1.0e-3,
        tau_10=1.0e-11,
        tau_32=1.0e-11,
        N_total=n_total,
        pump_rate=1.0e7,
        eps_inf=2.0,
        kappa_a=kappa,
    )
    solver.add_gain_material(mat, center=center, size=size)
    aux_arg = "gain_edges"
elif module == "gain_semiconductor":
    omega_0 = 2.0 * np.pi * 1.0e9
    gamma = 2.0 * np.pi * 0.1e9
    mat = SemiconductorGain(
        omega_0=omega_0,
        gamma=gamma,
        N_tr=1.0e18,
        differential_gain=1.0e-20,
        eps_inf=4.0,
        initial_carriers=1.5e18,
    )
    solver.add_gain_material(mat, center=center, size=size)
    aux_arg = "gain_edges"
elif module == "time_varying":
    t_sw = 2.5 * float(solver.dt)
    pole = TimeVaryingDrude(
        omega_p=StepProfile(0.0, 2.0 * np.pi * 1.0e9, t_switch=t_sw),
        gamma=1.0e8,
    )
    mat = TimeVaryingMaterial(
        eps_r=StepProfile(1.0, 2.25, t_switch=t_sw),
        poles=[pole],
    )
    solver.add_time_varying_material(mat, center=center, size=size)
    aux_arg = "time_varying_edges"
elif module == "plasma":
    solver.add_dispersive_material(
        cold_plasma(2.0 * np.pi * 1.0e9, collision_rate=1.0e7),
        center=center,
        size=size,
    )
    aux_arg = "plasma_edges"
elif module == "tensor_averaging":
    design = MaterialGrid(
        center=center,
        size=size,
        shape=(9, 9, 9),
        eps_min=1.0,
        eps_max=4.0,
        smoothing="tensor",
    )
    u = np.linspace(-1.0, 1.0, 9)
    x, y, z = np.meshgrid(u, u, u, indexing="ij")
    rho = np.clip(
        0.5 + 0.4 * np.tanh(3.0 * (0.6 - np.sqrt(x**2 + y**2 + z**2))),
        0.05,
        0.95,
    )
    design.apply(solver, rho)
    solver.tensor_operator.install(solver)
    aux_arg = "tensor_cells"
else:
    raise ValueError(f"Unknown module: {module}")

_, build_peak_traced_bytes = tracemalloc.get_traced_memory()
tracemalloc.reset_peak()
for _ in range(steps):
    solver.one_step()
current_traced_bytes, peak_traced_bytes = tracemalloc.get_traced_memory()
tracemalloc.stop()
ru_maxrss_bytes = peak_rss_bytes()

cells = int(solver.N)
disp_edges = 0
plasma_edges = 0
for g in getattr(solver, "_dispersive_groups", ()):
    n_e = int(g["idx_host"].size)
    mat_g = g.get("material")
    if getattr(mat_g, "name", None) == "cold plasma":
        plasma_edges += n_e
    else:
        disp_edges += n_e

nl_edges = sum(
    int(g["idx_host"].size) for g in getattr(solver, "_nonlinear_groups", ())
)
gain_edges = sum(
    int(g["idx_host"].size) for g in getattr(solver, "_gain_groups", ())
)
tv_edges = sum(
    int(g["idx_host"].size) for g in getattr(solver, "_time_varying_groups", ())
) + sum(
    int(g["idx_host"].size)
    for g in getattr(solver, "_time_varying_h_groups", ())
)

tensor_cell_ids = []
op = getattr(solver, "tensor_operator", None)
if op is not None and getattr(op, "edges", None) is not None and op.edges.size:
    tensor_cell_ids.append(op.edges % cells)
net = getattr(solver, "dispersive_network", None)
if net is not None and getattr(net, "rows", None) is not None and net.rows.size:
    tensor_cell_ids.append(net.rows % cells)
tensor_cells_from_attrs = (
    int(np.unique(np.concatenate(tensor_cell_ids)).size)
    if tensor_cell_ids
    else 0
)

solver_counts = {
    "dispersive_edges": int(disp_edges),
    "plasma_edges": int(plasma_edges),
    "nonlinear_edges": int(nl_edges),
    "gain_edges": int(gain_edges),
    "time_varying_edges": int(tv_edges),
    "tensor_cells": int(tensor_cells_from_attrs),
}

if module == "baseline":
    n_edges_in_groups = 0
    nominal_count = 0
elif module == "tensor_averaging":
    n_edges_in_groups = 0
    nominal_count = int(round(box_fraction * (n**3)))
else:
    n_edges_in_groups = int(solver_counts[aux_arg])
    nominal_count = int(round(3.0 * box_fraction * (n**3)))

est_with = estimate_from_solver(solver, steps=steps, safety=1.0)
est_preflight = estimate_from_solver(solver, steps=steps)
if aux_arg is not None:
    est_without = estimate_from_solver(
        solver, steps=steps, safety=1.0, **{aux_arg: 0}
    )
else:
    est_without = est_with

predicted_aux_bytes = float(est_with.host_bytes - est_without.host_bytes)

factor = 2.0 if str(dtype_name).startswith("complex") else 1.0
helper_tensor_cells = int(
    round(
        est_with.breakdown.get("tensor (host)", 0.0)
        / (_TENSOR_BYTES * factor)
    )
)
operator_edges = (
    int(op.edges.size)
    if (op is not None and getattr(op, "edges", None) is not None)
    else 0
)
operator_distinct_cells = (
    int(np.unique(op.edges % cells).size) if operator_edges > 0 else 0
)
tensor_installed = bool(
    op is not None
    and getattr(op, "installed", False)
    and operator_edges > 0
)

if module == "tensor_averaging":
    if not tensor_installed:
        raise RuntimeError(
            "solver.tensor_operator is not installed or has empty edges"
        )
    if helper_tensor_cells != operator_distinct_cells:
        raise RuntimeError(
            f"helper tensor_cells ({helper_tensor_cells}) != "
            f"operator distinct cells ({operator_distinct_cells})"
        )

print(
    json.dumps(
        {
            "module": module,
            "cells": cells,
            "dtype": dtype_name,
            "peak_traced_bytes": int(peak_traced_bytes),
            "build_peak_traced_bytes": int(build_peak_traced_bytes),
            "current_traced_bytes": int(current_traced_bytes),
            "ru_maxrss_bytes": int(ru_maxrss_bytes),
            "aux_arg": aux_arg,
            "n_edges_in_groups": int(n_edges_in_groups),
            "nominal_count": int(nominal_count),
            "solver_counts": solver_counts,
            "solver_estimate_with_module_host_bytes": float(est_with.host_bytes),
            "solver_estimate_without_module_host_bytes": float(
                est_without.host_bytes
            ),
            "predicted_aux_bytes": predicted_aux_bytes,
            "preflight_host_bytes": float(est_preflight.host_bytes),
            "preflight_gpu_bytes": float(est_preflight.gpu_bytes),
            "tensor_operator_installed": tensor_installed,
            "tensor_operator_edges": operator_edges,
            "tensor_operator_distinct_cells": operator_distinct_cells,
            "tensor_cells": helper_tensor_cells,
            "tensor_model_steady_plus_transient_bytes": float(
                (_TENSOR_BYTES + _TENSOR_TRANSIENT)
                * helper_tensor_cells
                * factor
            ),
        }
    )
)
"""


def _run_case(module, n, dtype="float64", steps=5):
    """Run one configuration in a fresh subprocess and return its JSON output."""
    out = subprocess.check_output(
        [sys.executable, "-c", WORKER, module, str(n), dtype, str(steps)],
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def _resolve_preflight_machine(machine):
    """
    Return ``(preflight_key, machine_note)`` for ``preflight(...)``.

    Uses ``machine`` directly when present in ``wakis.estimate.MACHINES``;
    otherwise falls back to the documented Batch VM key ``'n2-standard-4'``.
    """
    if machine in MACHINES:
        return machine, None
    fallback = "n2-standard-4"
    note = (
        f"Machine {machine!r} is not a key in wakis.estimate.MACHINES "
        f"({sorted(MACHINES)}); preflight ran against documented key "
        f"{fallback!r}."
    )
    return fallback, note


def run_calibration(
    sizes=(32, 48, 64),
    dtype="float64",
    steps=5,
    machine="n2-standard-4",
    output_path=None,
):
    """
    Run baseline and auxiliary-module memory measurements across ``sizes``.

    Parameters
    ----------
    sizes : sequence of int, optional
        Cubic grid dimensions ``N`` for ``(N, N, N)`` domains (default
        ``(32, 48, 64)``).
    dtype : str, optional
        Field dtype name (default ``'float64'``).
    steps : int, optional
        Number of time steps executed in each subprocess (default 5).
    machine : str, optional
        Target machine recorded verbatim in ``summary.json`` and checked via
        ``preflight`` against ``wakis.estimate.MACHINES`` (default
        ``'n2-standard-4'``).
    output_path : Path or str, optional
        Destination path for ``summary.json``.

    Returns
    -------
    dict
        Calibration summary dictionary written to ``summary.json``.
    """
    if machine is None or not str(machine).strip():
        raise ValueError("machine is required for summary.json")
    machine = str(machine)
    preflight_machine, machine_note = _resolve_preflight_machine(machine)
    py_ver = platform.python_version()
    cases = []
    tensor_note_triggered = False

    for n in sizes:
        base = _run_case("baseline", n, dtype=dtype, steps=steps)
        baseline_peak = int(base["peak_traced_bytes"])
        baseline_build_peak = int(base["build_peak_traced_bytes"])
        baseline_rss = int(base["ru_maxrss_bytes"])

        for mod in MODULES:
            meas = _run_case(mod, n, dtype=dtype, steps=steps)
            peak_traced = int(meas["peak_traced_bytes"])
            build_peak_traced = int(meas["build_peak_traced_bytes"])
            measured_step_aux_bytes = peak_traced - baseline_peak
            measured_setup_aux_bytes = build_peak_traced - baseline_build_peak
            predicted_aux = float(meas["predicted_aux_bytes"])
            ratio_step = (
                float(predicted_aux / measured_step_aux_bytes)
                if measured_step_aux_bytes != 0
                else None
            )
            ratio_setup = (
                float(predicted_aux / measured_setup_aux_bytes)
                if mod == "tensor_averaging" and measured_setup_aux_bytes > 0
                else None
            )

            est_for_preflight = Estimate(
                cells=int(meas["cells"]),
                host_bytes=float(meas["preflight_host_bytes"]),
                gpu_bytes=float(meas["preflight_gpu_bytes"]),
                seconds=0.0,
            )
            problems = preflight(
                est_for_preflight, preflight_machine, raise_error=False
            )

            case_entry = {
                "module": mod,
                "cells": int(meas["cells"]),
                "dtype": dtype,
                "aux_arg": meas["aux_arg"],
                "n_edges_in_groups": int(meas["n_edges_in_groups"]),
                "solver_counts": meas["solver_counts"],
                "nominal_count": int(meas["nominal_count"]),
                "peak_traced_bytes": peak_traced,
                "baseline_peak_traced_bytes": baseline_peak,
                "build_peak_traced_bytes": build_peak_traced,
                "baseline_build_peak_traced_bytes": baseline_build_peak,
                "measured_step_aux_bytes": measured_step_aux_bytes,
                "measured_setup_aux_bytes": measured_setup_aux_bytes,
                "predicted_aux_bytes": predicted_aux,
                "solver_estimate_with_module_host_bytes": float(
                    meas["solver_estimate_with_module_host_bytes"]
                ),
                "solver_estimate_without_module_host_bytes": float(
                    meas["solver_estimate_without_module_host_bytes"]
                ),
                "ratio_step_pred_over_meas": ratio_step,
                "ratio_setup_pred_over_meas": ratio_setup,
                "ru_maxrss_bytes": int(meas["ru_maxrss_bytes"]),
                "baseline_ru_maxrss_bytes": baseline_rss,
                "machine": machine,
                "preflight_machine": preflight_machine,
                "preflight_problems": problems,
                "python_version": py_ver,
            }

            if mod == "tensor_averaging":
                model_bound = float(meas["tensor_model_steady_plus_transient_bytes"])
                case_entry["tensor_operator_installed"] = bool(
                    meas["tensor_operator_installed"]
                )
                case_entry["tensor_operator_edges"] = int(meas["tensor_operator_edges"])
                case_entry["tensor_operator_distinct_cells"] = int(
                    meas["tensor_operator_distinct_cells"]
                )
                case_entry["tensor_cells"] = int(meas["tensor_cells"])
                case_entry["tensor_model_steady_plus_transient_bytes"] = model_bound
                if max(measured_step_aux_bytes, measured_setup_aux_bytes) > model_bound:
                    case_entry["note"] = TENSOR_UNMODELLED_NOTE
                    tensor_note_triggered = True

            if measured_step_aux_bytes <= 0:
                print(json.dumps(case_entry, indent=2), file=sys.stderr)
                raise AssertionError(
                    f"measured_step_aux_bytes must be > 0 for module={mod!r}, "
                    f"size={n} (cells={case_entry['cells']}): "
                    f"got {measured_step_aux_bytes}"
                )
            if ratio_step is None or ratio_step < 1.0:
                print(json.dumps(case_entry, indent=2), file=sys.stderr)
                raise AssertionError(
                    f"ratio_step_pred_over_meas must be >= 1.0 for module={mod!r}, "
                    f"size={n} (cells={case_entry['cells']}): "
                    f"got {ratio_step}"
                )
            if mod == "tensor_averaging" and measured_setup_aux_bytes <= 0:
                print(json.dumps(case_entry, indent=2), file=sys.stderr)
                raise AssertionError(
                    f"measured_setup_aux_bytes must be > 0 for module={mod!r}, "
                    f"size={n} (cells={case_entry['cells']}): "
                    f"got {measured_setup_aux_bytes}"
                )

            cases.append(case_entry)

    summary = {
        "machine": machine,
        "preflight_machine": preflight_machine,
        "python_version": py_ver,
        "python version": py_ver,
        "gpu": {"status": "untested"},
        "cases": cases,
    }
    if machine_note is not None:
        summary["machine_note"] = machine_note
    if tensor_note_triggered:
        summary["note"] = TENSOR_UNMODELLED_NOTE

    if output_path is None:
        output_path = Path(__file__).resolve().parent / "summary.json"
    else:
        output_path = Path(output_path)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(
        description="Calibrate Wakis auxiliary-memory estimates in fresh subprocesses."
    )
    ap.add_argument(
        "--sizes",
        default="32,48,64",
        help="Comma-separated cubic grid sizes (default: 32,48,64)",
    )
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument(
        "--machine",
        default="n2-standard-4",
        help="Target machine name recorded verbatim in summary.json",
    )
    ap.add_argument("--output", default=None, help="Output summary.json path")
    args = ap.parse_args()
    sizes = tuple(int(s) for s in args.sizes.split(",") if s.strip())
    run_calibration(
        sizes=sizes,
        dtype=args.dtype,
        steps=args.steps,
        machine=args.machine,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
