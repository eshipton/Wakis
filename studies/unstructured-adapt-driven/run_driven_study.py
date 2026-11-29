# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
S-parameter-driven adaptive tetrahedral refinement study
(`studies/unstructured-adapt-driven/run_driven_study.py`).

Usage
-----
    python studies/unstructured-adapt-driven/run_driven_study.py \
        --arm {slab,uniform,adaptive,theta03,theta07,random0,random1,random2,variant,all} \
        [--variant J] [--max-dofs N] [--max-memory-gb G] [--quick] --out DIR
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import subprocess
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import scipy

from wakis.unstructured.adapt import _LOC_E, dorfler_mark, refine_uniform
from wakis.unstructured.adapt_driven import (
    adapt_driven,
    driven_residual_indicator,
)
from wakis.unstructured.estimate import estimate_memory
from wakis.unstructured.freqdomain import (
    guide_mesh,
    rect_te10_port,
    solve_driven,
)
from wakis.unstructured.waveguide_refs import (
    iris_s_matrix_mm,
    slab_s_matrix,
)

SINGLE_ARMS = (
    "slab",
    "uniform",
    "adaptive",
    "theta03",
    "theta07",
    "random0",
    "random1",
    "random2",
    "variant",
)

PREDICTIONS = {
    "P1": (
        "uniform refinement: |S - S_ref| ∝ N^(-4/9) asymptotically "
        "(H ~ r^(-1/3) at the iris edges; S error ∝ energy error^2 ~ h^(4/3)); "
        "P2 Dörfler-adaptive: ∝ N^(-2/3); hence the DOF ratio at equal error "
        "grows like sqrt(N_A/N_0) from a common start."
    ),
    "P2": (
        "Dörfler-adaptive: |S - S_ref| ∝ N^(-2/3); hence the DOF ratio at "
        "equal error grows like sqrt(N_A/N_0) from a common start."
    ),
    "P3": ("eta_p^2 decreases strictly from pass to pass; |ΔS| need not (§3.4)."),
    "P4": (
        "the raw ΔS understates the true error by r/(1 - r) (about 2-5 for "
        "Dörfler growth); the extrapolated estimate is within a factor 3 of "
        "the true error from pass 2 on."
    ),
    "P5": (
        "a marker that picks the cells with the SMALLEST indicators refines "
        "everything except the singular edges and loses even to uniform "
        "refinement, although its ΔS becomes small: ΔS alone cannot detect a "
        "broken marker."
    ),
    "P6": (
        "remeshing noise: for unrelated meshes of equal refinement level the "
        "scatter n_k of S is independent of the refinement increment, while "
        "the nested step d_k shrinks with it; with bulk marking "
        "phi_k = n_k / d_k < 1 is expected (brief author: ~0.3 in a scratch "
        "run), so the cross-mesh step exceeds the nested one only by "
        "~(1/2) ln(1 + phi^2) and small ensembles will be UNRESOLVED. "
        "Hypothesis under test (H-N): cross-mesh steps are larger than nested "
        "steps by more than 2 standard errors."
    ),
}


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return int(ru)
    return int(ru) * 1024


def build_meta(quick: bool, max_memory_gb: float) -> dict:
    return {
        "git_sha": _git_sha(),
        "machine": platform.node(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "1"),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "peak_rss_bytes": _peak_rss_bytes(),
        "max_memory_gb": float(max_memory_gb),
        "max_memory_bytes": float(max_memory_gb * 1e9),
        "quick": bool(quick),
    }


def _make_ports(geom: dict[str, float]):
    a = geom["a_m"]
    b = geom["b_m"]
    length = geom["length_m"]
    return [
        rect_te10_port("p1", (0.0, 0.0, 0.0), (a, 0.0, 0.0), (0.0, b, 0.0)),
        rect_te10_port("p2", (0.0, 0.0, length), (a, 0.0, 0.0), (0.0, b, 0.0)),
    ]


def compute_iris_reference(
    h_m: float = 2.54e-3, f_hz: float = 10.0e9
) -> tuple[np.ndarray, dict]:
    _, geom = guide_mesh(h_m, obstacle="iris")
    s_ref, info = iris_s_matrix_mm(
        f_hz,
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=576,
        richardson=True,
    )
    ref_dict = {
        "f_hz": float(f_hz),
        "h_m": float(h_m),
        "geom": geom,
        "M": int(info["M"]),
        "N": int(info["N"]),
        "M_half": int(info["M_half"]),
        "N_half": int(info["N_half"]),
        "s_re": np.real(s_ref).tolist(),
        "s_im": np.imag(s_ref).tolist(),
        "max_diff": float(info["max_diff"]),
        "err_est": float(info["err_est"]),
        "richardson_error_estimate": float(info["err_est"]),
    }
    return s_ref, ref_dict


def fit_log_slope(history: list[dict], key: str, i_start: int, i_end: int) -> dict:
    """Least-squares fit of log10(history[i][key]) vs log10(n_dofs) on [i_start, i_end]."""
    sub = history[i_start : i_end + 1]
    if len(sub) < 2:
        return {
            "key": key,
            "slope": None,
            "slope_se": None,
            "intercept": None,
            "index_range": [int(i_start), int(i_end)],
            "dof_range": [int(sub[0]["n_dofs"]), int(sub[-1]["n_dofs"])] if sub else [],
        }
    x = np.log10([float(h["n_dofs"]) for h in sub])
    y = np.log10([max(float(h[key]), 1e-30) for h in sub])
    n = len(x)
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    sxx = float(np.sum((x - xm) ** 2))
    slope = float(np.sum((x - xm) * (y - ym)) / sxx) if sxx > 0.0 else 0.0
    intercept = float(ym - slope * xm)
    if n > 2 and sxx > 0.0:
        resid = y - (slope * x + intercept)
        s2 = float(np.sum(resid**2) / (n - 2))
        slope_se = float(np.sqrt(s2 / sxx))
    else:
        slope_se = 0.0
    return {
        "key": key,
        "slope": slope,
        "slope_se": slope_se,
        "intercept": intercept,
        "index_range": [int(i_start), int(i_end)],
        "dof_range": [int(sub[0]["n_dofs"]), int(sub[-1]["n_dofs"])],
    }


def _enrich_history(history: list[dict]) -> list[dict]:
    cum_t = 0.0
    out = []
    for k, rec in enumerate(history):
        d = dict(rec)
        d["pass"] = int(k)
        cum_t += float(d["t_total_s"])
        d["cum_wall_s"] = float(cum_t)
        d["eta2_total_v2_per_m"] = float(np.sum(d["eta2_v2_per_m"]))
        if k >= 1 and "err_ref" in d and d["err_ref"] > 0.0:
            d["ratio_delta_s_over_err_ref"] = float(d["delta_s"] / d["err_ref"])
            d["ratio_err_extrap_over_err_ref"] = float(d["err_extrap"] / d["err_ref"])
        else:
            d["ratio_delta_s_over_err_ref"] = float("nan")
            d["ratio_err_extrap_over_err_ref"] = float("nan")
        out.append(d)
    return out


def _extract_top_wall_data(mesh, geom: dict[str, float], n_dofs: int) -> dict:
    """
    Extract top-wall (y = b_m) boundary triangulation and per-triangle log10(h)
    for `unstructured_adapt_driven_mesh.png`.
    """
    b_m = float(geom["b_m"])
    bf = mesh.boundary_faces
    f_y = mesh.nodes[mesh.faces[bf], 1]
    on_top = np.all(np.abs(f_y - b_m) <= 1e-9, axis=1)
    top_faces = bf[on_top]
    top_tris_global = mesh.faces[top_faces]

    # Map each boundary face to its owning tetrahedron
    f_to_cell = np.empty(mesh.n_faces, dtype=np.int64)
    f_to_cell[mesh.cell_faces.ravel()] = np.repeat(
        np.arange(mesh.n_cells, dtype=np.int64), 4
    )
    parent_cells = f_to_cell[top_faces]

    pairs = mesh.cells[:, _LOC_E]
    d_vec = mesh.nodes[pairs[..., 1]] - mesh.nodes[pairs[..., 0]]
    h_cell = np.sqrt(np.max(np.einsum("nci,nci->nc", d_vec, d_vec), axis=1))
    h_face = mesh.edge_length[mesh.face_edges[top_faces]].max(axis=1)

    u_nodes, inv = np.unique(top_tris_global.ravel(), return_inverse=True)
    xz = np.round(mesh.nodes[u_nodes][:, [0, 2]], 7).tolist()
    tris = inv.reshape(-1, 3).tolist()
    h_t_vals = [float(f"{val:.6g}") for val in h_cell[parent_cells]]
    h_f_vals = [float(f"{val:.6g}") for val in h_face]
    log10_h = [float(f"{np.log10(val):.6g}") for val in h_face]

    return {
        "y_m": b_m,
        "n_cells_3d": int(mesh.n_cells),
        "n_dofs_3d": int(n_dofs),
        "n_triangles": len(top_faces),
        "geom": dict(geom),
        "xz_m": xz,
        "triangles": tris,
        "h_face_m": h_f_vals,
        "h_cell_m": h_t_vals,
        "log10_h_m": log10_h,
    }


def run_slab_arm(quick: bool, max_memory_bytes: float) -> dict:
    h = 2.54e-3
    f_hz = 10.0e9
    mats = {1: [1.0, 1.0], 2: [2.2, 1.3]}
    m0, geom = guide_mesh(h, n_z=(2, 2, 3), obstacle="slab")
    ports = _make_ports(geom)
    s_ref = slab_s_matrix(
        f_hz,
        geom["a_m"],
        2.2,
        1.3,
        geom["d1_m"],
        geom["t_m"],
        geom["d2_m"],
    )

    gens = (0, 3) if quick else (0, 1, 2, 3, 4, 5, 6, 7)
    cur_mesh = m0
    cur_gen = 0
    history = []
    prev_s = None
    prev_dofs = None

    for gen in gens:
        if gen > cur_gen:
            cur_mesh = refine_uniform(cur_mesh, generations=gen - cur_gen)
            cur_gen = gen
        mem_est = 2.0 * float(estimate_memory(cur_mesh, eigen=True))
        if cur_mesh.n_cells > 20000 and mem_est > max_memory_bytes:
            print(
                f"[slab gen={gen}] stopping: n_cells={cur_mesh.n_cells} "
                f"estimated memory {mem_est / 1e9:.2f} GB > {max_memory_bytes / 1e9:.2f} GB"
            )
            break

        t_iter0 = time.perf_counter()
        min_rr = float(cur_mesh.quality().min())
        h_min_m = float(cur_mesh.edge_length.min())
        h_max_m = float(cur_mesh.edge_length.max())

        sol = solve_driven(cur_mesh, f_hz, ports, materials=mats)
        t0 = time.perf_counter()
        eta2_ports = [
            float(np.sum(driven_residual_indicator(cur_mesh, sol, p_i, materials=mats)))
            for p_i in range(len(ports))
        ]
        t_estimate_s = float(time.perf_counter() - t0)

        if prev_s is None or prev_dofs is None:
            delta_s = float("nan")
            err_extrap = float("nan")
            growth = float("nan")
        else:
            delta_s = float(np.max(np.abs(sol.s - prev_s)))
            growth = float(sol.n_dofs / prev_dofs)
            r_k = (prev_dofs / sol.n_dofs) ** (2.0 / 3.0)
            err_extrap = float(delta_s * r_k / (1.0 - r_k))

        err_ref = float(np.max(np.abs(sol.s - s_ref)))
        pwr_def = float(np.max(np.abs(1.0 - np.sum(np.abs(sol.s) ** 2, axis=0))))
        rec_def = float(np.max(np.abs(sol.s - sol.s.T)))

        history.append(
            {
                "generation": int(gen),
                "n_cells": int(cur_mesh.n_cells),
                "n_dofs": int(sol.n_dofs),
                "s_re": np.real(sol.s).tolist(),
                "s_im": np.imag(sol.s).tolist(),
                "delta_s": delta_s,
                "err_extrap": err_extrap,
                "growth": growth,
                "eta2_v2_per_m": eta2_ports,
                "err_ref": err_ref,
                "power_defect": pwr_def,
                "reciprocity_defect": rec_def,
                "n_marked": int(cur_mesh.n_cells),
                "n_bisections": 0,
                "closure_rounds": 0,
                "min_radius_ratio": min_rr,
                "h_min_m": h_min_m,
                "h_max_m": h_max_m,
                "mem_est_bytes": mem_est,
                "t_assemble_s": float(sol.timings["t_assemble_s"]),
                "t_factor_s": float(sol.timings["t_factor_s"]),
                "t_solve_s": float(sol.timings["t_solve_s"]),
                "t_estimate_s": t_estimate_s,
                "t_mark_s": 0.0,
                "t_refine_s": 0.0,
                "t_total_s": float(time.perf_counter() - t_iter0),
            }
        )
        prev_s = sol.s.copy()
        prev_dofs = int(sol.n_dofs)
        del sol
        gc.collect()

    hist_en = _enrich_history(history)
    slope_n = fit_log_slope(hist_en, "err_ref", 0, len(hist_en) - 1)
    order_h = float(-3.0 * slope_n["slope"]) if slope_n["slope"] is not None else None
    return {
        "arm": "slab",
        "s_ref_re": np.real(s_ref).tolist(),
        "s_ref_im": np.imag(s_ref).tolist(),
        "history": hist_en,
        "slope_fit": slope_n,
        "fitted_order_h": order_h,
    }


def run_iris_arm(
    arm: str,
    quick: bool,
    max_dofs_arg: int | None,
    max_memory_bytes: float,
    s_ref: np.ndarray,
    variant_idx: int | None = None,
) -> dict:
    h = 2.54e-3
    f_hz = 10.0e9

    if arm == "variant":
        j_idx = 0 if variant_idx is None else int(variant_idx)
        flip_z = bool(j_idx % 2 == 1)
        jitter = 0.0 if j_idx < 2 else 0.15
        seed = j_idx
        try:
            m0, geom = guide_mesh(
                h, obstacle="iris", flip_z=flip_z, jitter=jitter, seed=seed
            )
        except ValueError as exc:
            return {
                "arm": f"variant_{j_idx}",
                "variant": j_idx,
                "flip_z": flip_z,
                "jitter": jitter,
                "seed": seed,
                "skipped": True,
                "message": str(exc),
            }
        ports = _make_ports(geom)
        max_dofs = (
            int(max_dofs_arg)
            if max_dofs_arg is not None
            else (5000 if quick else 60000)
        )
        res = adapt_driven(
            m0,
            f_hz,
            ports,
            theta=0.5,
            max_dofs=max_dofs,
            max_memory_bytes=max_memory_bytes,
            tol=1e-12,
            max_passes=25,
            s_ref=s_ref,
        )
        hist = _enrich_history(res.history)
        i0 = max(0, len(hist) // 2)
        return {
            "arm": f"variant_{j_idx}",
            "variant": j_idx,
            "flip_z": flip_z,
            "jitter": jitter,
            "seed": seed,
            "skipped": False,
            "stop_reason": res.stop_reason,
            "converged": res.converged,
            "n_cells_final": int(hist[-1]["n_cells"]),
            "n_dofs_final": int(hist[-1]["n_dofs"]),
            "history": hist,
            "slope_fit": fit_log_slope(hist, "err_ref", i0, len(hist) - 1),
            "slope_fit_end_to_end": fit_log_slope(hist, "err_ref", 0, len(hist) - 1),
        }

    m0, geom = guide_mesh(h, obstacle="iris")
    ports = _make_ports(geom)

    if arm == "uniform":
        max_passes = 4 if quick else 8
        res = adapt_driven(
            m0,
            f_hz,
            ports,
            marking="uniform",
            max_dofs=max_dofs_arg,
            max_memory_bytes=max_memory_bytes,
            tol=1e-12,
            max_passes=max_passes,
            s_ref=s_ref,
        )
        hist = _enrich_history(res.history)
        i0 = min(1, max(0, len(hist) - 2))
        return {
            "arm": "uniform",
            "stop_reason": res.stop_reason,
            "converged": res.converged,
            "n_cells_final": int(hist[-1]["n_cells"]),
            "n_dofs_final": int(hist[-1]["n_dofs"]),
            "history": hist,
            "slope_fit": fit_log_slope(hist, "err_ref", i0, len(hist) - 1),
            "slope_fit_end_to_end": fit_log_slope(hist, "err_ref", 0, len(hist) - 1),
        }

    max_dofs = (
        int(max_dofs_arg) if max_dofs_arg is not None else (8000 if quick else 250000)
    )

    if arm in ("adaptive", "theta03", "theta07"):
        theta_val = {"adaptive": 0.5, "theta03": 0.3, "theta07": 0.7}[arm]
        res = adapt_driven(
            m0,
            f_hz,
            ports,
            theta=theta_val,
            marking="dorfler",
            max_dofs=max_dofs,
            max_memory_bytes=max_memory_bytes,
            tol=1e-12,
            max_passes=25,
            s_ref=s_ref,
        )
    elif arm in ("random0", "random1", "random2"):
        seed = int(arm[-1])
        rng = np.random.default_rng(seed)

        def _rand_mark(mesh, eta2_tot, _it):
            k_mark = len(dorfler_mark(eta2_tot, theta=0.5))
            if k_mark <= 0:
                return np.empty(0, dtype=np.int64)
            return rng.choice(mesh.n_cells, size=k_mark, replace=False)

        res = adapt_driven(
            m0,
            f_hz,
            ports,
            marking=_rand_mark,
            max_dofs=max_dofs,
            max_memory_bytes=max_memory_bytes,
            tol=1e-12,
            max_passes=25,
            s_ref=s_ref,
        )
    else:
        raise ValueError(f"Unknown arm {arm!r}")

    hist = _enrich_history(res.history)
    i0 = max(0, len(hist) // 2)
    out = {
        "arm": arm,
        "stop_reason": res.stop_reason,
        "converged": res.converged,
        "n_cells_final": int(hist[-1]["n_cells"]),
        "n_dofs_final": int(hist[-1]["n_dofs"]),
        "history": hist,
        "slope_fit": fit_log_slope(hist, "err_ref", i0, len(hist) - 1),
        "slope_fit_end_to_end": fit_log_slope(hist, "err_ref", 0, len(hist) - 1),
    }
    if arm == "adaptive":
        out["initial_top_wall"] = _extract_top_wall_data(
            m0, geom, int(hist[0]["n_dofs"])
        )
        out["top_wall"] = _extract_top_wall_data(
            res.mesh, geom, int(hist[-1]["n_dofs"])
        )
    return out


def _write_json(
    outdir: str,
    stem: str,
    quick: bool,
    meta: dict,
    ref_dict: dict,
    arms_dict: dict,
) -> str:
    os.makedirs(outdir, exist_ok=True)
    meta = dict(meta)
    meta["peak_rss_bytes"] = _peak_rss_bytes()
    suffix = "_quick" if quick else ""
    path = os.path.join(outdir, f"driven_{stem}{suffix}.json")
    payload = {
        "meta": meta,
        "reference": ref_dict,
        "predictions": PREDICTIONS,
        "arms": arms_dict,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[run_driven_study] wrote {path}")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run S-parameter-driven adaptive tetrahedral refinement study."
    )
    parser.add_argument(
        "--arm",
        required=True,
        choices=(*SINGLE_ARMS, "all"),
        help="Study arm to run (or 'all').",
    )
    parser.add_argument(
        "--variant",
        type=int,
        default=None,
        help="Variant index J when --arm variant.",
    )
    parser.add_argument(
        "--max-dofs",
        type=int,
        default=None,
        help="Optional free-edge DOF cap override.",
    )
    parser.add_argument(
        "--max-memory-gb",
        type=float,
        default=2.0,
        help="Memory budget in GB (default 2.0).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick small-scale study (< 3 min).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for JSON files.",
    )
    args = parser.parse_args(argv)

    meta = build_meta(args.quick, args.max_memory_gb)
    budget_bytes = float(args.max_memory_gb * 1e9)
    s_ref, ref_dict = compute_iris_reference()

    if args.arm == "all":
        all_arms = {}
        for arm_name in (
            "slab",
            "uniform",
            "adaptive",
            "theta03",
            "theta07",
            "random0",
            "random1",
            "random2",
        ):
            if arm_name == "slab":
                res = run_slab_arm(args.quick, budget_bytes)
            else:
                res = run_iris_arm(
                    arm_name,
                    args.quick,
                    args.max_dofs,
                    budget_bytes,
                    s_ref,
                )
            all_arms[arm_name] = res
            _write_json(args.out, arm_name, args.quick, meta, ref_dict, {arm_name: res})

        n_vars = 3 if args.quick else 4
        for j_idx in range(n_vars):
            v_res = run_iris_arm(
                "variant",
                args.quick,
                args.max_dofs,
                budget_bytes,
                s_ref,
                variant_idx=j_idx,
            )
            v_key = f"variant_{j_idx}"
            all_arms[v_key] = v_res
            _write_json(args.out, v_key, args.quick, meta, ref_dict, {v_key: v_res})

        _write_json(args.out, "all", args.quick, meta, ref_dict, all_arms)
    elif args.arm == "slab":
        res = run_slab_arm(args.quick, budget_bytes)
        _write_json(args.out, "slab", args.quick, meta, ref_dict, {"slab": res})
    elif args.arm == "variant":
        if args.variant is not None:
            j_list = [int(args.variant)]
        else:
            j_list = [0, 1, 2] if args.quick else [0, 1, 2, 3]
        for j_idx in j_list:
            v_res = run_iris_arm(
                "variant",
                args.quick,
                args.max_dofs,
                budget_bytes,
                s_ref,
                variant_idx=j_idx,
            )
            v_key = f"variant_{j_idx}"
            _write_json(args.out, v_key, args.quick, meta, ref_dict, {v_key: v_res})
    else:
        res = run_iris_arm(
            args.arm,
            args.quick,
            args.max_dofs,
            budget_bytes,
            s_ref,
        )
        _write_json(args.out, args.arm, args.quick, meta, ref_dict, {args.arm: res})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
