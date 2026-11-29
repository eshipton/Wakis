# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Shape-derivative and reduced-basis tuning study
(`studies/unstructured-shape-tuning/run_shape_tuning_study.py`).

Usage
-----
    python studies/unstructured-shape-tuning/run_shape_tuning_study.py \
        --arm {deriv,tuning,ablation,extension,qscan,cost,all} [--quick] --out DIR
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import time

import numpy as np
import scipy
from scipy.constants import c as C0

from wakis.unstructured.adapt import bisect
from wakis.unstructured.estimate import estimate_memory
from wakis.unstructured.shape import (
    ShapeProblem,
    iris_cavity_filter,
    laplace_velocity,
    morph_range,
    volume_ratio,
)
from wakis.unstructured.tuning import (
    build_tuning_model,
    resonance,
    s_taylor,
)

ALL_SINGLE_ARMS = (
    "deriv",
    "tuning",
    "ablation",
    "extension",
    "qscan",
    "cost",
)

# Pre-registered predictions verbatim from §3.9 of Brief W5-2
PREDICTIONS = {
    "P1": (
        "`ds_direct` and `ds_adjoint` agree to <= 1e-9 relative; central "
        "differences of full re-solves on morphed meshes with step d = 1e-3 h "
        "converge as d^2 (error ratio 4 +- 0.5 between d and d/2) and their "
        "Richardson extrapolation agrees with the analytic derivative to "
        "<= 1e-6 relative."
    ),
    "P2": (
        "Tuned-model error (max over band and S entries of |S_model - S_full|) "
        "with the second-order matrix model grows as |dp|^3 (log2 of the error "
        "ratio for a doubling of dp in [2.5, 3.5]); with the first-order "
        "matrix model as |dp|^2; with exact matrices and the full basis at "
        "order >= 5 until round-off."
    ),
    "P3": (
        "Over a resonance shift of |k| = 1 and 2 linewidths the model error is "
        "<= 0.02 (a priori Q c3 eps^3 ~ 1e-2 at |k| = 2 for Q ~ 1e2, c3 = O(1)), "
        "while the first-order Taylor series of S has an error >= half the "
        "one-pole value 4 k^2 / sqrt(1 + 4 k^2), and its |S21| exceeds 1."
    ),
    "P4": (
        "Matrix truncation dominates: exact-matrix error <= 0.1 x "
        "second-order-matrix error for |k| >= 1; dropping x_ij from the basis "
        "changes the second-order-matrix error by less than a factor 2; the "
        "x0-only basis with exact matrices is second order in dp and at least "
        "10 x worse than the full basis with exact matrices at |k| = 1."
    ),
    "P5": (
        "At a fixed number of linewidths the second-order-matrix model error "
        "scales as 1 / Q^2 across iris windows of different width (within a "
        "factor 3 of the scaling between the narrowest and the widest window)."
    ),
    "P6": (
        "The discrete dS/dp depends on the interior extension only at "
        "discretisation level: Laplace extension vs the analytic linear ramp "
        "of section 4.3 differ by <= 0.05 relative at `refine=1`, and by less "
        "at `refine=2`."
    ),
    "P7": (
        "The tuned S is unitary and symmetric to <= 1e-10 for every dp "
        "(structure, not accuracy)."
    ),
    "P8": (
        "Stiffening: on a locally bisected mesh the mean Frobenius norm of the "
        "velocity gradient D over the 10 % smallest cells is smaller with "
        "`stiffen=1` than with `stiffen=0`, and `morph_range` is not smaller."
    ),
    "P9": (
        "Cost: one model build = n_exp factorizations + n_exp P "
        "(1 + n + n(n+1)/2) back-substitutions; a slider move = n_f dense "
        "solves of size `rank`. Report measured times against one full band "
        "re-solve; time ratios within 2 SE of three repeats are UNRESOLVED."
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


def _total_ram_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError):
        pass
    return int(8e9)


def build_meta(quick: bool) -> dict:
    ram = _total_ram_bytes()
    budget = min(int(0.6 * ram), int(2e9))
    preflight = {}
    for r in (1, 2, 3):
        nx, ny, nz = 9 * r + 2, 3 * r + 2, 22 * r
        n_cells = 6 * nx * ny * nz
        preflight[f"refine_{r}_cells_{n_cells}"] = float(
            estimate_memory(n_cells, dim=3, eigen=True)
        )
    return {
        "git_sha": _git_sha(),
        "machine_node": platform.node(),
        "machine_arch": platform.machine(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "ram_total_bytes": ram,
        "memory_budget_bytes": budget,
        "quick": bool(quick),
        "preflight_estimates_bytes": preflight,
    }


def _check_memory_budget(
    mesh, budget_bytes: int, label: str
) -> tuple[bool, float, str]:
    """Check `estimate_memory(mesh, eigen=True)` before any solve above 2e4 tetrahedra."""
    est = float(estimate_memory(mesh, eigen=True))
    if mesh.n_cells > 20000 and est > budget_bytes:
        reason = (
            f"Skipped {label} (n_cells={mesh.n_cells}): "
            f"estimate_memory={est / 1e9:.3f} GB > budget={budget_bytes / 1e9:.3f} GB"
        )
        print(f"[memory-guard] {reason}")
        return False, est, reason
    return True, est, ""


def _fit_log_slope(x_vals, y_vals) -> dict:
    """Least-squares fit of log10(y) vs log10(x) with standard error."""
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)
    mask = (x > 0.0) & (y > 0.0) & np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = int(x.size)
    if n < 2:
        return {
            "slope": None,
            "slope_se": None,
            "n_points": n,
            "x_range": [float(x[0]), float(x[-1])] if n == 1 else [],
        }
    lx = np.log10(x)
    ly = np.log10(y)
    xm = float(np.mean(lx))
    ym = float(np.mean(ly))
    sxx = float(np.sum((lx - xm) ** 2))
    slope = float(np.sum((lx - xm) * (ly - ym)) / sxx)
    if n >= 3 and sxx > 0.0:
        resid = ly - (ym + slope * (lx - xm))
        s2 = float(np.sum(resid**2) / (n - 2))
        se = float(np.sqrt(s2 / sxx))
    else:
        se = 0.0
    return {
        "slope": slope,
        "slope_se": se,
        "n_points": n,
        "x_range": [float(np.min(x)), float(np.max(x))],
    }


_SETUP_CACHE: dict[tuple, tuple] = {}
_K_REF_CACHE: dict[tuple, dict] = {}


def _setup_problem_and_band(refine=1, window=(2, 6)):
    """Build IrisCavity, ShapeProblem, Laplace velocities, and resonance band."""
    key = (int(refine), (int(window[0]), int(window[1])))
    if key in _SETUP_CACHE:
        return _SETUP_CACHE[key]

    geom = iris_cavity_filter(refine=refine, window=window)
    prob = ShapeProblem(geom.mesh, geom.materials, geom.port_planes)
    mask_l, val_l = geom.params["cavity_length"]
    mask_g, val_g = geom.params["iris_gap"]
    v_len = laplace_velocity(geom.mesh, mask_l, val_l, stiffen=1.0)
    v_gap = laplace_velocity(geom.mesh, mask_g, val_g, stiffen=1.0)

    a = geom.info["a_m"]
    L = geom.info["cavity_length_m"]
    h = geom.info["h_m"]
    f_te101 = (C0 / 2.0) * np.sqrt(1.0 / a**2 + 1.0 / L**2)

    scan_freqs = np.linspace(0.83, 1.03, 201) * f_te101
    s_scan = prob.s_matrix(scan_freqs)
    f0, fwhm = resonance(scan_freqs, s_scan[:, 1, 0])
    band = np.linspace(f0 - 5.0 * fwhm, f0 + 5.0 * fwhm, 81)

    d_step = 0.02 * h
    s_p = prob.s_matrix(band, nodes_m=geom.mesh.nodes + d_step * v_len)
    s_m = prob.s_matrix(band, nodes_m=geom.mesh.nodes - d_step * v_len)
    f_p, _ = resonance(band, s_p[:, 1, 0])
    f_m, _ = resonance(band, s_m[:, 1, 0])
    df0_dL = (f_p - f_m) / (2.0 * d_step)
    dp_lw = fwhm / abs(df0_dL)

    res = (
        geom,
        prob,
        (v_len, v_gap),
        {
            "f_te101_hz": float(f_te101),
            "f0_hz": float(f0),
            "fwhm_hz": float(fwhm),
            "q_factor": float(f0 / fwhm),
            "band_hz": band,
            "df0_dL_hz_per_m": float(df0_dL),
            "dp_lw_m": float(dp_lw),
        },
    )
    if int(refine) == 1:
        _SETUP_CACHE[key] = res
    return res


def _get_k_ref(prob, vels, band, dp_lw, k_val: float, window=(2, 6)):
    """Get or compute full-solve band S-matrix at shift k_val * dp_lw."""
    key = ((int(window[0]), int(window[1])), float(k_val))
    if key not in _K_REF_CACHE:
        dp = np.array([float(k_val) * dp_lw, 0.0])
        nodes_dp = prob.morphed_nodes(vels, dp)
        _K_REF_CACHE[key] = prob.s_matrix(band, nodes_m=nodes_dp)
    return _K_REF_CACHE[key]


def _extract_midheight_cut(mesh, info, v_len=None, v_gap=None, node_scalar=None):
    """
    Extract 2D triangulation on the mid-height plane y ~ b / 2 from faces or
    tetrahedron intersections for plotting.
    """
    from scipy.spatial import Delaunay

    b = info["b_m"]
    h = info["h_m"]
    # Select vacuum nodes near y = b / 2 (within 0.6 h of the mid-plane)
    vac_cells = mesh.cells[mesh.cell_tags == 1]
    vac_nodes = np.unique(vac_cells.ravel())
    pts = mesh.nodes[vac_nodes]
    y_mid = 0.5 * b
    near = np.abs(pts[:, 1] - y_mid) <= 0.65 * h
    sel_nodes = vac_nodes[near]
    zx = mesh.nodes[sel_nodes][:, [2, 0]]  # (z, x)

    tri = Delaunay(zx).simplices
    # Filter triangles whose centroid lies inside a PEC iris region
    z1, z2, z3, z4 = info["z_iris_m"]
    x_w0, x_w1 = info["window_m"]
    a = info["a_m"]
    tc = zx[tri].mean(axis=1)
    tz, tx = tc[:, 0], tc[:, 1]
    in_iris = ((tz > z1) & (tz < z2)) | ((tz > z3) & (tz < z4))
    in_win = (tx > x_w0) & (tx < x_w1)
    in_guide = (tx >= 0.0) & (tx <= a)
    keep_tri = in_guide & (~(in_iris & (~in_win)))
    tri = tri[keep_tri]

    out = {
        "y_mid_m": float(y_mid),
        "node_indices": sel_nodes.tolist(),
        "z_m": zx[:, 0].tolist(),
        "x_m": zx[:, 1].tolist(),
        "triangles": tri.tolist(),
    }
    if v_len is not None:
        out["v_len_zx"] = v_len[sel_nodes][:, [2, 0]].tolist()
        out["v_len_mag"] = np.linalg.norm(v_len[sel_nodes], axis=1).tolist()
    if v_gap is not None:
        out["v_gap_zx"] = v_gap[sel_nodes][:, [2, 0]].tolist()
        out["v_gap_mag"] = np.linalg.norm(v_gap[sel_nodes], axis=1).tolist()
    if node_scalar is not None:
        out["node_scalar"] = np.asarray(node_scalar)[sel_nodes].tolist()
    return out


def run_deriv_arm(quick: bool, budget_bytes: int) -> dict:
    refines = (1,) if quick else (1, 2, 3)
    levels = []
    curve_data = {}
    step_scan_data = {}
    node_grad_cut = {}

    for r in refines:
        geom_cand = iris_cavity_filter(refine=r)
        ok, est_b, reason = _check_memory_budget(
            geom_cand.mesh, budget_bytes, f"deriv refine={r}"
        )
        if not ok:
            levels.append(
                {
                    "refine": r,
                    "n_cells": int(geom_cand.mesh.n_cells),
                    "estimated_memory_bytes": est_b,
                    "skipped": True,
                    "skip_reason": reason,
                }
            )
            continue

        geom, prob, (v_len, v_gap), res_info = _setup_problem_and_band(refine=r)
        f0 = res_info["f0_hz"]
        fwhm = res_info["fwhm_hz"]
        h = geom.info["h_m"]
        vels = [v_len, v_gap]
        vels_arr = np.asarray(vels, dtype=float)

        freqs_eval = (
            [f0, f0 + 0.5 * fwhm]
            if quick
            else np.linspace(f0 - fwhm, f0 + fwhm, 5).tolist()
        )

        freq_records = []
        for f_hz in freqs_eval:
            f_val = float(f_hz)
            ds_dir = prob.ds_direct(f_val, vels)
            G = prob.ds_adjoint(f_val)
            ds_adj = np.einsum("qena,pna->pqe", G, vels_arr)
            rel_dir_adj = float(
                np.max(np.abs(ds_dir - ds_adj)) / np.max(np.abs(ds_dir))
            )

            _, U, lu = prob.solve(f_val)
            w = 2.0 * np.pi * f_val
            rel_lam = max(
                float(
                    np.linalg.norm(prob._adjoint_field(lu, q) - U[:, q] / (1j * w))
                    / np.linalg.norm(prob._adjoint_field(lu, q))
                )
                for q in range(prob.n_ports)
            )
            t_vec = np.array([1.0, -0.7, 0.4])
            rel_tr = float(
                np.max(np.abs(np.einsum("qena,a->qe", G, t_vec)))
                / np.max(np.abs(ds_dir))
            )

            X0 = geom.mesh.nodes
            param_records = {}
            for p_idx, (p_name, vel) in enumerate(
                (("cavity_length", v_len), ("iris_gap", v_gap))
            ):
                ana = ds_dir[p_idx]
                norm_ana = float(np.max(np.abs(ana)))
                step_factors = (1e-2, 1e-3, 5e-4, 1e-4)
                cds = {}
                errs = {}
                for sf in step_factors:
                    d = sf * h
                    sp1 = prob.s_matrix(f_val, nodes_m=X0 + d * vel)[0]
                    sm1 = prob.s_matrix(f_val, nodes_m=X0 - d * vel)[0]
                    cd = (sp1 - sm1) / (2.0 * d)
                    cds[sf] = cd
                    errs[f"{sf:.0e}"] = float(np.max(np.abs(cd - ana)) / norm_ana)

                ratio_d_d2 = errs["1e-03"] / errs["5e-04"]
                cd_rich = (4.0 * cds[5e-4] - cds[1e-3]) / 3.0
                err_rich = float(np.max(np.abs(cd_rich - ana)) / norm_ana)
                cd_rich_10 = (100.0 * cds[1e-3] - cds[1e-2]) / 99.0
                err_rich_10 = float(np.max(np.abs(cd_rich_10 - ana)) / norm_ana)

                param_records[p_name] = {
                    "ds21_direct_real": float(np.real(ana[1, 0])),
                    "ds21_direct_imag": float(np.imag(ana[1, 0])),
                    "ds21_adjoint_real": float(np.real(ds_adj[p_idx, 1, 0])),
                    "ds21_adjoint_imag": float(np.imag(ds_adj[p_idx, 1, 0])),
                    "ds21_richardson_real": float(np.real(cd_rich[1, 0])),
                    "ds21_richardson_imag": float(np.imag(cd_rich[1, 0])),
                    "fd_rel_errors": errs,
                    "ratio_1e3_over_5e4": float(ratio_d_d2),
                    "richardson_rel_error": float(err_rich),
                    "richardson_1e2_1e3_rel_error": float(err_rich_10),
                }

            freq_records.append(
                {
                    "f_hz": f_val,
                    "rel_direct_vs_adjoint": rel_dir_adj,
                    "rel_reciprocity_lam": rel_lam,
                    "rel_translation_sum": rel_tr,
                    "parameters": param_records,
                }
            )

        if r == 1:
            # 1) Dense curve across resonance for derivative figure panel (a)
            n_curve = 9 if quick else 41
            f_curve = np.linspace(f0 - 2.0 * fwhm, f0 + 2.0 * fwhm, n_curve)
            ds21_dir_curve = []
            ds21_adj_curve = []
            for fc in f_curve:
                d_c = prob.ds_direct(float(fc), [v_len])[0, 1, 0]
                G_c = prob.ds_adjoint(float(fc))
                a_c = np.einsum("na,na->", G_c[1, 0], v_len)
                ds21_dir_curve.append(complex(d_c))
                ds21_adj_curve.append(complex(a_c))

            # Richardson markers across f_curve
            n_rich = 3 if quick else 7
            idx_rich = np.linspace(0, n_curve - 1, n_rich, dtype=int)
            f_rich = f_curve[idx_rich]
            ds21_rich_pts = []
            d1 = 1e-3 * h
            d2 = 5e-4 * h
            X0 = geom.mesh.nodes
            for fr in f_rich:
                cd1 = (
                    prob.s_matrix(float(fr), nodes_m=X0 + d1 * v_len)[0, 1, 0]
                    - prob.s_matrix(float(fr), nodes_m=X0 - d1 * v_len)[0, 1, 0]
                ) / (2.0 * d1)
                cd2 = (
                    prob.s_matrix(float(fr), nodes_m=X0 + d2 * v_len)[0, 1, 0]
                    - prob.s_matrix(float(fr), nodes_m=X0 - d2 * v_len)[0, 1, 0]
                ) / (2.0 * d2)
                ds21_rich_pts.append(complex((4.0 * cd2 - cd1) / 3.0))

            curve_data = {
                "freqs_hz": f_curve.tolist(),
                "ds21_dL_direct_real": [float(z.real) for z in ds21_dir_curve],
                "ds21_dL_direct_imag": [float(z.imag) for z in ds21_dir_curve],
                "ds21_dL_adjoint_real": [float(z.real) for z in ds21_adj_curve],
                "ds21_dL_adjoint_imag": [float(z.imag) for z in ds21_adj_curve],
                "rich_freqs_hz": f_rich.tolist(),
                "ds21_dL_rich_real": [float(z.real) for z in ds21_rich_pts],
                "ds21_dL_rich_imag": [float(z.imag) for z in ds21_rich_pts],
            }

            # 2) Step-size scan at f_hi for derivative figure panel (b)
            f_hi = float(f0 + 0.5 * fwhm)
            ds_hi = prob.ds_direct(f_hi, vels)
            d_over_h = (
                [1e-2, 3e-3, 1e-3, 5e-4, 1e-4, 1e-6, 1e-7]
                if quick
                else [
                    1e-1,
                    3e-2,
                    1e-2,
                    3e-3,
                    1e-3,
                    5e-4,
                    1e-4,
                    1e-5,
                    1e-6,
                    1e-7,
                ]
            )
            err_len_scan = []
            err_gap_scan = []
            for s_fac in d_over_h:
                d = s_fac * h
                cd_l = (
                    prob.s_matrix(f_hi, nodes_m=X0 + d * v_len)[0]
                    - prob.s_matrix(f_hi, nodes_m=X0 - d * v_len)[0]
                ) / (2.0 * d)
                cd_g = (
                    prob.s_matrix(f_hi, nodes_m=X0 + d * v_gap)[0]
                    - prob.s_matrix(f_hi, nodes_m=X0 - d * v_gap)[0]
                ) / (2.0 * d)
                err_len_scan.append(
                    float(np.max(np.abs(cd_l - ds_hi[0])) / np.max(np.abs(ds_hi[0])))
                )
                err_gap_scan.append(
                    float(np.max(np.abs(cd_g - ds_hi[1])) / np.max(np.abs(ds_hi[1])))
                )
            n_tr = 4 if quick else 6
            trunc_fit = _fit_log_slope(d_over_h[:n_tr], err_len_scan[:n_tr])
            step_scan_data = {
                "f_hi_hz": f_hi,
                "h_m": float(h),
                "d_over_h": d_over_h,
                "rel_err_cavity_length": err_len_scan,
                "rel_err_iris_gap": err_gap_scan,
                "truncation_slope_fit": trunc_fit,
            }

            # 3) Node gradient map |G_21| on mid-height cut for panel (c)
            G_hi = prob.ds_adjoint(f_hi)
            g21_mag = np.linalg.norm(G_hi[1, 0], axis=1)
            node_grad_cut = _extract_midheight_cut(
                geom.mesh,
                geom.info,
                v_len=v_len,
                v_gap=v_gap,
                node_scalar=g21_mag,
            )

        levels.append(
            {
                "refine": r,
                "n_cells": int(geom.mesh.n_cells),
                "n_free": int(prob.n_free),
                "h_m": float(h),
                "estimated_memory_bytes": est_b,
                "skipped": False,
                "resonance": {k: v for k, v in res_info.items() if k != "band_hz"},
                "frequencies": freq_records,
            }
        )
        gc.collect()

    return {
        "levels": levels,
        "resonance_curve_refine1": curve_data,
        "fd_step_scan_refine1": step_scan_data,
        "midheight_cut_refine1": node_grad_cut,
    }


def run_tuning_arm(quick: bool, budget_bytes: int) -> dict:
    geom, prob, (v_len, v_gap), res_info = _setup_problem_and_band(refine=1)
    band = res_info["band_hz"]
    f0 = res_info["f0_hz"]
    fwhm = res_info["fwhm_hz"]
    dp_lw = res_info["dp_lw_m"]
    h = geom.info["h_m"]
    vels = [v_len, v_gap]

    model_o2 = build_tuning_model(prob, vels, band, order=2)
    model_o1 = build_tuning_model(prob, vels, band, order=1)
    s_full_0 = _get_k_ref(prob, vels, band, dp_lw, 0.0)
    s_mod_0 = model_o2.s_matrix([0.0, 0.0], matrix="taylor")
    err_dp0 = float(np.max(np.abs(s_mod_0 - s_full_0)))

    k_list = (
        (-2.0, -1.0, 1.0, 2.0)
        if quick
        else (-3.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 3.0)
    )

    eye2 = np.eye(2, dtype=complex)
    k_sweep = []
    curves_s21 = {
        "freqs_hz": band.tolist(),
        "k_0": {
            "full_abs": np.abs(s_full_0[:, 1, 0]).tolist(),
            "model_o2_abs": np.abs(s_mod_0[:, 1, 0]).tolist(),
            "s_taylor1_abs": np.abs(s_full_0[:, 1, 0]).tolist(),
        },
    }

    for k in k_list:
        dp = np.array([k * dp_lw, 0.0])
        min_vr = float(np.min(volume_ratio(geom.mesh, v_len, dp[0])))
        s_ref = _get_k_ref(prob, vels, band, dp_lw, k)
        s_o2 = model_o2.s_matrix(dp, matrix="taylor")
        s_o1 = model_o1.s_matrix(dp, matrix="taylor")
        s_ex = model_o2.s_matrix(dp, matrix="exact")
        s_t1 = s_taylor(prob, vels, band, dp, order=1)
        s_t2 = s_taylor(prob, vels, band, dp, order=2)

        err_o2 = float(np.max(np.abs(s_o2 - s_ref)))
        err_o1 = float(np.max(np.abs(s_o1 - s_ref)))
        err_ex = float(np.max(np.abs(s_ex - s_ref)))
        err_t1 = float(np.max(np.abs(s_t1 - s_ref)))
        err_t2 = float(np.max(np.abs(s_t2 - s_ref)))

        res_max = float(np.max(model_o2.residual(dp)))
        unit_err = max(float(np.max(np.abs(S.conj().T @ S - eye2))) for S in s_o2)
        sym_err = max(float(np.max(np.abs(S - S.T))) for S in s_o2)

        try:
            f_pk, _ = resonance(band, s_ref[:, 1, 0])
            shift_fwhm = float((f_pk - f0) / fwhm)
        except ValueError:
            shift_fwhm = None

        one_pole = float(4.0 * (k**2) / np.sqrt(1.0 + 4.0 * (k**2)))
        k_sweep.append(
            {
                "k_linewidths": float(k),
                "dp_m": float(dp[0]),
                "min_volume_ratio": min_vr,
                "shift_fwhm": shift_fwhm,
                "err_order2": err_o2,
                "err_order1": err_o1,
                "err_exact": err_ex,
                "err_s_taylor1": err_t1,
                "err_s_taylor2": err_t2,
                "one_pole_taylor1_formula": one_pole,
                "residual_max": res_max,
                "unitarity_err": unit_err,
                "symmetry_err": sym_err,
                "max_abs_s21": {
                    "full": float(np.max(np.abs(s_ref[:, 1, 0]))),
                    "order2": float(np.max(np.abs(s_o2[:, 1, 0]))),
                    "order1": float(np.max(np.abs(s_o1[:, 1, 0]))),
                    "exact": float(np.max(np.abs(s_ex[:, 1, 0]))),
                    "s_taylor1": float(np.max(np.abs(s_t1[:, 1, 0]))),
                    "s_taylor2": float(np.max(np.abs(s_t2[:, 1, 0]))),
                },
            }
        )

        if k in (-2.0, 2.0):
            tag = f"k_{int(k):+d}"
            curves_s21[tag] = {
                "full_abs": np.abs(s_ref[:, 1, 0]).tolist(),
                "model_o2_abs": np.abs(s_o2[:, 1, 0]).tolist(),
                "s_taylor1_abs": np.abs(s_t1[:, 1, 0]).tolist(),
            }

    # Iris-gap sweep across 80% of morph_range
    g_minus, g_plus = morph_range(geom.mesh, v_gap, min_volume_ratio=0.3)
    n_gap = 2 if quick else 9
    dp_gap_vals = np.linspace(0.8 * g_minus, 0.8 * g_plus, n_gap)
    gap_sweep = []
    for dg in dp_gap_vals:
        if abs(dg) < 1e-12:
            continue
        dp = np.array([0.0, float(dg)])
        nodes_dp = prob.morphed_nodes(vels, dp)
        s_ref = prob.s_matrix(band, nodes_m=nodes_dp)
        s_o2 = model_o2.s_matrix(dp, matrix="taylor")
        s_ex = model_o2.s_matrix(dp, matrix="exact")
        gap_sweep.append(
            {
                "dp_gap_m": float(dg),
                "min_volume_ratio": float(np.min(volume_ratio(geom.mesh, v_gap, dg))),
                "err_order2": float(np.max(np.abs(s_o2 - s_ref))),
                "err_exact": float(np.max(np.abs(s_ex - s_ref))),
                "residual_max": float(np.max(model_o2.residual(dp))),
            }
        )

    # Diagonal move
    dp_diag = np.array([0.5 * dp_lw, 0.1 * h])
    s_ref_diag = prob.s_matrix(band, nodes_m=prob.morphed_nodes(vels, dp_diag))
    s_o2_diag = model_o2.s_matrix(dp_diag, matrix="taylor")
    f_diag, _ = resonance(band, s_ref_diag[:, 1, 0])
    diag_record = {
        "dp_m": dp_diag.tolist(),
        "shift_fwhm": float(abs(f_diag - f0) / fwhm),
        "err_order2": float(np.max(np.abs(s_o2_diag - s_ref_diag))),
        "residual_max": float(np.max(model_o2.residual(dp_diag))),
    }

    # Slopes for positive and negative k in [0.25..2.0]
    pos_rows = [r for r in k_sweep if 0.2 <= r["k_linewidths"] <= 2.0]
    neg_rows = [r for r in k_sweep if -2.0 <= r["k_linewidths"] <= -0.2]
    by_k = {r["k_linewidths"]: r for r in k_sweep}
    log2_ratio_pos_o2 = float(
        np.log2(by_k[2.0]["err_order2"] / by_k[1.0]["err_order2"])
    )
    log2_ratio_neg_o2 = float(
        np.log2(by_k[-2.0]["err_order2"] / by_k[-1.0]["err_order2"])
    )
    log2_ratio_pos_o1 = float(
        np.log2(by_k[2.0]["err_order1"] / by_k[1.0]["err_order1"])
    )
    log2_ratio_neg_o1 = float(
        np.log2(by_k[-2.0]["err_order1"] / by_k[-1.0]["err_order1"])
    )

    cut_setup = _extract_midheight_cut(geom.mesh, geom.info, v_len=v_len, v_gap=v_gap)

    return {
        "geometry_info": {
            k: list(v) if isinstance(v, tuple) else v for k, v in geom.info.items()
        },
        "resonance": {k: v for k, v in res_info.items() if k != "band_hz"},
        "model_summary": {
            "rank": int(model_o2.rank),
            "converged": bool(model_o2.converged),
            "n_expansions": len(model_o2.expansion_freqs_hz),
            "expansion_freqs_hz": model_o2.expansion_freqs_hz.tolist(),
            "residual_history": model_o2.residual_history.tolist(),
            "cond_max": float(model_o2.cond_max),
            "err_dp0": err_dp0,
            "residual_dp0_max": float(np.max(model_o2.residual([0.0, 0.0]))),
        },
        "k_sweep": k_sweep,
        "gap_sweep": gap_sweep,
        "diagonal_move": diag_record,
        "slopes": {
            "order2_pos": _fit_log_slope(
                [r["k_linewidths"] for r in pos_rows],
                [r["err_order2"] for r in pos_rows],
            ),
            "order2_neg": _fit_log_slope(
                [abs(r["k_linewidths"]) for r in neg_rows],
                [r["err_order2"] for r in neg_rows],
            ),
            "order1_pos": _fit_log_slope(
                [r["k_linewidths"] for r in pos_rows],
                [r["err_order1"] for r in pos_rows],
            ),
            "order1_neg": _fit_log_slope(
                [abs(r["k_linewidths"]) for r in neg_rows],
                [r["err_order1"] for r in neg_rows],
            ),
            "exact_pos": _fit_log_slope(
                [r["k_linewidths"] for r in pos_rows],
                [r["err_exact"] for r in pos_rows],
            ),
            "log2_ratio_2_over_1_order2_pos": log2_ratio_pos_o2,
            "log2_ratio_2_over_1_order2_neg": log2_ratio_neg_o2,
            "log2_ratio_2_over_1_order1_pos": log2_ratio_pos_o1,
            "log2_ratio_2_over_1_order1_neg": log2_ratio_neg_o1,
        },
        "curves_s21": curves_s21,
        "setup_cut": cut_setup,
    }


def run_ablation_arm(quick: bool, budget_bytes: int) -> dict:
    _, prob, (v_len, v_gap), res_info = _setup_problem_and_band(refine=1)
    band = res_info["band_hz"]
    dp_lw = res_info["dp_lw_m"]
    vels = [v_len, v_gap]

    k_list = (-1.0, 1.0, 2.0) if quick else (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
    s_refs = {}
    for k in k_list:
        s_refs[k] = _get_k_ref(prob, vels, band, dp_lw, k)

    bases = [
        ("x0",),
        ("x0", "xi"),
        ("x0", "xi", "xij"),
    ]
    combinations = []
    for b_tuple in bases:
        b_label = "+".join(b_tuple)
        mod_o1 = build_tuning_model(prob, vels, band, order=1, basis=b_tuple)
        mod_o2 = build_tuning_model(prob, vels, band, order=2, basis=b_tuple)

        for mat_mode in ("order1", "order2", "exact"):
            errs_by_k = {}
            for k in k_list:
                dp = np.array([k * dp_lw, 0.0])
                if mat_mode == "order1":
                    s_m = mod_o1.s_matrix(dp, matrix="taylor")
                elif mat_mode == "order2":
                    s_m = mod_o2.s_matrix(dp, matrix="taylor")
                else:
                    s_m = mod_o2.s_matrix(dp, matrix="exact")
                errs_by_k[str(k)] = float(np.max(np.abs(s_m - s_refs[k])))

            pos_ks = [k for k in k_list if k > 0]
            pos_errs = [errs_by_k[str(k)] for k in pos_ks]
            slope_fit = _fit_log_slope(pos_ks, pos_errs)
            combinations.append(
                {
                    "basis": list(b_tuple),
                    "basis_label": b_label,
                    "matrix_mode": mat_mode,
                    "rank": int(mod_o2.rank),
                    "n_expansions": len(mod_o2.expansion_freqs_hz),
                    "converged": bool(mod_o2.converged),
                    "errors_by_k": errs_by_k,
                    "fitted_order_pos": slope_fit,
                }
            )

    return {
        "k_values": list(k_list),
        "combinations": combinations,
    }


def run_extension_arm(quick: bool, budget_bytes: int) -> dict:
    refines = (1,) if quick else (1, 2, 3)
    p6_levels = []
    for r in refines:
        geom_cand = iris_cavity_filter(refine=r)
        ok, est_b, reason = _check_memory_budget(
            geom_cand.mesh, budget_bytes, f"extension refine={r}"
        )
        if not ok:
            p6_levels.append(
                {
                    "refine": r,
                    "n_cells": int(geom_cand.mesh.n_cells),
                    "estimated_memory_bytes": est_b,
                    "skipped": True,
                    "skip_reason": reason,
                }
            )
            continue

        geom, prob, (v_len1, _), res_info = _setup_problem_and_band(refine=r)
        f_hi = float(res_info["f0_hz"] + 0.5 * res_info["fwhm_hz"])
        mask_l, val_l = geom.params["cavity_length"]
        v_len0 = laplace_velocity(geom.mesh, mask_l, val_l, stiffen=0.0)

        _z1, z2, z3, _z4 = geom.info["z_iris_m"]
        z = geom.mesh.nodes[:, 2]
        v_ramp = np.zeros_like(geom.mesh.nodes)
        v_ramp[:, 2] = np.clip((z - z2) / (z3 - z2), 0.0, 1.0)

        ds_s1 = prob.ds_direct(f_hi, [v_len1])[0]
        ds_s0 = prob.ds_direct(f_hi, [v_len0])[0]
        ds_rmp = prob.ds_direct(f_hi, [v_ramp])[0]

        rel_s1_vs_ramp = float(np.max(np.abs(ds_s1 - ds_rmp)) / np.max(np.abs(ds_s1)))
        rel_s0_vs_ramp = float(np.max(np.abs(ds_s0 - ds_rmp)) / np.max(np.abs(ds_s0)))
        rel_s1_vs_s0 = float(np.max(np.abs(ds_s1 - ds_s0)) / np.max(np.abs(ds_s1)))

        p6_levels.append(
            {
                "refine": r,
                "n_cells": int(geom.mesh.n_cells),
                "n_free": int(prob.n_free),
                "h_m": float(geom.info["h_m"]),
                "f_hi_hz": f_hi,
                "skipped": False,
                "rel_stiffen1_vs_ramp": rel_s1_vs_ramp,
                "rel_stiffen0_vs_ramp": rel_s0_vs_ramp,
                "rel_stiffen1_vs_stiffen0": rel_s1_vs_s0,
            }
        )
        gc.collect()

    # P8 local bisection stiffening check on refine=1
    geom1 = iris_cavity_filter(refine=1)
    m = geom1.mesh
    info = geom1.info
    h = info["h_m"]
    a = info["a_m"]
    z1, z2, z3, z4 = info["z_iris_m"]
    z_total = info["z_total_m"]
    x_w0, x_w1 = info["window_m"]

    for radius in (1.2 * h, 0.6 * h):
        cent = m.nodes[m.cells].mean(axis=1)
        dz = np.maximum(0.0, np.maximum(z3 - cent[:, 2], cent[:, 2] - z4))
        dist = np.hypot(cent[:, 0] - x_w1, dz)
        marked = np.flatnonzero((m.cell_tags == 1) & (dist <= radius))
        m, _ = bisect(m, marked)

    tol = 1e-6 * h
    x, z = m.nodes[:, 0], m.nodes[:, 2]
    port_mask = (np.abs(z - 0.0) <= tol) | (np.abs(z - z_total) <= tol)
    in_z12 = (z >= z1 - tol) & (z <= z2 + tol)
    in_z34 = (z >= z3 - tol) & (z <= z4 + tol)
    edge = (in_z12 | in_z34) & (np.abs(x - x_w1) <= tol)
    mask_gap = np.zeros((m.n_nodes, 3), dtype=bool)
    val_gap = np.zeros((m.n_nodes, 3), dtype=float)
    mask_gap[:, 1] = True
    mask_gap[:, 2] = True
    x0_nodes = (
        (x <= 0.0 + tol)
        | (x >= a - tol)
        | port_mask
        | ((in_z12 | in_z34) & (x <= x_w0 + tol))
    )
    mask_gap[x0_nodes | edge, 0] = True
    val_gap[edge, 0] = 1.0

    v0 = laplace_velocity(m, mask_gap, val_gap, stiffen=0.0)
    v1 = laplace_velocity(m, mask_gap, val_gap, stiffen=1.0)
    g = m.barycentric_gradients()
    D0 = np.einsum("nja,njb->nab", v0[m.cells], g)
    D1 = np.einsum("nja,njb->nab", v1[m.cells], g)
    frob0 = np.sqrt(np.einsum("nab,nab->n", D0, D0))
    frob1 = np.sqrt(np.einsum("nab,nab->n", D1, D1))
    n_small = max(1, int(0.10 * m.n_cells))
    small_idx = np.argsort(m.cell_volume)[:n_small]
    mean_frob0 = float(np.mean(frob0[small_idx]))
    mean_frob1 = float(np.mean(frob1[small_idx]))
    r0 = morph_range(m, v0)
    r1 = morph_range(m, v1)

    return {
        "p6_extension_levels": p6_levels,
        "p8_bisected_stiffening": {
            "n_cells": int(m.n_cells),
            "n_small_10pct": int(n_small),
            "mean_frob_stiffen0": mean_frob0,
            "mean_frob_stiffen1": mean_frob1,
            "frob_ratio_stiffen1_over_0": float(mean_frob1 / mean_frob0),
            "morph_range_stiffen0_m": list(r0),
            "morph_range_stiffen1_m": list(r1),
            "span_stiffen0_m": float(r0[1] - r0[0]),
            "span_stiffen1_m": float(r1[1] - r1[0]),
        },
    }


def run_qscan_arm(quick: bool, budget_bytes: int) -> dict:
    windows = [(2, 6)] if quick else [(2, 5), (2, 6), (2, 7), (1, 7)]
    rows = []
    for win in windows:
        try:
            _, prob, (v_len, v_gap), res_info = _setup_problem_and_band(
                refine=1, window=win
            )
        except ValueError as exc:
            rows.append(
                {
                    "window": list(win),
                    "single_resonance": False,
                    "skip_reason": str(exc),
                }
            )
            continue

        band = res_info["band_hz"]
        dp_lw = res_info["dp_lw_m"]
        vels = [v_len, v_gap]
        model = build_tuning_model(prob, vels, band, order=2)

        errs_k = {}
        for k in (-2.0, -1.0, 1.0, 2.0):
            dp = np.array([k * dp_lw, 0.0])
            s_ref = _get_k_ref(prob, vels, band, dp_lw, k, window=win)
            s_mod = model.s_matrix(dp, matrix="taylor")
            errs_k[str(k)] = float(np.max(np.abs(s_mod - s_ref)))

        err_k1 = max(errs_k["-1.0"], errs_k["1.0"])
        err_k2 = max(errs_k["-2.0"], errs_k["2.0"])
        q_val = res_info["q_factor"]
        rows.append(
            {
                "window": list(win),
                "single_resonance": True,
                "f0_hz": res_info["f0_hz"],
                "fwhm_hz": res_info["fwhm_hz"],
                "q_factor": q_val,
                "dp_lw_m": dp_lw,
                "err_abs_k1": float(err_k1),
                "err_abs_k2": float(err_k2),
                "err_k1_times_q2": float(err_k1 * (q_val**2)),
                "err_k2_times_q2": float(err_k2 * (q_val**2)),
                "errors_by_k": errs_k,
            }
        )

    valid = [r for r in rows if r.get("single_resonance")]
    scaling_summary = {}
    if len(valid) >= 2:
        valid_sorted = sorted(valid, key=lambda r: r["q_factor"])
        w_wide = valid_sorted[0]  # lowest Q (widest window)
        w_narrow = valid_sorted[-1]  # highest Q (narrowest window)
        q_ratio2 = (w_narrow["q_factor"] / w_wide["q_factor"]) ** 2
        err_ratio_k1 = w_wide["err_abs_k1"] / max(w_narrow["err_abs_k1"], 1e-30)
        err_ratio_k2 = w_wide["err_abs_k2"] / max(w_narrow["err_abs_k2"], 1e-30)
        scaling_summary = {
            "lowest_q_window": w_wide["window"],
            "highest_q_window": w_narrow["window"],
            "q_ratio_narrow_over_wide": float(
                w_narrow["q_factor"] / w_wide["q_factor"]
            ),
            "q_ratio_squared": float(q_ratio2),
            "err_ratio_wide_over_narrow_k1": float(err_ratio_k1),
            "err_ratio_wide_over_narrow_k2": float(err_ratio_k2),
            "scaling_factor_k1": float(err_ratio_k1 / q_ratio2),
            "scaling_factor_k2": float(err_ratio_k2 / q_ratio2),
            "slope_err_k1_vs_q": _fit_log_slope(
                [r["q_factor"] for r in valid],
                [r["err_abs_k1"] for r in valid],
            ),
            "slope_err_k2_vs_q": _fit_log_slope(
                [r["q_factor"] for r in valid],
                [r["err_abs_k2"] for r in valid],
            ),
        }

    return {
        "windows": rows,
        "scaling_summary": scaling_summary,
    }


def _stats_3_repeats(times_s: list[float]) -> dict:
    arr = np.asarray(times_s, dtype=float)
    mean = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {
        "repeats_s": [float(v) for v in arr],
        "mean_s": mean,
        "se_s": se,
    }


def run_cost_arm(quick: bool, budget_bytes: int) -> dict:
    geom, prob, (v_len, v_gap), res_info = _setup_problem_and_band(refine=1)
    band = res_info["band_hz"]
    dp_lw = res_info["dp_lw_m"]
    vels = [v_len, v_gap]
    dp_test = np.array([1.0 * dp_lw, 0.0])
    nodes_dp = prob.morphed_nodes(vels, dp_test)

    # Warm-up
    model = build_tuning_model(prob, vels, band, order=2)
    _ = model.s_matrix(dp_test, matrix="taylor")

    build_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        model = build_tuning_model(prob, vels, band, order=2)
        build_times.append(time.perf_counter() - t0)

    full_band_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = prob.s_matrix(band, nodes_m=nodes_dp)
        full_band_times.append(time.perf_counter() - t0)

    slider_taylor_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = model.s_matrix(dp_test, matrix="taylor")
        slider_taylor_times.append(time.perf_counter() - t0)

    slider_exact_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = model.s_matrix(dp_test, matrix="exact")
        slider_exact_times.append(time.perf_counter() - t0)

    st_build = _stats_3_repeats(build_times)
    st_full = _stats_3_repeats(full_band_times)
    st_tay = _stats_3_repeats(slider_taylor_times)
    st_ex = _stats_3_repeats(slider_exact_times)

    n_par = len(vels)
    n_exp = len(model.expansion_freqs_hz)
    n_ports = int(prob.n_ports)
    n_backsubs_per_exp = n_ports * (1 + n_par + n_par * (n_par + 1) // 2)

    se_build_vs_full = float(np.hypot(st_build["se_s"], st_full["se_s"]))
    unresolved_build_vs_full = (
        abs(st_build["mean_s"] - st_full["mean_s"]) <= 2.0 * se_build_vs_full
    )
    se_tay_vs_full = float(np.hypot(st_tay["se_s"], st_full["se_s"]))
    unresolved_tay_vs_full = (
        abs(st_tay["mean_s"] - st_full["mean_s"]) <= 2.0 * se_tay_vs_full
    )

    return {
        "n_cells": int(geom.mesh.n_cells),
        "n_free": int(prob.n_free),
        "n_ports": n_ports,
        "n_par": n_par,
        "n_band_freqs": int(band.size),
        "n_exp": n_exp,
        "rank": int(model.rank),
        "factorizations_in_build": n_exp,
        "backsubstitutions_in_build": int(n_exp * n_backsubs_per_exp),
        "model_build": st_build,
        "full_band_resolve": st_full,
        "slider_move_taylor": {
            **st_tay,
            "ms_per_band_move": float(st_tay["mean_s"] * 1e3),
            "ms_se": float(st_tay["se_s"] * 1e3),
        },
        "slider_move_exact": {
            **st_ex,
            "ms_per_band_move": float(st_ex["mean_s"] * 1e3),
            "ms_se": float(st_ex["se_s"] * 1e3),
        },
        "ratios": {
            "build_over_full_band": float(
                st_build["mean_s"] / max(st_full["mean_s"], 1e-12)
            ),
            "build_vs_full_band_status": (
                "UNRESOLVED" if unresolved_build_vs_full else "RESOLVED"
            ),
            "full_band_over_slider_taylor": float(
                st_full["mean_s"] / max(st_tay["mean_s"], 1e-12)
            ),
            "slider_taylor_vs_full_band_status": (
                "UNRESOLVED" if unresolved_tay_vs_full else "RESOLVED"
            ),
            "full_band_over_slider_exact": float(
                st_full["mean_s"] / max(st_ex["mean_s"], 1e-12)
            ),
        },
    }


def _run_single_arm(arm: str, quick: bool, budget_bytes: int) -> dict:
    if arm == "deriv":
        return run_deriv_arm(quick, budget_bytes)
    if arm == "tuning":
        return run_tuning_arm(quick, budget_bytes)
    if arm == "ablation":
        return run_ablation_arm(quick, budget_bytes)
    if arm == "extension":
        return run_extension_arm(quick, budget_bytes)
    if arm == "qscan":
        return run_qscan_arm(quick, budget_bytes)
    if arm == "cost":
        return run_cost_arm(quick, budget_bytes)
    raise ValueError(f"Unknown arm {arm!r}")


def _write_arm_json(
    outdir: str,
    arm_name: str,
    quick: bool,
    meta: dict,
    arms_dict: dict,
) -> str:
    os.makedirs(outdir, exist_ok=True)
    suffix = "_quick" if quick else ""
    out_path = os.path.join(outdir, f"shape_tuning_{arm_name}{suffix}.json")
    payload = {
        "meta": meta,
        "predictions": PREDICTIONS,
        "arms": arms_dict,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[run_shape_tuning_study] wrote {out_path}")
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run shape-derivative and derivative-tuning study arms."
    )
    parser.add_argument(
        "--arm",
        required=True,
        choices=(*ALL_SINGLE_ARMS, "all"),
        help="Study arm to run (or 'all').",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick study mode (< 3 min, refine=1).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for JSON results.",
    )
    args = parser.parse_args(argv)

    meta = build_meta(args.quick)
    budget = int(meta["memory_budget_bytes"])

    if args.arm == "all":
        all_arms = {}
        for arm_name in ALL_SINGLE_ARMS:
            t0 = time.perf_counter()
            res = _run_single_arm(arm_name, args.quick, budget)
            all_arms[arm_name] = res
            _write_arm_json(args.out, arm_name, args.quick, meta, {arm_name: res})
            print(
                f"[run_shape_tuning_study] finished arm={arm_name} in "
                f"{time.perf_counter() - t0:.2f}s"
            )
        _write_arm_json(args.out, "all", args.quick, meta, all_arms)
    else:
        t0 = time.perf_counter()
        res = _run_single_arm(args.arm, args.quick, budget)
        _write_arm_json(args.out, args.arm, args.quick, meta, {args.arm: res})
        print(
            f"[run_shape_tuning_study] finished arm={args.arm} in "
            f"{time.perf_counter() - t0:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
