# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Study runner for time-domain ring-down extrapolation (`wakis.ringdown`).

Usage:
    python studies/td-extrapolation/run_ringdown_study.py \
        --arm {cavity_r1500,cavity_r5000,cavity_r15000,line_open,line_echo,all} \
        [--quick] --out DIR
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wakis
from wakis.lumped import LumpedPort
from wakis.ringdown import (
    RingdownStopper,
    decimation_factor,
    dtft,
    extrapolated_dtft,
)
from wakis.sources import GaussianSource
from wakis.sparameters import s_matrix

PREDICTIONS = {
    "P1": (
        "cavity, tol_s = 1e-3: stop at <= 1/10 of the reference steps with "
        "|S_ext - S_ref| <= 3e-3 while truncation there is wrong by >= 0.1."
    ),
    "P2": (
        "effectivity |S_ext - S_ref|_max / err_est <= 5 at the stop and at "
        "later checks of a continued run."
    ),
    "P3": (
        "port-impedance scan R = 1.5, 5, 15 kOhm (Q proportional to R): n_stop "
        "changes by less than a factor 2 while the steps plain truncation needs "
        "for the same accuracy grow ~ in proportion to R (saving proportional to Q)."
    ),
    "P4": "unitarity defect <= 5e-3 and |energy_closure - 1| <= pi fmax dt + 0.02.",
    "P5": (
        "on this 2139-cell bed the fit time can exceed the stepping time saved; "
        "the break-even grid size is far below practical 3D grids (report it)."
    ),
    "P6": "low-Q open line: no saving, identical S.",
    "P7": (
        "echo line: closure < 0.5 before the echo; the guard-off outcome is "
        "reported whatever it is."
    ),
}


def _collect_meta(quick=False):
    git_sha = "unknown"
    try:
        git_sha = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT)
            .decode("utf-8")
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        git_sha = "unknown"
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if "model name" in line:
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "git_sha": git_sha,
        "machine": platform.node(),
        "platform": platform.platform(),
        "cpu_model": cpu,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
        "quick": bool(quick),
    }


def _serialize_info(info):
    out = dict(info)
    out["tail_fraction"] = np.asarray(info["tail_fraction"], dtype=float).tolist()
    out["err_est"] = np.asarray(info["err_est"], dtype=float).tolist()
    poles_ser = []
    for p in info["poles"]:
        F = np.asarray(p["complex_frequency_hz"], dtype=complex)
        amp = np.asarray(p["amplitude"], dtype=complex)
        poles_ser.append(
            {
                "f_real_hz": F.real.tolist(),
                "f_imag_hz": F.imag.tolist(),
                "amp_real": amp.real.tolist(),
                "amp_imag": amp.imag.tolist(),
                "t_ref_s": float(p["t_ref_s"]),
            }
        )
    out["poles"] = poles_ser
    return out


def _s_col_from_signals(v_recs, is_rec, t_first_s, dt_s, z0_ohm, freqs_hz, n_len):
    is_f = dtft(is_rec[:n_len], t_first_s, dt_s, freqs_hz)
    a_1 = 0.5 * np.sqrt(z0_ohm) * is_f
    denom = np.sqrt(z0_ohm) * a_1
    s_col = np.zeros((freqs_hz.size, len(v_recs)), dtype=complex)
    for i, v_rec in enumerate(v_recs):
        v_f = dtft(v_rec[:n_len], t_first_s, dt_s, freqs_hz)
        s_col[:, i] = v_f / denom - (1.0 if i == 0 else 0.0)
    return s_col, a_1


def _run_cavity_arm(r_ohm, quick=False):
    a_m, b_m, d_m = 62e-3, 6e-3, 46e-3
    nx, ny, nz = 31, 3, 23
    cells = nx * ny * nz
    p1_pos = (14e-3, 3e-3, 10e-3)
    p2_pos = (38e-3, 3e-3, 32e-3)
    src = GaussianSource(6e9, 1.5e9)
    freqs_hz = np.linspace(3.5e9, 8.5e9, 201)
    n_ref = round(60.0 * r_ohm)

    def solver_factory():
        grid = wakis.GridFIT3D(0.0, a_m, 0.0, b_m, 0.0, d_m, nx + 1, ny + 1, nz + 1, verbose=0)
        return wakis.SolverFIT3D(
            grid,
            bc_low=["pec", "pec", "pec"],
            bc_high=["pec", "pec", "pec"],
            verbose=0,
        )

    def make_ports(with_src=True):
        p1 = LumpedPort(
            src_time=src if with_src else None,
            component="y",
            center=p1_pos,
            size=(0.0, b_m, 0.0),
            impedance=float(r_ohm),
        )
        p2 = LumpedPort(
            src_time=None,
            component="y",
            center=p2_pos,
            size=(0.0, b_m, 0.0),
            impedance=float(r_ohm),
        )
        return [p1, p2]

    # 1. Reference run (port 1 driven) with field_energy() every 500 steps
    solver_ref = solver_factory()
    dt_s = float(solver_ref.dt)
    fmax_hz = max(float(np.max(freqs_hz)), float(src.frequency + 3.0 * src.fwidth))
    ports_ref = make_ports(with_src=True)
    energy_trace = []

    def _energy_cb(slv, t):
        step_idx = round(t / dt_s)
        if step_idx % 500 == 0:
            energy_trace.append((step_idx + 1, float(slv.field_energy())))

    t0_ref = time.perf_counter()
    solver_ref.emsolve(n_ref, source=ports_ref, callback=_energy_cb)
    ref_wall_s = time.perf_counter() - t0_ref

    v_recs = [np.asarray(p.V_rec, dtype=float) for p in ports_ref]
    is_rec = np.asarray(ports_ref[0].I_s_rec, dtype=float)
    t_first_s = float(ports_ref[0].t_rec[0])

    s_ref, a_1_full = _s_col_from_signals(
        v_recs, is_rec, t_first_s, dt_s, r_ohm, freqs_hz, n_ref
    )
    n_check_ref = int(0.75 * n_ref)
    s_ref_75, _ = _s_col_from_signals(
        v_recs, is_rec, t_first_s, dt_s, r_ohm, freqs_hz, n_check_ref
    )
    ref_conv_diff = float(np.max(np.abs(s_ref_75 - s_ref)))

    # 2. Adaptive run (3 repeats for timing statistics)
    adaptive_total_s = []
    adaptive_fit_s = []
    adaptive_step_s = []
    stopper_final = None

    for _ in range(3):
        slv = solver_factory()
        pts = make_ports(with_src=True)
        stp = RingdownStopper(pts, driven=0, freqs_hz=freqs_hz)
        t0 = time.perf_counter()
        slv.emsolve(n_ref, source=pts, stop_condition=stp)
        stp.finalize(slv)
        tot_s = time.perf_counter() - t0
        fit_s = float(stp.info["fit_wall_time_s"])
        adaptive_total_s.append(float(tot_s))
        adaptive_fit_s.append(fit_s)
        adaptive_step_s.append(float(max(0.0, tot_s - fit_s)))
        stopper_final = stp

    s_ext = stopper_final.s_column()
    info = stopper_final.info
    n_stop = int(info["n_steps"])
    n_free = int(info["n_free"])
    s_trunc_stop, _ = _s_col_from_signals(
        v_recs, is_rec, t_first_s, dt_s, r_ohm, freqs_hz, n_stop
    )

    err_ext_pf = np.abs(s_ext - s_ref)
    err_trunc_pf = np.abs(s_trunc_stop - s_ref)
    err_ext_max = float(np.max(err_ext_pf))
    err_trunc_stop_max = float(np.max(err_trunc_pf))
    err_est_stop = float(np.max(info["err_est"]))
    effectivity_stop = float(err_ext_max / err_est_stop)
    unitarity_defect_ext = float(
        np.max(np.abs(np.sum(np.abs(s_ext) ** 2, axis=1) - 1.0))
    )
    unitarity_defect_trunc_stop = float(
        np.max(np.abs(np.sum(np.abs(s_trunc_stop) ** 2, axis=1) - 1.0))
    )
    energy_closure_stop = float(info["history"][-1]["energy_closure"])
    energy_closure_bound = float(np.pi * fmax_hz * dt_s + 0.02)

    # 3. Pole table vs perturbation theory
    poles_p1 = info["poles"][0]["complex_frequency_hz"]
    pos_mask = poles_p1.real > 0.0
    f_fit_all = poles_p1.real[pos_mask]
    q_fit_all = f_fit_all / (2.0 * poles_p1.imag[pos_mask])
    f_lo, f_hi = float(np.min(freqs_hz)), float(np.max(freqs_hz))
    pole_table = []
    for m in range(1, 10):
        for p in range(1, 10):
            f_mp = 0.5 * c_light * float(np.sqrt((m / a_m) ** 2 + (p / d_m) ** 2))
            if f_lo <= f_mp <= f_hi:
                coupling = sum(
                    float(
                        np.sin(m * np.pi * xp / a_m) ** 2
                        * np.sin(p * np.pi * zp / d_m) ** 2
                    )
                    for xp, _, zp in (p1_pos, p2_pos)
                )
                q_mp = float(
                    np.pi
                    * f_mp
                    * epsilon_0
                    * a_m
                    * d_m
                    * r_ohm
                    / (2.0 * b_m * coupling)
                )
                idx = int(np.argmin(np.abs(f_fit_all - f_mp)))
                f_fit = float(f_fit_all[idx])
                q_fit = float(q_fit_all[idx])
                pole_table.append(
                    {
                        "mode": f"TM_{m}0{p}",
                        "m": m,
                        "p": p,
                        "f_analytic_hz": f_mp,
                        "f_fit_hz": f_fit,
                        "rel_err_f": abs(f_fit / f_mp - 1.0),
                        "q_analytic": q_mp,
                        "q_fit": q_fit,
                        "rel_err_q": abs(q_fit / q_mp - 1.0),
                    }
                )

    # 4. Offline convergence curve on log-spaced N (40 points, or 16 in --quick)
    D = decimation_factor(dt_s, fmax_hz)
    l0 = 2 * 120 * D
    n_grid_pts = 16 if quick else 40
    n_min_curve = n_free + l0
    n_max_curve = min(n_ref, max(n_stop * 4, int(0.5 * n_ref)))
    n_grid = np.unique(np.geomspace(n_min_curve, n_max_curve, n_grid_pts).astype(int))
    if n_stop not in n_grid:
        n_grid = np.sort(np.append(n_grid, n_stop))

    denom_full = np.sqrt(r_ohm) * a_1_full
    conv_curve = []
    for n_eval in n_grid:
        s_ext_n = np.zeros_like(s_ref)
        s_trunc_n = np.zeros_like(s_ref)
        err_ests_n = []
        t_tail_n = t_first_s + int(n_eval) * dt_s
        for i in range(2):
            x_ext_i, x_trunc_i, mod_i = extrapolated_dtft(
                v_recs[i][: int(n_eval)],
                t_first_s,
                dt_s,
                freqs_hz,
                n_free=n_free,
                fmax_hz=fmax_hz,
            )
            s_ext_n[:, i] = x_ext_i / denom_full - (1.0 if i == 0 else 0.0)
            s_trunc_n[:, i] = x_trunc_i / denom_full - (1.0 if i == 0 else 0.0)
            a_amp_i = mod_i.tail_amplified(freqs_hz, t_tail_n)
            err_ests_n.append(
                float(np.max(mod_i.eps_heldout * a_amp_i / np.abs(denom_full)))
            )
        err_ext_n = float(np.max(np.abs(s_ext_n - s_ref)))
        err_trunc_n = float(np.max(np.abs(s_trunc_n - s_ref)))
        est_n = max(err_ests_n)
        conv_curve.append(
            {
                "n_steps": int(n_eval),
                "err_trunc": err_trunc_n,
                "err_ext": err_ext_n,
                "err_est": est_n,
                "effectivity": float(err_ext_n / est_n) if est_n > 0 else 0.0,
            }
        )

    # 5. Energy-decay threshold scan (1e-2 .. 1e-8) from energy_trace
    e_max = max(e for _, e in energy_trace)
    energy_levels = []
    n_steps_trunc_3e_3 = n_ref
    energy_level_for_3e_3 = None
    for exp_k in range(2, 9):
        thresh = 10.0 ** (-exp_k)
        n_hit = n_ref
        for step_cnt, w_val in energy_trace:
            if step_cnt > n_free and w_val < thresh * e_max:
                n_hit = int(step_cnt)
                break
        s_tr_e, _ = _s_col_from_signals(
            v_recs, is_rec, t_first_s, dt_s, r_ohm, freqs_hz, n_hit
        )
        err_tr_e = float(np.max(np.abs(s_tr_e - s_ref)))
        energy_levels.append(
            {
                "decay_threshold": thresh,
                "n_steps": n_hit,
                "err_trunc": err_tr_e,
            }
        )
        if energy_level_for_3e_3 is None and err_tr_e <= 3e-3:
            energy_level_for_3e_3 = thresh
            n_steps_trunc_3e_3 = n_hit

    # 6. Timing and break-even cells
    mean_tot_s = float(np.mean(adaptive_total_s))
    se_tot_s = float(np.std(adaptive_total_s, ddof=1) / np.sqrt(3))
    mean_step_s = float(np.mean(adaptive_step_s))
    mean_fit_s = float(np.mean(adaptive_fit_s))
    sec_per_step = mean_step_s / max(1, n_stop)
    est_trunc_3e_3_wall_s = float(n_steps_trunc_3e_3 * sec_per_step)
    saved_steps = max(1, n_steps_trunc_3e_3 - n_stop)
    saved_step_wall_s = float(saved_steps * sec_per_step)
    breakeven_cells = float(cells * (mean_fit_s / saved_step_wall_s))
    ratio_vs_trunc = float(est_trunc_3e_3_wall_s / mean_tot_s)
    ratio_se = float(ratio_vs_trunc * (se_tot_s / mean_tot_s))
    time_verdict = (
        "UNRESOLVED" if abs(ratio_vs_trunc - 1.0) <= 2.0 * ratio_se else "RESOLVED"
    )

    # 7. Waveform data at n_stop for plotting panel (a)
    L_ring = n_stop - n_free
    n_heldout = L_ring // 4
    n_select = L_ring // 4
    n_fit_raw = L_ring - n_select - n_heldout
    n_fit = min(n_fit_raw, 600 * D)
    fit_start = n_free + (n_fit_raw - n_fit)
    select_start = n_free + n_fit_raw
    heldout_start = n_free + n_fit_raw + n_select

    stride_wf = max(1, n_stop // 600)
    idx_wf = np.arange(0, n_stop, stride_wf)
    t_wf_s = t_first_s + idx_wf * dt_s
    v2_wf = v_recs[1][idx_wf]
    idx_ring_wf = np.arange(fit_start, n_stop, stride_wf)
    t_ring_wf_s = t_first_s + idx_ring_wf * dt_s
    mod_p2 = stopper_final._last_check_data[1][1]
    v2_mod_wf = mod_p2(t_ring_wf_s).real

    return {
        "r_ohm": float(r_ohm),
        "n_ref": n_ref,
        "dt_s": dt_s,
        "fmax_hz": fmax_hz,
        "cells": cells,
        "freqs_hz": freqs_hz.tolist(),
        "ref_convergence_diff": ref_conv_diff,
        "n_stop": n_stop,
        "n_free": n_free,
        "converged": bool(info["converged"]),
        "tail_applied": bool(info["tail_applied"]),
        "decimation": int(info["decimation"]),
        "err_ext_max": err_ext_max,
        "err_trunc_stop_max": err_trunc_stop_max,
        "err_est_stop": err_est_stop,
        "effectivity_stop": effectivity_stop,
        "tail_fraction_max": float(np.max(info["tail_fraction"])),
        "unitarity_defect_ext": unitarity_defect_ext,
        "unitarity_defect_trunc_stop": unitarity_defect_trunc_stop,
        "energy_closure_stop": energy_closure_stop,
        "energy_closure_bound": energy_closure_bound,
        "s_ref_abs_s11": np.abs(s_ref[:, 0]).tolist(),
        "s_ref_abs_s21": np.abs(s_ref[:, 1]).tolist(),
        "s_ext_abs_s11": np.abs(s_ext[:, 0]).tolist(),
        "s_ext_abs_s21": np.abs(s_ext[:, 1]).tolist(),
        "s_trunc_stop_abs_s11": np.abs(s_trunc_stop[:, 0]).tolist(),
        "s_trunc_stop_abs_s21": np.abs(s_trunc_stop[:, 1]).tolist(),
        "err_ext_vs_freq": np.max(err_ext_pf, axis=1).tolist(),
        "tail_fraction_vs_freq": np.max(info["tail_fraction"], axis=0).tolist(),
        "pole_table": pole_table,
        "convergence_curve": conv_curve,
        "energy_levels": energy_levels,
        "energy_level_for_3e_3": energy_level_for_3e_3,
        "n_steps_trunc_3e_3": n_steps_trunc_3e_3,
        "timing": {
            "adaptive_total_s": adaptive_total_s,
            "adaptive_step_s": adaptive_step_s,
            "adaptive_fit_s": adaptive_fit_s,
            "mean_total_s": mean_tot_s,
            "se_total_s": se_tot_s,
            "mean_step_s": mean_step_s,
            "mean_fit_s": mean_fit_s,
            "ms_per_step": 1e3 * sec_per_step,
            "ref_wall_s": float(ref_wall_s),
            "est_trunc_3e_3_wall_s": est_trunc_3e_3_wall_s,
            "speedup_vs_trunc_3e_3": ratio_vs_trunc,
            "time_ratio_se": ratio_se,
            "time_verdict": time_verdict,
            "breakeven_cells": breakeven_cells,
        },
        "waveform_plot": {
            "t_ns": (t_wf_s * 1e9).tolist(),
            "v2_rec": v2_wf.tolist(),
            "t_ring_ns": (t_ring_wf_s * 1e9).tolist(),
            "v2_model": v2_mod_wf.tolist(),
            "t_free_ns": float((t_first_s + n_free * dt_s) * 1e9),
            "t_fit_start_ns": float((t_first_s + fit_start * dt_s) * 1e9),
            "t_select_start_ns": float((t_first_s + select_start * dt_s) * 1e9),
            "t_heldout_start_ns": float((t_first_s + heldout_start * dt_s) * 1e9),
            "t_stop_ns": float((t_first_s + n_stop * dt_s) * 1e9),
        },
        "info": _serialize_info(info),
    }


def _run_line_open_arm():
    dz = 2e-3
    gap, width = 10e-3, 40e-3
    n_cells, z0 = 10, 50.0
    freqs_hz = np.linspace(1e9, 5e9, 41)
    src = GaussianSource(3e9, 1.5e9)
    nt_max = 4000

    def solver_factory():
        grid = wakis.GridFIT3D(
            0.0, gap, -width / 2.0, width / 2.0, -0.06, 0.06, 6, 3, 61, verbose=0
        )
        return wakis.SolverFIT3D(
            grid,
            bc_low=["pec", "periodic", "cpml"],
            bc_high=["pec", "periodic", "cpml"],
            n_pml=10,
            verbose=0,
        )

    ports = [
        LumpedPort(
            component="x",
            center=(gap / 2.0, 0.0, -n_cells * dz / 2.0),
            size=(gap, width, 0.0),
            impedance=z0,
        ),
        LumpedPort(
            component="x",
            center=(gap / 2.0, 0.0, n_cells * dz / 2.0),
            size=(gap, width, 0.0),
            impedance=z0,
        ),
    ]

    leg_solvers = []

    def _leg_factory():
        s = solver_factory()
        leg_solvers.append(s)
        return s

    s_leg = s_matrix(
        _leg_factory, ports, src, nt_max, freqs_hz, stop_when_energy_decayed=1e-6
    )
    nt_leg = [int(s.Nt) for s in leg_solvers]

    s_ext, infos = s_matrix(
        solver_factory,
        ports,
        src,
        nt_max,
        freqs_hz,
        extrapolate=True,
        return_info=True,
        stop_when_energy_decayed=1e-6,
    )
    nt_ext = [int(inf["n_steps"]) for inf in infos]
    max_diff = float(np.max(np.abs(s_ext - s_leg)))
    return {
        "freqs_hz": freqs_hz.tolist(),
        "nt_legacy": nt_leg,
        "nt_extrapolate": nt_ext,
        "max_s_diff": max_diff,
        "s21_abs_legacy": np.abs(s_leg[:, 1, 0]).tolist(),
        "s21_abs_extrapolate": np.abs(s_ext[:, 1, 0]).tolist(),
        "infos": [_serialize_info(inf) for inf in infos],
    }


def _run_line_echo_arm():
    eta0 = float(np.sqrt(mu_0 / epsilon_0))
    gap, width = 10e-3, 40e-3
    z_line = eta0 * gap / width
    z_min, z_max = -0.06, 1.10
    nz = 580
    z0_port = z_line / 2.0
    freqs_hz = np.linspace(1e9, 5e9, 41)
    src = GaussianSource(3e9, 1.5e9)
    nt_ref = 60000

    def echo_solver_factory():
        grid = wakis.GridFIT3D(
            0.0, gap, -width / 2.0, width / 2.0, z_min, z_max, 6, 3, nz + 1, verbose=0
        )
        return wakis.SolverFIT3D(
            grid,
            bc_low=["pec", "periodic", "cpml"],
            bc_high=["pec", "periodic", "pec"],
            n_pml=10,
            verbose=0,
        )

    dt_s = float(echo_solver_factory().dt)
    t_echo_s = 2.0 * z_max / c_light

    # Reference run (also captures full port voltage waveform for plotting)
    port_ref = LumpedPort(
        src_time=src,
        component="x",
        center=(gap / 2.0, 0.0, 0.0),
        size=(gap, width, 0.0),
        impedance=z0_port,
    )
    slv_ref = echo_solver_factory()
    slv_ref.emsolve(nt_ref, source=port_ref)
    a_ref, b_ref = port_ref.power_waves(freqs_hz)
    s11_ref = b_ref / a_ref

    ports_tpl = [
        LumpedPort(
            component="x",
            center=(gap / 2.0, 0.0, 0.0),
            size=(gap, width, 0.0),
            impedance=z0_port,
        )
    ]

    s_on, infos_on = s_matrix(
        echo_solver_factory,
        ports_tpl,
        src,
        nt_ref,
        freqs_hz,
        extrapolate={"min_fit_samples": 40},
        return_info=True,
        stop_when_energy_decayed=1e-8,
    )
    info_on = infos_on[0]
    err_on = float(np.max(np.abs(s_on[:, 0, 0] - s11_ref)))

    s_off, infos_off = s_matrix(
        echo_solver_factory,
        ports_tpl,
        src,
        nt_ref,
        freqs_hz,
        extrapolate={"min_fit_samples": 40, "energy_closure_min": None},
        return_info=True,
        stop_when_energy_decayed=1e-8,
    )
    info_off = infos_off[0]
    err_off = float(np.max(np.abs(s_off[:, 0, 0] - s11_ref)))

    n_plot_max = min(nt_ref, max(info_on["n_steps"], int(1.5 * t_echo_s / dt_s)))
    stride = max(1, n_plot_max // 800)
    idx_wf = np.arange(0, n_plot_max, stride)
    t_wf_ns = (np.asarray(port_ref.t_rec)[idx_wf] * 1e9).tolist()
    v_wf = np.asarray(port_ref.V_rec)[idx_wf].tolist()

    return {
        "dt_s": dt_s,
        "t_echo_s": t_echo_s,
        "t_echo_ns": float(t_echo_s * 1e9),
        "freqs_hz": freqs_hz.tolist(),
        "s11_ref_abs": np.abs(s11_ref).tolist(),
        "guard_on": {
            "n_steps": int(info_on["n_steps"]),
            "t_stop_ns": float(info_on["n_steps"] * dt_s * 1e9),
            "converged": bool(info_on["converged"]),
            "err_max": err_on,
            "s11_abs": np.abs(s_on[:, 0, 0]).tolist(),
            "info": _serialize_info(info_on),
        },
        "guard_off": {
            "n_steps": int(info_off["n_steps"]),
            "t_stop_ns": float(info_off["n_steps"] * dt_s * 1e9),
            "converged": bool(info_off["converged"]),
            "err_max": err_off,
            "s11_abs": np.abs(s_off[:, 0, 0]).tolist(),
            "info": _serialize_info(info_off),
        },
        "waveform_plot": {
            "t_ns": t_wf_ns,
            "v_rec": v_wf,
        },
    }


def run_arm(arm_name, quick=False):
    if arm_name == "cavity_r1500":
        return _run_cavity_arm(1500.0, quick=quick)
    if arm_name == "cavity_r5000":
        return _run_cavity_arm(5000.0, quick=quick)
    if arm_name == "cavity_r15000":
        return _run_cavity_arm(15000.0, quick=quick)
    if arm_name == "line_open":
        return _run_line_open_arm()
    if arm_name == "line_echo":
        return _run_line_echo_arm()
    raise ValueError(f"Unknown arm {arm_name!r}.")


def main():
    parser = argparse.ArgumentParser(
        description="Run time-domain ring-down extrapolation study."
    )
    parser.add_argument(
        "--arm",
        choices=[
            "cavity_r1500",
            "cavity_r5000",
            "cavity_r15000",
            "line_open",
            "line_echo",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", required=True, help="Output directory for JSON files.")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    meta = _collect_meta(quick=args.quick)

    if args.arm == "all":
        if args.quick:
            arms_to_run = ["cavity_r1500", "line_echo", "line_open"]
        else:
            arms_to_run = [
                "cavity_r1500",
                "cavity_r5000",
                "cavity_r15000",
                "line_open",
                "line_echo",
            ]
    else:
        arms_to_run = [args.arm]

    combined_arms = {}
    for arm in arms_to_run:
        res = run_arm(arm, quick=args.quick)
        combined_arms[arm] = res
        payload = {
            "meta": meta,
            "predictions": PREDICTIONS,
            "arms": {arm: res},
        }
        out_path = os.path.join(args.out, f"ringdown_{arm}{suffix}.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"Wrote {out_path}")

    if args.arm == "all":
        all_path = os.path.join(args.out, f"ringdown_all{suffix}.json")
        with open(all_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"meta": meta, "predictions": PREDICTIONS, "arms": combined_arms},
                fh,
                indent=2,
            )
        print(f"Wrote {all_path}")


if __name__ == "__main__":
    main()
