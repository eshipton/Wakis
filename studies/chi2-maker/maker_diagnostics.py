# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Diagnostic study for undepleted SHG Maker fringes in a dispersive ``Chi2Material`` slab.

Compares the lock-in second-harmonic field against both the exact 1D lattice
Green's-function sum (:func:`wakis.chi2.shg_lattice_green_sum_m`) and the
slowly-varying-envelope approximation (SVEA) across resolution, dispersion,
lock-in window timing/shape, and entry-face index matching.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.constants import c, epsilon_0, mu_0

import wakis
from wakis.chi2 import (
    Chi2Material,
    fit_axis_wavenumber_rad_per_m,
    shg_discrete_couplings_per_V,
    shg_lattice_green_sum_m,
)
from wakis.dispersive import DispersiveMaterial, Lorentz
from wakis.sources import ContinuousSource, CurrentSource


def _diag_chi2(xxx: float) -> np.ndarray:
    """Return a diagonal ``(3, 3, 3)`` susceptibility tensor [m/V] with ``chi2_xxx``."""
    chi = np.zeros((3, 3, 3), dtype=float)
    chi[0, 0, 0] = xxx
    return chi


def _discrete_group_velocity(
    mat: Chi2Material, f_hz: float, dt: float, dz: float
) -> float:
    """
    Compute the 1D leapfrog discrete group velocity ``v_g = d omega / d k`` [m/s]
    around frequency ``f_hz`` [Hz] by centred finite difference.
    """
    df = 1.0e-4 * f_hz
    eps_p = float(np.real(mat.epsilon_discrete(f_hz + df, dt)))
    eps_m = float(np.real(mat.epsilon_discrete(f_hz - df, dt)))
    k_p = fit_axis_wavenumber_rad_per_m(2.0 * np.pi * (f_hz + df), eps_p, dt, dz)
    k_m = fit_axis_wavenumber_rad_per_m(2.0 * np.pi * (f_hz - df), eps_m, dt, dz)
    return float((4.0 * np.pi * df) / (k_p - k_m))


def run(
    cpw: int = 40,
    delta_eps: float = 0.79,
    extra_periods: int = 0,
    n_avg: int = 6,
    window: str = "rect",
    entry: str = "bg_eps2",
) -> dict:
    """
    Run the dispersive-slab Maker-fringe diagnostic simulation.

    Parameters
    ----------
    cpw : int, optional
        Cells per fundamental continuum wavelength at ``f0``. Default ``40``.
    delta_eps : float, optional
        Lorentz pole oscillator strength ``Delta eps`` [-]. Default ``0.79``.
    extra_periods : int, optional
        Additional fundamental periods before the lock-in window starts.
        Default ``0``.
    n_avg : int, optional
        Lock-in averaging window length in fundamental periods. Default ``6``.
    window : {"rect", "hann"}, optional
        Lock-in window weighting function. Default ``"rect"``.
    entry : {"bg_eps2", "matched"}, optional
        Entry-face boundary condition: ``"bg_eps2"`` uses homogeneous background
        ``eps2``; ``"matched"`` inserts a linear ``DispersiveMaterial`` with the
        same ``eps_inf`` and Lorentz pole on ``-10 dz < z < 0``. Default
        ``"bg_eps2"``.

    Returns
    -------
    result : dict
        JSON-serialisable dictionary of inputs, discrete parameters, per-probe
        amplitudes/phases/references, and summary error metrics.
    """
    if window not in ("rect", "hann"):
        raise ValueError(f"window must be 'rect' or 'hann', got {window!r}.")
    if entry not in ("bg_eps2", "matched"):
        raise ValueError(f"entry must be 'bg_eps2' or 'matched', got {entry!r}.")

    t0 = time.perf_counter()

    f0 = 200.0e12
    omega = 2.0 * np.pi * f0
    eps_inf = 2.25
    f_pole = 3.0 * f0
    w_pole = 2.0 * np.pi * f_pole
    chi2_val = 4.0e-11

    eps1_cont_approx = eps_inf + delta_eps / (1.0 - (f0 / f_pole) ** 2)
    dz = c / (f0 * np.sqrt(eps1_cont_approx) * float(cpw))
    steps_per_period = 3 * int(cpw)
    dt = 1.0 / (f0 * steps_per_period)

    pole = Lorentz(delta_eps=delta_eps, omega_0=w_pole, gamma=0.0)
    mat = Chi2Material(
        eps_inf=eps_inf,
        chi2_m_per_V=_diag_chi2(chi2_val),
        poles=[pole],
        stencil="edge",
    )
    eps1 = float(np.real(mat.epsilon_discrete(f0, dt)))
    eps2 = float(np.real(mat.epsilon_discrete(2.0 * f0, dt)))
    k1 = fit_axis_wavenumber_rad_per_m(omega, eps1, dt, dz)
    k2 = fit_axis_wavenumber_rad_per_m(2.0 * omega, eps2, dt, dz)
    dk = k2 - 2.0 * k1
    lc = np.pi / abs(dk)
    _, kappa_sh = shg_discrete_couplings_per_V(omega, k1, k2, chi2_val, dt, dz)

    vg1 = _discrete_group_velocity(mat, f0, dt, dz)
    vg2 = _discrete_group_velocity(mat, 2.0 * f0, dt, dz)
    vp1 = omega / k1
    vp2 = (2.0 * omega) / k2

    z_max_probe = 2.0 * lc
    t_arr = z_max_probe / min(vg1, vg2, vp1, vp2)
    n_start_per = int(np.ceil(t_arr * f0)) + 8 + int(extra_periods)
    n_avg_per = int(n_avg)
    n_tot_per = n_start_per + n_avg_per
    t_start = n_start_per / f0
    t_end = n_tot_per / f0
    assert t_start > t_arr

    n_pre = 30
    n_cryst = int(np.ceil(0.5 * (z_max_probe + max(vp1, vp2) * t_end) / dz)) + 30
    n_post = 24
    n_z = n_pre + n_cryst + n_post
    z_min = (-n_pre + 0.5) * dz
    z_max = z_min + n_z * dz
    l_cryst = n_cryst * dz
    t_refl_cryst = (2.0 * l_cryst - z_max_probe) / max(vp1, vp2, vg1, vg2)
    assert t_end < t_refl_cryst

    grid = wakis.GridFIT3D(
        -0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_min, z_max, 4, 4, n_z + 1, verbose=0
    )
    solver = wakis.SolverFIT3D(
        grid,
        dt=dt,
        bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"],
        n_pml=12,
        bg=[eps2, 1.0, 0.0],
        verbose=0,
    )
    if entry == "matched":
        lin_mat = DispersiveMaterial(
            eps_inf=eps_inf,
            poles=[Lorentz(delta_eps=delta_eps, omega_0=w_pole, gamma=0.0)],
        )
        solver.add_dispersive_material(
            lin_mat,
            center=(0.0, 0.0, -5.0 * dz),
            size=(2.0e-6, 2.0e-6, 10.0 * dz),
        )
    solver.add_nonlinear_material(
        mat, center=(0.0, 0.0, 0.5 * l_cryst), size=(2.0e-6, 2.0e-6, l_cryst)
    )

    e_drive = 5.0e7
    z_wave = np.sqrt(mu_0 / (epsilon_0 * eps2))
    sheet = CurrentSource(
        ContinuousSource(frequency=f0, ramp_time=4.0 / f0),
        component="x",
        center=(0.0, 0.0, -15 * dz),
        size=(1.0e-6, 1.0e-6, 0.0),
        amplitude=2.0 * e_drive / z_wave,
    )

    m_lc = round(lc / dz)
    m_2lc = round(2.0 * lc / dz)
    span_ms = [
        round(frac * lc / dz) for frac in (0.3, 0.55, 0.8, 1.0, 1.2, 1.45, 1.7, 2.0)
    ]
    dense_2lc_ms = list(range(max(0, m_2lc - 4), m_2lc + 5))
    m_list = sorted(set(span_ms + [max(0, m_lc - 1), m_lc] + dense_2lc_ms))
    probe_ks = np.array([n_pre + m for m in m_list], dtype=int)
    z_probes = grid.z[probe_ks]
    idx_probes = probe_ks * solver.Nx * solver.Ny

    n_steps = n_tot_per * steps_per_period
    n_win = n_avg_per * steps_per_period
    n_0 = n_steps - n_win
    if window == "rect":
        w_win = np.ones(n_win, dtype=float)
    else:
        w_win = 0.5 * (
            1.0 - np.cos(2.0 * np.pi * np.arange(n_win, dtype=float) / n_win)
        )
    w_sum = float(np.sum(w_win))

    c1 = np.zeros(len(probe_ks), dtype=complex)
    c2 = np.zeros(len(probe_ks), dtype=complex)

    for n in range(n_steps):
        sheet.update(solver, n * dt)
        solver.one_step()
        if n >= n_0:
            w_n = w_win[n - n_0]
            t_e = (n + 1) * dt
            e_vals = solver.E.array[idx_probes]
            c1 += w_n * e_vals * np.exp(-1j * omega * t_e)
            c2 += w_n * e_vals * np.exp(-2j * omega * t_e)

    a1 = 2.0 * c1 / w_sum
    a2 = 2.0 * c2 / w_sum

    s_m = shg_lattice_green_sum_m(k1, k2, dz, m_list)
    pred_lat = -1j * kappa_sh * (a1**2) * s_m
    pred_a2_lat = np.abs(pred_lat)

    pred_svea = (
        -1j
        * kappa_sh
        * (a1**2)
        * (np.sin(0.5 * dk * z_probes) / (0.5 * dk))
        * np.exp(-0.5j * dk * z_probes)
    )
    pred_a2_svea = np.abs(pred_svea)

    idx_near_lc = [i for i in range(len(m_list)) if abs(z_probes[i] - lc) <= dz]
    rel_err_lc_lat = float(
        np.max(
            np.abs(np.abs(a2[idx_near_lc]) - pred_a2_lat[idx_near_lc])
            / pred_a2_lat[idx_near_lc]
        )
    )
    rel_err_lc_svea = float(
        np.max(
            np.abs(np.abs(a2[idx_near_lc]) - pred_a2_svea[idx_near_lc])
            / pred_a2_svea[idx_near_lc]
        )
    )

    max_a2 = float(np.max(np.abs(a2)))
    phase_res_lat = [
        float(abs(np.angle(a2[i] / pred_lat[i])))
        for i, z_p in enumerate(z_probes)
        if z_p < 2.0 * lc and abs(a2[i]) > 0.2 * max_a2
    ]
    phase_res_svea = [
        float(
            abs(
                np.angle(
                    (a2[i] / (a1[i] ** 2)) * np.exp(1j * (0.5 * np.pi + 0.5 * dk * z_p))
                )
            )
        )
        for i, z_p in enumerate(z_probes)
        if z_p < 2.0 * lc and abs(a2[i]) > 0.2 * max_a2
    ]
    max_phase_res_lat = float(max(phase_res_lat))
    max_phase_res_svea = float(max(phase_res_svea))
    a1_ripple = float(np.max(np.abs(a1)) / np.min(np.abs(a1)) - 1.0)
    svea_bound_ratio = float(dk / (2.0 * (k2 + 2.0 * k1)))
    wall_s = float(time.perf_counter() - t0)

    probes = []
    for i, m in enumerate(m_list):
        r_sim = a2[i] / (a1[i] ** 2)
        r_lat = pred_lat[i] / (a1[i] ** 2)
        r_svea = pred_svea[i] / (a1[i] ** 2)
        probes.append(
            {
                "m": int(m),
                "z": float(z_probes[i]),
                "abs_a1": float(np.abs(a1[i])),
                "abs_a2": float(np.abs(a2[i])),
                "arg_a2_over_a1_sq": float(np.angle(r_sim)),
                "pred_lattice_abs": float(pred_a2_lat[i]),
                "pred_lattice_arg": float(np.angle(r_lat)),
                "pred_svea_abs": float(pred_a2_svea[i]),
                "pred_svea_arg": float(np.angle(r_svea)),
            }
        )

    summary = {
        "rel_err_lc_lattice": rel_err_lc_lat,
        "rel_err_lc_svea": rel_err_lc_svea,
        "dk_over_2_k2_plus_2k1": svea_bound_ratio,
        "max_phase_res_lattice": max_phase_res_lat,
        "max_phase_res_svea": max_phase_res_svea,
        "a1_ripple": a1_ripple,
        "wall_time_s": wall_s,
    }

    return {
        "inputs": {
            "cpw": int(cpw),
            "delta_eps": float(delta_eps),
            "extra_periods": int(extra_periods),
            "n_avg": int(n_avg),
            "window": str(window),
            "entry": str(entry),
        },
        "dz": float(dz),
        "dt": float(dt),
        "k1": float(k1),
        "k2": float(k2),
        "dk": float(dk),
        "Lc/dz": float(lc / dz),
        "lc_over_dz": float(lc / dz),
        "kappa_sh": float(kappa_sh),
        "probes": probes,
        "summary": summary,
    }


def main() -> None:
    """Parse CLI arguments, run the Maker-fringe diagnostic, and write JSON output."""
    ap = argparse.ArgumentParser(
        description="Maker-fringe SHG diagnostic: lattice Green's sum vs SVEA."
    )
    ap.add_argument("--cpw", type=int, default=40)
    ap.add_argument(
        "--delta-eps", "--delta_eps", dest="delta_eps", type=float, default=0.79
    )
    ap.add_argument(
        "--extra-periods", "--extra_periods", dest="extra_periods", type=int, default=0
    )
    ap.add_argument("--n-avg", "--n_avg", dest="n_avg", type=int, default=6)
    ap.add_argument("--window", choices=("rect", "hann"), default="rect")
    ap.add_argument("--entry", choices=("bg_eps2", "matched"), default="bg_eps2")
    ap.add_argument("--out", type=str, required=True, help="Output JSON path")
    args = ap.parse_args()

    res = run(
        cpw=args.cpw,
        delta_eps=args.delta_eps,
        extra_periods=args.extra_periods,
        n_avg=args.n_avg,
        window=args.window,
        entry=args.entry,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    s = res["summary"]
    print(
        f"rel_err_lattice={s['rel_err_lc_lattice']:.4e}, "
        f"rel_err_svea={s['rel_err_lc_svea']:.4e}, "
        f"dk/(2(k2+2k1))={s['dk_over_2_k2_plus_2k1']:.4e}, "
        f"max_phase_res_lattice={s['max_phase_res_lattice']:.4e} rad, "
        f"max_phase_res_svea={s['max_phase_res_svea']:.4e} rad, "
        f"a1_ripple={s['a1_ripple']:.4e}, "
        f"wall={s['wall_time_s']:.2f}s"
    )


if __name__ == "__main__":
    main()
