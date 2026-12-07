# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Time-domain cross-checks of Tutorial 3.14 (run on Cloud Batch; the notebook loads the JSON).

1. ``run_1d_pockels``: a plane wave in bulk LiNbO3 (E along the crystal c axis = grid x) with the
   ``wakis.chi2.Chi2Material`` electro-optic term and a prescribed uniform bias ``E_b``. The
   material is given the electro-optic susceptibility ``chi2_eo_ijk = -eps_ii eps_jj r_ijk / 2``
   (derived in the notebook, section 3), so that its polarisation ``2 eps0 chi2_eo E E_b`` equals
   ``eps0 Delta eps E``. A lock-in reads the phase along the crystal; the measured wavenumber shift
   is compared with the discrete dispersion relation of the biased medium and with the continuum
   ``Delta n = -n_e^3 r33 E_b / 2``.
2. ``run_3d_phase``: a 3D FIT run of a straight section of the rib waveguide. The bias enters as the
   Pockels permittivity change computed from the electrostatic field of the electrodes (non-uniform,
   from ``eo_model.rf_field``); a mode source launches TE00 and two mode monitors measure the phase
   advance. Biased minus unbiased gives ``Delta n_eff`` directly, compared with the mode-solver
   re-solve and first-order perturbation theory on the same grid. The gold is left out of the
   optical structure here (the electrodes only shape the bias field), so that TE00 is the
   fundamental mode of the section and the source/monitor mode index is 0.

Usage::

    python td_check.py 1d --out data/td_1d.json
    python td_check.py 3d --cpw 12 --volts 100 --out data/td_3d.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eo_model as em  # noqa: E402
import numpy as np  # noqa: E402
from scipy.constants import c, epsilon_0, mu_0  # noqa: E402

import wakis  # noqa: E402
from wakis.chi2 import (  # noqa: E402
    Chi2Material,
    fit_axis_wavenumber_rad_per_m,
    pockels_delta_n,
)
from wakis.mode_solver import ModeMonitor, ModeSource  # noqa: E402
from wakis.sources import ContinuousSource, CurrentSource, GaussianSource  # noqa: E402

# crystal axes (columns) in the grid frame: crystal x -> grid y, crystal y -> grid z, crystal z -> grid x
ROTATION = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def chi2_eo_crystal(r33=em.R33_M_PER_V, r13=em.R13_M_PER_V, sign=1.0, factor=0.5):
    """
    Electro-optic susceptibility tensor of LiNbO3 in the crystal frame [m/V].

    ``chi2_eo_ijk = -eps_ii eps_jj r_ijk / 2`` for the r33 and r13 (= r23) elements, with the
    optical permittivities at 1550 nm. ``sign`` and ``factor`` exist only for the mutation tests
    (the correct values are +1 and 1/2).
    """
    eps = np.array([em.EPS_OPT_O, em.EPS_OPT_O, em.EPS_OPT_E])
    chi = np.zeros((3, 3, 3))
    chi[2, 2, 2] = -sign * factor * eps[2] * eps[2] * r33
    chi[0, 0, 2] = -sign * factor * eps[0] * eps[0] * r13
    chi[1, 1, 2] = -sign * factor * eps[1] * eps[1] * r13
    return chi


def run_1d_pockels(e_bias_V_per_m=1.0e7, cpw=40, length_m=20e-6, n_avg=6, sign=1.0, factor=0.5,
                   courant=0.95):
    """
    Plane-wave phase in bulk LiNbO3 with and without a uniform bias (Chi2Material route).

    Returns the measured wavenumbers, the discrete prediction ``k(eps + Delta eps)`` from the
    grid dispersion relation, and the continuum Pockels index shift.
    """
    t0 = time.perf_counter()
    lam = em.WAVELENGTH_M
    f0 = c / lam
    omega = 2 * np.pi * f0
    eps_e = em.EPS_OPT_E
    dz = lam / (np.sqrt(eps_e) * cpw)
    dt = courant * dz / c
    n_pml, n_pre, n_post = 12, 30, 30
    n_cryst = int(np.ceil(length_m / dz)) + 40
    n_z = n_pre + n_cryst + n_post
    z_min = -n_pre * dz
    z_max = z_min + n_z * dz
    res = {}
    for label, eb in (("unbiased", 0.0), ("biased", e_bias_V_per_m)):
        grid = wakis.GridFIT3D(-0.5e-6, 0.5e-6, -0.5e-6, 0.5e-6, z_min, z_max, 4, 4, n_z + 1, verbose=0)
        solver = wakis.SolverFIT3D(grid, dt=dt, bc_low=["periodic", "periodic", "cpml"],
                                   bc_high=["periodic", "periodic", "cpml"], n_pml=n_pml,
                                   bg=[eps_e, 1.0, 0.0], verbose=0)
        mat = Chi2Material(
            eps_inf=(em.EPS_OPT_O, em.EPS_OPT_O, eps_e),
            chi2_m_per_V=np.zeros((3, 3, 3)),
            rotation=ROTATION,
            stencil="octant",
            bias_field_V_per_m=(eb, 0.0, 0.0),
            chi2_eo_m_per_V=chi2_eo_crystal(sign=sign, factor=factor),
        )
        l_cryst = n_cryst * dz
        solver.add_nonlinear_material(mat, center=(0.0, 0.0, 0.5 * l_cryst), size=(2e-6, 2e-6, l_cryst))
        z_wave = np.sqrt(mu_0 / (epsilon_0 * eps_e))
        sheet = CurrentSource(ContinuousSource(frequency=f0, ramp_time=4.0 / f0), component="x",
                              center=(0.0, 0.0, -15 * dz), size=(1e-6, 1e-6, 0.0),
                              amplitude=2.0 / z_wave)
        m_probe = int(np.floor(length_m / dz))
        ks = n_pre + 20 + np.arange(m_probe + 1)
        idx = ks * solver.Nx * solver.Ny
        z_nodes = grid.z[ks]
        t_arr = (z_nodes[-1] - z_min) * np.sqrt(eps_e) * 1.1 / c
        period = 1 / f0
        n_steps = int(round((t_arr + (8 + n_avg) * period) / dt))
        n_win = int(round(n_avg * period / dt))
        n0 = n_steps - n_win
        win = 0.5 * (1 - np.cos(2 * np.pi * np.arange(n_win) / n_win))
        acc = np.zeros(idx.size, complex)
        for n in range(n_steps):
            sheet.update(solver, n * dt)
            solver.one_step()
            if n >= n0:
                acc += win[n - n0] * solver.E.array[idx] * np.exp(-1j * omega * (n + 1) * dt)
        phase = np.unwrap(np.angle(acc))
        k_meas = -np.polyfit(z_nodes, phase, 1)[0]
        res[label] = {"k_meas": float(k_meas), "amp_ripple": float(np.ptp(np.abs(acc)) / np.mean(np.abs(acc)))}
    d_eps = -(eps_e**2) * em.R33_M_PER_V * e_bias_V_per_m
    k_u = fit_axis_wavenumber_rad_per_m(omega, eps_e, dt, dz)
    k_b = fit_axis_wavenumber_rad_per_m(omega, eps_e + d_eps, dt, dz)
    k0 = omega / c
    out = {
        "inputs": {"e_bias_V_per_m": e_bias_V_per_m, "cpw": cpw, "length_m": length_m, "sign": sign,
                   "factor": factor, "courant": courant, "dz_m": dz, "dt_s": dt},
        "runs": res,
        "dk_meas": res["biased"]["k_meas"] - res["unbiased"]["k_meas"],
        "dk_discrete": float(k_b - k_u),
        "k_unbiased_discrete": float(k_u),
        "dn_meas_over_k0": (res["biased"]["k_meas"] - res["unbiased"]["k_meas"]) / k0,
        "dn_exact_continuum": float(pockels_delta_n(d_eps / 2.0, 1.0, np.sqrt(eps_e))),
        "dn_first_order": float(-0.5 * np.sqrt(eps_e) ** 3 * em.R33_M_PER_V * e_bias_V_per_m),
        "seconds": time.perf_counter() - t0,
    }
    return out


def _mode_phase_run(solver, f0, z_src, z_mon, n_steps):
    pulse = GaussianSource(frequency=f0, fwidth=0.08 * f0)
    port = dict(size=(np.inf, np.inf, 0.0))
    src = ModeSource(pulse, center=(0.0, 0.0, z_src), **port)
    mons = [ModeMonitor([f0], center=(0.0, 0.0, z), mode_frequency=f0, **port) for z in z_mon]
    solver.emsolve(n_steps, source=src, monitors=mons)
    amps = [m.get_amplitudes(0)[0][0] for m in mons]
    return amps, [m.modes[0][0].neff for m in mons]


def run_3d_phase(gap_m=5e-6, cpw=12, volts=100.0, length_m=10e-6, include_r13=True, x_half=None):
    """
    3D FIT phase shift of TE00 along a biased rib section vs the mode solver.

    The cross-section mesh is ``eo_model.build_mesh`` without the gold-face refinement, extended
    uniformly along z (cell ``cell_size(cpw)``) with CPML ends.
    """
    t0 = time.perf_counter()
    geom = em.with_gap(em.Geometry(), gap_m)
    x, y = em.build_mesh(geom, cpw, refine_electrodes=False, x_half=x_half)
    fills = em.cell_fills(geom, x, y)
    rf = em.rf_field(geom, x, y, 1.0, fills)
    ex, ey, ez = em.optical_permittivity(geom, x, y, "none", fills)
    d_x, d_y, d_z = em.pockels_delta_eps(geom, x, y, rf, volts, include_r13=include_r13, fills=fills)
    f0 = em.FREQ_HZ

    # mode-solver references on the same cross-section
    s_u = em.optical_solver(x, y, ex, ey, ez)
    m_u = em.te00(s_u, geom, n_modes=2)
    s_b = em.optical_solver(x, y, ex + d_x, ey + d_y, ez + d_z)
    m_b = em.te00(s_b, geom, n_modes=2, neff_target=m_u.neff)
    dn_pert = em.perturbative_dneff(m_u, em.plane_of(s_u), d_x, d_y)

    h = em.cell_size(cpw)
    n_pml = 12
    z_src = (n_pml + 6) * h
    z_mon = [z_src + 1.0e-6, z_src + 1.0e-6 + length_m]
    z_max = z_mon[-1] + (n_pml + 8) * h
    z = np.arange(int(np.ceil(z_max / h)) + 1) * h
    cells = (x.size - 1) * (y.size - 1) * (z.size - 1)
    n_g_est = 2.4
    t_total = 2 * 5 / (2 * np.pi * 0.08 * f0) + (z[-1] * n_g_est / c) * 1.5
    runs = {}
    for label, (ax, ay, az) in (("unbiased", (ex, ey, ez)), ("biased", (ex + d_x, ey + d_y, ez + d_z))):
        grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
        solver = wakis.SolverFIT3D(grid, bc_low=["pec", "pec", "cpml"], bc_high=["pec", "pec", "cpml"],
                                   n_pml=n_pml, verbose=0)
        em.set_permittivity(solver, ax, ay, az)
        n_steps = int(np.ceil(t_total / solver.dt))
        amps, neffs = _mode_phase_run(solver, f0, z_src, z_mon, n_steps)
        runs[label] = {"a1": [amps[0].real, amps[0].imag], "a2": [amps[1].real, amps[1].imag],
                       "monitor_neff": [float(n) for n in neffs], "n_steps": n_steps, "dt_s": solver.dt}
    L = z_mon[1] - z_mon[0]

    def ph(r):
        a1 = complex(*r["a1"])
        a2 = complex(*r["a2"])
        return np.angle(a2 / a1)

    dphi = ph(runs["biased"]) - ph(runs["unbiased"])
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    k0 = 2 * np.pi * f0 / c
    out = {
        "inputs": {"gap_m": gap_m, "cpw": cpw, "volts": volts, "length_m": L, "include_r13": include_r13,
                   "nx": int(x.size), "ny": int(y.size), "nz": int(z.size), "cells": int(cells)},
        "runs": runs,
        "dneff_td": float(-dphi / (k0 * L)),
        "dneff_mode_exact": float(m_b.neff - m_u.neff),
        "dneff_pert_transverse": float(dn_pert),
        "neff_unbiased_mode": float(m_u.neff),
        "neff_td_unbiased": float(-ph(runs["unbiased"]) / (k0 * L)),
        "seconds": time.perf_counter() - t0,
    }
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["1d", "1d_mutants", "3d"])
    p.add_argument("--cpw", type=float, default=None)
    p.add_argument("--volts", type=float, default=100.0)
    p.add_argument("--gap-um", type=float, default=5.0)
    p.add_argument("--length-um", type=float, default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.which == "1d":
        r = {str(cpw): run_1d_pockels(cpw=cpw) for cpw in ((a.cpw,) if a.cpw else (20, 40, 80))}
    elif a.which == "1d_mutants":
        r = {"sign_flipped": run_1d_pockels(cpw=a.cpw or 40, sign=-1.0),
             "factor_1": run_1d_pockels(cpw=a.cpw or 40, factor=1.0)}
    else:
        kw = {}
        if a.length_um:
            kw["length_m"] = a.length_um * 1e-6
        r = run_3d_phase(gap_m=a.gap_um * 1e-6, cpw=a.cpw or 12, volts=a.volts, **kw)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1)[:3000])


if __name__ == "__main__":
    main()
