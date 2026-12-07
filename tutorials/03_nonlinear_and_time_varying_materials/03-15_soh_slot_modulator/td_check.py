# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Time-domain cross-check of Tutorial 3.15 (run on Cloud Batch; the notebook loads the JSON).

A 3D FIT run of a straight slot-waveguide section (z-uniform cross-section of ``soh_model``, CPML
ends). The bias enters as the Pockels permittivity change of the poled slot polymer computed from
the electrostatic field of the conductor rails (full poled tensor: axis along the local field,
``r33`` and ``r13 = r33/3``, diagonal part). A ``ModeSource`` pulse launches the quasi-TE slot mode
(the highest-index mode of this cross-section) and two ``ModeMonitor`` planes measure its phase
advance. Biased minus unbiased gives ``Delta n_eff``, compared with the exact mode re-solve with
``eps + Delta eps`` and with first-order perturbation theory on the same grid. Same method as
Tutorial 3.14's ``td_check.run_3d_phase`` (whose ``_mode_phase_run`` is reused).

Usage::

    python td_check.py --cpw 12 --n-slot 8 --volts 5 --out data/td_3d_cpw12.json
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import soh_model as sm  # noqa: E402
from scipy.constants import c  # noqa: E402

import wakis  # noqa: E402

import importlib.util  # noqa: E402

em14 = sm.em14
# Tutorial 3.14's td_check (same file name as this one, so load it by path)
_spec = importlib.util.spec_from_file_location("td_check_314", sm._T314 / "td_check.py")
td14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td14)


def _td_run(x, y, z, n_pml, eps, f0, z_src, z_mon, t_total):
    """One 3D run (biased or unbiased permittivity); returns the two monitor amplitudes."""
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    solver = wakis.SolverFIT3D(grid, bc_low=["pec", "pec", "cpml"], bc_high=["pec", "pec", "cpml"],
                               n_pml=n_pml, verbose=0)
    em14.set_permittivity(solver, *eps)
    n_steps = int(np.ceil(t_total / solver.dt))
    amps, neffs = td14._mode_phase_run(solver, f0, z_src, z_mon, n_steps)
    return {"a1": [amps[0].real, amps[0].imag], "a2": [amps[1].real, amps[1].imag],
            "monitor_neff": [float(n) for n in neffs], "n_steps": n_steps, "dt_s": solver.dt}


def run_3d_phase(w_slot_m=190e-9, cpw=12, n_slot=8, volts=5.0, length_m=5e-6, n_pml=12, dry=False):
    """3D FIT phase shift of the slot mode along a biased section vs the mode solver."""
    t0 = time.perf_counter()
    geom = sm.with_slot(sm.Geometry(), w_slot_m)
    x, y = sm.build_mesh(geom, cpw, n_slot)
    masks = sm.cell_masks(geom, x, y)
    rf = sm.rf_field(geom, x, y, 1.0, masks=masks)
    ex, ey, ez = sm.optical_permittivity(geom, x, y, masks)
    d_x, d_y, d_z = sm.pockels_delta_eps(geom, x, y, rf, volts, "slot", masks=masks)
    f0 = sm.FREQ_HZ

    s_u = em14.optical_solver(x, y, ex, ey, ez)
    m_u = sm.te_slot_mode(s_u, geom)
    s_b = em14.optical_solver(x, y, ex + d_x, ey + d_y, ez + d_z)
    m_b = sm.te_slot_mode(s_b, geom, n_modes=3, neff_target=m_u.neff)
    dn_pert = em14.perturbative_dneff(m_u, em14.plane_of(s_u), d_x, d_y)

    h = sm.cell_size(cpw)
    z_src = (n_pml + 6) * h
    z_mon = [z_src + 1.0e-6, z_src + 1.0e-6 + length_m]
    z_max = z_mon[-1] + (n_pml + 8) * h
    z = np.arange(int(np.ceil(z_max / h)) + 1) * h
    cells = (x.size - 1) * (y.size - 1) * (z.size - 1)
    n_g_est = 3.0
    t_total = 2 * 5 / (2 * np.pi * 0.08 * f0) + (z[-1] * n_g_est / c) * 1.5
    info = {"w_slot_m": w_slot_m, "cpw": cpw, "n_slot": n_slot, "volts": volts, "nx": int(x.size),
            "ny": int(y.size), "nz": int(z.size), "cells": int(cells), "mode_rank_unbiased": m_u.rank}
    if dry:
        grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
        solver = wakis.SolverFIT3D(grid, bc_low=["pec", "pec", "cpml"], bc_high=["pec", "pec", "cpml"],
                                   n_pml=n_pml, verbose=0)
        info["n_steps"] = int(np.ceil(t_total / solver.dt))
        return info
    jobs = {"unbiased": (ex, ey, ez), "biased": (ex + d_x, ey + d_y, ez + d_z)}
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:  # two independent runs
        futs = {k: pool.submit(_td_run, x, y, z, n_pml, v, f0, z_src, z_mon, t_total) for k, v in jobs.items()}
        runs = {k: f.result() for k, f in futs.items()}
    L = z_mon[1] - z_mon[0]

    def ph(r):
        return np.angle(complex(*r["a2"]) / complex(*r["a1"]))

    dphi = ph(runs["biased"]) - ph(runs["unbiased"])
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    k0 = 2 * np.pi * f0 / c
    info.update({"length_m": L})
    return {
        "inputs": info,
        "runs": runs,
        "dneff_td": float(-dphi / (k0 * L)),
        "dneff_mode_exact": float(m_b.neff - m_u.neff),
        "dneff_pert_transverse": float(dn_pert),
        "neff_unbiased_mode": float(m_u.neff),
        "neff_td_unbiased": float(-ph(runs["unbiased"]) / (k0 * L)),
        "seconds": time.perf_counter() - t0,
    }


def summarize(r):
    """
    Derived quantities of a ``run_3d_phase`` result (works on the committed JSON):

    * ``dneff_monitor_ref``: biased minus unbiased n_eff of the ``ModeMonitor`` modes, which are solved on
      the 3D grid itself (same z spacing and time step as the run): the exact same-discretisation
      reference. The cross-section re-solve (``dneff_mode_exact``) uses a z spacing equal to the smallest
      transverse cell and differs from it by the discrete z dispersion (~1 % at 12 cpw).
    * ``neff_td_unbiased_unwrapped``: the measured phase delay over the monitor distance with the 2 pi
      ambiguity resolved by the monitor-mode n_eff (``neff_td_unbiased`` in the file is modulo 2 pi).
    """
    k0 = 2 * np.pi * sm.FREQ_HZ / c
    L = r["inputs"]["length_m"]
    out = {}
    nb = r["runs"]["biased"]["monitor_neff"][0]
    nu = r["runs"]["unbiased"]["monitor_neff"][0]
    out["dneff_monitor_ref"] = nb - nu
    out["neff_monitor_unbiased"] = nu
    a = r["runs"]["unbiased"]
    ph = float(np.angle(complex(*a["a2"]) / complex(*a["a1"])))
    m = round((nu * k0 * L + ph) / (2 * np.pi))
    out["neff_td_unbiased_unwrapped"] = (2 * np.pi * m - ph) / (k0 * L)
    out["ratio_td_monitor"] = r["dneff_td"] / out["dneff_monitor_ref"]
    out["ratio_td_cross_section"] = r["dneff_td"] / r["dneff_mode_exact"]
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cpw", type=float, default=12)
    p.add_argument("--n-slot", type=int, default=8)
    p.add_argument("--volts", type=float, default=5.0)
    p.add_argument("--w-slot-nm", type=float, default=190.0)
    p.add_argument("--length-um", type=float, default=5.0)
    p.add_argument("--dry", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    r = run_3d_phase(w_slot_m=a.w_slot_nm * 1e-9, cpw=a.cpw, n_slot=a.n_slot, volts=a.volts,
                     length_m=a.length_um * 1e-6, dry=a.dry)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1)[:3000])


if __name__ == "__main__":
    main()
