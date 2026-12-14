# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial 3.10 full-Maxwell runs: 1D Wakis FIT (Kerr + Raman + 2 lossless Lorentz poles) on a periodic ring.

One run per Cloud Batch job::

    python fit_run.py --run NAME [--out OUT_DIR]     # writes OUT_DIR/NAME.npz (probe traces) + NAME.json (metadata)
    python fit_run.py --list                          # grid sizes and wakis.estimate preflight of every run
    python fit_run.py --fit-hosts                     # (re)fit the hosts of every grid into data/hosts/

Physics (see sc_model.py): a plane wave in a lossless 2-pole Lorentz host whose *discrete* FIT dispersion is
fitted to the PCF benchmark's integrated dispersion D(Omega) (data/hosts/), pumped by
``E0 sech(t/t0) cos(omega0 t)`` with ``t0 = 28.4 fs`` at 835 nm. The Kerr coefficient is normalised by a reference
area ``A_REF = 1 um^2`` so that ``gamma = omega0 n2 / (c A_REF) = 0.11 /W/m`` and ``I0 = P0 / A_REF``; a 1D run is
invariant under ``n2 -> a n2, I0 -> I0 / a`` at fixed ``gamma P0``, so A_REF is a normalisation, not a physical
claim. The envelope Raman fraction 0.18 maps to the sub-cycle fraction ``f = 3 f_env / (2 + f_env (1 - Re H_R(2w0)))``
(Tutorial 3.3, Sec. 4.1).

Reused machinery (Tutorial 3.3): exact discrete box-mode launch and ADE state initialisation and the energy diagnostic
from ``studies/diamond-effective-host/run_diamond_maxwell.py``; ``wakis.estimate.preflight`` before every run.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.constants import c, epsilon_0, femto, micro, nano  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sc_model as sm  # noqa: E402

import wakis  # noqa: E402
from run_diamond_maxwell import (  # noqa: E402
    apply_multipole_field_and_ade_state,
    build_multipole_spectral_launch,
    compute_total_energy,
)
from wakis.dispersive import Lorentz  # noqa: E402
from wakis.estimate import estimate as wakis_estimate  # noqa: E402
from wakis.estimate import preflight as wakis_preflight  # noqa: E402
from wakis.nonlinear import KerrMaterial  # noqa: E402

A_REF_M2 = 1.0 * micro**2  # Kerr normalisation area [m^2] (see module docstring)
DX_T = 1000e-9  # transverse cell [m] (Tutorial 3.3 fast flags)
WINDOW_S = 2.5e-12  # ring transit time at the pump group velocity [s]
N_PROBES = 4
DECIMATE = 4
HOST_DIR = HERE / "data" / "hosts"

GRIDS = {
    "dz18": dict(dz_nm=18.0, courant=0.9),
    "dz12": dict(dz_nm=12.0, courant=0.9),
    "dz9": dict(dz_nm=9.0, courant=0.9),
    "dz18_dt2": dict(dz_nm=18.0, courant=0.45),
}

RUNS = {
    "main": dict(grid="dz18", z_max_m=0.03),
    "dz12": dict(grid="dz12", z_max_m=0.03),
    "dz9": dict(grid="dz9", z_max_m=0.02),
    "dt_half": dict(grid="dz18_dt2", z_max_m=0.03),
    "raman_off": dict(grid="dz18", z_max_m=0.03, raman=False),
    "kerr_off": dict(grid="dz18", z_max_m=0.015, kerr=False),
    # convergence set: 1.2 cm (past fission and DW emission) in a 1.0 ps ring (content spans -0.13..0.17 ps there)
    "dz18_short": dict(grid="dz18", z_max_m=0.012, window_s=1.0e-12),
    "dz12_short": dict(grid="dz12", z_max_m=0.012, window_s=1.0e-12),
    "dz9_short": dict(grid="dz9", z_max_m=0.012, window_s=1.0e-12),
    "dt_half_short": dict(grid="dz18_dt2", z_max_m=0.012, window_s=1.0e-12),
    "smoke": dict(grid="dz18", z_max_m=2.0e-5),
}


def grid_of(name: str) -> tuple[float, float]:
    g = GRIDS[name]
    dz = g["dz_nm"] * nano
    return dz, sm.grid_dt(dz, g["courant"], DX_T)


def host_path(grid: str) -> Path:
    return HOST_DIR / f"host_{grid}.json"


def fit_hosts() -> None:
    """Fit the host of every grid on its own discrete dispersion relation and write data/hosts/host_<grid>.json."""
    HOST_DIR.mkdir(parents=True, exist_ok=True)
    for g in GRIDS:
        dz, dt = grid_of(g)
        f = sm.fit_host(dz, dt)
        f["summary_discrete"] = sm.host_summary(f["host"], dz, dt, True)
        f["summary_continuous_relation"] = sm.host_summary(f["host"], dz, dt, False)
        f["grid"] = {"name": g, **GRIDS[g], "dz_m": dz, "dt_s": dt, "dx_transverse_m": DX_T}
        host_path(g).write_text(json.dumps(_jsonable(f), indent=1) + "\n")
        print(g, f["x"], f["summary_discrete"]["beta2_ratio"], f["summary_discrete"]["dw_P1_nm"])


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def raman_h2(omega: float, tau1=sm.TAU1_FS * femto, tau2=sm.TAU2_FS * femto) -> complex:
    """Unit-area Blow-Wood transfer function ``H_R(omega) = W_R^2 / (W_R^2 - omega^2 - 2 i omega / tau2)``."""
    wr2 = 1.0 / tau1**2 + 1.0 / tau2**2
    return wr2 / (wr2 - omega**2 - 2j * omega / tau2)


def kerr_parameters(n0: float, raman: bool = True) -> dict:
    """chi3 [m^2/V^2], sub-cycle Raman fraction and launch field E0 [V/m] for gamma = 0.11 /W/m, P0 = 10 kW."""
    n2 = sm.GAMMA_W_M * c * A_REF_M2 / sm.OMEGA0
    i0 = sm.P0_W / A_REF_M2
    e0 = float(np.sqrt(2.0 * i0 / (c * epsilon_0 * n0)))
    h2 = raman_h2(2.0 * sm.OMEGA0)
    if raman:
        f_env = sm.F_R
        f_max = 3.0 * f_env / (2.0 + f_env * (1.0 - h2.real))
        re_k = 1.0 - f_max / 3.0 + f_max * h2.real / 3.0
    else:
        f_max, re_k = 0.0, 1.0
    chi3 = c * epsilon_0 * n0**2 * n2 / (0.75 * re_k)
    return {"n2_m2_W": n2, "I0_W_m2": i0, "E0_V_m": e0, "chi3_m2_V2": chi3, "f_R_maxwell": f_max,
            "f_R_envelope": sm.F_R if raman else 0.0, "H_R_2w0_real": h2.real, "Re_K": re_k}


def layout(name: str) -> dict:
    cfg = RUNS[name]
    hd = json.loads(host_path(cfg["grid"]).read_text())
    dz, dt = float(hd["grid"]["dz_m"]), float(hd["grid"]["dt_s"])
    vg = 1.0 / sm.host_taylor(hd["host"], dz, dt)["beta1"]
    T = float(cfg.get("window_s", WINDOW_S))
    nz = int(round(T * vg / dz))
    nz += nz % 2
    steps = int(round(cfg["z_max_m"] / vg / dt))
    return {"dz": dz, "dt": dt, "vg": vg, "nz": nz, "L": nz * dz, "steps": steps, "host": hd["host"], "T": T}


def preflight(name: str, machine: str = "n2-standard-4"):
    lay = layout(name)
    est = wakis_estimate((1, 1, lay["nz"]), steps=lay["steps"], cpml=False)
    return est, wakis_preflight(est, machine), lay


def run(name: str, out_dir: Path, machine: str = "n2-standard-4") -> dict:
    cfg = RUNS[name]
    est, problems, lay = preflight(name, machine)
    if problems:
        raise RuntimeError(f"preflight failed: {problems}")
    dz, dt, nz, L, steps, host = lay["dz"], lay["dt"], lay["nz"], lay["L"], lay["steps"], lay["host"]
    poles = [Lorentz(delta_eps=p["delta_eps"], omega_0=p["omega_0_rad_s"], gamma=0.0) for p in host["poles"]]
    n0 = sm.host_taylor(host, dz, dt)["n0"]
    kp = kerr_parameters(n0, raman=cfg.get("raman", True))
    chi3 = kp["chi3_m2_V2"] if cfg.get("kerr", True) else 0.0
    mat = KerrMaterial(eps_inf=host["eps_inf"], chi3=chi3, f_R=kp["f_R_maxwell"], tau_1=sm.TAU1_FS * femto,
                       tau_2=sm.TAU2_FS * femto, poles=poles, method="newton")
    if not mat.is_stable(dt, courant=GRIDS[cfg["grid"]]["courant"]):
        raise RuntimeError("KerrMaterial.is_stable failed for this grid")
    grid = wakis.GridFIT3D(0.0, DX_T, 0.0, DX_T, 0.0, L, 2, 2, nz + 1, verbose=0)
    solver = wakis.SolverFIT3D(grid, dt=dt, bc_low=["periodic"] * 3, bc_high=["periodic"] * 3,
                               bg=[host["eps_inf"], 1.0, 0.0], verbose=0)
    solver._add_nonlinear_edges(mat, np.arange(solver.N), np.ones(solver.N))
    z_e = np.asarray(solver.z, float)[:nz]
    z_h = z_e + 0.5 * dz
    z_c = float(z_e[nz // 2])
    launch = build_multipole_spectral_launch(host, L=L, Nz=nz, dz=dz, dt=dt, omega0=sm.OMEGA0,
                                             t0_s=sm.T0_FS * femto, E0=kp["E0_V_m"])
    apply_multipole_field_and_ade_state(solver, poles, launch, z_e=z_e, z_h=z_h, z_c=z_c, dz=dz, dt=dt)
    u0 = compute_total_energy(solver, poles)
    k_pr = [(nz // 2 + j * nz // N_PROBES) % nz for j in range(N_PROBES)]
    n_rec = steps // DECIMATE + 1
    rec = np.zeros((N_PROBES, n_rec), dtype=np.float32)
    ex = np.asarray(solver.E[0, 0, :nz, "x"], float)
    rec[:, 0] = ex[k_pr]
    steps_per_pass = int(round(L / lay["vg"] / dt))
    energies, emax, finite = [u0], float(np.max(np.abs(ex))), True
    t_start = time.perf_counter()
    for s in range(1, steps + 1):
        solver.one_step()
        if s % DECIMATE == 0:
            ex = np.asarray(solver.E[0, 0, :nz, "x"], float)
            rec[:, s // DECIMATE] = ex[k_pr]
            m = float(np.max(np.abs(ex)))
            if not np.isfinite(m):
                finite = False
                break
            emax = max(emax, m)
        if s % steps_per_pass == 0:
            energies.append(compute_total_energy(solver, poles))
            print(f"{name}: step {s}/{steps} z = {s * dt * lay['vg'] * 1e3:.3f} mm "
                  f"{(time.perf_counter() - t_start) / s * 1e3:.3f} ms/step", flush=True)
    wall = time.perf_counter() - t_start
    meta = {
        "name": name, "config": cfg, "grid": GRIDS[cfg["grid"]], "dz_m": dz, "dt_s": dt, "nz": nz, "L_m": L,
        "vg_m_s": lay["vg"], "steps": steps, "decimate": DECIMATE, "probe_cells": k_pr,
        "probe_z_m": [float(z_e[k]) for k in k_pr], "launch_z_m": z_c, "kerr": kp, "chi3_used": chi3,
        "launch": {k: launch[k] for k in ("n_launched_modes", "launch_max_rel_err_at_zc",
                                          "dropped_spectral_energy_fraction", "outside_main_branch_fraction")},
        "energy_per_pass": energies, "max_abs_E_over_E0": emax / kp["E0_V_m"], "finite": finite,
        "wall_s": wall, "us_per_cell_step": wall / steps / nz * 1e6, "preflight_s": float(est.seconds),
        "host": host,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", probes=rec)
    (out_dir / f"{name}.json").write_text(json.dumps(_jsonable(meta), indent=1) + "\n")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--run")
    ap.add_argument("--out", default=str(HERE / "data" / "fit_runs"))
    ap.add_argument("--machine", default="n2-standard-4")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fit-hosts", action="store_true")
    a = ap.parse_args(argv)
    if a.fit_hosts:
        fit_hosts()
    if a.list:
        for n in RUNS:
            est, prob, lay = preflight(n, a.machine)
            print(f"{n:10s} nz={lay['nz']:6d} steps={lay['steps']:8d} cell-steps={lay['nz'] * lay['steps']:.3e} "
                  f"preflight {est.seconds / 3600:.2f} h {prob or 'ok'}")
    if a.run:
        meta = run(a.run, Path(a.out), a.machine)
        print(json.dumps({k: meta[k] for k in ("name", "steps", "nz", "wall_s", "us_per_cell_step", "finite",
                                                 "max_abs_E_over_E0")}))


if __name__ == "__main__":
    main()
