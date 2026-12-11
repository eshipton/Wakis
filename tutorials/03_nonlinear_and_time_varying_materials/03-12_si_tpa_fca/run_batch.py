# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Batch driver of Tutorial 3.12: run the 1D FIT pulse runs in parallel, analyse them against the
coupled-amplitude reference, solve the strip-waveguide mode, and write ``data/summary.json``.

Launch (from the repository root; one Cloud Batch job, every run in its own process)::

    bin/batch-run tut312-main <worktree> tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/data \
        --machine n2-standard-32 -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca \
        && python run_batch.py'

``python run_batch.py --list`` prints the run table with sizes; ``--smoke`` runs a seconds-long pipeline check.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import device_model as dev  # noqa: E402
import tpa_sim as sim  # noqa: E402

RUN_DIR = sim.DATA_DIR / "runs"
I_SWEEP = (0.5e15, 1.0e15, 2.0e15, 3.0e15, 4.0e15)  # peak intensities [W/m^2] (50-400 GW/cm^2)
I_REF = 2.0e15
CPW_CONV = (10, 14, 20, 28, 40)
CPW_MAIN = 20
TAU_SHORT_S = 50e-15


def _cfg(name, I0=I_REF, cpw=CPW_MAIN, fc=False, **kw):
    base = dict(peak_intensity_w_m2=I0, cells_per_wavelength=cpw, name=name)
    if fc:
        base.update(n2_m2_w=sim.N2_M2_W, carrier_lifetime_s=sim.CARRIER_LIFETIME_S, free_carriers=True)
    base.update(kw)
    return sim.RunConfig(**base)


def task_table(smoke=False):
    """Run configurations and the reference parameters each is analysed against.

    Returns
    -------
    dict name -> (RunConfig, reference kwargs for `tpa_sim.analyse`, keep traces)
    """
    phys_fc = dict(n2=sim.N2_M2_W, tau_c=sim.CARRIER_LIFETIME_S)
    t = {}
    if smoke:
        c = _cfg("smoke_fc", cpw=10, fc=True, t0_s=20e-15, probe1_m=8e-6, probe2_m=16e-6, I0=4e15)
        return {"smoke_fc": (c, phys_fc, True)}
    for I0 in I_SWEEP:
        t[f"tpa_I{I0:.1e}"] = (_cfg(f"tpa_I{I0:.1e}", I0), {}, I0 == I_REF)
        t[f"fc_I{I0:.1e}"] = (_cfg(f"fc_I{I0:.1e}", I0, fc=True), phys_fc, I0 == I_REF)
    for c in CPW_CONV:
        if c != CPW_MAIN:
            t[f"tpa_cpw{c}"] = (_cfg(f"tpa_cpw{c}", cpw=c), {}, False)
            t[f"fc_cpw{c}"] = (_cfg(f"fc_cpw{c}", cpw=c, fc=True), phys_fc, False)
    t["kerr_only"] = (_cfg("kerr_only", beta_tpa_m_w=0.0, n2_m2_w=sim.N2_M2_W), dict(beta=0.0, n2=sim.N2_M2_W), True)
    t["tpa_kerr"] = (_cfg("tpa_kerr", n2_m2_w=sim.N2_M2_W), dict(n2=sim.N2_M2_W), True)
    # the host without Sellmeier dispersion: phase-matched third harmonic (a lesson, see the notebook)
    t["fc_nodisp"] = (_cfg("fc_nodisp", fc=True, dispersive_host=False), phys_fc, False)
    t["fc_nodisp_cpw40"] = (_cfg("fc_nodisp_cpw40", cpw=40, fc=True, dispersive_host=False), phys_fc, False)
    t["fc_tau50fs"] = (
        _cfg("fc_tau50fs", fc=True, carrier_lifetime_s=TAU_SHORT_S),
        dict(n2=sim.N2_M2_W, tau_c=TAU_SHORT_S),
        True,
    )
    t["energy_fca"] = (
        _cfg("energy_fca", fc=True, n2_m2_w=0.0, sign_dn=0.0, record_energy=True, dispersive_host=False),
        dict(tau_c=sim.CARRIER_LIFETIME_S, sign_dn=0.0),
        False,
    )
    # mutations: FIT material altered, reference kept physical (each must fail the checks)
    t["mut_beta0"] = (_cfg("mut_beta0", fc=False, beta_tpa_m_w=0.0, n2_m2_w=sim.N2_M2_W), phys_fc, False)
    t["mut_tau0"] = (_cfg("mut_tau0", fc=True, carrier_lifetime_s=0.0), phys_fc, False)
    t["mut_hw_x0.5"] = (_cfg("mut_hw_x0.5", fc=True, wavelength_factor=2.0), phys_fc, False)
    t["mut_dn_sign"] = (_cfg("mut_dn_sign", fc=True, sign_dn=-1.0), phys_fc, True)
    return t


def _run_and_analyse(item):
    name, (cfg, ref, keep) = item
    run = sim.run_fit(cfg)
    an, env = sim.analyse(run, envelope_ref=keep, **ref)
    an["reference"] = ref
    an["wall_time_s"] = run["wall_time_s"]
    an["energy"] = run.get("energy")
    if keep:
        sim.save_run(run, RUN_DIR / name, analysis=an)
        np.savez_compressed(RUN_DIR / f"{name}_env.npz", **env)
    return name, an, {k: run[k] for k in ("config", "derived", "probe1_m", "probe2_m")}


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        return None


def run_all(workers=None, smoke=False) -> Path:
    table = task_table(smoke)
    workers = workers or min(len(table), os.cpu_count() or 1)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    order = sorted(table.items(), key=lambda kv: -kv[1][0].cells_per_wavelength)
    analyses, runs = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, an, meta in ex.map(_run_and_analyse, order):
            analyses[name], runs[name] = an, meta
            print(f"[{time.perf_counter() - t0:7.1f} s] {name}: wall {an['wall_time_s']:.1f} s", flush=True)
    device = dev.study() if not smoke else None
    summary = {
        "git_commit": _git_commit(),
        "machine": platform.node(),
        "cpu_count": os.cpu_count(),
        "workers": workers,
        "total_wall_s": time.perf_counter() - t0,
        "constants": {
            "wavelength_m": sim.WAVELENGTH_M,
            "n_si": sim.N_SI,
            "beta_tpa_m_w": sim.BETA_TPA_M_W,
            "n2_m2_w": sim.N2_M2_W,
            "nfom": sim.NFOM,
            "carrier_lifetime_s": sim.CARRIER_LIFETIME_S,
            "photon_energy_j": sim.PHOTON_ENERGY_J,
            "i_sweep_w_m2": list(I_SWEEP),
            "cpw_conv": list(CPW_CONV),
            "tau_short_s": TAU_SHORT_S,
        },
        "runs": runs,
        "analyses": analyses,
        "device": device,
    }
    out = sim.DATA_DIR / ("summary_smoke.json" if smoke else "summary.json")
    out.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(f"wrote {out} in {summary['total_wall_s']:.0f} s")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        for n, (c, _, _) in task_table().items():
            d = sim.derived(c)
            print(f"{n:16s} Nz={d['nz']:6d} steps={d['n_steps']:7d} cell-steps={d['nz'] * d['n_steps']:.2e}")
        return
    run_all(a.workers, a.smoke)


if __name__ == "__main__":
    main()
