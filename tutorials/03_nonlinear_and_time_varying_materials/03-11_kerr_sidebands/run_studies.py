# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial 3.11 FIT runs (one run per Cloud Batch job). Each run writes ``data/runs/<name>.json``.

    python run_studies.py --run NAME          # one named run of RUNS
    python run_studies.py --list              # names, grid sizes and preflight estimates
    python run_studies.py --summarize         # collect data/runs/*.json into data/summary.json

Runs (pump 1550 nm, signal 2067 nm, bulk fused silica, 1D plane wave):

* ``main`` / ``main40``: 20 / 40 cpw, 1.2 mm analysed depth (FWM fringes of the lattice mismatch, THG fringes).
* ``base`` and the power ladder ``pp_half / pp_double / ps_half / ps_double``: 0.25 mm, 20 cpw (slopes).
* mutations ``chi3_zero / deg_4_3 / swap``: 0.25 mm, 20 cpw.
* convergence ``cpw10 / cpw40 / cpw80`` (cpw) and ``dt_half`` (240 steps per pump period at 20 cpw).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import sideband_model as sm  # noqa: E402

E_P = 3.0e8  # pump amplitude [V/m] (I_p = 1.7e14 W/m^2 in silica)
E_S = 1.5e8  # signal amplitude [V/m]
SHORT = 0.25e-3
R2 = np.sqrt(2.0)

RUNS = {
    "main": dict(cpw=20, length_m=1.2e-3),
    "main40": dict(cpw=40, length_m=1.2e-3),
    "base": dict(cpw=20, length_m=SHORT),
    "pp_half": dict(cpw=20, length_m=SHORT, e_p_V_m=E_P / R2),
    "pp_double": dict(cpw=20, length_m=SHORT, e_p_V_m=E_P * R2),
    "ps_half": dict(cpw=20, length_m=SHORT, e_s_V_m=E_S / R2),
    "ps_double": dict(cpw=20, length_m=SHORT, e_s_V_m=E_S * R2),
    "chi3_zero": dict(cpw=20, length_m=SHORT, chi3=0.0),
    "deg_4_3": dict(cpw=20, length_m=SHORT, degeneracy_factor=4.0 / 3.0),
    "swap": dict(cpw=20, length_m=SHORT, e_p_V_m=E_S, e_s_V_m=E_P),
    "dt_half": dict(cpw=20, length_m=SHORT, steps_per_period=240),
    "cpw10": dict(cpw=10, length_m=SHORT),
    "cpw40": dict(cpw=40, length_m=SHORT),
    "cpw80": dict(cpw=80, length_m=SHORT),
}


def full_kwargs(name):
    kw = {"e_p_V_m": E_P, "e_s_V_m": E_S}
    kw.update(RUNS[name])
    return kw


def run(name, out_dir):
    kw = full_kwargs(name)
    est, lay = sm.preflight_run(
        kw["cpw"], kw["length_m"], steps_per_period=kw.get("steps_per_period")
    )
    print(
        f"{name}: n_z={lay['n_z']} steps={lay['n_steps']} preflight {est.seconds / 60:.1f} min",
        flush=True,
    )
    res = sm.run_fit(**kw)
    res["name"] = name
    res["preflight_s"] = float(est.seconds)
    out = Path(out_dir) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res) + "\n")
    m = res["metrics"]
    print(
        f"{name}: wall {res['wall_time_s'] / 60:.1f} min; idler end {m['idler']['abs_end_V_m']:.4g} V/m "
        f"(Green rel err {m['idler']['rel_err_green_end']}), THG end {m['thg']['abs_end_V_m']:.4g} V/m"
    )


def physical_prediction(main_path, n_z=500, z_max_m=2.5e-3):
    """Continuum (Malitson) coupled-amplitude prediction for the main run's input comb: what bulk silica does.

    The FIT runs validate the coupled-amplitude model on the lattice dispersion; the same integrator on the
    continuum dispersion gives the physical idler and third harmonic of silica over ``z_max_m`` (two continuum
    FWM coherence lengths fit in 2.5 mm; the integration is cheap, so it is not limited to the FIT depth).
    """
    if not Path(main_path).exists():
        return None
    r = json.loads(Path(main_path).read_text())
    z, a = sm.profile_arrays(r)
    a0 = a[:, 0]
    q = np.arange(sm.Q_MAX + 1)
    k = np.array([sm.continuum_k(qq) if qq else 0.0 for qq in q])
    kap = np.array([sm.continuum_coupling(qq) if qq else 0.0 for qq in q])
    zz = np.linspace(0.0, z_max_m, n_z)
    ca = sm.coupled_amplitudes(a0, zz, r["inputs"]["chi3_m2_V2"], k, kap)
    dk = sm.mismatches()["dk_idler"]
    return {
        "z_m": zz.tolist(),
        "idler_abs_V_m": np.abs(ca[:, sm.Q_I]).tolist(),
        "low_abs_V_m": np.abs(ca[:, sm.Q_L]).tolist(),
        "thg_abs_V_m": np.abs(ca[:, sm.Q_THG]).tolist(),
        "idler_svea_V_m": sm.idler_svea(a0[sm.Q_P], a0[sm.Q_S], zz).tolist(),
        "idler_coherence_length_m": float(np.pi / abs(dk)),
        "thg_coherence_length_m": float(np.pi / abs(sm.mismatches()["dk_thg"])),
        "pump_intensity_W_m2": float(sm.intensity(a0[sm.Q_P], sm.Q_P)),
        "signal_intensity_W_m2": float(sm.intensity(a0[sm.Q_S], sm.Q_S)),
        "idler_peak_over_signal_intensity": float(
            np.max(sm.intensity(np.abs(ca[:, sm.Q_I]), sm.Q_I))
            / sm.intensity(a0[sm.Q_S], sm.Q_S)
        ),
    }


def n2_dispersion():
    """Measured n2 of fused silica (Moyses et al. 2026) vs the constant-chi3 model's n2 at the same wavelengths."""
    from scipy.constants import c

    from wakis.nonlinear import chi3_to_n2

    chi3 = sm.chi3_m2_V2()
    rows = []
    for lam, n2 in (
        (1.028e-6, sm.N2_M2_W),
        (0.514e-6, sm.N2_M2_W_514),
        (0.343e-6, sm.N2_M2_W_343),
    ):
        n0 = sm.index(c / lam)
        rows.append(
            {
                "wavelength_m": lam,
                "n2_measured_m2_W": n2,
                "n2_model_m2_W": float(chi3_to_n2(chi3, n0=n0)),
                "chi3_measured_m2_V2": float(sm.n2_to_chi3(n2, n0=n0)),
            }
        )
    return rows


def summarize(run_dir, out_path):
    """Scalar summary of all runs + slope and mutation numbers."""
    runs = {}
    for p in sorted(Path(run_dir).glob("*.json")):
        r = json.loads(p.read_text())
        m = dict(r["metrics"])
        for k in ("coupled_z_m", "coupled_abs", "green_abs"):
            m.pop(k, None)
        runs[r["name"]] = {
            "inputs": r["inputs"],
            "layout": r["layout"],
            "metrics": m,
            "wall_time_s": r["wall_time_s"],
            "preflight_s": r.get("preflight_s"),
        }
    out = {"runs": runs}

    def end(name, line):
        return runs[name]["metrics"][line]["abs_end_V_m"]

    def mean(name, key):
        return runs[name]["metrics"][key]

    if all(n in runs for n in ("base", "pp_half", "pp_double", "ps_half", "ps_double")):
        ip = [
            mean(n, "pump_abs_mean_V_m") ** 2 for n in ("pp_half", "base", "pp_double")
        ]
        i_s = [
            mean(n, "signal_abs_mean_V_m") ** 2
            for n in ("ps_half", "base", "ps_double")
        ]
        out["slopes"] = {
            "idler_vs_pump": sm.power_law_slope(
                ip, [end(n, "idler") ** 2 for n in ("pp_half", "base", "pp_double")]
            ),
            "idler_vs_signal": sm.power_law_slope(
                i_s, [end(n, "idler") ** 2 for n in ("ps_half", "base", "ps_double")]
            ),
            "low_vs_pump": sm.power_law_slope(
                ip, [end(n, "low") ** 2 for n in ("pp_half", "base", "pp_double")]
            ),
            "low_vs_signal": sm.power_law_slope(
                i_s, [end(n, "low") ** 2 for n in ("ps_half", "base", "ps_double")]
            ),
            "thg_vs_pump": sm.power_law_slope(
                ip, [end(n, "thg") ** 2 for n in ("pp_half", "base", "pp_double")]
            ),
            "thg_vs_signal": sm.power_law_slope(
                i_s, [end(n, "thg") ** 2 for n in ("ps_half", "base", "ps_double")]
            ),
        }
    if "base" in runs:
        mut = {}
        for n in ("chi3_zero", "deg_4_3", "swap"):
            if n in runs:
                mut[n] = {
                    line: end(n, line) / end("base", line)
                    for line in ("idler", "low", "thg")
                }
                mut[n]["rel_err_green_end_idler"] = runs[n]["metrics"]["idler"][
                    "rel_err_green_end"
                ]
        out["mutations"] = mut
    conv = {}
    for n in ("cpw10", "base", "cpw40", "cpw80", "dt_half"):
        if n in runs:
            r = runs[n]
            conv[n] = {
                "cpw": r["inputs"]["cpw"],
                "steps_per_period": r["inputs"]["steps_per_period"],
                "idler_end_V_m": end(n, "idler"),
                "thg_end_V_m": end(n, "thg"),
                "low_end_V_m": end(n, "low"),
                "dk_lattice": r["metrics"]["lattice_mismatch_rad_m"],
            }
    out["convergence"] = conv
    out["continuum_mismatch_rad_m"] = sm.mismatches()
    out["chi3_m2_V2"] = sm.chi3_m2_V2()
    out["physical"] = physical_prediction(Path(run_dir) / "main.json")
    out["n2_dispersion"] = n2_dispersion()
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))


FIGURE_RUNS = ("main", "main40", "base", "chi3_zero")


def compact(run_dir):
    """Round stored floats to 6 significant digits and drop the profiles of runs no figure uses (repo size).

    Metrics are computed on the Batch VM from full-precision fields before this step; the summary keeps them.
    """

    def rnd(x):
        if isinstance(x, float):
            return float(f"{x:.6g}")
        if isinstance(x, list):
            return [rnd(v) for v in x]
        if isinstance(x, dict):
            return {k: rnd(v) for k, v in x.items()}
        return x

    for p in sorted(Path(run_dir).glob("*.json")):
        r = json.loads(p.read_text())
        if r["name"] not in FIGURE_RUNS:
            r.pop("profile", None)
            r["metrics"].pop("coupled_abs", None)
            r["metrics"].pop("coupled_z_m", None)
            r["metrics"].pop("green_abs", None)
        p.write_text(json.dumps(rnd(r), separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument(
        "--compact",
        action="store_true",
        help="shrink data/runs/*.json after --summarize",
    )
    ap.add_argument("--out", default=str(HERE / "data" / "runs"))
    a = ap.parse_args()
    if a.list:
        for n in RUNS:
            kw = full_kwargs(n)
            est, lay = sm.preflight_run(
                kw["cpw"], kw["length_m"], steps_per_period=kw.get("steps_per_period")
            )
            print(
                f"{n:10s} cpw={kw['cpw']:3d} n_z={lay['n_z']:7d} steps={lay['n_steps']:8d} "
                f"est={est.seconds / 60:7.1f} min"
            )
    if a.run:
        run(a.run, a.out)
    if a.summarize:
        summarize(a.out, HERE / "data" / "summary.json")
    if a.compact:
        compact(a.out)


if __name__ == "__main__":
    main()
