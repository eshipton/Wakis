"""
GNLSE and BFME/FME references for the Tutorial 3.3 Maxwell production runs (Batch job, one process per task).

Every reference is evaluated on the z grid ``z_k = k * L3 / 12`` of its host, where ``L3`` is the
Maxwell 100 t0 box. This grid contains every Maxwell probe distance ``(p + 5/6) L`` of both the
100 t0 (L3) and the 150 t0 (L6 = 1.5 L3 to 3e-5) boxes, so all codes are compared at the same z.

- GNLSE (``gnlse_diamond.propagate``; 32 ps window, dz = 0.5 um, host discrete dispersion):
  Raman {melchert, phonon_line} x prefactor {standard (shock 1), maxwell_1d (omega^2 k0/(omega0^2 k))},
  for each host, plus Raman none (standard) for the 25 nm host.
- BFME/FME (``fwd_field.solve_fwd_field`` inside ``bfme_diamond.diamond_host_patch``): the periodic
  time window equals the Maxwell box transit time (2 ps for 100 t0, 3 ps for 150 t0), so the
  Raman-phonon memory and the wrap of walk-off radiation match the Maxwell box.
  ``f_cut_f0 = 2.75`` keeps the host's dispersive wave (~2.5 omega0); ``4.0`` adds forward third
  harmonic. An 8 ps window run isolates the box memory/aliasing; a run with the production settings
  (4 ps, f_cut 2.2, output per box) reproduces ``bfme_prod_dz25_z3.json`` as a driver check.

Each task writes ``<out>/<name>.npz`` (``prod_metrics.stack_reductions``) plus ``<name>.json`` (settings,
wall time). Usage: ``python prod_refs.py --config prod_refs_config.json --out batch_prod/refs --workers N``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.constants import c, epsilon_0, femto, micro, milli, nano, pi, pico  # noqa: E402

_STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(_STUDY))

import prod_metrics as pm  # noqa: E402

HOSTS = {
    "25": ("results/host_melchert_fig1_discrete_dz25nm.json",
           "results/diamond_raman_host_melchert_fig1_discrete_dz25nm.json"),
    "12p5": ("results/host_melchert_fig1_discrete_dz12p5nm.json",
             "results/diamond_raman_host_melchert_fig1_discrete_dz12p5nm.json"),
}


def host_info(dz_tag: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Box geometry and pump data for one host (checked against the Maxwell production JSONs)."""
    hj = json.loads((_STUDY / HOSTS[dz_tag][0]).read_text())
    dz = float(hj["grid"]["dz_m"])
    dt = float(hj["grid"]["dt_s"])
    vg = 1.0 / float(hj["pump"]["discrete"]["beta1"])
    t0 = 20.0 * femto
    out: dict[str, Any] = {"dz_m": dz, "dt_s": dt, "vg_m_s": vg,
                           "omega0": float(hj["pump"]["omega_0_rad_s"]),
                           "w_zdw": 2 * pi * c / (float(hj["zdw"]["fit_lower_nm"]) * nano)}
    for box in (100.0, 150.0):
        nz = int(round(box * vg * t0 / dz))
        L = nz * dz
        S = int(round((L / vg) / dt))
        ref = cfg["maxwell"][dz_tag][str(int(box))]
        assert nz == ref["Nz"] and S == ref["steps_per_pass"], (dz_tag, box, nz, S, ref)
        out[str(int(box))] = {"Nz": nz, "L_m": L, "S": S, "T_box_s": S * dt}
    out["delta_m"] = out["100"]["L_m"] / 12.0
    return out


def z_grid(delta: float, z_max: float) -> np.ndarray:
    """Output distances k * delta [m], k = 1 .. floor(z_max / delta + 1e-9)."""
    k = int(np.floor(z_max / delta + 1e-9))
    return delta * np.arange(1, k + 1)


def run_gnlse(task: dict[str, Any]) -> dict[str, Any]:
    """GNLSE on the host's z grid; reduces every grid snapshot with prod_metrics."""
    import gnlse_diamond as g

    t_start = time.perf_counter()
    hjson = str(_STUDY / HOSTS[task["dz"]][0])
    hi = task["host"]
    sources = g.load_material_sources(None)
    target = g.load_target_beta2(None)
    ca = sources["pump_case_A"]
    n_t = 131072
    t_win = 32.0 * pico
    dT = t_win / n_t
    t = (np.arange(n_t) - n_t // 2) * dT
    Omega = 2 * pi * np.fft.fftfreq(n_t, d=dT)
    omega0 = 2 * pi * c / (float(ca["wavelength_nm"]) * nano)
    t0 = float(ca["t0_fs"]) * femto
    P0 = float(ca["P0_W"])
    gamma = float(sources["gamma_W_per_m"]["value"])
    D, valid = g.build_D("host", omega0, Omega, target_data=target, host_json=hjson,
                         omega_min_frac=0.2, absorber_ramp_rad_fs=0.2, absorber_alpha_per_mm=20.0)
    p_arr = g.build_p(task["prefactor"], omega0, Omega, host=hjson, valid_mask=valid)
    f_R, h_R, _ = g.build_raman(task["raman"], n_t, dT, sources=sources)
    z_max = float(os.environ.get("PROD_REFS_SMOKE_ZMAX_MM", "6.0")) * milli
    zg = z_grid(hi["delta_m"], z_max)
    At0 = np.sqrt(P0) / np.cosh(t / t0) + 0.0j
    res = g.propagate(At0, t, omega0, D, p_arr, gamma, f_R, h_R, z_max, 0.5 * micro,
                      zg, None, valid_mask=valid, t0=t0, gate_fs=60.0,
                      z_snapshots_m=tuple(float(z) for z in zg))
    reds = []
    zs = []
    for z in zg:
        snap = res["snapshots"][float(z)]
        reds.append(pm.reduce_snapshot(snap["At"] / np.sqrt(P0), dT, t, w_off=omega0, omega0=omega0,
                                       t0=t0, w_zdw=hi["w_zdw"], tau_store=(-1.5 * pico, 4.5 * pico)))
        zs.append(float(snap["z_m"]))
    out = pm.stack_reductions(np.asarray(zs), reds)
    out["gnlse_z_saved_m"] = np.asarray(res["z"])
    out["gnlse_P_peak_W"] = np.asarray(res["P_peak"])
    out["gnlse_Omega_c_rad_s"] = np.asarray(res["Omega_c"])
    out["gnlse_C_ph"] = np.asarray(res["C_ph"])
    meta = {"kind": "gnlse", "raman": task["raman"], "prefactor": task["prefactor"], "f_R": float(f_R),
            "n_t": n_t, "t_window_ps": 32.0, "dz_um": 0.5, "gamma_W_m": gamma, "P0_W": P0,
            "C_ph_absorbed_rel": float(res["C_ph_absorbed_rel"]),
            "C_ph_max_rel_drift": float(res["C_ph_max_rel_drift"])}
    return {"arrays": out, "meta": meta, "wall_s": time.perf_counter() - t_start}


def run_bfme(task: dict[str, Any]) -> dict[str, Any]:
    """BFME/FME with output every ``delta`` (or every box for the production check)."""
    import bfme_diamond as bd

    ff = bd.ff
    t_start = time.perf_counter()
    hjson, rjson = (str(_STUDY / p) for p in HOSTS[task["dz"]])
    hi = task["host"]
    n_t = int(task["n_t"])
    params = bd.build_params(host_json=hjson, raman_json=rjson, variant=task["raman"],
                             box_t0_multiple=100.0, z_max_mm=task["z_max_mm"], n_t=n_t,
                             t_window_ps=task["t_window_s"] / pico, f_cut_f0=task["f_cut_f0"])
    if task.get("production_check"):
        n_out = int(task["n_out"])
        zs = params["L_dom_m"] * np.arange(1, n_out + 1)
    else:
        z_max = min(task["z_max_mm"], float(os.environ.get("PROD_REFS_SMOKE_ZMAX_MM", "1e9"))) * milli
        zs = z_grid(hi["delta_m"], z_max)
        params["L_dom_m"] = hi["delta_m"]
        n_out = zs.size
    T0 = float(params["T0_s"])
    I0 = float(params["I0_w_m2"])
    A0 = np.sqrt(I0) / np.cosh(params_T(params) / T0) + 0.0j
    with bd.diamond_host_patch(params["host"], f_R=float(params["f_R_raman"]),
                               tau_1=float(params["tau_1_s"]), tau_2=float(params["tau_2_s"]),
                               chi3=float(params["chi3_m2_v2"])):
        sol = ff.solve_fwd_field(params, A0, f_R=float(params["f_R_raman"]), n_passes=n_out,
                                 coupling="yee", f_cut_f0=task["f_cut_f0"], n_min_frac=0.05,
                                 dz_scale=20.0, k_mode="discrete",
                                 backward_locked=bool(task["backward_locked"]), bl_iters=2)
    E0 = float(params["E0_v_m"])
    T = params_T(params)
    dT = T[1] - T[0]
    reds = [pm.reduce_snapshot(pm.analytic_from_real(e) / E0, dT, T, w_off=0.0,
                               omega0=float(params["omega0_rad_s"]), t0=T0, w_zdw=hi["w_zdw"])
            for e in sol["pass_E"]]
    out = pm.stack_reductions(zs, reds)
    out["flux_rel"] = np.asarray(sol["pass_flux_rel"])
    if task.get("production_check"):
        from scipy.signal import hilbert

        n0 = float(params["n_f0"])
        out["check_envelope_peak_w_m2"] = np.asarray(
            [float(np.max(0.5 * c * epsilon_0 * n0 * np.abs(hilbert(e)) ** 2)) for e in sol["pass_E"]])
    meta = {"kind": "bfme" if task["backward_locked"] else "fme", "raman": task["raman"],
            "f_R": float(params["f_R_raman"]), "tau_2_s": float(params["tau_2_s"]),
            "n_t": n_t, "t_window_s": float(params["T_w_s"]), "f_cut_f0": task["f_cut_f0"],
            "h_m": float(sol["h_m"]), "steps_per_output": int(sol["steps_per_pass"])}
    return {"arrays": out, "meta": meta, "wall_s": time.perf_counter() - t_start}


def params_T(params: dict[str, Any]) -> np.ndarray:
    """Comoving time grid of the BFME window [s] (same as ``fwd_field.field_from_envelope``)."""
    n = int(params["N_T"])
    return (np.arange(n) - n // 2) * (float(params["T_w_s"]) / n)


def build_tasks(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """All GNLSE and BFME/FME reference tasks."""
    hosts = {dz: host_info(dz, cfg) for dz in HOSTS}
    dT_target = 4.0 * pico / 16384
    tasks: list[dict[str, Any]] = []
    for dz in HOSTS:
        for ram in ("melchert", "phonon_line"):
            for pre in ("standard", "maxwell_1d"):
                tasks.append({"name": f"gnlse_dz{dz}_{ram}_{pre}", "kind": "gnlse", "dz": dz,
                              "raman": ram, "prefactor": pre, "host": hosts[dz]})
    tasks.append({"name": "gnlse_dz25_none_standard", "kind": "gnlse", "dz": "25", "raman": "none",
                  "prefactor": "standard", "host": hosts["25"]})

    def bf(name, dz, ram, box, zmax, bl=True, fcut=2.75, t_w=None):
        tw = hosts[dz][box]["T_box_s"] if t_w is None else t_w
        n_t = int(2 * round(tw / dT_target / 2))
        tasks.append({"name": name, "kind": "bfme", "dz": dz, "raman": ram, "backward_locked": bl,
                      "f_cut_f0": fcut, "t_window_s": tw, "n_t": n_t, "z_max_mm": zmax,
                      "host": hosts[dz]})

    for dz in HOSTS:
        for ram in ("melchert", "phonon_line"):
            bf(f"bfme_dz{dz}_{ram}_box100", dz, ram, "100", 3.0)
            bf(f"bfme_dz{dz}_{ram}_box150", dz, ram, "150", 6.0)
    for ram in ("melchert", "phonon_line"):
        bf(f"fme_dz25_{ram}_box100", "25", ram, "100", 3.0, bl=False)
        bf(f"fme_dz25_{ram}_box150", "25", ram, "150", 6.0, bl=False)
        bf(f"bfme_dz25_{ram}_box100_fcut4", "25", ram, "100", 3.0, fcut=4.0)
        bf(f"bfme_dz25_{ram}_tw8ps", "25", ram, "100", 6.0, t_w=8.0 * pico)
    tasks.append({"name": "bfme_dz25_melchert_prodcheck", "kind": "bfme", "dz": "25", "raman": "melchert",
                  "backward_locked": True, "f_cut_f0": 2.2, "t_window_s": 4.0 * pico, "n_t": 16384,
                  "z_max_mm": 3.0, "production_check": True, "n_out": 4, "host": hosts["25"]})
    return tasks


def _run(task: dict[str, Any], out_dir: str) -> str:
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        res = run_gnlse(task) if task["kind"] == "gnlse" else run_bfme(task)
    except Exception as exc:  # report, do not hide
        import traceback

        Path(out_dir, task["name"] + ".err").write_text(traceback.format_exc())
        return f"{task['name']}: FAILED {exc!r}"
    np.savez_compressed(Path(out_dir, task["name"] + ".npz"), **res["arrays"])
    meta = {k: v for k, v in task.items() if k != "host"}
    meta.update(res["meta"])
    meta["wall_s"] = res["wall_s"]
    meta["host_info"] = task["host"]
    Path(out_dir, task["name"] + ".json").write_text(json.dumps(meta, indent=1, default=float))
    return f"{task['name']}: ok {res['wall_s']:.0f} s"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--config", default=str(_STUDY / "results" / "prod_refs_config.json"))
    ap.add_argument("--out", default=str(_STUDY / "batch_prod" / "refs"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", default="", help="comma-separated task names (default: all)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text())
    tasks = build_tasks(cfg)
    if args.only:
        keep = set(args.only.split(","))
        tasks = [t for t in tasks if t["name"] in keep]
    if args.list:
        for t in tasks:
            print(t["name"], {k: v for k, v in t.items() if k not in ("host", "name")})
        return
    Path(args.out).mkdir(parents=True, exist_ok=True)
    # longest first (GNLSE), then BFME
    tasks.sort(key=lambda t: (t["kind"] != "gnlse", -t.get("z_max_mm", 6.0)))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for msg in ex.map(_run, tasks, [args.out] * len(tasks)):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
