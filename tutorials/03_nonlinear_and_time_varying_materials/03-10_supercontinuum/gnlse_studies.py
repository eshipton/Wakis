# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial 3.10 GNLSE studies (Cloud Batch; one process per core, every task independent).

    python gnlse_studies.py --task bench|bench_conv|mutations|hostrefs|coherence|all [--workers N]

Writes reduced results to ``data/gnlse/`` (JSON metrics, small npz maps):

* ``bench``: the PCF benchmark (Taylor D to beta_10, standard self-steepening, 7 ps / 2^13, dz = 10 um) to 15 cm,
  evolution maps, spectra at 1, 2, 3, 5, 10, 14, 15 cm and the strongest-soliton track every 0.5 mm.
* ``bench_conv``: the same with dz / 2 and with 2^14 points (dT / 2) for the convergence check.
* ``mutations``: gamma = 0, f_R = 0, odd-order beta_n flipped (beta_3 sign flip, D(Omega) -> D(-Omega)).
* ``hostrefs``: GNLSE on each FIT host's *discrete* dispersion (``build_D('host')``), 1D Maxwell self-steepening
  (``build_p('maxwell_1d')``), periodic window = ring transit time, snapshots at every FIT probe distance; plus the
  wrong-grid-model control (continuous relation of the dz18 host), standard shock and f_R = 0.
* ``coherence``: 200 one-photon-per-mode seeds for t0 = 28.4, 56.7, 85.0 fs at 10 cm; |g12(lambda)| and <|g12|>.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.constants import femto, pi  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sc_model as sm  # noqa: E402

OUT = HERE / "data" / "gnlse"
N_SEEDS = 200
TRACK_DZ_M = 0.5e-3


def _gnlse_gated(t, A):
    def f(gate):
        Aw = np.fft.ifft(A * gate)
        Om = 2 * pi * np.fft.fftfreq(len(t), d=t[1] - t[0])
        return sm.OMEGA0 + Om, np.abs(Aw) ** 2
    return f


def track(t, Omega, snaps):
    """Soliton/DW track at every GNLSE snapshot (dict z -> {'At','Aw'}); logic in ``sc_model.track_rows``."""
    zs = sorted(snaps)
    return sm.track_rows(zs, t, [np.abs(snaps[z]["At"]) ** 2 for z in zs],
                         [_gnlse_gated(t, snaps[z]["At"]) for z in zs],
                         [sm.spectrum_on_lam(sm.OMEGA0 + Omega, np.abs(snaps[z]["Aw"]) ** 2) for z in zs])


def _bench(kind):
    dz, n_t = 10e-6, 2**13
    if kind == "bench_dz2":
        dz = 5e-6
    if kind == "bench_nt2":
        n_t = 2**14
    zs = sorted(set(np.round(np.arange(TRACK_DZ_M, sm.BENCH_Z_M + 1e-9, TRACK_DZ_M), 6).tolist()
                    + [0.01, 0.02, 0.03, 0.05, 0.10, 0.14, 0.15]))
    t0 = time.time()
    t, Om, o = sm.run_gnlse(sm.d_taylor, z_max=sm.BENCH_Z_M, dz=dz, n_t=n_t, z_snap=zs)
    snaps = o["snapshots"]
    rows = track(t, Om, snaps)
    s0 = np.abs(np.fft.ifft(np.sqrt(sm.P0_W) / np.cosh(t / (sm.T0_FS * femto)))) ** 2
    spectra = {f"{z:.3f}": sm.to_db(sm.spectrum_on_lam(sm.OMEGA0 + Om, np.abs(snaps[z]["Aw"]) ** 2), s0.max())
               for z in (0.01, 0.02, 0.03, 0.05, 0.10, 0.14, 0.15)}
    res = {"kind": kind, "dz_m": dz, "n_t": n_t, "window_s": 7e-12, "wall_s": time.time() - t0,
           "z_fiss_m": float(o["z_fiss"]), "C_ph_max_rel_drift": float(o["C_ph_max_rel_drift"]),
           "track": rows, "spectra_dB": {k: v.tolist() for k, v in spectra.items()}}
    if kind == "bench":
        np.savez_compressed(OUT / "bench_maps.npz", z_mm=o["trace_z_mm"], omega_rad_fs=o["trace_Omega_rad_fs"],
                            spec_dB=o["trace_spectra_dB"].astype(np.float32), t_ps=o["trace_t_ps"],
                            power_W=o["trace_intensity_W"].astype(np.float32))
        zz = sorted(snaps)
        np.savez_compressed(OUT / "bench_spectra.npz", z_m=np.array(zz), spec_dB=np.array(
            [sm.to_db(sm.spectrum_on_lam(sm.OMEGA0 + Om, np.abs(snaps[z]["Aw"]) ** 2), s0.max()) for z in zz],
            dtype=np.float32))
    return res


N1_T0_FS = 10.0  # clean phase-matching test: fundamental soliton, 10 fs, at the pump wavelength
N1_Z_M = 0.02


def dw_peak_omega(Om, S, om_lo, om_hi):
    """
    Detuning [rad/s] of the highest *interior local maximum* of ``S`` with ``om_lo <= Omega <= om_hi`` (the
    monotonic tail of the soliton spectrum has none; NaN if there is no local maximum).
    """
    order = np.argsort(Om)
    w, v = Om[order], S[order]
    best, val = float("nan"), -np.inf
    for i in np.flatnonzero((w >= om_lo) & (w <= om_hi)):
        if 0 < i < len(v) - 1 and v[i] >= v[i - 1] and v[i] > v[i + 1] and v[i] > val:
            best, val = float(w[i]), v[i]
    return best


def _mutation(kind):
    """
    PCF GNLSE variants to 5 cm: ``base``, ``gamma0``, ``raman0``, ``b3flip`` (odd beta_n flipped), ``b3flip_raman0``;
    and the clean phase-matching set ``n1`` / ``n1_b3flip`` (+ ``_noshock``): an N = 1 soliton of 10 fs at 835 nm
    without Raman, 2 cm, whose DW is isolated and whose phase matching uses the launch parameters. Without
    self-steepening the GNLSE is symmetric under D(Omega) -> D(-Omega) with t -> -t, so ``n1_b3flip_noshock`` must
    mirror ``n1_noshock`` exactly.
    """
    b = sm.betas_si().copy()
    gamma, f_r, t0, p0, zmax = sm.GAMMA_W_M, sm.F_R, sm.T0_FS * femto, sm.P0_W, 0.05
    if kind == "gamma0":
        gamma = 0.0
    if kind in ("raman0", "b3flip_raman0") or kind.startswith("n1"):
        f_r = 0.0
    if "b3flip" in kind:
        b[1::2] *= -1.0  # odd orders beta_3, beta_5, ... flipped: D(Omega) -> D(-Omega)
    if kind.startswith("n1"):
        t0 = N1_T0_FS * femto
        p0 = abs(b[0]) / (sm.GAMMA_W_M * t0**2)
        zmax = N1_Z_M
    zs = sorted(np.round(np.arange(TRACK_DZ_M, zmax + 1e-9, TRACK_DZ_M), 6).tolist())
    shock = "none" if kind.endswith("noshock") else "standard"
    t, Om, o = sm.run_gnlse(lambda W: sm.d_taylor(W, b), t0_s=t0, p0_w=p0, gamma=gamma, f_r=f_r, z_max=zmax,
                            z_snap=zs, p=shock)
    rows = track(t, Om, o["snapshots"])
    a_in = np.sqrt(p0) / np.cosh(t / t0)
    s0 = np.abs(np.fft.ifft(a_in)) ** 2
    s_end = np.abs(o["snapshots"][zs[-1]]["Aw"]) ** 2
    sl = sm.spectrum_on_lam(sm.OMEGA0 + Om, s_end)
    sl0 = sm.spectrum_on_lam(sm.OMEGA0 + Om, s0)
    om_zdw = float(sm.omega_of_lam(sm.zdw_nm(sm.d2_taylor, 450, 1400)[0]))
    out = {"kind": kind, "track": rows, "spec_end_dB": sm.to_db(sl, s0.max()).tolist(),
           "spec_in_dB": sm.to_db(sl0, s0.max()).tolist(), "z_end_m": zs[-1], "t0_s": t0, "P0_W": p0,
           "f_R": f_r, "gamma": gamma, "shock": shock}
    # DW beyond the ZDW (blue) and beyond its mirror (red), on the detuning axis (independent of LAM_GRID_NM)
    out["dw_peak_blue_Omega"] = dw_peak_omega(Om, s_end, 1.2 * om_zdw, 0.9 * sm.OMEGA0)
    out["dw_peak_red_Omega"] = dw_peak_omega(Om, s_end, -0.6 * sm.OMEGA0, -1.2 * om_zdw)
    sel_b = (Om >= 1.2 * om_zdw) & (Om <= 0.9 * sm.OMEGA0)
    sel_r = (Om >= -0.6 * sm.OMEGA0) & (Om <= -1.2 * om_zdw)
    out["energy_frac_blue"] = float(s_end[sel_b].sum() / s_end.sum())
    out["energy_frac_red"] = float(s_end[sel_r].sum() / s_end.sum())
    return out


def _host_ref(kind):
    import fit_run as fr  # noqa: PLC0415
    import gnlse_diamond as gd  # noqa: PLC0415

    if kind.endswith("_short"):  # convergence set: reference for the FIT run of the same name
        run_name = kind
        grid = fr.RUNS[kind]["grid"]
    else:
        grid = {"dz18": "dz18", "dz12": "dz12", "dz9": "dz9", "dt_half": "dz18_dt2", "dz18_cont": "dz18",
                "dz18_stdshock": "dz18", "dz18_raman0": "dz18"}[kind]
        run_name = {"dz18": "main", "dz12": "dz12", "dz9": "dz9", "dt_half": "dt_half"}.get(kind, "main")
    lay = fr.layout(run_name)
    hd = json.loads(fr.host_path(grid).read_text())
    dz_g, dt_g = hd["grid"]["dz_m"], hd["grid"]["dt_s"]
    n_t = 2**12
    t, dT = sm.time_grid(n_t, lay["T"])
    Om = 2 * pi * np.fft.fftfreq(n_t, d=dT)
    D, mask = gd.build_D("host", sm.OMEGA0, Om, host=hd["host"], dz=dz_g, dt=dt_g)
    if kind == "dz18_cont":
        k = sm.host_model.k_continuous(hd["host"], sm.OMEGA0 + Om)
        tc = sm.host_taylor(hd["host"], dz_g, dt_g, discrete=False)
        Dc = np.where(np.isfinite(k), k - tc["beta0"] - tc["beta1"] * Om, 0.0)
        D = Dc + 1j * np.imag(D)
    p = gd.build_p("standard" if kind == "dz18_stdshock" else "maxwell_1d", sm.OMEGA0, Om, host=hd["host"],
                   dz=dz_g, dt=dt_g, valid_mask=mask)
    f_r = 0.0 if kind == "dz18_raman0" else sm.F_R
    zs = probe_distances(lay)
    t_shift = -0.2 * lay["T"]
    tt, Om2, o = sm.run_gnlse(D, z_max=lay["steps"] * lay["dt"] * lay["vg"], dz=5e-6, n_t=n_t,
                              window_s=lay["T"], p=p, f_r=f_r, z_snap=zs, t_shift_s=t_shift)
    snaps = o["snapshots"]
    s0 = np.abs(np.fft.ifft(np.sqrt(sm.P0_W) / np.cosh((tt - t_shift) / (sm.T0_FS * femto)))) ** 2
    rows = track(tt, Om2, snaps)
    spec = np.array([sm.to_db(sm.spectrum_on_lam(sm.OMEGA0 + Om2, np.abs(snaps[z]["Aw"]) ** 2), s0.max())
                     for z in sorted(snaps)], dtype=np.float32)
    pw = np.array([np.abs(snaps[z]["At"]) ** 2 for z in sorted(snaps)], dtype=np.float32)
    np.savez_compressed(OUT / f"hostref_{kind}.npz", z_m=np.array(sorted(snaps)), spec_dB=spec, power_W=pw,
                        t_s=tt - t_shift)
    sm.slim_npz(OUT / f"hostref_{kind}.npz")
    return {"kind": kind, "grid": grid, "track": rows, "z_fiss_m": float(o["z_fiss"]),
            "C_ph_max_rel_drift": float(o["C_ph_max_rel_drift"])}


def probe_distances(lay: dict) -> list[float]:
    """Propagation distances [m] at which the FIT probes see a complete analysis window (see fit_analysis.py)."""
    import fit_run as fr  # noqa: PLC0415

    L, T = lay["L"], lay["T"]
    t_end = lay["steps"] * lay["dt"]
    out = []
    p = 0
    while True:
        for j in range(fr.N_PROBES):
            d = (j / fr.N_PROBES + p) * L
            tc = d / lay["vg"]
            if tc - 0.3 * T >= 0 and tc + 0.7 * T <= t_end:
                out.append(round(d, 9))
        p += 1
        if p * L / lay["vg"] > t_end:
            break
    return sorted(out)


def _coherence(args):
    t0_fs, seed = args
    t, Om, o = sm.run_gnlse(sm.d_taylor, t0_s=t0_fs * femto, z_max=sm.COHERENCE_Z_M, noise_seed=seed,
                            z_snap=(sm.COHERENCE_Z_M,))
    return t0_fs, seed, o["snapshots"][sm.COHERENCE_Z_M]["Aw"].astype(np.complex128)


def coherence(workers):
    jobs = [(t0, 1000 * i + s) for i, t0 in enumerate(sm.COHERENCE_T0_FS) for s in range(N_SEEDS)]
    with Pool(workers) as pool:
        res = pool.map(_coherence, jobs, chunksize=1)
    t, dT = sm.time_grid()
    Om = 2 * pi * np.fft.fftfreq(len(t), d=dT)
    out = {}
    for t0 in sm.COHERENCE_T0_FS:
        A = np.array([r[2] for r in res if r[0] == t0])
        g = sm.g12(A)
        S = np.mean(np.abs(A) ** 2, axis=0)
        lam_mask = (sm.OMEGA0 + Om) > 0
        lam_g = sm.spectrum_on_lam(sm.OMEGA0 + Om, g)
        lam_s = sm.spectrum_on_lam(sm.OMEGA0 + Om, S)
        sdb = sm.to_db(lam_s, lam_s.max())
        band = sdb > -20.0
        out[f"{t0:.1f}"] = {
            "n_seeds": int(A.shape[0]), "g12_lam": lam_g.tolist(), "mean_spec_dB": sdb.tolist(),
            "g12_mean_weighted": sm.weighted_coherence(g, S, lam_mask),
            "g12_mean_in_minus20dB_band": float(np.mean(lam_g[band])),
            "N": sm.soliton_numbers(t0_s=t0 * femto)["N"],
        }
        # split-ensemble check: the two halves must agree (sampling error of <|g12|>)
        h1, h2 = sm.g12(A[: len(A) // 2]), sm.g12(A[len(A) // 2:])
        out[f"{t0:.1f}"]["g12_mean_halves"] = [sm.weighted_coherence(h1, S, lam_mask),
                                               sm.weighted_coherence(h2, S, lam_mask)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    if k_want("bench", a.task):
        tasks += [("bench", _bench, "bench")]
    if k_want("bench_conv", a.task):
        tasks += [("bench_dz2", _bench, "bench_dz2"), ("bench_nt2", _bench, "bench_nt2")]
    if k_want("mutations", a.task):
        tasks += [(f"mut_{k}", _mutation, k) for k in
                  ("base", "gamma0", "raman0", "b3flip", "b3flip_raman0", "n1", "n1_b3flip", "n1_noshock",
                   "n1_b3flip_noshock")]
    if k_want("hostrefs", a.task):
        tasks += [(f"hostref_{k}", _host_ref, k) for k in
                  ("dz18", "dz12", "dz9", "dt_half", "dz18_cont", "dz18_stdshock", "dz18_raman0",
                   "dz18_short", "dz12_short", "dz9_short", "dt_half_short")]
    if k_want("hostrefs_short", a.task):
        tasks += [(f"hostref_{k}", _host_ref, k) for k in ("dz18_short", "dz12_short", "dz9_short", "dt_half_short")]
    if tasks:
        with Pool(min(a.workers, len(tasks))) as pool:
            res = pool.starmap(_call, [(f, k) for _, f, k in tasks])
        for (name, _, _), r in zip(tasks, res):
            (OUT / f"{name}.json").write_text(json.dumps(r) + "\n")
            print(name, "done", flush=True)
    if k_want("coherence", a.task):
        (OUT / "coherence.json").write_text(json.dumps(coherence(a.workers)) + "\n")
        print("coherence done", flush=True)


def k_want(name, task):
    """True if ``name`` is in the comma-separated ``task`` list (or task is 'all')."""
    return task == "all" or name in task.split(",")


def _call(f, k):
    return _jsonable(f(k))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


if __name__ == "__main__":
    main()
