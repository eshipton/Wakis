# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Reduce the FIT probe traces (``data/fit_runs/<run>.npz`` from Cloud Batch) to spectra and soliton/DW tracks.

    python fit_analysis.py --run main [--raw DIR]     # writes data/fit/<run>_reduced.npz and data/fit/<run>.json

A probe at ring position ``z_j`` records ``E_x(z_j, t)``. The pump-frame window ``[t_c - 0.3 T, t_c + 0.7 T]``
(``T`` = ring transit time at the pump group velocity, ``t_c = d / v_g``) is the field that crosses the plane at
propagation distance ``d``: the same object as the GNLSE envelope ``A(d, t)`` on its periodic window ``T`` with the
pulse launched at ``-0.2 T`` (gnlse_studies.py). Spectral flux density ``n(omega) |E(omega)|^2`` (``n`` from the
grid's own discrete ``k_d``), normalised to the analytic input spectrum peak; power ``P0 |E_analytic / E0|^2``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c, femto, pi
from scipy.signal import hilbert

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_run as fr  # noqa: E402
import gnlse_studies as gs  # noqa: E402
import sc_model as sm  # noqa: E402

RAW = HERE / "data" / "fit_runs"
OUT = HERE / "data" / "fit"


def reduce_run(name: str, raw_dir: Path = RAW) -> dict:
    meta = json.loads((raw_dir / f"{name}.json").read_text())
    rec = np.load(raw_dir / f"{name}.npz")["probes"].astype(float)
    lay = fr.layout(name)
    host, dz, dt = meta["host"], meta["dz_m"], meta["dt_s"]
    dts = dt * meta["decimate"]
    T = lay["T"]
    nw = int(round(T / dts))
    t_rel = (np.arange(nw) - int(round(0.3 * T / dts))) * dts
    w = 2 * pi * np.fft.rfftfreq(nw, d=dts)
    k_d = sm.host_model.k_discrete(host, np.maximum(w, 1.0), dz, dt)
    n0 = sm.host_taylor(host, dz, dt)["n0"]
    n_rel = np.where(np.isfinite(k_d), k_d * c / np.maximum(w, 1.0) / n0, 0.0)
    e0 = meta["kerr"]["E0_V_m"]
    x_in = e0 / np.cosh(t_rel / (sm.T0_FS * femto)) * np.cos(sm.OMEGA0 * t_rel)
    s_in = np.abs(np.fft.rfft(x_in)) ** 2 * n_rel
    s_ref = s_in.max()
    zs = gs.probe_distances(lay)
    L, vg = lay["L"], lay["vg"]
    spec, powers, gated, spec_lam = [], [], [], []
    for d in zs:
        q = d / L * fr.N_PROBES
        j = int(round(q)) % fr.N_PROBES
        tc = d / vg
        n_0 = int(round((tc - 0.3 * T) / dts))
        x = rec[j, n_0:n_0 + nw]
        S = np.abs(np.fft.rfft(x)) ** 2 * n_rel
        sl = sm.spectrum_on_lam(w, S)
        spec.append(sm.to_db(sl, sm.spectrum_on_lam(w, s_in).max()))
        spec_lam.append(sl)
        env = np.abs(hilbert(x))
        powers.append(sm.P0_W * (env / e0) ** 2)

        def gf(gate, x=x):
            return w, np.abs(np.fft.rfft(x * gate)) ** 2 * n_rel

        gated.append(gf)
    rows = sm.track_rows(zs, t_rel, powers, gated, spec_lam)
    above = spec[0] > -40.0
    max_db_change = float(np.max(np.abs(spec[-1] - spec[0])[above]))
    OUT.mkdir(parents=True, exist_ok=True)
    # decimate the power traces to the GNLSE grid spacing for plotting
    t_g = (np.arange(2**12) - 2**11) * (T / 2**12) + 0.2 * T
    pw = np.array([np.interp(t_g, t_rel, p) for p in powers], dtype=np.float32)
    np.savez_compressed(OUT / f"{name}_reduced.npz", z_m=np.array(zs), spec_dB=np.array(spec, dtype=np.float32),
                        power_W=pw, t_s=t_g)
    sm.slim_npz(OUT / f"{name}_reduced.npz")
    res = {"name": name, "z_m": zs, "track": rows, "energy_per_pass": meta["energy_per_pass"],
           "max_abs_E_over_E0": meta["max_abs_E_over_E0"], "finite": meta["finite"], "wall_s": meta["wall_s"],
           "us_per_cell_step": meta["us_per_cell_step"], "nz": meta["nz"], "steps": meta["steps"],
           "dz_m": dz, "dt_s": dt, "kerr": meta["kerr"], "launch": meta["launch"],
           "input_spec_ref": float(s_ref), "max_abs_dB_change_first_last_above_m40": max_db_change,
           "window_s": T}
    (OUT / f"{name}.json").write_text(json.dumps(gs._jsonable(res)) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--raw", default=str(RAW))
    a = ap.parse_args(argv)
    for n in a.run:
        r = reduce_run(n, Path(a.raw))
        print(n, len(r["z_m"]), "samples")


if __name__ == "__main__":
    main()
