"""GNLSE variants for the Maxwell->GNLSE parameter mapping test (fast specs, one process per run)."""

import json, sys, os
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import run_periodic_soliton as r

SPECS = {
    "box_t0_multiple": 23.0,
    "dx_transverse_m": 1.0e-6,
    "Nx": 1,
    "Ny": 1,
    "nl_ex_edges_only": True,
}
FR = 0.18
FEFF = 2 * FR / (3 - FR)
VARIANTS = {  # name: (f_R, gamma scale, prefactor)
    "G0": (0.0, 1.0, "shock"),
    "Gmap": (FEFF, 1 - FR / 3, "shock"),
    "G0_mx": (0.0, 1.0, "maxwell_1d"),
    "Gmap_mx": (FEFF, 1 - FR / 3, "maxwell_1d"),
}


def job(args):
    t0, name = args
    f_r, gs, pref = VARIANTS[name]
    p = r.compute_derived_parameters({**SPECS, "T0_s": t0 * 1e-15})
    res = r.solve_gnlse(
        p,
        f_R=f_r,
        gamma_override=gs * p["gamma_w_m"],
        nonlinear_prefactor=pref,
        record_every_step=False,
    )
    return t0, name, res["pass_df_thz"], res["wall_time_s"]


if __name__ == "__main__":
    tasks = [(t, n) for t in (15.0, 30.0, 60.0) for n in VARIANTS]
    with Pool(len(tasks)) as pool:
        out = {}
        for t0, name, df, wt in pool.imap_unordered(job, tasks):
            out.setdefault(f"T0_{t0:g}fs", {})[name] = df
            print(f"T0={t0:g} {name}: final {df[-1]:+.5f} THz ({wt:.0f} s)", flush=True)
    os.makedirs("mapping_out", exist_ok=True)
    json.dump(
        {
            "f_R": FR,
            "f_R_eff": FEFF,
            "gamma_scale": 1 - FR / 3,
            "variants": {k: list(v[1:]) + [v[0]] for k, v in VARIANTS.items()},
            "pass_df_thz": out,
        },
        open("mapping_out/mapping_check.json", "w"),
        indent=1,
    )
