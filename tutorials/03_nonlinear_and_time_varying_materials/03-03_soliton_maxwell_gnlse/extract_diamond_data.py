"""Reduce the diamond production runs to the small file ``data/diamond/prod_reduced.npz``.

Tutorial 3.3 does not rerun the expensive Maxwell runs. The raw Maxwell probe traces (Batch job
``dh-mxprod``, ~60 MB) and the GNLSE/FME/BFME reference reductions (Batch job ``dh-mxrefs``, ~70 MB) live in
``gs://cloud-code-511302-autoresearch/runs/{dh-mxprod,dh-mxrefs}``. To regenerate the npz:

    mkdir -p RAW && cd RAW
    gcloud storage cp gs://cloud-code-511302-autoresearch/runs/dh-mxprod/out.tgz prod.tgz
    gcloud storage cp gs://cloud-code-511302-autoresearch/runs/dh-mxrefs/out.tgz refs.tgz
    tar xzf prod.tgz && tar xzf refs.tgz && cd -
    python extract_diamond_data.py --batch-dir RAW/studies/diamond-effective-host/batch_prod

``BATCH`` must contain ``maxwell_prod/`` and ``refs/`` exactly as written by
``studies/diamond-effective-host/production_maxwell.sh`` and ``prod_refs.py``. The Maxwell probe windows are
reduced with ``studies/diamond-effective-host/analyze_prod.reduce_maxwell`` (the same ``prod_metrics``
reduction as the references), so the npz numbers equal those in ``data/diamond/prod_comparison_metrics.json``.

Contents (25 nm host, Melchert Raman variant): per-distance trajectories (z, peak power, soliton centre,
dispersive-wave peak) of the Maxwell runs (box 100 t0 and 150 t0) and of the references, plus the spectrum
and the comoving power trace at the box-150 probe nearest 3 mm.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STUDY = REPO / "studies" / "diamond-effective-host"
OUT = HERE / "data" / "diamond" / "prod_reduced.npz"

REFS = (
    "gnlse_dz25_melchert_standard",
    "gnlse_dz25_melchert_maxwell_1d",
    "fme_dz25_melchert_box100",
    "fme_dz25_melchert_box150",
    "bfme_dz25_melchert_box100",
    "bfme_dz25_melchert_box150",
    "bfme_dz25_melchert_box100_fcut4",
)
TRAJ_KEYS = ("z_m", "P_peak", "omega_c_rad_s", "dw_peak_rad_s")


def main(argv: list[str] | None = None) -> int:
    """Write ``prod_reduced.npz`` from a local copy of the Batch outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--batch-dir", type=Path, required=True, help="folder with maxwell_prod/ and refs/")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(STUDY))
    sys.path.insert(0, str(REPO))
    import analyze_prod as ap_mod  # noqa: PLC0415

    ap_mod.MX_DIR = args.batch_dir / "maxwell_prod"
    ap_mod.REF_DIR = args.batch_dir / "refs"
    host = ap_mod.load_host("25")

    out: dict[str, np.ndarray] = {}
    for zt in ("z3", "z6"):
        st = ap_mod.reduce_maxwell("25", "melchert", zt, host)["red"]
        for k in TRAJ_KEYS:
            out[f"maxwell_{zt}__{k}"] = np.asarray(st[k], dtype=float)
        if zt == "z6":
            i3 = int(np.argmin(np.abs(st["z_m"] - 3.0e-3)))
            z3 = float(st["z_m"][i3])
            out["snap_z_m"] = np.asarray(z3)
            out["omega_bin_edges_rad_s"] = np.asarray(st["omega_bin_edges_rad_s"], dtype=float)
            out["tau_bin_edges_s"] = np.asarray(st["tau_bin_edges_s"], dtype=float)
            out["maxwell_z6__esd_snap"] = np.asarray(st["esd_binned"][i3], dtype=float)
            out["maxwell_z6__p_tau_snap"] = np.asarray(st["p_tau_binned"][i3], dtype=float)

    for name in REFS:
        ref = ap_mod.load_ref(name)
        if ref is None:
            raise FileNotFoundError(f"reference {name} missing in {ap_mod.REF_DIR}")
        ref["meta"]["name"] = name
        for k in TRAJ_KEYS:
            out[f"{name}__{k}"] = np.asarray(ref[k], dtype=float)
        if name in ("gnlse_dz25_melchert_maxwell_1d", "bfme_dz25_melchert_box150"):
            out[f"{name}__esd_snap"] = np.asarray(ap_mod.at_z(ref, z3, "esd_binned"), dtype=float)
            out[f"{name}__p_tau_snap"] = np.asarray(ap_mod.at_z(ref, z3, "p_tau_binned"), dtype=float)
            out[f"{name}__tau_bin_edges_s"] = np.asarray(ref["tau_bin_edges_s"], dtype=float)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e3:.0f} kB, {len(out)} arrays)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
