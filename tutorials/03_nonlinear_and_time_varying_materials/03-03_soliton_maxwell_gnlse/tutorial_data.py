"""Data layout of Tutorial 3.3: study links, slim committed files, and the full originals on GCS.

The repository keeps only what the tutorial figures, tables and tests read. Three mechanisms keep this
reproducible:

1. **Study links** (``data/links.json``). Files that the studies ``studies/nonlinear-periodic-soliton`` and
   ``studies/diamond-effective-host`` already commit are not committed a second time under ``data/``.
   ``link_study_data()`` copies them from the study folders into ``data/`` (git-ignored, see
   ``data/.gitignore``). ``soliton_maxwell_gnlse.py``, ``make_figures.py`` and the tests call it first.
2. **Slim files**. Large Batch outputs are committed in reduced form (``slim`` below): the evolution maps
   keep only the arrays that Figures 06-08 read (the time traces of Figure 08 at every 8th Maxwell and
   every 16th GNLSE sample, float32, each Maxwell row anchored at its peak sample); the equivalence runs
   ``perf/eq_*.json`` keep scalars and the max-abs differences against their base run instead of the field
   arrays; the batch summaries drop top-level copies of the reference case and arrays longer than 64
   samples. Every slim file carries a ``_slim`` / ``slim_info`` note.
3. **Full originals** of every file committed at the Tutorial 3.3 merge (commit ``b3b0c6f0``: this
   tutorial folder and both study folders, 268 files, 56 MB, with ``SHA256SUMS``) are in
   ``gs://cloud-code-511302-autoresearch/data/tut33/b3b0c6f0/`` under their repository paths. This includes
   the GNLSE launch outputs ``studies/nonlinear-periodic-soliton/mapping_check/gnl_out/gnl_*.npz`` that
   ``mapping_check/fwd_field_check.py`` reads and that are no longer committed.

Usage::

    python tutorial_data.py link                      # copy the study-linked files into data/
    python tutorial_data.py fetch --dest FULL         # download the full originals into FULL/<repo path>
    python tutorial_data.py fetch --dest FULL --only studies/nonlinear-periodic-soliton/mapping_check/gnl_out
    python tutorial_data.py slim --full FULL          # rewrite the slim files in data/ from the originals

``fetch --dest <repo root>`` restores the originals in place (e.g. ``gnl_out/*.npz`` for
``fwd_field_check.py``); do not commit the restored files. The figure code reads both the slim and the full
formats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA_DIR = HERE / "data"
TUT_REL = HERE.relative_to(REPO).as_posix()
GCS_FULL = "gs://cloud-code-511302-autoresearch/data/tut33/b3b0c6f0"

# Slim rules ---------------------------------------------------------------------------------------
EVO_DROP_SUFFIXES = ("__pass_t_rel_s", "__pass_intensity_w_m2", "__T_s")
EVO_TIME_FILE = "evolution_N3_T60.npz"  # Figure 08 reads its M1 and Gmap_mx time traces
EVO_STRIDE_MAXWELL = 8  # 0.075 fs -> 0.60 fs sample spacing
EVO_STRIDE_GNLSE = 16  # 0.044 fs -> 0.70 fs sample spacing
BATCH_SUMMARIES = (
    "nlfast60_summary.json",
    "nlg15bx_summary.json",
    "nlg30abx_summary.json",
    "nlv2c30_summary.json",
)
BATCH_MAX_LIST = 64


def link_study_data(data_dir: Path = DATA_DIR, quiet: bool = True) -> int:
    """Copy the study files listed in ``data_dir/links.json`` into ``data_dir``.

    Parameters
    ----------
    data_dir : Path
        Tutorial data directory holding ``links.json``.
    quiet : bool
        Suppress the summary line.

    Returns
    -------
    int
        Number of files copied (files already identical are skipped).
    """
    manifest = Path(data_dir) / "links.json"
    if not manifest.exists():
        return 0
    links = json.loads(manifest.read_text(encoding="utf-8"))["links"]
    n_copied = 0
    for rel, src_rel in links.items():
        src = REPO / src_rel
        dst = Path(data_dir) / rel
        if not src.exists():
            raise FileNotFoundError(f"study file {src_rel} (linked as data/{rel}) is missing")
        if dst.exists() and dst.read_bytes() == src.read_bytes():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        n_copied += 1
    if not quiet:
        print(f"linked {len(links)} study files into {data_dir} ({n_copied} copied)")
    return n_copied


def fetch(dest: Path, only: list[str] | None = None) -> None:
    """Download the full originals from ``GCS_FULL`` into ``dest/<repo path>`` with ``gcloud storage``.

    Parameters
    ----------
    dest : Path
        Destination root (a scratch folder, or the repository root to restore in place).
    only : list of str, optional
        Repository-relative path prefixes to fetch; default fetches everything.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    sums = subprocess.run(
        ["gcloud", "storage", "cat", f"{GCS_FULL}/SHA256SUMS"], check=True, capture_output=True, text=True
    ).stdout
    wanted = {}
    for line in sums.splitlines():
        digest, rel = line.split(maxsplit=1)
        if not only or any(rel.startswith(p.rstrip("/")) for p in only):
            wanted[rel] = digest
    for rel, digest in sorted(wanted.items()):
        out = dest / rel
        if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == digest:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcloud", "storage", "cp", f"{GCS_FULL}/{rel}", str(out), "--quiet"], check=True)
        got = hashlib.sha256(out.read_bytes()).hexdigest()
        if got != digest:
            raise RuntimeError(f"checksum mismatch for {rel}")
    print(f"fetched {len(wanted)} files into {dest}")


def _write_json(path: Path, obj: Any) -> None:
    """Write ``obj`` as indented JSON with a trailing newline."""
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def slim_evolution(src: Path, dst: Path) -> None:
    """Write the slim evolution map ``dst`` from the full ``run_evolution.py`` output ``src``."""
    with np.load(src) as full:
        arrays = {k: np.asarray(full[k]) for k in full.files}
    out = {k: v for k, v in arrays.items() if not k.endswith(EVO_DROP_SUFFIXES)}
    info = {"source": f"{GCS_FULL}/{TUT_REL}/data/evolution/{src.name}"}
    if src.name == EVO_TIME_FILE:
        inten = arrays["M1__pass_intensity_w_m2"]
        t_rel = arrays["M1__pass_t_rel_s"]
        offs = [int(np.argmax(row)) % EVO_STRIDE_MAXWELL for row in inten]
        n_keep = min(len(range(o, inten.shape[1], EVO_STRIDE_MAXWELL)) for o in offs)
        sl = [slice(o, o + EVO_STRIDE_MAXWELL * n_keep, EVO_STRIDE_MAXWELL) for o in offs]
        out["M1__pass_intensity_w_m2"] = np.array([r[s] for r, s in zip(inten, sl)], dtype=np.float32)
        out["M1__pass_t_rel_s"] = np.array([r[s] for r, s in zip(t_rel, sl)], dtype=np.float32)
        g_int = arrays["Gmap_mx__pass_intensity_w_m2"]
        g_off = int(np.argmax(g_int[-1])) % EVO_STRIDE_GNLSE
        out["Gmap_mx__pass_intensity_w_m2"] = g_int[:, g_off::EVO_STRIDE_GNLSE].astype(np.float32)
        out["Gmap_mx__T_s"] = arrays["Gmap_mx__T_s"][g_off::EVO_STRIDE_GNLSE].astype(np.float32)
        info["time_traces"] = (
            f"M1 every {EVO_STRIDE_MAXWELL}th sample (row-wise peak-anchored), Gmap_mx every "
            f"{EVO_STRIDE_GNLSE}th sample (anchored at the final-pass peak), float32"
        )
    info["dropped"] = sorted(set(arrays) - set(out))
    out["slim_info"] = np.array(json.dumps(info))
    np.savez_compressed(dst, **out)


def slim_perf(full_perf: Path, dst_perf: Path) -> None:
    """Replace the field arrays of ``eq_*.json`` by their max-abs values and differences to the base run."""
    full = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(full_perf.glob("eq_*.json"))}
    for stem, rec in full.items():
        base_stem = f"eq_nz{rec['Nz']}_base"
        base = full[base_stem]
        out = {k: v for k, v in rec.items() if k not in ("probe", "final_ex")}
        for key in ("probe", "final_ex"):
            arr = np.asarray(rec[key], dtype=float)
            ref = np.asarray(base[key], dtype=float)
            out[f"{key}_len"] = int(arr.size)
            out[f"{key}_max_abs_v_m"] = float(np.max(np.abs(arr)))
            out[f"{key}_max_abs_diff_vs_base_v_m"] = float(np.max(np.abs(arr - ref)))
        out["base_run"] = base_stem
        out["_slim"] = (
            "probe/final_ex arrays replaced by max-abs values and differences to base_run; full arrays in "
            f"{GCS_FULL}/{TUT_REL}/data/perf/{stem}.json"
        )
        _write_json(dst_perf / f"{stem}.json", out)


def _drop_long_lists(obj: Any, path: str, dropped: list[str]) -> Any:
    """Return ``obj`` without lists longer than ``BATCH_MAX_LIST``; record their paths in ``dropped``."""
    if isinstance(obj, dict):
        kept = {}
        for k, v in obj.items():
            if isinstance(v, list) and len(v) > BATCH_MAX_LIST:
                dropped.append(f"{path}/{k}")
            else:
                kept[k] = _drop_long_lists(v, f"{path}/{k}", dropped)
        return kept
    if isinstance(obj, list):
        return [_drop_long_lists(v, f"{path}[]", dropped) for v in obj]
    return obj


def slim_batch_summary(src: Path, dst: Path) -> None:
    """Drop top-level copies of the reference case and long arrays from a batch summary."""
    rec = json.loads(src.read_text(encoding="utf-8"))
    ref = rec["cases"][rec["reference_case_id"]]
    top_copies = [k for k in list(rec) if k in ref and rec[k] == ref[k]]
    for k in top_copies:
        del rec[k]
    dropped: list[str] = []
    rec = _drop_long_lists(rec, "", dropped)
    rec["_slim"] = {
        "source": f"{GCS_FULL}/{TUT_REL}/data/batch/{src.name}",
        "dropped_top_level_copies_of_reference_case": top_copies,
        "dropped_lists_longer_than": BATCH_MAX_LIST,
        "dropped": sorted(set(dropped)),
    }
    _write_json(dst, rec)


def slim(full_root: Path, data_dir: Path = DATA_DIR) -> None:
    """Rewrite every slim file in ``data_dir`` from the full originals under ``full_root/<repo path>``."""
    full_data = Path(full_root) / TUT_REL / "data"
    for src in sorted((full_data / "evolution").glob("*.npz")):
        slim_evolution(src, data_dir / "evolution" / src.name)
    slim_perf(full_data / "perf", data_dir / "perf")
    for name in BATCH_SUMMARIES:
        slim_batch_summary(full_data / "batch" / name, data_dir / "batch" / name)
    print(f"slim files written to {data_dir}")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (``link``, ``fetch``, ``slim``)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("link", help="copy the study-linked files into data/")
    p_fetch = sub.add_parser("fetch", help="download the full originals from GCS")
    p_fetch.add_argument("--dest", type=Path, required=True, help="destination root (files land at DEST/<repo path>)")
    p_fetch.add_argument("--only", nargs="*", default=None, help="repository-relative path prefixes")
    p_slim = sub.add_parser("slim", help="rewrite the slim data files from the full originals")
    p_slim.add_argument("--full", type=Path, required=True, help="root given to fetch --dest")
    args = ap.parse_args(argv)
    if args.cmd == "link":
        link_study_data(quiet=False)
    elif args.cmd == "fetch":
        fetch(args.dest, args.only)
    else:
        slim(args.full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
