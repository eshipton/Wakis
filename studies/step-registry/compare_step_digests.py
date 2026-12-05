"""
Compare two step-digest directories produced by `pytest --step-digest`.

Merges all `*.json` files per side, compares canonical and raw SHA-256 digests
per test node id, and writes a JSON summary report. Uses the Python standard
library only.
"""

import argparse
import json
import math
import pathlib
import sys
import tempfile


def _load_allow_list(path):
    """Return the set of allowed test node ids from an optional allow file."""
    if not path:
        return set()
    allowed = set()
    with open(path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            allowed.add(line)
            allowed.add(line.split()[0])
    return allowed


def _load_side(path):
    """Load and merge all digest JSON files recursively from a directory or single file."""
    p = pathlib.Path(path)
    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = sorted(p.rglob("*.json"))
    else:
        raise FileNotFoundError(f"Digest path does not exist: {path}")

    merged = {}
    for file_path in files:
        with open(file_path, encoding="utf-8") as handle:
            data = json.load(handle)
        for nodeid, records in data.items():
            merged.setdefault(nodeid, []).extend(records)
    return merged


def _is_mag_key(key):
    """Return True if `key` names a magnitude field (`*_l2` or `*_maxabs`)."""
    return isinstance(key, str) and key.endswith(("_l2", "_maxabs"))


def _canonical_view(obj):
    """Return a copy of `obj` with all `*_raw` and magnitude keys stripped recursively."""
    if isinstance(obj, list):
        return [_canonical_view(item) for item in obj]
    if isinstance(obj, dict):
        return {
            key: _canonical_view(val)
            for key, val in obj.items()
            if not key.endswith("_raw") and not _is_mag_key(key)
        }
    return obj


def _raw_view(obj):
    """Return a copy of `obj` with all magnitude keys stripped recursively."""
    if isinstance(obj, list):
        return [_raw_view(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _raw_view(val) for key, val in obj.items() if not _is_mag_key(key)}
    return obj


def _is_nan_or_none(val):
    """Return True when `val` is `None` or a floating-point `NaN`."""
    return val is None or (isinstance(val, (int, float)) and math.isnan(float(val)))


def _rel_mag_diff(val_a, val_b):
    """
    Compute the dimensionless relative difference `|a - b| / max(|a|, |b|)`.

    Returns `0.0` when both values are zero or both are `NaN`/`None`, and
    `float('inf')` when exactly one is `NaN`/`None`.
    """
    nan_a = _is_nan_or_none(val_a)
    nan_b = _is_nan_or_none(val_b)
    if nan_a and nan_b:
        return 0.0
    if nan_a or nan_b:
        return float("inf")
    a = float(val_a)
    b = float(val_b)
    if a == 0.0 and b == 0.0:
        return 0.0
    denom = max(abs(a), abs(b))
    if math.isinf(denom):
        return 0.0 if a == b else float("inf")
    return abs(a - b) / denom


def _iter_record_pairs(records_a, records_b):
    """Yield aligned `(dict_a, dict_b)` solver record pairs, including `before_resets`."""
    list_a = records_a if isinstance(records_a, list) else [records_a]
    list_b = records_b if isinstance(records_b, list) else [records_b]
    for idx in range(max(len(list_a), len(list_b))):
        ra = list_a[idx] if idx < len(list_a) and isinstance(list_a[idx], dict) else {}
        rb = list_b[idx] if idx < len(list_b) and isinstance(list_b[idx], dict) else {}
        yield ra, rb
        pre_a = ra.get("before_resets")
        pre_b = rb.get("before_resets")
        if isinstance(pre_a, list) or isinstance(pre_b, list):
            yield from _iter_record_pairs(pre_a or [], pre_b or [])


def _node_mag_diff(records_a, records_b):
    """Return `(max_rel_mag_diff, achieving_key)` across all magnitude keys of a test node."""
    best_diff = -1.0
    best_key = None
    for ra, rb in _iter_record_pairs(records_a, records_b):
        mag_keys = sorted(key for key in (set(ra) | set(rb)) if _is_mag_key(key))
        for key in mag_keys:
            diff = _rel_mag_diff(ra.get(key), rb.get(key))
            if diff > best_diff:
                best_diff = diff
                best_key = key
    if best_diff < 0.0:
        return 0.0, None
    return best_diff, best_key


def compare_digests(side_a, side_b, allow_file=None):
    """
    Compare two digest sides (directories or files) and return the summary dict.

    Parameters
    ----------
    side_a, side_b : str or pathlib.Path
        Directories containing `*.json` digest files (or single JSON files).
    allow_file : str or pathlib.Path, optional
        File listing non-deterministic test node ids to ignore.

    Returns
    -------
    dict
        Summary with keys `n_tests`, `n_equal`, `n_different`, `n_missing`,
        `n_raw_only`, `different`, `missing`, `raw_only`, `max_rel_mag_diff`,
        `mag_diff_keys`, `exit_code`.
    """
    allowed = _load_allow_list(allow_file)
    data_a = _load_side(side_a)
    data_b = _load_side(side_b)

    all_nodes = sorted((set(data_a) | set(data_b)) - allowed)
    different = []
    missing = []
    raw_only = []
    max_rel_mag_diff = {}
    mag_diff_keys = {}
    n_equal = 0

    for nodeid in all_nodes:
        if nodeid not in data_a or nodeid not in data_b:
            missing.append(nodeid)
            continue
        rec_a = data_a[nodeid]
        rec_b = data_b[nodeid]
        diff_val, diff_key = _node_mag_diff(rec_a, rec_b)
        max_rel_mag_diff[nodeid] = diff_val
        mag_diff_keys[nodeid] = diff_key
        if _canonical_view(rec_a) != _canonical_view(rec_b):
            different.append(nodeid)
        else:
            n_equal += 1
            if _raw_view(rec_a) != _raw_view(rec_b):
                raw_only.append(nodeid)

    if different:
        ranked = sorted(
            different,
            key=lambda nid: max_rel_mag_diff.get(nid, 0.0),
            reverse=True,
        )
        print(f"{'max_rel_mag_diff':>16}  {'key':<10}  nodeid")
        for nid in ranked:
            diff_val = max_rel_mag_diff.get(nid, 0.0)
            diff_key = mag_diff_keys.get(nid) or "-"
            print(f"{diff_val:16.6e}  {diff_key:<10}  {nid}")

    if not data_a or not data_b:
        empty = []
        if not data_a:
            empty.append(f"side_a ({side_a})")
        if not data_b:
            empty.append(f"side_b ({side_b})")
        print(
            f"ERROR: zero tests loaded from {', '.join(empty)}",
            file=sys.stderr,
        )
        exit_code = 2
    else:
        exit_code = 0 if (len(different) == 0 and len(missing) == 0) else 1
    return {
        "n_tests": len(all_nodes),
        "n_equal": n_equal,
        "n_different": len(different),
        "n_missing": len(missing),
        "n_raw_only": len(raw_only),
        "different": different,
        "missing": missing,
        "raw_only": raw_only,
        "max_rel_mag_diff": max_rel_mag_diff,
        "mag_diff_keys": mag_diff_keys,
        "exit_code": exit_code,
    }


def _sample_record(e_digest="aaa", e_raw=None, h_digest="bbb", aux_digest="ccc"):
    """Construct a synthetic solver digest record for self-testing."""
    return {
        "cells": [14, 12, 8],
        "E": e_digest,
        "E_raw": e_digest if e_raw is None else e_raw,
        "H": h_digest,
        "H_raw": h_digest,
        "J": "ddd",
        "J_raw": "ddd",
        "aux": aux_digest,
        "aux_raw": aux_digest,
        "n_aux_arrays": 1,
        "before_resets": [],
    }


def run_selftest(out_path):
    """
    Build two temporary digest directories with one planted canonical difference
    and one missing test, run `compare_digests`, verify the report, and write it.
    """
    planted_diff = "tests/test_selftest.py::test_planted_difference"
    planted_missing = "tests/test_selftest.py::test_planted_missing"
    equal_node = "tests/test_selftest.py::test_equal"

    with tempfile.TemporaryDirectory() as tmpdir:
        dir_a = pathlib.Path(tmpdir) / "side_a"
        dir_b = pathlib.Path(tmpdir) / "side_b"
        dir_a.mkdir()
        dir_b.mkdir()

        payload_a = {
            equal_node: [_sample_record(e_digest="111", e_raw="111_pos")],
            planted_diff: [_sample_record(e_digest="222")],
            planted_missing: [_sample_record(e_digest="333")],
        }
        payload_b = {
            equal_node: [_sample_record(e_digest="111", e_raw="111_neg")],
            planted_diff: [_sample_record(e_digest="999_changed")],
        }

        with open(dir_a / "digest-main-rank0.json", "w", encoding="utf-8") as handle:
            json.dump(payload_a, handle, indent=2, sort_keys=True)
        with open(dir_b / "digest-main-rank0.json", "w", encoding="utf-8") as handle:
            json.dump(payload_b, handle, indent=2, sort_keys=True)

        summary = compare_digests(dir_a, dir_b)

    out_file = pathlib.Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    ok = (
        summary["n_tests"] == 3
        and summary["n_equal"] == 1
        and summary["n_different"] == 1
        and summary["n_missing"] == 1
        and summary["n_raw_only"] == 1
        and summary["different"] == [planted_diff]
        and summary["missing"] == [planted_missing]
        and summary["raw_only"] == [equal_node]
        and summary["exit_code"] == 1
    )
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare two step-digest directories produced by pytest --step-digest."
    )
    parser.add_argument("side_a", nargs="?", help="First digest directory or JSON file")
    parser.add_argument(
        "side_b", nargs="?", help="Second digest directory or JSON file"
    )
    parser.add_argument(
        "--out", required=True, help="Output path for the summary JSON file"
    )
    parser.add_argument(
        "--allow",
        default=None,
        help="Optional file listing allowed (non-deterministic) test node ids",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="Run self-test on temporary directories with one planted difference and one missing test",
    )
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest(args.out)

    if not args.side_a or not args.side_b:
        parser.error("side_a and side_b are required unless --selftest is set")

    try:
        summary = compare_digests(args.side_a, args.side_b, allow_file=args.allow)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    out_file = pathlib.Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return summary["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
