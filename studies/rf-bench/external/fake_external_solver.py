# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Standalone synthetic external solver for testing the RF benchmark file protocol.

Uses only the Python standard library and NumPy (never imports ``wakis``).
Reads ``--case-json`` and ``--truth``, applies an optional controlled defect
(``none``, ``conj``, ``plane:<metres>``, ``scale:<factor>``), writes
``result.sNp`` or ``rcs.csv`` to ``--out``, and writes ``cost.json`` with
``"synthetic": true``.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

C0 = 299792458.0


def _read_touchstone_standalone(path):
    """Read a Touchstone v1 (.sNp) file using only stdlib and NumPy."""
    path_str = str(path)
    n_ports = int(path_str.lower().rsplit(".s", 1)[1].rstrip("p"))
    unit, fmt, z0 = 1e9, "MA", 50.0
    numbers = []
    with open(path) as fh:
        for line in fh:
            line = line.split("!", 1)[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                tokens = line[1:].upper().split()
                units = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}
                for k, token in enumerate(tokens):
                    if token in units:
                        unit = units[token]
                    elif token in ("RI", "MA", "DB"):
                        fmt = token
                    elif token == "R":
                        z0 = float(tokens[k + 1])
                continue
            numbers.extend(float(v) for v in line.split())

    data = np.asarray(numbers, dtype=float).reshape(-1, 1 + 2 * n_ports**2)
    freqs = data[:, 0] * unit
    x, y = data[:, 1::2], data[:, 2::2]
    if fmt == "RI":
        values = x + 1j * y
    elif fmt == "MA":
        values = x * np.exp(1j * np.deg2rad(y))
    else:
        values = 10.0 ** (x / 20.0) * np.exp(1j * np.deg2rad(y))
    s_mat = values.reshape(-1, n_ports, n_ports)
    if n_ports == 2:
        s_mat = s_mat.transpose(0, 2, 1)
    return freqs, s_mat, z0, n_ports


def _write_touchstone_standalone(path, freqs, s_mat, z0=50.0):
    """Write a Touchstone v1 (.sNp) file in RI Hz format."""
    n_ports = s_mat.shape[1]
    lines = [f"# HZ S RI R {z0:g}"]
    for f, sk in zip(freqs, s_mat):
        if n_ports <= 2:
            rows = [sk.T.ravel()]
        else:
            rows = [
                sk[i, k : k + 4] for i in range(n_ports) for k in range(0, n_ports, 4)
            ]
        for r, values in enumerate(rows):
            pairs = " ".join(f"{v.real:.12e} {v.imag:.12e}" for v in values)
            lines.append(f"{f:.12e} {pairs}" if r == 0 else f"  {pairs}")
    Path(path).write_text("\n".join(lines) + "\n")


def _apply_sparam_defect(freqs, s_mat, defect, case_data):
    """Apply controlled defect to S-parameter matrix."""
    if defect == "none":
        return s_mat
    if defect == "conj":
        return np.conj(s_mat)
    if defect.startswith("scale:"):
        factor = float(defect.split(":", 1)[1])
        return factor * s_mat
    if defect.startswith("plane:"):
        dz = float(defect.split(":", 1)[1])
        geom = case_data.get("geometry") or {}
        a_m = float(geom.get("a_m", 22.86e-3))
        k = 2.0 * np.pi * freqs / C0
        beta = np.sqrt(k**2 - (np.pi / a_m) ** 2 + 0j)
        out = s_mat.copy()
        out[:, 0, 0] *= np.exp(2j * beta * dz)
        if out.shape[1] >= 2:
            out[:, 1, 0] *= np.exp(2j * beta * dz)
            out[:, 0, 1] *= np.exp(2j * beta * dz)
            out[:, 1, 1] *= np.exp(2j * beta * dz)
        return out
    raise ValueError(f"Unsupported defect {defect!r}.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Synthetic external solver implementing the RF benchmark file protocol."
    )
    parser.add_argument("--case-json", required=True, help="Path to case.json")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--truth", required=True, help="Input truth .sNp or .csv file")
    parser.add_argument(
        "--defect",
        default="none",
        help="Defect to apply: none | conj | plane:<metres> | scale:<factor>",
    )
    parser.add_argument(
        "--fail",
        action="store_true",
        help="Exit with status 2 without producing output files.",
    )
    args = parser.parse_args(argv)

    if args.fail:
        sys.exit(2)

    case_data = json.loads(Path(args.case_json).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_path = Path(args.truth)
    suffix = truth_path.suffix.lower()

    if suffix.startswith(".s") and suffix.endswith("p"):
        freqs, s_mat, z0, n_ports = _read_touchstone_standalone(truth_path)
        s_out = _apply_sparam_defect(freqs, s_mat, args.defect, case_data)
        out_file = out_dir / f"result.s{n_ports}p"
        _write_touchstone_standalone(out_file, freqs, s_out, z0=z0)
    elif suffix == ".csv":
        freqs = []
        rcs = []
        with open(truth_path, newline="") as fh:
            reader = csv.reader(fh)
            for row in reader:
                if not row or row[0].strip().lower() == "freq_hz":
                    continue
                freqs.append(float(row[0]))
                rcs.append(float(row[1]))
        freqs_arr = np.asarray(freqs, dtype=float)
        rcs_arr = np.asarray(rcs, dtype=float)
        if args.defect == "none":
            pass
        elif args.defect.startswith("scale:"):
            rcs_arr = float(args.defect.split(":", 1)[1]) * rcs_arr
        else:
            raise ValueError(f"Unsupported RCS defect {args.defect!r}.")
        lines = ["freq_hz,rcs_m2"]
        for f, val in zip(freqs_arr, rcs_arr):
            lines.append(f"{f:.12e},{val:.12e}")
        (out_dir / "rcs.csv").write_text("\n".join(lines) + "\n")
    else:
        raise ValueError(f"Unsupported truth file extension {suffix!r}.")

    q = float(case_data.get("resolution") or 10.0)
    t_solve = float(1e-6 * q**4)
    cost = {
        "setup_s": 0.1 * t_solve,
        "solve_s": 0.8 * t_solve,
        "post_s": 0.1 * t_solve,
        "unknowns": int(max(1, round(q**3))),
        "peak_rss_bytes": 16 * 1024 * 1024,
        "synthetic": True,
    }
    (out_dir / "cost.json").write_text(json.dumps(cost, sort_keys=True, indent=1))


if __name__ == "__main__":
    main()
