# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Subprocess file-exchange adapter (`ExternalArm`) for external RF solvers.

The harness writes ``case.json`` (`RFCase.to_dict()` plus ``resolution``),
invokes ``COMMAND --case-json PATH --out DIR`` as a subprocess (argv list, no
shell, in the external solver's own process and environment), and reads back
``DIR/result.s2p`` (Touchstone v1) or ``DIR/rcs.csv`` (``freq_hz,rcs_m2``)
along with optional ``DIR/cost.json``.
"""

import csv
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ...sparameters import read_touchstone
from ..runner import Arm

__all__ = ["ExternalArm"]


def _read_sparams(path):
    """Read (freqs_hz, s11, s21) from a 2-port Touchstone file."""
    freqs, s_mat, _ = read_touchstone(str(path))
    return freqs, s_mat[:, 0, 0], s_mat[:, 1, 0]


def _read_rcs_csv(path):
    """Read (freqs_hz, rcs_m2) from a two-column CSV file."""
    freqs = []
    rcs = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or first.startswith("#") or first.lower() == "freq_hz":
                continue
            freqs.append(float(row[0]))
            rcs.append(float(row[1]))
    return np.asarray(freqs, dtype=float), np.asarray(rcs, dtype=float)


def _child_maxrss_bytes():
    """Return RUSAGE_CHILDREN ru_maxrss converted to bytes."""
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if sys.platform == "darwin":
        return int(rss)
    return int(rss * 1024)


class ExternalArm(Arm):
    """
    Benchmark arm that runs an external solver via the file-exchange protocol.

    Parameters
    ----------
    name : str
        Arm identifier.
    command : sequence of str
        Command argv prefix (invoked as ``[*command, '--case-json', PATH,
        '--out', DIR]`` without a shell).
    timeout_s : float, optional
        Subprocess timeout [s]. Default is 3600.
    """

    def __init__(self, name, command, timeout_s=3600):
        if isinstance(command, (str, bytes)) or not command:
            raise ValueError("command must be a non-empty sequence of argv strings.")
        self.name = str(name)
        self.command = [str(part) for part in command]
        self.timeout_s = float(timeout_s)

    def supports(self, case):
        """Return True for active and control RF benchmark cases."""
        return getattr(case, "status", None) in ("active", "control")

    def resolutions(self, case):
        """Return the resolution ladder of ``case``."""
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")
        return list(case.ladder)

    def plan(self, case, resolution):
        """Return a minimal resource plan without launching the external tool."""
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")
        return {
            "cells": (1, 1, 1),
            "steps_est": 0,
            "conformal": False,
            "interface_cells": 0,
            "n_solves": 1,
        }

    def run(self, case, resolution):
        """
        Execute the external solver for ``case`` at ``resolution`` via files.

        Parameters
        ----------
        case : RFCase
            Benchmark case.
        resolution : int or float
            Resolution parameter.

        Returns
        -------
        dict
            Result dictionary containing ``s11, s21`` or ``rcs_m2``, plus
            ``cost`` (and ``synthetic`` if reported by the tool).

        Raises
        ------
        ValueError
            If the case is staged or the returned frequencies do not match
            ``case.freqs_hz`` to ``1e-9`` relative.
        RuntimeError
            If the external command exits with a non-zero status or produces no
            output file.
        """
        if getattr(case, "status", None) == "staged":
            raise ValueError("staged")

        with tempfile.TemporaryDirectory(prefix="rfbench_ext_") as tmp:
            tmp_path = Path(tmp)
            case_path = tmp_path / "case.json"
            out_dir = tmp_path / "out"
            out_dir.mkdir(parents=True, exist_ok=True)

            payload = case.to_dict()
            payload["resolution"] = resolution
            case_path.write_text(json.dumps(payload, sort_keys=True, indent=1))

            rss_before = _child_maxrss_bytes()
            t0 = time.perf_counter()
            proc = subprocess.run(
                [*self.command, "--case-json", str(case_path), "--out", str(out_dir)],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            external_wall_s = float(time.perf_counter() - t0)
            rss_after = _child_maxrss_bytes()
            child_peak_rss = max(rss_before, rss_after)

            if proc.returncode != 0:
                raise RuntimeError(
                    f"External solver {self.name!r} failed with exit code {proc.returncode}"
                )

            f_expected = np.asarray(case.freqs_hz, dtype=float)
            if case.kind == "sparams":
                s2p_path = out_dir / "result.s2p"
                if not s2p_path.is_file():
                    raise RuntimeError("External solver did not write result.s2p.")
                freqs, s11, s21 = _read_sparams(s2p_path)
                if (
                    freqs.shape != f_expected.shape
                    or np.max(
                        np.abs(freqs - f_expected) / np.maximum(np.abs(f_expected), 1.0)
                    )
                    > 1e-9
                ):
                    raise ValueError(
                        "External solver frequencies in result.s2p do not match case.freqs_hz to 1e-9 relative."
                    )
                result = {"s11": s11, "s21": s21}
            elif case.kind == "rcs":
                csv_path = out_dir / "rcs.csv"
                if not csv_path.is_file():
                    raise RuntimeError("External solver did not write rcs.csv.")
                freqs, rcs_m2 = _read_rcs_csv(csv_path)
                if (
                    freqs.shape != f_expected.shape
                    or np.max(
                        np.abs(freqs - f_expected) / np.maximum(np.abs(f_expected), 1.0)
                    )
                    > 1e-9
                ):
                    raise ValueError(
                        "External solver frequencies in rcs.csv do not match case.freqs_hz to 1e-9 relative."
                    )
                result = {"rcs_m2": rcs_m2}
            else:
                raise ValueError(f"Unsupported case kind {case.kind!r}.")

            cost_path = out_dir / "cost.json"
            cost_in = json.loads(cost_path.read_text()) if cost_path.is_file() else {}
            setup_s = float(cost_in.get("setup_s", 0.0))
            solve_s = float(cost_in.get("solve_s", external_wall_s))
            post_s = float(cost_in.get("post_s", 0.0))
            total_s = setup_s + solve_s + post_s
            cost = {
                "setup_s": setup_s,
                "solve_s": solve_s,
                "post_s": post_s,
                "total_s": total_s,
                "external_wall_s": external_wall_s,
                "cells": int(cost_in.get("cells", 0)),
                "unknowns": int(cost_in.get("unknowns", 0)),
                "steps": int(cost_in.get("steps", 0)),
                "dt_s": float(cost_in.get("dt_s", 0.0)),
                "peak_rss_bytes": int(cost_in.get("peak_rss_bytes", child_peak_rss)),
                "baseline_rss_bytes": int(
                    cost_in.get("baseline_rss_bytes", rss_before)
                ),
                "n_solves": int(cost_in.get("n_solves", 1)),
                "backend": str(cost_in.get("backend", "external")),
                "threads": int(cost_in.get("threads", 1)),
                "info": dict(cost_in.get("info", {})),
            }
            if cost_in.get("synthetic", False):
                cost["synthetic"] = True
                result["synthetic"] = True
            result["cost"] = cost
            return result
