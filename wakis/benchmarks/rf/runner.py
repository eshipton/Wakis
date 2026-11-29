# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Runner, preflight resource check, and privacy-safe machine metadata for the
cross-solver RF benchmark suite (`wakis.benchmarks.rf.runner`).

Never writes personal data (username, hostname, home directory, absolute path,
IP address, or serial number) into any record dictionary; tracebacks are
printed to ``stdout`` only.
"""

import os
import platform
import subprocess
import sys
import time
import traceback

import numpy as np
import scipy

from ...estimate import MACHINES, estimate, preflight
from ..runner import _plain
from .arms.sphere_cartesian import SphereCartesianArm
from .arms.waveguide_cartesian import WaveguideCartesianArm
from .cases import SUITE_VERSION, get_rf_case

__all__ = [
    "RF_ARMS",
    "build_rf_arm",
    "machine_info",
    "preflight_task",
    "run_task",
]


def _make_conformal_arm(case_name=None):
    if case_name == "sphere-rcs":
        return SphereCartesianArm(conformal="pec")
    return WaveguideCartesianArm(conformal=True)


def _make_staircase_arm(case_name=None):
    if case_name == "sphere-rcs":
        return SphereCartesianArm(conformal=False)
    return WaveguideCartesianArm(conformal=False)


class _CompositeCartesianArm:
    """Dispatches between SphereCartesianArm and WaveguideCartesianArm by case."""

    def __init__(self, conformal):
        self._sphere = SphereCartesianArm(conformal="pec" if conformal else False)
        self._waveguide = WaveguideCartesianArm(conformal=bool(conformal))
        self.name = self._sphere.name

    def _delegate(self, case):
        if getattr(case, "name", None) == "sphere-rcs":
            return self._sphere
        return self._waveguide

    def supports(self, case):
        if getattr(case, "status", None) == "staged":
            return False
        return self._sphere.supports(case) or self._waveguide.supports(case)

    def resolutions(self, case):
        return self._delegate(case).resolutions(case)

    def plan(self, case, q):
        return self._delegate(case).plan(case, q)

    def run(self, case, q, **kwargs):
        return self._delegate(case).run(case, q, **kwargs)


RF_ARMS = {
    "wakis-cart-conformal": lambda: _CompositeCartesianArm(conformal=True),
    "wakis-cart-staircase": lambda: _CompositeCartesianArm(conformal=False),
}


def build_rf_arm(arm):
    """Instantiate an arm from its name in ``RF_ARMS`` or return an existing arm."""
    if isinstance(arm, str):
        if arm not in RF_ARMS:
            raise KeyError(
                f"Unknown RF benchmark arm {arm!r}; available: {sorted(RF_ARMS)}"
            )
        return RF_ARMS[arm]()
    return arm


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _ram_bytes():
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (ValueError, OSError, AttributeError):
        pass
    return 16 * 10**9


def _git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return os.environ.get("WAKIS_COMMIT", "unknown")


def machine_info():
    """
    Collect privacy-safe hardware and software metadata for the current machine.

    Reads ``RFBENCH_MACHINE`` and ``RFBENCH_PROVISIONING`` from the environment
    (defaulting to ``'unknown'``). Never records usernames, hostnames, home
    directories, absolute paths, IPs, or serial numbers.

    Returns
    -------
    dict
        ``machine_type``, ``provisioning``, ``cpu``, ``cores``, ``ram_bytes``,
        ``os``, ``arch``, ``python``, ``numpy``, ``scipy``.
    """
    return {
        "machine_type": os.environ.get("RFBENCH_MACHINE", "unknown"),
        "provisioning": os.environ.get("RFBENCH_PROVISIONING", "unknown"),
        "cpu": _cpu_model(),
        "cores": int(os.cpu_count() or 1),
        "ram_bytes": int(_ram_bytes()),
        "os": sys.platform,
        "arch": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _resolve_machine_spec(machine, hw_info):
    """Turn a machine argument into a dict with 'ram' and 'gpu' in bytes."""
    if machine is None:
        m_type = hw_info.get("machine_type", "unknown")
        if m_type in MACHINES:
            return dict(MACHINES[m_type])
        return {"ram": float(hw_info["ram_bytes"]), "gpu": 0.0}
    if isinstance(machine, str):
        if machine in MACHINES:
            return dict(MACHINES[machine])
        return {"ram": float(hw_info["ram_bytes"]), "gpu": 0.0}
    if isinstance(machine, dict):
        if "ram" in machine:
            return {"ram": float(machine["ram"]), "gpu": float(machine.get("gpu", 0.0))}
        if "ram_bytes" in machine:
            return {
                "ram": float(machine["ram_bytes"]),
                "gpu": float(machine.get("gpu_bytes", 0.0)),
            }
    raise ValueError(f"Unsupported machine specification: {machine!r}")


def preflight_task(case, arm, rung, machine=None):
    """
    Estimate resources of ``(case, arm, rung)`` and check whether it fits on ``machine``.

    Parameters
    ----------
    case : RFCase or str
        Case object or name.
    arm : Arm or str
        Arm object or name.
    rung : int
        Index into ``arm.resolutions(case)``.
    machine : str, dict, or None, optional
        Target machine key in ``wakis.estimate.MACHINES`` or a dict with
        ``'ram'`` (bytes).

    Returns
    -------
    dict
        ``rung``, ``resolution``, ``cells``, ``steps_est``, ``host_bytes``,
        ``gpu_bytes``, ``seconds_est``, ``fits`` (bool), ``problems`` (list of str).
    """
    case_obj = get_rf_case(case) if isinstance(case, str) else case
    if case_obj.status == "staged":
        raise ValueError("staged")
    arm_obj = build_rf_arm(arm)
    ladder = arm_obj.resolutions(case_obj)
    rung_idx = int(rung)
    if not 0 <= rung_idx < len(ladder):
        raise ValueError(
            f"Rung index {rung_idx} out of range for ladder of length {len(ladder)}."
        )
    resolution = ladder[rung_idx]
    plan = arm_obj.plan(case_obj, resolution)
    est = estimate(
        plan["cells"],
        steps=plan.get("steps_est", 0),
        dtype="float64",
        backend="cpu",
        cpml=True,
        conformal=plan.get("conformal", False),
        interface_cells=plan.get("interface_cells"),
    )
    hw = machine_info()
    spec = _resolve_machine_spec(machine, hw)
    problems = preflight(est, spec, raise_error=False)
    return {
        "rung": rung_idx,
        "resolution": resolution,
        "cells": list(plan["cells"]),
        "steps_est": int(plan.get("steps_est", 0)),
        "host_bytes": float(est.host_bytes),
        "gpu_bytes": float(est.gpu_bytes),
        "seconds_est": float(est.seconds),
        "fits": len(problems) == 0,
        "problems": list(problems),
    }


def run_task(
    case_name,
    arm_name,
    rung,
    repeat=0,
    machine=None,
    timing_valid=True,
    import_s=0.0,
    **run_kwargs,
):
    """
    Execute one ``(case, arm, rung, repeat)`` task and return an ``rfbench-record/1`` dict.

    Tasks that fail preflight are returned with ``skipped=True`` and ``reason``
    without building or running the arm. Exceptions during execution are caught,
    their traceback is printed to ``stdout``, and only ``repr(e)`` is stored in
    ``record['error']``.

    Parameters
    ----------
    case_name : str or RFCase
        Case name or object.
    arm_name : str or Arm
        Arm name or object.
    rung : int
        Rung index ``0 ... len(ladder) - 1``.
    repeat : int, optional
        Repeat index. Default is 0.
    machine : str, dict, or None, optional
        Target machine specification for preflight and metadata.
    timing_valid : bool, optional
        Whether the run is uncontended and valid for timing comparisons.
        Default is True.
    import_s : float, optional
        Python startup/import time [s] measured by the caller. Default is 0.0.
    **run_kwargs
        Forwarded to ``arm.run(case, resolution, **run_kwargs)``.

    Returns
    -------
    dict
        JSON-serialisable record with schema ``'rfbench-record/1'``.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t_wall0 = time.perf_counter()

    case_obj = get_rf_case(case_name) if isinstance(case_name, str) else case_name
    if case_obj.status == "staged":
        raise ValueError("staged")
    arm_obj = build_rf_arm(arm_name)
    ladder = arm_obj.resolutions(case_obj)
    rung_idx = int(rung)
    if not 0 <= rung_idx < len(ladder):
        raise ValueError(
            f"Rung index {rung_idx} out of range for {case_obj.name!r} ladder {ladder}."
        )
    resolution = ladder[rung_idx]

    hw = machine_info()
    if isinstance(machine, str):
        hw["machine_type"] = machine
    elif isinstance(machine, dict) and "machine_type" in machine:
        hw["machine_type"] = str(machine["machine_type"])

    pf = preflight_task(case_obj, arm_obj, rung_idx, machine=machine)
    rec = {
        "schema": "rfbench-record/1",
        "suite_version": SUITE_VERSION,
        "case": case_obj.name,
        "arm": arm_obj.name,
        "rung": rung_idx,
        "resolution": _plain(resolution),
        "repeat": int(repeat),
        "machine": hw,
        "commit": _git_commit(),
        "preflight": _plain(pf),
        "synthetic": False,
        "timing_valid": bool(timing_valid),
        "import_s": float(import_s),
    }

    if not pf["fits"]:
        rec["skipped"] = True
        rec["reason"] = "; ".join(pf["problems"])
        rec["wall_s"] = float(time.perf_counter() - t_wall0)
        return rec

    if not arm_obj.supports(case_obj):
        rec["skipped"] = True
        rec["reason"] = f"Arm {arm_obj.name!r} does not support case {case_obj.name!r}."
        rec["wall_s"] = float(time.perf_counter() - t_wall0)
        return rec

    try:
        result = arm_obj.run(case_obj, resolution, **run_kwargs)
        rec["cost"] = _plain(result.get("cost", {}))
        rec["metrics"] = _plain(case_obj.evaluate(result))
        if result.get("synthetic", False) or rec["cost"].get("synthetic", False):
            rec["synthetic"] = True
    except Exception as exc:  # noqa: BLE001
        print(traceback.format_exc(), file=sys.stdout, flush=True)
        rec["error"] = repr(exc)

    rec["wall_s"] = float(time.perf_counter() - t_wall0)
    return rec
