import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--gpu", action="store_true", help="Enable GPU support for SolverFIT3D"
    )
    parser.addoption(
        "--interactive",
        action="store_true",
        help="Enable interactive (onscreen) PyVista rendering",
    )
    parser.addoption(
        "--debug-plots",
        action="store_true",
        help="Show optional diagnostic plots for simulation regression tests",
    )
    parser.addoption(
        "--step-digest",
        default=None,
        help="Directory receiving SHA-256 digests of the fields and auxiliary "
        "arrays of every SolverFIT3D alive at the end of each test",
    )


@pytest.fixture(scope="session")
def use_gpu(request):
    return request.config.getoption("--gpu")


@pytest.fixture(scope="session")
def flag_offscreen(request):
    # If --interactive is set, offscreen should be False
    return not request.config.getoption("--interactive")


@pytest.fixture
def plot_comparison(request):
    """Show the values used by a regression assertion when requested."""
    if not request.config.getoption("--debug-plots"):
        return lambda actual, expected, title: None

    import matplotlib.pyplot as plt
    import numpy as np

    def plot(actual, expected, title):
        actual = np.atleast_1d(actual)
        expected = np.atleast_1d(expected)
        fig, ax = plt.subplots()
        ax.plot(np.arange(actual.size), actual, label="Simulation")
        ax.plot(
            np.arange(expected.size),
            expected,
            "o",
            label="Static reference",
            markersize=3,
        )
        ax.set(title=f"{request.node.name}: {title}", xlabel="Sample index")
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    return plot


# --- Tutorial-local modules -------------------------------------------------------------------------------------
# Every tutorial folder has its own `_helpers.py`. When several tutorial tests run in one pytest process (e.g. a
# Batch shard), the name `_helpers` would resolve to whichever tutorial was imported first. Before each tutorial
# test module is imported and before each of its tests runs, point `_helpers` (and the import path) at that test's
# own tutorial folder, so module-level and in-function imports both get the right module.
import importlib.util  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

_TUTORIALS = Path(__file__).resolve().parents[1] / "tutorials"
_LOCAL_MODULES = ("_helpers",)
_LOADED = {}


# Tutorial tests that do not follow the test_tut_NN_MM_ naming: file name -> "NN-MM".
_EXTRA_TUTORIAL_TESTS = {
    "test_066_maxwell_perspective_acceleration.py": "09-03",
    "test_067_maxwellian_laser_acceleration.py": "09-03",
}


def _tutorial_dir(path):
    """Tutorial folder of a test file named test_tut_NN_MM_<slug>.py (or listed above), or None."""
    name = Path(str(path)).name
    m = re.match(r"test_tut_(\d\d)_(\d\d)_", name)
    if m:
        ch, num = m.groups()
    elif name in _EXTRA_TUTORIAL_TESTS:
        ch, num = _EXTRA_TUTORIAL_TESTS[name].split("-")
    else:
        # Other tests that import a tutorial's bare `_helpers` and name its folder (e.g. "09-06_twt_...").
        try:
            text = Path(str(path)).read_text(encoding="utf-8")
        except OSError:
            return None
        if not re.search(r"^\s*(import _helpers|from _helpers import)", text, re.M):
            return None
        m = re.search(r"(\d\d)-(\d\d)_[A-Za-z0-9_]+", text)
        if not m:
            return None
        ch, num = m.groups()
    hits = sorted(_TUTORIALS.glob(f"{ch}_*/{ch}-{num}_*"))
    return hits[0] if hits else None


def _activate_tutorial(tdir):
    d = str(tdir)
    if d in sys.path:
        sys.path.remove(d)
    sys.path.insert(0, d)
    mods = _LOADED.setdefault(d, {})
    for name in _LOCAL_MODULES:
        if name not in mods:
            src = tdir / f"{name}.py"
            if not src.exists():
                sys.modules.pop(name, None)
                continue
            spec = importlib.util.spec_from_file_location(name, src)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            mods[name] = mod
        sys.modules[name] = mods[name]


def pytest_collectstart(collector):
    # Module objects for a whole directory are created first and imported later, when each one is collected:
    # activate the tutorial right before its test module is imported.
    if isinstance(collector, pytest.Module):
        tdir = _tutorial_dir(collector.path)
        if tdir is not None:
            _activate_tutorial(tdir)


def pytest_runtest_setup(item):
    tdir = _tutorial_dir(item.path)
    if tdir is not None:
        _activate_tutorial(tdir)


# --- Step digest tracking (milestone M0) ------------------------------------------------------------------------
import gc
import hashlib
import json
import os
import weakref

import numpy as np

_TRACKED_SOLVERS = []  # [strong reference or None, weak reference, events], in creation order
_STEP_DIGESTS = {}  # test node id -> list of records, in creation order
_AUX_GROUP_LISTS = (
    "_dispersive_groups",
    "_dispersive_h_groups",
    "_nonlinear_groups",
    "_gain_groups",
    "_time_varying_groups",
    "_time_varying_h_groups",
)


def _host_bytes(array, canonical):
    host = array.get() if hasattr(array, "get") else np.asarray(array)
    if canonical and host.dtype.kind in "fc":
        host = host + 0.0  # -0.0 -> +0.0: a sign of zero alone is reported, not gated
    return np.ascontiguousarray(host).tobytes()


def _host_float_array(array):
    """Return `array` on the host cast to `float64` (or `complex128` if complex)."""
    host = array.get() if hasattr(array, "get") else np.asarray(array)
    dtype = np.complex128 if host.dtype.kind == "c" else np.float64
    return host.astype(dtype, copy=False)


def _collect_arrays(label, value, out):
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        out.append((label, value))
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _collect_arrays(f"{label}[{i}]", item, out)


def _solver_record(solver):
    """
    Compute SHA-256 digests and canonical magnitude norms for a `SolverFIT3D`.

    Parameters
    ----------
    solver : SolverFIT3D
        Active solver instance whose fields (`E` in V/m, `H` in A/m, `J` in
        A/m^2, optional `M` in V/m^2) and auxiliary material arrays are digested.

    Returns
    -------
    dict
        Record containing grid dimensions (`cells`), canonical and `*_raw`
        SHA-256 hex digests, canonical L2 norms (`E_l2`, `H_l2`, `J_l2`,
        optional `M_l2`, and `aux_l2`) and maximum absolute values (`E_maxabs`,
        `H_maxabs`) as Python `float` values. Non-finite `NaN` norms are
        preserved as `float('nan')`, which Python's `json` module serializes as
        `NaN`.
    """
    cells = []
    try:
        cells = [int(solver.Nx), int(solver.Ny), int(solver.Nz)]
        record = {"cells": cells}
        fields = [(name, getattr(solver, name).array) for name in ("E", "H", "J")]
        if getattr(solver, "M", None) is not None:
            fields.append(("M", solver.M.array))
        aux = []
        for list_name in _AUX_GROUP_LISTS:
            for gi, group in enumerate(getattr(solver, list_name, None) or []):
                if isinstance(group, dict):
                    for key in sorted(group):
                        _collect_arrays(f"{list_name}[{gi}].{key}", group[key], aux)
                else:
                    attrs = getattr(group, "__dict__", None) or {}
                    for attr in sorted(attrs):
                        val = attrs[attr]
                        if hasattr(val, "dtype") and hasattr(val, "shape"):
                            aux.append((f"{list_name}[{gi}].{attr}", val))
        for canonical in (True, False):
            suffix = "" if canonical else "_raw"
            for name, array in fields:
                digest = hashlib.sha256(_host_bytes(array, canonical))
                record[name + suffix] = digest.hexdigest()
            digest = hashlib.sha256()
            for label, array in aux:
                digest.update(label.encode())
                digest.update(_host_bytes(array, canonical))
            record["aux" + suffix] = digest.hexdigest()
        for name, array in fields:
            host = _host_float_array(array)
            record[f"{name}_l2"] = float(np.linalg.norm(host.ravel()))
            if name in ("E", "H"):
                record[f"{name}_maxabs"] = (
                    float(np.max(np.abs(host))) if host.size else 0.0
                )
        aux_sq_sum = 0.0
        for _, array in aux:
            host = _host_float_array(array)
            norm = float(np.linalg.norm(host.ravel()))
            aux_sq_sum += norm * norm
        record["aux_l2"] = float(np.sqrt(aux_sq_sum))
        record["n_aux_arrays"] = len(aux)
        return record
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}", "cells": cells}


def pytest_configure(config):
    if not config.getoption("--step-digest"):
        return
    from wakis import SolverFIT3D

    original_init = SolverFIT3D.__init__
    original_reset = SolverFIT3D.reset_fields

    def tracking_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Strong reference until the end of the current test, so that solvers
        # built and dropped inside a test body are still digested
        _TRACKED_SOLVERS.append([self, weakref.ref(self), []])

    def tracking_reset(self, *args, **kwargs):
        # A reset zeroes the fields: keep the digest of the state it destroys
        for entry in _TRACKED_SOLVERS:
            if entry[1]() is self:
                entry[2].append(_solver_record(self))
        return original_reset(self, *args, **kwargs)

    SolverFIT3D.__init__ = tracking_init
    SolverFIT3D.reset_fields = tracking_reset


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item):
    if not item.config.getoption("--step-digest"):
        return
    # Solvers hold reference cycles (bound step methods): collect first, so that
    # 'alive' means 'still referenced by a test or fixture', whatever the
    # garbage collector's timing
    gc.collect()
    records = []
    solver = None
    for entry in _TRACKED_SOLVERS:
        solver = entry[0] if entry[0] is not None else entry[1]()
        if solver is None:
            continue
        record = _solver_record(solver)
        if "error" not in record:
            record["before_resets"] = list(entry[2])
        del entry[2][:]
        records.append(record)
        entry[0] = (
            None  # from now on the solver lives only as long as the tests keep it
        )
    solver = None  # drop the loop's own reference before collecting
    gc.collect()
    _TRACKED_SOLVERS[:] = [e for e in _TRACKED_SOLVERS if e[1]() is not None]
    _STEP_DIGESTS[item.nodeid] = records


def pytest_sessionfinish(session):
    outdir = session.config.getoption("--step-digest")
    if not outdir:
        return
    rank = 0
    if "mpi4py" in sys.modules:
        from mpi4py import MPI

        rank = MPI.COMM_WORLD.Get_rank()
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"digest-{worker}-rank{rank}.json")
    with open(path, "w") as handle:
        json.dump(_STEP_DIGESTS, handle, indent=0, sort_keys=True)
