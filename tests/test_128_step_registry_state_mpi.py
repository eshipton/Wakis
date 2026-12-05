# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Milestone M4-B tests for `StepRegistry` state in `reset_fields`, `SolverState`
checkpoint round-trips, and `wakis.estimate.estimate(..., modules=...)`.
"""

import numpy as np
import pytest

import wakis
import wakis.estimate as est_mod
import wakis.step_registry as sr
from wakis.dispersive import Debye, Lorentz
from wakis.estimate import estimate
from wakis.inverse.memory import SolverState
from wakis.nonlinear import KerrMaterial
from wakis.sources import CurrentSource, GaussianSource
from wakis.step_registry import StepModule
from wakis.time_varying import StepProfile, TimeVaryingDrude, TimeVaryingMaterial


def _make_grid():
    """Return an 11 x 9 x 5 cell (12 x 10 x 6 node) `GridFIT3D` [m]."""
    return wakis.GridFIT3D(
        -0.11,
        0.11,
        -0.09,
        0.09,
        -0.05,
        0.05,
        12,
        10,
        6,
        verbose=0,
    )


def _seed_fields(solver, scale=1.0e8):
    """
    Seed `solver.E` [V/m] and `solver.H` [A/m] deterministically with `default_rng(3)`.

    Parameters
    ----------
    solver : SolverFIT3D
        Solver instance whose fields are seeded in place.
    scale : float, optional
        Electric-field amplitude scale [V/m]. Default is ``1.0e8``.
    """
    rng = np.random.default_rng(3)
    solver.E.array[:] = scale * rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = (scale / 376.73) * rng.standard_normal(solver.H.array.size)
    solver._set_ghosts_to_0()


def _make_tv_nl_solver(monkeypatch):
    """
    Build a registry-composed `SolverFIT3D` with disjoint time-varying and Kerr boxes.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to select ``WAKIS_STEP_COMPOSER="registry"``.

    Returns
    -------
    SolverFIT3D
        Initialized solver with registered ``time_varying_e`` and ``nonlinear`` modules.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    solver = wakis.SolverFIT3D(
        _make_grid(),
        bc_low=["pec", "pec", "pec"],
        bc_high=["pec", "pec", "pec"],
        cfln=0.45,
        verbose=0,
    )
    dt = float(solver.dt)
    w0 = 0.25 / dt

    tv_mat = TimeVaryingMaterial(
        eps_r=StepProfile(1.5, 2.8, t_switch=3.5 * dt),
        sigma=0.01,
        poles=[
            TimeVaryingDrude(
                omega_p=StepProfile(0.4 * w0, 0.9 * w0, t_switch=3.5 * dt),
                gamma=0.1 * w0,
            ),
            Debye(0.3, 4.0 * dt),
        ],
    )
    solver.add_time_varying_material(
        tv_mat, center=(-0.045, 0.0, 0.0), size=(0.06, 0.10, 0.06)
    )

    nl_mat = KerrMaterial(
        eps_inf=2.25,
        chi3=2.0e-18,
        f_R=0.20,
        tau_1=6.0 * dt,
        tau_2=18.0 * dt,
        poles=[Lorentz(0.25, w0, 0.08 * w0), Debye(0.15, 5.0 * dt)],
    )
    solver.add_nonlinear_material(
        nl_mat, center=(0.045, 0.0, 0.0), size=(0.06, 0.10, 0.06)
    )
    return solver


def test_reset_fields_resets_registry(monkeypatch):
    """
    Running 7 steps on a solver with a time-varying box and a Kerr nonlinear box,
    calling `reset_fields()`, re-seeding, and running 7 steps again leaves
    `step_registry.n_steps == 7`, `solver._tv_step == 7`, and reproduces `E` [V/m],
    `H` [A/m], and every `state_dict()` array of a fresh 7-step solver bitwise.
    """
    solver = _make_tv_nl_solver(monkeypatch)
    _seed_fields(solver)
    for _ in range(7):
        solver.one_step()

    assert solver.step_registry.n_steps == 7
    assert solver._tv_step == 7
    state_after_first = solver.step_registry.state_dict()
    assert len(state_after_first) > 0
    assert all(np.any(arr != 0.0) for arr in state_after_first.values())

    solver.reset_fields()
    assert solver.step_registry.n_steps == 0
    assert solver._tv_step == 0
    assert solver.nstep == 0
    assert np.all(solver.E.array == 0.0)
    assert np.all(solver.H.array == 0.0)
    assert all(np.all(arr == 0.0) for arr in solver.step_registry.state_dict().values())

    _seed_fields(solver)
    for _ in range(7):
        solver.one_step()

    fresh = _make_tv_nl_solver(monkeypatch)
    _seed_fields(fresh)
    for _ in range(7):
        fresh.one_step()

    assert solver.step_registry.n_steps == 7
    assert solver._tv_step == 7
    assert np.array_equal(solver.E.array, fresh.E.array)
    assert np.array_equal(solver.H.array, fresh.H.array)
    fresh_state = fresh.step_registry.state_dict()
    solver_state = solver.step_registry.state_dict()
    assert set(solver_state) == set(fresh_state)
    for key, ref_arr in fresh_state.items():
        assert np.array_equal(solver_state[key], ref_arr), key

    # Control: without reset_fields() (only re-seeding E, H, J), the second 7-step
    # run starts from dirty module state and n_steps=7 and differs from fresh.
    control = _make_tv_nl_solver(monkeypatch)
    _seed_fields(control)
    for _ in range(7):
        control.one_step()
    control.J.array.fill(0.0)
    _seed_fields(control)
    for _ in range(7):
        control.one_step()
    assert control.step_registry.n_steps != 7
    assert control._tv_step != 7
    assert not np.array_equal(control.E.array, fresh.E.array)
    assert not np.array_equal(control.H.array, fresh.H.array)
    control_state = control.step_registry.state_dict()
    assert any(
        not np.array_equal(control_state[k], fresh_state[k]) for k in fresh_state
    )


def test_checkpoint_round_trip_nonlinear(monkeypatch):
    """
    `SolverState.capture()` and `restore()` round-trip a Kerr + Raman + Lorentz
    nonlinear solver at step 11 bitwise (`E`, `H`, `state_dict()`, `n_steps`),
    and a 13-step replay matches the original continuation bitwise, whereas
    deleting `snap["registry"]` alters the continuation.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    solver = wakis.SolverFIT3D(
        _make_grid(),
        bc_low=["pec", "pec", "pec"],
        bc_high=["pec", "pec", "pec"],
        cfln=0.45,
        verbose=0,
    )
    dt = float(solver.dt)
    f0 = 0.04 / dt
    w0 = 2.0 * np.pi * f0

    mat = KerrMaterial(
        eps_inf=2.25,
        chi3=2.5e-18,
        f_R=0.22,
        tau_1=6.0 * dt,
        tau_2=18.0 * dt,
        poles=[Lorentz(delta_eps=0.30, omega_0=w0, gamma=0.08 * w0)],
    )
    solver.add_nonlinear_material(
        mat, center=(0.01, -0.005, 0.0), size=(0.14, 0.12, 0.06)
    )
    src = CurrentSource(
        GaussianSource(f0, 0.35 * f0),
        component="z",
        center=(0.0, 0.0, 0.0),
        size=(0.06, 0.06, 0.02),
        amplitude=5.0e9,
    )

    for n in range(11):
        src.update(solver, n * dt)
        solver.one_step()

    e_11 = solver.E.array.copy()
    h_11 = solver.H.array.copy()
    sd_11 = {k: v.copy() for k, v in solver.step_registry.state_dict().items()}
    assert len(sd_11) > 0
    assert all(np.any(v != 0.0) for v in sd_11.values())

    state_io = SolverState(solver, [src])
    snap = state_io.capture()
    assert "registry" in snap
    assert set(snap["registry"]) == set(sd_11)

    for n in range(11, 24):
        src.update(solver, n * dt)
        solver.one_step()

    e_24 = solver.E.array.copy()
    h_24 = solver.H.array.copy()
    sd_24 = {k: v.copy() for k, v in solver.step_registry.state_dict().items()}

    state_io.restore(snap)
    assert solver.step_registry.n_steps == 11
    assert np.array_equal(solver.E.array, e_11)
    assert np.array_equal(solver.H.array, h_11)
    for k, arr in solver.step_registry.state_dict().items():
        assert np.array_equal(arr, sd_11[k]), k

    for n in range(11, 24):
        src.update(solver, n * dt)
        solver.one_step()

    assert solver.step_registry.n_steps == 24
    assert np.array_equal(solver.E.array, e_24)
    assert np.array_equal(solver.H.array, h_24)
    for k, arr in solver.step_registry.state_dict().items():
        assert np.array_equal(arr, sd_24[k]), k

    # Control: restoring a snapshot without snap["registry"] leaves step-24
    # nonlinear state in place and changes the 13-step continuation.
    snap_without_reg = {k: v for k, v in snap.items() if k != "registry"}
    state_io.restore(snap_without_reg)
    for n in range(11, 24):
        src.update(solver, n * dt)
        solver.one_step()
    assert not np.array_equal(solver.E.array, e_24)
    assert not np.array_equal(solver.H.array, h_24)


def test_checkpoint_round_trip_time_varying(monkeypatch):
    """
    `SolverState.capture()` and `restore()` round-trip a time-varying permittivity
    and Drude-pole solver across a permittivity switch inside the continuation
    window, restoring `_tv_step`, `n_steps`, `E`, `H`, and `state_dict()` bitwise.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    solver = wakis.SolverFIT3D(
        _make_grid(),
        bc_low=["pec", "pec", "pec"],
        bc_high=["pec", "pec", "pec"],
        cfln=0.45,
        verbose=0,
    )
    dt = float(solver.dt)
    f0 = 0.04 / dt
    w0 = 2.0 * np.pi * f0

    # Switch at t_switch = 16.5 * dt, inside the 13-step continuation [11, 24)
    tv_mat = TimeVaryingMaterial(
        eps_r=StepProfile(1.5, 3.2, t_switch=16.5 * dt),
        poles=[
            TimeVaryingDrude(
                omega_p=StepProfile(0.35 * w0, 0.85 * w0, t_switch=16.5 * dt),
                gamma=0.08 * w0,
            )
        ],
    )
    solver.add_time_varying_material(
        tv_mat, center=(0.01, -0.005, 0.0), size=(0.14, 0.12, 0.06)
    )
    src = CurrentSource(
        GaussianSource(f0, 0.35 * f0),
        component="z",
        center=(0.0, 0.0, 0.0),
        size=(0.06, 0.06, 0.02),
        amplitude=5.0e3,
    )

    for n in range(11):
        src.update(solver, n * dt)
        solver.one_step()

    assert solver.step_registry.n_steps == 11
    assert solver._tv_step == 11
    e_11 = solver.E.array.copy()
    h_11 = solver.H.array.copy()
    sd_11 = {k: v.copy() for k, v in solver.step_registry.state_dict().items()}
    assert len(sd_11) > 0
    assert all(np.any(v != 0.0) for v in sd_11.values())

    state_io = SolverState(solver, [src])
    snap = state_io.capture()

    for n in range(11, 24):
        src.update(solver, n * dt)
        solver.one_step()

    assert solver.step_registry.n_steps == 24
    assert solver._tv_step == 24
    e_24 = solver.E.array.copy()
    h_24 = solver.H.array.copy()
    sd_24 = {k: v.copy() for k, v in solver.step_registry.state_dict().items()}

    state_io.restore(snap)
    assert solver.step_registry.n_steps == 11
    assert solver._tv_step == 11
    assert solver.nstep == 11
    assert np.array_equal(solver.E.array, e_11)
    assert np.array_equal(solver.H.array, h_11)
    for k, arr in solver.step_registry.state_dict().items():
        assert np.array_equal(arr, sd_11[k]), k

    for n in range(11, 24):
        src.update(solver, n * dt)
        solver.one_step()

    assert solver.step_registry.n_steps == 24
    assert solver._tv_step == 24
    assert np.array_equal(solver.E.array, e_24)
    assert np.array_equal(solver.H.array, h_24)
    for k, arr in solver.step_registry.state_dict().items():
        assert np.array_equal(arr, sd_24[k]), k

    # Control 1: deleting snap["registry"] fails to restore Drude polarizations
    snap_without_reg = {k: v for k, v in snap.items() if k != "registry"}
    state_io.restore(snap_without_reg)
    for n in range(11, 24):
        src.update(solver, n * dt)
        solver.one_step()
    assert not np.array_equal(solver.E.array, e_24)

    # Control 2: deleting snap["n_steps"] leaves _tv_step at 24 (past t_switch)
    snap_without_nsteps = {k: v for k, v in snap.items() if k != "n_steps"}
    state_io.restore(snap_without_nsteps)
    assert solver._tv_step != 11
    for n in range(11, 24):
        src.update(solver, n * dt)
        solver.one_step()
    assert not np.array_equal(solver.E.array, e_24)


def test_estimate_modules_default_unchanged():
    """
    Calling `estimate(...)` with and without `modules=None` returns identical
    `Estimate` fields across the held-out argument sets from `test_036_estimate.py`.
    """
    arg_sets = [
        {"cells": 1442897, "steps": 1000, "safety": 1.0},
        {"cells": 5545233, "backend": "gpu", "steps": 1000, "safety": 1.0},
        {
            "cells": 531441,
            "conformal": "all",
            "interface_cells": 13806,
            "steps": 1000,
            "safety": 1.0,
        },
        {
            "cells": 3048625,
            "conformal": "tensor",
            "interface_cells": 44673,
            "steps": 1000,
            "safety": 1.0,
        },
        {
            "cells": 117649,
            "conformal": "pec",
            "interface_cells": 2903,
            "steps": 1000,
            "safety": 1.0,
        },
        {
            "cells": 912673,
            "conformal": "tensor",
            "interface_cells": 19841,
            "backend": "gpu",
            "steps": 1000,
            "safety": 1.0,
        },
        {
            "cells": 1442897,
            "dispersive_edges": 2091144,
            "n_poles": 3,
            "steps": 1000,
            "safety": 1.0,
        },
        {
            "cells": (95, 95, 3),
            "steps": 2000,
            "adjoint": {"design_edges": 5000, "store_bytes": 8},
        },
    ]

    for kw in arg_sets:
        est_default = estimate(**kw)
        est_explicit = estimate(modules=None, **kw)
        assert est_default == est_explicit
        assert est_default.host_bytes == est_explicit.host_bytes
        assert est_default.gpu_bytes == est_explicit.gpu_bytes
        assert est_default.seconds == est_explicit.seconds
        assert est_default.breakdown == est_explicit.breakdown


class _ToyModule(StepModule):
    """Test-only `StepModule` with known per-row memory formulas [B]."""

    name = "toy"

    @classmethod
    def estimate_bytes(cls, n_rows: int, dtype="float64", **params) -> dict:
        item = np.dtype(dtype).itemsize
        mult = int(params.get("mult", 1))
        return {
            "host": round(n_rows * 13 * item * mult),
            "device": round(n_rows * 5 * item * mult),
            "transient": round(n_rows * 19 * item * mult),
        }


def test_estimate_modules_adds_breakdown(monkeypatch):
    """
    `estimate(cells, modules=[(Toy, n, {})])` adds `"toy (module host)"` to
    `breakdown` equal to `n * bytes_per_row * factor`, raises `host_bytes` by at
    least that amount, halves the entry when `n_ranks=2`, and supports catalogue
    string resolution and GPU/transient contributions.
    """
    cells = (31, 29, 27)
    n_rows = 1500

    for dtype in ("float64", "complex128"):
        bytes_per_row = _ToyModule.estimate_bytes(1, dtype=dtype)["host"]
        base = estimate(
            cells,
            dtype=dtype,
            dispersive_edges=n_rows,
            safety=1.0,
        )
        est = estimate(
            cells,
            dtype=dtype,
            dispersive_edges=n_rows,
            safety=1.0,
            modules=[(_ToyModule, n_rows, {})],
        )
        # Derive `factor` from the existing "dispersive" entry computed in the same call
        factor = est.breakdown["dispersive"] / (n_rows * est_mod._DISPERSIVE_BYTES)
        expected_entry = n_rows * bytes_per_row * factor

        assert "toy (module host)" in est.breakdown
        assert est.breakdown["toy (module host)"] == expected_entry
        assert est.host_bytes - base.host_bytes >= expected_entry

        est_r2 = estimate(
            cells,
            dtype=dtype,
            dispersive_edges=n_rows,
            n_ranks=2,
            safety=1.0,
            modules=[(_ToyModule, n_rows, {})],
        )
        assert (
            est_r2.breakdown["toy (module host)"]
            == 0.5 * est.breakdown["toy (module host)"]
        )

        # GPU backend: device bytes are scaled by factor and added to gpu_bytes
        dev_per_row = _ToyModule.estimate_bytes(1, dtype=dtype)["device"]
        base_gpu = estimate(cells, dtype=dtype, backend="gpu", safety=1.0)
        est_gpu = estimate(
            cells,
            dtype=dtype,
            backend="gpu",
            safety=1.0,
            modules=[(_ToyModule, n_rows, {})],
        )
        assert est_gpu.gpu_bytes - base_gpu.gpu_bytes == n_rows * dev_per_row * factor

    # Transient peak domination when module transient bytes exceed steady solver margin
    huge_rows = 4_000_000
    base_small = estimate(15_625, safety=1.0)
    est_trans = estimate(
        15_625,
        safety=1.0,
        modules=[(_ToyModule, huge_rows, {})],
    )
    steady_total = base_small.host_bytes + est_trans.breakdown["toy (module host)"]
    assert est_trans.host_bytes > steady_total

    # Catalogue string lookup and unknown-module ValueError
    monkeypatch.setattr(
        sr, "module_catalogue", lambda: {"toy": _ToyModule}, raising=False
    )
    est_by_name = estimate(cells, safety=1.0, modules=[("toy", n_rows, {"mult": 2})])
    est_by_cls = estimate(
        cells, safety=1.0, modules=[(_ToyModule, n_rows, {"mult": 2})]
    )
    assert est_by_name == est_by_cls

    with pytest.raises(ValueError, match="no_such_module"):
        estimate(cells, modules=[("no_such_module", n_rows, {})])
