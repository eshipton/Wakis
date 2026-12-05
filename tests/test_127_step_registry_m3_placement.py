# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Milestone M3 placement tests for `StepRegistry` (D4 fix and single install point).

Covers:
- `late_only`: material registered after `SolverFIT3D.__init__` on a periodic
  solver installs `StepRegistry.step` into `solver._one_step_periodic` (inside
  `_one_step_with_periodic`), preserving the terminal periodic-copy invariant
  after every step.
- `init_and_late`: STL dispersive material registered during `__init__` plus a
  time-varying box added after `__init__` share a single composed step inside
  `solver._one_step_periodic` and preserve the periodic-copy invariant on the
  rows of both modules.
- `abc_xy_periodic_z`: with Mur ABC on `x`/`y` and periodic `z`, the composed
  step sits in `solver._one_step_backend` (inside both `_one_step_with_periodic`
  and `_one_step_with_abc`).
- `test_invariant_check_can_fail`: mutation control verifying that a post-step
  perturbation on plane-0 `Ex` (outside `_one_step_with_periodic`, matching the
  pre-M3 placement) is caught by the invariant helper.
"""

import warnings

import numpy as np

from wakis import GridFIT3D, SolverFIT3D
from wakis.dispersive import DispersiveMaterial, Lorentz
from wakis.step_registry import walk_base_slot
from wakis.time_varying import StepProfile, TimeVaryingMaterial

STEPS = 20
N_Z = 15


def _line_solver(
    n_z: int = N_Z,
    bc_xy: str = "periodic",
    nx: int = 2,
    ny: int = 2,
    stl_solids: dict | None = None,
    stl_materials: dict | None = None,
    stl_scale: float = 1.0,
) -> SolverFIT3D:
    """
    Build a periodic-`z` `SolverFIT3D` seeded with a spatial cosine mode in `Ex` [V/m].

    Parameters
    ----------
    n_z : int, optional
        Number of active cells along `z` [-]. Default is 15.
    bc_xy : str, optional
        Boundary condition along `x` and `y` (`"periodic"` or `"abc"`).
    nx, ny : int, optional
        Number of primal nodes along `x` and `y` [-]. Default is 2.
    stl_solids : dict or None, optional
        Optional mapping of STL solid names to file paths.
    stl_materials : dict or None, optional
        Optional mapping of STL solid names to material instances.
    stl_scale : float, optional
        STL coordinate scale factor [-]. Default is 1.0.

    Returns
    -------
    SolverFIT3D
        Initialized periodic-`z` solver with seeded `Ex` [V/m].
    """
    use_stl = stl_solids is not None
    grid = GridFIT3D(
        -0.05,
        0.05,
        -0.05,
        0.05,
        0.0,
        1.0,
        nx,
        ny,
        n_z + 1,
        stl_solids=stl_solids,
        stl_materials=stl_materials,
        stl_scale=stl_scale,
        verbose=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        solver = SolverFIT3D(
            grid,
            use_stl=use_stl,
            bc_low=[bc_xy, bc_xy, "periodic"],
            bc_high=[bc_xy, bc_xy, "periodic"],
            cfln=0.2,
            verbose=0,
        )
    dz_m = float(solver.grid.dz[0])
    k_z = 2.0 * np.pi * 3.0 / (n_z * dz_m)
    profile = np.cos(k_z * np.arange(n_z) * dz_m)
    solver.E[0, 0, :n_z, "x"] = profile
    if nx > 2 or ny > 2:
        solver.E[:-1, :-1, :n_z, "x"] = profile[None, None, :]
    return solver


def _plane0_x_rows(solver: SolverFIT3D) -> np.ndarray:
    """Return sorted `int64` flat indices of `Ex` edges on plane `z` index 0."""
    return np.arange(solver.Nx * solver.Ny, dtype=np.int64)


def _periodic_z_mismatch(solver: SolverFIT3D) -> float:
    """
    Return the maximum absolute periodic-copy mismatch on terminal `z` plane `-1` [V/m].

    Checks `ex[:, :, -1] == phase * ex[:, :, 0]` and
    `ey[:, :, -1] == phase * ey[:, :, 0]` with `phase = solver.bloch_phase[2]`.
    """
    ex = solver.E.to_matrix("x")
    ey = solver.E.to_matrix("y")
    phase = solver.bloch_phase[2]
    diff_x = np.max(np.abs(ex[:, :, -1] - phase * ex[:, :, 0]))
    diff_y = np.max(np.abs(ey[:, :, -1] - phase * ey[:, :, 0]))
    return float(max(diff_x, diff_y))


def test_late_only_periodic_placement_and_invariant(monkeypatch):
    """
    `late_only`: adding a `DispersiveMaterial` box after `SolverFIT3D.__init__`
    installs `StepRegistry.step` into `solver._one_step_periodic` (inside
    `_one_step_with_periodic`) and preserves the periodic-copy invariant on
    every step for 20 steps.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    solver = _line_solver()
    assert solver.step_registry.modules() == ()

    lorentz = DispersiveMaterial(
        eps_inf=1.0, poles=[Lorentz(1.5, 2.0 * np.pi * 3e8, 0.0)]
    )
    solver.add_dispersive_material(
        lorentz, center=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.2)
    )

    mods = solver.step_registry.modules()
    assert [m.name for m in mods] == ["dispersive_e"]
    assert np.intersect1d(mods[0].rows(), _plane0_x_rows(solver)).size > 0
    assert solver._one_step_periodic == solver.step_registry.step
    assert solver.one_step == solver._one_step_with_periodic

    for _ in range(STEPS):
        solver.one_step()
        ex = solver.E.to_matrix("x")
        ey = solver.E.to_matrix("y")
        phase = solver.bloch_phase[2]
        assert np.array_equal(ex[:, :, -1], phase * ex[:, :, 0])
        assert np.array_equal(ey[:, :, -1], phase * ey[:, :, 0])
        assert _periodic_z_mismatch(solver) == 0.0


def test_init_and_late_single_composed_step_inside_periodic(monkeypatch):
    """
    `init_and_late`: an STL `DispersiveMaterial` registered during `__init__`
    and a `TimeVaryingMaterial` box added after `__init__` share a single
    composed step in `solver._one_step_periodic` and preserve the periodic-copy
    invariant for 20 steps on the rows of both modules.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    lorentz = DispersiveMaterial(
        eps_inf=1.0, poles=[Lorentz(1.5, 2.0 * np.pi * 3e8, 0.0)]
    )
    solver = _line_solver(
        nx=4,
        ny=4,
        stl_solids={"Cavity": "tests/stl/001_cubic_cavity.stl"},
        stl_materials={"Cavity": lorentz},
        stl_scale=1.5,
    )
    assert [m.name for m in solver.step_registry.modules()] == ["dispersive_e"]
    assert solver._one_step_periodic == solver.step_registry.step
    assert solver.one_step == solver._one_step_with_periodic

    varying = TimeVaryingMaterial(eps_r=StepProfile(2.0, 2.0, t_switch=-1.0))
    solver.add_time_varying_material(
        varying, center=(0.0, -0.045, 0.0), size=(0.1, 0.01, 0.2)
    )

    mods = {m.name: m for m in solver.step_registry.modules()}
    assert list(mods) == ["dispersive_e", "time_varying_e"]
    assert solver._one_step_periodic == solver.step_registry.step
    assert solver.one_step == solver._one_step_with_periodic
    assert walk_base_slot(solver) == ("_one_step_periodic", solver.step_registry.step)

    plane0_x = _plane0_x_rows(solver)
    d_p0 = np.intersect1d(mods["dispersive_e"].rows(), plane0_x)
    t_p0 = np.intersect1d(mods["time_varying_e"].rows(), plane0_x)
    assert d_p0.size > 0
    assert t_p0.size > 0

    for _ in range(STEPS):
        solver.one_step()
        ex = solver.E.to_matrix("x")
        ey = solver.E.to_matrix("y")
        phase = solver.bloch_phase[2]
        assert np.array_equal(ex[:, :, -1], phase * ex[:, :, 0])
        assert np.array_equal(ey[:, :, -1], phase * ey[:, :, 0])
        assert _periodic_z_mismatch(solver) == 0.0


def test_abc_xy_periodic_z_installs_in_backend_slot(monkeypatch):
    """
    With Mur ABC on `x`/`y` and periodic `z`, a late-registered module installs
    `StepRegistry.step` into `solver._one_step_backend` (inside both
    `_one_step_with_periodic` and `_one_step_with_abc`) and preserves the
    periodic-copy invariant for 20 steps.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    solver = _line_solver(bc_xy="abc", nx=4, ny=4)
    lorentz = DispersiveMaterial(
        eps_inf=1.0, poles=[Lorentz(1.5, 2.0 * np.pi * 3e8, 0.0)]
    )
    solver.add_dispersive_material(
        lorentz, center=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.2)
    )

    mods = solver.step_registry.modules()
    assert [m.name for m in mods] == ["dispersive_e"]
    assert np.intersect1d(mods[0].rows(), _plane0_x_rows(solver)).size > 0
    assert solver.one_step == solver._one_step_with_periodic
    assert solver._one_step_periodic == solver._one_step_with_abc
    assert solver._one_step_backend == solver.step_registry.step
    assert walk_base_slot(solver) == ("_one_step_backend", solver.step_registry.step)

    for _ in range(STEPS):
        solver.one_step()
        ex = solver.E.to_matrix("x")
        ey = solver.E.to_matrix("y")
        phase = solver.bloch_phase[2]
        assert np.array_equal(ex[:, :, -1], phase * ex[:, :, 0])
        assert np.array_equal(ey[:, :, -1], phase * ey[:, :, 0])
        assert _periodic_z_mismatch(solver) == 0.0


def test_invariant_check_can_fail(monkeypatch):
    """
    Control: applying a post-step correction `ex[:, :, 0] *= 1.0 + 1e-3` outside
    `one_step()` (after the periodic terminal copy) makes `_periodic_z_mismatch`
    non-zero on every step.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    solver = _line_solver()
    lorentz = DispersiveMaterial(
        eps_inf=1.0, poles=[Lorentz(1.5, 2.0 * np.pi * 3e8, 0.0)]
    )
    solver.add_dispersive_material(
        lorentz, center=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.2)
    )
    assert (
        np.intersect1d(
            solver.step_registry.modules()[0].rows(), _plane0_x_rows(solver)
        ).size
        > 0
    )

    for _ in range(STEPS):
        solver.one_step()
        ex = solver.E.to_matrix("x")
        ex[:, :, 0] *= 1.0 + 1.0e-3
        assert _periodic_z_mismatch(solver) > 0.0
