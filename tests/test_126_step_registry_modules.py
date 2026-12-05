"""
Milestone M2a tests for the `tensor` step-registry module (`wakis.tensor_averaging`).

Covers:
- 37-step bit-for-bit equality between `WAKIS_STEP_COMPOSER="legacy"` and
  `WAKIS_STEP_COMPOSER="registry"` on the 13 x 11 x 7 PEC scenario, both
  standalone and with a second disjoint tensor region in both registration orders.
- Fourth-digit mutation control (`k = 1.0 + 1e-3`) verifying the equality test
  fails when the module strength is perturbed.
- Installer guard preservation (`(c)` check): existing guards raise the exact
  same exception class and message under `"legacy"` and `"registry"`.
- Inside-Mur (`_one_step_with_abc`) execution order and `TensorModule` methods
  (`rows`, `restrict`, `state`, `reset`, `transpose`).
"""

import numpy as np
import pytest

import wakis
from wakis.inverse import MaterialGrid
from wakis.step_registry import Phase, StepModule, walk_base_slot
import types
from wakis.dispersive import (
    Debye,
    DispersiveEModule,
    DispersiveMaterial,
    Drude,
    Lorentz,
)
from wakis.inverse.adjoint import _DispersiveTranspose
from scipy.sparse import coo_matrix
from wakis.dispersive import Debye, DispersiveMaterial, Lorentz
from wakis.tensor_dispersive import DispersiveNetwork, NetworkModule, NetworkTranspose
from wakis.dispersive import Debye, Lorentz
from wakis.nonlinear import KerrMaterial, NonlinearModule
from wakis.step_registry import (
    Phase,
    StepCompositionError,
    StepModule,
    StepOverlapWarning,
)
from scipy.constants import epsilon_0, mu_0
from wakis.step_registry import StepOverlapWarning
from wakis.time_varying import StepProfile, TimeVaryingDrude, TimeVaryingMaterial
from scipy.constants import c as c_light
from wakis.beam_fluid import BeamModule, BeamTranspose, LinearizedBeam


STEPS = 37


def _solver(monkeypatch, composer, bc_z="pec", cfln=0.5, dtype=float, conformal=False):
    """Build the 13 x 11 x 7 physical-cell solver with deterministic `default_rng(3)` seeding."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(
        -0.13,
        0.13,
        -0.11,
        0.11,
        -0.07,
        0.07,
        14,
        12,
        8,
        conformal="tensor" if conformal else False,
        verbose=0,
    )
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", bc_z],
        bc_high=["pec", "pec", bc_z],
        cfln=cfln,
        dtype=dtype,
        verbose=0,
    )
    rng = np.random.default_rng(3)
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        solver.E.array[:] = rng.standard_normal(
            solver.E.array.size
        ) + 1j * rng.standard_normal(solver.E.array.size)
        solver.H.array[:] = (
            rng.standard_normal(solver.H.array.size)
            + 1j * rng.standard_normal(solver.H.array.size)
        ) / 376.73
    else:
        solver.E.array[:] = rng.standard_normal(solver.E.array.size)
        solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _rho(nx=4, ny=4, nz=3):
    """Smooth radial density field in `[0.05, 0.95]` with non-axis-aligned gradients."""
    ux = np.linspace(-1.0, 1.0, nx)
    uy = np.linspace(-1.0, 1.0, ny)
    uz = np.linspace(-1.0, 1.0, nz)
    xg, yg, zg = np.meshgrid(ux, uy, uz, indexing="ij")
    return np.clip(
        0.5 + 0.4 * np.tanh(2.0 * (0.5 - np.sqrt(xg**2 + yg**2 + zg**2))),
        0.05,
        0.95,
    )


def _add_tensor(solver, k=1.0):
    """Apply the primary tensor-smoothed `MaterialGrid` in the lower-x half of the domain."""
    MaterialGrid(
        center=(0.0, 0.0, 0.0),
        size=(0.12, 0.10, 0.06),
        shape=(4, 4, 3),
        eps_min=1.0,
        eps_max=3.5 * k,
        smoothing="tensor",
    ).apply(solver, _rho(4, 4, 3))


def _add_disjoint_tensor_box(solver, k=1.0):
    """Apply a second disjoint tensor-smoothed `MaterialGrid` near the upper-x corner."""
    MaterialGrid(
        center=(0.085, 0.065, 0.0),
        size=(0.04, 0.04, 0.06),
        shape=(3, 3, 3),
        eps_min=1.0,
        eps_max=2.6 * k,
        smoothing="tensor",
    ).apply(solver, _rho(3, 3, 3))


def _leaves(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _leaves(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _leaves(value)
    elif isinstance(obj, np.ndarray):
        yield obj


def _state_arrays(solver):
    """Return float state arrays of all legacy `*_groups` lists on `solver`."""
    out = []
    for key, value in vars(solver).items():
        if key.endswith("_groups") and isinstance(value, list):
            for group in value:
                out.extend(a for a in _leaves(group) if a.dtype.kind == "f")
    return out


def _assert_same(a, b):
    assert np.array_equal(a.E.array, b.E.array)
    assert np.array_equal(a.H.array, b.H.array)
    sa, sb = _state_arrays(a), _state_arrays(b)
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        assert np.array_equal(x, y)


def _run_tensor(monkeypatch, composer, k=1.0, order=None):
    solver = _solver(monkeypatch, composer)
    if order is None:
        _add_tensor(solver, k)
    elif order == "module_first":
        _add_tensor(solver, k)
        _add_disjoint_tensor_box(solver)
    elif order == "other_first":
        _add_disjoint_tensor_box(solver)
        _add_tensor(solver, k)
    else:
        raise ValueError(f"Unknown order={order!r}")
    for _ in range(STEPS):
        solver.one_step()
    return solver


@pytest.mark.parametrize("order", [None, "module_first", "other_first"])
def test_tensor_registry_equals_legacy_bit_for_bit(monkeypatch, order):
    """
    Run 37 steps under `"legacy"` and `"registry"` composers (standalone and
    with a second disjoint tensor region in both add orders) and require
    bit-for-bit identical `E`, `H`, and state arrays.
    """
    legacy = _run_tensor(monkeypatch, "legacy", order=order)
    registry = _run_tensor(monkeypatch, "registry", order=order)
    assert [m.name for m in registry.step_registry.modules()] == ["tensor"]
    assert registry.one_step == registry.step_registry.step
    assert list(_leaves(registry.step_registry.state_dict())) == []
    _assert_same(legacy, registry)


@pytest.mark.parametrize("order", [None, "module_first", "other_first"])
def test_tensor_mutation_control_fourth_digit_breaks_equality(monkeypatch, order):
    """
    Mutation control: perturbing the tensor material strength in the fourth
    digit (`k = 1.0 + 1e-3`) on the registry solver must break `np.array_equal`.
    """
    legacy = _run_tensor(monkeypatch, "legacy", k=1.0, order=order)
    perturbed = _run_tensor(monkeypatch, "registry", k=1.0 + 1.0e-3, order=order)
    assert not np.array_equal(legacy.E.array, perturbed.E.array)
    assert not np.array_equal(legacy.H.array, perturbed.H.array)


def _capture_guard(fn):
    with pytest.raises(Exception) as exc_info:
        fn()
    return type(exc_info.value), str(exc_info.value)


def test_tensor_guards_match_between_legacy_and_registry(monkeypatch):
    """
    Check (c): existing installer and setup guards raise the exact same
    exception class and message under `"legacy"` and `"registry"` composers.
    """

    # 1. Complex-dtype guard in MaterialGrid._apply_tensor
    def _complex_guard(composer):
        s = _solver(monkeypatch, composer, dtype=np.complex128)
        _add_tensor(s)

    cls_leg, msg_leg = _capture_guard(lambda: _complex_guard("legacy"))
    cls_reg, msg_reg = _capture_guard(lambda: _complex_guard("registry"))
    assert cls_leg is NotImplementedError
    assert cls_reg is cls_leg
    assert msg_reg == msg_leg == "Tensor smoothing needs real fields."

    # 2. Stability bound guard (cfln=0.95 exceeds tensor dt_max)
    def _cfl_guard(composer):
        s = _solver(monkeypatch, composer, cfln=0.95)
        MaterialGrid(
            center=(0.0, 0.0, 0.0),
            size=(0.12, 0.10, 0.06),
            shape=(4, 4, 3),
            eps_min=1.0,
            eps_max=12.0,
            smoothing="tensor",
        ).apply(s, _rho(4, 4, 3))

    cls_leg, msg_leg = _capture_guard(lambda: _cfl_guard("legacy"))
    cls_reg, msg_reg = _capture_guard(lambda: _cfl_guard("registry"))
    assert cls_leg is ValueError
    assert cls_reg is cls_leg
    assert msg_reg == msg_leg
    assert "exceeds the stability bound" in msg_reg

    # 3. Apply-after-first-step guard in MaterialGrid.apply
    def _after_step_guard(composer):
        s = _solver(monkeypatch, composer)
        s.one_step()
        _add_tensor(s)

    cls_leg, msg_leg = _capture_guard(lambda: _after_step_guard("legacy"))
    cls_reg, msg_reg = _capture_guard(lambda: _after_step_guard("registry"))
    assert cls_leg is RuntimeError
    assert cls_reg is cls_leg
    assert msg_reg == msg_leg == "Apply the design before the first time step."


def test_tensor_runs_inside_mur_abc_wrapper(monkeypatch):
    """
    With `conformal="tensor"` and ABC on `z`, the tensor update must execute
    inside `_one_step_with_abc` (at `_one_step_backend`), matching both the
    legacy composer and a hand-written inside-Mur reference, while differing
    from an outside-Mur control (spec section 9.1).
    """

    # Place the tensor design across z so coupled edges touch z-plane k=1
    # read by the Mur boundary update at z=0.
    def _add_z_touching(solver):
        MaterialGrid(
            center=(0.0, 0.0, -0.03),
            size=(0.12, 0.10, 0.08),
            shape=(4, 4, 4),
            eps_min=1.0,
            eps_max=3.5,
            smoothing="tensor",
        ).apply(solver, _rho(4, 4, 4))

    leg = _solver(monkeypatch, "legacy", bc_z="abc", conformal=True)
    reg = _solver(monkeypatch, "registry", bc_z="abc", conformal=True)
    _add_tensor(leg)
    _add_tensor(reg)

    slot_name, slot_fn = walk_base_slot(reg)
    assert slot_name == "_one_step_backend"
    assert slot_fn == reg.step_registry.step
    assert reg.one_step == reg._one_step_with_abc

    for _ in range(STEPS):
        leg.one_step()
        reg.one_step()
    _assert_same(leg, reg)

    # Hand-written inside-Mur reference vs outside-Mur control when coupled
    # edges touch the z=1 plane read by the Mur boundary update at z=0.
    reg_z = _solver(monkeypatch, "registry", bc_z="abc", conformal=True)
    ref_in = _solver(monkeypatch, "legacy", bc_z="abc", conformal=True)
    ref_out = _solver(monkeypatch, "legacy", bc_z="abc", conformal=True)

    _add_z_touching(reg_z)
    _add_z_touching(ref_in)
    _add_z_touching(ref_out)

    ref_in.one_step = ref_in._one_step_with_abc
    ref_in._one_step_backend = ref_in._one_step
    ref_out.one_step = ref_out._one_step_with_abc
    ref_out._one_step_backend = ref_out._one_step

    for _ in range(15):
        reg_z.one_step()

        # Inside-Mur reference: capture E^n, capture ABC, bare step, tensor correct, apply ABC
        op_in = ref_in.tensor_operator
        e_old_in = ref_in.E.array[op_in.rows_dev]
        ref_in._capture_abc()
        ref_in._one_step()
        op_in.correct(ref_in, e_old_in)
        ref_in._apply_abc()

        # Outside-Mur control: capture E^n, full _one_step_with_abc, then tensor correct
        op_out = ref_out.tensor_operator
        e_old_out = ref_out.E.array[op_out.rows_dev]
        ref_out._one_step_with_abc()
        op_out.correct(ref_out, e_old_out)

    _assert_same(ref_in, reg_z)
    assert not np.array_equal(ref_in.E.array, ref_out.E.array)


def test_tensor_module_yield_restrict_reset_and_transpose(monkeypatch):
    """
    Verify `TensorModule` metadata, `rows()`, `restrict()` under a non-yield
    owner in both registration orders, `reset()`, and `transpose()`.
    """

    class _ClaimToy(StepModule):
        name = "claim_toy"
        phase = Phase.E_CONSTITUTIVE
        order = 0
        field = "E"
        owner_policy = "exclusive"
        star_policy = "own"

        def __init__(self, claimed_rows):
            self._rows = np.asarray(claimed_rows, dtype=np.int64)

        def rows(self):
            return self._rows

        def apply(self, ctx):
            pass

    s_a = _solver(monkeypatch, "registry")
    _add_tensor(s_a)
    mod_a = s_a.step_registry.modules()[0]
    full_rows = mod_a.rows().copy()
    assert full_rows.ndim == 1
    assert full_rows.dtype == np.int64
    assert full_rows.size > 0
    assert np.array_equal(full_rows, np.unique(full_rows))

    claimed = full_rows[:6].copy()
    claim_mod = s_a.step_registry.register(_ClaimToy(claimed))
    s_a.step_registry.compile()
    assert np.intersect1d(mod_a.rows(), claimed).size == 0

    # Reverse registration order: non-yield module first, then tensor
    s_b = _solver(monkeypatch, "registry")
    s_b.step_registry.register(_ClaimToy(claimed))
    _add_tensor(s_b)
    s_b.step_registry.compile()
    mod_b = next(m for m in s_b.step_registry.modules() if m.name == "tensor")
    assert np.array_equal(mod_a.rows(), mod_b.rows())

    # Step once, verify reset() clears last_increment, and check transpose()
    s_a.step_registry.unregister(claim_mod)
    s_a.one_step()
    assert s_a.tensor_operator.last_increment is not None
    s_a.step_registry.reset()
    assert s_a.tensor_operator.last_increment is None

    blocks = s_a.step_registry.transposes(s_a)
    assert len(blocks[Phase.E_CONSTITUTIVE]) == 1
    assert type(blocks[Phase.E_CONSTITUTIVE][0]).__name__ == "_TensorTranspose"


# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #


STEPS = 37


def _solver_b(monkeypatch, composer):
    """Build the 13 x 11 x 7 PEC test solver seeded with ``default_rng(3)``."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.5, verbose=0
    )
    rng = np.random.default_rng(3)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _disjoint_tensor_box_b(solver):
    """Attach a disjoint tensor-averaged design box in ``x in [0.07, 0.11]`` [m]."""
    MaterialGrid(
        center=(0.09, 0.0, 0.0),
        size=(0.04, 0.04, 0.04),
        shape=(2, 2, 2),
        eps_min=1.0,
        eps_max=2.0,
        smoothing="tensor",
    ).apply(solver, np.full((2, 2, 2), 0.5))


def _add_dispersive_and_sheet_b(solver, k=1.0, sheet_scale=1.0):
    """Add a Lorentz/Drude/Debye dispersive box and a conductive subcell sheet."""
    mat = DispersiveMaterial(
        2.0 * k,
        [
            Lorentz(1.5, 2.0 * np.pi * 3.5e9, 2.0 * np.pi * 0.4e9),
            Drude(2.0 * np.pi * 2.0e9, 2.0 * np.pi * 0.5e9),
            Debye(0.8, 1.0e-10),
        ],
        sigma=0.02,
    )
    solver.add_dispersive_material(
        mat, center=(-0.04, 0.0, 0.0), size=(0.06, 0.08, 0.06)
    )
    solver.add_sheet(sigma_s=0.01 * sheet_scale, normal="x", position=0.05)


def _leaves_b(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _leaves_b(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _leaves_b(value)
    elif isinstance(obj, np.ndarray):
        yield obj


def _state_arrays_b(solver):
    """Collect all floating-point ``ndarray`` leaves across ``*_groups`` attributes."""
    out = []
    for key, value in vars(solver).items():
        if key.endswith("_groups") and isinstance(value, list):
            for group in value:
                out.extend(a for a in _leaves_b(group) if a.dtype.kind == "f")
    return out


def _assert_same_b(a, b):
    assert np.array_equal(a.E.array, b.E.array)
    assert np.array_equal(a.H.array, b.H.array)
    sa, sb = _state_arrays_b(a), _state_arrays_b(b)
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        assert np.array_equal(x, y)


def _run_b(monkeypatch, composer, k=1.0, sheet_scale=1.0, order=None):
    solver = _solver_b(monkeypatch, composer)
    if order is None:
        _add_dispersive_and_sheet_b(solver, k=k, sheet_scale=sheet_scale)
    elif order == "module_first":
        _add_dispersive_and_sheet_b(solver, k=k, sheet_scale=sheet_scale)
        _disjoint_tensor_box_b(solver)
    elif order == "tensor_first":
        _disjoint_tensor_box_b(solver)
        _add_dispersive_and_sheet_b(solver, k=k, sheet_scale=sheet_scale)
    elif order == "sheet_first":
        solver.add_sheet(sigma_s=0.01 * sheet_scale, normal="x", position=0.05)
        mat = DispersiveMaterial(
            2.0 * k,
            [
                Lorentz(1.5, 2.0 * np.pi * 3.5e9, 2.0 * np.pi * 0.4e9),
                Drude(2.0 * np.pi * 2.0e9, 2.0 * np.pi * 0.5e9),
                Debye(0.8, 1.0e-10),
            ],
            sigma=0.02,
        )
        solver.add_dispersive_material(
            mat, center=(-0.04, 0.0, 0.0), size=(0.06, 0.08, 0.06)
        )
    else:
        raise ValueError(f"Unknown order {order!r}")
    for _ in range(STEPS):
        solver.one_step()
    return solver


def test_dispersive_e_declarations_and_rows(monkeypatch):
    """Verify table 3.4 declarations, union rows(), state(), reset(), and transpose()."""
    solver = _solver_b(monkeypatch, "registry")
    _add_dispersive_and_sheet_b(solver)
    mods = solver.step_registry.modules()
    assert len(mods) == 1
    mod = mods[0]
    assert isinstance(mod, DispersiveEModule)
    assert mod.name == "dispersive_e"
    assert mod.phase == Phase.E_CONSTITUTIVE
    assert mod.order == 20
    assert mod.field == "E"
    assert mod.owner_policy == "paint"
    assert mod.star_policy == "own"
    assert mod.backends == frozenset({"numpy", "cupy", "fused", "mkl"})
    assert mod.mpi == "replica"
    assert mod.halo == ()
    assert mod.is_linear is True
    assert mod.runs_inline is False
    assert mod.needs_clock is False
    assert mod.supports == {
        "tete": "scheme='tete' does not support dispersive (ADE) materials."
    }
    assert mod.rejects == {}

    expected_rows = np.unique(
        np.concatenate([g["idx_host"] for g in solver._dispersive_groups])
    )
    rows = mod.rows()
    assert rows.dtype == np.int64
    assert np.array_equal(rows, expected_rows)
    assert np.all(solver.ieps.toarray()[rows] != 0.0)

    for _ in range(5):
        solver.one_step()

    state = mod.state()
    assert set(state) == {"pL0_0", "pLold0_0", "pL0_1", "pLold0_1", "pD0_0"}
    g0 = solver._dispersive_groups[0]
    assert state["pL0_0"] is g0["lorentz"][0][3]
    assert state["pLold0_0"] is g0["lorentz"][0][4]
    assert state["pL0_1"] is g0["lorentz"][1][3]
    assert state["pLold0_1"] is g0["lorentz"][1][4]
    assert state["pD0_0"] is g0["debye"][0][2]

    saved = {k: v.copy() for k, v in state.items()}
    assert any(np.any(v != 0.0) for v in saved.values())
    solver.step_registry.reset()
    assert all(np.all(v == 0.0) for v in mod.state().values())
    solver.step_registry.set_state({f"dispersive_e.{k}": v for k, v in saved.items()})
    for k, v in saved.items():
        assert np.array_equal(mod.state()[k], v)

    tr = mod.transpose(None)
    assert isinstance(tr, _DispersiveTranspose)

    dummy_fused = types.SimpleNamespace(pre=[], post=[])
    hooks = mod.fused_hooks(dummy_fused)
    assert isinstance(hooks, tuple) and len(hooks) == 2
    assert callable(hooks[0]) and callable(hooks[1])
    assert mod.fused_hooks(None) is None


@pytest.mark.parametrize("order", [None, "sheet_first", "module_first", "tensor_first"])
def test_dispersive_e_equality_legacy_vs_registry(monkeypatch, order):
    """Run 37 steps under legacy and registry composers and require bit-for-bit equality."""
    legacy = _run_b(monkeypatch, "legacy", order=order)
    registry = _run_b(monkeypatch, "registry", order=order)
    assert [m.name for m in registry.step_registry.modules() if m.name != "tensor"] == [
        "dispersive_e"
    ]
    _assert_same_b(legacy, registry)


def test_dispersive_e_mutation_control_fourth_digit(monkeypatch):
    """Perturbing the module strength in the 4th digit must make the equality check fail."""
    legacy = _run_b(monkeypatch, "legacy", k=1.0)
    perturbed_box = _run_b(monkeypatch, "registry", k=1.0 + 1.0e-3)
    assert not np.array_equal(legacy.E.array, perturbed_box.E.array)
    assert not np.array_equal(legacy.H.array, perturbed_box.H.array)

    perturbed_sheet = _run_b(monkeypatch, "registry", sheet_scale=1.0 + 1.0e-3)
    assert not np.array_equal(legacy.E.array, perturbed_sheet.E.array)
    assert not np.array_equal(legacy.H.array, perturbed_sheet.H.array)


def _capture_guard_b(monkeypatch, fn):
    """Run ``fn(solver)`` under both composers and return ``(type, message)`` pairs."""
    results = {}
    for composer in ("legacy", "registry"):
        solver = _solver_b(monkeypatch, composer)
        with pytest.raises(Exception) as exc_info:
            fn(solver)
        results[composer] = (type(exc_info.value), str(exc_info.value))
    return results["legacy"], results["registry"]


def test_dispersive_e_installer_guards_match_between_composers(monkeypatch):
    """Verify existing installer guards raise identical exception types and messages."""
    mat = DispersiveMaterial(
        2.0,
        [Lorentz(1.5, 2.0 * np.pi * 3.5e9, 2.0 * np.pi * 0.4e9)],
        sigma=0.02,
    )

    # 1. scheme='tete' guard in add_dispersive_material
    def _tete_dispersive(solver):
        solver.scheme = "tete"
        solver.add_dispersive_material(
            mat, center=(-0.04, 0.0, 0.0), size=(0.06, 0.08, 0.06)
        )

    leg, reg = _capture_guard_b(monkeypatch, _tete_dispersive)
    assert leg == reg
    assert leg[0] is NotImplementedError
    assert "scheme='tete' does not support dispersive (ADE) materials." in leg[1]

    # 2. scheme='tete' guard in add_sheet / _register_sheet_group
    def _tete_sheet(solver):
        solver.scheme = "tete"
        solver.add_sheet(sigma_s=0.01, normal="x", position=0.05)

    leg, reg = _capture_guard_b(monkeypatch, _tete_sheet)
    assert leg == reg
    assert leg[0] is NotImplementedError
    assert "scheme='tete' does not support thin sheets." in leg[1]

    # 3. Non-DispersiveMaterial TypeError guard
    def _bad_type(solver):
        solver.add_dispersive_material("not_a_material")

    leg, reg = _capture_guard_b(monkeypatch, _bad_type)
    assert leg == reg
    assert leg[0] is TypeError
    assert leg[1] == "material must be a DispersiveMaterial"

    # 4. Unstable timestep ValueError guard in _check_dispersive_stable
    def _unstable(solver):
        unstable_mat = DispersiveMaterial(
            1.0,
            [Lorentz(1.0, 2.0 * np.pi * 1.0e12, 0.0)],
        )
        solver.add_dispersive_material(
            unstable_mat, center=(0.0, 0.0, 0.0), size=(0.04, 0.04, 0.04)
        )

    leg, reg = _capture_guard_b(monkeypatch, _unstable)
    assert leg == reg
    assert leg[0] is ValueError
    assert "is unstable for" in leg[1]

    # 5. Overlap with conformal dispersive_network guard in _add_dispersive_edges
    def _overlap_network(solver):
        idx_e, _ = solver._box_edges((-0.04, 0.0, 0.0), (0.06, 0.08, 0.06), dual=False)
        solver.dispersive_network = types.SimpleNamespace(rows=idx_e[:4])
        solver.add_dispersive_material(
            mat, center=(-0.04, 0.0, 0.0), size=(0.06, 0.08, 0.06)
        )

    leg, reg = _capture_guard_b(monkeypatch, _overlap_network)
    assert leg == reg
    assert leg[0] is NotImplementedError
    assert leg[1] == "Dispersive regions must not overlap conformal dispersive solids."

    # 6. add_sheet after time-stepping started guard
    def _sheet_after_step(solver):
        solver.one_step()
        solver.add_sheet(sigma_s=0.01, normal="x", position=0.05)

    leg, reg = _capture_guard_b(monkeypatch, _sheet_after_step)
    assert leg == reg
    assert leg[0] is RuntimeError
    assert leg[1] == "Call add_sheet before starting time-stepping."


# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #


STEPS = 37


def _solver_c(monkeypatch, composer, cfln=0.5):
    """
    Build a 13 x 11 x 7 cell PEC-walled `SolverFIT3D` with seeded `E` and `H`.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture used to set ``WAKIS_STEP_COMPOSER``.
    composer : str
        Step composer mode (``"legacy"`` or ``"registry"``).
    cfln : float, optional
        Courant factor [-]. Default is 0.5.

    Returns
    -------
    SolverFIT3D
        Initialized solver with deterministic ``E`` [V/m] and ``H`` [A/m].
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=cfln, verbose=0
    )
    rng = np.random.default_rng(3)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _rho_c():
    """Return smooth 4 x 4 x 3 nodal density array in [0.05, 0.95] [-]."""
    u = np.linspace(-1.0, 1.0, 4)
    z = np.linspace(-1.0, 1.0, 3)
    xg, yg, zg = np.meshgrid(u, u, z, indexing="ij")
    return np.clip(
        0.5 + 0.4 * np.tanh(2.0 * (0.5 - np.sqrt(xg**2 + yg**2 + zg**2))),
        0.05,
        0.95,
    )


def _add_network_c(solver, k=1.0):
    """Attach the conformal dispersive sub-capacitor network with scale ``k``."""
    omega_0 = 2.0 * np.pi * 2.0e9
    mat = DispersiveMaterial(
        1.8 * k,
        [Lorentz(0.6, omega_0, 0.05 * omega_0), Debye(0.4, 1.0 / omega_0)],
        sigma=0.01,
    )
    MaterialGrid(
        center=(0.0, 0.0, 0.0),
        size=(0.12, 0.10, 0.06),
        shape=(4, 4, 3),
        eps_min=1.2,
        material=mat,
        smoothing="tensor",
    ).apply(solver, _rho_c())


def _add_disjoint_tensor_box_c(solver):
    """Attach a disjoint tensor-averaged box on ``x in [0.07, 0.11]`` [m]."""
    MaterialGrid(
        center=(0.09, 0.0, 0.0),
        size=(0.04, 0.04, 0.04),
        shape=(2, 2, 2),
        eps_min=1.0,
        eps_max=2.0,
        smoothing="tensor",
    ).apply(solver, np.full((2, 2, 2), 0.5))


def _network_state_arrays_c(solver):
    """Return the ordered list of live auxiliary arrays of ``dispersive_network``."""
    net = solver.dispersive_network
    return [net.u, *net.pL, *net.pL_old, *net.pD]


def _run_network_c(monkeypatch, composer, k=1.0, order=None):
    """Build and advance the network scenario for ``STEPS`` time steps."""
    solver = _solver_c(monkeypatch, composer)
    if order is None:
        _add_network_c(solver, k=k)
    elif order == "network_first":
        _add_network_c(solver, k=k)
        _add_disjoint_tensor_box_c(solver)
    elif order == "tensor_first":
        _add_disjoint_tensor_box_c(solver)
        _add_network_c(solver, k=k)
    else:
        raise ValueError(f"Unknown order={order!r}")
    for _ in range(STEPS):
        solver.one_step()
    return solver


def _assert_network_equal_c(solver_a, solver_b):
    """Assert bitwise equality of ``E``, ``H``, and all network state arrays."""
    assert np.array_equal(solver_a.E.array, solver_b.E.array)
    assert np.array_equal(solver_a.H.array, solver_b.H.array)
    state_a = _network_state_arrays_c(solver_a)
    state_b = _network_state_arrays_c(solver_b)
    assert len(state_a) == len(state_b) > 0
    for arr_a, arr_b in zip(state_a, state_b):
        assert np.array_equal(arr_a, arr_b)


def test_network_composer_equality_and_declarations(monkeypatch):
    """
    Verify that ``"legacy"`` and ``"registry"`` composers produce identical
    ``E``, ``H``, and auxiliary state arrays after 37 steps, and check
    `NetworkModule` declarations, state mapping, reset, and transpose block.
    """
    legacy = _run_network_c(monkeypatch, "legacy")
    registry = _run_network_c(monkeypatch, "registry")
    _assert_network_equal_c(legacy, registry)

    mods = registry.step_registry.modules()
    assert len(mods) == 1
    mod = mods[0]
    assert isinstance(mod, NetworkModule)
    assert mod.name == "network"
    assert mod.phase == Phase.E_CONSTITUTIVE
    assert mod.order == 30
    assert mod.field == "E"
    assert mod.owner_policy == "exclusive"
    assert mod.star_policy == "own"
    assert mod.backends == frozenset({"numpy", "cupy"})
    assert mod.mpi == "none"
    assert mod.is_linear is True
    assert mod.runs_inline is False
    assert mod.needs_clock is False
    assert mod.fused_hooks(None) is None
    assert isinstance(mod.transpose(None), NetworkTranspose)

    rows = mod.rows()
    assert rows.dtype == np.int64
    assert np.array_equal(rows, np.unique(rows))
    assert np.array_equal(rows, registry.dispersive_network.rows)

    state_dict = registry.step_registry.state_dict()
    live_arrays = _network_state_arrays_c(registry)
    assert len(state_dict) == len(live_arrays)
    for val, live in zip(state_dict.values(), live_arrays):
        assert val is live

    saved = {k: v.copy() for k, v in state_dict.items()}
    registry.step_registry.reset()
    for arr in _network_state_arrays_c(registry):
        assert not np.any(arr)
    registry.step_registry.set_state(saved)
    for key, arr in registry.step_registry.state_dict().items():
        assert np.array_equal(arr, saved[key])


@pytest.mark.parametrize("order", ["network_first", "tensor_first"])
def test_network_composer_equality_with_disjoint_tensor_box(monkeypatch, order):
    """
    Verify bitwise equality between ``"legacy"`` and ``"registry"`` composers
    after 37 steps in both registration orders with a disjoint tensor box.
    """
    legacy = _run_network_c(monkeypatch, "legacy", order=order)
    registry = _run_network_c(monkeypatch, "registry", order=order)
    _assert_network_equal_c(legacy, registry)


def test_network_mutation_control_fourth_digit(monkeypatch):
    """
    Mutation control: perturbing the network material strength in the fourth
    digit (``1 + 1e-3``) must cause the 37-step equality check to fail.
    """
    legacy = _run_network_c(monkeypatch, "legacy", k=1.0)
    perturbed = _run_network_c(monkeypatch, "registry", k=1.0 + 1.0e-3)
    assert not np.array_equal(legacy.E.array, perturbed.E.array)
    assert not np.array_equal(
        legacy.dispersive_network.u, perturbed.dispersive_network.u
    )


def test_network_existing_guards_match_between_composers(monkeypatch):
    """
    Verify that existing installer guards raise the exact same exception type
    and message under both ``"legacy"`` and ``"registry"`` composers.
    """
    # 1. Stability bound guard in MaterialGrid._apply_network
    caught_stability = {}
    for composer in ("legacy", "registry"):
        solver = _solver_c(monkeypatch, composer, cfln=0.5)
        omega_unstable = 2.0 / float(solver.dt)
        mat_unstable = DispersiveMaterial(1.8, [Lorentz(0.6, omega_unstable, 0.0)])
        design = MaterialGrid(
            center=(0.0, 0.0, 0.0),
            size=(0.12, 0.10, 0.06),
            shape=(4, 4, 3),
            eps_min=1.2,
            material=mat_unstable,
            smoothing="tensor",
        )
        with pytest.raises(
            ValueError,
            match="violates the stability bound of the dispersive tensor design",
        ) as exc_info:
            design.apply(solver, _rho_c())
        caught_stability[composer] = (type(exc_info.value), str(exc_info.value))
    assert caught_stability["legacy"] == caught_stability["registry"]

    # 2. Duplicate dispersive network guard in MaterialGrid._apply_network
    caught_dup = {}
    for composer in ("legacy", "registry"):
        solver = _solver_c(monkeypatch, composer)
        _add_network_c(solver)
        with pytest.raises(
            NotImplementedError,
            match="A dispersive tensor design cannot be combined with conformal dispersive solids.",
        ) as exc_info:
            _add_network_c(solver)
        caught_dup[composer] = (type(exc_info.value), str(exc_info.value))
    assert caught_dup["legacy"] == caught_dup["registry"]

    # 3. PEC edge guard in DispersiveNetwork.__init__
    caught_pec = {}
    for composer in ("legacy", "registry"):
        solver = _solver_c(monkeypatch, composer)
        solver.ieps.array[0] = 0.0
        b_map = coo_matrix(([1.0], ([0], [0])), shape=(1, 1))
        c_map = coo_matrix(([1.0], ([0], [0])), shape=(1, 1))
        mat = DispersiveMaterial(1.5, [Debye(0.2, 1.0e-10)])
        with pytest.raises(
            ValueError,
            match=r"Dispersive network on edges with ieps = 0 \(PEC\)\.",
        ) as exc_info:
            DispersiveNetwork(
                solver,
                rows=np.array([0], dtype=np.int64),
                b_map=b_map,
                c_map=c_map,
                eps_inf=np.array([1.5]),
                materials=[mat],
                members=[(np.array([0], dtype=np.int64), np.array([1.0]))],
            )
        caught_pec[composer] = (type(exc_info.value), str(exc_info.value))
    assert caught_pec["legacy"] == caught_pec["registry"]


STEPS = 37


def _solver_d(monkeypatch, composer, **kwargs):
    """Build a 13 x 11 x 7 cell `SolverFIT3D` with seeded `E` [V/m] and `H` [A/m]."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    bc = kwargs.pop("bc", "pec")
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=[bc] * 3,
        bc_high=[bc] * 3,
        cfln=0.5,
        verbose=0,
        **kwargs,
    )
    rng = np.random.default_rng(3)
    if np.iscomplexobj(solver.E.array):
        solver.E.array[:] = rng.standard_normal(
            solver.E.array.size
        ) + 1j * rng.standard_normal(solver.E.array.size)
        solver.H.array[:] = (
            rng.standard_normal(solver.H.array.size)
            + 1j * rng.standard_normal(solver.H.array.size)
        ) / 376.73
    else:
        solver.E.array[:] = rng.standard_normal(solver.E.array.size)
        solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _disjoint_tensor_box_d(solver):
    """Attach a disjoint tensor subpixel-averaging box in `x in [0.07, 0.11]` m."""
    MaterialGrid(
        center=(0.09, 0.0, 0.0),
        size=(0.04, 0.04, 0.04),
        shape=(2, 2, 2),
        eps_min=1.0,
        eps_max=2.0,
        smoothing="tensor",
    ).apply(solver, np.full((2, 2, 2), 0.5))


def _add_nonlinear_d(solver, k=1.0):
    """Attach a Kerr/Raman nonlinear box with Lorentz and Debye linear poles."""
    dt_s = float(solver.dt)
    mat = KerrMaterial(
        eps_inf=2.25,
        chi3=1.0e-2 * k,
        poles=[
            Lorentz(delta_eps=0.2, omega_0=2.0 * np.pi * 1.0e9, gamma=1.0e8),
            Debye(delta_eps=0.1, tau=20.0 * dt_s),
        ],
        f_R=0.18,
        tau_1=10.0 * dt_s,
        tau_2=30.0 * dt_s,
    )
    solver.add_nonlinear_material(mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06))


def _leaves_d(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _leaves_d(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _leaves_d(value)
    elif isinstance(obj, np.ndarray):
        yield obj


def _state_arrays_d(solver):
    """Return all float arrays stored inside `solver.*_groups`."""
    out = []
    for key, value in vars(solver).items():
        if key.endswith("_groups") and isinstance(value, list):
            for group in value:
                out.extend(a for a in _leaves_d(group) if a.dtype.kind == "f")
    return out


def _run_nonlinear_d(monkeypatch, composer, k=1.0, order=None):
    solver = _solver_d(monkeypatch, composer)
    if order is None:
        _add_nonlinear_d(solver, k=k)
    elif order == "module_first":
        _add_nonlinear_d(solver, k=k)
        _disjoint_tensor_box_d(solver)
    else:
        _disjoint_tensor_box_d(solver)
        _add_nonlinear_d(solver, k=k)
    for _ in range(STEPS):
        solver.one_step()
    return solver


def _assert_same_d(a, b):
    assert np.array_equal(a.E.array, b.E.array)
    assert np.array_equal(a.H.array, b.H.array)
    sa, sb = _state_arrays_d(a), _state_arrays_d(b)
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        assert np.array_equal(x, y)


def test_nonlinear_module_declarations_state_and_restrict(monkeypatch):
    """
    Verify table 3.4 declarations for `NonlinearModule`, live `state_dict()`
    references, `reset()` / `set_state()` round-trip, `supports["adjoint"]`,
    and `restrict()` under `paint` overlap.
    """
    solver = _run_nonlinear_d(monkeypatch, "registry")
    mods = solver.step_registry.modules()
    assert len(mods) == 1
    mod = mods[0]
    assert isinstance(mod, NonlinearModule)
    assert mod.name == "nonlinear"
    assert mod.phase == Phase.E_CONSTITUTIVE
    assert mod.order == 40
    assert mod.field == "E"
    assert mod.owner_policy == "paint"
    assert mod.star_policy == "own"
    assert mod.backends == frozenset({"numpy", "cupy"})  # chi2 C-M3: CuPy (unfused)
    assert mod.mpi == "replica"
    assert mod.halo == ("E",)  # M4: one coalesced E exchange
    assert mod.is_linear is False
    assert mod.runs_inline is False
    assert mod.needs_clock is False
    assert (
        mod.supports.get("adjoint")
        == "tangent-linear transpose not implemented (spec 5.3, M7)"
    )
    assert mod.fused_hooks(object()) is None
    assert mod.transpose(object()) is None

    with pytest.raises(
        StepCompositionError,
        match=r"tangent-linear transpose not implemented \(spec 5\.3, M7\)",
    ):
        solver.step_registry.transposes(object())

    rows = mod.rows()
    assert rows.dtype == np.int64
    assert np.array_equal(rows, np.unique(rows))
    assert rows.size > 0

    group_arrays = _state_arrays_d(solver)
    state = solver.step_registry.state_dict()
    leaves = list(_leaves_d(state))
    assert leaves and all(any(x is g for g in group_arrays) for x in leaves)

    saved = {k: v.copy() for k, v in state.items()}
    assert any(np.any(v != 0.0) for v in saved.values())
    solver.step_registry.reset()
    assert all(not np.any(v) for v in solver.step_registry.state_dict().values())
    solver.step_registry.set_state(saved)
    for k, v in solver.step_registry.state_dict().items():
        assert np.array_equal(v, saved[k])

    # Paint overlap restricts NonlinearModule rows cleanly
    class _LaterPaint(StepModule):
        name = "later_paint"
        phase = Phase.E_CONSTITUTIVE
        order = 50
        field = "E"
        owner_policy = "paint"
        star_policy = "own"

        def __init__(self, claimed):
            self._rows = np.asarray(claimed, dtype=np.int64)

        def rows(self):
            return self._rows

    lost = rows[:5].copy()
    with pytest.warns(StepOverlapWarning):
        solver.step_registry.register(_LaterPaint(lost))
    assert np.array_equal(mod.rows(), np.setdiff1d(rows, lost))


def test_nonlinear_registry_equals_legacy_bit_for_bit(monkeypatch):
    """Run the Kerr/Raman scenario for 37 steps and require bit-for-bit equality."""
    _assert_same_d(
        _run_nonlinear_d(monkeypatch, "legacy"),
        _run_nonlinear_d(monkeypatch, "registry"),
    )


@pytest.mark.parametrize("order", ["module_first", "tensor_first"])
def test_nonlinear_both_add_orders_with_disjoint_tensor_box(monkeypatch, order):
    """Require bit-for-bit equality with a disjoint tensor box in both add orders."""
    _assert_same_d(
        _run_nonlinear_d(monkeypatch, "legacy", order=order),
        _run_nonlinear_d(monkeypatch, "registry", order=order),
    )


def test_nonlinear_mutation_control_fourth_digit_breaks_equality(monkeypatch):
    """Perturbing `chi3` by `1 + 1e-3` in the fourth digit must fail equality."""
    legacy = _run_nonlinear_d(monkeypatch, "legacy")
    perturbed = _run_nonlinear_d(monkeypatch, "registry", k=1.0 + 1.0e-3)
    assert not np.array_equal(legacy.E.array, perturbed.E.array)


def _capture_guard_d(fn):
    with pytest.raises(Exception) as exc_info:
        fn()
    return type(exc_info.value), str(exc_info.value)


@pytest.mark.parametrize(
    "case",
    [
        "invalid_type",
        "tete_scheme",
        "legacy_tfsf",
        "fused",
        "complex_dtype",
        "unstable_dt",
    ],
)
def test_nonlinear_installer_guards_match_between_composers(monkeypatch, case):
    """
    Verify (c): every existing installer guard in `add_nonlinear_material` /
    `_check_nonlinear_supported_and_stable` raises the exact same exception type
    and message under both ``legacy`` and ``registry`` composers.
    """
    results = []
    for composer in ("legacy", "registry"):
        if case == "invalid_type":
            solver = _solver_d(monkeypatch, composer)
            results.append(
                _capture_guard_d(lambda s=solver: s.add_nonlinear_material("not_a_mat"))
            )
        elif case == "tete_scheme":
            solver = _solver_d(monkeypatch, composer, scheme="tete", dt=1.0e-11)
            mat = KerrMaterial(eps_inf=2.25, chi3=1.0e-2)
            results.append(
                _capture_guard_d(lambda s=solver, m=mat: s.add_nonlinear_material(m))
            )
        elif case == "legacy_tfsf":
            # chi2 C-M3: use_gpu is supported (CuPy); the legacy TFSF block is refused
            solver = _solver_d(monkeypatch, composer)
            solver.source_type = "tfsf"
            mat = KerrMaterial(eps_inf=2.25, chi3=1.0e-2)
            results.append(
                _capture_guard_d(lambda s=solver, m=mat: s.add_nonlinear_material(m))
            )
        elif case == "fused":
            solver = _solver_d(monkeypatch, composer)
            solver.fused = True
            mat = KerrMaterial(eps_inf=2.25, chi3=1.0e-2)
            results.append(
                _capture_guard_d(lambda s=solver, m=mat: s.add_nonlinear_material(m))
            )
        elif case == "complex_dtype":
            solver = _solver_d(monkeypatch, composer, dtype=np.complex128)
            mat = KerrMaterial(eps_inf=2.25, chi3=1.0e-2)
            results.append(
                _capture_guard_d(lambda s=solver, m=mat: s.add_nonlinear_material(m))
            )
        elif case == "unstable_dt":
            solver = _solver_d(monkeypatch, composer)
            # courant = 0.5 > sqrt(eps_inf) = 0.2 -> unstable
            mat = KerrMaterial(eps_inf=0.04, chi3=1.0e-2)
            results.append(
                _capture_guard_d(lambda s=solver, m=mat: s.add_nonlinear_material(m))
            )

    (type_leg, msg_leg), (type_reg, msg_reg) = results
    assert type_leg is type_reg
    assert msg_leg == msg_reg
    expected_types = {
        "invalid_type": TypeError,
        "tete_scheme": NotImplementedError,
        "legacy_tfsf": NotImplementedError,
        "fused": NotImplementedError,
        "complex_dtype": NotImplementedError,
        "unstable_dt": ValueError,
    }
    assert issubclass(type_leg, expected_types[case])
    assert len(msg_leg) > 0


# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #


STEPS = 37


def _solver_e(monkeypatch, composer, cfln=0.5, scheme="yee"):
    """
    Build a 13 x 11 x 7 cell ``SolverFIT3D`` with seeded initial fields.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture used to set ``WAKIS_STEP_COMPOSER``.
    composer : {"legacy", "registry"}
        Active step composer name.
    cfln : float, optional
        Courant number [-]. Default is 0.5.
    scheme : {"yee", "tete"}, optional
        Time-stepping scheme. Default is ``"yee"``.

    Returns
    -------
    wakis.SolverFIT3D
        Initialized solver with deterministic ``E`` [V/m] and ``H`` [A/m].
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        cfln=cfln,
        scheme=scheme,
        verbose=0,
    )
    rng = np.random.default_rng(3)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _disjoint_tensor_box_e(solver):
    """Apply a disjoint subpixel tensor box on ``x in [0.07, 0.11]`` [m]."""
    MaterialGrid(
        center=(0.09, 0.0, 0.0),
        size=(0.04, 0.04, 0.04),
        shape=(2, 2, 2),
        eps_min=1.0,
        eps_max=2.0,
        smoothing="tensor",
    ).apply(solver, np.full((2, 2, 2), 0.5))


def _add_time_varying_e(solver, k=1.0):
    """
    Register a combined electric and magnetic `TimeVaryingMaterial` box.

    Parameters
    ----------
    solver : wakis.SolverFIT3D
        Target solver instance.
    k : float, optional
        Multiplicative scale factor on the initial permittivity [-]. Default is 1.0.
    """
    t_switch_s = 2.0 * float(solver.dt)
    omega_0 = 2.0 * np.pi * 1.0e9
    mat = TimeVaryingMaterial(
        eps_r=StepProfile(1.5 * k, 2.5, t_switch=t_switch_s),
        sigma=StepProfile(0.0, 0.01, t_switch=t_switch_s),
        mu_r=StepProfile(1.5, 2.5, t_switch=t_switch_s),
        sigma_m=StepProfile(0.0, 0.01 * mu_0 / epsilon_0, t_switch=t_switch_s),
        poles=[
            TimeVaryingDrude(
                omega_p=StepProfile(0.0, omega_0, t_switch=t_switch_s), gamma=1.0e8
            ),
            Debye(delta_eps=0.3, tau=5.0 * float(solver.dt)),
        ],
    )
    solver.add_time_varying_material(
        mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
    )


def _leaves_e(obj):
    """Yield every `numpy.ndarray` leaf inside nested dicts/lists/tuples."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _leaves_e(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _leaves_e(value)
    elif isinstance(obj, np.ndarray):
        yield obj


def _state_arrays_e(solver):
    """Return all float `numpy.ndarray` leaves of ``*_groups`` on ``solver``."""
    out = []
    for key, value in vars(solver).items():
        if key.endswith("_groups") and isinstance(value, list):
            for group in value:
                out.extend(a for a in _leaves_e(group) if a.dtype.kind == "f")
    return out


def _run_time_varying_e(monkeypatch, composer, k=1.0, order=None):
    """Run the `time_varying_e` scenario for ``STEPS`` steps under ``composer``."""
    solver = _solver_e(monkeypatch, composer)
    if order is None:
        _add_time_varying_e(solver, k)
    elif order == "module_first":
        _add_time_varying_e(solver, k)
        _disjoint_tensor_box_e(solver)
    else:
        _disjoint_tensor_box_e(solver)
        _add_time_varying_e(solver, k)
    for _ in range(STEPS):
        solver.one_step()
    return solver


def _assert_same_e(a, b):
    """Assert bit-for-bit equality of ``E``, ``H``, and all group state arrays."""
    assert np.array_equal(a.E.array, b.E.array)
    assert np.array_equal(a.H.array, b.H.array)
    sa, sb = _state_arrays_e(a), _state_arrays_e(b)
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        assert np.array_equal(x, y)


@pytest.mark.parametrize("order", [None, "module_first", "tensor_first"])
def test_time_varying_e_legacy_and_registry_equal_bit_for_bit(monkeypatch, order):
    """
    Running the `time_varying_e` scenario for 37 steps under ``legacy`` and
    ``registry`` composers produces bit-for-bit identical ``E``, ``H``, and
    group state arrays, both standalone and in both add orders with a disjoint
    tensor box.
    """
    leg = _run_time_varying_e(monkeypatch, "legacy", order=order)
    reg = _run_time_varying_e(monkeypatch, "registry", order=order)
    _assert_same_e(leg, reg)
    assert [m.name for m in reg.step_registry.modules() if m.name != "tensor"] == [
        "time_varying_e"
    ]
    assert reg._tv_step == STEPS
    assert reg.nstep == STEPS


def test_time_varying_e_mutation_control_fourth_digit_fails(monkeypatch):
    """
    Perturbing the `time_varying_e` initial permittivity in the fourth digit
    (``1 + 1e-3``) breaks bit-for-bit equality between ``legacy`` and ``registry``.
    """
    leg = _run_time_varying_e(monkeypatch, "legacy", k=1.0)
    reg_perturbed = _run_time_varying_e(monkeypatch, "registry", k=1.0 + 1.0e-3)
    assert not np.array_equal(leg.E.array, reg_perturbed.E.array)
    assert not np.array_equal(leg.H.array, reg_perturbed.H.array)


@pytest.mark.parametrize(
    "case",
    [
        "invalid_material_type",
        "cfl_instability",
        "scheme_tete",
        "use_mpi",
        "use_gpu",
        "fused",
        "conformal_dispersive_overlap",
        "bypassed_update_e_with_magnetic",
    ],
)
def test_time_varying_e_guards_match_between_legacy_and_registry(monkeypatch, case):
    """
    Every existing guard on the `time_varying_e` installer and stepping path
    raises the exact same exception type and message under both ``legacy`` and
    ``registry`` composers (check (c)).
    """
    caught = {}
    for composer in ("legacy", "registry"):
        if case == "invalid_material_type":
            solver = _solver_e(monkeypatch, composer)
            with pytest.raises(TypeError) as exc_info:
                solver.add_time_varying_material("not_a_material")
        elif case == "cfl_instability":
            solver = _solver_e(monkeypatch, composer, cfln=0.6)
            dt_s = float(solver.dt)
            bad = TimeVaryingMaterial(eps_r=StepProfile(2.0, 0.2, t_switch=dt_s))
            with pytest.raises(ValueError) as exc_info:
                solver.add_time_varying_material(bad)
        elif case == "scheme_tete":
            solver = _solver_e(monkeypatch, composer)
            solver.scheme = "tete"
            mat = TimeVaryingMaterial(eps_r=StepProfile(1.5, 2.5, t_switch=0.0))
            with pytest.raises(NotImplementedError) as exc_info:
                solver.add_time_varying_material(mat)
        elif case == "use_mpi":
            solver = _solver_e(monkeypatch, composer)
            solver.use_mpi = True
            mat = TimeVaryingMaterial(eps_r=StepProfile(1.5, 2.5, t_switch=0.0))
            with pytest.raises(NotImplementedError) as exc_info:
                solver.add_time_varying_material(mat)
        elif case == "use_gpu":
            solver = _solver_e(monkeypatch, composer)
            solver.use_gpu = True
            mat = TimeVaryingMaterial(eps_r=StepProfile(1.5, 2.5, t_switch=0.0))
            with pytest.raises(NotImplementedError) as exc_info:
                solver.add_time_varying_material(mat)
        elif case == "fused":
            solver = _solver_e(monkeypatch, composer)
            solver.fused = True
            mat = TimeVaryingMaterial(eps_r=StepProfile(1.5, 2.5, t_switch=0.0))
            with pytest.raises(NotImplementedError) as exc_info:
                solver.add_time_varying_material(mat)
        elif case == "conformal_dispersive_overlap":
            solver = _solver_e(monkeypatch, composer)
            omega_0 = 2.0 * np.pi * 2.0e9
            disp = DispersiveMaterial(1.8, [Lorentz(0.6, omega_0, 0.05 * omega_0)])
            MaterialGrid(
                center=(0.0, 0.0, 0.0),
                size=(0.10, 0.08, 0.06),
                shape=(2, 2, 2),
                eps_min=1.2,
                material=disp,
                smoothing="tensor",
            ).apply(solver, np.full((2, 2, 2), 0.5))
            mat = TimeVaryingMaterial(eps_r=StepProfile(1.5, 2.5, t_switch=0.0))
            with pytest.raises(NotImplementedError) as exc_info:
                solver.add_time_varying_material(
                    mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
                )
        elif case == "bypassed_update_e_with_magnetic":
            solver = _solver_e(monkeypatch, composer)
            mat = TimeVaryingMaterial(mu_r=StepProfile(1.5, 2.5, t_switch=0.0))
            solver.add_time_varying_material(
                mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
            )
            # Replace the base step with a no-op that bypasses `_update_E`
            if composer == "legacy":
                solver._one_step_nontv = lambda: None
            else:
                solver.step_registry.base = lambda: None
            with pytest.raises(NotImplementedError) as exc_info:
                solver.one_step()
        caught[composer] = (type(exc_info.value), str(exc_info.value))

    assert caught["legacy"][0] is caught["registry"][0]
    assert caught["legacy"][1] == caught["registry"][1]
    assert caught["registry"][1] != ""


def test_time_varying_e_state_reset_restrict_and_verify_reads(monkeypatch):
    """
    Verify ``state_dict()``, ``set_state()``, ``reset()``, ``restrict()``, and
    ``verify_reads(steps=3)`` on `TimeVaryingEModule`.
    """
    solver = _solver_e(monkeypatch, "registry")
    _add_time_varying_e(solver, k=1.0)
    mod = solver.step_registry.modules()[0]

    # verify_reads must report zero undeclared foreign E* reads
    report = solver.step_registry.verify_reads(steps=3)
    assert report == [("time_varying_e", 0)]
    assert solver.step_registry.n_steps == 3
    assert solver._tv_step == 3

    # Save state, reset, and restore via step_registry
    state = solver.step_registry.state_dict()
    assert set(state) == {
        "time_varying_e.g0.drude0.p",
        "time_varying_e.g0.drude0.p_old",
        "time_varying_e.g0.debye0.p",
    }
    saved = {k: v.copy() for k, v in state.items()}
    assert any(np.any(v != 0.0) for v in saved.values())

    solver.step_registry.reset()
    assert solver.step_registry.n_steps == 0
    assert solver._tv_step == 0
    for arr in solver.step_registry.state_dict().values():
        assert not np.any(arr)

    solver.step_registry.set_state(saved)
    for k, arr in solver.step_registry.state_dict().items():
        assert np.array_equal(arr, saved[k])

    # Restricting a subset of rows shrinks rows() and group arrays accordingly
    from tests.acceptance.test_step_registry_core_accept import Toy

    orig_rows = mod.rows().copy()
    lost = orig_rows[:5]
    with pytest.warns(StepOverlapWarning):
        solver.step_registry.register(Toy("late_paint", lost, 0.5, policy="paint"))
    assert np.array_equal(mod.rows(), orig_rows[5:])


# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #


STEPS = 37


def _solver_f(monkeypatch, composer, bc_z="pec"):
    """Build a 13 x 11 x 7 cell `SolverFIT3D` with deterministic seeded fields."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", bc_z],
        bc_high=["pec", "pec", bc_z],
        cfln=0.5,
        verbose=0,
    )
    rng = np.random.default_rng(3)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _disjoint_tensor_box_f(solver):
    """Attach a disjoint tensor subpixel-averaging box on ``x in [0.07, 0.11]`` m."""
    MaterialGrid(
        center=(0.09, 0.0, 0.0),
        size=(0.04, 0.04, 0.04),
        shape=(2, 2, 2),
        eps_min=1.0,
        eps_max=2.0,
        smoothing="tensor",
    ).apply(solver, np.full((2, 2, 2), 0.5))


def _add_beam_f(solver, k=1.0):
    """Attach the 13 x 11 x 7 scenario `LinearizedBeam` with frequency scale ``k``."""
    solver._beam_handle = LinearizedBeam(
        u0=0.3 * c_light,
        omega_p=2.0 * np.pi * 0.5e9 * k,
        axis="z",
        radius=0.05,
        solver=solver,
    )
    return solver._beam_handle


def _leaves_f(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _leaves_f(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _leaves_f(value)
    elif isinstance(obj, np.ndarray):
        yield obj


def _state_arrays_f(solver):
    """Collect float group arrays and all `LinearizedBeam` ndarray attributes."""
    out = []
    for key, value in vars(solver).items():
        if key.endswith("_groups") and isinstance(value, list):
            for group in value:
                out.extend(a for a in _leaves_f(group) if a.dtype.kind == "f")
    beam = getattr(solver, "_beam_handle", None)
    if beam is not None:
        out.extend(v for v in vars(beam).values() if isinstance(v, np.ndarray))
    return out


def _run_beam_f(monkeypatch, composer, k=1.0, order=None):
    """Run the `beam` scenario for `STEPS` steps under `composer`."""
    solver = _solver_f(monkeypatch, composer)
    if order is None:
        _add_beam_f(solver, k=k)
    elif order == "module_first":
        _add_beam_f(solver, k=k)
        _disjoint_tensor_box_f(solver)
    elif order == "tensor_first":
        _disjoint_tensor_box_f(solver)
        _add_beam_f(solver, k=k)
    else:
        raise ValueError(f"Unknown order={order!r}")
    for _ in range(STEPS):
        solver.one_step()
    return solver


def _assert_same_state_f(a, b):
    assert np.array_equal(a.E.array, b.E.array)
    assert np.array_equal(a.H.array, b.H.array)
    assert np.array_equal(a.J.array, b.J.array)
    sa, sb = _state_arrays_f(a), _state_arrays_f(b)
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        assert np.array_equal(x, y)


def test_beam_module_declarations_state_and_transpose(monkeypatch):
    """
    Verify `BeamModule` table 3.4 declarations, live `state()`/`set_state()`/`reset()`
    without copies, and `transpose()` returning `BeamTranspose`.
    """
    solver = _run_beam_f(monkeypatch, "registry")
    beam = solver._beam_handle
    mods = solver.step_registry.modules()
    assert len(mods) == 1
    mod = mods[0]
    assert isinstance(mod, BeamModule)
    assert mod.name == "beam"
    assert mod.phase == Phase.SOURCES
    assert mod.order == 0
    assert mod.field is None
    assert np.array_equal(mod.rows(), np.empty(0, dtype=np.int64))
    assert mod.rows().dtype == np.int64
    assert mod.backends == frozenset({"numpy"})
    assert mod.mpi == "none"
    assert mod.supports.get("cupy") == "UNVERIFIED"
    assert mod.fused_hooks(None) is None
    assert solver.one_step == solver.step_registry.step

    state = solver.step_registry.state_dict()
    assert state["beam.v1"] is beam.v1
    assert state["beam.rho1"] is beam.rho1
    assert np.any(beam.v1 != 0.0)
    assert np.any(beam.rho1 != 0.0)

    saved = {k: v.copy() for k, v in state.items()}
    v1_ref = beam.v1
    rho1_ref = beam.rho1
    solver.step_registry.reset()
    assert beam.v1 is v1_ref and beam.rho1 is rho1_ref
    assert not np.any(beam.v1) and not np.any(beam.rho1)
    solver.step_registry.set_state(saved)
    assert beam.v1 is v1_ref and beam.rho1 is rho1_ref
    assert np.array_equal(beam.v1, saved["beam.v1"])
    assert np.array_equal(beam.rho1, saved["beam.rho1"])

    tr = mod.transpose()
    assert isinstance(tr, BeamTranspose)
    assert tr.beam is beam


def test_beam_legacy_vs_registry_equality(monkeypatch):
    """
    37 steps of the `beam` scenario under `"legacy"` and `"registry"` composers
    must produce bit-for-bit identical `E`, `H`, `J`, and auxiliary arrays.
    """
    legacy = _run_beam_f(monkeypatch, "legacy")
    registry = _run_beam_f(monkeypatch, "registry")
    _assert_same_state_f(legacy, registry)


@pytest.mark.parametrize("order", ["module_first", "tensor_first"])
def test_beam_both_add_orders_with_disjoint_tensor_box(monkeypatch, order):
    """
    Both registration orders of `LinearizedBeam` and a disjoint tensor box must
    match bit-for-bit between `"legacy"` and `"registry"` composers over 37 steps.
    """
    legacy = _run_beam_f(monkeypatch, "legacy", order=order)
    registry = _run_beam_f(monkeypatch, "registry", order=order)
    _assert_same_state_f(legacy, registry)


def test_beam_mutation_control_fourth_digit_breaks_equality(monkeypatch):
    """
    Changing the `beam` plasma frequency `omega_p` in the fourth digit
    (`k = 1 + 1e-3`) on the registry side must break the 37-step equality.
    """
    legacy = _run_beam_f(monkeypatch, "legacy", k=1.0)
    perturbed = _run_beam_f(monkeypatch, "registry", k=1.0 + 1.0e-3)
    assert not np.array_equal(legacy.E.array, perturbed.E.array)
    assert not np.array_equal(legacy.H.array, perturbed.H.array)
    assert not np.array_equal(legacy._beam_handle.v1, perturbed._beam_handle.v1)


@pytest.mark.parametrize(
    "guard_case",
    [
        "empty_axial_range",
        "zero_mask",
        "positive_callable_rho0",
        "unstable_dt",
        "periodic_inflow",
    ],
)
def test_beam_installer_existing_guards_match_in_both_composers(
    monkeypatch, guard_case
):
    """
    Existing validation guards in `LinearizedBeam.attach` / `_initialize` must
    raise the exact same exception type and message under both composers, and
    leave the registry empty on failure.
    """

    def _trigger(composer):
        bc_z = "periodic" if guard_case == "periodic_inflow" else "pec"
        solver = _solver_f(monkeypatch, composer, bc_z=bc_z)
        kwargs = {"u0": 0.3 * c_light, "axis": "z"}
        if guard_case == "empty_axial_range":
            kwargs.update(
                omega_p=2.0 * np.pi * 0.5e9, radius=0.05, s_min=0.05, s_max=-0.05
            )
        elif guard_case == "zero_mask":
            kwargs.update(
                omega_p=2.0 * np.pi * 0.5e9,
                mask=np.zeros((solver.Nx, solver.Ny, solver.Nz)),
            )
        elif guard_case == "positive_callable_rho0":
            kwargs.update(rho0=lambda x, y, z: np.ones_like(x), radius=0.05)
        elif guard_case == "unstable_dt":
            kwargs.update(omega_p=2.0 * np.pi * 500.0e9, radius=0.05)
        elif guard_case == "periodic_inflow":
            kwargs.update(
                omega_p=2.0 * np.pi * 0.5e9,
                radius=0.05,
                inflow_rho1=lambda _t: -1.0e-5,
            )
        with pytest.raises(ValueError) as exc_info:
            LinearizedBeam(solver=solver, **kwargs)
        if composer == "registry":
            assert solver.step_registry.modules() == ()
        return exc_info.value

    err_legacy = _trigger("legacy")
    err_registry = _trigger("registry")
    assert type(err_legacy) is type(err_registry) is ValueError
    assert str(err_legacy) == str(err_registry)


# ---------------------------------------------------------------------------
# M3 cross-family overlap (D6 scenario): the registry resolves overlaps across
# paint families (`dispersive_e`, `nonlinear`, `time_varying_e`) by restricting
# the earlier owner and emitting one `StepOverlapWarning` per take-over.
# ---------------------------------------------------------------------------


def _d6_solver(monkeypatch, composer):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.5, verbose=0
    )
    rng = np.random.default_rng(3)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _rows_of_groups(groups):
    return np.unique(
        np.concatenate(
            [np.asarray(g["idx_host"], dtype=np.int64) for g in groups]
            + [np.empty(0, dtype=np.int64)]
        )
    )


def _d6_run(monkeypatch, composer, order="dt", clip_by_hand=False):
    from wakis.dispersive import (
        Debye,
        DispersiveMaterial,
        Drude,
        Lorentz,
        _restrict_group,
    )
    from wakis.time_varying import (
        StepProfile,
        TimeVaryingDrude,
        TimeVaryingMaterial,
        _restrict_tv_group,
    )

    solver = _d6_solver(monkeypatch, composer)
    mat = DispersiveMaterial(
        2.0,
        [
            Lorentz(1.5, 2.0 * np.pi * 3.5e9, 2.0 * np.pi * 0.4e9),
            Drude(2.0 * np.pi * 2.0e9, 2.0 * np.pi * 0.5e9),
            Debye(0.8, 1.0e-10),
        ],
        sigma=0.02,
    )

    def add_d():
        solver.add_dispersive_material(
            mat, center=(-0.04, 0.0, 0.0), size=(0.06, 0.08, 0.06)
        )

    t_switch_s = 2.0 * float(solver.dt)
    tv = TimeVaryingMaterial(
        eps_r=StepProfile(1.5, 2.5, t_switch=t_switch_s),
        sigma=StepProfile(0.0, 0.01, t_switch=t_switch_s),
        poles=[
            TimeVaryingDrude(
                omega_p=StepProfile(0.0, 2.0 * np.pi * 1.0e9, t_switch=t_switch_s),
                gamma=1.0e8,
            )
        ],
    )

    # Box overlaps the dispersive box on shared edges (x in [-0.05, -0.01] m)
    def add_t():
        solver.add_time_varying_material(
            tv, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
        )

    for key in order:
        {"d": add_d, "t": add_t}[key]()
    if clip_by_hand:
        d_rows = _rows_of_groups(solver._dispersive_groups)
        t_rows = _rows_of_groups(solver._time_varying_groups)
        if order == "dt":
            for g in solver._dispersive_groups:
                _restrict_group(g, ~np.isin(g["idx_host"], t_rows), solver.E.xp)
        else:
            for g in solver._time_varying_groups:
                _restrict_tv_group(g, ~np.isin(g["idx_host"], d_rows))
    for _ in range(STEPS):
        solver.one_step()
    return solver


@pytest.mark.parametrize("order", ["dt", "td"])
def test_d6_overlap_registry_equals_hand_clipped_legacy(monkeypatch, order):
    """
    Registry run (`order` in `{"dt", "td"}`) matches bit for bit (`E`, `H`, and
    auxiliary state arrays) a legacy-composer run with the earlier family's
    groups restricted by hand, and emits exactly one `StepOverlapWarning` naming
    both families, the later winner, and the shared edge count.
    """
    import warnings

    unclipped_legacy = _d6_run(monkeypatch, "legacy", order=order, clip_by_hand=False)
    shared = np.intersect1d(
        _rows_of_groups(unclipped_legacy._dispersive_groups),
        _rows_of_groups(unclipped_legacy._time_varying_groups),
    )
    assert shared.size > 0

    clipped_legacy = _d6_run(monkeypatch, "legacy", order=order, clip_by_hand=True)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        registry = _d6_run(monkeypatch, "registry", order=order)
    overlap_warnings = [
        w for w in recorded if issubclass(w.category, StepOverlapWarning)
    ]
    assert len(overlap_warnings) == 1
    msg = str(overlap_warnings[0].message)
    winner = "time_varying_e" if order == "dt" else "dispersive_e"
    loser = "dispersive_e" if order == "dt" else "time_varying_e"
    assert "dispersive_e" in msg and "time_varying_e" in msg
    assert msg == (
        f"{winner} takes {shared.size} E rows from {loser} "
        "(later material wins on shared edges)"
    )
    _assert_same(clipped_legacy, registry)


def test_d6_overlap_add_order_changes_the_legacy_result(monkeypatch):
    """Control: the add order picks the winner on shared edges, so a registry
    that ignored it (canonical order) would fail one case above."""
    dt = _d6_run(monkeypatch, "legacy", order="dt")
    td = _d6_run(monkeypatch, "legacy", order="td")
    assert not np.array_equal(dt.E.array, td.E.array)


def test_d6_registry_differs_from_unclipped_legacy(monkeypatch):
    """Control: the registry run is not equal to the unclipped legacy run."""
    import warnings

    for order in ("dt", "td"):
        legacy = _d6_run(monkeypatch, "legacy", order=order, clip_by_hand=False)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            registry = _d6_run(monkeypatch, "registry", order=order)
        assert not np.array_equal(legacy.E.array, registry.E.array)


def _add_paint_family_box(solver, family, center, size):
    """Add one of the three registered `paint` material families on `(center, size)`."""
    if family == "dispersive_e":
        mat = DispersiveMaterial(
            2.0,
            [
                Lorentz(1.5, 2.0 * np.pi * 3.5e9, 2.0 * np.pi * 0.4e9),
                Drude(2.0 * np.pi * 2.0e9, 2.0 * np.pi * 0.5e9),
                Debye(0.8, 1.0e-10),
            ],
            sigma=0.02,
        )
        solver.add_dispersive_material(mat, center=center, size=size)
    elif family == "nonlinear":
        dt_s = float(solver.dt)
        mat = KerrMaterial(
            eps_inf=2.25,
            chi3=1.0e-2,
            poles=[
                Lorentz(delta_eps=0.2, omega_0=2.0 * np.pi * 1.0e9, gamma=1.0e8),
                Debye(delta_eps=0.1, tau=20.0 * dt_s),
            ],
            f_R=0.18,
            tau_1=10.0 * dt_s,
            tau_2=30.0 * dt_s,
        )
        solver.add_nonlinear_material(mat, center=center, size=size)
    elif family == "time_varying_e":
        t_switch_s = 2.0 * float(solver.dt)
        mat = TimeVaryingMaterial(
            eps_r=StepProfile(1.5, 2.5, t_switch=t_switch_s),
            sigma=StepProfile(0.0, 0.01, t_switch=t_switch_s),
            poles=[
                TimeVaryingDrude(
                    omega_p=StepProfile(0.0, 2.0 * np.pi * 1.0e9, t_switch=t_switch_s),
                    gamma=1.0e8,
                )
            ],
        )
        solver.add_time_varying_material(mat, center=center, size=size)
    else:
        raise ValueError(f"Unknown family={family!r}")


def _paint_family_rows(solver, family):
    """Return sorted unique `idx_host` rows for `family` on `solver`."""
    attr = {
        "dispersive_e": "_dispersive_groups",
        "nonlinear": "_nonlinear_groups",
        "time_varying_e": "_time_varying_groups",
    }[family]
    return _rows_of_groups(getattr(solver, attr, ()))


@pytest.mark.parametrize(
    "earlier,later",
    [
        ("dispersive_e", "nonlinear"),
        ("nonlinear", "dispersive_e"),
        ("dispersive_e", "time_varying_e"),
        ("time_varying_e", "dispersive_e"),
        ("nonlinear", "time_varying_e"),
        ("time_varying_e", "nonlinear"),
    ],
)
def test_overlap_paint_every_ordered_pair(monkeypatch, earlier, later):
    """
    Verify paint overlap across all 6 ordered pairs of
    `{"dispersive_e", "nonlinear", "time_varying_e"}`:
    (i) one `StepOverlapWarning` naming winner (`later`) and loser (`earlier`);
    (ii) shared edges owned by `later` and absent from `earlier.rows()`;
    (iii) 20-step bit-for-bit equality with the hand-clipped legacy composer.
    """
    import warnings

    from wakis.dispersive import _restrict_group
    from wakis.nonlinear import _restrict_nonlinear_group
    from wakis.time_varying import _restrict_tv_group

    box_earlier = ((-0.04, 0.0, 0.0), (0.06, 0.08, 0.06))
    box_later = ((0.0, 0.0, 0.0), (0.10, 0.08, 0.06))

    # Compute unclipped rows from each family added alone to a fresh solver
    solo_earlier = _d6_solver(monkeypatch, "legacy")
    _add_paint_family_box(solo_earlier, earlier, *box_earlier)
    rows_earlier_alone = _paint_family_rows(solo_earlier, earlier)

    solo_later = _d6_solver(monkeypatch, "legacy")
    _add_paint_family_box(solo_later, later, *box_later)
    rows_later_alone = _paint_family_rows(solo_later, later)

    shared = np.intersect1d(rows_earlier_alone, rows_later_alone)
    assert shared.size > 0
    assert np.setdiff1d(rows_earlier_alone, shared).size > 0

    reg = _d6_solver(monkeypatch, "registry")
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        _add_paint_family_box(reg, earlier, *box_earlier)
        _add_paint_family_box(reg, later, *box_later)
    overlap_warnings = [
        w for w in recorded if issubclass(w.category, StepOverlapWarning)
    ]
    assert len(overlap_warnings) == 1
    msg = str(overlap_warnings[0].message)
    assert msg == (
        f"{later} takes {shared.size} E rows from {earlier} "
        "(later material wins on shared edges)"
    )

    mods = {m.name: m for m in reg.step_registry.modules()}
    earlier_mod = mods[earlier]
    later_mod = mods[later]
    for row in shared:
        assert reg.step_registry.owner_of(int(row)) is later_mod
    assert np.intersect1d(earlier_mod.rows(), shared).size == 0
    assert np.array_equal(earlier_mod.rows(), np.setdiff1d(rows_earlier_alone, shared))
    assert np.array_equal(later_mod.rows(), rows_later_alone)

    leg = _d6_solver(monkeypatch, "legacy")
    _add_paint_family_box(leg, earlier, *box_earlier)
    _add_paint_family_box(leg, later, *box_later)
    later_rows = _paint_family_rows(leg, later)
    if earlier == "dispersive_e":
        for g in leg._dispersive_groups:
            keep = ~np.isin(g["idx_host"], later_rows)
            if not keep.all():
                _restrict_group(g, keep, leg.E.xp)
    elif earlier == "nonlinear":
        for g in leg._nonlinear_groups:
            keep = ~np.isin(g["idx_host"], later_rows)
            if not keep.all():
                _restrict_nonlinear_group(g, keep)
    elif earlier == "time_varying_e":
        for g in leg._time_varying_groups:
            keep = ~np.isin(g["idx_host"], later_rows)
            if not keep.all():
                _restrict_tv_group(g, keep)

    for _ in range(20):
        reg.one_step()
        leg.one_step()
    _assert_same(leg, reg)
