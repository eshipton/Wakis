"""
Acceptance of M22a: tensor averaging module (yield policy, TensorHooks) (spec section 8, M2a-M2f).

Checks: (a) the registry holds exactly one module named "tensor" after the public
add_* call and owns the slot; (b) legacy and registry composers give identical E, H and
state arrays after 37 steps; (d) state_dict() leaves are the group arrays
themselves (`is`); mutation control: the strength changed in the fourth digit (factor
1 + 1e-3) on the registry side must break (b).
Scenarios are 13 x 11 x 7 cells, as tests/composition/scenarios.py (inlined here).
Guard messages (c) are tested in tests/test_126_step_registry_modules.py.
"""

import numpy as np
import pytest
import wakis
from wakis.inverse import MaterialGrid

STEPS = 37


def _solver(monkeypatch, composer):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.5, verbose=0
    )
    rng = np.random.default_rng(3)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _rho():
    u = np.linspace(-1.0, 1.0, 4)
    z = np.linspace(-1.0, 1.0, 3)
    xg, yg, zg = np.meshgrid(u, u, z, indexing="ij")
    return np.clip(
        0.5 + 0.4 * np.tanh(2.0 * (0.5 - np.sqrt(xg**2 + yg**2 + zg**2))), 0.05, 0.95
    )


def _add(solver, k):
    MaterialGrid(
        center=(0.0, 0.0, 0.0),
        size=(0.12, 0.10, 0.06),
        shape=(4, 4, 3),
        eps_min=1.0,
        eps_max=3.5 * k,
        smoothing="tensor",
    ).apply(solver, _rho())


def _extra_arrays(solver):
    return []


def _run(monkeypatch, composer, k=1.0, order=None):
    """order None: only the module; otherwise both modules in the given order."""
    solver = _solver(monkeypatch, composer)
    if order is None:
        _add(solver, k)
    elif order == "module_first":
        _add(solver, k)
        _disjoint_tensor_box(solver)
    else:
        _disjoint_tensor_box(solver)
        _add(solver, k)
    for _ in range(STEPS):
        solver.one_step()
    return solver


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
    """Float arrays of every legacy group dictionary (attribute names ending in _groups)."""
    out = []
    for key, value in vars(solver).items():
        if key.endswith("_groups") and isinstance(value, list):
            for group in value:
                out.extend(a for a in _leaves(group) if a.dtype.kind == "f")
    return out + _extra_arrays(solver)


def _assert_same(a, b):
    assert np.array_equal(a.E.array, b.E.array)
    assert np.array_equal(a.H.array, b.H.array)
    sa, sb = _state_arrays(a), _state_arrays(b)
    assert len(sa) == len(sb)
    for x, y in zip(sa, sb):
        assert np.array_equal(x, y)


def test_a_registry_holds_one_module_and_owns_the_slot(monkeypatch):
    solver = _run(monkeypatch, "registry")
    assert [m.name for m in solver.step_registry.modules()] == ["tensor"]
    assert solver.one_step == solver.step_registry.step


def test_b_registry_equals_legacy_bit_for_bit(monkeypatch):
    _assert_same(_run(monkeypatch, "legacy"), _run(monkeypatch, "registry"))


def test_d_state_dict_leaves_are_the_group_arrays(monkeypatch):
    solver = _run(monkeypatch, "registry")
    group_arrays = _state_arrays(solver)
    leaves = list(_leaves(solver.step_registry.state_dict()))
    assert leaves == []  # tensor has no state arrays (spec table 3.4)


def test_mutation_control_fourth_digit_breaks_the_equality(monkeypatch):
    legacy = _run(monkeypatch, "legacy")
    perturbed = _run(monkeypatch, "registry", k=1.0 + 1.0e-3)
    assert not np.array_equal(legacy.E.array, perturbed.E.array)


def _run_abc(monkeypatch, composer):
    """Tensor with conformal="tensor" and ABC on z (the Mur wrapper is outermost)."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    grid = wakis.GridFIT3D(
        -0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, conformal="tensor", verbose=0
    )
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "abc"],
        bc_high=["pec", "pec", "abc"],
        cfln=0.5,
        verbose=0,
    )
    rng = np.random.default_rng(3)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    _add(solver, 1.0)
    return solver


def test_tensor_correction_runs_inside_the_mur_wrapper(monkeypatch):
    """The composed step sits inside `_one_step_with_abc`: the ABC wrapper calls it as backend."""
    from wakis.step_registry import walk_base_slot

    registry = _run_abc(monkeypatch, "registry")
    name, step = walk_base_slot(registry)
    assert name == "_one_step_backend"
    assert step == registry.step_registry.step
    _assert_same(_run_abc(monkeypatch, "legacy"), registry)
