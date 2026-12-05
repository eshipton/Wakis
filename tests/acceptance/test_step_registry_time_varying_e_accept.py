"""
Acceptance of M22e: time-varying E and H media in one module (KNOWN-DEFECT D1 preserved) (spec section 8, M2a-M2f).

Checks: (a) the registry holds exactly one module named "time_varying_e" after the public
add_* call and owns the slot; (b) legacy and registry composers give identical E, H and
state arrays after 37 steps, both add orders with a disjoint tensor box; (d) state_dict() leaves are the group arrays
themselves (`is`); mutation control: the strength changed in the fourth digit (factor
1 + 1e-3) on the registry side must break (b).
Scenarios are 13 x 11 x 7 cells, as tests/composition/scenarios.py (inlined here).
Guard messages (c) are tested in tests/test_126_step_registry_modules.py.
"""

import numpy as np
import pytest
import wakis
from scipy.constants import epsilon_0, mu_0
from wakis.inverse import MaterialGrid
from wakis.time_varying import StepProfile, TimeVaryingDrude, TimeVaryingMaterial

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


def _disjoint_tensor_box(solver):
    """A second, disjoint tensor module (M2a, already migrated): x in [0.07, 0.11] m."""
    MaterialGrid(
        center=(0.09, 0.0, 0.0),
        size=(0.04, 0.04, 0.04),
        shape=(2, 2, 2),
        eps_min=1.0,
        eps_max=2.0,
        smoothing="tensor",
    ).apply(solver, np.full((2, 2, 2), 0.5))


def _add(solver, k):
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
            )
        ],
    )
    solver.add_time_varying_material(
        mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
    )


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
    assert [m.name for m in solver.step_registry.modules()] == ["time_varying_e"]
    assert solver.one_step == solver.step_registry.step


def test_b_registry_equals_legacy_bit_for_bit(monkeypatch):
    _assert_same(_run(monkeypatch, "legacy"), _run(monkeypatch, "registry"))


@pytest.mark.parametrize("order", ["module_first", "tensor_first"])
def test_b_both_add_orders_with_a_disjoint_migrated_tensor_box(monkeypatch, order):
    _assert_same(
        _run(monkeypatch, "legacy", order=order),
        _run(monkeypatch, "registry", order=order),
    )


def test_d_state_dict_leaves_are_the_group_arrays(monkeypatch):
    solver = _run(monkeypatch, "registry")
    group_arrays = _state_arrays(solver)
    leaves = list(_leaves(solver.step_registry.state_dict()))
    assert leaves and all(any(x is g for g in group_arrays) for x in leaves)


def test_mutation_control_fourth_digit_breaks_the_equality(monkeypatch):
    legacy = _run(monkeypatch, "legacy")
    perturbed = _run(monkeypatch, "registry", k=1.0 + 1.0e-3)
    assert not np.array_equal(legacy.E.array, perturbed.E.array)
