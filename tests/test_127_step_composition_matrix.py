# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Milestone M4-A step-registry composition tests:
- `GainModule` registration, claimed rows, and inline inertness.
- Cross-family paint overlaps between `gain` and `{dispersive_e, nonlinear, time_varying_e}`
  in both registration orders vs hand-clipped legacy composer.
- Same-family overlap warnings (`StepOverlapWarning`) across all 7 group loops.
- `module_catalogue` and `compat_matrix` completeness and agreement with `StepRegistry.register`.
- `TFSFSource` direct H write rule (R7) against `DispersiveHModule`.
"""

import re
import types
import warnings

import numpy as np
import pytest

from wakis.dispersive import (
    Debye,
    DispersiveMaterial,
    Lorentz,
    _restrict_group,
)
from wakis.gain import (
    GainModule,
    SaturableGain,
    _restrict_gain_group,
)
from wakis.gridFIT3D import GridFIT3D
from wakis.nonlinear import KerrMaterial, _restrict_nonlinear_group
from wakis.solverFIT3D import SolverFIT3D
from wakis.step_registry import (
    _ALL_CAPABILITIES,
    StepCompositionError,
    StepOverlapWarning,
    StepRegistry,
    compat_matrix,
    module_catalogue,
    walk_base_slot,
)
from wakis.tfsf import TFSFSource
from wakis.time_varying import (
    StepProfile,
    TimeVaryingDrude,
    TimeVaryingMaterial,
    _restrict_tv_group,
)


def _make_solver(monkeypatch, composer="registry", nx=11, ny=9, nz=13):
    """Build a small odd-sized PEC solver on [-0.55, 0.55] x [-0.45, 0.45] x [-0.65, 0.65] m."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    lx, ly, lz = 0.1 * nx, 0.1 * ny, 0.1 * nz
    grid = GridFIT3D(
        -0.5 * lx,
        0.5 * lx,
        -0.5 * ly,
        0.5 * ly,
        -0.5 * lz,
        0.5 * lz,
        nx,
        ny,
        nz,
        verbose=0,
    )
    return SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "pec"],
        bc_high=["pec", "pec", "pec"],
        cfln=0.45,
        verbose=0,
    )


def _gain_material(dt, g0=0.8):
    """Return a stable `SaturableGain` material for timestep `dt` [s]."""
    mat = SaturableGain(
        eps_inf=1.6,
        omega_0=2.0 * np.pi * 1.8e8,
        gamma=2.0 * np.pi * 4.0e7,
        g0=g0,
        I_sat=25.0,
        tau_I=6.0 * dt,
    )
    assert mat.is_stable(dt)
    return mat


def _dispersive_e_material(eps_inf=1.9, delta_eps=0.55):
    """Return a stable electric Lorentz `DispersiveMaterial`."""
    return DispersiveMaterial(
        eps_inf=eps_inf,
        poles=[Lorentz(delta_eps=delta_eps, omega_0=2.0 * np.pi * 1.5e8, gamma=1.2e8)],
        sigma=0.002,
    )


def _dispersive_h_material(mu_inf=1.0, delta_mu=0.45):
    """Return a stable magnetic Lorentz `DispersiveMaterial`."""
    return DispersiveMaterial(
        eps_inf=1.0,
        mu_inf=mu_inf,
        mu_poles=[
            Lorentz(delta_eps=delta_mu, omega_0=2.0 * np.pi * 1.4e8, gamma=1.1e8)
        ],
    )


def _nonlinear_material(eps_inf=1.8, chi3=2.5e-2):
    """Return a stable `KerrMaterial` with a linear Lorentz pole and Raman response."""
    return KerrMaterial(
        eps_inf=eps_inf,
        chi3=chi3,
        f_R=0.2,
        omega_R=2.0 * np.pi * 1.2e8,
        gamma_R=2.0 * np.pi * 3.0e7,
        poles=[Lorentz(delta_eps=0.25, omega_0=2.0 * np.pi * 1.6e8, gamma=9.0e7)],
        coupling="edge",
    )


def _tv_e_material(eps2=2.6):
    """Return a time-varying permittivity `TimeVaryingMaterial`."""
    return TimeVaryingMaterial(
        eps_r=StepProfile(1.4, eps2, t_switch=1.2e-9, rise_time=0.8e-9),
        poles=[
            TimeVaryingDrude(
                omega_p=StepProfile(4.0e8, 7.0e8, t_switch=1.2e-9, rise_time=0.8e-9),
                gamma=1.0e8,
            ),
            Debye(delta_eps=0.15, tau=1.5e-9),
        ],
    )


def _tv_h_material(mu2=2.3):
    """Return a time-varying permeability `TimeVaryingMaterial`."""
    return TimeVaryingMaterial(
        mu_r=StepProfile(1.3, mu2, t_switch=1.2e-9, rise_time=0.8e-9),
        sigma_m=0.05,
    )


def _drive_step(solver, n):
    """Inject a smooth reproducible interior current pulse at step `n` and step once."""
    dt = float(solver.dt)
    t = n * dt
    pulse = np.sin(2.0 * np.pi * 1.7e8 * t) * np.exp(
        -(((t - 3.0 * dt) / (2.5 * dt)) ** 2)
    )
    solver.J[5, 4, 6, "z"] = 18.0 * pulse
    solver.J[4, 5, 6, "x"] = -11.0 * pulse
    solver.J[6, 3, 5, "y"] = 9.5 * pulse
    solver.one_step()


# ===========================================================================
# 1. GainModule registration & inline inertness
# ===========================================================================


def test_gain_is_a_registry_module(monkeypatch):
    """
    After `add_gain_material`, the solver has one `gain` module in
    `step_registry.modules()`, its `rows()` equals the union of the groups'
    claimed rows, and `walk_base_slot(solver)[1]` remains the bare base step.
    """
    box_a = ((-0.15, 0.0, -0.10), (0.35, 0.35, 0.40))
    box_b = ((0.10, 0.05, 0.15), (0.35, 0.35, 0.40))

    s_a = _make_solver(monkeypatch, "registry")
    s_a.add_gain_material(
        _gain_material(s_a.dt, g0=0.7), center=box_a[0], size=box_a[1]
    )
    rows_a = s_a._gain_module.rows().copy()

    s_b = _make_solver(monkeypatch, "registry")
    s_b.add_gain_material(
        _gain_material(s_b.dt, g0=1.1), center=box_b[0], size=box_b[1]
    )
    rows_b = s_b._gain_module.rows().copy()

    solver = _make_solver(monkeypatch, "registry")
    bare_step = solver._one_step
    solver.add_gain_material(
        _gain_material(solver.dt, g0=0.7), center=box_a[0], size=box_a[1]
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", StepOverlapWarning)
        solver.add_gain_material(
            _gain_material(solver.dt, g0=1.1), center=box_b[0], size=box_b[1]
        )

    mods = solver.step_registry.modules()
    assert len(mods) == 1
    mod = mods[0]
    assert isinstance(mod, GainModule)
    assert mod.name == "gain"
    assert mod.runs_inline is True
    assert mod.needs_clock is False

    expected_union = np.union1d(rows_a, rows_b)
    assert np.array_equal(mod.rows(), expected_union)
    # Mutation control: union of two displaced boxes strictly exceeds box_a alone
    assert mod.rows().size > rows_a.size

    # Inline module with needs_clock=False leaves the base step slot untouched
    assert walk_base_slot(solver)[1] == bare_step
    assert solver.one_step == bare_step
    assert solver.step_registry._installed is False


# ===========================================================================
# 2. Cross-family paint overlaps with GainModule
# ===========================================================================


def _add_family(solver, family, center, size):
    if family == "gain":
        solver.add_gain_material(_gain_material(solver.dt), center=center, size=size)
    elif family == "dispersive_e":
        solver.add_dispersive_material(
            _dispersive_e_material(), center=center, size=size
        )
    elif family == "nonlinear":
        solver.add_nonlinear_material(_nonlinear_material(), center=center, size=size)
    elif family == "time_varying_e":
        solver.add_time_varying_material(_tv_e_material(), center=center, size=size)
    else:
        raise ValueError(f"Unknown family {family!r}")


def _single_family_rows(monkeypatch, family, center, size):
    s = _make_solver(monkeypatch, "registry")
    _add_family(s, family, center, size)
    mod = next(m for m in s.step_registry.modules() if m.name == family)
    return mod.rows().copy()


def _hand_restrict_earlier(solver, earlier_family, lost_rows):
    if earlier_family == "gain":
        for g in solver._gain_groups:
            keep = ~np.isin(g["idx_host"], lost_rows)
            if not keep.all():
                _restrict_gain_group(g, keep, solver=solver)
        solver._gain_groups = [g for g in solver._gain_groups if g["idx_host"].size > 0]
    elif earlier_family == "dispersive_e":
        for g in solver._dispersive_groups:
            keep = ~np.isin(g["idx_host"], lost_rows)
            if not keep.all():
                _restrict_group(g, keep, solver.E.xp)
        solver._dispersive_groups = [
            g for g in solver._dispersive_groups if g["idx_host"].size > 0
        ]
    elif earlier_family == "nonlinear":
        for g in solver._nonlinear_groups:
            keep = ~np.isin(g["idx_host"], lost_rows)
            if not keep.all():
                _restrict_nonlinear_group(g, keep)
        solver._nonlinear_groups = [
            g for g in solver._nonlinear_groups if g["idx_host"].size > 0
        ]
    elif earlier_family == "time_varying_e":
        for g in solver._time_varying_groups:
            keep = ~np.isin(g["idx_host"], lost_rows)
            if not keep.all():
                _restrict_tv_group(g, keep)
        solver._time_varying_groups = [
            g for g in solver._time_varying_groups if g["idx_host"].size > 0
        ]


@pytest.mark.parametrize(
    "earlier,later",
    [
        ("gain", "dispersive_e"),
        ("dispersive_e", "gain"),
        ("gain", "nonlinear"),
        ("nonlinear", "gain"),
        ("gain", "time_varying_e"),
        ("time_varying_e", "gain"),
    ],
)
def test_gain_overlap_paint(monkeypatch, earlier, later):
    """
    Overlapping `gain` and `{dispersive_e, nonlinear, time_varying_e}` in either
    add order emits one `StepOverlapWarning` naming the later family as winner,
    transfers shared rows to the later module, and matches a hand-clipped legacy
    run bit for bit over 20 driven steps.
    """
    box_earlier = ((-0.12, -0.05, -0.10), (0.42, 0.38, 0.44))
    box_later = ((0.08, 0.05, 0.08), (0.42, 0.38, 0.44))

    rows_earlier = _single_family_rows(monkeypatch, earlier, *box_earlier)
    rows_later = _single_family_rows(monkeypatch, later, *box_later)
    shared = np.intersect1d(rows_earlier, rows_later)
    assert shared.size > 0

    reg_solver = _make_solver(monkeypatch, "registry")
    _add_family(reg_solver, earlier, *box_earlier)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", StepOverlapWarning)
        _add_family(reg_solver, later, *box_later)

    overlap_warns = [w for w in caught if issubclass(w.category, StepOverlapWarning)]
    assert len(overlap_warns) == 1
    msg = str(overlap_warns[0].message)
    assert msg.startswith(f"{later} takes {shared.size} E rows from {earlier}")

    later_mod = next(m for m in reg_solver.step_registry.modules() if m.name == later)
    for r in shared:
        assert reg_solver.step_registry.owner_of(int(r), "E") is later_mod

    leg_solver = _make_solver(monkeypatch, "legacy")
    _add_family(leg_solver, earlier, *box_earlier)
    _add_family(leg_solver, later, *box_later)
    _hand_restrict_earlier(leg_solver, earlier, rows_later)

    for n in range(20):
        _drive_step(reg_solver, n)
        _drive_step(leg_solver, n)

    assert np.array_equal(reg_solver.E.array, leg_solver.E.array)
    assert np.array_equal(reg_solver.H.array, leg_solver.H.array)


@pytest.mark.parametrize(
    "earlier,later",
    [
        ("gain", "nonlinear"),
        ("nonlinear", "gain"),
        ("gain", "time_varying_e"),
        ("time_varying_e", "gain"),
    ],
)
def test_gain_overlap_unclipped_legacy_differs(monkeypatch, earlier, later):
    """
    Control (Rule 1): without hand-clipping the earlier family on the shared rows,
    the legacy composer double-updates the overlap region and diverges from the
    registry composer run.
    """
    box_earlier = ((-0.12, -0.05, -0.10), (0.42, 0.38, 0.44))
    box_later = ((0.08, 0.05, 0.08), (0.42, 0.38, 0.44))

    reg_solver = _make_solver(monkeypatch, "registry")
    _add_family(reg_solver, earlier, *box_earlier)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", StepOverlapWarning)
        _add_family(reg_solver, later, *box_later)

    unclipped_leg = _make_solver(monkeypatch, "legacy")
    _add_family(unclipped_leg, earlier, *box_earlier)
    _add_family(unclipped_leg, later, *box_later)

    for n in range(20):
        _drive_step(reg_solver, n)
        _drive_step(unclipped_leg, n)

    assert not np.array_equal(reg_solver.E.array, unclipped_leg.E.array)


# ===========================================================================
# 3. Same-family overlap warnings
# ===========================================================================


def _add_same_family_box(solver, case, which, center, size):
    if case == "dispersive_e":
        mat = _dispersive_e_material(eps_inf=1.7 + 0.3 * which)
        solver.add_dispersive_material(mat, center=center, size=size)
        return solver._dispersive_groups[-1]["idx_host"].copy(), "dispersive_e", "E"
    if case == "subcell_sheet":
        if which == 0:
            mat = _dispersive_e_material(eps_inf=1.8)
            solver.add_dispersive_material(mat, center=center, size=size)
        else:
            solver.add_sheet(
                sigma_s=0.004,
                plane=("z", 0.0),
                center=(center[0], center[1], 0.0),
                size=(size[0], size[1], 0.0),
            )
        return solver._dispersive_groups[-1]["idx_host"].copy(), "dispersive_e", "E"
    if case == "dispersive_h":
        mat = _dispersive_h_material(
            mu_inf=1.2 + 0.2 * which, delta_mu=0.35 + 0.1 * which
        )
        solver.add_dispersive_material(mat, center=center, size=size)
        return solver._dispersive_h_groups[-1]["idx_host"].copy(), "dispersive_h", "H"
    if case == "nonlinear":
        mat = _nonlinear_material(eps_inf=1.6 + 0.2 * which, chi3=1.5e-2 * (which + 1))
        solver.add_nonlinear_material(mat, center=center, size=size)
        return solver._nonlinear_groups[-1]["idx_host"].copy(), "nonlinear", "E"
    if case == "gain":
        mat = _gain_material(solver.dt, g0=0.6 + 0.3 * which)
        solver.add_gain_material(mat, center=center, size=size)
        return solver._gain_groups[-1]["idx_host"].copy(), "gain", "E"
    if case == "time_varying_e":
        mat = _tv_e_material(eps2=2.2 + 0.4 * which)
        solver.add_time_varying_material(mat, center=center, size=size)
        return (
            solver._time_varying_groups[-1]["idx_host"].copy(),
            "time_varying_e",
            "E",
        )
    if case == "time_varying_h":
        mat = _tv_h_material(mu2=2.0 + 0.3 * which)
        solver.add_time_varying_material(mat, center=center, size=size)
        return (
            solver._time_varying_h_groups[-1]["idx_host"].copy(),
            "time_varying_h",
            "H",
        )
    raise ValueError(f"Unknown case {case!r}")


@pytest.mark.parametrize(
    "case",
    [
        "dispersive_e",
        "subcell_sheet",
        "dispersive_h",
        "nonlinear",
        "gain",
        "time_varying_e",
        "time_varying_h",
    ],
)
def test_same_family_overlap_warns(monkeypatch, case):
    """
    Adding two overlapping groups of the same family under the registry composer
    emits one `StepOverlapWarning` naming `{family}[1]` and `{family}[0]` with
    the exact count of shared rows. Disjoint boxes and legacy composer emit none.
    """
    box_0 = ((-0.10, -0.05, -0.10), (0.40, 0.36, 0.42))
    box_1 = ((0.06, 0.04, 0.05), (0.40, 0.36, 0.42))

    s0 = _make_solver(monkeypatch, "registry")
    rows_0, fam, field = _add_same_family_box(s0, case, 0, *box_0)

    s1 = _make_solver(monkeypatch, "registry")
    rows_1, _, _ = _add_same_family_box(s1, case, 1, *box_1)

    shared = np.intersect1d(rows_0, rows_1)
    assert shared.size > 0

    solver = _make_solver(monkeypatch, "registry")
    _add_same_family_box(solver, case, 0, *box_0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", StepOverlapWarning)
        _add_same_family_box(solver, case, 1, *box_1)

    warns = [w for w in caught if issubclass(w.category, StepOverlapWarning)]
    assert len(warns) == 1
    msg = str(warns[0].message)
    assert msg.count(fam) == 2
    assert f"{fam}[1] takes {shared.size} {field} rows from {fam}[0]" in msg

    # Control 1: disjoint boxes emit no StepOverlapWarning
    disj_0 = ((-0.32, -0.22, -0.35), (0.16, 0.16, 0.16))
    disj_1 = ((0.32, 0.22, 0.35), (0.16, 0.16, 0.16))
    s_disj = _make_solver(monkeypatch, "registry")
    with warnings.catch_warnings(record=True) as caught_disj:
        warnings.simplefilter("always", StepOverlapWarning)
        _add_same_family_box(s_disj, case, 0, *disj_0)
        if case != "subcell_sheet":
            _add_same_family_box(s_disj, case, 1, *disj_1)
    assert [w for w in caught_disj if issubclass(w.category, StepOverlapWarning)] == []

    # Control 2: legacy composer emits no StepOverlapWarning on the overlapping boxes
    s_leg = _make_solver(monkeypatch, "legacy")
    with warnings.catch_warnings(record=True) as caught_leg:
        warnings.simplefilter("always", StepOverlapWarning)
        _add_same_family_box(s_leg, case, 0, *box_0)
        _add_same_family_box(s_leg, case, 1, *box_1)
    assert [w for w in caught_leg if issubclass(w.category, StepOverlapWarning)] == []


# ===========================================================================
# 4. Compatibility matrix completeness & agreement with StepRegistry.register
# ===========================================================================


def test_compat_matrix_complete():
    """
    `compat_matrix()` covers all 8 catalogue modules pairwise and against
    `_ALL_CAPABILITIES`, is symmetric on pairs, and reports expected exclusivity
    and capability restrictions.
    """
    cat = module_catalogue()
    expected_names = {
        "dispersive_e",
        "dispersive_h",
        "gain",
        "nonlinear",
        "time_varying_e",
        "tensor",
        "network",
        "beam",
    }
    assert set(cat.keys()) == expected_names

    matrix = compat_matrix()
    for a in cat:
        for b in cat:
            assert (a, b) in matrix
            val = matrix[(a, b)]
            assert isinstance(val, str) and len(val) > 0
            assert matrix[(a, b)] == matrix[(b, a)]
        for cap in _ALL_CAPABILITIES:
            assert (a, cap) in matrix
            val = matrix[(a, cap)]
            assert isinstance(val, str) and len(val) > 0

    assert matrix[("network", "nonlinear")].startswith("exclusive:")
    assert "cannot share E rows" in matrix[("network", "nonlinear")]
    assert matrix[("nonlinear", "nonlinear")] == "supported"
    # One module per family: a family never conflicts with itself in the matrix
    assert matrix[("network", "network")] == "supported"
    assert matrix[("time_varying_e", "mpi")] != "supported"


def _make_stub_solver(active_cap=None):
    """Build a minimal `SimpleNamespace` stub solver with only `active_cap` active."""
    dtype = np.complex128 if active_cap == "complex_fields" else np.float64
    arr = np.zeros(30, dtype=dtype)
    field_stub = types.SimpleNamespace(array=arr, xp=np)
    fused_step = types.SimpleNamespace(pre=[], post=[])
    stub = types.SimpleNamespace(
        N=10,
        dt=1.0e-11,
        dtype=dtype,
        E=field_stub,
        H=field_stub,
        use_gpu=(active_cap == "gpu"),
        fused=(active_cap == "fused"),
        _fused_step=fused_step,
        use_mpi=(active_cap == "mpi"),
        imported_mkl=(active_cap == "mkl"),
        activate_cpml=(active_cap == "cpml"),
        _global_cpml=False,
        activate_abc=(active_cap == "abc"),
        bc_low=("periodic", "pec", "pec")
        if active_cap == "periodic"
        else (
            ("bloch", "pec", "pec") if active_cap == "bloch" else ("pec", "pec", "pec")
        ),
        bc_high=("pec", "pec", "pec"),
        k_bloch=None,
        scheme="tete" if active_cap == "tete" else "yee",
        source_type="tfsf" if active_cap == "legacy_tfsf" else "direct",
        use_conductivity=(active_cap == "conductivity"),
        one_step=lambda: None,
        _one_step=lambda: None,
        _one_step_mkl=None,
        _one_step_cpml_mkl=None,
        _mpi_one_step_mkl=None,
    )
    return stub


def _instantiate_bare_module(cls, stub):
    """Instantiate `cls` via `__new__` without running `__init__`, setting empty rows."""
    mod = cls.__new__(cls)
    mod.solver = stub
    mod.op = None
    mod._claimed = np.empty(0, dtype=np.int64)
    mod._excluded = np.empty(0, dtype=np.int64)
    mod._fused_hooks = types.SimpleNamespace(pre=lambda: None, post=lambda: None)
    mod._hooks = types.SimpleNamespace(pre=lambda: None, post=lambda: None)
    return mod


_TESTED_CAPS = ("gpu", "mpi", "tete", "fused", "complex_fields")


@pytest.mark.parametrize(
    "name,cap",
    [(name, cap) for name in module_catalogue() for cap in _TESTED_CAPS],
)
def test_compat_matrix_matches_register(name, cap):
    """
    `StepRegistry.register` raises `StepCompositionError` naming `name` and `cap`
    iff `compat_matrix()[(name, cap)] != 'supported'`. Mutation control: removing
    the restriction in a subclass allows registration to succeed.
    """
    cat = module_catalogue()
    cls = cat[name]
    matrix = compat_matrix()
    entry = matrix[(name, cap)]

    stub = _make_stub_solver(active_cap=cap)
    reg = StepRegistry(stub)
    assert reg._active_capabilities() == [cap]

    mod = _instantiate_bare_module(cls, stub)

    if entry == "supported":
        reg.register(mod)
        assert mod in reg.modules()
    else:
        with pytest.raises(
            StepCompositionError,
            match=rf"{re.escape(name)}.*{re.escape(cap)}",
        ):
            reg.register(mod)

        # Mutation control: a subclass with the capability restriction lifted registers cleanly
        new_supports = {k: v for k, v in cls.supports.items() if k != cap}
        attrs = {
            "supports": new_supports,
            "mpi": "replica",
        }
        if cap == "fused":
            attrs["fused_hooks"] = lambda self, fused: (lambda: None, lambda: None)
        relaxed_cls = type(f"_Relaxed_{cls.__name__}", (cls,), attrs)
        reg_mut = StepRegistry(_make_stub_solver(active_cap=cap))
        mod_mut = _instantiate_bare_module(relaxed_cls, reg_mut.solver)
        reg_mut.register(mod_mut)
        assert mod_mut in reg_mut.modules()


# ===========================================================================
# 5. TFSF direct H write rule (R7) against DispersiveHModule
# ===========================================================================


@pytest.mark.parametrize("order", ["material_first", "tfsf_first"])
def test_tfsf_rejects_magnetic_dispersive_surface(monkeypatch, order):
    """
    A `TFSFSource` whose Huygens surface H rows intersect a magnetic dispersive
    region raises `StepCompositionError` (not `ValueError`) in both registration
    orders. Control: a magnetic dispersive region strictly inside the total-field
    box raises nothing in either order.
    """
    solver = _make_solver(monkeypatch, "registry", nx=13, ny=11, nz=15)
    src = TFSFSource(
        src_time=lambda t: np.sin(2.0 * np.pi * 1.5e8 * t),
        center=(0.0, 0.0, 0.0),
        size=(0.70, 0.60, 0.80),
        direction="+z",
        polarization="x",
    )
    # Surface box straddles z = -0.40 m where the Huygens surface H rows lie;
    # mu_inf=1.0 keeps static solver.imu unchanged on the surface so _check_background passes.
    surface_center = (0.0, 0.0, -0.40)
    surface_size = (0.30, 0.25, 0.25)
    mat_h = _dispersive_h_material(mu_inf=1.0, delta_mu=0.45)

    if order == "material_first":
        solver.add_dispersive_material(mat_h, center=surface_center, size=surface_size)
        with pytest.raises(StepCompositionError) as exc_info:
            src.update(solver, 0.0)
        msg = str(exc_info.value)
        assert "TFSFSource" in msg and "dispersive_h" in msg
    else:
        src.update(solver, 0.0)
        with pytest.raises(StepCompositionError) as exc_info:
            solver.add_dispersive_material(
                mat_h, center=surface_center, size=surface_size
            )
        msg = str(exc_info.value)
        assert "TFSFSource" in msg and "dispersive_h" in msg

    # Control: magnetic dispersive box strictly inside the TF region away from the surface
    ctrl_solver = _make_solver(monkeypatch, "registry", nx=13, ny=11, nz=15)
    ctrl_src = TFSFSource(
        src_time=lambda t: np.sin(2.0 * np.pi * 1.5e8 * t),
        center=(0.0, 0.0, 0.0),
        size=(0.70, 0.60, 0.80),
        direction="+z",
        polarization="x",
    )
    interior_center = (0.0, 0.0, 0.0)
    interior_size = (0.18, 0.18, 0.18)
    if order == "material_first":
        ctrl_solver.add_dispersive_material(
            mat_h, center=interior_center, size=interior_size
        )
        ctrl_src.update(ctrl_solver, 0.0)
    else:
        ctrl_src.update(ctrl_solver, 0.0)
        ctrl_solver.add_dispersive_material(
            mat_h, center=interior_center, size=interior_size
        )
    ctrl_solver.one_step()
