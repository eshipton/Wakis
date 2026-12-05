"""
Unit, structural, and mutation tests for `wakis.step_registry` (milestone M1).

Covers:
- `StepRegistry.verify_reads(steps)` (spec section 6): flags undeclared foreign
  `E*` reads and passes declared `"snapshot"` reads.
- T9 structural plain-step cost check via `sys.setprofile` (spec section 6):
  with no module registered, `registry.base is None`, `walk_base_slot(solver)[1]`
  is the bare base step, and the only frame from `step_registry.py` during one
  step is the `one_step` property getter (with a mutation control showing that
  an installed registry step is caught by the profiler).
- Wrapper slot traversal with `_one_step_with_periodic` and combined
  ABC + periodic wrappers (spec section 7.2 item 3).
- Rules R2 (`rejects`), R7 (`declare_direct_write`), R8 (`mpi="none"`),
  R9 (`transposes`), `compat_matrix`, `add_after_step`, and idempotent
  `register()` re-claiming updated rows.
"""

import sys

import numpy as np
import pytest

import wakis
from wakis.step_registry import (
    Phase,
    StepCompositionError,
    StepModule,
    walk_base_slot,
)


def _solver(bc_xy="pec", bc_z="pec", seed=3):
    """Build a 13 x 11 x 7 physical-cell `SolverFIT3D` (14 x 12 x 8 primal nodes)."""
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=[bc_xy, bc_xy, bc_z],
        bc_high=[bc_xy, bc_xy, bc_z],
        verbose=0,
    )
    rng = np.random.default_rng(seed)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _bare_step(solver):
    """Return the bare base step callable chosen by `SolverFIT3D.__init__`."""
    if getattr(solver, "imported_mkl", False) and not solver.use_gpu:
        return solver._one_step_mkl
    return solver._one_step


def _plane_rows(solver, comp, k):
    """Return sorted flat indices of component `comp` on the interior of z-plane `k`."""
    c = "xyz".index(comp)
    i, j = np.meshgrid(
        np.arange(1, solver.Nx - 1), np.arange(1, solver.Ny - 1), indexing="ij"
    )
    return np.sort(
        (c * solver.N + i + solver.Nx * j + solver.Nx * solver.Ny * k).ravel()
    )


class _WriterToy(StepModule):
    """Local E_CONSTITUTIVE module scaling `E* - E^n` on its own rows."""

    phase = Phase.E_CONSTITUTIVE
    field = "E"
    mpi = "replica"
    halo = ("E",)

    def __init__(self, name, rows, gain=0.45, order=0):
        self.name = name
        self.order = order
        self._rows = np.asarray(rows, dtype=np.int64)
        self.gain = float(gain)
        self.seen = []

    def rows(self):
        return self._rows

    def apply(self, ctx):
        e = ctx.solver.E.array
        old = ctx.old[self]
        star = e[self._rows].copy()
        self.seen.append({"n": ctx.n, "old": old.copy(), "star": star})
        e[self._rows] = old + self.gain * (star - old)


class _ForeignReaderToy(StepModule):
    """
    Toy module on `own_rows` that couples to `foreign_rows` of equal size.

    When `declared=False`, it leaves `star_rows()` equal to `own_rows`
    (`star_policy="own"`) and reads `E.array[foreign_rows]` directly (undeclared
    foreign read). When `declared=True`, it declares `union(own_rows, foreign_rows)`
    with `star_policy="snapshot"` and reads foreign values from `ctx.star[self]`.
    """

    phase = Phase.E_CONSTITUTIVE
    field = "E"
    mpi = "replica"
    halo = ("E",)

    def __init__(self, name, own_rows, foreign_rows, declared=False, order=10):
        self.name = name
        self.order = order
        self._own = np.asarray(own_rows, dtype=np.int64)
        self._foreign = np.asarray(foreign_rows, dtype=np.int64)
        self.declared = bool(declared)
        if self.declared:
            self.star_policy = "snapshot"
            self._star = np.union1d(self._own, self._foreign)
            self._own_pos = np.searchsorted(self._star, self._own)
            self._for_pos = np.searchsorted(self._star, self._foreign)
        else:
            self.star_policy = "own"
            self._star = self._own

    def rows(self):
        return self._own

    def star_rows(self):
        return self._star

    def apply(self, ctx):
        e = ctx.solver.E.array
        old = ctx.old[self]
        if self.declared:
            snap = ctx.star[self]
            star_own = snap[self._own_pos]
            star_foreign = snap[self._for_pos]
        else:
            star_own = e[self._own]
            star_foreign = e[self._foreign]
        e[self._own] = old + 0.5 * (star_own - old) + 0.15 * star_foreign


def test_verify_reads_flags_undeclared_foreign_read_and_passes_declared_snapshot():
    """
    `verify_reads(steps=3)` must detect a module that reads `E.array` on another
    module's rows without declaring them, and pass when declared with `"snapshot"`.
    """
    # 1. Undeclared foreign read -> must be flagged on all own rows of reader
    solver_bad = _solver()
    rw = _plane_rows(solver_bad, "x", 2)
    rr = _plane_rows(solver_bad, "x", 4)
    solver_bad.step_registry.register(_WriterToy("writer", rw, order=0))
    solver_bad.step_registry.register(
        _ForeignReaderToy("undeclared_reader", rr, rw, declared=False, order=10)
    )
    report_bad = solver_bad.step_registry.verify_reads(steps=3)
    report_bad_dict = dict(report_bad)
    assert report_bad_dict["writer"] == 0
    assert report_bad_dict["undeclared_reader"] == rr.size
    assert solver_bad.step_registry.n_steps == 3
    # The scratch probe must restore clean E* before advancing the real trajectory
    assert np.all(np.isfinite(solver_bad.E.array))
    assert np.all(np.isfinite(solver_bad.H.array))

    # 2. Declared foreign read via star_rows() and star_policy="snapshot" -> 0 flagged
    solver_ok = _solver()
    solver_ok.step_registry.register(_WriterToy("writer", rw, order=0))
    solver_ok.step_registry.register(
        _ForeignReaderToy("declared_reader", rr, rw, declared=True, order=10)
    )
    report_ok = solver_ok.step_registry.verify_reads(steps=3)
    assert report_ok == [("writer", 0), ("declared_reader", 0)]
    assert solver_ok.step_registry.n_steps == 3
    assert np.all(np.isfinite(solver_ok.E.array))


def _profile_step_registry_frames(solver):
    """Run one `solver.one_step()` under `sys.setprofile` and return `step_registry.py` function names."""
    frames = []

    def profiler(frame, event, _arg):
        if event == "call" and frame.f_code.co_filename.endswith("step_registry.py"):
            frames.append(frame.f_code.co_name)

    old_profiler = sys.getprofile()
    sys.setprofile(profiler)
    try:
        fn = solver.one_step
        fn()
    finally:
        sys.setprofile(old_profiler)
    return frames


@pytest.mark.parametrize(
    "bc_xy,bc_z",
    [
        ("pec", "pec"),
        ("pec", "abc"),
        ("periodic", "pec"),
        ("periodic", "abc"),
    ],
)
def test_t9_plain_step_structural_zero_registry_frames(bc_xy, bc_z):
    """
    T9 structural check (spec section 6): with no module registered,
    `registry.base is None`, `walk_base_slot(solver)[1]` is the bare base step,
    and during one step the only frame from `step_registry.py` is the `one_step`
    property getter (if any).
    """
    solver = _solver(bc_xy=bc_xy, bc_z=bc_z)
    reg = solver.step_registry
    assert reg.base is None
    assert reg._owners == {}  # no ownership map allocated for a plain solver
    slot_name, inner_fn = walk_base_slot(solver)
    assert inner_fn == _bare_step(solver)
    if bc_z == "abc":
        assert slot_name == "_one_step_backend"
    elif bc_xy == "periodic":
        assert slot_name == "_one_step_periodic"
    else:
        assert slot_name == "one_step"

    # Warm up step_0 setup, then profile a step
    solver.one_step()
    frames = _profile_step_registry_frames(solver)
    assert set(frames) <= {"one_step"}
    assert "step" not in frames

    # Mutation control: once a module is registered, the profiler MUST see "step"
    solver.step_registry.register(_WriterToy("toy", _plane_rows(solver, "x", 2)))
    frames_active = _profile_step_registry_frames(solver)
    assert "step" in frames_active


@pytest.mark.parametrize("bc_z", ["pec", "abc"])
def test_module_runs_inside_periodic_and_abc_wrappers(bc_z):
    """
    On the D25 sync base (`_one_step_with_periodic` outermost), a registered
    module must execute inside both `_one_step_with_periodic` and
    `_one_step_with_abc`, so terminal periodic copies see `E^{n+1}` after the
    constitutive update (spec section 7.2 item 3).
    """
    solver = _solver(bc_xy="periodic", bc_z=bc_z)
    twin_inside = _solver(bc_xy="periodic", bc_z=bc_z)
    twin_outside = _solver(bc_xy="periodic", bc_z=bc_z)

    # Include x=0 interior z=1 Ey rows so periodic copy along x (ey[-1, :, :] = ey[0, :, :])
    # depends on whether the module ran before or after the periodic copy.
    k = 1
    j = np.arange(1, solver.Ny - 1)
    rows = np.sort(solver.N + 0 + solver.Nx * j + solver.Nx * solver.Ny * k)
    gain = 0.37

    assert solver.one_step == solver._one_step_with_periodic
    solver.step_registry.register(_WriterToy("toy_p", rows, gain=gain))
    assert solver.one_step == solver._one_step_with_periodic
    if bc_z == "abc":
        assert solver._one_step_periodic == solver._one_step_with_abc

    for _ in range(5):
        solver.one_step()

        # Reference: toy runs inside both periodic and ABC wrappers
        old_in = twin_inside.E.array[rows].copy()
        if bc_z == "abc":
            twin_inside._capture_abc()
        _bare_step(twin_inside)()
        twin_inside.E.array[rows] = old_in + gain * (twin_inside.E.array[rows] - old_in)
        if bc_z == "abc":
            twin_inside._apply_abc()
        # Apply the periodic copy body via _one_step_with_periodic with no-op inner
        saved_inner = twin_inside._one_step_periodic
        twin_inside._one_step_periodic = lambda: None
        twin_inside._one_step_with_periodic()
        twin_inside._one_step_periodic = saved_inner

        # Control: toy runs outside the outermost wrapper
        old_out = twin_outside.E.array[rows].copy()
        twin_outside.one_step()
        twin_outside.E.array[rows] = old_out + gain * (
            twin_outside.E.array[rows] - old_out
        )

    assert np.array_equal(solver.E.array, twin_inside.E.array)
    assert np.array_equal(solver.H.array, twin_inside.H.array)
    # Control must differ on the periodic copy plane (x = Nx - 1)
    assert not np.array_equal(twin_inside.E.array, twin_outside.E.array)


def test_walk_base_slot_mutation_breaks_mur_ordering(monkeypatch):
    """
    Mutation control (spec section 9.1): if `walk_base_slot` always returned
    `("one_step", solver.one_step)` instead of walking inside `_one_step_with_abc`,
    the module would run after `_apply_abc` and fail the inside-Mur equality.
    """
    import wakis.step_registry as sr

    solver_ok = _solver(bc_xy="pec", bc_z="abc")
    rows = _plane_rows(solver_ok, "x", 1)
    solver_ok.step_registry.register(_WriterToy("toy_a", rows, gain=0.37))
    for _ in range(5):
        solver_ok.one_step()

    solver_mut = _solver(bc_xy="pec", bc_z="abc")
    monkeypatch.setattr(sr, "walk_base_slot", lambda s: ("one_step", s.one_step))
    solver_mut.step_registry.register(_WriterToy("toy_a", rows, gain=0.37))
    for _ in range(5):
        solver_mut.one_step()

    assert not np.array_equal(solver_mut.E.array, solver_ok.E.array)


def test_rules_r2_r7_r8_r9_compat_matrix_and_idempotent_register():
    """Verify rules R2, R7, R8, R9, `compat_matrix()`, `add_after_step()`, and idempotency."""
    solver = _solver()
    r2 = _plane_rows(solver, "x", 2)
    r4 = _plane_rows(solver, "x", 4)

    # R2: declared pair rejection in both registration orders
    mod_a = _WriterToy("mod_a", r2)
    mod_a.rejects = {"mod_b": "mod_a incompatible with mod_b"}
    mod_b = _WriterToy("mod_b", r4)
    solver.step_registry.register(mod_a)
    with pytest.raises(
        StepCompositionError, match="mod_a incompatible with mod_b"
    ) as err:
        solver.step_registry.register(mod_b)
    assert "mod_a" in str(err.value) and "mod_b" in str(err.value)
    assert solver.step_registry.modules() == (mod_a,)
    solver.step_registry.unregister(mod_a)

    solver.step_registry.register(mod_b)
    with pytest.raises(
        StepCompositionError, match="mod_a incompatible with mod_b"
    ) as err2:
        solver.step_registry.register(mod_a)
    assert "mod_a" in str(err2.value) and "mod_b" in str(err2.value)
    solver.step_registry.unregister(mod_b)

    # R7: declare_direct_write checks both orders (direct write first, H owner first)
    class _HToy(StepModule):
        phase = Phase.H_CONSTITUTIVE
        field = "H"
        runs_inline = True
        mpi = "replica"

        def __init__(self, name, h_rows):
            self.name = name
            self._rows = np.asarray(h_rows, dtype=np.int64)

        def rows(self):
            return self._rows

    solver.step_registry.declare_direct_write("H", r2[:5], "TFSFSource")
    with pytest.raises(StepCompositionError, match="TFSFSource"):
        solver.step_registry.register(_HToy("h_mod", r2))
    h_ok = solver.step_registry.register(_HToy("h_mod", r4))
    with pytest.raises(StepCompositionError, match="h_mod"):
        solver.step_registry.declare_direct_write("H", r4[:3], "TFSFSource")
    solver.step_registry.unregister(h_ok)

    # R8: mpi == "none" rejected when solver.use_mpi is True
    mpi_solver = _solver()
    mpi_solver.use_mpi = True
    no_mpi_mod = _WriterToy("no_mpi", r2)
    no_mpi_mod.mpi = "none"
    with pytest.raises(StepCompositionError, match="no_mpi does not support mpi"):
        mpi_solver.step_registry.register(no_mpi_mod)

    # R9: transposes() raises when module.transpose() returns None, succeeds otherwise
    solver.step_registry.register(_WriterToy("no_adj", r2))
    with pytest.raises(
        StepCompositionError, match="The adjoint does not support no_adj"
    ):
        solver.step_registry.transposes(stepper=object())
    solver.step_registry.unregister(solver.step_registry.modules()[0])

    class _TransposableToy(_WriterToy):
        def transpose(self, stepper):
            return ("block", self.name, stepper)

    t_mod = solver.step_registry.register(_TransposableToy("adj_ok", r2))
    sentinel = object()
    blocks = solver.step_registry.transposes(sentinel)
    assert blocks[Phase.E_CONSTITUTIVE] == [("block", "adj_ok", sentinel)]

    # Idempotent register() re-claims expanded rows without duplicating module
    t_mod._rows = np.union1d(r2, r4)
    solver.step_registry.register(t_mod)
    assert solver.step_registry.modules() == (t_mod,)
    assert solver.step_registry.owner_of(int(r4[0])) is t_mod

    # compat_matrix() and add_after_step()
    cm = solver.step_registry.compat_matrix()
    assert cm[("adj_ok", "adj_ok")] == "supported"
    assert cm[("adj_ok", "mpi")] == "supported"

    steps_recorded = []
    solver.step_registry.add_after_step(steps_recorded.append)
    solver.one_step()
    solver.one_step()
    assert steps_recorded == [1, 2]
    solver.step_registry.reset()
    assert steps_recorded == [1, 2, 0]


@pytest.mark.parametrize("bc_z", ("pec", "abc"))
def test_unregister_then_reregister_applies_new_module(bc_z):
    """
    Registering module A, unregistering it, and then registering module B on
    different rows must execute module B on every subsequent step and match a
    hand-written twin bitwise.

    Mutation control: if `unregister()` wrote `self.base` back into the
    innermost step slot (`setattr(self.solver, self._slot_name, self.base)`),
    `_installed` would remain `True` so registering module B would not
    re-install `registry.step`, leaving `mod_b.seen == []` and failing both the
    `len(mod_b.seen) == 5` check and the twin field comparison.
    """
    solver = _solver(bc_xy="pec", bc_z=bc_z)
    twin = _solver(bc_xy="pec", bc_z=bc_z)
    plain = _solver(bc_xy="pec", bc_z=bc_z)

    rows_a = _plane_rows(solver, "x", 2)
    rows_b = _plane_rows(solver, "x", 4)
    gain_a = 0.37
    gain_b = 1.9

    mod_a = solver.step_registry.register(_WriterToy("toy_a", rows_a, gain=gain_a))
    solver.step_registry.unregister(mod_a)
    assert solver.step_registry.modules() == ()

    mod_b = solver.step_registry.register(_WriterToy("toy_b", rows_b, gain=gain_b))
    assert solver.step_registry.modules() == (mod_b,)

    for n in range(5):
        old_b = twin.E.array[rows_b].copy()
        if bc_z == "abc":
            twin._capture_abc()
            twin._one_step_backend()
            star_b = twin.E.array[rows_b].copy()
            twin.E.array[rows_b] = old_b + gain_b * (star_b - old_b)
            twin._apply_abc()
        else:
            _bare_step(twin)()
            star_b = twin.E.array[rows_b].copy()
            twin.E.array[rows_b] = old_b + gain_b * (star_b - old_b)

        solver.one_step()
        plain.one_step()

        assert len(mod_b.seen) == n + 1
        assert mod_b.seen[n]["n"] == n
        assert np.array_equal(mod_b.seen[n]["old"], old_b)
        assert np.array_equal(mod_b.seen[n]["star"], star_b)
        assert np.array_equal(solver.E.array[rows_b], twin.E.array[rows_b])

    assert mod_a.seen == []
    assert len(mod_b.seen) == 5
    assert solver.step_registry.n_steps == 5
    assert np.array_equal(solver.E.array[rows_b], twin.E.array[rows_b])
    assert np.array_equal(solver.E.array, twin.E.array)
    assert np.array_equal(solver.H.array, twin.H.array)
    assert not np.array_equal(solver.E.array[rows_b], plain.E.array[rows_b])
