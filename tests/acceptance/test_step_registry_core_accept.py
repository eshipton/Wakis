"""
Locked acceptance tests of `wakis.step_registry` (registry core, milestone M1).

Reference results are built without the registry: a twin solver stepped with
the bare base step, with the toy update written out by hand. Grids are 13 x 11
x 7 cells (no power of two); every run takes 5 or 7 steps from a random state.
"""

import warnings

import numpy as np
import pytest

import wakis
from wakis.step_registry import (
    Phase,
    StepCompositionError,
    StepModule,
    StepOverlapWarning,
)


def _solver(bc_z="pec", seed=3):
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid, bc_low=["pec", "pec", bc_z], bc_high=["pec", "pec", bc_z], verbose=0
    )
    rng = np.random.default_rng(seed)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def _bare_step(solver):
    """The base step chosen by `SolverFIT3D.__init__` (serial CPU, no CPML)."""
    if getattr(solver, "imported_mkl", False) and not solver.use_gpu:
        return solver._one_step_mkl
    return solver._one_step


def _plane_rows(solver, comp, k):
    """Flat E rows of component `comp` on the interior of plane z index k."""
    c = "xyz".index(comp)
    i, j = np.meshgrid(
        np.arange(1, solver.Nx - 1), np.arange(1, solver.Ny - 1), indexing="ij"
    )
    return np.sort(
        (c * solver.N + i + solver.Nx * j + solver.Nx * solver.Ny * k).ravel()
    )


class Toy(StepModule):
    """E' = E^n + gain (E* - E^n) on its rows, with an accumulator as state."""

    phase = Phase.E_CONSTITUTIVE
    field = "E"
    backends = frozenset({"numpy"})
    mpi = "replica"
    halo = ("E",)

    def __init__(self, name, rows, gain, policy="exclusive", order=0, star_rows=None,
                 star_policy="own", supports=None, inline=False, clock=False):  # fmt: skip
        self.name = name
        self.runs_inline = inline
        self.needs_clock = clock
        self.order = order
        self.owner_policy = policy
        self.star_policy = star_policy
        self.supports = dict(supports or {})
        self._rows = np.asarray(rows, dtype=np.int64)
        self._star_rows = None if star_rows is None else np.asarray(star_rows, np.int64)
        self.gain = gain
        self.acc = np.zeros(self._rows.size)
        self.seen = []
        self.n_reset = 0

    def rows(self):
        return self._rows

    def star_rows(self):
        return self._rows if self._star_rows is None else self._star_rows

    def restrict(self, lost_rows):
        keep = ~np.isin(self._rows, lost_rows)
        self._rows, self.acc = self._rows[keep], self.acc[keep]

    def apply(self, ctx):
        e = ctx.solver.E.array
        old = ctx.old[self]
        star = e[self._rows].copy()
        self.seen.append(
            dict(n=ctx.n, t_n_s=ctx.t_n_s, t_half_s=ctx.t_half_s, t_np1_s=ctx.t_np1_s,  # noqa: C408
                 old=old.copy(), star=star,
                 snapshot=None if self.star_policy != "snapshot" else ctx.star[self].copy())
        )  # fmt: skip
        e[self._rows] = old + self.gain * (star - old)
        self.acc += star - old

    def state(self):
        return {"acc": self.acc}

    def set_state(self, state):
        self.acc[...] = state["acc"]

    def reset(self):
        self.acc[...] = 0.0
        self.n_reset += 1


def _toy_by_hand(e, rows, old, gain):
    e[rows] = old + gain * (e[rows] - old)


def test_registry_is_inert_without_modules():
    """No module: `one_step` is the bare base step itself, and steps identically."""
    solver, twin = _solver(), _solver()
    registry = solver.step_registry
    assert registry.modules() == ()
    assert registry.base is None
    assert solver.one_step == _bare_step(solver)
    for _ in range(5):
        solver.one_step()
        _bare_step(twin)()
    assert np.array_equal(solver.E.array, twin.E.array)
    assert np.array_equal(solver.H.array, twin.H.array)


def test_module_reads_levels_n_and_star_and_steps_like_the_hand_written_update():
    solver, twin = _solver(), _solver()
    rows = _plane_rows(solver, "x", 2)
    toy = solver.step_registry.register(Toy("toy_a", rows, 0.37))
    dt = float(solver.dt)
    for n in range(5):
        old = twin.E.array[rows].copy()
        solver.one_step()
        _bare_step(twin)()
        star = twin.E.array[rows].copy()
        _toy_by_hand(twin.E.array, rows, old, 0.37)
        seen = toy.seen[n]
        assert np.array_equal(seen["old"], old)
        assert np.array_equal(seen["star"], star)
        assert seen["n"] == n
        assert seen["t_n_s"] == n * dt
        assert seen["t_half_s"] == (n + 0.5) * dt
        assert seen["t_np1_s"] == (n + 1) * dt
    assert solver.step_registry.n_steps == 5
    assert np.array_equal(solver.E.array, twin.E.array)
    assert np.array_equal(solver.H.array, twin.H.array)
    assert not np.array_equal(toy.acc, np.zeros_like(toy.acc))  # the module did act


def test_module_runs_inside_the_mur_wrapper():
    """
    With ABC on z the module must act before `_apply_abc` (the Mur update reads
    plane 1 at the new time level). The run with the toy applied after the
    wrapper is the control: it must differ.
    """
    rows = _plane_rows(_solver("abc"), "x", 1)
    solver = _solver("abc")
    assert solver.one_step == solver._one_step_with_abc
    solver.step_registry.register(Toy("toy_a", rows, 0.37))
    assert solver.one_step == solver._one_step_with_abc  # the wrapper stays outermost
    inside, outside = _solver("abc"), _solver("abc")
    for _ in range(5):
        solver.one_step()
        old = inside.E.array[rows].copy()
        inside._capture_abc()
        inside._one_step_backend()
        _toy_by_hand(inside.E.array, rows, old, 0.37)
        inside._apply_abc()
        old = outside.E.array[rows].copy()
        outside.one_step()
        _toy_by_hand(outside.E.array, rows, old, 0.37)
    assert np.array_equal(solver.E.array, inside.E.array)
    assert np.array_equal(solver.H.array, inside.H.array)
    assert not np.array_equal(inside.E.array, outside.E.array)


@pytest.mark.parametrize("orders", [(0, 10), (10, 0)])
def test_disjoint_modules_give_the_same_bits_in_both_add_orders(orders):
    results = []
    for first in ("a", "b"):
        solver = _solver()
        toys = {
            "a": Toy("toy_a", _plane_rows(solver, "x", 2), 0.37, order=orders[0]),
            "b": Toy("toy_b", _plane_rows(solver, "x", 4), 1.9, order=orders[1]),
        }
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", StepOverlapWarning
            )  # disjoint rows: no warning
            for key in (first, "b" if first == "a" else "a"):
                solver.step_registry.register(toys[key])
        for _ in range(7):
            solver.one_step()
        results.append((solver.E.array.copy(), solver.H.array.copy()))
        names = [m.name for m in solver.step_registry.modules(Phase.E_CONSTITUTIVE)]
        assert names == (
            ["toy_a", "toy_b"] if orders[0] < orders[1] else ["toy_b", "toy_a"]
        )
    assert np.array_equal(results[0][0], results[1][0])
    assert np.array_equal(results[0][1], results[1][1])
    twin = _solver()
    ra, rb = _plane_rows(twin, "x", 2), _plane_rows(twin, "x", 4)
    for _ in range(7):
        oa, ob = twin.E.array[ra].copy(), twin.E.array[rb].copy()
        _bare_step(twin)()
        _toy_by_hand(twin.E.array, ra, oa, 0.37)
        _toy_by_hand(twin.E.array, rb, ob, 1.9)
    assert np.array_equal(results[0][0], twin.E.array)


@pytest.mark.parametrize("first", ["a", "b"])
def test_exclusive_owners_sharing_rows_are_rejected_in_both_add_orders(first):
    solver = _solver()
    rows = _plane_rows(solver, "x", 2)
    toys = {"a": Toy("toy_a", rows, 0.37), "b": Toy("toy_b", rows[::3], 1.9)}
    second = "b" if first == "a" else "a"
    solver.step_registry.register(toys[first])
    with pytest.raises(StepCompositionError) as err:
        solver.step_registry.register(toys[second])
    assert "toy_a" in str(err.value) and "toy_b" in str(err.value)
    assert isinstance(err.value, NotImplementedError)
    # The rejected module left no trace: the first one still owns all its rows
    assert solver.step_registry.owner_of(int(rows[0])) is toys[first]
    assert solver.step_registry.modules() == (toys[first],)


def test_paint_warns_gives_shared_rows_to_the_later_owner_and_error_policy_rejects():
    solver = _solver()
    rows = _plane_rows(solver, "x", 2)
    shared = rows[::3]
    early = solver.step_registry.register(Toy("toy_a", rows, 0.37, policy="paint"))
    with pytest.warns(StepOverlapWarning) as caught:
        late = solver.step_registry.register(Toy("toy_b", shared, 1.9, policy="paint"))
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "toy_a" in message and "toy_b" in message and str(shared.size) in message
    assert issubclass(StepOverlapWarning, UserWarning)
    assert np.array_equal(early.rows(), np.setdiff1d(rows, shared))
    assert solver.step_registry.owner_of(int(shared[0])) is late
    owners = solver.step_registry.owners("E")
    assert solver._edge_owners is owners
    assert owners.shape == (3 * solver.N,) and owners.dtype == np.int16
    assert np.count_nonzero(owners) == rows.size
    twin = _solver()
    kept = np.setdiff1d(rows, shared)
    for _ in range(5):
        solver.one_step()
        o1, o2 = twin.E.array[kept].copy(), twin.E.array[shared].copy()
        _bare_step(twin)()
        _toy_by_hand(twin.E.array, kept, o1, 0.37)
        _toy_by_hand(twin.E.array, shared, o2, 1.9)
    assert np.array_equal(solver.E.array, twin.E.array)

    strict = _solver()
    strict.step_registry.overlap_policy = "error"
    strict.step_registry.register(Toy("toy_a", rows, 0.37, policy="paint"))
    with pytest.raises(StepCompositionError):
        strict.step_registry.register(Toy("toy_b", shared, 1.9, policy="paint"))


@pytest.mark.parametrize("first", ["owner", "yielder"])
def test_yield_owner_keeps_only_unclaimed_rows_in_both_add_orders(first):
    solver = _solver()
    r2, r4 = _plane_rows(solver, "x", 2), _plane_rows(solver, "x", 4)
    toys = {
        "owner": Toy("toy_a", r4, 0.37),
        "yielder": Toy("toy_y", np.union1d(r2, r4), 1.9, policy="yield", order=10),
    }
    for key in (first, "yielder" if first == "owner" else "owner"):
        solver.step_registry.register(toys[key])
    solver.step_registry.compile()
    assert np.array_equal(toys["yielder"].rows(), r2)
    assert solver.step_registry.owner_of(int(r4[0])) is toys["owner"]


@pytest.mark.parametrize("first", ["writer", "reader"])
def test_snapshot_shows_star_level_on_rows_written_by_another_module(first):
    """
    The reader runs after the writer (order 10 > 0) and reads E* on the
    writer's rows: it must get the values from before the writer acted.
    """
    solver, twin = _solver(), _solver()
    rw, rr = _plane_rows(solver, "x", 2), _plane_rows(solver, "x", 4)
    star_rows = np.union1d(rr, rw)
    toys = {
        "writer": Toy("toy_w", rw, 0.37, order=0),
        "reader": Toy("toy_r", rr, 1.9, order=10, star_rows=star_rows,
                      star_policy="snapshot"),
    }  # fmt: skip
    for key in (first, "reader" if first == "writer" else "writer"):
        solver.step_registry.register(toys[key])
    for n in range(5):
        ow, orr = twin.E.array[rw].copy(), twin.E.array[rr].copy()
        solver.one_step()
        _bare_step(twin)()
        star = twin.E.array[star_rows].copy()
        _toy_by_hand(twin.E.array, rw, ow, 0.37)
        _toy_by_hand(twin.E.array, rr, orr, 1.9)
        assert np.array_equal(toys["reader"].seen[n]["snapshot"], star)
        # Control: after the writer acted, its rows no longer hold E*
        assert not np.array_equal(twin.E.array[rw], star[np.isin(star_rows, rw)])
    assert np.array_equal(solver.E.array, twin.E.array)


@pytest.mark.parametrize("first", ["writer", "reader"])
def test_foreign_star_read_without_snapshot_is_rejected(first):
    solver = _solver()
    rw, rr = _plane_rows(solver, "x", 2), _plane_rows(solver, "x", 4)
    toys = {
        "writer": Toy("toy_w", rw, 0.37),
        "reader": Toy(
            "toy_r", rr, 1.9, star_rows=np.union1d(rr, rw), star_policy="reject"
        ),
    }
    solver.step_registry.register(toys[first])
    with pytest.raises(StepCompositionError) as err:
        solver.step_registry.register(toys["reader" if first == "writer" else "writer"])
    assert "toy_w" in str(err.value) and "toy_r" in str(err.value)


def test_capability_reason_is_raised_at_registration():
    solver = _solver("abc")
    rows = _plane_rows(solver, "x", 2)
    toy = Toy(
        "toy_a", rows, 0.37, supports={"abc": "toy cannot run with Mur boundaries"}
    )
    with pytest.raises(
        StepCompositionError, match="toy cannot run with Mur boundaries"
    ):
        solver.step_registry.register(toy)
    assert solver.step_registry.modules() == ()
    # Control: the same module is accepted where the capability is not active
    plain = _solver()
    plain.step_registry.register(
        Toy("toy_a", _plane_rows(plain, "x", 2), 0.37,
            supports={"abc": "toy cannot run with Mur boundaries"})
    )  # fmt: skip
    assert len(plain.step_registry.modules()) == 1


def test_state_memory_and_reset_go_through_the_registry():
    solver = _solver()
    rows = _plane_rows(solver, "x", 2)
    toy = solver.step_registry.register(Toy("toy_a", rows, 0.37))
    for _ in range(5):
        solver.one_step()
    state = solver.step_registry.state_dict()
    assert list(state) == ["toy_a.acc"]
    assert state["toy_a.acc"] is toy.acc
    assert toy.memory_bytes()["host"] == toy.acc.nbytes
    assert solver.step_registry.memory_bytes()["host"] >= toy.acc.nbytes
    saved = {k: v.copy() for k, v in state.items()}
    solver.step_registry.reset()
    assert toy.n_reset == 1 and solver.step_registry.n_steps == 0
    assert not np.any(toy.acc)
    solver.step_registry.set_state(saved)
    assert np.array_equal(toy.acc, saved["toy_a.acc"])
    text = solver.step_registry.describe()
    assert "toy_a" in text and "E_CONSTITUTIVE" in text and str(rows.size) in text


@pytest.mark.parametrize("bc_z", ["pec", "abc"])
def test_unregister_leaves_a_pass_through_and_the_boundary_wrapper(bc_z):
    """Unregistering must not write to any step slot (a wrapper may sit on top)."""
    solver, twin = _solver(bc_z), _solver(bc_z)
    toy = solver.step_registry.register(Toy("toy_a", _plane_rows(solver, "x", 2), 0.37))
    solver.step_registry.unregister(toy)
    assert solver.step_registry.modules() == ()
    assert np.count_nonzero(solver.step_registry.owners("E")) == 0
    if bc_z == "abc":
        assert solver.one_step == solver._one_step_with_abc
    for _ in range(5):
        solver.one_step()
        twin.one_step()  # no module was ever registered on the twin
    assert np.array_equal(solver.E.array, twin.E.array)
    assert np.array_equal(solver.H.array, twin.H.array)
    assert toy.seen == []


def test_inline_modules_install_the_composed_step_only_if_they_need_the_clock():
    """
    A module run by a call site inside the base step leaves the registry
    inert, unless it needs the step index and times: then the composed step
    is installed so that the counter advances. The registry never applies an
    inline module itself.
    """
    solver = _solver()
    passive = Toy("toy_inline", _plane_rows(solver, "x", 2), 0.37, inline=True)
    solver.step_registry.register(passive)
    assert solver.step_registry.base is None
    assert solver.one_step == _bare_step(solver)
    assert solver.step_registry.owner_of(int(passive.rows()[0])) is passive

    clocked, twin = _solver(), _solver()
    toy = Toy("toy_clock", _plane_rows(clocked, "x", 2), 0.37, inline=True, clock=True)
    clocked.step_registry.register(toy)
    assert clocked.step_registry.base == _bare_step(clocked)
    for _ in range(5):
        clocked.one_step()
        _bare_step(twin)()
    assert clocked.step_registry.n_steps == 5
    assert toy.seen == []
    assert np.array_equal(clocked.E.array, twin.E.array)
