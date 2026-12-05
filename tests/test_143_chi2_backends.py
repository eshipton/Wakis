# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Milestone C-M3-A backend and MPI tests for ``chi^(2)`` and Kerr nonlinear media:

a. ``StepRegistry.register()`` rejects ``mpi="bogus"`` naming the module and
   accepts ``mpi="iterative"`` serially, with ``compat_matrix()`` reporting
   ``"supported"`` for ``mpi="iterative"``.
b. Serial local solvers (``_solve_local_poly``, ``_solve_cubic_kerr_edge``,
   ``_solve_cubic_kerr_cell``) with ``owned=None, reduce_max=None`` match an
   all-True mask and identity reducer bit-for-bit with identical iteration
   counts, while an inflating reducer or unmasked outlier row changes the
   iteration count.
c. GPU (``--gpu``): the four local solvers (``_solve_local_poly``,
   ``_solve_cubic_kerr_edge``, ``_solve_cubic_kerr_cell``,
   ``_solve_fixed_point_kerr``) on random inputs equal NumPy within ``1e-13``
   relative with equal iteration counts.
d. MPI (``mpiexec -n 2`` and ``-n 3``): a Kerr ``'cell'`` box confined to the
   middle slab and ``method="fixed_point"`` groups run 50 steps without
   deadlock and equal serial within ``1e-12`` relative.
"""

from __future__ import annotations

import numpy as np
import pytest

import wakis
import wakis.nonlinear as nl
from wakis.dispersive import Debye
from wakis.nonlinear import (
    KerrMaterial,
    _solve_cubic_kerr_cell,
    _solve_cubic_kerr_edge,
    _solve_fixed_point_kerr,
    _solve_local_poly,
)
from wakis.sources import CurrentSource, GaussianSource
from wakis.step_registry import (
    Phase,
    StepCompositionError,
    StepModule,
    compat_matrix,
)

try:
    from mpi4py import MPI

    MPI_SIZE = MPI.COMM_WORLD.Get_size()
    MPI_RANK = MPI.COMM_WORLD.Get_rank()
except ImportError:  # pragma: no cover
    MPI = None
    MPI_SIZE = 1
    MPI_RANK = 0

needs_mpi = pytest.mark.skipif(MPI_SIZE < 2, reason="needs mpiexec -n >= 2")


@pytest.fixture
def gpu_only(use_gpu):
    if not use_gpu:
        pytest.skip("GPU only (pytest --gpu)")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    return cp


def _small_solver(monkeypatch, nx=7, ny=5, nz=9, use_mpi=False, dt=None):
    """Build a small non-power-of-two PEC solver."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    kw = {"use_mpi": True} if use_mpi else {}
    grid = wakis.GridFIT3D(-0.1, 0.1, -0.1, 0.1, -0.3, 0.3, nx, ny, nz, verbose=0, **kw)
    return wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        dt=dt,
        cfln=0.4,
        verbose=0,
        **kw,
    )


def test_register_rejects_bogus_mpi_and_accepts_iterative(monkeypatch):
    """
    `register()` rejects `mpi="bogus"` with `StepCompositionError` naming the
    module, and accepts `mpi="iterative"` with `compat_matrix()` reporting
    `"supported"` for the `mpi` capability.
    """
    solver = _small_solver(monkeypatch)

    class _BogusMPIModule(StepModule):
        name = "bogus_mpi_mod"
        phase = Phase.E_CONSTITUTIVE
        order = 45
        field = "E"
        owner_policy = "paint"
        star_policy = "own"
        mpi = "bogus"

    class _IterMPIModule(StepModule):
        name = "iter_mpi_mod"
        phase = Phase.E_CONSTITUTIVE
        order = 45
        field = "E"
        owner_policy = "paint"
        star_policy = "own"
        mpi = "iterative"

    with pytest.raises(StepCompositionError, match="bogus_mpi_mod"):
        solver.step_registry.register(_BogusMPIModule())
    assert solver.step_registry.modules() == ()

    iter_mod = solver.step_registry.register(_IterMPIModule())
    assert iter_mod in solver.step_registry.modules()

    m = compat_matrix([_IterMPIModule, _BogusMPIModule])
    assert m[("iter_mpi_mod", "mpi")] == "supported"
    assert m[("bogus_mpi_mod", "mpi")] != "supported"


def test_serial_solvers_owned_mask_and_reducer():
    """
    `_solve_local_poly`, `_solve_cubic_kerr_edge`, and `_solve_cubic_kerr_cell`
    with `owned=None, reduce_max=None` give bitwise the same result and
    iteration count as an all-True mask with an identity reducer; a reducer
    returning a larger residual value or an unmasked outlier row increases the
    iteration count.
    """
    rng = np.random.default_rng(3)
    n_edges = 33
    n_cells = 11
    inv = np.arange(n_edges, dtype=np.int64) % n_cells

    a = 2.1 + 0.25 * rng.uniform(-1.0, 1.0, n_edges)
    c2 = 0.015 * rng.uniform(-1.0, 1.0, n_edges)
    c3 = 0.012 * rng.uniform(0.3, 1.0, n_edges)
    rhs = rng.uniform(-1.0, 1.0, n_edges)
    e_init = rhs / a

    mask_edges = np.ones(n_edges, dtype=bool)
    mask_cells = np.ones(n_cells, dtype=bool)
    def ident(v):
        return float(v)

    # Inflate positive residuals (< 0.1) by 1e3 while keeping max|E| (~1) and 0 unchanged
    def inflate(v):
        return 1.0e3 * float(v) if float(v) < 0.1 else float(v)


    solvers = [
        (
            "local_poly",
            mask_edges,
            lambda m, r: _solve_local_poly(
                c3, c2, a, rhs, e_init, max_iter=6, tol=1e-13, owned=m, reduce_max=r
            ),
        ),
        (
            "kerr_edge",
            mask_edges,
            lambda m, r: _solve_cubic_kerr_edge(
                a, c3, rhs, e_init, max_iter=6, tol=1e-13, owned=m, reduce_max=r
            ),
        ),
        (
            "kerr_cell",
            mask_cells,
            lambda m, r: _solve_cubic_kerr_cell(
                a,
                c3,
                rhs,
                e_init,
                inv,
                n_cells,
                max_iter=6,
                tol=1e-13,
                owned=m,
                reduce_max=r,
            ),
        ),
    ]

    for label, full_mask, run in solvers:
        out_default = run(None, None)
        it_default = nl._last_solver_iters

        out_ident = run(full_mask, ident)
        it_ident = nl._last_solver_iters

        out_inflated = run(full_mask, inflate)
        it_inflated = nl._last_solver_iters

        assert np.array_equal(out_default, out_ident), label
        assert it_default == it_ident >= 2, label
        assert it_inflated > it_default, label
        assert np.allclose(out_default, out_inflated, rtol=1e-13, atol=0.0), label

    # Control on `owned`: one strongly nonlinear unowned edge requires extra iterations
    # when included in `owned`, but is ignored by the stopping check when masked out.
    c3_mixed = np.full(n_edges, 1.0e-16)
    c3_mixed[-1] = 0.25
    rhs_mixed = np.ones(n_edges)
    e0_mixed = rhs_mixed / a
    mask_drop_last = np.ones(n_edges, dtype=bool)
    mask_drop_last[-1] = False

    _solve_cubic_kerr_edge(
        a, c3_mixed, rhs_mixed, e0_mixed, owned=mask_drop_last, reduce_max=ident
    )
    it_masked = nl._last_solver_iters
    _solve_cubic_kerr_edge(
        a, c3_mixed, rhs_mixed, e0_mixed, owned=mask_edges, reduce_max=ident
    )
    it_unmasked = nl._last_solver_iters
    assert it_masked == 1 and it_unmasked > it_masked


def test_gpu_local_solvers_equal_numpy_same_iters(gpu_only):
    """
    On `--gpu`, `_solve_local_poly`, `_solve_cubic_kerr_edge`,
    `_solve_cubic_kerr_cell`, and `_solve_fixed_point_kerr` on random inputs
    equal NumPy within `1e-13` relative with identical iteration counts.
    """
    cp = gpu_only
    rng = np.random.default_rng(3)
    n_edges = 39
    n_cells = 13
    inv_np = np.arange(n_edges, dtype=np.int64) % n_cells
    inv_cp = cp.asarray(inv_np)

    a_np = 2.2 + 0.3 * rng.uniform(-1.0, 1.0, n_edges)
    c2_np = 0.03 * rng.uniform(-1.0, 1.0, n_edges)
    c3_np = 0.04 * rng.uniform(0.3, 1.0, n_edges)
    # Mix quadratic-only (c3 == 0) and cubic Newton rows in _solve_local_poly
    c3_poly_np = c3_np.copy()
    c3_poly_np[::3] = 0.0
    rhs_np = rng.uniform(-1.0, 1.0, n_edges)
    e0_np = rhs_np / a_np

    a_cp = cp.asarray(a_np)
    c2_cp = cp.asarray(c2_np)
    c3_cp = cp.asarray(c3_np)
    c3_poly_cp = cp.asarray(c3_poly_np)
    rhs_cp = cp.asarray(rhs_np)
    e0_cp = cp.asarray(e0_np)

    cases = [
        (
            "local_poly",
            lambda: _solve_local_poly(c3_poly_np, c2_np, a_np, rhs_np, e0_np),
            lambda: _solve_local_poly(c3_poly_cp, c2_cp, a_cp, rhs_cp, e0_cp),
            lambda: _solve_local_poly(
                c3_poly_np, 0.0 * c2_np, 0.0 * c3_poly_np + a_np, rhs_np, e0_np
            ),
        ),
        (
            "cubic_kerr_edge",
            lambda: _solve_cubic_kerr_edge(a_np, c3_np, rhs_np, e0_np),
            lambda: _solve_cubic_kerr_edge(a_cp, c3_cp, rhs_cp, e0_cp),
            lambda: _solve_cubic_kerr_edge(a_np, 0.0 * c3_np, rhs_np, e0_np),
        ),
        (
            "cubic_kerr_cell",
            lambda: _solve_cubic_kerr_cell(a_np, c3_np, rhs_np, e0_np, inv_np, n_cells),
            lambda: _solve_cubic_kerr_cell(a_cp, c3_cp, rhs_cp, e0_cp, inv_cp, n_cells),
            lambda: _solve_cubic_kerr_cell(
                a_np, 0.0 * c3_np, rhs_np, e0_np, inv_np, n_cells
            ),
        ),
        (
            "fixed_point_kerr",
            lambda: _solve_fixed_point_kerr(
                a_np, c3_np, rhs_np, e0_np, max_iter=12, inv=inv_np, n_cells=n_cells
            ),
            lambda: _solve_fixed_point_kerr(
                a_cp, c3_cp, rhs_cp, e0_cp, max_iter=12, inv=inv_cp, n_cells=n_cells
            ),
            lambda: _solve_fixed_point_kerr(
                a_np,
                0.0 * c3_np,
                rhs_np,
                e0_np,
                max_iter=12,
                inv=inv_np,
                n_cells=n_cells,
            ),
        ),
    ]

    for name, fn_cpu, fn_gpu, fn_lin in cases:
        res_cpu = fn_cpu()
        it_cpu = nl._last_solver_iters
        res_gpu = fn_gpu().get()
        it_gpu = nl._last_solver_iters
        res_lin = fn_lin()

        scale = float(np.max(np.abs(res_cpu)))
        assert scale > 0.0
        # Control: nonlinear terms change the solution by > 1e-3 of max
        assert float(np.max(np.abs(res_cpu - res_lin))) > 1e-3 * scale, name
        assert float(np.max(np.abs(res_gpu - res_cpu))) <= 1e-13 * scale, name
        assert it_gpu == it_cpu >= 2, name


def _mpi_middle_box_materials(emax, scale=1.0):
    """
    Build a Kerr `'cell'` box confined to the middle slab ``z in [-0.04, 0.04]``
    and two `method="fixed_point"` Kerr groups (one crossing slab boundaries,
    one confined to the upper slab).
    """
    eps = 2.0
    chi3 = scale * 0.012 * eps / (3.0 * emax**2)
    kerr_cell_mid = KerrMaterial(
        eps_inf=eps,
        chi3=chi3,
        f_R=0.15,
        omega_R=2.0 * np.pi * 1.5e9,
        gamma_R=2.0 * np.pi * 4.0e8,
        poles=[Debye(delta_eps=0.25, tau=1.1e-10)],
        coupling="cell",
        method="newton",
    )
    fp_span = KerrMaterial(
        eps_inf=2.2,
        chi3=chi3,
        coupling="edge",
        method="fixed_point",
        max_iter=8,
    )
    fp_cell_top = KerrMaterial(
        eps_inf=1.9,
        chi3=chi3,
        coupling="cell",
        method="fixed_point",
        max_iter=8,
    )
    return [
        (fp_span, (0.0, 0.0, -0.04), (0.09, 0.08, 0.36)),
        (kerr_cell_mid, (0.0, 0.0, 0.0), (0.08, 0.07, 0.07)),
        (fp_cell_top, (0.0, 0.0, 0.21), (0.08, 0.07, 0.08)),
    ]


def _pulse():
    return CurrentSource(
        GaussianSource(frequency=1.8e9, fwidth=1.2e9),
        component="x",
        center=(0.01, -0.01, -0.22),
    )


@needs_mpi
def test_mpi_middle_slab_cell_and_fixed_point_equal_serial(monkeypatch):
    """
    Under MPI (2, 3 and 4 ranks), a Kerr `'cell'` box confined to the middle slab
    and `method="fixed_point"` groups run 50 steps without deadlock and equal
    serial within `1e-12` relative with identical sweep counts.
    """
    n_steps = 50
    nz = 36  # z nodes divisible by 2, 3 and 4 ranks, non-power-of-two

    probe = _small_solver(monkeypatch, nz=nz)
    dt = float(probe.dt)
    probe.emsolve(n_steps, source=_pulse())
    emax = float(np.max(np.abs(probe.E.toarray())))

    s_mpi = _small_solver(monkeypatch, nz=nz, use_mpi=True, dt=dt)
    for mat, center, size in _mpi_middle_box_materials(emax):
        s_mpi.add_nonlinear_material(mat, center=center, size=size)
    # On 3 ranks, rank 0 and rank 2 hold 0 local edges of the middle-slab box (group 1)
    if MPI_SIZE == 3 and MPI_RANK in (0, 2):
        assert s_mpi._nonlinear_groups[1]["idx_host"].size == 0

    counts_mpi = []
    s_mpi.step_registry.add_after_step(
        lambda n: counts_mpi.append(int(s_mpi.get_nonlinear_sweep_count()))
    )
    s_mpi.emsolve(n_steps, source=_pulse())
    w_mpi = float(s_mpi.nonlinear_field_energy())
    e_mpi = s_mpi.mpi_gather_asField("E")

    # Control: bypassing _mpi_allreduce_max causes per-rank sweep counts to diverge
    s_byp = _small_solver(monkeypatch, nz=nz, use_mpi=True, dt=dt)
    for mat, center, size in _mpi_middle_box_materials(emax):
        s_byp.add_nonlinear_material(mat, center=center, size=size)
    s_byp._mpi_allreduce_max = lambda value: float(value)
    counts_byp = []
    s_byp.step_registry.add_after_step(
        lambda n: counts_byp.append(int(s_byp.get_nonlinear_sweep_count()))
    )
    s_byp.emsolve(n_steps, source=_pulse())

    comm = MPI.COMM_WORLD
    all_counts = comm.gather(counts_mpi, root=0)
    all_byp = comm.gather(counts_byp, root=0)
    if MPI_RANK != 0:
        return

    s_ser = _small_solver(monkeypatch, nz=nz, use_mpi=False, dt=dt)
    for mat, center, size in _mpi_middle_box_materials(emax):
        s_ser.add_nonlinear_material(mat, center=center, size=size)
    counts_ser = []
    s_ser.step_registry.add_after_step(
        lambda n: counts_ser.append(int(s_ser.get_nonlinear_sweep_count()))
    )
    s_ser.emsolve(n_steps, source=_pulse())
    w_ser = float(s_ser.nonlinear_field_energy())

    s_lin = _small_solver(monkeypatch, nz=nz, use_mpi=False, dt=dt)
    for mat, center, size in _mpi_middle_box_materials(emax, scale=0.0):
        s_lin.add_nonlinear_material(mat, center=center, size=size)
    s_lin.emsolve(n_steps, source=_pulse())

    a = e_mpi.toarray()
    b = s_ser.E.toarray()
    max_b = float(np.max(np.abs(b)))
    assert max_b > 0.0
    assert float(np.max(np.abs(b - s_lin.E.toarray()))) > 1e-4 * max_b
    assert float(np.max(np.abs(a - b))) <= 1e-12 * max_b
    assert abs(w_mpi - w_ser) <= 1e-12 * abs(w_ser)
    for r, c in enumerate(all_counts):
        assert c == counts_ser, f"rank {r} sweep counts differ from serial"
    assert any(c != counts_ser for c in all_byp)
