# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Locked acceptance tests for chi(2) milestone C-M3 (``notes/specs/chi2_spec.md``
sections 5, 8 (T12, T13), 9.3 and 10 (deviation X1)).

Items covered:

1. X1: owned-row mask, Allreduce of the solve residual, in-loop exchange
   (``StepModule.mpi = "iterative"``, ``StepContext.exchange``,
   ``StepContext.allreduce_max``); MPI equal to serial (T13).
2. CuPy (unfused) execution of the nonlinear module; equal to NumPy (T13).
3. ``memory_bytes`` / ``estimate_bytes`` / ``estimate_seconds`` of the nonlinear
   module and their use in ``wakis.estimate.estimate``.
4. CPML weight clipping and T12 (reflection of a crystal running into the CPML).
5. The section 5 compatibility rows as tests.

Thresholds are copied from the spec rows:

* T13: "equal to serial NumPy | 1e-12 relative after 200 steps, same sweep counts".
* T12: "gate R <= 1e-2 in amplitude at 20 cells per harmonic wavelength".
* memory: the registry M4 convention, estimate within 10 % of the measurement.

MPI tests run with ``mpiexec -n 2`` and ``-n 3`` (``-k mpi``); GPU tests with
``pytest --gpu``. Nonlinear coefficients are scaled up for test economy and set
from the dimensionless ``delta = 2 chi2 E / eps_r`` (about 1e-2) with the field
amplitude measured in a linear run of the same set-up.
"""

from __future__ import annotations

import re
import tracemalloc
import warnings

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c as c_light
from scipy.constants import mu_0, epsilon_0

import wakis
from wakis.chi2 import Chi2Material
from wakis.dispersive import Debye, DispersiveMaterial, Lorentz
from wakis.estimate import estimate
from wakis.lumped import LumpedElement
from wakis.nonlinear import KerrMaterial, NonlinearModule
from wakis.sources import CurrentSource, GaussianSource
from wakis.step_registry import (
    Phase,
    StepCompositionError,
    StepModule,
    compat_matrix,
)
from wakis.tfsf import TFSFSource

try:
    from mpi4py import MPI

    MPI_SIZE = MPI.COMM_WORLD.Get_size()
    MPI_RANK = MPI.COMM_WORLD.Get_rank()
except ImportError:  # pragma: no cover
    MPI = None
    MPI_SIZE = 1
    MPI_RANK = 0

needs_mpi = pytest.mark.skipif(MPI_SIZE < 2, reason="needs mpiexec -n >= 2")

COMPLEX_TEXT = (
    "Nonlinear media require real-valued fields (float64/float32); "
    "complex-dtype fields are not supported because applying |E|^2 E to a "
    "complex phasor overpredicts SPM by 4/3 and omits 3*omega THG."
)
TETE_TEXT = "scheme='tete' does not support nonlinear materials; use scheme='yee'."
FUSED_TEXT = (
    "Nonlinear media do not support the fused GPU step (fused=True) yet; "
    "use fused=False."
)
LEGACY_TFSF_TEXT = (
    "Nonlinear media are not supported with the legacy beam TFSF/PML block; use CPML."
)


@pytest.fixture
def gpu_only(use_gpu):
    if not use_gpu:
        pytest.skip("GPU only (pytest --gpu)")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")


def _diag_chi2(xxx, yyy=0.0, zzz=0.0):
    chi = np.zeros((3, 3, 3))
    chi[0, 0, 0], chi[1, 1, 1], chi[2, 2, 2] = xxx, yyy, zzz
    return chi


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


# ===========================================================================
# Shared set-up for T13 (MPI and CuPy): 7 x 5 x 42 nodes, PEC box, a current
# pulse near z_min so that the far slabs stay exactly zero for the first steps,
# a chi2 + chi3 + Lorentz crystal crossing every slab boundary (2 and 3 ranks)
# and a Kerr 'cell' + Raman box that lies in the last slab only.
# ===========================================================================

_NZ = -(-42 // MPI_SIZE) * MPI_SIZE  # 42 z nodes (44 on 4 ranks): GridFIT3D needs Nz % size == 0
_N_STEPS = 200


def _cavity(use_mpi=False, dt=None, use_gpu=False):
    kw = {"use_mpi": True} if use_mpi else {}
    grid = wakis.GridFIT3D(-0.1, 0.1, -0.1, 0.1, -0.3, 0.3, 7, 5, _NZ, verbose=0, **kw)
    return wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        dt=dt,
        cfln=0.4,
        use_gpu=use_gpu,
        verbose=0,
        **kw,
    )


def _pulse_source():
    return CurrentSource(
        GaussianSource(frequency=1.8e9, fwidth=1.2e9),
        component="x",
        center=(0.01, -0.01, -0.22),
    )


def _t13_materials(emax, scale=1.0):
    """chi2 (edge) + chi3 + Lorentz crystal and a Kerr 'cell' + Raman box; delta about 1e-2."""
    eps = 2.2
    chi2 = scale * 0.01 * eps / (2.0 * emax)
    chi3 = scale * 0.01 * eps / (3.0 * emax**2)
    crystal = Chi2Material(
        eps_inf=eps,
        chi3=chi3,
        chi2_m_per_V=_diag_chi2(chi2, -0.7 * chi2, 0.5 * chi2),
        poles=[Lorentz(delta_eps=0.4, omega_0=2.0 * np.pi * 1.8e9, gamma=5.0e8)],
        stencil="edge",
    )
    kerr = KerrMaterial(
        eps_inf=1.8,
        chi3=chi3,
        f_R=0.2,
        omega_R=2.0 * np.pi * 1.5e9,
        gamma_R=2.0 * np.pi * 4.0e8,
        poles=[Debye(delta_eps=0.3, tau=1.2e-10)],
        coupling="cell",
    )
    return [
        (crystal, (0.0, 0.0, -0.05), (0.09, 0.08, 0.40)),
        (kerr, (0.0, 0.0, 0.20), (0.09, 0.08, 0.12)),
    ]


def _attach(solver, materials):
    for mat, center, size in materials:
        solver.add_nonlinear_material(mat, center=center, size=size)


def _linear_emax(dt):
    """max|E| [V/m] after `_N_STEPS` steps of the vacuum cavity (serial, NumPy)."""
    s = _cavity(dt=dt)
    s.emsolve(_N_STEPS, source=_pulse_source())
    return float(np.max(np.abs(s.E.toarray())))


def _run_emsolve(solver):
    """Run `_N_STEPS` steps, recording the global nonlinear sweep count after every step."""
    counts = []
    solver.step_registry.add_after_step(
        lambda n: counts.append(int(solver.get_nonlinear_sweep_count()))
    )
    solver.emsolve(_N_STEPS, source=_pulse_source())
    return counts


def _serial_reference(monkeypatch, dt, emax, scale=1.0):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    s = _cavity(dt=dt)
    _attach(s, _t13_materials(emax, scale))
    counts = _run_emsolve(s)
    return s, counts


# ===========================================================================
# Item 1 / T13: MPI 2 and 3 ranks
# ===========================================================================


@needs_mpi
def test_mpi_chi2_kerr_equals_serial_same_sweeps(monkeypatch):
    """
    T13 (MPI): chi2 + Kerr crystal crossing the slab boundaries, 200 steps:
    gathered E equal to serial NumPy within 1e-12 relative, the per-step sweep
    count on every rank equal to the serial one, and `nonlinear_field_energy()`
    (owned rows only, reduced over ranks) equal to serial within 1e-12 relative.
    A Kerr box lies in the last slab only: the other ranks hold no row of it
    and must not deadlock.

    Controls: the nonlinear terms change the serial field by more than 1e-4 of
    its max; with the Allreduce of the solve residual bypassed
    (`_mpi_allreduce_max` returning its argument) the per-step sweep counts of
    at least one rank differ from serial (the far slabs are exactly zero during
    the first steps and converge in one iteration on their own).
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    dt = float(_cavity().dt)
    emax = _linear_emax(dt)

    s_mpi = _cavity(use_mpi=True, dt=dt)
    _attach(s_mpi, _t13_materials(emax))
    counts_mpi = _run_emsolve(s_mpi)
    W_mpi = float(s_mpi.nonlinear_field_energy())
    E_mpi = s_mpi.mpi_gather_asField("E")

    # Control run with the residual reduction bypassed (collective-free)
    s_byp = _cavity(use_mpi=True, dt=dt)
    _attach(s_byp, _t13_materials(emax))
    s_byp._mpi_allreduce_max = lambda value: float(value)
    counts_byp = _run_emsolve(s_byp)

    comm = MPI.COMM_WORLD
    all_counts = comm.gather(counts_mpi, root=0)
    all_byp = comm.gather(counts_byp, root=0)
    if MPI_RANK != 0:
        return

    s_ser, counts_ser = _serial_reference(monkeypatch, dt, emax)
    s_lin, _ = _serial_reference(monkeypatch, dt, emax, scale=0.0)
    a = E_mpi.toarray()
    b = s_ser.E.toarray()
    max_b = float(np.max(np.abs(b)))
    assert max_b > 0.0
    assert float(np.max(np.abs(b - s_lin.E.toarray()))) > 1e-4 * max_b
    assert float(np.max(np.abs(a - b))) <= 1e-12 * max_b
    assert len(counts_ser) == _N_STEPS and max(counts_ser) >= 2
    for r, c in enumerate(all_counts):
        assert c == counts_ser, f"rank {r} sweep counts differ from serial"
    W_ser = float(s_ser.nonlinear_field_energy())
    assert abs(W_mpi - W_ser) <= 1e-12 * abs(W_ser)
    assert any(c != counts_ser for c in all_byp)


class _ZJacobi(StepModule):
    """Test module with a z reach of one layer: `n_sweeps` Jacobi smoothing sweeps per step."""

    name = "zjacobi_test"
    phase = Phase.E_CONSTITUTIVE
    order = 45
    field = "E"
    owner_policy = "paint"
    star_policy = "own"
    mpi = "iterative"
    halo = ("E",)

    def __init__(self, solver, n_sweeps=4, exchange=True):
        self.solver = solver
        self.n_sweeps = n_sweeps
        self.exchange = exchange
        self.reduced = []
        nx, ny, nz = solver.Nx, solver.Ny, solver.Nz
        i, j, k = np.meshgrid(
            np.arange(0, nx - 1),
            np.arange(1, ny - 1),
            np.arange(1, nz - 1),
            indexing="ij",
        )
        self._rows = np.sort((i + nx * j + nx * ny * k).ravel()).astype(np.int64)
        self._s = nx * ny

    def rows(self):
        return self._rows

    def apply(self, ctx):
        E = ctx.solver.E.array
        r, s = self._rows, self._s
        for _ in range(self.n_sweeps):
            E[r] = E[r] + 0.2 * (E[r + s] + E[r - s] - 2.0 * E[r])
            if self.exchange:
                ctx.exchange("E")
        rank = getattr(ctx.solver, "rank", 0) if ctx.solver.use_mpi else 0
        self.reduced.append(ctx.allreduce_max(float(rank)))


def _zjacobi_run(monkeypatch, use_mpi, dt, exchange=True):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    s = _cavity(use_mpi=use_mpi, dt=dt)
    mod = s.step_registry.register(_ZJacobi(s, exchange=exchange))
    s.emsolve(_N_STEPS, source=_pulse_source())
    return s, mod


@needs_mpi
def test_mpi_iterative_module_in_loop_exchange(monkeypatch):
    """
    X1 mechanism: a module declaring `mpi = "iterative"` registers under MPI and
    exchanges E ghosts inside `apply()` through `ctx.exchange("E")`; with it the
    gathered E equals serial within 1e-12 relative after 200 steps.
    `ctx.allreduce_max` returns the maximum over ranks (serial: the argument).
    Control: without the in-loop exchange the MPI result differs from serial by
    more than 1e-6 relative (ghost rows lag by one sweep).
    """
    dt = float(_cavity().dt)
    s_mpi, mod = _zjacobi_run(monkeypatch, True, dt)
    E_mpi = s_mpi.mpi_gather_asField("E")
    assert all(v == float(MPI_SIZE - 1) for v in mod.reduced)
    s_bad, _ = _zjacobi_run(monkeypatch, True, dt, exchange=False)
    E_bad = s_bad.mpi_gather_asField("E")
    if MPI_RANK != 0:
        return
    s_ser, mod_ser = _zjacobi_run(monkeypatch, False, dt)
    assert all(v == 0.0 for v in mod_ser.reduced)
    b = s_ser.E.toarray()
    max_b = float(np.max(np.abs(b)))
    assert max_b > 0.0
    assert float(np.max(np.abs(E_mpi.toarray() - b))) <= 1e-12 * max_b
    assert float(np.max(np.abs(E_bad.toarray() - b))) > 1e-6 * max_b


def test_serial_sweep_count_and_context_helpers(monkeypatch):
    """
    Serial: `get_nonlinear_sweep_count()` is 0 before the first step and at least
    2 once the Kerr Newton solve runs; a module with `mpi = "iterative"` registers
    and `ctx.exchange` / `ctx.allreduce_max` are serial no-ops (identity).
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    s = _cavity()
    dt = float(s.dt)
    emax = _linear_emax(dt)
    _attach(s, _t13_materials(emax))
    assert s.get_nonlinear_sweep_count() == 0
    counts = _run_emsolve(s)
    assert max(counts) >= 2
    s2, mod = _zjacobi_run(monkeypatch, False, dt)
    assert mod in s2.step_registry.modules()
    assert mod.reduced and all(v == 0.0 for v in mod.reduced)


# ===========================================================================
# Item 2 / T13: CuPy equal to NumPy
# ===========================================================================


def _drive(solver, n, amp):
    dt = float(solver.dt)
    t = n * dt
    pulse = np.sin(2.0 * np.pi * 1.6e9 * t) * np.exp(-(((t - 30 * dt) / (10 * dt)) ** 2))
    solver.J[3, 2, 6, "x"] = amp * pulse
    solver.one_step()


def _gpu_cpu_run(monkeypatch, composer, use_gpu, dt, emax, scale=1.0):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    s = _cavity(dt=dt, use_gpu=use_gpu)
    _attach(s, _t13_materials(emax, scale))
    counts = []
    for n in range(_N_STEPS):
        _drive(s, n, 1.0)
        counts.append(int(s.get_nonlinear_sweep_count()))
    return s, counts


@pytest.mark.parametrize("composer", ["registry", "legacy"])
def test_cupy_equals_numpy_same_sweeps(monkeypatch, composer, gpu_only):
    """
    T13 (CuPy): the same chi2 + Kerr cavity on `use_gpu=True` (unfused) equals the
    NumPy run within 1e-12 relative after 200 steps, with equal per-step sweep
    counts and `nonlinear_field_energy()` equal within 1e-12 relative.
    `"cupy"` is in `NonlinearModule.backends` and `fused=True` is still refused
    with the existing text. Control: the nonlinear terms change the field by
    more than 1e-4 of its max.
    """
    assert "cupy" in NonlinearModule.backends
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    probe = _cavity()
    dt = float(probe.dt)
    for n in range(_N_STEPS):
        _drive(probe, n, 1.0)
    emax = float(np.max(np.abs(probe.E.toarray())))

    s_cpu, c_cpu = _gpu_cpu_run(monkeypatch, composer, False, dt, emax)
    s_gpu, c_gpu = _gpu_cpu_run(monkeypatch, composer, True, dt, emax)
    s_lin, _ = _gpu_cpu_run(monkeypatch, composer, False, dt, emax, scale=0.0)
    b = s_cpu.E.toarray()
    a = _host(s_gpu.E.toarray())
    max_b = float(np.max(np.abs(b)))
    assert float(np.max(np.abs(b - s_lin.E.toarray()))) > 1e-4 * max_b
    assert float(np.max(np.abs(a - b))) <= 1e-12 * max_b
    assert c_gpu == c_cpu and max(c_cpu) >= 2
    W_cpu = float(s_cpu.nonlinear_field_energy())
    W_gpu = float(s_gpu.nonlinear_field_energy())
    assert abs(W_gpu - W_cpu) <= 1e-12 * abs(W_cpu)

    grid = wakis.GridFIT3D(-0.1, 0.1, -0.1, 0.1, -0.1, 0.1, 7, 5, 9, verbose=0)
    s_f = wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, use_gpu=True, fused=True,
        verbose=0,
    )
    with pytest.raises(NotImplementedError, match=re.escape(FUSED_TEXT)):
        s_f.add_nonlinear_material(KerrMaterial(eps_inf=2.0, chi3=1e-3))


# ===========================================================================
# Item 3: memory_bytes / estimate_bytes / estimate_seconds
# ===========================================================================


def _mem_solver(monkeypatch, kind):
    """Held-out sizes (31 x 27 x 35 nodes, box of about 7e4 rows); not used for calibration."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    grid = wakis.GridFIT3D(-0.15, 0.15, -0.13, 0.13, -0.17, 0.17, 31, 27, 35, verbose=0)
    s = wakis.SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.4, verbose=0)
    if kind == "chi2_edge":
        mat = Chi2Material(
            eps_inf=2.1, chi3=1.0e-4, chi2_m_per_V=_diag_chi2(1.0e-3, 5.0e-4, -2.0e-4),
            poles=[Lorentz(delta_eps=0.4, omega_0=2.0 * np.pi * 1.8e9, gamma=5.0e8)],
            stencil="edge",
        )
        params = dict(coupling="edge", chi2=True, n_lorentz=1, n_debye=0, raman=False)
    elif kind == "kerr_edge_raman":
        mat = KerrMaterial(eps_inf=2.1, chi3=1.0e-4, f_R=0.18, omega_R=2.0 * np.pi * 1.5e9,
                           gamma_R=2.0 * np.pi * 4.0e8, coupling="edge")
        params = dict(coupling="edge", chi2=False, n_lorentz=0, n_debye=0, raman=True)
    else:
        mat = KerrMaterial(eps_inf=2.1, chi3=1.0e-4, f_R=0.18, omega_R=2.0 * np.pi * 1.5e9,
                           gamma_R=2.0 * np.pi * 4.0e8, poles=[Debye(delta_eps=0.3, tau=1.2e-10)],
                           coupling="cell")
        params = dict(coupling="cell", chi2=False, n_lorentz=0, n_debye=1, raman=True)
    s.add_nonlinear_material(mat, center=(0.0, 0.0, 0.0), size=(0.26, 0.22, 0.30))
    mod = next(m for m in s.step_registry.modules() if m.name == "nonlinear")
    params["n_cells"] = int(sum(g["n_cells"] for g in s._nonlinear_groups))
    params["same_eps"] = False
    return s, mod, params


def _group_arrays(groups):
    out = {}

    def walk(v):
        if hasattr(v, "nbytes") and hasattr(v, "dtype"):
            out[id(v)] = v
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    for g in groups:
        for v in g.values():
            walk(v)
    return out


_KINDS = ["chi2_edge", "kerr_edge_raman", "kerr_cell_raman_debye"]


@pytest.mark.parametrize("kind", _KINDS)
def test_memory_static_is_exact(monkeypatch, kind):
    """
    `memory_bytes()["static"]` equals the summed `nbytes` of every distinct array
    held by the nonlinear groups that is not a `state()` array (coefficients,
    indices, maps); `host`, `device`, `transient` keep the registry M4 meaning.
    Control: the static bytes are a substantial share (> 30 %) of all group bytes.
    """
    s, mod, _ = _mem_solver(monkeypatch, kind)
    mem = mod.memory_bytes()
    state_ids = {id(a) for a in mod.state().values()}
    arrays = _group_arrays(s._nonlinear_groups)
    static = sum(int(a.nbytes) for i, a in arrays.items() if i not in state_ids)
    total = sum(int(a.nbytes) for a in arrays.values())
    assert mem["static"] == static
    assert mem["host"] == sum(int(a.nbytes) for a in mod.state().values())
    assert static > 0.3 * total


@pytest.mark.parametrize("kind", _KINDS)
def test_estimate_bytes_static_and_scratch_within_10_percent(monkeypatch, kind):
    """
    `NonlinearModule.estimate_bytes(n_rows, **params)` returns `static` within 10 %
    of `memory_bytes()["static"]` and `scratch` within 10 % of the tracemalloc
    peak of one nonlinear update (`_apply_nonlinear_groups`, warmed up) on these
    held-out sizes. Control: the estimate for half the rows misses both by > 10 %.
    """
    s, mod, params = _mem_solver(monkeypatch, kind)
    n_rows = int(mod.rows().size)
    rng = np.random.default_rng(3)
    s.E.array[:] = 1.0e1 * rng.uniform(-1.0, 1.0, s.E.array.size)
    s.one_step()
    E_n = [None if g["same_eps"] else s.E.array[g["idx"]].copy() for g in s._nonlinear_groups]
    tracemalloc.start()
    tracemalloc.reset_peak()
    s._apply_nonlinear_groups(E_n)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    est = NonlinearModule.estimate_bytes(n_rows, dtype="float64", **params)
    static = mod.memory_bytes()["static"]
    assert abs(est["static"] - static) <= 0.10 * static
    assert abs(est["scratch"] - peak) <= 0.10 * peak
    half = dict(params, n_cells=max(1, params["n_cells"] // 2))
    bad = NonlinearModule.estimate_bytes(n_rows // 2, dtype="float64", **half)
    assert abs(bad["static"] - static) > 0.10 * static
    assert abs(bad["scratch"] - peak) > 0.10 * peak


def test_estimate_uses_module_static_scratch_and_time():
    """
    `estimate(..., modules=[("nonlinear", n, params)])` adds `static` to the host
    breakdown (key "nonlinear (module static)"), and
    `NonlinearModule.estimate_seconds(n, **params)` [s per step] to the step time.
    """
    params = dict(coupling="edge", chi2=True, n_lorentz=1, n_debye=0, raman=False,
                  same_eps=False)
    n = 70_001
    eb = NonlinearModule.estimate_bytes(n, dtype="float64", **params)
    sec = NonlinearModule.estimate_seconds(n, **params)
    assert eb["static"] > 0 and eb["scratch"] > 0 and sec > 0.0
    e0 = estimate(250_001, steps=10)
    e1 = estimate(250_001, steps=10, modules=[("nonlinear", n, params)])
    assert e1.breakdown["nonlinear (module static)"] == pytest.approx(eb["static"])
    assert e1.step_seconds - e0.step_seconds == pytest.approx(sec, rel=1e-9)
    assert e1.host_bytes > e0.host_bytes


# ===========================================================================
# Item 4: CPML weight clipping and T12
# ===========================================================================

_F0 = 200.0e12
_EPS = 2.25
_SPP = 120  # steps per fundamental period
_CPW1 = 40  # cells per fundamental wavelength in the medium = 20 per harmonic


def _t12_solver(n_cells_z, composer, monkeypatch, n_pml=10):
    """3 x 3 transverse cells (periodic), CPML in z, uniform eps = 2.25 background."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    dz = c_light / (_F0 * np.sqrt(_EPS) * _CPW1)
    dt = 1.0 / (_F0 * _SPP)
    grid = wakis.GridFIT3D(0.0, 3 * dz, 0.0, 3 * dz, 0.0, n_cells_z * dz, 4, 4,
                           n_cells_z + 1, verbose=0)
    s = wakis.SolverFIT3D(
        grid, dt=dt, bc_low=["periodic", "periodic", "cpml"],
        bc_high=["periodic", "periodic", "cpml"], n_pml=n_pml, bg=[_EPS, 1.0, 0.0],
        verbose=0,
    )
    return s, dz, dt


def _t12_material(e_amp, poles=()):
    chi2 = 0.01 * _EPS / (2.0 * e_amp)  # delta = 1e-2
    chi3 = 0.01 * _EPS / (3.0 * e_amp**2)
    return Chi2Material(eps_inf=_EPS, chi3=chi3, chi2_m_per_V=_diag_chi2(chi2),
                        poles=list(poles), stencil="edge")


def _cpml_rows(s, rows):
    """Rows of `rows` whose E sample lies strictly inside a z CPML layer."""
    n = s.N
    comp = rows // n
    flat = rows % n
    k = flat // (s.Nx * s.Ny)
    z_nodes = np.asarray(s.z)
    z_mid = 0.5 * (z_nodes[:-1] + z_nodes[1:])
    z = np.where(comp == 2, z_mid[np.minimum(k, len(z_mid) - 1)], z_nodes[k])
    z_lo, z_hi = z_nodes[s.n_pml], z_nodes[-1 - s.n_pml]
    tol = 1e-6 * (z_nodes[1] - z_nodes[0])
    return (z < z_lo - tol) | (z > z_hi + tol)


@pytest.mark.parametrize("composer", ["registry", "legacy"])
def test_cpml_clipping_zeroes_nonlinear_terms_only(monkeypatch, composer):
    """
    A chi2 + chi3 + Lorentz crystal filling the domain, CPML in z: adding it emits
    one UserWarning "{n} nonlinear edges lie inside CPML layers: their chi2 and
    chi3 are set to zero there (eps_inf and poles kept)." with n = the group rows
    strictly inside the CPML; after 400 driven steps the stored nonlinear
    polarization is exactly zero on those rows and non-zero elsewhere, while the
    Lorentz state there is non-zero and `eps_e` is unchanged (poles and eps kept).
    """
    s, dz, dt = _t12_solver(70, composer, monkeypatch)
    mat = _t12_material(1.0, poles=[Lorentz(delta_eps=0.3, omega_0=2.0 * np.pi * 3.0 * _F0,
                                            gamma=0.0)])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s.add_nonlinear_material(mat, center=None, size=None)
    msgs = [str(w.message) for w in rec
            if "nonlinear edges lie inside CPML layers" in str(w.message)]
    assert len(msgs) == 1
    m = re.fullmatch(
        r"(\d+) nonlinear edges lie inside CPML layers: their chi2 and chi3 are set to "
        r"zero there \(eps_inf and poles kept\)\.", msgs[0])
    assert m is not None
    # The material may be held in one or several groups (e.g. a clipped copy): gather all
    groups = s._nonlinear_groups
    rows = np.concatenate([np.asarray(_host(g["idx_host"]), dtype=np.int64) for g in groups])
    assert np.unique(rows).size == rows.size
    inside = _cpml_rows(s, rows)
    assert int(m.group(1)) == int(np.count_nonzero(inside)) > 0
    eps_e = np.concatenate([_host(g["eps_e"]) for g in groups])
    assert np.all(eps_e == eps_e[~inside][0])

    k_s = 35
    for n in range(400):
        t = n * dt
        s.J[0:3, 0:3, k_s, "x"] = (2.0 / (dz * 376.73 / np.sqrt(_EPS))) * np.sin(
            2.0 * np.pi * _F0 * t)
        s.one_step()
    p_nl = np.concatenate([_host(s.get_nonlinear_polarization(i)) for i in range(len(groups))])
    p_lor = np.concatenate([_host(g["lorentz"][0][3]) for g in s._nonlinear_groups])
    assert np.all(p_nl[inside] == 0.0)
    assert np.max(np.abs(p_nl[~inside])) > 0.0
    assert np.max(np.abs(p_lor[inside])) > 0.0


def _lockin(series, n0, n_win, harmonic):
    n = np.arange(n0, n0 + n_win)
    return (2.0 / n_win) * np.sum(series[n0:n0 + n_win] * np.exp(-2j * np.pi * harmonic * n / _SPP))


def test_t12_cpml_reflection_crystal_into_cpml(monkeypatch, record_property):
    """
    T12: a uniform chi2 + chi3 crystal (eps = 2.25, delta = 1e-2) fills the
    domain and runs into both z CPMLs; a CW current sheet at w launches the
    fundamental, the second harmonic grows along z. The reflected amplitude at
    w and 2w at a probe is the difference to a long-domain reference (same low
    side, high CPML 300 cells further away; the window ends before its far
    reflection returns), normalised by the long-domain amplitude at the same
    frequency just before the short domain's CPML. Gate: R <= 1e-2 in
    amplitude at 20 cells per harmonic wavelength; the measured values are
    recorded (`record_property`). Control: the harmonic is present (>1e-3 of the
    fundamental at the CPML entrance).
    """
    n_short, n_long = 150, 450
    k_s, k_p, k_c = 40, 80, 135
    n_ramp, n0, n_win = 3 * _SPP, 1000, 8 * _SPP
    n_tot = n0 + n_win
    e_amp = 1.0
    # Time gating (phase velocity c / sqrt(eps), cells per step): the short domain's
    # reflection, up to the PEC wall behind its CPML, is steady at the probe before n0;
    # the long domain's earliest far reflection (CPML entrance) reaches k_c after n_tot.
    v = (c_light / np.sqrt(_EPS)) * (1.0 / (_F0 * _SPP)) / (
        c_light / (_F0 * np.sqrt(_EPS) * _CPW1))
    assert n_ramp + ((n_short - k_s) + (n_short - k_p)) / v < n0
    assert ((n_long - 10 - k_s) + (n_long - 10 - k_c)) / v > n_tot

    series = {}
    for n_cells in (n_short, n_long):
        s, dz, dt = _t12_solver(n_cells, "registry", monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.add_nonlinear_material(_t12_material(e_amp), center=None, size=None)
        j_amp = 2.0 * e_amp / (dz * np.sqrt(mu_0 / (epsilon_0 * _EPS)))
        p, cc = np.zeros(n_tot), np.zeros(n_tot)
        for n in range(n_tot):
            t = n * dt
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(n, n_ramp) / n_ramp))
            s.J[0:3, 0:3, k_s, "x"] = j_amp * ramp * np.sin(2.0 * np.pi * _F0 * t)
            s.one_step()
            p[n] = float(s.E[1, 1, k_p, "x"])
            cc[n] = float(s.E[1, 1, k_c, "x"])
        series[n_cells] = (p, cc)

    d = series[n_short][0] - series[n_long][0]
    out = {}
    for h in (1, 2):
        ref = abs(_lockin(series[n_long][1], n0, n_win, h))
        out[h] = abs(_lockin(d, n0, n_win, h)) / ref
        record_property(f"R_{h}w", float(out[h]))
        record_property(f"A_{h}w_ref", float(ref))
    # Backward harmonic from an abrupt end of P_NL after a phase-matched length L:
    # |r2| ~ 1 / ((k2 + 2 k1) L) (continuum wavenumbers; reported, not gated)
    k1 = 2.0 * np.pi * _F0 * np.sqrt(_EPS) / c_light
    record_property("R_2w_end_facet_estimate", float(1.0 / (4.0 * k1 * (k_c - k_s) * dz)))
    a1 = abs(_lockin(series[n_long][1], n0, n_win, 1))
    a2 = abs(_lockin(series[n_long][1], n0, n_win, 2))
    assert a2 > 1e-3 * a1
    assert out[1] <= 1e-2, f"R(w) = {out[1]:.3e}"
    assert out[2] <= 1e-2, f"R(2w) = {out[2]:.3e}"


# ===========================================================================
# Item 5: section 5 compatibility rows
# ===========================================================================


def test_compat_matrix_rows_of_section_5():
    """
    `compat_matrix()` entries of `nonlinear` match the section 5 rows: composable
    with dispersive_e / gain / time_varying_e (paint) and tensor (yield);
    exclusive against network; capabilities gpu, mpi, cpml, abc, periodic, mkl
    supported; fused, tete, complex_fields, bloch and legacy_tfsf refused with
    their texts.
    """
    m = compat_matrix()
    for other in ("dispersive_e", "gain", "time_varying_e", "tensor"):
        assert m[("nonlinear", other)] == "supported", other
    assert m[("nonlinear", "network")].startswith("exclusive:")
    for cap in ("gpu", "mpi", "cpml", "abc", "periodic", "mkl"):
        assert m[("nonlinear", cap)] == "supported", cap
    assert m[("nonlinear", "fused")] == FUSED_TEXT
    assert m[("nonlinear", "tete")] == TETE_TEXT
    assert m[("nonlinear", "complex_fields")] == COMPLEX_TEXT
    assert m[("nonlinear", "bloch")] == COMPLEX_TEXT
    assert m[("nonlinear", "legacy_tfsf")] == LEGACY_TFSF_TEXT
    assert "cupy" in NonlinearModule.backends


def _small(monkeypatch, nx=13, ny=11, nz=15, **kw):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    grid = wakis.GridFIT3D(-0.065, 0.065, -0.055, 0.055, -0.075, 0.075, nx, ny, nz,
                           verbose=0, **kw.pop("grid_kw", {}))
    return wakis.SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0, **kw)


def test_kerr_and_chi2_share_one_owner(monkeypatch):
    """Kerr / Raman and chi2 groups live in ONE registered `nonlinear` module whose rows are their union."""
    s = _small(monkeypatch)
    s.add_nonlinear_material(KerrMaterial(eps_inf=2.0, chi3=1e-3, f_R=0.18,
                                          omega_R=2e10, gamma_R=5e9),
                             center=(-0.03, 0.0, 0.0), size=(0.04, 0.05, 0.06))
    s.add_nonlinear_material(Chi2Material(eps_inf=2.0, chi2_m_per_V=_diag_chi2(1e-3),
                                          stencil="edge"),
                             center=(0.03, 0.0, 0.0), size=(0.04, 0.05, 0.06))
    mods = [m for m in s.step_registry.modules() if m.name == "nonlinear"]
    assert len(mods) == 1
    union = np.unique(np.concatenate([np.asarray(_host(g["idx_host"]))
                                      for g in s._nonlinear_groups]))
    assert len(s._nonlinear_groups) == 2
    assert np.array_equal(np.asarray(mods[0].rows()), union)


@pytest.mark.parametrize("order", ["chi2_first", "other_first"])
def test_chi2_paints_with_dispersive_e(monkeypatch, order):
    """
    dispersive_e on shared rows: paint, the later registration takes the shared
    rows and a StepOverlapWarning names both families (both orders).
    """
    s = _small(monkeypatch)
    chi2 = Chi2Material(eps_inf=2.0, chi2_m_per_V=_diag_chi2(1e-3), stencil="edge")
    disp = DispersiveMaterial(eps_inf=2.0, poles=[Lorentz(0.5, 2e10, 1e9)])
    box = dict(center=(0.0, 0.0, 0.0), size=(0.05, 0.05, 0.05))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        if order == "chi2_first":
            s.add_nonlinear_material(chi2, **box)
            s.add_dispersive_material(disp, **box)
        else:
            s.add_dispersive_material(disp, **box)
            s.add_nonlinear_material(chi2, **box)
    names = " ".join(str(w.message) for w in rec)
    assert "nonlinear" in names and "dispersive_e" in names
    nl_rows = sum(int(np.asarray(g["idx_host"]).size) for g in s._nonlinear_groups)
    d_rows = sum(int(np.asarray(g["idx_host"]).size)
                 for g in getattr(s, "_dispersive_groups", []))
    if order == "chi2_first":
        assert d_rows > 0 and nl_rows == 0
    else:
        assert nl_rows > 0 and d_rows == 0


def test_tensor_yields_to_chi2_rows(monkeypatch):
    """
    Tensor averaging (yield) drops its couplings to nonlinear rows and warns once
    with the count; the tensor module owns none of the nonlinear rows.
    """
    s = _small(
        monkeypatch,
        grid_kw=dict(stl_solids={"ball": pv.Sphere(radius=0.04, center=(0.0, 0.0, 0.0))},
                     stl_materials={"ball": [4.5, 1.0, 0.0]}, conformal="tensor"),
        use_stl=True,
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s.add_nonlinear_material(
            Chi2Material(eps_inf=4.5, chi2_m_per_V=_diag_chi2(1e-3), stencil="edge"),
            center=(0.0, 0.0, 0.0), size=(0.06, 0.06, 0.06))
        s.one_step()
    hits = [str(w.message) for w in rec if "off-diagonal" in str(w.message)]
    assert hits and re.search(r"\b\d+ edges\b", hits[0]) and "nonlinear" in hits[0]
    nl = np.unique(np.concatenate([np.asarray(g["idx_host"]) for g in s._nonlinear_groups]))
    tensor = next(m for m in s.step_registry.modules() if m.name == "tensor")
    assert np.intersect1d(np.asarray(tensor.rows()), nl).size == 0


@pytest.mark.parametrize("order", ["material_first", "tfsf_first"])
def test_tfsf_surface_through_nonlinear_rejected(monkeypatch, order):
    """
    X3: a TFSFSource whose injection (J) rows intersect nonlinear rows raises
    StepCompositionError("TFSF injection surface crosses a nonlinear medium ({n}
    edges); move the surface into the linear background.") in both orders.
    Control: a nonlinear box strictly inside the total-field region is accepted.
    """
    text = (r"TFSF injection surface crosses a nonlinear medium \((\d+) edges\); "
            r"move the surface into the linear background\.")

    def make(center, size):
        s = _small(monkeypatch)
        src = TFSFSource(src_time=lambda t: np.sin(2.0 * np.pi * 1.5e9 * t),
                         center=(0.0, 0.0, 0.0), size=(0.09, 0.07, 0.11),
                         direction="+z", polarization="x")
        mat = KerrMaterial(eps_inf=1.0, chi3=1e-3)
        return s, src, mat, dict(center=center, size=size)

    s, src, mat, box = make((0.0, 0.0, -0.055), (0.05, 0.05, 0.03))
    if order == "material_first":
        s.add_nonlinear_material(mat, **box)
        with pytest.raises(StepCompositionError, match=text) as ei:
            src.update(s, 0.0)
    else:
        src.update(s, 0.0)
        with pytest.raises(StepCompositionError, match=text) as ei:
            s.add_nonlinear_material(mat, **box)
    assert int(re.search(r"\((\d+) edges\)", str(ei.value)).group(1)) > 0

    s, src, mat, box = make((0.0, 0.0, 0.0), (0.03, 0.03, 0.03))
    if order == "material_first":
        s.add_nonlinear_material(mat, **box)
        src.update(s, 0.0)
    else:
        src.update(s, 0.0)
        s.add_nonlinear_material(mat, **box)
    s.one_step()


def test_lumped_on_nonlinear_rows_rejected(monkeypatch):
    """
    lumped (exclusive) on shared rows: StepCompositionError naming lumped and
    nonlinear when the element's edges are selected. Control: an element on
    disjoint rows is accepted.
    """
    s = _small(monkeypatch)
    s.add_nonlinear_material(KerrMaterial(eps_inf=2.0, chi3=1e-3),
                             center=(0.0, 0.0, 0.0), size=(0.05, 0.05, 0.05))
    el = LumpedElement(component="z", center=(0.0, 0.0, 0.0), size=(0.0, 0.0, 0.02), R=50.0)
    with pytest.raises(StepCompositionError,
                       match=r"(?s)(lumped.*nonlinear|nonlinear.*lumped)"):
        el.update(s, 0.0)
    ok = LumpedElement(component="z", center=(0.05, 0.04, 0.0), size=(0.0, 0.0, 0.02), R=50.0)
    ok.update(s, 0.0)
    s.one_step()


def test_conformal_cut_cells_warn_with_count(monkeypatch):
    """
    conformal='pec': a nonlinear box crossing cut cells warns
    "{n} nonlinear edges lie in conformal cut cells ..." with n > 0; a box away
    from the solid does not (control).
    """
    def make():
        return _small(
            monkeypatch,
            grid_kw=dict(stl_solids={"ball": pv.Sphere(radius=0.035, center=(0.0, 0.0, 0.0))},
                         stl_materials={"ball": "pec"}, conformal="pec"),
            use_stl=True,
        )

    pat = r"(\d+) nonlinear edges lie in conformal cut cells"
    for center, size, expect in (((0.0, 0.0, 0.0), (0.10, 0.09, 0.11), True),
                                 ((0.0, 0.0, 0.065), (0.02, 0.02, 0.01), False)):
        s = make()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            s.add_nonlinear_material(KerrMaterial(eps_inf=2.0, chi3=1e-3),
                                     center=center, size=size)
        hits = [re.search(pat, str(w.message)) for w in rec]
        hits = [h for h in hits if h]
        if expect:
            assert len(hits) == 1 and int(hits[0].group(1)) > 0
        else:
            assert not hits


def test_complex_dtype_rejected_with_existing_text(monkeypatch):
    """Complex dtype is refused with the existing text (section 5; tete and fused: matrix and GPU tests)."""
    s = _small(monkeypatch, dtype=np.complex128)
    with pytest.raises(NotImplementedError, match=re.escape(COMPLEX_TEXT)):
        s.add_nonlinear_material(Chi2Material(eps_inf=2.0, chi2_m_per_V=_diag_chi2(1e-3),
                                              stencil="edge"))
