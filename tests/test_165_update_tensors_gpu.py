"""
`SolverFIT3D.update_tensors` after a material change, on the CPU and the GPU.

A material Field (``ieps``, ``imu`` or ``sigma``) is changed after construction,
``update_tensors(kind)`` rebuilds the diagonal matrices and the curl operators,
and the solver is stepped. With ``use_gpu=True`` the material Fields live on the
device, and ``update_tensors`` used to fail in ``boundaries._dia_view``
(``np.asarray`` on a CuPy array, TypeError).

* GPU (``pytest --gpu``): the same change on a CPU and a GPU solver gives the same
  E and H after 60 steps to 1e-12 relative (float64; the backends differ only in
  the order of the sparse-matvec sums, ~1e-16 per step, growing at most linearly),
  for every tensor kind, with PEC, CPML and the fused GPU step. The comparison can
  fail: a CPU run that keeps the stale operator differs by more than 1e-3.
* GPU: on the device, ``update_tensors`` gives bitwise the CSR operators (data,
  indices, indptr) of ``__init__``.
* GPU: the fused first step zeroes the ghost samples like the unfused step (an
  initial E on the ghost edges otherwise survives the fused run).
* CPU: a change propagated by ``update_tensors`` changes the trajectory, an
  ``update_tensors`` call without a change does not change it (bitwise), and
  ``_dia_view`` takes a device array (any object with ``.get()``).

``update_tensors`` sets ``step_0 = False`` on this branch (upstream PR #111 removes
that); the tests set ``step_0 = True`` again so that the first-step
initialization runs, which is a no-op once PR #111 is merged.
"""

import numpy as np
import pytest

import wakis
from wakis.boundaries import _dia_view

RTOL = 1e-12
N_STEPS = 60
KINDS = ("ieps", "imu", "sigma", "all")


@pytest.fixture
def gpu_only(use_gpu):
    if not use_gpu:
        pytest.skip("GPU only (pytest --gpu)")


def _solver(case, use_gpu):
    """Small lossy box: (14, 12, 10) cells, eps_r = 2, sigma = 0.05 S/m background."""
    grid = wakis.GridFIT3D(-0.05, 0.05, -0.04, 0.04, -0.03, 0.03, 14, 12, 10, verbose=0)
    bc = ["cpml"] * 3 if case == "cpml" else ["pec"] * 3
    return wakis.SolverFIT3D(
        grid,
        bc_low=bc,
        bc_high=bc,
        bg=[2.0, 1.0, 0.05],
        n_pml=3,
        use_gpu=use_gpu,
        fused=(case == "pec-fused" and use_gpu),
        dtype=np.float64,
        verbose=0,
    )


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _block(s):
    """Flat indices (all three components) of an off-centre material block."""
    m = np.zeros((s.Nx, s.Ny, s.Nz), dtype=bool)
    m[3:8, 4:9, 2:6] = True
    flat = np.flatnonzero(m.ravel(order="F"))
    return np.concatenate([flat + c * s.N for c in range(3)])


def _change(s, kind):
    """Write the material change into the solver's Fields (on its own device)."""
    idx = _block(s)
    if kind in ("ieps", "all"):  # eps_r 2 -> 5
        a = _host(s.ieps.array).copy()
        a[idx] *= 2.0 / 5.0
        s.ieps.array[:] = s.ieps.xp.asarray(a)
    if kind in ("imu", "all"):  # mu_r 1 -> 1.8
        a = _host(s.imu.array).copy()
        a[idx] /= 1.8
        s.imu.array[:] = s.imu.xp.asarray(a)
    if kind in ("sigma", "all"):  # 0.05 -> 0.4 S/m (dt stays below eps/sigma)
        a = _host(s.sigma.array).copy()
        a[idx] = np.where(a[idx] > 0, 0.4, a[idx])
        s.sigma.array[:] = s.sigma.xp.asarray(a)


def _initial_E(s):
    rng = np.random.default_rng(7)
    e0 = rng.standard_normal(3 * s.N)
    e0 *= _host(s.ieps.array) != 0  # nothing on PEC edges
    s.E.array[:] = s.E.xp.asarray(e0)


def _run(case, kind, use_gpu, change=True, update=True):
    s = _solver(case, use_gpu)
    if change:
        _change(s, kind)
    if update:
        s.update_tensors(kind)
        s.step_0 = True  # update_tensors skips the first-step initialization (PR #111)
    _initial_E(s)
    for _ in range(N_STEPS):
        s.one_step()
    return _host(s.E.array), _host(s.H.array)


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("case", ["pec", "cpml", "pec-fused"])
@pytest.mark.parametrize("kind", KINDS)
def test_update_tensors_gpu_matches_cpu(gpu_only, case, kind):
    E_c, H_c = _run(case, kind, use_gpu=False)
    E_g, H_g = _run(case, kind, use_gpu=True)
    assert np.all(np.isfinite(E_g)) and np.all(np.isfinite(H_g))
    errE, errH = _rel(E_g, E_c), _rel(H_g, H_c)
    assert errE < RTOL and errH < RTOL, f"GPU vs CPU: E {errE:.2e}, H {errH:.2e}"
    # the comparison can fail: the CPU run with the stale operator (or, for sigma,
    # without the change) is far from the updated one
    if kind == "sigma" or case == "cpml":  # sigma and CPML read the Fields directly
        E_s, _ = _run(case, kind, use_gpu=False, change=False, update=False)
    else:
        E_s, _ = _run(case, kind, use_gpu=False, change=True, update=False)
    assert _rel(E_s, E_c) > 1e-3


def test_fused_first_step_zeroes_ghosts(gpu_only):
    """The fused first step clears the ghost samples like the CuPy and CPU steps.

    An initial E on the inert ghost edges (e.g. from a random or imported state) is
    zeroed by `_set_ghosts_to_0` on the first step; without it the fused run keeps
    those values (H unchanged, E different on the ghost edges only).
    """
    out = {}
    for fused in (False, True):
        s = _solver("pec-fused" if fused else "pec", use_gpu=True)
        _initial_E(s)
        for _ in range(5):
            s.one_step()
        out[fused] = _host(s.E.array)
    assert _rel(out[True], out[False]) < RTOL


def test_update_tensors_gpu_operators_bitwise(gpu_only):
    """On the device, update_tensors rebuilds the __init__ CSR operators bitwise."""
    import cupyx.scipy.sparse as csp

    s = _solver("pec", use_gpu=True)
    s.ieps.array[: s.N // 3] = 0.0  # PEC block: rows without explicit zeros
    s.update_tensors()
    ref = {n: getattr(s, n).copy() for n in ("tDsiDmuiDaC", "itDaiDepsDstC")}
    s.update_tensors("all")
    for n, a in ref.items():
        b = getattr(s, n)
        assert isinstance(b, csp.csr_matrix), f"{n} is {type(b)}, not on the device"
        assert int((a.data == 0).sum()) == 0, f"{n} stores explicit zeros"
        for f in ("data", "indices", "indptr"):
            assert np.array_equal(_host(getattr(a, f)), _host(getattr(b, f))), (n, f)
    s2, s3 = _solver("pec", use_gpu=True), _solver("pec", use_gpu=True)
    s3.update_tensors()
    for n in ("tDsiDmuiDaC", "itDaiDepsDstC"):
        a, b = getattr(s2, n), getattr(s3, n)
        for f in ("data", "indices", "indptr"):
            assert np.array_equal(_host(getattr(a, f)), _host(getattr(b, f))), (n, f)


@pytest.mark.parametrize("kind", KINDS)
def test_update_tensors_cpu_change_propagates(kind):
    """CPU regression: a change goes through update_tensors; a no-op call is bitwise inert."""
    E_ref, H_ref = _run("pec", kind, use_gpu=False, change=False, update=False)
    E_nop, H_nop = _run("pec", kind, use_gpu=False, change=False, update=True)
    assert np.array_equal(E_nop, E_ref) and np.array_equal(H_nop, H_ref)
    E_new, _ = _run("pec", kind, use_gpu=False, change=True, update=True)
    assert _rel(E_new, E_ref) > 1e-3


def test_dia_view_accepts_device_arrays():
    """_dia_view copies a device array (anything with .get()) to the host."""

    class FakeDevice:
        def __init__(self, a):
            self._a = a

        def get(self):
            return self._a

        def __array__(self, *args, **kwargs):  # what CuPy does: refuse implicit copies
            raise TypeError("Implicit conversion to a NumPy array is not allowed.")

    v = np.arange(1.0, 6.0)
    d = _dia_view(FakeDevice(v), np.float64)
    assert d.shape == (5, 5) and d.format == "dia"
    assert np.array_equal(d.diagonal(), v)
    assert np.array_equal(_dia_view(v, np.float64).diagonal(), v)
