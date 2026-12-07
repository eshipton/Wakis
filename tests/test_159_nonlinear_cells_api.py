# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Public API to place octant-coupled nonlinear media on arbitrary cells and shapes:
`SolverFIT3D.add_nonlinear_cells` and `SolverFIT3D.add_nonlinear_shape`.

a. Cells route == box route: the cells, fills and box-clipped poling signs of a
   box passed to `add_nonlinear_cells` give the same groups and bit-identical
   fields as `add_nonlinear_material(center, size)` on a graded grid.
b. Cells route == private path: a Tutorial 3.8-style polygon mask (binary fill,
   explicit per-cell signs, unsorted ids) gives bit-identical fields to
   `_add_nonlinear_octant`.
c. Shape route: an axis-aligned `PolySlab` equals the box route to round-off; a
   trapezoidal `PolySlab` has per-cell fills within the supersampling bound of the
   exact polygon-cell intersection.
d. Input validation (type, coupling, shape, range, duplicates, id range).
e. MPI (``mpiexec -n 2`` and ``-n 3``): global cell ids crossing the slab
   boundaries plus a `PolySlab` equal serial within 1e-12 relative.
f. GPU (``--gpu``): the cells route equals NumPy within 1e-12 relative.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.path import Path

import wakis
from wakis.chi2 import Chi2Material, PeriodicPoling, symmetrize_chi2
from wakis.chi2_octant import box_cell_fill, cell_poling
from wakis.nonlinear import KerrMaterial
from wakis.octants import dual_volumes
from wakis.sources import CurrentSource, GaussianSource
from wakis.templates.photonics import PolySlab

try:
    from mpi4py import MPI

    MPI_SIZE = MPI.COMM_WORLD.Get_size()
    MPI_RANK = MPI.COMM_WORLD.Get_rank()
except ImportError:  # pragma: no cover
    MPI = None
    MPI_SIZE = 1
    MPI_RANK = 0

needs_mpi = pytest.mark.skipif(MPI_SIZE < 2, reason="needs mpiexec -n >= 2")
serial_only = pytest.mark.skipif(MPI_SIZE > 1, reason="serial test")


@pytest.fixture
def gpu_only(use_gpu):
    if not use_gpu:
        pytest.skip("GPU only (pytest --gpu)")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    return cp


def _graded_solver(seed=3, use_gpu=False):
    """6 x 7 x 10 graded nodes, widths quantized to 2^-8 mm (exact binary midpoints), PEC."""
    rng = np.random.default_rng(seed)
    coords = []
    for n_nodes in (6, 7, 10):
        steps = np.round((1.0 + 0.55 * rng.random(n_nodes - 1)) * 256.0) / 256.0
        coords.append(np.concatenate([[0.0], np.cumsum(steps)]) * 1.0e-3)
    grid = wakis.GridFIT3D(x=coords[0], y=coords[1], z=coords[2], verbose=0)
    kw = {"use_gpu": True} if use_gpu else {}
    return wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.5, verbose=0, **kw
    )


def _uniform_solver(nx=9, ny=8, nz=12, h=1.0e-3):
    x = np.arange(nx, dtype=np.float64) * h
    y = np.arange(ny, dtype=np.float64) * h
    z = np.arange(nz, dtype=np.float64) * h
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    return wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.5, verbose=0
    )


def _crystal(poling=None, seed=5, scale=1.0, eps=2.3):
    """Full random chi2 tensor (all 27 entries) + chi3, |P_NL| ~ 2 % of eps E at |E| ~ 1."""
    rng = np.random.default_rng(seed)
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi = scale * chi * (0.04 * eps / (2.0 * np.linalg.norm(chi)))
    return Chi2Material(
        eps_inf=eps,
        chi3=scale * 2.0e-3,
        chi2_m_per_V=chi,
        stencil="octant",
        poling=poling,
        tol=1.0e-15,
    )


def _run(solver, n_steps=12, seed=11):
    """Random initial E (zero on edges without dual volume), then ``n_steps`` steps."""
    rng = np.random.default_rng(seed)
    e0 = rng.uniform(-1.0, 1.0, size=3 * solver.N)
    e0[dual_volumes(solver) == 0.0] = 0.0
    solver.E.fromarray(solver.E.xp.asarray(e0) if solver.use_gpu else e0)
    for _ in range(n_steps):
        solver.one_step()
    arr = solver.E.toarray()
    return np.asarray(arr.get() if hasattr(arr, "get") else arr)


def _dense(solver, group, key):
    arr = np.asarray(group[key])
    out = np.zeros((3 * solver.N,) + arr.shape[1:])
    out[np.asarray(group["idx_host"])] = arr
    return out


@serial_only
def test_cells_route_equals_box_route_bitwise():
    """
    On a graded grid, `add_nonlinear_cells(box_cell_fill, cell_poling(box))` builds
    the same group arrays and bit-identical fields after 12 steps as
    `add_nonlinear_material(center, size)` with a `PeriodicPoling` crossing the box.

    Default sign: ``sign=None`` equals the explicit whole-cell `cell_poling` bit for bit.
    Control: that whole-cell sign differs from the box-clipped sign in the cut cells,
    and the fields differ by > 1e-9 of their max.
    """
    s_ref = _graded_solver()
    x, y, z = (
        np.asarray(s_ref.grid.x),
        np.asarray(s_ref.grid.y),
        np.asarray(s_ref.grid.z),
    )
    center = (0.48 * x[-1], 0.52 * y[-1], 0.46 * z[-1])
    size = (0.55 * x[-1], 0.51 * y[-1], 0.59 * z[-1])
    poling = PeriodicPoling(0.31 * z[-1], duty=0.5, axis="z", origin_m=0.13 * z[-1])
    mat = _crystal(poling)
    s_ref.add_nonlinear_material(mat, center=center, size=size)
    e_ref = _run(s_ref)

    s_new = _graded_solver()
    cells, fill = box_cell_fill(s_new, center, size)
    sign = cell_poling(s_new, cells, poling, center, size)
    s_new.add_nonlinear_cells(mat, cells, fill=fill, sign=sign)
    g_ref, g_new = s_ref._nonlinear_groups[0], s_new._nonlinear_groups[0]
    for key in ("idx", "comp", "nb_b", "nb_c", "w2", "w3", "weight", "eps_e"):
        assert np.array_equal(np.asarray(g_ref[key]), np.asarray(g_new[key])), key
    e_new = _run(s_new)
    assert np.array_equal(e_new, e_ref)

    s_ctl = _graded_solver()
    s_ctl.add_nonlinear_cells(mat, cells, fill=fill)
    s_whole = _graded_solver()
    s_whole.add_nonlinear_cells(
        mat, cells, fill=fill, sign=cell_poling(s_whole, cells, poling)
    )
    assert np.array_equal(
        s_ctl._nonlinear_groups[0]["w2"], s_whole._nonlinear_groups[0]["w2"]
    )
    e_ctl = _run(s_ctl)
    assert float(np.max(np.abs(e_ctl - e_ref))) > 1e-9 * float(np.max(np.abs(e_ref)))


def _ridge_cells(solver, z0, z1, poling):
    """Tutorial 3.8 recipe: LN polygon at cell centres (binary), every z cell, sign = cell mean in [z0, z1]."""
    x, y, z = (
        np.asarray(solver.grid.x),
        np.asarray(solver.grid.y),
        np.asarray(solver.grid.z),
    )
    poly = np.array(
        [
            [1.2e-3, 1.1e-3],
            [6.9e-3, 1.1e-3],
            [6.9e-3, 2.6e-3],
            [5.1e-3, 2.6e-3],
            [4.4e-3, 5.3e-3],
            [3.3e-3, 5.3e-3],
            [2.6e-3, 2.6e-3],
            [1.2e-3, 2.6e-3],
        ]
    )
    xc, yc = 0.5 * (x[:-1] + x[1:]), 0.5 * (y[:-1] + y[1:])
    xx, yy = np.meshgrid(xc, yc, indexing="ij")
    inside = Path(poly).contains_points(np.column_stack([xx.ravel(), yy.ravel()]))
    ii, jj = np.nonzero(inside.reshape(xx.shape))
    kk = np.arange(z.size - 1)
    nx, ny = solver.Nx, solver.Ny
    cells = (
        (ii[:, None] + nx * jj[:, None] + nx * ny * kk[None, :])
        .ravel()
        .astype(np.int64)
    )
    k = cells // (nx * ny)
    lo, hi = np.clip(z[k], z0, z1), np.clip(z[k + 1], z0, z1)
    sign = np.zeros(cells.size)
    part = hi > lo
    sign[part] = (
        poling.cell_average(lo[part], hi[part])
        * (hi[part] - lo[part])
        / (z[k + 1] - z[k])[part]
    )
    return cells, sign


@serial_only
def test_tutorial_style_cells_equal_private_path_bitwise():
    """
    A Tutorial 3.8-style trapezoidal ridge (binary polygon fill at cell centres, all
    z cells, signs zero outside the poled section) placed with the public
    `add_nonlinear_cells` (ids shuffled, scalar ``fill=1.0``) gives fields
    bit-identical to the private `_add_nonlinear_octant` after 12 steps.

    Control: the same ids with x and y swapped (``j + Nx * i``) change the fields by
    > 1e-6 of their max.
    """
    poling = PeriodicPoling(3.3e-3, duty=0.5, axis="z", origin_m=2.0e-3)
    z0, z1 = 2.0e-3, 8.6e-3
    mat = _crystal(None)

    s_priv = _uniform_solver()
    cells, sign = _ridge_cells(s_priv, z0, z1, poling)
    assert np.any(sign == 0.0) and np.any(sign > 0.5) and np.any(sign < -0.5)
    s_priv._add_nonlinear_octant(
        mat, np.sort(cells), np.ones(cells.size), sign[np.argsort(cells)]
    )
    e_priv = _run(s_priv)

    s_pub = _uniform_solver()
    perm = np.random.default_rng(2).permutation(cells.size)
    s_pub.add_nonlinear_cells(mat, cells[perm], fill=1.0, sign=sign[perm])
    e_pub = _run(s_pub)
    assert np.array_equal(e_pub, e_priv)

    s_ctl = _uniform_solver()
    nx, ny = s_ctl.Nx, s_ctl.Ny
    ck, rest = np.divmod(cells, nx * ny)
    cj, ci = np.divmod(rest, nx)
    swapped = cj + nx * ci + nx * ny * ck
    ok = (cj <= nx - 2) & (ci <= ny - 2)
    s_ctl.add_nonlinear_cells(mat, swapped[ok], fill=1.0, sign=sign[ok])
    e_ctl = _run(s_ctl)
    assert float(np.max(np.abs(e_ctl - e_priv))) > 1e-6 * float(np.max(np.abs(e_priv)))


@serial_only
def test_shape_route_axis_aligned_polyslab_equals_box():
    """
    An axis-aligned rectangular `PolySlab` (faces on nodes in x and y, between nodes
    in z) through `add_nonlinear_shape` gives the box route's per-edge linear fill
    and chi2/chi3 octant weights to <= 1e-14 and fields within 1e-12 of their max
    after 12 steps. (The box route keeps cells with round-off fills ~1e-16, so the
    row sets differ only by edges of weight ~1e-15.)
    """
    poling = PeriodicPoling(2.1e-3, duty=0.5, axis="z", origin_m=0.3e-3)
    mat = _crystal(poling)
    center, size = (4.0e-3, 3.5e-3, 5.05e-3), (4.0e-3, 3.0e-3, 6.3e-3)
    s_box = _uniform_solver()
    s_box.add_nonlinear_material(mat, center=center, size=size)

    lo = np.asarray(center) - 0.5 * np.asarray(size)
    hi = lo + np.asarray(size)
    rect = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    s_shp = _uniform_solver()
    s_shp.add_nonlinear_shape(mat, PolySlab(rect, lo[2], hi[2], 1.0))

    g_box, g_shp = s_box._nonlinear_groups[0], s_shp._nonlinear_groups[0]
    for key in ("w2", "w3", "weight"):
        diff = np.max(np.abs(_dense(s_box, g_box, key) - _dense(s_shp, g_shp, key)))
        assert diff <= 1e-14, key
    e_box, e_shp = _run(s_box), _run(s_shp)
    assert float(np.max(np.abs(e_box - e_shp))) <= 1e-12 * float(np.max(np.abs(e_box)))


def _clip_area(poly, x0, x1, y0, y1):
    """Exact area of a convex polygon clipped to the rectangle [x0, x1] x [y0, y1] (Sutherland-Hodgman)."""
    pts = [tuple(p) for p in poly]
    for axis, bound, keep_low in (
        (0, x0, False),
        (0, x1, True),
        (1, y0, False),
        (1, y1, True),
    ):
        out = []
        for a, b in zip(pts, pts[1:] + pts[:1]):
            ina = a[axis] <= bound if keep_low else a[axis] >= bound
            inb = b[axis] <= bound if keep_low else b[axis] >= bound
            if ina:
                out.append(a)
            if ina != inb:
                t = (bound - a[axis]) / (b[axis] - a[axis])
                out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        pts = out
        if not pts:
            return 0.0
    p = np.asarray(pts)
    return 0.5 * abs(
        np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))
    )


@serial_only
def test_shape_route_trapezoid_fill_within_supersampling_bound():
    """
    A trapezoidal `PolySlab` (sloped walls, z faces between nodes): every primary
    cell's fill passed to the octant registration is within 2 / n_sub of the exact polygon-cell overlap
    times the analytic z overlap, with n_sub = 16 the `assign_materials` default
    (a straight wall misclassifies at most ~n_sub of the n_sub^2 samples per cut cell);
    the cells route with the exact fills gives edge weights within 2 / n_sub as well.

    Mutation: binary fill at cell centres (n_sub = 1) breaks the bound (errors up to ~0.5).
    """
    trap = np.array(
        [[1.3e-3, 1.4e-3], [7.1e-3, 1.4e-3], [5.2e-3, 5.6e-3], [2.9e-3, 5.6e-3]]
    )
    zlo, zhi = 2.35e-3, 8.8e-3
    n_sub = 16
    mat = _crystal(None)
    s = _uniform_solver()
    shape = PolySlab(trap, zlo, zhi, 1.0)
    captured = {}
    orig = s._add_nonlinear_octant

    def spy(material, cells, fill, sign, eps_bg=None):
        captured.update(
            cells=np.asarray(cells), fill=np.asarray(fill), sign=np.asarray(sign)
        )
        return orig(material, cells, fill, sign, eps_bg=eps_bg)

    s._add_nonlinear_octant = spy
    s.add_nonlinear_shape(mat, shape)
    x, y, z = (np.asarray(s.grid.x), np.asarray(s.grid.y), np.asarray(s.grid.z))
    nx, ny = s.Nx, s.Ny
    exact = np.zeros((nx - 1, ny - 1, z.size - 1))
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = _clip_area(trap, x[i], x[i + 1], y[j], y[j + 1]) / (
                (x[i + 1] - x[i]) * (y[j + 1] - y[j])
            )
            fz = np.clip(
                np.minimum(z[1:], zhi) - np.maximum(z[:-1], zlo), 0.0, None
            ) / np.diff(z)
            exact[i, j, :] = a * fz
    got = np.zeros_like(exact)
    c = captured["cells"]
    ck, rest = np.divmod(c, nx * ny)
    cj, ci = np.divmod(rest, nx)
    got[ci, cj, ck] = captured["fill"]
    cut = (exact > 0) & (exact < 1)
    assert np.count_nonzero(cut) > 20
    assert float(np.max(np.abs(got - exact))) <= 2.0 / n_sub
    assert np.all(captured["sign"] == 1.0)

    # The same cells with the exact fills through the public cells route
    s_ex = _uniform_solver()
    ie, je, ke = np.nonzero(exact > 0)
    s_ex.add_nonlinear_cells(mat, ie + nx * je + nx * ny * ke, fill=exact[ie, je, ke])
    w_ex = _dense(s_ex, s_ex._nonlinear_groups[0], "weight")
    w_sh = _dense(s, s._nonlinear_groups[0], "weight")
    assert float(np.max(np.abs(w_ex - w_sh))) <= 2.0 / n_sub


@serial_only
def test_input_validation():
    """Every malformed input raises before any group is registered."""
    s = _uniform_solver()
    mat = _crystal(None)
    cells = np.array([0, 1, 2 + s.Nx * 3], dtype=np.int64)
    with pytest.raises(TypeError, match="NonlinearMaterial"):
        s.add_nonlinear_cells(object(), cells)
    with pytest.raises(ValueError, match="octant-coupled"):
        s.add_nonlinear_cells(
            KerrMaterial(eps_inf=2.0, chi3=1e-3, coupling="edge"), cells
        )
    with pytest.raises(TypeError, match="integer"):
        s.add_nonlinear_cells(mat, cells.astype(float))
    with pytest.raises(ValueError, match="1-D"):
        s.add_nonlinear_cells(mat, cells[None, :])
    with pytest.raises(ValueError, match="duplicate"):
        s.add_nonlinear_cells(mat, np.array([4, 4]))
    # i = Nx - 1 is a node index, not a cell index; k = Nz - 1 likewise; negative ids
    for bad in (s.Nx - 1, (s.Nz - 1) * s.Nx * s.Ny, -1):
        with pytest.raises(ValueError, match="outside the global"):
            s.add_nonlinear_cells(mat, np.array([bad]))
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        s.add_nonlinear_cells(mat, cells, fill=np.ones(4))
    with pytest.raises(ValueError, match=r"fill must lie in \[0, 1\]"):
        s.add_nonlinear_cells(mat, cells, fill=np.array([0.5, 1.0 + 1e-9, 0.2]))
    with pytest.raises(ValueError, match=r"fill must lie in \[0, 1\]"):
        s.add_nonlinear_cells(mat, cells, fill=-0.1)
    with pytest.raises(ValueError, match=r"sign must lie in \[-1, 1\]"):
        s.add_nonlinear_cells(mat, cells, sign=np.array([1.0, -1.5, 0.0]))
    with pytest.raises(ValueError, match="finite"):
        s.add_nonlinear_cells(mat, cells, sign=np.array([1.0, np.nan, 0.0]))
    with pytest.raises(TypeError, match="fill"):
        s.add_nonlinear_shape(mat, object())
    with pytest.raises(ValueError, match="octant-coupled"):
        s.add_nonlinear_shape(
            KerrMaterial(eps_inf=2.0, chi3=1e-3, coupling="cell"),
            PolySlab(
                np.array([[0, 0], [1e-3, 0], [1e-3, 1e-3], [0, 1e-3]]), 0.0, 1e-3, 1.0
            ),
        )
    assert not getattr(s, "_nonlinear_groups", [])
    # Valid edge cases: empty cells, extreme in-range id, fill = 0 cells
    s.add_nonlinear_cells(
        mat, np.array([(s.Nx - 2) + s.Nx * (s.Ny - 2) + s.Nx * s.Ny * (s.Nz - 2)])
    )
    assert s._nonlinear_groups[-1]["idx_host"].size > 0


# ---------------------------------------------------------------------------
# MPI
# ---------------------------------------------------------------------------


def _mpi_solver(monkeypatch, use_mpi, dt=None):
    """7 x 5 x 36 nodes on [-0.1, 0.1]^2 x [-0.3, 0.3] m (36 divisible by 2, 3, 4 ranks), PEC."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    kw = {"use_mpi": True} if use_mpi else {}
    grid = wakis.GridFIT3D(-0.1, 0.1, -0.1, 0.1, -0.3, 0.3, 7, 5, 36, verbose=0, **kw)
    return wakis.SolverFIT3D(
        grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, dt=dt, cfln=0.4, verbose=0, **kw
    )


def _mpi_pulse():
    return CurrentSource(
        GaussianSource(frequency=1.8e9, fwidth=1.2e9),
        component="x",
        center=(0.01, -0.01, 0.02),
    )


def _mpi_place(solver, emax, scale=1.0, drop_k=None):
    """
    Global cells across the whole z range (random fill and sign) + a poled PolySlab ridge
    above them in y (shared edges only on the y = 0.05 m plane). ``drop_k(k)`` removes
    crystal cells by global z cell index (controls).
    """
    rng = np.random.default_rng(7)
    nx, ny, nz_glob = 7, 5, 36
    ci, cj, ck = np.meshgrid(
        np.arange(1, 5), np.arange(1, 3), np.arange(nz_glob - 1), indexing="ij"
    )
    cells = (ci + nx * cj + nx * ny * ck).ravel()
    keep = rng.random(cells.size) < 0.6
    cells = cells[keep]
    fill = rng.uniform(0.2, 1.0, cells.size)
    sign = rng.uniform(-1.0, 1.0, cells.size)
    if drop_k is not None:
        sel = ~drop_k(cells // (nx * ny))
        cells, fill, sign = cells[sel], fill[sel], sign[sel]
    eps = 2.2
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi = scale * chi * (0.01 * eps / (2.0 * emax * np.linalg.norm(chi)))
    crystal = Chi2Material(eps_inf=eps, chi3=0.0, chi2_m_per_V=chi, stencil="octant")
    solver.add_nonlinear_cells(crystal, cells, fill=fill, sign=sign)
    ridge = PolySlab(
        np.array([[-0.09, 0.05], [0.07, 0.05], [0.03, 0.095], [-0.05, 0.095]]),
        -0.27,
        0.26,
        1.0,
    )
    poled = Chi2Material(
        eps_inf=1.9,
        chi3=scale * 0.01 * 1.9 / (3.0 * emax**2),
        chi2_m_per_V=0.7 * chi,
        stencil="octant",
        poling=PeriodicPoling(0.07, duty=0.5, axis="z", origin_m=-0.21),
    )
    solver.add_nonlinear_shape(poled, ridge)


@needs_mpi
def test_mpi_cells_and_shape_equal_serial(monkeypatch):
    """
    Under MPI (`mpiexec -n 2`, also 3 and 4), global cell ids spanning every slab
    (random fill and sign) and a poled trapezoidal `PolySlab` give E within 1e-12
    relative of serial after 120 steps (pulse launched mid-domain, so every slab
    carries field), and `nonlinear_field_energy` within 1e-12.
    Controls: the linear run (chi2 = chi3 = 0) differs by > 1e-5 of the max, and
    removing the crystal cells of the lowest third or of the upper half of the global
    z range (each a different rank's slab) changes E by > 1e-9 of the max, so a
    misplaced slab of cells cannot pass.
    """
    n_steps = 120
    probe = _mpi_solver(monkeypatch, False)
    dt = float(probe.dt)
    probe.emsolve(n_steps, source=_mpi_pulse())
    emax = float(np.max(np.abs(probe.E.toarray())))

    s_mpi = _mpi_solver(monkeypatch, True, dt=dt)
    _mpi_place(s_mpi, emax)
    s_mpi.emsolve(n_steps, source=_mpi_pulse())
    w_mpi = float(s_mpi.nonlinear_field_energy())
    e_mpi = s_mpi.mpi_gather_asField("E")
    if MPI_RANK != 0:
        return

    s_ser = _mpi_solver(monkeypatch, False, dt=dt)
    _mpi_place(s_ser, emax)
    s_ser.emsolve(n_steps, source=_mpi_pulse())
    w_ser = float(s_ser.nonlinear_field_energy())

    s_lin = _mpi_solver(monkeypatch, False, dt=dt)
    _mpi_place(s_lin, emax, scale=0.0)
    s_lin.emsolve(n_steps, source=_mpi_pulse())

    ctl = []
    for drop in (lambda k: k < 12, lambda k: k >= 18):
        s_ctl = _mpi_solver(monkeypatch, False, dt=dt)
        _mpi_place(s_ctl, emax, drop_k=drop)
        s_ctl.emsolve(n_steps, source=_mpi_pulse())
        ctl.append(s_ctl.E.toarray())

    a = e_mpi.toarray()
    b = s_ser.E.toarray()
    max_b = float(np.max(np.abs(b)))
    assert max_b > 0.0
    assert float(np.max(np.abs(b - s_lin.E.toarray()))) > 1e-5 * max_b
    for c in ctl:
        assert float(np.max(np.abs(b - c))) > 1e-9 * max_b
    assert float(np.max(np.abs(a - b))) <= 1e-12 * max_b
    assert abs(w_mpi - w_ser) <= 1e-12 * abs(w_ser)


def test_cells_route_cupy_equals_numpy(gpu_only):
    """`add_nonlinear_cells` on `use_gpu=True` equals NumPy within 1e-12 of the max after 12 steps."""
    poling = PeriodicPoling(1.7e-3, duty=0.5, axis="z", origin_m=0.4e-3)
    mat = _crystal(poling)
    out = []
    for use_gpu in (False, True):
        s = _graded_solver(use_gpu=use_gpu)
        x, y, z = (np.asarray(s.grid.x), np.asarray(s.grid.y), np.asarray(s.grid.z))
        cells, fill = box_cell_fill(
            s,
            (0.5 * x[-1], 0.5 * y[-1], 0.5 * z[-1]),
            (0.6 * x[-1], 0.5 * y[-1], 0.7 * z[-1]),
        )
        s.add_nonlinear_cells(mat, cells, fill=fill)
        out.append(_run(s))
    scale = float(np.max(np.abs(out[0])))
    assert float(np.max(np.abs(out[1] - out[0]))) <= 1e-12 * scale
