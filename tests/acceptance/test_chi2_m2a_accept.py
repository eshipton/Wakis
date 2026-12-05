"""
LOCKED acceptance tests, chi(2) milestone C-M2a: the octant helper `wakis.octants` and its use by
`TensorOperator._assemble`.

Written by the coordinator from notes/specs/chi2_spec.md (sections 3.1, 3.2 and the C-M2a item list of 9.3);
the coding agent must not edit this file.

1. Regression gate: `Kp_host` and `rows` of the tensor operator are identical (`np.array_equal`) to the
   pre-change assembly on the dielectric rod and sphere of `tests/test_035_tensor_averaging.py`, on uniform
   and graded grids, with PEC and periodic boundaries (plus a Bloch case, which exercises the wrap phases, and
   a high-contrast oblique rod, which exercises the per-octant positive-definiteness clamp). The pre-change
   assembly is kept here as a frozen copy (`_frozen_assembly`, copied from `wakis/tensor_averaging.py` at
   develop 1f5ac72c) so that the gate does not depend on the code it guards.
2. Geometry: for every interior edge `sum_o vol8_over_W == 1` to 1e-13, and the three edges of each octant
   share exactly one node. Nodes are compared by their coordinates (`grid.x`, `grid.y`, `grid.z`), not by the
   index tables, so a table shifted by one cell fails.
"""

import numpy as np
import pytest
import pyvista as pv
from scipy.sparse import coo_matrix

import wakis


# ------------------------------------------------------------------ frozen pre-change assembly
def _frozen_unique_rows(rows, return_inverse=False):
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        out = rows.reshape(0, rows.shape[1] if rows.ndim == 2 else 0)
        return (out, np.zeros(0, np.int64)) if return_inverse else out
    lo = rows.min(axis=0)
    span = rows.max(axis=0) - lo + 1
    if np.prod(span.astype(float)) >= 2.0**62:
        return np.unique(rows, axis=0, return_inverse=return_inverse)
    key = np.zeros(len(rows), dtype=np.int64)
    for a in range(rows.shape[1]):
        key = key * span[a] + (rows[:, a] - lo[a])
    result = np.unique(key, return_inverse=return_inverse)
    uniq = result[0] if return_inverse else result
    out = np.empty((len(uniq), rows.shape[1]), dtype=np.int64)
    rest = uniq
    for a in range(rows.shape[1] - 1, -1, -1):
        rest, out[:, a] = np.divmod(rest, span[a])
        out[:, a] += lo[a]
    if return_inverse:
        return out, result[1].ravel()
    return out


def _frozen_assembly(op, solver, ieps, W):
    """
    The assembly of `TensorOperator._assemble` + `_finish` at develop 1f5ac72c, reading only the edge data
    (`op.edges`, `op.aniso`, `op.vec`) and the boundary data (`op.periodic`, `op.phase`) of `op`.

    Returns
    -------
    rows, Kp_host, n_clamped, mu_max
    """
    pd_limit = 0.99
    pairs = ((0, 1), (0, 2), (1, 2))
    shape = op.shape
    nx, ny, _ = shape
    n_all = op.N
    periodic = op.periodic
    phase = op.phase

    def lookup(flat):
        flat = np.asarray(flat, dtype=np.int64)
        if op.edges.size == 0:
            return np.zeros(flat.shape), np.zeros((*flat.shape, 3))
        pos = np.minimum(np.searchsorted(op.edges, flat), op.edges.size - 1)
        hit = op.edges[pos] == flat
        return np.where(hit, op.aniso[pos], 0.0), np.where(
            hit[:, None], op.vec[pos], 0.0
        )

    def flat_of(comp, i, j, k):
        return comp * n_all + i + nx * j + nx * ny * k

    def unflat(flat):
        rest = flat % n_all
        k, rest = np.divmod(rest, nx * ny)
        j, i = np.divmod(rest, nx)
        return i, j, k

    def wrap(idx, axis):
        n = shape[axis]
        if periodic[axis]:
            return idx % (n - 1), idx >= n - 1
        return idx, np.zeros(idx.shape, dtype=bool)

    def cells_of_edges():
        e = op.edges
        comp, rest = np.divmod(e, n_all)
        k, rest = np.divmod(rest, nx * ny)
        j, i = np.divmod(rest, nx)
        cells = []
        for c in range(3):
            sel = comp == c
            ii, jj, kk = i[sel], j[sel], k[sel]
            u, v = [a for a in range(3) if a != c]
            for du in (0, -1):
                for dv in (0, -1):
                    idx = [ii.copy(), jj.copy(), kk.copy()]
                    idx[u] += du
                    idx[v] += dv
                    cells.append(np.stack(idx, axis=1))
        cells = _frozen_unique_rows(np.concatenate(cells or [np.zeros((0, 3), int)]))
        ok = np.ones(len(cells), dtype=bool)
        for a in range(3):
            n = shape[a]
            if periodic[a]:
                cells[:, a] %= n - 1
            else:
                ok &= (cells[:, a] >= 0) & (cells[:, a] <= n - 2)
        return _frozen_unique_rows(cells[ok])

    def dual_volume(comp, i, j, k, d):
        idx = [i, j, k]
        u, v = [a for a in range(3) if a != comp]
        total = np.zeros(i.shape)
        for du in (0, -1):
            for dv in (0, -1):
                cell = [x.copy() for x in idx]
                cell[u] = cell[u] + du
                cell[v] = cell[v] + dv
                ok = np.ones(i.shape, dtype=bool)
                vol = np.ones(i.shape)
                for a in range(3):
                    n = shape[a]
                    if periodic[a]:
                        cell[a] = cell[a] % (n - 1)
                    else:
                        ok &= (cell[a] >= 0) & (cell[a] <= n - 2)
                        cell[a] = np.clip(cell[a], 0, n - 2)
                    vol = vol * d[a][cell[a]]
                total += np.where(ok, vol / 4, 0.0)
        return total

    def finish(ea, eb, coef):
        ca, cb = ea // n_all, eb // n_all
        aa, ma = lookup(ea)
        ab, mb = lookup(eb)
        n = np.arange(len(ea))
        S = coef * (aa * ma[n, ca] * ma[n, cb] + ab * mb[n, ca] * mb[n, cb])
        rows = np.unique(np.concatenate([ea, eb]))
        ra = np.searchsorted(rows, ea)
        rb = np.searchsorted(rows, eb)
        vals_ab = S / (W[ea] * ieps[eb]) if len(ea) else S
        vals_ba = np.conj(S) / (W[eb] * ieps[ea]) if len(ea) else S
        dtype = np.result_type(np.asarray(S).dtype, solver.E.array.dtype)
        m = rows.size
        Kp = coo_matrix(
            (
                np.concatenate([vals_ab, vals_ba]).astype(dtype),
                (np.concatenate([ra, rb]), np.concatenate([rb, ra])),
            ),
            shape=(m, m),
        ).tocsr()
        return rows, Kp

    d = [
        np.asarray(solver.grid.dx),
        np.asarray(solver.grid.dy),
        np.asarray(solver.grid.dz),
    ]
    d = [np.resize(d[a], shape[a]) for a in range(3)]
    cells = cells_of_edges()
    n_clamped, mu_max = 0, 0.0
    if len(cells) == 0:
        return (
            *finish(np.zeros(0, int), np.zeros(0, int), np.zeros(0)),
            n_clamped,
            mu_max,
        )
    ci, cj, ck = cells.T
    vol8 = d[0][ci] * d[1][cj] * d[2][ck] / 8
    recs_a, recs_b, recs_w = [], [], []
    for a, b, c in np.ndindex(2, 2, 2):
        ix, wx = wrap(ci + a, 0)
        jy, wy = wrap(cj + b, 1)
        kz, wz = wrap(ck + c, 2)
        flats = [flat_of(0, ci, jy, kz), flat_of(1, ix, cj, kz), flat_of(2, ix, jy, ck)]
        wraps = [
            np.stack([np.zeros_like(wx), wy, wz], 1),
            np.stack([wx, np.zeros_like(wy), wz], 1),
            np.stack([wx, wy, np.zeros_like(wz)], 1),
        ]
        data = [lookup(f) for f in flats]
        diag = []
        for comp in range(3):
            f = flats[comp]
            vgeo = dual_volume(comp, *unflat(f), d)
            diag.append(
                np.where(vgeo > 0, ieps[f] * W[f] / np.where(vgeo > 0, vgeo, 1.0), 0.0)
            )
        diag = np.stack(diag, 1)
        t = np.zeros((len(cells), 3, 3))
        for p, q in pairs:
            ap, mp = data[p]
            aq, mq = data[q]
            val = 0.5 * (ap * mp[:, p] * mp[:, q] + aq * mq[:, p] * mq[:, q])
            val = np.where((diag[:, p] > 0) & (diag[:, q] > 0), val, 0.0)
            t[:, p, q] = t[:, q, p] = val
        active = np.any(t != 0, axis=(1, 2))
        if not active.any():
            continue
        s = np.ones(len(cells))
        dsq = np.sqrt(np.where(diag > 0, diag, 1.0))
        O = t[active] / (dsq[active][:, :, None] * dsq[active][:, None, :])
        lam = np.linalg.eigvalsh(O)
        lo = lam[:, 0]
        scale = np.where(lo < -pd_limit, pd_limit / np.maximum(-lo, 1e-300), 1.0)
        s[active] = scale
        n_clamped += int(np.sum(scale < 1))
        mu_max = max(mu_max, float(np.max(lam[:, -1] * scale)))
        for p, q in pairs:
            sel = active & (t[:, p, q] != 0)
            rel = wraps[q][sel].astype(int) - wraps[p][sel].astype(int)
            ph = np.ones(sel.sum(), dtype=complex)
            for ax in range(3):
                ph *= phase[ax] ** rel[:, ax]
            recs_a.append(flats[p][sel])
            recs_b.append(flats[q][sel])
            recs_w.append(vol8[sel] * s[sel] * ph / 2)
    if not recs_a:
        return (
            *finish(np.zeros(0, int), np.zeros(0, int), np.zeros(0)),
            n_clamped,
            mu_max,
        )
    ea = np.concatenate(recs_a)
    eb = np.concatenate(recs_b)
    cw = np.concatenate(recs_w)
    uniq, inv = _frozen_unique_rows(np.stack([ea, eb], 1), return_inverse=True)
    coef = np.zeros(len(uniq), dtype=complex)
    np.add.at(coef, inv.ravel(), cw)
    if np.all(coef.imag == 0):
        coef = coef.real
    return (*finish(uniq[:, 0], uniq[:, 1], coef), n_clamped, mu_max)


# ------------------------------------------------------------------ rod and sphere of test_035
def _axis(lo, hi, n_nodes, grading):
    """Node coordinates on [lo, hi]; grading 0 is uniform, otherwise a smooth monotone stretch."""
    t = np.linspace(0.0, 1.0, n_nodes)
    return lo + (hi - lo) * (t + grading * np.sin(np.pi * t) * t * (1.0 - t))


def _rod_solver(bc, grading, center=(0.0031, -0.0017), eps_r=6.0, oblique=False):
    """Dielectric rod (eps_r 6, radius R/2) in the box [-R, R]^2 of test_035, 16 cells across."""
    rod_r, n = 0.1, 16
    h = 2 * rod_r / n
    if oblique:
        rod = pv.Cylinder(
            center=(*center, 0.0), direction=(1, 1, 0.4), radius=rod_r / 2, height=1.5 * rod_r,
            resolution=360,
        ).triangulate()  # fmt: skip
        z = _axis(-rod_r / 2, rod_r / 2, n // 2 + 1, 0.5 * grading)
    else:
        rod = pv.Cylinder(
            center=(*center, 0.0), direction=(0, 0, 1), radius=rod_r / 2, height=20 * h,
            resolution=360,
        ).triangulate()  # fmt: skip
        z = np.array([-h / 2, h / 2])
    grid = wakis.GridFIT3D(
        x=_axis(-rod_r, rod_r, n + 1, grading),
        y=_axis(-rod_r, rod_r, n + 1, -grading),
        z=z,
        stl_solids={"rod": rod},
        stl_materials={"rod": [eps_r, 1.0, 0.0]},
        conformal="tensor",
        verbose=0,
    )
    kwargs = {}
    if bc == "bloch":
        kwargs = {"k_bloch": [30.0, -20.0, 0.0], "dtype": np.complex128}
    z_bc = "pec" if oblique else "periodic"
    return wakis.SolverFIT3D(
        grid,
        bc_low=[bc, bc, z_bc],
        bc_high=[bc, bc, z_bc],
        use_stl=True,
        verbose=0,
        **kwargs,
    )


def _sphere_solver(bc, grading):
    """Dielectric sphere (eps_r 6, radius b/2) of test_035, 10 cells across 2b; PEC cavity for bc='pec'."""
    sph_b, n = 0.1, 10
    h = 2 * sph_b / n
    half = (n + 4) * h / 2
    if bc == "pec":
        center = np.zeros(3)
    else:  # the core crosses the three periodic faces
        center = np.array([0.12, -0.115, 0.125])

    def sphere(r):
        return pv.Sphere(
            radius=r, center=center, theta_resolution=120, phi_resolution=120
        )

    if bc == "pec":
        solids = {"cavity": sphere(sph_b), "core": sphere(sph_b / 2)}
        materials = {"cavity": "vacuum", "core": [6.0, 1.0, 0.0]}
        kwargs = {"bg": "pec"}
    else:
        solids = {"core": sphere(sph_b / 2)}
        materials = {"core": [6.0, 1.0, 0.0]}
        kwargs = {}
    grid = wakis.GridFIT3D(
        x=_axis(-half, half, n + 5, grading),
        y=_axis(-half, half, n + 5, -grading),
        z=_axis(-half, half, n + 5, 0.5 * grading),
        stl_solids=solids,
        stl_materials=materials,
        conformal="tensor",
        verbose=0,
    )
    return wakis.SolverFIT3D(
        grid, bc_low=[bc] * 3, bc_high=[bc] * 3, use_stl=True, verbose=0, **kwargs
    )


_CORNER = (0.093, -0.091)  # rod centre such that the rod crosses the x and y faces


def _case_solver(case):
    body, grid_kind, bc = case.split("-")
    grading = 0.0 if grid_kind == "uniform" else 0.6
    if body == "rod":
        if bc == "pec":
            return _rod_solver("pec", grading)
        return _rod_solver(bc, grading, center=_CORNER)
    if body == "obliquerod":
        return _rod_solver(bc, grading, eps_r=20.0, oblique=True)
    return _sphere_solver(bc, grading)


_CASES = [
    f"{body}-{grid}-{bc}"
    for body in ("rod", "sphere")
    for grid in ("uniform", "graded")
    for bc in ("pec", "periodic")
] + [
    "rod-graded-bloch",
    "rod-uniform-bloch",
    "obliquerod-graded-pec",
    "obliquerod-uniform-pec",
]


@pytest.mark.parametrize("case", _CASES)
def test_tensor_operator_identical_to_pre_change_assembly(case):
    solver = _case_solver(case)
    op = solver.tensor_operator
    assert op is not None and op.Kp_host is not None
    assert op.rows.size > 0
    ieps = op._assembled["ieps"]
    rows, Kp, n_clamped, mu_max = _frozen_assembly(op, solver, ieps, op.W)
    new = op.Kp_host.tocsr()
    assert np.array_equal(op.rows, rows)
    assert new.shape == Kp.shape
    assert new.dtype == Kp.dtype
    assert np.array_equal(new.indptr, Kp.indptr)
    assert np.array_equal(new.indices, Kp.indices)
    assert np.array_equal(new.data, Kp.data)
    assert op.n_clamped == n_clamped
    assert op.mu_max == mu_max
    # Coverage of the branches the frozen copy guards (the gate is vacuous without them)
    if case.endswith("bloch"):
        assert np.iscomplexobj(Kp.data) and np.any(Kp.data.imag != 0)
    if case.startswith("obliquerod"):
        assert n_clamped > 0


def test_tensor_operator_assembly_calls_octant_triplets(monkeypatch):
    import wakis.octants as octants
    import wakis.tensor_averaging as ta

    calls = []
    original = octants.octant_triplets

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(octants, "octant_triplets", counting)
    if hasattr(ta, "octant_triplets"):
        monkeypatch.setattr(ta, "octant_triplets", counting)
    solver = _rod_solver("pec", 0.6)
    assert solver.tensor_operator.rows.size > 0
    assert calls


# ------------------------------------------------------------------ geometry of the octant tables
def _box_solver(bc, grading):
    """5 x 6 x 7 primary cells (6 x 7 x 8 nodes), no material."""
    rng = np.random.default_rng(7)
    coords = []
    for n_nodes in (6, 7, 8):
        if grading:
            steps = 1.0 + grading * rng.random(n_nodes - 1)
        else:
            steps = np.ones(n_nodes - 1)
        coords.append(np.concatenate([[0.0], np.cumsum(steps)]) * 1.0e-3)
    grid = wakis.GridFIT3D(x=coords[0], y=coords[1], z=coords[2], verbose=0)
    return wakis.SolverFIT3D(grid, bc_low=[bc] * 3, bc_high=[bc] * 3, verbose=0)


def _periodic(solver):
    return [str(solver.bc_low[a]).lower() in ("periodic", "bloch") for a in range(3)]


def _shape(solver):
    return (solver.Nx, solver.Ny, solver.Nz)


def _decode(solver, flat):
    """Component and node indices (i, j, k) of flat E indices (Wakis layout comp*N + i + Nx j + Nx Ny k)."""
    nx, ny, _ = _shape(solver)
    comp, rest = np.divmod(np.asarray(flat, dtype=np.int64), solver.N)
    k, rest = np.divmod(rest, nx * ny)
    j, i = np.divmod(rest, nx)
    return comp, np.stack([i, j, k], axis=-1)


def _node_xyz(solver, ijk):
    """Coordinates of nodes (..., 3) [m]; periodic axes identify node n-1 + m with node m."""
    axes = (solver.grid.x, solver.grid.y, solver.grid.z)
    out = np.empty(ijk.shape, dtype=float)
    for a, n in enumerate(_shape(solver)):
        idx = ijk[..., a] % (n - 1) if _periodic(solver)[a] else ijk[..., a]
        out[..., a] = np.asarray(axes[a])[idx]
    return out


def _endpoints(solver, flat):
    """Both end nodes of E edges as coordinates, shape (..., 2, 3)."""
    comp, ijk = _decode(solver, flat)
    step = np.eye(3, dtype=np.int64)[comp]
    return np.stack([_node_xyz(solver, ijk), _node_xyz(solver, ijk + step)], axis=-2)


def _shared_nodes(ends_a, ends_b, ends_c):
    """
    For triplets of edges given by their end coordinates (..., 2, 3): the number of nodes common to all three,
    and the end index (0 or 1) of the first edge at the first common node.
    """
    count = np.zeros(ends_a.shape[:-2], dtype=int)
    end_a = np.full(ends_a.shape[:-2], -1)
    for sa in range(2):
        pa = ends_a[..., sa, :]
        in_b = np.any(np.all(ends_b == pa[..., None, :], axis=-1), axis=-1)
        in_c = np.any(np.all(ends_c == pa[..., None, :], axis=-1), axis=-1)
        common = in_b & in_c
        end_a = np.where(common & (end_a < 0), sa, end_a)
        count += common
    return count, end_a


def _cell_corners(solver, cell_ijk):
    """Coordinates of the 8 corner nodes of primary cells, shape (..., 8, 3)."""
    offsets = np.array(list(np.ndindex(2, 2, 2)), dtype=np.int64)
    return _node_xyz(solver, cell_ijk[..., None, :] + offsets)


def _cell_volume(solver, cell_ijk):
    """Volume of primary cells (i, j, k), 0 <= index <= n-2, from the node coordinates [m^3]."""
    volume = np.ones(cell_ijk.shape[:-1])
    for a, nodes in enumerate((solver.grid.x, solver.grid.y, solver.grid.z)):
        nodes = np.asarray(nodes)
        volume = volume * (nodes[cell_ijk[..., a] + 1] - nodes[cell_ijk[..., a]])
    return volume


def _all_in(points, corners):
    """True where every point (..., p, 3) is one of the corners (..., 8, 3)."""
    hit = np.all(points[..., :, None, :] == corners[..., None, :, :], axis=-1)
    return np.all(np.any(hit, axis=-1), axis=-1)


def _dual_volumes(solver):
    L = np.asarray(solver.L.toarray()).ravel()
    itA = np.asarray(solver.itA.toarray()).ravel()
    return np.where(itA != 0, L / np.where(itA != 0, itA, 1.0), 0.0)


def _all_cells(solver):
    nc = [n - 1 for n in _shape(solver)]
    return np.array(list(np.ndindex(*nc)), dtype=np.int64)


def _valid_edges(solver):
    """
    Flat E indices of the edges that are not ghost copies: index <= n-2 along periodic axes and along the
    edge's own axis; 0..n-1 transversally on non-periodic axes.
    """
    shape, periodic = _shape(solver), _periodic(solver)
    out = []
    for comp in range(3):
        ranges = []
        for a in range(3):
            top = shape[a] - 1 if (periodic[a] or a == comp) else shape[a]
            ranges.append(np.arange(top))
        i, j, k = np.meshgrid(*ranges, indexing="ij")
        nx, ny, _ = shape
        out.append((comp * solver.N + i + nx * j + nx * ny * k).ravel())
    return np.concatenate(out)


def _interior(solver, flat):
    """Edges whose four adjacent primary cells are all inside the domain."""
    shape, periodic = _shape(solver), _periodic(solver)
    comp, ijk = _decode(solver, flat)
    ok = np.ones(len(flat), dtype=bool)
    for a in range(3):
        if periodic[a]:
            continue
        transverse = comp != a
        ok &= ~transverse | ((ijk[:, a] >= 1) & (ijk[:, a] <= shape[a] - 2))
    return ok


def _expected_interior_count(solver):
    shape, periodic = _shape(solver), _periodic(solver)
    total = 0
    for comp in range(3):
        count = 1
        for a in range(3):
            if periodic[a] or a == comp:
                count *= shape[a] - 1
            else:
                count *= shape[a] - 2
        total += count
    return total


_GRIDS = [(bc, grading) for bc in ("pec", "periodic") for grading in (0.0, 0.6)]
_GRID_IDS = [f"{bc}-{'graded' if g else 'uniform'}" for bc, g in _GRIDS]


@pytest.mark.parametrize(("bc", "grading"), _GRIDS, ids=_GRID_IDS)
def test_octant_triplets_share_the_cell_corner(bc, grading):
    from wakis.octants import octant_triplets

    solver = _box_solver(bc, grading)
    cells = _all_cells(solver)
    n = len(cells)
    flats, vol8_m3, wraps = octant_triplets(solver, cells)
    flats = np.asarray(flats)
    assert flats.shape == (8, 3, n)
    assert np.asarray(vol8_m3).shape == (n,)
    assert np.asarray(wraps).shape == (8, 3, 3, n)

    corners = _cell_corners(solver, cells)  # (n, 8, 3)
    for o, (al, be, ga) in enumerate(np.ndindex(2, 2, 2)):
        for comp in range(3):
            assert np.all(flats[o, comp] // solver.N == comp)
        ends = [
            _endpoints(solver, flats[o, comp]) for comp in range(3)
        ]  # (n, 2, 3) each
        count, end_x = _shared_nodes(*ends)
        assert np.all(count == 1)
        # The shared node is the corner (al, be, ga) of the cell, and the triplet lies in the cell
        corner = _node_xyz(solver, cells + np.array([al, be, ga]))
        assert np.array_equal(ends[0][np.arange(n), end_x], corner)
        for comp in range(3):
            assert np.all(_all_in(ends[comp], corners))

    volume = _cell_volume(solver, cells)
    assert np.allclose(np.asarray(vol8_m3), volume / 8, rtol=1e-13, atol=0.0)

    # Wrap flags: the unwrapped corner index reaches n-1 on a periodic axis
    periodic, shape = _periodic(solver), _shape(solver)
    wraps = np.asarray(wraps)
    for o, offset in enumerate(np.ndindex(2, 2, 2)):
        for comp in range(3):
            for axis in range(3):
                unwrapped = cells[:, axis] + (0 if axis == comp else offset[axis])
                expected = periodic[axis] & (unwrapped >= shape[axis] - 1)
                assert np.array_equal(wraps[o, comp, axis].astype(bool), expected)
    if bc == "periodic":
        assert wraps.any()


@pytest.mark.parametrize(("bc", "grading"), _GRIDS, ids=_GRID_IDS)
def test_edge_octants_geometry_and_dual_volume_partition(bc, grading):
    from wakis.octants import edge_octants

    solver = _box_solver(bc, grading)
    edges = _valid_edges(solver)
    m = len(edges)
    nb_b, nb_c, cell, vol8_over_W = edge_octants(solver, edges)
    nb_b, nb_c = np.asarray(nb_b), np.asarray(nb_c)
    cell, vol8_over_W = np.asarray(cell), np.asarray(vol8_over_W)
    assert nb_b.shape == (m, 8) and nb_c.shape == (m, 8)
    assert cell.shape == (m, 4) and vol8_over_W.shape == (m, 4)

    comp, ijk = _decode(solver, edges)
    shape = _shape(solver)
    nx, ny, _ = shape
    ends_e = _endpoints(solver, edges)  # (m, 2, 3)

    # Expected adjacent cells from coordinates: the in-domain cells whose corners contain both end nodes
    all_cells = _all_cells(solver)
    all_corners = _cell_corners(solver, all_cells)  # (n_cells, 8, 3)
    all_flat = all_cells[:, 0] + nx * all_cells[:, 1] + nx * ny * all_cells[:, 2]
    expected_cells = []
    for e in range(m):
        hit = _all_in(np.broadcast_to(ends_e[e], (len(all_cells), 2, 3)), all_corners)
        expected_cells.append(set(all_flat[hit].tolist()))
    got_cells = [set(c for c in row.tolist() if c >= 0) for row in cell]
    assert got_cells == expected_cells

    inside = cell >= 0  # (m, 4)
    assert np.all(vol8_over_W[~inside] == 0)
    inside8 = inside[:, np.arange(8) % 4]  # (m, 8)
    assert np.all(nb_b[~inside8] == -1) and np.all(nb_c[~inside8] == -1)

    b_comp, c_comp = (comp + 1) % 3, (comp + 2) % 3
    cell_ijk = np.stack(
        np.unravel_index(np.where(inside, cell, 0), shape, order="F"), axis=-1
    )
    for o in range(8):
        sel = inside8[:, o]
        assert np.all(nb_b[sel, o] // solver.N == b_comp[sel])
        assert np.all(nb_c[sel, o] // solver.N == c_comp[sel])
        ends_b = _endpoints(solver, nb_b[sel, o])
        ends_c = _endpoints(solver, nb_c[sel, o])
        count, end_e = _shared_nodes(ends_e[sel], ends_b, ends_c)
        assert np.all(count == 1)
        assert np.all(
            end_e == o // 4
        )  # bit 2 of the octant index is the end node of the edge
        corners = _cell_corners(solver, cell_ijk[sel, o % 4])
        for ends in (ends_e[sel], ends_b, ends_c):
            assert np.all(_all_in(ends, corners))

    # Dual-volume partition on interior edges
    interior = _interior(solver, edges)
    assert interior.sum() == _expected_interior_count(solver) > 0
    assert np.all(inside[interior])
    total = vol8_over_W[interior][:, np.arange(8) % 4].sum(axis=1)
    assert np.max(np.abs(total - 1.0)) < 1e-13

    # Each share is V_c / (8 W_e) with V_c from the node coordinates and W_e the solver's dual volume
    W = _dual_volumes(solver)[edges]
    volume = _cell_volume(solver, cell_ijk)  # (m, 4)
    share = volume / (8 * np.where(W > 0, W, 1.0)[:, None])
    assert np.allclose(vol8_over_W[interior], share[interior], rtol=1e-13, atol=0.0)
