# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Corner-octant geometry and index tables on the staggered Cartesian FIT grid.

Each primary cell ``c = (ci, cj, ck)`` of volume ``V_c = dx[ci] * dy[cj] * dz[ck]``
is partitioned into 8 corner octants of volume ``V_c / 8``, indexed by the corner
offsets ``(al, be, ga) in {0, 1}^3`` with ``o = 4*al + 2*be + ga``. Each octant
holds the three primary electric-field edges ``(E_x, E_y, E_z)`` leaving that cell
corner into the cell. Conversely, each interior electric edge belongs to 4 primary
cells (2 octants per cell, at the two end nodes ``da in {0, 1}`` of the edge), and
the sum of ``V_c / 8`` over the 8 octants surrounding an edge equals the edge's
dual volume ``W_e = L_e * tA_e`` on a Cartesian grid.

This module is the single source of truth for the flat E-field index layout
``comp * N + i + Nx * j + Nx * Ny * k`` in both the cell-centric view
(`octant_triplets`, used by `TensorOperator._assemble`) and the edge-centric view
(`edge_octants`).
"""

import numpy as np


def _host(array):
    return np.asarray(array.get() if hasattr(array, "get") else array)


def _wrap(idx, axis, shape, periodic):
    """Index along ``axis`` with periodic wrap; returns ``(index, wrapped)``."""
    n = shape[axis]
    if periodic[axis]:
        return idx % (n - 1), idx >= n - 1
    return idx, np.zeros(idx.shape, dtype=bool)


def periodic_axes(solver) -> list[bool]:
    """
    Return per-axis periodicity flags ``[px, py, pz]`` for the active solver.

    An axis is periodic when its lower boundary condition is ``"periodic"`` or
    ``"bloch"``, except along ``z`` (axis 2) when MPI domain decomposition is
    active.

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver.

    Returns
    -------
    list of bool
        Three-element list ``[px, py, pz]`` (dimensionless boolean flags).
    """
    return [
        not (solver.use_mpi and a == 2)
        and str(solver.bc_low[a]).lower() in ("periodic", "bloch")
        for a in range(3)
    ]


def cell_widths(solver) -> list[np.ndarray]:
    """
    Return primary cell widths ``[dx, dy, dz]`` resized to the node counts.

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver.

    Returns
    -------
    list of ndarray
        Cell step arrays ``[dx, dy, dz]`` [m] of lengths ``(Nx, Ny, Nz)``.
    """
    shape = (solver.Nx, solver.Ny, solver.Nz)
    d = [
        np.asarray(solver.grid.dx),
        np.asarray(solver.grid.dy),
        np.asarray(solver.grid.dz),
    ]
    return [np.resize(d[a], shape[a]) for a in range(3)]


def dual_volumes(solver) -> np.ndarray:
    """
    Return the dual volumes ``W_e = L_e / itA_e`` of all electric edges.

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver (falls back to ``solver.grid`` for ``L`` and
        ``itA`` if not yet bound on ``solver``).

    Returns
    -------
    ndarray of float
        Host float array of length ``3 * N`` containing the dual volumes
        ``W`` [m^3] (zero on inactive edges where ``itA == 0``).
    """
    L = (
        _host(solver.L.toarray())
        if hasattr(solver, "L")
        else _host(solver.grid.L.toarray())
    )
    itA = (
        _host(solver.itA.toarray())
        if hasattr(solver, "itA")
        else _host(solver.grid.itA.toarray())
    )
    return np.where(itA != 0, L / np.where(itA != 0, itA, 1.0), 0.0)


def octant_triplets(solver, cells):
    """
    Enumerate the 8 corner-octant edge triplets of primary cells.

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver.
    cells : array_like of int, shape (n, 3)
        Primary-cell indices ``(ci, cj, ck)``; periodic axes wrap
        ``idx % (n - 1)``, others must be in range ``0 <= c <= n - 2``.

    Returns
    -------
    flats : ndarray of int64, shape (8, 3, n)
        Flat E index ``[octant, component, cell]``. Octant
        ``o = 4*al + 2*be + ga`` with ``(al, be, ga)`` the corner offsets
        along ``(x, y, z)`` in the order of ``np.ndindex(2, 2, 2)``:
        x edge ``(ci, cj+be, ck+ga)``, y edge ``(ci+al, cj, ck+ga)``,
        z edge ``(ci+al, cj+be, ck)``, each shifted index wrapped on
        periodic axes.
    vol8_m3 : ndarray of float, shape (n,)
        Octant volume ``V_c / 8`` [m^3].
    wraps : ndarray of bool, shape (8, 3, 3, n)
        ``wraps[o, comp, axis]`` is ``True`` when the shifted index of that
        edge along ``axis`` wrapped across a periodic boundary (only
        ``axis != comp`` can wrap).
    """
    shape = (solver.Nx, solver.Ny, solver.Nz)
    nx, ny, _ = shape
    n_all = solver.N
    periodic = periodic_axes(solver)
    d = cell_widths(solver)

    cells = np.asarray(cells, dtype=np.int64).reshape(-1, 3)
    n = len(cells)
    ci, cj, ck = cells[:, 0], cells[:, 1], cells[:, 2]
    if periodic[0]:
        ci = ci % (shape[0] - 1)
    if periodic[1]:
        cj = cj % (shape[1] - 1)
    if periodic[2]:
        ck = ck % (shape[2] - 1)

    vol8_m3 = d[0][ci] * d[1][cj] * d[2][ck] / 8
    flats = np.empty((8, 3, n), dtype=np.int64)
    wraps = np.zeros((8, 3, 3, n), dtype=bool)
    for o, (al, be, ga) in enumerate(np.ndindex(2, 2, 2)):
        ix, wx = _wrap(ci + al, 0, shape, periodic)
        jy, wy = _wrap(cj + be, 1, shape, periodic)
        kz, wz = _wrap(ck + ga, 2, shape, periodic)
        flats[o, 0] = ci + nx * jy + nx * ny * kz
        flats[o, 1] = n_all + ix + nx * cj + nx * ny * kz
        flats[o, 2] = 2 * n_all + ix + nx * jy + nx * ny * ck
        wraps[o, 0, 1] = wy
        wraps[o, 0, 2] = wz
        wraps[o, 1, 0] = wx
        wraps[o, 1, 2] = wz
        wraps[o, 2, 0] = wx
        wraps[o, 2, 1] = wy
    return flats, vol8_m3, wraps


def edge_octants(solver, edges):
    """
    Enumerate the 8 corner octants and 4 primary cells surrounding each E edge.

    Octant order (edge-centric, same rule for every component):
    ``o = 4*da + 2*db + dc``, with ``da in {0, 1}`` the end node of the edge
    (``0``: node ``(i, j, k)``, ``1``: next node along ``a``) and ``db, dc``
    the transverse offsets (every index wrapped on periodic axes):

    * edge x ``(i, j, k)``: cell ``(i, j-db, k-dc)``;
      ``b`` = y edge ``(i+da, j-db, k)``; ``c`` = z edge ``(i+da, j, k-dc)``
    * edge y ``(i, j, k)``: cell ``(i-dc, j, k-db)``;
      ``b`` = z edge ``(i, j+da, k-db)``; ``c`` = x edge ``(i-dc, j+da, k)``
    * edge z ``(i, j, k)``: cell ``(i-db, j-dc, k)``;
      ``b`` = x edge ``(i-db, j, k+da)``; ``c`` = y edge ``(i, j-dc, k+da)``

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver.
    edges : array_like of int, shape (m,)
        Flat E-field indices ``comp * N + i + Nx * j + Nx * Ny * k``.

    Returns
    -------
    nb_b : ndarray of int64, shape (m, 8)
        Flat indices of the ``b``-component edges of each octant, with
        ``(a, b, c)`` the cyclic order starting at the edge's own component
        ``a`` (x: ``(x; y, z)``, y: ``(y; z, x)``, z: ``(z; x, y)``); ``-1``
        when the octant's cell is outside a non-periodic domain.
    nb_c : ndarray of int64, shape (m, 8)
        Flat indices of the ``c``-component edges of each octant; ``-1`` when
        the octant's cell is outside a non-periodic domain.
    cell : ndarray of int64, shape (m, 4)
        Flat primary-cell index ``ci + Nx * cj + Nx * Ny * ck`` of the 4
        primary cells around the edge, or ``-1`` outside. Octant ``o`` belongs
        to ``cell[:, o % 4]``.
    vol8_over_W : ndarray of float, shape (m, 4)
        Octant-to-dual volume ratio ``V_c / (8 W_e)`` [dimensionless] per
        adjacent cell; ``0.0`` where the cell is outside or ``W_e == 0``.
    """
    shape = (solver.Nx, solver.Ny, solver.Nz)
    nx, ny, _ = shape
    n_all = solver.N
    periodic = periodic_axes(solver)
    d = cell_widths(solver)
    W = dual_volumes(solver)

    edges = np.asarray(edges, dtype=np.int64).ravel()
    m = len(edges)
    comp, rest = np.divmod(edges, n_all)
    k, rest = np.divmod(rest, nx * ny)
    j, i = np.divmod(rest, nx)
    ijk = (i, j, k)
    b_comp = (comp + 1) % 3
    c_comp = (comp + 2) % 3
    W_e = W[edges] if m else np.empty(0, dtype=float)

    cell = np.full((m, 4), -1, dtype=np.int64)
    vol8_over_W = np.zeros((m, 4), dtype=float)
    inside = np.zeros((m, 4), dtype=bool)

    for q, (db, dc) in enumerate(np.ndindex(2, 2)):
        ok = np.ones(m, dtype=bool)
        c_safe = []
        for ax in range(3):
            shift = np.where(ax == b_comp, -db, np.where(ax == c_comp, -dc, 0))
            idx = ijk[ax] + shift
            n_ax = shape[ax]
            if periodic[ax]:
                idx = idx % (n_ax - 1)
                c_safe.append(idx)
            else:
                ok &= (idx >= 0) & (idx <= n_ax - 2)
                c_safe.append(np.clip(idx, 0, n_ax - 2))
        inside[:, q] = ok
        flat_c = c_safe[0] + nx * c_safe[1] + nx * ny * c_safe[2]
        cell[:, q] = np.where(ok, flat_c, -1)
        vol8 = d[0][c_safe[0]] * d[1][c_safe[1]] * d[2][c_safe[2]] / 8
        valid_w = ok & (W_e != 0)
        vol8_over_W[:, q] = np.where(valid_w, vol8 / np.where(valid_w, W_e, 1.0), 0.0)

    nb_b = np.full((m, 8), -1, dtype=np.int64)
    nb_c = np.full((m, 8), -1, dtype=np.int64)
    for o, (da, db, dc) in enumerate(np.ndindex(2, 2, 2)):
        q = 2 * db + dc
        ok = inside[:, q]
        ib = []
        ic = []
        for ax in range(3):
            shift_b = np.where(ax == comp, da, np.where(ax == b_comp, -db, 0))
            shift_c = np.where(ax == comp, da, np.where(ax == c_comp, -dc, 0))
            idx_b = ijk[ax] + shift_b
            idx_c = ijk[ax] + shift_c
            if periodic[ax]:
                n_ax = shape[ax]
                idx_b = idx_b % (n_ax - 1)
                idx_c = idx_c % (n_ax - 1)
            ib.append(idx_b)
            ic.append(idx_c)
        flat_b = b_comp * n_all + ib[0] + nx * ib[1] + nx * ny * ib[2]
        flat_c = c_comp * n_all + ic[0] + nx * ic[1] + nx * ny * ic[2]
        nb_b[:, o] = np.where(ok, flat_b, -1)
        nb_c[:, o] = np.where(ok, flat_c, -1)

    return nb_b, nb_c, cell, vol8_over_W
