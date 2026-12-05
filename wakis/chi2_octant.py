# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Octant quadrature of the chi(2) / Kerr constitutive law on the staggered FIT grid
(spec ``notes/specs/chi2_spec.md`` sections 3.3 and 4.2, milestone C-M2b).
"""

from __future__ import annotations

import numpy as np

from . import octants
from .chi2 import PeriodicPoling

__all__ = [
    "STRUCTURE_SHORTCUT",
    "box_cell_fill",
    "cell_poling",
    "octant_coefficients",
    "octant_diagonal",
    "octant_displacement",
    "octant_weights",
]

STRUCTURE_SHORTCUT = True
"""Use the per-edge closed form when a group has no cross-component coupling (spec 4.2)."""


def _host(array):
    """Return ``array`` as a host NumPy ndarray."""
    return np.asarray(array.get() if hasattr(array, "get") else array)


def _get_xp(*arrays):
    """Return ``cupy`` if any input array resides on a CUDA device, else ``numpy``."""
    for arr in arrays:
        if arr is not None and hasattr(arr, "__cuda_array_interface__"):
            import cupy as cp

            return cp
    return np


def box_cell_fill(solver, center, size):
    """
    Compute the exact volume overlap fraction of primary cells with an axis-aligned box.

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver (uses ``solver.grid.x``, ``solver.grid.y``,
        ``solver.grid.z`` local node coordinates [m]).
    center : tuple of 3 float or None
        Box centre ``(x_c, y_c, z_c)`` [m], or ``None`` (with ``size=None``) for
        the entire domain.
    size : tuple of 3 float or None
        Box side lengths ``(L_x, L_y, L_z)`` [m], or ``None`` (with
        ``center=None``) for the entire domain.

    Returns
    -------
    cells : ndarray of int64, shape (n_filled,)
        Sorted flat primary-cell indices ``ci + Nx * cj + Nx * Ny * ck`` with
        ``0 <= c_d <= n_d - 2`` and ``fill > 0``.
    fill : ndarray of float64, shape (n_filled,)
        Exact volume overlap fraction ``f_c in (0, 1]`` [-].

    Raises
    ------
    ValueError
        If ``size`` has a non-positive extent along any axis.
    """
    nx, ny, nz = int(solver.Nx), int(solver.Ny), int(solver.Nz)
    ci, cj, ck = np.meshgrid(
        np.arange(nx - 1, dtype=np.int64),
        np.arange(ny - 1, dtype=np.int64),
        np.arange(nz - 1, dtype=np.int64),
        indexing="ij",
    )
    c_flat = (ci + nx * cj + nx * ny * ck).ravel(order="F")

    if center is None and size is None:
        return c_flat, np.ones(c_flat.size, dtype=np.float64)

    c_arr = (
        np.zeros(3, dtype=np.float64)
        if center is None
        else np.asarray(center, dtype=np.float64)
    )
    s_arr = (
        np.zeros(3, dtype=np.float64)
        if size is None
        else np.asarray(size, dtype=np.float64)
    )
    if (
        c_arr.shape != (3,)
        or s_arr.shape != (3,)
        or not (np.all(np.isfinite(c_arr)) and np.all(np.isfinite(s_arr)))
    ):
        raise ValueError("center and size must be finite 3-vectors.")
    if np.any(s_arr <= 0.0):
        raise ValueError(
            "stencil='octant' needs a box with non-zero size along every axis "
            "(the fill is a volume fraction)."
        )

    nodes = (
        np.asarray(solver.grid.x, dtype=np.float64),
        np.asarray(solver.grid.y, dtype=np.float64),
        np.asarray(solver.grid.z, dtype=np.float64),
    )
    fr = []
    for d in range(3):
        lo = c_arr[d] - 0.5 * s_arr[d]
        hi = c_arr[d] + 0.5 * s_arr[d]
        a = nodes[d][:-1]
        b = nodes[d][1:]
        fr.append(
            np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0.0, None) / (b - a)
        )
    f3d = fr[0][:, None, None] * fr[1][None, :, None] * fr[2][None, None, :]
    f_flat = f3d.ravel(order="F")
    keep = f_flat > 0.0
    return c_flat[keep], f_flat[keep].astype(np.float64, copy=False)


def cell_poling(solver, cells, poling, center=None, size=None):
    """
    Evaluate the mean domain-poling sign over the material-filled portion of each cell.

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver.
    cells : array_like of int, shape (n_cells,)
        Flat primary-cell indices ``ci + Nx * cj + Nx * Ny * ck``.
    poling : None, PeriodicPoling, or callable
        Domain poling specification: ``None`` (uniform ``+1``), a
        :class:`~wakis.chi2.PeriodicPoling` instance (exact mean over the
        cell-box intersection along ``poling.axis``), or a callable
        ``s(x_m, y_m, z_m)`` evaluated at the centre of the cell-box
        intersection [m].
    center : tuple of 3 float or None, optional
        Box centre ``(x_c, y_c, z_c)`` [m]. Default ``None``.
    size : tuple of 3 float or None, optional
        Box side lengths ``(L_x, L_y, L_z)`` [m]. Default ``None``.

    Returns
    -------
    s : ndarray of float64, shape (n_cells,)
        Per-cell mean poling sign ``s_c in [-1, 1]`` [-].

    Raises
    ------
    TypeError
        If ``poling`` is not ``None``, :class:`~wakis.chi2.PeriodicPoling`, or callable.
    ValueError
        If a callable ``poling`` returns non-finite values.
    """
    cells_arr = np.asarray(cells, dtype=np.int64).ravel()
    if poling is None:
        return np.ones(cells_arr.size, dtype=np.float64)
    if not isinstance(poling, PeriodicPoling) and not callable(poling):
        raise TypeError(
            f"poling must be None, PeriodicPoling, or callable, got {type(poling).__name__}."
        )
    if cells_arr.size == 0:
        return np.zeros(0, dtype=np.float64)

    nx, ny = int(solver.Nx), int(solver.Ny)
    ck, rest = np.divmod(cells_arr, nx * ny)
    cj, ci = np.divmod(rest, nx)
    ijk = (ci, cj, ck)
    nodes = (
        np.asarray(solver.grid.x, dtype=np.float64),
        np.asarray(solver.grid.y, dtype=np.float64),
        np.asarray(solver.grid.z, dtype=np.float64),
    )

    has_box = not (center is None and size is None)
    if has_box:
        c_arr = (
            np.zeros(3, dtype=np.float64)
            if center is None
            else np.asarray(center, dtype=np.float64)
        )
        s_arr = (
            np.zeros(3, dtype=np.float64)
            if size is None
            else np.asarray(size, dtype=np.float64)
        )

    lo_axes = []
    hi_axes = []
    for d in range(3):
        a = nodes[d][ijk[d]]
        b = nodes[d][ijk[d] + 1]
        if has_box:
            a = np.maximum(a, c_arr[d] - 0.5 * s_arr[d])
            b = np.minimum(b, c_arr[d] + 0.5 * s_arr[d])
        lo_axes.append(a)
        hi_axes.append(b)

    if isinstance(poling, PeriodicPoling):
        ax = poling.axis_index
        a = lo_axes[ax]
        b = hi_axes[ax]
        ok = b > a
        out = np.zeros(cells_arr.size, dtype=np.float64)
        if np.any(ok):
            out[ok] = np.asarray(
                poling.cell_average(a[ok], b[ok]), dtype=np.float64
            )
        return np.clip(out, -1.0, 1.0)

    xm = 0.5 * (lo_axes[0] + hi_axes[0])
    ym = 0.5 * (lo_axes[1] + hi_axes[1])
    zm = 0.5 * (lo_axes[2] + hi_axes[2])
    vals = np.asarray(poling(xm, ym, zm), dtype=np.float64)
    if vals.ndim == 0:
        vals = np.full(cells_arr.size, float(vals), dtype=np.float64)
    else:
        vals = vals.reshape(cells_arr.size)
    if not np.all(np.isfinite(vals)):
        raise ValueError("poling callable returned non-finite values.")
    return np.clip(vals, -1.0, 1.0)


def octant_weights(solver, cells, fill, sign, cell_taper=None):
    """
    Assemble the active E-edge rows, neighbour tables, and octant weights of a crystal.

    Parameters
    ----------
    solver : SolverFIT3D
        Active 3D FIT solver.
    cells : array_like of int, shape (n_cells,)
        Flat primary-cell indices ``ci + Nx * cj + Nx * Ny * ck``.
    fill : array_like of float, shape (n_cells,)
        Per-cell volume fill fractions ``f_c in [0, 1]`` [-].
    sign : array_like of float, shape (n_cells,)
        Per-cell mean poling signs ``s_c in [-1, 1]`` [-].
    cell_taper : array_like of float or None, optional
        Optional per-cell nonlinear taper factor ``Tp_c in [0, 1]`` [-]
        multiplying ``w2`` and ``w3`` while leaving the linear ``weight``
        untapered. Either shape ``(n_cells,)`` or ``(solver.N,)``.
        Default ``None`` (unit taper).

    Returns
    -------
    tables : dict
        Dictionary with keys:
        - ``'idx'``: ``int64`` sorted unique active flat E-edge indices, shape ``(m,)``.
        - ``'comp'``: ``int64`` component index ``idx // N`` in ``{0, 1, 2}``, shape ``(m,)``.
        - ``'nb_b'``, ``'nb_c'``: ``int64`` transverse neighbour flat E indices
          for each of the 8 octants around each edge (``-1`` where ``w2 == 0``
          and ``w3 == 0``), shape ``(m, 8)``.
        - ``'w2'``: ``float64`` signed ``chi^(2)`` octant weights
          ``s_c f_c Tp_c V_c / (8 W_e)`` [-], shape ``(m, 8)``.
        - ``'w3'``: ``float64`` unsigned ``chi^(3)`` octant weights
          ``f_c Tp_c V_c / (8 W_e)`` [-], shape ``(m, 8)``.
        - ``'weight'``: ``float64`` untapered linear edge fill fraction
          ``sum_o f_c V_c / (8 W_e)`` [-], shape ``(m,)``.
    """
    n_all = int(solver.N)
    nx, ny, nz = int(solver.Nx), int(solver.Ny), int(solver.Nz)
    shape = (nx, ny, nz)

    cells_arr = np.asarray(cells, dtype=np.int64).ravel()
    fill_arr = np.asarray(fill, dtype=np.float64).ravel()
    sign_arr = np.asarray(sign, dtype=np.float64).ravel()
    if cells_arr.size != fill_arr.size or cells_arr.size != sign_arr.size:
        raise ValueError("cells, fill, and sign must have the same length.")

    F = np.zeros(n_all, dtype=np.float64)
    S = np.zeros(n_all, dtype=np.float64)
    Tp = np.ones(n_all, dtype=np.float64)
    F[cells_arr] = fill_arr
    S[cells_arr] = sign_arr * fill_arr
    if cell_taper is not None:
        taper_arr = np.asarray(cell_taper, dtype=np.float64).ravel()
        if taper_arr.size == cells_arr.size:
            Tp[cells_arr] = taper_arr
        elif taper_arr.size == n_all:
            Tp[:] = taper_arr
        else:
            raise ValueError(
                f"cell_taper must have length len(cells) ({cells_arr.size}) or N ({n_all}), "
                f"got {taper_arr.size}."
            )

    pos = fill_arr > 0.0
    cells_pos = cells_arr[pos]
    if cells_pos.size == 0:
        return {
            "idx": np.zeros(0, dtype=np.int64),
            "comp": np.zeros(0, dtype=np.int64),
            "nb_b": np.zeros((0, 8), dtype=np.int64),
            "nb_c": np.zeros((0, 8), dtype=np.int64),
            "w2": np.zeros((0, 8), dtype=np.float64),
            "w3": np.zeros((0, 8), dtype=np.float64),
            "weight": np.zeros(0, dtype=np.float64),
        }

    ck, rest = np.divmod(cells_pos, nx * ny)
    cj, ci = np.divmod(rest, nx)
    cells_ijk = np.stack([ci, cj, ck], axis=1)
    flats, _, _ = octants.octant_triplets(solver, cells_ijk)
    candidates = np.unique(flats.ravel())

    periodic = octants.periodic_axes(solver)
    strides = (1, nx, nx * ny)
    for ax in range(3):
        if not periodic[ax]:
            continue
        comp_cand = candidates // n_all
        rest_cand = candidates % n_all
        ijk_cand = (
            rest_cand % nx,
            (rest_cand // nx) % ny,
            rest_cand // (nx * ny),
        )
        is_zero = (comp_cand != ax) & (ijk_cand[ax] == 0)
        if np.any(is_zero):
            copies = candidates[is_zero] + (shape[ax] - 1) * strides[ax]
            candidates = np.unique(np.concatenate([candidates, copies]))

    nb_b, nb_c, cell, vol8_over_W = octants.edge_octants(solver, candidates)
    m = len(candidates)
    w2 = np.zeros((m, 8), dtype=np.float64)
    w3 = np.zeros((m, 8), dtype=np.float64)
    weight = np.zeros(m, dtype=np.float64)

    valid_cell = cell >= 0
    safe_cell = np.where(valid_cell, cell, 0)
    f_c = np.where(valid_cell, F[safe_cell], 0.0)
    s_c = np.where(valid_cell, S[safe_cell], 0.0)
    tp_c = np.where(valid_cell, Tp[safe_cell], 0.0)

    for o in range(8):
        q = o % 4
        w_un = f_c[:, q] * vol8_over_W[:, q]
        weight += w_un
        w3[:, o] = w_un * tp_c[:, q]
        w2[:, o] = s_c[:, q] * vol8_over_W[:, q] * tp_c[:, q]

    keep = weight > 0.0
    idx = candidates[keep].astype(np.int64, copy=False)
    comp = (idx // n_all).astype(np.int64, copy=False)
    nb_b = nb_b[keep].astype(np.int64, copy=True)
    nb_c = nb_c[keep].astype(np.int64, copy=True)
    w2 = w2[keep]
    w3 = w3[keep]
    weight = weight[keep]

    dead = (w2 == 0.0) & (w3 == 0.0)
    nb_b[dead] = -1
    nb_c[dead] = -1

    return {
        "idx": idx,
        "comp": comp,
        "nb_b": nb_b,
        "nb_c": nb_c,
        "w2": w2,
        "w3": w3,
        "weight": weight,
    }


def octant_diagonal(tables, chi2_grid, chi3):
    """
    Compute the per-row self-coupling polynomial coefficients ``(c2, c3)``.

    Parameters
    ----------
    tables : dict
        Octant group dictionary containing ``'w2'`` [shape ``(m, 8)``],
        ``'w3'`` [shape ``(m, 8)``], and ``'comp'`` [shape ``(m,)``].
    chi2_grid : array_like, shape (3, 3, 3)
        Grid-frame second-order susceptibility tensor ``chi^(2)`` [m/V].
    chi3 : float
        Instantaneous third-order susceptibility ``chi^(3)`` [m^2/V^2].

    Returns
    -------
    c2 : ndarray, shape (m,)
        Quadratic self-coefficient ``chi2_{a a a} sum_o w2[e, o]`` [m/V].
    c3 : ndarray, shape (m,)
        Cubic self-coefficient ``chi3 sum_o w3[e, o]`` [m^2/V^2].
    """
    w2_in = tables["w2"]
    w3_in = tables["w3"]
    comp_in = tables["comp"]
    xp = _get_xp(w2_in, w3_in, comp_in, tables.get("idx"))

    w2 = xp.asarray(w2_in)
    w3 = xp.asarray(w3_in)
    comp = xp.asarray(comp_in)
    dtype = w2.dtype

    chi2_h = np.asarray(_host(chi2_grid), dtype=np.float64)
    chi2_aaa_vec = xp.asarray(
        np.array(
            [chi2_h[0, 0, 0], chi2_h[1, 1, 1], chi2_h[2, 2, 2]], dtype=dtype
        )
    )
    c2 = chi2_aaa_vec[comp] * xp.sum(w2, axis=1)
    c3 = dtype.type(chi3) * xp.sum(w3, axis=1)
    return c2, c3


def octant_coefficients(
    E, tables, chi2_grid, chi3, bias_matrix=None, *, chunk_rows=200_000
):
    """
    Compute the transverse octant polynomial coefficients ``(c1, c0)`` per row.

    For each row ``e`` of component ``a`` with cyclic transverse components
    ``(b, c)`` and octant neighbour fields ``T_b = E[nb_b[e, o]]``,
    ``T_c = E[nb_c[e, o]]``::

        c1[e] = sum_o [ 2 w2[e, o] (chi2_{a a b} T_b + chi2_{a a c} T_c)
                        + w3[e, o] chi3 (T_b^2 + T_c^2) ]
                + 2 G_{a a} sum_o w2[e, o],
        c0[e] = sum_o w2[e, o] (chi2_{a b b} T_b^2 + 2 chi2_{a b c} T_b T_c
                                + chi2_{a c c} T_c^2)
                + sum_o 2 w2[e, o] (G_{a b} T_b + G_{a c} T_c).

    Parameters
    ----------
    E : ndarray, shape (3 * N,)
        Full flat electric-field array [V/m].
    tables : dict
        Octant group dictionary containing ``'idx'``, ``'comp'``, ``'nb_b'``,
        ``'nb_c'``, ``'w2'``, ``'w3'``.
    chi2_grid : array_like, shape (3, 3, 3)
        Grid-frame second-order susceptibility tensor ``chi^(2)`` [m/V].
    chi3 : float
        Instantaneous third-order susceptibility ``chi^(3)`` [m^2/V^2].
    bias_matrix : array_like of shape (3, 3) or None, optional
        Dimensionless electro-optic bias matrix
        ``G = sum_k chi2_eo[:, :, k] E_{b, k} g(t)`` [-]. Default ``None``.
    chunk_rows : int, optional
        Maximum number of rows processed per chunk to bound scratch memory.
        Default ``200_000``.

    Returns
    -------
    c1 : ndarray, shape (m,)
        Linear coefficient ``c_1`` [-] on each active row.
    c0 : ndarray, shape (m,)
        Constant term ``c_0`` [V/m] on each active row.
    """
    w2_in = tables["w2"]
    w3_in = tables["w3"]
    nb_b_in = tables["nb_b"]
    nb_c_in = tables["nb_c"]
    idx_in = tables["idx"]
    comp_in = tables.get("comp")
    xp = _get_xp(E, w2_in, w3_in, nb_b_in, nb_c_in, idx_in, comp_in)

    E_arr = xp.asarray(E)
    w2_all = xp.asarray(w2_in)
    w3_all = xp.asarray(w3_in)
    nb_b_all = xp.asarray(nb_b_in)
    nb_c_all = xp.asarray(nb_c_in)
    if comp_in is not None:
        comp_all = xp.asarray(comp_in)
    else:
        n_one = max(1, E_arr.size // 3)
        comp_all = xp.asarray(idx_in) // n_one

    dtype = np.result_type(E_arr.dtype, w2_all.dtype)
    m = int(w2_all.shape[0])
    c1 = xp.empty(m, dtype=dtype)
    c0 = xp.empty(m, dtype=dtype)
    if m == 0:
        return c1, c0

    chi2_h = np.asarray(_host(chi2_grid), dtype=np.float64)
    a_idx = np.array([0, 1, 2])
    b_idx = np.array([1, 2, 0])
    c_idx = np.array([2, 0, 1])
    chi2_aab_vec = xp.asarray(chi2_h[a_idx, a_idx, b_idx].astype(dtype, copy=False))
    chi2_aac_vec = xp.asarray(chi2_h[a_idx, a_idx, c_idx].astype(dtype, copy=False))
    chi2_abb_vec = xp.asarray(chi2_h[a_idx, b_idx, b_idx].astype(dtype, copy=False))
    chi2_abc_vec = xp.asarray(chi2_h[a_idx, b_idx, c_idx].astype(dtype, copy=False))
    chi2_acc_vec = xp.asarray(chi2_h[a_idx, c_idx, c_idx].astype(dtype, copy=False))

    if bias_matrix is not None:
        g_h = np.asarray(_host(bias_matrix), dtype=np.float64)
        if g_h.shape != (3, 3):
            raise ValueError(
                f"bias_matrix must have shape (3, 3), got {g_h.shape}."
            )
        g_aa_vec = xp.asarray(g_h[a_idx, a_idx].astype(dtype, copy=False))
        g_ab_vec = xp.asarray(g_h[a_idx, b_idx].astype(dtype, copy=False))
        g_ac_vec = xp.asarray(g_h[a_idx, c_idx].astype(dtype, copy=False))

    step = max(1, int(chunk_rows))
    chi3_val = dtype.type(chi3)
    for start in range(0, m, step):
        stop = min(start + step, m)
        sl = slice(start, stop)
        comp = comp_all[sl]
        w2 = w2_all[sl]
        w3 = w3_all[sl]
        nb_b = nb_b_all[sl]
        nb_c = nb_c_all[sl]

        live = (w2 != 0.0) | (w3 != 0.0)
        valid_b = (nb_b >= 0) & live
        valid_c = (nb_c >= 0) & live
        tb = xp.where(valid_b, E_arr[xp.maximum(nb_b, 0)], 0.0)
        tc = xp.where(valid_c, E_arr[xp.maximum(nb_c, 0)], 0.0)

        tb2 = tb * tb
        tc2 = tc * tc

        w2_tb = xp.sum(w2 * tb, axis=1)
        w2_tc = xp.sum(w2 * tc, axis=1)
        w2_tb2 = xp.sum(w2 * tb2, axis=1)
        w2_tbtc = xp.sum(w2 * (tb * tc), axis=1)
        w2_tc2 = xp.sum(w2 * tc2, axis=1)

        c1_chunk = 2.0 * (chi2_aab_vec[comp] * w2_tb + chi2_aac_vec[comp] * w2_tc)
        if chi3_val != 0.0:
            c1_chunk = c1_chunk + chi3_val * xp.sum(w3 * (tb2 + tc2), axis=1)

        c0_chunk = (
            chi2_abb_vec[comp] * w2_tb2
            + 2.0 * chi2_abc_vec[comp] * w2_tbtc
            + chi2_acc_vec[comp] * w2_tc2
        )

        if bias_matrix is not None:
            w2_sum = xp.sum(w2, axis=1)
            c1_chunk = c1_chunk + 2.0 * g_aa_vec[comp] * w2_sum
            c0_chunk = c0_chunk + 2.0 * (
                g_ab_vec[comp] * w2_tb + g_ac_vec[comp] * w2_tc
            )

        c1[sl] = c1_chunk
        c0[sl] = c0_chunk

    return c1, c0


def octant_displacement(E, tables, chi2_grid, chi3, bias_matrix=None):
    """
    Evaluate the nonlinear displacement ``N^ = c3 E_a^3 + c2 E_a^2 + c1 E_a + c0`` [V/m].

    Parameters
    ----------
    E : ndarray, shape (3 * N,)
        Full flat electric-field array [V/m].
    tables : dict
        Octant group dictionary containing ``'idx'``, ``'comp'``, ``'nb_b'``,
        ``'nb_c'``, ``'w2'``, ``'w3'``.
    chi2_grid : array_like, shape (3, 3, 3)
        Grid-frame second-order susceptibility tensor ``chi^(2)`` [m/V].
    chi3 : float
        Instantaneous third-order susceptibility ``chi^(3)`` [m^2/V^2].
    bias_matrix : array_like of shape (3, 3) or None, optional
        Dimensionless electro-optic bias matrix ``G`` [-]. Default ``None``.

    Returns
    -------
    n_hat : ndarray, shape (m,)
        Nonlinear displacement ``N^_e`` in field units [V/m] on the rows
        ``tables['idx']``.
    """
    idx_in = tables["idx"]
    xp = _get_xp(E, tables.get("w2"), tables.get("w3"), idx_in)
    E_arr = xp.asarray(E)
    idx = xp.asarray(idx_in)
    if idx.size == 0:
        return xp.zeros(0, dtype=E_arr.dtype)
    E_a = E_arr[idx]
    c2, c3 = octant_diagonal(tables, chi2_grid, chi3)
    c1, c0 = octant_coefficients(
        E_arr, tables, chi2_grid, chi3, bias_matrix=bias_matrix
    )
    return c3 * (E_a**3) + c2 * (E_a**2) + c1 * E_a + c0
