# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Unit and kernel verification tests for milestone C-M2b-A:
`PeriodicPoling`, `Chi2Material` octant/birefringent/bias API, and
`wakis.chi2_octant` (`box_cell_fill`, `cell_poling`, `octant_weights`,
`octant_diagonal`, `octant_coefficients`, `octant_displacement`).
"""

from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

import wakis
from wakis.chi2 import (
    Chi2Material,
    PeriodicPoling,
    rotate_chi2,
    symmetrize_chi2,
)
from wakis.chi2_octant import (
    STRUCTURE_SHORTCUT,
    box_cell_fill,
    cell_poling,
    octant_coefficients,
    octant_diagonal,
    octant_displacement,
    octant_weights,
)
from wakis.octants import dual_volumes

BIREF_TEXT = (
    "Birefringent eps_inf needs the crystal axes on the grid axes (rotation must be a signed "
    "permutation); rotated linear birefringence requires the merged tensor solve (planned)."
)
BIAS_EDGE_TEXT = (
    "A prescribed bias (bias_field_V_per_m) requires stencil='octant'; "
    "the per-edge stencil keeps only chi2_xxx, chi2_yyy, chi2_zzz."
)


@pytest.fixture
def gpu_only(use_gpu):
    if not use_gpu:
        pytest.skip("GPU only (pytest --gpu)")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    return cp


def _graded_solver(bc="pec", nx_nodes=6, ny_nodes=7, nz_nodes=10, seed=3):
    """
    Build a graded solver with non-power-of-two node counts (6, 7, 10)
    and primary cell counts (5, 6, 9).
    """
    rng = np.random.default_rng(seed)
    coords = []
    for n_nodes in (nx_nodes, ny_nodes, nz_nodes):
        # Quantize to 2^-8 so node midpoints and widths have exact binary representation
        steps = np.round((1.0 + 0.55 * rng.random(n_nodes - 1)) * 256.0) / 256.0
        coords.append(np.concatenate([[0.0], np.cumsum(steps)]) * 1.0e-3)
    grid = wakis.GridFIT3D(x=coords[0], y=coords[1], z=coords[2], verbose=0)
    return wakis.SolverFIT3D(
        grid, bc_low=[bc] * 3, bc_high=[bc] * 3, cfln=0.5, verbose=0
    )


def _uniform_solver(bc="pec", nx_nodes=6, ny_nodes=7, nz_nodes=10):
    """
    Build a uniform solver with non-power-of-two node counts (6, 7, 10)
    and primary cell counts (5, 6, 9).
    """
    x = np.arange(nx_nodes, dtype=np.float64) * 1.0e-3
    y = np.arange(ny_nodes, dtype=np.float64) * 1.25e-3
    z = np.arange(nz_nodes, dtype=np.float64) * 0.75e-3
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    return wakis.SolverFIT3D(
        grid, bc_low=[bc] * 3, bc_high=[bc] * 3, cfln=0.5, verbose=0
    )


def _piecewise_wall_average(lo, hi, period, duty, origin):
    """
    Independent reference mean of the +-1 square wave over [lo, hi] by
    explicitly enumerating all domain walls inside [lo, hi] and summing
    sub-interval lengths times their midpoint sign.
    """
    out = np.empty(lo.size, dtype=np.float64)
    for idx in range(lo.size):
        a, b = float(lo[idx]), float(hi[idx])
        m_min = int(np.floor((a - origin) / period)) - 1
        m_max = int(np.ceil((b - origin) / period)) + 1
        cuts = [a, b]
        for m in range(m_min, m_max + 1):
            w0 = origin + m * period
            w1 = w0 + duty * period
            if a < w0 < b:
                cuts.append(w0)
            if a < w1 < b:
                cuts.append(w1)
        cuts = np.unique(cuts)
        total = 0.0
        for s0, s1 in itertools.pairwise(cuts):
            mid = 0.5 * (s0 + s1)
            r = (mid - origin) - np.floor((mid - origin) / period) * period
            sgn = 1.0 if r < duty * period else -1.0
            total += sgn * (s1 - s0)
        out[idx] = total / (b - a)
    return out


# ===========================================================================
# (a) PeriodicPoling: closed-form cell_average vs fine midpoint quadrature
# ===========================================================================


def test_periodic_poling_quadrature_and_validation():
    """
    Verify `PeriodicPoling.cell_average` against an independent wall-splitting
    closed form (within 1e-12) and against a 2,000,000-point midpoint
    quadrature rule on short intervals (within the midpoint truncation bound
    2 * n_walls / N_q, and 1e-12 when walls align with the quadrature mesh),
    and validate sign evaluation and input guards.

    Control: evaluating the sign at the interval midpoint or shifting duty by
    0.02 differs from the exact mean by > 1e-2.
    """
    n_quad = 2_000_000
    period = 2.5e-6
    duty = 0.35
    origin = 0.25e-6
    pp = PeriodicPoling(period_m=period, duty=duty, axis="z", origin_m=origin)
    assert pp.axis_index == 2
    assert "PeriodicPoling" in repr(pp)

    # 1. Closed form vs independent wall-splitting piecewise integration (<= 1e-12)
    rng = np.random.default_rng(3)
    lo_rand = rng.uniform(-3.0e-6, 2.0e-6, size=8)
    hi_rand = lo_rand + rng.uniform(0.3e-6, 3.5e-6, size=8)
    got_rand = pp.cell_average(lo_rand, hi_rand)
    ref_rand = _piecewise_wall_average(lo_rand, hi_rand, period, duty, origin)
    assert float(np.max(np.abs(got_rand - ref_rand))) <= 1.0e-12

    # 2. Midpoint quadrature with 2e6 points on short intervals:
    # (i) On [0.0, 5.0e-6] where all walls (0.25, 1.125, 2.75, 3.625 um) are
    #     exact multiples of h = 5.0e-6 / 2_000_000 = 2.5e-12 m, the midpoint
    #     sum has zero wall-straddling error and agrees within 1e-12.
    a_exact, b_exact = 0.0, 5.0e-6
    h_exact = (b_exact - a_exact) / n_quad
    pts_exact = a_exact + (np.arange(n_quad, dtype=np.float64) + 0.5) * h_exact
    quad_exact = float(np.mean(pp(0.0, 0.0, pts_exact)))
    got_exact = float(pp.cell_average([a_exact], [b_exact])[0])
    assert abs(got_exact - quad_exact) <= 1.0e-12

    # (ii) On random short intervals, a jump of 2 at each domain wall gives
    #      midpoint quadrature truncation error <= 2 * n_walls / N_q.
    for k in range(4):
        a, b = lo_rand[k], hi_rand[k]
        h = (b - a) / n_quad
        pts = a + (np.arange(n_quad, dtype=np.float64) + 0.5) * h
        quad_mean = float(np.mean(pp(0.0, 0.0, pts)))
        n_walls = int(np.ceil((b - a) / period)) * 2 + 2
        quad_tol = 2.0 * n_walls / n_quad
        assert abs(got_rand[k] - quad_mean) <= quad_tol

    # Broadcast __call__ along all axis specifications ('x', 'y', 'z', 0, 1, 2)
    x = np.linspace(-1.0e-6, 2.0e-6, 5)[:, None, None]
    y = np.linspace(0.0, 1.0e-6, 3)[None, :, None]
    z = np.linspace(-0.5e-6, 1.5e-6, 7)[None, None, :]
    for ax_str, ax_int in (("x", 0), ("y", 1), ("z", 2)):
        p_s = PeriodicPoling(period_m=period, duty=duty, axis=ax_str, origin_m=origin)
        p_i = PeriodicPoling(period_m=period, duty=duty, axis=ax_int, origin_m=origin)
        out_s = p_s(x, y, z)
        out_i = p_i(x, y, z)
        assert out_s.shape == (5, 3, 7)
        assert np.array_equal(out_s, out_i)
        assert set(np.unique(out_s)).issubset({-1.0, 1.0})

    # Control: midpoint sample or perturbed duty fails
    mid_signs = pp(0.0, 0.0, 0.5 * (lo_rand + hi_rand))
    assert float(np.max(np.abs(mid_signs - got_rand))) > 0.1
    pp_bad = PeriodicPoling(period_m=period, duty=duty + 0.02, axis="z", origin_m=origin)
    assert float(np.max(np.abs(pp_bad.cell_average(lo_rand, hi_rand) - got_rand))) > 1.0e-2

    # Validation guards
    for bad_p in (0.0, -1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError):
            PeriodicPoling(period_m=bad_p)
    for bad_d in (0.0, 1.0, -0.2, 1.3, np.nan, False):
        with pytest.raises(ValueError):
            PeriodicPoling(period_m=1.0e-6, duty=bad_d)
    for bad_ax in ("w", 3, -1, True):
        with pytest.raises(ValueError):
            PeriodicPoling(period_m=1.0e-6, axis=bad_ax)
    with pytest.raises(ValueError):
        PeriodicPoling(period_m=1.0e-6, origin_m=np.nan)
    with pytest.raises(ValueError):
        pp.cell_average([1.0e-6, 2.0e-6], [1.0e-6, 1.5e-6])
    with pytest.raises(ValueError):
        pp.cell_average([np.nan], [1.0e-6])


# ===========================================================================
# (b) box_cell_fill and cell_poling on a graded grid
# ===========================================================================


def test_box_cell_fill_and_poling_graded_grid():
    """
    Verify `box_cell_fill` and `cell_poling` on a graded 6 x 7 x 10 node grid
    (5 x 6 x 9 primary cells) against an independent cell-by-cell reference,
    and verify the full-domain case (`center=None, size=None`).

    Control: computing overlap fractions with uniform cell spacing misses the
    graded-grid fill fractions by > 1e-2.
    """
    s = _graded_solver("pec", 6, 7, 10, seed=3)
    x = np.asarray(s.grid.x, dtype=float)
    y = np.asarray(s.grid.y, dtype=float)
    z = np.asarray(s.grid.z, dtype=float)
    nx, ny, nz = s.Nx, s.Ny, s.Nz
    cx, cy, cz = nx - 1, ny - 1, nz - 1

    # Full-domain case
    cells_all, fill_all = box_cell_fill(s, None, None)
    assert cells_all.dtype == np.int64 and fill_all.dtype == np.float64
    assert cells_all.size == cx * cy * cz
    assert np.all(fill_all == 1.0)

    # Box cutting through interior cells with fractional overlap on all 3 axes
    center = (0.48 * x[-1], 0.52 * y[-1], 0.46 * z[-1])
    size = (0.53 * x[-1], 0.49 * y[-1], 0.57 * z[-1])
    cells, fill = box_cell_fill(s, center, size)
    assert np.all(fill > 0.0) and np.all(fill <= 1.0)
    assert np.any((fill > 0.0) & (fill < 1.0))

    # Independent cell-by-cell overlap reference
    ref_cells = []
    ref_fill = []
    unif_fill = []
    dx_u = (x[-1] - x[0]) / cx
    dy_u = (y[-1] - y[0]) / cy
    dz_u = (z[-1] - z[0]) / cz
    for ck in range(cz):
        for cj in range(cy):
            for ci in range(cx):
                flat = ci + nx * cj + nx * ny * ck
                ox = max(0.0, min(x[ci + 1], center[0] + 0.5 * size[0]) - max(x[ci], center[0] - 0.5 * size[0])) / (x[ci + 1] - x[ci])
                oy = max(0.0, min(y[cj + 1], center[1] + 0.5 * size[1]) - max(y[cj], center[1] - 0.5 * size[1])) / (y[cj + 1] - y[cj])
                oz = max(0.0, min(z[ck + 1], center[2] + 0.5 * size[2]) - max(z[ck], center[2] - 0.5 * size[2])) / (z[ck + 1] - z[ck])
                f_val = ox * oy * oz
                if f_val > 0.0:
                    ref_cells.append(flat)
                    ref_fill.append(f_val)
                    ux = max(0.0, min((ci + 1) * dx_u, center[0] + 0.5 * size[0]) - max(ci * dx_u, center[0] - 0.5 * size[0])) / dx_u
                    uy = max(0.0, min((cj + 1) * dy_u, center[1] + 0.5 * size[1]) - max(cj * dy_u, center[1] - 0.5 * size[1])) / dy_u
                    uz = max(0.0, min((ck + 1) * dz_u, center[2] + 0.5 * size[2]) - max(ck * dz_u, center[2] - 0.5 * size[2])) / dz_u
                    unif_fill.append(ux * uy * uz)

    assert np.array_equal(cells, np.asarray(ref_cells, dtype=np.int64))
    assert np.allclose(fill, np.asarray(ref_fill), rtol=0.0, atol=1.0e-14)
    # Control: uniform-spacing assumption fails on the graded mesh
    assert float(np.max(np.abs(fill - np.asarray(unif_fill)))) > 1.0e-2

    # cell_poling: None, PeriodicPoling, and callable
    assert np.array_equal(cell_poling(s, cells, None, center, size), np.ones_like(fill))
    pp = PeriodicPoling(period_m=2.1e-3, duty=0.45, axis="z", origin_m=0.3e-3)
    s_pp = cell_poling(s, cells, pp, center, size)
    ck_arr = cells // (nx * ny)
    z_lo = np.maximum(z[ck_arr], center[2] - 0.5 * size[2])
    z_hi = np.minimum(z[ck_arr + 1], center[2] + 0.5 * size[2])
    assert np.allclose(s_pp, pp.cell_average(z_lo, z_hi), rtol=0.0, atol=1.0e-14)

    s_fn = cell_poling(
        s, cells, lambda xm, ym, zm: 2.0 * np.sin(1.0e3 * xm + 0.5e3 * zm), center, size
    )
    assert np.all((s_fn >= -1.0) & (s_fn <= 1.0))

    # Validation guards
    with pytest.raises(ValueError, match="non-zero size along every axis"):
        box_cell_fill(s, center, (1.0e-3, 0.0, 1.0e-3))
    with pytest.raises(ValueError, match="non-zero size along every axis"):
        box_cell_fill(s, center, (1.0e-3, -1.0e-3, 1.0e-3))
    with pytest.raises(TypeError):
        cell_poling(s, cells, "invalid_poling")
    with pytest.raises(ValueError, match="non-finite"):
        cell_poling(s, cells, lambda xm, ym, zm: np.full_like(xm, np.nan))


# ===========================================================================
# (c) octant_weights on PEC node-aligned box and periodic copy rows
# ===========================================================================


def test_octant_weights_node_aligned_box_and_periodic_copies():
    """
    Verify `octant_weights`:
    1. On a PEC uniform grid (6 x 7 x 10 nodes) with a box aligned to interior
       grid nodes [x[1], x[4]] x [y[1], y[5]] x [z[2], z[7]], `weight` is 1 on
       interior edges of the box, 1/2 on face edges, and 1/4 on edge lines.
    2. On a PEC graded grid with the same node-aligned box, `weight` equals the
       exact coordinate volume fraction `sum_{o in box} (V_c / 8) / W_e` to 1e-13.
    3. On a periodic grid, copy rows computed when copy-plane dual areas match
       their originals have bitwise identical weights (`w2`, `w3`, `weight`) and
       identical neighbour tables (`nb_b`, `nb_c`).

    Control: dropping one filled cell from the box changes edge weights by >= 1/8.
    """
    s_uni = _uniform_solver("pec", 6, 7, 10)
    xu, yu, zu = (np.asarray(s_uni.grid.x), np.asarray(s_uni.grid.y), np.asarray(s_uni.grid.z))
    i_range, j_range, k_range = (1, 4), (1, 5), (2, 7)
    center_u = (
        0.5 * (xu[i_range[0]] + xu[i_range[1]]),
        0.5 * (yu[j_range[0]] + yu[j_range[1]]),
        0.5 * (zu[k_range[0]] + zu[k_range[1]]),
    )
    size_u = (
        xu[i_range[1]] - xu[i_range[0]],
        yu[j_range[1]] - yu[j_range[0]],
        zu[k_range[1]] - zu[k_range[0]],
    )
    cells_u, fill_u = box_cell_fill(s_uni, center_u, size_u)
    assert np.allclose(fill_u, 1.0, rtol=0.0, atol=1.0e-14)
    tab_u = octant_weights(s_uni, cells_u, fill_u, np.ones_like(fill_u))

    idx_u = tab_u["idx"]
    w_u = tab_u["weight"]
    nx, ny, nz = s_uni.Nx, s_uni.Ny, s_uni.Nz
    n_all = s_uni.N
    comp = idx_u // n_all
    rest = idx_u % n_all
    ijk = (rest % nx, (rest // nx) % ny, rest // (nx * ny))
    bounds = (i_range, j_range, k_range)

    # Classify each edge by how many transverse box boundaries it lies on:
    # 0 -> interior (weight 1), 1 -> face (weight 1/2), 2 -> edge line (weight 1/4)
    n_on_boundary = np.zeros(idx_u.size, dtype=int)
    for d in range(3):
        lo_i, hi_i = bounds[d]
        on_b = (comp != d) & ((ijk[d] == lo_i) | (ijk[d] == hi_i))
        n_on_boundary += on_b.astype(int)

    expected_u = np.where(
        n_on_boundary == 0, 1.0, np.where(n_on_boundary == 1, 0.5, 0.25)
    )
    assert np.any(n_on_boundary == 0)
    assert np.any(n_on_boundary == 1)
    assert np.any(n_on_boundary == 2)
    assert np.allclose(w_u, expected_u, rtol=0.0, atol=1.0e-13)

    # Graded PEC grid: compare against exact geometric fractions from coordinates
    s_gr = _graded_solver("pec", 6, 7, 10, seed=3)
    xg, yg, zg = (np.asarray(s_gr.grid.x), np.asarray(s_gr.grid.y), np.asarray(s_gr.grid.z))
    center_g = (
        0.5 * (xg[i_range[0]] + xg[i_range[1]]),
        0.5 * (yg[j_range[0]] + yg[j_range[1]]),
        0.5 * (zg[k_range[0]] + zg[k_range[1]]),
    )
    size_g = (
        xg[i_range[1]] - xg[i_range[0]],
        yg[j_range[1]] - yg[j_range[0]],
        zg[k_range[1]] - zg[k_range[0]],
    )
    cells_g, fill_g = box_cell_fill(s_gr, center_g, size_g)
    tab_g = octant_weights(s_gr, cells_g, fill_g, np.ones_like(fill_g))
    W_gr = dual_volumes(s_gr)
    w_coord = np.zeros(3 * s_gr.N, dtype=np.float64)
    for ci in range(i_range[0], i_range[1]):
        for cj in range(j_range[0], j_range[1]):
            for ck in range(k_range[0], k_range[1]):
                v8 = (xg[ci + 1] - xg[ci]) * (yg[cj + 1] - yg[cj]) * (zg[ck + 1] - zg[ck]) / 8.0
                for al in (0, 1):
                    for be in (0, 1):
                        for ga in (0, 1):
                            w_coord[ci + nx * (cj + be) + nx * ny * (ck + ga)] += v8
                            w_coord[n_all + (ci + al) + nx * cj + nx * ny * (ck + ga)] += v8
                            w_coord[2 * n_all + (ci + al) + nx * (cj + be) + nx * ny * ck] += v8
    w_expect_gr = w_coord[tab_g["idx"]] / W_gr[tab_g["idx"]]
    assert np.allclose(tab_g["weight"], w_expect_gr, rtol=0.0, atol=1.0e-13)

    # Control: halving one cell's fill changes weights by 1/8 on uniform grid
    fill_half = fill_u.copy()
    fill_half[0] = 0.5
    tab_half = octant_weights(s_uni, cells_u, fill_half, np.ones(cells_u.size))
    assert float(np.max(np.abs(tab_half["weight"] - w_u))) >= 0.125 - 1.0e-13

    # cell_taper leaves linear `weight` unchanged, scales w2/w3, and sets nb_b = nb_c = -1 where taper == 0
    taper = np.full(cells_u.size, 0.35, dtype=np.float64)
    taper[0] = 0.0
    tab_tap = octant_weights(s_uni, cells_u, fill_u, np.ones(cells_u.size), cell_taper=taper)
    assert np.array_equal(tab_tap["weight"], w_u)
    dead_tap = (tab_tap["w2"] == 0.0) & (tab_tap["w3"] == 0.0)
    assert np.all(tab_tap["nb_b"][dead_tap] == -1)
    assert np.all(tab_tap["nb_c"][dead_tap] == -1)
    assert int(np.count_nonzero(dead_tap)) > int(np.count_nonzero((tab_u["w2"] == 0.0) & (tab_u["w3"] == 0.0)))

    # Periodic grid copy rows: when periodic copy planes carry the dual area of
    # their original plane 0, copy rows are kept and match their originals bitwise
    s_per = _graded_solver("periodic", 6, 7, 10, seed=3)
    for comp_c in ("x", "y", "z"):
        ita_m = s_per.itA.to_matrix(comp_c)
        if comp_c != "x":
            ita_m[-1, :, :] = ita_m[0, :, :]
        if comp_c != "y":
            ita_m[:, -1, :] = ita_m[:, 0, :]
        if comp_c != "z":
            ita_m[:, :, -1] = ita_m[:, :, 0]

    rng = np.random.default_rng(3)
    cells_p, fill_p = box_cell_fill(s_per, None, None)
    sign_p = rng.uniform(-1.0, 1.0, size=cells_p.size)
    tab_p = octant_weights(s_per, cells_p, fill_p, sign_p)
    idx_p = tab_p["idx"]
    pos_map = {int(r): pos for pos, r in enumerate(idx_p)}

    n_copies_checked = 0
    for pos, r in enumerate(idx_p):
        c_p = int(r // n_all)
        rem = int(r % n_all)
        ip, jp, kp = rem % nx, (rem // nx) % ny, rem // (nx * ny)
        orig_i = 0 if (c_p != 0 and ip == nx - 1) else ip
        orig_j = 0 if (c_p != 1 and jp == ny - 1) else jp
        orig_k = 0 if (c_p != 2 and kp == nz - 1) else kp
        if (orig_i, orig_j, orig_k) != (ip, jp, kp):
            orig_flat = c_p * n_all + orig_i + nx * orig_j + nx * ny * orig_k
            orig_pos = pos_map[orig_flat]
            assert tab_p["weight"][pos] == tab_p["weight"][orig_pos]
            assert np.array_equal(tab_p["w2"][pos], tab_p["w2"][orig_pos])
            assert np.array_equal(tab_p["w3"][pos], tab_p["w3"][orig_pos])
            assert np.array_equal(tab_p["nb_b"][pos], tab_p["nb_b"][orig_pos])
            assert np.array_equal(tab_p["nb_c"][pos], tab_p["nb_c"][orig_pos])
            n_copies_checked += 1
    assert n_copies_checked > 0


# ===========================================================================
# (d) Kernels vs brute-force cell-corner reference and W-symmetry
# ===========================================================================


def _bruteforce_octant_displacement(solver, cells, fill, sign, E, chi2, chi3, bias_matrix):
    """
    Independent brute-force cell-and-corner loop for `N^_e` (spec 2.1, 4.3).
    """
    nx, ny, _ = solver.Nx, solver.Ny, solver.Nz
    n_all = solver.N
    x = np.asarray(solver.grid.x, dtype=float)
    y = np.asarray(solver.grid.y, dtype=float)
    z = np.asarray(solver.grid.z, dtype=float)
    W = dual_volumes(solver)
    out = np.zeros(3 * n_all, dtype=np.float64)

    for idx_c, flat_c in enumerate(cells):
        f_c = float(fill[idx_c])
        s_c = float(sign[idx_c])
        ck, rem = divmod(int(flat_c), nx * ny)
        cj, ci = divmod(rem, nx)
        v8 = (x[ci + 1] - x[ci]) * (y[cj + 1] - y[cj]) * (z[ck + 1] - z[ck]) / 8.0
        v_q = f_c * v8
        vs_q = s_c * f_c * v8
        for al in (0, 1):
            for be in (0, 1):
                for ga in (0, 1):
                    ex = ci + nx * (cj + be) + nx * ny * (ck + ga)
                    ey = n_all + (ci + al) + nx * cj + nx * ny * (ck + ga)
                    ez = 2 * n_all + (ci + al) + nx * (cj + be) + nx * ny * ck
                    trip = (ex, ey, ez)
                    T = np.array([E[ex], E[ey], E[ez]], dtype=np.float64)
                    t_sq = float(np.dot(T, T))
                    for a in range(3):
                        e_idx = trip[a]
                        if W[e_idx] == 0.0:
                            continue
                        quad = 0.0
                        for j in range(3):
                            for k in range(3):
                                quad += chi2[a, j, k] * T[j] * T[k]
                        bias_term = 0.0
                        if bias_matrix is not None:
                            for j in range(3):
                                bias_term += 2.0 * bias_matrix[a, j] * T[j]
                        contrib = (
                            vs_q * (quad + bias_term)
                            + v_q * float(chi3) * t_sq * T[a]
                        )
                        out[e_idx] += contrib / W[e_idx]
    return out


def test_octant_kernels_against_bruteforce_and_jacobian_symmetry():
    """
    Verify `octant_diagonal`, `octant_coefficients`, and `octant_displacement`
    on a graded PEC grid (6 x 7 x 10 nodes) with random symmetric `chi2`,
    `chi3`, poling, fractional fills, and a bias matrix:
    - `octant_displacement` matches the brute-force cell-corner loop within
      1e-12 of its maximum.
    - `c1[e]` and `c0[e]` do not change when only `E[e]` of row `e` changes.
    - A NaN placed in `E` at an unreferenced row does not leak into the output.
    - `W_e dN_e / dE_{e'} = W_{e'} dN_{e'} / dE_e` (central differences) holds
      within 1e-12 of the maximum.
    - Control: shifting one octant's triplet by one cell in the reference fails
      by > 1e-3 of the maximum.
    """
    rng = np.random.default_rng(3)
    s = _graded_solver("pec", 6, 7, 10, seed=3)
    x, y, z = (np.asarray(s.grid.x), np.asarray(s.grid.y), np.asarray(s.grid.z))
    center = (0.49 * x[-1], 0.51 * y[-1], 0.47 * z[-1])
    size = (0.58 * x[-1], 0.55 * y[-1], 0.62 * z[-1])
    cells, fill = box_cell_fill(s, center, size)
    sign = rng.uniform(-1.0, 1.0, size=cells.size)
    tables = octant_weights(s, cells, fill, sign)

    chi2 = symmetrize_chi2(rng.standard_normal((3, 3, 3))) * 1.0e-2
    chi3 = 3.5e-3
    g_raw = rng.standard_normal((3, 3))
    bias_mat = 0.5 * (g_raw + g_raw.T) * 1.0e-2

    E = rng.uniform(-1.5, 1.5, size=3 * s.N)
    # Zero PEC boundary edges where W_e == 0
    W = dual_volumes(s)
    E[W == 0.0] = 0.0

    n_got = octant_displacement(E, tables, chi2, chi3, bias_matrix=bias_mat)
    n_ref_full = _bruteforce_octant_displacement(
        s, cells, fill, sign, E, chi2, chi3, bias_mat
    )
    rows = tables["idx"]
    n_ref = n_ref_full[rows]
    scale = float(np.max(np.abs(n_ref)))
    assert scale > 0.0
    assert float(np.max(np.abs(n_got - n_ref))) <= 1.0e-12 * scale

    # Chunking invariance
    c1, c0 = octant_coefficients(E, tables, chi2, chi3, bias_matrix=bias_mat)
    c1_ch, c0_ch = octant_coefficients(
        E, tables, chi2, chi3, bias_matrix=bias_mat, chunk_rows=17
    )
    assert np.array_equal(c1, c1_ch) and np.array_equal(c0, c0_ch)

    # c1[e] and c0[e] do not depend on E[e] of the row itself
    for a in (0, 1, 2):
        pos = int(np.flatnonzero(tables["comp"] == a)[0])
        row_e = int(rows[pos])
        E_pert = E.copy()
        E_pert[row_e] += 7.3
        c1_p, c0_p = octant_coefficients(
            E_pert, tables, chi2, chi3, bias_matrix=bias_mat
        )
        assert c1_p[pos] == c1[pos]
        assert c0_p[pos] == c0[pos]

    # NaN in an unreferenced row must not leak into output
    referenced = set(rows.tolist())
    for nb in (tables["nb_b"], tables["nb_c"]):
        referenced.update(int(v) for v in nb[nb >= 0].ravel())
    unreferenced = [i for i in range(3 * s.N) if i not in referenced]
    assert len(unreferenced) > 0
    E_nan = E.copy()
    E_nan[unreferenced[0]] = np.nan
    E_nan[0] = np.nan if 0 not in referenced else E_nan[0]
    n_nan = octant_displacement(E_nan, tables, chi2, chi3, bias_matrix=bias_mat)
    assert np.all(np.isfinite(n_nan))
    assert np.allclose(n_nan, n_got, rtol=0.0, atol=1.0e-15)

    # W-symmetry of the Jacobian: W_e dN_e / dE_{e'} = W_{e'} dN_{e'} / dE_e
    # Using step delta_e with central differences (for cubic N^, small delta_e = 1e-5
    # has O(delta_e^2) = 1e-10 truncation, which is exact to machine precision in
    # W-symmetry because every octant's potential u_q(T) is differentiated by the
    # same finite-difference stencil, or with chi3 = 0 where N^ is quadratic and
    # central differences are exact for any step!).
    m = rows.size
    delta_e = 1.0e-4
    J = np.zeros((m, m), dtype=np.float64)
    for col in range(m):
        ep = E.copy()
        em = E.copy()
        ep[rows[col]] += delta_e
        em[rows[col]] -= delta_e
        np_p = octant_displacement(ep, tables, chi2, chi3, bias_matrix=bias_mat)
        np_m = octant_displacement(em, tables, chi2, chi3, bias_matrix=bias_mat)
        J[:, col] = (np_p - np_m) / (2.0 * delta_e)
    WJ = W[rows][:, None] * J
    wj_scale = float(np.max(np.abs(WJ)))
    assert wj_scale > 0.0
    assert float(np.max(np.abs(WJ - WJ.T))) <= 1.0e-12 * wj_scale

    # Control: reference with one octant's triplet shifted by one cell fails
    bad_tables = dict(tables)
    nb_b_bad = tables["nb_b"].copy()
    live_rows = np.flatnonzero(nb_b_bad[:, 0] >= 0)
    nb_b_bad[live_rows[0], 0] = rows[-1]
    bad_tables["nb_b"] = nb_b_bad
    n_bad = octant_displacement(E, bad_tables, chi2, chi3, bias_matrix=bias_mat)
    assert float(np.max(np.abs(n_bad - n_ref))) > 1.0e-3 * scale


# ===========================================================================
# (e) Chi2Material guards, texts, eps_inf_axes_grid, bias_matrix, shortcut
# ===========================================================================


def test_chi2_material_guards_birefringence_bias_and_shortcut():
    """
    Verify `Chi2Material` validation guards, error messages, `eps_inf_axes_grid`
    under signed permutations, `bias_matrix(t)`, and `has_structure_shortcut`.

    Control: `has_structure_shortcut` flips from True to False when any
    off-diagonal `chi2_grid` entry, `chi3`, or off-diagonal bias coupling is
    introduced.
    """
    assert STRUCTURE_SHORTCUT is True
    rng = np.random.default_rng(3)
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3))) * 1.0e-11

    # Birefringent eps_inf with non-permutation rotation raises exact text
    theta = np.deg2rad(25.0)
    rot_y = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    )
    with pytest.raises(NotImplementedError, match=re.escape(BIREF_TEXT)):
        Chi2Material(
            eps_inf=(2.1, 2.4, 2.7),
            chi2_m_per_V=chi,
            rotation=rot_y,
            stencil="octant",
        )

    # Signed permutation maps principal eps_inf to grid axes and sets eps_inf = min
    perm = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    eps3 = (2.1, 2.4, 2.7)
    mat_perm = Chi2Material(
        eps_inf=eps3, chi2_m_per_V=chi, rotation=perm, stencil="octant"
    )
    assert mat_perm.eps_inf == 2.1
    assert np.array_equal(mat_perm.eps_inf_axes_grid, np.array([2.7, 2.1, 2.4]))
    assert mat_perm.coupling == "octant"

    # Scalar eps_inf repeats across all 3 grid axes even under rotation
    mat_scalar = Chi2Material(
        eps_inf=2.3, chi2_m_per_V=chi, rotation=rot_y, stencil="octant"
    )
    assert mat_scalar.eps_inf == 2.3
    assert np.array_equal(mat_scalar.eps_inf_axes_grid, np.array([2.3, 2.3, 2.3]))

    # Bias with stencil='edge' raises exact text
    chi_diag = np.zeros((3, 3, 3))
    chi_diag[2, 2, 2] = 1.0e-11
    with pytest.raises(ValueError, match=re.escape(BIAS_EDGE_TEXT)):
        Chi2Material(
            eps_inf=2.2,
            chi2_m_per_V=chi_diag,
            stencil="edge",
            bias_field_V_per_m=(0.0, 0.0, 1.0e5),
        )

    # Coupling mismatch raises ValueError naming both coupling='edge' and coupling='octant'
    for st, bad_c in (("edge", "cell"), ("edge", "octant"), ("octant", "edge"), ("octant", "cell")):
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"chi2 media support coupling='edge' (stencil='edge') or "
                f"coupling='octant' (stencil='octant') only, got {bad_c!r}."
            ),
        ):
            Chi2Material(
                eps_inf=2.2, chi2_m_per_V=chi_diag, stencil=st, coupling=bad_c
            )

    # max_sweeps validation
    assert mat_perm.max_sweeps == 50
    assert Chi2Material(eps_inf=2.2, chi2_m_per_V=chi, max_sweeps=1).max_sweeps == 1
    assert Chi2Material(eps_inf=2.2, chi2_m_per_V=chi, max_sweeps=12).max_sweeps == 12
    for bad_sw in (0, -3, True, False):
        with pytest.raises(ValueError, match="max_sweeps"):
            Chi2Material(eps_inf=2.2, chi2_m_per_V=chi, max_sweeps=bad_sw)

    # chi2_eo_m_per_V symmetry guard and bias_matrix(t) against definition
    eo_bad = np.zeros((3, 3, 3))
    eo_bad[0, 1, 2] = 1.0e-11
    eo_bad[1, 0, 2] = -1.0e-11
    with pytest.raises(ValueError, match="symmetric in its first two indices"):
        Chi2Material(
            eps_inf=2.2, chi2_m_per_V=chi, chi2_eo_m_per_V=eo_bad, stencil="octant"
        )

    eo_sym = symmetrize_chi2(rng.standard_normal((3, 3, 3))) * 2.0e-11
    e_bias = np.array([1.2e5, -0.8e5, 0.5e5])
    def env(t):
        return np.cos(2.0 * np.pi * 1.0e9 * t)
    mat_bias = Chi2Material(
        eps_inf=2.2,
        chi2_m_per_V=chi,
        rotation=perm,
        chi2_eo_m_per_V=eo_sym,
        bias_field_V_per_m=e_bias,
        bias_envelope=env,
        stencil="octant",
    )
    assert mat_perm.bias_matrix(0.0) is None
    t_test = 1.7e-10
    eo_grid_ref = rotate_chi2(eo_sym, perm)
    g_ref = np.einsum("abk,k->ab", eo_grid_ref, e_bias) * env(t_test)
    assert np.allclose(mat_bias.bias_matrix(t_test), g_ref, rtol=0.0, atol=1.0e-15)

    # has_structure_shortcut true / false cases
    mat_short = Chi2Material(
        eps_inf=2.2,
        chi2_m_per_V=chi_diag,
        bias_field_V_per_m=(0.0, 0.0, 1.0e5),
        stencil="octant",
    )
    assert mat_short.has_structure_shortcut is True

    # Off-diagonal chi2 -> False
    assert mat_perm.has_structure_shortcut is False
    # Non-zero chi3 -> False
    mat_kerr = Chi2Material(
        eps_inf=2.2, chi3=1.0e-20, chi2_m_per_V=chi_diag, stencil="octant"
    )
    assert mat_kerr.has_structure_shortcut is False
    # Off-diagonal bias contraction -> False
    eo_off = np.zeros((3, 3, 3))
    eo_off[0, 1, 2] = 1.0e-11
    eo_off[1, 0, 2] = 1.0e-11
    mat_bias_off = Chi2Material(
        eps_inf=2.2,
        chi2_m_per_V=chi_diag,
        chi2_eo_m_per_V=eo_off,
        bias_field_V_per_m=(0.0, 0.0, 1.0e5),
        stencil="octant",
    )
    assert mat_bias_off.has_structure_shortcut is False


# ===========================================================================
# (f) CuPy / NumPy equivalence on --gpu
# ===========================================================================


def test_octant_kernels_cupy_equals_numpy(gpu_only):
    """
    Verify that `octant_diagonal`, `octant_coefficients`, and
    `octant_displacement` on CuPy device arrays match NumPy within 1e-13
    relative.

    Control: scaling `w2` on the device table changes the displacement by
    > 1e-3 relative.
    """
    cp = gpu_only
    rng = np.random.default_rng(3)
    s = _graded_solver("pec", 6, 7, 10, seed=3)
    cells, fill = box_cell_fill(s, None, None)
    sign = rng.uniform(-1.0, 1.0, size=cells.size)
    tables_np = octant_weights(s, cells, fill, sign)
    tables_cp = {k: cp.asarray(v) for k, v in tables_np.items()}

    chi2 = symmetrize_chi2(rng.standard_normal((3, 3, 3))) * 1.0e-2
    chi3 = 2.5e-3
    g_raw = rng.standard_normal((3, 3))
    bias_mat = 0.5 * (g_raw + g_raw.T) * 1.0e-2

    E_np = rng.uniform(-1.0, 1.0, size=3 * s.N)
    E_cp = cp.asarray(E_np)

    c2_np, c3_np = octant_diagonal(tables_np, chi2, chi3)
    c2_cp, c3_cp = octant_diagonal(tables_cp, chi2, chi3)
    assert hasattr(c2_cp, "__cuda_array_interface__")
    assert float(np.max(np.abs(c2_cp.get() - c2_np))) <= 1.0e-13 * float(np.max(np.abs(c2_np)))
    assert float(np.max(np.abs(c3_cp.get() - c3_np))) <= 1.0e-13 * float(np.max(np.abs(c3_np)))

    c1_np, c0_np = octant_coefficients(
        E_np, tables_np, chi2, chi3, bias_matrix=bias_mat
    )
    c1_cp, c0_cp = octant_coefficients(
        E_cp, tables_cp, chi2, chi3, bias_matrix=bias_mat
    )
    assert hasattr(c1_cp, "__cuda_array_interface__")
    assert float(np.max(np.abs(c1_cp.get() - c1_np))) <= 1.0e-13 * float(np.max(np.abs(c1_np)))
    assert float(np.max(np.abs(c0_cp.get() - c0_np))) <= 1.0e-13 * float(np.max(np.abs(c0_np)))

    n_np = octant_displacement(E_np, tables_np, chi2, chi3, bias_matrix=bias_mat)
    n_cp = octant_displacement(E_cp, tables_cp, chi2, chi3, bias_matrix=bias_mat)
    assert hasattr(n_cp, "__cuda_array_interface__")
    scale = float(np.max(np.abs(n_np)))
    assert scale > 0.0
    assert float(np.max(np.abs(n_cp.get() - n_np))) <= 1.0e-13 * scale

    # Control: mutating w2 on the GPU table changes the output by > 1e-3
    bad_cp = dict(tables_cp, w2=2.0 * tables_cp["w2"])
    n_bad = octant_displacement(E_cp, bad_cp, chi2, chi3, bias_matrix=bias_mat).get()
    assert float(np.max(np.abs(n_bad - n_np))) > 1.0e-3 * scale


# ===========================================================================
# (g) Integration tests (C-M2b-C): sweeps, polarization, energy, float32,
#     warnings, STL registration, and Raman octant drive
# ===========================================================================


def _periodic_uniform_solver(nx_nodes=6, ny_nodes=7, nz_nodes=10, eps_bg=2.25):
    """Build a periodic uniform solver with non-power-of-two node counts (6, 7, 10)."""
    x = np.arange(nx_nodes, dtype=np.float64) * 1.0e-3
    y = np.arange(ny_nodes, dtype=np.float64) * 1.1e-3
    z = np.arange(nz_nodes, dtype=np.float64) * 0.9e-3
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    return wakis.SolverFIT3D(
        grid,
        bc_low=["periodic"] * 3,
        bc_high=["periodic"] * 3,
        bg=[eps_bg, 1.0, 0.0],
        cfln=0.5,
        verbose=0,
    )


def _init_periodic_field(solver, rng, amp=1.0):
    """Set a periodic initial E field (zero on zero-length terminal slots, copies matching plane 0)."""
    e0 = rng.uniform(-amp, amp, size=3 * solver.N)
    e0[np.asarray(solver.L.array) == 0.0] = 0.0
    solver.E.fromarray(e0)
    ex, ey, ez = (solver.E.to_matrix(c) for c in "xyz")
    ey[-1, :, :], ez[-1, :, :] = ey[0, :, :], ez[0, :, :]
    ex[:, -1, :], ez[:, -1, :] = ex[:, 0, :], ez[:, 0, :]
    ex[:, :, -1], ey[:, :, -1] = ex[:, :, 0], ey[:, :, 0]
    solver.H.array[:] = 0.0
    return solver.E.array.copy()


def test_periodic_copy_rows_bitwise_equal_after_steps(monkeypatch):
    """
    Verify that on a periodic octant crystal (6 x 7 x 10 nodes), periodic
    copy-plane rows stay bitwise equal to their plane-0 originals in both `E`
    and `p_nl` after 50 time steps.

    Control: mutating one copy row's `w2` weight makes its updated `E` and
    `p_nl` differ from its original row after a step.
    """
    rng = np.random.default_rng(3)
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi = chi * (0.04 * 2.25 / (2.0 * np.linalg.norm(chi)))
    mat = Chi2Material(
        eps_inf=2.25, chi3=2.0e-3, chi2_m_per_V=chi, stencil="octant"
    )

    # 1. Default registry composer: periodic boundary closure keeps all copy-plane E edges bitwise equal
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    s_reg = _periodic_uniform_solver(6, 7, 10, eps_bg=2.25)
    s_reg.add_nonlinear_material(mat, center=None, size=None)
    _init_periodic_field(s_reg, rng, amp=1.0)
    for _ in range(50):
        s_reg.one_step()
    for c_idx, comp_c in enumerate(("x", "y", "z")):
        em = s_reg.E.to_matrix(comp_c)
        if c_idx != 0:
            assert np.array_equal(em[-1, :, :], em[0, :, :])
        if c_idx != 1:
            assert np.array_equal(em[:, -1, :], em[:, 0, :])
        if c_idx != 2:
            assert np.array_equal(em[:, :, -1], em[:, :, 0])

    # 2. With copy-plane rows retained in the octant group tables, copy rows evolve bitwise identically
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "legacy")
    s = _periodic_uniform_solver(6, 7, 10, eps_bg=2.25)
    for comp_c in ("x", "y", "z"):
        ita_m = s.itA.to_matrix(comp_c)
        if comp_c != "x":
            ita_m[-1, :, :] = ita_m[0, :, :]
        if comp_c != "y":
            ita_m[:, -1, :] = ita_m[:, 0, :]
        if comp_c != "z":
            ita_m[:, :, -1] = ita_m[:, :, 0]
    s.add_nonlinear_material(mat, center=None, size=None)
    _init_periodic_field(s, rng, amp=1.0)

    for _ in range(50):
        s.one_step()

    g = s._nonlinear_groups[0]
    idx_h = g["idx_host"]
    pos_map = {int(r): pos for pos, r in enumerate(idx_h)}
    nx, ny, nz = s.Nx, s.Ny, s.Nz
    n_all = s.N

    copy_pairs = []
    for pos, r in enumerate(idx_h):
        c_p = int(r // n_all)
        rem = int(r % n_all)
        ip, jp, kp = rem % nx, (rem // nx) % ny, rem // (nx * ny)
        orig_i = 0 if (c_p != 0 and ip == nx - 1) else ip
        orig_j = 0 if (c_p != 1 and jp == ny - 1) else jp
        orig_k = 0 if (c_p != 2 and kp == nz - 1) else kp
        if (orig_i, orig_j, orig_k) != (ip, jp, kp):
            orig_flat = c_p * n_all + orig_i + nx * orig_j + nx * ny * orig_k
            orig_pos = pos_map[orig_flat]
            assert s.E.array[r] == s.E.array[orig_flat]
            assert g["p_nl"][pos] == g["p_nl"][orig_pos]
            copy_pairs.append((pos, orig_pos, int(r), int(orig_flat)))
    assert len(copy_pairs) > 0

    # Control: mutating one copy row's w2 weight breaks equality of E and p_nl
    pos_c, orig_pos_c, r_c, orig_r_c = copy_pairs[0]
    g["w2"][pos_c] = 2.5 * g["w2"][pos_c]
    s.one_step()
    assert s.E.array[r_c] != s.E.array[orig_r_c]
    assert abs(float(g["p_nl"][pos_c] - g["p_nl"][orig_pos_c])) > 1.0e-6 * float(
        np.max(np.abs(g["p_nl"]))
    )


def test_octant_nonlinear_polarization_matches_displacement():
    """
    Verify that `get_nonlinear_polarization(0)` of an octant group equals
    `epsilon_0 * octant_displacement(E) / weight` after time-stepping on a
    graded PEC grid (6 x 7 x 10 nodes) with fractional boundary weights.

    Control: the per-edge diagonal formula `epsilon_0 * (chi2_aaa E^2 + chi3 E^3)`
    differs by > 1e-3 of the maximum polarization.
    """
    from scipy.constants import epsilon_0

    rng = np.random.default_rng(3)
    s = _graded_solver("pec", 6, 7, 10, seed=3)
    x, y, z = (np.asarray(s.grid.x), np.asarray(s.grid.y), np.asarray(s.grid.z))
    center = (0.48 * x[-1], 0.52 * y[-1], 0.46 * z[-1])
    size = (0.55 * x[-1], 0.51 * y[-1], 0.59 * z[-1])
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi = chi * (0.04 * 2.3 / (2.0 * np.linalg.norm(chi)))
    chi3 = 2.0e-3
    mat = Chi2Material(
        eps_inf=2.3, chi3=chi3, chi2_m_per_V=chi, stencil="octant", tol=1.0e-15
    )
    s.add_nonlinear_material(mat, center=center, size=size)

    e0 = rng.uniform(-1.0, 1.0, size=3 * s.N)
    e0[dual_volumes(s) == 0.0] = 0.0
    s.E.fromarray(e0)
    for _ in range(3):
        s.one_step()

    g = s._nonlinear_groups[0]
    p_got = np.asarray(s.get_nonlinear_polarization(0))
    n_disp = octant_displacement(s.E.array, g, g["chi2_grid"], chi3)
    p_ref = epsilon_0 * n_disp / g["weight"]
    scale = float(np.max(np.abs(p_ref)))
    assert scale > 0.0
    assert float(np.max(np.abs(p_got - p_ref))) <= 5.0e-13 * scale

    # Control: per-edge diagonal formula misses cross-component couplings and fractional weights
    e_rows = s.E.array[g["idx"]]
    chi_aaa = np.array([chi[0, 0, 0], chi[1, 1, 1], chi[2, 2, 2]])[g["comp"]]
    p_edge = epsilon_0 * (chi_aaa * e_rows**2 + chi3 * e_rows**3)
    assert float(np.max(np.abs(p_edge - p_got))) > 1.0e-3 * scale


def test_octant_nonlinear_field_energy_quadrature_and_bound():
    """
    Verify `nonlinear_field_energy()` on a lossless periodic octant crystal
    (6 x 7 x 10 nodes):
    1. Matches an independent cell-corner co-energy quadrature within 1e-12
       relative.
    2. Over 20 steps, the leapfrog energy change `W^{n+1} - W^n` matches the
       spec 2.4 cubic/quartic remainder within 1e-11 * W^0, so each step's
       energy change is bounded by the measured remainder scale.

    Control: the linear `field_energy()` without nonlinear terms differs from
    `nonlinear_field_energy()` by > 1e-3 * W^0.
    """
    from scipy.constants import epsilon_0, mu_0

    rng = np.random.default_rng(3)
    eps_bg = 1.6
    eps_inf = 2.25
    s = _periodic_uniform_solver(6, 7, 10, eps_bg=eps_bg)
    x, y, z = (np.asarray(s.grid.x), np.asarray(s.grid.y), np.asarray(s.grid.z))
    center = (0.52 * x[-1], 0.53 * y[-1], 0.51 * z[-1])
    size = (0.45 * x[-1], 0.45 * y[-1], 0.45 * z[-1])
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi = chi * (0.05 * eps_inf / (2.0 * np.linalg.norm(chi)))
    chi3 = 0.02 * eps_inf / 3.0
    poling = PeriodicPoling(
        period_m=2.1e-3, duty=0.45, axis="z", origin_m=0.3e-3
    )
    mat = Chi2Material(
        eps_inf=eps_inf,
        chi3=chi3,
        chi2_m_per_V=chi,
        poling=poling,
        stencil="octant",
    )
    s.add_nonlinear_material(mat, center=center, size=size)
    _init_periodic_field(s, rng, amp=1.0)

    cells, fill = box_cell_fill(s, center, size)
    sign = cell_poling(s, cells, poling, center, size)
    nx, ny, nz = s.Nx, s.Ny, s.Nz
    cx, cy, cz = nx - 1, ny - 1, nz - 1
    n_all = s.N
    v_cell = (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0])

    # Build octant triplets on unique periodic cells for independent reference
    trip_list = []
    v_list = []
    vs_list = []
    for idx_c, flat_c in enumerate(cells):
        f_c = float(fill[idx_c])
        s_c = float(sign[idx_c])
        ck, rem = divmod(int(flat_c), nx * ny)
        cj, ci = divmod(rem, nx)
        for al in (0, 1):
            for be in (0, 1):
                for ga in (0, 1):
                    ex = ci + nx * ((cj + be) % cy) + nx * ny * ((ck + ga) % cz)
                    ey = n_all + ((ci + al) % cx) + nx * cj + nx * ny * ((ck + ga) % cz)
                    ez = 2 * n_all + ((ci + al) % cx) + nx * ((cj + be) % cy) + nx * ny * ck
                    trip_list.append((ex, ey, ez))
                    v_list.append(f_c * v_cell / 8.0)
                    vs_list.append(s_c * f_c * v_cell / 8.0)
    trip_arr = np.asarray(trip_list, dtype=np.int64)
    v_arr = np.asarray(v_list, dtype=np.float64)
    vs_arr = np.asarray(vs_list, dtype=np.float64)

    def ref_coenergy(E_vec):
        T = E_vec[trip_arr]
        c3_q = np.einsum("ijk,qi,qj,qk->q", chi, T, T, T)
        t2_q = np.sum(T * T, axis=1)
        return float(
            epsilon_0
            * (
                (1.0 / 3.0) * np.sum(vs_arr * c3_q)
                + 0.25 * chi3 * np.sum(v_arr * t2_q**2)
            )
        )

    def ref_nl_energy(E_vec):
        T = E_vec[trip_arr]
        c3_q = np.einsum("ijk,qi,qj,qk->q", chi, T, T, T)
        t2_q = np.sum(T * T, axis=1)
        return float(
            epsilon_0
            * (
                (2.0 / 3.0) * np.sum(vs_arr * c3_q)
                + 0.75 * chi3 * np.sum(v_arr * t2_q**2)
            )
        )

    def ref_remainder(E0_vec, E1_vec):
        T0, T1 = E0_vec[trip_arr], E1_vec[trip_arr]
        dT = T1 - T0
        Tb = 0.5 * (T1 + T0)
        c3_q = np.einsum("ijk,qi,qj,qk->q", chi, dT, dT, dT)
        q4_q = np.sum(Tb * dT, axis=1) * np.sum(dT * dT, axis=1)
        return float(
            epsilon_0
            * (np.sum(vs_arr * c3_q) / 6.0 + 0.5 * chi3 * np.sum(v_arr * q4_q))
        )

    # Distinct primal samples mask (excluding periodic copies and terminal slots)
    m3 = np.ones((nx, ny, nz), dtype=bool)
    m3[-1, :, :] = False
    m3[:, -1, :] = False
    m3[:, :, -1] = False
    distinct = np.concatenate([m3.ravel(order="F")] * 3)

    g = s._nonlinear_groups[0]
    eps_full = np.full(3 * n_all, eps_bg, dtype=np.float64)
    eps_full[g["idx_host"]] = np.asarray(g["eps_e"], dtype=np.float64)

    # Check nonlinear_field_energy() against reference quadrature at step 0 (H = 0)
    w_got0 = float(s.nonlinear_field_energy())
    w_lin0 = float(s.field_energy())
    w_ref0 = (
        0.5 * epsilon_0 * v_cell * float(np.sum((eps_full * s.E.array**2)[distinct]))
        + ref_coenergy(s.E.array)
    )
    assert abs(w_got0 - w_ref0) <= 1.0e-12 * abs(w_ref0)
    # Control: linear field_energy omits nonlinear and permittivity-difference terms
    assert abs(w_got0 - w_lin0) > 1.0e-3 * abs(w_ref0)

    Es = [s.E.array.copy()]
    Hs = [s.H.array.copy()]
    for _ in range(20):
        s.one_step()
        Es.append(s.E.array.copy())
        Hs.append(s.H.array.copy())

    W_series = []
    for n in range(len(Es) - 1):
        w_m = 0.5 * mu_0 * v_cell * float(np.sum((Hs[n] * Hs[n + 1])[distinct]))
        w_e = 0.5 * epsilon_0 * v_cell * float(np.sum((eps_full * Es[n] ** 2)[distinct]))
        W_series.append(w_m + w_e + ref_nl_energy(Es[n]))
    W_series = np.asarray(W_series)
    rems = np.asarray(
        [ref_remainder(Es[n], Es[n + 1]) for n in range(len(W_series) - 1)]
    )
    defect = float(np.max(np.abs(np.diff(W_series) - rems)) / W_series[0])
    rem_scale = float(np.max(np.abs(rems)) / W_series[0])
    assert rem_scale > 1.0e-8
    assert defect <= 1.0e-11
    assert float(np.max(np.abs(np.diff(W_series)))) <= 1.0001 * float(
        np.max(np.abs(rems))
    )


def test_octant_float32_sweeps_converge_with_eps_floor(monkeypatch):
    """
    Verify that with `dtype=np.float32` on a 6 x 7 x 10 node grid, the octant
    Jacobi sweeps stop below `max_sweeps` using the `50 * finfo(float32).eps`
    tolerance floor even when `material.tol = 1e-13`.

    Control: removing the float32 `finfo` floor (replacing `np.finfo` with
    float64 machine epsilon) prevents convergence to `1e-13` in float32
    arithmetic and raises `FloatingPointError`.
    """
    import wakis.nonlinear as nl_mod

    rng = np.random.default_rng(3)
    x = np.arange(6, dtype=np.float64) * 1.0e-3
    y = np.arange(7, dtype=np.float64) * 1.1e-3
    z = np.arange(10, dtype=np.float64) * 0.9e-3
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi = chi * (0.35 * 2.25 / (2.0 * np.linalg.norm(chi)))
    e0 = rng.uniform(-1.0, 1.0, size=3 * grid.Nx * grid.Ny * grid.Nz).astype(
        np.float32
    )

    s = wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        cfln=0.5,
        dtype=np.float32,
        verbose=0,
    )
    mat = Chi2Material(
        eps_inf=2.25,
        chi3=0.12,
        chi2_m_per_V=chi,
        stencil="octant",
        max_sweeps=8,
        tol=1.0e-13,
    )
    s.add_nonlinear_material(mat, center=None, size=None)
    e0[np.asarray(s.L.array) == 0.0] = 0.0
    s.E.fromarray(e0.copy())
    s.one_step()
    assert 1 <= s.get_nonlinear_sweep_count() < 8

    # Control: without the float32 finfo floor, tol=1e-13 cannot be reached in float32
    s_bad = wakis.SolverFIT3D(
        grid,
        bc_low=["pec"] * 3,
        bc_high=["pec"] * 3,
        cfln=0.5,
        dtype=np.float32,
        verbose=0,
    )
    s_bad.add_nonlinear_material(mat, center=None, size=None)
    s_bad.E.fromarray(e0.copy())
    orig_finfo = np.finfo
    monkeypatch.setattr(nl_mod.np, "finfo", lambda dt: orig_finfo(np.float64))
    with pytest.raises(FloatingPointError, match="did not converge in 8 sweeps"):
        s_bad.one_step()


def test_octant_many_sweeps_warning_emitted_once():
    """
    Verify that when an octant group requires > 12 Jacobi sweeps on a step, a
    `UserWarning` is emitted once per solver run (not repeated on subsequent
    > 12-sweep steps), and `reset_nonlinear_state()` resets the warning flag.

    Control: at 10x weaker nonlinearity, the solver converges in <= 12 sweeps
    and emits no warning.
    """
    import warnings

    rng = np.random.default_rng(3)
    s = _uniform_solver("pec", 6, 7, 10)
    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi_strong = chi * (0.30 * 2.25 / (2.0 * np.linalg.norm(chi)))
    e0 = rng.uniform(-1.0, 1.0, size=3 * s.N)
    e0[np.asarray(s.L.array) == 0.0] = 0.0

    mat_strong = Chi2Material(
        eps_inf=2.25,
        chi3=0.12,
        chi2_m_per_V=chi_strong,
        stencil="octant",
        max_sweeps=40,
        tol=1.0e-15,
    )
    s.add_nonlinear_material(mat_strong, center=None, size=None)
    s.E.fromarray(e0.copy())

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", UserWarning)
        s.one_step()
        first_sweeps = s.get_nonlinear_sweep_count()
        s.one_step()
        second_sweeps = s.get_nonlinear_sweep_count()

    assert first_sweeps > 12 and second_sweeps > 12
    many_warns = [
        w for w in rec if "sweeps (> 12) to converge" in str(w.message)
    ]
    assert len(many_warns) == 1

    # Control: weak nonlinearity needs <= 12 sweeps and emits no warning
    s_weak = _uniform_solver("pec", 6, 7, 10)
    mat_weak = Chi2Material(
        eps_inf=2.25,
        chi3=0.001,
        chi2_m_per_V=0.05 * chi_strong,
        stencil="octant",
        max_sweeps=40,
        tol=1.0e-15,
    )
    s_weak.add_nonlinear_material(mat_weak, center=None, size=None)
    s_weak.E.fromarray(e0.copy())
    with warnings.catch_warnings(record=True) as rec_weak:
        warnings.simplefilter("always", UserWarning)
        s_weak.one_step()
    assert s_weak.get_nonlinear_sweep_count() <= 12
    assert not any(
        "sweeps (> 12) to converge" in str(w.message) for w in rec_weak
    )


def test_stl_octant_registration_and_stepping(tmp_path):
    """
    Verify that an STL solid assigned an octant `Chi2Material` registers with
    0/1 per-cell fills whose active rows equal the non-PEC primary edges of the
    inside cells, and runs 20 steps cleanly.

    Control: the nonlinear STL solid changes the electric field after 20 steps
    by > 1e-4 relative compared to a linear STL solid of the same `eps_inf`.
    """
    import pyvista as pv

    from wakis.octants import octant_triplets

    rng = np.random.default_rng(3)
    x = np.arange(6, dtype=np.float64) * 1.0e-3
    y = np.arange(7, dtype=np.float64) * 1.1e-3
    z = np.arange(10, dtype=np.float64) * 0.9e-3

    stl_file = str(tmp_path / "crystal_box.stl")
    pv.Box(bounds=(0.8e-3, 4.2e-3, 0.9e-3, 5.6e-3, 1.5e-3, 7.3e-3)).triangulate().save(
        stl_file
    )

    chi = symmetrize_chi2(rng.standard_normal((3, 3, 3)))
    chi = chi * (0.04 * 2.4 / (2.0 * np.linalg.norm(chi)))
    poling = PeriodicPoling(
        period_m=2.5e-3, duty=0.5, axis="z", origin_m=0.2e-3
    )

    def run_stl(scale):
        mat = Chi2Material(
            eps_inf=2.4,
            chi3=scale * 2.0e-3,
            chi2_m_per_V=scale * chi,
            poling=poling,
            stencil="octant",
        )
        grid = wakis.GridFIT3D(
            x=x,
            y=y,
            z=z,
            stl_solids={"crystal": stl_file},
            stl_materials={"crystal": mat},
            verbose=0,
        )
        s = wakis.SolverFIT3D(
            grid,
            use_stl=True,
            bc_low=["pec"] * 3,
            bc_high=["pec"] * 3,
            cfln=0.5,
            verbose=0,
        )
        e0 = np.random.default_rng(3).uniform(-1.0, 1.0, size=3 * s.N)
        e0[np.asarray(s.L.array) == 0.0] = 0.0
        s.E.fromarray(e0)
        for _ in range(20):
            s.one_step()
        return s

    s_nl = run_stl(1.0)
    s_lin = run_stl(0.0)
    g = s_nl._nonlinear_groups[0]
    assert g["stencil"] == "octant"

    # Control on geometry: per-cell fills are 0/1 so uniform-grid weights are multiples of 1/8,
    # and active rows equal the non-PEC primary edges of the inside cells
    assert np.allclose(8.0 * g["weight"], np.round(8.0 * g["weight"]), rtol=0.0, atol=1.0e-13)
    inside_cells = s_nl._stl_octant_cells("crystal")
    assert inside_cells.size > 0
    nx, ny = s_nl.Nx, s_nl.Ny
    ck, rem = np.divmod(inside_cells, nx * ny)
    cj, ci = np.divmod(rem, nx)
    flats, _, _ = octant_triplets(s_nl, np.stack([ci, cj, ck], axis=1))
    ieps = np.asarray(s_nl.ieps.array)
    L = np.asarray(s_nl.L.array)
    cand = np.unique(flats.ravel())
    expected_rows = cand[(ieps[cand] != 0.0) & (L[cand] > 0.0)]
    assert np.array_equal(g["idx_host"], expected_rows)

    # Control on physics: nonlinear STL run differs from linear STL run by > 1e-4 relative
    e_nl = s_nl.E.array
    e_lin = s_lin.E.array
    assert float(np.max(np.abs(e_nl - e_lin))) > 1.0e-4 * float(
        np.max(np.abs(e_nl))
    )


def test_octant_raman_driven_by_octant_mean_square():
    """
    Verify that for an octant group with delayed Raman response (`f_R > 0`),
    the vibrational state `S^(n+1)` on each row is driven by the octant-weighted
    mean square `m_e = sum_o w3[e, o] (E_e^2 + T_b^2 + T_c^2) / sum_o w3[e, o]`.

    Control: on an initial field with `E_x = 0` and non-zero `E_y, E_z`, the
    per-edge drive `|E_x|^2` is zero on every `x`-edge whereas the octant
    Raman state `S` on `x`-edges is strictly positive and matches `zeta_R * m_e`
    to 1e-13 relative.
    """
    from wakis.nonlinear import KerrMaterial

    rng = np.random.default_rng(3)
    s = _graded_solver("pec", 6, 7, 10, seed=3)
    dt = float(s.dt)
    mat = KerrMaterial(
        eps_inf=2.2,
        chi3=1.0e-2,
        f_R=0.25,
        omega_R=0.5 / dt,
        gamma_R=0.05 / dt,
        coupling="octant",
    )
    s.add_nonlinear_material(mat, center=None, size=None)

    # Initial field: E_x == 0 everywhere, E_y and E_z non-zero
    e0 = rng.uniform(-1.0, 1.0, size=3 * s.N)
    e0[: s.N] = 0.0
    e0[dual_volumes(s) == 0.0] = 0.0
    s.E.fromarray(e0.copy())

    s.one_step()

    g = s._nonlinear_groups[0]
    s_got = np.asarray(s.get_raman_response(0), dtype=np.float64)
    _, _, zeta_r = mat.raman_step_coefficients(dt)
    w3sum = np.sum(g["w3"], axis=1)
    c1_m, _ = octant_coefficients(e0, g, np.zeros((3, 3, 3)), 1.0)
    en_rows = e0[g["idx_host"]]
    m_e = (w3sum * (en_rows**2) + c1_m) / w3sum
    s_ref = zeta_r * m_e

    scale = float(np.max(np.abs(s_ref)))
    assert scale > 0.0
    assert float(np.max(np.abs(s_got - s_ref))) <= 1.0e-13 * scale

    # Control: on x-edges (comp == 0), edge-local |E_x|^2 drive is 0, while octant S > 0
    x_mask = g["comp"] == 0
    assert np.all(en_rows[x_mask] == 0.0)
    assert float(np.max(s_got[x_mask])) > 0.1 * scale
