# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
LOCKED acceptance tests for chi(2) milestone C-M2b (``notes/specs/chi2_spec.md``
sections 3.3, 4.2, 4.3, 7, 8 and the C-M2b item list of 9.3), plus the CPML
taper decided after C-M3 (T12 deviation).

Written by the coordinator; the coding agents must not edit this file.

Items covered:

1. Per-cell fill ``f_c`` and poling ``s_c`` -> ``w2``, ``w3``, ``w_e``
   (``s_c f_c`` is the integral of the poling sign over the part of the cell
   inside the material, divided by ``V_c``).
2. ``wakis.chi2_octant.octant_coefficients`` / ``octant_displacement``.
3. Octant sweeps with D-accumulation and the structure shortcut.
4. ``restrict`` with octant clipping; Kerr ``coupling='octant'``; ``eps_inf``
   as a 3-vector; prescribed bias; MPI (deviation X1) and CuPy for octant groups.
5. Rows T2, T7a-c, T8a-c, T9b, T10a, T11, T15 of section 8.
6. CPML taper: the hard clip (``cpml_taper_cells=0``) reproduces the C-M3
   measurement R(2w) = 1.69e-2; the default raised-cosine taper profile.

Thresholds are copied from the spec rows (section 8):

* T2: ``1e-11 * eps max|E* - E0|``.
* T7a: ``1e-11 W`` per step. T7b: order in [1.8, 2.3]; drift < 0.2 x fluctuation.
* T7c: 1e-12 relative after 50 steps. T8a: 1e-12 after 100 steps. T8b: 1e-9.
* T8c: 1 % of ``A2z(0)``. T9b: 1e-9 on the optical field. T10a: 1e-12.
* T11: THG < 1e-3 of the linear-polarisation value; ratio 2/3 within 1 %.
* T13 (octant): 1e-12 relative after 200 steps, same sweep counts.

The reference octant quadrature used here (``_RefOctants``) is written from
the cell-corner definition of spec 3.1 and node coordinates; it does not use
``wakis.octants`` or ``wakis.chi2_octant``, so a shifted or mis-weighted table in
the production code fails these tests. Nonlinear coefficients are scaled up for
test economy and set from the dimensionless ``delta = 2 ||chi2|| E / eps_r``.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.constants import epsilon_0, mu_0

import wakis
import wakis.chi2_octant as chi2_octant
from wakis.chi2 import Chi2Material, PeriodicPoling
from wakis.chi2_octant import octant_displacement
from wakis.dispersive import DispersiveMaterial, Lorentz
from wakis.nonlinear import DEFAULT_CPML_TAPER_CELLS, KerrMaterial, NonlinearModule
from wakis.sources import CurrentSource, GaussianSource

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

BIREF_TEXT = (
    "Birefringent eps_inf needs the crystal axes on the grid axes (rotation must be a signed "
    "permutation); rotated linear birefringence requires the merged tensor solve (planned)."
)
NONCONV_RE = (
    r"chi2/chi3 octant sweeps did not converge in 1 sweeps \(last relative change [^)]+\); "
    r"nonlinear strength delta = \S+ is too large\."
)


@pytest.fixture
def gpu_only(use_gpu):
    if not use_gpu:
        pytest.skip("GPU only (pytest --gpu)")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _octant_group(s):
    groups = [g for g in s._nonlinear_groups if g.get("stencil") == "octant"]
    assert len(groups) >= 1
    return groups[0]


# ===========================================================================
# Tensors
# ===========================================================================

_PERMS = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def _sym(t):
    return sum(np.transpose(t, p) for p in _PERMS) / 6.0


def _random_chi2(rng, frob):
    t = _sym(rng.standard_normal((3, 3, 3)))
    return t * (frob / np.sqrt(np.sum(t**2)))


def _one_tensor(entries):
    """Fully symmetric tensor from {(i, j, k): value} (every permutation set)."""
    t = np.zeros((3, 3, 3))
    for (i, j, k), v in entries.items():
        for p in _PERMS:
            idx = (i, j, k)
            t[idx[p[0]], idx[p[1]], idx[p[2]]] = v
    return t


def _permute_tensor(chi, perm):
    out = np.zeros_like(chi)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                out[perm[i], perm[j], perm[k]] = chi[i, j, k]
    return out


# ===========================================================================
# Periodic boxes and the reference octant quadrature
# ===========================================================================


def _periodic_solver(monkeypatch, cells, h, eps_bg, cfln=0.5, composer="registry", dt=None):
    """Uniform periodic box of `cells` = (nx, ny, nz) cells with spacings `h` = (dx, dy, dz) [m]."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    nx, ny, nz = cells
    dx, dy, dz = h
    grid = wakis.GridFIT3D(0.0, nx * dx, 0.0, ny * dy, 0.0, nz * dz, nx + 1, ny + 1, nz + 1,
                           verbose=0)
    kw = {"dt": dt} if dt is not None else {"cfln": cfln}
    return wakis.SolverFIT3D(grid, bc_low=["periodic"] * 3, bc_high=["periodic"] * 3,
                             bg=[eps_bg, 1.0, 0.0], verbose=0, **kw)


def _nodes(s):
    return (np.asarray(s.grid.x, float), np.asarray(s.grid.y, float),
            np.asarray(s.grid.z, float))


def _distinct_mask(s):
    """Flat (3N,) mask of the independent samples of a periodic box (copies and zero-length slots out)."""
    m = np.ones((s.Nx, s.Ny, s.Nz), dtype=bool)
    m[-1, :, :] = False
    m[:, -1, :] = False
    m[:, :, -1] = False
    return np.concatenate([m.ravel(order="F")] * 3)


def _edge_sample_positions(s):
    """Sample coordinates [m] of the E edges, shape (3, Nx, Ny, Nz) per axis; NaN on zero-length slots."""
    x, y, z = _nodes(s)
    nodes = (x, y, z)
    out = []
    for a in range(3):
        axes = []
        for d in range(3):
            if d == a:
                mid = np.concatenate([0.5 * (nodes[d][:-1] + nodes[d][1:]), [np.nan]])
                axes.append(mid)
            else:
                axes.append(nodes[d])
        out.append(np.meshgrid(*axes, indexing="ij"))
    return out


def _smooth_field(s, rng, amp, modes=4):
    """Random smooth periodic field (sum of low Fourier modes per component), flat (3N,)."""
    x, y, z = _nodes(s)
    L = (x[-1] - x[0], y[-1] - y[0], z[-1] - z[0])
    pos = _edge_sample_positions(s)
    parts = []
    for a in range(3):
        X, Y, Z = pos[a]
        f = np.zeros_like(X)
        for _ in range(modes):
            m = rng.integers(0, 3, size=3)
            ph = rng.uniform(0.0, 2.0 * np.pi)
            f = f + rng.uniform(-1.0, 1.0) * np.cos(
                2.0 * np.pi * (m[0] * X / L[0] + m[1] * Y / L[1] + m[2] * Z / L[2]) + ph)
        f = np.where(np.isnan(f), 0.0, f)
        parts.append(f.ravel(order="F"))
    E = np.concatenate(parts)
    return amp * E / np.max(np.abs(E))


def _box_fill(s, center, size):
    """Exact overlap fraction of every primary cell with a box, shape (nx-1, ny-1, nz-1)."""
    fr = []
    for d, nd in enumerate(_nodes(s)):
        lo, hi = center[d] - 0.5 * size[d], center[d] + 0.5 * size[d]
        a, b = nd[:-1], nd[1:]
        fr.append(np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0.0, None) / (b - a))
    return fr[0][:, None, None] * fr[1][None, :, None] * fr[2][None, None, :]


def _square_wave_integral(a, b, period, duty, origin):
    """Integral of the +-1 poling square wave (+1 on [origin, origin + duty * period) mod period) over [a, b]."""

    def prim(zz):
        u = zz - origin
        n = np.floor(u / period)
        r = u - n * period
        g = np.where(r < duty * period, r, 2.0 * duty * period - r)
        return n * period * (2.0 * duty - 1.0) + g

    return prim(b) - prim(a)


def _box_fill_poled_z(s, center, size, period, duty, origin):
    """(f_c, s_c f_c) of a box poled along z by a square wave: s_c f_c = (1/V_c) * integral of s over cell & box."""
    f = _box_fill(s, center, size)
    z = _nodes(s)[2]
    lo, hi = center[2] - 0.5 * size[2], center[2] + 0.5 * size[2]
    a = np.maximum(z[:-1], lo)
    b = np.minimum(z[1:], hi)
    ok = b > a
    mean = np.zeros(z.size - 1)
    mean[ok] = _square_wave_integral(a[ok], b[ok], period, duty, origin) / (b[ok] - a[ok])
    return f, f * mean[None, None, :]


class _RefOctants:
    """
    Reference octant quadrature of a uniform periodic box (spec 2.1, 3.1).

    Every primary cell (ci, cj, ck) has 8 corners (al, be, ga); the triplet of a
    corner is x edge (ci, cj+be, ck+ga), y edge (ci+al, cj, ck+ga), z edge
    (ci+al, cj+be, ck), indices wrapped modulo the number of cells. Volume
    v = f_c V_c / 8, sign weight sf = s_c f_c V_c / 8. W_e = V_c (uniform box).
    """

    def __init__(self, s, f_cell, sf_cell):
        nx, ny, nz = s.Nx, s.Ny, s.Nz
        n_all = s.N
        cx, cy, cz = nx - 1, ny - 1, nz - 1
        x, y, z = _nodes(s)
        self.V = (x[1] - x[0]) * (y[1] - y[0]) * (z[1] - z[0])
        ci, cj, ck = (a.ravel() for a in np.meshgrid(np.arange(cx), np.arange(cy), np.arange(cz),
                                                     indexing="ij"))
        f = f_cell[ci, cj, ck]
        sf = sf_cell[ci, cj, ck]
        idx, v, w2 = [], [], []
        for al, be, ga in np.ndindex(2, 2, 2):
            jy, kz, ix = (cj + be) % cy, (ck + ga) % cz, (ci + al) % cx
            ex = ci + nx * jy + nx * ny * kz
            ey = n_all + ix + nx * cj + nx * ny * kz
            ez = 2 * n_all + ix + nx * jy + nx * ny * ck
            idx.append(np.stack([ex, ey, ez], axis=1))
            v.append(f * self.V / 8.0)
            w2.append(sf * self.V / 8.0)
        self.idx = np.concatenate(idx)
        self.v = np.concatenate(v)
        self.vs = np.concatenate(w2)
        self.n = 3 * n_all
        self.f_cell, self.sf_cell = f_cell, sf_cell

    def weight(self):
        """Linear weight w_e = sum over octants of v / W_e, flat (3N,)."""
        w = np.zeros(self.n)
        for a in range(3):
            np.add.at(w, self.idx[:, a], self.v)
        return w / self.V

    def energy(self, E, chi, chi3):
        """eps0 * sum_q [ (2/3) vs chi(T,T,T) + (3/4) v chi3 |T|^4 ] [J]."""
        T = E[self.idx]
        c3 = np.einsum("ijk,qi,qj,qk->q", chi, T, T, T)
        t2 = np.sum(T * T, axis=1)
        return epsilon_0 * (2.0 / 3.0 * np.sum(self.vs * c3) + 0.75 * chi3 * np.sum(self.v * t2**2))

    def remainder(self, E0, E1, chi, chi3):
        """eps0 * sum_q [ (1/6) vs chi(dT,dT,dT) + (1/2) v chi3 (Tbar . dT) |dT|^2 ] [J] (spec 2.4)."""
        T0, T1 = E0[self.idx], E1[self.idx]
        dT, Tb = T1 - T0, 0.5 * (T1 + T0)
        c3 = np.einsum("ijk,qi,qj,qk->q", chi, dT, dT, dT)
        q4 = np.sum(Tb * dT, axis=1) * np.sum(dT * dT, axis=1)
        return epsilon_0 * (np.sum(self.vs * c3) / 6.0 + 0.5 * chi3 * np.sum(self.v * q4))

    def displacement(self, E, chi, chi3):
        """N^_e = (1/W_e) sum_{q contains e} [ vs chi_ajk T_j T_k + v chi3 |T|^2 T_a ], flat (3N,)."""
        T = E[self.idx]
        g2 = np.einsum("ajk,qj,qk->qa", chi, T, T)
        t2 = np.sum(T * T, axis=1)
        out = np.zeros(self.n)
        for a in range(3):
            np.add.at(out, self.idx[:, a], self.vs * g2[:, a] + self.v * chi3 * t2 * T[:, a])
        return out / self.V


def _total_energy(s, ref, E, H_minus, H_plus, eps_e, chi, chi3, mask):
    """W^n of spec 2.4 on the independent samples of a uniform periodic box (mu_r = 1)."""
    w_m = 0.5 * mu_0 * ref.V * float(np.sum((H_plus * H_minus)[mask]))
    w_e = 0.5 * epsilon_0 * ref.V * float(np.sum((eps_e * E * E)[mask]))
    return w_m + w_e + ref.energy(E, chi, chi3)


def _cell_lookup_poling(s, s_cell):
    """Callable poling s(x, y, z) returning the per-cell values `s_cell` (cell-centre evaluation)."""
    x, y, z = _nodes(s)

    def fn(xm, ym, zm):
        i = np.clip(np.floor((np.asarray(xm) - x[0]) / (x[1] - x[0])).astype(int), 0, s_cell.shape[0] - 1)
        j = np.clip(np.floor((np.asarray(ym) - y[0]) / (y[1] - y[0])).astype(int), 0, s_cell.shape[1] - 1)
        k = np.clip(np.floor((np.asarray(zm) - z[0]) / (z[1] - z[0])).astype(int), 0, s_cell.shape[2] - 1)
        return s_cell[i, j, k]

    return fn


# ---------------------------------------------------------------------------
# The two crystal set-ups of T7a (and T2, T15)
# ---------------------------------------------------------------------------

_CELLS = (5, 6, 7)
_H = (1.0e-3, 1.1e-3, 0.9e-3)
_EPS = 2.25
_E0 = 1.0
_DELTA2 = 0.05  # 2 ||chi2||_F E0 / eps
_DELTA3 = 0.02  # 3 chi3 E0^2 / eps


def _setup(monkeypatch, case, rng, cfln=0.5, composer="registry", chi=None, chi3=None):
    """
    case "full": the crystal fills the periodic box, random per-cell poling s_c in [-1, 1].
    case "box":  a box with fractional fills in x and y (full in z), background eps 1.5,
                 PeriodicPoling along z with walls inside cells.
    Returns solver, reference quadrature, eps_e (flat), chi2, chi3, initial E.
    """
    chi = _random_chi2(rng, _DELTA2 * _EPS / (2.0 * _E0)) if chi is None else chi
    chi3 = _DELTA3 * _EPS / (3.0 * _E0**2) if chi3 is None else chi3
    eps_bg = _EPS if case == "full" else 1.5
    s = _periodic_solver(monkeypatch, _CELLS, _H, eps_bg, cfln=cfln, composer=composer)
    if case == "full":
        s_cell = rng.uniform(-1.0, 1.0, size=_CELLS)
        mat = Chi2Material(eps_inf=_EPS, chi3=chi3, chi2_m_per_V=chi, stencil="octant",
                           poling=_cell_lookup_poling(s, s_cell))
        s.add_nonlinear_material(mat, center=None, size=None)
        f = np.ones(_CELLS)
        sf = s_cell
    else:
        x, y, z = _nodes(s)
        center = (0.47 * x[-1], 0.53 * y[-1], 0.5 * z[-1])
        size = (0.61 * x[-1], 0.57 * y[-1], z[-1])
        period, duty, origin = 2.3 * _H[2], 0.4, 0.37 * _H[2]
        mat = Chi2Material(eps_inf=_EPS, chi3=chi3, chi2_m_per_V=chi, stencil="octant",
                           poling=PeriodicPoling(period_m=period, duty=duty, axis="z",
                                                 origin_m=origin))
        s.add_nonlinear_material(mat, center=center, size=size)
        f, sf = _box_fill_poled_z(s, center, size, period, duty, origin)
    ref = _RefOctants(s, f, sf)
    w = ref.weight()
    eps_e = (1.0 - w) * eps_bg + w * _EPS
    E0 = _smooth_field(s, rng, _E0)
    s.E.fromarray(E0.copy())
    return s, ref, eps_e, chi, chi3, E0


def _run_energy(s, n_steps):
    """Run `n_steps` steps; return E^n and H^{n-1/2} for n = 0..n_steps (H^{n+1/2} is entry n+1)."""
    Es = [np.array(_host(s.E.toarray()), copy=True)]
    Hs = [np.array(_host(s.H.toarray()), copy=True)]  # H^{-1/2}
    for _ in range(n_steps):
        s.one_step()
        Es.append(np.array(_host(s.E.toarray()), copy=True))
        Hs.append(np.array(_host(s.H.toarray()), copy=True))  # H^{n+1/2} after step n -> n+1
    return Es, Hs


def _energy_series(s, ref, eps_e, chi, chi3, Es, Hs):
    """W^n for n = 0..len(Es)-2 (needs H^{n-1/2} = Hs[n] and H^{n+1/2} = Hs[n+1])."""
    mask = _distinct_mask(s)
    return np.array([_total_energy(s, ref, Es[n], Hs[n], Hs[n + 1], eps_e, chi, chi3, mask)
                     for n in range(len(Es) - 1)])


def _identity_defect(s, ref, eps_e, chi, chi3, Es, Hs):
    """max_n |(W^{n+1} - W^n) - remainder_n| / W^0 and the remainders' scale."""
    W = _energy_series(s, ref, eps_e, chi, chi3, Es, Hs)
    rem = np.array([ref.remainder(Es[n], Es[n + 1], chi, chi3) for n in range(len(W) - 1)])
    d = np.diff(W) - rem
    return float(np.max(np.abs(d)) / W[0]), float(np.max(np.abs(rem)) / W[0]), W


# ===========================================================================
# Item 1 + 2: fill, poling, weights and the coefficient kernel
# ===========================================================================


@serial_only
@pytest.mark.parametrize("case", ["full", "box"])
def test_cell_fill_poling_weights_and_displacement_kernel(monkeypatch, case):
    """
    The registered octant group of a crystal (random per-cell poling, or a box
    with fractional fills and a PeriodicPoling with walls inside cells) has:
    `weight` = sum over its octants of f_c V_c / (8 W_e) (reference quadrature),
    `eps_e` = (1 - w_e) eps_bg + w_e eps_inf, and `octant_displacement` on a random
    field equals the reference N^ (spec 2.1) within 1e-12 of its max, for chi2 + Kerr.
    Control: the reference with the poling dropped (s_c = 1) differs by more
    than 1e-3 of the max (the test can see the poling).
    """
    rng = np.random.default_rng(3)
    s, ref, eps_e, chi, chi3, E0 = _setup(monkeypatch, case, rng)
    g = _octant_group(s)
    rows = np.asarray(_host(g["idx_host"]), dtype=np.int64)
    w_ref = ref.weight()
    assert np.all(w_ref[rows] > 0.0)
    assert np.allclose(_host(g["weight"]), w_ref[rows], rtol=0.0, atol=1e-13)
    assert np.allclose(_host(g["eps_e"]), eps_e[rows], rtol=0.0, atol=1e-12)
    # every edge of a filled cell is a row; no other edge is
    assert np.array_equal(np.sort(rows), np.flatnonzero(w_ref > 0.0))

    E = _smooth_field(s, rng, _E0)
    n_prod = _host(octant_displacement(E, g, g["chi2_grid"], chi3))
    n_ref = ref.displacement(E, chi, chi3)[rows]
    scale = float(np.max(np.abs(n_ref)))
    assert scale > 0.0
    assert float(np.max(np.abs(n_prod - n_ref))) <= 1e-12 * scale
    unpoled = _RefOctants(s, ref.f_cell, ref.f_cell).displacement(E, chi, chi3)[rows]
    assert float(np.max(np.abs(unpoled - n_ref))) > 1e-3 * scale


# ===========================================================================
# T2: constitutive identity per step (octant)
# ===========================================================================


def _t2_residual(monkeypatch, mutate=None):
    rng = np.random.default_rng(3)
    s, ref, eps_e, chi, chi3, E0 = _setup(monkeypatch, "box", rng)
    if mutate is not None:
        mutate(_octant_group(s))
    for _ in range(5):
        s.one_step()
    lin = _periodic_solver(monkeypatch, _CELLS, _H, 1.5, dt=float(s.dt))
    lin.E.fromarray(np.array(_host(s.E.toarray()), copy=True))
    lin.H.fromarray(np.array(_host(s.H.toarray()), copy=True))
    e0 = np.array(_host(s.E.toarray()), copy=True)
    s.one_step()
    lin.one_step()
    e1 = np.array(_host(s.E.toarray()), copy=True)
    es = np.array(_host(lin.E.toarray()), copy=True)
    mask = _distinct_mask(s)
    eps_s = 1.5
    lhs = eps_e * (e1 - e0) + ref.displacement(e1, chi, chi3) - ref.displacement(e0, chi, chi3)
    rhs = eps_s * (es - e0)
    res = float(np.max(np.abs((lhs - rhs)[mask])))
    scale = eps_s * float(np.max(np.abs((es - e0)[mask])))
    return res, scale


@serial_only
def test_t2_octant_constitutive_identity(monkeypatch):
    """
    T2 (octant): eps_e (E1 - E0) + N^(E1) - N^(E0) = eps_s (E* - E0) on every
    independent edge after a step, with E* from a twin linear solver started from
    the same (E, H) and N^ from the reference quadrature: residual <= 1e-11 *
    eps max|E* - E0|. Control (T15 "d as chi2"): the registered group's
    `chi2_grid` doubled makes the residual > 1e-3 of the scale.
    """
    res, scale = _t2_residual(monkeypatch)
    assert scale > 0.0
    assert res <= 1e-11 * scale

    def double(g):
        g["chi2_grid"] = 2.0 * np.asarray(g["chi2_grid"])

    res_bad, scale_bad = _t2_residual(monkeypatch, double)
    assert res_bad > 1e-3 * scale_bad


# ===========================================================================
# T7a: energy-defect identity, T15 mutants
# ===========================================================================


@serial_only
@pytest.mark.parametrize("case", ["full", "box"])
def test_t7a_energy_defect_identity(monkeypatch, case):
    """
    T7a: periodic 5 x 6 x 7 box, random smooth field, random symmetric chi2
    (delta = 0.05) and Kerr, 200 steps: W^{n+1} - W^n equals the cubic/quartic
    remainder of spec 2.4 within 1e-11 W per step, W from this test's own
    quadrature. Controls: the remainder itself is far above the gate (> 1e-8 W),
    and with chi2 = chi3 = 0 the plain leapfrog energy is constant to 1e-12.
    """
    rng = np.random.default_rng(3)
    s, ref, eps_e, chi, chi3, _ = _setup(monkeypatch, case, rng)
    Es, Hs = _run_energy(s, 200)
    defect, rem, W = _identity_defect(s, ref, eps_e, chi, chi3, Es, Hs)
    assert rem > 1e-8
    assert defect <= 1e-11

    rng = np.random.default_rng(3)
    s0, ref0, eps0_e, _, _, _ = _setup(monkeypatch, case, rng, chi=np.zeros((3, 3, 3)), chi3=0.0)
    Es0, Hs0 = _run_energy(s0, 200)
    W0 = _energy_series(s0, ref0, eps0_e, np.zeros((3, 3, 3)), 0.0, Es0, Hs0)
    assert float(np.max(np.abs(W0 - W0[0]))) <= 1e-12 * W0[0]


def _flip_one(g):
    t = np.array(_host(g["chi2_grid"]), copy=True)
    t[0, 0, 1] = -t[0, 0, 1]
    g["chi2_grid"] = t


def _drop_cross(g):
    t = np.array(_host(g["chi2_grid"]), copy=True)
    t[0, 1, 2] = 0.0
    g["chi2_grid"] = t


def _roll_nb(g):
    g["nb_b"] = np.roll(g["nb_b"], 1, axis=0)


@serial_only
@pytest.mark.parametrize("mutant", [_flip_one, _drop_cross, _roll_nb], ids=["flip", "drop", "roll"])
def test_t15_mutants_break_t7a(monkeypatch, mutant):
    """
    T15: mutants built by editing the registered group fail T7a by a wide margin
    (defect > 1e-9 W, 100 x the gate): one chi2 element sign-flipped (Kleinman
    broken), one cross element zeroed, the b-neighbour table rolled by one row.
    """
    rng = np.random.default_rng(3)
    s, ref, eps_e, chi, chi3, _ = _setup(monkeypatch, "full", rng)
    mutant(_octant_group(s))
    Es, Hs = _run_energy(s, 60)
    defect, _, _ = _identity_defect(s, ref, eps_e, chi, chi3, Es, Hs)
    assert defect > 1e-9


# ===========================================================================
# T7b: bounded energy, second order
# ===========================================================================


@serial_only
def test_t7b_energy_bounded_second_order(monkeypatch):
    """
    T7b: max|W - W0| / W0 over a fixed time at cfln 0.5, 0.25, 0.125; observed
    order on the two finest in [1.8, 2.3]. No secular drift over 32x the time at
    cfln 0.5: max|W - W0| over the second half of the run is at most 1.2 x its
    value over the first half (a linear drift from W0 gives 2; a bounded
    oscillation about 1). The spec's "last-quarter mean minus first-quarter mean
    < 0.2 x fluctuation" was replaced because the random multi-mode field of this
    box has a slow energy-exchange oscillation (period of thousands of steps)
    whose quarter means differ by up to 0.3 of its amplitude without any drift.
    """
    errs = []
    for k, cfln in enumerate((0.5, 0.25, 0.125)):
        rng = np.random.default_rng(3)
        s, ref, eps_e, chi, chi3, _ = _setup(monkeypatch, "full", rng, cfln=cfln)
        Es, Hs = _run_energy(s, 200 * 2**k)
        W = _energy_series(s, ref, eps_e, chi, chi3, Es, Hs)
        errs.append(float(np.max(np.abs(W - W[0])) / W[0]))
    order = np.log2(errs[1] / errs[2])
    assert errs[2] > 0.0
    assert 1.8 <= order <= 2.3, f"errors {errs}, order {order:.3f}"

    rng = np.random.default_rng(3)
    s, ref, eps_e, chi, chi3, _ = _setup(monkeypatch, "full", rng, cfln=0.5)
    Es, Hs = _run_energy(s, 6400)
    dW = np.abs(_energy_series(s, ref, eps_e, chi, chi3, Es, Hs) - _energy_series(
        s, ref, eps_e, chi, chi3, Es[:2], Hs[:2])[0])
    half = dW.size // 2
    assert float(np.max(dW[half:])) <= 1.2 * float(np.max(dW[:half]))


# ===========================================================================
# T7c: one-tap limit and the structure shortcut
# ===========================================================================


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@serial_only
def test_t7c_one_tap_octant_equals_edge(monkeypatch):
    """
    T7c: chi2_zzz only, the crystal fills the periodic box: the octant path equals
    the per-edge path (stencil='edge') within 1e-12 relative after 50 steps.
    Control: the nonlinear term changes the field by more than 1e-6 relative.
    """
    chi = np.zeros((3, 3, 3))
    chi[2, 2, 2] = _DELTA2 * _EPS / (2.0 * _E0)
    out = {}
    for stencil in ("octant", "edge", "linear"):
        s = _periodic_solver(monkeypatch, _CELLS, _H, _EPS)
        c = np.zeros((3, 3, 3)) if stencil == "linear" else chi
        st = "edge" if stencil == "linear" else stencil
        s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi2_m_per_V=c, stencil=st),
                                 center=None, size=None)
        s.E.fromarray(_smooth_field(s, np.random.default_rng(3), _E0))
        for _ in range(50):
            s.one_step()
        out[stencil] = np.array(_host(s.E.toarray()))
    assert _rel(out["linear"], out["edge"]) > 1e-6
    assert _rel(out["octant"], out["edge"]) <= 1e-12


@serial_only
def test_t7c_structure_shortcut_equals_sweeps(monkeypatch):
    """
    T7c / spec 4.2: the structure shortcut (chi2_aaa only, no Kerr, no bias)
    takes its weights from the per-cell data and equals the full octant sweeps
    within 1e-12 relative after 50 steps on a poled, partially filled box
    (`wakis.chi2_octant.STRUCTURE_SHORTCUT = False` forces the sweeps). The
    shortcut reports 0 sweeps per step, the sweeps at least 1.
    """
    chi = np.zeros((3, 3, 3))
    chi[0, 0, 0], chi[1, 1, 1], chi[2, 2, 2] = 0.4, -0.7, 1.0
    chi *= _DELTA2 * _EPS / (2.0 * _E0 * np.sqrt(np.sum(chi**2)))
    out, sweeps = {}, {}
    for shortcut in (True, False):
        monkeypatch.setattr(chi2_octant, "STRUCTURE_SHORTCUT", shortcut)
        s = _periodic_solver(monkeypatch, _CELLS, _H, 1.5)
        x, y, z = _nodes(s)
        mat = Chi2Material(eps_inf=_EPS, chi2_m_per_V=chi, stencil="octant",
                           poling=PeriodicPoling(period_m=2.3 * _H[2], duty=0.4, axis="z",
                                                 origin_m=0.37 * _H[2]))
        s.add_nonlinear_material(mat, center=(0.47 * x[-1], 0.53 * y[-1], 0.5 * z[-1]),
                                 size=(0.61 * x[-1], 0.57 * y[-1], z[-1]))
        s.E.fromarray(_smooth_field(s, np.random.default_rng(3), _E0))
        counts = []
        for _ in range(50):
            s.one_step()
            counts.append(int(s.get_nonlinear_sweep_count()))
        out[shortcut] = np.array(_host(s.E.toarray()))
        sweeps[shortcut] = counts
    assert max(sweeps[True]) == 0
    assert min(sweeps[False]) >= 1
    assert _rel(out[True], out[False]) <= 1e-12


# ===========================================================================
# T8a: grid-permutation invariance
# ===========================================================================


@serial_only
def test_t8a_grid_permutation_invariance(monkeypatch):
    """
    T8a: cubic cells, (5, 6, 7) cells vs the cyclically permuted grid (new axes
    (x', y', z') = (z, x, y)), with the tensor, the per-cell poling and the field
    permuted the same way: equal within 1e-12 relative after 100 steps.
    Control: the unpermuted tensor on the permuted grid differs by > 1e-6.
    """
    h = 1.0e-3
    rng = np.random.default_rng(3)
    chi = _random_chi2(rng, _DELTA2 * _EPS / (2.0 * _E0))
    chi3 = _DELTA3 * _EPS / (3.0 * _E0**2)
    s_cell = rng.uniform(-1.0, 1.0, size=(5, 6, 7))
    perm = (1, 2, 0)  # component a -> (a + 1) % 3

    s = _periodic_solver(monkeypatch, (5, 6, 7), (h, h, h), _EPS)
    dt = float(s.dt)
    s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi3=chi3, chi2_m_per_V=chi,
                                          stencil="octant", poling=_cell_lookup_poling(s, s_cell)),
                             center=None, size=None)
    E0 = _smooth_field(s, rng, _E0)

    def permute_field(flat, shape):
        comps = [flat[a * s.N:(a + 1) * s.N].reshape(shape, order="F") for a in range(3)]
        out = [None] * 3
        for a in range(3):
            out[perm[a]] = np.transpose(comps[a], (2, 0, 1)).ravel(order="F")
        return np.concatenate(out)

    shape = (s.Nx, s.Ny, s.Nz)
    results = {}
    for name, tensor in (("perm", _permute_tensor(chi, perm)), ("bad", chi)):
        sp = _periodic_solver(monkeypatch, (7, 5, 6), (h, h, h), _EPS, dt=dt)
        sp.add_nonlinear_material(
            Chi2Material(eps_inf=_EPS, chi3=chi3, chi2_m_per_V=tensor, stencil="octant",
                         poling=_cell_lookup_poling(sp, np.transpose(s_cell, (2, 0, 1)))),
            center=None, size=None)
        sp.E.fromarray(permute_field(E0, shape))
        for _ in range(100):
            sp.one_step()
        results[name] = np.array(_host(sp.E.toarray()))
    s.E.fromarray(E0)
    for _ in range(100):
        s.one_step()
    ref = permute_field(np.array(_host(s.E.toarray())), shape)
    assert _rel(results["bad"], ref) > 1e-6
    assert _rel(results["perm"], ref) <= 1e-12


# ===========================================================================
# Plane-wave helpers (T8b, T8c, T11)
# ===========================================================================

_F0 = 200.0e12
_SPP = 120  # steps per fundamental period
_CPW1 = 40  # cells per fundamental wavelength in the medium


def _line_solver(monkeypatch, n_cells, axis, composer="registry", n_pml=10):
    """3 x 3 transverse cells (periodic), CPML along `axis` (1 = y, 2 = z), eps = 2.25."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    h = c_light / (_F0 * np.sqrt(_EPS) * _CPW1)
    dt = 1.0 / (_F0 * _SPP)
    n = [3, 3, 3]
    n[axis] = n_cells
    grid = wakis.GridFIT3D(0.0, n[0] * h, 0.0, n[1] * h, 0.0, n[2] * h,
                           n[0] + 1, n[1] + 1, n[2] + 1, verbose=0)
    bc = ["periodic"] * 3
    bc[axis] = "cpml"
    s = wakis.SolverFIT3D(grid, dt=dt, bc_low=list(bc), bc_high=list(bc), n_pml=n_pml,
                          bg=[_EPS, 1.0, 0.0], verbose=0)
    return s, h, dt


def _lockin(series, n0, n_win, harmonic):
    n = np.arange(n0, n0 + n_win)
    return (2.0 / n_win) * np.sum(series[n0:n0 + n_win] * np.exp(-2j * np.pi * harmonic * n / _SPP))


def _drive_line(s, h, axis, k_src, j_vec, n_steps, probes, n_ramp=2 * _SPP):
    """CW current sheet at plane k_src along `axis` with vector amplitude j_vec; record E at probes."""
    dt = float(s.dt)
    rec = {p: np.zeros((n_steps, 3)) for p in probes}
    sl = [slice(0, 3)] * 3
    sl[axis] = k_src
    for n in range(n_steps):
        ramp = 0.5 * (1.0 - np.cos(np.pi * min(n, n_ramp) / n_ramp))
        val = ramp * np.sin(2.0 * np.pi * _F0 * n * dt)
        for c, comp in enumerate("xyz"):
            if j_vec[c] != 0.0:
                s.J[sl[0], sl[1], sl[2], comp] = j_vec[c] * val
        s.one_step()
        for p in probes:
            idx = [1, 1, 1]
            idx[axis] = p
            for c, comp in enumerate("xyz"):
                rec[p][n, c] = float(s.E[idx[0], idx[1], idx[2], comp])
    return rec


def _j_amp(h, e_amp):
    return 2.0 * e_amp / (h * np.sqrt(mu_0 / (epsilon_0 * _EPS)))


# ===========================================================================
# T8b: rotation about the propagation axis
# ===========================================================================


def _rot_z(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0], [0.0, 0.0, 1.0]])


@serial_only
def test_t8b_rotation_about_propagation_axis(monkeypatch):
    """
    T8b: d33-only crystal with its c axis in the transverse plane, plane wave along
    z polarised along c. Rotating the crystal by 37 deg about z (and the source with
    it) gives E . c equal to the unrotated E_x within 1e-9 relative at every z and
    step, and the orthogonal component stays below 1e-9. Control: the rotation
    applied with R^T (crystal at -37 deg, source at +37 deg) changes E . c by more
    than 1e-3 relative.
    """
    chi_c = np.zeros((3, 3, 3))
    chi_c[2, 2, 2] = 0.02 * _EPS / (2.0 * 1.0)
    r1 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # crystal z (c) -> grid x
    n_cells, k_src, n_steps = 70, 25, 500
    runs = {}
    for name, rot, src_deg in (("ref", r1, 0.0), ("rot", _rot_z(37.0) @ r1, 37.0),
                               ("bad", _rot_z(-37.0) @ r1, 37.0)):
        s, h, dt = _line_solver(monkeypatch, n_cells, 2)
        s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi2_m_per_V=chi_c, rotation=rot,
                                              stencil="octant"), center=None, size=None)
        c_dir = _rot_z(src_deg)[:, 0]
        j = _j_amp(h, 1.0) * c_dir
        probes = list(range(12, n_cells - 12, 6))
        rec = _drive_line(s, h, 2, k_src, j, n_steps, probes)
        par = np.stack([rec[p] @ c_dir for p in probes])
        perp_dir = np.cross([0.0, 0.0, 1.0], c_dir)
        perp = np.stack([rec[p] @ perp_dir for p in probes])
        runs[name] = (par, perp)
    ref = runs["ref"][0]
    scale = float(np.max(np.abs(ref)))
    assert scale > 0.0
    assert float(np.max(np.abs(runs["rot"][0] - ref))) <= 1e-9 * scale
    assert float(np.max(np.abs(runs["rot"][1]))) <= 1e-9 * scale
    assert float(np.max(np.abs(runs["bad"][0] - ref))) > 1e-3 * scale


# ===========================================================================
# T8c: d_eff angle scan (3m)
# ===========================================================================


@serial_only
def test_t8c_deff_angle_scan(monkeypatch):
    """
    T8c: 3m crystal (c along z; d33, d31 = d15 by Kleinman, d22 = 0), plane wave
    along y with the fundamental at 0, 35, 70 deg from z in the x-z plane, L << Lc:
    the lock-in harmonic satisfies A2z(th) / A2z(0) = (d33 cos^2 + d31 sin^2) / d33
    and A2x(th) / A2z(0) = 2 d15 sin cos / d33, each within 1 % of |A2z(0)|.
    Control: the harmonic is present (|A2z(0)| > 1e-4 |A1|), and the same
    prediction with the sign of d31 flipped misses by more than 1 %.
    """
    d33, d31 = 1.0, -0.3
    chi = _one_tensor({(2, 2, 2): 2 * d33, (2, 0, 0): 2 * d31, (2, 1, 1): 2 * d31})
    chi *= 0.01 * _EPS / (2.0 * np.sqrt(np.sum(chi**2)))
    n_cells, k_src, k_p = 360, 160, 180
    n_ramp, n0, n_win = 2 * _SPP, 2 * _SPP + 60, 3 * _SPP
    a2 = {}
    a1 = None
    for th in (0.0, 35.0, 70.0):
        s, h, dt = _line_solver(monkeypatch, n_cells, 1)
        s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi2_m_per_V=chi, stencil="octant"),
                                 center=None, size=None)
        t = np.deg2rad(th)
        j = _j_amp(h, 1.0) * np.array([np.sin(t), 0.0, np.cos(t)])
        rec = _drive_line(s, h, 1, k_src, j, n0 + n_win, [k_p], n_ramp=n_ramp)[k_p]
        a2[th] = (_lockin(rec[:, 2], n0, n_win, 2), _lockin(rec[:, 0], n0, n_win, 2))
        if th == 0.0:
            a1 = abs(_lockin(rec[:, 2], n0, n_win, 1))
    ref = a2[0.0][0]
    assert abs(ref) > 1e-4 * a1
    for th in (35.0, 70.0):
        t = np.deg2rad(th)
        pz = (d33 * np.cos(t) ** 2 + d31 * np.sin(t) ** 2) / d33
        px = 2.0 * d31 * np.sin(t) * np.cos(t) / d33
        assert abs(a2[th][0] / ref - pz) <= 1e-2, th
        assert abs(a2[th][1] / ref - px) <= 1e-2, th
        bad = (d33 * np.cos(t) ** 2 - d31 * np.sin(t) ** 2) / d33
        assert abs(a2[th][0] / ref - bad) > 1e-2, th


# ===========================================================================
# T9b: prescribed bias equals a static field in the simulation
# ===========================================================================


@serial_only
def test_t9b_bias_routes_agree(monkeypatch):
    """
    T9b: periodic box, random symmetric chi2 (no Kerr), optical standing-wave field:
    a prescribed uniform static bias E_b (route 2) gives the same optical field as
    E_b added to the initial condition (route 1, optical = E - E_b) within 1e-9
    relative after 100 steps. Control: without the bias the optical field differs
    by more than 1e-4 relative.
    """
    rng = np.random.default_rng(3)
    cells, h = (3, 4, 20), (1.0e-3, 1.1e-3, 0.9e-3)
    chi = _random_chi2(rng, 0.02 * _EPS / (2.0 * _E0))
    e_b = np.array([0.4, -0.3, 0.5])
    out = {}
    for route in ("field", "bias", "none"):
        s = _periodic_solver(monkeypatch, cells, h, _EPS)
        kw = {"bias_field_V_per_m": e_b} if route == "bias" else {}
        s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi2_m_per_V=chi, stencil="octant", **kw),
                                 center=None, size=None)
        E_opt = _smooth_field(s, np.random.default_rng(5), _E0)
        pos = _edge_sample_positions(s)
        static = np.concatenate([np.where(np.isnan(pos[a][a]), 0.0, e_b[a]).ravel(order="F")
                                 for a in range(3)])
        if route == "field":
            s.E.fromarray(E_opt + static)
        else:
            s.E.fromarray(E_opt)
        for _ in range(100):
            s.one_step()
        e = np.array(_host(s.E.toarray()))
        out[route] = e - static if route == "field" else e
    mask = _distinct_mask(s)
    assert _rel(out["none"][mask], out["bias"][mask]) > 1e-4
    assert _rel(out["field"][mask], out["bias"][mask]) <= 1e-9


# ===========================================================================
# T10a: octant form factor
# ===========================================================================


@serial_only
def test_t10a_octant_form_factor(monkeypatch):
    """
    T10a: in-plane field E_x = a cos(kx x + ky y), E_y = b cos(kx x + ky y), E_z = 0 on
    a periodic box with dx != dy, chi2 with only the zxy family: octant_displacement
    gives N_z = 2 chi2_zxy F a b cos^2(kx x_i + ky y_j) on every z edge,
    F = cos(kx dx / 2) cos(ky dy / 2), within 1e-12 of its max (one evaluation), and
    N_x = N_y = 0. Controls: a single-octant mutant (w2 moved to octant 0 alone) and
    a stencil shifted by one row (nb_b rolled) miss by more than 1e-3.
    """
    cells, h = (9, 10, 3), (1.0e-3, 1.3e-3, 1.0e-3)
    chi_v = 0.7
    chi = _one_tensor({(2, 0, 1): chi_v})
    s = _periodic_solver(monkeypatch, cells, h, _EPS)
    s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi2_m_per_V=chi, stencil="octant"),
                             center=None, size=None)
    g = _octant_group(s)
    x, y, _ = _nodes(s)
    kx, ky = 2.0 * np.pi * 2 / (x[-1] - x[0]), 2.0 * np.pi * 3 / (y[-1] - y[0])
    a, b = 0.8, -1.1
    pos = _edge_sample_positions(s)
    ex = a * np.cos(kx * pos[0][0] + ky * pos[0][1])
    ey = b * np.cos(kx * pos[1][0] + ky * pos[1][1])
    E = np.concatenate([np.nan_to_num(ex).ravel(order="F"), np.nan_to_num(ey).ravel(order="F"),
                        np.zeros(s.N)])
    rows = np.asarray(_host(g["idx_host"]), dtype=np.int64)
    mask = _distinct_mask(s)[rows]
    comp = rows // s.N
    flat = rows % s.N
    i, j = flat % s.Nx, (flat // s.Nx) % s.Ny
    F = np.cos(kx * h[0] / 2.0) * np.cos(ky * h[1] / 2.0)
    expect = np.where(comp == 2, 2.0 * chi_v * F * a * b * np.cos(kx * x[i] + ky * y[j]) ** 2, 0.0)

    def err(tables):
        n = _host(octant_displacement(E, tables, g["chi2_grid"], 0.0))
        return float(np.max(np.abs((n - expect)[mask]))) / float(np.max(np.abs(expect)))

    assert err(g) <= 1e-12
    single = dict(g)
    w2 = np.zeros_like(np.asarray(_host(g["w2"])))
    w2[:, 0] = 8.0 * np.asarray(_host(g["w2"]))[:, 0]
    single["w2"] = w2
    assert err(single) > 1e-3
    shifted = dict(g)
    shifted["nb_b"] = np.roll(np.asarray(_host(g["nb_b"])), 1, axis=0)
    assert err(shifted) > 1e-3


# ===========================================================================
# T11: Kerr octant, circular polarisation
# ===========================================================================


@serial_only
def test_t11_kerr_octant_circular_polarisation(monkeypatch):
    """
    T11: isotropic Kerr (delta3 = 0.02), plane wave along z at equal intensity:
    with coupling='octant' circular polarisation (|E|^2 constant) produces THG below
    1e-3 of the linear-polarisation THG, and its SPM phase shift (lock-in phase at w
    against a chi3 = 0 run) is 2/3 of the linear-polarisation shift within 1 %.
    Control: coupling='edge' gives the ratio 1/2 (within 2 %) and a circular THG
    above 0.1 of the linear one (the known limit of the per-edge model).
    Time gating: the window ends before any reflection from either end returns.
    """
    n_cells, k_s, k_p = 500, 230, 310
    n_ramp, n0, n_win = 3 * _SPP, 3 * _SPP + 260, 4 * _SPP
    v = 0.5 / 1.5  # cells per step: c dt = dz / 2 at 40 cells per wavelength in eps 2.25
    assert ((n_cells - 30 - k_s) + (n_cells - 30 - k_p)) / v > n0 + n_win
    assert ((k_s - 30) + (k_p - 30)) / v > n0 + n_win
    chi3 = 0.02 * _EPS / (3.0 * 1.0)

    def run(coupling, pol):
        s, h, dt = _line_solver(monkeypatch, n_cells, 2)
        s.add_nonlinear_material(KerrMaterial(eps_inf=_EPS, chi3=chi3 if coupling else 0.0,
                                              coupling=coupling or "edge"),
                                 center=None, size=None)
        j0 = _j_amp(h, 1.0)
        rec = None
        if pol == "lin":
            rec = _drive_line(s, h, 2, k_s, (j0, 0.0, 0.0), n0 + n_win, [k_p], n_ramp)[k_p]
        else:
            # circular: x ~ sin(wt), y ~ cos(wt) -> drive y with a quarter-period delay
            dt_ = float(s.dt)
            rec = np.zeros((n0 + n_win, 3))
            for n in range(n0 + n_win):
                ramp = 0.5 * (1.0 - np.cos(np.pi * min(n, n_ramp) / n_ramp))
                ph = 2.0 * np.pi * _F0 * n * dt_
                s.J[0:3, 0:3, k_s, "x"] = (j0 / np.sqrt(2.0)) * ramp * np.sin(ph)
                s.J[0:3, 0:3, k_s, "y"] = (j0 / np.sqrt(2.0)) * ramp * np.cos(ph)
                s.one_step()
                rec[n] = [float(s.E[1, 1, k_p, c]) for c in "xyz"]
        return rec[:, 0]

    lin_ref = run(None, "lin")
    ph_ref = np.angle(_lockin(lin_ref, n0, n_win, 1))
    res = {}
    for coupling in ("octant", "edge"):
        out = {}
        for pol in ("lin", "circ"):
            ex = run(coupling, pol)
            dphi = np.angle(_lockin(ex, n0, n_win, 1) * np.exp(-1j * ph_ref))
            thg = abs(_lockin(ex, n0, n_win, 3))
            out[pol] = (dphi, thg)
        res[coupling] = out
    o, e = res["octant"], res["edge"]
    assert abs(o["lin"][0]) > 1e-2
    assert o["circ"][1] < 1e-3 * o["lin"][1]
    assert abs(o["circ"][0] / o["lin"][0] - 2.0 / 3.0) <= 0.01 * (2.0 / 3.0)
    assert abs(e["circ"][0] / e["lin"][0] - 0.5) <= 0.02 * 0.5
    assert e["circ"][1] > 0.1 * e["lin"][1]


# ===========================================================================
# Item 4: restrict with octant clipping
# ===========================================================================


@serial_only
def test_restrict_clips_octants_next_to_foreign_rows(monkeypatch):
    """
    A dispersive box painted after an octant crystal takes some of its rows
    (spec deviation X2): every remaining octant with a non-zero weight references
    only rows of the group (no foreign row, no -1), some octants were clipped, the
    Jacobian of N^ (central differences, exact for a quadratic N^) has zero
    columns for the foreign rows and is W-symmetric on the group rows
    (W_e dN_e/dE_e' = W_e' dN_e'/dE_e) to 1e-12 of its max, and the registry's
    `verify_reads` flags no foreign read by the nonlinear module.
    Control: the same crystal without the dispersive box has non-zero columns on
    those rows.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    h = 1.0e-3

    def build(with_disp):
        grid = wakis.GridFIT3D(0.0, 7 * h, 0.0, 8 * h, 0.0, 9 * h, 8, 9, 10, verbose=0)
        s = wakis.SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.5,
                              bg=[1.5, 1.0, 0.0], verbose=0)
        chi = _random_chi2(np.random.default_rng(3), 0.02 * _EPS / 2.0)
        s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi2_m_per_V=chi, stencil="octant"),
                                 center=(3.4 * h, 4.1 * h, 4.4 * h), size=(4.3 * h, 4.9 * h, 5.2 * h))
        if with_disp:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s.add_dispersive_material(
                    DispersiveMaterial(eps_inf=2.0, poles=[Lorentz(0.5, 2e11, 1e10)]),
                    center=(6.0 * h, 4.0 * h, 4.5 * h), size=(2.2 * h, 3.0 * h, 3.0 * h))
        return s

    s = build(True)
    s0 = build(False)
    g = _octant_group(s)
    g0 = _octant_group(s0)
    rows = np.asarray(_host(g["idx_host"]), dtype=np.int64)
    rows0 = np.asarray(_host(g0["idx_host"]), dtype=np.int64)
    foreign = np.setdiff1d(rows0, rows)
    assert foreign.size > 0
    nb_b, nb_c = np.asarray(_host(g["nb_b"])), np.asarray(_host(g["nb_c"]))
    live = (np.asarray(_host(g["w2"])) != 0.0) | (np.asarray(_host(g["w3"])) != 0.0)
    assert np.all(nb_b[live] >= 0) and np.all(nb_c[live] >= 0)
    assert not np.any(np.isin(nb_b[live], foreign)) and not np.any(np.isin(nb_c[live], foreign))
    live0 = (np.asarray(_host(g0["w2"])) != 0.0) | (np.asarray(_host(g0["w3"])) != 0.0)
    assert int(np.count_nonzero(live0[np.isin(rows0, rows)])) > int(np.count_nonzero(live))

    rng = np.random.default_rng(3)
    E = rng.uniform(-1.0, 1.0, 3 * s.N)
    cols = np.concatenate([rows, foreign])

    def jac(grp, r):
        J = np.zeros((r.size, cols.size))
        for c, col in enumerate(cols):
            ep, em = E.copy(), E.copy()
            ep[col] += 1.0
            em[col] -= 1.0
            J[:, c] = 0.5 * (_host(octant_displacement(ep, grp, grp["chi2_grid"], 0.0))
                             - _host(octant_displacement(em, grp, grp["chi2_grid"], 0.0)))
        return J

    J = jac(g, rows)
    scale = float(np.max(np.abs(J)))
    assert scale > 0.0
    assert float(np.max(np.abs(J[:, rows.size:]))) <= 1e-14 * scale
    W = wakis.octants.dual_volumes(s)[rows]
    WJ = W[:, None] * J[:, : rows.size]
    assert float(np.max(np.abs(WJ - WJ.T))) <= 1e-12 * float(np.max(np.abs(WJ)))
    J0 = jac(g0, rows0)
    assert float(np.max(np.abs(J0[:, rows.size:]))) > 1e-6 * scale

    s.E.fromarray(E)
    flagged = dict(s.step_registry.verify_reads(steps=2))
    assert flagged.get("nonlinear", 0) == 0


# ===========================================================================
# Item 4: eps_inf 3-vector, bias guards, sweeps guard, PeriodicPoling
# ===========================================================================


@serial_only
def test_eps_inf_vector_and_guards(monkeypatch):
    """
    eps_inf as 3 principal values: with a signed axis permutation the registered
    rows of component a get eps_e = eps_inf[crystal axis on grid axis a] (fill 1);
    a rotation that is not a signed permutation raises the spec 4.4 text.
    `KerrMaterial(coupling='octant')` is accepted; a prescribed bias with
    stencil='edge' raises ValueError naming stencil='octant'; coupling='cell' on a
    chi2 medium still raises naming coupling='edge'; `max_sweeps=1` at delta = 0.3
    raises the non-convergence FloatingPointError of spec 4.2.
    """
    chi = _random_chi2(np.random.default_rng(3), 1e-3)
    eps3 = (2.0, 2.3, 2.6)
    t = np.deg2rad(30.0)
    ry = np.array([[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]])
    with pytest.raises(NotImplementedError, match=re.escape(BIREF_TEXT)):
        Chi2Material(eps_inf=eps3, chi2_m_per_V=chi, rotation=ry, stencil="octant")
    perm = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # columns: crystal axes
    s = _periodic_solver(monkeypatch, _CELLS, _H, 2.0)
    s.add_nonlinear_material(Chi2Material(eps_inf=eps3, chi2_m_per_V=chi, rotation=perm,
                                          stencil="octant"), center=None, size=None)
    g = _octant_group(s)
    rows = np.asarray(_host(g["idx_host"]), dtype=np.int64)
    comp = rows // s.N
    mask = _distinct_mask(s)[rows]
    expect = np.array([eps3[int(np.argmax(np.abs(perm[a, :])))] for a in range(3)])[comp]
    assert np.allclose(_host(g["eps_e"])[mask], expect[mask], rtol=0.0, atol=1e-13)

    assert KerrMaterial(eps_inf=2.0, chi3=1e-3, coupling="octant").coupling == "octant"
    with pytest.raises(ValueError, match=re.escape("stencil='octant'")):
        Chi2Material(eps_inf=2.0, chi2_m_per_V=_one_tensor({(2, 2, 2): 1e-3}), stencil="edge",
                     bias_field_V_per_m=(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match=re.escape("coupling='edge'")):
        Chi2Material(eps_inf=2.0, chi2_m_per_V=_one_tensor({(2, 2, 2): 1e-3}), stencil="edge",
                     coupling="cell")

    s = _periodic_solver(monkeypatch, _CELLS, _H, _EPS)
    big = _random_chi2(np.random.default_rng(3), 0.3 * _EPS / 2.0)
    s.add_nonlinear_material(Chi2Material(eps_inf=_EPS, chi2_m_per_V=big, stencil="octant",
                                          max_sweeps=1), center=None, size=None)
    s.E.fromarray(_smooth_field(s, np.random.default_rng(3), 1.0))
    with pytest.raises(FloatingPointError, match=NONCONV_RE):
        for _ in range(3):
            s.one_step()


def test_periodic_poling_cell_average_is_exact():
    """
    `PeriodicPoling.cell_average(lo, hi)` is the exact mean of the +-1 square wave
    over [lo, hi] (this test integrates it independently), for intervals shorter
    and longer than a period, with any duty and origin; it is odd under a shift by
    half a period at duty 0.5. Control: the midpoint value differs from the mean
    on an interval that contains a domain wall.
    """
    rng = np.random.default_rng(3)
    for duty in (0.5, 0.3):
        pp = PeriodicPoling(period_m=2.7e-6, duty=duty, axis="z", origin_m=0.4e-6)
        lo = rng.uniform(-5e-6, 5e-6, 50)
        hi = lo + rng.uniform(0.05e-6, 7e-6, 50)
        got = np.asarray(pp.cell_average(lo, hi), dtype=float)
        ref = _square_wave_integral(lo, hi, 2.7e-6, duty, 0.4e-6) / (hi - lo)
        assert np.max(np.abs(got - ref)) <= 1e-12
    pp = PeriodicPoling(period_m=2.0e-6, duty=0.5, axis="x", origin_m=0.0)
    a = np.asarray(pp.cell_average(np.array([0.3e-6]), np.array([1.4e-6])), dtype=float)
    b = np.asarray(pp.cell_average(np.array([1.3e-6]), np.array([2.4e-6])), dtype=float)
    assert abs(a[0] + b[0]) <= 1e-12
    wall = np.asarray(pp.cell_average(np.array([0.7e-6]), np.array([1.5e-6])), dtype=float)[0]
    assert abs(wall - 1.0) > 0.1


# ===========================================================================
# Composers, memory
# ===========================================================================


def _cavity(use_mpi=False, dt=None, use_gpu=False):
    kw = {"use_mpi": True} if use_mpi else {}
    nz = -(-42 // MPI_SIZE) * MPI_SIZE  # 42 z nodes (44 on 4 ranks): GridFIT3D needs Nz % size == 0
    grid = wakis.GridFIT3D(-0.1, 0.1, -0.1, 0.1, -0.3, 0.3, 7, 5, nz, verbose=0, **kw)
    return wakis.SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, dt=dt, cfln=0.4,
                             use_gpu=use_gpu, verbose=0, **kw)


_N_STEPS = 200


def _pulse_source():
    return CurrentSource(GaussianSource(frequency=1.8e9, fwidth=1.2e9), component="x",
                         center=(0.01, -0.01, -0.22))


def _octant_materials(emax, scale=1.0):
    """Octant chi2 + Kerr + Raman + Lorentz crystal crossing the slabs, poled; a Kerr octant box in the last slab."""
    eps = 2.2
    chi = scale * _random_chi2(np.random.default_rng(3), 0.01 * eps / (2.0 * emax))
    chi3 = scale * 0.01 * eps / (3.0 * emax**2)
    crystal = Chi2Material(
        eps_inf=eps, chi3=chi3, chi2_m_per_V=chi, f_R=0.18, omega_R=2.0 * np.pi * 1.5e9,
        gamma_R=2.0 * np.pi * 4.0e8,
        poles=[Lorentz(delta_eps=0.4, omega_0=2.0 * np.pi * 1.8e9, gamma=5.0e8)],
        poling=PeriodicPoling(period_m=0.13, duty=0.5, axis="z", origin_m=0.011),
        stencil="octant",
    )
    kerr = KerrMaterial(eps_inf=1.8, chi3=chi3, coupling="octant")
    return [(crystal, (0.0, 0.0, -0.05), (0.09, 0.08, 0.40)),
            (kerr, (0.0, 0.0, 0.20), (0.09, 0.08, 0.12))]


def _attach(solver, materials):
    for mat, center, size in materials:
        solver.add_nonlinear_material(mat, center=center, size=size)


def _linear_emax(dt):
    s = _cavity(dt=dt)
    s.emsolve(_N_STEPS, source=_pulse_source())
    return float(np.max(np.abs(_host(s.E.toarray()))))


def _run_counts(solver):
    counts = []
    solver.step_registry.add_after_step(
        lambda n: counts.append(int(solver.get_nonlinear_sweep_count())))
    solver.emsolve(_N_STEPS, source=_pulse_source())
    return counts


def _drive_emax(dt):
    """max|E| [V/m] of the vacuum cavity after `_N_STEPS` steps of the explicit current drive of `_drive_cavity`."""
    s = _cavity(dt=dt)
    for n in range(_N_STEPS):
        _drive_cavity(s, n)
    return float(np.max(np.abs(_host(s.E.toarray()))))


def _drive_cavity(s, n):
    dt = float(s.dt)
    t = n * dt
    s.J[3, 2, 6, "x"] = np.sin(2.0 * np.pi * 1.6e9 * t) * np.exp(-(((t - 30 * dt) / (10 * dt)) ** 2))
    s.one_step()


@serial_only
def test_octant_composers_agree(monkeypatch):
    """
    The octant physics is identical under both composers: registry and legacy
    give the same field within 1e-14 relative and the same per-step sweep counts
    after 200 steps of the cavity (poled chi2 + Kerr + Raman + Lorentz, Kerr octant
    box); the nonlinear terms change the field by more than 1e-4 relative and the
    sweeps run (max count >= 2).
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    dt = float(_cavity().dt)
    emax = _drive_emax(dt)
    out = {}
    # driven with an explicit current so that both composers see the same source path
    for composer in ("registry", "legacy", "linear"):
        monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry" if composer == "linear" else composer)
        s = _cavity(dt=dt)
        _attach(s, _octant_materials(emax, scale=0.0 if composer == "linear" else 1.0))
        counts = []
        for n in range(_N_STEPS):
            _drive_cavity(s, n)
            counts.append(int(s.get_nonlinear_sweep_count()))
        out[composer] = (np.array(_host(s.E.toarray())), counts)
    b = out["registry"][0]
    assert _rel(out["linear"][0], b) > 1e-4
    assert _rel(out["legacy"][0], b) <= 1e-14
    assert out["legacy"][1] == out["registry"][1] and max(out["registry"][1]) >= 2


@serial_only
def test_octant_memory_estimate_within_10_percent(monkeypatch):
    """
    `NonlinearModule.estimate_bytes(n_rows, coupling='octant', ...)["static"]` is
    within 10 % of `memory_bytes()["static"]` for an octant crystal (held-out box);
    the estimate for half the rows misses by more than 10 %.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    grid = wakis.GridFIT3D(-0.15, 0.15, -0.13, 0.13, -0.17, 0.17, 31, 27, 35, verbose=0)
    s = wakis.SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, cfln=0.4, verbose=0)
    mat = Chi2Material(eps_inf=2.1, chi3=1.0e-4, chi2_m_per_V=_random_chi2(np.random.default_rng(3), 1e-3),
                       stencil="octant")
    s.add_nonlinear_material(mat, center=(0.0, 0.0, 0.0), size=(0.26, 0.22, 0.30))
    mod = next(m for m in s.step_registry.modules() if m.name == "nonlinear")
    n_rows = int(mod.rows().size)
    params = dict(coupling="octant", chi2=True, n_lorentz=0, n_debye=0, raman=False,
                  n_cells=int(sum(g["n_cells"] for g in s._nonlinear_groups)), same_eps=False)
    est = NonlinearModule.estimate_bytes(n_rows, dtype="float64", **params)
    static = mod.memory_bytes()["static"]
    assert abs(est["static"] - static) <= 0.10 * static
    half = dict(params, n_cells=max(1, params["n_cells"] // 2))
    bad = NonlinearModule.estimate_bytes(n_rows // 2, dtype="float64", **half)
    assert abs(bad["static"] - static) > 0.10 * static


# ===========================================================================
# T13 for octant groups: MPI 2 and 3 ranks, CuPy
# ===========================================================================


@needs_mpi
def test_mpi_octant_equals_serial_same_sweeps(monkeypatch):
    """
    Octant groups under MPI (deviation X1): the poled chi2 + Kerr + Raman + Lorentz
    crystal crosses every slab boundary and a Kerr octant box lies in the last
    slab; 200 steps: gathered E equal to serial within 1e-12 relative, the per-step
    sweep count of every rank equal to serial, and `nonlinear_field_energy()`
    equal to serial within 1e-12 relative. Control: with the in-loop exchange
    removed (`solver._nonlinear_sweep_exchange` replaced by a no-op on one solver
    instance) the result differs from serial by more than 1e-9 relative.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    dt = float(_cavity().dt)
    emax = _linear_emax(dt)

    s_mpi = _cavity(use_mpi=True, dt=dt)
    _attach(s_mpi, _octant_materials(emax))
    counts_mpi = _run_counts(s_mpi)
    W_mpi = float(s_mpi.nonlinear_field_energy())
    E_mpi = s_mpi.mpi_gather_asField("E")

    s_bad = _cavity(use_mpi=True, dt=dt)
    _attach(s_bad, _octant_materials(emax))
    s_bad._nonlinear_sweep_exchange = lambda: None
    _run_counts(s_bad)
    E_bad = s_bad.mpi_gather_asField("E")

    all_counts = MPI.COMM_WORLD.gather(counts_mpi, root=0)
    if MPI_RANK != 0:
        return
    s_ser = _cavity(dt=dt)
    _attach(s_ser, _octant_materials(emax))
    counts_ser = _run_counts(s_ser)
    b = np.array(_host(s_ser.E.toarray()))
    max_b = float(np.max(np.abs(b)))
    assert max_b > 0.0
    assert float(np.max(np.abs(E_mpi.toarray() - b))) <= 1e-12 * max_b
    assert max(counts_ser) >= 2
    for r, c in enumerate(all_counts):
        assert c == counts_ser, f"rank {r} sweep counts differ from serial"
    W_ser = float(s_ser.nonlinear_field_energy())
    assert abs(W_mpi - W_ser) <= 1e-12 * abs(W_ser)
    assert float(np.max(np.abs(E_bad.toarray() - b))) > 1e-9 * max_b


@pytest.mark.parametrize("composer", ["registry", "legacy"])
def test_cupy_octant_equals_numpy_same_sweeps(monkeypatch, composer, gpu_only):
    """
    Octant groups on CuPy (unfused): equal to NumPy within 1e-12 relative after
    200 steps with equal per-step sweep counts and `nonlinear_field_energy()`
    within 1e-12. Control: the nonlinear terms change the field by > 1e-4.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    dt = float(_cavity().dt)
    emax = _drive_emax(dt)
    runs = {}
    for name, gpu, scale in (("cpu", False, 1.0), ("gpu", True, 1.0), ("lin", False, 0.0)):
        s = _cavity(dt=dt, use_gpu=gpu)
        _attach(s, _octant_materials(emax, scale))
        counts = []
        for n in range(_N_STEPS):
            _drive_cavity(s, n)
            counts.append(int(s.get_nonlinear_sweep_count()))
        runs[name] = (np.array(_host(s.E.toarray())), counts, float(s.nonlinear_field_energy()))
    b = runs["cpu"][0]
    assert _rel(runs["lin"][0], b) > 1e-4
    assert _rel(runs["gpu"][0], b) <= 1e-12
    assert runs["gpu"][1] == runs["cpu"][1] and max(runs["cpu"][1]) >= 2
    assert abs(runs["gpu"][2] - runs["cpu"][2]) <= 1e-12 * abs(runs["cpu"][2])


# ===========================================================================
# Item A (T12 deviation): CPML taper
# ===========================================================================


def _cpml_entrance_distance(s, rows, axis=2):
    """Distance [m] of each row's E sample from the nearest CPML entrance plane along `axis` (> 0 inside)."""
    n = s.N
    comp = rows // n
    flat = rows % n
    k = flat // (s.Nx * s.Ny)
    z_nodes = np.asarray(s.z)
    z_mid = np.concatenate([0.5 * (z_nodes[:-1] + z_nodes[1:]), [z_nodes[-1]]])
    z = np.where(comp == axis, z_mid[k], z_nodes[k])
    z_lo, z_hi = z_nodes[s.n_pml], z_nodes[-1 - s.n_pml]
    return np.minimum(z - z_lo, z_hi - z)


@serial_only
@pytest.mark.parametrize("taper", [None, 0, 7])
def test_cpml_taper_profile(monkeypatch, taper):
    """
    The chi2/chi3 weights of an edge-stencil crystal filling the domain fall to
    zero at the CPML entrance with a raised cosine over `cpml_taper_cells` cells
    (default `DEFAULT_CPML_TAPER_CELLS` = 20): nonlinear weight / linear weight =
    0.5 (1 - cos(pi d / l)) for 0 < d < l (d = distance of the sample from the
    entrance, l = taper cells x dz), 0 for d <= 0 when l > 0, 1 beyond. `0` is
    the hard clip of C-M3 (no nonlinear weight array, no taper rows). eps_e is
    untouched. A warning reports the number of tapered edges when l > 0.
    """
    s, dz, dt = _t12_solver(150, monkeypatch)
    kw = {} if taper is None else {"cpml_taper_cells": taper}
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        s.add_nonlinear_material(_t12_material(1.0, **kw), center=None, size=None)
    n_cells = DEFAULT_CPML_TAPER_CELLS if taper is None else taper
    assert DEFAULT_CPML_TAPER_CELLS == 20
    ell = n_cells * dz
    seen = 0
    for g in s._nonlinear_groups:
        if g["material"].chi3_eff == 0.0 and g.get("chi2_aaa") is None:
            continue  # the clipped linear group inside the CPML
        rows = np.asarray(_host(g["idx_host"]), dtype=np.int64)
        d = _cpml_entrance_distance(s, rows)
        w = np.asarray(_host(g["weight"]))
        wn = g.get("nl_weight")
        if n_cells == 0:
            assert wn is None
            continue
        wn = np.asarray(_host(wn))
        tol = 1e-6 * dz
        t = np.where(d >= ell - tol, 1.0, np.where(d <= tol, 0.0, 0.5 * (1.0 - np.cos(np.pi * d / ell))))
        assert np.allclose(wn, w * t, rtol=0.0, atol=1e-14)
        seen += int(np.count_nonzero((t > 0.0) & (t < 1.0)))
    msgs = [str(w.message) for w in rec if "taper" in str(w.message)]
    if n_cells > 0:
        assert seen > 0
        assert msgs and re.search(r"\b\d+ nonlinear edges\b", msgs[0])
    else:
        assert not msgs


_T12_EPS = 2.25


def _t12_solver(n_cells_z, monkeypatch, n_pml=10):
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
    dz = c_light / (_F0 * np.sqrt(_T12_EPS) * _CPW1)
    dt = 1.0 / (_F0 * _SPP)
    grid = wakis.GridFIT3D(0.0, 3 * dz, 0.0, 3 * dz, 0.0, n_cells_z * dz, 4, 4, n_cells_z + 1,
                           verbose=0)
    s = wakis.SolverFIT3D(grid, dt=dt, bc_low=["periodic", "periodic", "cpml"],
                          bc_high=["periodic", "periodic", "cpml"], n_pml=n_pml,
                          bg=[_T12_EPS, 1.0, 0.0], verbose=0)
    return s, dz, dt


def _t12_material(e_amp, **kw):
    chi2 = np.zeros((3, 3, 3))
    chi2[0, 0, 0] = 0.01 * _T12_EPS / (2.0 * e_amp)
    chi3 = 0.01 * _T12_EPS / (3.0 * e_amp**2)
    return Chi2Material(eps_inf=_T12_EPS, chi3=chi3, chi2_m_per_V=chi2, stencil="edge", **kw)


@serial_only
def test_t12_hard_clip_reproduces_measured_reflection(monkeypatch, record_property):
    """
    T12 with `cpml_taper_cells=0` (the C-M3 hard clip) reproduces the C-M3
    measurement R(2w) = 1.69e-2 within 1 % and agrees with the end-facet estimate
    1 / ((k2 + 2 k1) L) within 5 % (same geometry, drive and lock-in as the locked
    C-M3 T12 test). This anchors the taper comparison: the default taper must pass
    the C-M3 gate R <= 1e-2 (tests/acceptance/test_chi2_m3_accept.py).
    """
    n_short, n_long = 150, 450
    k_s, k_p, k_c = 40, 80, 135
    n_ramp, n0, n_win = 3 * _SPP, 1000, 8 * _SPP
    n_tot = n0 + n_win
    series = {}
    for n_cells in (n_short, n_long):
        s, dz, dt = _t12_solver(n_cells, monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.add_nonlinear_material(_t12_material(1.0, cpml_taper_cells=0), center=None, size=None)
        j_amp = 2.0 / (dz * np.sqrt(mu_0 / (epsilon_0 * _T12_EPS)))
        p, cc = np.zeros(n_tot), np.zeros(n_tot)
        for n in range(n_tot):
            ramp = 0.5 * (1.0 - np.cos(np.pi * min(n, n_ramp) / n_ramp))
            s.J[0:3, 0:3, k_s, "x"] = j_amp * ramp * np.sin(2.0 * np.pi * _F0 * n * dt)
            s.one_step()
            p[n] = float(s.E[1, 1, k_p, "x"])
            cc[n] = float(s.E[1, 1, k_c, "x"])
        series[n_cells] = (p, cc)
    d = series[n_short][0] - series[n_long][0]
    ref = abs(_lockin(series[n_long][1], n0, n_win, 2))
    r2 = abs(_lockin(d, n0, n_win, 2)) / ref
    record_property("R_2w_hard_clip", float(r2))
    k1 = 2.0 * np.pi * _F0 * np.sqrt(_T12_EPS) / c_light
    est = 1.0 / (4.0 * k1 * (k_c - k_s) * dz)
    assert abs(r2 / 1.69e-2 - 1.0) <= 0.01, f"R(2w) = {r2:.4e}"
    assert abs(r2 / est - 1.0) <= 0.05, f"R(2w) = {r2:.4e}, estimate {est:.4e}"
