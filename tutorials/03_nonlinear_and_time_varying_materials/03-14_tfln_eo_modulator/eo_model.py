# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Shared model for Tutorial 3.14 (thin-film lithium niobate electro-optic modulator).

Used by the notebook (``tfln_eo_modulator.py``), the Batch sweeps (``run_sweeps.py``), the
time-domain cross-check (``td_check.py``) and the test ``tests/test_tut_03_14_tfln_eo_modulator.py``,
so that every number of the tutorial comes from one code path.

Cross-section (grid frame)
--------------------------
* ``x``: horizontal, perpendicular to the waveguide; X-cut film, the crystal ``z`` (optic) axis is
  along ``x``. ``y``: vertical (crystal ``x``, the film normal). ``z``: propagation (crystal ``y``).
* The TE mode (E mostly along ``x``) sees ``n_e``; the RF field between the coplanar electrodes is
  mostly along ``x`` and acts through ``r33``.
* ``y = 0`` is the bottom of the LiNbO3 film (top of the buried oxide).

Material data (cited)
---------------------
* Optical indices at 1550 nm: congruent LiNbO3, Zelmon, Small & Jundt, JOSA B 14, 3319 (1997),
  doi:10.1364/JOSAB.14.003319; fused silica, Malitson, JOSA 55, 1205 (1965),
  doi:10.1364/JOSA.55.001205; gold, Lorentz-Drude model of Rakic et al., Appl. Opt. 37, 5271 (1998),
  doi:10.1364/AO.37.005271 (all from ``wakis.material_library``).
* Pockels coefficients ``r33 = 30.9 pm/V``, ``r13 = 9.6 pm/V`` and clamped (high-frequency) RF
  permittivities ``eps_11 = 44``, ``eps_33 = 27.9`` of congruent LiNbO3; RF permittivity of SiO2
  ``3.9``: Table 1 of Zhu et al., Adv. Opt. Photon. 13, 242 (2021), doi:10.1364/AOP.411024, whose
  LiNbO3 data are from Weis & Gaylord, Appl. Phys. A 37, 191 (1985), doi:10.1007/BF00614817.
  The EO coefficient is a material constant of its own (it carries a large ionic/lattice part);
  it is not derived from the SHG coefficient ``d33``.
* Layer stack of Wang et al., Nature 562, 101 (2018), doi:10.1038/s41586-018-0551-y: 600 nm X-cut
  film on SiO2, 500 nm thick gold electrodes, 800 nm PECVD SiO2 cladding. The rib width, etch
  depth, sidewall angle and electrode gap are not given in the version of the paper we could read;
  the values below are representative assumptions (see the notebook, section 2) and the gap is
  swept.

Conventions
-----------
* Pockels effect: ``Delta(1/eps)_ij = r_ijk E_k`` (Voigt ``r_Ik``), so to first order
  ``Delta eps_ij = -eps_ii eps_jj r_ijk E_k`` and, for a field along crystal ``z``,
  ``Delta n_e = -n_e^3 r33 E_z / 2``.
* Mach-Zehnder push-pull: a voltage ``V`` on the signal electrode gives ``+V/g``-like fields in one
  arm and ``-V/g``-like fields in the other; the arms' phases change by ``+-k0 dn_eff L`` and the
  half-wave voltage of the interferometer is ``V_pi L = lambda / (4 |d n_eff / d V|)``, half the
  value of a single-arm phase modulator ``lambda / (2 |d n_eff / d V|)``.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import asdict, dataclass, replace  # noqa: E402

import numpy as np  # noqa: E402
from scipy.constants import c, epsilon_0  # noqa: E402

import wakis  # noqa: E402
from wakis.electrostatics import (  # noqa: E402
    edge_fields_2d,
    edge_permittivity,
    solve_potential_2d,
)
from wakis.material_library import dispersive_lib  # noqa: E402
from wakis.mode_solver import _Plane, solve_modes  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Material data
# ----------------------------------------------------------------------------------------------
WAVELENGTH_M = 1.55e-6
"""Optical vacuum wavelength [m] (telecom C band, as in Wang et al. 2018)."""
FREQ_HZ = c / WAVELENGTH_M

R33_M_PER_V = 30.9e-12
"""LiNbO3 Pockels coefficient r33 [m/V] (Zhu et al. 2021, Table 1, from Weis & Gaylord 1985)."""
R13_M_PER_V = 9.6e-12
"""LiNbO3 Pockels coefficient r13 [m/V] (same source)."""
EPS_RF_LN_11 = 44.0
"""Clamped (high-frequency) relative permittivity of LiNbO3 perpendicular to the c axis [-]."""
EPS_RF_LN_33 = 27.9
"""Clamped relative permittivity of LiNbO3 along the c axis [-] (Wang et al. quote 28)."""
EPS_RF_SIO2 = 3.9
"""RF relative permittivity of SiO2 [-] (Zhu et al. 2021, Table 1)."""

EPS_OPT_E = float(np.real(dispersive_lib["linbo3 e"].epsilon(FREQ_HZ)))
EPS_OPT_O = float(np.real(dispersive_lib["linbo3 o"].epsilon(FREQ_HZ)))
EPS_OPT_SIO2 = float(np.real(dispersive_lib["fused silica"].epsilon(FREQ_HZ)))
EPS_OPT_AU = complex(dispersive_lib["gold"].epsilon(FREQ_HZ))
"""Rakic gold at 1550 nm; exp(+i omega t) convention, so the loss is a negative imaginary part."""
N_E = float(np.sqrt(EPS_OPT_E))
N_O = float(np.sqrt(EPS_OPT_O))


# ----------------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    """Cross-section of one modulator arm [m]. Electrode gap = inner edge-to-edge spacing."""

    t_film: float = 0.6e-6  # Wang et al. 2018
    t_slab: float = 0.3e-6  # assumed (300 nm etch)
    w_top: float = 1.2e-6  # assumed rib top width
    sidewall_deg: float = 60.0  # assumed sidewall angle from horizontal
    t_au: float = 0.5e-6  # Wang et al. 2018
    t_clad: float = 0.8e-6  # Wang et al. 2018 (planarised here: cladding top = film top + t_clad)
    gap: float = 5.0e-6  # swept
    w_el: float = 6.0e-6  # electrode width modelled (each side, to the domain edge)
    y_min: float = -2.5e-6  # SiO2 below the film down to the domain edge
    y_max: float = 3.0e-6  # air above the cladding

    @property
    def w_bottom(self):
        return self.w_top + 2 * (self.t_film - self.t_slab) / np.tan(np.radians(self.sidewall_deg))

    @property
    def x_half(self):
        return 0.5 * self.gap + self.w_el

    @property
    def y_clad(self):
        return self.t_film + self.t_clad


def _size_function(s, regions, h_coarse, growth):
    """Target cell size at s: min over regions (h_r + (growth - 1) * distance), capped by h_coarse."""
    h = np.full_like(s, h_coarse, dtype=float)
    for a, b, hr in regions:
        d = np.maximum(0.0, np.maximum(a - s, s - b))
        h = np.minimum(h, hr + (growth - 1.0) * d)
    return h


def graded_nodes(lo, hi, snaps, regions, h_coarse, growth=1.15):
    """
    Nodes on [lo, hi] that contain every snap point and follow a graded size function.

    Between consecutive snap points the number of cells is ``ceil(int ds / h(s))`` and the nodes are
    placed at equal increments of that integral.
    """
    pts = np.unique(np.clip(np.concatenate([[lo, hi], np.asarray(snaps, float)]), lo, hi))
    out = [lo]
    for a, b in zip(pts[:-1], pts[1:]):
        s = np.linspace(a, b, 4001)
        inv_h = 1.0 / _size_function(s, regions, h_coarse, growth)
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv_h[1:] + inv_h[:-1]) * np.diff(s))])
        n = max(1, int(np.ceil(cum[-1] - 1e-9)))
        targets = np.linspace(0, cum[-1], n + 1)[1:]
        out.extend(np.interp(targets, cum, s))
    nodes = np.asarray(out)
    nodes[-1] = hi
    return nodes


def cell_size(cpw):
    """Fine cell size [m]: ``cpw`` cells per wavelength in the highest-index material (n_o)."""
    return WAVELENGTH_M / (N_O * cpw)


def build_mesh(geom, cpw=20, h_metal=None, x_half=None, refine_electrodes=True):
    """
    Graded tensor grid of the cross-section.

    Fine cells ``cell_size(cpw)`` cover the rib and its surroundings; optional ``h_metal`` cells
    resolve the gold skin depth on the electrode faces that see the mode (inner side faces and the
    bottom faces on the slab). Nodes are snapped to every horizontal interface, the rib corners and
    the electrode faces.
    """
    h = cell_size(cpw)
    h_c = 0.25e-6
    g = geom
    xh = g.x_half if x_half is None else x_half
    xr = 0.5 * g.w_bottom + 0.8e-6
    regions_x = [(-xr, xr, h)]
    snaps_x = [0.0, -0.5 * g.w_top, 0.5 * g.w_top, -0.5 * g.w_bottom, 0.5 * g.w_bottom]
    if 0.5 * g.gap < xh:
        snaps_x += [-0.5 * g.gap, 0.5 * g.gap]
        if h_metal is not None:
            regions_x += [(0.5 * g.gap - 2 * h, 0.5 * g.gap + 0.1e-6, h_metal),
                          (-0.5 * g.gap - 0.1e-6, -0.5 * g.gap + 2 * h, h_metal)]
        elif refine_electrodes:
            regions_x += [(0.5 * g.gap - 0.2e-6, 0.5 * g.gap, 0.5 * h),
                          (-0.5 * g.gap, -0.5 * g.gap + 0.2e-6, 0.5 * h)]
    x = graded_nodes(-xh, xh, snaps_x, regions_x, h_c)
    regions_y = [(-0.6e-6, g.t_film + 0.5e-6, h)]
    if h_metal is not None:
        regions_y += [(g.t_slab, g.t_slab + 0.1e-6, h_metal)]
    snaps_y = [0.0, g.t_slab, g.t_film, g.t_slab + g.t_au, g.y_clad]
    y = graded_nodes(g.y_min, g.y_max, snaps_y, regions_y, h_c)
    return x, y


# ----------------------------------------------------------------------------------------------
# Material maps
# ----------------------------------------------------------------------------------------------
def _ln_inside(geom, X, Y):
    g = geom
    slab = (Y >= 0) & (Y <= g.t_slab)
    frac = np.clip((Y - g.t_slab) / (g.t_film - g.t_slab), 0, 1)
    half_w = 0.5 * g.w_bottom - frac * 0.5 * (g.w_bottom - g.w_top)
    rib = (Y > g.t_slab) & (Y <= g.t_film) & (np.abs(X) <= half_w)
    return slab | rib


def cell_fills(geom, x, y, sub=6):
    """
    Material fill fractions of each primary cell, shape (nx-1, ny-1) each.

    Returns a dict with keys ``'ln'``, ``'au'``, ``'sio2'``, ``'air'`` (sum = 1). The LiNbO3 fill is
    integrated with ``sub x sub`` sample points per cell (sloped sidewalls); the electrodes and the
    horizontal interfaces coincide with nodes.
    """
    g = geom
    xc, yc = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
    dx, dy = np.diff(x), np.diff(y)
    off = (np.arange(sub) + 0.5) / sub - 0.5
    ln = np.zeros((xc.size, yc.size))
    for ox in off:
        for oy in off:
            X = (xc + ox * dx)[:, None]
            Y = (yc + oy * dy)[None, :]
            ln += _ln_inside(g, X, Y)
    ln /= sub * sub
    Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
    au = ((np.abs(Xc) >= 0.5 * g.gap) & (Yc >= g.t_slab) & (Yc <= g.t_slab + g.t_au)).astype(float)
    ln = ln * (1 - au)
    oxide = (Yc <= g.y_clad).astype(float)
    sio2 = (1 - ln - au) * oxide
    air = 1 - ln - au - sio2
    return {"ln": ln, "au": au, "sio2": sio2, "air": air}


# ----------------------------------------------------------------------------------------------
# RF (electrostatic) field
# ----------------------------------------------------------------------------------------------
def rf_field(geom, x, y, voltage=1.0, fills=None):
    """
    Quasi-static field of the coplanar electrodes (left at ``voltage``, right grounded).

    LiNbO3 enters with its clamped permittivity tensor (``eps_33`` along ``x``, ``eps_11`` along
    ``y``); gold cells are perfect conductors (their nodes are fixed).

    Returns
    -------
    dict with ``phi`` (nx, ny) [V], ``Ex`` (nx-1, ny), ``Ey`` (nx, ny-1) [V/m], ``fixed`` mask,
    ``eps_ex``, ``eps_ey``.
    """
    f = cell_fills(geom, x, y) if fills is None else fills
    ex_cell = f["ln"] * EPS_RF_LN_33 + f["sio2"] * EPS_RF_SIO2 + f["air"] + f["au"]
    ey_cell = f["ln"] * EPS_RF_LN_11 + f["sio2"] * EPS_RF_SIO2 + f["air"] + f["au"]
    eps_ex, eps_ey = edge_permittivity(x, y, ex_cell, ey_cell)
    nx, ny = x.size, y.size
    fixed = np.zeros((nx, ny), bool)
    values = np.zeros((nx, ny))
    gold = f["au"] > 0.5
    xc = 0.5 * (x[1:] + x[:-1])
    for side, v in ((-1, voltage), (+1, 0.0)):
        cells = gold & ((np.sign(xc) == side)[:, None])
        nodes = np.zeros((nx, ny), bool)
        nodes[:-1, :-1] |= cells
        nodes[1:, :-1] |= cells
        nodes[:-1, 1:] |= cells
        nodes[1:, 1:] |= cells
        fixed |= nodes
        values[nodes] = v
    phi = solve_potential_2d(x, y, eps_ex, eps_ey, fixed, values)
    Ex, Ey = edge_fields_2d(x, y, phi)
    return {"phi": phi, "Ex": Ex, "Ey": Ey, "fixed": fixed, "eps_ex": eps_ex, "eps_ey": eps_ey}


# ----------------------------------------------------------------------------------------------
# Optical mode
# ----------------------------------------------------------------------------------------------
def _node_average(x, y, cell):
    """Dual-area average of a cell quantity onto the nodes (for the longitudinal E_z samples)."""
    dx, dy = np.diff(x), np.diff(y)
    w = np.outer(dx, dy) / 4
    acc = np.zeros((x.size, y.size))
    wt = np.zeros((x.size, y.size))
    for si in (0, 1):
        for sj in (0, 1):
            acc[si: x.size - 1 + si, sj: y.size - 1 + sj] += cell * w
            wt[si: x.size - 1 + si, sj: y.size - 1 + sj] += w
    return acc / wt


def optical_permittivity(geom, x, y, gold="pec", fills=None):
    """
    Edge permittivities (eps_x on x-edges, eps_y on y-edges, eps_z on nodes) for the optical solve.

    ``gold='pec'`` marks the gold edges as perfect conductors (returned as ``np.inf``);
    ``gold='real'`` uses ``Re eps_Au`` (negative) so that the field inside the gold is resolved;
    ``gold='none'`` replaces the electrodes by cladding (used to locate the TE00 eigenvalue).
    """
    f = cell_fills(geom, x, y) if fills is None else fills
    eps_au = {"real": np.real(EPS_OPT_AU), "pec": 0.0, "none": EPS_OPT_SIO2}[gold]
    base = f["sio2"] * EPS_OPT_SIO2 + f["air"] + f["au"] * eps_au
    ex_cell = base + f["ln"] * EPS_OPT_E
    oy_cell = base + f["ln"] * EPS_OPT_O
    eps_x, _ = edge_permittivity(x, y, ex_cell, oy_cell)
    _, eps_y = edge_permittivity(x, y, ex_cell, oy_cell)
    eps_z = _node_average(x, y, oy_cell)
    if gold == "pec":
        au_x, au_y = edge_permittivity(x, y, f["au"])
        au_z = _node_average(x, y, f["au"])
        eps_x = np.where(au_x > 0.25, np.inf, eps_x)
        eps_y = np.where(au_y > 0.25, np.inf, eps_y)
        eps_z = np.where(au_z > 0.25, np.inf, eps_z)
    return eps_x, eps_y, eps_z


def ln_edge_fill(geom, x, y, fills=None):
    """LiNbO3 fill of the x-edges, y-edges and nodes (same averaging as the permittivity)."""
    f = cell_fills(geom, x, y) if fills is None else fills
    fx, fy = edge_permittivity(x, y, f["ln"])
    return fx, fy, _node_average(x, y, f["ln"])


def optical_solver(x, y, eps_x, eps_y, eps_z, nz=4):
    """
    `SolverFIT3D` that is uniform along z, with the given edge permittivities on every z plane.

    Infinite permittivity marks a perfect conductor (``ieps = 0``).
    """
    h = float(np.min(np.diff(x)))
    z = np.arange(nz + 1) * h
    grid = wakis.GridFIT3D(x=x, y=y, z=z, verbose=0)
    solver = wakis.SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0)
    set_permittivity(solver, eps_x, eps_y, eps_z)
    return solver


def set_permittivity(solver, eps_x, eps_y, eps_z):
    """Write the cross-section edge permittivities into ``solver.ieps`` (all z planes)."""
    nx, ny, nzn = solver.Nx, solver.Ny, solver.Nz

    def inv(e):
        e = np.asarray(e, dtype=float)
        return np.where(np.isinf(e), 0.0, 1.0 / (epsilon_0 * np.where(np.isinf(e), 1.0, e)))

    full = {}
    for comp, e in (("x", eps_x), ("y", eps_y), ("z", eps_z)):
        a = np.full((nx, ny), 1.0 / epsilon_0)
        a[: e.shape[0], : e.shape[1]] = inv(e)
        full[comp] = np.repeat(a[:, :, None], nzn, axis=2)
    solver.ieps.field_x = full["x"]
    solver.ieps.field_y = full["y"]
    solver.ieps.field_z = full["z"]
    solver.update_tensors("ieps")


def plane_of(solver):
    """The mid-z `_Plane` used by the mode solver (gives the area elements dA_b, dA_c)."""
    zc = float(solver.grid.z[solver.Nz // 2])
    return _Plane(solver, np.array([0.0, 0.0, zc]), np.array([np.inf, np.inf, 0.0]))


def te00(solver, geom, n_modes=6, neff_target=None):
    """
    Fundamental TE mode (E mostly along x, confined in the rib), normalised to 1 W.

    Among the ``n_modes`` modes nearest ``neff_target`` returned by `solve_modes`, picks the one
    with the largest ``|E_x|^2`` fraction in the rib window. With electrodes, the slab under the
    gold guides TM-like metal-clad slab modes with a higher index than TE00; ``neff_target`` (from
    `te00_guess`) keeps the search next to TE00.
    """
    zc = float(solver.grid.z[solver.Nz // 2])
    modes = solve_modes(solver, FREQ_HZ, center=(0.0, 0.0, zc), size=(np.inf, np.inf, 0.0),
                        n_modes=n_modes, neff_target=neff_target)
    plane = plane_of(solver)
    xb, yb = modes[0].coords["Eb"]
    win = (np.abs(xb)[:, None] < 0.5 * geom.w_bottom) & ((yb > 0) & (yb < geom.t_film))[None, :]
    best, score = None, -1.0
    for m in modes:
        pb = np.abs(m.e["b"]) ** 2 * plane.dA_b
        pc = np.abs(m.e["c"]) ** 2 * plane.dA_c
        s = pb[win].sum() / (pb.sum() + pc.sum())
        if s > score:
            best, score = m, s
    best.rib_fraction = score
    return best


def te00_guess(geom, x, y, fills=None):
    """TE00 effective index without the electrodes (the top TE mode there), as a search shift."""
    ex, ey, ez = optical_permittivity(geom, x, y, "none", fills)
    return float(te00(optical_solver(x, y, ex, ey, ez), geom, n_modes=2).neff)


# ----------------------------------------------------------------------------------------------
# Electro-optic overlap
# ----------------------------------------------------------------------------------------------
def pockels_delta_eps(geom, x, y, rf, voltage_scale=1.0, include_r13=True, fills=None):
    """
    Relative-permittivity change of LiNbO3 on the optical edges for the RF field ``rf``.

    ``Delta eps_xx = -n_e^4 r33 E_x``, ``Delta eps_yy = Delta eps_zz = -n_o^4 r13 E_x`` (field
    along the crystal z axis = grid x); the RF ``E_y`` (along crystal x) acts through ``r22`` and
    ``r51``, which only couple TE to TM to first order and are omitted. The RF ``E_x`` is moved to
    the y-edges and nodes by averaging the neighbouring x-edges.
    """
    fx, fy, fz = ln_edge_fill(geom, x, y, fills)
    Ex = voltage_scale * rf["Ex"]  # (nx-1, ny)
    d_x = -(N_E**4) * R33_M_PER_V * Ex * fx
    # E_x at nodes: average of the x-edges left and right of the node
    Ex_n = np.zeros((x.size, y.size))
    Ex_n[1:-1] = 0.5 * (Ex[1:] + Ex[:-1])
    Ex_n[0], Ex_n[-1] = Ex[0], Ex[-1]
    Ex_y = 0.5 * (Ex_n[:, 1:] + Ex_n[:, :-1])  # on y-edges (nx, ny-1)
    r13 = R13_M_PER_V if include_r13 else 0.0
    d_y = -(N_O**4) * r13 * Ex_y * fy
    d_z = -(N_O**4) * r13 * Ex_n * fz
    return d_x, d_y, d_z


def perturbative_dneff(mode, plane, d_x, d_y):
    """
    First-order effective-index change ``dn = c eps0 / (4 P) sum Delta eps |e|^2 dA`` [-].

    Uses the transverse components only (the mode solver returns E_x, E_y; the longitudinal
    E_z term is checked against the exact re-solve instead). ``P = 1 W`` by normalisation.
    """
    eb, ec = mode.e["b"], mode.e["c"]
    s = np.sum(d_x * np.abs(eb[: d_x.shape[0], : d_x.shape[1]]) ** 2 * plane.dA_b[: d_x.shape[0], : d_x.shape[1]])
    s += np.sum(d_y * np.abs(ec[: d_y.shape[0], : d_y.shape[1]]) ** 2 * plane.dA_c[: d_y.shape[0], : d_y.shape[1]])
    return c * epsilon_0 * s / 4.0


def overlap_factors(geom, mode, plane, rf, voltage=1.0, fills=None):
    """
    Electro-optic overlap factors of the mode with the RF field for ``voltage`` across the gap.

    * ``gamma_pert``: defined by the first-order result
      ``dn_eff = -n_e^3 r33 Gamma V / (2 g)``, i.e.
      ``Gamma = (g/V) c eps0 n_e / (2P) sum_LN E_x^RF |e_x|^2 dA`` (includes the n_e/n_eff-type
      factor of the exact perturbation formula).
    * ``gamma_conv``: the conventional normalised-intensity overlap
      ``(g/V) sum_LN E_x^RF |e_x|^2 dA / sum_all |e|^2 dA``.
    """
    xn, yn = plane_coords(plane)
    fx, _, _ = ln_edge_fill(geom, xn, yn, fills)
    Ex = rf["Ex"]
    eb = mode.e["b"][: Ex.shape[0], : Ex.shape[1]]
    dAb = plane.dA_b[: Ex.shape[0], : Ex.shape[1]]
    num = np.sum(fx * Ex * np.abs(eb) ** 2 * dAb)
    tot = np.sum(np.abs(mode.e["b"]) ** 2 * plane.dA_b) + np.sum(np.abs(mode.e["c"]) ** 2 * plane.dA_c)
    g = geom.gap
    gamma_pert = (g / voltage) * c * epsilon_0 * N_E * num / 2.0
    gamma_conv = (g / voltage) * num / tot
    return gamma_pert, gamma_conv


def plane_coords(plane):
    """Node coordinates (x, y) of the solver grid behind a plane."""
    gr = plane.solver.grid
    return np.asarray(gr.x, float), np.asarray(gr.y, float)


def vpil_mzm_Vcm(dn_per_volt):
    """Push-pull Mach-Zehnder V_pi L [V cm] from |d n_eff / dV| per arm [1/V]."""
    return WAVELENGTH_M / (4.0 * abs(dn_per_volt)) * 100.0


def vpil_from_gamma_Vcm(gap, gamma):
    """V_pi L [V cm] of the push-pull MZM: lambda g / (2 n_e^3 r33 Gamma)."""
    return WAVELENGTH_M * gap / (2 * N_E**3 * R33_M_PER_V * gamma) * 100.0


# ----------------------------------------------------------------------------------------------
# Metal absorption
# ----------------------------------------------------------------------------------------------
def absorption_dB_per_cm(mode, plane, im_eps_x, im_eps_y, frequency=FREQ_HZ):
    """
    Power attenuation of a unit-power mode from an absorbing permittivity, first order [dB/cm].

    ``alpha = omega eps0 sum |Im eps| |e|^2 dA / (2 P)`` with ``P = 1 W`` (time-averaged absorbed
    power per unit length over the carried power). ``im_eps_x`` lives on the x-edges
    ``(nx-1, ny)`` and ``im_eps_y`` on the y-edges ``(nx, ny-1)`` of the plane.
    """
    ix, iy = np.abs(np.asarray(im_eps_x)), np.abs(np.asarray(im_eps_y))
    eb = mode.e["b"][: ix.shape[0], : ix.shape[1]]
    ec = mode.e["c"][: iy.shape[0], : iy.shape[1]]
    s = np.sum(ix * np.abs(eb) ** 2 * plane.dA_b[: ix.shape[0], : ix.shape[1]])
    s += np.sum(iy * np.abs(ec) ** 2 * plane.dA_c[: iy.shape[0], : iy.shape[1]])
    alpha = 2 * np.pi * frequency * epsilon_0 * s / 2.0
    return 10 * np.log10(np.e) * alpha / 100.0


def gold_loss_dB_per_cm(geom, mode, plane, x, y, fills=None):
    """
    Optical power loss from the gold electrodes, first order in ``Im eps_Au`` [dB/cm].

    Evaluated with a mode solved with ``Re eps_Au`` in the gold (skin depth resolved by the
    ``h_metal`` cells of `build_mesh`); the gold fill of each edge weights ``Im eps_Au``.
    """
    f = cell_fills(geom, x, y) if fills is None else fills
    au_x, au_y = edge_permittivity(x, y, f["au"])
    im = abs(np.imag(EPS_OPT_AU))
    return absorption_dB_per_cm(mode, plane, im * au_x, im * au_y)


# ----------------------------------------------------------------------------------------------
# One full analysis
# ----------------------------------------------------------------------------------------------
def analyse(geom, cpw=20, voltage=1.0, exact_volts=(1.0, 2.0), loss=False, h_metal=4e-9,
            keep_fields=False):
    """
    RF field, TE00 mode, overlap, V_pi L and (optionally) the gold loss for one cross-section.

    The exact check re-solves the mode with ``eps + Delta eps(V)`` for each voltage in
    ``exact_volts`` (r33 only, so that it tests the same physics as the transverse perturbation
    formula; the r13 share is reported separately).
    """
    x, y = build_mesh(geom, cpw)
    fills = cell_fills(geom, x, y)
    rf = rf_field(geom, x, y, voltage, fills)
    ex, ey, ez = optical_permittivity(geom, x, y, "pec", fills)
    solver = optical_solver(x, y, ex, ey, ez)
    mode = te00(solver, geom, neff_target=te00_guess(geom, x, y, fills))
    plane = plane_of(solver)
    d_x, d_y, d_z = pockels_delta_eps(geom, x, y, rf, 1.0 / voltage, include_r13=False, fills=fills)
    dn_pert = perturbative_dneff(mode, plane, d_x, d_y)
    d_x13, d_y13, d_z13 = pockels_delta_eps(geom, x, y, rf, 1.0 / voltage, include_r13=True, fills=fills)
    gp, gc = overlap_factors(geom, mode, plane, rf, voltage, fills)
    out = {
        "geometry": asdict(geom),
        "cpw": cpw,
        "nx": int(x.size),
        "ny": int(y.size),
        "h_fine_m": cell_size(cpw),
        "neff": float(mode.neff),
        "rib_fraction": float(mode.rib_fraction),
        "dn_per_volt_pert": float(dn_pert),
        "gamma_pert": float(gp),
        "gamma_conv": float(gc),
        "vpil_mzm_Vcm": vpil_mzm_Vcm(dn_pert),
        "vpil_from_gamma_Vcm": vpil_from_gamma_Vcm(geom.gap, gp),
        "E_center_over_V_per_g": float(_center_field(x, y, rf, geom) * geom.gap / voltage),
    }
    exact = []
    for V in exact_volts:
        s2 = optical_solver(x, y, ex + V * d_x, ey + V * d_y, ez + V * d_z)
        m2 = te00(s2, geom, neff_target=mode.neff)
        exact.append({"V": V, "dneff": float(m2.neff - mode.neff)})
    out["exact_r33"] = exact
    s3 = optical_solver(x, y, ex + d_x13, ey + d_y13, ez + d_z13)
    m3 = te00(s3, geom, neff_target=mode.neff)
    out["dn_per_volt_exact_r33_r13"] = float(m3.neff - mode.neff)
    if loss:
        out.update(loss_analysis(geom, cpw, h_metal, mode.neff))
    if keep_fields:
        out["_fields"] = {"x": x, "y": y, "rf": rf, "mode": mode, "plane": plane, "fills": fills}
    return out


def _center_field(x, y, rf, geom):
    """RF E_x at the rib centre (x = 0, mid film height) [V/m]."""
    xm = 0.5 * (x[1:] + x[:-1])
    i = int(np.argmin(np.abs(xm)))
    j = int(np.argmin(np.abs(y - 0.5 * geom.t_film)))
    return rf["Ex"][i, j]


def loss_analysis(geom, cpw, h_metal, neff_pec, n_modes=8):
    """Gold-loss solve on a mesh refined to ``h_metal`` at the electrode faces."""
    x, y = build_mesh(geom, cpw, h_metal=h_metal)
    fills = cell_fills(geom, x, y)
    ex, ey, ez = optical_permittivity(geom, x, y, "real", fills)
    solver = optical_solver(x, y, ex, ey, ez)
    mode = te00(solver, geom, n_modes=n_modes, neff_target=neff_pec)
    plane = plane_of(solver)
    return {
        "loss_dB_per_cm": float(gold_loss_dB_per_cm(geom, mode, plane, x, y, fills)),
        "neff_real_gold": float(mode.neff),
        "rib_fraction_real_gold": float(mode.rib_fraction),
        "loss_nx": int(x.size),
        "loss_ny": int(y.size),
        "h_metal_m": h_metal,
    }


def with_gap(geom, gap):
    """Copy of ``geom`` with another electrode gap [m]."""
    return replace(geom, gap=gap)
