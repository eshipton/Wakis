# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Shared model for Tutorial 3.15 (silicon-organic hybrid slot electro-optic modulator).

Used by the notebook (``soh_slot_modulator.py``), the Batch sweeps (``run_sweeps.py``), the
time-domain cross-check (``td_check.py``) and ``tests/test_tut_03_15_soh_slot_modulator.py``.
The generic pieces (graded meshes, the z-uniform optical `SolverFIT3D`, the perturbation and
absorption formulas) are imported from Tutorial 3.14's ``eo_model``; this module adds the slot
geometry, the conductor-rail electrostatics, the poled-polymer Pockels tensor, the free-carrier
absorption of the doped silicon and the RC time constant.

Cross-section (grid frame)
--------------------------
* ``x``: horizontal, across the slot; ``y``: vertical; ``z``: propagation.
* ``y = 0`` is the top of the buried oxide (BOX). Two Si rails of width ``w_rail`` and height
  ``h_rail`` sit at ``w_slot/2 <= |x| <= w_slot/2 + w_rail``; a Si slab of height ``h_slab``
  continues from each rail to the domain edge ``|x| = x_half`` (where the metal vias would be).
* The electro-optic (EO) polymer fills the slot and covers the chip (cladding) up to ``y_max``.

Material data (cited)
---------------------
* Si at 1550 nm: Sellmeier of Salzberg & Villa, JOSA 47, 244 (1957), doi:10.1364/JOSA.47.000244;
  SiO2: Malitson (1965) (both ``wakis.material_library``).
* EO polymer JRD1: refractive index ``n_EO = 1.81`` (Kieninger et al., CLEO 2017, paper STu3N.2,
  doi:10.1364/CLEO_SI.2017.STu3N.2); in-device figure of merit ``n^3 r33 = 2300 pm/V`` measured in a
  190 nm slot (Kieninger et al., Optica 5, 739 (2018), doi:10.1364/OPTICA.5.000739), so
  ``r33 = 2300 pm/V / n_EO^3``. Poled-polymer symmetry (C_inf_v): ``r13 = r33 / 3`` in the
  low-poling-field limit of the isotropic (thermodynamic) model, Singer, Kuzyk & Sohn, JOSA B 4,
  968 (1987), doi:10.1364/JOSAB.4.000968.
* Device geometry of Kieninger et al. (2018): rails 240 nm wide and 220 nm high, 70 nm slabs, slots
  150 and 190 nm; slab width 1.66 um from Zwickel et al., Opt. Express 28, 12951 (2020),
  doi:10.1364/OE.383120 (Fig. 10).
* Free-carrier absorption of n-type Si at 1550 nm: ``Delta alpha = 8.5e-18 cm^2 * N`` (Soref &
  Bennett, IEEE JQE 23, 123 (1987), doi:10.1109/JQE.1987.1073206). Electron mobility vs donor
  (phosphorus) concentration: Masetti, Severi & Solmi, IEEE TED 30, 764 (1983),
  doi:10.1109/T-ED.1983.21207, Table I.
* RF permittivity of the EO polymer: **not found in the cited sources**; the default
  ``EPS_RF_EO = n_EO^2`` (optical value, a lower bound) is an assumption, and every capacitance is
  also reported per unit of it (see the notebook).

Conventions
-----------
* Poled polymer: uniaxial with the axis ``a`` along the local poling field. In the poled frame
  ``Delta eta_par = r33 (E.a)``, ``Delta eta_perp = r13 (E.a)``; in the lab frame
  ``Delta eps_ij = -n^4 (E.a) [r13 delta_ij + (r33 - r13) a_i a_j]``. The RF field is produced by the
  same electrodes as the poling field, so ``a = +-E/|E|`` (parallel in one arm, antiparallel in the
  other: push-pull). We model the *parallel* arm, for which ``Delta n < 0`` for ``V > 0``.
* Push-pull MZM: ``V_pi L = lambda / (4 |d n_eff/dV|) = lambda w / (2 n^3 r33 Gamma)``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.constants import c, e as Q_E, epsilon_0  # noqa: E402

_HERE = Path(__file__).resolve().parent
_T314 = _HERE.parent / "03-14_tfln_eo_modulator"
if str(_T314) not in sys.path:
    sys.path.insert(0, str(_T314))

import eo_model as em14  # noqa: E402  (Tutorial 3.14: meshes, optical solver, perturbation formulas)

from wakis.electrostatics import (  # noqa: E402
    edge_fields_2d,
    edge_permittivity,
    electrostatic_energy_2d,
    laplacian_2d,
    solve_potential_2d,
)
from wakis.material_library import dispersive_lib  # noqa: E402
from wakis.mode_solver import solve_modes  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Material data
# ----------------------------------------------------------------------------------------------
WAVELENGTH_M = em14.WAVELENGTH_M
FREQ_HZ = em14.FREQ_HZ
K0 = 2 * np.pi / WAVELENGTH_M

EPS_OPT_SI = float(np.real(dispersive_lib["silicon"].epsilon(FREQ_HZ)))
N_SI = float(np.sqrt(EPS_OPT_SI))
EPS_OPT_SIO2 = em14.EPS_OPT_SIO2
N_EO = 1.81
"""Refractive index of JRD1 at 1550 nm (Kieninger et al., CLEO 2017)."""
EPS_OPT_EO = N_EO**2
N3R33_M_PER_V = 2300e-12
"""In-device n^3 r33 of JRD1 in a 190 nm slot (Kieninger et al., Optica 2018) [m/V]."""
R33_M_PER_V = N3R33_M_PER_V / N_EO**3
R13_OVER_R33 = 1.0 / 3.0
"""Low-poling-field isotropic model (Singer, Kuzyk & Sohn 1987)."""
EPS_RF_SIO2 = em14.EPS_RF_SIO2
EPS_RF_EO = EPS_OPT_EO
"""ASSUMPTION: RF permittivity of the EO polymer set to its optical value (no cited value)."""
ES_PAD_M = 4.0e-6
"""BOX / cladding extent of the electrostatic (capacitance) mesh [m]; the fringing field of the slabs
reaches microns into both, so the RC analysis uses this larger domain (convergence in ``domain.json``)."""

# Free carriers (n-type Si)
SOREF_ALPHA_N_CM2 = 8.5e-18
"""Soref & Bennett (1987) free-electron absorption at 1550 nm: Delta alpha [1/cm] = 8.5e-18 N [cm^-3]."""
MASETTI_P = {"mu0": 68.5, "mumax": 1414.0, "cr": 9.20e16, "alpha": 0.711, "mu1": 56.1, "cs": 3.41e20,
             "beta": 1.98}
"""Masetti et al. (1983) Table I, electrons in phosphorus-doped Si [cm^2/Vs, cm^-3]."""
EPS_STATIC_SI = 11.7
"""Static relative permittivity of Si, used only for the dielectric relaxation time (Sze & Ng, Physics of Semiconductor Devices)."""


def electron_mobility_cm2(n_cm3):
    """Electron mobility in P-doped Si at 300 K [cm^2/(V s)], Masetti et al. (1983) Eq. (1)."""
    p = MASETTI_P
    n = np.asarray(n_cm3, float)
    return p["mu0"] + (p["mumax"] - p["mu0"]) / (1 + (n / p["cr"]) ** p["alpha"]) - p["mu1"] / (
        1 + (p["cs"] / n) ** p["beta"])


def resistivity_ohm_m(n_cm3):
    """Resistivity of n-type Si [Ohm m] from rho = 1 / (q N mu)."""
    n = np.asarray(n_cm3, float)
    sigma_per_cm = Q_E * n * electron_mobility_cm2(n)  # S/cm
    return 1.0 / (sigma_per_cm * 100.0)


def fca_alpha_per_m(n_cm3):
    """Bulk free-electron power absorption coefficient at 1550 nm [1/m] (Soref & Bennett 1987)."""
    return SOREF_ALPHA_N_CM2 * np.asarray(n_cm3, float) * 100.0


def dielectric_relaxation_s(n_cm3):
    """Dielectric relaxation time eps_Si eps0 rho [s] of the doped Si (why it acts as a conductor)."""
    return EPS_STATIC_SI * epsilon_0 * resistivity_ohm_m(n_cm3)


# ----------------------------------------------------------------------------------------------
# Geometry and mesh
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    """Slot-waveguide cross-section [m] (Kieninger et al. 2018; Zwickel et al. 2020)."""

    w_slot: float = 190e-9  # swept
    w_rail: float = 240e-9
    h_rail: float = 220e-9
    h_slab: float = 70e-9
    w_slab: float = 1.66e-6  # rail edge to via (Zwickel et al. 2020, Fig. 10)
    y_min: float = -1.0e-6  # BOX below y = 0 (truncated; the real BOX is 2-3 um)
    y_max: float = 1.0e-6  # EO cladding above (assumed thickness, truncated)
    sidewall_deg: float = 0.0  # rail sidewall angle from the wafer normal (rails wider at the bottom)
    over_etch: float = 0.0  # depth of the EO-filled trench etched into the BOX under the slot [m]

    # ``w_slot`` and ``w_rail`` are measured at half the rail height (as in Kieninger et al. 2018,
    # Supplement 1); with ``sidewall_deg = 0`` and ``over_etch = 0`` the walls are vertical.

    @property
    def x_rail(self):
        """Outer edge of a rail [m]."""
        return 0.5 * self.w_slot + self.w_rail

    @property
    def x_half(self):
        return self.x_rail + self.w_slab

    @property
    def tan_wall(self):
        return float(np.tan(np.radians(self.sidewall_deg)))

    def half_slot(self, y):
        """Half slot width ``a(y)`` [m] at height ``y`` (inner rail walls; continued into the trench)."""
        return 0.5 * self.w_slot + (np.asarray(y, float) - 0.5 * self.h_rail) * self.tan_wall

    def rail_outer(self, y):
        """Outer rail edge ``|x|`` [m] at height ``y``."""
        return self.x_rail - (np.asarray(y, float) - 0.5 * self.h_rail) * self.tan_wall


KIENINGER_2018_SUPP = {
    "gamma_190nm": 0.208,  # Fig. S5 caption: Gamma = 0.208 +- 0.011 for n = 1.81 +- 0.1, w = 190 nm
    "dgamma_for_dn_0p1": 0.011,  # same caption
    "n3r33_pm_per_V": 2300.0,  # Eq. (S6) with their Gamma; main text p. 5, "(2300 +- 170) pm/V"
    "n3r33_slot_area_only_pm_per_V": 2700.0,  # Fig. S3(a): A_EO = slot + over-etch volume only
    "u_pi_V": 0.210,  # main text, Fig. 2 caption
    "length_mm": 1.5,  # main text p. 3 ("1.5 mm-long devices")
    "vpil_Vmm": 0.32,  # main text, Fig. 2 caption (rounded)
    "over_etch_measured_nm": (130.0, 20.0),  # Supplement p. 3 (FIB cross-section)
    "window_um": (0.9, 0.7),  # Fig. S3(b): A_EO width x height
    # Fig. S4 (Gamma vs slot width, n = 1.81), read off the published plot by eye (+-2 nm, +-0.001):
    "fig_s4_w_nm": (112.0, 153.0, 193.0, 235.0, 276.0, 317.0),
    "fig_s4_gamma": (0.2300, 0.2179, 0.2076, 0.1969, 0.1900, 0.1836),
}
"""Published numbers of Kieninger et al. (2018), Supplement 1 (CC BY 4.0, doi:10.6084/m9.figshare.6002063)."""

KIENINGER_2018_SIM = {"sidewall_deg": 5.0, "over_etch": 150e-9}
"""Cross-section details of the simulation model of Kieninger et al., Optica 5, 739 (2018), Supplement 1
(Fig. S2 caption and p. 3): slot over-etched by 150 nm into the BOX and filled with the EO material,
sidewalls inclined by 5 deg to the wafer normal, slot width measured at half the rail height."""


def cell_size(cpw):
    """Fine cell size [m]: ``cpw`` cells per wavelength in silicon (highest index)."""
    return WAVELENGTH_M / (N_SI * cpw)


def build_mesh(geom, cpw=20, n_slot=16, corner_refine=True, x_half=None):
    """
    Graded tensor grid with nodes on every interface.

    ``cpw`` cells per wavelength in Si around the waveguide; at least ``n_slot`` cells across the
    slot (cell ``min(h, w_slot / n_slot)``), extended a few cells into the rails; with
    ``corner_refine`` the slot cell size is also used next to ``y = 0`` and ``y = h_rail`` (rail
    corners, where the electrostatic field is singular).
    """
    g = geom
    h = cell_size(cpw)
    hs = min(h, g.w_slot / n_slot)
    xh = g.x_half if x_half is None else x_half
    a = 0.5 * g.w_slot
    tilt = (0.5 * g.h_rail + g.over_etch) * g.tan_wall  # lateral excursion of a tilted slot wall
    regions_x = [(-g.x_rail - 0.3e-6, g.x_rail + 0.3e-6, h), (-a - 3 * hs - tilt, a + 3 * hs + tilt, hs)]
    snaps_x = [0.0, -a, a, -g.x_rail, g.x_rail]
    x = em14.graded_nodes(-xh, xh, snaps_x, regions_x, 0.1e-6)
    regions_y = [(-0.4e-6, g.h_rail + 0.4e-6, h)]
    if corner_refine:
        regions_y += [(-2 * hs - g.over_etch, 2 * hs, hs), (g.h_rail - 2 * hs, g.h_rail + 2 * hs, hs)]
    snaps_y = [0.0, g.h_slab, g.h_rail] + ([-g.over_etch] if g.over_etch > 0 else [])
    y = em14.graded_nodes(g.y_min, g.y_max, snaps_y, regions_y, 0.1e-6)
    return x, y


_REGIONS = ("clad", "si", "box", "slot", "trench")


def _region_code(g, X, Y):
    """Region index (see ``_REGIONS``) of points ``(X, Y)``: EO cladding, Si, BOX, EO slot, EO trench."""
    ax = np.abs(X)
    a = g.half_slot(Y)
    rail = (ax > a) & (ax < g.rail_outer(Y)) & (Y > 0) & (Y < g.h_rail)
    slab = (ax > a) & (Y > 0) & (Y < g.h_slab)
    slot = (ax < a) & (Y > 0) & (Y < g.h_rail)
    trench = (ax < a) & (Y <= 0) & (Y > -g.over_etch)
    box = (Y < 0) & ~trench
    code = np.zeros(np.broadcast(X, Y).shape, int)
    code[rail | slab] = 1
    code[box] = 2
    code[slot] = 3
    code[trench] = 4
    return code


def cell_fills(geom, x, y, sub=None):
    """
    Area fractions of every primary cell (nx-1, ny-1) in each region of ``_REGIONS`` (sum = 1).

    Vertical walls and the horizontal interfaces coincide with nodes, so one sample per cell is exact
    (``sub = 1``); with tilted sidewalls the fractions are integrated with ``sub x sub`` samples.
    """
    g = geom
    if sub is None:
        sub = 1 if g.sidewall_deg == 0 else 8
    xc, yc = 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1])
    dx, dy = np.diff(x), np.diff(y)
    off = (np.arange(sub) + 0.5) / sub - 0.5
    acc = np.zeros((len(_REGIONS), xc.size, yc.size))
    for ox in off:
        for oy in off:
            code = _region_code(g, (xc + ox * dx)[:, None], (yc + oy * dy)[None, :])
            for k in range(len(_REGIONS)):
                acc[k] += code == k
    acc /= sub * sub
    return {r: acc[k] for k, r in enumerate(_REGIONS)}


def cell_masks(geom, x, y):
    """
    Boolean masks of the primary cells (nx-1, ny-1): 'si', 'box', 'eo', 'slot', 'trench', 'left'
    (majority region of each cell; staircase), plus the area fractions under 'fill' (`cell_fills`).
    """
    f = cell_fills(geom, x, y)
    stack = np.stack([f[r] for r in _REGIONS])
    major = np.argmax(stack, axis=0)
    xc = 0.5 * (x[1:] + x[:-1])
    si, box = major == 1, major == 2
    return {"si": si, "box": box, "eo": ~si & ~box, "slot": major == 3, "trench": major == 4,
            "left": np.broadcast_to(xc[:, None] < 0, si.shape), "fill": f}


# ----------------------------------------------------------------------------------------------
# Electrostatics: Si rails and slabs as conductors
# ----------------------------------------------------------------------------------------------
def rf_field(geom, x, y, voltage=1.0, eps_rf_eo=EPS_RF_EO, masks=None):
    """
    Quasi-static field with the left Si (rail + slab) at ``voltage`` and the right Si at 0.

    The doped Si is a conductor at the modulation frequency (its dielectric relaxation time is
    ~1e-13 s, see `dielectric_relaxation_s`): its nodes are fixed. The RC charging through the
    slabs is treated analytically (`rc_time_constant_s`).

    Returns ``phi``, ``Ex`` (nx-1, ny), ``Ey`` (nx, ny-1), ``eps_ex``, ``eps_ey``, the
    capacitance per length ``C_per_m`` [F/m] = 2 W' / V^2 and the ``fixed`` mask.
    """
    m = cell_masks(geom, x, y) if masks is None else masks
    eps_cell = np.where(m["box"], EPS_RF_SIO2, eps_rf_eo).astype(float)
    eps_cell = np.where(m["si"], 1.0, eps_cell)  # inside the conductor: irrelevant (no field)
    eps_ex, eps_ey = edge_permittivity(x, y, eps_cell)
    nx, ny = x.size, y.size
    fixed = np.zeros((nx, ny), bool)
    values = np.zeros((nx, ny))
    for side, v in ((True, voltage), (False, 0.0)):
        cells = m["si"] & (m["left"] == side)
        nodes = np.zeros((nx, ny), bool)
        nodes[:-1, :-1] |= cells
        nodes[1:, :-1] |= cells
        nodes[:-1, 1:] |= cells
        nodes[1:, 1:] |= cells
        fixed |= nodes
        values[nodes] = v
    phi = solve_potential_2d(x, y, eps_ex, eps_ey, fixed, values)
    Ex, Ey = edge_fields_2d(x, y, phi)
    W = electrostatic_energy_2d(x, y, eps_ex, eps_ey, phi)
    return {"phi": phi, "Ex": Ex, "Ey": Ey, "eps_ex": eps_ex, "eps_ey": eps_ey, "fixed": fixed,
            "C_per_m": 2 * W / voltage**2, "voltage": voltage}


def rf_field_dielectric_si(geom, x, y, voltage=1.0, eps_rf_eo=EPS_RF_EO, masks=None):
    """
    Same cross-section with *undoped* (dielectric, ``eps = 11.7``) Si and the voltage applied only at
    the via planes ``x = +-x_half`` over the slab height. This is the high-frequency limit
    ``omega tau_RC >> 1``, where the slabs cannot charge the slot: the voltage divides
    capacitively and the slot field collapses.
    """
    m = cell_masks(geom, x, y) if masks is None else masks
    eps_cell = np.where(m["box"], EPS_RF_SIO2, eps_rf_eo).astype(float)
    eps_cell = np.where(m["si"], EPS_STATIC_SI, eps_cell)
    eps_ex, eps_ey = edge_permittivity(x, y, eps_cell)
    nx, ny = x.size, y.size
    fixed = np.zeros((nx, ny), bool)
    values = np.zeros((nx, ny))
    slab_rows = (y >= 0) & (y <= geom.h_slab)
    fixed[0, slab_rows] = True
    values[0, slab_rows] = voltage
    fixed[-1, slab_rows] = True
    phi = solve_potential_2d(x, y, eps_ex, eps_ey, fixed, values)
    Ex, Ey = edge_fields_2d(x, y, phi)
    return {"phi": phi, "Ex": Ex, "Ey": Ey, "voltage": voltage}


def slot_centre_field(geom, x, y, rf):
    """E_x at the slot centre (x = 0, y = h_rail / 2) [V/m] (linear interpolation in y)."""
    xm = 0.5 * (x[1:] + x[:-1])
    i = int(np.argmin(np.abs(xm)))
    return float(np.interp(0.5 * geom.h_rail, y, rf["Ex"][i, :]))


def parallel_plate_C_per_m(geom, eps_rf_eo=EPS_RF_EO):
    """Parallel-plate slot capacitance eps0 eps h_rail / w_slot [F/m] (no fringing)."""
    return epsilon_0 * eps_rf_eo * geom.h_rail / geom.w_slot


# ----------------------------------------------------------------------------------------------
# Optical permittivity and mode
# ----------------------------------------------------------------------------------------------
def optical_permittivity(geom, x, y, masks=None, eps_eo=EPS_OPT_EO):
    """
    Edge permittivities (eps_x on x-edges, eps_y on y-edges, eps_z on nodes), isotropic media.

    Cells cut by a (near-vertical) tilted sidewall get the harmonic mean of their fill for the
    x component (field normal to the wall) and the arithmetic mean for y and z (tangential), the
    diagonal limit of the subpixel tensor average for a wall within a few degrees of the y axis.
    Cells that are not cut are unchanged (identical to the plain staircase for vertical walls).
    """
    m = cell_masks(geom, x, y) if masks is None else masks
    f = m["fill"]
    f_si, f_box = f["si"], f["box"]
    f_eo = 1.0 - f_si - f_box
    arith = f_si * EPS_OPT_SI + f_box * EPS_OPT_SIO2 + f_eo * eps_eo
    harm = 1.0 / (f_si / EPS_OPT_SI + f_box / EPS_OPT_SIO2 + f_eo / eps_eo)
    ex, _ = edge_permittivity(x, y, harm)
    _, ey = edge_permittivity(x, y, arith)
    ez = em14._node_average(x, y, arith)
    return ex, ey, ez


def mask_edge_fill(x, y, cell_mask):
    """Fill fraction of a cell mask on the x-edges, y-edges and nodes (same averaging as eps)."""
    f = np.asarray(cell_mask, float)
    fx, fy = edge_permittivity(x, y, f)
    return fx, fy, em14._node_average(x, y, f)


def slot_window(geom, mode):
    """Boolean window of the x-edge samples inside the slot."""
    xb, yb = mode.coords["Eb"]
    return (np.abs(xb)[:, None] < 0.5 * geom.w_slot) & ((yb > 0) & (yb < geom.h_rail))[None, :]


def te_slot_mode(solver, geom, n_modes=6, neff_target=None):
    """
    Quasi-TE slot mode normalised to 1 W: among the ``n_modes`` returned by `solve_modes`, the one
    with the largest fraction of ``|E|^2`` carried by ``E_x`` inside the slot. The fraction is
    stored as ``mode.slot_fraction``.
    """
    zc = float(solver.grid.z[solver.Nz // 2])
    modes = solve_modes(solver, FREQ_HZ, center=(0.0, 0.0, zc), size=(np.inf, np.inf, 0.0),
                        n_modes=n_modes, neff_target=neff_target)
    plane = em14.plane_of(solver)
    win = slot_window(geom, modes[0])
    best, score = None, -1.0
    for k, m in enumerate(modes):
        pb = np.abs(m.e["b"]) ** 2 * plane.dA_b
        pc = np.abs(m.e["c"]) ** 2 * plane.dA_c
        s = pb[win].sum() / (pb.sum() + pc.sum())
        if s > score:
            best, score, kbest = m, s, k
    best.slot_fraction = float(score)
    best.rank = int(kbest)
    best.all_neff = [float(m.neff) for m in modes]
    return best


def field_enhancement_ratio(geom, mode, x, y):
    """
    |E_x| on the first slot edge next to the left sidewall over |E_x| on the first rail edge,
    on the node row nearest ``y = h_rail / 2``. Tends to ``eps_Si / eps_EO`` (normal-D continuity,
    Almeida et al. 2004) as the cells shrink; the discrete error is O(h).
    """
    xm = 0.5 * (x[1:] + x[:-1])
    j = int(np.argmin(np.abs(y - 0.5 * geom.h_rail)))
    a = 0.5 * geom.w_slot
    i_slot = int(np.where(xm > -a)[0][0])
    i_rail = i_slot - 1
    ex = np.abs(mode.e["b"][:, j])
    return float(ex[i_slot] / ex[i_rail]), float(x[i_slot + 1] - x[i_slot]), float(x[i_rail + 1] - x[i_rail])


# ----------------------------------------------------------------------------------------------
# Pockels permittivity change of the poled polymer
# ----------------------------------------------------------------------------------------------
def _fields_at_all_samples(x, y, rf):
    """RF (E_x, E_y) on x-edges, y-edges and nodes (neighbour averages where not native)."""
    Ex, Ey = rf["Ex"], rf["Ey"]
    nx, ny = x.size, y.size
    Ex_n = np.zeros((nx, ny))
    Ex_n[1:-1] = 0.5 * (Ex[1:] + Ex[:-1])
    Ex_n[0], Ex_n[-1] = Ex[0], Ex[-1]
    Ey_n = np.zeros((nx, ny))
    Ey_n[:, 1:-1] = 0.5 * (Ey[:, 1:] + Ey[:, :-1])
    Ey_n[:, 0], Ey_n[:, -1] = Ey[:, 0], Ey[:, -1]
    on_x = (Ex, 0.5 * (Ey_n[1:] + Ey_n[:-1]))
    on_y = (0.5 * (Ex_n[:, 1:] + Ex_n[:, :-1]), Ey)
    on_n = (Ex_n, Ey_n)
    return on_x, on_y, on_n


def pockels_delta_eps(geom, x, y, rf, voltage_scale=1.0, model="slot", include_r13=True,
                      axis_from_field=True, masks=None):
    """
    Relative-permittivity change of the poled polymer on the optical samples (diagonal part).

    ``model='slot'``: only the polymer in the slot is poled (uniform r33). ``model='cladding'``:
    every polymer cell is poled with ``r(x) = r33 * min(1, |E_pol| / E_slot)`` (linear
    low-field poling regime, ``E_pol`` proportional to the RF field, normalised to the slot-centre
    field). ``model='kieninger'``: the poling model of Kieninger et al. (2018), Supplement 1, Eq. (S3):
    every polymer cell (slot, trench, cladding) is poled with ``r(x) = r33 |E_RF| / mean_slot |E_RF|``,
    uncapped, where the mean runs over the polymer between the rails (`mean_slot_field`). ``axis_from_field=False`` forces the poling axis along x (``Delta eps_xx = -n^4 r33
    E_x``), the textbook slot model used in the definition of Gamma. The off-diagonal
    ``Delta eps_xy`` (non-zero where the field is oblique) is dropped: the mode solver takes
    diagonal tensors.
    """
    m = cell_masks(geom, x, y) if masks is None else masks
    f = m["fill"]
    region = f["slot"] if model == "slot" else 1.0 - f["si"] - f["box"]
    fx, fy, fz = mask_edge_fill(x, y, region)
    on_x, on_y, on_n = _fields_at_all_samples(x, y, rf)
    r33 = R33_M_PER_V
    r13 = R13_OVER_R33 * r33 if include_r13 else 0.0
    e_ref = mean_slot_field(x, y, rf, f["slot"]) if model == "kieninger" else abs(slot_centre_field(geom, x, y, rf))
    n4 = N_EO**4
    out = []
    for (ex, ey), fill, comp in ((on_x, fx, "x"), (on_y, fy, "y"), (on_n, fz, "z")):
        ex = voltage_scale * ex
        ey = voltage_scale * ey
        mag = np.hypot(ex, ey)
        if model == "slot":
            scale = np.ones_like(mag)
        elif model == "kieninger":
            scale = mag / (voltage_scale * e_ref)
        else:
            scale = np.minimum(1.0, mag / (voltage_scale * e_ref))
        if axis_from_field:
            safe = np.where(mag > 0, mag, 1.0)
            if comp == "x":
                d = r13 * mag + (r33 - r13) * ex**2 / safe
            elif comp == "y":
                d = r13 * mag + (r33 - r13) * ey**2 / safe
            else:
                d = r13 * mag
        else:  # axis along +x, field component along the axis acts
            d = r33 * ex if comp == "x" else r13 * ex
        out.append(-n4 * d * scale * fill)
    return tuple(out)


def gamma_overlap(geom, mode, plane, rf, voltage=1.0, masks=None):
    """
    Electro-optic overlap of the slot model, defined by ``dn_eff = -n^3 r33 Gamma V / (2 w)``:
    ``Gamma = (w/V) c eps0 n_EO / (2P) sum_slot E_x^RF |e_x|^2 dA`` (``P = 1 W``). Also returns the
    conventional ``(w/V) sum_slot E_x^RF |e_x|^2 dA / sum |e|^2 dA``.
    """
    xn, yn = np.asarray(plane.solver.grid.x, float), np.asarray(plane.solver.grid.y, float)
    m = cell_masks(geom, xn, yn) if masks is None else masks
    fx, _, _ = mask_edge_fill(xn, yn, m["fill"]["slot"])
    Ex = rf["Ex"]
    eb = mode.e["b"][: Ex.shape[0], : Ex.shape[1]]
    dAb = plane.dA_b[: Ex.shape[0], : Ex.shape[1]]
    num = np.sum(fx * Ex * np.abs(eb) ** 2 * dAb)
    tot = np.sum(np.abs(mode.e["b"]) ** 2 * plane.dA_b) + np.sum(np.abs(mode.e["c"]) ** 2 * plane.dA_c)
    w = geom.w_slot
    return (w / voltage) * c * epsilon_0 * N_EO * num / 2.0, (w / voltage) * num / tot


def _cell_rf(rf):
    """RF (E_x, E_y) at the primary-cell centres (averages of the two edges on either side)."""
    return 0.5 * (rf["Ex"][:, 1:] + rf["Ex"][:, :-1]), 0.5 * (rf["Ey"][1:, :] + rf["Ey"][:-1, :])


def mean_slot_field(x, y, rf, slot_fill):
    """Area-weighted mean of ``|E_RF|`` over the polymer between the rails [V/m] (``|E_RF|_slot`` in Eq. S3)."""
    ex, ey = _cell_rf(rf)
    w = slot_fill * np.outer(np.diff(x), np.diff(y))
    return float(np.sum(np.hypot(ex, ey) * w) / np.sum(w))


def gamma_kieninger(geom, mode, plane, rf, region_fill, slot_fill, voltage=1.0, n_eo=N_EO, window=None):
    """
    Interaction factor of Kieninger et al., Optica 5, 739 (2018), Supplement 1, Eq. (S6):

    ``Gamma = (eps0 c n / 2P) int rho |E_RF|^2 / (mean_slot|E_RF| U / w) |E_opt|^2 cos^2(theta) dA``,

    i.e. the poling profile ``r33(x) = mean_r33 |E_RF| / mean_slot|E_RF|`` (Eq. S3, chromophores along the
    local RF/poling field) weighted by the optical field component along that axis. With
    ``|E_RF|^2 |e|^2 cos^2 = |E_RF . e|^2`` the integrand splits into ``E_x^2 |e_x|^2`` (on the x-edges),
    ``E_y^2 |e_y|^2`` (y-edges) and the cross term ``2 E_x E_y Re(e_x e_y*)`` (cell centres); the
    longitudinal optical component is orthogonal to the transverse RF field and drops out.

    ``region_fill`` (cells) is ``rho`` (EO material counted), ``slot_fill`` (cells) defines the mean slot
    field; ``window = (x_half_width, y_lo, y_hi)`` [m] limits the integration area (``A_EO``, Fig. S3).
    Returns ``(gamma, gamma_diagonal, mean_slot_field)``; ``P = 1 W`` by the mode normalisation.
    """
    xn, yn = np.asarray(plane.solver.grid.x, float), np.asarray(plane.solver.grid.y, float)
    rho = np.asarray(region_fill, float)
    if window is not None:
        xc, yc = 0.5 * (xn[1:] + xn[:-1]), 0.5 * (yn[1:] + yn[:-1])
        hw, ylo, yhi = window
        rho = rho * ((np.abs(xc)[:, None] < hw) & (yc[None, :] > ylo) & (yc[None, :] < yhi))
    e_bar = mean_slot_field(xn, yn, rf, slot_fill)
    fx, fy, _ = mask_edge_fill(xn, yn, rho)
    Ex, Ey = rf["Ex"], rf["Ey"]
    eb = mode.e["b"][: Ex.shape[0], : Ex.shape[1]]
    ec = mode.e["c"][: Ey.shape[0], : Ey.shape[1]]
    s_x = np.sum(fx * Ex**2 * np.abs(eb) ** 2 * plane.dA_b[: Ex.shape[0], : Ex.shape[1]])
    s_y = np.sum(fy * Ey**2 * np.abs(ec) ** 2 * plane.dA_c[: Ey.shape[0], : Ey.shape[1]])
    ex_c, ey_c = _cell_rf(rf)
    eb_c = 0.5 * (eb[:, 1:] + eb[:, :-1])
    ec_c = 0.5 * (ec[1:, :] + ec[:-1, :])
    dA = np.outer(np.diff(xn), np.diff(yn))
    s_xy = np.sum(rho * 2.0 * ex_c * ey_c * np.real(eb_c * np.conj(ec_c)) * dA)
    pre = c * epsilon_0 * n_eo / 2.0 * geom.w_slot / (voltage**2 * e_bar)
    return float(pre * (s_x + s_y + s_xy)), float(pre * (s_x + s_y)), e_bar


def analyse_kieninger(geom, cpw=20, n_slot=16, n_eo=N_EO, eps_rf_eo=EPS_RF_EO, exact_volts=0.05,
                      window=(0.45e-6, None, 0.7e-6)):
    """
    One cross-section evaluated with both overlap definitions, for the Gamma reconciliation with
    Kieninger et al. (2018).

    * ``gamma_ours``: this tutorial's slot model (`gamma_overlap`: E_x only, uniform r33, slot only).
    * ``gamma_k_*``: Eq. (S6) (`gamma_kieninger`) with rho = slot only, slot + trench, all polymer inside the
      ``A_EO`` window (0.9 um wide, 0.7 um high above the trench bottom when ``window[1]`` is None, Fig. S3b),
      and all polymer in the domain. ``*_diag`` drops the oblique cross term.
    * ``gamma_k_exact``: the diagonal Eq. (S6) model checked by an exact mode re-solve with the
      corresponding diagonal ``Delta eps`` (`pockels_delta_eps`, ``model='kieninger'``, no r13) at
      ``exact_volts``; ``gamma_k_r13``: the same poling profile with ``r13 = r33/3`` (first order).
    """
    x, y = build_mesh(geom, cpw, n_slot)
    m = cell_masks(geom, x, y)
    f = m["fill"]
    rf = rf_field(geom, x, y, 1.0, eps_rf_eo, m)
    ex, ey, ez = optical_permittivity(geom, x, y, m, eps_eo=n_eo**2)
    solver = em14.optical_solver(x, y, ex, ey, ez)
    mode = te_slot_mode(solver, geom)
    plane = em14.plane_of(solver)
    eo = 1.0 - f["si"] - f["box"]
    if window is not None and window[1] is None:
        window = (window[0], -geom.over_etch - 1e-12, window[2] - geom.over_etch)
    out = {"geometry": asdict(geom), "cpw": cpw, "n_slot": n_slot, "n_eo": n_eo, "eps_rf_eo": eps_rf_eo,
           "nx": int(x.size), "ny": int(y.size), "neff": float(mode.neff), "mode_rank": mode.rank,
           "window_m": list(window) if window is not None else None}
    g_ours, _ = gamma_overlap(geom, mode, plane, rf, 1.0, m)
    out["gamma_ours"] = float(g_ours) * n_eo / N_EO
    for key, rho, win in (("slot", f["slot"], None), ("slot_trench", f["slot"] + f["trench"], None),
                          ("window", eo, window), ("all", eo, None)):
        g, gd, e_bar = gamma_kieninger(geom, mode, plane, rf, rho, f["slot"], 1.0, n_eo, win)
        out[f"gamma_k_{key}"], out[f"gamma_k_{key}_diag"] = g, gd
    out["mean_slot_field_w_over_V"] = e_bar * geom.w_slot
    out["E_centre_w_over_V"] = slot_centre_field(geom, x, y, rf) * geom.w_slot
    # exact re-solve of the diagonal Eq. (S6) model (all polymer, no window, r13 = 0)
    if n_eo == N_EO:
        dxk, dyk, dzk = pockels_delta_eps(geom, x, y, rf, 1.0, "kieninger", include_r13=False, masks=m)
        dn_pert = em14.perturbative_dneff(mode, plane, dxk, dyk)
        s2 = em14.optical_solver(x, y, ex + exact_volts * dxk, ey + exact_volts * dyk, ez + exact_volts * dzk)
        m2 = te_slot_mode(s2, geom, n_modes=3, neff_target=mode.neff)
        to_gamma = 2.0 * geom.w_slot / (N3R33_M_PER_V * 1.0)
        out["gamma_k_pert_diag"] = float(-dn_pert * to_gamma)
        out["gamma_k_exact_diag"] = float(-(m2.neff - mode.neff) / exact_volts * to_gamma)
        dxr, dyr, _ = pockels_delta_eps(geom, x, y, rf, 1.0, "kieninger", include_r13=True, masks=m)
        out["gamma_k_r13_diag"] = float(-em14.perturbative_dneff(mode, plane, dxr, dyr) * to_gamma)
    return out


def vpil_mzm_Vmm(dn_per_volt):
    """Push-pull MZM V_pi L [V mm] from |d n_eff/dV| per arm [1/V]."""
    return WAVELENGTH_M / (4.0 * abs(dn_per_volt)) * 1e3


def vpil_from_gamma_Vmm(w_slot, gamma, n3r33=N3R33_M_PER_V):
    """V_pi L [V mm] = lambda w / (2 n^3 r33 Gamma) (Kieninger et al. 2018, Suppl.; Koos et al. 2016)."""
    return WAVELENGTH_M * w_slot / (2 * n3r33 * gamma) * 1e3


def gamma_from_vpil(w_slot, vpil_Vmm, n3r33=N3R33_M_PER_V):
    """Overlap implied by a measured V_pi L and an in-device n^3 r33 (inverse of the above)."""
    return WAVELENGTH_M * w_slot / (2 * n3r33 * vpil_Vmm * 1e-3)


# ----------------------------------------------------------------------------------------------
# Free-carrier absorption and RC time constant
# ----------------------------------------------------------------------------------------------
def fca_column_overlap(geom, mode, plane, x, y, masks=None):
    """
    Loss per unit bulk absorption, column by column of the Si: ``S_i`` [-] such that the mode's
    power attenuation is ``alpha_mode = sum_i alpha_bulk(N(x_i)) S_i`` for any lateral doping profile
    ``N(x)`` (uniform in y within the Si).

    From ``alpha = omega eps0 sum |Im eps| |e|^2 dA / (2P)`` with ``Im eps = n_Si alpha_bulk / k0``:
    ``S = c eps0 n_Si / (2P) sum_Si |e|^2 dA`` (transverse components; ``P = 1 W``). Columns are the
    x-edge columns ``i`` (x-edges) and node columns ``i`` (y-edges), returned with their x positions.
    """
    m = cell_masks(geom, x, y) if masks is None else masks
    fx, fy, _ = mask_edge_fill(x, y, m["si"])
    eb = mode.e["b"][: fx.shape[0], : fx.shape[1]]
    ec = mode.e["c"][: fy.shape[0], : fy.shape[1]]
    pre = c * epsilon_0 * N_SI / 2.0
    sx = pre * np.sum(fx * np.abs(eb) ** 2 * plane.dA_b[: fx.shape[0], : fx.shape[1]], axis=1)
    sy = pre * np.sum(fy * np.abs(ec) ** 2 * plane.dA_c[: fy.shape[0], : fy.shape[1]], axis=1)
    xm = 0.5 * (x[1:] + x[:-1])
    return np.concatenate([xm, x]), np.concatenate([sx, sy])


def doping_profile_cm3(geom, xpos, n_weak, n_heavy=None, w_weak=None):
    """Two-level lateral doping: ``n_weak`` in the rails and within ``w_weak`` of them, else ``n_heavy``."""
    if n_heavy is None or w_weak is None:
        return np.full_like(np.asarray(xpos, float), n_weak)
    d = np.abs(np.asarray(xpos, float)) - geom.x_rail
    return np.where(d <= w_weak, n_weak, n_heavy)


def fca_loss_dB_per_mm(geom, col_x, col_s, n_weak, n_heavy=None, w_weak=None):
    """Mode power loss from free carriers [dB/mm] for a lateral doping profile."""
    nprof = doping_profile_cm3(geom, col_x, n_weak, n_heavy, w_weak)
    alpha = np.sum(fca_alpha_per_m(nprof) * col_s)
    return 10 * np.log10(np.e) * alpha * 1e-3


def slab_resistance_ohm_m(geom, n_weak, n_heavy=None, w_weak=None, include_rail=True, n_pts=2001):
    """
    Resistance times length of one side (via -> slab -> rail) [Ohm m]:
    ``R' = int rho(x) dx / h_slab`` over the slab plus ``rho w_rail / h_rail`` for the rail (current
    crossing the rail laterally; an upper bound, it is small).
    """
    s = np.linspace(0.0, geom.w_slab, n_pts)
    nprof = doping_profile_cm3(geom, geom.x_rail + s, n_weak, n_heavy, w_weak)
    r = np.trapezoid(resistivity_ohm_m(nprof), s) / geom.h_slab
    if include_rail:
        r += float(resistivity_ohm_m(n_weak)) * geom.w_rail / geom.h_rail
    return float(r)


def rc_time_constant_s(C_per_m, R_side_ohm_m):
    """RC time constant of one arm: slot capacitance in series with the two slab resistances [s]."""
    return 2.0 * R_side_ohm_m * C_per_m


def conductor_charge_columns(geom, x, y, rf):
    """
    Charge per unit length on the left conductor (rail + slab at potential ``U``), summed over each
    node column [C/m]: ``q = K phi`` on the fixed nodes (Gauss's law on their dual cells, with
    ``K = G^T M_eps G``). Returns the column positions ``x`` [m] and charges; ``sum(q) = C' U``.
    """
    K = laplacian_2d(x, y, rf["eps_ex"], rf["eps_ey"])
    q = (K @ rf["phi"].ravel("F")).reshape(rf["phi"].shape, order="F")
    left = rf["fixed"] & (x[:, None] < 0)
    qcol = np.where(left, q, 0.0).sum(axis=1)
    keep = np.abs(qcol) > 0
    return x[keep], qcol[keep]


def resistance_to_via_ohm_m(geom, xpos, n_weak, n_heavy=None, w_weak=None):
    """
    Resistance x length [Ohm m] from the left via (``x = -x_half``) to the conductor column ``xpos``:
    through the slab (height ``h_slab``, two-level profile as `doping_profile_cm3`) and, inside the
    rail, laterally through the rail (height ``h_rail``, doping ``n_weak``).
    """
    g = geom
    xp = np.asarray(xpos, float)
    s = np.clip(xp + g.x_half, 0.0, g.w_slab)  # distance from the via along the slab
    rho_w = float(resistivity_ohm_m(n_weak))
    if n_heavy is None or w_weak is None:
        r = rho_w * s / g.h_slab
    else:
        rho_h = float(resistivity_ohm_m(n_heavy))
        s_h = g.w_slab - w_weak  # heavily doped part next to the via
        r = (rho_h * np.minimum(s, s_h) + rho_w * np.maximum(0.0, s - s_h)) / g.h_slab
    in_rail = np.clip(xp + g.x_rail, 0.0, g.w_rail)
    return r + rho_w * in_rail / g.h_rail


def elmore_tau_s(geom, q_x, q_col, n_weak, n_heavy=None, w_weak=None, voltage=1.0):
    """
    Elmore time constant (Elmore, J. Appl. Phys. 19, 55 (1948), doi:10.1063/1.1697872) of the
    distributed slot charging [s]: every charge element ``q_i`` of the
    left conductor is supplied through the resistance ``R(x_i)`` from its via, and (by symmetry) its
    image on the right conductor through the same resistance, so ``tau = 2 sum_i q_i R(x_i) / U``.
    It is the first moment of the RC step response and is <= ``2 R' C'``, which charges all of
    ``C'`` through the full slab.
    """
    r = resistance_to_via_ohm_m(geom, q_x, n_weak, n_heavy, w_weak)
    return float(2.0 * np.sum(np.asarray(q_col) * r) / voltage)


def f_rc_hz(tau_s):
    """RC corner 1 / (2 pi tau): slot voltage (and EOE electrical response) down by 3 dB [Hz]."""
    return 1.0 / (2 * np.pi * tau_s)


def rc_analysis(geom, cpw=20, n_slot=16, eps_rf=EPS_RF_EO, pad=ES_PAD_M):
    """
    Electrostatics on a mesh whose BOX and cladding extend ``pad`` below and above: capacitance per
    length ``C_per_m`` and the column charges of the left conductor (for the Elmore time constant).
    """
    g = replace(geom, y_min=-pad, y_max=pad)
    x, y = build_mesh(g, cpw, n_slot)
    rf = rf_field(g, x, y, 1.0, eps_rf)
    qx, qc = conductor_charge_columns(g, x, y, rf)
    return {"eps_rf": float(eps_rf), "pad_m": pad, "C_per_m": rf["C_per_m"], "q_x": qx, "q_col": qc,
            "q_rail_fraction": float(qc[qx > -geom.x_rail].sum() / qc.sum())}


def tradeoff_curve(row, n_weak_cm3, n_heavy_cm3=None, w_weak=None, eps_rf=EPS_RF_EO):
    """
    Free-carrier loss vs RC corner for a list of doping levels, from one ``analyse`` result ``row``
    (JSON or live). With ``n_heavy_cm3`` (array, same length) and ``w_weak`` the slab has the
    two-level profile of Zwickel et al. (2020). ``eps_rf`` picks the polymer RF permittivity
    (nearest stored value; default ``EPS_RF_EO``). The RC corner uses the Elmore time constant of the distributed
    charging (``f_rc_hz``) and, for comparison, the lumped bound ``2 R' C'`` (``f_rc_lumped_hz``).
    Returns also ``loss_dB_per_mm`` and ``a_vpil_VdB = loss * V_pi L`` [V dB] (length-independent).
    """
    geom = replace(Geometry(), **row["geometry"]) if isinstance(row["geometry"], dict) else row["geometry"]
    rcs = row["rc"]
    key = min(rcs, key=lambda k: abs(float(k) - eps_rf))
    rc = rcs[key]
    C = rc["C_per_m"]
    cx, cs = np.asarray(row["fca_col_x"]), np.asarray(row["fca_col_s"])
    nw = np.atleast_1d(np.asarray(n_weak_cm3, float))
    nh = [None] * nw.size if n_heavy_cm3 is None else np.atleast_1d(np.asarray(n_heavy_cm3, float))
    f, fl, a = [], [], []
    for k in range(nw.size):
        tau = elmore_tau_s(geom, rc["q_x"], rc["q_col"], nw[k], nh[k], w_weak)
        f.append(f_rc_hz(tau))
        fl.append(f_rc_hz(rc_time_constant_s(C, slab_resistance_ohm_m(geom, nw[k], nh[k], w_weak))))
        a.append(fca_loss_dB_per_mm(geom, cx, cs, nw[k], nh[k], w_weak))
    a = np.array(a)
    return {"f_rc_hz": np.array(f), "f_rc_lumped_hz": np.array(fl), "loss_dB_per_mm": a,
            "a_vpil_VdB": a * row["vpil_Vmm"], "C_per_m": C, "eps_rf": float(key)}


# ----------------------------------------------------------------------------------------------
# One full analysis
# ----------------------------------------------------------------------------------------------
def analyse(geom, cpw=20, n_slot=16, exact_volts=(0.05,), keep_fields=False, eps_rf_list=(EPS_RF_EO,),
            corner_refine=True):
    """RF field and capacitance, TE slot mode, enhancement ratio, Gamma, V_pi L (pert. and exact), FCA overlap."""
    x, y = build_mesh(geom, cpw, n_slot, corner_refine)
    masks = cell_masks(geom, x, y)
    rf = rf_field(geom, x, y, 1.0, EPS_RF_EO, masks)
    rcs = {f"{e:.6g}": rc_analysis(geom, cpw, n_slot, e) for e in eps_rf_list}
    ex, ey, ez = optical_permittivity(geom, x, y, masks)
    solver = em14.optical_solver(x, y, ex, ey, ez)
    mode = te_slot_mode(solver, geom)
    plane = em14.plane_of(solver)
    ratio, h_in, h_out = field_enhancement_ratio(geom, mode, x, y)
    gp, gc = gamma_overlap(geom, mode, plane, rf, 1.0, masks)
    # textbook slot model (axis along x, r33 only) -> perturbation = Gamma definition
    dx0, dy0, dz0 = pockels_delta_eps(geom, x, y, rf, 1.0, "slot", include_r13=False, axis_from_field=False,
                                      masks=masks)
    dn_x = em14.perturbative_dneff(mode, plane, dx0, dy0)
    # full poled-tensor slot model (axis along the local field, r33 and r13)
    dxf, dyf, dzf = pockels_delta_eps(geom, x, y, rf, 1.0, "slot", masks=masks)
    dn_full = em14.perturbative_dneff(mode, plane, dxf, dyf)
    # poled cladding variant
    dxc, dyc, dzc = pockels_delta_eps(geom, x, y, rf, 1.0, "cladding", masks=masks)
    dn_clad = em14.perturbative_dneff(mode, plane, dxc, dyc)
    col_x, col_s = fca_column_overlap(geom, mode, plane, x, y, masks)
    pb = np.abs(mode.e["b"]) ** 2 * plane.dA_b
    pc = np.abs(mode.e["c"]) ** 2 * plane.dA_c
    fxs, fys, _ = mask_edge_fill(x, y, masks["fill"]["slot"])
    out = {
        "geometry": asdict(geom),
        "cpw": cpw,
        "n_slot": n_slot,
        "nx": int(x.size),
        "ny": int(y.size),
        "h_slot_m": float(min(cell_size(cpw), geom.w_slot / n_slot)),
        "neff": float(mode.neff),
        "mode_rank": mode.rank,
        "neff_list": mode.all_neff,
        "slot_fraction_Ex2": mode.slot_fraction,
        "slot_power_fraction_E2": float((np.sum(fxs * pb[: fxs.shape[0], : fxs.shape[1]])
                                         + np.sum(fys * pc[: fys.shape[0], : fys.shape[1]])) / (pb.sum() + pc.sum())),
        "enhancement_ratio": ratio,
        "enhancement_ratio_exact": EPS_OPT_SI / EPS_OPT_EO,
        "E_centre_w_over_V": slot_centre_field(geom, x, y, rf) * geom.w_slot,
        "C_per_m": (rcs[f"{EPS_RF_EO:.6g}"] if f"{EPS_RF_EO:.6g}" in rcs else rc_analysis(geom, cpw, n_slot))["C_per_m"],
        "C_optical_domain_per_m": rf["C_per_m"],
        "C_pp_per_m": parallel_plate_C_per_m(geom),
        "C_per_m_vs_eps": {k: v["C_per_m"] for k, v in rcs.items()},
        "rc": rcs,
        "gamma_pert": float(gp),
        "gamma_conv": float(gc),
        "dn_per_volt_x_r33": float(dn_x),
        "dn_per_volt_full": float(dn_full),
        "dn_per_volt_cladding": float(dn_clad),
        "vpil_Vmm": vpil_mzm_Vmm(dn_x),
        "vpil_full_Vmm": vpil_mzm_Vmm(dn_full),
        "vpil_cladding_Vmm": vpil_mzm_Vmm(dn_clad),
        "vpil_from_gamma_Vmm": vpil_from_gamma_Vmm(geom.w_slot, gp),
        "fca_col_x": col_x,
        "fca_col_s": col_s,
    }
    exact = []
    for V in exact_volts:
        s2 = em14.optical_solver(x, y, ex + V * dx0, ey + V * dy0, ez + V * dz0)
        m2 = te_slot_mode(s2, geom, n_modes=3, neff_target=mode.neff)
        exact.append({"V": V, "dneff": float(m2.neff - mode.neff)})
    out["exact_x_r33"] = exact
    s3 = em14.optical_solver(x, y, ex + dxf, ey + dyf, ez + dzf)
    m3 = te_slot_mode(s3, geom, n_modes=3, neff_target=mode.neff)
    out["dn_per_volt_exact_full"] = float(m3.neff - mode.neff)
    if keep_fields:
        out["_fields"] = {"x": x, "y": y, "rf": rf, "mode": mode, "plane": plane, "masks": masks,
                          "eps": (ex, ey, ez)}
    return out


def with_slot(geom, w_slot):
    """Copy of ``geom`` with another slot width [m]."""
    return replace(geom, w_slot=w_slot)
