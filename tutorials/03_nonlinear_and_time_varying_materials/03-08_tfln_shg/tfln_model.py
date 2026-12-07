# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tutorial 3.8 model: second-harmonic generation in an X-cut thin-film lithium niobate (TFLN) ridge.

Frames and conventions
----------------------
* Grid frame: ``x`` lateral (in the film plane, across the ridge), ``y`` vertical (film normal), ``z``
  propagation. X-cut film with TE propagation along crystal ``Y``: crystal ``X`` (film normal) = grid ``y``,
  crystal ``Y`` = grid ``z``, crystal ``Z`` (optic axis) = grid ``x``. The crystal-to-grid rotation has the
  crystal axes as columns, ``R = [e_y, e_z, e_x]`` (a cyclic permutation, det R = +1).
* TE modes (dominant ``E_x``) see ``n_e`` and are coupled by ``d33`` (``d_ZZZ``).
* Phasors ``exp(+i omega t)`` (as in ``wakis.chi2``); modes normalised to 1 W,
  ``1/2 Re int e x h^* . z dA = 1``.

Physics (derived in the notebook)
---------------------------------
Undepleted coupled-mode theory with 1-W modes, ``E = sum_m a_m(z) e_m(x, y) exp(-i beta_m z)``:

    da_2/dz = -i (omega eps_0 / 2) O a_1^2 exp(+i dbeta z),   dbeta = beta_2 - 2 beta_1,   O = int s(z) sum_ijk d_ijk e2_i^* e1_j e1_k dA,

so the phase-matched normalised efficiency is ``eta = P_2/(P_1^2 L^2) = (omega eps_0 |O| / 2)^2`` [1/(W m^2)];
first-order QPM with duty D multiplies it by ``(2 sin(pi D)/pi)^2``. ``omega`` is the pump angular frequency.
For a uniform plane wave in area A this reduces to the textbook ``2 omega^2 d^2/(eps_0 c^3 n_1^2 n_2 A)``
(Wang et al. 2018, Eq. 1; Boyd, Ch. 2).

Material data (cited, nothing fitted)
-------------------------------------
* n_e, n_o: Zelmon, Small & Jundt (1997), doi:10.1364/JOSAB.14.003319, congruent LiNbO3, via
  ``wakis.material_library`` keys ``'linbo3 e'`` / ``'linbo3 o'``.
* SiO2: Malitson (1965), doi:10.1364/JOSA.55.001205, ``wakis.dispersive.dispersive_lib['fused silica']``.
* d33 = 20.6 pm/V (|d33|, 1.52 um fundamental, congruent): Schiek & Pertsch (2012), doi:10.1364/OME.2.000126.
* d31 = 4.6 pm/V at 1.064 um (congruent): Shoji et al. (1997), doi:10.1364/JOSAB.14.002268; scaled to the
  pump wavelength with Miller's rule (``miller_factor``). Shoji's 1.313 um values (d33 = 19.5, d31 = 3.2 pm/V;
  Schiek 2012 notes that d31 near 1.32 um is disputed) and d33 = 25.2 pm/V at 1.064 um are Miller-scaled as
  cross-checks only.
* d22 = 2.2 pm/V: the value used by Wang et al. (2018) (their refs [1, 7]); it only couples the small
  longitudinal / vertical field components and is reported separately.

Geometry (Wang et al., Optica 5, 1438 (2018), doi:10.1364/OPTICA.5.001438)
---------------------------------------------------------------------------
Film 600 nm, top width 1440 nm, air cladding, SiO2 below, period ~4.1 um, 4 mm length. The etch depth and
sidewall angle are NOT reported in that paper: ``ETCH_M`` and ``SIDEWALL_DEG`` are assumptions of this
tutorial and are swept in ``geometry_sweep``.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import epsilon_0

import wakis
from wakis.chi2 import point_group_d, rotate_chi2, voigt_to_chi2
from wakis.dispersive import dispersive_lib
from wakis.material_library import dispersive_lib as material_lib
from wakis.mode_solver import _difference, _Plane, solve_modes
from wakis.templates.photonics import PolySlab
from wakis.templates.shapes import assign_materials

# ------------------------------------------------------------------ literature numbers (cited above)
FILM_M = 600e-9  # Wang 2018: device-layer thickness
TOP_WIDTH_M = 1440e-9  # Wang 2018: top width of the measured 2600 %/W/cm^2 device
TOP_WIDTH_ALT_M = 1380e-9  # Wang 2018: second device (2300 %/W/cm^2)
PERIOD_WANG_M = 4.1e-6  # Wang 2018: SEM-measured poling period
DUTY_WANG = 0.39  # Wang 2018: SEM-measured duty cycle (~39 %)
LENGTH_WANG_M = 4e-3  # Wang 2018: poled length
ETA_WANG_MEASURED = 2600.0  # %/W/cm^2, Wang 2018 (1440 nm device)
ETA_WANG_MEASURED_ALT = 2300.0  # %/W/cm^2, Wang 2018 (1380 nm device)
ETA_WANG_THEORY_IDEAL = (
    4500.0  # %/W/cm^2, Wang 2018 Fig. 3(c) ideal sinc peak (d33 = 25 pm/V)
)
D33_WANG_PM_V = 25.0  # Wang 2018 used d33 = 25 pm/V
D31_WANG_PM_V = 4.6
D22_PM_V = 2.2  # Wang 2018 (their refs [1, 7])

D33_SCHIEK_PM_V = 20.6  # Schiek & Pertsch 2012, |d33| at 1.52 um
LAM_SCHIEK_M = 1.52e-6
D33_SHOJI_1064_PM_V = 25.2  # Shoji 1997, congruent, 1.064 um
D31_SHOJI_1064_PM_V = (
    4.6  # Shoji 1997, congruent, 1.064 um (confirmed by later work, Schiek 2012 intro)
)
LAM_SHOJI_M = 1.064e-6
D33_SHOJI_1313_PM_V = 19.5  # Shoji 1997, congruent, 1.313 um
D31_SHOJI_1313_PM_V = (
    3.2  # Shoji 1997, congruent, 1.313 um (Schiek 2012: d31 near 1.32 um is disputed)
)
LAM_SHOJI_1313_M = 1.313e-6

# ------------------------------------------------------------------ assumptions of this tutorial
ETCH_M = 300e-9  # ASSUMED (not reported by Wang 2018); swept in geometry_sweep
SIDEWALL_DEG = 65.0  # ASSUMED wall angle from the horizontal; swept in geometry_sweep
LAM_PUMP_M = 1550e-9  # nominal pump

# crystal axes as columns in the grid frame: X -> y, Y -> z, Z -> x
R_XCUT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


# ================================================================== materials
def eps_ln(wavelength_m):
    """Congruent LiNbO3 (n_e^2, n_o^2) at ``wavelength_m`` [m], Zelmon 1997 [-]."""
    f = c_light / wavelength_m
    e = float(np.real(material_lib["linbo3 e"].epsilon(f)))
    o = float(np.real(material_lib["linbo3 o"].epsilon(f)))
    return e, o


def eps_sio2(wavelength_m):
    """Fused silica n^2 at ``wavelength_m`` [m], Malitson 1965 [-]."""
    return float(
        np.real(dispersive_lib["fused silica"].epsilon(c_light / wavelength_m))
    )


def miller_factor(lam_from_m, lam_to_m, comp="33"):
    """
    Miller's-rule ratio d(lam_to)/d(lam_from) for SHG [-].

    Miller: d_ijk(2w; w, w) = Delta * chi_ii(2w) chi_jj(w) chi_kk(w) with a dispersion-free Delta, so
    d33 ~ chi_e(2w) chi_e(w)^2 and d31 (P_Z from E_X E_X) ~ chi_e(2w) chi_o(w)^2, chi = n^2 - 1 (Zelmon).
    """

    def prod(lam):
        e2, _ = eps_ln(0.5 * lam)
        e1, o1 = eps_ln(lam)
        chi_in = (e1 - 1.0) if comp == "33" else (o1 - 1.0)
        return (e2 - 1.0) * chi_in**2

    return prod(lam_to_m) / prod(lam_from_m)


def d_coefficients_pm_V(wavelength_m=LAM_PUMP_M):
    """
    d33, d31, d22 [pm/V] at the pump ``wavelength_m`` and the Miller cross-check.

    d33: Schiek 2012 at 1.52 um, Miller-moved to ``wavelength_m`` (a 2 % shift at most over 1.5-1.6 um).
    d31: Shoji 1997 at 1.064 um, Miller-scaled. d22: as used by Wang 2018 (not scaled). The other entries are
    Miller cross-checks of Shoji's 1.064 um and 1.313 um values (not used).
    """
    d33 = D33_SCHIEK_PM_V * miller_factor(LAM_SCHIEK_M, wavelength_m, "33")
    d31 = D31_SHOJI_1064_PM_V * miller_factor(LAM_SHOJI_M, wavelength_m, "31")
    return {
        "d33": d33,
        "d31": d31,
        "d22": D22_PM_V,
        "d33_shoji1064_miller": D33_SHOJI_1064_PM_V
        * miller_factor(LAM_SHOJI_M, wavelength_m, "33"),
        "d33_shoji1313_miller": D33_SHOJI_1313_PM_V
        * miller_factor(LAM_SHOJI_1313_M, wavelength_m, "33"),
        "d31_shoji1313_miller": D31_SHOJI_1313_PM_V
        * miller_factor(LAM_SHOJI_1313_M, wavelength_m, "31"),
    }


def chi2_grid(d33_pm_V, d31_pm_V, d22_pm_V):
    """3m chi^(2) = 2 d [m/V] (Kleinman: d15 = d31) rotated into the grid frame of the X-cut film."""
    d = point_group_d(
        "3m", d33=d33_pm_V * 1e-12, d31=d31_pm_V * 1e-12, d22=d22_pm_V * 1e-12
    )
    return rotate_chi2(voigt_to_chi2(d), R_XCUT)


# ================================================================== geometry
def ridge_polygons(
    film_m=FILM_M,
    top_width_m=TOP_WIDTH_M,
    etch_m=ETCH_M,
    sidewall_deg=SIDEWALL_DEG,
    x_far=1e-3,
):
    """
    Cross-section polygons (x, y) [m]: silica (y < 0), LN slab (0 < y < film - etch), LN ridge trapezoid,
    and ``ln`` = slab + ridge as one polygon (the one used for the materials).

    The wall angle is measured from the horizontal (90 deg = vertical walls).
    """
    t_slab = film_m - etch_m
    run = etch_m / np.tan(np.deg2rad(sidewall_deg))
    half_top = 0.5 * top_width_m
    box = np.array([[-x_far, -x_far], [x_far, -x_far], [x_far, 0.0], [-x_far, 0.0]])
    slab = (
        np.array([[-x_far, 0.0], [x_far, 0.0], [x_far, t_slab], [-x_far, t_slab]])
        if t_slab > 0
        else None
    )
    ridge = np.array(
        [
            [-half_top - run, t_slab],
            [half_top + run, t_slab],
            [half_top, film_m],
            [-half_top, film_m],
        ]
    )
    # One LN polygon (slab + ridge): two touching shapes would average the LN/LN interface under the ridge
    # as if it were an LN/air face.
    if t_slab > 0:
        ln = np.array(
            [
                [-x_far, 0.0],
                [x_far, 0.0],
                [x_far, t_slab],
                [half_top + run, t_slab],
                [half_top, film_m],
                [-half_top, film_m],
                [-half_top - run, t_slab],
                [-x_far, t_slab],
            ]
        )
    else:
        ln = ridge
    return {"box": box, "slab": slab, "ridge": ridge, "ln": ln}


# ================================================================== cross-section FIT solver
class CrossSection:
    """
    A thin FIT domain (3 cells of size h along z, periodic) holding the ridge cross-section, used for the eigenmodes.

    Parameters
    ----------
    h_m : float
        Transverse cell size [m] (uniform mesh).
    half_width_m, y_below_m, y_above_m : float
        Domain extents [m]: x in [-half_width, half_width], y in [-y_below, film + y_above]. PEC walls.
    geometry : dict
        Keyword arguments of `ridge_polygons`.
    transverse_bc : {'pec', 'periodic'}
        Boundary on the x and y faces ('periodic' is used by the plane-wave test of the overlap).
    """

    def __init__(
        self,
        h_m,
        half_width_m=2.5e-6,
        y_below_m=1.2e-6,
        y_above_m=1.0e-6,
        geometry=None,
        transverse_bc="pec",
    ):
        self.geometry = dict(geometry or {})
        film = self.geometry.get("film_m", FILM_M)
        nx = int(round(2 * half_width_m / h_m))
        ny = int(round((y_below_m + film + y_above_m) / h_m))
        self.h = h_m
        y0 = -y_below_m
        self.grid = wakis.GridFIT3D(
            -0.5 * nx * h_m,
            0.5 * nx * h_m,
            y0,
            y0 + ny * h_m,
            0.0,
            3 * h_m,
            nx + 1,
            ny + 1,
            4,
            verbose=0,
        )  # N* count nodes: nx, ny, 3 cells of size h
        self.solver = wakis.SolverFIT3D(
            self.grid,
            bc_low=[transverse_bc, transverse_bc, "periodic"],
            bc_high=[transverse_bc, transverse_bc, "periodic"],
            verbose=0,
        )
        polys = ridge_polygons(**self.geometry)
        zl, zh = -1.0, 1.0
        self._shapes = {k: PolySlab(polys[k], zl, zh, 1.0) for k in ("box", "ln")}
        self.center = (0.0, 0.0, 1.5 * h_m)
        self.size = (np.inf, np.inf, 0.0)
        self._ieps0 = np.asarray(self.solver.ieps.toarray(), dtype=float).copy()

    def set_materials(self, eps_e, eps_o, eps_box, chi_ln_zero=False):
        """Kottke-averaged ieps, component by component: LN uses eps_e on x edges and eps_o on y, z edges."""
        s = self.solver
        N = s.N
        out = np.empty(3 * N)
        for comps, eps_ln_val in (((0,), eps_e), ((1, 2), eps_o)):
            s.ieps.fromarray(self._ieps0.copy())
            shapes = [self._shapes["box"]]
            shapes[0].material = float(eps_box)
            self._shapes["ln"].material = float(eps_ln_val)
            shapes.append(self._shapes["ln"])
            s._assigned_structures = []
            assign_materials(s, shapes, 1.0)
            arr = np.asarray(s.ieps.toarray(), dtype=float)
            for cpt in comps:
                out[cpt * N : (cpt + 1) * N] = arr[cpt * N : (cpt + 1) * N]
        s.ieps.fromarray(out)
        if not s.activate_cpml:
            s.update_tensors("ieps")
        return out

    def set_wavelength(self, wavelength_m):
        """Write the Zelmon / Malitson permittivities at ``wavelength_m`` into the solver."""
        e, o = eps_ln(wavelength_m)
        return self.set_materials(e, o, eps_sio2(wavelength_m))

    def ln_fill_cells(self):
        """LN volume fraction of each primary cell of the port plane, shape (Nx-1, Ny-1) [-]."""
        x, y = self.grid.x, self.grid.y
        xc, yc = 0.5 * (x[:-1] + x[1:]), 0.5 * (y[:-1] + y[1:])
        X, Y = np.meshgrid(xc, yc, indexing="ij")
        Z = np.full_like(X, self.center[2])
        H = np.full_like(X, self.h)
        return np.clip(self._shapes["ln"].fill(X, Y, Z, H, H, H, n_sub=8), 0.0, 1.0)

    def modes(self, frequency_hz, n_modes=1, neff_target=None):
        """Eigenmodes (`wakis.mode_solver.Mode`) at ``frequency_hz`` for the current materials."""
        return solve_modes(
            self.solver,
            frequency_hz,
            self.center,
            self.size,
            n_modes=n_modes,
            neff_target=neff_target,
        )

    def full_vector_cells(self, mode):
        """
        (E_x, E_y, E_z) of a mode averaged onto the primary cell centres, shape (3, Nx-1, Ny-1) [V/m per sqrt(W)].

        E_z comes from Ampere's law on the plane, E_z = ieps_z (d_x H_y - d_y H_x) / (i omega_t), with the
        same dual differences and discrete frequency as the eigenproblem (H averaged onto the E plane).
        """
        s = self.solver
        plane = _Plane(s, self.center, self.size)
        w_t = 2 / s.dt * np.sin(np.pi * mode.frequency * s.dt)
        _, V_b = _difference((plane.L_b, plane.tL_b), plane.periodic_b)
        _, V_c = _difference((plane.L_c, plane.tL_c), plane.periodic_c)
        import scipy.sparse as sp

        I_b, I_c = sp.identity(plane.n_b), sp.identity(plane.n_c)
        V_b, V_c = sp.kron(I_c, V_b), sp.kron(V_c, I_b)
        hb = mode.h_mean["b"].ravel("F")
        hc = mode.h_mean["c"].ravel("F")
        curl_a = V_b @ hc - V_c @ hb
        ea = (plane.ieps_a.ravel("F") * curl_a / (1j * w_t)).reshape(
            plane.n_b, plane.n_c, order="F"
        )
        eb, ec = mode.e["b"].copy(), mode.e["c"].copy()
        # periodic axes: the high node is a slave copy of node 0 (stored as zero); restore it before averaging
        if plane.periodic_b:
            eb[-1, :], ec[-1, :], ea[-1, :] = eb[0, :], ec[0, :], ea[0, :]
        if plane.periodic_c:
            eb[:, -1], ec[:, -1], ea[:, -1] = eb[:, 0], ec[:, 0], ea[:, 0]
        ex = 0.5 * (eb[:-1, :-1] + eb[:-1, 1:])
        ey = 0.5 * (ec[:-1, :-1] + ec[1:, :-1])
        ez = 0.25 * (ea[:-1, :-1] + ea[1:, :-1] + ea[:-1, 1:] + ea[1:, 1:])
        return np.stack([ex, ey, ez])

    def cell_area(self):
        """Primary cell areas of the port plane [m^2], shape (Nx-1, Ny-1)."""
        return np.outer(np.diff(self.grid.x), np.diff(self.grid.y))


# ================================================================== coupled-mode theory
def overlap_O(e1, e2, chi2, fill, dA):
    """O = int fill * sum_ijk d_ijk conj(e2_i) e1_j e1_k dA with d = chi2/2 [V^2/W^(3/2)]."""
    d = 0.5 * np.asarray(chi2)
    pnl = np.einsum("ijk,j...,k...->i...", d, e1, e1)
    return complex(np.sum(fill * dA * np.sum(np.conj(e2) * pnl, axis=0)))


def eta_from_overlap(omega_pump, ovl):
    """Phase-matched normalised SHG efficiency (omega eps_0 |O|/2)^2 [1/(W m^2)]."""
    return (0.5 * omega_pump * epsilon_0 * abs(ovl)) ** 2


def per_W_cm2(eta_SI):
    """Convert 1/(W m^2) to %/(W cm^2)."""
    return 100.0 * eta_SI * 1e-4


def qpm_factor(duty=0.5, order=1):
    """First-order QPM efficiency penalty (2 sin(m pi D)/(m pi))^2 [-]."""
    return (2.0 * np.sin(order * np.pi * duty) / (order * np.pi)) ** 2


def plane_wave_eta(omega, d_m_V, n1, n2, area_m2):
    """Textbook plane-wave/top-hat normalised efficiency 2 w^2 d^2/(eps0 c^3 n1^2 n2 A) [1/(W m^2)]."""
    return 2.0 * omega**2 * d_m_V**2 / (epsilon_0 * c_light**3 * n1**2 * n2 * area_m2)


def is_te00(e, te_min=0.7, node_free=0.8):
    """
    TE00 test on cell-centred fields (3, nx, ny): mostly E_x, and E_x without a sign change
    (|sum E_x| / sum |E_x| above ``node_free``) [-].
    """
    p = np.abs(e) ** 2
    te = float(np.sum(p[0]) / np.sum(p))
    ex = e[0]
    ref = ex.flat[np.argmax(np.abs(ex))]
    ex = np.real(ex * np.conj(ref) / abs(ref))
    return te > te_min and abs(np.sum(ex)) / np.sum(np.abs(ex)) > node_free


def is_tm00(e, tm_min=0.7, node_free=0.8):
    """TM00 test on cell-centred fields: mostly E_y, and E_y without a sign change [-]."""
    p = np.abs(e) ** 2
    frac = float(np.sum(p[1]) / np.sum(p))
    ey = e[1]
    ref = ey.flat[np.argmax(np.abs(ey))]
    ey = np.real(ey * np.conj(ref) / abs(ref))
    return frac > tm_min and abs(np.sum(ey)) / np.sum(np.abs(ey)) > node_free


def solve_pair(xs, lam_pump_m, d_pm_V=None, n_sh_modes=1, materials=None, n_search=6):
    """
    Pump TE00 at ``lam_pump_m`` and SH modes at ``lam_pump_m/2`` on cross-section ``xs``; CMT numbers.

    Parameters
    ----------
    materials : None or dict
        None: Zelmon/Malitson dispersion at each wavelength. A dict ``{'eps_e', 'eps_o', 'eps_box'}`` uses the
        same permittivities at both frequencies (the dispersion-free twin of the time-domain check).
    n_search : int
        Number of eigenmodes searched at each frequency; the TE00 mode is the first (highest n_eff) mode that
        passes `is_te00` (TM-like modes see n_o > n_e and can lie above it). Further SH modes follow in
        decreasing n_eff.

    Returns
    -------
    dict
        n_eff at w and 2w, QPM period, overlap terms and eta (phase matched, d33-only, full tensor).
    """
    d = d_coefficients_pm_V(lam_pump_m) if d_pm_V is None else dict(d_pm_V)
    f1 = c_light / lam_pump_m
    fill = xs.ln_fill_cells()
    dA = xs.cell_area()
    out = {"lam_pump_m": lam_pump_m, "d_pm_V": {k: float(v) for k, v in d.items()}}
    fields = {}
    for tag, f, nm in (("w", f1, 1), ("2w", 2 * f1, n_sh_modes)):
        if materials is None:
            xs.set_wavelength(c_light / f)
        else:
            xs.set_materials(
                materials["eps_e"], materials["eps_o"], materials["eps_box"]
            )
        ms = xs.modes(f, n_modes=n_search)
        pairs = [(m, xs.full_vector_cells(m)) for m in ms]
        te0 = [p for p in pairs if is_te00(p[1])]
        if not te0:
            raise RuntimeError(
                f"No TE00 mode found at {f:.4e} Hz among {len(pairs)} modes."
            )
        rest = [p for p in pairs if p is not te0[0]]
        fields[tag] = [te0[0]] + rest[: max(nm - 1, 0)]
    m1, e1 = fields["w"][0]
    chi_full = chi2_grid(d["d33"], d["d31"], d["d22"])
    chi_33 = chi2_grid(d["d33"], 0.0, 0.0)
    out["neff_w"] = float(m1.neff)
    sh = []
    for m2, e2 in fields["2w"]:
        O_full = overlap_O(e1, e2, chi_full, fill, dA)
        O_33 = overlap_O(e1, e2, chi_33, fill, dA)
        dn = float(m2.neff - m1.neff)
        frac_x = float(np.sum(np.abs(e2[0]) ** 2) / np.sum(np.abs(e2) ** 2))
        sh.append(
            {
                "neff": float(m2.neff),
                "te_fraction": frac_x,
                "period_m": float(lam_pump_m / (2 * dn)) if dn > 0 else float("nan"),
                "eta_pm_full_SI": eta_from_overlap(2 * np.pi * f1, O_full),
                "eta_pm_d33_SI": eta_from_overlap(2 * np.pi * f1, O_33),
                "O_full": [O_full.real, O_full.imag],
            }
        )
    out["sh_modes"] = sh
    out["te_fraction_w"] = float(np.sum(np.abs(e1[0]) ** 2) / np.sum(np.abs(e1) ** 2))
    sh0 = sh[0]
    out["neff_2w"] = sh0["neff"]
    out["period_m"] = sh0["period_m"]
    out["eta_pm_full_pct"] = per_W_cm2(sh0["eta_pm_full_SI"])
    out["eta_pm_d33_pct"] = per_W_cm2(sh0["eta_pm_d33_SI"])
    out["eta_qpm_full_pct"] = out["eta_pm_full_pct"] * qpm_factor(0.5)
    out["_fields"] = fields  # not JSON: stripped by the study runner
    return out


# ================================================================== time-domain FIT check (dispersion-free twin)
def twin_materials(lam_m=LAM_PUMP_M):
    """Frequency-independent twin: Zelmon n_e^2, n_o^2 and Malitson n^2 frozen at ``lam_m`` [-]."""
    e, o = eps_ln(lam_m)
    return {"eps_e": e, "eps_o": o, "eps_box": eps_sio2(lam_m)}


def twin_geometry():
    """Vertical-wall ridge (wall angle 90 deg) of the measured device, so every LN face lies on grid nodes."""
    return {
        "film_m": FILM_M,
        "top_width_m": TOP_WIDTH_M,
        "etch_m": ETCH_M,
        "sidewall_deg": 90.0,
    }


def twin_cross_section(h_m=30e-9, half_width_m=1.62e-6, y_pad_m=0.84e-6):
    """Cross-section of the time-domain twin (arithmetic averaging, faces on nodes)."""
    xs = CrossSection(
        h_m,
        half_width_m=half_width_m,
        y_below_m=y_pad_m,
        y_above_m=y_pad_m,
        geometry=twin_geometry(),
    )
    return xs


def _te00_index(modes, pol="TE"):
    """Index of the first TE00-like (pol='TE': E_x dominant) or TM00-like (pol='TM': E_y dominant) mode of a
    `solve_modes` list, with no sign change of the dominant component."""
    main, other = ("b", "c") if pol == "TE" else ("c", "b")
    for i, m in enumerate(modes):
        pm = np.sum(np.abs(m.e[main]) ** 2)
        po = np.sum(np.abs(m.e[other]) ** 2)
        ex = m.e[main]
        ref = ex.flat[np.argmax(np.abs(ex))]
        ex = np.real(ex * np.conj(ref) / abs(ref))
        if pm / (pm + po) > 0.7 and abs(np.sum(ex)) / np.sum(np.abs(ex)) > 0.8:
            return i
    raise RuntimeError(f"no {pol}00 mode")


class LockIn:
    """
    Hann-windowed lock-in of the transverse E and H on a grid plane at a set of frequencies, projected on
    unit-power modes as `wakis.mode_solver.ModeMonitor` does: a+ = 1/4 int (E x h^* + e^* x H) . z dA.
    For a CW signal Re[A e^{i w t}] the windowed sum returns A (amplitude in sqrt(W)).
    """

    def __init__(self, solver, z_m, frequencies, modes):
        from wakis.mode_solver import ModeMonitor

        self.mon = ModeMonitor(frequencies, (0.0, 0.0, z_m), (np.inf, np.inf, 0.0))
        self.mon._initialize(solver)
        self.mon.modes = [[m] for m in modes]
        self.z = float(solver.grid.z[self.mon.plane.k])
        self.wsum = 0.0

    def update(self, solver, t, weight):
        """Accumulate after the step that started at ``t`` (E at t + dt, H at t + dt/2), weighted."""
        mon = self.mon
        n = mon.plane.n_b * mon.plane.n_c
        for f, tf in (("E", t + solver.dt), ("H", t + solver.dt / 2)):
            kernel = weight * solver.dt * np.exp(-2j * np.pi * mon._freqs * tf)[:, None]
            for d in range(2):
                values = getattr(solver, f).array[mon._idx[f][d]]
                if f == "H":
                    values = 0.5 * (values[:n] + values[n:])
                mon._acc[f][d] += kernel * values[None, :]
        self.wsum += solver.dt * weight

    def amplitudes(self):
        out = []
        for i in range(self.mon.frequencies.size):
            a_p, _ = self.mon.get_amplitudes(0)
            out.append(2.0 * a_p[i] / self.wsum)
        return np.array(out)


def run_td(
    h_m=30e-9,
    n_periods=3.0,
    period_scale=1.0,
    power_W=10.0,
    d_pm_V=None,
    n_window=20,
    n_probe=13,
    lam_m=LAM_PUMP_M,
    max_steps=None,
    log=print,
    pump_pol="TE",
):
    """
    3D FIT run of the twin PPLN ridge: TE00 (or, with ``pump_pol='TM'``, TM00) pump mode source at ``lam_m``, chi2 octant material over the
    whole LN (poling sign zero outside the poled section), Hann lock-in of the pump and SH TE00 amplitudes
    on ``n_probe`` planes, and the coupled-mode prediction from the solver's own modes and cell signs.

    The poling period is ``period_scale`` times the grid QPM period of the twin's own eigenmodes.
    """
    import time

    from wakis.chi2 import Chi2Material, PeriodicPoling
    from wakis.chi2_octant import cell_poling
    from wakis.sources.current import ContinuousSource
    from wakis.mode_solver import ModeSource

    t_start = time.time()
    mats = twin_materials(lam_m)
    d = d_coefficients_pm_V(lam_m) if d_pm_V is None else dict(d_pm_V)
    xs = twin_cross_section(h_m)
    xs.solver.ieps.fromarray(xs._ieps0.copy())
    f1 = c_light / lam_m
    # twin eigenmodes on the same transverse grid (arithmetic averaging = the octant fill of the chi2 group)
    pair = solve_pair_arith(xs, lam_m, mats, d, pump_pol=pump_pol)
    beta1, beta2 = pair["beta_w"], pair["beta_2w"]
    period = period_scale * 2 * np.pi / (beta2 - 2 * beta1)
    lam_qpm = 2 * np.pi / (beta2 - 2 * beta1)

    n_pml = 10
    gap = 20
    n_src_gap = 30
    L_poled = n_periods * period
    n_poled = int(np.ceil(L_poled / h_m))
    nz = n_pml + gap + n_src_gap + n_poled + gap + n_pml
    z = np.arange(nz + 1) * h_m
    z_src = (n_pml + gap) * h_m
    z0 = z_src + n_src_gap * h_m
    z1 = z0 + L_poled
    grid = wakis.GridFIT3D(x=xs.grid.x, y=xs.grid.y, z=z, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=n_pml,
        verbose=0,
    )
    ieps0 = np.asarray(solver.ieps.toarray(), dtype=float).copy()
    polys = ridge_polygons(**twin_geometry())

    def linear_ieps(with_ln):
        return twin_linear_ieps(solver, mats, with_ln, ieps0)

    solver.ieps.fromarray(linear_ieps(True))
    from wakis.mode_solver import solve_modes as _sm

    m1s = _sm(solver, f1, (0, 0, z_src), (np.inf, np.inf, 0.0), n_modes=6)
    i1 = _te00_index(m1s, pump_pol)
    m2s = _sm(solver, 2 * f1, (0, 0, z_src), (np.inf, np.inf, 0.0), n_modes=6)
    i2 = _te00_index(m2s)
    mode1, mode2 = m1s[i1], m2s[i2]
    T1 = 1.0 / f1
    src = ModeSource(
        ContinuousSource(f1, ramp_time=8 * T1),
        (0.0, 0.0, z_src),
        (np.inf, np.inf, 0.0),
        mode_index=i1,
        amplitude=np.sqrt(power_W),
    )
    src._initialize(solver)
    src.is_first_update = False
    z_probes = z0 + np.linspace(0.0, L_poled + 0.5 * gap * h_m, n_probe)
    probes = [LockIn(solver, zp, [f1, 2 * f1], [mode1, mode2]) for zp in z_probes]

    # chi2 over all LN cells; poling sign = exact cell mean of the square wave inside [z0, z1], 0 outside
    solver.ieps.fromarray(linear_ieps(False))
    poling = PeriodicPoling(period, duty=0.5, axis="z", origin_m=z0)
    mat = Chi2Material(
        eps_inf=[mats["eps_o"], mats["eps_o"], mats["eps_e"]],
        chi2_m_per_V=voigt_to_chi2(
            point_group_d(
                "3m", d33=d["d33"] * 1e-12, d31=d["d31"] * 1e-12, d22=d["d22"] * 1e-12
            )
        ),
        rotation=R_XCUT,
        stencil="octant",
        poling=poling,
    )
    xc = 0.5 * (grid.x[:-1] + grid.x[1:])
    yc = 0.5 * (grid.y[:-1] + grid.y[1:])
    Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
    ln_xy = np.zeros(Xc.shape, bool)
    from matplotlib.path import Path as _P

    ln_xy |= (
        _P(polys["ln"])
        .contains_points(np.column_stack([Xc.ravel(), Yc.ravel()]))
        .reshape(Xc.shape)
    )
    ii, jj = np.nonzero(ln_xy)
    nzc = nz
    kk = np.arange(nzc)
    cells = (
        ii[:, None].astype(np.int64)
        + solver.Nx * jj[:, None].astype(np.int64)
        + solver.Nx * solver.Ny * kk[None, :].astype(np.int64)
    ).ravel()
    cells = np.sort(cells)
    zlo = grid.z[cells // (solver.Nx * solver.Ny)]
    zhi = zlo + h_m
    sign = np.zeros(cells.size)
    lo_c, hi_c = np.clip(zlo, z0, z1), np.clip(zhi, z0, z1)
    part = hi_c > lo_c
    sign[part] = (
        poling.cell_average(lo_c[part], hi_c[part]) * (hi_c[part] - lo_c[part]) / h_m
    )
    fill = np.ones(cells.size)
    solver._add_nonlinear_octant(mat, cells, fill, sign, eps_bg=None)
    _ = cell_poling  # the library helper evaluates the same exact cell mean; kept for reference

    # CMT prediction from the same modes and cell signs (SVEA, undepleted)
    s_z = cell_signs(z, poling, z0, z1)
    dbeta = beta2 - 2 * beta1
    omega = 2 * np.pi * f1
    ovl = pair["O_full"]

    def cmt_a2(zp):
        return cmt_sh_phasor(z, s_z, zp, ovl, omega, dbeta)

    # time stepping
    dt = solver.dt
    vg_min = (
        c_light / 2.6
    )  # conservative group velocity bound (LN group index < 2.6 at 0.77-1.6 um)
    t_fill = (z[-1] - z_src) / vg_min + 8 * T1
    n_fill = int(np.ceil(t_fill / dt))
    steps_per_T = T1 / dt
    n_win = int(round(n_window * steps_per_T))
    n_steps = n_fill + n_win
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)
        n_win = min(n_win, n_steps // 2)
    n0 = n_steps - n_win
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * (np.arange(n_win) + 0.5) / n_win))
    from wakis.estimate import MACHINES, estimate_from_solver, preflight

    est = estimate_from_solver(solver, steps=n_steps)
    log(f"preflight: {est}")
    machine = os.environ.get("CEM_MACHINE")
    if machine in MACHINES:
        preflight(est, machine)
    log(
        f"TD twin: grid {solver.Nx}x{solver.Ny}x{solver.Nz} = {solver.N / 1e6:.2f} M nodes, dt={dt:.3e} s,"
        f" steps={n_steps} (window {n_win}), period={period * 1e6:.4f} um, setup {time.time() - t_start:.1f} s"
    )
    t_loop = time.time()
    for n in range(n_steps):
        src.update(solver, n * dt)
        solver.one_step()
        if n >= n0:
            w = win[n - n0]
            for p in probes:
                p.update(solver, n * dt, w)
        if n % 500 == 0:
            log(f"  step {n}/{n_steps}  {time.time() - t_loop:.1f} s")
    t_run = time.time() - t_loop
    amps = np.array([p.amplitudes() for p in probes])
    a1 = amps[:, 0]
    a2 = amps[:, 1]
    zp = np.array([p.z for p in probes])
    pred = np.array([cmt_a2(z_) for z_ in zp]) * a1**2
    return {
        "h_m": h_m,
        "lam_m": lam_m,
        "power_W": power_W,
        "pump_pol": pump_pol,
        "period_m": float(period),
        "period_qpm_grid_m": float(lam_qpm),
        "period_scale": period_scale,
        "n_periods": n_periods,
        "z0_m": float(z0),
        "z1_m": float(z1),
        "z_probe_m": (zp - z0).tolist(),
        "P1_W": (np.abs(a1) ** 2).tolist(),
        "P2_W": (np.abs(a2) ** 2).tolist(),
        "P2_cmt_W": (np.abs(pred) ** 2).tolist(),
        "a2_re": a2.real.tolist(),
        "a2_im": a2.imag.tolist(),
        "a2_cmt_re": pred.real.tolist(),
        "a2_cmt_im": pred.imag.tolist(),
        "a1_re": a1.real.tolist(),
        "a1_im": a1.imag.tolist(),
        "beta_w": float(beta1),
        "beta_2w": float(beta2),
        "O_full": [float(np.real(ovl)), float(np.imag(ovl))],
        "neff_w": float(mode1.neff),
        "neff_2w": float(mode2.neff),
        "neff_w_xs": pair["neff_w"],
        "neff_2w_xs": pair["neff_2w"],
        "eta_pm_full_pct": pair["eta_pm_full_pct"],
        "d_pm_V": {k: float(v) for k, v in d.items()},
        "grid": [int(solver.Nx), int(solver.Ny), int(solver.Nz)],
        "n_steps": int(n_steps),
        "n_window": int(n_win),
        "dt_s": float(dt),
        "t_run_s": float(t_run),
    }


def cell_signs(z_nodes, poling, z0, z1):
    """Poling sign of each z cell: exact mean of the square wave over the part of the cell inside [z0, z1],
    times that part's fraction of the cell (zero outside the poled section) [-]."""
    z_nodes = np.asarray(z_nodes, dtype=float)
    s_z = np.zeros(z_nodes.size - 1)
    for k in range(s_z.size):
        lo, hi = max(z_nodes[k], z0), min(z_nodes[k + 1], z1)
        if hi > lo:
            frac = (hi - lo) / (z_nodes[k + 1] - z_nodes[k])
            s_z[k] = float(poling.cell_average(np.array([lo]), np.array([hi]))[0]) * frac
    return s_z


def cmt_sh_phasor(z_nodes, s_z, zp, ovl, omega, dbeta):
    """
    SH phasor at ``zp`` per unit (pump phasor at ``zp``)^2 [1/sqrt(W)]:
    -i (omega eps0 / 2) O e^{-i dbeta zp} int_{-inf}^{zp} s(z) e^{+i dbeta z} dz with s constant per cell.

    With E = a(z) e(x, y) e^{-i beta z}, da2/dz = -i (omega eps0 / 2) O s(z) a1^2 e^{+i dbeta z}; the lock-in
    measures full phasors A = a e^{-i beta z}, hence the factor A1(zp)^2 e^{-i dbeta zp} (absolute z).
    """
    z_nodes = np.asarray(z_nodes, dtype=float)
    k_end = z_nodes[:-1] < zp
    zl = z_nodes[:-1][k_end]
    zr = np.minimum(z_nodes[1:][k_end], zp)
    seg = (np.exp(1j * dbeta * zr) - np.exp(1j * dbeta * zl)) / (1j * dbeta)
    return -1j * 0.5 * omega * epsilon_0 * ovl * np.exp(-1j * dbeta * zp) * np.sum(s_z[k_end] * seg)


def cmt_from_td_summary(r):
    """Recompute the CMT SH phasors of a `run_td` summary from its stored grid, poling and modes."""
    from wakis.chi2 import PeriodicPoling

    nz = int(r["grid"][2]) - 1
    z_nodes = np.arange(nz + 1) * r["h_m"]
    poling = PeriodicPoling(r["period_m"], duty=0.5, axis="z", origin_m=r["z0_m"])
    s_z = cell_signs(z_nodes, poling, r["z0_m"], r["z1_m"])
    omega = 2 * np.pi * c_light / r["lam_m"]
    dbeta = r["beta_2w"] - 2 * r["beta_w"]
    ovl = complex(*r["O_full"])
    a1 = np.asarray(r["a1_re"]) + 1j * np.asarray(r["a1_im"])
    zp = np.asarray(r["z_probe_m"]) + r["z0_m"]
    return np.array([cmt_sh_phasor(z_nodes, s_z, z_, ovl, omega, dbeta) for z_ in zp]) * a1**2


def twin_linear_ieps(solver, mats, with_ln=True, ieps0=None):
    """
    Arithmetic-averaged 1/eps of the twin geometry on any solver grid (LN: eps_e on x edges, eps_o on y, z).
    ``ieps0`` is the empty-domain 1/eps (default: the solver's current array). Returns the array, does not set it.
    """
    polys = ridge_polygons(**twin_geometry())
    if ieps0 is None:
        ieps0 = np.asarray(solver.ieps.toarray(), dtype=float).copy()
    out = np.empty_like(ieps0)
    N = solver.N
    for comps, eps_val in (((0,), mats["eps_e"]), ((1, 2), mats["eps_o"])):
        solver.ieps.fromarray(ieps0.copy())
        shapes = [PolySlab(polys["box"], -1.0, 1.0, mats["eps_box"])]
        if with_ln:
            shapes += [PolySlab(polys["ln"], -1.0, 1.0, eps_val)]
        solver._assigned_structures = []
        assign_materials(solver, shapes, 1.0, averaging="arithmetic")
        arr = np.asarray(solver.ieps.toarray(), dtype=float)
        for cpt in comps:
            out[cpt * N : (cpt + 1) * N] = arr[cpt * N : (cpt + 1) * N]
    return out


def solve_pair_arith(xs, lam_m, mats, d, pump_pol="TE"):
    """Twin pump (TE00 or TM00) and SH TE00 modes on ``xs`` with arithmetic averaging; beta, n_eff, overlap O."""
    N = xs.solver.N
    out = np.empty(3 * N)
    polys = ridge_polygons(**xs.geometry)
    for comps, eps_val in (((0,), mats["eps_e"]), ((1, 2), mats["eps_o"])):
        xs.solver.ieps.fromarray(xs._ieps0.copy())
        shapes = [PolySlab(polys["box"], -1.0, 1.0, mats["eps_box"])]
        shapes += [PolySlab(polys["ln"], -1.0, 1.0, eps_val)]
        xs.solver._assigned_structures = []
        assign_materials(xs.solver, shapes, 1.0, averaging="arithmetic")
        arr = np.asarray(xs.solver.ieps.toarray(), dtype=float)
        for cpt in comps:
            out[cpt * N : (cpt + 1) * N] = arr[cpt * N : (cpt + 1) * N]
    xs.solver.ieps.fromarray(out)
    if not xs.solver.activate_cpml:
        xs.solver.update_tensors("ieps")
    f1 = c_light / lam_m
    res = {}
    fields = {}
    for tag, f in (("w", f1), ("2w", 2 * f1)):
        ms = xs.modes(f, n_modes=6)
        pairs = [(m, xs.full_vector_cells(m)) for m in ms]
        test = is_tm00 if (tag == "w" and pump_pol == "TM") else is_te00
        sel = [p for p in pairs if test(p[1])][0]
        fields[tag] = sel
        res[f"beta_{tag}"] = float(sel[0].beta)
        res[f"neff_{tag}"] = float(sel[0].neff)
    fill = xs.ln_fill_cells()
    chi = chi2_grid(d["d33"], d["d31"], d["d22"])
    ovl = overlap_O(fields["w"][1], fields["2w"][1], chi, fill, xs.cell_area())
    res["O_full"] = ovl
    res["eta_pm_full_pct"] = per_W_cm2(eta_from_overlap(2 * np.pi * f1, ovl))
    return res


# ================================================================== modal phase matching (comparison)
def modal_pm_point(xs, lam_pump_m, n_sh=10, d_pm_V=None):
    """
    Pump TE00 and the ``n_sh`` SH modes nearest to the pump n_eff (shift-invert at n_eff(w)), with the full-tensor
    phase-matched efficiency of each (no QPM factor) and its mismatch n_2w - n_w.
    """
    d = d_coefficients_pm_V(lam_pump_m) if d_pm_V is None else dict(d_pm_V)
    f1 = c_light / lam_pump_m
    fill = xs.ln_fill_cells()
    dA = xs.cell_area()
    xs.set_wavelength(lam_pump_m)
    pairs = [(m, xs.full_vector_cells(m)) for m in xs.modes(f1, n_modes=6)]
    m1, e1 = [p for p in pairs if is_te00(p[1])][0]
    xs.set_wavelength(0.5 * lam_pump_m)
    chi = chi2_grid(d["d33"], d["d31"], d["d22"])
    rows = []
    for m2 in xs.modes(2 * f1, n_modes=n_sh, neff_target=m1.neff):
        e2 = xs.full_vector_cells(m2)
        p = np.abs(e2) ** 2
        ovl = overlap_O(e1, e2, chi, fill, dA)
        rows.append(
            {
                "neff": float(m2.neff),
                "dn": float(m2.neff - m1.neff),
                "te_fraction": float(np.sum(p[0]) / np.sum(p)),
                "eta_pm_pct": per_W_cm2(eta_from_overlap(2 * np.pi * f1, ovl)),
            }
        )
    return {"neff_w": float(m1.neff), "sh": rows}
