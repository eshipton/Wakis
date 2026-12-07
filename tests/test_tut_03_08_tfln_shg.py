"""Tests for Tutorial 3.8: second-harmonic generation in an X-cut thin-film LiNbO3 ridge.

Three layers, each with a mutation that makes it fail:

1. Analytic layer: the 3m tensor in the X-cut grid frame, Miller scaling, and the coupled-mode normalised
   efficiency against the plane-wave formula (second-order convergence on the grid).
2. Solver layer (cross-sections of a few thousand cells, < 5 s): the TE00 selection, and the identity of the
   cross-section eigenmodes with the modes of the 3D time-domain grid (the same discrete operator).
3. Artifact layer: the committed Batch summaries (convergence, QPM period vs the measured device, the 3D
   time-domain check against coupled-mode theory, the linear and tuning runs) and the figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.constants import epsilon_0

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-08_tfln_shg"
)


@pytest.fixture(scope="module")
def tm():
    sys.path.insert(0, str(TUT_DIR))
    import tfln_model

    return tfln_model


# Gate on the complex SH residual of the 60 nm time-domain twin vs CMT. Measured: 1.44e-2, constant along z to
# 1e-3 (a discretisation offset of the 60 nm grid, i.e. ~6 cells per SH wavelength in LN); 3.4e-3 at 30 nm. The falsifiable parts are
# that the residual is flat along z (a wrong phase law, a missing backward wave or pump depletion would make it
# grow with z) and that it falls at 30 nm by more than 2x (an O(h^2) offset falls 4x).
TD_RESID_H60 = 2.0e-2


def _load(name):
    return json.loads((TUT_DIR / "data" / f"{name}.json").read_text())


# ------------------------------------------------------------------------------------------------
# 1. Analytic layer
# ------------------------------------------------------------------------------------------------
def test_xcut_tensor_in_grid_frame(tm):
    """
    Crystal Z (optic axis) on grid x, X on y, Y on z: chi_xxx = 2 d33, chi_xyy = chi_xzz = 2 d31,
    chi_yyx = 2 d15 = 2 d31 (Kleinman), chi_zzz = 2 d22, chi_zyy = -2 d22.

    Mutation: the identity rotation puts d33 on chi_zzz and the first assertion fails.
    """
    d33, d31, d22 = 20.0, 4.0, 2.0
    chi = tm.chi2_grid(d33, d31, d22) * 1e12
    assert chi[0, 0, 0] == pytest.approx(2 * d33)
    assert chi[0, 1, 1] == pytest.approx(2 * d31)
    assert chi[0, 2, 2] == pytest.approx(2 * d31)
    assert chi[1, 1, 0] == pytest.approx(2 * d31)
    assert chi[2, 2, 2] == pytest.approx(2 * d22)
    assert chi[2, 1, 1] == pytest.approx(-2 * d22)
    assert np.linalg.det(tm.R_XCUT) == pytest.approx(1.0)


def test_miller_scaling(tm):
    """
    Miller's rule is the identity at equal wavelengths, reproduces Schiek's d33 at 1.52 um, and decreases d
    towards the infrared (the chi^(1) product falls with wavelength).

    Mutation: using chi = n instead of n^2 - 1 in `miller_factor` fails the independent evaluation from Zelmon's
    published coefficients.
    """
    assert tm.miller_factor(1.3e-6, 1.3e-6, "33") == pytest.approx(1.0)

    # independent evaluation from Zelmon's published coefficients (congruent LN, lambda in um)
    def chi(lam_um, B, C):
        return sum(b * lam_um**2 / (lam_um**2 - c) for b, c in zip(B, C))

    def chi_e(lam):
        return chi(lam, (2.9804, 0.5981, 8.9543), (0.02047, 0.0666, 416.08))

    def chi_o(lam):
        return chi(lam, (2.6734, 1.2290, 12.614), (0.01764, 0.05914, 474.60))

    def miller31(lam):
        return chi_e(lam / 2) * chi_o(lam) ** 2

    expected_d31 = 4.6 * miller31(1.55) / miller31(1.064)
    assert tm.d_coefficients_pm_V(1.55e-6)["d31"] == pytest.approx(expected_d31, rel=1e-9)
    d = tm.d_coefficients_pm_V(tm.LAM_SCHIEK_M)
    assert d["d33"] == pytest.approx(tm.D33_SCHIEK_PM_V, rel=1e-12)
    d1550 = tm.d_coefficients_pm_V(1.55e-6)
    assert d1550["d31"] < tm.D31_SHOJI_1064_PM_V
    assert d1550["d33_shoji1064_miller"] < tm.D33_SHOJI_1064_PM_V
    # the Miller-moved Shoji 1.064 um value lies within Schiek's quoted +-2.1 pm/V of his 1.52 um value + 1 sigma
    assert abs(d1550["d33_shoji1064_miller"] - d1550["d33"]) < 2 * 2.1


def _plane_wave_eta_error(tm, h):
    """Relative error of the CMT efficiency of a uniform LN box (periodic walls) vs 2 w^2 d^2/(eps0 c^3 n^3 A)."""
    lam = 1.55e-6
    f = c_light / lam
    xs = tm.CrossSection(
        h,
        half_width_m=0.2e-6,
        y_below_m=0.2e-6,
        y_above_m=0.0,
        geometry={"film_m": 0.2e-6},
        transverse_bc="periodic",
    )
    n_ = xs.solver.N
    ieps = np.empty(3 * n_)
    ieps[:n_] = 1 / (epsilon_0 * 4.5)
    ieps[n_:] = 1 / (epsilon_0 * 4.9)
    xs.solver.ieps.fromarray(ieps)
    fields, neff = [], []
    for ff in (f, 2 * f):
        for m in xs.modes(ff, 4):
            e = xs.full_vector_cells(m)
            if np.sum(np.abs(e[0]) ** 2) / np.sum(np.abs(e) ** 2) > 0.99:
                fields.append(e)
                neff.append(m.neff)
                break
    area = np.sum(xs.cell_area())
    ovl = tm.overlap_O(
        fields[0],
        fields[1],
        tm.chi2_grid(20.0, 0.0, 0.0),
        np.ones_like(xs.cell_area()),
        xs.cell_area(),
    )
    eta = tm.eta_from_overlap(2 * np.pi * f, ovl)
    ref = tm.plane_wave_eta(2 * np.pi * f, 20e-12, neff[0], neff[1], area)
    return eta / ref - 1.0


def test_cmt_efficiency_plane_wave_limit(tm):
    """
    For a uniform LN box the TE00 modes are plane waves and eta = (w eps0 |O|/2)^2 must equal the textbook
    2 w^2 d^2 / (eps0 c^3 n1^2 n2 A) up to the O(h^2) discrete-impedance error of the staggered modes
    (H is averaged half a cell; the error is (beta h)^2-small). Measured: 3.0e-2 at 20 nm, 7.4e-3 at 10 nm.

    Mutation: eta = (w eps0 |O|)^2 (no 1/2) is 4x off; d = chi2 instead of chi2/2 is 4x off; both fail the
    1.5e-2 bound at 10 nm. A first-order error would give a ratio near 2, outside [3.3, 4.8].
    """
    e20 = _plane_wave_eta_error(tm, 20e-9)
    e10 = _plane_wave_eta_error(tm, 10e-9)
    assert abs(e10) < 1.5e-2
    assert 3.3 < e20 / e10 < 4.8


# ------------------------------------------------------------------------------------------------
# 2. Solver layer
# ------------------------------------------------------------------------------------------------
def test_te00_selection_and_bounds(tm):
    """
    The selected pump and SH modes are TE00 (E_x dominant, no sign change) with n_SiO2 < n_eff < n_e.

    Mutation: selecting mode 0 at 2w (the TM-like mode above TE00 at coarse grids) fails the TE check.
    """
    xs = tm.CrossSection(50e-9)
    r = tm.solve_pair(xs, 1.55e-6)
    for tag, lam in (("w", 1.55e-6), ("2w", 0.775e-6)):
        m, e = r["_fields"][tag][0]
        assert tm.is_te00(e)
        n_e = np.sqrt(tm.eps_ln(lam)[0])
        assert (
            np.sqrt(tm.eps_sio2(lam)) < m.neff < n_e + 0.05
        )  # +0.05: Yee dispersion at 50 nm
    assert r["te_fraction_w"] > 0.9


def test_cross_section_equals_3d_plane(tm):
    """
    The cross-section solver and a plane of a 3D CPML grid with the same transverse cells and the same dt give
    the same TE00 n_eff to round-off: the CMT and the time-domain run use one discrete operator.

    Mutation: building the cross-section with 2 cells along z of 1.5 h (the original N-count slip) changes
    n_eff at the 1e-3 level.
    """
    import wakis
    from wakis.mode_solver import solve_modes

    h = 60e-9
    mats = tm.twin_materials()
    d = tm.d_coefficients_pm_V()
    xs = tm.twin_cross_section(h)
    pair = tm.solve_pair_arith(xs, 1.55e-6, mats, d)
    z = np.arange(41) * h
    grid = wakis.GridFIT3D(x=xs.grid.x, y=xs.grid.y, z=z, verbose=0)
    s = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "cpml"],
        bc_high=["pec", "pec", "cpml"],
        n_pml=10,
        verbose=0,
    )
    assert s.dt == pytest.approx(xs.solver.dt, rel=1e-12)
    s.ieps.fromarray(tm.twin_linear_ieps(s, mats, with_ln=True))
    ms = solve_modes(
        s, c_light / 1.55e-6, (0.0, 0.0, 20 * h), (np.inf, np.inf, 0.0), n_modes=6
    )
    neffs = np.array([m.neff for m in ms])
    assert np.min(np.abs(neffs - pair["neff_w"])) < 1e-10


def test_solve_modes_neff_target(tm):
    """
    `solve_modes(..., neff_target=n)` returns the modes nearest to n: every returned n_eff is closer to the target
    than the fundamental, and the default call (target = plane-wave bound) returns the fundamental first.

    Mutation: ignoring neff_target (sigma always at n_max) returns the top of the spectrum and fails.
    """
    xs = tm.CrossSection(50e-9, geometry={"etch_m": tm.FILM_M, "top_width_m": 0.8e-6})
    f2 = 2 * c_light / 1.55e-6
    xs.set_wavelength(0.775e-6)
    top = xs.modes(f2, n_modes=3)
    target = top[0].neff - 0.25
    near = xs.modes(f2, n_modes=3, neff_target=target)
    assert all(abs(m.neff - target) < abs(top[0].neff - target) for m in near)
    assert min(abs(m.neff - target) for m in near) < 0.05


# ------------------------------------------------------------------------------------------------
# 3. Artifact layer (committed Batch summaries)
# ------------------------------------------------------------------------------------------------
def test_conv_second_order_and_domain():
    """
    The committed convergence study: n_eff(2w) differences scale as h^2 (difference / delta(h^2) constant within
    10 % over the three finest pairs), the larger PEC box changes n_eff by < 1e-6, and the Richardson period lies
    within 3 % of the 4.1 um of Wang et al. (a consistency check: etch and wall angle are assumed).

    Can fail: a first-order (O(h)) sequence would make the slope per delta(h^2) vary by a factor ~2 across the
    pairs (not part of mutation_check.py, which mutates code, not data).
    """
    d = _load("conv")
    pts = sorted(
        [p for p in d["points"] if p["half_width_m"] < 3e-6], key=lambda p: p["h_m"]
    )
    h = np.array([p["h_m"] for p in pts])
    n2 = np.array([p["neff_2w"] for p in pts])
    slope = np.diff(n2[:4]) / np.diff(h[:4] ** 2)
    assert np.max(np.abs(slope / slope.mean() - 1)) < 0.1
    for big in (p for p in d["points"] if p["half_width_m"] > 3e-6):
        ref = [p for p in pts if p["h_m"] == big["h_m"]][0]
        assert abs(big["neff_w"] - ref["neff_w"]) < 1e-6
        assert abs(big["neff_2w"] - ref["neff_2w"]) < 1e-6
    r = (h[1] / h[0]) ** 2 - 1
    n1_inf = pts[0]["neff_w"] + (pts[0]["neff_w"] - pts[1]["neff_w"]) / r
    n2_inf = n2[0] + (n2[0] - n2[1]) / r
    period_inf = 1.55e-6 / (2 * (n2_inf - n1_inf))
    assert abs(period_inf / 4.1e-6 - 1) < 0.03
    assert abs(_load("derived_numbers")["conv"]["period_inf_um"] * 1e-6 / period_inf - 1) < 1e-9


def _td(tm, name, zmax_periods=np.inf):
    """Raw time-domain summary with the CMT phasors recomputed by `tfln_model` (so model mutations are seen)."""
    r = _load(name)
    a2 = np.asarray(r["a2_re"]) + 1j * np.asarray(r["a2_im"])
    a2c = tm.cmt_from_td_summary(r)
    zz = np.asarray(r["z_probe_m"]) / r["period_m"]
    sel = (zz > 0.15) & (zz <= zmax_periods + 1e-9)
    res = np.abs(a2 - a2c) / np.abs(a2c)
    k1 = int(np.argmin(np.abs(zz - 1.0)))
    return {
        # normalised by the largest CMT amplitude in range (local ratios blow up near staircase minima)
        "resid": float(np.max(np.abs(a2 - a2c)[sel]) / np.max(np.abs(a2c)[sel])),
        "spread": float(np.ptp(res[sel])),
        "P1_dev": float(np.max(np.abs(np.asarray(r["P1_W"]) / r["power_W"] - 1))),
        "P2": np.abs(a2) ** 2,
        "P2_cmt": np.abs(a2c) ** 2,
        "ratio_1period": float(np.abs(a2[k1]) ** 2 / np.abs(a2c[k1]) ** 2),
        "r": r,
    }


def test_td_matches_cmt_and_converges(tm):
    """
    3D FIT (octant chi2, full 3m tensor, 3 poled periods, 60 nm) against CMT built from the same grid modes and cell
    signs: the pump carries the requested 10 W within 1e-3 (mode-source normalisation), the complex SH amplitude
    agrees within TD_RESID_H60 everywhere, the residual is flat along z (spread < 2e-3 over 3 periods), and the
    residual over the first period falls by more than 2x at 30 nm.

    Mutation: dropping the 1/2 in `cmt_sh_phasor` gives a 100 % residual; exp(-i dbeta z) instead of
    exp(+i dbeta z) under its integral makes the residual grow along z (spread > 0.5).
    """
    m60 = _td(tm, "td_h60")
    assert m60["P1_dev"] < 1e-3
    assert m60["resid"] < TD_RESID_H60
    assert m60["spread"] < 2e-3
    f60 = _td(tm, "td_h60", zmax_periods=1.0)
    f30 = _td(tm, "td_h30", zmax_periods=1.0)
    assert f30["resid"] < 0.5 * f60["resid"]


def test_td_tensor_paths_and_floors(tm):
    """
    The d31 path on its own (TM00 pump, d33 = d22 = 0: P_x from E_y^2 in the grid frame) matches CMT at 60 nm
    within the same budget and improves at 30 nm; d22 alone, forbidden for TE00 -> TE00 by the x -> -x mirror
    symmetry (CMT overlap zero), stays at the lock-in floor (amplitude < 1e-4 of the full-tensor SH at equal pump
    power); chi2 = 0 gives P2 < 1e-6 of the matched SH.

    The CMT side is recomputed from the stored overlap, so code mutations of the coupling are caught by
    `test_td_matches_cmt_and_converges` (mutation_check.py); the 2 % budget here is 8x smaller than a 5 %
    amplitude error of the d31 coupling.
    """
    t60 = _td(tm, "td_h60_tm_d31", zmax_periods=1.0)
    t30 = _td(tm, "td_h30_tm_d31", zmax_periods=1.0)
    assert t60["resid"] < TD_RESID_H60
    assert t30["resid"] < t60["resid"]
    full = _load("td_h60")
    d22 = _load("td_h60_d22")
    p2_full = full["P2_W"][-1] * (d22["power_W"] / full["power_W"]) ** 2
    assert np.sqrt(d22["P2_W"][-1] / p2_full) < 1e-4
    assert max(_load("td_h60_lin")["P2_W"]) < 1e-6 * full["P2_W"][-1]


def test_td_tuning_follows_cmt(tm):
    """
    Detuned gratings (0.8-1.2 x the grid QPM period, 3 periods): the FIT/CMT power ratio at the end of the grating
    is the same for every period to 2e-3, i.e. the tuning curve is reproduced up to the constant grid offset.

    Mutation: replacing dbeta by 1.05 dbeta in `cmt_sh_phasor` (a 5 % error in the mismatch, the size of the
    k/dk amplification at 20 nm in Section 5) spreads the ratios by more than 1e-2.
    """
    ratios = []
    for name in ("td_h60_s08", "td_h60_s09", "td_h60", "td_h60_s11", "td_h60_s12"):
        m = _td(tm, name)
        ratios.append(m["P2"][-1] / m["P2_cmt"][-1])
    ratios = np.array(ratios)
    assert np.ptp(ratios) < 2e-3


def test_figures_exist():
    for name in (
        "01_setup_schematic.png",
        "02_mesh_permittivity.png",
        "03_modes_overlap.png",
        "04_convergence.png",
        "05_spectrum_vs_device.png",
        "06_geometry_sensitivity.png",
        "07_modal_phase_matching.png",
        "08_td_check.png",
        "09_td_tuning.png",
    ):
        assert (TUT_DIR / "figures" / name).exists(), name
