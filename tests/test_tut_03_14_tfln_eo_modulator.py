"""Tests for Tutorial 3.14: thin-film lithium niobate electro-optic modulator.

Three layers, each with a mutation that makes it fail:

1. Live cross-section (20 cells per wavelength would take ~10 s; 10 cpw takes < 1 s): TE00 is the
   selected mode, first-order perturbation theory equals the exact mode re-solve with the biased
   permittivity, the push-pull V_pi L follows from either, and the absorption formula reproduces the
   exact loss of a dielectric-filled PEC guide.
2. Live time domain (1D, < 1 s): the Chi2Material electro-optic term with
   chi2_eo = -eps_ii eps_jj r / 2 shifts the wavenumber exactly as the discrete dispersion relation
   of eps + Delta eps predicts; the sign-flipped and factor-2 mutants fail.
3. Artifact layer: the committed Batch summaries (gap sweep, convergence, loss refinement, 1D and 3D
   time-domain checks) agree with theory within the tolerances stated in the notebook.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import c, epsilon_0

import wakis
from wakis.mode_solver import solve_modes

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-14_tfln_eo_modulator"
)
DATA = TUT_DIR / "data"


@pytest.fixture(scope="module")
def em():
    sys.path.insert(0, str(TUT_DIR))
    import eo_model

    return eo_model


@pytest.fixture(scope="module")
def td(em):
    import td_check

    return td_check


@pytest.fixture(scope="module")
def section(em):
    geom = em.Geometry()
    return geom, em.analyse(geom, cpw=10, exact_volts=(1.0, 4.0), keep_fields=True)


def _load(name):
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} not committed")
    return json.loads(p.read_text())


# ------------------------------------------------------------------------------------------------
# 1. Live cross-section
# ------------------------------------------------------------------------------------------------
def test_te00_selected_between_cladding_and_core(em, section):
    """
    The selected mode is TE00: most of its |E_x|^2 sits in the rib window and n_SiO2 < n_eff < n_e.

    Mutation: taking the highest-index mode returned by `solve_modes` without `neff_target` (a
    metal-clad slab mode under an electrode) gives a rib fraction < 1e-2.
    """
    geom, r = section
    assert r["rib_fraction"] > 0.7
    assert np.sqrt(em.EPS_OPT_SIO2) < r["neff"] < em.N_E
    f = r["_fields"]
    ex, ey, ez = em.optical_permittivity(geom, f["x"], f["y"], "pec", f["fills"])
    s = em.optical_solver(f["x"], f["y"], ex, ey, ez)
    top = solve_modes(s, em.FREQ_HZ, center=(0, 0, float(s.grid.z[2])), size=(np.inf, np.inf, 0), n_modes=1)[0]
    plane = em.plane_of(s)
    xb, yb = top.coords["Eb"]
    win = (np.abs(xb)[:, None] < 0.5 * geom.w_bottom) & ((yb > 0) & (yb < geom.t_film))[None, :]
    pb = np.abs(top.e["b"]) ** 2 * plane.dA_b
    pc = np.abs(top.e["c"]) ** 2 * plane.dA_c
    assert pb[win].sum() / (pb.sum() + pc.sum()) < 1e-2


def test_perturbation_equals_exact_resolve(em, section):
    """
    dn_eff from c eps0/(4P) sum Delta eps |e|^2 dA equals the exact re-solve with eps + Delta eps
    (r33 only) to 1e-3, and the exact shift is linear in V (V = 1 and 4 V agree per volt to 1e-4;
    the quadratic term is O(Delta eps) ~ 1e-5 relative here).

    Mutations: applying the r33 change to the y-edges instead of the x-edges (wrong tensor
    component), or dropping one power of n_e (Delta eps = -n_e^3 r33 E), changes the prediction by
    more than 30 %.
    """
    geom, r = section
    per_volt = [e["dneff"] / e["V"] for e in r["exact_r33"]]
    assert abs(r["dn_per_volt_pert"] / per_volt[0] - 1) < 1e-3
    assert abs(per_volt[1] / per_volt[0] - 1) < 1e-4
    assert r["dn_per_volt_pert"] < 0  # E_x > 0 in the gap (left electrode at +V) lowers n_e

    f = r["_fields"]
    d_x, d_y, _ = em.pockels_delta_eps(geom, f["x"], f["y"], f["rf"], include_r13=False, fills=f["fills"])
    wrong_comp = np.zeros_like(d_y)
    wrong_comp[:-1, :] = 0.5 * (d_x[:, 1:] + d_x[:, :-1])
    m1 = em.perturbative_dneff(f["mode"], f["plane"], np.zeros_like(d_x), wrong_comp)
    m2 = em.perturbative_dneff(f["mode"], f["plane"], d_x / em.N_E, d_y)
    for m in (m1, m2):
        assert abs(m / per_volt[0] - 1) > 0.3


def test_vpil_and_overlap_definitions(em, section):
    """
    V_pi L of the push-pull MZM is lambda/(4 |dn/dV|) and equals lambda g/(2 n_e^3 r33 Gamma) with the
    perturbative overlap; the field at the rib centre is below V/g (voltage drops preferentially in
    the low-permittivity cladding), so 0 < Gamma < 1.

    Mutation: the single-arm formula lambda/(2 |dn/dV|) doubles V_pi L.
    """
    geom, r = section
    assert abs(r["vpil_from_gamma_Vcm"] / r["vpil_mzm_Vcm"] - 1) < 1e-12
    assert 0 < r["gamma_pert"] < 1 and 0 < r["E_center_over_V_per_g"] < 1
    lam_cm = em.WAVELENGTH_M * 100
    assert abs(lam_cm / (4 * abs(r["dn_per_volt_pert"])) - r["vpil_mzm_Vcm"]) < 1e-9
    assert abs(lam_cm / (2 * abs(r["dn_per_volt_pert"])) / r["vpil_mzm_Vcm"] - 2) < 1e-12


def test_absorption_formula_on_lossy_filled_guide(em):
    """
    A PEC rectangular guide filled with eps' (TE10): the first-order absorption
    omega eps0 eps'' int |e|^2 dA / (2P) equals the exact power attenuation 2 Im beta of
    beta = sqrt(k0^2 (eps' - i eps'') - (pi/a)^2) to O(eps''/eps') and grid dispersion (2 %).

    Mutation: a factor 1/4 instead of 1/2 (field instead of power attenuation) fails by 50 %.
    """
    dx = 1e-7
    na, nb = 20, 10
    grid = wakis.GridFIT3D(0, 4 * dx, 0, na * dx, 0, nb * dx, 5, na + 1, nb + 1, verbose=0)
    s = wakis.SolverFIT3D(grid, bc_low=["pec"] * 3, bc_high=["pec"] * 3, verbose=0)
    eps_r, eps_i = 2.0, 1e-3
    s.ieps.field_x = np.full((s.Nx, s.Ny, s.Nz), 1 / (epsilon_0 * eps_r))
    s.ieps.field_y = np.full((s.Nx, s.Ny, s.Nz), 1 / (epsilon_0 * eps_r))
    s.ieps.field_z = np.full((s.Nx, s.Ny, s.Nz), 1 / (epsilon_0 * eps_r))
    s.update_tensors("ieps")
    a = na * dx
    f = 1.6 * c / (2 * a * np.sqrt(eps_r))
    (mode,) = solve_modes(s, f, center=(2 * dx, 0, 0), size=(0, np.inf, np.inf), n_modes=1)
    from wakis.mode_solver import _Plane

    plane = _Plane(s, np.array([2 * dx, 0, 0]), np.array([0, np.inf, np.inf]))
    ib = np.full((s.Ny - 1, s.Nz), eps_i)
    ic = np.full((s.Ny, s.Nz - 1), eps_i)
    got = em.absorption_dB_per_cm(mode, plane, ib, ic, frequency=f)
    k0 = 2 * np.pi * f / c
    beta = np.sqrt(k0**2 * (eps_r - 1j * eps_i) - (np.pi / a) ** 2)
    exact = 10 * np.log10(np.e) * 2 * abs(beta.imag) / 100
    assert abs(got / exact - 1) < 0.02, (got, exact)
    assert abs(0.5 * got / exact - 1) > 0.4


# ------------------------------------------------------------------------------------------------
# 2. Live time domain (Chi2Material electro-optic term)
# ------------------------------------------------------------------------------------------------
def test_chi2_eo_convention_1d(td, em):
    """
    Bulk LiNbO3 with a uniform bias along the c axis: the measured wavenumber shift equals the
    discrete prediction k(eps + Delta eps) - k(eps) with Delta eps = 2 chi2_eo_xxx E_b = -n_e^4 r33 E_b
    to 1 % (lock-in over 4 um at 12 cells per wavelength; the residual is the reflection at the
    ends of the biased box and the finite window), and its sign is that of -r33 E_b.

    Mutations: chi2_eo with the opposite sign flips dk; chi2_eo = -eps eps r (factor 1 instead of 1/2)
    doubles it.
    """
    kw = dict(cpw=12, length_m=4e-6, n_avg=4)
    ok = td.run_1d_pockels(**kw)
    assert abs(ok["dk_meas"] / ok["dk_discrete"] - 1) < 0.01
    assert ok["dk_discrete"] < 0  # positive r33 E_b lowers n_e: k decreases
    flipped = td.run_1d_pockels(sign=-1.0, **kw)
    assert flipped["dk_meas"] > 0
    doubled = td.run_1d_pockels(factor=1.0, **kw)
    assert abs(doubled["dk_meas"] / ok["dk_discrete"] - 2) < 0.05


# ------------------------------------------------------------------------------------------------
# 3. Artifact layer (Batch summaries in data/)
# ------------------------------------------------------------------------------------------------
def test_gap_sweep_trends_and_exact_agreement(em):
    """
    Gap sweep at 20 cpw: perturbation equals the exact re-solve to 1e-3 at every gap; V_pi L grows with
    the gap from 3 um on and the gold loss falls monotonically (at the finest gold-face cell); TE00 stays
    the selected mode (rib fraction > 0.6; it drops at 2.5 um, where the gold starts to pull the mode).

    Mutation: a sweep that picked a metal-clad slab mode would show rib fractions < 1e-2.
    """
    gap = _load("gap.json")
    rows = sorted((r for r in gap.values() if r["ok"]), key=lambda r: r["geometry"]["gap"])
    assert len(rows) == 10
    for r in rows:
        ex = r["exact_r33"][0]["dneff"] / r["exact_r33"][0]["V"]
        assert abs(r["dn_per_volt_pert"] / ex - 1) < 1e-3
        assert r["rib_fraction"] > 0.6
    v = np.array([r["vpil_mzm_Vcm"] for r in rows])
    loss = np.array([r["loss"][-1]["loss_dB_per_cm"] for r in rows])
    assert np.all(np.diff(v) > 0)
    big = loss > 1e-6
    assert np.all(np.diff(loss[big]) < 0)


def test_mesh_convergence_of_vpil_and_loss():
    """
    V_pi L at the 5 um gap changes by < 0.2 % from 40 to 56 cpw and monotonically with cpw; the gold
    loss changes by < 2 % from 1 nm to 0.5 nm gold-face cells at both gaps (3 and 5 um), while 16 nm cells
    (coarser than the ~26 nm skin depth allows) are off by more than 50 %.
    """
    cpw = _load("cpw.json")
    rows = sorted(cpw.values(), key=lambda r: r["cpw"])
    v = np.array([r["vpil_mzm_Vcm"] for r in rows])
    assert np.all(np.diff(v) > 0)
    assert abs(v[-2] / v[-1] - 1) < 2e-3
    loss = _load("loss.json")
    for g in (3e-6, 5e-6):
        sel = {r["h_metal"]: r["loss_dB_per_cm"] for r in loss.values() if abs(r["gap"] - g) < 1e-12}
        assert abs(sel[1e-9] / sel[0.5e-9] - 1) < 0.02
        assert abs(sel[16e-9] / sel[0.5e-9] - 1) > 0.5


def test_r13_share_is_small_and_positive():
    """
    Adding r13 (acting on the small E_y and E_z of the quasi-TE mode, with the same sign of Delta eps as
    r33) increases |dn_eff| by 0.5-3 % at every cpw; a sign error in the r13 term would decrease it.
    """
    for r in _load("cpw.json").values():
        share = r["dn_per_volt_exact_r33_r13"] / r["exact_r33"][0]["dneff"] - 1
        assert 0.005 < share < 0.03


def test_rf_convergence_first_order():
    """Committed electrostatics study: error ratio per doubling in [1.9, 2.1] on both lines (first order)."""
    d = sorted(_load("rf_conv.json").values(), key=lambda r: r["n_per_gap"])
    for key in ("gap_line", "depth_quarter_gap"):
        e = [r[key] for r in d]
        assert all(1.9 < a / b < 2.1 for a, b in zip(e[:-1], e[1:])), e


def test_td_1d_batch_runs_and_mutants():
    """
    20 um lock-in at 20/40/80 cpw: dk_meas / dk_discrete = 1 within 1e-4; the measured dn converges to the
    exact continuum sqrt(n_e^2 + Delta eps) - n_e at second order (error ratio 3-5.5 per doubling); the
    sign-flipped and factor-1 mutants give ratios -1 and 2 (within 1e-2).
    """
    d = _load("td_1d.json")
    errs = []
    for k in sorted(d, key=float):
        r = d[k]
        assert abs(r["dk_meas"] / r["dk_discrete"] - 1) < 1e-4
        errs.append(abs(r["dn_meas_over_k0"] - r["dn_exact_continuum"]))
    assert all(3 < a / b < 5.5 for a, b in zip(errs[:-1], errs[1:])), errs
    m = _load("td_1d_mutants.json")
    assert abs(m["sign_flipped"]["dk_meas"] / m["sign_flipped"]["dk_discrete"] + 1) < 1e-2
    assert abs(m["factor_1"]["dk_meas"] / m["factor_1"]["dk_discrete"] - 2) < 1e-2


def test_td_3d_phase_shift_matches_mode_solver():
    """
    3D FIT rib section, 100 V across 5 um (r33 + r13, non-uniform electrostatic bias): the phase shift
    measured by two mode monitors 10 um apart gives dn_eff within 0.5 % of the exact mode re-solve at
    12 cpw and within 0.1 % at 16 and 20 cpw (the TD and the mode solver discretise the same operators;
    the residual is the finite pulse bandwidth and the monitor projection). The first-order transverse
    formula (no E_z term) is ~1 % off, so the 0.1 % gate discriminates between the two references.
    """
    ratios = {}
    for cpw in (12, 16, 20):
        r = _load(f"td_3d_cpw{cpw}.json")
        ratios[cpw] = r["dneff_td"] / r["dneff_mode_exact"]
        assert r["dneff_td"] < 0
        if cpw >= 16:
            assert abs(r["dneff_pert_transverse"] / r["dneff_td"] - 1) > 3e-3
    assert abs(ratios[12] - 1) < 5e-3
    assert abs(ratios[16] - 1) < 1e-3 and abs(ratios[20] - 1) < 1e-3
