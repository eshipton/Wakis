"""Tests for Tutorial 3.15: silicon-organic hybrid (SOH) slot electro-optic modulator.

Three layers, each with a check that makes it fail when the physics or the code is wrong:

1. Live cross-section (10 cells per wavelength in Si, 8 cells across the slot, < 1 s): the quasi-TE
   slot mode is selected; the discrete slot-field enhancement converges at first order to the
   normal-D ratio eps_Si / eps_EO while the tangential field is continuous; first-order
   perturbation theory equals the exact mode re-solve; V_pi L follows from Gamma; the conductor rails
   put the full voltage across the slot (and undoped, dielectric Si would not).
2. Live formulas: free-carrier loss from the per-column overlap equals the general absorption
   formula; the RC time constant reproduces the corner frequency G_S / C_S of the equivalent circuit
   of Zwickel et al. (2020); the Masetti mobility has its tabulated limits.
3. Artifact layer: the committed Batch summaries (slot-width sweep, joint mesh refinement,
   electrostatic refinement, tall-rail fringing, domain truncation, 3D time-domain phase shift)
   agree with theory within the tolerances stated in the notebook.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import epsilon_0

from wakis.mode_solver import solve_modes

TUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "tutorials"
    / "03_nonlinear_and_time_varying_materials"
    / "03-15_soh_slot_modulator"
)
DATA = TUT_DIR / "data"


@pytest.fixture(scope="module")
def sm():
    sys.path.insert(0, str(TUT_DIR))
    import soh_model

    return soh_model


@pytest.fixture(scope="module")
def section(sm):
    geom = sm.Geometry()
    return geom, sm.analyse(geom, cpw=10, n_slot=8, exact_volts=(0.05, 0.1), keep_fields=True)


def _load(name):
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} not committed")
    return json.loads(p.read_text())


# ------------------------------------------------------------------------------------------------
# 1. Live cross-section
# ------------------------------------------------------------------------------------------------
def test_slot_mode_selected(sm, section):
    """
    The selected mode is the quasi-TE slot mode: the highest-index mode of the cross-section,
    n_EO < n_eff < n_Si, with > 10 % of |E|^2 carried by E_x inside the slot.

    Failure regime: every other mode returned by `solve_modes` (slab modes, the quasi-TM mode) has
    < 5 % there, so a selection that picked any of them fails the 10 % gate. The mesh contract (every
    material wall is a node line, so no edge straddles the slot wall) is checked too.
    """
    geom, r = section
    x, y = r["_fields"]["x"], r["_fields"]["y"]
    for xw in (-geom.x_rail, -0.5 * geom.w_slot, 0.5 * geom.w_slot, geom.x_rail):  # walls are grid nodes
        assert np.min(np.abs(x - xw)) < 1e-15
    for yw in (0.0, geom.h_slab, geom.h_rail):
        assert np.min(np.abs(y - yw)) < 1e-15
    assert r["mode_rank"] == 0
    assert r["slot_fraction_Ex2"] > 0.1
    assert sm.N_EO < r["neff"] < sm.N_SI
    f = r["_fields"]
    s = sm.em14.optical_solver(f["x"], f["y"], *f["eps"])
    modes = solve_modes(s, sm.FREQ_HZ, center=(0, 0, float(s.grid.z[2])), size=(np.inf, np.inf, 0), n_modes=6)
    win = sm.slot_window(geom, modes[0])
    plane = f["plane"]
    fr = []
    for m in modes[1:]:
        pb = np.abs(m.e["b"]) ** 2 * plane.dA_b
        pc = np.abs(m.e["c"]) ** 2 * plane.dA_c
        fr.append(pb[win].sum() / (pb.sum() + pc.sum()))
    assert max(fr) < 0.05


def test_slot_field_enhancement_first_order(sm):
    """
    Normal-D continuity at the slot sidewall (Almeida et al. 2004): E_x(slot) / E_x(Si) -> eps_Si/eps_EO.
    On the FIT grid the two E_x samples sit half a cell from the wall, so the ratio has an O(h) error:
    halving the slot cells (8 -> 16 -> 32 across the slot) roughly halves it (error ratio 1.5-2.5) and
    the finest ratio is within 12 %.

    Failure regime: the tangential component E_y is continuous across the same wall (nodes on either
    side differ by < 50 %, not by a factor 3.7), so a code that put the jump on the wrong component, or
    a solver without the material jump, fails the gate.
    """
    geom = sm.Geometry()
    exact = sm.EPS_OPT_SI / sm.EPS_OPT_EO
    errs = []
    for ns in (8, 16, 32):
        x, y = sm.build_mesh(geom, 10, ns)
        s = sm.em14.optical_solver(x, y, *sm.optical_permittivity(geom, x, y))
        m = sm.te_slot_mode(s, geom)
        ratio, _, _ = sm.field_enhancement_ratio(geom, m, x, y)
        errs.append(abs(ratio - exact))
    assert all(1.5 < a / b < 2.5 for a, b in zip(errs[:-1], errs[1:])), errs
    assert errs[-1] / exact < 0.12
    j = int(np.argmin(np.abs(y - 0.5 * geom.h_rail)))
    i = int(np.argmin(np.abs(x + 0.5 * geom.w_slot)))
    ey = np.abs(m.e["c"][:, j])
    assert abs(ey[i - 1] / ey[i + 1] - 1) < 0.5


def test_perturbation_equals_exact_resolve(sm, section):
    """
    dn_eff from c eps0/(4P) sum Delta eps |e|^2 dA equals the exact re-solve with eps + Delta eps(V)
    (slot model, r33 along x) to 1e-3 at V = 0.05 V, and the exact shift per volt changes by < 5e-4
    between 0.05 and 0.1 V (the second-order term; Delta eps = 1.1e-3 at 0.05 V).

    Mutations: putting the r33 change on the y-edges (wrong tensor component) or dropping one power of
    n_EO (Delta eps = -n^3 r33 E) changes the prediction by more than 40 %.
    """
    geom, r = section
    per_volt = [e["dneff"] / e["V"] for e in r["exact_x_r33"]]
    assert abs(r["dn_per_volt_x_r33"] / per_volt[0] - 1) < 1e-3
    assert abs(per_volt[1] / per_volt[0] - 1) < 5e-4
    assert r["dn_per_volt_x_r33"] < 0
    f = r["_fields"]
    d_x, d_y, _ = sm.pockels_delta_eps(geom, f["x"], f["y"], f["rf"], 1.0, "slot", include_r13=False,
                                       axis_from_field=False, masks=f["masks"])
    wrong = np.zeros_like(d_y)
    wrong[:-1, :] = 0.5 * (d_x[:, 1:] + d_x[:, :-1])
    m1 = sm.em14.perturbative_dneff(f["mode"], f["plane"], np.zeros_like(d_x), wrong)
    m2 = sm.em14.perturbative_dneff(f["mode"], f["plane"], d_x / sm.N_EO, d_y)
    for m in (m1, m2):
        assert abs(m / per_volt[0] - 1) > 0.4


def test_vpil_gamma_and_full_tensor(sm, section):
    """
    V_pi L = lambda/(4 |dn/dV|) = lambda w/(2 n^3 r33 Gamma) (identity, 1e-12); 0 < Gamma < 1. The full
    poled tensor (axis along the local field, r13 = r33/3) changes dn/dV by < 2 % in the slot model
    (E is nearly along x there, and r13 acts on the small E_y, E_z of the quasi-TE mode).

    Mutation: the single-arm phase-modulator formula lambda/(2 |dn/dV|) doubles V_pi L.
    """
    geom, r = section
    assert abs(r["vpil_from_gamma_Vmm"] / r["vpil_Vmm"] - 1) < 1e-12
    assert 0 < r["gamma_pert"] < 1
    assert abs(r["dn_per_volt_full"] / r["dn_per_volt_x_r33"] - 1) < 0.02
    lam_mm = sm.WAVELENGTH_M * 1e3
    assert abs(lam_mm / (2 * abs(r["dn_per_volt_x_r33"])) / r["vpil_Vmm"] - 2) < 1e-12


def test_conductor_rails_carry_the_voltage(sm, section):
    """
    With doped (conducting) rails, the line integral of E_x across the slot at mid-height is exactly V
    (discrete telescoping sum, 1e-12) and the slot-centre field is within 3 % of V/w; the capacitance
    exceeds the parallel-plate value eps0 eps h/w (fringing).

    Failure regime: with undoped, dielectric Si and the voltage applied at the vias (the limit
    omega tau_RC >> 1) the slot-centre field drops below 20 % of V/w.
    """
    geom, r = section
    f = r["_fields"]
    x, y, rf = f["x"], f["y"], f["rf"]
    j = int(np.argmin(np.abs(y - 0.5 * geom.h_rail)))
    xm = 0.5 * (x[1:] + x[:-1])
    sel = np.abs(xm) < 0.5 * geom.w_slot
    assert abs(np.sum(rf["Ex"][sel, j] * np.diff(x)[sel]) - 1.0) < 1e-12
    assert abs(r["E_centre_w_over_V"] - 1) < 0.03
    assert r["C_per_m"] > r["C_pp_per_m"]
    d = sm.rf_field_dielectric_si(geom, x, y)
    assert sm.slot_centre_field(geom, x, y, d) * geom.w_slot < 0.2


# ------------------------------------------------------------------------------------------------
# 2. Live formulas
# ------------------------------------------------------------------------------------------------
def test_fca_column_overlap_equals_absorption_formula(sm, section):
    """
    Uniform doping N: the loss from the per-column overlap sum_i alpha_bulk S_i equals
    Tutorial 3.14's absorption formula omega eps0 sum Im eps |e|^2 dA / (2P) with
    Im eps = n_Si alpha_bulk / k0 on the Si edges (1e-12), and the two-level profile with n_heavy =
    n_weak gives the same number. Mutation: the field-amplitude convention (factor 1/2) fails by 50 %.
    """
    geom, r = section
    f = r["_fields"]
    n = 1e17
    loss = sm.fca_loss_dB_per_mm(geom, r["fca_col_x"], r["fca_col_s"], n)
    fx, fy, _ = sm.mask_edge_fill(f["x"], f["y"], f["masks"]["si"])
    im = sm.N_SI * sm.fca_alpha_per_m(n) / sm.K0
    ref = sm.em14.absorption_dB_per_cm(f["mode"], f["plane"], im * fx, im * fy) / 10.0
    assert abs(loss / ref - 1) < 1e-12
    two = sm.fca_loss_dB_per_mm(geom, r["fca_col_x"], r["fca_col_s"], n, n, 0.5e-6)
    assert abs(two / loss - 1) < 1e-12
    assert abs(0.5 * loss / ref - 1) > 0.4


def test_rc_corner_matches_equivalent_circuit(sm):
    """
    One arm = slot capacitance C' in series with two slab resistances R' (each side): tau = 2 R' C'.
    In the circuit of Zwickel et al. (2020) the pair of slots is C_S = 2 C' and the four slabs G_S = 1/R',
    and their RC low-pass H = 1/(1 + j omega C_S/G_S) (Eq. 11) has the same corner. With their fitted
    C_S = 160 fF/mm and G_S = 2.76 mS/mm (Table 1, U_gate = 0) both give 2.75 GHz (1e-12).
    Mutation: forgetting the second slab (tau = R' C') doubles the corner.
    """
    C_S, G_S = 160e-12, 2.76
    tau = sm.rc_time_constant_s(C_S / 2, 1.0 / G_S)
    assert abs(tau / (C_S / G_S) - 1) < 1e-12
    assert abs(sm.f_rc_hz(tau) / 2.7454e9 - 1) < 1e-3
    assert abs(sm.f_rc_hz(0.5 * tau) / sm.f_rc_hz(tau) - 2) < 1e-12


def test_masetti_mobility_and_relaxation(sm):
    """
    Masetti electron mobility: -> mu_max at low doping (1 %), -> mu0 - mu1 at very high doping (5 %),
    decreasing in between; rho = 1/(q N mu). The dielectric relaxation time eps_Si eps0 rho of the
    slab doping range (1e16 .. 1e19 cm^-3) is < 1 ps, so the Si is a conductor at the 10-100 GHz drive
    (the RC charging of the slot, not the Si itself, sets the bandwidth).
    """
    p = sm.MASETTI_P
    assert abs(sm.electron_mobility_cm2(1e12) / p["mumax"] - 1) < 0.01
    assert abs(sm.electron_mobility_cm2(1e23) / (p["mu0"] - p["mu1"]) - 1) < 0.05
    n = np.logspace(14, 21, 50)
    assert np.all(np.diff(sm.electron_mobility_cm2(n)) < 0)
    assert np.all(sm.dielectric_relaxation_s(np.logspace(16, 19, 10)) < 1e-12)
    assert abs(sm.resistivity_ohm_m(1e17) * 1.602176634e-19 * 1e17 * 1e6 * sm.electron_mobility_cm2(1e17) * 1e-4 - 1) < 1e-12


def test_elmore_charging_time(sm):
    """
    Distributed slot charging: the column charges q = K phi of the left conductor sum to C' U (Gauss,
    1e-10), the Elmore time constant 2 sum q_i R(x_i) / U is below the lumped bound 2 R' C' (charge on the
    slab near the via sees less resistance), and it equals the lumped bound when all charge is moved
    onto the rail (1e-12) - the check that R(x) runs from the via.
    """
    geom = sm.Geometry()
    rc = sm.rc_analysis(geom, cpw=10, n_slot=8, pad=1.5e-6)
    assert abs(rc["q_col"].sum() / rc["C_per_m"] - 1) < 1e-10
    n = 1e17
    lumped = sm.rc_time_constant_s(rc["C_per_m"], sm.slab_resistance_ohm_m(geom, n))
    elmore = sm.elmore_tau_s(geom, rc["q_x"], rc["q_col"], n)
    assert 0.5 * lumped < elmore < lumped
    on_rail = sm.elmore_tau_s(geom, np.array([-0.5 * geom.w_slot]), np.array([rc["C_per_m"]]), n)
    assert abs(on_rail / lumped - 1) < 1e-12


# ------------------------------------------------------------------------------------------------
# 3. Artifact layer (Batch summaries in data/)
# ------------------------------------------------------------------------------------------------
def _rows(name, key):
    return sorted((r for r in _load(name).values() if r.get("ok")), key=key)


def test_slot_sweep(sm):
    """
    Slot widths 60-200 nm at 20 cpw / 16 cells across the slot: perturbation = exact re-solve (1e-3) at
    every width; the slot mode is rank 0; the slot-centre field is within 5 % of V/w; V_pi L at fixed
    in-device r33 grows monotonically with the slot width (the 1/w field gain beats the loss of
    optical confinement in narrow slots); the capacitance exceeds the parallel-plate value and grows
    monotonically with the polymer RF permittivity.
    """
    rows = _rows("slot.json", lambda r: r["geometry"]["w_slot"])
    assert len(rows) == 7
    for r in rows:
        ex = r["exact_x_r33"][0]["dneff"] / r["exact_x_r33"][0]["V"]
        assert abs(r["dn_per_volt_x_r33"] / ex - 1) < 1e-3
        assert r["mode_rank"] == 0
        assert abs(r["E_centre_w_over_V"] - 1) < 0.05
        assert r["C_per_m"] > r["C_pp_per_m"]
        caps = [r["C_per_m_vs_eps"][k] for k in sorted(r["C_per_m_vs_eps"], key=float)]
        assert np.all(np.diff(caps) > 0)
    v = np.array([r["vpil_Vmm"] for r in rows])
    assert np.all(np.diff(v) > 0)


def test_joint_mesh_convergence():
    """
    Joint refinement (cpw, cells across the slot) = (10, 4) ... (56, 128): V_pi L and Gamma change by
    < 0.5 % over the last refinement at both slot widths, and the field-enhancement ratio error
    |ratio - eps_Si/eps_EO| falls by 1.5-2.5x per refinement once the slot has >= 16 cells (first order).
    """
    d = _load("conv.json")
    for w in (190e-9, 100e-9):
        rows = sorted((r for r in d.values() if abs(r["geometry"]["w_slot"] - w) < 1e-12),
                      key=lambda r: r["n_slot"])
        v = [r["vpil_Vmm"] for r in rows]
        g = [r["gamma_pert"] for r in rows]
        assert abs(v[-2] / v[-1] - 1) < 5e-3 and abs(g[-2] / g[-1] - 1) < 5e-3
        e = [abs(r["enhancement_ratio"] - r["enhancement_ratio_exact"]) for r in rows if r["n_slot"] >= 16]
        assert all(1.5 < a / b < 2.5 for a, b in zip(e[:-1], e[1:])), e


def test_electrostatic_refinement_and_fringing():
    """
    Capacitance per length vs cells across the slot (8 .. 256): monotone, with successive differences
    shrinking by > 1.7x per doubling and > 2.2x over the last three (the r^(2/3) corner singularity
    predicts 2^(4/3) = 2.5), the two finest meshes agree to 0.1 %, and the Elmore RC time constant to
    0.5 %. Tall rails (w = 100 nm, h = 0.22 .. 3.2 um): C' - eps0 eps h/w (the end fringing) changes by
    < 5 % from 1.6 to 3.2 um, i.e. C' -> parallel plate + constant.
    """
    rows = _rows("es_conv.json", lambda r: r["n_slot"])
    C = np.array([r["C_per_m"] for r in rows])
    dC = np.abs(np.diff(C))
    assert np.all(np.diff(C) < 0)
    q = dC[:-1] / dC[1:]
    assert np.all(q > 1.7) and np.all(q[-3:] > 2.2), q
    assert abs(C[-2] / C[-1] - 1) < 1e-3
    tau = [r["tau_elmore_1e17_s"] for r in rows]
    assert abs(tau[-2] / tau[-1] - 1) < 5e-3
    tall = _rows("tall.json", lambda r: r["geometry"]["h_rail"])
    fr = [r["C_per_m"] - r["C_pp_per_m"] for r in tall]
    assert abs(fr[-2] / fr[-1] - 1) < 0.05


def test_domain_truncation():
    """
    Optics: BOX/cladding truncated at 1.0, 1.5 and 2.0 um give n_eff and V_pi L within 1e-3 (the mode has
    decayed). Electrostatics: the capacitance keeps growing with the domain (the slab fringe reaches
    microns), but the Elmore time constant, which weights each charge by the resistance it is fed
    through, changes by < 3 % from 4 to 8 um, while the lumped bound 2 R' C' changes by more.
    """
    rows = _rows("domain.json", lambda r: -r["geometry"]["y_min"])
    v = [r["vpil_Vmm"] for r in rows]
    n = [r["neff"] for r in rows]
    assert max(v) / min(v) - 1 < 1e-3 and max(n) - min(n) < 1e-3
    es = _rows("es_pad.json", lambda r: -r["geometry"]["y_min"])
    te = [r["tau_elmore_1e17_s"] for r in es]
    tl = [r["tau_lumped_1e17_s"] for r in es]
    assert abs(te[-1] / te[-2] - 1) < 0.03
    assert abs(tl[-1] / tl[-2] - 1) > abs(te[-1] / te[-2] - 1)


def test_td_3d_phase_shift_matches_mode_solver(sm):
    """
    3D FIT slot section, 5 V across the 190 nm slot (full poled tensor): the phase shift between two mode
    monitors 5 um apart gives dn_eff within 0.5 % of the same-discretisation reference (biased minus
    unbiased n_eff of the monitor modes solved on the 3D grid, same z spacing and time step) at every
    resolution. The cross-section re-solve (z spacing = smallest transverse cell) differs from it by the
    discrete z dispersion, which must shrink with refinement (the 12-cpw value is ~1 % off).
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("td_check_315_test", TUT_DIR / "td_check.py")
    tdm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdm)
    cross = {}
    for cpw in (12, 16, 20):
        r = _load(f"td_3d_cpw{cpw}.json")
        s = tdm.summarize(r)
        assert r["dneff_td"] < 0
        assert abs(s["ratio_td_monitor"] - 1) < 5e-3, (cpw, s)
        cross[cpw] = abs(s["ratio_td_cross_section"] - 1)
    assert cross[20] < cross[12], cross


def test_parallel_plate_formula_units(sm):
    """eps0 eps h/w for the default slot equals the hand value (unit check of the analytic reference)."""
    g = sm.Geometry()
    assert abs(sm.parallel_plate_C_per_m(g, 3.0) / (epsilon_0 * 3.0 * 220 / 190) - 1) < 1e-12


# ------------------------------------------------------------------------------------------------
# 4. Gamma reconciliation with Kieninger et al. (2018), Supplement 1
# ------------------------------------------------------------------------------------------------
def test_kieninger_gamma_definition_live(sm):
    """
    Eq. (S6) of Kieninger et al. (2018) on the live (10 cpw, 8 cells/slot) fabricated cross-section
    (5 deg sidewalls, 150 nm EO-filled trench):

    * its diagonal part equals first-order perturbation theory with the poling profile
      r = r33 |E| / mean_slot|E| (`pockels_delta_eps(model='kieninger')`) and an exact mode re-solve with
      that Delta eps (1e-3): the integral is the physical phase shift of that poling model;
    * the A_EO window of Fig. S3(b) (0.9 x 0.7 um) captures the full integral (0.5 %), as stated there;
    * on vertical walls, slot only, Eq. (S6) and this tutorial's slot Gamma agree within 3 % (|E| ~ U/w in
      the slot, the definitions differ only by the |E|/mean weighting and the oblique terms);
    * Gamma grows slot < slot + trench < all polymer (poled material only adds phase shift).

    Failure regime: dropping the over-etch (trench = 0) makes slot + trench equal to slot, and capping
    r at the slot value or dropping the |E| weight changes the cladding term (see the artifact test).
    """
    from dataclasses import replace

    fab = sm.analyse_kieninger(replace(sm.Geometry(), **sm.KIENINGER_2018_SIM), cpw=10, n_slot=8)
    assert abs(fab["gamma_k_pert_diag"] / fab["gamma_k_all_diag"] - 1) < 1e-9
    assert abs(fab["gamma_k_exact_diag"] / fab["gamma_k_pert_diag"] - 1) < 1e-3
    assert abs(fab["gamma_k_window"] / fab["gamma_k_all"] - 1) < 5e-3
    assert fab["gamma_k_slot"] < fab["gamma_k_slot_trench"] - 5e-3 < fab["gamma_k_all"] - 1e-2
    vert = sm.analyse_kieninger(sm.Geometry(), cpw=10, n_slot=8)
    assert abs(vert["gamma_k_slot"] / vert["gamma_ours"] - 1) < 0.03
    assert abs(vert["gamma_k_slot_trench"] - vert["gamma_k_slot"]) < 1e-12


def test_kieninger_oblique_term_independent_discretisation(sm):
    """
    The oblique (cross) term of Eq. (S6), 2 E_x E_y Re(e_x e_y*), is evaluated by `gamma_kieninger` on cell
    centres from the native edge fields. An independent evaluation of the whole integrand
    |E_RF . e|^2 with every field averaged to the nodes (dual-cell areas) gives the same cross-term share
    of Gamma within 0.5 percentage points (both ~4 % at this mesh, 5 % converged).

    Failure regime: dropping the cross term (share 0) or flipping its sign (share ~ -4 %) fails.
    """
    from dataclasses import replace

    from scipy.constants import c

    from wakis.electrostatics import _dual_lengths

    g = replace(sm.Geometry(), **sm.KIENINGER_2018_SIM)
    x, y = sm.build_mesh(g, 10, 8)
    m = sm.cell_masks(g, x, y)
    f = m["fill"]
    rf = sm.rf_field(g, x, y, 1.0, sm.EPS_RF_EO, m)
    s = sm.em14.optical_solver(x, y, *sm.optical_permittivity(g, x, y, m))
    mode = sm.te_slot_mode(s, g)
    plane = sm.em14.plane_of(s)
    eo = 1 - f["si"] - f["box"]
    gk, gd, e_bar = sm.gamma_kieninger(g, mode, plane, rf, eo, f["slot"])
    nx, ny = x.size, y.size
    Ex, Ey = rf["Ex"], rf["Ey"]
    exr = np.zeros((nx, ny))
    exr[1:-1], exr[0], exr[-1] = 0.5 * (Ex[1:] + Ex[:-1]), Ex[0], Ex[-1]
    eyr = np.zeros((nx, ny))
    eyr[:, 1:-1], eyr[:, 0], eyr[:, -1] = 0.5 * (Ey[:, 1:] + Ey[:, :-1]), Ey[:, 0], Ey[:, -1]
    eb, ec = mode.e["b"][: nx - 1, :ny], mode.e["c"][:nx, : ny - 1]
    exo = np.zeros((nx, ny), complex)
    exo[1:-1] = 0.5 * (eb[1:] + eb[:-1])
    eyo = np.zeros((nx, ny), complex)
    eyo[:, 1:-1] = 0.5 * (ec[:, 1:] + ec[:, :-1])
    rho = sm.em14._node_average(x, y, eo)
    dA = np.outer(_dual_lengths(x), _dual_lengths(y))
    full = np.sum(rho * np.abs(exr * exo + eyr * eyo) ** 2 * dA)
    diag = np.sum(rho * (np.abs(exr * exo) ** 2 + np.abs(eyr * eyo) ** 2) * dA)
    share_nodal = full / diag - 1
    share_edge = gk / gd - 1
    assert 0.02 < share_edge < 0.08
    assert abs(share_edge - share_nodal) < 5e-3
    assert abs(c * epsilon_0 * sm.N_EO / 2 * g.w_slot / e_bar * full / gk - 1) < 0.2  # same magnitude


def test_kieninger_gamma_reconciled(sm):
    """
    Committed Batch run (``kieninger.json``, 40 cpw, 64 cells across the slot): on the cross-section of
    Kieninger et al. (2018), Suppl. 1 (5 deg walls, 150 nm EO-filled trench), with their overlap definition
    Eq. (S6) and their poling model, this model reproduces their published interaction factor
    Gamma = 0.208 (Fig. S5) at 190 nm within the +-0.011 they state for it. The tolerance is theirs; the
    residual (+0.007, +3 %) is recorded in the notebook. The mesh is converged (vs 56 cpw / 128 cells:
    < 0.5 %), the slope dGamma/dn_EO matches Fig. S5 (0.011 per 0.1) within 30 %, and Gamma vs slot width
    lies within the same +-0.011 of Fig. S4 at every width inside its range (112-317 nm).

    Failure regime: the slot-only definition of Section 5 (0.167) misses 0.208 by 0.041, and the
    Eq. (S6) integral restricted to slot + trench (0.193) by 0.015: both fail the first gate, so the
    test separates the definitions.
    """
    d = _load("kieninger.json")
    ref = sm.KIENINGER_2018_SUPP
    tol = ref["dgamma_for_dn_0p1"]
    fab = d["step_fab_fine"]
    assert abs(fab["gamma_k_window"] - ref["gamma_190nm"]) < tol
    assert abs(fab["gamma_k_window"] / fab["gamma_k_all"] - 1) < 5e-3
    for wrong in (d["step_vertical_fine"]["gamma_ours"], fab["gamma_k_slot_trench"]):
        assert abs(wrong - ref["gamma_190nm"]) > tol
    fin = d["conv_cpw56_ns128"]
    assert abs(fab["gamma_k_window"] / fin["gamma_k_window"] - 1) < 5e-3
    assert abs(fab["gamma_k_exact_diag"] / fab["gamma_k_pert_diag"] - 1) < 1e-3
    slope = (d["n_1.91"]["gamma_k_window"] - d["n_1.71"]["gamma_k_window"]) / 0.2
    assert abs(slope / (ref["dgamma_for_dn_0p1"] / 0.1) - 1) < 0.3
    ws = sorted([fab] + [r for k, r in d.items() if k.startswith("w_")], key=lambda r: r["geometry"]["w_slot"])
    w_nm = np.array([r["geometry"]["w_slot"] * 1e9 for r in ws])
    inside = (w_nm >= ref["fig_s4_w_nm"][0]) & (w_nm <= ref["fig_s4_w_nm"][-1])
    assert inside.sum() >= 5
    g_ref = np.interp(w_nm, ref["fig_s4_w_nm"], ref["fig_s4_gamma"])
    g = np.array([r["gamma_k_window"] for r in ws])
    assert np.all(np.abs(g - g_ref)[inside] < tol)
    assert np.all(np.diff(g) < 0) and np.all(np.diff(g_ref) < 0)
