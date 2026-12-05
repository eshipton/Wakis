# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Order-independent tensor-averaging exclusion guard for E-edge material owners.

Verifies that off-diagonal permittivity tensor couplings (`wakis.tensor_averaging`)
are dropped on edges owned by post-step E-field updates (`dispersive_e`,
`network`, `nonlinear`, `gain`, `time_varying_e`) regardless of whether the
material is added before or after the tensor operator is installed.
"""

import warnings

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c

import wakis
import wakis.tensor_averaging as ta
from wakis.dispersive import DispersiveMaterial, Drude, Lorentz
from wakis.gain import SaturableGain
from wakis.inverse import MaterialGrid
from wakis.nonlinear import KerrMaterial
from wakis.sources import CurrentSource, GaussianSource
from wakis.time_varying import TimeVaryingMaterial


def _make_tensor_setup():
    """Return a small 2D solver, a tensor-smoothed MaterialGrid, and density rho."""
    length = 0.08
    n_cells = 8
    h = length / n_cells
    grid = wakis.GridFIT3D(
        -length / 2,
        length / 2,
        -length / 2,
        length / 2,
        -h / 2,
        h / 2,
        n_cells + 1,
        n_cells + 1,
        2,
        verbose=0,
    )
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "periodic"],
        bc_high=["pec", "pec", "periodic"],
        cfln=0.4,
        verbose=0,
    )
    design = MaterialGrid(
        center=(-0.01, 0.0, 0.0),
        size=(0.03, 0.04, 0.0),
        shape=(5, 5, 1),
        eps_min=1.0,
        eps_max=4.0,
        smoothing="tensor",
    )
    u = np.linspace(-1.0, 1.0, 5)
    x_grid, y_grid = np.meshgrid(u, u, indexing="ij")
    rho = np.clip(0.5 + 0.35 * x_grid + 0.25 * y_grid, 0.05, 0.95)[:, :, None]
    return solver, design, rho


def _make_source(amplitude=1.0):
    """Return a fresh Gaussian y-directed current source near the tensor interface."""
    return CurrentSource(
        GaussianSource(3.0e9, 1.5e9),
        component="y",
        center=(-0.005, 0.0, 0.0),
        amplitude=amplitude,
    )


def test_kerr_order_independent():
    """
    Kerr nonlinear material at a tensor-averaged anisotropic interface gives
    identical E and H fields (to round-off, <= 1e-12 * max|field|) for both
    public construction orders:
    1. `solver.add_nonlinear_material(...)` before `design.apply(solver, rho)`
       (material registered before `TensorOperator.install`).
    2. `design.apply(solver, rho)` before `solver.add_nonlinear_material(...)`
       (material registered after `TensorOperator.install`, triggering
       `refresh_exclusion`).
    """
    box_center = (0.016, 0.0, 0.0)
    box_size = (0.018, 0.04, 0.0)
    mat = KerrMaterial(eps_inf=2.25, chi3=1.0e-18)

    # Order 1: Kerr material added before tensor operator installation
    s_before, d_before, rho_before = _make_tensor_setup()
    s_before.add_nonlinear_material(mat, center=box_center, size=box_size)
    d_before.apply(s_before, rho_before)
    s_before.emsolve(25, source=[_make_source(amplitude=1.0e7)])

    # Order 2: Tensor operator installed before Kerr material is added
    s_after, d_after, rho_after = _make_tensor_setup()
    d_after.apply(s_after, rho_after)
    s_after.add_nonlinear_material(mat, center=box_center, size=box_size)
    s_after.emsolve(25, source=[_make_source(amplitude=1.0e7)])

    e_before, h_before = s_before.E.toarray(), s_before.H.toarray()
    e_after, h_after = s_after.E.toarray(), s_after.H.toarray()
    assert np.max(np.abs(e_before - e_after)) <= 1.0e-12 * np.max(np.abs(e_before))
    assert np.max(np.abs(h_before - h_after)) <= 1.0e-12 * np.max(np.abs(h_before))


def test_time_varying_order_independent():
    """
    Time-varying material at a tensor-averaged anisotropic interface gives
    identical E and H fields (to round-off, <= 1e-12 * max|field|) for both
    public construction orders:
    1. `solver.add_time_varying_material(...)` before `design.apply(solver, rho)`.
    2. `design.apply(solver, rho)` before `solver.add_time_varying_material(...)`.
    """
    box_center = (0.016, 0.0, 0.0)
    box_size = (0.018, 0.04, 0.0)

    def build_and_run(order):
        solver, design, rho = _make_tensor_setup()
        t0 = 10.0 * solver.dt
        mat = TimeVaryingMaterial(
            eps_r=lambda t: 1.5 + 1.5 / (1.0 + np.exp(-(t - t0) / (2.0 * solver.dt)))
        )
        if order == "before":
            solver.add_time_varying_material(mat, center=box_center, size=box_size)
            design.apply(solver, rho)
        else:
            design.apply(solver, rho)
            solver.add_time_varying_material(mat, center=box_center, size=box_size)
        solver.emsolve(25, source=[_make_source(amplitude=1.0)])
        return solver.E.toarray(), solver.H.toarray()

    e_before, h_before = build_and_run("before")
    e_after, h_after = build_and_run("after")
    assert np.max(np.abs(e_before - e_after)) <= 1.0e-12 * np.max(np.abs(e_before))
    assert np.max(np.abs(h_before - h_after)) <= 1.0e-12 * np.max(np.abs(h_before))


def test_gain_order_independent():
    """
    Gain material at a tensor-averaged anisotropic interface gives identical E
    and H fields (to round-off, <= 1e-12 * max|field|) for both public
    construction orders:
    1. `solver.add_dispersive_material(...)` and `solver.add_gain_material(...)`
       before `design.apply(solver, rho)`.
    2. `design.apply(solver, rho)` before `solver.add_dispersive_material(...)`
       and `solver.add_gain_material(...)`.
    Also verifies that a standalone `SaturableGain` in the linear unsaturated
    limit (`I_sat=np.inf`) added before or after `design.apply` matches its
    equivalent `DispersiveMaterial` to round-off.
    """
    w0 = 2.0 * np.pi * 3.0e9
    gamma = 0.1 * w0
    eps_inf = 2.25
    host = DispersiveMaterial(eps_inf=eps_inf, poles=[Lorentz(0.5, w0, gamma)])
    gain = SaturableGain(eps_inf=eps_inf, g0=5.0, omega_0=w0, gamma=gamma, I_sat=1.0e3)
    host_center, host_size = (0.016, 0.0, 0.0), (0.018, 0.05, 0.08)
    gain_center, gain_size = (0.016, 0.0, 0.0), (0.018, 0.025, 0.08)

    # Order 1: materials added before tensor operator installation
    s_before, d_before, rho_before = _make_tensor_setup()
    s_before.add_dispersive_material(host, center=host_center, size=host_size)
    s_before.add_gain_material(gain, center=gain_center, size=gain_size)
    d_before.apply(s_before, rho_before)
    s_before.emsolve(25, source=[_make_source(amplitude=10.0)])

    # Order 2: tensor operator installed before materials are added
    s_after, d_after, rho_after = _make_tensor_setup()
    d_after.apply(s_after, rho_after)
    s_after.add_dispersive_material(host, center=host_center, size=host_size)
    s_after.add_gain_material(gain, center=gain_center, size=gain_size)
    s_after.emsolve(25, source=[_make_source(amplitude=10.0)])

    e_before, h_before = s_before.E.toarray(), s_before.H.toarray()
    e_after, h_after = s_after.E.toarray(), s_after.H.toarray()
    assert np.max(np.abs(e_before - e_after)) <= 1.0e-12 * np.max(np.abs(e_before))
    assert np.max(np.abs(h_before - h_after)) <= 1.0e-12 * np.max(np.abs(h_before))

    # Standalone gain before vs after tensor install and vs equivalent Lorentz pole
    g0_pass = -5.0
    passive_gain = SaturableGain(
        eps_inf=eps_inf, g0=g0_pass, omega_0=w0, gamma=gamma, I_sat=np.inf
    )
    delta_eps = -c * np.sqrt(eps_inf) * gamma * g0_pass / (w0**2)
    passive_lor = DispersiveMaterial(
        eps_inf=eps_inf, poles=[Lorentz(delta_eps, w0, gamma)]
    )

    s_g1, d_g1, rho_g1 = _make_tensor_setup()
    s_g1.add_gain_material(passive_gain, center=gain_center, size=gain_size)
    d_g1.apply(s_g1, rho_g1)
    s_g1.emsolve(25, source=[_make_source(amplitude=10.0)])

    s_g2, d_g2, rho_g2 = _make_tensor_setup()
    d_g2.apply(s_g2, rho_g2)
    s_g2.add_gain_material(passive_gain, center=gain_center, size=gain_size)
    s_g2.emsolve(25, source=[_make_source(amplitude=10.0)])

    s_lor, d_lor, rho_lor = _make_tensor_setup()
    d_lor.apply(s_lor, rho_lor)
    s_lor.add_dispersive_material(passive_lor, center=gain_center, size=gain_size)
    s_lor.emsolve(25, source=[_make_source(amplitude=10.0)])

    e_g1, e_g2, e_lor = s_g1.E.toarray(), s_g2.E.toarray(), s_lor.E.toarray()
    assert np.max(np.abs(e_g1 - e_g2)) <= 1.0e-12 * np.max(np.abs(e_g1))
    assert np.max(np.abs(e_g2 - e_lor)) <= 1.0e-12 * np.max(np.abs(e_lor))


def test_owned_edges_absent_from_tensor_kp():
    """
    Verify that all E-edge owners (`dispersive_e` including subcell sheets,
    `network`, `nonlinear`, `gain`, `time_varying_e`) are registered in
    `solver._owned_edge_sets`, magnetic H-edge groups are excluded from
    `solver._owned_edge_sets`, and `op.Kp` has zero off-diagonal entries in the
    rows and columns of every owned edge.
    """
    solver, design, rho = _make_tensor_setup()
    design.apply(solver, rho)
    op = solver.tensor_operator
    coupled_initial = op.rows.copy()
    assert coupled_initial.size > 0

    w0 = 2.0 * np.pi * 3.0e9
    disp_mat = DispersiveMaterial(eps_inf=2.0, poles=[Lorentz(0.4, w0, 0.1 * w0)])
    gain_mat = SaturableGain(eps_inf=2.0, g0=2.0, omega_0=w0, gamma=0.1 * w0, I_sat=1e3)
    kerr_mat = KerrMaterial(eps_inf=2.0, chi3=1.0e-19)
    tv_mat = TimeVaryingMaterial(eps_r=lambda t: 1.5 + 0.2 * np.sin(w0 * t))
    tv_h_mat = TimeVaryingMaterial(eps_r=1.0, mu_r=lambda t: 1.2 + 0.1 * np.sin(w0 * t))

    # Register dispersive, gain (restricting part of dispersive), nonlinear,
    # time-varying E, time-varying H, and a dispersive subcell sheet
    solver.add_dispersive_material(
        disp_mat, center=(-0.015, 0.0, 0.0), size=(0.015, 0.03, 0.0)
    )
    disp_before_restrict = solver._owned_edge_sets["dispersive_e"].copy()
    solver.add_gain_material(
        gain_mat, center=(-0.015, 0.0, 0.0), size=(0.015, 0.015, 0.0)
    )
    assert solver._owned_edge_sets["dispersive_e"].size < disp_before_restrict.size
    assert (
        np.intersect1d(
            solver._owned_edge_sets["dispersive_e"], solver._owned_edge_sets["gain"]
        ).size
        == 0
    )

    solver.add_nonlinear_material(
        kerr_mat, center=(-0.002, 0.0, 0.0), size=(0.012, 0.03, 0.0)
    )
    solver.add_time_varying_material(
        tv_mat, center=(0.012, 0.0, 0.0), size=(0.012, 0.03, 0.0)
    )
    solver.add_time_varying_material(
        tv_h_mat, center=(0.0, 0.0, 0.0), size=(0.02, 0.02, 0.0)
    )
    solver.add_sheet(
        normal="x",
        position=0.0,
        center=(0.0, 0.0, 0.0),
        size=(0.0, 0.03, 0.08),
        material=disp_mat,
        thickness=1.0e-4,
        mode="ade",
    )

    assert set(solver._owned_edge_sets.keys()) == {
        "dispersive_e",
        "nonlinear",
        "gain",
        "time_varying_e",
    }
    assert len(getattr(solver, "_time_varying_h_groups", ())) == 1

    owned = ta.owned_edges(solver)
    assert owned.dtype == np.int64
    assert np.intersect1d(coupled_initial, owned).size > 0
    assert np.intersect1d(op.rows, owned).size == 0

    # Embed op.Kp_host into the full (3*N, 3*N) edge space and verify zero
    # off-diagonal coupling on all rows and columns of owned edges
    coo = op.Kp_host.tocoo()
    full_rows = op.rows[coo.row]
    full_cols = op.rows[coo.col]
    assert not np.any(np.isin(full_rows, owned))
    assert not np.any(np.isin(full_cols, owned))

    # Also verify dispersive_network registration under "network"
    rad = 0.04
    h_net = 2.0 * rad / 8
    rod = pv.Cylinder(
        center=(0.002, -0.001, 0.0),
        direction=(0, 0, 1),
        radius=rad / 2,
        height=20.0 * h_net,
        resolution=360,
    ).triangulate()
    grid_net = wakis.GridFIT3D(
        -rad,
        rad,
        -rad,
        rad,
        -h_net / 2,
        h_net / 2,
        9,
        9,
        2,
        stl_solids={"rod": rod},
        stl_materials={"rod": DispersiveMaterial(1.5, [Drude(w0, 0.05 * w0)])},
        conformal="tensor",
        verbose=0,
    )
    solver_net = wakis.SolverFIT3D(
        grid_net,
        bc_low=["pec", "pec", "periodic"],
        bc_high=["pec", "pec", "periodic"],
        use_stl=True,
        verbose=0,
    )
    assert "network" in solver_net._owned_edge_sets
    owned_net = ta.owned_edges(solver_net)
    assert np.intersect1d(solver_net.tensor_operator.rows, owned_net).size == 0


def test_tensor_overlap_warning():
    """
    Verify that adding a nonlinear or gain material on a solver with
    `conformal='tensor'` emits one `UserWarning` matching `'tensor'` per
    distinct set of owner names, without spamming on repeated refreshes.
    """
    solver, design, rho = _make_tensor_setup()
    design.apply(solver, rho)
    mat_nl = KerrMaterial(eps_inf=2.25, chi3=1.0e-18)

    with pytest.warns(UserWarning, match="tensor"):
        solver.add_nonlinear_material(
            mat_nl, center=(0.0, 0.0, 0.0), size=(0.02, 0.02, 0.0)
        )

    # Repeated refresh with the same owner set [nonlinear] does not warn again
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ta.refresh_exclusion(solver)
    assert len(rec) == 0

    # Adding a second owner type [nonlinear, gain] emits one warning for the new set
    w0 = 2.0 * np.pi * 3.0e9
    mat_gain = SaturableGain(
        eps_inf=2.25, g0=2.0, omega_0=w0, gamma=0.1 * w0, I_sat=1.0e3
    )
    with pytest.warns(UserWarning, match="tensor"):
        solver.add_gain_material(
            mat_gain, center=(0.015, 0.0, 0.0), size=(0.015, 0.02, 0.0)
        )
