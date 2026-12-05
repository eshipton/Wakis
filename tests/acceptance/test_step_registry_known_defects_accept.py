"""
Locked acceptance tests pinning two composition defects of the wrapper chain.

Both tests assert the correct behaviour and are expected to fail on the
wrapper chain (strict xfail on AssertionError only, so an import or API
error is not mistaken for the defect). The milestone that fixes a defect
removes its marker in the same change.

D1: time-varying permeability is applied after the E update.
D6: materials of different families sharing edges are both applied.
"""

import os

import numpy as np
import pytest
from scipy.constants import c as c_light
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0

from wakis import GridFIT3D, SolverFIT3D
from wakis.dispersive import DispersiveMaterial, Lorentz, _restrict_group
from wakis.time_varying import StepProfile, TimeVaryingMaterial, _restrict_tv_group


def _line_solver(n_z, mu_r=1.0):
    """1D periodic line along z (Ex, Hy), n_z cells, length 1 m."""
    grid = GridFIT3D(-0.05, 0.05, -0.05, 0.05, 0.0, 1.0, 2, 2, n_z + 1, verbose=0)
    return SolverFIT3D(
        grid,
        bc_low=["periodic"] * 3,
        bc_high=["periodic"] * 3,
        bg=[1.0, mu_r],
        cfln=0.2,
        verbose=0,
    )


def _per_step_amplitude_factor(mu_solver, mu_material, n_steps=400):
    """Fitted per-step factor of the amplitude of spatial mode 3."""
    solver = _line_solver(45, mu_r=mu_solver)
    n_z = solver.Nz - 1
    dz_m = float(solver.grid.dz[0])
    dt_s = float(solver.dt)
    k_z = 2.0 * np.pi * 3 / (n_z * dz_m)
    z_e = np.arange(n_z) * dz_m
    z_h = (np.arange(n_z) + 0.5) * dz_m
    speed = c_light / np.sqrt(mu_material)
    theta2 = 4.0 * (speed * dt_s / dz_m) ** 2 * np.sin(0.5 * k_z * dz_m) ** 2
    omega = 2.0 / dt_s * np.arcsin(0.5 * np.sqrt(theta2))
    impedance = np.sqrt(mu_0 * mu_material / eps_0)
    solver.E[0, 0, :n_z, "x"] = np.cos(k_z * z_e)
    solver.H[0, 0, :n_z, "y"] = np.cos(k_z * z_h + 0.5 * omega * dt_s) / impedance
    solver.add_time_varying_material(
        TimeVaryingMaterial(mu_r=StepProfile(mu_material, mu_material, t_switch=-1.0))
    )
    basis = np.exp(-1j * k_z * z_e)
    amplitude = np.empty(n_steps)
    for n in range(n_steps):
        solver.one_step()
        amplitude[n] = abs(np.sum(np.asarray(solver.E[0, 0, :n_z, "x"]) * basis))
    slope = np.polyfit(np.arange(n_steps), np.log(amplitude), 1)[0]
    predicted_defect = np.sqrt(1.0 - (mu_material / mu_solver - 1.0) * theta2)
    return float(np.exp(slope)), float(predicted_defect)


def test_static_permeability_control_keeps_mode_amplitude():
    """Control that must pass before and after: material mu equals solver mu."""
    factor, _ = _per_step_amplitude_factor(1.5, 1.5)
    assert abs(factor - 1.0) < 1e-8


# D1 fixed on fix/d1-time-varying-mu (merged 2026-12-03): mu(t) now applied before the E
# update; this was a strict xfail with measured per-step factors 0.9984320 / 1.0015683.
@pytest.mark.parametrize("mu_solver,mu_material", [(1.0, 2.0), (2.0, 1.0)])
def test_time_varying_permeability_keeps_mode_amplitude(mu_solver, mu_material):
    """
    A lossless medium with constant mu(t) must neither damp nor amplify a
    mode: |factor - 1| < 1e-8 per step. The defect gives
    sqrt(1 - (mu/mu_s - 1) theta^2), about 1.6e-3 away from 1 here.
    """
    factor, predicted_defect = _per_step_amplitude_factor(mu_solver, mu_material)
    assert abs(predicted_defect - 1.0) > 1e-3  # the case can show the defect
    assert abs(factor - 1.0) < 1e-8


def _rows_of(groups):
    return np.concatenate(
        [g["idx_host"] for g in groups] + [np.empty(0, dtype=np.int64)]
    )


def _overlap_run(order, clip_by_hand, n_steps=37):
    """Lorentz box and time-varying box sharing part of their edges, added in `order`."""
    solver = _line_solver(45)
    n_z = solver.Nz - 1
    dz_m = float(solver.grid.dz[0])
    k_z = 2.0 * np.pi * 3 / (n_z * dz_m)
    solver.E[0, 0, :n_z, "x"] = np.cos(k_z * np.arange(n_z) * dz_m)
    lorentz = DispersiveMaterial(
        eps_inf=1.0, poles=[Lorentz(1.5, 2.0 * np.pi * 3e8, 0.0)]
    )
    varying = TimeVaryingMaterial(eps_r=StepProfile(2.0, 2.0, t_switch=-1.0))
    # Boxes 0.15..0.35 m and 0.25..0.45 m along z: they share 0.25..0.35 m
    size = (1.0, 1.0, 0.2)
    add = {
        "d": lambda: solver.add_dispersive_material(
            lorentz, center=(0.0, 0.0, 0.25), size=size
        ),
        "t": lambda: solver.add_time_varying_material(
            varying, center=(0.0, 0.0, 0.35), size=size
        ),
    }
    for key in order:
        add[key]()
    if clip_by_hand:
        # Independent construction: give the shared edges to the later material
        d_rows = _rows_of(solver._dispersive_groups)
        t_rows = _rows_of(solver._time_varying_groups)
        if order == "dt":  # time-varying added last: it keeps the shared edges
            for g in solver._dispersive_groups:
                _restrict_group(g, ~np.isin(g["idx_host"], t_rows), solver.E.xp)
        else:  # dispersive added last
            for g in solver._time_varying_groups:
                _restrict_tv_group(g, ~np.isin(g["idx_host"], d_rows))
    for _ in range(n_steps):
        solver.one_step()
    return np.asarray(solver.E.toarray()).copy(), np.asarray(solver.H.toarray()).copy()


@pytest.mark.xfail(
    condition=os.environ.get("WAKIS_STEP_COMPOSER", "registry") == "legacy",
    strict=True,
    raises=AssertionError,
    reason="D6 is fixed in the registry composer (M3) and remains in the legacy "
    "composer: dispersive and time-varying groups do not exclude each other on "
    "the legacy wrapper chain, so both are applied on the 13 shared edges.",
)
@pytest.mark.parametrize("order", ["dt", "td"])
def test_shared_edges_are_updated_by_one_material_only(order):
    """
    Painting a second material over a first one must leave every shared edge
    to the later material: the run equals, bit for bit, the run in which the
    earlier group was restricted by hand.
    """
    e_auto, h_auto = _overlap_run(order, clip_by_hand=False)
    e_ref, h_ref = _overlap_run(order, clip_by_hand=True)
    assert np.array_equal(e_auto, e_ref)
    assert np.array_equal(h_auto, h_ref)


def test_hand_clipped_reference_depends_on_which_material_keeps_the_edges():
    """Control: the two references differ, so the test above can tell them apart."""
    e_dt, _ = _overlap_run("dt", clip_by_hand=True)
    e_td, _ = _overlap_run("td", clip_by_hand=True)
    assert np.max(np.abs(e_dt - e_td)) > 1e-3 * np.max(np.abs(e_dt))
