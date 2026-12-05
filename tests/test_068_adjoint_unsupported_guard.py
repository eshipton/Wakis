# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

import numpy as np
import pytest

import wakis
from wakis.gain import FourLevelGain
from wakis.inverse import AdjointSimulation, AdjointStepper, MaterialGrid
from wakis.materials import Debye, DispersiveMaterial, Drude, Lorentz
from wakis.nonlinear import KerrMaterial
from wakis.sources import CurrentSource, GaussianSource
from wakis.time_varying import StepProfile, TimeVaryingMaterial


def _make_solver(kind=None):
    """Build a small 3D FIT solver with an optional material block."""
    grid = wakis.GridFIT3D(-0.1, 0.1, -0.1, 0.1, -0.1, 0.1, 14, 12, 12, verbose=0)
    solver = wakis.SolverFIT3D(
        grid, cfln=0.5, bc_low=["pec"] * 3, bc_high=["pec"] * 3, n_pml=4, verbose=0
    )
    box = {"center": (0.0, 0.04, 0.0), "size": (0.05, 0.05, 0.05)}
    if kind == "nonlinear":
        solver.add_nonlinear_material(KerrMaterial(eps_inf=2.25, chi3=1e-18), **box)
    elif kind == "gain":
        fg = FourLevelGain(
            omega_a=2.0 * np.pi * 1.0e9,
            gamma_a=2.0 * np.pi * 0.1e9,
            tau_21=1.0e-6,
            tau_10=1.0e-9,
            tau_32=1.0e-9,
            N_total=1.0e18,
            pump_rate=1.0e6,
            kappa_a=1.0e-10,
        )
        solver.add_gain_material(fg, **box)
    elif kind == "time-varying":
        tv = TimeVaryingMaterial(eps_r=StepProfile(1.5, 2.5, t_switch=2.0 * solver.dt))
        solver.add_time_varying_material(tv, **box)
    elif kind == "dispersive":
        mat = DispersiveMaterial(
            2.0,
            [
                Lorentz(1.5, 2 * np.pi * 3.5e9, 2 * np.pi * 0.4e9),
                Drude(2 * np.pi * 2e9, 2 * np.pi * 0.5e9),
                Debye(0.8, 1e-10),
            ],
            sigma=0.02,
        )
        solver.add_dispersive_material(mat, **box)
    return solver


def _make_sim(kind):
    """Build a minimal AdjointSimulation whose solver registers `kind`."""
    f0 = 3e9
    sources = [
        CurrentSource(GaussianSource(f0, 1e9), component="z", center=(-0.05, 0.0, 0.0))
    ]
    monitors = {
        "probe": wakis.DFTMonitor([f0], components=["Ez"], center=(0.05, 0.0, 0.0))
    }
    design = MaterialGrid(
        center=(0.0, -0.04, 0.0),
        size=(0.04, 0.04, 0.04),
        shape=(2, 2, 2),
        eps_min=1.0,
        eps_max=4.0,
    )
    return AdjointSimulation(
        lambda: _make_solver(kind), sources, monitors, design, Nt=6
    )


@pytest.mark.parametrize("kind", ["nonlinear", "gain", "time-varying"])
def test_adjoint_stepper_unsupported_raises(kind):
    """AdjointStepper refuses solvers with nonlinear, gain or time-varying media."""
    solver = _make_solver(kind)
    solver.one_step()
    with pytest.raises(NotImplementedError, match=kind):
        AdjointStepper(solver)


@pytest.mark.parametrize("kind", ["nonlinear", "gain", "time-varying"])
def test_adjoint_simulation_unsupported_guard(kind):
    """
    AdjointSimulation.forward refuses record=True when the solver has
    nonlinear, gain or time-varying media, while record=False (objective-only)
    runs and returns monitor outputs.
    """
    sim = _make_sim(kind)
    rho = np.full(sim.design.shape, 0.5)
    with pytest.raises(NotImplementedError, match=kind):
        sim.forward(rho, record=True)

    out = sim.forward(rho, record=False)
    assert "probe" in out and "Ez" in out["probe"]
    assert out["probe"]["Ez"].shape[0] == 1
    assert np.all(np.isfinite(out["probe"]["Ez"]))


@pytest.mark.parametrize("kind", ["plain", "dispersive"])
def test_adjoint_stepper_supported_builds(kind):
    """AdjointStepper still builds for plain and dispersive solvers."""
    solver = _make_solver(None if kind == "plain" else kind)
    solver.one_step()
    stepper = AdjointStepper(solver)
    state = stepper.zero_state()
    assert "E" in state and "H" in state


def test_jax_simulation_nonlinear_raises():
    """jax.grad of jax_simulation with a nonlinear material raises."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from wakis.inverse import jax_simulation

    sim = _make_sim("nonlinear")
    simulate = jax_simulation(sim)
    rho = np.full(sim.design.shape, 0.5)
    with pytest.raises(Exception, match="does not support"):
        jax.grad(
            lambda r: jax.numpy.sum(jax.numpy.abs(simulate(r)["probe"]["Ez"]) ** 2)
        )(rho)
