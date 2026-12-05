"""
Scenario builders for each time-step module kind in spec table 3.4.

Every builder constructs a 13 x 11 x 7 cell `SolverFIT3D` (14 x 12 x 8 primal
nodes on `[-0.13, 0.13] x [-0.11, 0.11] x [-0.07, 0.07]` m), seeds `E` [V/m]
and `H` [A/m] from `np.random.default_rng(3)`, optionally attaches the module
(`include_module=True` by default), and returns `(solver, elements, description)`.
"""

import numpy as np
from scipy.constants import c as c_light
from scipy.constants import e as e_charge
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import m_e, mu_0

import wakis
from wakis.beam_fluid import LinearizedBeam
from wakis.dispersive import Debye, DispersiveMaterial, Drude, Lorentz
from wakis.gain import FourLevelGain
from wakis.gain_semiconductor import SemiconductorGain
from wakis.inverse import MaterialGrid
from wakis.lumped import LumpedElement
from wakis.nonlinear import KerrMaterial
from wakis.particles import ParticleSolver, Species
from wakis.time_varying import StepProfile, TimeVaryingDrude, TimeVaryingMaterial


def _base_solver(cfln=0.5, seed=3):
    """
    Build a 13 x 11 x 7 cell PEC-walled `SolverFIT3D` with seeded `E` and `H`.

    Parameters
    ----------
    cfln : float, optional
        Courant factor [-]. Default is 0.5.
    seed : int, optional
        Seed for `np.random.default_rng`. Default is 3.

    Returns
    -------
    SolverFIT3D
        Initialized solver with deterministic non-zero `E` [V/m] and `H` [A/m].
    """
    # 14 x 12 x 8 primal nodes define 13 x 11 x 7 physical cells of 0.02 m
    grid = wakis.GridFIT3D(-0.13, 0.13, -0.11, 0.11, -0.07, 0.07, 14, 12, 8, verbose=0)
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "pec"],
        bc_high=["pec", "pec", "pec"],
        cfln=cfln,
        verbose=0,
    )
    rng = np.random.default_rng(seed)
    solver.E.array[:] = rng.standard_normal(solver.E.array.size)
    solver.H.array[:] = rng.standard_normal(solver.H.array.size) / 376.73
    return solver


def step_scenario(solver, elements, n_steps=7):
    """
    Advance `solver` by `n_steps` steps, running `elements` pre/post hooks.

    Parameters
    ----------
    solver : SolverFIT3D
        Solver instance to advance.
    elements : sequence
        Lumped elements requiring `update(solver, t_s)` and `post_step(solver, t_s)`.
    n_steps : int, optional
        Number of time steps to execute. Default is 7.
    """
    dt_s = float(solver.dt)
    for step in range(n_steps):
        t_s = step * dt_s
        for el in elements:
            el.update(solver, t_s)
        solver.one_step()
        for el in elements:
            el.post_step(solver, t_s)


def gain(include_module=True):
    """Build a 13 x 11 x 7 solver with four-level and semiconductor gain boxes."""
    solver = _base_solver()
    if include_module:
        omega_0 = 2.0 * np.pi * 1.0e9
        n_total = 1.0e20
        solver.add_gain_material(
            FourLevelGain(
                omega_a=omega_0,
                gamma_a=0.1 * omega_0,
                tau_21=1.0e-3,
                tau_10=1.0e-11,
                tau_32=1.0e-11,
                N_total=n_total,
                pump_rate=1.0e7,
                eps_inf=2.0,
                kappa_a=0.5 * eps_0 * omega_0**2 / n_total,
            ),
            center=(-0.05, 0.0, 0.0),
            size=(0.06, 0.08, 0.06),
        )
        solver.add_gain_material(
            SemiconductorGain(
                omega_0=omega_0,
                gamma=0.1 * omega_0,
                N_tr=1.0e18,
                differential_gain=1.0e-20,
                eps_inf=2.5,
                initial_carriers=1.5e18,
            ),
            center=(0.05, 0.0, 0.0),
            size=(0.06, 0.08, 0.06),
        )
    return solver, [], "gain (four-level and semiconductor)"


def tensor(include_module=True):
    """Build a 13 x 11 x 7 solver with subpixel tensor permittivity averaging."""
    solver = _base_solver()
    if include_module:
        design = MaterialGrid(
            center=(0.0, 0.0, 0.0),
            size=(0.12, 0.10, 0.06),
            shape=(4, 4, 3),
            eps_min=1.0,
            eps_max=3.5,
            smoothing="tensor",
        )
        u = np.linspace(-1.0, 1.0, 4)
        z = np.linspace(-1.0, 1.0, 3)
        x_grid, y_grid, z_grid = np.meshgrid(u, u, z, indexing="ij")
        rho = np.clip(
            0.5
            + 0.4 * np.tanh(2.0 * (0.5 - np.sqrt(x_grid**2 + y_grid**2 + z_grid**2))),
            0.05,
            0.95,
        )
        design.apply(solver, rho)
    return solver, [], "tensor subpixel averaging"


def dispersive_e(include_module=True):
    """Build a 13 x 11 x 7 solver with electric dispersive poles and a sheet."""
    solver = _base_solver()
    if include_module:
        mat = DispersiveMaterial(
            2.0,
            [
                Lorentz(1.5, 2.0 * np.pi * 3.5e9, 2.0 * np.pi * 0.4e9),
                Drude(2.0 * np.pi * 2.0e9, 2.0 * np.pi * 0.5e9),
                Debye(0.8, 1.0e-10),
            ],
            sigma=0.02,
        )
        solver.add_dispersive_material(
            mat, center=(-0.04, 0.0, 0.0), size=(0.06, 0.08, 0.06)
        )
        solver.add_sheet(sigma_s=0.01, normal="x", position=0.05)
    return solver, [], "dispersive electric poles and sheet"


def network(include_module=True):
    """Build a 13 x 11 x 7 solver with a conformal dispersive sub-capacitor network."""
    solver = _base_solver()
    if include_module:
        omega_0 = 2.0 * np.pi * 2.0e9
        mat = DispersiveMaterial(
            1.8,
            [Lorentz(0.6, omega_0, 0.05 * omega_0), Debye(0.4, 1.0 / omega_0)],
            sigma=0.01,
        )
        design = MaterialGrid(
            center=(0.0, 0.0, 0.0),
            size=(0.12, 0.10, 0.06),
            shape=(4, 4, 3),
            eps_min=1.2,
            material=mat,
            smoothing="tensor",
        )
        u = np.linspace(-1.0, 1.0, 4)
        z = np.linspace(-1.0, 1.0, 3)
        x_grid, y_grid, z_grid = np.meshgrid(u, u, z, indexing="ij")
        rho = np.clip(
            0.5
            + 0.4 * np.tanh(2.0 * (0.5 - np.sqrt(x_grid**2 + y_grid**2 + z_grid**2))),
            0.05,
            0.95,
        )
        design.apply(solver, rho)
    return solver, [], "conformal dispersive network"


def nonlinear(include_module=True):
    """Build a 13 x 11 x 7 solver with a Kerr/Raman nonlinear medium."""
    solver = _base_solver()
    if include_module:
        dt_s = float(solver.dt)
        mat = KerrMaterial(
            eps_inf=2.25,
            chi3=1.0e-2,
            poles=[Lorentz(delta_eps=0.2, omega_0=2.0 * np.pi * 1.0e9, gamma=1.0e8)],
            f_R=0.18,
            tau_1=10.0 * dt_s,
            tau_2=30.0 * dt_s,
        )
        solver.add_nonlinear_material(
            mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
        )
    return solver, [], "nonlinear Kerr/Raman medium"


def time_varying_e(include_module=True):
    """Build a 13 x 11 x 7 solver with a time-varying electric medium."""
    solver = _base_solver()
    if include_module:
        t_switch_s = 2.0 * float(solver.dt)
        omega_0 = 2.0 * np.pi * 1.0e9
        mat = TimeVaryingMaterial(
            eps_r=StepProfile(1.5, 2.5, t_switch=t_switch_s),
            sigma=StepProfile(0.0, 0.01, t_switch=t_switch_s),
            poles=[
                TimeVaryingDrude(
                    omega_p=StepProfile(0.0, omega_0, t_switch=t_switch_s),
                    gamma=1.0e8,
                )
            ],
        )
        solver.add_time_varying_material(
            mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
        )
    return solver, [], "time-varying electric medium"


def lumped(include_module=True):
    """Build a 13 x 11 x 7 solver with a lumped RLC element."""
    solver = _base_solver()
    elements = []
    if include_module:
        elements = [
            LumpedElement(
                center=(0.0, 0.0, 0.0),
                size=(0.0, 0.0, 0.04),
                component="z",
                R=50.0,
                L=2.0e-9,
                C=1.0e-12,
            )
        ]
    return solver, elements, "lumped RLC element"


def dispersive_h(include_module=True):
    """Build a 13 x 11 x 7 solver with magnetic dispersive poles."""
    solver = _base_solver()
    if include_module:
        f0_hz = 1.0e9
        mat = DispersiveMaterial(
            mu_inf=1.5,
            mu_poles=[
                Lorentz(0.8, 2.0 * np.pi * f0_hz, 2.0 * np.pi * 0.15 * f0_hz),
                Debye(0.5, 1.0 / (2.0 * np.pi * f0_hz)),
            ],
            sigma_m=0.01 * mu_0 / eps_0,
        )
        solver.add_dispersive_material(
            mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
        )
    return solver, [], "dispersive magnetic poles"


def time_varying_h(include_module=True):
    """Build a 13 x 11 x 7 solver with a time-varying magnetic medium."""
    solver = _base_solver()
    if include_module:
        t_switch_s = 2.0 * float(solver.dt)
        mat = TimeVaryingMaterial(
            mu_r=StepProfile(1.5, 2.5, t_switch=t_switch_s),
            sigma_m=StepProfile(0.0, 0.01 * mu_0 / eps_0, t_switch=t_switch_s),
        )
        solver.add_time_varying_material(
            mat, center=(0.0, 0.0, 0.0), size=(0.10, 0.08, 0.06)
        )
    return solver, [], "time-varying magnetic medium"


def beam(include_module=True):
    """Build a 13 x 11 x 7 solver with a linearized relativistic fluid beam."""
    solver = _base_solver()
    if include_module:
        LinearizedBeam(
            u0=0.3 * c_light,
            omega_p=2.0 * np.pi * 0.5e9,
            axis="z",
            radius=0.05,
            solver=solver,
        )
    return solver, [], "linearized fluid beam"


def particles(include_module=True):
    """Build a 13 x 11 x 7 solver with an attached PIC particle species."""
    solver = _base_solver()
    if include_module:
        rng = np.random.default_rng(3)
        n_particles = 32
        sp = Species(name="electron", charge=-e_charge, mass=m_e)
        sp.add_particles(
            x=rng.uniform(-0.06, 0.06, size=n_particles),
            y=rng.uniform(-0.05, 0.05, size=n_particles),
            z=rng.uniform(-0.03, 0.03, size=n_particles),
            ux=rng.normal(0.0, 0.1 * c_light, size=n_particles),
            uy=rng.normal(0.0, 0.1 * c_light, size=n_particles),
            uz=rng.normal(0.0, 0.1 * c_light, size=n_particles),
            w=np.full(n_particles, 1.0e8),
        )
        ParticleSolver(
            solver, species=[sp], pusher="boris", shape=1, gather="galerkin"
        ).attach()
    return solver, [], "PIC particles"


SCENARIOS = {
    "gain": gain,
    "tensor": tensor,
    "dispersive_e": dispersive_e,
    "network": network,
    "nonlinear": nonlinear,
    "time_varying_e": time_varying_e,
    "lumped": lumped,
    "dispersive_h": dispersive_h,
    "time_varying_h": time_varying_h,
    "beam": beam,
    "particles": particles,
}
