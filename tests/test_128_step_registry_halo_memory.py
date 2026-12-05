# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Milestone M4-A step-registry tests for `DispersiveHModule` inline H delegation,
memory accounting (`memory_bytes`, `transient_bytes`, `estimate_bytes`), and
MPI halo coalescing / serial equivalence.
"""

import warnings

import numpy as np
import pytest
import pyvista as pv
from scipy.constants import c as c_light

import wakis
from wakis.beam_fluid import LinearizedBeam
from wakis.dispersive import (
    Debye,
    DispersiveHModule,
    DispersiveMaterial,
    Lorentz,
)
from wakis.gain import SaturableGain
from wakis.gridFIT3D import GridFIT3D
from wakis.nonlinear import KerrMaterial
from wakis.solverFIT3D import SolverFIT3D
from wakis.sources import CurrentSource, GaussianSource
from wakis.step_registry import Phase, module_catalogue, walk_base_slot
from wakis.tensor_dispersive import diagonal_caps, network_from_edges
from wakis.tensor_dispersive import install as install_network
from wakis.time_varying import (
    StepProfile,
    TimeVaryingDrude,
    TimeVaryingMaterial,
)

try:
    from mpi4py import MPI

    MPI_SIZE = MPI.COMM_WORLD.Get_size()
    MPI_RANK = MPI.COMM_WORLD.Get_rank()
except ImportError:  # pragma: no cover
    MPI = None
    MPI_SIZE = 1
    MPI_RANK = 0


def _pec_solver(monkeypatch, composer="registry", nx=11, ny=9, nz=13):
    """Build an odd-sized PEC solver on [-0.55, 0.55] x [-0.45, 0.45] x [-0.65, 0.65] m."""
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", composer)
    lx, ly, lz = 0.1 * nx, 0.1 * ny, 0.1 * nz
    grid = GridFIT3D(
        -0.5 * lx,
        0.5 * lx,
        -0.5 * ly,
        0.5 * ly,
        -0.5 * lz,
        0.5 * lz,
        nx,
        ny,
        nz,
        verbose=0,
    )
    return SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "pec"],
        bc_high=["pec", "pec", "pec"],
        cfln=0.45,
        verbose=0,
    )


def _drive_step(solver, n):
    """Inject a reproducible interior current pulse at step `n` and step once."""
    dt = float(solver.dt)
    t = n * dt
    pulse = np.sin(2.0 * np.pi * 1.6e8 * t) * np.exp(
        -(((t - 3.5 * dt) / (2.5 * dt)) ** 2)
    )
    solver.J[solver.Nx // 2, solver.Ny // 2, solver.Nz // 2, "z"] = 20.0 * pulse
    solver.J[solver.Nx // 2 - 1, solver.Ny // 2, solver.Nz // 2, "x"] = -12.0 * pulse
    solver.J[solver.Nx // 2, solver.Ny // 2 - 1, solver.Nz // 2, "y"] = 14.0 * pulse
    solver.one_step()


# ===========================================================================
# 1. DispersiveHModule bitwise equality with legacy & inline delegation
# ===========================================================================


def test_dispersive_h_module_bitwise_equals_legacy(monkeypatch):
    """
    A magnetic Lorentz + Debye box on a PEC solver produces bitwise identical E, H,
    and `_dispersive_h_groups` arrays after 37 steps under `registry` and `legacy`
    composers. `DispersiveHModule` is registered in `Phase.H_CONSTITUTIVE`, leaves
    `walk_base_slot(solver)[1]` at the bare base step, and `_capture_dispersive_H()`
    returns `None` on a solver without magnetic dispersive groups.
    """
    plain = _pec_solver(monkeypatch, "registry")
    assert plain._capture_dispersive_H() is None

    mat_h = DispersiveMaterial(
        eps_inf=1.0,
        mu_inf=1.35,
        mu_poles=[
            Lorentz(delta_eps=0.55, omega_0=2.0 * np.pi * 1.4e8, gamma=1.1e8),
            Debye(delta_eps=0.20, tau=1.8e-9),
        ],
        sigma_m=0.04,
    )
    box_center = (0.0, 0.0, 0.0)
    box_size = (0.45, 0.35, 0.50)

    s_reg = _pec_solver(monkeypatch, "registry")
    bare_step = s_reg._one_step
    s_reg.add_dispersive_material(mat_h, center=box_center, size=box_size)

    h_mods = s_reg.step_registry.modules(Phase.H_CONSTITUTIVE)
    assert len(h_mods) == 1
    assert isinstance(h_mods[0], DispersiveHModule)
    assert h_mods[0].name == "dispersive_h"
    assert s_reg.step_registry._h_inline == (h_mods[0],)
    assert walk_base_slot(s_reg)[1] == bare_step
    assert s_reg.one_step == bare_step

    s_leg = _pec_solver(monkeypatch, "legacy")
    s_leg.add_dispersive_material(mat_h, center=box_center, size=box_size)

    for n in range(37):
        _drive_step(s_reg, n)
        _drive_step(s_leg, n)

    assert np.array_equal(s_reg.E.array, s_leg.E.array)
    assert np.array_equal(s_reg.H.array, s_leg.H.array)
    assert len(s_reg._dispersive_h_groups) == len(s_leg._dispersive_h_groups)
    for g_r, g_l in zip(s_reg._dispersive_h_groups, s_leg._dispersive_h_groups):
        for key in ("idx_host", "idx", "weight", "mu_s", "a1", "den"):
            assert np.array_equal(g_r[key], g_l[key])
        for (_, _, _, mr, mr_old), (_, _, _, ml, ml_old) in zip(
            g_r["lorentz"], g_l["lorentz"]
        ):
            assert np.array_equal(mr, ml)
            assert np.array_equal(mr_old, ml_old)
        for (_, _, mr_d), (_, _, ml_d) in zip(g_r["debye"], g_l["debye"]):
            assert np.array_equal(mr_d, ml_d)

    # Control (Rule 1): scaling Lorentz zeta by 1.001 produces a different trajectory
    s_ctrl = _pec_solver(monkeypatch, "registry")
    s_ctrl.add_dispersive_material(mat_h, center=box_center, size=box_size)
    for g in s_ctrl._dispersive_h_groups:
        g["lorentz"] = [
            (a, x, z * 1.001, m, m_old) for a, x, z, m, m_old in g["lorentz"]
        ]
    for n in range(37):
        _drive_step(s_ctrl, n)
    assert not np.array_equal(s_reg.H.array, s_ctrl.H.array)
    assert not np.array_equal(s_reg.E.array, s_ctrl.E.array)


# ===========================================================================
# 2. Memory accounting: memory_bytes, transient_bytes, estimate_bytes
# ===========================================================================


def _build_module_for_box(monkeypatch, mod_name, nx, ny, nz, box_center, box_size):
    """Build a solver with `mod_name` registered on `(box_center, box_size)` and return `(mod, params)`."""
    if mod_name == "tensor":
        monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")
        lx, ly, lz = 0.1 * nx, 0.1 * ny, 0.1 * nz
        radius = 0.5 * min(box_size)
        grid = GridFIT3D(
            -0.5 * lx,
            0.5 * lx,
            -0.5 * ly,
            0.5 * ly,
            -0.5 * lz,
            0.5 * lz,
            nx,
            ny,
            nz,
            stl_solids={"ball": pv.Sphere(radius=radius, center=box_center)},
            stl_materials={"ball": [4.5, 1.0, 0.0]},
            conformal="tensor",
            verbose=0,
        )
        solver = SolverFIT3D(
            grid,
            bc_low=["pec"] * 3,
            bc_high=["pec"] * 3,
            use_stl=True,
            cfln=0.45,
            verbose=0,
        )
        mod = next(m for m in solver.step_registry.modules() if m.name == "tensor")
        return mod, {}

    solver = _pec_solver(monkeypatch, "registry", nx=nx, ny=ny, nz=nz)
    if mod_name == "dispersive_e":
        mat = DispersiveMaterial(
            eps_inf=1.8,
            poles=[
                Lorentz(delta_eps=0.5, omega_0=2.0 * np.pi * 1.4e8, gamma=1.0e8),
                Debye(delta_eps=0.2, tau=1.5e-9),
            ],
        )
        solver.add_dispersive_material(mat, center=box_center, size=box_size)
        mod = solver._dispersive_e_module
        return mod, {"n_lorentz": 1, "n_debye": 1}

    if mod_name == "dispersive_h":
        mat = DispersiveMaterial(
            eps_inf=1.0,
            mu_inf=1.4,
            mu_poles=[
                Lorentz(delta_eps=0.45, omega_0=2.0 * np.pi * 1.4e8, gamma=1.0e8),
                Debye(delta_eps=0.15, tau=1.5e-9),
            ],
        )
        solver.add_dispersive_material(mat, center=box_center, size=box_size)
        mod = solver._dispersive_h_module
        return mod, {"n_lorentz": 1, "n_debye": 1}

    if mod_name == "gain":
        mat = SaturableGain(
            eps_inf=1.6,
            omega_0=2.0 * np.pi * 1.6e8,
            gamma=2.0 * np.pi * 4.0e7,
            g0=0.8,
            I_sat=20.0,
            tau_I=6.0 * solver.dt,
        )
        solver.add_gain_material(mat, center=box_center, size=box_size)
        mod = solver._gain_module
        return mod, {"kind": "saturable"}

    if mod_name == "nonlinear":
        mat = KerrMaterial(
            eps_inf=1.8,
            chi3=2.0e-2,
            f_R=0.25,
            omega_R=2.0 * np.pi * 1.2e8,
            gamma_R=2.0 * np.pi * 3.0e7,
            poles=[Lorentz(delta_eps=0.3, omega_0=2.0 * np.pi * 1.5e8, gamma=9.0e7)],
            coupling="cell",
        )
        solver.add_nonlinear_material(mat, center=box_center, size=box_size)
        mod = solver._nonlinear_module
        return mod, {"n_lorentz": 1, "raman": True, "coupling": "cell"}

    if mod_name == "time_varying_e":
        mat = TimeVaryingMaterial(
            eps_r=StepProfile(1.4, 2.4, t_switch=1.2e-9, rise_time=0.8e-9),
            poles=[
                TimeVaryingDrude(
                    omega_p=StepProfile(
                        4.0e8, 7.0e8, t_switch=1.2e-9, rise_time=0.8e-9
                    ),
                    gamma=1.0e8,
                ),
                Debye(delta_eps=0.15, tau=1.5e-9),
            ],
        )
        solver.add_time_varying_material(mat, center=box_center, size=box_size)
        mod = solver._time_varying_module
        return mod, {"n_drude": 1, "n_debye": 1}

    if mod_name == "network":
        idx_e, _ = solver._box_edges(box_center, box_size, dual=False)
        ieps = np.asarray(solver.ieps.array)
        itA = np.asarray(solver.itA.array)
        rows = np.unique(idx_e[(ieps[idx_e] != 0.0) & (itA[idx_e] != 0.0)])
        n_e = rows.size
        mat = DispersiveMaterial(
            eps_inf=2.1,
            poles=[
                Lorentz(delta_eps=0.4, omega_0=2.0 * np.pi * 1.5e8, gamma=1.0e8),
                Debye(delta_eps=0.2, tau=1.5e-9),
            ],
        )
        f_disp = np.full((1, n_e), 0.6)
        f_static = np.full((1, n_e), 0.4)
        eps_static = np.array([1.0])
        p = np.zeros(n_e, dtype=float)
        edge, c, einf, members, _ = diagonal_caps(
            f_disp, [mat], p, f_static, eps_static
        )
        net = network_from_edges(solver, rows, edge, c, einf, [mat], members)
        install_network(solver, net)
        mod = next(m for m in solver.step_registry.modules() if m.name == "network")
        return mod, {"n_lorentz": 1, "n_debye": 1}

    if mod_name == "beam":
        beam = LinearizedBeam(
            u0=0.3 * c_light,
            omega_p=2.0 * np.pi * 1.2e8,
            axis="z",
            radius=0.5 * min(box_size[0], box_size[1]),
            solver=solver,
        )
        mod = next(m for m in solver.step_registry.modules() if m.name == "beam")
        return mod, {"n_cells": beam.v1.size}

    raise ValueError(f"Unknown module {mod_name!r}")


@pytest.mark.parametrize("mod_name", list(module_catalogue().keys()))
def test_memory_bytes_equals_state(monkeypatch, mod_name):
    """
    For every catalogue module, `memory_bytes()['host']` equals the summed `nbytes`
    of `state()` arrays and `memory_bytes()['transient']` equals
    `rows().size * itemsize`. Control: dropping a state key (or zeroing
    `transient_bytes` when stateless) changes `memory_bytes()`.
    """
    mod, _ = _build_module_for_box(
        monkeypatch,
        mod_name,
        nx=11,
        ny=9,
        nz=13,
        box_center=(0.0, 0.0, 0.0),
        box_size=(0.55, 0.45, 0.65),
    )
    mem = mod.memory_bytes()
    state = mod.state()
    expected_host = sum(int(arr.nbytes) for arr in state.values())
    itemsize = int(np.dtype(mod.solver.dtype).itemsize)
    expected_transient = int(mod.rows().size) * itemsize if mod.field is not None else 0

    assert mem["host"] == expected_host
    assert mem["device"] == 0
    assert mem["transient"] == expected_transient

    # Mutation control (Rule 1)
    if state:
        first_key = next(iter(state))

        class _DroppedStateMod(type(mod)):
            def state(self):
                d = dict(super().state())
                d.pop(first_key, None)
                return d

        mut = _DroppedStateMod.__new__(_DroppedStateMod)
        mut.__dict__.update(mod.__dict__)
        assert mut.memory_bytes()["host"] < mem["host"]
    else:

        class _DroppedTransientMod(type(mod)):
            def transient_bytes(self):
                return 0

        mut = _DroppedTransientMod.__new__(_DroppedTransientMod)
        mut.__dict__.update(mod.__dict__)
        assert mem["transient"] > 0
        assert mut.memory_bytes()["transient"] != mem["transient"]


@pytest.mark.parametrize("mod_name", list(module_catalogue().keys()))
def test_estimate_bytes_within_10_percent(monkeypatch, mod_name):
    """
    `cls.estimate_bytes(n_rows, **params)` agrees within 10% with `mod.memory_bytes()`
    for every non-zero key at two sizes (~1001 rows and ~7x5x31x3 = 3255 rows).
    """
    cls = module_catalogue()[mod_name]
    configs = [
        # Size 1: ~1001 owned rows (on 11 x 9 x 13 grid, a box of 7 x 7 x 7 cells -> ~1029 edges)
        (11, 9, 13, (0.0, 0.0, 0.0), (0.65, 0.55, 0.65)),
        # Size 2: ~7 x 5 x 31 x 3 = 3255 owned rows (on 9 x 7 x 33 grid, inner 7 x 5 x 31 box)
        (9, 7, 33, (0.0, 0.0, 0.0), (0.68, 0.48, 3.05)),
    ]

    for nx, ny, nz, center, size in configs:
        mod, params = _build_module_for_box(
            monkeypatch, mod_name, nx, ny, nz, center, size
        )
        n_rows = (
            int(mod.rows().size) if mod.field is not None else int(params["n_cells"])
        )
        measured = mod.memory_bytes()
        estimated = cls.estimate_bytes(n_rows, dtype=mod.solver.dtype, **params)

        for key in ("host", "device", "transient"):
            m_val = measured[key]
            e_val = estimated[key]
            if m_val == 0:
                assert e_val == 0, (
                    f"{mod_name} (n_rows={n_rows}): expected 0 for {key}, got {e_val}"
                )
            else:
                rel_err = abs(e_val - m_val) / m_val
                assert rel_err <= 0.10, (
                    f"{mod_name} (n_rows={n_rows}, key={key}): "
                    f"estimated={e_val} B vs measured={m_val} B (rel_err={rel_err:.4f})"
                )

        # Control (Rule 1): halving n_rows violates the 10% tolerance on non-zero keys
        bad_params = dict(params)
        if "n_cells" in bad_params:
            bad_params["n_cells"] = max(1, bad_params["n_cells"] // 2)
        bad_est = cls.estimate_bytes(
            max(1, n_rows // 2), dtype=mod.solver.dtype, **bad_params
        )
        for key in ("host", "transient"):
            if measured[key] > 0:
                assert abs(bad_est[key] - measured[key]) / measured[key] > 0.10


# ===========================================================================
# 3. MPI serial-equivalence and single coalesced E halo exchange tests
# ===========================================================================


def _attach_mpi_test_material(solver, family):
    """Attach `family` box crossing the 2-rank and 3-rank z-slab boundaries."""
    center = (0.0, 0.0, 0.0)
    size = (0.09, 0.08, 0.12)
    if family == "nonlinear":
        mat = KerrMaterial(
            eps_inf=2.2,
            chi3=5.0e-2,
            f_R=0.2,
            omega_R=2.0 * np.pi * 1.5e9,
            gamma_R=2.0 * np.pi * 4.0e8,
            poles=[Lorentz(delta_eps=0.4, omega_0=2.0 * np.pi * 1.8e9, gamma=5.0e8)],
            coupling="edge",
        )
        solver.add_nonlinear_material(mat, center=center, size=size)
    elif family == "dispersive_e":
        mat = DispersiveMaterial(
            eps_inf=2.3,
            poles=[
                Lorentz(delta_eps=0.8, omega_0=2.0 * np.pi * 1.8e9, gamma=6.0e8),
                Debye(delta_eps=0.35, tau=1.2e-10),
            ],
            sigma=0.01,
        )
        solver.add_dispersive_material(mat, center=center, size=size)
    elif family == "dispersive_h":
        mat = DispersiveMaterial(
            eps_inf=1.0,
            mu_inf=1.9,
            mu_poles=[
                Lorentz(delta_eps=0.7, omega_0=2.0 * np.pi * 1.7e9, gamma=5.0e8),
                Debye(delta_eps=0.25, tau=1.5e-10),
            ],
            sigma_m=0.2,
        )
        solver.add_dispersive_material(mat, center=center, size=size)
    elif family == "gain":
        mat = SaturableGain(
            eps_inf=2.1,
            omega_0=2.0 * np.pi * 1.8e9,
            gamma=2.0 * np.pi * 4.0e8,
            g0=3.5,
            I_sat=50.0,
            tau_I=6.0 * solver.dt,
        )
        solver.add_gain_material(mat, center=center, size=size)
    else:
        raise ValueError(f"Unknown family {family!r}")


@pytest.mark.skipif(MPI_SIZE < 2, reason="needs mpiexec -n >= 2")
@pytest.mark.parametrize(
    "family", ["nonlinear", "dispersive_e", "dispersive_h", "gain"]
)
def test_mpi_matches_serial(monkeypatch, family):
    """
    On a 7 x 5 x 36 PEC grid with a material box crossing the z-slab boundaries,
    150 steps under MPI match a serial run at the same `dt` to `max|a - b| < 1e-8 max|b|`.
    Control: the material changes the serial field by more than 1e-3 of its max.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")

    def _run(use_mpi, dt=None, with_material=True):
        kw = {"use_mpi": True} if use_mpi else {}
        grid = wakis.GridFIT3D(
            -0.1,
            0.1,
            -0.1,
            0.1,
            -0.1,
            0.1,
            7,
            5,
            36,  # z nodes divisible by 2, 3 and 4 ranks (GridFIT3D requires Nz % size == 0)
            verbose=0,
            **kw,
        )
        solver = wakis.SolverFIT3D(
            grid,
            bc_low=["pec"] * 3,
            bc_high=["pec"] * 3,
            dt=dt,
            cfln=0.4,
            verbose=0,
            **kw,
        )
        if dt is None:
            return float(solver.dt)
        if with_material:
            _attach_mpi_test_material(solver, family)
        pulse = GaussianSource(frequency=1.8e9, fwidth=1.2e9)
        src = CurrentSource(
            pulse, component="x", center=(0.01, -0.01, 0.005)
        )
        # 150 steps (about 1.2 ns): the pulse peak (about 0.7 ns) passes the box
        solver.emsolve(150, source=src)
        if use_mpi:
            return solver.mpi_gather_asField("E")
        return solver.E

    dt_mpi = _run(True)
    E_mpi = _run(True, dt=dt_mpi, with_material=True)
    if MPI_RANK != 0:
        return

    E_ser = _run(False, dt=dt_mpi, with_material=True)
    E_vac = _run(False, dt=dt_mpi, with_material=False)
    a = E_mpi.toarray()
    b = E_ser.toarray()
    v = E_vac.toarray()

    max_b = float(np.max(np.abs(b)))
    assert max_b > 0.0
    # Control (Rule 1): material alters the serial field by > 1e-3 of max|b|
    assert float(np.max(np.abs(b - v))) > 1e-3 * max_b
    assert float(np.max(np.abs(a - b))) < 1e-8 * max_b


@pytest.mark.skipif(MPI_SIZE < 2, reason="needs mpiexec -n >= 2")
def test_mpi_one_exchange_per_step(monkeypatch):
    """
    Under the registry composer on MPI, a solver with both `tensor` and `nonlinear`
    modules performs exactly 2 `E` ghost exchanges per step (1 in base + 1 coalesced
    after `Phase.E_CONSTITUTIVE`), a solver with `nonlinear` alone performs 2, and
    a plain solver with no material modules performs 1.
    """
    monkeypatch.setenv("WAKIS_STEP_COMPOSER", "registry")

    def _count_e_exchanges(with_tensor, with_nonlinear, n_steps=5):
        stl_kw = {}
        if with_tensor:
            stl_kw = {
                "stl_solids": {
                    "ball": pv.Sphere(radius=0.045, center=(0.01, -0.01, 0.0))
                },
                "stl_materials": {"ball": [4.5, 1.0, 0.0]},
                "conformal": "tensor",
            }
        grid = wakis.GridFIT3D(
            -0.1,
            0.1,
            -0.1,
            0.1,
            -0.1,
            0.1,
            7,
            5,
            36,
            use_mpi=True,
            verbose=0,
            **stl_kw,
        )
        solver = wakis.SolverFIT3D(
            grid,
            bc_low=["pec"] * 3,
            bc_high=["pec"] * 3,
            use_stl=with_tensor,
            use_mpi=True,
            cfln=0.4,
            verbose=0,
        )
        if with_nonlinear:
            mat = KerrMaterial(eps_inf=2.0, chi3=2.0e-2, coupling="edge")
            solver.add_nonlinear_material(
                mat, center=(0.0, 0.0, 0.0), size=(0.08, 0.07, 0.10)
            )
        orig_comm = solver._mpi_communicate
        e_calls = []

        def _wrapped_comm(field):
            if field is solver.E:
                e_calls.append(1)
            return orig_comm(field)

        solver._mpi_communicate = _wrapped_comm
        for _ in range(n_steps):
            solver.one_step()
        return len(e_calls)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n_both = _count_e_exchanges(with_tensor=True, with_nonlinear=True, n_steps=5)
        n_nl = _count_e_exchanges(with_tensor=False, with_nonlinear=True, n_steps=5)
        n_plain = _count_e_exchanges(with_tensor=False, with_nonlinear=False, n_steps=5)

    assert n_both == 5 * 2
    assert n_nl == 5 * 2
    assert n_plain == 5 * 1
