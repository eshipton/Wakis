# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Tests for auxiliary-material and tensor-averaging memory estimates in
`wakis.estimate` (`estimate`, `estimate_from_solver`, `preflight`).
"""

import numpy as np
import pytest
from scipy.constants import epsilon_0

import wakis
from wakis.estimate import estimate, estimate_from_solver, preflight
from wakis.gain import FourLevelGain
from wakis.gain_semiconductor import SemiconductorGain
from wakis.inverse import MaterialGrid
from wakis.materials import DispersiveMaterial, Lorentz
from wakis.nonlinear import KerrMaterial
from wakis.plasma import cold_plasma
from wakis.time_varying import StepProfile, TimeVaryingDrude, TimeVaryingMaterial


def test_auxiliary_terms_host_bytes_and_breakdown():
    """
    Each auxiliary argument (`nonlinear_edges`, `gain_edges`,
    `time_varying_edges`, `plasma_edges`, `tensor_cells`) increases
    `estimate(...)` host memory by the exact per-item byte count derived from
    the simultaneous persistent and step arrays, and records the matching entry
    in `est.breakdown`.
    """
    cells = (32, 32, 32)
    n_items = 1500
    tensor_steady_per_cell = (372 + 33) * 8.0 * 1.05  # 3240 B/cell + 5 % margin
    tensor_peak_per_cell = 5910.0 * 1.05  # setup transient B/cell + 5 % margin
    cases = [
        # (kwarg, breakdown key, persistent 8B words, step 8B words)
        ("nonlinear_edges", "nonlinear (host)", 13, 13),
        ("gain_edges", "gain (host)", 9, 16),
        ("time_varying_edges", "time-varying (host)", 9, 10),
        ("plasma_edges", "plasma", 7, 4),
        ("tensor_cells", "tensor (host)", 372, 33),
    ]

    for dtype, factor in [("float64", 1.0), ("complex128", 2.0)]:
        for safety in (1.0, 1.25):
            base = estimate(cells, dtype=dtype, safety=safety)
            for kw_name, key, n_persist, n_step in cases:
                one_item_bytes = (
                    tensor_steady_per_cell
                    if kw_name == "tensor_cells"
                    else (n_persist + n_step) * 8.0
                ) * factor
                one_item_host_bytes = (
                    tensor_peak_per_cell * factor
                    if kw_name == "tensor_cells"
                    else one_item_bytes
                )
                expected_bytes = n_items * one_item_bytes
                expected_host_bytes = n_items * one_item_host_bytes
                est = estimate(
                    cells,
                    dtype=dtype,
                    safety=safety,
                    **{kw_name: n_items},
                )
                assert key in est.breakdown
                assert est.breakdown[key] == expected_bytes
                assert est.host_bytes - base.host_bytes == pytest.approx(
                    expected_host_bytes * safety, rel=0.0, abs=1e-6
                )

                # Mutation/sensitivity check: +1 item changes bytes by 1 item's cost
                est_plus_one = estimate(
                    cells,
                    dtype=dtype,
                    safety=safety,
                    **{kw_name: n_items + 1},
                )
                assert (
                    est_plus_one.breakdown[key] - est.breakdown[key] == one_item_bytes
                )
                assert est_plus_one.host_bytes - est.host_bytes == pytest.approx(
                    one_item_host_bytes * safety, rel=0.0, abs=1e-6
                )


def test_auxiliary_defaults_match_develop():
    """
    Omitting the auxiliary arguments preserves bit-identical host, GPU, and
    breakdown values from `develop:wakis/estimate.py`.
    """
    est_cpu = estimate(100_000, dtype="float64", backend="cpu", safety=1.25)
    # develop: fixed=392e6, per_cell=1109.0 -> (392e6 + 1109 * 1e5) * 1.25 = 628_625_000.0
    assert est_cpu.host_bytes == 628_625_000.0
    assert est_cpu.gpu_bytes == 0.0
    assert set(est_cpu.breakdown) == {"solver (host)", "monitors", "dispersive"}

    est_gpu = estimate(100_000, dtype="float64", backend="gpu", cpml=True, safety=1.25)
    # develop: host=(587e6 + 940 * 1e5) * 1.25 = 851_250_000.0, gpu=(736 * 1e5) * 1.25 = 92_000_000.0
    assert est_gpu.host_bytes == 851_250_000.0
    assert est_gpu.gpu_bytes == 92_000_000.0

    est_disp = estimate(100_000, dispersive_edges=5_000, safety=1.0)
    # develop: 392e6 + 1109 * 1e5 + 88 * 5000 = 503_340_000.0
    assert est_disp.host_bytes == 503_340_000.0


def test_auxiliary_gpu_share_only_for_device_arrays():
    """
    `gpu_bytes` includes auxiliary memory only for modules whose arrays live on
    the GPU (`plasma_edges` and the device-resident subset of `tensor_cells`),
    and adds 0 GPU bytes for CPU-only modules (`nonlinear_edges`, `gain_edges`,
    `time_varying_edges`).
    """
    cells = (32, 32, 32)
    n_items = 2000
    for dtype, factor in [("float64", 1.0), ("complex128", 2.0)]:
        base_gpu = estimate(cells, dtype=dtype, backend="gpu", safety=1.0)

        # CPU-only modules must add 0 bytes to gpu_bytes
        for kw_name in ("nonlinear_edges", "gain_edges", "time_varying_edges"):
            est = estimate(
                cells,
                dtype=dtype,
                backend="gpu",
                safety=1.0,
                **{kw_name: n_items},
            )
            assert est.gpu_bytes == base_gpu.gpu_bytes
            assert est.host_bytes > base_gpu.host_bytes

        # Plasma: all 11 x 8 B = 88 B/edge arrays reside on the device when use_gpu=True
        est_plasma = estimate(
            cells,
            dtype=dtype,
            backend="gpu",
            safety=1.0,
            plasma_edges=n_items,
        )
        expected_plasma_gpu = n_items * 11 * 8.0 * factor
        assert est_plasma.gpu_bytes - base_gpu.gpu_bytes == expected_plasma_gpu

        # Tensor averaging: 57 x 8 B = 456 B/cell reside on device (24 x 8 B = 192 B
        # in TensorOperator + 33 x 8 B = 264 B in DispersiveNetwork), while host
        # steady breakdown is 405 x 8 B = 3240 B/cell and host setup peak is 5910 B/cell (each +5 % margin)
        est_tensor = estimate(
            cells,
            dtype=dtype,
            backend="gpu",
            safety=1.0,
            tensor_cells=n_items,
        )
        expected_tensor_gpu = n_items * (24 + 33) * 8.0 * factor
        expected_tensor_breakdown = n_items * (372 + 33) * 8.0 * 1.05 * factor
        expected_tensor_host = n_items * 5910.0 * 1.05 * factor
        assert est_tensor.gpu_bytes - base_gpu.gpu_bytes == expected_tensor_gpu
        assert est_tensor.breakdown["tensor (host)"] == expected_tensor_breakdown
        assert est_tensor.host_bytes - base_gpu.host_bytes == expected_tensor_host
        assert expected_tensor_gpu < expected_tensor_host


def test_auxiliary_transient_peak_and_preflight():
    """
    Setup transients peak above the steady state for large auxiliary fills, and
    `preflight` catches runs whose auxiliary state exceeds the target RAM cap.
    """
    cells = 10_000
    base = estimate(cells, safety=1.0)
    # 0.7 * solver_host + n_edges * 240 > solver_host + n_edges * 208 when 32 * n_edges > 0.3 * solver_host
    huge_edges = 5_000_000
    est_nl = estimate(cells, nonlinear_edges=huge_edges, safety=1.0)
    steady_sum = base.host_bytes + huge_edges * 26 * 8.0
    expected_transient_peak = (
        0.7 * base.breakdown["solver (host)"] + huge_edges * 30 * 8.0
    )
    assert expected_transient_peak > steady_sum
    assert est_nl.host_bytes == pytest.approx(expected_transient_peak)

    # Preflight passes without auxiliary edges on laptop (2 GB cap), fails with large auxiliary state
    assert preflight(base, "laptop", raise_error=False) == []
    with pytest.raises(MemoryError):
        preflight(
            estimate(cells, nonlinear_edges=8_000_000), "laptop", raise_error=True
        )


def test_estimate_from_solver_matches_manual_counts():
    """
    `estimate_from_solver(solver)` inspects a real `SolverFIT3D` across all
    auxiliary modules (`nonlinear`, `gain`, `gain_semiconductor`,
    `time_varying`, `plasma`, `tensor_averaging`) and matches `estimate(...)`
    called with the manually extracted edge/cell counts.
    """
    shape = (6, 6, 6)
    center = (0.5, 0.5, 0.5)
    size = (0.6, 0.6, 0.6)

    def make_solver():
        grid = wakis.GridFIT3D(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, *shape, verbose=0)
        return wakis.SolverFIT3D(
            grid,
            bc_low=["pec", "pec", "pec"],
            bc_high=["pec", "pec", "pec"],
            verbose=0,
        )

    # 1. Nonlinear Kerr/Raman solver
    solver_nl = make_solver()
    dt_nl = float(solver_nl.dt)
    solver_nl.add_nonlinear_material(
        KerrMaterial(
            eps_inf=2.25,
            chi3=1.0e-18,
            poles=[Lorentz(delta_eps=0.2, omega_0=2.0 * np.pi * 1.0e9, gamma=1.0e8)],
            f_R=0.18,
            tau_1=10.0 * dt_nl,
            tau_2=30.0 * dt_nl,
        ),
        center=center,
        size=size,
    )
    nl_count = int(sum(g["idx_host"].size for g in solver_nl._nonlinear_groups))
    assert nl_count > 0
    est_nl_auto = estimate_from_solver(solver_nl, safety=1.0)
    est_nl_manual = estimate(solver_nl.N, nonlinear_edges=nl_count, safety=1.0)
    assert est_nl_auto.host_bytes == est_nl_manual.host_bytes
    assert est_nl_auto.breakdown == est_nl_manual.breakdown

    # 2. FourLevelGain solver
    solver_gain = make_solver()
    omega_0 = 2.0 * np.pi * 1.0e9
    n_total = 1.0e20
    solver_gain.add_gain_material(
        FourLevelGain(
            omega_a=omega_0,
            gamma_a=0.1 * omega_0,
            tau_21=1.0e-3,
            tau_10=1.0e-11,
            tau_32=1.0e-11,
            N_total=n_total,
            pump_rate=1.0e7,
            eps_inf=2.0,
            kappa_a=0.5 * epsilon_0 * omega_0**2 / n_total,
        ),
        center=center,
        size=size,
    )
    gain_count = int(sum(g["idx_host"].size for g in solver_gain._gain_groups))
    assert gain_count > 0
    est_gain_auto = estimate_from_solver(solver_gain, safety=1.0)
    est_gain_manual = estimate(solver_gain.N, gain_edges=gain_count, safety=1.0)
    assert est_gain_auto.host_bytes == est_gain_manual.host_bytes
    assert est_gain_auto.breakdown == est_gain_manual.breakdown

    # 3. SemiconductorGain solver
    solver_semi = make_solver()
    solver_semi.add_gain_material(
        SemiconductorGain(
            omega_0=omega_0,
            gamma=0.1 * omega_0,
            N_tr=1.0e18,
            differential_gain=1.0e-20,
            eps_inf=4.0,
            initial_carriers=1.5e18,
        ),
        center=center,
        size=size,
    )
    semi_count = int(sum(g["idx_host"].size for g in solver_semi._gain_groups))
    assert semi_count > 0
    est_semi_auto = estimate_from_solver(solver_semi, safety=1.0)
    est_semi_manual = estimate(solver_semi.N, gain_edges=semi_count, safety=1.0)
    assert est_semi_auto.host_bytes == est_semi_manual.host_bytes
    assert est_semi_auto.breakdown == est_semi_manual.breakdown

    # 4. TimeVaryingMaterial solver
    solver_tv = make_solver()
    t_sw = 2.0 * float(solver_tv.dt)
    solver_tv.add_time_varying_material(
        TimeVaryingMaterial(
            eps_r=StepProfile(1.0, 2.25, t_switch=t_sw),
            poles=[
                TimeVaryingDrude(
                    omega_p=StepProfile(0.0, omega_0, t_switch=t_sw),
                    gamma=1.0e8,
                )
            ],
        ),
        center=center,
        size=size,
    )
    tv_count = int(sum(g["idx_host"].size for g in solver_tv._time_varying_groups))
    assert tv_count > 0
    est_tv_auto = estimate_from_solver(solver_tv, safety=1.0)
    est_tv_manual = estimate(solver_tv.N, time_varying_edges=tv_count, safety=1.0)
    assert est_tv_auto.host_bytes == est_tv_manual.host_bytes
    assert est_tv_auto.breakdown == est_tv_manual.breakdown

    # 5. Cold plasma + passive dispersive solver
    solver_pl = make_solver()
    solver_pl.add_dispersive_material(
        cold_plasma(omega_0, collision_rate=1.0e7),
        center=(0.25, 0.5, 0.5),
        size=(0.3, 0.6, 0.6),
    )
    solver_pl.add_dispersive_material(
        DispersiveMaterial(1.5, [Lorentz(0.2, omega_0, 1.0e8)]),
        center=(0.75, 0.5, 0.5),
        size=(0.3, 0.6, 0.6),
    )
    plasma_count = int(
        sum(
            g["idx_host"].size
            for g in solver_pl._dispersive_groups
            if getattr(g["material"], "name", None) == "cold plasma"
        )
    )
    disp_count = int(
        sum(
            g["idx_host"].size
            for g in solver_pl._dispersive_groups
            if getattr(g["material"], "name", None) != "cold plasma"
        )
    )
    assert plasma_count > 0 and disp_count > 0
    est_pl_auto = estimate_from_solver(solver_pl, safety=1.0)
    est_pl_manual = estimate(
        solver_pl.N,
        dispersive_edges=disp_count,
        plasma_edges=plasma_count,
        safety=1.0,
    )
    assert est_pl_auto.host_bytes == est_pl_manual.host_bytes
    assert est_pl_auto.breakdown == est_pl_manual.breakdown

    # 6. Tensor averaging MaterialGrid solver
    solver_tensor = make_solver()
    design = MaterialGrid(
        center=center,
        size=size,
        shape=(5, 5, 5),
        eps_min=1.0,
        eps_max=4.0,
        smoothing="tensor",
    )
    u = np.linspace(-1.0, 1.0, 5)
    x, y, z = np.meshgrid(u, u, u, indexing="ij")
    rho = np.clip(
        0.5 + 0.4 * np.tanh(2.5 * (0.5 - np.sqrt(x**2 + y**2 + z**2))), 0.05, 0.95
    )
    design.apply(solver_tensor, rho)
    solver_tensor.tensor_operator.install(solver_tensor)
    t_cells = int(np.unique(solver_tensor.tensor_operator.edges % solver_tensor.N).size)
    assert t_cells > 0
    est_tensor_auto = estimate_from_solver(solver_tensor, safety=1.0)
    est_tensor_manual = estimate(solver_tensor.N, tensor_cells=t_cells, safety=1.0)
    assert est_tensor_auto.host_bytes == est_tensor_manual.host_bytes
    assert est_tensor_auto.breakdown == est_tensor_manual.breakdown
