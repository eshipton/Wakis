# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Regression tests for run-to-run and in-process determinism of ARPACK eigensolver
wrappers (`wakis._arpack.arpack_v0`) and default RNG seeds in `wakis.gain` and
`wakis.nonlinear`.
"""

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from scipy.constants import c as c_light
from scipy.sparse.linalg import eigs

import wakis
from wakis import conformal, tensor_averaging, tete
from wakis._arpack import arpack_v0
from wakis.curvilinear import CurvilinearFIT2D, ogrid_mesh
from wakis.gain import FourLevelGain
from wakis.hybrid import HybridFIT3D, kuhn_box_mesh
from wakis.mode_solver import solve_modes
from wakis.nonlinear import solve_lle
from wakis.subgrid import QuadMesh, SubgridFIT2D
from wakis.subgrid3d import SubgridFIT3D, SubgridLTSFIT3D, SubgridMesh3D
from wakis.unstructured import (
    PolygonFIT2D,
    PrismFIT3D,
    PrismMesh,
    UnstructuredFIT2D,
    UnstructuredFIT3D,
    ball_mesh,
    disk_mesh,
    voronoi_disk_mesh,
)


def test_arpack_v0_helper():
    """
    Verify that `arpack_v0` returns a deterministic vector of length `n` and
    matching dtype (real or complex) from `np.random.default_rng(seed)` with
    default `seed=0`, and that passing `v0=arpack_v0(...)` eliminates the O(1)
    call-to-call eigenvector variation of `scipy.sparse.linalg.eigs`.
    """
    v_real_a = arpack_v0(32)
    v_real_b = arpack_v0(32, dtype=np.float64, seed=0)
    v_real_s1 = arpack_v0(32, dtype=np.float64, seed=1)
    assert v_real_a.shape == (32,)
    assert v_real_a.dtype == np.float64
    np.testing.assert_array_equal(v_real_a, v_real_b)
    assert not np.array_equal(v_real_a, v_real_s1)

    v_f32 = arpack_v0(16, dtype=np.float32)
    assert v_f32.shape == (16,)
    assert v_f32.dtype == np.float32

    v_cplx_a = arpack_v0(32, dtype=np.complex128)
    v_cplx_b = arpack_v0(32, dtype=complex, seed=0)
    v_cplx_c64 = arpack_v0(32, dtype=np.complex64)
    assert v_cplx_a.shape == (32,)
    assert v_cplx_a.dtype == np.complex128
    assert v_cplx_c64.dtype == np.complex64
    assert np.any(v_cplx_a.imag != 0.0)
    np.testing.assert_array_equal(v_cplx_a, v_cplx_b)

    # Degenerate complex matrix: without v0, two consecutive eigs calls in the
    # same process return different bases of the degenerate eigenspace (O(1) diff);
    # with v0=arpack_v0(...), they match bit-for-bit.
    rng = np.random.default_rng(0)
    n = 60
    q, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    d = np.linspace(1.0, 2.0, n)
    d[-1] = 5.0
    d[-2] = 5.0
    a_mat = sp.csc_matrix(q @ np.diag(d) @ q.conj().T)

    w1, vec1 = eigs(a_mat, k=2, which="LM", v0=arpack_v0(n, a_mat.dtype))
    w2, vec2 = eigs(a_mat, k=2, which="LM", v0=arpack_v0(n, a_mat.dtype))
    np.testing.assert_array_equal(w1, w2)
    np.testing.assert_array_equal(vec1, vec2)

    # Control: the returned basis of the degenerate eigenspace depends on v0, so
    # the equality above can fail if v0 changes. Seeded (deterministic), unlike
    # two unseeded calls, which are not guaranteed to differ.
    _, vec_seed1 = eigs(a_mat, k=2, which="LM", v0=arpack_v0(n, a_mat.dtype, seed=1))
    assert np.max(np.abs(vec1 - vec_seed1)) > 1e-2


def test_tete_lam_max_determinism():
    """
    Verify that two identical calls of `wakis.tete._lam_max` in the same process
    on a small random sparse matrix pair with finite `tol` return bit-identical
    eigenvalue estimates, and that the start vector depends on its seed.
    """
    rng = np.random.default_rng(0)
    n = 80
    g = sp.random(n, n, density=0.15, random_state=rng, format="csr")
    a_mat = (g.T @ g + 0.1 * sp.eye(n, format="csr")).tocsr()
    b_diag = rng.uniform(0.5, 2.0, size=n)
    b_mat = sp.diags(b_diag, format="csr")

    lam1 = tete._lam_max(b_mat, a_mat, tol=1e-2)
    lam2 = tete._lam_max(b_mat, a_mat, tol=1e-2)
    assert lam1 == lam2

    # Control: the start vector depends on the seed, so a seed-independent
    # (constant) v0 would fail here; equal seeds give bit-identical vectors.
    assert np.array_equal(arpack_v0(n, seed=0), arpack_v0(n, seed=0))
    assert not np.array_equal(arpack_v0(n, seed=0), arpack_v0(n, seed=1))


def test_conformal_tensor_averaging_and_tete_determinism():
    """
    Verify bit-identity across repeated calls in the same process for:
    - `wakis.conformal.max_stable_dt(..., method='arpack')`
    - `wakis.tensor_averaging.max_stable_dt(..., method='arpack')`
    - `wakis.tete.stability_limits(...)`
    """
    r_box = 0.1
    n = 8
    h = 2 * r_box / n
    rod = pv.Cylinder(
        center=(0.003, -0.002, 0.0),
        direction=(0, 0, 1),
        radius=0.04,
        height=10 * h,
        resolution=64,
    ).triangulate()
    grid = wakis.GridFIT3D(
        -r_box,
        r_box,
        -r_box,
        r_box,
        -h / 2,
        h / 2,
        n + 1,
        n + 1,
        2,
        stl_solids={"rod": rod},
        stl_materials={"rod": [4.0, 1.0, 0.0]},
        conformal="tensor",
        verbose=0,
    )
    solver = wakis.SolverFIT3D(
        grid,
        bc_low=["pec", "pec", "periodic"],
        bc_high=["pec", "pec", "periodic"],
        use_stl=True,
        verbose=0,
    )

    dt_conf_1 = conformal.max_stable_dt(solver, tol=1e-2, method="arpack")
    dt_conf_2 = conformal.max_stable_dt(solver, tol=1e-2, method="arpack")
    assert dt_conf_1 == dt_conf_2

    dt_tens_1 = tensor_averaging.max_stable_dt(
        solver, solver.tensor_operator, tol=1e-2, method="arpack"
    )
    dt_tens_2 = tensor_averaging.max_stable_dt(
        solver, solver.tensor_operator, tol=1e-2, method="arpack"
    )
    assert dt_tens_1 == dt_tens_2

    grid_tete = wakis.GridFIT3D(
        -0.05, 0.05, -0.05, 0.05, -0.05, 0.05, 5, 5, 11, verbose=0
    )
    solver_tete = wakis.SolverFIT3D(grid_tete, scheme="tete", verbose=0)
    lim1 = tete.stability_limits(solver_tete, tol=1e-2)
    lim2 = tete.stability_limits(solver_tete, tol=1e-2)
    for key in ("longitudinal", "tm", "te"):
        assert lim1[key] == lim2[key]


def test_mode_solver_degenerate_modes_determinism():
    """
    Verify that `solve_modes` returns bit-identical propagation constants and
    mode field profiles across two calls in the same process, including on a
    square waveguide with a degenerate TE10/TE01 mode pair.
    """
    a = 0.02
    grid = wakis.GridFIT3D(0.0, a, 0.0, a, 0.0, 0.01, 9, 9, 5, verbose=0)
    solver = wakis.SolverFIT3D(grid, verbose=0)
    f0 = 12.0e9  # above TE10/TE01 cutoff c / (2 a) = 7.5 GHz

    modes1 = solve_modes(
        solver,
        center=(0.5 * a, 0.5 * a, 0.005),
        size=(a, a, 0.0),
        frequency=f0,
        n_modes=2,
    )
    modes2 = solve_modes(
        solver,
        center=(0.5 * a, 0.5 * a, 0.005),
        size=(a, a, 0.0),
        frequency=f0,
        n_modes=2,
    )
    assert len(modes1) == len(modes2) == 2
    for m1, m2 in zip(modes1, modes2):
        assert m1.beta == m2.beta
        for key in m1.e:
            np.testing.assert_array_equal(m1.e[key], m2.e[key])
        for key in m1.h:
            np.testing.assert_array_equal(m1.h[key], m2.h[key])


def test_other_eigensolver_wrappers_determinism():
    """
    Verify bit-identity across two consecutive calls in the same process for
    the remaining eigensolver wrappers in `wakis`:
    - `CurvilinearFIT2D.eigenmodes`
    - `UnstructuredFIT2D.eigenmodes`
    - `PolygonFIT2D.eigenmodes`
    - `PrismFIT3D.eigenmodes`
    - `UnstructuredFIT3D.eigenmodes`
    - `SubgridFIT2D._lambda_max`
    - `SubgridFIT3D.eigenfrequencies`
    - `SubgridLTSFIT3D.lts_eigenfrequencies`
    - `HybridFIT3D.eigenfrequencies`
    """
    # 1. CurvilinearFIT2D.eigenmodes
    cmesh = ogrid_mesh(np.linspace(0.4, 1.0, 4), 16)
    csolver = CurvilinearFIT2D(cmesh, polarization="TM")
    np.testing.assert_array_equal(
        csolver.eigenmodes(n_modes=3), csolver.eigenmodes(n_modes=3)
    )

    # 2. UnstructuredFIT2D.eigenmodes
    tmesh = disk_mesh([1.0], 0.35)
    usolver2d = UnstructuredFIT2D(tmesh, polarization="TM")
    f_u2_1, v_u2_1 = usolver2d.eigenmodes(n_modes=3)
    f_u2_2, v_u2_2 = usolver2d.eigenmodes(n_modes=3)
    np.testing.assert_array_equal(f_u2_1, f_u2_2)
    np.testing.assert_array_equal(v_u2_1, v_u2_2)

    # 3. PolygonFIT2D.eigenmodes
    pmesh = voronoi_disk_mesh([1.0], 0.35)
    psolver2d = PolygonFIT2D(pmesh, polarization="TM")
    f_p2_1, v_p2_1 = psolver2d.eigenmodes(n_modes=3)
    f_p2_2, v_p2_2 = psolver2d.eigenmodes(n_modes=3)
    np.testing.assert_array_equal(f_p2_1, f_p2_2)
    np.testing.assert_array_equal(v_p2_1, v_p2_2)

    # 4. PrismFIT3D.eigenmodes
    pr_mesh = PrismMesh(tmesh, np.linspace(0.0, 0.6, 4))
    pr_solver = PrismFIT3D(pr_mesh)
    f_pr_1, v_pr_1 = pr_solver.eigenmodes(n_modes=2, f_target=2.0e8)
    f_pr_2, v_pr_2 = pr_solver.eigenmodes(n_modes=2, f_target=2.0e8)
    np.testing.assert_array_equal(f_pr_1, f_pr_2)
    np.testing.assert_array_equal(v_pr_1, v_pr_2)

    # 5. UnstructuredFIT3D.eigenmodes
    mesh3d = ball_mesh([1.0], 0.5)
    usolver3d = UnstructuredFIT3D(mesh3d)
    f_u3_1, v_u3_1 = usolver3d.eigenmodes(n_modes=2, f_target=2.0e8)
    f_u3_2, v_u3_2 = usolver3d.eigenmodes(n_modes=2, f_target=2.0e8)
    np.testing.assert_array_equal(f_u3_1, f_u3_2)
    np.testing.assert_array_equal(v_u3_1, v_u3_2)

    # 6. SubgridFIT2D._lambda_max
    qmesh = QuadMesh(np.linspace(0.0, 1.0, 6), np.linspace(0.0, 0.8, 5), max_level=0)
    sg2d = SubgridFIT2D(qmesh, polarization="TM")
    assert sg2d._lambda_max(tol=1e-2) == sg2d._lambda_max(tol=1e-2)

    # 7 & 8. SubgridFIT3D.eigenfrequencies and SubgridLTSFIT3D.lts_eigenfrequencies
    sg_mesh3d = SubgridMesh3D(
        np.linspace(0.0, 1.0, 5),
        np.linspace(0.0, 0.8, 5),
        np.linspace(0.0, 0.6, 5),
    )
    sg_mesh3d.add_patch((1, 1, 1), (3, 3, 3), ratio=2)
    sg_mesh3d.build()
    sg3d = SubgridFIT3D(sg_mesh3d)
    np.testing.assert_array_equal(
        sg3d.eigenfrequencies(2, f_guess=2.0e8),
        sg3d.eigenfrequencies(2, f_guess=2.0e8),
    )
    sg3d_lts = SubgridLTSFIT3D(sg_mesh3d, lts=False)
    np.testing.assert_array_equal(
        sg3d_lts.lts_eigenfrequencies(2, f_guess=2.0e8),
        sg3d_lts.lts_eigenfrequencies(2, f_guess=2.0e8),
    )

    # 9. HybridFIT3D.eigenfrequencies
    xs = np.linspace(0.0, 1.0, 5)
    ys = np.linspace(0.0, 0.8, 5)
    zs = np.linspace(0.0, 0.6, 5)
    tet = kuhn_box_mesh(xs[1:4], ys[1:4], zs[1:4], r=1)
    hyb = HybridFIT3D(xs, ys, zs, box=((1, 3), (1, 3), (1, 3)), tet_mesh=tet)
    np.testing.assert_array_equal(
        hyb.eigenfrequencies(2, 1.5e8, 4.0e8),
        hyb.eigenfrequencies(2, 1.5e8, 4.0e8),
    )


def test_gain_and_nonlinear_explicit_seed_determinism():
    """
    Verify that `FourLevelGain` (`spontaneous_emission=True`) and `solve_lle`
    (`psi_init=None`) produce bit-identical results across repeated calls when
    the same explicit `seed` is passed. The library default stays `None`.
    """
    omega0 = 2.0 * np.pi * (c_light / 1.2e-6)

    def run_default_gain():
        grid = wakis.GridFIT3D(
            -1.0e-6, 1.0e-6, -1.0e-6, 1.0e-6, -0.3e-6, 0.3e-6, 3, 3, 11, verbose=0
        )
        solver = wakis.SolverFIT3D(
            grid,
            cfln=0.5,
            bc_low=["periodic", "periodic", "cpml"],
            bc_high=["periodic", "periodic", "cpml"],
            n_pml=2,
            verbose=0,
        )
        mat = FourLevelGain(
            omega_a=omega0,
            gamma_a=1.0e14,
            tau_21=1.0e-12,
            tau_10=20.0e-15,
            tau_32=10.0e-15,
            N_total=1.0e24,
            pump_rate=1.0e11,
            initial_populations="steady_state",
            spontaneous_emission=True,
            seed=0,
        )
        solver.add_gain_material(
            mat, center=(0.0, 0.0, 0.0), size=(2.0e-6, 2.0e-6, 0.2e-6)
        )
        for _ in range(25):
            solver.one_step()
        return solver.E.array.copy()

    e1 = run_default_gain()
    e2 = run_default_gain()
    assert np.max(np.abs(e1)) > 0.0
    np.testing.assert_array_equal(e1, e2)

    res1 = solve_lle(d2=0.02, f_pump=2.0, zeta_0=3.0, n_modes=64, n_steps=50, seed=0)
    res2 = solve_lle(d2=0.02, f_pump=2.0, zeta_0=3.0, n_modes=64, n_steps=50, seed=0)
    np.testing.assert_array_equal(res1["psi"], res2["psi"])
    np.testing.assert_array_equal(res1["spectrum"], res2["spectrum"])
