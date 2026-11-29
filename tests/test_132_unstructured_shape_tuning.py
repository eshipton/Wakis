# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Tests for shape derivatives by mesh morphing and derivative tuning
(`wakis.unstructured.shape` and `wakis.unstructured.tuning`).

Covers:
* E1-E4: Whitney element matrices, analytic first derivatives, complex-step
  second derivatives, exact invariance/scaling identities, and finite-difference
  verification of mixed second derivatives.
* C1-C4: Waveguide port convention, S-matrix unitarity and reciprocity, API
  guards, and equivalence between morphed assembly and rebuilt SimplexMesh.
* V1-V4: Affine reproduction of unweighted P1 Laplace extension, morph_range
  bisection bounds, local bisection stiffening (P8), and interior extension
  independence (P6).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import c as C0

from wakis.unstructured.adapt import bisect, kuhn_mesh
from wakis.unstructured.mesh import SimplexMesh
from wakis.unstructured.shape import (
    ShapeProblem,
    iris_cavity_filter,
    laplace_velocity,
    morph_range,
    volume_ratio,
    whitney_element_derivatives,
    whitney_element_matrices,
    whitney_element_second_derivatives,
)
from wakis.unstructured.tuning import (
    build_tuning_model,
    resonance,
    s_taylor,
)


@pytest.fixture(scope="module")
def cavity_geom():
    """Default iris-coupled waveguide cavity filter geometry (refine=1)."""
    return iris_cavity_filter()


@pytest.fixture(scope="module")
def cavity_problem(cavity_geom):
    """ShapeProblem built on the default iris-coupled cavity filter."""
    return ShapeProblem(
        cavity_geom.mesh, cavity_geom.materials, cavity_geom.port_planes
    )


@pytest.fixture(scope="module")
def laplace_vels(cavity_geom):
    """Laplace velocity fields (V_len, V_gap) with default stiffen=1.0."""
    m = cavity_geom.mesh
    mask_l, val_l = cavity_geom.params["cavity_length"]
    mask_g, val_g = cavity_geom.params["iris_gap"]
    v_len = laplace_velocity(m, mask_l, val_l, stiffen=1.0)
    v_gap = laplace_velocity(m, mask_g, val_g, stiffen=1.0)
    return v_len, v_gap


# ===================================================== Elements and assembly
def test_e1_assemble_matches_solver(cavity_problem):
    """
    E1: `ShapeProblem.assemble()` equals `solver.K` and `solver.M1` to <= 1e-12
    max-abs relative difference.
    """
    K, M = cavity_problem.assemble()
    K_ref = cavity_problem.solver.K.tocsr()
    M_ref = cavity_problem.solver.M1.tocsr()

    diff_K = float(np.max(np.abs((K - K_ref).data))) if (K - K_ref).nnz else 0.0
    rel_K = diff_K / float(np.max(np.abs(K_ref.data)))
    diff_M = float(np.max(np.abs((M - M_ref).data))) if (M - M_ref).nnz else 0.0
    rel_M = diff_M / float(np.max(np.abs(M_ref.data)))

    print(f"[E1] rel_diff_K={rel_K:.3e}, rel_diff_M={rel_M:.3e}")
    assert rel_K <= 1e-12
    assert rel_M <= 1e-12


def test_e2_element_first_derivative_vs_complex_step(cavity_geom):
    """
    E2: Analytic first element derivatives match complex step
    (step = 1e-30) to <= 1e-12 relative for a random nodal velocity.
    """
    m = cavity_geom.mesh
    xyz = m.nodes[m.cells]
    rng = np.random.default_rng(3)
    vel_nodes = rng.standard_normal(m.nodes.shape)
    vel_elem = vel_nodes[m.cells]

    dKe, dMe, dvol = whitney_element_derivatives(xyz, vel_elem)

    h = 1e-30
    Ke_c, Me_c, vol_c = whitney_element_matrices(xyz + 1j * h * vel_elem)
    dKe_cs = np.imag(Ke_c) / h
    dMe_cs = np.imag(Me_c) / h
    dvol_cs = np.imag(vol_c) / h

    rel_dKe = float(np.max(np.abs(dKe - dKe_cs)) / np.max(np.abs(dKe_cs)))
    rel_dMe = float(np.max(np.abs(dMe - dMe_cs)) / np.max(np.abs(dMe_cs)))
    rel_dvol = float(np.max(np.abs(dvol - dvol_cs)) / np.max(np.abs(dvol_cs)))

    print(f"[E2] rel_dKe={rel_dKe:.3e}, rel_dMe={rel_dMe:.3e}, rel_dvol={rel_dvol:.3e}")
    assert rel_dKe <= 1e-12
    assert rel_dMe <= 1e-12
    assert rel_dvol <= 1e-12


def test_e3_derivative_identities(cavity_geom, cavity_problem):
    """
    E3: Exact element and assembled derivative identities (translation,
    infinitesimal rotation, dilation first and second derivatives, and
    symmetry of mixed second derivatives) hold to <= 1e-10 relative.
    """
    m = cavity_geom.mesh
    xyz = m.nodes[m.cells]
    Ke, Me, vol = whitney_element_matrices(xyz)
    K, M = cavity_problem.assemble()

    # 1. Rigid translation v = const
    v_tr = np.broadcast_to(np.array([1.2, -0.7, 0.4]), m.nodes.shape).copy()
    dKe_tr, dMe_tr, dvol_tr = whitney_element_derivatives(xyz, v_tr[m.cells])
    err_tr = max(
        float(np.max(np.abs(dKe_tr)) / np.max(np.abs(Ke))),
        float(np.max(np.abs(dMe_tr)) / np.max(np.abs(Me))),
        float(np.max(np.abs(dvol_tr)) / np.max(np.abs(vol))),
    )

    # 2. Infinitesimal rotation v = Omega x (x - x_c)
    xc = m.nodes.mean(axis=0)
    omega = np.array([0.8, -1.1, 0.5])
    v_rot = np.cross(omega[None, :], m.nodes - xc[None, :])
    dKe_rot, dMe_rot, dvol_rot = whitney_element_derivatives(xyz, v_rot[m.cells])
    err_rot = max(
        float(np.max(np.abs(dKe_rot)) / np.max(np.abs(Ke))),
        float(np.max(np.abs(dMe_rot)) / np.max(np.abs(Me))),
        float(np.max(np.abs(dvol_rot)) / np.max(np.abs(vol))),
    )

    # 3. Dilation v = x - x_c: dK = -K, dM = +M, d2K = 2 K, d2M = 0
    v_dil = m.nodes - xc[None, :]
    d2Ke_dil, d2Me_dil, _ = whitney_element_second_derivatives(
        xyz, v_dil[m.cells], v_dil[m.cells]
    )
    dK_dil, dM_dil = cavity_problem.assemble_derivative(v_dil)
    d2K_dil, d2M_dil = cavity_problem.assemble_second_derivative(v_dil, v_dil)
    err_dil1 = max(
        float(np.max(np.abs((dK_dil + K).data)) / np.max(np.abs(K.data))),
        float(np.max(np.abs((dM_dil - M).data)) / np.max(np.abs(M.data))),
    )
    err_dil2 = max(
        float(np.max(np.abs((d2K_dil - 2.0 * K).data)) / np.max(np.abs(K.data))),
        float(np.max(np.abs(d2M_dil.data)) / np.max(np.abs(M.data))),
        float(np.max(np.abs(d2Ke_dil - 2.0 * Ke)) / np.max(np.abs(Ke))),
        float(np.max(np.abs(d2Me_dil)) / np.max(np.abs(Me))),
    )

    # 4. Symmetry D2[va, vb] = D2[vb, va]
    rng = np.random.default_rng(7)
    va = rng.standard_normal(m.nodes.shape)
    vb = rng.standard_normal(m.nodes.shape)
    d2K_ab, d2M_ab = cavity_problem.assemble_second_derivative(va, vb)
    d2K_ba, d2M_ba = cavity_problem.assemble_second_derivative(vb, va)
    err_sym = max(
        float(np.max(np.abs((d2K_ab - d2K_ba).data)) / np.max(np.abs(d2K_ab.data))),
        float(np.max(np.abs((d2M_ab - d2M_ba).data)) / np.max(np.abs(d2M_ab.data))),
    )

    print(
        f"[E3] err_tr={err_tr:.3e}, err_rot={err_rot:.3e}, "
        f"err_dil1={err_dil1:.3e}, err_dil2={err_dil2:.3e}, err_sym={err_sym:.3e}"
    )
    assert err_tr <= 1e-10
    assert err_rot <= 1e-10
    assert err_dil1 <= 1e-10
    assert err_dil2 <= 1e-10
    assert err_sym <= 1e-10


def test_e4_mixed_second_derivative_vs_fd(cavity_geom, cavity_problem, laplace_vels):
    """
    E4: Mixed second derivative along (V_len, V_gap) matches the 4-point
    assembled difference (d = 1e-3 h) to <= 1e-2 relative and the central
    difference of the analytic first derivative to <= 1e-5 relative.
    """
    v_len, v_gap = laplace_vels
    h = cavity_geom.info["h_m"]
    d = 1e-3 * h
    X0 = cavity_geom.mesh.nodes

    d2K, d2M = cavity_problem.assemble_second_derivative(v_len, v_gap)

    # Four-point finite difference of assembled matrices
    K00, M00 = cavity_problem.assemble(X0)
    K10, M10 = cavity_problem.assemble(X0 + d * v_len)
    K01, M01 = cavity_problem.assemble(X0 + d * v_gap)
    K11, M11 = cavity_problem.assemble(X0 + d * (v_len + v_gap))

    d2K_fd4 = (K11 - K10 - K01 + K00) / (d**2)
    d2M_fd4 = (M11 - M10 - M01 + M00) / (d**2)

    rel_K_fd4 = float(np.max(np.abs((d2K - d2K_fd4).data)) / np.max(np.abs(d2K.data)))
    rel_M_fd4 = float(np.max(np.abs((d2M - d2M_fd4).data)) / np.max(np.abs(d2M.data)))

    # Central difference of the analytic first derivative
    dK_p, dM_p = cavity_problem.assemble_derivative(v_len, nodes_m=X0 + d * v_gap)
    dK_m, dM_m = cavity_problem.assemble_derivative(v_len, nodes_m=X0 - d * v_gap)
    d2K_cd1 = (dK_p - dK_m) / (2.0 * d)
    d2M_cd1 = (dM_p - dM_m) / (2.0 * d)

    rel_K_cd1 = float(np.max(np.abs((d2K - d2K_cd1).data)) / np.max(np.abs(d2K.data)))
    rel_M_cd1 = float(np.max(np.abs((d2M - d2M_cd1).data)) / np.max(np.abs(d2M.data)))

    print(
        f"[E4] fd4: rel_K={rel_K_fd4:.3e}, rel_M={rel_M_fd4:.3e}; "
        f"cd1: rel_K={rel_K_cd1:.3e}, rel_M={rel_M_cd1:.3e}"
    )
    assert rel_K_fd4 <= 1e-2
    assert rel_M_fd4 <= 1e-2
    assert rel_K_cd1 <= 1e-5
    assert rel_M_cd1 <= 1e-5


# ==================================================================== Solver
def test_c1_empty_guide_phase_convention():
    """
    C1: Empty rectangular waveguide of length l = 5 h at continuum beta * l = pi / 2
    gives |S21 - (-i)| <= 0.1 and |S11| <= 0.05 under exp(+i w t).
    """
    a = 22.86e-3
    h = a / 9.0
    b = 3.0 * h
    length = 5.0 * h

    def _frame_tag(xc, yc, zc):
        in_frame = (xc < 0.0) | (xc > a) | (yc < 0.0) | (yc > b)
        return np.where(in_frame, 0, 1)

    mesh = kuhn_mesh((11, 5, 5), h, origin_m=(-h, -h, 0.0), tag=_frame_tag)
    materials = {0: "pec", 1: [1.0, 1.0]}
    ports = [((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), ((0.0, 0.0, length), (0.0, 0.0, 1.0))]
    prob = ShapeProblem(mesh, materials, ports)

    beta = np.pi / (2.0 * length)
    kc_cont = np.pi / a
    f_hz = float(C0 * np.sqrt(kc_cont**2 + beta**2) / (2.0 * np.pi))

    S, _, _ = prob.solve(f_hz)
    err_s21 = float(np.abs(S[1, 0] - (-1j)))
    abs_s11 = float(np.abs(S[0, 0]))
    print(
        f"[C1] f={f_hz * 1e-9:.4f} GHz, S21={S[1, 0]:.4f}, |S21-(-i)|={err_s21:.4e}, |S11|={abs_s11:.4e}"
    )
    assert err_s21 <= 0.1
    assert abs_s11 <= 0.05


def test_c2_unitarity_and_reciprocity(cavity_geom, cavity_problem):
    """
    C2: S-matrix unitarity |S^H S - I| and reciprocity |S - S^T| hold to
    <= 1e-10 (max abs) across 7 frequencies of the iris filter.
    """
    a = cavity_geom.info["a_m"]
    L = cavity_geom.info["cavity_length_m"]
    f_te101 = (C0 / 2.0) * np.sqrt(1.0 / a**2 + 1.0 / L**2)
    freqs = np.linspace(0.85, 1.05, 7) * f_te101

    S_all = cavity_problem.s_matrix(freqs)
    eye2 = np.eye(2, dtype=complex)
    max_unit = 0.0
    max_sym = 0.0
    for S in S_all:
        max_unit = max(max_unit, float(np.max(np.abs(S.conj().T @ S - eye2))))
        max_sym = max(max_sym, float(np.max(np.abs(S - S.T))))

    print(f"[C2] max_unitarity_err={max_unit:.3e}, max_reciprocity_err={max_sym:.3e}")
    assert max_unit <= 1e-10
    assert max_sym <= 1e-10


def test_c3_guards(cavity_geom, cavity_problem):
    """
    C3: Frequency below cutoff raises ValueError; conductive material
    (sigma != 0) raises NotImplementedError; port-shearing velocity raises
    ValueError.
    """
    f_cut = float(C0 * cavity_problem.kc_per_m[0] / (2.0 * np.pi))
    with pytest.raises(ValueError, match="cutoff"):
        cavity_problem.port_admittance(0.95 * f_cut)

    with pytest.raises(NotImplementedError):
        ShapeProblem(
            cavity_geom.mesh,
            {0: "pec", 1: [1.0, 1.0, 0.5]},
            cavity_geom.port_planes,
        )

    v_shear = np.zeros_like(cavity_geom.mesh.nodes)
    p0_nodes = cavity_problem.planes[0].nodes3d
    v_shear[p0_nodes, 0] = 1.0
    with pytest.raises(ValueError, match="rigid translation"):
        cavity_problem.check_velocity(v_shear)
    with pytest.raises(ValueError, match="rigid translation"):
        cavity_problem.ds_direct(1.05 * f_cut, [v_shear])
    with pytest.raises(ValueError, match="rigid translation"):
        build_tuning_model(
            cavity_problem, [v_shear], np.array([1.05 * f_cut, 1.10 * f_cut])
        )
    print(f"[C3] guards verified at f_cut={f_cut * 1e-9:.4f} GHz")


def test_c4_morphed_assembly_matches_rebuilt_mesh(
    cavity_geom, cavity_problem, laplace_vels
):
    """
    C4: Morphed assembly at dp = (0.2 h, 0.2 h) matches a fresh SimplexMesh and
    ShapeProblem built on the morphed nodes: K, M, W <= 1e-9 relative, S <= 1e-8.
    """
    h = cavity_geom.info["h_m"]
    dp = np.array([0.2 * h, 0.2 * h])
    nodes_m = cavity_problem.morphed_nodes(laplace_vels, dp)

    m0 = cavity_geom.mesh
    m_rebuilt = SimplexMesh(nodes_m, m0.cells, m0.cell_tags)
    assert np.array_equal(m_rebuilt.cells, m0.cells)

    z_total_new = cavity_geom.info["z_total_m"] + dp[0]
    ports_new = [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, z_total_new), (0.0, 0.0, 1.0)),
    ]
    prob_rebuilt = ShapeProblem(m_rebuilt, cavity_geom.materials, ports_new)

    K_m, M_m = cavity_problem.assemble(nodes_m=nodes_m)
    K_r, M_r = prob_rebuilt.assemble()

    rel_K = float(
        np.max(np.abs((K_m - K_r).data), initial=0.0) / np.max(np.abs(K_r.data))
    )
    rel_M = float(
        np.max(np.abs((M_m - M_r).data), initial=0.0) / np.max(np.abs(M_r.data))
    )
    rel_W = float(
        np.max(np.abs(cavity_problem.W - prob_rebuilt.W))
        / np.max(np.abs(prob_rebuilt.W))
    )

    a = cavity_geom.info["a_m"]
    L = cavity_geom.info["cavity_length_m"]
    f_test = (C0 / 2.0) * np.sqrt(1.0 / a**2 + 1.0 / L**2)
    S_m, _, _ = cavity_problem.solve(f_test, K=K_m, M=M_m)
    S_r, _, _ = prob_rebuilt.solve(f_test, K=K_r, M=M_r)
    err_S = float(np.max(np.abs(S_m - S_r)))

    print(
        f"[C4] rel_K={rel_K:.3e}, rel_M={rel_M:.3e}, rel_W={rel_W:.3e}, err_S={err_S:.3e}"
    )
    assert rel_K <= 1e-9
    assert rel_M <= 1e-9
    assert rel_W <= 1e-9
    assert err_S <= 1e-8


# ================================================================== Morphing
def test_v1_laplace_affine_and_constant_reproduction(cavity_geom):
    """
    V1: With all boundary nodes constrained to an affine field, stiffen=0
    reproduces it at every node to <= 1e-12; stiffen=1 reproduces constant
    fields to <= 1e-12.
    """
    m = cavity_geom.mesh
    A_aff = np.array(
        [[1.3, -0.4, 0.7], [0.2, -0.9, 0.5], [-0.6, 0.3, 1.1]], dtype=float
    )
    b_aff = np.array([0.15, -0.25, 0.35], dtype=float)
    v_exact = m.nodes @ A_aff.T + b_aff[None, :]

    mask = np.zeros((m.n_nodes, 3), dtype=bool)
    mask[m.boundary_nodes, :] = True

    v_stiff0 = laplace_velocity(m, mask, v_exact, stiffen=0.0)
    err_aff = float(np.max(np.abs(v_stiff0 - v_exact)) / np.max(np.abs(v_exact)))

    v_const_exact = np.broadcast_to(b_aff, (m.n_nodes, 3)).copy()
    v_stiff1 = laplace_velocity(m, mask, v_const_exact, stiffen=1.0)
    err_const = float(
        np.max(np.abs(v_stiff1 - v_const_exact)) / np.max(np.abs(v_const_exact))
    )

    print(f"[V1] err_affine_stiffen0={err_aff:.3e}, err_const_stiffen1={err_const:.3e}")
    assert err_aff <= 1e-12
    assert err_const <= 1e-12


def test_v2_morph_range_brackets_threshold(cavity_geom, laplace_vels):
    """
    V2: `morph_range` endpoints satisfy min(volume_ratio) >= 0.3 at 0.98x and
    < 0.3 at 1.05x for both velocity fields.
    """
    m = cavity_geom.mesh
    for name, vel in zip(("cavity_length", "iris_gap"), laplace_vels):
        extent = float(np.ptp(m.nodes, axis=0).max())
        cap = extent / float(np.max(np.abs(vel)))
        dp_minus, dp_plus = morph_range(m, vel, min_volume_ratio=0.3, dp_cap=cap)
        assert dp_minus < 0.0 < dp_plus

        for end in (dp_minus, dp_plus):
            vr_in = float(np.min(volume_ratio(m, vel, 0.98 * end)))
            vr_out = float(np.min(volume_ratio(m, vel, 1.05 * end)))
            print(
                f"[V2 {name}] end={end * 1e3:.3f} mm: "
                f"min_vr(0.98x)={vr_in:.4f}, min_vr(1.05x)={vr_out:.4f}"
            )
            assert vr_in >= 0.3
            if abs(end) < 0.999 * cap:
                assert vr_out < 0.3


def _bisected_iris2_mesh_and_masks(cavity_geom):
    """
    Bisect vacuum cells within 1.2 h, then 0.6 h, of the moving edge line of
    iris 2, and rebuild the 'iris_gap' Dirichlet masks on the refined mesh.
    """
    m = cavity_geom.mesh
    info = cavity_geom.info
    h = info["h_m"]
    a = info["a_m"]
    z1, z2, z3, z4 = info["z_iris_m"]
    z_total = info["z_total_m"]
    x_w0, x_w1 = info["window_m"]

    for radius in (1.2 * h, 0.6 * h):
        cent = m.nodes[m.cells].mean(axis=1)
        dz = np.maximum(0.0, np.maximum(z3 - cent[:, 2], cent[:, 2] - z4))
        dist = np.hypot(cent[:, 0] - x_w1, dz)
        marked = np.flatnonzero((m.cell_tags == 1) & (dist <= radius))
        m, _ = bisect(m, marked)

    tol = 1e-6 * h
    x, z = m.nodes[:, 0], m.nodes[:, 2]
    port_mask = (np.abs(z - 0.0) <= tol) | (np.abs(z - z_total) <= tol)
    in_z12 = (z >= z1 - tol) & (z <= z2 + tol)
    in_z34 = (z >= z3 - tol) & (z <= z4 + tol)
    edge = (in_z12 | in_z34) & (np.abs(x - x_w1) <= tol)

    mask_gap = np.zeros((m.n_nodes, 3), dtype=bool)
    val_gap = np.zeros((m.n_nodes, 3), dtype=float)
    mask_gap[:, 1] = True
    mask_gap[:, 2] = True
    x0_nodes = (
        (x <= 0.0 + tol)
        | (x >= a - tol)
        | port_mask
        | ((in_z12 | in_z34) & (x <= x_w0 + tol))
    )
    mask_gap[x0_nodes | edge, 0] = True
    val_gap[edge, 0] = 1.0
    return m, mask_gap, val_gap


def test_v3_local_bisection_stiffening(cavity_geom):
    """
    V3 (P8): On a locally bisected mesh near the moving edge of iris 2, the
    mean Frobenius norm of the velocity gradient D over the 10% smallest cells
    is smaller with stiffen=1 than with stiffen=0, and morph_range is not smaller.
    """
    m, mask_gap, val_gap = _bisected_iris2_mesh_and_masks(cavity_geom)
    v0 = laplace_velocity(m, mask_gap, val_gap, stiffen=0.0)
    v1 = laplace_velocity(m, mask_gap, val_gap, stiffen=1.0)

    g = m.barycentric_gradients()
    D0 = np.einsum("nja,njb->nab", v0[m.cells], g)
    D1 = np.einsum("nja,njb->nab", v1[m.cells], g)
    frob0 = np.sqrt(np.einsum("nab,nab->n", D0, D0))
    frob1 = np.sqrt(np.einsum("nab,nab->n", D1, D1))

    n_small = max(1, int(0.10 * m.n_cells))
    small_idx = np.argsort(m.cell_volume)[:n_small]
    mean_frob0 = float(np.mean(frob0[small_idx]))
    mean_frob1 = float(np.mean(frob1[small_idx]))

    r0 = morph_range(m, v0)
    r1 = morph_range(m, v1)
    span0 = r0[1] - r0[0]
    span1 = r1[1] - r1[0]

    print(
        f"[V3] n_cells={m.n_cells}, mean_frob(stiffen=1)={mean_frob1:.4f} < "
        f"mean_frob(stiffen=0)={mean_frob0:.4f} (ratio={mean_frob1 / mean_frob0:.4f}); "
        f"span1={span1 * 1e3:.3f} mm vs span0={span0 * 1e3:.3f} mm"
    )
    assert mean_frob1 < mean_frob0
    assert span1 >= span0 * (1.0 - 1e-6)


@pytest.fixture(scope="module")
def resonance_info(cavity_geom, cavity_problem, laplace_vels):
    """
    Resonance peak f0, FWHM, 81-point band, and linewidth shift dp_lw from a
    201-point scan of [0.83, 1.03] * f_TE101 and full solves at dp = +-0.02 h.
    """
    a = cavity_geom.info["a_m"]
    L = cavity_geom.info["cavity_length_m"]
    h = cavity_geom.info["h_m"]
    f_te101 = (C0 / 2.0) * np.sqrt(1.0 / a**2 + 1.0 / L**2)

    scan_freqs = np.linspace(0.83, 1.03, 201) * f_te101
    s_scan = cavity_problem.s_matrix(scan_freqs)
    f0, fwhm = resonance(scan_freqs, s_scan[:, 1, 0])
    band = np.linspace(f0 - 5.0 * fwhm, f0 + 5.0 * fwhm, 81)

    v_len, _ = laplace_vels
    d_step = 0.02 * h
    s_plus = cavity_problem.s_matrix(
        band, nodes_m=cavity_geom.mesh.nodes + d_step * v_len
    )
    s_minus = cavity_problem.s_matrix(
        band, nodes_m=cavity_geom.mesh.nodes - d_step * v_len
    )
    f_plus, _ = resonance(band, s_plus[:, 1, 0])
    f_minus, _ = resonance(band, s_minus[:, 1, 0])
    df0_dL = (f_plus - f_minus) / (2.0 * d_step)
    dp_lw = fwhm / abs(df0_dL)

    return {
        "f_te101_hz": float(f_te101),
        "f0_hz": float(f0),
        "fwhm_hz": float(fwhm),
        "band_hz": band,
        "df0_dL_hz_per_m": float(df0_dL),
        "dp_lw_m": float(dp_lw),
    }


def test_v4_extension_independence(
    cavity_geom, cavity_problem, laplace_vels, resonance_info
):
    """
    V4 (P6): At the upper half-power frequency, `ds_direct` with the Laplace
    velocity field vs the analytic linear ramp differs by <= 0.05 relative.
    """
    f_hi = resonance_info["f0_hz"] + 0.5 * resonance_info["fwhm_hz"]
    v_len, _ = laplace_vels
    _z1, z2, z3, _z4 = cavity_geom.info["z_iris_m"]
    z = cavity_geom.mesh.nodes[:, 2]
    v_ramp = np.zeros_like(cavity_geom.mesh.nodes)
    v_ramp[:, 2] = np.clip((z - z2) / (z3 - z2), 0.0, 1.0)

    ds_lap = cavity_problem.ds_direct(f_hi, [v_len])[0]
    ds_ramp = cavity_problem.ds_direct(f_hi, [v_ramp])[0]
    rel_diff = float(np.max(np.abs(ds_lap - ds_ramp)) / np.max(np.abs(ds_lap)))

    print(
        f"[V4] f_hi={f_hi * 1e-9:.5f} GHz, "
        f"|dS21/dL|_lap={abs(ds_lap[1, 0]):.3f} 1/m, "
        f"|dS21/dL|_ramp={abs(ds_ramp[1, 0]):.3f} 1/m, rel_diff={rel_diff:.4e}"
    )
    assert rel_diff <= 0.05


# =============================================================== Derivatives
def test_g1_direct_vs_adjoint_and_identities(
    cavity_problem, laplace_vels, resonance_info
):
    """
    G1: `ds_direct` matches `ds_adjoint` contraction to <= 1e-9 relative at
    the lower half-power point, peak, and upper half-power point; reciprocity
    `lam_q == U_q / (i w)` and rigid translation invariance of `G` hold to
    <= 1e-9 relative.
    """
    f0 = resonance_info["f0_hz"]
    fwhm = resonance_info["fwhm_hz"]
    freqs_test = [f0 - 0.5 * fwhm, f0, f0 + 0.5 * fwhm]
    vels_arr = np.asarray(laplace_vels, dtype=float)
    t_vec = np.array([1.0, -0.7, 0.4], dtype=float)

    max_rel_adj = 0.0
    max_rel_lam = 0.0
    max_rel_tr = 0.0

    for f in freqs_test:
        ds_dir = cavity_problem.ds_direct(f, laplace_vels)
        G = cavity_problem.ds_adjoint(f)
        ds_adj = np.einsum("qena,pna->pqe", G, vels_arr)

        rel_adj = float(np.max(np.abs(ds_dir - ds_adj)) / np.max(np.abs(ds_dir)))
        max_rel_adj = max(max_rel_adj, rel_adj)

        _, U, lu = cavity_problem.solve(f)
        w = 2.0 * np.pi * f
        for q in range(cavity_problem.n_ports):
            lam_q = cavity_problem._adjoint_field(lu, q)
            rel_lam = float(
                np.linalg.norm(lam_q - U[:, q] / (1j * w)) / np.linalg.norm(lam_q)
            )
            max_rel_lam = max(max_rel_lam, rel_lam)

        tr_sum = np.einsum("qena,a->qe", G, t_vec)
        rel_tr = float(np.max(np.abs(tr_sum)) / np.max(np.abs(ds_dir)))
        max_rel_tr = max(max_rel_tr, rel_tr)

    print(
        f"[G1] max_rel_adj={max_rel_adj:.3e}, "
        f"max_rel_lam={max_rel_lam:.3e}, max_rel_tr={max_rel_tr:.3e}"
    )
    assert max_rel_adj <= 1e-9
    assert max_rel_lam <= 1e-9
    assert max_rel_tr <= 1e-9


def _check_fd_convergence(problem, f_hz, vel, d):
    """Central difference at d and d/2, order ratio, and Richardson error vs ds_direct."""
    ds_ana = problem.ds_direct(f_hz, [vel])[0]
    X0 = problem.mesh.nodes
    s_p1 = problem.s_matrix(f_hz, nodes_m=X0 + d * vel)[0]
    s_m1 = problem.s_matrix(f_hz, nodes_m=X0 - d * vel)[0]
    cd_d = (s_p1 - s_m1) / (2.0 * d)

    s_p2 = problem.s_matrix(f_hz, nodes_m=X0 + 0.5 * d * vel)[0]
    s_m2 = problem.s_matrix(f_hz, nodes_m=X0 - 0.5 * d * vel)[0]
    cd_d2 = (s_p2 - s_m2) / d

    norm_ana = float(np.max(np.abs(ds_ana)))
    err_d = float(np.max(np.abs(cd_d - ds_ana)) / norm_ana)
    err_d2 = float(np.max(np.abs(cd_d2 - ds_ana)) / norm_ana)
    ratio = err_d / err_d2

    cd_rich = (4.0 * cd_d2 - cd_d) / 3.0
    err_rich = float(np.max(np.abs(cd_rich - ds_ana)) / norm_ana)
    return err_d, err_d2, ratio, err_rich


def test_g2_direct_vs_morphed_finite_differences(
    cavity_geom, cavity_problem, laplace_vels, resonance_info
):
    """
    G2 (P1): Central differences of full re-solves on morphed meshes with
    d = 1e-3 h converge as d^2 (ratio in [3.5, 4.5]) and their Richardson
    extrapolation agrees with ds_direct to <= 1e-6 relative, for both
    parameters and on the locally bisected mesh of V3 for 'iris_gap'.
    """
    f_hi = resonance_info["f0_hz"] + 0.5 * resonance_info["fwhm_hz"]
    h = cavity_geom.info["h_m"]
    d = 1e-3 * h
    v_len, v_gap = laplace_vels

    for name, vel in (("cavity_length", v_len), ("iris_gap", v_gap)):
        err_d, err_d2, ratio, err_rich = _check_fd_convergence(
            cavity_problem, f_hi, vel, d
        )
        print(
            f"[G2 {name}] err(d)={err_d:.3e}, err(d/2)={err_d2:.3e}, "
            f"ratio={ratio:.4f}, err_rich={err_rich:.3e}"
        )
        assert 3.5 <= ratio <= 4.5
        assert err_rich <= 1e-6

    m_bis, mask_gap_b, val_gap_b = _bisected_iris2_mesh_and_masks(cavity_geom)
    v_gap_b = laplace_velocity(m_bis, mask_gap_b, val_gap_b, stiffen=1.0)
    prob_bis = ShapeProblem(m_bis, cavity_geom.materials, cavity_geom.port_planes)
    err_d_b, err_d2_b, ratio_b, err_rich_b = _check_fd_convergence(
        prob_bis, f_hi, v_gap_b, d
    )
    print(
        f"[G2 bisected iris_gap] err(d)={err_d_b:.3e}, err(d/2)={err_d2_b:.3e}, "
        f"ratio={ratio_b:.4f}, err_rich={err_rich_b:.3e}"
    )
    assert 3.5 <= ratio_b <= 4.5
    assert err_rich_b <= 1e-6


# ==================================================================== Tuning
@pytest.fixture(scope="module")
def tuning_fixture(cavity_geom, cavity_problem, laplace_vels, resonance_info):
    """
    Module-scoped fixture building the full tuning model and full-solve
    reference S-matrices across the band once.
    """
    band = resonance_info["band_hz"]
    dp_lw = resonance_info["dp_lw_m"]
    h = cavity_geom.info["h_m"]

    model = build_tuning_model(cavity_problem, laplace_vels, band)
    s_full_0 = cavity_problem.s_matrix(band)

    k_list = (-2, -1, 1, 2)
    s_full_k = {}
    for k in k_list:
        dp = np.array([k * dp_lw, 0.0])
        nodes_dp = cavity_problem.morphed_nodes(laplace_vels, dp)
        s_full_k[k] = cavity_problem.s_matrix(band, nodes_m=nodes_dp)

    dp_diag = np.array([0.5 * dp_lw, 0.1 * h])
    nodes_diag = cavity_problem.morphed_nodes(laplace_vels, dp_diag)
    s_full_diag = cavity_problem.s_matrix(band, nodes_m=nodes_diag)

    return {
        "model": model,
        "s_full_0": s_full_0,
        "s_full_k": s_full_k,
        "dp_diag": dp_diag,
        "s_full_diag": s_full_diag,
    }


@pytest.mark.slow
def test_t0_nominal_band_convergence(cavity_problem, laplace_vels, resonance_info):
    """
    T0: Greedy tuning model build converges within `max_expansions` and
    matches the full solve across the band at dp = 0 to <= 1e-8.
    """
    band = resonance_info["band_hz"]
    model = build_tuning_model(cavity_problem, laplace_vels, band, max_expansions=12)
    s_full_0 = cavity_problem.s_matrix(band)
    s_mod_0 = model.s_matrix([0.0, 0.0])
    err_0 = float(np.max(np.abs(s_mod_0 - s_full_0)))

    print(
        f"[T0] converged={model.converged}, n_exp={len(model.expansion_freqs_hz)}, "
        f"rank={model.rank}, cond_max={model.cond_max:.3e}, err_dp0={err_0:.3e}"
    )
    assert model.converged
    assert len(model.expansion_freqs_hz) <= 12
    assert err_0 <= 1e-8


@pytest.mark.slow
def test_t1_resonance_tracking_and_structure(
    cavity_geom, laplace_vels, resonance_info, tuning_fixture
):
    """
    T1 (P3, P4, P7): For k in (-2, -1, 1, 2) linewidths, the measured resonance
    shift is >= 0.8 |k| FWHM, min volume ratio >= 0.5, second-order matrix
    model error <= 0.02, exact-matrix error <= 0.1x model error, and tuned S
    is unitary and symmetric to <= 1e-10.
    """
    f0 = resonance_info["f0_hz"]
    fwhm = resonance_info["fwhm_hz"]
    dp_lw = resonance_info["dp_lw_m"]
    band = resonance_info["band_hz"]
    v_len, _ = laplace_vels
    model = tuning_fixture["model"]
    s_full_k = tuning_fixture["s_full_k"]
    eye2 = np.eye(2, dtype=complex)

    for k in (-2, -1, 1, 2):
        dp = np.array([k * dp_lw, 0.0])
        min_vr = float(np.min(volume_ratio(cavity_geom.mesh, v_len, dp[0])))
        s_ref = s_full_k[k]
        s_tay_mat = model.s_matrix(dp, matrix="taylor")
        s_ex_mat = model.s_matrix(dp, matrix="exact")

        f_shift, _ = resonance(band, s_ref[:, 1, 0])
        shift_lw = abs(f_shift - f0) / fwhm
        err_model = float(np.max(np.abs(s_tay_mat - s_ref)))
        err_exact = float(np.max(np.abs(s_ex_mat - s_ref)))

        unit_err = max(float(np.max(np.abs(S.conj().T @ S - eye2))) for S in s_tay_mat)
        sym_err = max(float(np.max(np.abs(S - S.T))) for S in s_tay_mat)

        print(
            f"[T1 k={k:+d}] shift={shift_lw:.3f} FWHM, min_vr={min_vr:.3f}, "
            f"err_model={err_model:.4e}, err_exact={err_exact:.4e} "
            f"(ratio={err_exact / err_model:.3e}), "
            f"unit={unit_err:.3e}, sym={sym_err:.3e}"
        )
        assert shift_lw >= 0.8 * abs(k)
        assert min_vr >= 0.5
        assert err_model <= 0.02
        assert err_exact <= 0.1 * err_model
        assert unit_err <= 1e-10
        assert sym_err <= 1e-10


@pytest.mark.slow
def test_t2_s_taylor_control_failure(
    cavity_problem, laplace_vels, resonance_info, tuning_fixture
):
    """
    T2 (P3): First-order Taylor series of S itself has error >= 0.5 * 4 k^2 / sqrt(1 + 4 k^2)
    at k in (-2, -1, 1, 2) and violates passivity (max |S21| > 1) at |k| = 2.
    """
    band = resonance_info["band_hz"]
    dp_lw = resonance_info["dp_lw_m"]
    s_full_k = tuning_fixture["s_full_k"]

    for k in (-2, -1, 1, 2):
        dp = np.array([k * dp_lw, 0.0])
        s_ref = s_full_k[k]
        s_t1 = s_taylor(cavity_problem, laplace_vels, band, dp, order=1)
        s_t2 = s_taylor(cavity_problem, laplace_vels, band, dp, order=2)

        err_t1 = float(np.max(np.abs(s_t1 - s_ref)))
        err_t2 = float(np.max(np.abs(s_t2 - s_ref)))
        max_s21_t1 = float(np.max(np.abs(s_t1[:, 1, 0])))
        one_pole = 4.0 * (k**2) / np.sqrt(1.0 + 4.0 * (k**2))

        print(
            f"[T2 k={k:+d}] err_t1={err_t1:.4f} (bound >= {0.5 * one_pole:.4f}), "
            f"max|S21|_t1={max_s21_t1:.4f}, err_t2={err_t2:.4f}"
        )
        assert err_t1 >= 0.5 * one_pole
        if abs(k) == 2:
            assert max_s21_t1 > 1.0


@pytest.mark.slow
def test_t3_matrix_truncation_order(resonance_info, tuning_fixture):
    """
    T3 (P2): Second-order matrix model error grows as |dp|^3 with
    log2(err(2 dp_lw) / err(dp_lw)) in [2.5, 3.5] for both signs.
    """
    dp_lw = resonance_info["dp_lw_m"]
    s_full_k = tuning_fixture["s_full_k"]
    model = tuning_fixture["model"]

    errs = {}
    for k in (-2, -1, 1, 2):
        dp = np.array([k * dp_lw, 0.0])
        s_mod = model.s_matrix(dp, matrix="taylor")
        errs[k] = float(np.max(np.abs(s_mod - s_full_k[k])))

    order_neg = float(np.log2(errs[-2] / errs[-1]))
    order_pos = float(np.log2(errs[2] / errs[1]))
    print(
        f"[T3] order_neg={order_neg:.4f} (err[-1]={errs[-1]:.3e}, err[-2]={errs[-2]:.3e}), "
        f"order_pos={order_pos:.4f} (err[+1]={errs[1]:.3e}, err[+2]={errs[2]:.3e})"
    )
    assert 2.5 <= order_neg <= 3.5
    assert 2.5 <= order_pos <= 3.5


@pytest.mark.slow
def test_t4_two_parameter_move(resonance_info, tuning_fixture):
    """
    T4: Two-parameter move dp = (0.5 dp_lw, 0.1 h) has measured |shift| <= 2 FWHM
    and model error <= 0.02.
    """
    f0 = resonance_info["f0_hz"]
    fwhm = resonance_info["fwhm_hz"]
    band = resonance_info["band_hz"]
    model = tuning_fixture["model"]
    dp_diag = tuning_fixture["dp_diag"]
    s_ref = tuning_fixture["s_full_diag"]

    s_mod = model.s_matrix(dp_diag, matrix="taylor")
    f_diag, _ = resonance(band, s_ref[:, 1, 0])
    shift_lw = abs(f_diag - f0) / fwhm
    err_diag = float(np.max(np.abs(s_mod - s_ref)))

    print(
        f"[T4] dp=({dp_diag[0] * 1e3:.3f}, {dp_diag[1] * 1e3:.3f}) mm, "
        f"|shift|={shift_lw:.3f} FWHM, err_diag={err_diag:.4e}"
    )
    assert shift_lw <= 2.0
    assert err_diag <= 0.02


@pytest.mark.slow
def test_t5_residual_error_indicator(resonance_info, tuning_fixture):
    """
    T5: Residual indicator satisfies max(residual(0)) < tol_residual and grows
    strictly from dp = 0 to k = 1 to k = 2.
    """
    dp_lw = resonance_info["dp_lw_m"]
    model = tuning_fixture["model"]

    res_0 = float(np.max(model.residual([0.0, 0.0])))
    res_1 = float(np.max(model.residual([1.0 * dp_lw, 0.0])))
    res_2 = float(np.max(model.residual([2.0 * dp_lw, 0.0])))

    print(
        f"[T5] max_res(0)={res_0:.3e} < {1e-6:.1e} < max_res(1)={res_1:.3e} < max_res(2)={res_2:.3e}"
    )
    assert res_0 < 1e-6
    assert res_0 < res_1 < res_2


@pytest.mark.slow
def test_t6_basis_ablation(
    cavity_problem, laplace_vels, resonance_info, tuning_fixture
):
    """
    T6 (P4): Exact-matrix error of the full basis ('x0', 'xi', 'xij') is <= 0.1x
    that of the ('x0',)-only basis at k = +-1, and the second-order-matrix error
    of ('x0', 'xi') is within a factor 2 of the full basis.
    """
    band = resonance_info["band_hz"]
    dp_lw = resonance_info["dp_lw_m"]
    s_full_k = tuning_fixture["s_full_k"]
    model_full = tuning_fixture["model"]

    model_x0 = build_tuning_model(cavity_problem, laplace_vels, band, basis=("x0",))
    model_x0_xi = build_tuning_model(
        cavity_problem, laplace_vels, band, basis=("x0", "xi")
    )

    for k in (-1, 1):
        dp = np.array([k * dp_lw, 0.0])
        s_ref = s_full_k[k]

        err_ex_full = float(
            np.max(np.abs(model_full.s_matrix(dp, matrix="exact") - s_ref))
        )
        err_ex_x0 = float(np.max(np.abs(model_x0.s_matrix(dp, matrix="exact") - s_ref)))
        err_tay_full = float(
            np.max(np.abs(model_full.s_matrix(dp, matrix="taylor") - s_ref))
        )
        err_tay_x0_xi = float(
            np.max(np.abs(model_x0_xi.s_matrix(dp, matrix="taylor") - s_ref))
        )
        ratio_tay = err_tay_x0_xi / err_tay_full

        print(
            f"[T6 k={k:+d}] err_ex_full={err_ex_full:.3e} vs err_ex_x0={err_ex_x0:.3e} "
            f"(ratio={err_ex_full / err_ex_x0:.3e}); "
            f"err_tay(x0,xi)={err_tay_x0_xi:.4e} vs err_tay(full)={err_tay_full:.4e} "
            f"(ratio={ratio_tay:.4f})"
        )
        assert err_ex_full <= 0.1 * err_ex_x0
        assert 0.5 <= ratio_tay <= 2.0
