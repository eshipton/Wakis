# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Tests for S-parameter-driven adaptive tetrahedral refinement
(`wakis.unstructured.waveguide_refs`, `wakis.unstructured.freqdomain`,
`wakis.unstructured.adapt_driven`).
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.constants import c as C0

from wakis.unstructured import adapt_driven, waveguide_refs
from wakis.unstructured.adapt import (
    bisect,
    refine_uniform,
    whitney_fields,
)
from wakis.unstructured.adapt_driven import (
    DrivenAdaptResult,
    driven_residual_indicator,
    prolong_edges,
)
from wakis.unstructured.adapt_driven import (
    adapt_driven as run_adapt_driven,
)
from wakis.unstructured.freqdomain import (
    guide_mesh,
    rect_te10_port,
    solve_driven,
)
from wakis.unstructured.mesh import SimplexMesh
from wakis.unstructured.waveguide_refs import (
    iris_s_matrix_mm,
    slab_s_matrix,
)


def _prereg():
    """Thresholds fixed before any run (pre-registered); never edit a value."""
    return {
        "mm_coupling_tol": 1e-10,
        "mm_order_band": [3.5, 4.5],
        "mm_richardson_tol": 1e-6,
        "mm_limit_tol": 1e-10,
        "power_tol": 1e-9,
        "recip_tol": 1e-10,
        "smatrix_identity_tol": 1e-10,
        "convention_factor": 0.1,
        "h_halving_ratio_max": 0.5,
        "scale_tol": 1e-8,
        "port_term_ratio_max": 0.25,
        "effectivity_band": [1.0, 20.0],
        "effectivity_level_ratio_band": [0.8, 1.25],
        "prolong_tol": 1e-11,
        "ds_identity_rtol": 1e-6,
        "null_pass_tol": 1e-12,
        "control_scatter_min": 1e-9,
        "noise_n_se": 2.0,
        "dof_ratio_factor": 0.5,
        "end_to_end_slope_max": -0.5,
        "extrap_factor": 3.0,
        "loop_tol": 0.03,
    }


def _iris_test_geom():
    """Return WR-90 iris geometry parameters [m] from `guide_mesh` and f_hz [Hz]."""
    _, geom = guide_mesh(2.54e-3)
    geom["h_m"] = 2.54e-3
    geom["f_hz"] = 10.0e9
    return geom


def _make_wr90_ports(geom):
    """Build the two WR-90 TE10 ports at z = 0 and z = length_m."""
    a = geom["a_m"]
    b = geom["b_m"]
    length = geom["length_m"]
    p1 = rect_te10_port("p1", (0.0, 0.0, 0.0), (a, 0.0, 0.0), (0.0, b, 0.0))
    p2 = rect_te10_port("p2", (0.0, 0.0, length), (a, 0.0, 0.0), (0.0, b, 0.0))
    return [p1, p2]


def test_m1_coupling():
    """
    M1: Closed-form coupling matrix C_mn equals 400-node Gauss-Legendre
    quadrature for m <= 18, n <= 10 within mm_coupling_tol (including the
    degenerate Am == Bn entry at m = 9, n = 5).
    """
    tol = _prereg()["mm_coupling_tol"]
    geom = _iris_test_geom()
    a = geom["a_m"]
    x1 = geom["x1_m"]
    w = a - x1
    m_max, n_max = 18, 10

    c_closed = waveguide_refs.iris_coupling_matrix(a, x1, m_max, n_max)

    xi, wi = leggauss(400)
    xq = x1 + 0.5 * w * (xi + 1.0)
    wq = 0.5 * w * wi
    m_idx = np.arange(1, m_max + 1, dtype=float)[:, None]
    n_idx = np.arange(1, n_max + 1, dtype=float)[:, None]
    phi = np.sqrt(2.0 / a) * np.sin(m_idx * np.pi * xq[None, :] / a)
    psi = np.sqrt(2.0 / w) * np.sin(n_idx * np.pi * (xq[None, :] - x1) / w)
    c_quad = (phi * wq[None, :]) @ psi.T

    max_err = float(np.max(np.abs(c_closed - c_quad)))
    err_9_5 = float(abs(c_closed[8, 4] - c_quad[8, 4]))
    print(
        f"[M1] max_|C_closed - C_quad|={max_err:.3e} <= {tol:.3e}, "
        f"C[9,5]={c_closed[8, 4]:+.10f} (|diff|={err_9_5:.3e})"
    )
    assert max_err <= tol


def test_m2_order():
    """
    M2: Mode-matching differences d(M) = max |S_M - S_{M/2}| (richardson=False)
    for M = 72, 144, 288 satisfy d(72->144) / d(144->288) in mm_order_band, and
    Richardson values at (144, 288) and (288, 576) agree within mm_richardson_tol.
    """
    prereg = _prereg()
    lo, hi = prereg["mm_order_band"]
    rich_tol = prereg["mm_richardson_tol"]
    geom = _iris_test_geom()

    s72, _ = iris_s_matrix_mm(
        geom["f_hz"],
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=72,
        richardson=False,
    )
    s144, _ = iris_s_matrix_mm(
        geom["f_hz"],
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=144,
        richardson=False,
    )
    s288, _ = iris_s_matrix_mm(
        geom["f_hz"],
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=288,
        richardson=False,
    )
    d_72_144 = float(np.max(np.abs(s144 - s72)))
    d_144_288 = float(np.max(np.abs(s288 - s144)))
    ratio = d_72_144 / d_144_288

    s_r288, info_288 = iris_s_matrix_mm(
        geom["f_hz"],
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=288,
        richardson=True,
    )
    s_r576, info_576 = iris_s_matrix_mm(
        geom["f_hz"],
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=576,
        richardson=True,
    )
    rich_diff = float(np.max(np.abs(s_r576 - s_r288)))
    print(
        f"[M2] d(72->144)={d_72_144:.4e}, d(144->288)={d_144_288:.4e}, "
        f"ratio={ratio:.4f} in [{lo}, {hi}], "
        f"rich_diff(288 vs 576)={rich_diff:.4e} <= {rich_tol:.3e}, "
        f"err_est_576={info_576['err_est']:.4e} (err_est_288={info_288['err_est']:.4e})"
    )
    assert lo <= ratio <= hi
    assert rich_diff <= rich_tol


def test_m3_limits():
    """
    M3: Empty-guide limit x1 = 0 with N = M reproduces S11 = 0 and
    S21 = exp(-j beta (d1 + t + d2)); reciprocity S12 = S21 and unitarity
    S^H S = I hold within mm_limit_tol (note: S12 = S21 and S^H S = I hold
    algebraically for every M and prove nothing about convergence).
    """
    tol = _prereg()["mm_limit_tol"]
    geom = _iris_test_geom()
    f = geom["f_hz"]
    a = geom["a_m"]
    d1, t, d2 = geom["d1_m"], geom["t_m"], geom["d2_m"]
    k0 = 2.0 * np.pi * f / C0
    beta = np.sqrt(k0**2 - (np.pi / a) ** 2)
    length = d1 + t + d2

    s_empty, info_empty = iris_s_matrix_mm(
        f, a, 0.0, t, d1, d2, n_modes=36, richardson=False
    )
    assert info_empty["N"] == info_empty["M"]
    s_exact = np.array(
        [[0.0, np.exp(-1j * beta * length)], [np.exp(-1j * beta * length), 0.0]],
        dtype=complex,
    )
    empty_err = float(np.max(np.abs(s_empty - s_exact)))

    # Algebraic reciprocity and unitarity hold for every truncation M (even M=9)
    # and therefore prove nothing about convergence to the continuum solution.
    s_iris, _ = iris_s_matrix_mm(
        f, a, geom["x1_m"], t, d1, d2, n_modes=36, richardson=False
    )
    recip_err = float(abs(s_iris[0, 1] - s_iris[1, 0]))
    unit_err = float(np.max(np.abs(s_iris.conj().T @ s_iris - np.eye(2))))
    print(
        f"[M3] empty_err={empty_err:.3e} <= {tol:.3e}, "
        f"recip_err={recip_err:.3e} <= {tol:.3e}, "
        f"unit_err={unit_err:.3e} <= {tol:.3e} "
        "(S12=S21 and S^H S=I hold for every M and prove nothing about convergence)"
    )
    assert empty_err <= tol
    assert recip_err <= tol
    assert unit_err <= tol


def test_d1_empty_guide():
    """
    D1: Empty waveguide (n_z=(3, 1, 3), obstacle="none") at L0 and L3:
    power balance, reciprocity, ports3d.s_matrix == closed-form identity,
    exp(+j omega t) travelling-wave phase convention, and O(h^2) convergence.
    """
    prereg = _prereg()
    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom = guide_mesh(h, n_z=(3, 1, 3), obstacle="none")
    m3 = refine_uniform(m0, 3)
    ports = _make_wr90_ports(geom)

    k0 = 2.0 * np.pi * f_hz / C0
    beta = float(np.sqrt(k0**2 - (np.pi / geom["a_m"]) ** 2))
    length = geom["length_m"]
    s21_exact = complex(np.exp(-1j * beta * length))
    s21_conj = complex(np.exp(+1j * beta * length))
    conv_gap = float(abs(s21_exact - s21_conj))

    sol0 = solve_driven(m0, f_hz, ports)
    sol3 = solve_driven(m3, f_hz, ports)

    for label, sol in (("L0", sol0), ("L3", sol3)):
        pwr_def = float(np.max(np.abs(1.0 - np.sum(np.abs(sol.s) ** 2, axis=0))))
        unit_def = float(np.max(np.abs(sol.s.conj().T @ sol.s - np.eye(2))))
        rec_def = float(np.max(np.abs(sol.s - sol.s.T)))

        # Closed-form S = 2 Y^(1/2) (W^T U) Y^(1/2) - I with unit-current U
        ry = np.sqrt(sol.y_s)
        u_unit = sol.e[sol.free, :] / (2.0 * ry)[None, :]
        wt_u = sol.w[sol.free, :].T @ u_unit
        s_closed = 2.0 * (ry[:, None] * wt_u * ry[None, :]) - np.eye(len(ports))
        id_err = float(np.max(np.abs(sol.s - s_closed)))

        conv_err = float(abs(sol.s[1, 0] - s21_exact))
        assert max(pwr_def, unit_def) <= prereg["power_tol"]
        assert rec_def <= prereg["recip_tol"]
        assert id_err <= prereg["smatrix_identity_tol"]
        assert conv_err <= prereg["convention_factor"] * conv_gap
        print(
            f"[D1 {label}] dofs={sol.n_dofs}, pwr_def={max(pwr_def, unit_def):.3e}, "
            f"rec_def={rec_def:.3e}, id_err={id_err:.3e}, "
            f"|S21 - e^(-j beta L)|={conv_err:.4e} <= {prereg['convention_factor'] * conv_gap:.4e}"
        )

    err_l0 = float(abs(sol0.s[1, 0] - s21_exact))
    err_l3 = float(abs(sol3.s[1, 0] - s21_exact))
    ratio = err_l3 / err_l0
    print(
        f"[D1 conv] err(L0)={err_l0:.4e}, err(L3)={err_l3:.4e}, "
        f"ratio={ratio:.4f} <= {prereg['h_halving_ratio_max']}"
    )
    assert ratio <= prereg["h_halving_ratio_max"]


def test_d2_slab():
    """
    D2: Dielectric/magnetic slab (n_z=(2, 2, 3), obstacle="slab",
    materials={1: [1, 1], 2: [2.2, 1.3]}) at L0 and L3 against slab_s_matrix.
    """
    prereg = _prereg()
    h = 2.54e-3
    f_hz = 10.0e9
    mats = {1: [1.0, 1.0], 2: [2.2, 1.3]}
    m0, geom = guide_mesh(h, n_z=(2, 2, 3), obstacle="slab")
    m3 = refine_uniform(m0, 3)
    ports = _make_wr90_ports(geom)

    s_ref = slab_s_matrix(
        f_hz,
        geom["a_m"],
        2.2,
        1.3,
        geom["d1_m"],
        geom["t_m"],
        geom["d2_m"],
    )

    sol0 = solve_driven(m0, f_hz, ports, materials=mats)
    sol3 = solve_driven(m3, f_hz, ports, materials=mats)

    for label, sol in (("L0", sol0), ("L3", sol3)):
        pwr_def = float(np.max(np.abs(1.0 - np.sum(np.abs(sol.s) ** 2, axis=0))))
        unit_def = float(np.max(np.abs(sol.s.conj().T @ sol.s - np.eye(2))))
        rec_def = float(np.max(np.abs(sol.s - sol.s.T)))
        assert max(pwr_def, unit_def) <= prereg["power_tol"]
        assert rec_def <= prereg["recip_tol"]
        print(
            f"[D2 {label}] dofs={sol.n_dofs}, pwr_def={max(pwr_def, unit_def):.3e}, "
            f"rec_def={rec_def:.3e}"
        )

    err_l0 = float(np.max(np.abs(sol0.s - s_ref)))
    err_l3 = float(np.max(np.abs(sol3.s - s_ref)))
    ratio = err_l3 / err_l0
    print(
        f"[D2 conv] err(L0)={err_l0:.4e}, err(L3)={err_l3:.4e}, "
        f"ratio={ratio:.4f} <= {prereg['h_halving_ratio_max']}"
    )
    assert ratio <= prereg["h_halving_ratio_max"]


# ---------------------------------------------------------------------------
# §5.3 Indicator tests (I1-I3)
# ---------------------------------------------------------------------------


def _duffy_tet_rule_5():
    """Duffy-collapsed 5x5x5 Gauss-Legendre quadrature rule on a tetrahedron."""
    xi, wi = leggauss(5)
    t = 0.5 * (xi + 1.0)
    wt = 0.5 * wi
    t1, t2, t3 = np.meshgrid(t, t, t, indexing="ij")
    w1, w2, w3 = np.meshgrid(wt, wt, wt, indexing="ij")
    t1, t2, t3 = t1.ravel(), t2.ravel(), t3.ravel()
    l1 = t1
    l2 = (1.0 - t1) * t2
    l3 = (1.0 - t1) * (1.0 - t2) * t3
    l0 = 1.0 - l1 - l2 - l3
    bary = np.column_stack([l0, l1, l2, l3])
    weights = 6.0 * (w1 * w2 * w3).ravel() * ((1.0 - t1) ** 2) * (1.0 - t2)
    return bary, weights


def _empty_guide_energy_error(mesh, sol, geom, p_idx=0):
    """
    Evaluate |||u - u_h||| [V/sqrt(m)] on the empty guide for excitation p_idx=0
    using the 5x5x5 Duffy-collapsed Gauss-Legendre rule.
    """
    e_p = sol.e[:, p_idx]
    u_re, b_re = whitney_fields(mesh, np.real(e_p))
    u_im, b_im = whitney_fields(mesh, np.imag(e_p))
    u_vert = u_re + 1j * u_im
    b_cell = b_re + 1j * b_im

    a = geom["a_m"]
    b = geom["b_m"]
    f_hz = sol.f_hz
    omega = 2.0 * np.pi * f_hz
    k0 = omega / C0
    kc = np.pi / a
    beta = float(np.sqrt(k0**2 - kc**2))
    y1 = float(sol.y_s[p_idx])
    c_amp = float(np.sqrt(2.0 / (a * b * y1)))

    bary, qw = _duffy_tet_rule_5()
    nc = mesh.n_cells
    err_u_sq = 0.0
    err_curl_sq = 0.0
    chunk = 2048
    for i0 in range(0, nc, chunk):
        sl = slice(i0, min(nc, i0 + chunk))
        x_c = mesh.nodes[mesh.cells[sl]]
        pts = np.einsum("qk,nki->nqi", bary, x_c)
        uh_q = np.einsum("qk,nki->nqi", bary, u_vert[sl])

        px = pts[..., 0]
        pz = pts[..., 2]
        phasor = c_amp * np.exp(-1j * beta * pz)
        sx = np.sin(kc * px)
        cx = np.cos(kc * px)

        u_ex_y = phasor * sx
        curl_ex_x = 1j * beta * phasor * sx
        curl_ex_z = kc * phasor * cx

        du_x = -uh_q[..., 0]
        du_y = u_ex_y - uh_q[..., 1]
        du_z = -uh_q[..., 2]

        dc_x = curl_ex_x - b_cell[sl, None, 0]
        dc_y = -b_cell[sl, None, 1]
        dc_z = curl_ex_z - b_cell[sl, None, 2]

        vw = mesh.cell_volume[sl, None] * qw[None, :]
        err_u_sq += float(
            np.sum(vw * (np.abs(du_x) ** 2 + np.abs(du_y) ** 2 + np.abs(du_z) ** 2))
        )
        err_curl_sq += float(
            np.sum(vw * (np.abs(dc_x) ** 2 + np.abs(dc_y) ** 2 + np.abs(dc_z) ** 2))
        )

    return float(np.sqrt(err_curl_sq + (k0**2) * err_u_sq))


def test_i1_scaling():
    """
    I1: Scaling the iris L0 mesh by s = 1e-3 and frequency by f / s leaves S
    invariant within scale_tol and scales eta_T^2 by 1 / s cellwise within
    scale_tol relative to max eta_T^2.
    """
    tol = _prereg()["scale_tol"]
    s = 1.0e-3
    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom0 = guide_mesh(h, obstacle="iris")
    ports0 = _make_wr90_ports(geom0)
    sol0 = solve_driven(m0, f_hz, ports0)

    m_s = SimplexMesh(m0.nodes * s, m0.cells, m0.cell_tags)
    geom_s = {k: v * s for k, v in geom0.items()}
    ports_s = _make_wr90_ports(geom_s)
    sol_s = solve_driven(m_s, f_hz / s, ports_s)

    s_diff = float(np.max(np.abs(sol_s.s - sol0.s)))
    assert s_diff <= tol

    for p_idx in range(2):
        eta0 = driven_residual_indicator(m0, sol0, p_idx)
        eta_s = driven_residual_indicator(m_s, sol_s, p_idx)
        rel_err = float(np.max(np.abs(eta_s * s - eta0)) / np.max(eta0))
        print(
            f"[I1 p={p_idx}] |S_s - S_0|={s_diff:.3e} <= {tol:.3e}, "
            f"cellwise_rel_err(eta_s * s)={rel_err:.3e} <= {tol:.3e}"
        )
        assert rel_err <= tol


def test_i2_port_term():
    """
    I2: On the empty guide (L0 and L3), excitation 0 port residual sum at L3 is
    <= port_term_ratio_max * that at L0 (O(h^3) predicts 1/8; wrong data sign
    gives O(h) ~ 1/2).
    """
    prereg = _prereg()
    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom = guide_mesh(h, n_z=(3, 1, 3), obstacle="none")
    m3 = refine_uniform(m0, 3)
    ports = _make_wr90_ports(geom)

    sol0 = solve_driven(m0, f_hz, ports)
    sol3 = solve_driven(m3, f_hz, ports)

    parts0 = driven_residual_indicator(m0, sol0, 0, return_parts=True)
    parts3 = driven_residual_indicator(m3, sol3, 0, return_parts=True)
    port0 = float(np.sum(parts0["port"]))
    port3 = float(np.sum(parts3["port"]))
    ratio = port3 / port0
    print(
        f"[I2] port_sum(L0)={port0:.4e}, port_sum(L3)={port3:.4e}, "
        f"ratio={ratio:.4f} <= {prereg['port_term_ratio_max']} (predicted ~0.125)"
    )
    assert ratio <= prereg["port_term_ratio_max"]


def test_i3_effectivity():
    """
    I3: On the empty guide (L0 and L3), effectivity theta = eta_0 / |||u - u_h|||
    lies in effectivity_band and theta(L3) / theta(L0) lies in
    effectivity_level_ratio_band.
    """
    prereg = _prereg()
    b_lo, b_hi = prereg["effectivity_band"]
    r_lo, r_hi = prereg["effectivity_level_ratio_band"]

    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom = guide_mesh(h, n_z=(3, 1, 3), obstacle="none")
    m3 = refine_uniform(m0, 3)
    ports = _make_wr90_ports(geom)

    sol0 = solve_driven(m0, f_hz, ports)
    sol3 = solve_driven(m3, f_hz, ports)

    eta0 = float(np.sqrt(np.sum(driven_residual_indicator(m0, sol0, 0))))
    eta3 = float(np.sqrt(np.sum(driven_residual_indicator(m3, sol3, 0))))
    en_err0 = _empty_guide_energy_error(m0, sol0, geom, p_idx=0)
    en_err3 = _empty_guide_energy_error(m3, sol3, geom, p_idx=0)

    theta0 = eta0 / en_err0
    theta3 = eta3 / en_err3
    level_ratio = theta3 / theta0
    print(
        f"[I3] theta(L0)={theta0:.4f}, theta(L3)={theta3:.4f} in [{b_lo}, {b_hi}], "
        f"theta(L3)/theta(L0)={level_ratio:.4f} in [{r_lo}, {r_hi}]"
    )
    assert b_lo <= theta0 <= b_hi
    assert b_lo <= theta3 <= b_hi
    assert r_lo <= level_ratio <= r_hi


# ---------------------------------------------------------------------------
# §5.4 Nesting and loop tests (N1-N3, C0-C1)
# ---------------------------------------------------------------------------


def _run_iris_3_passes():
    """Run 3 adaptive passes on the iris mesh and capture meshes, solutions, infos."""
    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom = guide_mesh(h, obstacle="iris")
    ports = _make_wr90_ports(geom)
    captured = []

    def _cb(it, mesh, sol, rec, info):
        captured.append(
            {
                "it": int(it),
                "mesh": mesh,
                "sol": sol,
                "rec": dict(rec),
                "info": info,
            }
        )

    run_adapt_driven(
        m0,
        f_hz,
        ports,
        tol=1e-12,
        max_passes=3,
        callback=_cb,
    )
    return captured


def test_n1_nesting():
    """
    N1: Across 3 adaptive passes on the iris mesh, old nodes are bitwise the
    first rows of the new node array, prolong_edges reproduces the coarse
    Whitney field at fine cell centroids within prolong_tol, and the prolonged
    port-1 solution vanishes on fixed fine edges.
    """
    tol = _prereg()["prolong_tol"]
    captured = _run_iris_3_passes()
    assert len(captured) == 3

    rng = np.random.default_rng(0)
    for k in range(len(captured) - 1):
        m_c = captured[k]["mesh"]
        sol_c = captured[k]["sol"]
        m_f = captured[k + 1]["mesh"]
        sol_f = captured[k + 1]["sol"]
        info_f = captured[k + 1]["info"]
        parent = info_f["parent"]

        # (1) Old nodes are bitwise the first rows of the new node array
        assert np.array_equal(m_f.nodes[: m_c.n_nodes], m_c.nodes), (
            f"N1 pass {k}->{k + 1}: old nodes were modified or reordered"
        )

        # (2) Random real coarse edge vector prolonged to fine mesh matches at fine centroids
        e_rand = rng.standard_normal(m_c.n_edges)
        e_prol = prolong_edges(m_c, m_f, parent, e_rand)
        u_f_cen = m_f.edges_to_cell_vectors(e_prol)

        u_c_vert, _ = whitney_fields(m_c, e_rand)
        grad_c = m_c.barycentric_gradients()
        x0_c = m_c.nodes[m_c.cells[:, 0]]
        x_cen_f = m_f.nodes[m_f.cells].mean(axis=1)
        dx = x_cen_f - x0_c[parent]
        lam = np.einsum("ci,cki->ck", dx, grad_c[parent])
        lam[:, 0] += 1.0
        u_c_at_f = np.einsum("ck,cki->ci", lam, u_c_vert[parent])

        field_rel_err = float(
            np.max(np.abs(u_f_cen - u_c_at_f)) / np.max(np.abs(u_c_at_f))
        )
        assert field_rel_err <= tol

        # (3) Prolonged port-1 solution is 0 on fixed fine edges
        e_p0_prol = prolong_edges(m_c, m_f, parent, sol_c.e[:, 0])
        fixed_mask = np.ones(m_f.n_edges, dtype=bool)
        fixed_mask[sol_f.free] = False
        fixed_rel_err = float(
            np.max(np.abs(e_p0_prol[fixed_mask])) / np.max(np.abs(e_p0_prol))
        )
        print(
            f"[N1 {k}->{k + 1}] nodes={m_c.n_nodes}->{m_f.n_nodes} (bitwise), "
            f"prolong_field_rel_err={field_rel_err:.3e} <= {tol:.3e}, "
            f"fixed_edge_rel_err={fixed_rel_err:.3e} <= {tol:.3e}"
        )
        assert fixed_rel_err <= tol


def test_n2_ds_identity():
    """
    N2: Nested pass-to-pass identity S_h,qp - S_H,qp == 2 sqrt(Y_q Y_p)
    delta_q^T A_h delta_p / (j omega) holds within ds_identity_rtol * max |dS|.
    """
    rtol = _prereg()["ds_identity_rtol"]
    captured = _run_iris_3_passes()
    assert len(captured) == 3

    for k in range(len(captured) - 1):
        m_c = captured[k]["mesh"]
        sol_c = captured[k]["sol"]
        m_f = captured[k + 1]["mesh"]
        sol_f = captured[k + 1]["sol"]
        parent = captured[k + 1]["info"]["parent"]

        ry = np.sqrt(sol_f.y_s)
        u_c = sol_c.e / (2.0 * ry)[None, :]
        u_f = sol_f.e / (2.0 * ry)[None, :]

        delta_free = np.column_stack(
            [
                u_f[sol_f.free, p_i]
                - prolong_edges(m_c, m_f, parent, u_c[:, p_i])[sol_f.free]
                for p_i in range(len(sol_f.ports))
            ]
        )
        omega = 2.0 * np.pi * sol_f.f_hz
        quad_form = delta_free.T @ (sol_f.a_free @ delta_free)
        ds_rhs = 2.0 * (ry[:, None] * quad_form * ry[None, :]) / (1j * omega)
        ds_lhs = sol_f.s - sol_c.s

        max_ds = float(np.max(np.abs(ds_lhs)))
        abs_dev = float(np.max(np.abs(ds_lhs - ds_rhs)))
        rel_dev = abs_dev / max_ds
        print(
            f"[N2 {k}->{k + 1}] max_|dS|={max_ds:.4e}, "
            f"abs_dev={abs_dev:.3e}, rel_dev={rel_dev:.3e} <= {rtol:.3e}"
        )
        assert rel_dev <= rtol


def test_n3_null_pass():
    """
    N3: Bisecting no cells leaves S identical within null_pass_tol and
    adapt_driven terminates with stop_reason == "nothing_marked".
    """
    tol = _prereg()["null_pass_tol"]
    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom = guide_mesh(h, obstacle="iris")
    ports = _make_wr90_ports(geom)

    sol0 = solve_driven(m0, f_hz, ports)
    m1, _ = bisect(m0, [])
    sol1 = solve_driven(m1, f_hz, ports)
    null_diff = float(np.max(np.abs(sol1.s - sol0.s)))

    res = run_adapt_driven(
        m0,
        f_hz,
        ports,
        marking=lambda _m, _eta, _it: np.empty(0, dtype=np.int64),
    )
    print(
        f"[N3] null_diff={null_diff:.3e} <= {tol:.3e}, "
        f"stop_reason={res.stop_reason!r}, converged={res.converged}"
    )
    assert null_diff <= tol
    assert res.stop_reason == "nothing_marked"
    assert not res.converged


def test_c0_delta_s_converged():
    """
    C0: delta_s_converged([nan, 0.5, 0.01, 0.5, 0.01, 0.009], tol=0.02,
    min_passes=2, min_converged_passes=2) is False on all proper prefixes and
    True on the full list; with min_converged_passes=1 it is True at length 3.
    """
    seq = [float("nan"), 0.5, 0.01, 0.5, 0.01, 0.009]
    prefix_results = [
        adapt_driven.delta_s_converged(
            seq[:k], tol=0.02, min_passes=2, min_converged_passes=2
        )
        for k in range(1, len(seq) + 1)
    ]
    c1_len3 = adapt_driven.delta_s_converged(
        seq[:3], tol=0.02, min_passes=2, min_converged_passes=1
    )
    print(f"[C0] prefixes(min_conv=2)={prefix_results}, len3(min_conv=1)={c1_len3}")
    assert prefix_results[:-1] == [False] * (len(seq) - 1)
    assert prefix_results[-1] is True
    assert c1_len3 is True


def test_c1_loop():
    """
    C1: adapt_driven on the iris mesh with tol=loop_tol and max_dofs=6000
    stops with "converged" (>= 3 solves, last two delta_s < tol, history keys
    complete); stops with "max_dofs" for tol=1e-9, max_dofs=4000; stops with
    "max_passes" for max_passes=2.
    """
    prereg = _prereg()
    tol = prereg["loop_tol"]
    pwr_tol = prereg["power_tol"]
    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom = guide_mesh(h, obstacle="iris")
    ports = _make_wr90_ports(geom)
    s_ref, _ = iris_s_matrix_mm(
        f_hz,
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=576,
        richardson=True,
    )

    res_conv = run_adapt_driven(m0, f_hz, ports, tol=tol, max_dofs=6000, s_ref=s_ref)
    assert isinstance(res_conv, DrivenAdaptResult)
    assert res_conv.stop_reason == "converged"
    assert res_conv.converged is True
    assert len(res_conv.history) >= 3
    assert res_conv.history[-1]["delta_s"] < tol
    assert res_conv.history[-2]["delta_s"] < tol

    expected_keys = {
        "n_cells",
        "n_dofs",
        "s_re",
        "s_im",
        "delta_s",
        "err_extrap",
        "growth",
        "eta2_v2_per_m",
        "err_ref",
        "power_defect",
        "reciprocity_defect",
        "n_marked",
        "n_bisections",
        "closure_rounds",
        "min_radius_ratio",
        "h_min_m",
        "h_max_m",
        "mem_est_bytes",
        "t_assemble_s",
        "t_factor_s",
        "t_solve_s",
        "t_estimate_s",
        "t_mark_s",
        "t_refine_s",
        "t_total_s",
    }
    for h_rec in res_conv.history:
        assert expected_keys.issubset(h_rec.keys())
        assert h_rec["power_defect"] <= pwr_tol

    res_dofs = run_adapt_driven(m0, f_hz, ports, tol=1e-9, max_dofs=4000)
    assert res_dofs.stop_reason == "max_dofs"
    assert res_dofs.converged is False

    res_passes = run_adapt_driven(m0, f_hz, ports, tol=1e-9, max_passes=2)
    assert res_passes.stop_reason == "max_passes"
    assert res_passes.converged is False

    err_at_stop = res_conv.history[-1]["err_ref"]
    print(
        f"[C1] converged in {len(res_conv.history)} passes "
        f"(last two delta_s={res_conv.history[-2]['delta_s']:.4e}, "
        f"{res_conv.history[-1]['delta_s']:.4e} < tol={tol}), "
        f"err_ref/tol={err_at_stop / tol:.3f} (err_ref={err_at_stop:.4e}); "
        f"max_dofs stop={res_dofs.stop_reason!r}, max_passes stop={res_passes.stop_reason!r}"
    )


# ---------------------------------------------------------------------------
# §5.5 Slow tests (A1-A3, N4-N5)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def iris_runs():
    """
    Run mode-matching reference (M=576, Richardson), adaptive Dorfler run
    (theta=0.5, max_dofs=20000), and uniform generations 0..5 on the WR-90 iris.
    """
    h = 2.54e-3
    f_hz = 10.0e9
    m0, geom = guide_mesh(h, obstacle="iris")
    ports = _make_wr90_ports(geom)
    s_ref, ref_info = iris_s_matrix_mm(
        f_hz,
        geom["a_m"],
        geom["x1_m"],
        geom["t_m"],
        geom["d1_m"],
        geom["d2_m"],
        n_modes=576,
        richardson=True,
    )

    res_adapt = run_adapt_driven(
        m0,
        f_hz,
        ports,
        theta=0.5,
        max_dofs=20000,
        tol=1e-12,
        max_passes=25,
        s_ref=s_ref,
    )
    adapt_history = list(res_adapt.history)
    del res_adapt
    gc.collect()

    unif_history = []
    m_u = m0
    for gen in range(6):
        if gen > 0:
            m_u = refine_uniform(m_u, 1)
            gc.collect()
        sol_u = solve_driven(m_u, f_hz, ports)
        err_u = float(np.max(np.abs(sol_u.s - s_ref)))
        unif_history.append(
            {
                "generation": int(gen),
                "n_cells": int(m_u.n_cells),
                "n_dofs": int(sol_u.n_dofs),
                "err_ref": err_u,
            }
        )
        del sol_u
        gc.collect()
    del m_u
    gc.collect()

    return {
        "geom": geom,
        "s_ref": s_ref,
        "ref_info": ref_info,
        "adapt_history": adapt_history,
        "unif_history": unif_history,
    }


@pytest.mark.slow
def test_a1_adaptive_vs_uniform(iris_runs):
    """
    A1: Adaptive vs uniform on the WR-90 iris:
    (b1) uniform error log-log interpolated at N_A > err_A;
    (b2) N_U(err_A) / N_A >= dof_ratio_factor * sqrt(N_A / N_0);
    (b3) end-to-end slope ln(err_A / err_0) / ln(N_A / N_0) <= end_to_end_slope_max.
    """
    prereg = _prereg()
    a_hist = iris_runs["adapt_history"]
    u_hist = iris_runs["unif_history"]

    n0 = float(a_hist[0]["n_dofs"])
    err0 = float(a_hist[0]["err_ref"])
    n_a = float(a_hist[-1]["n_dofs"])
    err_a = float(a_hist[-1]["err_ref"])

    u_dofs = np.array([float(h["n_dofs"]) for h in u_hist])
    u_errs = np.array([float(h["err_ref"]) for h in u_hist])
    assert u_dofs[0] <= n_a <= u_dofs[-1], (
        f"N_A={n_a} outside uniform DOF range [{u_dofs[0]}, {u_dofs[-1]}]"
    )

    # (b1) Uniform error log-log interpolated at N_A between bracketing generations
    err_u_at_na = float(np.exp(np.interp(np.log(n_a), np.log(u_dofs), np.log(u_errs))))

    # (b2) Uniform DOFs N_U(err_A) at which uniform error first reaches err_A
    reaching = np.flatnonzero(u_errs <= err_a)
    if reaching.size > 0:
        g_idx = int(reaching[0])
        if g_idx == 0:
            n_u = float(u_dofs[0])
        else:
            e_prev, e_cur = float(u_errs[g_idx - 1]), float(u_errs[g_idx])
            n_prev, n_cur = float(u_dofs[g_idx - 1]), float(u_dofs[g_idx])
            t_frac = (np.log(err_a) - np.log(e_prev)) / (np.log(e_cur) - np.log(e_prev))
            n_u = float(
                np.exp(np.log(n_prev) + t_frac * (np.log(n_cur) - np.log(n_prev)))
            )
        censored_str = "uncensored"
    else:
        n_u = float(u_dofs[-1])
        censored_str = "censored"

    dof_ratio = n_u / n_a
    dof_ratio_min = prereg["dof_ratio_factor"] * float(np.sqrt(n_a / n0))

    # (b3) End-to-end log-log slope
    slope = float(np.log(err_a / err0) / np.log(n_a / n0))
    slope_max = prereg["end_to_end_slope_max"]

    print(
        f"[A1] N_0={int(n0)}, err_0={err0:.4e}, N_A={int(n_a)}, err_A={err_a:.4e}, "
        f"err_U(N_A)={err_u_at_na:.4e} (ratio={err_u_at_na / err_a:.3f}), "
        f"N_U(err_A)={n_u:.1f} ({censored_str}), N_U/N_A={dof_ratio:.3f} >= {dof_ratio_min:.3f}, "
        f"slope={slope:.4f} <= {slope_max}"
    )
    assert err_u_at_na > err_a
    assert dof_ratio >= dof_ratio_min
    assert slope <= slope_max


@pytest.mark.slow
def test_a2_indicator_monotone(iris_runs):
    """
    A2: eta_p^2 strictly decreases over adaptive passes for both excitations
    (P3); report the number of passes where |dS| increased.
    """
    a_hist = iris_runs["adapt_history"]
    for p_idx in range(2):
        eta_seq = [float(h["eta2_v2_per_m"][p_idx]) for h in a_hist]
        assert all(eta_seq[k + 1] < eta_seq[k] for k in range(len(eta_seq) - 1)), (
            f"A2 non-monotone eta_{p_idx}^2: {eta_seq}"
        )

    ds_seq = [float(h["delta_s"]) for h in a_hist[1:]]
    n_ds_inc = sum(1 for k in range(len(ds_seq) - 1) if ds_seq[k + 1] > ds_seq[k])
    print(
        f"[A2] passes={len(a_hist)}, "
        f"eta0^2={a_hist[0]['eta2_v2_per_m'][0]:.4e}->{a_hist[-1]['eta2_v2_per_m'][0]:.4e}, "
        f"eta1^2={a_hist[0]['eta2_v2_per_m'][1]:.4e}->{a_hist[-1]['eta2_v2_per_m'][1]:.4e}, "
        f"n_delta_s_increases={n_ds_inc}/{max(0, len(ds_seq) - 1)}"
    )


@pytest.mark.slow
def test_a3_extrapolated_estimate(iris_runs):
    """
    A3: For adaptive passes k >= 2, err_extrap_k / err_ref_k lies in
    [1 / extrap_factor, extrap_factor] (P4).
    """
    fac = _prereg()["extrap_factor"]
    lo, hi = 1.0 / fac, fac
    a_hist = iris_runs["adapt_history"]

    ratios_extrap = []
    ratios_raw = []
    for k in range(1, len(a_hist)):
        h = a_hist[k]
        r_ext = float(h["err_extrap"] / h["err_ref"])
        r_raw = float(h["delta_s"] / h["err_ref"])
        if k >= 2:
            ratios_extrap.append(r_ext)
            ratios_raw.append(r_raw)
        print(
            f"[A3 pass={k}] dofs={h['n_dofs']}, "
            f"err_extrap/err_ref={r_ext:.3f}, delta_s/err_ref={r_raw:.3f}"
        )

    for k_idx, r_ext in enumerate(ratios_extrap, start=2):
        assert lo <= r_ext <= hi, (
            f"A3 pass {k_idx}: err_extrap/err_ref={r_ext:.3f} outside [{lo:.3f}, {hi:.3f}]"
        )


@pytest.fixture(scope="module")
def variant_runs():
    """
    Run 4 adaptive sequences to max_dofs=8000 on unrelated start meshes:
    (flip_z, jitter, seed) in [(False, 0, 0), (True, 0, 0), (False, 0.15, 1),
    (True, 0.15, 2)].
    """
    h = 2.54e-3
    f_hz = 10.0e9
    _, geom0 = guide_mesh(h, obstacle="iris")
    ports = _make_wr90_ports(geom0)
    s_ref, _ = iris_s_matrix_mm(
        f_hz,
        geom0["a_m"],
        geom0["x1_m"],
        geom0["t_m"],
        geom0["d1_m"],
        geom0["d2_m"],
        n_modes=576,
        richardson=True,
    )

    specs = [
        (False, 0.0, 0),
        (True, 0.0, 0),
        (False, 0.15, 1),
        (True, 0.15, 2),
    ]
    runs = []
    for flip_z, jitter, seed in specs:
        m_v, _ = guide_mesh(h, obstacle="iris", flip_z=flip_z, jitter=jitter, seed=seed)
        res_v = run_adapt_driven(
            m_v,
            f_hz,
            ports,
            theta=0.5,
            max_dofs=8000,
            tol=1e-12,
            max_passes=20,
            s_ref=s_ref,
        )
        runs.append(
            DrivenAdaptResult(
                mesh=None,
                solution=None,
                s=res_v.s,
                history=list(res_v.history),
                stop_reason=res_v.stop_reason,
                converged=res_v.converged,
            )
        )
        del res_v, m_v
        gc.collect()

    return {"specs": specs, "runs": runs, "s_ref": s_ref}


def _variant_noise_metrics(runs):
    """Compute K, n_k, d_k, c_k, phi_k, G, SE, and verdict across variant runs."""
    j_cnt = len(runs)
    k_min = min(len(r.history) for r in runs)
    s_seq = [
        [
            np.asarray(h["s_re"], dtype=float) + 1j * np.asarray(h["s_im"], dtype=float)
            for h in r.history[:k_min]
        ]
        for r in runs
    ]

    n_k = []
    for k in range(k_min):
        pair_diffs = [
            float(np.max(np.abs(s_seq[i][k] - s_seq[j][k])))
            for i in range(j_cnt)
            for j in range(i + 1, j_cnt)
        ]
        n_k.append(float(np.median(pair_diffs)))

    d_k = np.zeros((k_min - 1, j_cnt), dtype=float)
    c_k = np.zeros((k_min - 1, j_cnt, j_cnt), dtype=float)
    phi_k = []
    for k in range(k_min - 1):
        for j in range(j_cnt):
            d_k[k, j] = float(np.max(np.abs(s_seq[j][k + 1] - s_seq[j][k])))
            for i in range(j_cnt):
                if i != j:
                    c_k[k, i, j] = float(np.max(np.abs(s_seq[j][k + 1] - s_seq[i][k])))
        phi_k.append(float(n_k[k + 1] / np.median(d_k[k, :])))

    k_late_start = int(np.ceil((k_min - 1) / 2.0))
    late_steps = list(range(k_late_start, k_min - 1))
    g_j = np.zeros(j_cnt, dtype=float)
    for j in range(j_cnt):
        vals = [
            np.log(c_k[k, i, j] / d_k[k, j])
            for k in late_steps
            for i in range(j_cnt)
            if i != j
        ]
        g_j[j] = float(np.mean(vals))

    g_mean = float(np.mean(g_j))
    se = float(np.std(g_j, ddof=1) / np.sqrt(j_cnt))
    return {
        "K": k_min,
        "n_k": n_k,
        "d_k": d_k,
        "c_k": c_k,
        "phi_k": phi_k,
        "late_steps": late_steps,
        "g_j": g_j,
        "G": g_mean,
        "SE": se,
    }


@pytest.mark.slow
def test_n4_control_validity(variant_runs):
    """
    N4: Across the 4 unrelated start-mesh variants, scatter n_k >= control_scatter_min
    at every pass k and every variant's final err_ref is below its pass-0 err_ref.
    """
    scatter_min = _prereg()["control_scatter_min"]
    runs = variant_runs["runs"]
    metrics = _variant_noise_metrics(runs)
    n_k = metrics["n_k"]
    min_nk = float(min(n_k))

    err_drops = [
        (float(r.history[0]["err_ref"]), float(r.history[-1]["err_ref"])) for r in runs
    ]
    print(
        f"[N4] K={metrics['K']}, min(n_k)={min_nk:.4e} >= {scatter_min:.3e}, "
        f"n_k={[round(v, 6) for v in n_k]}, "
        f"err_ref(0->end)={[(round(e0, 4), round(ef, 4)) for e0, ef in err_drops]}"
    )
    for k, nk in enumerate(n_k):
        assert nk >= scatter_min, f"N4 pass {k}: n_k={nk:.3e} < {scatter_min:.3e}"
    for j, (e0, ef) in enumerate(err_drops):
        assert ef < e0, f"N4 variant {j}: final err_ref={ef:.4e} >= initial {e0:.4e}"


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason=(
        "N5 (H-N remeshing noise on 4 start-mesh variants to 8000 DOFs, K=4, "
        "late_steps=[2]): nested is not measurably quieter at bulk theta=0.5 "
        "increments on this control (G=+0.0017, SE=0.0671, G - 2.0*SE=-0.1325, "
        "verdict=UNRESOLVED, phi_k=[0.381, 0.200, 0.352])"
    ),
)
def test_n5_remeshing_noise_hypothesis(variant_runs):
    """
    N5: Test hypothesis H-N (P6) on late steps k >= ceil((K - 1) / 2):
    G = mean_j g_j, SE = std(g_j, ddof=1) / sqrt(J); SUPPORTED if
    G - noise_n_se * SE > 0.
    """
    n_se = _prereg()["noise_n_se"]
    metrics = _variant_noise_metrics(variant_runs["runs"])
    g_mean = metrics["G"]
    se = metrics["SE"]
    phi_k = metrics["phi_k"]

    if g_mean - n_se * se > 0.0:
        verdict = "SUPPORTED"
    elif g_mean + n_se * se < 0.0:
        verdict = "REFUTED"
    else:
        verdict = "UNRESOLVED"

    phi_str = ", ".join(f"{v:.3f}" for v in phi_k)
    msg = (
        f"[N5] K={metrics['K']}, late_steps={metrics['late_steps']}, "
        f"G={g_mean:+.4f}, SE={se:.4f}, G - {n_se}*SE={g_mean - n_se * se:+.4f}, "
        f"verdict={verdict}, phi_k=[{phi_str}]"
    )
    print(msg)
    assert verdict == "SUPPORTED", msg
