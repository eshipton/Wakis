# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
S-parameter-driven adaptive mesh refinement on 3D tetrahedral Whitney meshes.

Provides:
* Exact nested Whitney 1-form edge prolongation across longest-edge bisection
  passes (`prolong_edges`);
* Coefficient-weighted residual a-posteriori error indicator for port-driven
  frequency-domain solutions (`driven_residual_indicator`);
* Pass-to-pass scattering-matrix convergence criterion (`delta_s_converged`);
* Adaptive solve-estimate-mark-bisect loop (`adapt_driven`, `DrivenAdaptResult`).
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass

import numpy as np
from scipy.constants import c as C0
from scipy.constants import mu_0

from .adapt import (
    _LOC_F,
    _P1_TET_MASS,
    _P1_TRI_MASS,
    bisect,
    dorfler_mark,
    label_constraint_faces,
    whitney_fields,
)
from .estimate import estimate_memory
from .freqdomain import (
    DrivenSolution,
    WavePort,
    _duffy_tri_rule,
    _validate_lossless_materials,
    port_faces,
    solve_driven,
)
from .mesh import SimplexMesh

__all__ = [
    "DrivenAdaptResult",
    "adapt_driven",
    "delta_s_converged",
    "driven_residual_indicator",
    "prolong_edges",
]


def _whitney_fields_complex(
    mesh: SimplexMesh, e: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct cellwise linear field U and constant curl B for real or complex e."""
    e_arr = np.asarray(e)
    if np.iscomplexobj(e_arr):
        u_re, b_re = whitney_fields(mesh, np.real(e_arr))
        u_im, b_im = whitney_fields(mesh, np.imag(e_arr))
        return u_re + 1j * u_im, b_re + 1j * b_im
    return whitney_fields(mesh, e_arr)


def prolong_edges(
    mesh_coarse: SimplexMesh,
    mesh_fine: SimplexMesh,
    parent: np.ndarray,
    e_coarse: np.ndarray,
) -> np.ndarray:
    """
    Prolong coarse Whitney 1-form edge voltages onto a nested bisected mesh.

    For each fine edge ``e = (lo, hi)`` with midpoint ``m_e`` contained in a
    fine tetrahedron ``T_fine`` whose coarse parent is ``T_H = parent[T_fine]``,
    the coarse Whitney field ``u_H`` is affine inside ``T_H``, so its exact line
    integral along the fine edge is::

        e_fine[e] = (x_hi - x_lo) . u_H(m_e)

    Parameters
    ----------
    mesh_coarse : SimplexMesh
        Coarse 3D tetrahedral mesh.
    mesh_fine : SimplexMesh
        Refined 3D tetrahedral mesh obtained from `bisect`.
    parent : array_like of int, shape (mesh_fine.n_cells,)
        Coarse parent cell index for each cell of ``mesh_fine`` (`info["parent"]`).
    e_coarse : array_like, shape (mesh_coarse.n_edges,)
        Real or complex coarse edge voltages [V].

    Returns
    -------
    e_fine : ndarray, shape (mesh_fine.n_edges,)
        Prolonged fine edge voltages [V].
    """
    parent_arr = np.asarray(parent, dtype=np.int64).ravel()
    if parent_arr.shape != (mesh_fine.n_cells,):
        raise ValueError("parent must have shape (mesh_fine.n_cells,)")

    u_coarse, _ = _whitney_fields_complex(mesh_coarse, e_coarse)

    # Pick one fine cell containing each fine edge and map to its coarse parent cell
    e_to_fcell = np.empty(mesh_fine.n_edges, dtype=np.int64)
    f_cells_rep = np.repeat(np.arange(mesh_fine.n_cells, dtype=np.int64), 6)
    e_to_fcell[mesh_fine.cell_edges.ravel()] = f_cells_rep
    c_parent = parent_arr[e_to_fcell]

    # Barycentric coordinates of fine edge midpoints inside their coarse parent cells
    grad_coarse = mesh_coarse.barycentric_gradients()
    x0_coarse = mesh_coarse.nodes[mesh_coarse.cells[:, 0]]
    dx = mesh_fine.edge_midpoint - x0_coarse[c_parent]
    lam = np.einsum("ei,eki->ek", dx, grad_coarse[c_parent])
    lam[:, 0] += 1.0

    u_mid = np.einsum("ek,eki->ei", lam, u_coarse[c_parent])
    edge_vec = (
        mesh_fine.nodes[mesh_fine.edges[:, 1]] - mesh_fine.nodes[mesh_fine.edges[:, 0]]
    )
    return np.einsum("ei,ei->e", edge_vec, u_mid)


def _drv_element_term(
    h_T: np.ndarray,
    mu_T: np.ndarray,
    k0_sq: float,
    eps_T: np.ndarray,
    u_l2_T: np.ndarray,
) -> np.ndarray:
    """Element residual contribution h_T^2 * mu_T * ||k0^2 * eps_T * u_h||_T^2 [V^2/m]."""
    return (h_T**2) * mu_T * ((k0_sq * eps_T) ** 2) * u_l2_T


def _drv_face_weights(
    h_F: np.ndarray,
    mu_F: np.ndarray,
    k0_sq: float,
    eps_F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Face weights (h_F * mu_F, h_F * k0^2 / eps_F) for curl and normal residuals."""
    return h_F * mu_F, h_F * (k0_sq / eps_F)


class _IndicatorParts(dict):
    """
    Dictionary of ``{"element": ..., "interior": ..., "port": ...}`` arrays that
    also supports two-tuple unpacking ``eta2, parts = ...``.
    """

    def __init__(
        self,
        total: np.ndarray,
        element: np.ndarray,
        interior: np.ndarray,
        port: np.ndarray,
    ) -> None:
        super().__init__(element=element, interior=interior, port=port)
        self.total = total

    def __iter__(self):
        yield self.total
        yield {
            "element": self["element"],
            "interior": self["interior"],
            "port": self["port"],
        }


def _drv_port_residual(
    n_cross_h: np.ndarray,
    i_net_a: complex,
    e_t_q: np.ndarray,
    omega: float,
) -> np.ndarray:
    """Tangential magnetic residual n x (mu^-1 B) + j omega mu_0 I_q e_t,q on port q."""
    return n_cross_h + 1j * omega * mu_0 * i_net_a * e_t_q


def driven_residual_indicator(
    mesh: SimplexMesh,
    sol: DrivenSolution,
    p: int,
    materials: dict | None = None,
    return_parts: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """
    Residual a-posteriori error indicator for port excitation ``p``.

    Evaluates per tetrahedron ``T`` for the unit-incident-power-wave solution
    ``u_h`` (``a_p = 1`` sqrt(W)), ``B_T = curl u_h``, and net modal current
    ``I_q = I_s,q - Y_q V_q``::

        eta_T^2 = h_T^2 mu_T || k0^2 eps_T u_h ||_T^2
                + sum_{F in dT, int} 1/2 h_F [ mu_F ||[n x mu^-1 B]||_F^2
                                             + (k0^2 / eps_F) ||[eps u_h . n]||_F^2 ]
                + sum_{F in dT, port q} h_F [ mu_T ||n x mu_T^-1 B_T + j omega mu_0 I_q e_t,q||_F^2
                                            + (k0^2 / eps_T) ||eps_T u_h . n||_F^2 ]

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    sol : DrivenSolution
        Driven frequency-domain solution on ``mesh``.
    p : int
        Port excitation index (``0 <= p < len(sol.ports)``).
    materials : dict, optional
        Material mapping ``{tag: [eps_r, mu_r]}``.
    return_parts : bool, optional
        If True, return a dict ``{"element": ..., "interior": ..., "port": ...}``
        of per-cell arrays [V^2/m]; otherwise return their sum ``eta2`` (n_cells,).

    Returns
    -------
    eta2 : ndarray of float, shape (n_cells,) or dict of ndarray
        Per-cell squared error indicator [V^2/m], or dictionary of parts when
        ``return_parts=True``.
    """
    p_idx = int(p)
    if p_idx < 0 or p_idx >= sol.e.shape[1]:
        raise ValueError(f"Excitation index p={p_idx} out of range")

    eps_r, mu_r = _validate_lossless_materials(mesh, materials)
    omega = 2.0 * np.pi * float(sol.f_hz)
    k0 = omega / C0
    k0_sq = float(k0**2)

    e_p = sol.e[:, p_idx]
    u_vert, b_cell = _whitney_fields_complex(mesh, e_p)
    u_l2_t = mesh.cell_volume * np.real(
        np.einsum("nik,ij,njk->n", u_vert, _P1_TET_MASS, np.conj(u_vert))
    )

    h_t = mesh.edge_length[mesh.cell_edges].max(axis=1)
    h_f = mesh.edge_length[mesh.face_edges].max(axis=1)

    elem_part = np.asarray(
        _drv_element_term(h_t, mu_r, k0_sq, eps_r, u_l2_t), dtype=float
    )
    int_part = np.zeros(mesh.n_cells, dtype=float)
    port_part = np.zeros(mesh.n_cells, dtype=float)

    # Sort cell-face incidences to pair interior faces and locate boundary faces
    nc = mesh.n_cells
    nf = mesh.n_faces
    f_all = mesh.cell_faces.ravel()
    c_all = np.repeat(np.arange(nc, dtype=np.int64), 4)
    k_all = np.tile(np.arange(4, dtype=np.int64), nc)
    order = np.argsort(f_all, kind="stable")
    f_sorted = f_all[order]
    c_sorted = c_all[order]
    k_sorted = k_all[order]
    counts = np.bincount(f_all, minlength=nf)

    # Interior faces (valence 2)
    m2 = counts[f_sorted] == 2
    if np.any(m2):
        f_int = f_sorted[m2][0::2]
        c0 = c_sorted[m2][0::2]
        k0_loc = k_sorted[m2][0::2]
        c1 = c_sorted[m2][1::2]
        k1_loc = k_sorted[m2][1::2]

        n_f = mesh.face_normal[f_int]
        a_f = mesh.face_area[f_int]

        h0 = b_cell[c0] / mu_r[c0, None]
        h1 = b_cell[c1] / mu_r[c1, None]
        jmp_h_tan = np.cross(n_f, h0 - h1)
        curl_jump_sq = a_f * np.real(
            np.einsum("fi,fi->f", jmp_h_tan, np.conj(jmp_h_tan))
        )

        lv0 = _LOC_F[k0_loc]
        gv0 = mesh.cells[c0[:, None], lv0]
        lv0_sorted = np.take_along_axis(lv0, np.argsort(gv0, axis=1), axis=1)

        lv1 = _LOC_F[k1_loc]
        gv1 = mesh.cells[c1[:, None], lv1]
        lv1_sorted = np.take_along_axis(lv1, np.argsort(gv1, axis=1), axis=1)

        u0 = u_vert[c0[:, None], lv0_sorted]
        u1 = u_vert[c1[:, None], lv1_sorted]
        dn0 = eps_r[c0, None] * np.einsum("fvi,fi->fv", u0, n_f)
        dn1 = eps_r[c1, None] * np.einsum("fvi,fi->fv", u1, n_f)
        jmp_dn = dn0 - dn1
        div_jump_sq = a_f * np.real(
            np.einsum("fi,ij,fj->f", jmp_dn, _P1_TRI_MASS, np.conj(jmp_dn))
        )

        mu_f = 0.5 * (mu_r[c0] + mu_r[c1])
        eps_f = 0.5 * (eps_r[c0] + eps_r[c1])
        w_curl, w_div = _drv_face_weights(h_f[f_int], mu_f, k0_sq, eps_f)
        contrib = 0.5 * (w_curl * curl_jump_sq + w_div * div_jump_sq)
        np.add.at(int_part, c0, contrib)
        np.add.at(int_part, c1, contrib)

    # Port boundary faces (4x4 Duffy-collapsed Gauss-Legendre rule)
    f_to_cell = np.empty(nf, dtype=np.int64)
    f_to_kloc = np.empty(nf, dtype=np.int64)
    f_to_cell[f_all] = c_all
    f_to_kloc[f_all] = k_all
    bary_tri, qw = _duffy_tri_rule(4)

    for q_idx, (faces_q, port_q) in enumerate(zip(sol.faces, sol.ports)):
        f_q = np.asarray(faces_q, dtype=np.int64).ravel()
        if f_q.size == 0:
            continue
        c_q = f_to_cell[f_q]
        k_q = f_to_kloc[f_q]
        a_q = mesh.face_area[f_q]

        # Outward unit normal of owning cell c_q on boundary face f_q
        fc = mesh.nodes[mesh.faces[f_q]].mean(axis=1)
        cc = mesh.nodes[mesh.cells[c_q]].mean(axis=1)
        fn_sorted = mesh.face_normal[f_q]
        out_sgn = np.where(np.einsum("fi,fi->f", fn_sorted, fc - cc) >= 0.0, 1.0, -1.0)
        n_out = out_sgn[:, None] * fn_sorted

        lv_q = _LOC_F[k_q]
        x_tri = mesh.nodes[mesh.cells[c_q[:, None], lv_q]]
        pts_q = np.einsum("qa,fai->fqi", bary_tri, x_tri)
        et_q = np.asarray(port_q.e_t(pts_q.reshape(-1, 3)), dtype=float).reshape(
            len(f_q), len(qw), 3
        )

        h_cell = b_cell[c_q] / mu_r[c_q, None]
        n_cross_h = np.cross(n_out, h_cell)[:, None, :]
        i_net_q = complex(sol.i_net[q_idx, p_idx])
        res_tan = _drv_port_residual(n_cross_h, i_net_q, et_q, omega)
        tan_sq = a_q * (
            np.real(np.einsum("fqi,fqi->fq", res_tan, np.conj(res_tan))) @ qw
        )

        u_tri = u_vert[c_q[:, None], lv_q]
        u_q = np.einsum("qa,fai->fqi", bary_tri, u_tri)
        dn_q = eps_r[c_q, None] * np.einsum("fqi,fi->fq", u_q, n_out)
        norm_sq = a_q * (np.real(dn_q * np.conj(dn_q)) @ qw)

        w_port_tan, w_port_norm = _drv_face_weights(
            h_f[f_q], mu_r[c_q], k0_sq, eps_r[c_q]
        )
        port_contrib = w_port_tan * tan_sq + w_port_norm * norm_sq
        np.add.at(port_part, c_q, port_contrib)

    total = elem_part + int_part + port_part
    if return_parts:
        return _IndicatorParts(total, elem_part, int_part, port_part)
    return total


def delta_s_converged(
    values: list[float] | np.ndarray,
    tol: float,
    min_passes: int = 2,
    min_converged_passes: int = 2,
) -> bool:
    """
    Check pass-to-pass S-matrix convergence over consecutive adaptive passes.

    Returns True at pass ``k`` (where ``len(values) == k + 1``) when
    ``k + 1 >= min_passes`` and the last ``min_converged_passes`` entries of
    ``values`` are all finite and strictly below ``tol``.

    Parameters
    ----------
    values : sequence of float
        Recorded convergence metric values from pass ``0`` through pass ``k``.
    tol : float
        Convergence threshold (dimensionless).
    min_passes : int, optional
        Minimum number of passes ``k + 1`` before convergence can be declared
        (default 2).
    min_converged_passes : int, optional
        Number of consecutive trailing passes that must be ``< tol``
        (default 2).

    Returns
    -------
    bool
    """
    tol_f = float(tol)
    min_p = int(min_passes)
    min_c = int(min_converged_passes)
    if tol_f <= 0.0:
        raise ValueError("tol must be positive")
    if min_p < 1 or min_c < 1:
        raise ValueError("min_passes and min_converged_passes must be >= 1")
    vals = np.asarray(values, dtype=float).ravel()
    if len(vals) < min_p or len(vals) < min_c:
        return False
    tail = vals[-min_c:]
    return bool(np.all(np.isfinite(tail) & (tail >= 0.0) & (tail < tol_f)))


def _count_driven_free_edges(mesh: SimplexMesh, ports: list[WavePort]) -> int:
    """Count free edge degrees of freedom on ``mesh`` for ``ports``."""
    is_port_face = np.zeros(mesh.n_faces, dtype=bool)
    for p in ports:
        is_port_face[port_faces(mesh, p)] = True
    bf = mesh.boundary_faces
    pec_faces = bf[~is_port_face[bf]]
    fixed = np.zeros(mesh.n_edges, dtype=bool)
    if pec_faces.size > 0:
        fixed[mesh.face_edges[pec_faces].ravel()] = True
    return int(np.sum(~fixed))


@dataclass
class DrivenAdaptResult:
    """
    Result of an S-parameter-driven adaptive mesh refinement run (`adapt_driven`).

    Attributes
    ----------
    mesh : SimplexMesh
        Final solved tetrahedral mesh.
    solution : DrivenSolution
        Final `DrivenSolution` on ``mesh``.
    s : ndarray of complex, shape (P, P)
        Final scattering matrix.
    history : list of dict
        Per-pass diagnostics, S-parameters, error indicators, and timings.
    stop_reason : {"converged", "max_passes", "max_dofs", "memory", "nothing_marked"}
        Criterion that terminated the loop.
    converged : bool
        True if ``stop_reason == "converged"``.
    """

    mesh: SimplexMesh
    solution: DrivenSolution
    s: np.ndarray
    history: list[dict]
    stop_reason: str
    converged: bool


def adapt_driven(
    mesh: SimplexMesh,
    f_hz: float,
    ports: list[WavePort] | tuple[WavePort, ...],
    materials: dict | None = None,
    tol: float = 0.02,
    min_passes: int = 2,
    min_converged_passes: int = 2,
    max_passes: int = 15,
    max_dofs: int | None = None,
    max_memory_bytes: float | None = None,
    criterion: str = "delta_s",
    rate: float = 2.0 / 3.0,
    theta: float = 0.5,
    marking: str | callable = "dorfler",
    face_patch: np.ndarray | None = None,
    project: callable | None = None,
    s_ref: np.ndarray | None = None,
    callback: callable | None = None,
    verbose: bool = False,
) -> DrivenAdaptResult:
    """
    Adaptive tetrahedral refinement loop for a single-frequency port-driven problem.

    At each pass ``k``, solves all port excitations with `solve_driven`,
    evaluates `driven_residual_indicator` for every port, checks stopping
    criteria in the order ``"converged"``, ``"max_passes"``, ``"max_dofs"``,
    ``"memory"``, ``"nothing_marked"``, marks tetrahedra on
    ``sum_p eta_{p,T}^2``, and refines via `bisect`.

    Parameters
    ----------
    mesh : SimplexMesh
        Initial 3D tetrahedral mesh.
    f_hz : float
        Operating frequency [Hz].
    ports : sequence of WavePort
        Modal waveguide ports.
    materials : dict, optional
        Material mapping ``{tag: [eps_r, mu_r]}``.
    tol : float, optional
        Stopping tolerance on ``delta_s`` or ``err_extrap`` (default 0.02).
    min_passes : int, optional
        Minimum number of solve passes before stopping on ``tol`` (default 2).
    min_converged_passes : int, optional
        Number of consecutive passes below ``tol`` required to converge
        (default 2).
    max_passes : int, optional
        Maximum number of solve passes (default 15).
    max_dofs : int, optional
        Stop when ``n_dofs >= max_dofs`` or when the next refined mesh would
        exceed ``max_dofs``.
    max_memory_bytes : float, optional
        Stop when ``2 * estimate_memory(mesh, eigen=True)`` exceeds this budget
        [bytes].
    criterion : {"delta_s", "extrapolated"}, optional
        Quantity compared against ``tol`` by `delta_s_converged`
        (default ``"delta_s"``).
    rate : float, optional
        Asymptotic DOF convergence exponent ``p`` for ``err_extrap``
        (default ``2/3``).
    theta : float, optional
        Dörfler bulk marking parameter in ``(0, 1]`` (default 0.5).
    marking : {"dorfler", "uniform"} or callable, optional
        Marking strategy: ``"dorfler"`` (`dorfler_mark`), ``"uniform"`` (all
        cells), or ``marking(mesh, eta2_total, it) -> indices``.
    face_patch : ndarray of int, optional
        Constraint-face patch labels (default from `label_constraint_faces`).
    project : callable, optional
        Boundary/interface node projector forwarded to `bisect`.
    s_ref : ndarray of complex, optional
        Reference S-matrix for recording ``err_ref = max |S_k - s_ref|``.
    callback : callable, optional
        ``callback(it, mesh, sol, record, info)`` invoked after each pass, with
        ``info`` the `bisect` info dictionary that produced ``mesh`` (``None``
        at pass 0).
    verbose : bool, optional
        If True, print per-pass progress to stdout.

    Returns
    -------
    DrivenAdaptResult
    """
    if criterion not in ("delta_s", "extrapolated"):
        raise ValueError("criterion must be 'delta_s' or 'extrapolated'")
    if not (marking in ("dorfler", "uniform") or callable(marking)):
        raise ValueError("marking must be 'dorfler', 'uniform', or a callable")
    max_p = int(max_passes)
    if max_p <= 0:
        raise ValueError("max_passes must be positive")
    rate_f = float(rate)
    if rate_f <= 0.0:
        raise ValueError("rate must be positive")
    tol_f = float(tol)
    if tol_f <= 0.0:
        raise ValueError("tol must be positive")

    ports_list = list(ports)
    s_ref_arr = np.asarray(s_ref, dtype=complex) if s_ref is not None else None

    cur_mesh = mesh
    cur_fp = (
        label_constraint_faces(cur_mesh)
        if face_patch is None
        else np.asarray(face_patch, dtype=np.int64).copy()
    )
    last_info = None
    last_mesh = cur_mesh
    last_sol: DrivenSolution | None = None

    prev_s: np.ndarray | None = None
    prev_dofs: int | None = None
    crit_values: list[float] = []
    history: list[dict] = []
    stop_reason = "max_passes"
    converged = False

    for it in range(max_p):
        mem_est_bytes = 2.0 * float(estimate_memory(cur_mesh, eigen=True))
        if (
            (cur_mesh.n_cells > 20000 or max_memory_bytes is not None)
            and max_memory_bytes is not None
            and mem_est_bytes > float(max_memory_bytes)
        ):
            print(
                f"[adapt_driven] stopping before pass {it}: estimated memory "
                f"{mem_est_bytes / 1e9:.2f} GB exceeds budget "
                f"{float(max_memory_bytes) / 1e9:.2f} GB"
            )
            stop_reason = "memory"
            break

        t_iter0 = time.perf_counter()
        min_rr = float(cur_mesh.quality().min())
        h_min_m = float(cur_mesh.edge_length.min())
        h_max_m = float(cur_mesh.edge_length.max())

        if cur_mesh.n_cells > 8000:
            last_sol = None
            gc.collect()

        sol = solve_driven(cur_mesh, f_hz, ports_list, materials=materials)
        t_assemble_s = float(sol.timings["t_assemble_s"])
        t_factor_s = float(sol.timings["t_factor_s"])
        t_solve_s = float(sol.timings["t_solve_s"])
        n_dofs = int(sol.n_dofs)
        s_cur = sol.s

        t0 = time.perf_counter()
        eta2_ports = [
            driven_residual_indicator(cur_mesh, sol, p_i, materials=materials)
            for p_i in range(len(ports_list))
        ]
        eta2_v2_per_m = [float(np.sum(arr)) for arr in eta2_ports]
        eta2_total = np.sum(eta2_ports, axis=0)
        t_estimate_s = float(time.perf_counter() - t0)

        if prev_s is None or prev_dofs is None:
            delta_s = float("nan")
            err_extrap = float("nan")
            growth = float("nan")
        else:
            delta_s = float(np.max(np.abs(s_cur - prev_s)))
            growth = float(n_dofs / prev_dofs)
            if n_dofs <= prev_dofs:
                err_extrap = float("inf")
            else:
                r_k = (prev_dofs / n_dofs) ** rate_f
                err_extrap = float(delta_s * r_k / (1.0 - r_k))

        crit_val = delta_s if criterion == "delta_s" else err_extrap
        crit_values.append(crit_val)

        power_defect = float(np.max(np.abs(1.0 - np.sum(np.abs(s_cur) ** 2, axis=0))))
        reciprocity_defect = float(np.max(np.abs(s_cur - s_cur.T)))

        last_mesh = cur_mesh
        last_sol = sol

        # Stop checks in §3.5 order: "converged", "max_passes", "max_dofs"
        is_conv = delta_s_converged(
            crit_values,
            tol_f,
            min_passes=min_passes,
            min_converged_passes=min_converged_passes,
        )
        at_max_passes = (it + 1) >= max_p
        at_max_dofs = max_dofs is not None and n_dofs >= int(max_dofs)

        if is_conv or at_max_passes or at_max_dofs:
            rec = {
                "n_cells": int(cur_mesh.n_cells),
                "n_dofs": int(n_dofs),
                "s_re": np.real(s_cur).tolist(),
                "s_im": np.imag(s_cur).tolist(),
                "delta_s": float(delta_s),
                "err_extrap": float(err_extrap),
                "growth": float(growth),
                "eta2_v2_per_m": eta2_v2_per_m,
                "power_defect": float(power_defect),
                "reciprocity_defect": float(reciprocity_defect),
                "n_marked": 0,
                "n_bisections": 0,
                "closure_rounds": 0,
                "min_radius_ratio": float(min_rr),
                "h_min_m": float(h_min_m),
                "h_max_m": float(h_max_m),
                "mem_est_bytes": float(mem_est_bytes),
                "t_assemble_s": float(t_assemble_s),
                "t_factor_s": float(t_factor_s),
                "t_solve_s": float(t_solve_s),
                "t_estimate_s": float(t_estimate_s),
                "t_mark_s": 0.0,
                "t_refine_s": 0.0,
                "t_total_s": float(time.perf_counter() - t_iter0),
            }
            if s_ref_arr is not None:
                rec["err_ref"] = float(np.max(np.abs(s_cur - s_ref_arr)))
            history.append(rec)
            if callback is not None:
                callback(it, cur_mesh, sol, rec, last_info)
            if is_conv:
                stop_reason = "converged"
                converged = True
            elif at_max_passes:
                stop_reason = "max_passes"
            else:
                stop_reason = "max_dofs"
            if verbose:
                print(
                    f"[adapt_driven] pass={it} cells={cur_mesh.n_cells} dofs={n_dofs} "
                    f"delta_s={delta_s:.4e} stop={stop_reason}"
                )
            break

        # Mark cells
        t0 = time.perf_counter()
        if marking == "dorfler":
            marked = dorfler_mark(eta2_total, theta=theta)
        elif marking == "uniform":
            marked = np.arange(cur_mesh.n_cells, dtype=np.int64)
        else:
            marked = np.asarray(
                marking(cur_mesh, eta2_total, it), dtype=np.int64
            ).ravel()
        t_mark_s = float(time.perf_counter() - t0)
        n_marked = len(marked)

        if n_marked == 0:
            rec = {
                "n_cells": int(cur_mesh.n_cells),
                "n_dofs": int(n_dofs),
                "s_re": np.real(s_cur).tolist(),
                "s_im": np.imag(s_cur).tolist(),
                "delta_s": float(delta_s),
                "err_extrap": float(err_extrap),
                "growth": float(growth),
                "eta2_v2_per_m": eta2_v2_per_m,
                "power_defect": float(power_defect),
                "reciprocity_defect": float(reciprocity_defect),
                "n_marked": 0,
                "n_bisections": 0,
                "closure_rounds": 0,
                "min_radius_ratio": float(min_rr),
                "h_min_m": float(h_min_m),
                "h_max_m": float(h_max_m),
                "mem_est_bytes": float(mem_est_bytes),
                "t_assemble_s": float(t_assemble_s),
                "t_factor_s": float(t_factor_s),
                "t_solve_s": float(t_solve_s),
                "t_estimate_s": float(t_estimate_s),
                "t_mark_s": float(t_mark_s),
                "t_refine_s": 0.0,
                "t_total_s": float(time.perf_counter() - t_iter0),
            }
            if s_ref_arr is not None:
                rec["err_ref"] = float(np.max(np.abs(s_cur - s_ref_arr)))
            history.append(rec)
            if callback is not None:
                callback(it, cur_mesh, sol, rec, last_info)
            stop_reason = "nothing_marked"
            break

        t0 = time.perf_counter()
        next_mesh, next_info = bisect(
            cur_mesh, marked, face_patch=cur_fp, project=project
        )
        t_refine_s = float(time.perf_counter() - t0)
        n_bisections = int(next_info["n_bisections"])
        closure_rounds = int(next_info["rounds"])

        rec = {
            "n_cells": int(cur_mesh.n_cells),
            "n_dofs": int(n_dofs),
            "s_re": np.real(s_cur).tolist(),
            "s_im": np.imag(s_cur).tolist(),
            "delta_s": float(delta_s),
            "err_extrap": float(err_extrap),
            "growth": float(growth),
            "eta2_v2_per_m": eta2_v2_per_m,
            "power_defect": float(power_defect),
            "reciprocity_defect": float(reciprocity_defect),
            "n_marked": int(n_marked),
            "n_bisections": int(n_bisections),
            "closure_rounds": int(closure_rounds),
            "min_radius_ratio": float(min_rr),
            "h_min_m": float(h_min_m),
            "h_max_m": float(h_max_m),
            "mem_est_bytes": float(mem_est_bytes),
            "t_assemble_s": float(t_assemble_s),
            "t_factor_s": float(t_factor_s),
            "t_solve_s": float(t_solve_s),
            "t_estimate_s": float(t_estimate_s),
            "t_mark_s": float(t_mark_s),
            "t_refine_s": float(t_refine_s),
            "t_total_s": float(time.perf_counter() - t_iter0),
        }
        if s_ref_arr is not None:
            rec["err_ref"] = float(np.max(np.abs(s_cur - s_ref_arr)))
        history.append(rec)
        if callback is not None:
            callback(it, cur_mesh, sol, rec, last_info)
        if verbose:
            print(
                f"[adapt_driven] pass={it} cells={cur_mesh.n_cells} dofs={n_dofs} "
                f"delta_s={delta_s:.4e} marked={n_marked} bisect={n_bisections} "
                f"t={rec['t_total_s']:.2f}s"
            )

        # Post-bisect checks: "max_dofs", "memory", "nothing_marked"
        if max_dofs is not None:
            next_dofs = _count_driven_free_edges(next_mesh, ports_list)
            if next_dofs > int(max_dofs):
                if verbose:
                    print(
                        f"[adapt_driven] stopping after pass {it}: next_dofs={next_dofs} "
                        f"> max_dofs={int(max_dofs)}"
                    )
                stop_reason = "max_dofs"
                break

        if next_mesh.n_cells > 20000 or max_memory_bytes is not None:
            next_mem = 2.0 * float(estimate_memory(next_mesh, eigen=True))
            if max_memory_bytes is not None and next_mem > float(max_memory_bytes):
                print(
                    f"[adapt_driven] stopping after pass {it}: next estimated memory "
                    f"{next_mem / 1e9:.2f} GB exceeds budget "
                    f"{float(max_memory_bytes) / 1e9:.2f} GB"
                )
                stop_reason = "memory"
                break

        if n_bisections == 0:
            stop_reason = "nothing_marked"
            break

        prev_s = s_cur
        prev_dofs = n_dofs
        cur_mesh = next_mesh
        cur_fp = next_info["face_patch"]
        last_info = next_info

    if last_sol is None:
        last_sol = solve_driven(last_mesh, f_hz, ports_list, materials=materials)

    return DrivenAdaptResult(
        mesh=last_mesh,
        solution=last_sol,
        s=last_sol.s,
        history=history,
        stop_reason=stop_reason,
        converged=converged,
    )
