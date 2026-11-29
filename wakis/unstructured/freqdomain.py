# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Single-frequency driven solver on 3D tetrahedral Whitney-Hodge meshes.

Assembles the lowest-order Nédélec / Whitney-form curl-curl system with rank-one
modal waveguide ports (`WavePort`, `rect_te10_port`), solves for all port
excitations with a single sparse complex LU factorization (`driven_system`,
`solve_driven`), and extracts the multi-port scattering matrix via
`wakis.unstructured.ports3d.s_matrix`. Also provides the structured WR-90
waveguide mesh generator (`guide_mesh`) with iris/slab obstacles, z-flipped Kuhn
diagonals, and constraint-preserving interior node jitter.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.polynomial.legendre import leggauss
from scipy.constants import c as C0
from scipy.constants import mu_0
from scipy.sparse.linalg import splu

from ._core import cell_materials
from .adapt import _LOC_E, _LOC_F, _local_edge_signs, kuhn_mesh
from .improve import constraint_faces
from .mesh import SimplexMesh
from .ports3d import s_matrix
from .solver3d import whitney_mass_matrices

__all__ = [
    "DrivenSolution",
    "WavePort",
    "driven_system",
    "guide_mesh",
    "port_faces",
    "port_weights",
    "rect_te10_port",
    "solve_driven",
]


def _te_admittance(beta: float, omega: float, mu_r: float) -> float:
    """TE modal wave admittance Y = beta / (omega mu_0 mu_r) [S]."""
    return float(beta / (omega * mu_0 * mu_r))


def _drv_system(
    K: sp.spmatrix,
    M1: sp.spmatrix,
    wyw: sp.spmatrix,
    omega: float,
) -> sp.spmatrix:
    """Frequency-domain operator A = K - omega^2 M1 + j omega W diag(Y) W^T."""
    return K - (omega**2) * M1 + 1j * omega * wyw


@dataclass
class WavePort:
    """
    Single-mode planar waveguide port with analytic transverse mode profile.

    Parameters
    ----------
    name : str
        Port identifier.
    point_m : array_like, shape (3,)
        A point on the port plane [m].
    normal : array_like, shape (3,)
        Outward unit normal vector of the port plane (dimensionless).
    e_t : callable
        ``e_t(points (n, 3) [m]) -> (n, 3) [1/m]`` returning the real,
        tangential, L2-orthonormal electric mode profile on the port plane.
    beta_per_m : callable
        ``beta_per_m(f_hz) -> float or complex`` returning the modal phase
        constant [1/m] at ``f_hz`` [Hz].
    mu_r : float, optional
        Relative permeability on the port plane (default 1.0).
    """

    name: str
    point_m: np.ndarray
    normal: np.ndarray
    e_t: Callable[[np.ndarray], np.ndarray]
    beta_per_m: Callable[[float], float | complex]
    mu_r: float = 1.0

    def __post_init__(self) -> None:
        self.point_m = np.asarray(self.point_m, dtype=float).reshape(3)
        n = np.asarray(self.normal, dtype=float).reshape(3)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 0.0:
            raise ValueError("WavePort normal must be non-zero")
        self.normal = n / n_norm
        self.mu_r = float(self.mu_r)
        if self.mu_r <= 0.0:
            raise ValueError("WavePort mu_r must be positive")

    def admittance_s(self, f_hz: float) -> float:
        """
        Real positive TE modal admittance ``Y_p = beta / (omega mu_0 mu_r)`` [S].

        Raises `ValueError` if the mode is evanescent or cutoff at ``f_hz``.
        """
        f = float(f_hz)
        if f <= 0.0:
            raise ValueError("f_hz must be positive")
        omega = 2.0 * np.pi * f
        beta_val = self.beta_per_m(f)
        if np.iscomplexobj(beta_val):
            if abs(float(np.imag(beta_val))) > 0.0:
                raise ValueError(
                    f"Port {self.name!r} mode is not propagating at f={f} Hz"
                )
            beta = float(np.real(beta_val))
        else:
            beta = float(beta_val)
        if not np.isfinite(beta) or beta <= 0.0:
            raise ValueError(
                f"Port {self.name!r} mode is not propagating at f={f} Hz (beta={beta})"
            )
        y = float(_te_admittance(beta, omega, self.mu_r))
        if not np.isfinite(y) or y <= 0.0:
            raise ValueError(
                f"Port {self.name!r} admittance must be positive real, got {y}"
            )
        return y


def rect_te10_port(
    name: str,
    origin_m: np.ndarray | tuple[float, float, float],
    a_vec_m: np.ndarray | tuple[float, float, float],
    b_vec_m: np.ndarray | tuple[float, float, float],
    eps_r: float = 1.0,
    mu_r: float = 1.0,
) -> WavePort:
    """
    Construct a `WavePort` for the fundamental TE10 mode of a rectangular guide.

    The port lies in the plane through ``origin_m`` spanned by the orthogonal
    broad-wall vector ``a_vec_m`` (length ``a`` [m]) and narrow-wall vector
    ``b_vec_m`` (length ``b`` [m]), with ``e_t`` polarized along ``b_vec_m``::

        e_t(x) = sqrt(2 / (a b)) sin(pi ((x - origin) . a_hat) / a) b_hat
        beta(f) = sqrt(eps_r mu_r (2 pi f / c0)^2 - (pi / a)^2)

    Parameters
    ----------
    name : str
        Port identifier.
    origin_m : array_like, shape (3,)
        Corner origin of the rectangular port cross-section [m].
    a_vec_m : array_like, shape (3,)
        Broad-wall edge vector of length ``a`` [m].
    b_vec_m : array_like, shape (3,)
        Narrow-wall edge vector of length ``b`` [m] (electric polarization axis).
    eps_r : float, optional
        Relative permittivity at the port plane (default 1.0).
    mu_r : float, optional
        Relative permeability at the port plane (default 1.0).

    Returns
    -------
    WavePort
    """
    o = np.asarray(origin_m, dtype=float).reshape(3)
    a_vec = np.asarray(a_vec_m, dtype=float).reshape(3)
    b_vec = np.asarray(b_vec_m, dtype=float).reshape(3)
    a = float(np.linalg.norm(a_vec))
    b = float(np.linalg.norm(b_vec))
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a_vec_m and b_vec_m must have positive lengths")
    if abs(float(np.dot(a_vec, b_vec))) > 1e-10 * a * b:
        raise ValueError("a_vec_m and b_vec_m must be orthogonal")
    eps_val = float(eps_r)
    mu_val = float(mu_r)
    if eps_val <= 0.0 or mu_val <= 0.0:
        raise ValueError("eps_r and mu_r must be positive")

    a_hat = a_vec / a
    b_hat = b_vec / b
    n_vec = np.cross(a_hat, b_hat)
    n_hat = n_vec / float(np.linalg.norm(n_vec))
    norm_factor = float(np.sqrt(2.0 / (a * b)))
    kc = float(np.pi / a)

    def e_t(points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        x_loc = (pts - o[None, :]) @ a_hat
        amp = norm_factor * np.sin(kc * x_loc)
        return amp[:, None] * b_hat[None, :]

    def beta_per_m(f_hz: float) -> float | complex:
        k0 = 2.0 * np.pi * float(f_hz) / C0
        k_sq = eps_val * mu_val * (k0**2) - kc**2
        if k_sq <= 0.0:
            return 1j * float(np.sqrt(-k_sq))
        return float(np.sqrt(k_sq))

    return WavePort(
        name=str(name),
        point_m=o,
        normal=n_hat,
        e_t=e_t,
        beta_per_m=beta_per_m,
        mu_r=mu_val,
    )


def port_faces(mesh: SimplexMesh, port: WavePort, tol: float = 1e-9) -> np.ndarray:
    """
    Boundary face indices of ``mesh`` lying on the plane of ``port``.

    Selects boundary faces whose three vertices all lie within
    ``tol * mesh_extent`` of the plane through ``port.point_m`` with normal
    ``port.normal``.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    port : WavePort
        Planar waveguide port definition.
    tol : float, optional
        Relative coplanarity tolerance (default 1e-9).

    Returns
    -------
    ndarray of int
        Indices into ``mesh.faces``.
    """
    if mesh.dim != 3:
        raise ValueError("port_faces requires a 3D tetrahedral mesh")
    bf = mesh.boundary_faces
    if bf.size == 0:
        raise ValueError(f"Mesh has no boundary faces for port {port.name!r}")
    p0 = np.asarray(port.point_m, dtype=float).reshape(1, 1, 3)
    n_hat = np.asarray(port.normal, dtype=float).reshape(3)
    n_hat = n_hat / float(np.linalg.norm(n_hat))
    extent = float(np.max(np.ptp(mesh.nodes, axis=0)))
    tri_pts = mesh.nodes[mesh.faces[bf]]
    dist = np.abs(np.einsum("fvi,i->fv", tri_pts - p0, n_hat))
    on_plane = np.all(dist <= float(tol) * extent, axis=1)
    par = np.abs(mesh.face_normal[bf] @ n_hat) >= 1.0 - 1e-6
    sel = bf[on_plane & par]
    if sel.size == 0:
        raise ValueError(f"No boundary faces found on port {port.name!r}")
    return sel.astype(np.int64)


def _duffy_tri_rule(n_1d: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """
    Duffy-collapsed n_1d x n_1d Gauss-Legendre rule on the reference triangle.

    Returns ``(bary (n_q, 3), weights (n_q,))`` with ``sum(weights) == 1``.
    """
    xi, wi = leggauss(int(n_1d))
    t = 0.5 * (xi + 1.0)
    wt = 0.5 * wi
    t1, t2 = np.meshgrid(t, t, indexing="ij")
    w1, w2 = np.meshgrid(wt, wt, indexing="ij")
    t1_r, t2_r = t1.ravel(), t2.ravel()
    l1 = t1_r
    l2 = (1.0 - t1_r) * t2_r
    l0 = 1.0 - l1 - l2
    bary = np.column_stack([l0, l1, l2])
    weights = 2.0 * (w1 * w2).ravel() * (1.0 - t1_r)
    return bary, weights


def port_weights(
    mesh: SimplexMesh,
    faces: np.ndarray,
    e_t: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """
    Assemble modal port weight vector ``w[e] = int_Gamma e_t . W_e dS`` (dimensionless).

    Integrates over every triangle in ``faces`` using a 4x4 Duffy-collapsed
    Gauss-Legendre rule with the Whitney 1-forms
    ``W_e = s_e (lambda_a grad lambda_b - lambda_b grad lambda_a)`` of the
    tetrahedron that owns each boundary face.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    faces : array_like of int
        Boundary face indices belonging to the port.
    e_t : callable
        ``e_t(points (n, 3) [m]) -> (n, 3) [1/m]`` transverse mode function.

    Returns
    -------
    w : ndarray of float, shape (n_edges,)
        Modal overlap weights for all mesh edges (dimensionless).
    """
    faces_arr = np.asarray(faces, dtype=np.int64).ravel()
    if faces_arr.size == 0:
        return np.zeros(mesh.n_edges, dtype=float)

    # Locate the owning cell and local face index (0..3) of each boundary face
    nc = mesh.n_cells
    f_all = mesh.cell_faces.ravel()
    c_all = np.repeat(np.arange(nc, dtype=np.int64), 4)
    k_all = np.tile(np.arange(4, dtype=np.int64), nc)
    f_to_cell = np.empty(mesh.n_faces, dtype=np.int64)
    f_to_kloc = np.empty(mesh.n_faces, dtype=np.int64)
    f_to_cell[f_all] = c_all
    f_to_kloc[f_all] = k_all

    cells_f = f_to_cell[faces_arr]
    kloc_f = f_to_kloc[faces_arr]
    nf_p = len(faces_arr)

    grad = mesh.barycentric_gradients(cells_f)  # (nf_p, 4, 3)
    sgn = _local_edge_signs(mesh.cells[cells_f])  # (nf_p, 6)
    area = mesh.face_area[faces_arr]  # (nf_p,)

    bary_tri, qw = _duffy_tri_rule(4)  # (16, 3), (16,)
    nq = len(qw)

    # Map triangle barycentric coordinates to 4-tet barycentric coordinates
    lam_tet = np.zeros((nf_p, nq, 4), dtype=float)
    lv_tri = _LOC_F[kloc_f]  # (nf_p, 3)
    for m_v in range(3):
        lam_tet[np.arange(nf_p), :, lv_tri[:, m_v]] = bary_tri[None, :, m_v]

    # Quadrature points in 3D physical space
    x_cell = mesh.nodes[mesh.cells[cells_f]]  # (nf_p, 4, 3)
    pts = np.einsum("fqa,fai->fqi", lam_tet, x_cell)  # (nf_p, nq, 3)
    et_vals = np.asarray(e_t(pts.reshape(-1, 3)), dtype=float).reshape(nf_p, nq, 3)

    w_out = np.zeros(mesh.n_edges, dtype=float)
    for p_edge, (a, b) in enumerate(_LOC_E):
        on_face = (kloc_f != a) & (kloc_f != b)
        if not np.any(on_face):
            continue
        # W_ab(x_q) = sgn * (lam_a grad_b - lam_b grad_a)
        w_ab = (
            lam_tet[:, :, a, None] * grad[:, None, b, :]
            - lam_tet[:, :, b, None] * grad[:, None, a, :]
        )
        dot_q = np.einsum("fqi,fqi->fq", et_vals, w_ab)
        integ = area * sgn[:, p_edge] * (dot_q @ qw)
        edges_p = mesh.cell_edges[cells_f[on_face], p_edge]
        np.add.at(w_out, edges_p, integ[on_face])

    return w_out


def _validate_lossless_materials(
    mesh: SimplexMesh, materials: dict | None
) -> tuple[np.ndarray, np.ndarray]:
    """Validate that all mesh materials are lossless, non-dispersive, and non-PEC."""
    if materials is not None:
        for mat in materials.values():
            if isinstance(mat, (list, tuple, np.ndarray)) and any(
                np.iscomplexobj(v) and abs(np.imag(v)) > 0.0 for v in mat
            ):
                raise NotImplementedError(
                    "Complex permittivity/permeability is not supported in lossless freqdomain"
                )
    eps_r, mu_r, sigma, pec, dispersive = cell_materials(mesh, materials)
    if np.any(pec):
        raise NotImplementedError(
            "PEC-tagged cells are not supported in freqdomain; model PEC bodies by removing cells"
        )
    if dispersive:
        raise NotImplementedError(
            "Dispersive materials are not supported in lossless freqdomain"
        )
    if np.any(sigma != 0.0):
        raise NotImplementedError(
            "Conductive media (sigma != 0) are not supported in lossless freqdomain"
        )
    if np.any(eps_r <= 0.0) or np.any(mu_r <= 0.0):
        raise ValueError("eps_r and mu_r must be strictly positive")
    return eps_r, mu_r


def driven_system(
    mesh: SimplexMesh,
    f_hz: float,
    w: np.ndarray,
    y_s: np.ndarray,
    free: np.ndarray,
    materials: dict | None = None,
) -> tuple[sp.csc_matrix, np.ndarray]:
    """
    Assemble the driven frequency-domain Whitney system on the free edges.

    Discrete system on the free edges::

        A(omega) e_free = j omega W_free I_s
        A(omega) = K - omega^2 M1 + j omega W_free diag(Y) W_free^T

    with ``K = C^T M2 C`` and ``(M1, M2)`` from `whitney_mass_matrices`.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    f_hz : float
        Operating frequency [Hz].
    w : array_like, shape (n_edges, n_ports)
        Real modal port weight matrix (dimensionless).
    y_s : array_like, shape (n_ports,)
        Real positive modal admittances [S].
    free : array_like of int, shape (n_free,)
        Free-edge indices.
    materials : dict, optional
        Material mapping ``{tag: [eps_r, mu_r]}``.

    Returns
    -------
    a_free : scipy.sparse.csc_matrix, shape (n_free, n_free)
        Complex-symmetric system matrix on the free edges [1/(H s) = A/(V s)].
    rhs : ndarray of complex, shape (n_free, n_ports)
        Right-hand side ``j omega W_free`` for unit modal currents ``I_s = 1`` A.
    """
    f = float(f_hz)
    if f <= 0.0:
        raise ValueError("f_hz must be positive")
    omega = 2.0 * np.pi * f

    eps_r, mu_r = _validate_lossless_materials(mesh, materials)
    live = np.ones(mesh.n_cells, dtype=bool)
    m1_full, m2_full = whitney_mass_matrices(mesh, eps_r, mu_r, live)

    free_arr = np.asarray(free, dtype=np.int64).ravel()
    w_arr = np.asarray(w, dtype=float)
    if w_arr.ndim == 1:
        w_arr = w_arr[:, None]
    y_arr = np.asarray(y_s, dtype=float).ravel()
    if w_arr.shape != (mesh.n_edges, len(y_arr)):
        raise ValueError(
            f"w shape {w_arr.shape} does not match (n_edges={mesh.n_edges}, n_ports={len(y_arr)})"
        )
    if np.any(~np.isfinite(y_arr)) or np.any(y_arr <= 0.0):
        raise ValueError("All port admittances y_s must be finite and positive")

    c_free = mesh.C[:, free_arr]
    k_free = (c_free.T @ m2_full @ c_free).tocsc()
    del c_free, m2_full
    m1_free = m1_full[free_arr, :][:, free_arr].tocsc()
    del m1_full

    w_free_sp = sp.csc_matrix(w_arr[free_arr, :])
    wyw = (w_free_sp @ sp.diags(y_arr, format="csc") @ w_free_sp.T).tocsc()
    del w_free_sp

    a_free = _drv_system(k_free, m1_free, wyw, omega).tocsc()
    del k_free, m1_free, wyw
    rhs = 1j * omega * w_arr[free_arr, :]
    return a_free, rhs


@dataclass
class DrivenSolution:
    """
    Solution of a multi-port single-frequency driven problem (`solve_driven`).

    Attributes
    ----------
    s : ndarray of complex, shape (P, P)
        Multi-port scattering matrix (dimensionless).
    e : ndarray of complex, shape (n_edges, P)
        Oriented edge voltages [V] normalised to unit incident power waves
        ``a_p = 1`` sqrt(W) (``I_s,p = 2 sqrt(Y_p)``).
    v : ndarray of complex, shape (P, P)
        Modal port voltages ``v[q, p] = V_q`` [V] for excitation ``p``.
    i_net : ndarray of complex, shape (P, P)
        Net inward modal currents ``i_net[q, p] = delta_qp I_s,p - Y_q V_q`` [A].
    y_s : ndarray of float, shape (P,)
        Port modal admittances [S].
    w : ndarray of float, shape (n_edges, P)
        Port weight matrix (dimensionless).
    faces : list of ndarray
        Port boundary face index arrays, one per port.
    free : ndarray of int, shape (n_dofs,)
        Free-edge indices.
    n_dofs : int
        Number of free edge degrees of freedom.
    a_free : scipy.sparse.csc_matrix
        Sparse system matrix on the free edges.
    f_hz : float
        Operating frequency [Hz].
    ports : list of WavePort
        Port definitions.
    timings : dict
        ``t_assemble_s``, ``t_factor_s``, ``t_solve_s`` [s].
    """

    s: np.ndarray
    e: np.ndarray
    v: np.ndarray
    i_net: np.ndarray
    y_s: np.ndarray
    w: np.ndarray
    faces: list[np.ndarray]
    free: np.ndarray
    n_dofs: int
    a_free: sp.csc_matrix
    f_hz: float
    ports: list[WavePort]
    timings: dict[str, float]


def solve_driven(
    mesh: SimplexMesh,
    f_hz: float,
    ports: list[WavePort] | tuple[WavePort, ...],
    materials: dict | None = None,
    permc_spec: str = "COLAMD",
) -> DrivenSolution:
    """
    Solve the single-frequency driven problem for all waveguide port excitations.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    f_hz : float
        Operating frequency [Hz].
    ports : sequence of WavePort
        Modal waveguide ports.
    materials : dict, optional
        Material mapping ``{tag: [eps_r, mu_r]}``.
    permc_spec : str, optional
        Column permutation strategy for `scipy.sparse.linalg.splu`
        (default ``"COLAMD"``).

    Returns
    -------
    DrivenSolution
    """
    ports_list = list(ports)
    n_ports = len(ports_list)
    if n_ports == 0:
        raise ValueError("ports must be non-empty")

    t0 = time.perf_counter()
    faces_list = [port_faces(mesh, p) for p in ports_list]
    w_cols = [port_weights(mesh, f_p, p.e_t) for f_p, p in zip(faces_list, ports_list)]
    w = np.column_stack(w_cols)
    y_s = np.array([p.admittance_s(f_hz) for p in ports_list], dtype=float)

    # Free edges: all edges except those on boundary faces belonging to no port
    is_port_face = np.zeros(mesh.n_faces, dtype=bool)
    for f_p in faces_list:
        is_port_face[f_p] = True
    bf = mesh.boundary_faces
    pec_faces = bf[~is_port_face[bf]]
    fixed = np.zeros(mesh.n_edges, dtype=bool)
    if pec_faces.size > 0:
        fixed[mesh.face_edges[pec_faces].ravel()] = True
    free = np.flatnonzero(~fixed).astype(np.int64)

    a_free, rhs_unit = driven_system(mesh, f_hz, w, y_s, free, materials=materials)
    t_assemble_s = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    omega = 2.0 * np.pi * float(f_hz)
    c_port = complex(_drv_system(0.0, 0.0, 1.0, omega))
    w_free = w[free, :]
    if np.real(c_port) == 0.0:
        a0 = a_free.real.tocsc()
        a0.data = np.ascontiguousarray(a0.data)
        a0.eliminate_zeros()
        lu = splu(a0, permc_spec=permc_spec)
        del a0
        t_factor_s = float(time.perf_counter() - t0)

        t0 = time.perf_counter()
        z = lu.solve(w_free)
        del lu, rhs_unit
        if z.ndim == 1:
            z = z[:, None]
        cap = np.eye(n_ports, dtype=complex) + c_port * (y_s[:, None] * (w_free.T @ z))
        u_free = 1j * omega * (z @ np.linalg.solve(cap, np.eye(n_ports, dtype=complex)))
        del z
    else:
        lu = splu(a_free, permc_spec=permc_spec)
        t_factor_s = float(time.perf_counter() - t0)

        t0 = time.perf_counter()
        u_free = lu.solve(rhs_unit)
        del lu, rhs_unit
        if u_free.ndim == 1:
            u_free = u_free[:, None]

    # Normalise to unit incident power wave a_p = 1 sqrt(W) => I_s,p = 2 sqrt(Y_p)
    i_source = 2.0 * np.sqrt(y_s)
    e_free = u_free * i_source[None, :]
    e_full = np.zeros((mesh.n_edges, n_ports), dtype=complex)
    e_full[free, :] = e_free

    # Modal voltages v[q, p] = V_q for excitation p, and net currents i_net[q, p]
    v = w[free, :].T @ e_free
    i_net = np.diag(i_source) - (y_s[:, None] * v)

    # ports3d.s_matrix expects (n_freqs, n_runs, n_ports): run = p, port = q
    s = s_matrix(v.T[None, :, :], i_net.T[None, :, :], y_s[None, :])[0]
    t_solve_s = float(time.perf_counter() - t0)

    return DrivenSolution(
        s=s,
        e=e_full,
        v=v,
        i_net=i_net,
        y_s=y_s,
        w=w,
        faces=faces_list,
        free=free,
        n_dofs=int(free.size),
        a_free=a_free,
        f_hz=float(f_hz),
        ports=ports_list,
        timings={
            "t_assemble_s": t_assemble_s,
            "t_factor_s": t_factor_s,
            "t_solve_s": t_solve_s,
        },
    )


def guide_mesh(
    h_m: float,
    n_x: tuple[int, int] = (4, 5),
    n_y: int = 4,
    n_z: tuple[int, int, int] = (3, 1, 4),
    obstacle: str = "iris",
    flip_z: bool = False,
    jitter: float = 0.0,
    seed: int = 0,
) -> tuple[SimplexMesh, dict[str, float]]:
    """
    Build a Kuhn tetrahedral mesh of a rectangular waveguide with an obstacle.

    Parameters
    ----------
    h_m : float
        Base cube edge length ``h`` [m].
    n_x : tuple of 2 int, optional
        Cube counts ``(n_x_obstacle, n_x_aperture)`` along ``x`` (default ``(4, 5)``).
    n_y : int, optional
        Cube count along ``y`` (default 4).
    n_z : tuple of 3 int, optional
        Cube counts ``(n_d1, n_t, n_d2)`` along ``z`` (default ``(3, 1, 4)``).
    obstacle : {"iris", "slab", "none"}, optional
        ``"iris"`` removes cubes in ``0 < x < x1`` and ``d1 < z < d1 + t``;
        ``"slab"`` tags cubes in ``d1 < z < d1 + t`` with 2 (others 1);
        ``"none"`` builds the empty waveguide.
    flip_z : bool, optional
        If True, build the z-mirrored Kuhn geometry and mirror ``z`` back so
        that cubes use the opposite z-diagonal orbit.
    jitter : float, optional
        Interior/sliding node perturbation amplitude as a fraction of ``h_m``
        (default 0.0). Coordinates on axis-aligned constraint faces stay pinned.
    seed : int, optional
        Random seed for node jitter (default 0).

    Returns
    -------
    mesh : SimplexMesh
        Conforming 3D tetrahedral mesh.
    geom : dict
        ``a_m``, ``b_m``, ``x1_m``, ``d1_m``, ``t_m``, ``d2_m``, ``length_m`` [m].
    """
    h = float(h_m)
    if h <= 0.0:
        raise ValueError("h_m must be positive")
    nx0, nx1 = (int(v) for v in n_x)
    ny = int(n_y)
    nz0, nz1, nz2 = (int(v) for v in n_z)
    if nx0 <= 0 or nx1 <= 0 or ny <= 0 or nz0 <= 0 or nz1 <= 0 or nz2 <= 0:
        raise ValueError("All cube counts in n_x, n_y, n_z must be positive")
    if obstacle not in ("iris", "slab", "none"):
        raise ValueError("obstacle must be 'iris', 'slab', or 'none'")
    jitter_val = float(jitter)
    if jitter_val < 0.0:
        raise ValueError("jitter must be non-negative")

    nx = nx0 + nx1
    nz = nz0 + nz1 + nz2
    a_m = nx * h
    b_m = ny * h
    x1_m = nx0 * h
    d1_m = nz0 * h
    t_m = nz1 * h
    d2_m = nz2 * h
    length_m = nz * h

    def _phys_z(zc: np.ndarray) -> np.ndarray:
        return (length_m - zc) if flip_z else zc

    keep_fn = None
    tag_fn = None
    if obstacle == "iris":

        def keep_fn(xc: np.ndarray, _yc: np.ndarray, zc: np.ndarray) -> np.ndarray:
            zp = _phys_z(zc)
            in_iris = (xc < x1_m) & (zp > d1_m) & (zp < d1_m + t_m)
            return ~in_iris

    elif obstacle == "slab":

        def tag_fn(_xc: np.ndarray, _yc: np.ndarray, zc: np.ndarray) -> np.ndarray:
            zp = _phys_z(zc)
            in_slab = (zp > d1_m) & (zp < d1_m + t_m)
            return np.where(in_slab, 2, 1)

    mesh = kuhn_mesh(
        (nx, ny, nz), h, origin_m=(0.0, 0.0, 0.0), keep=keep_fn, tag=tag_fn
    )

    if flip_z:
        nodes_flipped = mesh.nodes.copy()
        nodes_flipped[:, 2] = length_m - nodes_flipped[:, 2]
        mesh = SimplexMesh(nodes_flipped, mesh.cells, mesh.cell_tags)

    if jitter_val > 0.0:
        cf_idx = np.flatnonzero(constraint_faces(mesh))
        pinned = np.zeros((mesh.n_nodes, 3), dtype=bool)
        if cf_idx.size > 0:
            fn = mesh.face_normal[cf_idx]
            for d in range(3):
                f_d = cf_idx[np.abs(fn[:, d]) > 0.5]
                if f_d.size > 0:
                    pinned[mesh.faces[f_d].ravel(), d] = True

        rng = np.random.default_rng(int(seed))
        delta = jitter_val * h * rng.uniform(-1.0, 1.0, size=(mesh.n_nodes, 3))
        delta[pinned] = 0.0
        new_nodes = mesh.nodes + delta

        p_tet = new_nodes[mesh.cells]
        signed_vols = np.linalg.det(p_tet[:, 1:] - p_tet[:, :1]) / 6.0
        min_vol_allowed = 0.05 * (h**3) / 6.0
        min_vol_actual = float(np.min(signed_vols))
        if min_vol_actual < min_vol_allowed:
            raise ValueError(
                f"Jittered mesh has minimum signed volume {min_vol_actual:.3e} m^3 "
                f"< 0.05 * h^3 / 6 = {min_vol_allowed:.3e} m^3"
            )
        mesh = SimplexMesh(new_nodes, mesh.cells, mesh.cell_tags)

    geom = {
        "a_m": float(a_m),
        "b_m": float(b_m),
        "x1_m": float(x1_m),
        "d1_m": float(d1_m),
        "t_m": float(t_m),
        "d2_m": float(d2_m),
        "length_m": float(length_m),
    }
    return mesh, geom
