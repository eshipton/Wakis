# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Shape derivatives by mesh morphing for 3D tetrahedral FIT with the Whitney Hodge.

Provides analytic first and complex-step second derivatives of the lowest-order
Whitney (first-kind Nédélec) element matrices with respect to vertex positions,
P1 Laplace mesh velocity extension with volume-based element stiffening, and
direct and adjoint S-parameter shape derivatives at waveguide ports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as eps_0
from scipy.constants import mu_0
from scipy.sparse.linalg import splu

from .adapt import kuhn_mesh
from .mesh import SimplexMesh
from .ports3d import PortPlane
from .solver3d import UnstructuredFIT3D

__all__ = [
    "LOCAL_EDGES",
    "IrisCavity",
    "ShapeProblem",
    "iris_cavity_filter",
    "laplace_velocity",
    "morph_range",
    "volume_ratio",
    "whitney_element_derivatives",
    "whitney_element_matrices",
    "whitney_element_second_derivatives",
]

#: Local edge vertex pairs of a tetrahedron (matching SimplexMesh._local_edges).
LOCAL_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)

_EDGE_A = np.array([a for a, _ in LOCAL_EDGES], dtype=np.int64)
_EDGE_B = np.array([b for _, b in LOCAL_EDGES], dtype=np.int64)

# Exact P1 barycentric mass matrix int lambda_i lambda_j dV / V on a tetrahedron
_M_LL = (np.ones((4, 4)) + np.eye(4)) / 20.0
_M_AC = _M_LL[_EDGE_A[:, None], _EDGE_A[None, :]]
_M_AD = _M_LL[_EDGE_A[:, None], _EDGE_B[None, :]]
_M_BC = _M_LL[_EDGE_B[:, None], _EDGE_A[None, :]]
_M_BD = _M_LL[_EDGE_B[:, None], _EDGE_B[None, :]]


def _barycentric_geometry(xyz_m):
    """
    Complex-analytic signed volume and barycentric gradients of tetrahedra.

    Parameters
    ----------
    xyz_m : array_like, shape (nc, 4, 3)
        Vertex coordinates [m] (real or complex).

    Returns
    -------
    vol_m3 : ndarray, shape (nc,)
        Signed tetrahedron volumes [m^3].
    g : ndarray, shape (nc, 4, 3)
        Gradients of the barycentric coordinates [1/m].
    """
    xyz = np.asarray(xyz_m)
    if not np.issubdtype(xyz.dtype, np.inexact):
        xyz = xyz.astype(float)
    E = xyz[:, 1:, :] - xyz[:, :1, :]
    vol_m3 = np.linalg.det(E) / 6.0
    g123 = np.transpose(np.linalg.inv(E), (0, 2, 1))
    g0 = -np.sum(g123, axis=1, keepdims=True)
    g = np.concatenate([g0, g123], axis=1)
    return vol_m3, g


def _element_matrices_from_gram(vol_m3, Gam):
    """Evaluate (Ke, Me) from cell volumes and the 4x4 barycentric Gram matrix."""
    Gam_ac = Gam[:, _EDGE_A[:, None], _EDGE_A[None, :]]
    Gam_bd = Gam[:, _EDGE_B[:, None], _EDGE_B[None, :]]
    Gam_ad = Gam[:, _EDGE_A[:, None], _EDGE_B[None, :]]
    Gam_bc = Gam[:, _EDGE_B[:, None], _EDGE_A[None, :]]

    Ke = 4.0 * vol_m3[:, None, None] * (Gam_ac * Gam_bd - Gam_ad * Gam_bc)
    Me = vol_m3[:, None, None] * (
        _M_AC * Gam_bd - _M_AD * Gam_bc - _M_BC * Gam_ad + _M_BD * Gam_ac
    )
    return Ke, Me


def whitney_element_matrices(xyz_m):
    """
    Lowest-order Whitney 1-form element curl-curl and mass matrices.

    All operations are complex-analytic in `xyz_m` (no `abs`, `conj`, `.real`,
    or coordinate comparisons) so that complex-step differentiation is exact
    to round-off.

    Parameters
    ----------
    xyz_m : array_like, shape (nc, 4, 3)
        Tetrahedron vertex coordinates [m] (float or complex).

    Returns
    -------
    Ke : ndarray, shape (nc, 6, 6)
        Unscaled element curl-curl matrices
        ``int_T (curl W_p) . (curl W_q) dV`` [1/m].
    Me : ndarray, shape (nc, 6, 6)
        Unscaled element mass matrices ``int_T W_p . W_q dV`` [m].
    vol_m3 : ndarray, shape (nc,)
        Tetrahedron volumes ``det(E) / 6`` [m^3].
    """
    vol_m3, g = _barycentric_geometry(xyz_m)
    Gam = np.einsum("nia,nja->nij", g, g)
    Ke, Me = _element_matrices_from_gram(vol_m3, Gam)
    return Ke, Me, vol_m3


def _volume_derivative(vol, D):
    """Directional derivative ``dvol = vol * tr(D)`` [m^3 per unit parameter]."""
    return vol * np.einsum("naa->n", D)


def _gram_derivative(g, D):
    """Directional derivative ``dGam_ij = -g_i^T (D + D^T) g_j`` [1/m^2 per unit parameter]."""
    sym_D = D + np.transpose(D, (0, 2, 1))
    return -np.einsum("nia,nab,njb->nij", g, sym_D, g)


def whitney_element_derivatives(xyz_m, vel):
    """
    Analytic directional derivatives of the Whitney element matrices along `vel`.

    Parameters
    ----------
    xyz_m : array_like, shape (nc, 4, 3)
        Tetrahedron vertex coordinates [m] (float or complex).
    vel : array_like, shape (nc, 4, 3)
        Nodal velocity vector per cell vertex [m per unit parameter].

    Returns
    -------
    dKe : ndarray, shape (nc, 6, 6)
        Derivative of `Ke` along `vel` [1/m per unit parameter].
    dMe : ndarray, shape (nc, 6, 6)
        Derivative of `Me` along `vel` [m per unit parameter].
    dvol : ndarray, shape (nc,)
        Derivative of `vol_m3` along `vel` [m^3 per unit parameter].
    """
    v = np.asarray(vel)
    if not np.issubdtype(v.dtype, np.inexact):
        v = v.astype(float)
    vol_m3, g = _barycentric_geometry(xyz_m)
    D = np.einsum("nja,njb->nab", v, g)
    dvol = _volume_derivative(vol_m3, D)
    Gam = np.einsum("nia,nja->nij", g, g)
    dGam = _gram_derivative(g, D)

    Gam_ac = Gam[:, _EDGE_A[:, None], _EDGE_A[None, :]]
    Gam_bd = Gam[:, _EDGE_B[:, None], _EDGE_B[None, :]]
    Gam_ad = Gam[:, _EDGE_A[:, None], _EDGE_B[None, :]]
    Gam_bc = Gam[:, _EDGE_B[:, None], _EDGE_A[None, :]]

    dGam_ac = dGam[:, _EDGE_A[:, None], _EDGE_A[None, :]]
    dGam_bd = dGam[:, _EDGE_B[:, None], _EDGE_B[None, :]]
    dGam_ad = dGam[:, _EDGE_A[:, None], _EDGE_B[None, :]]
    dGam_bc = dGam[:, _EDGE_B[:, None], _EDGE_A[None, :]]

    dKe = 4.0 * dvol[:, None, None] * (
        Gam_ac * Gam_bd - Gam_ad * Gam_bc
    ) + 4.0 * vol_m3[:, None, None] * (
        dGam_ac * Gam_bd + Gam_ac * dGam_bd - dGam_ad * Gam_bc - Gam_ad * dGam_bc
    )
    dMe = dvol[:, None, None] * (
        _M_AC * Gam_bd - _M_AD * Gam_bc - _M_BC * Gam_ad + _M_BD * Gam_ac
    ) + vol_m3[:, None, None] * (
        _M_AC * dGam_bd - _M_AD * dGam_bc - _M_BC * dGam_ad + _M_BD * dGam_ac
    )
    return dKe, dMe, dvol


def whitney_element_second_derivatives(xyz_m, vel_a, vel_b, step=1e-30):
    """
    Second directional derivatives of the Whitney element matrices along `(vel_a, vel_b)`.

    Evaluated by the complex-step method applied to the analytic first
    derivative ``Im D1(X + i * step * vel_b; vel_a) / step``.

    Parameters
    ----------
    xyz_m : array_like, shape (nc, 4, 3)
        Tetrahedron vertex coordinates [m].
    vel_a : array_like, shape (nc, 4, 3)
        First nodal velocity [m per unit parameter a].
    vel_b : array_like, shape (nc, 4, 3)
        Second nodal velocity [m per unit parameter b].
    step : float, optional
        Imaginary step size (default ``1e-30``).

    Returns
    -------
    d2Ke : ndarray, shape (nc, 6, 6)
        Second derivative of `Ke` (real) [1/m per (unit a * unit b)].
    d2Me : ndarray, shape (nc, 6, 6)
        Second derivative of `Me` (real) [m per (unit a * unit b)].
    d2vol : ndarray, shape (nc,)
        Second derivative of `vol_m3` (real) [m^3 per (unit a * unit b)].
    """
    h = float(step)
    xyz = np.asarray(xyz_m, dtype=float)
    va = np.asarray(vel_a, dtype=float)
    vb = np.asarray(vel_b, dtype=float)
    dKe, dMe, dvol = whitney_element_derivatives(xyz + 1j * h * vb, va)
    return np.imag(dKe) / h, np.imag(dMe) / h, np.imag(dvol) / h


class ShapeProblem:
    """
    Frequency-domain driven tetrahedral FIT problem with the Whitney Hodge.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh [m].
    materials : dict
        Mapping ``{tag: material}`` with lossless, non-dispersive ``[eps_r, mu_r]``
        or ``"pec"``.
    port_planes : sequence of (array_like (3,), array_like (3,))
        List of ``(point_m, normal)`` pairs specifying the waveguide port planes.
    polarization : array_like, shape (3,), optional
        Reference polarization vector fixing the sign of the fundamental TE
        port modes (default ``(0.0, 1.0, 0.0)``).
    bc : {"pmc", "pec"}, optional
        Outer boundary condition on non-port boundary faces (default ``"pmc"``).

    Attributes
    ----------
    mesh : SimplexMesh
        Underlying tetrahedral mesh.
    solver : UnstructuredFIT3D
        Whitney-Hodge solver holding free/fixed edge sets and material arrays.
    free : ndarray of int, shape (n_free,)
        Indices of free edges.
    W : ndarray of float, shape (n_free, P)
        Modal port weight matrix ``M_G phi_q`` restricted to the free edges.
    kc_per_m : ndarray of float, shape (P,)
        Discrete fundamental TE cutoff wavenumbers of the ports [1/m].
    n_ports : int
        Number of ports ``P``.
    """

    def __init__(
        self,
        mesh,
        materials,
        port_planes,
        polarization=(0.0, 1.0, 0.0),
        bc="pmc",
    ):
        if bc == "abc":
            raise NotImplementedError("ShapeProblem does not support lossy bc='abc'")
        for mat in (materials or {}).values():
            if not isinstance(mat, str):
                if hasattr(mat, "poles"):
                    raise NotImplementedError(
                        "ShapeProblem does not support dispersive materials"
                    )
                arr = np.asarray(mat)
                if np.iscomplexobj(arr) and np.any(np.imag(arr) != 0.0):
                    raise NotImplementedError(
                        "ShapeProblem requires real lossless eps_r, mu_r"
                    )
                if arr.size > 2 and float(arr.flat[2]) != 0.0:
                    raise NotImplementedError(
                        "ShapeProblem does not support conductive materials (sigma != 0)"
                    )

        solver = UnstructuredFIT3D(
            mesh, materials, bc=bc, hodge="whitney", stability=False
        )
        if solver.dispersive or np.any(solver.sigma != 0.0):
            raise NotImplementedError(
                "ShapeProblem supports only lossless, non-dispersive media"
            )

        self.mesh = mesh
        self.materials = materials
        self.bc = bc
        self.polarization = np.asarray(polarization, dtype=float)
        self.solver = solver
        self.free = solver.free
        self.n_free = int(self.free.size)

        planes = []
        kc_list = []
        w_cols = []
        for pt, nrm in port_planes:
            plane = PortPlane(solver, pt, nrm, hodge="whitney")
            kc_arr, phi_arr = plane.te_modes(1)
            kc_q = float(kc_arr[0])
            phi_q = phi_arr[:, 0].copy()
            tau_e = mesh.edge_tangent[plane.edges]
            if float(np.sum(phi_q * (tau_e @ self.polarization))) < 0.0:
                phi_q = -phi_q
            w_glob = plane.to_global(np.where(plane.free, plane.M @ phi_q, 0.0))
            planes.append(plane)
            kc_list.append(kc_q)
            w_cols.append(w_glob[self.free])

        self.planes = planes
        self.n_ports = len(planes)
        self.kc_per_m = np.array(kc_list, dtype=float)
        self.W = (
            np.column_stack(w_cols).astype(float)
            if w_cols
            else np.zeros((self.n_free, 0), dtype=float)
        )
        self._W_csc = sp.csc_matrix(self.W)

        # Precompute element-to-CSR assembly map on non-PEC cells (shared pattern)
        live_cells = np.flatnonzero(~solver.pec_cells)
        self._live_cells = live_cells
        nc_live = len(live_cells)
        cells_live = mesh.cells[live_cells]
        sgn_e = np.stack(
            [
                np.where(cells_live[:, a] < cells_live[:, b], 1.0, -1.0)
                for a, b in LOCAL_EDGES
            ],
            axis=1,
        )
        sgn_pq = sgn_e[:, :, None] * sgn_e[:, None, :]
        self._k_scale = (1.0 / (mu_0 * solver.mu_r[live_cells]))[:, None, None] * sgn_pq
        self._m_scale = (eps_0 * solver.eps_r[live_cells])[:, None, None] * sgn_pq

        free_pos = np.full(mesh.n_edges, -1, dtype=np.int64)
        free_pos[self.free] = np.arange(self.n_free, dtype=np.int64)
        cell_free = free_pos[mesh.cell_edges[live_cells]]  # (nc_live, 6)
        self._cell_free = cell_free

        rows = np.broadcast_to(cell_free[:, :, None], (nc_live, 6, 6)).ravel()
        cols = np.broadcast_to(cell_free[:, None, :], (nc_live, 6, 6)).ravel()
        valid = (rows >= 0) & (cols >= 0)
        self._valid_mask = valid
        v_rows = rows[valid]
        v_cols = cols[valid]
        codes = v_rows * self.n_free + v_cols
        u_codes, flat_pos = np.unique(codes, return_inverse=True)
        u_rows = u_codes // self.n_free
        u_cols = u_codes % self.n_free
        self._flat_pos = flat_pos
        self._nnz = len(u_codes)
        self._csr_indices = u_cols.astype(np.int32)
        self._csr_indptr = np.r_[
            0, np.cumsum(np.bincount(u_rows, minlength=self.n_free))
        ].astype(np.int32)

    def _assemble_pair(self, Ke, Me):
        """Assemble per-cell `(Ke, Me)` into `(K, M)` CSR matrices sharing one pattern."""
        k_vals = (Ke * self._k_scale).ravel()[self._valid_mask]
        m_vals = (Me * self._m_scale).ravel()[self._valid_mask]
        k_data = np.bincount(self._flat_pos, weights=k_vals, minlength=self._nnz)
        m_data = np.bincount(self._flat_pos, weights=m_vals, minlength=self._nnz)
        shape = (self.n_free, self.n_free)
        K = sp.csr_matrix(
            (k_data, self._csr_indices.copy(), self._csr_indptr.copy()), shape=shape
        )
        M = sp.csr_matrix(
            (m_data, self._csr_indices.copy(), self._csr_indptr.copy()), shape=shape
        )
        return K, M

    def assemble(self, nodes_m=None):
        """
        Assemble the free-edge curl-curl matrix `K` and mass matrix `M`.

        Parameters
        ----------
        nodes_m : array_like, shape (n_nodes, 3), optional
            Node coordinates [m] replacing `mesh.nodes` at fixed connectivity.

        Returns
        -------
        K, M : scipy.sparse.csr_matrix, shape (n_free, n_free)
            Real symmetric curl-curl [1/(H m)] and capacitance/mass [F m] matrices.
        """
        nodes = self.mesh.nodes if nodes_m is None else np.asarray(nodes_m, dtype=float)
        xyz = nodes[self.mesh.cells[self._live_cells]]
        Ke, Me, _ = whitney_element_matrices(xyz)
        return self._assemble_pair(Ke, Me)

    def assemble_derivative(self, vel, nodes_m=None):
        """
        Assemble the directional derivatives `(dK, dM)` along nodal velocity `vel`.

        Parameters
        ----------
        vel : array_like, shape (n_nodes, 3)
            Nodal velocity field [m per unit parameter].
        nodes_m : array_like, shape (n_nodes, 3), optional
            Node coordinates [m] (default `mesh.nodes`).

        Returns
        -------
        dK, dM : scipy.sparse.csr_matrix, shape (n_free, n_free)
            Derivative matrices sharing the sparsity pattern of `assemble()`.
        """
        nodes = self.mesh.nodes if nodes_m is None else np.asarray(nodes_m, dtype=float)
        v = np.asarray(vel, dtype=float)
        cells_live = self.mesh.cells[self._live_cells]
        dKe, dMe, _ = whitney_element_derivatives(nodes[cells_live], v[cells_live])
        return self._assemble_pair(dKe, dMe)

    def assemble_second_derivative(self, vel_a, vel_b, nodes_m=None):
        """
        Assemble the second directional derivatives `(d2K, d2M)` along `(vel_a, vel_b)`.

        Parameters
        ----------
        vel_a, vel_b : array_like, shape (n_nodes, 3)
            Nodal velocity fields [m per unit parameter].
        nodes_m : array_like, shape (n_nodes, 3), optional
            Node coordinates [m] (default `mesh.nodes`).

        Returns
        -------
        d2K, d2M : scipy.sparse.csr_matrix, shape (n_free, n_free)
            Second-derivative matrices sharing the sparsity pattern of `assemble()`.
        """
        nodes = self.mesh.nodes if nodes_m is None else np.asarray(nodes_m, dtype=float)
        va = np.asarray(vel_a, dtype=float)
        vb = np.asarray(vel_b, dtype=float)
        cells_live = self.mesh.cells[self._live_cells]
        d2Ke, d2Me, _ = whitney_element_second_derivatives(
            nodes[cells_live], va[cells_live], vb[cells_live]
        )
        return self._assemble_pair(d2Ke, d2Me)

    def port_admittance(self, f_hz):
        """
        Wave admittances ``Y_q(w) = sqrt((w/c)^2 - kc_q^2) / (w mu_0)`` [S] at `f_hz`.

        Parameters
        ----------
        f_hz : float
            Frequency [Hz] (must lie strictly above every port cutoff).

        Returns
        -------
        Y : ndarray of float, shape (P,)
            Real modal wave admittances [S].
        """
        f = float(f_hz)
        if f <= 0.0:
            raise ValueError("f_hz must be positive")
        w = 2.0 * np.pi * f
        beta2 = (w / C0) ** 2 - self.kc_per_m**2
        if np.any(beta2 <= 0.0):
            raise ValueError(
                f"f_hz={f_hz} Hz is at or below port cutoff "
                f"(f_c={C0 * self.kc_per_m / (2.0 * np.pi)} Hz)"
            )
        return np.sqrt(beta2) / (w * mu_0)

    def system_matrix(self, f_hz, K, M):
        """
        Complex-symmetric driven system matrix ``A(w) = K - w^2 M + i w W diag(Y) W^T``.

        Parameters
        ----------
        f_hz : float
            Frequency [Hz].
        K, M : scipy.sparse.spmatrix
            Free-edge stiffness and mass matrices.

        Returns
        -------
        A : scipy.sparse.csc_matrix, shape (n_free, n_free)
            Complex-symmetric system matrix [A/V * rad/s].
        """
        w = 2.0 * np.pi * float(f_hz)
        Y = self.port_admittance(f_hz)
        port_term = self._W_csc @ sp.diags(1j * w * Y) @ self._W_csc.T
        return (K - (w**2) * M + port_term).tocsc()

    def solve(self, f_hz, nodes_m=None, K=None, M=None):
        """
        Factorize `A(w)` and solve for all port excitations and the S-matrix at `f_hz`.

        Parameters
        ----------
        f_hz : float
            Frequency [Hz].
        nodes_m : array_like, shape (n_nodes, 3), optional
            Node coordinates [m] when `K` or `M` is not provided.
        K, M : scipy.sparse.spmatrix, optional
            Pre-assembled free-edge matrices (skips assembly when both are given).

        Returns
        -------
        S : ndarray of complex, shape (P, P)
            Power-wave scattering matrix at `f_hz`.
        U : ndarray of complex, shape (n_free, P)
            Free-edge voltage vectors [V] for unit modal current at each port.
        lu : scipy.sparse.linalg.SuperLU
            Sparse LU factorization of `A(w)`.
        """
        if K is None or M is None:
            K, M = self.assemble(nodes_m=nodes_m)
        w = 2.0 * np.pi * float(f_hz)
        Y = self.port_admittance(f_hz)
        A = self.system_matrix(f_hz, K, M)
        lu = splu(A, permc_spec="COLAMD")
        rhs = (1j * w * self.W).astype(complex)
        U = np.reshape(lu.solve(rhs), (self.n_free, self.n_ports))
        rY = np.sqrt(Y)
        S = 2.0 * (rY[:, None] * (self.W.T @ U) * rY[None, :]) - np.eye(
            self.n_ports, dtype=complex
        )
        return S, U, lu

    def s_matrix(self, freqs_hz, nodes_m=None):
        """
        Evaluate the scattering matrix across `freqs_hz` (one assembly, one LU per frequency).

        Parameters
        ----------
        freqs_hz : float or array_like, shape (nf,)
            Frequencies [Hz].
        nodes_m : array_like, shape (n_nodes, 3), optional
            Node coordinates [m] (default `mesh.nodes`).

        Returns
        -------
        S : ndarray of complex, shape (nf, P, P)
            Scattering matrices across `freqs_hz`.
        """
        freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        K, M = self.assemble(nodes_m=nodes_m)
        out = np.empty((freqs.size, self.n_ports, self.n_ports), dtype=complex)
        for k, f in enumerate(freqs):
            out[k], _, _ = self.solve(float(f), K=K, M=M)
        return out

    def morphed_nodes(self, vels, dp):
        """
        Linearly morphed node coordinates ``mesh.nodes + sum_i dp[i] vels[i]`` [m].

        Parameters
        ----------
        vels : sequence of array_like (n_nodes, 3) or array_like (n_par, n_nodes, 3)
            Velocity fields per parameter.
        dp : float or array_like, shape (n_par,)
            Parameter offsets in parameter units [m].

        Returns
        -------
        nodes_m : ndarray of float, shape (n_nodes, 3)
            Morphed node coordinates [m].
        """
        v_arr = np.asarray(vels, dtype=float)
        if v_arr.ndim == 2:
            v_arr = v_arr[None, :, :]
        dp_arr = np.atleast_1d(np.asarray(dp, dtype=float))
        if dp_arr.shape != (v_arr.shape[0],):
            raise ValueError(
                f"dp length {dp_arr.size} does not match number of velocity fields {v_arr.shape[0]}"
            )
        return self.mesh.nodes + np.einsum("i,ina->na", dp_arr, v_arr)

    def check_velocity(self, vel):
        """
        Verify that `vel` moves every port face only by a rigid normal translation.

        Parameters
        ----------
        vel : array_like, shape (n_nodes, 3)
            Nodal velocity field.

        Raises
        ------
        ValueError
            If `vel` has the wrong shape or deforms/rotates/shears any port face.
        """
        v = np.asarray(vel, dtype=float)
        if v.shape != (self.mesh.n_nodes, 3):
            raise ValueError(
                f"vel must have shape {(self.mesh.n_nodes, 3)}, got {v.shape}"
            )
        scale = max(1.0, float(np.max(np.abs(v))))
        tol = 1e-10 * scale
        for q, plane in enumerate(self.planes):
            vp = v[plane.nodes3d]
            n = plane.normal
            vn_mean = float(np.mean(vp @ n))
            diff = vp - vn_mean * n[None, :]
            if float(np.max(np.abs(diff))) > tol:
                raise ValueError(
                    f"port {q} velocity is not a rigid translation along the port normal"
                )

    def ds_direct(self, f_hz, vels):
        """
        Direct shape derivatives ``dS / dp_i`` at `f_hz` along velocity fields `vels`.

        Validates every velocity field with `check_velocity`, factorizes `A(w)`
        once, and performs one back-substitution per parameter and port.

        Parameters
        ----------
        f_hz : float
            Frequency [Hz].
        vels : sequence of array_like (n_nodes, 3) or array_like (n_par, n_nodes, 3)
            Nodal velocity fields per design parameter [m per unit parameter].

        Returns
        -------
        dS : ndarray of complex, shape (n_par, P, P)
            Scattering-matrix derivatives [1 / parameter unit].
        """
        v_arr = np.asarray(vels, dtype=float)
        if v_arr.ndim == 2:
            v_list = [v_arr]
        else:
            v_list = [np.asarray(v, dtype=float) for v in vels]
        for v in v_list:
            self.check_velocity(v)

        K, M = self.assemble()
        _, U, lu = self.solve(f_hz, K=K, M=M)
        w = 2.0 * np.pi * float(f_hz)
        rY = np.sqrt(self.port_admittance(f_hz))

        out = np.empty((len(v_list), self.n_ports, self.n_ports), dtype=complex)
        for i, v in enumerate(v_list):
            dK, dM = self.assemble_derivative(v)
            dA_U = dK @ U - (w**2) * (dM @ U)
            dU = -np.reshape(lu.solve(dA_U), (self.n_free, self.n_ports))
            out[i] = 2.0 * (rY[:, None] * (self.W.T @ dU) * rY[None, :])
        return out

    def _adjoint_field(self, lu, q):
        """
        Solve the transposed adjoint equation ``A^T lam_q = W[:, q]`` for port `q`.

        Parameters
        ----------
        lu : scipy.sparse.linalg.SuperLU
            Factorization of `A(w)`.
        q : int
            Port index.

        Returns
        -------
        lam_q : ndarray of complex, shape (n_free,)
            Adjoint edge voltage vector (transposed, never conjugated).
        """
        return lu.solve(self.W[:, int(q)].astype(complex), trans="T")

    def ds_adjoint(self, f_hz):
        """
        Adjoint nodal sensitivity map ``G[q, e, n, a] = dS_qe / dx_{n,a}`` [1/m] at `f_hz`.

        Solves ``A^T lam_q = W_q`` for each port `q` and contracts
        ``-2 sqrt(Y_q Y_e) lam_q^T (dA / dx_{n,a}) U_e`` elementwise over all
        non-PEC tetrahedra (zero on nodes belonging only to PEC cells).

        Parameters
        ----------
        f_hz : float
            Frequency [Hz].

        Returns
        -------
        G : ndarray of complex, shape (P, P, n_nodes, 3)
            Nodal shape gradient of `S` [1/m].
        """
        K, M = self.assemble()
        _, U, lu = self.solve(f_hz, K=K, M=M)
        lam = np.column_stack([self._adjoint_field(lu, q) for q in range(self.n_ports)])

        u_pad = np.vstack([U, np.zeros((1, self.n_ports), dtype=complex)])
        lam_pad = np.vstack([lam, np.zeros((1, self.n_ports), dtype=complex)])
        idx = np.where(self._cell_free >= 0, self._cell_free, self.n_free)
        u_loc = u_pad[idx]  # (nc_live, 6, P)
        lam_loc = lam_pad[idx]  # (nc_live, 6, P)
        w_qe = np.einsum("npq,nre->nqepr", lam_loc, u_loc)

        w = 2.0 * np.pi * float(f_hz)
        Y = self.port_admittance(f_hz)
        rY_qe = np.sqrt(Y[:, None] * Y[None, :])

        cells_live = self.mesh.cells[self._live_cells]
        xyz = self.mesh.nodes[cells_live]
        G = np.zeros((self.n_ports, self.n_ports, self.mesh.n_nodes, 3), dtype=complex)

        for j in range(4):
            nodes_j = cells_live[:, j]
            for a in range(3):
                vel_ja = np.zeros_like(xyz)
                vel_ja[:, j, a] = 1.0
                dKe, dMe, _ = whitney_element_derivatives(xyz, vel_ja)
                dAe = dKe * self._k_scale - (w**2) * dMe * self._m_scale
                contrib = (
                    -2.0 * rY_qe[None, :, :] * np.einsum("nqepr,npr->nqe", w_qe, dAe)
                )
                for q in range(self.n_ports):
                    for e in range(self.n_ports):
                        np.add.at(G[q, e, :, a], nodes_j, contrib[:, q, e])
        return G


def _stiffness_weight(vol, stiffen):
    """Per-cell Laplace stiffening weight ``(mean(vol) / vol) ** stiffen``."""
    return (np.mean(vol) / vol) ** stiffen


def _extend_interior(L, mask, values):
    """
    Harmonic interior extension solving ``L_ff v_f = -L_fd v_d`` per Cartesian component.

    Parameters
    ----------
    L : scipy.sparse.csr_matrix, shape (n_nodes, n_nodes)
        Weighted P1 stiffness matrix.
    mask : ndarray of bool, shape (n_nodes, 3) or (n_nodes,)
        Dirichlet mask per node and component.
    values : ndarray of float, shape (n_nodes, 3) or (n_nodes,)
        Prescribed Dirichlet values (ignored where `mask` is False).

    Returns
    -------
    vel : ndarray of float
        Extended nodal velocity array with the same shape as `values`.
    """
    mask_arr = np.asarray(mask, dtype=bool)
    val_arr = np.asarray(values, dtype=float)
    squeeze = mask_arr.ndim == 1
    if squeeze:
        mask_arr = mask_arr[:, None]
        val_arr = val_arr[:, None]

    n_nodes, n_comp = mask_arr.shape
    out = np.zeros((n_nodes, n_comp), dtype=float)
    for c in range(n_comp):
        mc = mask_arr[:, c]
        vc = np.where(mc, val_arr[:, c], 0.0)
        f = np.flatnonzero(~mc)
        d = np.flatnonzero(mc)
        if f.size == 0:
            out[:, c] = vc
            continue
        if d.size == 0:
            raise ValueError(
                f"component {c} has free nodes but no Dirichlet boundary condition"
            )
        L_ff = L[f][:, f].tocsc()
        rhs = -(L[f][:, d] @ vc[d])
        vc[f] = splu(L_ff, permc_spec="COLAMD").solve(rhs)
        out[:, c] = vc

    return out[:, 0] if squeeze else out


def laplace_velocity(mesh, dirichlet_mask, dirichlet_value, stiffen=1.0):
    """
    Componentwise weighted P1 Laplace extension of boundary velocities to interior nodes.

    Assembles the weighted P1 stiffness ``k_T[i, j] = kappa_T * vol_T * (g_i . g_j)``
    with ``kappa_T = (mean(vol) / vol_T) ** stiffen`` over all tetrahedra
    (including PEC cells) and solves for the unconstrained nodal components.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    dirichlet_mask : array_like of bool, shape (n_nodes, 3)
        Boolean mask selecting constrained ``(node, component)`` entries.
    dirichlet_value : array_like of float, shape (n_nodes, 3)
        Prescribed velocity values on constrained entries (ignored where False).
    stiffen : float, optional
        Inverse-volume stiffening exponent (default ``1.0``; ``0.0`` gives the
        unweighted P1 Laplacian with exact affine reproduction).

    Returns
    -------
    vel : ndarray of float, shape (n_nodes, 3)
        Extended nodal velocity field [m per unit parameter].
    """
    mask = np.asarray(dirichlet_mask, dtype=bool)
    val = np.asarray(dirichlet_value, dtype=float)
    if mask.shape != (mesh.n_nodes, 3) or val.shape != (mesh.n_nodes, 3):
        raise ValueError(
            f"dirichlet_mask and dirichlet_value must have shape {(mesh.n_nodes, 3)}"
        )
    vol = mesh.cell_volume
    kappa = _stiffness_weight(vol, float(stiffen))
    g = mesh.barycentric_gradients()
    Gam = np.einsum("nia,nja->nij", g, g)
    k_T = (kappa * vol)[:, None, None] * Gam
    rows = np.broadcast_to(mesh.cells[:, :, None], (mesh.n_cells, 4, 4)).ravel()
    cols = np.broadcast_to(mesh.cells[:, None, :], (mesh.n_cells, 4, 4)).ravel()
    L = sp.csr_matrix((k_T.ravel(), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    return _extend_interior(L, mask, val)


def volume_ratio(mesh, vel, dp):
    """
    Signed determinant-based cell volume at ``mesh.nodes + dp * vel`` over nominal volume.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    vel : array_like, shape (n_nodes, 3)
        Nodal velocity field [m per unit parameter].
    dp : float
        Parameter offset.

    Returns
    -------
    ratio : ndarray of float, shape (n_cells,)
        Per-cell volume ratio ``vol(dp) / vol(0)`` [dimensionless].
    """
    X = mesh.nodes + float(dp) * np.asarray(vel, dtype=float)
    P = X[mesh.cells]
    vol_dp = np.linalg.det(P[:, 1:] - P[:, :1]) / 6.0
    return vol_dp / mesh.cell_volume


def morph_range(mesh, vel, min_volume_ratio=0.3, dp_cap=None):
    """
    Largest interval ``(dp_minus, dp_plus)`` around 0 keeping ``min(volume_ratio) >= min_volume_ratio``.

    Scans geometrically spaced ``|dp|`` up to `dp_cap` (default:
    ``mesh_extent / max|vel|``) for the first violation on each side and bisects.

    Parameters
    ----------
    mesh : SimplexMesh
        3D tetrahedral mesh.
    vel : array_like, shape (n_nodes, 3)
        Nodal velocity field [m per unit parameter].
    min_volume_ratio : float, optional
        Minimum allowed cell volume ratio (default ``0.3``).
    dp_cap : float, optional
        Maximum ``|dp|`` to search (default: ``max(ptp(mesh.nodes, axis=0)) / max|vel|``).

    Returns
    -------
    dp_minus, dp_plus : tuple of float
        Signed interval endpoints ``(dp_minus, dp_plus)`` with ``dp_minus < 0 < dp_plus``.
    """
    v = np.asarray(vel, dtype=float)
    thr = float(min_volume_ratio)
    if dp_cap is None:
        extent = float(np.ptp(mesh.nodes, axis=0).max())
        vmax = float(np.max(np.abs(v)))
        cap = extent / max(vmax, 1e-30)
    else:
        cap = float(dp_cap)

    ts = np.geomspace(1e-6 * cap, cap, 256)
    bounds = []
    for sgn in (-1.0, 1.0):
        lo = cap
        hit_k = None
        for k, t in enumerate(ts):
            if float(np.min(volume_ratio(mesh, v, sgn * float(t)))) < thr:
                hit_k = k
                break
        if hit_k is not None:
            a = 0.0 if hit_k == 0 else float(ts[hit_k - 1])
            b = float(ts[hit_k])
            for _ in range(52):
                mid = 0.5 * (a + b)
                if float(np.min(volume_ratio(mesh, v, sgn * mid))) >= thr:
                    a = mid
                else:
                    b = mid
            lo = a
        bounds.append(sgn * lo)
    return float(bounds[0]), float(bounds[1])


@dataclass
class IrisCavity:
    """
    Parametric H-plane iris-coupled rectangular waveguide cavity filter.

    Attributes
    ----------
    mesh : SimplexMesh
        Tetrahedral mesh with PEC frame/irises (tag 0) and vacuum interior (tag 1).
    materials : dict
        ``{0: "pec", 1: [1.0, 1.0]}``.
    port_planes : list of tuple
        Input and output waveguide port ``(point_m, normal)`` pairs.
    params : dict
        Mapping ``name -> (dirichlet_mask, dirichlet_value)`` for ``"cavity_length"``
        and ``"iris_gap"``.
    info : dict
        Geometric dimensions [m]: ``h_m``, ``a_m``, ``b_m``, ``z_iris_m``,
        ``z_total_m``, ``window_m``, ``cavity_length_m``, ``iris_gap_m``.
    """

    mesh: SimplexMesh
    materials: dict
    port_planes: list
    params: dict
    info: dict


def iris_cavity_filter(refine=1, jitter=0.15, seed=0, window=(2, 6)):
    """
    Build the H-plane iris-coupled WR-90 cavity filter mesh and parameter masks.

    Parameters
    ----------
    refine : int, optional
        Lattice refinement factor ``r >= 1`` (default ``1``).
    jitter : float, optional
        Uniform random interior-node displacement amplitude in units of ``h``
        (default ``0.15``).
    seed : int, optional
        Random seed for the interior-node jitter (default ``0``).
    window : tuple of 2 int, optional
        Inductive iris window cube range ``(w0, w1)`` in base lattice units
        (default ``(2, 6)``).

    Returns
    -------
    IrisCavity
        Mesh, materials, port planes, Dirichlet parameter masks, and dimensions.
    """
    a = 22.86e-3
    r = int(refine)
    if r <= 0:
        raise ValueError("refine must be a positive integer")
    nx = 9 * r
    ny = 3 * r
    n_feed = 6 * r
    n_iris = r
    n_cav = 8 * r
    nz = 2 * n_feed + 2 * n_iris + n_cav
    h = a / nx
    b = ny * h

    w0, w1 = int(window[0]), int(window[1])
    x_w0 = w0 * r * h
    x_w1 = w1 * r * h

    z1 = n_feed * h
    z2 = (n_feed + n_iris) * h
    z3 = (n_feed + n_iris + n_cav) * h
    z4 = (n_feed + 2 * n_iris + n_cav) * h
    z_total = nz * h

    def _tag_fn(xc, yc, zc):
        in_frame = (xc < 0.0) | (xc > a) | (yc < 0.0) | (yc > b)
        in_iris_z = ((zc > z1) & (zc < z2)) | ((zc > z3) & (zc < z4))
        in_win_x = (xc > x_w0) & (xc < x_w1)
        is_pec = in_frame | (in_iris_z & (~in_win_x))
        return np.where(is_pec, 0, 1)

    mesh0 = kuhn_mesh((nx + 2, ny + 2, nz), h, origin_m=(-h, -h, 0.0), tag=_tag_fn)
    nodes0 = mesh0.nodes
    cells0 = mesh0.cells
    tags0 = mesh0.cell_tags
    vol0 = mesh0.cell_volume

    tol = 1e-6 * h
    x, z = nodes0[:, 0], nodes0[:, 2]
    port_mask = (np.abs(z - 0.0) <= tol) | (np.abs(z - z_total) <= tol)
    in_z12 = (z >= z1 - tol) & (z <= z2 + tol)
    in_z34 = (z >= z3 - tol) & (z <= z4 + tol)
    out_win_x = (x <= x_w0 + tol) | (x >= x_w1 - tol)
    ir1 = in_z12 & out_win_x
    ir2 = in_z34 & out_win_x
    edge = (in_z12 | in_z34) & (np.abs(x - x_w1) <= tol)

    # Parameter 1: "cavity_length"
    mask_len = np.zeros((len(nodes0), 3), dtype=bool)
    val_len = np.zeros((len(nodes0), 3), dtype=float)
    mask_len[:, 0] = True
    mask_len[:, 1] = True
    z0_nodes = ir1 | (np.abs(z - 0.0) <= tol)
    z1_nodes = ir2 | (np.abs(z - z_total) <= tol)
    mask_len[z0_nodes | z1_nodes, 2] = True
    val_len[z1_nodes, 2] = 1.0

    # Parameter 2: "iris_gap"
    mask_gap = np.zeros((len(nodes0), 3), dtype=bool)
    val_gap = np.zeros((len(nodes0), 3), dtype=float)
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

    params = {
        "cavity_length": (mask_len, val_len),
        "iris_gap": (mask_gap, val_gap),
    }

    # Displace vacuum interior nodes that belong to no PEC cell and no port plane
    in_pec = np.zeros(len(nodes0), dtype=bool)
    in_pec[cells0[tags0 == 0].ravel()] = True
    movable = np.flatnonzero((~in_pec) & (~port_mask))
    nodes = nodes0.copy()
    if float(jitter) != 0.0 and movable.size > 0:
        rng = np.random.default_rng(seed)
        nodes[movable] += float(jitter) * h * rng.uniform(-1.0, 1.0, (movable.size, 3))

    mesh = SimplexMesh(nodes, cells0, tags0)
    if not np.array_equal(mesh.cells, cells0):
        raise ValueError("jitter caused tetrahedron orientation flip")
    if float(np.min(mesh.cell_volume / vol0)) < 0.3:
        raise ValueError("jitter reduced tetrahedron volume ratio below 0.3")

    materials = {0: "pec", 1: [1.0, 1.0]}
    port_planes = [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((0.0, 0.0, z_total), (0.0, 0.0, 1.0)),
    ]
    info = {
        "h_m": float(h),
        "a_m": float(a),
        "b_m": float(b),
        "z_iris_m": (float(z1), float(z2), float(z3), float(z4)),
        "z_total_m": float(z_total),
        "window_m": (float(x_w0), float(x_w1)),
        "cavity_length_m": float(z3 - z2),
        "iris_gap_m": float(x_w1 - x_w0),
    }
    return IrisCavity(
        mesh=mesh,
        materials=materials,
        port_planes=port_planes,
        params=params,
        info=info,
    )
