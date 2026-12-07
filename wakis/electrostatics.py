# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Two-dimensional electrostatics on a FIT cross-section grid.

The potential lives on the primary nodes of a tensor-product grid
``x[0..nx-1] x y[0..ny-1]``. The electric voltages are the node differences
along the primary edges (``e = -G phi``), the electric fluxes cross the dual
faces, and Gauss's law on the dual cells gives the discrete Poisson problem

    G^T M_eps G phi = 0,     M_eps = diag(eps0 eps_edge A_dual / L_edge),

i.e. the static limit of the same FIT operators that `SolverFIT3D` and
`wakis.mode_solver` use. Diagonal anisotropy enters through separate x- and
y-directed cell permittivities; the edge permittivity is the dual-area
average of the (up to) two cells that share the edge, which is the FIT
averaging rule for the field component tangential to the cell interfaces.

Nodes with a prescribed potential (electrodes, outer Dirichlet walls) are
eliminated; the remaining outer boundary is a natural (zero normal flux,
magnetic-wall) boundary. Because ``E = -G phi`` is a discrete gradient, it is
exactly curl-free on the FIT grid.

`coplanar_plates_field` is the analytic reference: two coplanar semi-infinite
plates of zero thickness on the plane ``y = 0`` separated by a gap, between
two (possibly anisotropic) half-spaces.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.constants import epsilon_0
from scipy.sparse.linalg import spsolve

__all__ = [
    "edge_permittivity",
    "laplacian_2d",
    "solve_potential_2d",
    "edge_fields_2d",
    "electrostatic_energy_2d",
    "coplanar_plates_potential",
    "coplanar_plates_field",
]


def _dual_lengths(nodes):
    """Dual-cell lengths at the nodes [m] (half cells at the two ends)."""
    d = np.diff(nodes)
    out = np.zeros(nodes.size)
    out[:-1] += 0.5 * d
    out[1:] += 0.5 * d
    return out


def edge_permittivity(x, y, eps_cell_x, eps_cell_y=None):
    """
    Edge permittivities of a 2D FIT grid from cell permittivities.

    Parameters
    ----------
    x, y : ndarray
        Node coordinates [m], strictly increasing, sizes ``nx`` and ``ny``.
    eps_cell_x : ndarray, shape (nx-1, ny-1)
        Relative permittivity along x of each primary cell [-].
    eps_cell_y : ndarray, shape (nx-1, ny-1), optional
        Relative permittivity along y [-]; defaults to ``eps_cell_x``.

    Returns
    -------
    eps_ex : ndarray, shape (nx-1, ny)
        Relative permittivity of the x-directed edges (between nodes
        ``(i, j)`` and ``(i+1, j)``): average of the cells ``(i, j-1)`` and
        ``(i, j)`` weighted by their half heights.
    eps_ey : ndarray, shape (nx, ny-1)
        Same for the y-directed edges.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ex = np.asarray(eps_cell_x, dtype=float)
    ey = ex if eps_cell_y is None else np.asarray(eps_cell_y, dtype=float)
    nx, ny = x.size, y.size
    if ex.shape != (nx - 1, ny - 1) or ey.shape != (nx - 1, ny - 1):
        raise ValueError("cell permittivities must have shape (nx-1, ny-1).")
    dx, dy = np.diff(x), np.diff(y)

    w = np.zeros((nx - 1, ny))
    acc = np.zeros((nx - 1, ny))
    acc[:, :-1] += ex * dy[None, :] / 2
    acc[:, 1:] += ex * dy[None, :] / 2
    w[:, :-1] += dy[None, :] / 2
    w[:, 1:] += dy[None, :] / 2
    eps_ex = acc / w

    w = np.zeros((nx, ny - 1))
    acc = np.zeros((nx, ny - 1))
    acc[:-1, :] += ey * dx[:, None] / 2
    acc[1:, :] += ey * dx[:, None] / 2
    w[:-1, :] += dx[:, None] / 2
    w[1:, :] += dx[:, None] / 2
    eps_ey = acc / w
    return eps_ex, eps_ey


def laplacian_2d(x, y, eps_ex, eps_ey):
    """
    FIT stiffness matrix ``K = G^T M_eps G`` [F/m per unit depth].

    Node ``(i, j)`` has the flat index ``i + nx * j``. ``phi^T K phi`` equals
    twice the electrostatic energy per unit length (``W' = phi^T K phi / 2``).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nx, ny = x.size, y.size
    dx, dy = np.diff(x), np.diff(y)
    dual_x, dual_y = _dual_lengths(x), _dual_lengths(y)

    # gradient along x: (nx-1)*ny edges
    Dx = sp.diags([-np.ones(nx - 1), np.ones(nx - 1)], [0, 1], shape=(nx - 1, nx))
    Gx = sp.kron(sp.identity(ny), Dx, format="csr")
    Dy = sp.diags([-np.ones(ny - 1), np.ones(ny - 1)], [0, 1], shape=(ny - 1, ny))
    Gy = sp.kron(Dy, sp.identity(nx), format="csr")

    cx = epsilon_0 * np.asarray(eps_ex) * dual_y[None, :] / dx[:, None]
    cy = epsilon_0 * np.asarray(eps_ey) * dual_x[:, None] / dy[None, :]
    Mx = sp.diags(cx.ravel("F"))
    My = sp.diags(cy.ravel("F"))
    return (Gx.T @ Mx @ Gx + Gy.T @ My @ Gy).tocsr()


def solve_potential_2d(x, y, eps_ex, eps_ey, fixed_mask, fixed_values):
    """
    Solve the discrete Laplace problem with prescribed node potentials.

    Parameters
    ----------
    x, y : ndarray
        Node coordinates [m].
    eps_ex, eps_ey : ndarray
        Edge relative permittivities from `edge_permittivity` [-].
    fixed_mask : ndarray of bool, shape (nx, ny)
        Nodes with a prescribed potential (conductors, Dirichlet walls).
    fixed_values : ndarray, shape (nx, ny)
        Potentials [V] on the fixed nodes (ignored elsewhere).

    Returns
    -------
    phi : ndarray, shape (nx, ny)
        Node potential [V]. Nodes not fixed and on the outer boundary obey the
        natural zero-flux condition.
    """
    nx, ny = np.size(x), np.size(y)
    fixed = np.asarray(fixed_mask, dtype=bool).ravel("F")
    if fixed.size != nx * ny:
        raise ValueError("fixed_mask must have shape (nx, ny).")
    if not fixed.any():
        raise ValueError("At least one node must have a prescribed potential.")
    vals = np.asarray(fixed_values, dtype=float).ravel("F")
    K = laplacian_2d(x, y, eps_ex, eps_ey)
    free = ~fixed
    phi = np.where(fixed, vals, 0.0)
    rhs = -K[free][:, fixed] @ phi[fixed]
    phi[free] = spsolve(K[free][:, free].tocsc(), rhs)
    return phi.reshape((nx, ny), order="F")


def edge_fields_2d(x, y, phi):
    """
    Electric field on the primary edges, ``E = -G phi / L`` [V/m].

    Returns
    -------
    Ex : ndarray, shape (nx-1, ny)
        At the x-edge midpoints ``((x_i + x_{i+1})/2, y_j)``.
    Ey : ndarray, shape (nx, ny-1)
        At the y-edge midpoints.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    phi = np.asarray(phi, dtype=float)
    Ex = -np.diff(phi, axis=0) / np.diff(x)[:, None]
    Ey = -np.diff(phi, axis=1) / np.diff(y)[None, :]
    return Ex, Ey


def electrostatic_energy_2d(x, y, eps_ex, eps_ey, phi):
    """Electrostatic energy per unit length ``W' = phi^T K phi / 2`` [J/m]."""
    K = laplacian_2d(x, y, eps_ex, eps_ey)
    p = np.asarray(phi, dtype=float).ravel("F")
    return 0.5 * float(p @ (K @ p))


def _stretched(y, eps_x_above, eps_y_above, eps_x_below, eps_y_below):
    """Map y to the isotropic coordinate |y'| = |y| sqrt(eps_x / eps_y) of its half-space."""
    y = np.asarray(y, dtype=float)
    s_up = np.sqrt(eps_x_above / eps_y_above)
    s_dn = np.sqrt(eps_x_below / eps_y_below)
    return np.where(y >= 0, y * s_up, -y * s_dn), np.where(y >= 0, s_up, s_dn)


def coplanar_plates_potential(
    x, y, gap, V_left, V_right, eps_above=(1.0, 1.0), eps_below=(1.0, 1.0)
):
    """
    Potential of two coplanar semi-infinite zero-thickness plates [V].

    The plates occupy ``y = 0, x <= -gap/2`` (potential ``V_left``) and
    ``y = 0, x >= gap/2`` (potential ``V_right``). In an isotropic medium the
    complex potential is ``f(z) = (V_right - V_left)/pi * arcsin(2 z/gap) +
    (V_left + V_right)/2`` (``z = x + i|y|``, principal branch), which is even
    in ``y``; its normal derivative therefore vanishes on the gap line, so the
    same potential satisfies the flux continuity across the plane ``y = 0``
    for any pair of half-spaces. In a diagonal anisotropic half-space
    ``(eps_x, eps_y)`` the substitution ``y' = y sqrt(eps_x / eps_y)`` maps
    ``eps_x phi_xx + eps_y phi_yy = 0`` to Laplace's equation.

    Parameters
    ----------
    x, y : array_like
        Evaluation points [m] (broadcast together).
    gap : float
        Plate separation [m].
    V_left, V_right : float
        Plate potentials [V].
    eps_above, eps_below : tuple of 2 float
        ``(eps_x, eps_y)`` of the half-spaces ``y > 0`` and ``y < 0`` [-].
    """
    a = 0.5 * gap
    yp, _ = _stretched(y, *eps_above, *eps_below)
    z = (np.asarray(x, dtype=float) + 1j * yp) / a
    f = (V_right - V_left) / np.pi * np.arcsin(z + 0j) + 0.5 * (V_left + V_right)
    return np.real(f)


def coplanar_plates_field(
    x, y, gap, V_left, V_right, eps_above=(1.0, 1.0), eps_below=(1.0, 1.0)
):
    """
    Electric field ``(E_x, E_y)`` [V/m] of `coplanar_plates_potential`.

    In the isotropic coordinates ``E_x - i E_y' = -(V_right - V_left) /
    (pi sqrt(a^2 - z^2))`` with ``a = gap/2``; on the gap line this is the
    familiar ``E_x = (V_left - V_right) / (pi sqrt(a^2 - x^2))``, which
    integrates to ``V_left - V_right`` across the gap.
    """
    a = 0.5 * gap
    yp, s = _stretched(y, *eps_above, *eps_below)
    z = np.asarray(x, dtype=float) + 1j * yp
    w = -(V_right - V_left) / np.pi / np.sqrt(a**2 - z**2 + 0j)
    # principal sqrt has the right sign in the closed upper half plane
    Ex = np.real(w)
    Ey_iso = -np.imag(w)  # E_y' = -dphi/dy'
    # E_y = -dphi/dy = -dphi/dy' * dy'/dy, with dy'/dy = +s above, -s below
    sign = np.where(np.asarray(y) >= 0, 1.0, -1.0)
    Ey = Ey_iso * s * sign
    return Ex, Ey
