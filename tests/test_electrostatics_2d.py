"""
Tests for `wakis.electrostatics` (2D FIT electrostatics on a cross-section grid).

Reference: two coplanar semi-infinite zero-thickness plates on y = 0 (gap g) between an isotropic
half-space above and a diagonal anisotropic half-space below. The conformal map
f(z) = (V_R - V_L)/pi arcsin(2z/g) is even in y, so it satisfies flux continuity on the gap line for
any pair of half-spaces; the anisotropic half-space follows from y' = y sqrt(eps_x/eps_y).
"""

import numpy as np
import pytest

from wakis.electrostatics import (
    coplanar_plates_field,
    coplanar_plates_potential,
    edge_fields_2d,
    edge_permittivity,
    electrostatic_energy_2d,
    laplacian_2d,
    solve_potential_2d,
)


def _plates(n_per_gap, eps_below=(27.9, 44.0), eps_ref_below=None, gap=2.0, extent=4.0):
    """FIT solve with analytic Dirichlet walls; returns max relative E_x error at y = -g/4."""
    up = (3.9, 3.9)
    eps_ref_below = eps_below if eps_ref_below is None else eps_ref_below
    n = int(round(n_per_gap * extent))
    L = extent * gap
    x = np.linspace(-L, L, 2 * n + 1)
    y = np.linspace(-L, L, 2 * n + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    above = np.broadcast_to((0.5 * (y[1:] + y[:-1]) > 0)[None, :], (x.size - 1, y.size - 1))
    ex, ey = edge_permittivity(
        x, y, np.where(above, up[0], eps_below[0]), np.where(above, up[1], eps_below[1])
    )
    fixed = np.zeros(X.shape, bool)
    fixed[0, :] = fixed[-1, :] = fixed[:, 0] = fixed[:, -1] = True
    fixed |= (np.abs(Y) < 1e-9) & (np.abs(X) >= gap / 2 - 1e-9)
    ref = coplanar_plates_potential(X, Y, gap, 1.0, 0.0, up, eps_ref_below)
    phi = solve_potential_2d(x, y, ex, ey, fixed, ref)
    Ex, _ = edge_fields_2d(x, y, phi)
    xm = 0.5 * (x[1:] + x[:-1])
    j = int(np.argmin(np.abs(y + 0.25 * gap)))
    sel = np.abs(xm) < 0.25 * gap
    Ea, _ = coplanar_plates_field(xm[sel], np.full(sel.sum(), y[j]), gap, 1.0, 0.0, up, eps_ref_below)
    return np.max(np.abs(Ex[sel, j] - Ea)) / np.max(np.abs(Ea))


def test_analytic_field_is_gradient_of_potential_and_integrates_to_voltage():
    """
    The closed-form field equals -grad of the closed-form potential (central differences, both
    half-spaces, anisotropic below), and E_x integrates to V_L - V_R across the gap.

    Mutation: dropping the sqrt(eps_x/eps_y) factor of E_y below breaks the gradient check by > 10 %.
    """
    up, dn = (3.9, 3.9), (27.9, 44.0)
    h = 1e-6
    pts = [(0.3, 0.4), (-0.7, -0.5), (1.6, -0.2), (-1.4, 0.9)]
    for x0, y0 in pts:
        Ex, Ey = coplanar_plates_field(x0, y0, 2.0, 1.0, 0.0, up, dn)
        dphidx = (coplanar_plates_potential(x0 + h, y0, 2.0, 1.0, 0.0, up, dn)
                  - coplanar_plates_potential(x0 - h, y0, 2.0, 1.0, 0.0, up, dn)) / (2 * h)
        dphidy = (coplanar_plates_potential(x0, y0 + h, 2.0, 1.0, 0.0, up, dn)
                  - coplanar_plates_potential(x0, y0 - h, 2.0, 1.0, 0.0, up, dn)) / (2 * h)
        assert abs(Ex + dphidx) < 1e-7 * max(1, abs(Ex))
        assert abs(Ey + dphidy) < 1e-7 * max(1, abs(Ey))
        if y0 < 0:
            s = np.sqrt(dn[0] / dn[1])
            assert abs(Ey / s + dphidy) > 0.1 * abs(dphidy)
    # integral of E_x over the gap line (Gauss-Chebyshev of the 1/sqrt singularity is exact)
    m = 64
    t = np.cos((2 * np.arange(1, m + 1) - 1) * np.pi / (2 * m))
    Ex_line, _ = coplanar_plates_field(t, np.zeros(m), 2.0, 1.0, 0.0, up, dn)
    integral = np.pi / m * np.sum(Ex_line * np.sqrt(1 - t**2))
    assert abs(integral - 1.0) < 1e-12


def test_coplanar_plates_converge_with_anisotropic_substrate():
    """
    FIT field at depth g/4 in the anisotropic half-space converges to the conformal-map field at
    first order: the r^(1/2) edge singularity of the potential pollutes the interior at O(h^(2*1/2))
    (Wahlbin's pollution estimate). Gate: error ratio per halving in [1.7, 2.3], error < 2 % at 40
    cells per gap.

    Mutation: comparing with the analytic field of an *isotropic* substrate (eps_x = eps_y) leaves
    an error > 5 % that does not decrease with refinement.
    """
    e = [_plates(n) for n in (10, 20, 40)]
    r = [e[0] / e[1], e[1] / e[2]]
    assert all(1.7 < q < 2.3 for q in r), (e, r)
    assert e[2] < 0.02
    bad = [_plates(n, eps_ref_below=(27.9, 27.9)) for n in (20, 40)]
    assert min(bad) > 0.05 and bad[1] > 0.8 * bad[0], bad


def test_energy_and_symmetry():
    """
    phi^T K phi / 2 equals the edge sum 1/2 eps E^2 dA (the FIT energy), K is symmetric with zero
    row sums (constants are in its kernel), and a fixed potential reproduces itself.
    """
    rng = np.random.default_rng(0)
    x = np.cumsum(np.r_[0, 0.5 + rng.random(9)])
    y = np.cumsum(np.r_[0, 0.5 + rng.random(7)])
    ecx = 1 + 5 * rng.random((x.size - 1, y.size - 1))
    ecy = 1 + 5 * rng.random((x.size - 1, y.size - 1))
    ex, ey = edge_permittivity(x, y, ecx, ecy)
    K = laplacian_2d(x, y, ex, ey)
    assert abs(K - K.T).max() < 1e-12 * abs(K).max()
    assert np.abs(K @ np.ones(K.shape[0])).max() < 1e-12 * abs(K).max()
    phi = rng.random((x.size, y.size))
    Ex, Ey = edge_fields_2d(x, y, phi)
    from scipy.constants import epsilon_0

    def dual(n):
        d = np.diff(n)
        return np.r_[0.5 * d[0], 0.5 * (d[1:] + d[:-1]), 0.5 * d[-1]]

    W = 0.5 * epsilon_0 * (np.sum(ex * Ex**2 * np.outer(np.diff(x), dual(y)))
                           + np.sum(ey * Ey**2 * np.outer(dual(x), np.diff(y))))
    assert abs(electrostatic_energy_2d(x, y, ex, ey, phi) - W) < 1e-12 * W
    fixed = np.ones_like(phi, bool)
    assert np.allclose(solve_potential_2d(x, y, ex, ey, fixed, phi), phi)
    with pytest.raises(ValueError):
        solve_potential_2d(x, y, ex, ey, np.zeros_like(phi, bool), phi)
