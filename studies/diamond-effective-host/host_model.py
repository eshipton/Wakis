"""
Effective 1D host for the diamond waveguide: exact discrete FIT dispersion of a lossless Lorentz host.

For an E_x/H_y plane wave along z on the Yee/FIT grid (cell dz, step dt) in a medium whose ADE realises the
discrete permittivity eps_d (see `wakis.dispersive.Lorentz.chi_discrete`), the exact discrete dispersion is

    (2/dz) sin(k dz / 2) = sqrt(eps_c(W)) W / c,   W = (2/dt) sin(omega dt / 2),

where eps_c is the *continuous* Lorentz sum evaluated at the warped frequency W (lossless poles only):

    eps_c(W) = eps_inf + sum_j delta_eps_j w_j^2 / (w_j^2 - W^2).

So the grid realises k_d(omega) = (2/dz) arcsin(sqrt(eps_c(W)) W dz / (2 c)). All dispersion coefficients of the
effective host are derivatives of this k_d, never of the continuous k = omega sqrt(eps(omega)) / c.

Host dictionary format (also the "host" entry of results/host_*.json)::

    {"eps_inf": float, "poles": [{"delta_eps": float, "omega_0_rad_s": float, "gamma_rad_s": 0.0}, ...]}
"""

from __future__ import annotations

import numpy as np
from scipy.constants import c


def eps_continuous(host: dict, omega: np.ndarray) -> np.ndarray:
    """Continuous lossless Lorentz permittivity eps(omega) [-] of a host dict at angular frequency [rad/s]."""
    w = np.asarray(omega, dtype=float)
    eps = np.full_like(w, float(host["eps_inf"]))
    for p in host["poles"]:
        w0 = float(p["omega_0_rad_s"])
        eps = eps + float(p["delta_eps"]) * w0**2 / (w0**2 - w**2)
    return eps


def k_discrete(host: dict, omega: np.ndarray, dz: float, dt: float) -> np.ndarray:
    """
    Exact 1D FIT wavenumber k_d(omega) [rad/m] of the host on a grid (dz [m], dt [s]).

    Returns NaN where the mode does not propagate (eps_c(W) <= 0, i.e. a polariton gap, or the argument of the
    arcsin exceeds 1, i.e. beyond the grid cutoff).
    """
    w = np.asarray(omega, dtype=float)
    W = (2.0 / dt) * np.sin(0.5 * w * dt)
    eps = eps_continuous(host, W)
    s = np.sqrt(np.where(eps > 0.0, eps, np.nan)) * W * dz / (2.0 * c)
    s = np.where(s < 1.0, s, np.nan)
    return (2.0 / dz) * np.arcsin(s)


def k_continuous(host: dict, omega: np.ndarray) -> np.ndarray:
    """Continuous wavenumber omega sqrt(eps(omega)) / c [rad/m] (NaN in stop bands)."""
    w = np.asarray(omega, dtype=float)
    eps = eps_continuous(host, w)
    return w * np.sqrt(np.where(eps > 0.0, eps, np.nan)) / c


def taylor_coefficients(kfun, omega0: float, rel_step: float = 2.0e-3) -> dict:
    """
    beta_0..beta_4 [s^n/m] of a wavenumber function kfun(omega) at omega0 by 7-point central differences.

    The 7-point stencils are 6th-order accurate for beta_1, beta_2 and 4th-order for beta_3, beta_4.
    """
    h = float(rel_step) * float(omega0)
    k = np.asarray(kfun(omega0 + h * np.arange(-3, 4)), dtype=float)
    b1 = (-k[0] + 9 * k[1] - 45 * k[2] + 45 * k[4] - 9 * k[5] + k[6]) / (60 * h)
    b2 = (2 * k[0] - 27 * k[1] + 270 * k[2] - 490 * k[3] + 270 * k[4] - 27 * k[5] + 2 * k[6]) / (180 * h**2)
    b3 = (k[0] - 8 * k[1] + 13 * k[2] - 13 * k[4] + 8 * k[5] - k[6]) / (8 * h**3)
    b4 = (-k[0] + 12 * k[1] - 39 * k[2] + 56 * k[3] - 39 * k[4] + 12 * k[5] - k[6]) / (6 * h**4)
    return {"beta0": float(k[3]), "beta1": float(b1), "beta2": float(b2), "beta3": float(b3), "beta4": float(b4)}


def grid_dt(dz: float, dx_transverse: float, courant: float) -> float:
    """Time step [s] of the periodic soliton runs: courant / (c sqrt(2/dxt^2 + 1/dz^2)) (run_periodic_soliton)."""
    return float(courant) / (c * np.sqrt(2.0 / dx_transverse**2 + 1.0 / dz**2))
