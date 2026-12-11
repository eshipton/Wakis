# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Device scale of Tutorial 3.12: the TE0 mode of a silicon strip waveguide (FIT mode solver) and its TPA
effective area, and the continuous-wave power transmission of a 1 cm wire with TPA and free carriers from the
coupled-amplitude model (Lin, Painter & Agrawal 2007, Eqs. 36 and 48 in the CW limit).

Model (power ``P`` [W], length ``z`` [m])::

    dP/dz = -(beta / A_TPA) P^2 - sigma_a N P,     N = tau_c beta P^2 / (2 hbar w A_TPA^2),

with ``sigma_a = 1.45e-21 m^2`` (Soref-Bennett, ``N_e = N_h = N``) and the TPA area defined from the FIT mode
normalised to 1 W as ``A_TPA = 1 / int_Si I_loc^2 dA``, ``I_loc = (1/2) c eps_0 n_Si |E_t|^2`` (transverse field
only, the FIT mode solver's output; the longitudinal ``E_z`` of a high-contrast wire is neglected, see Limits).
Carriers are taken as uniform over the core (fast diffusion over 0.1 um in ~ps), linear loss is set to zero.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as EPS0
from scipy.integrate import solve_ivp

import tpa_sim as sim
from wakis.templates.photonics import PHOTONIC_MATERIALS

N_SIO2 = PHOTONIC_MATERIALS["SiO2"]  # 1.444 (Malitson 1965)
CORE_W_M = 450e-9
CORE_H_M = 220e-9
LENGTH_M = 1.0e-2
SIGMA_A_M2 = (
    sim.SOREF_BENNETT_1550NM["fc_alpha_e_cm2"] + sim.SOREF_BENNETT_1550NM["fc_alpha_h_cm2"]
) * 1e-4


def strip_mode(h_m=10e-9, half_w_m=1.0e-6, half_h_m=0.8e-6):
    """TE0 mode of the Si strip in SiO2 on a uniform staircase mesh; returns a dict with n_eff, A_TPA, fields."""
    import wakis
    from wakis.mode_solver import solve_modes

    nx = int(round(2 * half_w_m / h_m))
    ny = int(round(2 * half_h_m / h_m))
    grid = wakis.GridFIT3D(
        -0.5 * nx * h_m, 0.5 * nx * h_m, -0.5 * ny * h_m, 0.5 * ny * h_m, 0.0, 3 * h_m, nx + 1, ny + 1, 4, verbose=0
    )
    s = wakis.SolverFIT3D(grid, bc_low=["pec", "pec", "periodic"], bc_high=["pec", "pec", "periodic"],
                          bg=[N_SIO2**2, 1.0, 0.0], verbose=0)
    # staircase: an edge is silicon when its midpoint lies in the core
    x, y = np.asarray(grid.x), np.asarray(grid.y)
    Nx, Ny, Nz = grid.Nx, grid.Ny, grid.Nz
    X, Y = np.meshgrid(x, y, indexing="ij")
    xm = np.concatenate([0.5 * (x[1:] + x[:-1]), [x[-1]]])
    ym = np.concatenate([0.5 * (y[1:] + y[:-1]), [y[-1]]])
    mids = [np.meshgrid(xm, y, indexing="ij"), np.meshgrid(x, ym, indexing="ij"), (X, Y)]
    ieps = np.asarray(s.ieps.toarray(), float).copy()
    N = s.N
    for comp, (MX, MY) in enumerate(mids):
        inside = (np.abs(MX) < 0.5 * CORE_W_M) & (np.abs(MY) < 0.5 * CORE_H_M)
        block = np.repeat(inside[:, :, None], Nz, axis=2).reshape(-1, order="F")
        ieps[comp * N : (comp + 1) * N] = np.where(
            block, 1.0 / (EPS0 * sim.N_SI**2), ieps[comp * N : (comp + 1) * N]
        )
    s.ieps.fromarray(ieps)
    s.update_tensors("ieps")
    modes = solve_modes(s, sim.F0_HZ, center=(0.0, 0.0, 1.5 * h_m), size=(np.inf, np.inf, 0.0), n_modes=2)
    m = max(modes, key=lambda mm: mm.neff)  # TE0: highest effective index of the 450 x 220 nm wire
    # collocate |E_t|^2 at cell centres
    eb, ec = m.e["b"], m.e["c"]  # Ex on (x_{i+1/2}, y_j), Ey on (x_i, y_{j+1/2})
    ex_c = 0.5 * (eb[:-1, :-1] + eb[:-1, 1:])
    ey_c = 0.5 * (ec[:-1, :-1] + ec[1:, :-1])
    xc = 0.5 * (x[1:] + x[:-1])
    yc = 0.5 * (y[1:] + y[:-1])
    XC, YC = np.meshgrid(xc, yc, indexing="ij")
    core = (np.abs(XC) < 0.5 * CORE_W_M) & (np.abs(YC) < 0.5 * CORE_H_M)
    e2 = np.abs(ex_c) ** 2 + np.abs(ey_c) ** 2
    dA = h_m * h_m
    I_loc = 0.5 * C0 * EPS0 * sim.N_SI * e2
    a_tpa = 1.0 / float(np.sum(I_loc[core] ** 2) * dA)
    # power fraction proxy: electric energy in the core
    eps_map = np.where(core, sim.N_SI**2, N_SIO2**2)
    gamma_core = float(np.sum((eps_map * e2)[core]) / np.sum(eps_map * e2))
    return {
        "h_m": h_m,
        "neff": float(m.neff),
        "a_tpa_m2": a_tpa,
        "core_energy_fraction": gamma_core,
        "x_m": xc,
        "y_m": yc,
        "e2_norm": e2 / e2.max(),
        "te_fraction": float(np.sum(np.abs(eb) ** 2) / (np.sum(np.abs(eb) ** 2) + np.sum(np.abs(ec) ** 2))),
    }


def cw_transmission(p_in_w, a_tpa_m2, *, beta=sim.BETA_TPA_M_W, tau_c=sim.CARRIER_LIFETIME_S, length_m=LENGTH_M):
    """CW output power [W] of the wire for input powers ``p_in_w`` with TPA (+ free carriers if ``tau_c > 0``)."""
    hw = sim.PHOTON_ENERGY_J

    def rhs(z, P):
        N = tau_c * beta * P**2 / (2 * hw * a_tpa_m2**2)
        return -(beta / a_tpa_m2) * P**2 - SIGMA_A_M2 * N * P

    out = []
    for p in np.atleast_1d(p_in_w):
        sol = solve_ivp(rhs, (0.0, length_m), [p], rtol=1e-10, atol=1e-14, method="LSODA")
        out.append(sol.y[0, -1])
    return np.asarray(out)


def study():
    """Mode at two meshes (convergence of A_TPA) and CW transmission curves for the summary."""
    modes = [strip_mode(h) for h in (20e-9, 10e-9)]
    a = modes[-1]["a_tpa_m2"]
    p_in = np.logspace(-2, 1, 31)
    p_tpa = cw_transmission(p_in, a, tau_c=0.0)
    p_fc = cw_transmission(p_in, a)
    closed = p_in / (1 + sim.BETA_TPA_M_W * LENGTH_M * p_in / a)
    fine = modes[-1]
    return {
        "core_w_m": CORE_W_M,
        "core_h_m": CORE_H_M,
        "length_m": LENGTH_M,
        "sigma_a_m2": SIGMA_A_M2,
        "modes": [{k: v for k, v in m.items() if not isinstance(v, np.ndarray)} for m in modes],
        "mode_map": {"x_m": fine["x_m"].tolist(), "y_m": fine["y_m"].tolist(),
                     "e2_norm": np.round(fine["e2_norm"], 4).tolist()},
        "p_in_w": p_in.tolist(),
        "p_out_tpa_w": p_tpa.tolist(),
        "p_out_tpa_closed_w": closed.tolist(),
        "p_out_tpa_fca_w": p_fc.tolist(),
        "max_rel_err_tpa_vs_closed": float(np.max(np.abs(p_tpa / closed - 1))),
    }
