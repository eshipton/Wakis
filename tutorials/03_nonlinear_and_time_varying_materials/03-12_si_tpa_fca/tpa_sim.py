# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Simulation and analysis core of Tutorial 3.12 (two-photon and free-carrier absorption in silicon).

One-dimensional (plane-wave) FIT runs of a Gaussian pulse at 1550 nm in bulk crystalline silicon with

* two-photon absorption (TPA) as the cubic conduction current ``J = kappa E^3``,
  ``kappa = (2/3) beta (eps_0 c n_0)^2`` (`wakis.nonlinear.KerrMaterial.tpa_kappa`),
* the Kerr index ``n_2`` (real ``chi^(3)``),
* TPA-generated electron-hole pairs ``dN/dt = p_TPA / (2 hbar w) - N / tau_c`` driving free-carrier
  absorption and dispersion with the Soref-Bennett 1550 nm coefficients.

The field is recorded at two probes a distance ``Delta L`` apart. The independent reference is a coupled-amplitude
(nonlinear Schroedinger type) model with TPA, FCA, FCD and Kerr (Lin, Painter & Agrawal 2007, Eqs. 47-49), solved
by split-step from the *recorded* probe-1 envelope to probe 2; its linear step uses the exact dispersion of the
1D Yee grid, so the remaining FIT-vs-reference difference is the nonlinear discretisation error.

Conventions: real field ``E_x = Re[a(t)]`` with ``a(t)`` the analytic signal (Wakis ``exp(+i w t)``), cycle-averaged
intensity ``I = (1/2) c eps_0 n_0 |a|^2``, plane-wave phase ``exp(+i (w t - k z))`` so an index increase
``Delta n`` adds ``-k_0 Delta n z`` to the phase. Gaussian pulse ``I(t) = I_0 exp(-t^2 / T_0^2)`` (Lin et al. Eq. 51).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as EPS0
from scipy.constants import h as H_PLANCK
from scipy.constants import mu_0 as MU0
from scipy.signal import lfilter

from wakis.nonlinear import SOREF_BENNETT_1550NM, KerrMaterial, n2_to_chi3
from wakis.dispersive import dispersive_lib

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

# --------------------------------------------------------------------------------------------------
# Material data (sources in the tutorial table)
# --------------------------------------------------------------------------------------------------
WAVELENGTH_M = 1.55e-6
F0_HZ = C0 / WAVELENGTH_M
OMEGA0_RAD_S = 2.0 * np.pi * F0_HZ
K0_RAD_M = 2.0 * np.pi / WAVELENGTH_M
PHOTON_ENERGY_J = H_PLANCK * C0 / WAVELENGTH_M
SI_MODEL = dispersive_lib["silicon"]  # Sellmeier of Salzberg & Villa (1957), wakis material library
N_SI = float(np.real(np.sqrt(SI_MODEL.epsilon(F0_HZ))))  # 3.4777 at 1550 nm
EPS_SI = N_SI**2
BETA_TPA_M_W = 0.5e-11  # 0.5 cm/GW: Lin, Painter & Agrawal 2007, Sec. 3.2 ("beta_T ~ 0.5 cm/GW")
NFOM = 0.3  # n2 / (lambda beta) of Si near 1.55 um: Lin et al. 2007, Sec. 2.2 ("only about 0.3")
N2_M2_W = NFOM * WAVELENGTH_M * BETA_TPA_M_W  # derived: 2.3e-18 m^2/W
CARRIER_LIFETIME_S = 1.0e-9  # "typically ~1 ns": Lin et al. 2007, Sec. 5
TRANSVERSE_CELL_M = 1.0e-6


def soref(sign_dn=1.0):
    """Soref-Bennett 1550 nm coefficients (``sign_dn = -1`` flips the sign of Delta n: a mutation)."""
    d = dict(SOREF_BENNETT_1550NM)
    d["fc_dn_e_cm3"] *= sign_dn
    d["fc_dn_h_coeff"] *= sign_dn
    return d


def fc_delta_n(N_m3, sign_dn=1.0):
    """Soref-Bennett ``Delta n(N)`` for ``N_e = N_h = N`` [1/m^3]."""
    s = SOREF_BENNETT_1550NM
    n = np.maximum(np.asarray(N_m3, float), 0.0) * 1e-6
    return -sign_dn * (s["fc_dn_e_cm3"] * n + s["fc_dn_h_coeff"] * n ** s["fc_dn_h_exp"])


def fc_delta_alpha(N_m3):
    """Soref-Bennett ``Delta alpha(N)`` [1/m] for ``N_e = N_h = N`` [1/m^3]."""
    s = SOREF_BENNETT_1550NM
    return (s["fc_alpha_e_cm2"] + s["fc_alpha_h_cm2"]) * np.asarray(N_m3, float) * 1e-6 * 100.0


# --------------------------------------------------------------------------------------------------
# Discrete 1D Yee dispersion (non-dispersive host)
# --------------------------------------------------------------------------------------------------
def discrete_eps(f_hz, dt_s, dispersive=True):
    """Relative permittivity of the time-discrete host (Lorentz ADE poles of the Si Sellmeier, or ``n_Si^2``)."""
    f = np.asarray(f_hz, dtype=float)
    if not dispersive:
        return np.full_like(f, EPS_SI)
    return np.real(SI_MODEL.epsilon_discrete(f, dt_s))


def discrete_k(f_hz, dz_m, dt_s, dispersive=True):
    """Exact wavenumber of the 1D Yee scheme: ``sin(k dz/2) = sqrt(eps_d(w)) dz / (c dt) sin(w dt/2)``."""
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    n = np.sqrt(np.maximum(discrete_eps(f_hz, dt_s, dispersive), 0.0))
    s = n * dz_m / (C0 * dt_s) * np.sin(0.5 * w * dt_s)
    return (2.0 / dz_m) * np.arcsin(np.clip(s, -1.0, 1.0))


def discrete_group_velocity(f_hz, dz_m, dt_s, dispersive=True):
    """Group velocity ``dw/dk`` [m/s] of the discrete grid."""
    f = float(f_hz)
    h = f * 1e-5
    dk = discrete_k(f + h, dz_m, dt_s, dispersive) - discrete_k(f - h, dz_m, dt_s, dispersive)
    return float(2.0 * np.pi * 2.0 * h / dk)


# --------------------------------------------------------------------------------------------------
# Run configuration
# --------------------------------------------------------------------------------------------------
@dataclass
class RunConfig:
    """One 1D FIT pulse run (bulk Si, 1550 nm).

    Attributes
    ----------
    peak_intensity_w_m2 : float
        Peak intensity ``I_0`` of the launched pulse [W/m^2].
    t0_s : float
        Gaussian ``T_0`` [s] (``I = I_0 exp(-t^2/T_0^2)``).
    probe1_m, probe2_m : float
        Distances of the two probes from the launch centre [m].
    cells_per_wavelength : float
        Cells per wavelength in silicon, ``lambda_0 / (n_Si dz)``.
    courant : float
        ``c dt / dz``.
    beta_tpa_m_w : float
        TPA coefficient in the FIT material [m/W] (0: linear mutation).
    n2_m2_w : float
        Kerr index in the FIT material [m^2/W].
    carrier_lifetime_s : float
        Free-carrier lifetime in the FIT material [s] (0: no free carriers).
    free_carriers : bool
        Use the Soref-Bennett FCA/FCD coefficients.
    wavelength_factor : float
        Multiplies the wavelength given to the material (2 = "wrong hbar w" mutation).
    sign_dn : float
        +1 physical, -1 flips the sign of the free-carrier index change (mutation).
    record_energy : bool
        Record field energy and absorbed energy for the energy balance.
    dispersive_host : bool
        Silicon Sellmeier as Lorentz ADE poles (default). ``False``: constant ``n_Si`` (used for the exact energy
        balance, whose leapfrog energy has no pole terms). Without dispersion, the third harmonic of the Kerr and
        TPA currents is phase matched and grows with grid refinement (see the notebook).
    """

    peak_intensity_w_m2: float = 2.0e15
    t0_s: float = 50e-15
    probe1_m: float = 20e-6
    probe2_m: float = 60e-6
    cells_per_wavelength: float = 20.0
    courant: float = 0.4  # the Sellmeier UV pole with eps_inf = 1 needs (w0 dt/2)^2 <= (1-C^2)/(eps_s-C^2)
    beta_tpa_m_w: float = BETA_TPA_M_W
    n2_m2_w: float = 0.0
    carrier_lifetime_s: float = 0.0
    free_carriers: bool = False
    wavelength_factor: float = 1.0
    sign_dn: float = 1.0
    record_energy: bool = False
    dispersive_host: bool = True
    name: str = "run"
    extra: dict = field(default_factory=dict)


def derived(cfg: RunConfig) -> dict:
    """Grid, time step, box and pulse numbers of ``cfg`` (no solver built)."""
    dz = WAVELENGTH_M / (N_SI * cfg.cells_per_wavelength)
    dt = cfg.courant * dz / C0
    vg = discrete_group_velocity(F0_HZ, dz, dt, cfg.dispersive_host)
    zt0 = vg * cfg.t0_s
    box = cfg.probe2_m + 12.0 * zt0
    nz = int(np.ceil(box / dz))
    box = nz * dz
    e0 = float(np.sqrt(2.0 * cfg.peak_intensity_w_m2 / (C0 * EPS0 * N_SI)))
    t_end = cfg.probe2_m / vg + 5.0 * cfg.t0_s
    n_steps = int(np.ceil(t_end / dt))
    return {
        "dz_m": dz,
        "dt_s": dt,
        "vg_m_s": vg,
        "nz": nz,
        "box_m": box,
        "z_launch_m": 6.0 * zt0,
        "e0_v_m": e0,
        "n_steps": n_steps,
        "k_d_rad_m": float(discrete_k(F0_HZ, dz, dt, cfg.dispersive_host)),
    }


def silicon(cfg: RunConfig) -> KerrMaterial:
    """FIT material of ``cfg``: Si with TPA, Kerr and (optionally) Soref-Bennett free carriers."""
    kw = dict(wavelength=WAVELENGTH_M * cfg.wavelength_factor)
    if cfg.free_carriers and cfg.carrier_lifetime_s > 0 and cfg.beta_tpa_m_w > 0:
        kw.update(carrier_lifetime=cfg.carrier_lifetime_s, **soref(cfg.sign_dn))
    if cfg.dispersive_host:
        kw.update(eps_inf=SI_MODEL.eps_inf, poles=list(SI_MODEL.poles))
    else:
        kw.update(eps_inf=EPS_SI)
    return KerrMaterial(
        chi3=float(n2_to_chi3(cfg.n2_m2_w, n0=N_SI)) if cfg.n2_m2_w else 0.0,
        beta_tpa=cfg.beta_tpa_m_w,
        method="newton",
        coupling="edge",
        **kw,
    )


def build_solver(cfg: RunConfig, d: dict):
    """Periodic 1 x 1 x Nz `SolverFIT3D` filled with silicon (a closed loop longer than the travel)."""
    import wakis

    grid = wakis.GridFIT3D(
        0.0, TRANSVERSE_CELL_M, 0.0, TRANSVERSE_CELL_M, 0.0, d["box_m"], 2, 2, d["nz"] + 1, verbose=0
    )
    solver = wakis.SolverFIT3D(
        grid,
        dt=d["dt_s"],
        bc_low=["periodic"] * 3,
        bc_high=["periodic"] * 3,
        bg=[SI_MODEL.eps_inf if cfg.dispersive_host else EPS_SI, 1.0, 0.0],
        verbose=0,
    )
    solver.add_nonlinear_material(silicon(cfg), center=None, size=None)
    return solver


def launch_forward_pulse(solver, cfg: RunConfig, d: dict) -> None:
    """Seed a forward Gaussian pulse (``E^0`` and ``H^{-1/2}``) with the exact discrete ``k`` and impedance."""
    nz, dz, dt = d["nz"], d["dz_m"], d["dt_s"]
    kd, vg, e0 = d["k_d_rad_m"], d["vg_m_s"], d["e0_v_m"]
    w0 = OMEGA0_RAD_S
    z_c = d["z_launch_m"]
    zt0 = vg * cfg.t0_s

    def env(z, t):
        # amplitude Gaussian exp(-x^2/(2 x0^2)) -> intensity exp(-x^2/x0^2)
        return e0 * np.exp(-0.5 * ((z - z_c - vg * t) / zt0) ** 2)

    z_e = np.arange(nz + 1) * dz
    z_h = z_e + 0.5 * dz
    z_imp = MU0 * (np.sin(0.5 * w0 * dt) / dt) / (np.sin(0.5 * kd * dz) / dz)
    ex = env(z_e, 0.0) * np.cos(-kd * (z_e - z_c))
    hy = env(z_h, -0.5 * dt) / z_imp * np.cos(-0.5 * w0 * dt - kd * (z_h - z_c))
    for j in range(2):
        solver.E[0, j, :, "x"] = ex
        solver.H[0, j, :, "y"] = hy
    if not cfg.dispersive_host:
        return
    # pole states p^0, p^(-1) of the forward wave (each pole: p = chi_d,k(w0) E)
    g = solver._nonlinear_groups[0]
    idx = np.asarray(g["idx"])
    k_idx = (idx // 4) % (nz + 1)
    active = (idx // solver.N) == 0
    active &= (idx % 2) == 0
    z_edge = k_idx * dz
    for k, pole in enumerate(SI_MODEL.poles):
        chi_d = float(np.real(pole.chi_discrete(w0, dt)))
        p0 = np.where(active, chi_d * env(z_edge, 0.0) * np.cos(-kd * (z_edge - z_c)), 0.0)
        pm1 = np.where(active, chi_d * env(z_edge, -dt) * np.cos(-w0 * dt - kd * (z_edge - z_c)), 0.0)
        alpha, xi, zeta, _, _ = g["lorentz"][k]
        g["lorentz"][k] = (alpha, xi, zeta, p0, pm1)


def leapfrog_energy(solver, E_n, H_mhalf):
    """Discrete energy ``W_n = 1/2 eps E^n.E^n + 1/2 mu H^(n-1/2).H^(n+1/2)`` [J] (call right after the
    step that produced ``H^(n+1/2)``); conserved exactly by lossless leapfrog, so
    ``W_0 = W_N + W_TPA + W_FCA`` to round-off (no Kerr energy term: use ``n2 = 0``)."""
    itA = solver.grid.itA.toarray()
    dA = np.divide(1.0, itA, out=np.zeros_like(itA), where=itA != 0)
    vE = solver.grid.L.toarray() * dA
    iA = solver.grid.iA.toarray()
    A = np.divide(1.0, iA, out=np.zeros_like(iA), where=iA != 0)
    vH = solver.grid.tL.toarray() * A
    ieps, imu = np.asarray(solver.ieps.toarray()), np.asarray(solver.imu.toarray())
    eps = np.where(ieps != 0, 1 / np.where(ieps != 0, ieps, 1), 0)
    mu = np.where(imu != 0, 1 / np.where(imu != 0, imu, 1), 0)
    return float(0.5 * np.sum(eps * E_n**2 * vE) + 0.5 * np.sum(mu * H_mhalf * solver.H.array * vH))


def _edge_flat(k: int) -> int:
    """Flat index of ``E_x(0, 0, k)`` in the 2 x 2 x (Nz+1) grid (Fortran order, x block)."""
    return 4 * int(k)


def run_fit(cfg: RunConfig, verbose: bool = False) -> dict:
    """Run one pulse; return the probe traces, carrier density at probe 2 and the energy balance."""
    from wakis.estimate import estimate, preflight

    t_start = time.perf_counter()
    d = derived(cfg)
    est = estimate((1, 1, d["nz"]), steps=d["n_steps"], nonlinear_edges=d["nz"], n_poles=0)
    problems = preflight(est, "n2-standard-8")
    if problems:
        raise MemoryError("; ".join(problems))
    solver = build_solver(cfg, d)
    launch_forward_pulse(solver, cfg, d)
    dz, dt = d["dz_m"], d["dt_s"]
    k1 = int(round((d["z_launch_m"] + cfg.probe1_m) / dz))
    k2 = int(round((d["z_launch_m"] + cfg.probe2_m) / dz))
    f1, f2 = _edge_flat(k1), _edge_flat(k2)
    g = solver._nonlinear_groups[0]
    idx = np.asarray(g["idx"])
    row2 = int(np.flatnonzero(idx == f2)[0]) if "fc_N" in g else None
    n = d["n_steps"]
    tr1 = np.zeros(n)
    tr2 = np.zeros(n)
    n2_trace = np.zeros(n) if row2 is not None else None
    w0_energy = None
    if cfg.record_energy:
        E_0, H_m = solver.E.array.copy(), solver.H.array.copy()
    for i in range(n):
        if cfg.record_energy and i == n - 1:
            absorbed = solver.get_nonlinear_absorbed_energy()
            E_N, H_mN = solver.E.array.copy(), solver.H.array.copy()
        solver.one_step()
        if cfg.record_energy and i == 0:
            w0_energy = leapfrog_energy(solver, E_0, H_m)
        tr1[i] = solver.E.array[f1]
        tr2[i] = solver.E.array[f2]
        if row2 is not None:
            n2_trace[i] = float(g["fc_N"][row2])
    out = {
        "config": asdict(cfg),
        "derived": d,
        "probe1_m": float(k1 * dz - d["z_launch_m"]),
        "probe2_m": float(k2 * dz - d["z_launch_m"]),
        "t_s": (np.arange(n) + 1) * dt,
        "ex1_v_m": tr1,
        "ex2_v_m": tr2,
        "wall_time_s": time.perf_counter() - t_start,
        "preflight_seconds": float(est.seconds),
    }
    if n2_trace is not None:
        out["carrier_density2_m3"] = n2_trace
        N_all = np.asarray(g["fc_N"])
        kk = (idx // 4) % (d["nz"] + 1)
        sel = ((idx // solver.N) == 0) & (idx % 2 == 0) & ((idx // 2) % 2 == 0)
        order = np.argsort(kk[sel])
        out["carrier_density_final_z_m"] = kk[sel][order] * dz - d["z_launch_m"]
        out["carrier_density_final_m3"] = N_all[sel][order]
    if cfg.record_energy:
        wN = leapfrog_energy(solver, E_N, H_mN)
        out["energy"] = {
            "initial_J": float(w0_energy),
            "final_J": float(wN),
            "tpa_J": absorbed["tpa"],
            "fca_J": absorbed["fca"],
            "imbalance_rel": float((w0_energy - wN - absorbed["tpa"] - absorbed["fca"]) / w0_energy),
        }
    if verbose:
        print(f"{cfg.name}: Nz={d['nz']} steps={n} wall={out['wall_time_s']:.1f}s")
    return out


# --------------------------------------------------------------------------------------------------
# Envelopes and the coupled-amplitude reference
# --------------------------------------------------------------------------------------------------
def fundamental_analytic(trace, dt):
    """Analytic signal of the fundamental band ``0 < f < 2 f_0`` (removes the 3 w0 components)."""
    n = len(trace)
    X = np.fft.fft(trace)
    f = np.fft.fftfreq(n, dt)
    return np.fft.ifft(np.where((f > 0) & (f < 2.0 * F0_HZ), 2.0 * X, 0.0))


def intensity(a):
    """Cycle-averaged intensity [W/m^2] of the analytic signal ``a`` [V/m] in silicon."""
    return 0.5 * C0 * EPS0 * N_SI * np.abs(a) ** 2


def carrier_density(I, dt, tau_c=CARRIER_LIFETIME_S, beta=BETA_TPA_M_W, hbar_w=PHOTON_ENERGY_J):
    """``N(t) = int beta I^2 / (2 hbar w) exp(-(t-t')/tau_c) dt'`` (exact exponential trapezoid) [1/m^3]."""
    G = beta * I**2 / (2.0 * hbar_w)
    N = np.zeros_like(G)
    if tau_c <= 0:
        return N
    q = np.exp(-dt / tau_c)
    # N_j = q N_(j-1) + (dt/2) (G_j + q G_(j-1)), N_0 = 0 (recursion as an IIR filter)
    N[1:] = lfilter([0.5 * dt, 0.5 * dt * q], [1.0, -q], G)[1:] - 0.5 * dt * G[0] * q ** np.arange(1, len(G))
    return N


def discrete_coupling(f_hz, dz_m, dt_s, dispersive=True):
    """Exact ``dk_d / d eps`` [rad/m] of the discrete grid, ``tan(k dz/2) / (eps_d dz)`` (continuum ``w/(2 n c)``)."""
    k = discrete_k(f_hz, dz_m, dt_s, dispersive)
    return np.tan(0.5 * k * dz_m) / (discrete_eps(f_hz, dt_s, dispersive) * dz_m)


def reference_propagate(
    a1,
    dt,
    distance_m,
    dz_grid_m,
    dt_grid_s,
    *,
    beta=BETA_TPA_M_W,
    n2=0.0,
    tau_c=0.0,
    sign_dn=1.0,
    n_steps=400,
    dispersive=True,
    spectral=True,
):
    """Split-step coupled-amplitude reference from probe 1 to probe 2.

    ``spectral=False``: the envelope model of Lin et al. (2007, Eqs. 47-49) in intensity units,
    ``da/dz = [-i k0 (n2 I + Delta n(N)) - (beta I + Delta alpha(N)) / 2] a``.

    ``spectral=True`` (default): the same physics with the exact frequency dependence of the coupling, i.e. a
    unidirectional propagation equation for the analytic signal,
    ``d a~/dz = -i K(w) F[Delta eps a] - K(w) / (eps_0 w) F[sigma a]``, with ``K = dk_d/d eps`` of the grid,
    ``Delta eps = 2 n0 n2 I + (n0 + Delta n)^2 - n0^2`` (Kerr and free-carrier polarisation) and
    ``sigma = eps_0 c n0 (beta I + Delta alpha)`` (TPA and free-carrier currents). Polarisations couple with
    ``K ~ w/(2nc)`` and currents with ``K/w ~ 1/(2nc)``: this keeps the self-steepening of the Kerr term and the
    ``Delta w / w`` energy change of free-carrier dispersion that the envelope model drops (both ``O(1/(w0 T0))``).

    ``N(t)`` follows `carrier_density` at every z; the linear step uses the exact 1D Yee wavenumber ``k_d(w)`` on
    the analytic signal (absolute time is kept).
    """
    n = len(a1)
    f = np.fft.fftfreq(n, dt)
    pos = f > 0
    fp = np.where(pos, np.abs(f), F0_HZ)
    kd = np.where(pos, discrete_k(fp, dz_grid_m, dt_grid_s, dispersive), 0.0)
    band = pos & (f < 2.0 * F0_HZ)  # the analytic-signal band; K diverges at the grid cut-off
    K = np.where(band, discrete_coupling(np.where(band, fp, F0_HZ), dz_grid_m, dt_grid_s, dispersive), 0.0)
    K_cur = K / (EPS0 * 2.0 * np.pi * fp)
    h = distance_m / n_steps
    lin_half = np.exp(-1j * kd * 0.5 * h)

    def rhs(a):
        I = intensity(a)
        if tau_c > 0:
            N = carrier_density(I, dt, tau_c=tau_c, beta=beta)
            dn = fc_delta_n(N, sign_dn)
            da = fc_delta_alpha(N)
        else:
            dn = np.zeros_like(I)
            da = 0.0
        if not spectral:
            return (-1j * K0_RAD_M * (n2 * I + dn) - 0.5 * (beta * I + da)) * a
        deps = 2.0 * N_SI * n2 * I + (N_SI + dn) ** 2 - N_SI**2
        sigma = EPS0 * C0 * N_SI * (beta * I + da)
        spec = -1j * K * np.fft.fft(deps * a) - K_cur * np.fft.fft(sigma * a)
        return np.fft.ifft(spec)

    a = np.asarray(a1, dtype=complex).copy()
    for _ in range(n_steps):
        a = np.fft.ifft(np.fft.fft(a) * lin_half)
        k1 = rhs(a)
        k2 = rhs(a + 0.5 * h * k1)
        k3 = rhs(a + 0.5 * h * k2)
        k4 = rhs(a + h * k3)
        a = a + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        a = np.fft.ifft(np.fft.fft(a) * lin_half)
    return a


def analyse(run: dict, *, beta=BETA_TPA_M_W, n2=0.0, tau_c=0.0, sign_dn=1.0, ref_steps=400, envelope_ref=True) -> dict:
    """Compare a FIT run with the coupled-amplitude reference and the pure-TPA closed form."""
    t = run["t_s"]
    dt = float(t[1] - t[0])
    d = run["derived"]
    a1 = fundamental_analytic(run["ex1_v_m"], dt)
    a2 = fundamental_analytic(run["ex2_v_m"], dt)
    dL = run["probe2_m"] - run["probe1_m"]
    a_ref = reference_propagate(
        a1, dt, dL, d["dz_m"], d["dt_s"], beta=beta, n2=n2, tau_c=tau_c, sign_dn=sign_dn, n_steps=ref_steps,
        dispersive=run["config"].get("dispersive_host", True),
    )
    if envelope_ref:  # the simpler envelope model of Lin et al. (no frequency-dependent coupling)
        a_env = reference_propagate(
            a1, dt, dL, d["dz_m"], d["dt_s"], beta=beta, n2=n2, tau_c=tau_c, sign_dn=sign_dn, n_steps=ref_steps,
            dispersive=run["config"].get("dispersive_host", True), spectral=False,
        )
    I1, I2, Iref = intensity(a1), intensity(a2), intensity(a_ref)
    U1, U2, Uref = (float(np.sum(x) * dt) for x in (I1, I2, Iref))  # fluences [J/m^2]
    out = {
        "delta_L_m": dL,
        "peak_I1_w_m2": float(I1.max()),
        "peak_I2_w_m2": float(I2.max()),
        "peak_Iref_w_m2": float(Iref.max()),
        "fluence1_j_m2": U1,
        "fluence2_j_m2": U2,
        "fluence_ref_j_m2": Uref,
        "fluence_T_fit": U2 / U1,
        "fluence_T_ref": Uref / U1,
        "rel_err_fluence": (U2 - Uref) / Uref,
        "rel_err_peak": float((I2.max() - Iref.max()) / Iref.max()),
        "envelope_rel_l2": float(np.linalg.norm(a2 - a_ref) / np.linalg.norm(a_ref)),
        "intensity_rel_l2": float(np.linalg.norm(I2 - Iref) / np.linalg.norm(Iref)),
        "beta_fit_peak_m_w": float((1.0 / I2.max() - 1.0 / I1.max()) / dL),
    }
    if envelope_ref:
        out["envelope_model_rel_l2"] = float(np.linalg.norm(a2 - a_env) / np.linalg.norm(a_env))
        out["envelope_model_fluence_T"] = float(np.sum(intensity(a_env)) * dt / U1)
    # pure-TPA closed form per time slice (exact when n2 = 0, no carriers, no dispersion)
    I_closed = I1 / (1.0 + beta * dL * I1)
    out["fluence_T_closed"] = float(np.sum(I_closed) * dt / U1)
    if "carrier_density2_m3" in run:
        N_fit = run["carrier_density2_m3"]
        N_ref = carrier_density(I2, dt, tau_c=tau_c, beta=beta)
        j = int(np.argmax(N_ref))
        out["N2_fit_end_m3"] = float(N_fit[-1])
        out["N2_ref_end_m3"] = float(N_ref[-1])
        out["N2_rel_err_end"] = float((N_fit[-1] - N_ref[-1]) / N_ref[-1])
        out["N2_ref_max_m3"] = float(N_ref[j])
    # spectral centroid shift (blue shift > 0)
    def centroid(a):
        A = np.abs(np.fft.fft(a)) ** 2
        f = np.fft.fftfreq(len(a), dt)
        return float(np.sum(f * A) / np.sum(A))

    out["centroid_shift_fit_hz"] = centroid(a2) - centroid(a1)
    out["centroid_shift_ref_hz"] = centroid(a_ref) - centroid(a1)
    return out, {"a1": a1, "a2": a2, "a_ref": a_ref}


# --------------------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------------------
def save_run(run: dict, path: Path, analysis: dict | None = None) -> None:
    """Save a run as ``path.json`` (scalars) + ``path.npz`` (arrays)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in run.items() if isinstance(v, np.ndarray)}
    scalars = {k: v for k, v in run.items() if not isinstance(v, np.ndarray)}
    if analysis is not None:
        scalars["analysis"] = analysis
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".json").write_text(json.dumps(scalars, indent=1, default=float))


def load_run(path: Path) -> dict:
    """Load a run saved by `save_run`."""
    path = Path(path)
    run = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as z:
        run.update({k: z[k] for k in z.files})
    return run
