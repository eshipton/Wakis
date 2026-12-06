# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Simulation and analysis core of Tutorial 3.1 (Kerr self-phase modulation).

One-dimensional (plane-wave) FIT runs of a Gaussian pulse in a lossless single-pole Lorentz host with an
instantaneous Kerr nonlinearity, in a periodic box, plus the three references the tutorial compares against:

* the dispersionless SPM solution ``A(L, T) = A(0, T) exp(-i phi_NL |A|^2 / |A_0|^2)`` (exp(+i w t) phasors, the
  Wakis convention; Agrawal writes the same with ``+i`` in the exp(-i w t) convention),
* a split-step envelope equation (GNLSE without Raman) that uses the exact dispersion relation of the discrete
  host and the exact discrete Kerr coupling ``dk/d(eps)`` per frequency (dispersion + self-steepening, no third
  harmonic), and
* the coupled-mode bound third harmonic ``|E_3|/|E_1| = kappa_3 |E_1|^2 / |Delta k|``.

Conventions
-----------
Real field ``E_x(z, t) = Re[A(z, t) exp(+i (w0 t - k z))]`` (Wakis exp(+i w t)), cycle-averaged intensity
``I = (1/2) c eps_0 n_0 |A|^2`` with the linear phase index ``n_0 = n(w0)`` of the host (poles included), Kerr
index ``n_2 = (3/4) chi3 / (c eps_0 n_0^2)`` (`wakis.nonlinear.chi3_to_n2`). The analytic signal of a recorded
trace (positive frequencies only) is ``a(t) = A(t) exp(+i w0 t)`` up to a constant phase, so the nonlinear phase
of a run is ``phi = arg(a_lin / a_nl)`` (positive for chi3 > 0). Gaussian pulse ``|A(T)| = A_0 exp(-T^2 / (2 T0^2))``
(Agrawal's ``T0``: intensity half width at 1/e, FWHM = 1.665 T0).

Everything here is plain NumPy/SciPy + `wakis`; no file I/O except in :func:`save_run`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time

import numpy as np
from scipy.constants import c as C0
from scipy.constants import epsilon_0 as EPS0
from scipy.constants import mu_0 as MU0
from scipy.signal import find_peaks

from wakis.dispersive import Lorentz
from wakis.nonlinear import KerrMaterial, chi3_to_n2

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

# --------------------------------------------------------------------------------------------------
# Host medium: lossless single Lorentz pole in the ultraviolet (a silica-like toy glass)
# --------------------------------------------------------------------------------------------------
WAVELENGTH_M = 1.55e-6  # pump vacuum wavelength
F0_HZ = C0 / WAVELENGTH_M
OMEGA0_RAD_S = 2.0 * np.pi * F0_HZ
K0_RAD_M = 2.0 * np.pi / WAVELENGTH_M
HOST_EPS_INF = 1.5
HOST_DELTA_EPS = 0.6
HOST_RES_WAVELENGTH_M = 300e-9  # pole at 300 nm: normal dispersion at 1550 nm, n(3 w0) > n(w0)
HOST_OMEGA_RES_RAD_S = 2.0 * np.pi * C0 / HOST_RES_WAVELENGTH_M
CHI3_M2_V2 = 2.0e-19  # Kerr susceptibility of the toy glass (exaggerated n2 * I, see the tutorial)
TRANSVERSE_CELL_M = 1.0e-6  # transverse cell of the 1 x 1 x Nz plane-wave grid (no transverse variation)


def host_pole() -> Lorentz:
    """Lossless Lorentz pole of the host."""
    return Lorentz(delta_eps=HOST_DELTA_EPS, omega_0=HOST_OMEGA_RES_RAD_S, gamma=0.0)


def host_material(chi3=CHI3_M2_V2, degeneracy_factor=1.0) -> KerrMaterial:
    """Kerr host: ``eps(w) = eps_inf + Lorentz`` plus instantaneous ``chi3`` (Newton per-edge update)."""
    return KerrMaterial(
        eps_inf=HOST_EPS_INF,
        chi3=chi3,
        poles=[host_pole()],
        method="newton",
        degeneracy_factor=degeneracy_factor,
    )


def host_eps(f_hz):
    """Continuous relative permittivity of the host at frequency ``f_hz`` [Hz]."""
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    return HOST_EPS_INF + np.real(host_pole().chi(w))


def host_index(f_hz):
    """Continuous refractive index ``n(f)`` of the host."""
    return np.sqrt(host_eps(f_hz))


def host_continuous_parameters(t0_s=100e-15):
    """Continuous-medium numbers at the pump: n0, n_g, beta2, Delta n(3 w0), dispersion length."""
    w0 = OMEGA0_RAD_S
    h = w0 * 1e-4

    def k_of(w):
        return w * host_index(w / (2 * np.pi)) / C0

    k1 = (k_of(w0 + h) - k_of(w0 - h)) / (2 * h)
    k2 = (k_of(w0 + h) - 2 * k_of(w0) + k_of(w0 - h)) / h**2
    n0 = float(host_index(F0_HZ))
    n3 = float(host_index(3 * F0_HZ))
    return {
        "n0": n0,
        "n_g": float(C0 * k1),
        "beta2_s2_m": float(k2),
        "n_3w0": n3,
        "delta_n_disp": n3 - n0,
        "dispersion_length_m": float(t0_s**2 / abs(k2)),
        "shock_factor": float(2.0 - C0 * k1 / n0),
        "n2_m2_w": float(chi3_to_n2(CHI3_M2_V2, n0=n0)),
    }


# --------------------------------------------------------------------------------------------------
# Discrete (Yee + ADE) dispersion of the host
# --------------------------------------------------------------------------------------------------
def discrete_eps(f_hz, dt_s):
    """Relative permittivity of the time-discrete Lorentz ADE at step ``dt_s``."""
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    return HOST_EPS_INF + np.real(host_pole().chi_discrete(w, dt_s))


def discrete_k(f_hz, dz_m, dt_s):
    """Exact wavenumber of the 1D Yee scheme in the host: ``sin(k dz/2) = sqrt(eps_d) dz/(c dt) sin(w dt/2)``."""
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    s = np.sqrt(discrete_eps(f_hz, dt_s)) * dz_m / (C0 * dt_s) * np.sin(0.5 * w * dt_s)
    return (2.0 / dz_m) * np.arcsin(np.clip(s, -1.0, 1.0))


def discrete_kerr_coupling(f_hz, dz_m, dt_s):
    """Exact ``dk_d / d eps`` [rad/m] of the discrete host (continuum limit ``k / (2 eps) = w / (2 n c)``)."""
    k = discrete_k(f_hz, dz_m, dt_s)
    return np.tan(0.5 * k * dz_m) / (discrete_eps(f_hz, dt_s) * dz_m)


def discrete_group_velocity(f_hz, dz_m, dt_s):
    """Group velocity ``dw/dk`` [m/s] of the discrete host."""
    f = float(f_hz)
    h = f * 1e-5
    dk = discrete_k(f + h, dz_m, dt_s) - discrete_k(f - h, dz_m, dt_s)
    return float(2.0 * np.pi * 2.0 * h / dk)


# --------------------------------------------------------------------------------------------------
# Run configuration
# --------------------------------------------------------------------------------------------------
@dataclass
class RunConfig:
    """One 1D FIT pulse run.

    Attributes
    ----------
    phi_target_rad : float
        Peak nonlinear phase ``k0 n2 I0 L`` [rad] that fixes the peak intensity ``I0`` (0 = linear run).
    length_m : float
        Propagation distance ``L`` [m] between launch and probe.
    t0_s : float
        Gaussian ``T0`` [s] (``|A| = A0 exp(-T^2 / (2 T0^2))``).
    cells_per_wavelength : float
        Cells per wavelength in the host at the pump, ``lambda0 / (n0 dz)``.
    courant : float
        ``c dt / dz`` (vacuum Courant number of the 1D grid; < 1 for stability).
    box_t0 : float
        Periodic box length in units of ``v_g T0``.
    chi3_m2_v2 : float
        Kerr susceptibility used to derive ``n2`` and ``I0``.
    chi3_sign : float
        +1 (self-focusing) or -1 (sign mutation; ``I0`` is still set from ``|chi3|``).
    degeneracy_factor : float
        Multiplier on chi3 in the update (4/3 = "drop the 3/4" mutation); ``I0`` is set without it.
    snapshot : bool
        Store the field ``E_x(z)`` at the end of the run.
    """

    phi_target_rad: float = 0.0
    length_m: float = 0.9e-3
    t0_s: float = 100e-15
    cells_per_wavelength: float = 40.0
    courant: float = 0.9
    box_t0: float = 10.0
    chi3_m2_v2: float = CHI3_M2_V2
    chi3_sign: float = 1.0
    degeneracy_factor: float = 1.0
    snapshot: bool = False
    name: str = "run"
    extra: dict = field(default_factory=dict)


def derived(cfg: RunConfig) -> dict:
    """Grid, time step, box, pulse and intensity numbers of ``cfg`` (no solver built)."""
    n0 = float(host_index(F0_HZ))
    dz = WAVELENGTH_M / (n0 * cfg.cells_per_wavelength)
    dt = cfg.courant * dz / C0
    vg = discrete_group_velocity(F0_HZ, dz, dt)
    nz = int(np.ceil(cfg.box_t0 * vg * cfg.t0_s / dz))
    box = nz * dz
    n2 = float(chi3_to_n2(cfg.chi3_m2_v2, n0=n0))
    i0 = cfg.phi_target_rad / (K0_RAD_M * n2 * cfg.length_m) if cfg.phi_target_rad > 0 else 0.0
    e0 = float(np.sqrt(2.0 * i0 / (C0 * EPS0 * n0))) if i0 > 0 else 1.0  # linear runs use 1 V/m
    t_arrive = cfg.length_m / vg
    t_window = box / vg
    n_steps = int(np.ceil((t_arrive + 0.5 * t_window) / dt)) + 2
    return {
        "n0": n0,
        "dz_m": dz,
        "dt_s": dt,
        "vg_m_s": vg,
        "nz": nz,
        "box_m": box,
        "n2_m2_w": n2,
        "peak_intensity_w_m2": i0,
        "e0_v_m": e0,
        "delta_n_peak": n2 * i0,
        "t_arrive_s": t_arrive,
        "t_window_s": t_window,
        "n_steps": n_steps,
        "k_d_rad_m": float(discrete_k(F0_HZ, dz, dt)),
    }


# --------------------------------------------------------------------------------------------------
# FIT run
# --------------------------------------------------------------------------------------------------
def build_solver(cfg: RunConfig, d: dict):
    """Build the periodic 1 x 1 x Nz `SolverFIT3D` filled with the Kerr host."""
    import wakis

    nz = d["nz"]
    grid = wakis.GridFIT3D(
        0.0, TRANSVERSE_CELL_M, 0.0, TRANSVERSE_CELL_M, 0.0, d["box_m"], 2, 2, nz + 1, verbose=0
    )
    solver = wakis.SolverFIT3D(
        grid,
        dt=d["dt_s"],
        bc_low=["periodic", "periodic", "periodic"],
        bc_high=["periodic", "periodic", "periodic"],
        bg=[HOST_EPS_INF, 1.0, 0.0],
        verbose=0,
    )
    mat = host_material(
        chi3=cfg.chi3_sign * cfg.chi3_m2_v2, degeneracy_factor=cfg.degeneracy_factor
    )
    solver.add_nonlinear_material(mat, center=None, size=None)
    return solver


def launch_forward_pulse(solver, cfg: RunConfig, d: dict) -> float:
    """Seed a forward Gaussian pulse: ``E^0``, ``H^{-1/2}`` and the pole state ``p^0, p^{-1}``.

    The carrier uses the exact discrete wavenumber and impedance of the host at ``w0``, so the launch is a pure
    forward wave up to envelope corrections of order ``1 / (w0 T0)``. Returns the launch centre ``z_c`` [m].
    """
    nz, dz, dt = d["nz"], d["dz_m"], d["dt_s"]
    kd, vg, e0 = d["k_d_rad_m"], d["vg_m_s"], d["e0_v_m"]
    w0 = OMEGA0_RAD_S
    box = d["box_m"]
    z_c = 0.5 * box
    zt0 = vg * cfg.t0_s

    def env(z, t):
        rel = (z - z_c - vg * t + 0.5 * box) % box - 0.5 * box
        return e0 * np.exp(-0.5 * (rel / zt0) ** 2)

    z_e = np.arange(nz) * dz
    z_h = z_e + 0.5 * dz
    z_imp = MU0 * (np.sin(0.5 * w0 * dt) / dt) / (np.sin(0.5 * kd * dz) / dz)
    ex = env(z_e, 0.0) * np.cos(-kd * (z_e - z_c))
    hy = env(z_h, -0.5 * dt) / z_imp * np.cos(-0.5 * w0 * dt - kd * (z_h - z_c))
    ex_full = np.zeros(nz + 1)
    ex_full[:nz] = ex
    ex_full[nz] = ex[0]
    hy_full = np.zeros(nz + 1)
    hy_full[:nz] = hy
    for j in range(2):
        solver.E[0, j, :, "x"] = ex_full
        solver.H[0, j, :, "y"] = hy_full

    g = solver._nonlinear_groups[0]
    idx = np.asarray(g["idx"])
    n_nodes_xy = 4
    i_idx = idx % 2
    k_idx = (idx // n_nodes_xy) % (nz + 1)
    k_phys = np.where(k_idx == nz, 0, k_idx)
    active = ((idx // solver.N) == 0) & (i_idx < 1)
    z_edge = k_phys * dz
    chi_d = float(np.real(host_pole().chi_discrete(w0, dt)))
    p0 = np.where(active, chi_d * env(z_edge, 0.0) * np.cos(-kd * (z_edge - z_c)), 0.0)
    pm1 = np.where(active, chi_d * env(z_edge, -dt) * np.cos(-w0 * dt - kd * (z_edge - z_c)), 0.0)
    alpha, xi, zeta, _, _ = g["lorentz"][0]
    g["lorentz"][0] = (alpha, xi, zeta, p0, pm1)
    return z_c


def run_fit(cfg: RunConfig, verbose: bool = False) -> dict:
    """Run one pulse and return the probe trace over one box period centred on the arrival at distance L."""
    from wakis.estimate import estimate, preflight

    t_start = time.perf_counter()
    d = derived(cfg)
    est = estimate((1, 1, d["nz"]), steps=d["n_steps"], nonlinear_edges=d["nz"], n_poles=1)
    problems = preflight(est, "n2-standard-8")
    if problems:
        raise MemoryError("; ".join(problems))
    solver = build_solver(cfg, d)
    z_c = launch_forward_pulse(solver, cfg, d)
    nz, dz, dt = d["nz"], d["dz_m"], d["dt_s"]
    z_probe = (z_c + cfg.length_m) % d["box_m"]
    k_probe = int(round(z_probe / dz)) % nz
    z_probe = k_probe * dz
    # distance actually travelled when the pulse centre passes the probe
    dist = (z_probe - z_c) % d["box_m"]
    dist += d["box_m"] * np.floor((cfg.length_m - dist) / d["box_m"] + 0.5)
    t_arr = dist / d["vg_m_s"]
    n_lo = int(np.floor((t_arr - 0.5 * d["t_window_s"]) / dt))
    n_win = int(round(d["t_window_s"] / dt))
    n_hi = n_lo + n_win
    flat = 0 + 2 * 0 + 4 * k_probe  # Fortran order, Ex block
    trace = np.zeros(n_win)
    for n in range(n_hi):
        solver.one_step()
        if n + 1 >= n_lo + 1 and n + 1 <= n_hi:
            trace[n - n_lo] = solver.E.array[flat]
    t = (np.arange(n_win) + n_lo + 1) * dt - t_arr
    out = {
        "config": asdict(cfg),
        "derived": d,
        "distance_m": float(dist),
        "z_probe_m": float(z_probe),
        "t_rel_s": t,
        "ex_v_m": trace,
        "wall_time_s": time.perf_counter() - t_start,
        "preflight_seconds": float(est.seconds),
    }
    if cfg.snapshot:
        out["snapshot_z_m"] = np.arange(nz) * dz
        out["snapshot_ex_v_m"] = np.asarray(solver.E[0, 0, :nz, "x"]).copy()
        out["snapshot_t_s"] = n_hi * dt
    if verbose:
        print(f"{cfg.name}: Nz={nz} steps={n_hi} wall={out['wall_time_s']:.1f}s")
    return out


# --------------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------------
def analytic_signal(x):
    """Analytic signal (positive frequencies doubled, negative removed) of a real trace."""
    n = len(x)
    X = np.fft.fft(x)
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[1 : (n + 1) // 2] = 2.0
    return np.fft.ifft(X * h)


def band_analytic(x, dt, f_lo, f_hi):
    """Analytic signal of the part of ``x`` with ``f_lo <= f < f_hi`` [Hz]."""
    n = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(n, dt)
    mask = (f >= f_lo) & (f < f_hi)
    return np.fft.ifft(np.where(mask, 2.0 * X, 0.0))


def fundamental_envelope(trace, dt):
    """Analytic signal of the fundamental band (0, 2 f0)."""
    return band_analytic(trace, dt, 1.0, 2.0 * F0_HZ)


def nonlinear_phase_profile(a_lin, a_nl, rel_floor=1e-3):
    """Unwrapped ``phi(t) = arg(a_lin / a_nl)`` inside the pulse (NaN where ``|a_lin|^2 < rel_floor * max``).

    The phase is unwrapped outward from the leading edge where ``phi ~ 0``.
    """
    p = np.abs(a_lin) ** 2
    inside = p >= rel_floor * p.max()
    i0, i1 = np.flatnonzero(inside)[[0, -1]]
    ph = np.unwrap(np.angle(a_lin[i0 : i1 + 1] / a_nl[i0 : i1 + 1]))
    ph -= 2.0 * np.pi * np.round(ph[0] / (2.0 * np.pi))
    out = np.full(len(a_lin), np.nan)
    out[i0 : i1 + 1] = ph
    return out


def peak_nonlinear_phase(a_lin, a_nl):
    """Maximum over the pulse of the nonlinear phase profile ``arg(a_lin / a_nl)`` [rad].

    The maximum, not the value at the linear peak time, because self-steepening delays the intensity peak by
    ``~3 (2 - n_g/n_0) phi / w0`` and carries its phase with it.
    """
    ph = nonlinear_phase_profile(a_lin, a_nl)
    return float(np.nanmax(ph) if np.nanmax(ph) >= -np.nanmin(ph) else np.nanmin(ph))


def power_spectrum(trace, dt, n_pad=2**18):
    """One-sided power spectrum ``|E(f)|^2`` [arb.] of a real trace, zero-padded to ``n_pad`` samples."""
    n_pad = max(n_pad, len(trace))
    X = np.fft.rfft(trace, n=n_pad)
    f = np.fft.rfftfreq(n_pad, dt)
    return f, np.abs(X) ** 2


def envelope_spectrum(a, dt, n_pad=2**16):
    """Power spectrum of an analytic signal ``a(t) ~ A exp(+i w0 t)`` vs physical frequency [Hz]."""
    n_pad = max(n_pad, len(a))
    X = np.fft.fft(a, n=n_pad)
    f = np.fft.fftfreq(n_pad, dt)
    order = np.argsort(f)
    return f[order], np.abs(X[order]) ** 2


def analytic_spm_signal(a_lin, phi_max_rad):
    """Dispersionless SPM applied to a (linearly propagated) analytic signal: ``a exp(-i phi |a|^2/|a|_max^2)``."""
    p = np.abs(a_lin) ** 2
    return a_lin * np.exp(-1j * phi_max_rad * p / p.max())


def spectral_peaks(f_hz, p, f_center_hz, half_band_hz, rel_prominence=0.02):
    """Local maxima of a spectrum inside ``f_center +- half_band`` with prominence >= ``rel_prominence * max``.

    Returns the peak frequencies [Hz] (ascending) and heights (normalized to the band maximum).
    """
    m = np.abs(f_hz - f_center_hz) <= half_band_hz
    fb, pb = f_hz[m], p[m] / p[m].max()
    idx, _ = find_peaks(pb, prominence=rel_prominence)
    # parabolic refinement of each maximum (removes the quantization of the FFT grid)
    y0, y1, y2 = pb[idx - 1], pb[idx], pb[idx + 1]
    den = y0 - 2 * y1 + y2
    off = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1.0), 0.0)
    return fb[idx] + off * (fb[1] - fb[0]), y1 - 0.25 * (y0 - y2) * off


def agrawal_peak_count(phi_max_rad):
    """Agrawal's estimate of the number of SPM spectral peaks, ``M ~ phi_max / pi + 1/2`` (rounded)."""
    return max(1, int(np.round(phi_max_rad / np.pi + 0.5)))


def rms_width(f_hz, p, f_center_hz, half_band_hz):
    """RMS spectral width [Hz] inside ``f_center +- half_band``."""
    m = np.abs(f_hz - f_center_hz) <= half_band_hz
    w = p[m] / p[m].sum()
    fm = np.sum(f_hz[m] * w)
    return float(np.sqrt(np.sum((f_hz[m] - fm) ** 2 * w)))


def bound_third_harmonic_ratio(e1_v_m, dz_m, dt_s, chi3=CHI3_M2_V2):
    """Coupled-mode bound third harmonic ``|E3|/|E1| = kappa_3 |E1|^2 / |Delta k|`` on the discrete host.

    ``kappa_3 = (dk_d/d eps)(3 w0) * chi3 / 4`` (the 1/4 of ``cos^3 = (3/4) cos + (1/4) cos 3x``) and
    ``Delta k = 3 k_d(w0) - k_d(3 w0)``.
    """
    kap3 = discrete_kerr_coupling(3 * F0_HZ, dz_m, dt_s) * chi3 / 4.0
    dk = 3.0 * discrete_k(F0_HZ, dz_m, dt_s) - discrete_k(3 * F0_HZ, dz_m, dt_s)
    return float(kap3 * e1_v_m**2 / abs(dk)), float(dk)


def bound_third_harmonic_exact(e1_v_m, dz_m=None, dt_s=None, chi3=CHI3_M2_V2):
    """Exact bound third harmonic ``|E3|/|E1|`` driven by ``P(3w) = (1/4) eps0 chi3 E1^3`` (no SVEA).

    The driven wave has wavenumber ``K = 3 k(w0)`` at frequency ``3 w0``; Maxwell's equations give
    ``E3 [eps(3 w0) - eps_K] = -(chi3/4) E1^3`` with ``eps_K`` the permittivity a free wave of wavenumber ``K`` at
    ``3 w0`` would need. Continuum: ``eps_K = n(w0)^2``; discrete (``dz_m``, ``dt_s`` given):
    ``eps_K = [sin(K dz/2) c dt / (dz sin(3 w0 dt/2))]^2``.
    """
    if dz_m is None:
        eps3 = float(host_eps(3 * F0_HZ))
        eps_k = float(host_eps(F0_HZ))
    else:
        eps3 = float(discrete_eps(3 * F0_HZ, dt_s))
        kk = 3.0 * discrete_k(F0_HZ, dz_m, dt_s)
        eps_k = float((np.sin(0.5 * kk * dz_m) * C0 * dt_s / (dz_m * np.sin(1.5 * OMEGA0_RAD_S * dt_s))) ** 2)
    return float(0.25 * chi3 * e1_v_m**2 / abs(eps3 - eps_k))


def envelope_linear_operator(f_hz, dz_m, dt_grid_s):
    """``k_d(w) - k_d(w0) - (w - w0)/v_g`` [rad/m] of the discrete host on the fundamental band (0 outside)."""
    f = np.asarray(f_hz, dtype=float)
    band = (f > 0) & (f < 2.0 * F0_HZ)
    fb = np.where(band, f, F0_HZ)
    vg = discrete_group_velocity(F0_HZ, dz_m, dt_grid_s)
    lin = discrete_k(fb, dz_m, dt_grid_s) - discrete_k(F0_HZ, dz_m, dt_grid_s) - 2 * np.pi * (fb - F0_HZ) / vg
    return np.where(band, lin, 0.0)


def back_propagate_linear(a_out, dt_s, distance_m, dz_m, dt_grid_s):
    """Undo linear propagation over ``distance_m`` of an analytic signal (moving frame, exact discrete host)."""
    f = np.fft.fftfreq(len(a_out), dt_s)
    lin = envelope_linear_operator(f, dz_m, dt_grid_s)
    return np.fft.ifft(np.fft.fft(a_out) * np.exp(+1j * lin * distance_m))


# --------------------------------------------------------------------------------------------------
# Envelope reference: split-step GNLSE on the discrete host (dispersion + exact Kerr coupling, no THG)
# --------------------------------------------------------------------------------------------------
def solve_envelope(a0, dt_s, length_m, dz_m, dt_grid_s, chi3=CHI3_M2_V2, n_steps=2000, dispersion=True,
                   self_steepening=True):
    """Propagate an analytic-signal envelope ``a0(t) = A(t) exp(+i w0 t)`` over ``length_m``.

    Model (exp(+i w t), frame moving at the discrete group velocity)::

        d a~(w)/dz = -i [k_d(w) - k_d(w0) - (w - w0)/v_g] a~(w) - i K(w) F[(3/4) chi3 |A|^2 A](w)

    with ``K(w) = dk_d/d eps`` of the discrete host (continuum ``w / (2 n c)``), i.e. the GNLSE with the exact
    1D self-steepening prefactor ``K(w)/K(w0)`` (``1 + (2 - n_g/n_0)(w - w0)/w0 + ...``). Symmetric split step
    (Strang), nonlinear substep by RK4 in the interaction picture is not needed at these step sizes.

    Parameters
    ----------
    a0 : complex ndarray
        Input analytic signal [V/m] sampled at ``dt_s`` (positive frequencies only).
    dt_s : float
        Sample spacing [s].
    length_m : float
        Propagation distance [m].
    dz_m, dt_grid_s : float
        FIT grid cell and step that define the discrete host.
    chi3 : float
        Kerr susceptibility [m^2/V^2].
    n_steps : int
        Split steps.
    dispersion, self_steepening : bool
        Switch the linear operator / the frequency dependence of ``K`` off (pure SPM when both are False).

    Returns
    -------
    complex ndarray
        Output analytic signal.
    """
    n = len(a0)
    f = np.fft.fftfreq(n, dt_s)
    pos = (f > 0) & (f < 2.0 * F0_HZ)  # fundamental band only: the envelope model has no third harmonic
    fpos = np.where(pos, f, F0_HZ)
    lin = envelope_linear_operator(f, dz_m, dt_grid_s)
    if not dispersion:
        lin = np.zeros_like(lin)
    kap = discrete_kerr_coupling(fpos, dz_m, dt_grid_s)
    if not self_steepening:
        kap = np.full_like(kap, discrete_kerr_coupling(F0_HZ, dz_m, dt_grid_s))
    lin = np.where(pos, lin, 0.0)
    kap = np.where(pos, kap, 0.0)
    h = length_m / n_steps
    half_lin = np.exp(-1j * lin * 0.5 * h)
    t = np.arange(n) * dt_s
    carrier = np.exp(1j * OMEGA0_RAD_S * t)

    def nl_rhs(X):
        a = np.fft.ifft(X)
        A = a / carrier
        p = np.fft.fft(0.75 * chi3 * np.abs(A) ** 2 * A * carrier)
        return -1j * kap * p

    X = np.fft.fft(a0)
    X = np.where(pos, X, 0.0)
    for _ in range(n_steps):
        X = X * half_lin
        k1 = nl_rhs(X)
        k2 = nl_rhs(X + 0.5 * h * k1)
        k3 = nl_rhs(X + 0.5 * h * k2)
        k4 = nl_rhs(X + h * k3)
        X = X + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        X = X * half_lin
    return np.fft.ifft(X)


# --------------------------------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------------------------------
def save_run(res: dict, path: Path) -> None:
    """Write a run as ``<path>.npz`` (float32 trace / snapshot) + ``<path>.json`` (scalars)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"t_rel_s": res["t_rel_s"], "ex_v_m": res["ex_v_m"].astype(np.float32)}
    if "snapshot_ex_v_m" in res:
        arrays["snapshot_z_m"] = res["snapshot_z_m"]
        arrays["snapshot_ex_v_m"] = res["snapshot_ex_v_m"].astype(np.float32)
    np.savez_compressed(f"{path}.npz", **arrays)
    meta = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    Path(f"{path}.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")


def load_run(path: Path) -> dict:
    """Inverse of :func:`save_run`."""
    path = Path(path)
    meta = json.loads(Path(f"{path}.json").read_text())
    with np.load(f"{path}.npz") as z:
        for k in z.files:
            meta[k] = np.asarray(z[k], dtype=float)
    return meta


# --------------------------------------------------------------------------------------------------
# Pair analysis (linear reference run + nonlinear run at the same grid, pulse and distance)
# --------------------------------------------------------------------------------------------------
def peak_time(t, a):
    """Time of the maximum of ``|a|^2`` with parabolic interpolation [s]."""
    p = np.abs(a) ** 2
    k = int(np.argmax(p))
    y0, y1, y2 = p[k - 1], p[k], p[k + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return float(t[k] + off * (t[1] - t[0]))


def spm_half_band_hz(phi_rad, t0_s):
    """Frequency half band that holds the SPM spectrum: 1.6 x the maximum chirp ``0.86 phi / T0`` (+ 3/T0)."""
    return 1.6 * 0.86 * abs(phi_rad) / (2 * np.pi * t0_s) + 3.0 / (2 * np.pi * t0_s)


def _r(x, sig=6):
    """Round an array to ``sig`` significant digits and return a list (compact JSON)."""
    return [float(f"{v:.{sig}g}") for v in np.asarray(x, dtype=float).ravel()]


def _spectrum_summary(a, dt, half_band, n_store=601):
    f, p = envelope_spectrum(a, dt)
    pk, h = spectral_peaks(f, p, F0_HZ, half_band)
    m = np.abs(f - F0_HZ) <= half_band
    grid = np.linspace(F0_HZ - half_band, F0_HZ + half_band, n_store)
    pg = np.interp(grid, f[m], p[m] / p[m].max())
    return {
        "peaks_offset_hz": (pk - F0_HZ).tolist(),
        "peak_heights": h.tolist(),
        "n_peaks": int(len(pk)),
        "outer_separation_hz": float(pk[-1] - pk[0]) if len(pk) > 1 else 0.0,
        "rms_width_hz": rms_width(f, p, F0_HZ, half_band),
        "half_band_hz": float(half_band),
        "power_norm": _r(pg, 5),
    }


def analyze_pair(lin: dict, nl: dict, gnlse_steps: int = 800, store_arrays: bool = True) -> dict:
    """Compare a nonlinear FIT run with the envelope ladder and the bound third harmonic.

    Returns scalars (phases, peak lists, delays, THG ratios) and, if ``store_arrays``, normalized spectra on a
    fixed offset grid for the figures.
    """
    d = nl["derived"]
    dt, dz = d["dt_s"], d["dz_m"]
    e0 = d["e0_v_m"]
    dist = float(nl["distance_m"])
    t = np.asarray(nl["t_rel_s"])
    cfg = nl["config"]
    t0 = cfg["t0_s"]
    al = fundamental_envelope(np.asarray(lin["ex_v_m"]), dt) * (e0 / lin["derived"]["e0_v_m"])
    an = fundamental_envelope(np.asarray(nl["ex_v_m"]), dt)
    ain = back_propagate_linear(al, dt, dist, dz, dt)
    i0 = d["peak_intensity_w_m2"]
    n2 = d["n2_m2_w"]
    phi_th = K0_RAD_M * n2 * i0 * dist
    chi3 = cfg["chi3_m2_v2"]  # references use the nominal material, mutations are in the FIT run only
    ladder = {
        "spm_discrete": solve_envelope(ain, dt, dist, dz, dt, chi3, gnlse_steps, dispersion=False,
                                       self_steepening=False),
        "self_steepening": solve_envelope(ain, dt, dist, dz, dt, chi3, gnlse_steps, dispersion=False),
        "gvd": solve_envelope(ain, dt, dist, dz, dt, chi3, gnlse_steps, self_steepening=False),
        "full_envelope": solve_envelope(ain, dt, dist, dz, dt, chi3, gnlse_steps),
    }
    analytic = analytic_spm_signal(ain, phi_th)
    ref_for = {"spm_discrete": ain, "self_steepening": ain, "gvd": al, "full_envelope": al}
    phases = {k: peak_nonlinear_phase(ref_for[k], v) for k, v in ladder.items()}
    phases["analytic"] = peak_nonlinear_phase(ain, analytic)
    phases["fit"] = peak_nonlinear_phase(al, an)

    k_pk = int(np.argmax(np.abs(an)))
    e1_pk = float(np.abs(an[k_pk]))
    a3 = band_analytic(np.asarray(nl["ex_v_m"]), dt, 2.0 * F0_HZ, 4.0 * F0_HZ)
    f_all, p_all = power_spectrum(np.asarray(nl["ex_v_m"]), dt, n_pad=2**16)
    e_fund = p_all[(f_all > 0) & (f_all < 2 * F0_HZ)].sum()
    e_th = p_all[(f_all >= 2 * F0_HZ) & (f_all < 4 * F0_HZ)].sum()

    # instantaneous-frequency offset at the leading edge t = -T0 (sign of the chirp, i.e. of n2)
    prof = nonlinear_phase_profile(al, an)
    k_lead = int(np.argmin(np.abs(t - (peak_time(t, al) - t0))))
    dphi_dt = (prof[k_lead + 1] - prof[k_lead - 1]) / (2 * dt)
    host = host_continuous_parameters(t0)

    out = {
        "name": cfg["name"],
        "phi_target_rad": cfg["phi_target_rad"],
        "phi_theory_rad": float(phi_th),
        "peak_intensity_w_m2": i0,
        "e0_v_m": e0,
        "delta_n_peak": d["delta_n_peak"],
        "distance_m": dist,
        "t0_s": t0,
        "cells_per_wavelength": cfg["cells_per_wavelength"],
        "degeneracy_factor": cfg["degeneracy_factor"],
        "chi3_sign": cfg["chi3_sign"],
        "phase_rad": phases,
        "phase_over_theory": {k: v / phi_th for k, v in phases.items()},
        "bound_th_ratio_predicted_discrete": bound_third_harmonic_exact(e1_pk, dz, dt, chi3),
        "bound_th_ratio_predicted_continuum": bound_third_harmonic_exact(e1_pk, chi3=chi3),
        "bound_th_ratio_measured": float(np.abs(a3[k_pk]) / e1_pk),
        "th_energy_fraction": float(e_th / e_fund),
        "peak_delay_fit_s": peak_time(t, an) - peak_time(t, al),
        "peak_delay_full_envelope_s": peak_time(t, ladder["full_envelope"]) - peak_time(t, al),
        "peak_delay_shock_formula_s": 3.0 * host["shock_factor"] * phi_th / OMEGA0_RAD_S,
        "leading_edge_freq_offset_hz": float(-dphi_dt / (2 * np.pi)),
        "fundamental_energy_ratio": float(np.sum(np.abs(an) ** 2) / np.sum(np.abs(al) ** 2)),
        "linear_peak_over_e0": float(np.abs(al).max() / e0),
        "agrawal_peak_count": agrawal_peak_count(phi_th),
        "wall_time_s": nl.get("wall_time_s"),
    }
    half = spm_half_band_hz(phi_th, t0)
    spectra = {"fit": an, "analytic": analytic, **ladder}
    out["spectra"] = {}
    for k, v in spectra.items():
        s = _spectrum_summary(v, dt, half)
        if not store_arrays:
            s.pop("power_norm")
        out["spectra"][k] = s
    if store_arrays:
        sl = slice(None, None, 8)
        out["time_s"] = _r(t[sl])
        out["intensity_fit_norm"] = _r(np.abs(an[sl]) / e0, 5)
        out["intensity_lin_norm"] = _r(np.abs(al[sl]) / e0, 5)
        out["phase_profile_fit_rad"] = _r(np.nan_to_num(prof[sl], nan=0.0), 5)
        out["th_envelope_norm"] = _r(np.abs(a3[sl]) / e0, 4)
        fw = (f_all > 0.2 * F0_HZ) & (f_all < 3.8 * F0_HZ)
        fs, ps = f_all[fw][::8], p_all[fw][::8]
        out["wide_spectrum_f_hz"] = _r(fs)
        out["wide_spectrum_db"] = _r(10 * np.log10(ps / ps.max() + 1e-30), 4)
    return out
