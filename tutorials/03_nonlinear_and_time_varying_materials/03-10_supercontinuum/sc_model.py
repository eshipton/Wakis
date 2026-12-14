# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Supercontinuum model for Tutorial 3.10: the Dudley-Genty-Coen photonic crystal fibre (PCF) benchmark.

Parameters (all from Melchert & Demircan, SoftwareX 20, 101232 (2022), Sec. 4 and Listing 1, CC BY 4.0;
the benchmark itself is Dudley, Genty & Coen, Rev. Mod. Phys. 78, 1135 (2006)):

* pump 835 nm, ``u0(t) = sqrt(P0) sech(t/t0)``, ``t0 = 28.4 fs``, ``P0 = 10 kW``;
* ``beta_2 .. beta_10`` Taylor coefficients at the pump (``BETA_FS_UM``, fs^n/um);
* ``gamma = 0.11 /W/m``; Blow-Wood Raman response ``f_R = 0.18``, ``tau_1 = 12.2 fs``, ``tau_2 = 32 fs``.

This module holds the closed-form theory used before any simulation (soliton order, fission length, dispersive-wave
phase matching, Raman self-frequency shift), the GNLSE references (reusing the RK4IP integrator
``studies/diamond-effective-host/gnlse_diamond.propagate``), quantum-noise seeding and the coherence |g12|, and the
fit of a lossless Lorentz host on the *discrete* 1D FIT dispersion relation (``host_model.k_discrete``).

Conventions: the GNLSE envelope uses ``A(t) = sum_Omega A_Omega exp(-i Omega t)`` (``A_t = fft(A_w)``), as in
``gnlse_diamond.propagate``; ``Omega = omega - omega_0``.  ``D(Omega) = beta(omega) - beta_0 - beta_1 Omega``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c, femto, hbar, micro, nano, pi
from scipy.optimize import brentq, least_squares

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
_STUDY = REPO / "studies" / "diamond-effective-host"
for _p in (str(_STUDY), str(REPO / "studies" / "nonlinear-periodic-soliton"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import host_model  # noqa: E402

# --- Benchmark parameters (Melchert & Demircan 2022, Sec. 4 / Listing 1) -------------------------------------
LAMBDA0_NM = 835.0
T0_FS = 28.4
P0_W = 1.0e4
GAMMA_W_M = 0.11
F_R = 0.18
TAU1_FS = 12.2
TAU2_FS = 32.0
# beta_n in fs^n / um, n = 2..10 (Listing 1 of Melchert & Demircan 2022)
BETA_FS_UM = (
    -1.1830e-2,
    8.1038e-2,
    -0.95205e-1,
    2.0737e-1,
    -5.3943e-1,
    1.3486,
    -2.5495,
    3.0524,
    -1.7140,
)
# Coherence study durations t0 [fs] and distance [m] (Melchert & Demircan 2022, Fig. 4: 28.4, 56.7, 85.0 fs, 10 cm)
COHERENCE_T0_FS = (28.4, 56.7, 85.0)
COHERENCE_Z_M = 0.10
BENCH_Z_M = 0.15  # Dudley benchmark length (15 cm)

OMEGA0 = 2.0 * pi * c / (LAMBDA0_NM * nano)


def betas_si() -> np.ndarray:
    """Taylor coefficients ``beta_2..beta_10`` [s^n/m] (index 0 is beta_2)."""
    return np.array([b * femto ** (n + 2) / micro for n, b in enumerate(BETA_FS_UM)])


def d_taylor(Omega: np.ndarray, betas: np.ndarray | None = None) -> np.ndarray:
    """Integrated dispersion ``D(Omega) = sum_n beta_n Omega^n / n!`` [1/m] of the PCF (Taylor series to 10th order)."""
    b = betas_si() if betas is None else np.asarray(betas, float)
    W = np.asarray(Omega, float)
    out = np.zeros_like(W)
    for k, bn in enumerate(b):
        n = k + 2
        out = out + bn * W**n / math.factorial(n)
    return out


def d1_taylor(Omega, betas=None):
    """``dD/dOmega`` [s/m] (group-delay difference per length relative to the pump)."""
    b = betas_si() if betas is None else np.asarray(betas, float)
    W = np.asarray(Omega, float)
    out = np.zeros_like(W)
    for k, bn in enumerate(b):
        n = k + 2
        out = out + bn * W ** (n - 1) / math.factorial(n - 1)
    return out


def d2_taylor(Omega, betas=None):
    """``beta_2(Omega)`` [s^2/m] from the Taylor series."""
    b = betas_si() if betas is None else np.asarray(betas, float)
    W = np.asarray(Omega, float)
    out = np.zeros_like(W)
    for k, bn in enumerate(b):
        n = k + 2
        out = out + bn * W ** (n - 2) / math.factorial(n - 2)
    return out


def soliton_numbers(t0_s: float = T0_FS * femto, p0_w: float = P0_W, beta2: float | None = None,
                    gamma: float = GAMMA_W_M) -> dict:
    """
    Soliton order and length scales of a sech pulse.

    ``L_D = t0^2/|beta2|``, ``L_NL = 1/(gamma P0)``, ``N = sqrt(L_D/L_NL)``, ``L_fiss = L_D/N`` (Dudley 2006 Eq. 13
    estimate), and the first ejected soliton of the ideal (Raman-free, beta3 = 0) fission of an integer-N soliton:
    duration ``t0/(2N - 1)`` and peak power ``(2N - 1)^2 P0 / N^2`` (inverse scattering of the sech initial
    condition; Satsuma & Yajima 1974).
    """
    b2 = float(betas_si()[0] if beta2 is None else beta2)
    l_d = t0_s**2 / abs(b2)
    l_nl = 1.0 / (gamma * p0_w)
    n_sol = math.sqrt(l_d / l_nl)
    n_int = max(1, int(round(n_sol)))
    return {
        "L_D_m": l_d,
        "L_NL_m": l_nl,
        "N": n_sol,
        "L_fiss_m": l_d / n_sol,
        "N_round": n_int,
        "t1_s": t0_s / (2 * n_int - 1),
        "P1_W": (2 * n_int - 1) ** 2 * p0_w / n_int**2,
        "t0_fwhm_s": 2.0 * math.acosh(math.sqrt(2.0)) * t0_s,
    }


def lam_nm(Omega):
    """Wavelength [nm] of detuning ``Omega`` [rad/s] from the pump."""
    return 2.0 * pi * c / (OMEGA0 + np.asarray(Omega, float)) / nano


def omega_of_lam(lam_nm_val):
    """Detuning ``Omega`` [rad/s] of wavelength [nm]."""
    return 2.0 * pi * c / (np.asarray(lam_nm_val, float) * nano) - OMEGA0


def zdw_nm(dfun2, lo_nm=500.0, hi_nm=1400.0, n=4000) -> list[float]:
    """Zero-dispersion wavelengths [nm] of a ``beta_2(Omega)`` function inside ``[lo_nm, hi_nm]``."""
    lam = np.linspace(lo_nm, hi_nm, n)
    W = omega_of_lam(lam)
    b2 = dfun2(W)
    roots = []
    for i in np.flatnonzero(np.sign(b2[:-1]) != np.sign(b2[1:])):
        r = brentq(dfun2, W[i], W[i + 1])
        roots.append(float(lam_nm(r)))
    return roots


def dw_phase_matching(dfun, d1fun, Omega_s: float = 0.0, gamma_ps: float = 0.0,
                      lo_nm: float = 380.0, hi_nm: float = 1600.0, n: int = 20000) -> list[float]:
    """
    Dispersive-wave wavelengths [nm] phase matched to a soliton at ``Omega_s`` [rad/s].

    Solves ``D(Omega) - D(Omega_s) - D'(Omega_s) (Omega - Omega_s) - gamma P_s / 2 = 0`` (soliton wavenumber
    ``beta(omega_s) + beta_1(omega_s)(omega - omega_s) + gamma P_s / 2``; Akhmediev & Karlsson 1995). The root
    at ``Omega = Omega_s`` (the soliton itself, only for ``gamma_ps = 0``) is excluded.
    """
    lam = np.linspace(lo_nm, hi_nm, n)
    W = omega_of_lam(lam)[::-1]
    d_s = float(dfun(np.array([Omega_s]))[0])
    d1_s = float(d1fun(np.array([Omega_s]))[0])

    def f(x):
        x = np.atleast_1d(x)
        return dfun(x) - d_s - d1_s * (x - Omega_s) - 0.5 * gamma_ps

    v = f(W)
    roots = []
    for i in np.flatnonzero(np.sign(v[:-1]) != np.sign(v[1:])):
        r = brentq(lambda x: float(f(x)[0]), W[i], W[i + 1])
        if abs(r - Omega_s) > 0.02 * OMEGA0:
            roots.append(float(lam_nm(r)))
    return sorted(roots)


def raman_first_moment_s(f_r: float = F_R, tau1_s: float = TAU1_FS * femto, tau2_s: float = TAU2_FS * femto) -> float:
    """
    ``T_R = f_R int t h_R(t) dt`` [s] of the Blow-Wood response ``h_R ~ exp(-t/tau2) sin(t/tau1)``.

    Closed form: ``int t h_R dt = 2 tau1^2 tau2^2 ... `` evaluated numerically here to avoid algebra slips.
    """
    t = np.linspace(0.0, 40.0 * tau2_s, 400001)
    h = np.exp(-t / tau2_s) * np.sin(t / tau1_s)
    h /= np.trapezoid(h, t)
    return float(f_r * np.trapezoid(t * h, t))


def ssfs_rate_rad_s_per_m(t_s: float, beta2: float, t_r: float) -> float:
    """
    Raman self-frequency-shift rate ``dOmega/dz = -(8/15) |beta2| T_R / t_s^4`` [rad/s/m] of a fundamental soliton
    of duration ``t_s`` (first-moment approximation of the Raman response; Gordon 1986 for the full response).
    Derived in the tutorial from the moment equation of the GNLSE.
    """
    return -(8.0 / 15.0) * abs(beta2) * t_r / t_s**4


# --- Quantum noise and coherence ----------------------------------------------------------------------------------
def one_photon_per_mode_noise(n_t: int, dT: float, rng: np.random.Generator, omega0: float = OMEGA0) -> np.ndarray:
    """
    Spectral noise ``dA_Omega`` [sqrt(W)] of one photon per mode with random phase, in the ``A_t = fft(A_w)`` convention.

    For the periodic window ``T = n_t dT`` the energy of mode ``Omega_m`` is ``T |A_m|^2`` (Parseval with
    ``A_t = sum_m A_m exp(-i Omega_m t)``), so one photon ``hbar (omega0 + Omega_m)`` needs
    ``|A_m| = sqrt(hbar (omega0 + Omega_m) / T)``. Negative absolute frequencies get no noise.
    """
    T = n_t * dT
    Omega = 2.0 * pi * np.fft.fftfreq(n_t, d=dT)
    w = omega0 + Omega
    amp = np.sqrt(np.clip(hbar * w, 0.0, None) / T)
    phase = rng.uniform(0.0, 2.0 * pi, n_t)
    return amp * np.exp(1j * phase)


def g12(spectra: np.ndarray) -> np.ndarray:
    """
    Modulus of the first-order degree of coherence ``|g12(Omega)|`` over all distinct pairs (Dudley & Coen 2002):
    ``|<A_i* A_j>_{i != j}| / <|A|^2>``, computed with ``|sum A|^2 - sum |A|^2 = sum_{i != j} A_i* A_j``.
    """
    A = np.asarray(spectra)
    m = A.shape[0]
    s = A.sum(axis=0)
    p = (np.abs(A) ** 2).sum(axis=0)
    cross = (np.abs(s) ** 2 - p) / (m * (m - 1))  # real: sum_{i != j} A_i* A_j is Hermitian-symmetric
    mean_p = p / m
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.abs(cross) / mean_p
    return np.nan_to_num(out)


def weighted_coherence(g: np.ndarray, power: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Spectrally averaged coherence ``<|g12|> = int |g12| S dOmega / int S dOmega`` [-] (Dudley & Coen 2002)."""
    w = np.asarray(power, float)
    if mask is not None:
        w = np.where(mask, w, 0.0)
    return float(np.sum(g * w) / np.sum(w))


# --- Lorentz host on the discrete FIT dispersion --------------------------------------------------------------
def grid_dt(dz_m: float, courant: float = 0.9, dx_transverse_m: float = 1000e-9) -> float:
    """Time step [s] of the 1D periodic runs (Nx = Ny = 1 transverse cell of 1000 nm)."""
    return host_model.grid_dt(dz_m, dx_transverse_m, courant)


def host_from_params(x) -> dict:
    """``x = (eps_inf, de_ir, f_ir_THz, de_uv, f_uv_THz)`` -> host dict (lossless poles)."""
    eps_inf, de_ir, f_ir, de_uv, f_uv = (float(v) for v in x)
    return {
        "eps_inf": eps_inf,
        "poles": [
            {"delta_eps": de_ir, "omega_0_rad_s": 2 * pi * f_ir * 1e12, "gamma_rad_s": 0.0},
            {"delta_eps": de_uv, "omega_0_rad_s": 2 * pi * f_uv * 1e12, "gamma_rad_s": 0.0},
        ],
    }


def host_D(host: dict, Omega, dz: float, dt: float, discrete: bool = True) -> np.ndarray:
    """``D_host(Omega) = k(omega0 + Omega) - beta0 - beta1 Omega`` [1/m] on the grid (or continuous)."""
    if discrete:
        def kf(w):
            return host_model.k_discrete(host, w, dz, dt)
    else:
        def kf(w):
            return host_model.k_continuous(host, w)
    tc = host_model.taylor_coefficients(kf, OMEGA0)
    W = np.asarray(Omega, float)
    return kf(OMEGA0 + W) - tc["beta0"] - tc["beta1"] * W


def host_taylor(host: dict, dz: float, dt: float, discrete: bool = True) -> dict:
    """``beta_0..beta_4``, ``n0``, ``ng`` of the host at the pump (discrete or continuous relation)."""
    if discrete:
        def kf(w):
            return host_model.k_discrete(host, w, dz, dt)
    else:
        def kf(w):
            return host_model.k_continuous(host, w)
    tc = host_model.taylor_coefficients(kf, OMEGA0)
    tc["n0"] = tc["beta0"] * c / OMEGA0
    tc["ng"] = tc["beta1"] * c
    return tc


FIT_BAND_NM = (520.0, 1300.0)
W_BETA2 = 100.0
W_BETA3 = 30.0
HOST_BOUNDS = ([1.0, 0.0, 5.0, 0.0, 700.0], [3.5, 5.0, 300.0, 3.0, 4000.0])  # eps_inf, de_ir, f_ir THz, de_uv, f_uv THz


def fit_host(dz: float, dt: float, band_nm=FIT_BAND_NM, n_band: int = 240, w_beta2: float = W_BETA2,
             w_beta3: float = W_BETA3, discrete: bool = True, n_starts: int = 30, seed: int = 310) -> dict:
    """
    Least-squares fit of a lossless 2-pole Lorentz host to the PCF *integrated* dispersion ``D(Omega)``.

    Residuals (on the discrete FIT relation of the grid ``(dz, dt)`` unless ``discrete=False``):

    * ``(D_host - D_pcf) L_fiss`` over ``band_nm`` (phase error in rad per fission length);
    * ``w_beta2 (beta2_host/beta2_pcf - 1)`` and ``w_beta3 (beta3_host/beta3_pcf - 1)`` at the pump.

    ``D`` is the linear operator of the propagation equation and the quantity in the phase-matching condition, so it
    is fitted directly rather than ``beta_2``. A lossless Lorentz host cannot match a waveguide ``D`` everywhere (its
    permittivity is a Stieltjes function of ``W^2``; studies/diamond-effective-host/NOTES.md), so the weights trade
    the pump coefficients (soliton order, fission length) against the band (dispersive-wave position).
    """
    sol = soliton_numbers()
    lfiss = sol["L_fiss_m"]
    lam = np.linspace(band_nm[0], band_nm[1], n_band)
    W = omega_of_lam(lam)
    d_t = d_taylor(W)
    b = betas_si()

    def resid(x):
        h = host_from_params(x)
        d_h = host_D(h, W, dz, dt, discrete)
        if not np.all(np.isfinite(d_h)):
            return np.full(n_band + 2, 1e3)
        tc = host_taylor(h, dz, dt, discrete)
        r = (d_h - d_t) * lfiss
        return np.concatenate([r, [w_beta2 * (tc["beta2"] / b[0] - 1.0), w_beta3 * (tc["beta3"] / b[1] - 1.0)]])

    lo, hi = HOST_BOUNDS
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        x0 = [rng.uniform(lo_i, hi_i) for lo_i, hi_i in zip(lo, hi)]
        r = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    host = host_from_params(best.x)
    rr = resid(best.x)
    return {"host": host, "cost": float(best.cost), "x": best.x.tolist(), "dz_m": dz, "dt_s": dt,
            "band_nm": list(band_nm), "discrete": discrete,
            "max_band_phase_err_rad_per_Lfiss": float(np.max(np.abs(rr[:-2]))),
            "weights": {"beta2": w_beta2, "beta3": w_beta3}}


def host_summary(host: dict, dz: float, dt: float, discrete: bool = True) -> dict:
    """Pump coefficients, ZDW and phase-matched DW wavelengths [nm] of a host on a grid."""
    def D(W):
        return host_D(host, W, dz, dt, discrete)

    def d1(W):
        e = 1e-4 * OMEGA0
        return (D(np.asarray(W) + e) - D(np.asarray(W) - e)) / (2 * e)

    def d2(W):
        e = 2e-3 * OMEGA0
        return (D(np.asarray(W) + e) - 2 * D(np.asarray(W)) + D(np.asarray(W) - e)) / e**2

    tc = host_taylor(host, dz, dt, discrete)
    sol = soliton_numbers(beta2=tc["beta2"])
    return {
        "beta2_s2_m": tc["beta2"], "beta3_s3_m": tc["beta3"], "n0": tc["n0"], "ng": tc["ng"],
        "beta2_ratio": tc["beta2"] / betas_si()[0], "beta3_ratio": tc["beta3"] / betas_si()[1],
        "zdw_nm": zdw_nm(d2, 450, 1400), "N": sol["N"], "L_fiss_m": sol["L_fiss_m"],
        "dw_linear_nm": dw_phase_matching(D, d1, 0.0, 0.0),
        "dw_P0_nm": dw_phase_matching(D, d1, 0.0, GAMMA_W_M * P0_W),
        "dw_P1_nm": dw_phase_matching(D, d1, 0.0, GAMMA_W_M * sol["P1_W"]),
    }


# --- GNLSE references (RK4IP of studies/diamond-effective-host/gnlse_diamond.propagate) --------------------------
def time_grid(n_t: int = 2**13, window_s: float = 7.0e-12):
    """Periodic time grid [s] centred on 0 (Melchert & Demircan 2022: 7 ps, 2^13 points)."""
    t = (np.arange(n_t) - n_t // 2) * (window_s / n_t)
    return t, window_s / n_t


def raman_kernel(n_t: int, dT: float, tau1_s: float = TAU1_FS * femto, tau2_s: float = TAU2_FS * femto):
    """Causal Blow-Wood kernel ``h_R(n dT)`` normalised to unit area [1/s]."""
    tp = np.arange(n_t) * dT
    h = np.exp(-tp / tau2_s) * np.sin(tp / tau1_s)
    return h / (np.sum(h) * dT)


def run_gnlse(D, *, t0_s=T0_FS * femto, p0_w=P0_W, gamma=GAMMA_W_M, f_r=F_R, z_max=BENCH_Z_M, dz=10e-6,
              n_t=2**13, window_s=7.0e-12, p="standard", z_snap=(), noise_seed=None, t_shift_s=0.0,
              tau1_s=TAU1_FS * femto, tau2_s=TAU2_FS * femto, quiet_metrics=True):
    """
    Propagate ``sqrt(P0) sech((t - t_shift)/t0)`` (+ one photon per mode if ``noise_seed`` is given) with the GNLSE.

    ``D`` is either an array on the FFT grid or a callable ``D(Omega)``. Returns ``(t, Omega, out)`` where ``out`` is
    the dict of ``gnlse_diamond.propagate`` (``snapshots[z]['Aw']`` hold the spectra at ``z_snap``).
    """
    import gnlse_diamond as gd  # noqa: PLC0415

    t, dT = time_grid(n_t, window_s)
    Omega = 2.0 * pi * np.fft.fftfreq(n_t, d=dT)
    D_arr = D(Omega) if callable(D) else np.asarray(D)
    # absorber below 0.2 omega0 and above the Taylor validity (lambda < 350 nm): keep the RK4IP stiff part bounded
    A0 = np.sqrt(p0_w) / np.cosh((t - t_shift_s) / t0_s) + 0j
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        A0 = np.fft.fft(np.fft.ifft(A0) + one_photon_per_mode_noise(n_t, dT, rng))
    h = raman_kernel(n_t, dT, tau1_s, tau2_s) if f_r > 0 else None
    out = gd.propagate(A0, t, OMEGA0, D_arr, p, gamma, f_r, h, z_max, dz, z_save=z_max / 50,
                       z_snapshots_m=tuple(z_snap), t0=t0_s, trace_every_m=z_max / 100,
                       omega_trace_range_rad_fs=(-1.2, 2.2), n_omega_trace=1024,
                       t_trace_range_ps=(-0.5, 3.0), n_t_trace=700)
    return t, Omega, out


# --- Metrics shared by the GNLSE and FIT reductions -------------------------------------------------------------
LAM_GRID_NM = np.linspace(400.0, 1500.0, 1101)
DW_BAND_NM = (560.0, 700.0)  # normal-dispersion side of the ZDW (~780 nm) where the first DW lands
FWHM_PER_T0_SECH2 = 2.0 * math.acosh(math.sqrt(2.0))


def spectrum_on_lam(omega_abs: np.ndarray, s: np.ndarray, lam_grid_nm=LAM_GRID_NM) -> np.ndarray:
    """Interpolate a spectral density given on absolute angular frequency [rad/s] onto a wavelength grid [nm]."""
    w = np.asarray(omega_abs, float)
    keep = w > 0
    lam = 2 * pi * c / w[keep] / nano
    order = np.argsort(lam)
    return np.interp(lam_grid_nm, lam[order], np.asarray(s, float)[keep][order], left=0.0, right=0.0)


def to_db(s, ref):
    """``10 log10(s / ref)`` floored at -120 dB."""
    return 10.0 * np.log10(np.maximum(np.asarray(s, float) / ref, 1e-12))


def dw_peak_nm(lam_grid_nm, s_lin, band=DW_BAND_NM) -> float:
    """
    Wavelength [nm] of the highest *interior* local maximum of the spectrum inside the dispersive-wave band (NaN if
    the band only holds the monotonic tail of the pump spectrum).
    """
    sel = np.flatnonzero((lam_grid_nm >= band[0]) & (lam_grid_nm <= band[1]))
    s = np.asarray(s_lin, float)
    best, best_val = np.nan, -np.inf
    for i in sel[1:-1]:
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] > best_val:
            best, best_val = float(lam_grid_nm[i]), s[i]
    return best


def find_power_peaks(power, rel_height=0.2):
    """Indices of temporal peaks above ``rel_height`` of the maximum."""
    from scipy.signal import find_peaks  # noqa: PLC0415

    idx, _ = find_peaks(power, height=rel_height * float(np.max(power)))
    return idx if len(idx) else np.array([int(np.argmax(power))])


def _soliton_at(t, power, gated_spectrum, i):
    p = float(power[i])
    half = p / 2.0
    lo = i
    while lo > 0 and power[lo] > half:
        lo -= 1
    hi = i
    while hi < len(power) - 1 and power[hi] > half:
        hi += 1
    fwhm = float(t[hi] - t[lo])
    gate = np.exp(-(((t - t[i]) / max(2.0 * fwhm, 20e-15)) ** 8))
    w, s = gated_spectrum(gate)
    keep = w > 0
    wc = float(np.sum(w[keep] * s[keep]) / np.sum(s[keep]))
    return {"P_W": p, "t_s": float(t[i]), "fwhm_s": fwhm, "ts_s": fwhm / FWHM_PER_T0_SECH2,
            "omega_c": wc, "lam_c_nm": float(2 * pi * c / wc / nano)}


def strongest_soliton(t: np.ndarray, power: np.ndarray, gated_spectrum, mode: str = "strongest") -> dict:
    """
    Peak power [W], time [s], duration ``t_s = FWHM / 1.7627`` [s] and gated centre wavelength [nm] of a temporal peak:
    ``mode='strongest'`` the most intense one; ``mode='reddest'`` the peak above 20 % of the maximum with the longest
    gated centre wavelength (after fission: the first ejected soliton, which carries the largest Raman shift).
    ``gated_spectrum(gate)`` returns ``(omega_abs, S)`` of the field multiplied by ``gate(t)``.
    """
    if mode == "strongest":
        return _soliton_at(t, power, gated_spectrum, int(np.argmax(power)))
    cands = [_soliton_at(t, power, gated_spectrum, int(i)) for i in find_power_peaks(power)]
    return max(cands, key=lambda d: d["lam_c_nm"])


def dw_centroid_nm(lam_grid_nm, s_lin, band=DW_BAND_NM) -> float:
    """Power-weighted mean wavelength [nm] of the spectrum inside the dispersive-wave band."""
    sel = (lam_grid_nm >= band[0]) & (lam_grid_nm <= band[1])
    s = np.asarray(s_lin, float)[sel]
    return float(np.sum(lam_grid_nm[sel] * s) / np.sum(s))


def gordon_rate(ts_s: float, beta2: float, f_r=F_R, tau1_s=TAU1_FS * femto, tau2_s=TAU2_FS * femto) -> float:
    """
    Raman self-frequency shift rate ``dOmega/dz`` [rad/s/m] of a fundamental sech soliton of duration ``ts`` with the
    *full* Blow-Wood response (moment equation of the GNLSE):

        dOmega/dz = -(gamma f_R / E) int Omega Im H_R(Omega) |I~(Omega)|^2 dOmega / (2 pi),

    with ``I~ = pi Ps ts^2 Omega / sinh(pi Omega ts / 2)``, ``E = 2 Ps ts`` and ``gamma Ps = |beta2| / ts^2``. Its
    small-``Omega`` limit is ``-(8/15)|beta2| T_R / ts^4`` (``ssfs_rate_rad_s_per_m``).
    """
    wr2 = 1.0 / tau1_s**2 + 1.0 / tau2_s**2
    W = np.linspace(1e9, 60.0 / ts_s, 200001)
    H = wr2 / (wr2 - W**2 - 2j * W / tau2_s)
    ps_gamma = abs(beta2) / ts_s**2  # gamma Ps [1/m]
    i_tilde_over_ps = pi * ts_s**2 * W / np.sinh(np.minimum(pi * W * ts_s / 2.0, 700.0))
    # gamma/E * |I~|^2 = gamma Ps^2 |i~/Ps|^2 / (2 Ps ts) = (gamma Ps) |i~/Ps|^2 / (2 ts)
    integrand = W * H.imag * i_tilde_over_ps**2
    integral = 2.0 * np.trapezoid(integrand, W) / (2 * pi)  # even integrand: both signs of Omega
    return float(-f_r * ps_gamma * integral / (2.0 * ts_s))


FISSION_SEARCH_M = 0.015  # fission = maximum peak power within the first 15 mm (2 L_D/N of the PCF)


def track_rows(zs, t, powers, gated_fns, spec_lams, lock_after_m=None):
    """
    Soliton and dispersive-wave diagnostics at a sequence of distances (shared by the GNLSE and the FIT reductions).

    Until the maximum of the peak power within ``FISSION_SEARCH_M`` (fission) + 2 mm the strongest temporal peak is
    reported; afterwards the reddest peak above 20 % of the maximum (the first ejected, most Raman-shifted soliton).
    ``P_max_W`` is always the maximum power of the trace. Each row also holds the
    DW-band interior peak, centroid and energy fraction of the spectrum ``spec_lams[i]`` on ``LAM_GRID_NM``.
    """
    pk = np.array([np.max(p) for p in powers])
    early = np.flatnonzero(np.asarray(zs) <= FISSION_SEARCH_M)
    i_f = int(early[np.argmax(pk[early])]) if len(early) else int(np.argmax(pk))
    z_lock = zs[i_f] + 2e-3 if lock_after_m is None else lock_after_m
    rows = []
    s_ref = None
    band = (LAM_GRID_NM >= DW_BAND_NM[0]) & (LAM_GRID_NM <= DW_BAND_NM[1])
    for z, pw, gf, sl in zip(zs, powers, gated_fns, spec_lams):
        if s_ref is None:
            s_ref = np.max(sl)
        sol = strongest_soliton(t, pw, gf, mode="reddest" if z > z_lock else "strongest")
        sol["z_m"] = float(z)
        sol["P_max_W"] = float(np.max(pw))
        sol["dw_peak_nm"] = dw_peak_nm(LAM_GRID_NM, sl)
        sol["dw_centroid_nm"] = dw_centroid_nm(LAM_GRID_NM, sl)
        sol["dw_band_energy_frac"] = float(np.sum(sl[band]) / np.sum(sl))
        sol["dw_peak_dB"] = (float(to_db(sl[np.argmin(abs(LAM_GRID_NM - sol["dw_peak_nm"]))], s_ref))
                             if np.isfinite(sol["dw_peak_nm"]) else float("nan"))
        rows.append(sol)
    return rows


def slim_npz(path, z_stride: int = 4, t_block: int = 4, spec_stride: int = 2) -> None:
    """
    Shrink a ``*_reduced.npz`` / ``hostref_*.npz`` file for committing (idempotent, marked ``slim = 2``): spectra
    at every ``spec_stride``-th distance as float16 dB (0.03 dB resolution at -40 dB), power traces at every
    ``z_stride``-th distance as block maxima of ``t_block`` samples (peaks preserved).
    """
    d = dict(np.load(path))
    if int(d.get("slim", 0)) == 2:
        return
    z = np.asarray(d["z_m"])
    if int(d.get("slim", 0)) == 0:
        p = d["power_W"][::z_stride]
        n = (p.shape[1] // t_block) * t_block
        d["power_W"] = p[:, :n].reshape(p.shape[0], -1, t_block).max(axis=2).astype(np.float32)
        d["power_z_m"] = z[::z_stride]
        d["t_s"] = np.asarray(d["t_s"])[:n].reshape(-1, t_block).mean(axis=1)
    d["spec_dB"] = np.asarray(d["spec_dB"])[::spec_stride].astype(np.float16)
    d["z_m"] = z[::spec_stride]
    d["slim"] = np.array(2)
    np.savez_compressed(path, **d)
