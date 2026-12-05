"""
Common diagnostics for the Tutorial 3.3 production comparison (Maxwell FIT vs BFME/FME vs GNLSE).

Every code is reduced with the same functions so differences are physics, not post-processing:

- Field representation: a complex positive-frequency signal ``u(t)`` normalised to the launch
  amplitude (``|u| = 1`` at the input peak), in the ``exp(-i omega t)`` convention, on a uniform
  time grid. Real fields (Maxwell probe, BFME) go through :func:`analytic_from_real`; GNLSE
  envelopes enter as ``A / sqrt(P0)`` with a frequency offset ``omega_0``.
- Band ``B = [w_lo, w_hi]`` (default ``[0.2, 2.75] omega_0``) for peak power, soliton centroid and
  spectral edges. It keeps the dispersive wave (~2.5 omega_0) and drops the third harmonic of the
  pump (3 omega_0); third-harmonic content of the red-shifted soliton below 2.75 omega_0 stays in.
- Peak power ``P/P0 = max |u_B|^2``; soliton centre: power-weighted spectral centroid of
  ``u_B`` gated by ``exp(-((t - t_pk)/60 fs)^8)`` around the global intensity maximum (same gate as
  ``gnlse_diamond.gated_spectral_centroid``).
- Spectra: energy spectral density ``|U(omega)|^2 / (pi t0)^2`` (1 = input sech peak), averaged in
  bins of ``OMEGA_BIN`` on a fixed absolute-frequency grid; -40 dB edges and the dispersive-wave
  peak are read from the binned spectrum.
- Temporal -40 dB support: the field window is treated as periodic (Maxwell box, BFME window);
  the support is the complement of the largest contiguous run with ``P < 1e-4 P_peak``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.constants import femto, pi

OMEGA_BIN_RAD_FS = 0.005
OMEGA_GRID_LO_RAD_FS = 0.3
OMEGA_GRID_HI_RAD_FS = 6.5
GATE_FS = 60.0
EDGE_DB = -40.0
TAU_BIN_FS = 2.0


def omega_bin_edges() -> np.ndarray:
    """Return the common absolute angular-frequency bin edges [rad/s]."""
    n = int(round((OMEGA_GRID_HI_RAD_FS - OMEGA_GRID_LO_RAD_FS) / OMEGA_BIN_RAD_FS))
    return np.linspace(OMEGA_GRID_LO_RAD_FS, OMEGA_GRID_HI_RAD_FS, n + 1) / femto


def analytic_from_real(e: np.ndarray) -> np.ndarray:
    """
    Positive-frequency signal ``u`` of a real field ``e`` [same units], ``e = Re(u)``.

    Returned in the ``exp(-i omega t)`` convention (``u = e - i H[e]``), DC removed.
    """
    e = np.asarray(e, dtype=float)
    n = e.size
    X = np.fft.fft(e)
    f = np.fft.fftfreq(n)
    h = np.where(f > 0.0, 2.0, 0.0)
    return np.conj(np.fft.ifft(X * h))


def spectrum(u: np.ndarray, dt: float, w_off: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Fourier transform ``U(omega) = sum_t u(t) exp(+i omega t) dt`` of an ``exp(-i omega t)`` signal.

    Returns absolute angular frequencies ``w_off + 2 pi fftfreq`` [rad/s] and ``U`` [u * s].
    """
    n = u.size
    U = np.fft.ifft(u) * n * dt
    w = w_off + 2.0 * pi * np.fft.fftfreq(n, d=dt)
    return w, U


def band_limit(u: np.ndarray, dt: float, w_off: float, w_lo: float, w_hi: float) -> np.ndarray:
    """Zero all Fourier components of ``u`` outside ``[w_lo, w_hi]`` [rad/s]."""
    n = u.size
    Uk = np.fft.ifft(u)
    w = w_off + 2.0 * pi * np.fft.fftfreq(n, d=dt)
    Uk = np.where((w >= w_lo) & (w <= w_hi), Uk, 0.0)
    return np.fft.fft(Uk)


def _circular_support(p: np.ndarray, thr: float) -> tuple[int, int, bool]:
    """
    Support of ``p >= thr`` on a periodic grid: (first index, last index, fills_window).

    The support is the complement of the largest contiguous circular run below ``thr``;
    indices are returned with ``last`` possibly ``>= n`` (wrapped) so that ``last - first`` is the
    support length in samples.
    """
    above = p >= thr
    n = p.size
    if np.all(above):
        return 0, n - 1, True
    below = ~above
    # rotate so that index 0 is "above" to linearise the circular runs of "below"
    i0 = int(np.flatnonzero(above)[0])
    b = np.roll(below, -i0)
    best_len, best_start, cur_len, cur_start = 0, -1, 0, 0
    for i in range(n):
        if b[i]:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    gap_end = best_start + best_len  # first "above" index after the gap (rotated frame)
    first = (gap_end + i0) % n
    last = first + (n - best_len) - 1
    return first, last, False


def reduce_snapshot(
    u: np.ndarray,
    dt: float,
    tau: np.ndarray,
    *,
    w_off: float,
    omega0: float,
    t0: float,
    w_zdw: float,
    band: tuple[float, float] = (0.2, 2.75),
    tau_store: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """
    Reduce one normalised field snapshot to the comparison metrics.

    Parameters
    ----------
    u : ndarray of complex
        Positive-frequency field normalised to the launch amplitude [-] (``exp(-i omega t)``).
    dt : float
        Sample spacing [s].
    tau : ndarray
        Comoving time of each sample relative to the pump group-delay frame [s].
    w_off : float
        Frequency offset of ``u`` [rad/s] (``omega_0`` for GNLSE envelopes, 0 for real fields).
    omega0 : float
        Pump angular frequency [rad/s].
    t0 : float
        Input sech half-width [s] (spectral normalisation ``(pi t0)^2``).
    w_zdw : float
        Angular frequency of the host's lower zero-dispersion wavelength [rad/s].
    band : tuple of float
        Analysis band in units of ``omega0`` [-].
    tau_store : tuple of float, optional
        Comoving-time range [s] of the stored binned intensity; default: the whole window.

    Returns
    -------
    dict
        Scalars (``P_peak``, ``tau_peak_s``, ``omega_c_rad_s``, spectral edges, DW peak, temporal
        support, band energies) and binned arrays (``esd_binned``, ``p_tau_binned``).
    """
    w_lo, w_hi = band[0] * omega0, band[1] * omega0
    w, U = spectrum(u, dt, w_off)
    esd = (np.abs(U) ** 2) / (pi * t0) ** 2
    in_b = (w >= w_lo) & (w <= w_hi)
    dw = 2.0 * pi / (u.size * dt)
    e_band = float(np.sum(esd[in_b]) * dw)
    e_above = float(np.sum(esd[w > w_hi]) * dw)
    e_below = float(np.sum(esd[(w > 0) & (w < w_lo)]) * dw)

    u_b = band_limit(u, dt, w_off, w_lo, w_hi)
    p = np.abs(u_b) ** 2
    i_pk = int(np.argmax(p))
    p_peak = float(p[i_pk])
    T_win = u.size * dt
    dtau = ((tau - tau[i_pk] + 0.5 * T_win) % T_win) - 0.5 * T_win
    gate = np.exp(-((dtau / (GATE_FS * femto)) ** 8))
    wg, Ug = spectrum(u_b * gate, dt, w_off)
    sg = np.where((wg >= w_lo) & (wg <= w_hi), np.abs(Ug) ** 2, 0.0)
    omega_c = float(np.sum(wg * sg) / np.sum(sg))

    edges = omega_bin_edges()
    sel = (w >= edges[0]) & (w < edges[-1])
    idx = np.digitize(w[sel], edges) - 1
    sums = np.bincount(idx, weights=esd[sel], minlength=edges.size - 1)
    cnts = np.bincount(idx, minlength=edges.size - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        esd_b = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    wc = 0.5 * (edges[1:] + edges[:-1])
    ok = np.isfinite(esd_b) & (wc >= w_lo) & (wc <= w_hi)
    s_max = float(np.nanmax(esd_b[ok]))
    thr = s_max * 10.0 ** (EDGE_DB / 10.0)
    above = ok & (esd_b >= thr)
    ia = np.flatnonzero(above)
    red_edge = float(wc[ia[0]])
    blue_edge = float(wc[ia[-1]])
    red_clipped = bool(ia[0] == np.flatnonzero(ok)[0])
    blue_clipped = bool(ia[-1] == np.flatnonzero(ok)[-1])
    dw_sel = ok & (wc > w_zdw)
    i_dw = int(np.flatnonzero(dw_sel)[np.nanargmax(esd_b[dw_sel])])
    dw_peak = float(wc[i_dw])
    dw_peak_db = float(10.0 * np.log10(esd_b[i_dw] / s_max))

    first, last, fills = _circular_support(p, p_peak * 10.0 ** (EDGE_DB / 10.0))
    n = p.size
    tau_lead = float(tau[i_pk] + (((first - i_pk + n // 2) % n) - n // 2) * dt)
    tau_trail = float(tau_lead + (last - first) * dt)

    if tau_store is None:
        tau_store = (float(tau.min()), float(tau.max()) + dt)
    tb = np.arange(tau_store[0], tau_store[1] + 0.5 * TAU_BIN_FS * femto, TAU_BIN_FS * femto)
    selt = (tau >= tb[0]) & (tau < tb[-1])
    it = np.digitize(tau[selt], tb) - 1
    ps = np.bincount(it, weights=p[selt], minlength=tb.size - 1)
    pc = np.bincount(it, minlength=tb.size - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_tau_b = np.where(pc > 0, ps / np.maximum(pc, 1), np.nan)

    return {
        "P_peak": p_peak,
        "tau_peak_s": float(tau[i_pk]),
        "omega_c_rad_s": omega_c,
        "red_edge_rad_s": red_edge,
        "blue_edge_rad_s": blue_edge,
        "red_edge_clipped": red_clipped,
        "blue_edge_clipped": blue_clipped,
        "dw_peak_rad_s": dw_peak,
        "dw_peak_dB": dw_peak_db,
        "tau_lead_s": tau_lead,
        "tau_trail_s": tau_trail,
        "support_fills_window": bool(fills),
        "window_s": float(T_win),
        "e_band": e_band,
        "e_above_band": e_above,
        "e_below_band": e_below,
        "esd_binned": esd_b.astype(np.float32),
        "tau_bin_edges_s": tb,
        "p_tau_binned": p_tau_b.astype(np.float32),
    }


SCALAR_KEYS = (
    "P_peak",
    "tau_peak_s",
    "omega_c_rad_s",
    "red_edge_rad_s",
    "blue_edge_rad_s",
    "red_edge_clipped",
    "blue_edge_clipped",
    "dw_peak_rad_s",
    "dw_peak_dB",
    "tau_lead_s",
    "tau_trail_s",
    "support_fills_window",
    "window_s",
    "e_band",
    "e_above_band",
    "e_below_band",
)


def stack_reductions(z_m: np.ndarray, reds: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Stack a list of :func:`reduce_snapshot` outputs into arrays keyed for ``np.savez``."""
    out: dict[str, np.ndarray] = {"z_m": np.asarray(z_m, dtype=float)}
    for k in SCALAR_KEYS:
        out[k] = np.asarray([r[k] for r in reds])
    out["esd_binned"] = np.stack([r["esd_binned"] for r in reds])
    out["omega_bin_edges_rad_s"] = omega_bin_edges()
    out["tau_bin_edges_s"] = reds[0]["tau_bin_edges_s"]
    out["p_tau_binned"] = np.stack([r["p_tau_binned"] for r in reds])
    return out
