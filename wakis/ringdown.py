# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Time-domain ring-down extrapolation by matrix-pencil harmonic inversion.

After a finite-duration excitation has ended, the free response of the linear
time-invariant discrete FIT solver is a sum of damped complex exponentials,

    x(t_n) = sum_k c_k exp(2j*pi*F_k*(t_n - t_ref)),   F_k = f_k + 1j*g_k,

with the Wakis phasor convention exp(+j*omega*t), where decaying poles satisfy
g_k = Im F_k > 0, Q_k = f_k / (2 g_k), and tau_k = 1 / (2*pi*g_k). This module
fits the free ring-down on a causally split record (fit, model-order selection,
and held-out validation windows) using the matrix pencil method [1, 2] via
`wakis.resonances._matrix_pencil`, evaluates the closed-form geometric-series
Fourier tail of the discrete model, and provides an adaptive stopping criterion
(`RingdownStopper`) for time-domain S-parameter extractions [3-6].

References
----------
[1] Y. Hua and T. K. Sarkar, "Matrix pencil method for estimating parameters of
    exponentially damped/undamped sinusoids in noise," IEEE Trans. Acoust.
    Speech Signal Process. 38(5), 814-824 (1990), doi:10.1109/29.56027.
[2] T. K. Sarkar and O. Pereira, "Using the matrix pencil method to estimate the
    parameters of a sum of complex exponentials," IEEE Antennas Propag. Mag.
    37(1), 48-55 (1995), doi:10.1109/74.370583.
[3] V. A. Mandelshtam and H. S. Taylor, "Harmonic inversion of time signals and
    its applications," J. Chem. Phys. 107, 6756-6769 (1997),
    doi:10.1063/1.475324.
[4] W. L. Ko and R. Mittra, "A combination of FD-TD and Prony's methods for
    analyzing microwave integrated circuits," IEEE Trans. Microw. Theory Techn.
    39(12), 2176-2181 (1991), doi:10.1109/22.106561.
[5] S. Dey and R. Mittra, "Efficient computation of resonant frequencies and
    quality factors of cavities via a combination of the finite-difference
    time-domain technique and the Pade approximation," IEEE Microw. Guided Wave
    Lett. 8(12), 415-417 (1998), doi:10.1109/75.746760.
[6] K. Kurokawa, "Power waves and the scattering matrix," IEEE Trans. Microw.
    Theory Techn. 13(2), 194-202 (1965), doi:10.1109/TMTT.1965.1125964.
"""

import time
from dataclasses import dataclass

import numpy as np

from wakis.resonances import _matrix_pencil


def dtft(signal, t_first_s, dt_s, freqs_hz, chunk=4096):
    """
    Chunked Riemann-sum discrete-time Fourier transform.

    Evaluates X(f) = dt_s * sum_{n=0}^{N-1} x(t_n) exp(-2j*pi*f*t_n) with
    sample times t_n = t_first_s + n * dt_s in time chunks of at most `chunk`
    samples so the full outer-product kernel is never allocated at once.

    Parameters
    ----------
    signal : array_like
        Uniformly sampled 1D time signal x(t_n) [signal units].
    t_first_s : float
        Time of the first sample t_0 [s].
    dt_s : float
        Sampling interval [s].
    freqs_hz : array_like
        Frequencies f [Hz].
    chunk : int, optional
        Maximum number of time samples per chunk. Default is 4096.

    Returns
    -------
    ndarray of complex, shape (n_freqs,)
        Fourier sum X(f) [signal units * s].
    """
    x = np.asarray(signal)
    if x.ndim != 1:
        x = x.ravel()
    t_first_s = float(t_first_s)
    dt_s = float(dt_s)
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    chunk = int(chunk)
    if chunk <= 0:
        raise ValueError("chunk must be positive.")
    n_samples = x.size
    out = np.zeros(freqs.size, dtype=complex)
    for start in range(0, n_samples, chunk):
        stop = min(start + chunk, n_samples)
        t_chunk = t_first_s + np.arange(start, stop, dtype=float) * dt_s
        kernel = np.exp(-2j * np.pi * np.outer(freqs, t_chunk))
        out += kernel @ x[start:stop]
    return out * dt_s


def decimation_factor(dt_s, fmax_hz, alias_margin=2.0):
    """
    Integer subsampling stride keeping the decimated Nyquist above the band.

    Computes D = max(1, floor(1 / (2 * alias_margin * fmax_hz * dt_s))) so that
    the decimated Nyquist frequency 1 / (2 * D * dt_s) is at least
    `alias_margin * fmax_hz`.

    Parameters
    ----------
    dt_s : float
        Full-rate sampling interval [s].
    fmax_hz : float
        Maximum excited/fitted frequency [Hz].
    alias_margin : float, optional
        Ratio of decimated Nyquist frequency to `fmax_hz`. Default is 2.0.

    Returns
    -------
    int
        Decimation stride D >= 1.
    """
    dt_s = float(dt_s)
    fmax_hz = float(fmax_hz)
    alias_margin = float(alias_margin)
    if dt_s <= 0.0 or fmax_hz <= 0.0 or alias_margin <= 0.0:
        raise ValueError("dt_s, fmax_hz, and alias_margin must be > 0.")
    return max(1, int(np.floor(1.0 / (2.0 * alias_margin * fmax_hz * dt_s))))


@dataclass
class RingdownModel:
    """
    Fitted exponential ring-down model and closed-form discrete Fourier tail.

    Represents x(t) = sum_k c_k exp(2j*pi*F_k*(t - t_ref_s)) with complex
    frequencies F_k = f_k + 1j*g_k [Hz] (g_k > 0 for decaying poles) and
    amplitudes c_k referred to `t_ref_s` (the start of the fit window).

    Attributes
    ----------
    complex_frequency_hz : ndarray of complex
        Complex pole frequencies F_k = f_k + 1j*g_k [Hz], including both
        conjugate partners for oscillating modes and purely imaginary poles
        for non-oscillating decays.
    amplitude : ndarray of complex
        Complex amplitudes c_k at `t_ref_s` [signal units].
    t_ref_s : float
        Reference time of the amplitudes (first fit sample) [s].
    dt_s : float
        Full-rate time step [s].
    decimation : int
        Subsampling factor D used in the matrix-pencil pole extraction.
    rcond : float
        Singular-value cutoff selected on the validation window.
    n_fit : int
        Number of full-rate samples in the (trimmed) fit window.
    n_select : int
        Number of full-rate samples in the order-selection window.
    n_heldout : int
        Number of full-rate samples in the held-out validation window.
    eps_fit : float
        Relative L2 residual on the fit window [dimensionless].
    eps_select : float
        Relative L2 residual on the selection window [dimensionless].
    eps_heldout : float
        Relative L2 residual on the held-out window [dimensionless].
    candidates : list of dict
        Tested candidate models with keys `'rcond'`, `'n_poles'`, `'eps_fit'`,
        and `'eps_select'`.
    """

    complex_frequency_hz: np.ndarray
    amplitude: np.ndarray
    t_ref_s: float
    dt_s: float
    decimation: int
    rcond: float
    n_fit: int
    n_select: int
    n_heldout: int
    eps_fit: float
    eps_select: float
    eps_heldout: float
    candidates: list

    @property
    def frequency_hz(self):
        """Real oscillation frequencies f_k = Re F_k [Hz]."""
        return self.complex_frequency_hz.real

    @property
    def q(self):
        """Quality factors Q_k = f_k / (2 Im F_k) [dimensionless]."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.frequency_hz / (2.0 * self.complex_frequency_hz.imag)

    @property
    def decay_time_s(self):
        """Amplitude 1/e decay times tau_k = 1 / (2*pi*Im F_k) [s]."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / (2.0 * np.pi * self.complex_frequency_hz.imag)

    @property
    def t_val_s(self):
        """Total validation duration (n_select + n_heldout) * dt_s [s]."""
        return (self.n_select + self.n_heldout) * self.dt_s

    def __call__(self, t_s, chunk=4096):
        """
        Evaluate the model x(t) at sample times `t_s` in chunks.

        Parameters
        ----------
        t_s : array_like or float
            Sample times [s].
        chunk : int, optional
            Maximum number of time samples evaluated per chunk. Default is 4096.

        Returns
        -------
        ndarray of complex or complex
            Model values x(t) [signal units].
        """
        t_arr = np.asarray(t_s, dtype=float)
        scalar = t_arr.ndim == 0
        t = np.atleast_1d(t_arr).ravel()
        chunk = int(chunk)
        out = np.zeros(t.size, dtype=complex)
        if self.complex_frequency_hz.size == 0:
            return out[0] if scalar else out.reshape(t_arr.shape)
        for start in range(0, t.size, chunk):
            stop = min(start + chunk, t.size)
            dt_t = t[start:stop, None] - self.t_ref_s
            basis = np.exp(2j * np.pi * dt_t * self.complex_frequency_hz[None, :])
            out[start:stop] = basis @ self.amplitude
        return out[0] if scalar else out.reshape(t_arr.shape)

    def tail(self, freqs_hz, t_tail_s):
        """
        Closed-form discrete Fourier tail for samples from `t_tail_s` to infinity.

        Evaluates the exact geometric series of the discrete model,

            T(f) = dt_s * sum_k c_k exp(2j*pi*F_k*(t_tail_s - t_ref_s))
                   * exp(-2j*pi*f*t_tail_s) / (1 - exp(theta_k(f))),

        with theta_k(f) = 2j*pi*(F_k - f)*dt_s and 1 - exp(theta) evaluated as
        `-np.expm1(theta)`.

        Parameters
        ----------
        freqs_hz : array_like
            Frequencies f [Hz].
        t_tail_s : float
            Time of the first unrecorded sample (t_last + dt_s) [s].

        Returns
        -------
        ndarray of complex, shape (n_freqs,)
            Extrapolated tail spectrum T(f) [signal units * s].
        """
        freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        if self.complex_frequency_hz.size == 0:
            return np.zeros(freqs.size, dtype=complex)
        t_tail_s = float(t_tail_s)
        F = self.complex_frequency_hz
        w = self.amplitude * np.exp(2j * np.pi * F * (t_tail_s - self.t_ref_s))
        theta = 2j * np.pi * (F[None, :] - freqs[:, None]) * self.dt_s
        denom = -np.expm1(theta)
        phase = np.exp(-2j * np.pi * freqs * t_tail_s)
        return self.dt_s * phase * ((1.0 / denom) @ w)

    def tail_amplified(self, freqs_hz, t_tail_s):
        """
        Amplified tail mass A(f) used in the out-of-sample tail error estimate.

        Evaluates

            A(f) = dt_s * sum_k max(1, tau_k / T_val) * |c_k|
                   * exp(-2*pi*g_k*(t_tail_s - t_ref_s)) / |1 - exp(theta_k(f))|.

        Parameters
        ----------
        freqs_hz : array_like
            Frequencies f [Hz].
        t_tail_s : float
            Time of the first unrecorded sample (t_last + dt_s) [s].

        Returns
        -------
        ndarray of float, shape (n_freqs,)
            Amplified tail magnitude A(f) [signal units * s].
        """
        freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        if self.complex_frequency_hz.size == 0:
            return np.zeros(freqs.size, dtype=float)
        t_tail_s = float(t_tail_s)
        F = self.complex_frequency_hz
        g = F.imag
        tau = self.decay_time_s
        t_val = self.t_val_s
        amp_factor = np.maximum(1.0, tau / t_val) if t_val > 0.0 else np.ones_like(tau)
        w_abs = (
            amp_factor
            * np.abs(self.amplitude)
            * np.exp(-2.0 * np.pi * g * (t_tail_s - self.t_ref_s))
        )
        theta = 2j * np.pi * (F[None, :] - freqs[:, None]) * self.dt_s
        denom_abs = np.abs(-np.expm1(theta))
        return self.dt_s * ((1.0 / denom_abs) @ w_abs)

    def tail_energy(self, t_tail_s):
        """
        Discrete tail energy E_tail = dt_s * sum_{n>=N} |x_model(t_n)|^2.

        Evaluated in closed form as

            E_tail = dt_s * Re sum_{k,l} w_k conj(w_l) / (1 - u_k conj(u_l)),

        where w_k = c_k exp(2j*pi*F_k*(t_tail_s - t_ref_s)) and
        u_k = exp(2j*pi*F_k*dt_s).

        Parameters
        ----------
        t_tail_s : float
            Time of the first unrecorded sample (t_last + dt_s) [s].

        Returns
        -------
        float
            Tail energy [signal units^2 * s].
        """
        if self.complex_frequency_hz.size == 0:
            return 0.0
        t_tail_s = float(t_tail_s)
        F = self.complex_frequency_hz
        w = self.amplitude * np.exp(2j * np.pi * F * (t_tail_s - self.t_ref_s))
        theta_kl = 2j * np.pi * (F[:, None] - F[None, :].conj()) * self.dt_s
        denom = -np.expm1(theta_kl)
        return float(self.dt_s * np.sum((w[:, None] * w[None, :].conj()) / denom).real)


def _rel_l2_error(x_model, x_true):
    """Relative L2 norm ||x_model - x_true||_2 / ||x_true||_2 with zero-norm handling."""
    res = float(np.linalg.norm(x_model - x_true))
    norm = float(np.linalg.norm(x_true))
    if norm == 0.0:
        return 0.0 if res == 0.0 else float(np.inf)
    return res / norm


def _eval_poles_chunked(F_hz, amp, dt_s_arr, chunk=4096):
    """Evaluate sum_k amp_k exp(2j*pi*F_k*dt_s_arr) in time chunks."""
    out = np.zeros(dt_s_arr.size, dtype=complex)
    if F_hz.size == 0:
        return out
    for start in range(0, dt_s_arr.size, chunk):
        stop = min(start + chunk, dt_s_arr.size)
        basis = np.exp(2j * np.pi * dt_s_arr[start:stop, None] * F_hz[None, :])
        out[start:stop] = basis @ amp
    return out


def fit_ringdown(
    signal,
    t_first_s,
    dt_s,
    fmax_hz,
    split=(0.5, 0.25, 0.25),
    rconds=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10),
    max_fit_samples=600,
    pencil=0.4,
    parsimony=2.0,
    alias_margin=2.0,
):
    """
    Fit a sum of damped exponentials to a real free ring-down signal.

    Splits the record of length L in time order into a fit window, an order
    selection window (`n_select = floor(split[1] * L)`), and a held-out
    validation window (`n_heldout = floor(split[2] * L)`). The fit window is
    trimmed to its last `min(n_fit_raw, max_fit_samples * D)` samples, poles are
    extracted from the D-decimated fit window using `_matrix_pencil` across
    `rconds`, amplitudes are fitted by full-rate linear least squares referred
    to the first fit sample `t_ref_s`, and the most parsimonious model within a
    factor `parsimony` of the lowest selection error is validated once on the
    held-out window.

    Parameters
    ----------
    signal : array_like of float
        Real 1D free ring-down signal [signal units]. Complex inputs raise
        `ValueError`.
    t_first_s : float
        Time of the first sample in `signal` [s].
    dt_s : float
        Full-rate sampling interval [s].
    fmax_hz : float
        Maximum frequency of interest [Hz], used to set the decimation stride.
    split : tuple of 3 floats, optional
        Window fractions `(fit, select, heldout)` summing to 1. Default is
        `(0.5, 0.25, 0.25)`.
    rconds : sequence of float, optional
        Singular-value cutoffs scanned for model-order selection. Default is
        `1e-2` down to `1e-10`.
    max_fit_samples : int, optional
        Maximum number of decimated samples kept in the fit window. Default is
        600.
    pencil : float, optional
        Matrix pencil length fraction passed to `_matrix_pencil`. Default is 0.4.
    parsimony : float, optional
        Select the candidate with the fewest poles whose selection error is at
        most `parsimony * min(eps_select)`. Default is 2.0.
    alias_margin : float, optional
        Decimated Nyquist safety factor passed to `decimation_factor`. Default
        is 2.0.

    Returns
    -------
    RingdownModel
        Fitted ring-down model and validation metrics.
    """
    raw = np.asarray(signal)
    if np.iscomplexobj(raw):
        raise ValueError("signal must be real.")
    x = np.asarray(raw, dtype=float).ravel()
    t_first_s = float(t_first_s)
    dt_s = float(dt_s)
    fmax_hz = float(fmax_hz)
    if len(split) != 3 or any(s <= 0.0 for s in split) or abs(sum(split) - 1.0) > 1e-6:
        raise ValueError("split must be a 3-tuple of positive fractions summing to 1.")

    D = decimation_factor(dt_s, fmax_hz, alias_margin=alias_margin)
    L = x.size
    n_heldout = int(np.floor(split[2] * L))
    n_select = int(np.floor(split[1] * L))
    n_fit_raw = L - n_select - n_heldout
    n_fit = min(n_fit_raw, int(max_fit_samples) * D)
    fit_start = n_fit_raw - n_fit

    x_fit = x[fit_start:n_fit_raw]
    x_select = x[n_fit_raw : n_fit_raw + n_select]
    x_heldout = x[n_fit_raw + n_select :]
    t_ref_s = t_first_s + fit_start * dt_s

    x_fit_dec = x_fit[::D]
    if x_fit_dec.size < 24:
        raise ValueError(
            f"Need at least 24 decimated fit samples, got {x_fit_dec.size}."
        )

    rconds = tuple(float(r) for r in rconds)
    if np.all(x_fit == 0.0):
        return RingdownModel(
            complex_frequency_hz=np.empty(0, dtype=complex),
            amplitude=np.empty(0, dtype=complex),
            t_ref_s=t_ref_s,
            dt_s=dt_s,
            decimation=D,
            rcond=rconds[0],
            n_fit=n_fit,
            n_select=n_select,
            n_heldout=n_heldout,
            eps_fit=0.0,
            eps_select=0.0,
            eps_heldout=0.0,
            candidates=[],
        )

    dt_fit = np.arange(n_fit, dtype=float) * dt_s
    dt_select = np.arange(n_fit, n_fit + n_select, dtype=float) * dt_s
    dt_heldout = (
        np.arange(n_fit + n_select, n_fit + n_select + n_heldout, dtype=float) * dt_s
    )

    seen_orders = set()
    candidates = []
    fitted_models = []
    dt_dec = D * dt_s

    for rc in rconds:
        with np.errstate(all="ignore"):
            u = _matrix_pencil(x_fit_dec, dt_dec, rc, pencil)[0]
            F = np.log(u.astype(complex)) / (2j * np.pi * dt_dec)
        keep = np.isfinite(F) & (F.imag > 0.0) & (np.abs(u) < 1.0)
        F = F[keep]
        n_poles = int(F.size)
        if n_poles == 0 or n_poles in seen_orders:
            continue
        seen_orders.add(n_poles)
        order = np.argsort(F.real)
        F = F[order]

        Z_fit = np.exp(2j * np.pi * dt_fit[:, None] * F[None, :])
        amp, *_ = np.linalg.lstsq(Z_fit, x_fit, rcond=None)
        y_fit = Z_fit @ amp
        y_select = _eval_poles_chunked(F, amp, dt_select)

        eps_fit = _rel_l2_error(y_fit, x_fit)
        eps_select = _rel_l2_error(y_select, x_select)
        candidates.append(
            {
                "rcond": rc,
                "n_poles": n_poles,
                "eps_fit": eps_fit,
                "eps_select": eps_select,
            }
        )
        fitted_models.append((rc, F, amp, eps_fit, eps_select))

    if not candidates:
        return RingdownModel(
            complex_frequency_hz=np.empty(0, dtype=complex),
            amplitude=np.empty(0, dtype=complex),
            t_ref_s=t_ref_s,
            dt_s=dt_s,
            decimation=D,
            rcond=rconds[0],
            n_fit=n_fit,
            n_select=n_select,
            n_heldout=n_heldout,
            eps_fit=1.0,
            eps_select=1.0,
            eps_heldout=1.0,
            candidates=[],
        )

    min_eps_select = min(c["eps_select"] for c in candidates)
    limit = float(parsimony) * min_eps_select
    eligible = [
        idx
        for idx, c in enumerate(candidates)
        if c["eps_select"] <= limit or not np.isfinite(min_eps_select)
    ]
    best_idx = min(
        eligible,
        key=lambda idx: (candidates[idx]["n_poles"], candidates[idx]["eps_select"]),
    )
    best_rc, best_F, best_amp, best_eps_fit, best_eps_select = fitted_models[best_idx]

    y_heldout = _eval_poles_chunked(best_F, best_amp, dt_heldout)
    eps_heldout = _rel_l2_error(y_heldout, x_heldout)

    return RingdownModel(
        complex_frequency_hz=best_F,
        amplitude=best_amp,
        t_ref_s=t_ref_s,
        dt_s=dt_s,
        decimation=D,
        rcond=best_rc,
        n_fit=n_fit,
        n_select=n_select,
        n_heldout=n_heldout,
        eps_fit=best_eps_fit,
        eps_select=best_eps_select,
        eps_heldout=eps_heldout,
        candidates=candidates,
    )


def extrapolated_dtft(signal, t_first_s, dt_s, freqs_hz, n_free, fmax_hz, **fit_kw):
    """
    Post-hoc ring-down extrapolated Fourier transform of a recorded real signal.

    Computes the truncated Fourier sum over all recorded samples, fits
    `signal[n_free:]` with `fit_ringdown`, and adds the closed-form tail starting
    at `t_tail_s = t_first_s + len(signal) * dt_s`.

    Parameters
    ----------
    signal : array_like of float
        Full recorded real time signal [signal units].
    t_first_s : float
        Time of the first sample `signal[0]` [s].
    dt_s : float
        Sampling interval [s].
    freqs_hz : array_like
        Frequencies f [Hz].
    n_free : int
        Index of the first free ring-down sample (after all sources have ended).
    fmax_hz : float
        Maximum frequency [Hz] for decimation in `fit_ringdown`.
    **fit_kw
        Additional keyword arguments forwarded to `fit_ringdown`.

    Returns
    -------
    x_ext : ndarray of complex, shape (n_freqs,)
        Extrapolated spectrum X_trunc(f) + T(f) [signal units * s].
    x_trunc : ndarray of complex, shape (n_freqs,)
        Plain truncated Riemann sum X_trunc(f) [signal units * s].
    model : RingdownModel
        Model fitted to `signal[n_free:]`.
    """
    x = np.asarray(signal, dtype=float).ravel()
    n_free = int(n_free)
    t_first_s = float(t_first_s)
    dt_s = float(dt_s)
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    x_trunc = dtft(x, t_first_s, dt_s, freqs)
    t_free_first_s = t_first_s + n_free * dt_s
    model = fit_ringdown(x[n_free:], t_free_first_s, dt_s, fmax_hz, **fit_kw)
    t_tail_s = t_first_s + x.size * dt_s
    x_ext = x_trunc + model.tail(freqs, t_tail_s)
    return x_ext, x_trunc, model


def _port_array(port, values):
    """Read port recorded samples, reducing across MPI ranks when supported."""
    if hasattr(port, "_reduce"):
        return np.asarray(port._reduce(values), dtype=float)
    return np.asarray(values, dtype=float)


class RingdownStopper:
    """
    Adaptive stopping and closed-form tail extrapolation for port S-parameters.

    Periodically fits the free ring-down of all ports on a geometric schedule
    `L_c = ceil(L_0 * growth^c)` with `L_0 = 2 * min_fit_samples * D`, accumulates
    the discrete-time Fourier transforms incrementally in chunks, and stops the
    time loop when the extrapolated S-column is stable across `n_stable`
    consecutive checks, the amplified out-of-sample error estimate is below
    `tol_s`, the passivity bound holds, and the tail energy accounts for at
    least `energy_closure_min` of the remaining field energy in the domain.

    Parameters
    ----------
    ports : sequence of LumpedPort or port-like objects
        Ports of the run, each providing `V_rec`, `I_s_rec`, `t_rec` (lists) and
        `impedance` [Ohm].
    driven : int
        Index of the driven port in `ports`.
    freqs_hz : array_like
        Frequencies f [Hz] at which the S-column is evaluated.
    fmax_hz : float, optional
        Maximum frequency [Hz] for decimation. Defaults to
        `max(max(freqs_hz), frequency + 3 * fwidth)` when the driven port's
        `src_time` has `frequency` and `fwidth`, else `max(freqs_hz)`.
    tol_s : float, optional
        Absolute S-parameter convergence tolerance [linear |S|]. Default is
        1e-3.
    n_stable : int, optional
        Number of consecutive checks requiring `delta_s <= tol_s`. Default is 2
        (at least 3 checks).
    growth : float, optional
        Geometric factor between successive ring-down check lengths. Default is
        1.25.
    min_fit_samples : int, optional
        Minimum decimated fit-window length (`L_0 = 2 * min_fit_samples * D`).
        Default is 120.
    passive : bool, optional
        If True (default), require `column_power_max <= 1 + passivity_margin`.
    passivity_margin : float, optional
        Allowed passivity slack above 1. Defaults to `10 * tol_s`.
    energy_closure_min : float or None, optional
        Minimum ratio of total port tail energy to `solver.field_energy()`.
        Default is 0.5; None disables the guard.
    **fit_kw
        Additional keyword arguments forwarded to `fit_ringdown`.
    """

    def __init__(
        self,
        ports,
        driven,
        freqs_hz,
        fmax_hz=None,
        tol_s=1e-3,
        n_stable=2,
        growth=1.25,
        min_fit_samples=120,
        passive=True,
        passivity_margin=None,
        energy_closure_min=0.5,
        **fit_kw,
    ):
        self.ports = list(ports)
        self.driven = int(driven)
        self.freqs_hz = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        if fmax_hz is None:
            fmax_hz = float(np.max(self.freqs_hz))
            src_time = getattr(self.ports[self.driven], "src_time", None)
            if (
                src_time is not None
                and hasattr(src_time, "frequency")
                and hasattr(src_time, "fwidth")
            ):
                fmax_hz = max(
                    fmax_hz, float(src_time.frequency + 3.0 * src_time.fwidth)
                )
        else:
            fmax_hz = float(fmax_hz)
        self.fmax_hz = fmax_hz
        self.tol_s = float(tol_s)
        self.n_stable = int(n_stable)
        self.growth = float(growth)
        self.min_fit_samples = int(min_fit_samples)
        self.passive = bool(passive)
        self.passivity_margin = (
            10.0 * self.tol_s if passivity_margin is None else float(passivity_margin)
        )
        self.energy_closure_min = (
            None if energy_closure_min is None else float(energy_closure_min)
        )
        self.fit_kw = dict(fit_kw)

        self._X = [np.zeros(self.freqs_hz.size, dtype=complex) for _ in self.ports]
        self._I_s = np.zeros(self.freqs_hz.size, dtype=complex)
        self._n_accum = 0
        self._last_scanned = 0
        self._n_free = 0
        self._dt_s = None
        self._t_first_s = None
        self._decimation = None
        self._l0 = None
        self._check_idx = 0
        self._next_check_len = None

        self._prev_s_col = None
        self._delta_s_history = []
        self._history = []
        self._converged = False
        self._tail_applied = False
        self._fit_wall_time_s = 0.0
        self._s_col = None
        self._last_check_data = None
        self.info = {}

    def _advance_free_index(self, n_total):
        for k in range(self._last_scanned, n_total):
            if any(p.I_s_rec[k] != 0.0 for p in self.ports):
                self._n_free = k + 1
        self._last_scanned = n_total

    def _ensure_dt(self, solver, n_total):
        if self._t_first_s is None and n_total >= 1:
            self._t_first_s = float(self.ports[0].t_rec[0])
        if self._dt_s is None:
            if solver is not None and hasattr(solver, "dt"):
                self._dt_s = float(solver.dt)
            elif n_total >= 2:
                self._dt_s = float(self.ports[0].t_rec[1] - self.ports[0].t_rec[0])
            if self._dt_s is not None:
                alias_margin = float(self.fit_kw.get("alias_margin", 2.0))
                self._decimation = decimation_factor(
                    self._dt_s, self.fmax_hz, alias_margin=alias_margin
                )
                self._l0 = 2 * self.min_fit_samples * self._decimation
                self._check_idx = 0
                self._next_check_len = self._l0

    def _accumulate_dtft(self, n_total):
        if n_total <= self._n_accum or self._dt_s is None or self._t_first_s is None:
            return
        t_slice_first = self._t_first_s + self._n_accum * self._dt_s
        for i, port in enumerate(self.ports):
            v_slice = _port_array(port, port.V_rec[self._n_accum : n_total])
            self._X[i] = self._X[i] + dtft(
                v_slice, t_slice_first, self._dt_s, self.freqs_hz
            )
        is_slice = np.asarray(
            self.ports[self.driven].I_s_rec[self._n_accum : n_total], dtype=float
        )
        self._I_s = self._I_s + dtft(is_slice, t_slice_first, self._dt_s, self.freqs_hz)
        self._n_accum = n_total

    def _truncated_s_column(self):
        n_ports = len(self.ports)
        s_col = np.zeros((self.freqs_hz.size, n_ports), dtype=complex)
        z0_driven = float(self.ports[self.driven].impedance)
        a_j = 0.5 * np.sqrt(z0_driven) * self._I_s
        for i, port in enumerate(self.ports):
            z0_i = float(port.impedance)
            s_col[:, i] = self._X[i] / (np.sqrt(z0_i) * a_j) - (
                1.0 if i == self.driven else 0.0
            )
        return s_col

    def _perform_check(self, solver, n_total, allow_stop=True):
        t0_wall = time.perf_counter()
        self._accumulate_dtft(n_total)

        n_ports = len(self.ports)
        z0_driven = float(self.ports[self.driven].impedance)
        a_j = 0.5 * np.sqrt(z0_driven) * self._I_s

        s_col = np.zeros((self.freqs_hz.size, n_ports), dtype=complex)
        tail_frac_pf = np.zeros((n_ports, self.freqs_hz.size), dtype=float)
        err_est_pf = np.zeros((n_ports, self.freqs_hz.size), dtype=float)
        models = []
        e_tails = []

        t_ring_first_s = self._t_first_s + self._n_free * self._dt_s
        t_tail_s = float(self.ports[0].t_rec[n_total - 1]) + self._dt_s

        for i, port in enumerate(self.ports):
            z0_i = float(port.impedance)
            denom_i = np.sqrt(z0_i) * a_j
            v_ring = _port_array(port, port.V_rec[self._n_free : n_total])
            model_i = fit_ringdown(
                v_ring, t_ring_first_s, self._dt_s, self.fmax_hz, **self.fit_kw
            )
            t_i = model_i.tail(self.freqs_hz, t_tail_s)
            a_i = model_i.tail_amplified(self.freqs_hz, t_tail_s)
            e_tail_i = model_i.tail_energy(t_tail_s)

            s_col[:, i] = (self._X[i] + t_i) / denom_i - (
                1.0 if i == self.driven else 0.0
            )
            tail_frac_pf[i] = np.abs(t_i) / np.abs(denom_i)
            err_est_pf[i] = model_i.eps_heldout * a_i / np.abs(denom_i)
            models.append(model_i)
            e_tails.append(e_tail_i)

        tail_fraction_per_port = [
            float(np.max(tail_frac_pf[i])) for i in range(n_ports)
        ]
        err_est_scalar = float(np.max(err_est_pf))

        if self._prev_s_col is None:
            delta_s = float("nan")
        else:
            delta_s = float(np.max(np.abs(s_col - self._prev_s_col)))
            self._delta_s_history.append(delta_s)
        self._prev_s_col = s_col

        column_power_max = float(np.max(np.sum(np.abs(s_col) ** 2, axis=1)))

        energy_closure = float("nan")
        if solver is not None and hasattr(solver, "field_energy"):
            w_field = float(solver.field_energy())
            if np.isfinite(w_field) and w_field > 0.0:
                port_tail_energy = sum(
                    e_i / float(p.impedance) for e_i, p in zip(e_tails, self.ports)
                )
                energy_closure = float(port_tail_energy / w_field)

        cond_a = len(self._delta_s_history) >= self.n_stable and all(
            np.isfinite(d) and d <= self.tol_s
            for d in self._delta_s_history[-self.n_stable :]
        )
        cond_b = bool(np.isfinite(err_est_scalar) and err_est_scalar <= self.tol_s)
        cond_c = (not self.passive) or bool(
            np.isfinite(column_power_max)
            and column_power_max <= 1.0 + self.passivity_margin
        )
        if (
            self.energy_closure_min is None
            or solver is None
            or not hasattr(solver, "field_energy")
        ):
            cond_d = True
        else:
            cond_d = bool(
                np.isfinite(energy_closure)
                and energy_closure >= self.energy_closure_min
            )

        stop = bool(allow_stop and cond_a and cond_b and cond_c and cond_d)
        self._fit_wall_time_s += time.perf_counter() - t0_wall

        check_entry = {
            "n": n_total - 1,
            "ringdown_len": n_total - self._n_free,
            "n_poles": [int(m.complex_frequency_hz.size) for m in models],
            "rcond": [float(m.rcond) for m in models],
            "eps_fit": [float(m.eps_fit) for m in models],
            "eps_select": [float(m.eps_select) for m in models],
            "eps_heldout": [float(m.eps_heldout) for m in models],
            "tail_fraction": tail_fraction_per_port,
            "err_est": err_est_scalar,
            "delta_s": delta_s,
            "column_power_max": column_power_max,
            "energy_closure": energy_closure,
            "stop": stop,
            "t_check_s": float(self.ports[0].t_rec[n_total - 1]),
        }
        self._history.append(check_entry)
        self._last_check_data = (
            s_col,
            models,
            tail_frac_pf,
            err_est_pf,
            cond_b,
            cond_c,
        )

        if stop:
            self._converged = True
            self._tail_applied = True
            self._s_col = s_col
        self._update_info(n_total)
        return stop

    def _update_info(self, n_total):
        n_ports = len(self.ports)
        if self._last_check_data is not None:
            _, models, tail_frac_pf, err_est_pf, _, _ = self._last_check_data
            poles = [
                {
                    "complex_frequency_hz": m.complex_frequency_hz,
                    "amplitude": m.amplitude,
                    "t_ref_s": m.t_ref_s,
                }
                for m in models
            ]
        else:
            tail_frac_pf = np.zeros((n_ports, self.freqs_hz.size), dtype=float)
            err_est_pf = np.zeros((n_ports, self.freqs_hz.size), dtype=float)
            poles = [
                {
                    "complex_frequency_hz": np.empty(0, dtype=complex),
                    "amplitude": np.empty(0, dtype=complex),
                    "t_ref_s": 0.0,
                }
                for _ in range(n_ports)
            ]

        self.info = {
            "n_steps": int(n_total),
            "n_free": int(self._n_free),
            "converged": bool(self._converged),
            "tail_applied": bool(self._tail_applied),
            "decimation": 1 if self._decimation is None else int(self._decimation),
            "fit_wall_time_s": float(self._fit_wall_time_s),
            "tail_fraction": tail_frac_pf,
            "err_est": err_est_pf,
            "poles": poles,
            "history": list(self._history),
        }

    def __call__(self, solver, n):
        """
        Check convergence after step `n` and return True when the run can stop.

        Parameters
        ----------
        solver : SolverFIT3D or None
            Active solver instance (or stub providing `field_energy()`).
        n : int
            Zero-based index of the timestep just completed.

        Returns
        -------
        bool
            True if all convergence criteria are satisfied at this check.
        """
        n_total = len(self.ports[0].t_rec)
        self._advance_free_index(n_total)
        self._ensure_dt(solver, n_total)
        if self._dt_s is None:
            return False

        ringdown_len = n_total - self._n_free
        if ringdown_len < self._next_check_len:
            return False

        while self._next_check_len <= ringdown_len:
            self._check_idx += 1
            self._next_check_len = int(
                np.ceil(self._l0 * (self.growth**self._check_idx))
            )
        return self._perform_check(solver, n_total, allow_stop=True)

    def finalize(self, solver=None):
        """
        Finalize S-column after `emsolve` terminates.

        If the run ended without triggering an early stop and the free ring-down
        has at least `L_0` samples, performs a check at the final step `N` (if
        one was not already performed at `N`) and applies the tail iff the error
        estimate (`err_est <= tol_s`) and passivity criteria hold; otherwise
        falls back to the plain truncated Fourier sum.

        Parameters
        ----------
        solver : SolverFIT3D or None, optional
            Solver instance used to query `dt` or `field_energy()`.
        """
        if self._converged:
            self._update_info(self._n_accum)
            return
        n_total = len(self.ports[0].t_rec)
        self._advance_free_index(n_total)
        self._ensure_dt(solver, n_total)
        ringdown_len = n_total - self._n_free
        if self._dt_s is not None and ringdown_len >= self._l0:
            if not self._history or self._history[-1]["n"] != n_total - 1:
                self._perform_check(solver, n_total, allow_stop=False)
            s_col, _, _, _, cond_b, cond_c = self._last_check_data
            if cond_b and cond_c:
                self._tail_applied = True
                self._s_col = s_col
            else:
                self._tail_applied = False
                self._s_col = self._truncated_s_column()
        else:
            self._accumulate_dtft(n_total)
            self._tail_applied = False
            self._s_col = self._truncated_s_column()
        self._update_info(n_total)

    def s_column(self):
        """
        Return the extrapolated (or fallback truncated) S-matrix column.

        Returns
        -------
        ndarray of complex, shape (n_freqs, n_ports)
            S[:, i] = S_{i, driven}(f).
        """
        if self._s_col is None:
            self.finalize()
        return self._s_col
