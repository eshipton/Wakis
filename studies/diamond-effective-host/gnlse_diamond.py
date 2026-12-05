# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Generalized Nonlinear Schrodinger Equation (GNLSE) reference solver for the
diamond waveguide replication study (Melchert et al. 2023, arXiv:2211.00492v1;
Diamond Relat. Mater. 136, 109939 (2023), doi:10.1016/j.diamond.2023.109939).

Integrates the complex pulse envelope ``A(z, t)`` [W^(1/2)] in the co-moving
frame using the fourth-order Runge-Kutta in the interaction picture (RK4IP)
method (Hult, J. Lightwave Technol. 25, 3770 (2007),
doi:10.1109/JLT.2007.909373) under the spectral convention
``A(t) = sum_Omega A_Omega exp(-i Omega t)`` (``Aw = np.fft.ifft(At)``,
``At = np.fft.fft(Aw)``).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.constants import c, centi, femto, micro, milli, nano, pi, pico, tera
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

_STUDY_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STUDY_DIR.parents[1]
for _p in (str(_STUDY_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import host_model  # noqa: E402
from wakis.nonlinear import KerrMaterial  # noqa: E402

DEFAULT_SOURCES_PATH = _STUDY_DIR / "sources" / "material_sources.json"
DEFAULT_TARGET_PATH = _STUDY_DIR / "targets" / "melchert_fig1_beta2.json"


def sech(x: np.ndarray | float) -> np.ndarray:
    """
    Numerically stable hyperbolic secant ``sech(x) = 1 / cosh(x)`` [-].

    Evaluates ``2 exp(-|x|) / (1 + exp(-2 |x|))`` to avoid overflow in ``cosh``
    at large ``|x|``.

    Parameters
    ----------
    x : ndarray or float
        Dimensionless argument ``x`` [-].

    Returns
    -------
    ndarray
        ``sech(x)`` [-].
    """
    abs_x = np.abs(np.asarray(x, dtype=float))
    exp_neg = np.exp(-abs_x)
    return 2.0 * exp_neg / (1.0 + exp_neg * exp_neg)


def load_material_sources(path: str | Path | None = None) -> dict[str, Any]:
    """
    Load physical parameters and reference values from ``material_sources.json``.

    Parameters
    ----------
    path : str or Path, optional
        Path to ``material_sources.json``. Defaults to
        ``studies/diamond-effective-host/sources/material_sources.json``.

    Returns
    -------
    dict
        Parsed JSON dictionary of physical inputs and reference values.
    """
    src_path = DEFAULT_SOURCES_PATH if path is None else Path(path)
    return json.loads(src_path.read_text(encoding="utf-8"))


def load_target_beta2(path: str | Path | None = None) -> dict[str, Any]:
    """
    Load digitized Melchert Fig. 1(b) ``beta_2`` curve from ``melchert_fig1_beta2.json``.

    Parameters
    ----------
    path : str or Path, optional
        Path to ``melchert_fig1_beta2.json``. Defaults to
        ``studies/diamond-effective-host/targets/melchert_fig1_beta2.json``.

    Returns
    -------
    dict
        Parsed JSON dictionary with ``wavelength_nm`` [nm] and ``beta2_ps2_per_m`` [ps^2/m].
    """
    tgt_path = DEFAULT_TARGET_PATH if path is None else Path(path)
    return json.loads(tgt_path.read_text(encoding="utf-8"))


def target_beta2_spline(
    target_data: dict[str, Any] | str | Path | None = None,
) -> tuple[CubicSpline, float, float]:
    """
    Construct a cubic spline of ``beta_2(omega)`` [s^2/m] vs angular frequency ``omega`` [rad/s].

    Parameters
    ----------
    target_data : dict, str, or Path, optional
        Loaded target dictionary or path to ``melchert_fig1_beta2.json``.

    Returns
    -------
    spline : CubicSpline
        Cubic spline interpolating ``beta_2(omega)`` [s^2/m] over ``[omega_min, omega_max]``.
    omega_min : float
        Minimum angular frequency of the digitized data [rad/s].
    omega_max : float
        Maximum angular frequency of the digitized data [rad/s].
    """
    if target_data is None or isinstance(target_data, (str, Path)):
        data = load_target_beta2(target_data)
    else:
        data = target_data
    lam_m = np.asarray(data["wavelength_nm"], dtype=float) * nano
    omega_data = 2.0 * pi * c / lam_m
    beta2_data = np.asarray(data["beta2_ps2_per_m"], dtype=float) * (pico**2)
    order = np.argsort(omega_data)
    omega_sorted = omega_data[order]
    beta2_sorted = beta2_data[order]
    spline = CubicSpline(omega_sorted, beta2_sorted, extrapolate=False)
    return spline, float(omega_sorted[0]), float(omega_sorted[-1])


def _resolve_host_input(
    host_obj: dict[str, Any] | str | Path | None,
    dz: float | None,
    dt: float | None,
) -> tuple[dict[str, Any], float, float]:
    """
    Extract ``(host_dict, dz_m, dt_s)`` from a host dict or a ``fit_host.py`` JSON payload.

    Parameters
    ----------
    host_obj : dict, str, or Path
        Either a host dictionary ``{"eps_inf": ..., "poles": [...]}``, a full
        host JSON dictionary ``{"host": ..., "grid": {"dz_m": ..., "dt_s": ...}}``,
        or a path to the JSON file.
    dz : float, optional
        Grid cell size ``dz`` [m] (overrides ``grid.dz_m`` when given).
    dt : float, optional
        Grid time step ``dt`` [s] (overrides ``grid.dt_s`` when given).

    Returns
    -------
    inner_host : dict
        Host dictionary with ``eps_inf`` [-] and ``poles``.
    dz_val : float
        Spatial grid step [m].
    dt_val : float
        Temporal grid step [s].
    """
    if isinstance(host_obj, (str, Path)):
        payload = json.loads(Path(host_obj).read_text(encoding="utf-8"))
    elif isinstance(host_obj, dict):
        payload = host_obj
    else:
        raise ValueError(
            "Host specification must be a dict or path to a host JSON file."
        )

    if "host" in payload and isinstance(payload["host"], dict):
        inner_host = payload["host"]
        grid = payload.get("grid", {})
        dz_val = float(dz) if dz is not None else float(grid["dz_m"])
        dt_val = float(dt) if dt is not None else float(grid["dt_s"])
    else:
        inner_host = payload
        grid = payload.get("grid", {})
        if dz is None and "dz_m" not in grid:
            raise ValueError(
                "Grid step `dz` [m] is required when `grid.dz_m` is absent."
            )
        if dt is None and "dt_s" not in grid:
            raise ValueError(
                "Time step `dt` [s] is required when `grid.dt_s` is absent."
            )
        dz_val = float(dz) if dz is not None else float(grid["dz_m"])
        dt_val = float(dt) if dt is not None else float(grid["dt_s"])
    return inner_host, dz_val, dt_val


def build_absorber_alpha(
    omega: np.ndarray,
    valid_mask: np.ndarray,
    omega0: float,
    *,
    omega_min_frac: float = 0.2,
    absorber_ramp_rad_fs: float = 0.2,
    absorber_alpha_per_mm: float = 20.0,
) -> np.ndarray:
    """
    Build the smooth ``sin^2`` spectral absorber attenuation profile ``alpha(Omega)`` [1/m].

    Outside ``valid_mask`` and for ``omega <= omega_min_frac * omega0``, ``alpha``
    rises smoothly with a ``sin^2`` ramp of width ``absorber_ramp_rad_fs`` [rad/fs]
    up to ``absorber_alpha_per_mm`` [1/mm].

    Parameters
    ----------
    omega : ndarray
        Total angular frequency ``omega0 + Omega`` [rad/s].
    valid_mask : ndarray of bool
        Boolean mask of valid dispersion bins.
    omega0 : float
        Carrier angular frequency [rad/s].
    omega_min_frac : float, optional
        Minimum valid frequency fraction ``omega / omega0`` [-]. Default ``0.2``.
    absorber_ramp_rad_fs : float, optional
        Ramp width in angular frequency [rad/fs]. Default ``0.2``.
    absorber_alpha_per_mm : float, optional
        Maximum spectral attenuation coefficient [1/mm]. Default ``20.0``.

    Returns
    -------
    alpha : ndarray
        Attenuation profile ``alpha(Omega)`` [1/m] (zero inside the valid passband).
    """
    w = np.asarray(omega, dtype=float)
    alpha_max = float(absorber_alpha_per_mm) / milli
    ramp_width = float(absorber_ramp_rad_fs) / femto
    w_min_cut = float(omega_min_frac) * float(omega0)
    eff_valid = np.asarray(valid_mask, dtype=bool) & (w > w_min_cut)

    alpha = np.zeros_like(w, dtype=float)
    if alpha_max <= 0.0 or np.all(eff_valid) or not np.any(eff_valid):
        return alpha

    valid_w = np.sort(w[eff_valid])
    w_lo = float(valid_w[0])
    w_hi = float(valid_w[-1])

    # Distance in rad/s to the nearest valid frequency bin
    idx_right = np.searchsorted(valid_w, w, side="left")
    idx_right_clipped = np.clip(idx_right, 0, valid_w.size - 1)
    idx_left_clipped = np.clip(idx_right - 1, 0, valid_w.size - 1)
    dist = np.minimum(
        np.abs(w - valid_w[idx_right_clipped]),
        np.abs(w - valid_w[idx_left_clipped]),
    )
    dist = np.where(w < w_lo, w_lo - w, dist)
    dist = np.where(w > w_hi, w - w_hi, dist)
    dist = np.where(w <= w_min_cut, np.maximum(dist, w_min_cut - w), dist)
    dist = np.where(eff_valid, 0.0, np.maximum(dist, 0.0))

    if ramp_width > 0.0:
        xi = np.clip(dist / ramp_width, 0.0, 1.0)
        alpha = np.where(eff_valid, 0.0, alpha_max * (np.sin(0.5 * pi * xi) ** 2))
    else:
        alpha = np.where(eff_valid, 0.0, alpha_max)
    return alpha


def build_D(
    kind: str,
    omega0: float,
    Omega: np.ndarray,
    host_or_beta2: Any = None,
    dz: float | None = None,
    dt: float | None = None,
    *,
    target_data: dict[str, Any] | str | Path | None = None,
    host: dict[str, Any] | str | Path | None = None,
    host_json: str | Path | None = None,
    beta2: float | None = None,
    beta3: float = 0.0,
    omega_min_frac: float = 0.2,
    absorber_ramp_rad_fs: float = 0.2,
    absorber_alpha_per_mm: float = 20.0,
    n_fine: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the spectral dispersion operator ``D(Omega)`` [1/m] and valid-bin mask.

    For ``kind='target'``, integrates the Melchert Fig. 1 ``beta_2`` cubic spline::

        D(Omega) = int_{omega0}^{omega0 + Omega} (omega0 + Omega - w') beta_2(w') dw'

    by cumulative integration on a fine ``omega`` grid followed by cubic-spline
    interpolation (exact for the spline), valid inside the data's ``omega`` range.

    For ``kind='host'``, evaluates ``k = host_model.k_discrete(host, omega0 + Omega, dz, dt)``
    and ``beta_0, beta_1`` from :func:`host_model.taylor_coefficients` at ``omega0``,
    returning ``D = k - beta_0 - beta_1 * Omega``, valid where ``k`` is finite.

    For ``kind='taylor'``, evaluates ``0.5 * beta_2 * Omega^2 + (1/6) * beta_3 * Omega^3``.

    Outside the valid range and for ``omega0 + Omega <= omega_min_frac * omega0``,
    adds ``i * alpha(Omega)`` to ``D`` with a ``sin^2`` ramp of width
    ``absorber_ramp_rad_fs`` [rad/fs] up to ``absorber_alpha_per_mm`` [1/mm].

    Parameters
    ----------
    kind : {'target', 'host', 'taylor'}
        Dispersion operator type.
    omega0 : float
        Carrier angular frequency ``omega_0`` [rad/s].
    Omega : ndarray
        Relative angular frequency grid ``omega - omega_0`` [rad/s].
    host_or_beta2 : dict, str, Path, or float, optional
        Convenience positional argument: host dict/path for ``kind='host'``,
        target dict/path for ``kind='target'``, or ``beta2`` [s^2/m] for ``kind='taylor'``.
    dz : float, optional
        Spatial step ``dz`` [m] for ``kind='host'``.
    dt : float, optional
        Time step ``dt`` [s] for ``kind='host'``.
    target_data : dict, str, or Path, optional
        Target ``beta_2`` data or JSON path for ``kind='target'``.
    host : dict, str, or Path, optional
        Host dictionary or JSON path for ``kind='host'``.
    host_json : str or Path, optional
        Path to host JSON written by ``fit_host.py`` for ``kind='host'``.
    beta2 : float, optional
        Second-order dispersion ``beta_2(omega_0)`` [s^2/m] for ``kind='taylor'``.
    beta3 : float, optional
        Third-order dispersion ``beta_3(omega_0)`` [s^3/m] for ``kind='taylor'``.
        Default ``0.0``.
    omega_min_frac : float, optional
        Low-frequency absorber cutoff ``omega / omega_0`` [-]. Default ``0.2``.
    absorber_ramp_rad_fs : float, optional
        Absorber ``sin^2`` ramp width [rad/fs]. Default ``0.2``.
    absorber_alpha_per_mm : float, optional
        Maximum absorber attenuation [1/mm]. Default ``20.0``.
    n_fine : int, optional
        Number of fine ``omega`` grid points for cumulative integration in
        ``kind='target'``. Default ``65536``.

    Returns
    -------
    D : ndarray
        Dispersion operator ``D(Omega)`` [1/m] (complex when absorber is active
        on invalid bins).
    valid_mask : ndarray of bool
        Boolean mask of valid frequency bins.
    """
    w0 = float(omega0)
    Omega_arr = np.asarray(Omega, dtype=float)
    omega = w0 + Omega_arr
    kind_clean = str(kind).strip().lower()
    w_min_cut = float(omega_min_frac) * w0

    if kind_clean == "target":
        tgt = target_data if target_data is not None else host_or_beta2
        spline, w_min_data, w_max_data = target_beta2_spline(tgt)
        if not (w_min_data <= w0 <= w_max_data):
            raise ValueError(
                f"Carrier omega0={w0:.4e} rad/s outside target range [{w_min_data:.4e}, {w_max_data:.4e}]."
            )
        # Fine omega grid containing w0 for cumulative integration of the spline
        w_fine = np.linspace(w_min_data, w_max_data, int(n_fine))
        idx_ins = int(np.searchsorted(w_fine, w0))
        if idx_ins >= w_fine.size or w_fine[idx_ins] != w0:
            w_fine = np.insert(w_fine, idx_ins, w0)
            idx_ins = int(np.searchsorted(w_fine, w0))
        b2_fine = spline(w_fine)
        b1_cum = cumulative_trapezoid(b2_fine, w_fine, initial=0.0)
        b1_fine = b1_cum - float(b1_cum[idx_ins])
        d_cum = cumulative_trapezoid(b1_fine, w_fine, initial=0.0)
        d_fine = d_cum - float(d_cum[idx_ins])
        d_interp = CubicSpline(w_fine, d_fine, extrapolate=False)

        valid_mask = (omega >= w_min_data) & (omega <= w_max_data) & (omega > w_min_cut)
        w_clamped = np.clip(omega, w_min_data, w_max_data)
        D_real = np.nan_to_num(d_interp(w_clamped), nan=0.0)

    elif kind_clean == "host":
        host_spec = (
            host
            if host is not None
            else (host_json if host_json is not None else host_or_beta2)
        )
        inner_host, dz_val, dt_val = _resolve_host_input(host_spec, dz, dt)

        def kfun(w: np.ndarray | float) -> np.ndarray:
            return host_model.k_discrete(inner_host, w, dz_val, dt_val)

        tc = host_model.taylor_coefficients(kfun, w0)
        beta0 = tc["beta0"]
        beta1 = tc["beta1"]
        k_vals = host_model.k_discrete(inner_host, omega, dz_val, dt_val)
        valid_mask = np.isfinite(k_vals) & (omega > w_min_cut)
        D_real = np.where(
            np.isfinite(k_vals),
            k_vals - beta0 - beta1 * Omega_arr,
            0.5 * tc["beta2"] * (Omega_arr**2),
        )

    elif kind_clean == "taylor":
        b2_val = beta2 if beta2 is not None else host_or_beta2
        if b2_val is None:
            raise ValueError("`beta2` [s^2/m] is required for kind='taylor'.")
        b2 = float(b2_val)
        b3 = float(dz) if (beta3 == 0.0 and dz is not None) else float(beta3)
        valid_mask = omega > w_min_cut
        D_real = 0.5 * b2 * (Omega_arr**2) + (1.0 / 6.0) * b3 * (Omega_arr**3)

    else:
        raise ValueError(
            f"Unknown dispersion kind {kind!r}; expected 'target', 'host', or 'taylor'."
        )

    alpha = build_absorber_alpha(
        omega,
        valid_mask,
        w0,
        omega_min_frac=omega_min_frac,
        absorber_ramp_rad_fs=absorber_ramp_rad_fs,
        absorber_alpha_per_mm=absorber_alpha_per_mm,
    )
    if np.any(alpha > 0.0):
        return D_real + 1j * alpha, valid_mask
    return D_real, valid_mask


def build_p(
    kind: str,
    omega0: float,
    Omega: np.ndarray,
    *,
    host: dict[str, Any] | str | Path | None = None,
    dz: float | None = None,
    dt: float | None = None,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Build the spectral nonlinear prefactor ``p(Omega)`` [-].

    Parameters
    ----------
    kind : {'standard', 'maxwell_1d', 'none'}
        Nonlinear prefactor model:
        - ``'standard'``: ``1 + Omega / omega0`` (Melchert).
        - ``'maxwell_1d'``: ``omega^2 k_0 / (omega0^2 k(omega))`` inside the
          host's valid range and ``1 + Omega / omega0`` outside.
        - ``'none'``: ``1`` (no self-steepening).
    omega0 : float
        Carrier angular frequency ``omega_0`` [rad/s].
    Omega : ndarray
        Relative angular frequency grid ``omega - omega_0`` [rad/s].
    host : dict, str, or Path, optional
        Host dictionary or JSON path (required for ``kind='maxwell_1d'``).
    dz : float, optional
        Spatial step [m] for ``kind='maxwell_1d'``.
    dt : float, optional
        Time step [s] for ``kind='maxwell_1d'``.
    valid_mask : ndarray of bool, optional
        Optional valid-bin mask for ``kind='maxwell_1d'``.

    Returns
    -------
    p : ndarray
        Dimensionless spectral nonlinear prefactor ``p(Omega)`` [-].
    """
    w0 = float(omega0)
    Omega_arr = np.asarray(Omega, dtype=float)
    kind_clean = str(kind).strip().lower()
    if kind_clean == "none":
        return np.ones_like(Omega_arr, dtype=float)
    p_std = np.maximum(1.0 + Omega_arr / w0, 0.0)
    if kind_clean == "standard":
        return p_std
    if kind_clean == "maxwell_1d":
        if host is None:
            raise ValueError("`host` is required for nonlinear prefactor 'maxwell_1d'.")
        inner_host, dz_val, dt_val = _resolve_host_input(host, dz, dt)
        omega = w0 + Omega_arr
        k_vals = host_model.k_discrete(inner_host, omega, dz_val, dt_val)
        k0 = float(host_model.k_discrete(inner_host, w0, dz_val, dt_val))
        valid = np.isfinite(k_vals) & (k_vals > 0.0) & (omega > 0.0)
        if valid_mask is not None:
            valid = valid & np.asarray(valid_mask, dtype=bool)
        k_safe = np.where(valid, k_vals, k0)
        return np.where(valid, (omega**2 * k0) / (w0**2 * k_safe), p_std)
    raise ValueError(
        f"Unknown nonlinear prefactor {kind!r}; expected 'standard', 'maxwell_1d', or 'none'."
    )


def build_raman(
    variant: str,
    n_t: int,
    dt: float,
    sources: dict[str, Any] | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """
    Sample and normalize the causal Raman impulse response ``h_R(t')`` [1/s] on ``t' = n dT``.

    Uses :meth:`wakis.nonlinear.KerrMaterial.raman_impulse_response` with
    parameters read from ``sources/material_sources.json`` and normalizes the
    discrete kernel so ``sum(h_R) * dT = 1``.

    Parameters
    ----------
    variant : {'none', 'melchert', 'phonon_line'}
        Raman parameter variant from ``material_sources.json``.
    n_t : int
        Number of temporal grid points ``N_t`` [-].
    dt : float
        Temporal grid spacing ``dT`` [s].
    sources : dict, optional
        Loaded ``material_sources.json`` dictionary. Loaded from default path if None.

    Returns
    -------
    f_R : float
        Fractional Raman contribution ``f_R`` [-].
    h_R : ndarray
        Normalized Raman impulse response ``h_R(n * dT)`` [1/s] of length ``n_t``.
    info : dict
        Metadata dictionary including ``raw_integral`` [-], ``normalized_integral`` [-],
        ``tau_1_s`` [s], ``tau_2_s`` [s], and first moment ``T_R_s`` [s].
    """
    src = load_material_sources() if sources is None else sources
    var_clean = str(variant).strip().lower()
    n_pts = int(n_t)
    dT = float(dt)
    t_prime = np.arange(n_pts, dtype=float) * dT

    if var_clean == "none":
        rm = src["raman_melchert"]
        tau_1 = float(rm["tau_1_fs"]) * femto
        tau_2 = float(rm["tau_2_fs"]) * femto
        h_zero = np.zeros(n_pts, dtype=float)
        return (
            0.0,
            h_zero,
            {
                "variant": "none",
                "f_R": 0.0,
                "tau_1_s": tau_1,
                "tau_2_s": tau_2,
                "raw_integral": 0.0,
                "normalized_integral": 0.0,
                "T_R_s": 0.0,
            },
        )

    if var_clean == "melchert":
        rm = src["raman_melchert"]
        f_R = float(rm["f_R"])
        tau_1 = float(rm["tau_1_fs"]) * femto
        tau_2 = float(rm["tau_2_fs"]) * femto
    elif var_clean == "phonon_line":
        rm = src["raman_melchert"]
        rp = src["raman_phonon_line"]
        f_R = float(rm["f_R"])
        stokes_cm_inv = float(rp["stokes_shift_cm-1"])
        # tau_1 = 1 / (2 pi c * stokes_shift_cm-1 * 100) [s]
        tau_1 = 1.0 / (2.0 * pi * c * (stokes_cm_inv / centi))
        tau_2 = float(rp["dephasing_time_ps"]) * pico
    else:
        raise ValueError(
            f"Unknown Raman variant {variant!r}; expected 'none', 'melchert', or 'phonon_line'."
        )

    mat = KerrMaterial(f_R=f_R, tau_1=tau_1, tau_2=tau_2)
    h_raw = np.asarray(mat.raman_impulse_response(t_prime), dtype=float)
    raw_integral = float(np.sum(h_raw) * dT)
    if raw_integral <= 0.0:
        raise ValueError(
            f"Raman impulse response integral must be > 0, got {raw_integral}."
        )
    h_norm = h_raw / raw_integral
    norm_integral = float(np.sum(h_norm) * dT)
    T_R = float(f_R * np.sum(t_prime * h_norm) * dT)
    return (
        f_R,
        h_norm,
        {
            "variant": var_clean,
            "f_R": f_R,
            "tau_1_s": tau_1,
            "tau_2_s": tau_2,
            "raw_integral": raw_integral,
            "normalized_integral": norm_integral,
            "T_R_s": T_R,
        },
    )


def pulse_fwhm_and_tsc(
    t: np.ndarray,
    intensity: np.ndarray,
    t0: float | None = None,
) -> dict[str, float | None]:
    """
    Compute intensity FWHM [s] by linear interpolation of half-maximum crossings around the global peak.

    Also computes the equivalent hyperbolic-secant duration
    ``t_SC = FWHM / (2 arccosh(sqrt(2)))`` [s] and compression factor
    ``F_SC = t0 / t_SC`` [-].

    Parameters
    ----------
    t : ndarray
        Uniform periodic time grid [s].
    intensity : ndarray
        Instantaneous optical power ``|A(t)|^2`` [W].
    t0 : float, optional
        Initial pulse duration parameter ``t_0`` [s].

    Returns
    -------
    dict
        Dictionary with ``fwhm_s`` [s], ``t_SC_s`` [s], ``F_SC`` [-], and ``P_peak`` [W].
    """
    t_arr = np.asarray(t, dtype=float)
    I_arr = np.asarray(intensity, dtype=float)
    n_pts = I_arr.size
    dT = float(t_arr[1] - t_arr[0])

    i_peak = int(np.argmax(I_arr))
    p_peak = float(I_arr[i_peak])
    if p_peak <= 0.0:
        return {"fwhm_s": 0.0, "t_SC_s": 0.0, "F_SC": None, "P_peak": 0.0}

    half_max = 0.5 * p_peak
    # Center the peak in the periodic window to avoid boundary wrap-around artifacts
    i_c = n_pts // 2
    I_roll = np.roll(I_arr, i_c - i_peak)
    t_rel = (np.arange(n_pts, dtype=float) - i_c) * dT

    # Search left from i_c for the first crossing <= half_max
    left_slice = I_roll[: i_c + 1][::-1]
    below_left = np.flatnonzero(left_slice <= half_max)
    if below_left.size > 0:
        k_left = int(below_left[0])
        j_lo = i_c - k_left
        j_hi = j_lo + 1
        denom = float(I_roll[j_hi] - I_roll[j_lo])
        frac = (half_max - float(I_roll[j_lo])) / denom if denom != 0.0 else 0.0
        t_left = float(t_rel[j_lo]) + frac * dT
    else:
        t_left = float(t_rel[0])

    # Search right from i_c for the first crossing <= half_max
    right_slice = I_roll[i_c:]
    below_right = np.flatnonzero(right_slice <= half_max)
    if below_right.size > 0:
        k_right = int(below_right[0])
        j_hi = i_c + k_right
        j_lo = j_hi - 1
        denom = float(I_roll[j_hi] - I_roll[j_lo])
        frac = (half_max - float(I_roll[j_lo])) / denom if denom != 0.0 else 0.0
        t_right = float(t_rel[j_lo]) + frac * dT
    else:
        t_right = float(t_rel[-1])

    fwhm_s = float(max(0.0, t_right - t_left))
    sech_fwhm_factor = float(2.0 * np.arccosh(np.sqrt(2.0)))
    t_sc_s = fwhm_s / sech_fwhm_factor
    f_sc = (float(t0) / t_sc_s) if (t0 is not None and t_sc_s > 0.0) else None
    return {
        "fwhm_s": fwhm_s,
        "t_SC_s": t_sc_s,
        "F_SC": f_sc,
        "P_peak": p_peak,
    }


def gated_spectral_centroid(
    At: np.ndarray,
    t: np.ndarray,
    Omega: np.ndarray,
    gate_s: float,
    valid_mask: np.ndarray | None = None,
) -> float:
    """
    Compute the gated spectral centroid ``Omega_c`` [rad/s] of the highest ``|A|^2`` peak.

    Applies a super-Gaussian temporal gate of order 4
    (``exp(-((t - t_peak) / gate_s)^8)`` on the periodic window) around the
    global maximum of ``|A(t)|^2`` and returns the power-weighted spectral
    centroid ``sum(Omega |A_gated(Omega)|^2) / sum(|A_gated(Omega)|^2)``.

    Parameters
    ----------
    At : ndarray
        Complex time-domain envelope ``A(t)`` [W^(1/2)].
    t : ndarray
        Uniform periodic time grid [s].
    Omega : ndarray
        FFT angular frequency offset grid ``Omega = 2 pi fftfreq(N_t, dT)`` [rad/s].
    gate_s : float
        Super-Gaussian half-width [s].
    valid_mask : ndarray of bool, optional
        Optional valid frequency bin mask.

    Returns
    -------
    Omega_c : float
        Gated spectral centroid ``Omega_c`` [rad/s].
    """
    I_t = np.abs(At) ** 2
    n_pts = At.size
    dT = float(t[1] - t[0])
    T_win = n_pts * dT
    i_peak = int(np.argmax(I_t))
    t_peak = float(t[i_peak])
    dt_periodic = ((t - t_peak + 0.5 * T_win) % T_win) - 0.5 * T_win
    if gate_s > 0.0:
        gate = np.exp(-((dt_periodic / float(gate_s)) ** 8))
    else:
        gate = np.ones_like(t, dtype=float)
    Aw_gated = np.fft.ifft(At * gate)
    spec = np.abs(Aw_gated) ** 2
    if valid_mask is not None:
        spec = np.where(valid_mask, spec, 0.0)
    denom = float(np.sum(spec))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(Omega * spec) / denom)


def first_local_maximum_z(z: np.ndarray, p_peak: np.ndarray) -> float:
    """
    Find the fission point ``z_fiss`` [m] defined as the first local maximum of ``P_peak(z)``.

    Parameters
    ----------
    z : ndarray
        Saved propagation distance array [m].
    p_peak : ndarray
        Peak power trajectory ``P_peak(z)`` [W].

    Returns
    -------
    z_fiss : float
        Propagation distance of the first local maximum of ``P_peak(z)`` [m].
    """
    z_arr = np.asarray(z, dtype=float)
    p_arr = np.asarray(p_peak, dtype=float)
    for idx in range(1, p_arr.size - 1):
        if (
            p_arr[idx] > p_arr[idx - 1]
            and p_arr[idx] >= p_arr[idx + 1]
            and p_arr[idx] > p_arr[0]
        ):
            return float(z_arr[idx])
    return float(z_arr[int(np.argmax(p_arr))])


def propagate(
    At0: np.ndarray,
    t: np.ndarray,
    omega0: float,
    D: np.ndarray,
    p: np.ndarray | float | str,
    gamma: float,
    f_R: float,
    h_R: np.ndarray | None,
    z_max: float,
    dz: float,
    z_save: float | np.ndarray | None = None,
    absorb: np.ndarray | dict[str, Any] | bool | float | None = None,
    *,
    valid_mask: np.ndarray | None = None,
    t0: float | None = None,
    gate_fs: float = 60.0,
    trace_every_m: float | None = None,
    z_snapshots_m: tuple[float, ...] | list[float] = (),
    omega_trace_range_rad_fs: tuple[float, float] = (-1.0, 2.0),
    n_omega_trace: int = 1024,
    t_trace_range_ps: tuple[float, float] = (-0.5, 2.5),
    n_t_trace: int = 1024,
) -> dict[str, Any]:
    """
    Propagate a pulse envelope ``A(z, t)`` [W^(1/2)] along ``z`` using RK4IP.

    Solves the spectral-domain GNLSE under ``A(t) = sum_Omega A_Omega exp(-i Omega t)``
    (``Aw = np.fft.ifft(At)``, ``At = np.fft.fft(Aw)``)::

        dA_Omega / dz = i D(Omega) A_Omega + i gamma p(Omega) F[A (R * |A|^2)],
        R(t) = (1 - f_R) delta(t) + f_R h_R(t),

    using the 4th-order Runge-Kutta in the Interaction Picture (RK4IP) integrator
    (Hult, J. Lightwave Technol. 25, 3770 (2007), doi:10.1109/JLT.2007.909373)
    with fixed step ``dz``.

    Parameters
    ----------
    At0 : ndarray
        Initial complex temporal envelope ``A(0, t)`` [W^(1/2)] of shape ``(N_t,)``.
    t : ndarray
        Uniform periodic time grid [s] of shape ``(N_t,)``.
    omega0 : float
        Carrier angular frequency ``omega_0`` [rad/s].
    D : ndarray
        Spectral dispersion operator ``D(Omega)`` [1/m] on
        ``Omega = 2 pi np.fft.fftfreq(N_t, dT)`` (real or complex with ``+i alpha``).
    p : ndarray, float, or str
        Nonlinear spectral prefactor ``p(Omega)`` [-] on the FFT grid (or
        ``'standard'`` / ``'none'``).
    gamma : float
        Nonlinear waveguide parameter ``gamma`` [1/(W m)].
    f_R : float
        Fractional Raman contribution ``f_R`` in ``[0, 1]`` [-].
    h_R : ndarray or None
        Causal Raman impulse response sampled at ``t' = n dT`` (``n = 0..N_t-1``)
        [1/s], normalized so ``sum(h_R) * dT = 1``.
    z_max : float
        Total propagation distance ``z_max`` [m].
    dz : float
        Integration step size ``dz`` [m].
    z_save : float, ndarray, or None, optional
        Save interval in ``z`` [m] (or explicit array of saved ``z`` positions [m]).
        Defaults to ``z_max / 100``.
    absorb : ndarray, dict, bool, float, or None, optional
        Spectral absorber attenuation ``alpha(Omega)`` [1/m] (or dict with
        ``'alpha'`` and ``'valid_mask'``). When ``D`` is already complex, its
        imaginary part ``Im(D)`` provides ``alpha(Omega)`` unless overridden here.
    valid_mask : ndarray of bool, optional
        Mask of valid frequency bins for photon-number tracking. Inferred from
        ``alpha == 0`` and ``omega0 + Omega > 0`` when None.
    t0 : float, optional
        Input pulse duration parameter ``t_0`` [s] for ``F_SC = t_0 / t_SC``.
        Inferred from ``At0`` FWHM when None.
    gate_fs : float, optional
        Super-Gaussian (order 4) half-width for SSFS spectral centroid gating [fs].
        Default ``60.0``.
    trace_every_m : float, optional
        Interval in ``z`` [m] for saving decimated 2D spectral/temporal traces.
        Defaults to ``z_save``.
    z_snapshots_m : sequence of float, optional
        Specific ``z`` distances [m] at which full-resolution ``(At, Aw)``
        snapshots are retained (e.g. ``3.0e-3`` m for Case A).
    omega_trace_range_rad_fs : tuple of float, optional
        Detuning range ``(Omega_min, Omega_max)`` [rad/fs] for decimated spectral
        traces. Default ``(-1.0, 2.0)``.
    n_omega_trace : int, optional
        Number of decimated frequency bins for plotting traces. Default ``1024``.
    t_trace_range_ps : tuple of float, optional
        Time window ``(t_min, t_max)`` [ps] for decimated temporal traces.
        Default ``(-0.5, 2.5)``.
    n_t_trace : int, optional
        Number of decimated time bins for plotting traces. Default ``1024``.

    Returns
    -------
    dict
        Dictionary containing saved ``z`` coordinates, metric trajectories
        (``P_peak``, ``C_ph``, ``Omega_c_rad_fs``, ``Omega_c_THz``, ``lambda_c_nm``),
        scalar summary metrics (``z_SC``, ``t_SC_s``, ``F_SC``, ``z_fiss``,
        ``C_ph_max_rel_drift``, ``C_ph_absorbed``), full-resolution fields at
        ``z_SC``, ``z_max``, and requested snapshots, and decimated 2D traces.
    """
    At = np.asarray(At0, dtype=np.complex128).copy()
    t_arr = np.asarray(t, dtype=float)
    n_t = At.size
    dT = float(t_arr[1] - t_arr[0])
    w0 = float(omega0)
    Omega = 2.0 * pi * np.fft.fftfreq(n_t, d=dT)
    omega = w0 + Omega

    D_arr = np.asarray(D)
    D_real = np.real(D_arr).astype(float, copy=False)
    alpha_from_D = (
        np.imag(D_arr).astype(float, copy=False)
        if np.iscomplexobj(D_arr)
        else np.zeros(n_t, dtype=float)
    )

    if isinstance(absorb, dict):
        if valid_mask is None and "valid_mask" in absorb:
            valid_mask = np.asarray(absorb["valid_mask"], dtype=bool)
        alpha = np.asarray(absorb.get("alpha", alpha_from_D), dtype=float)
    elif absorb is None or absorb is True:
        alpha = alpha_from_D
    elif absorb is False:
        alpha = np.zeros(n_t, dtype=float)
    else:
        alpha = np.broadcast_to(np.asarray(absorb, dtype=float), (n_t,)).copy()

    if valid_mask is None:
        valid_bins = (alpha <= 0.0) & (omega > 0.0)
    else:
        valid_bins = np.asarray(valid_mask, dtype=bool) & (omega > 0.0)

    pos_freq_bins = omega > 0.0
    inv_omega_valid = np.where(valid_bins, 1.0 / np.where(valid_bins, omega, 1.0), 0.0)
    out_bins = pos_freq_bins & (~valid_bins)
    inv_omega_out = np.where(out_bins, 1.0 / np.where(out_bins, omega, 1.0), 0.0)
    abs_active = (alpha > 0.0) & pos_freq_bins
    abs_idx = np.flatnonzero(abs_active)
    alpha_over_omega_abs = (
        (alpha[abs_idx] / omega[abs_idx])
        if abs_idx.size > 0
        else np.empty(0, dtype=float)
    )

    if isinstance(p, str):
        p_arr = build_p(p, w0, Omega, valid_mask=valid_bins)
    else:
        p_arr = np.broadcast_to(np.asarray(p, dtype=float), (n_t,)).copy()

    gamma_val = float(gamma)
    f_R_val = float(f_R)
    raman_raw_integral = 0.0
    if f_R_val > 0.0 and h_R is not None:
        h_arr = np.asarray(h_R, dtype=float)
        raman_raw_integral = float(np.sum(h_arr) * dT)
        if raman_raw_integral <= 0.0:
            raise ValueError(
                f"Raman kernel integral must be positive, got {raman_raw_integral}."
            )
        h_norm = h_arr / raman_raw_integral
        # Circular convolution in time domain: (h_R * I)_n = sum_m h_R[m] I[n - m] dT
        H_R_fft = np.fft.rfft(h_norm * dT)
    else:
        f_R_val = 0.0
        H_R_fft = None

    z_max_val = float(z_max)
    dz_req = float(dz)
    n_steps = max(1, int(round(z_max_val / dz_req)))
    dz_actual = z_max_val / n_steps

    if z_save is None:
        save_every = max(1, n_steps // 100)
        save_steps = set(range(0, n_steps + 1, save_every))
        save_steps.add(n_steps)
    elif np.ndim(z_save) == 0:
        z_save_val = float(z_save)
        save_every = (
            max(1, int(round(z_save_val / dz_actual))) if z_save_val > 0.0 else 1
        )
        save_steps = set(range(0, n_steps + 1, save_every))
        save_steps.add(n_steps)
    else:
        z_save_arr = np.asarray(z_save, dtype=float)
        save_steps = {
            int(np.clip(round(zv / dz_actual), 0, n_steps)) for zv in z_save_arr
        }
        save_steps.add(0)
        save_steps.add(n_steps)

    if trace_every_m is None:
        trace_every_val = (
            float(z_save)
            if (z_save is not None and np.ndim(z_save) == 0)
            else (z_max_val / 60.0)
        )
    else:
        trace_every_val = float(trace_every_m)
    trace_every_steps = (
        max(1, int(round(trace_every_val / dz_actual))) if trace_every_val > 0.0 else 1
    )
    trace_steps = set(range(0, n_steps + 1, trace_every_steps))
    trace_steps.add(n_steps)
    save_steps |= trace_steps

    snap_step_map: dict[int, float] = {}
    for z_snap in z_snapshots_m:
        s_idx = int(np.clip(round(float(z_snap) / dz_actual), 0, n_steps))
        snap_step_map[s_idx] = float(z_snap)
        save_steps.add(s_idx)

    # Infer initial t0 if not supplied
    init_metrics = pulse_fwhm_and_tsc(t_arr, np.abs(At) ** 2)
    t0_val = float(t0) if t0 is not None else float(init_metrics["t_SC_s"] or 0.0)
    gate_s = float(gate_fs) * femto

    # Linear half-step propagator E_half = exp(i * (D_real + i * alpha) * dz / 2)
    L_op = 1j * D_real - alpha
    E_half = np.exp(0.5 * dz_actual * L_op)
    nl_coeff = 1j * gamma_val * p_arr

    def _nl_op(Aw_in: np.ndarray) -> np.ndarray:
        A_t = np.fft.fft(Aw_in)
        I_t = A_t.real * A_t.real + A_t.imag * A_t.imag
        if H_R_fft is not None:
            conv = np.fft.irfft(np.fft.rfft(I_t) * H_R_fft, n=n_t)
            R_I = (1.0 - f_R_val) * I_t + f_R_val * conv
        else:
            R_I = I_t
        return nl_coeff * np.fft.ifft(A_t * R_I)

    # Set up decimated grids for plotting traces
    Omega_shift_rad_fs = np.fft.fftshift(Omega) * femto
    Omega_trace_rad_fs = np.linspace(
        float(omega_trace_range_rad_fs[0]),
        float(omega_trace_range_rad_fs[1]),
        int(n_omega_trace),
    )
    t_ps = t_arr / pico
    t_trace_ps = np.linspace(
        float(t_trace_range_ps[0]),
        float(t_trace_range_ps[1]),
        int(n_t_trace),
    )

    Aw = np.fft.ifft(At)
    spec_power_0 = np.abs(Aw) ** 2
    spec_ref_max = (
        float(np.max(spec_power_0[valid_bins]))
        if np.any(valid_bins)
        else float(np.max(spec_power_0))
    )
    if spec_ref_max <= 0.0:
        spec_ref_max = 1.0

    z_list: list[float] = []
    p_peak_list: list[float] = []
    c_ph_list: list[float] = []
    c_out_list: list[float] = []
    c_abs_list: list[float] = []
    omega_c_list: list[float] = []
    store_full_fields = (n_t * len(save_steps)) <= (2**22)
    At_saved_list: list[np.ndarray] = []
    Aw_saved_list: list[np.ndarray] = []

    trace_z_list: list[float] = []
    trace_spec_db_list: list[np.ndarray] = []
    trace_int_list: list[np.ndarray] = []

    snapshots: dict[float, dict[str, Any]] = {}
    cum_absorbed = 0.0
    prev_abs_power = (
        (np.abs(Aw[abs_idx]) ** 2) if abs_idx.size > 0 else np.empty(0, dtype=float)
    )

    best_p_peak = -1.0
    best_z_sc = 0.0
    best_At_zsc = At.copy()
    best_Aw_zsc = Aw.copy()
    prev_At_saved = At.copy()
    prev_Aw_saved = Aw.copy()
    fiss_found = False
    best_At_zfiss = At.copy()
    best_Aw_zfiss = Aw.copy()

    def _record_step(step_idx: int, Aw_cur: np.ndarray, At_cur: np.ndarray) -> None:
        nonlocal best_p_peak, best_z_sc, best_At_zsc, best_Aw_zsc
        nonlocal prev_At_saved, prev_Aw_saved, fiss_found, best_At_zfiss, best_Aw_zfiss
        z_cur = step_idx * dz_actual
        I_cur = At_cur.real * At_cur.real + At_cur.imag * At_cur.imag
        S_cur = Aw_cur.real * Aw_cur.real + Aw_cur.imag * Aw_cur.imag

        p_pk = float(np.max(I_cur))
        c_ph = float(np.sum(S_cur * inv_omega_valid))
        c_out = float(np.sum(S_cur * inv_omega_out))
        om_c = gated_spectral_centroid(
            At_cur, t_arr, Omega, gate_s, valid_mask=valid_bins
        )

        z_list.append(z_cur)
        p_peak_list.append(p_pk)
        c_ph_list.append(c_ph)
        c_out_list.append(c_out)
        c_abs_list.append(cum_absorbed)
        omega_c_list.append(om_c)
        if store_full_fields:
            At_saved_list.append(At_cur.copy())
            Aw_saved_list.append(Aw_cur.copy())

        if (
            not fiss_found
            and len(p_peak_list) >= 3
            and p_peak_list[-2] > p_peak_list[-3]
            and p_peak_list[-2] >= p_peak_list[-1]
            and p_peak_list[-2] > p_peak_list[0]
        ):
            fiss_found = True
            best_At_zfiss = prev_At_saved.copy()
            best_Aw_zfiss = prev_Aw_saved.copy()
        prev_At_saved = At_cur.copy()
        prev_Aw_saved = Aw_cur.copy()

        if p_pk > best_p_peak:
            best_p_peak = p_pk
            best_z_sc = z_cur
            best_At_zsc = At_cur.copy()
            best_Aw_zsc = Aw_cur.copy()

        if step_idx in trace_steps:
            trace_z_list.append(z_cur / milli)
            S_shift = np.where(np.fft.fftshift(valid_bins), np.fft.fftshift(S_cur), 0.0)
            S_interp = np.interp(
                Omega_trace_rad_fs,
                Omega_shift_rad_fs,
                S_shift,
                left=0.0,
                right=0.0,
            )
            s_max_local = (
                float(np.max(S_cur[valid_bins])) if np.any(valid_bins) else spec_ref_max
            )
            ref_val = s_max_local if s_max_local > 0.0 else spec_ref_max
            s_db = 10.0 * np.log10(np.maximum(S_interp / ref_val, 1.0e-30))
            trace_spec_db_list.append(s_db)
            I_interp = np.interp(t_trace_ps, t_ps, I_cur, left=0.0, right=0.0)
            trace_int_list.append(I_interp)

        if step_idx in snap_step_map:
            z_key = snap_step_map[step_idx]
            snapshots[z_key] = {
                "z_m": z_cur,
                "At": At_cur.copy(),
                "Aw": Aw_cur.copy(),
            }

    _record_step(0, Aw, At)

    for step in range(1, n_steps + 1):
        # RK4IP step (Hult 2007)
        Aw_I = E_half * Aw
        k1 = E_half * (dz_actual * _nl_op(Aw))
        k2 = dz_actual * _nl_op(Aw_I + 0.5 * k1)
        k3 = dz_actual * _nl_op(Aw_I + 0.5 * k2)
        k4 = dz_actual * _nl_op(E_half * (Aw_I + k3))
        Aw = E_half * (Aw_I + (k1 + 2.0 * k2 + 2.0 * k3) / 6.0) + k4 / 6.0

        if abs_idx.size > 0:
            cur_abs_power = Aw[abs_idx].real ** 2 + Aw[abs_idx].imag ** 2
            cum_absorbed += float(
                dz_actual
                * np.sum(alpha_over_omega_abs * (prev_abs_power + cur_abs_power))
            )
            prev_abs_power = cur_abs_power

        if step in save_steps:
            At = np.fft.fft(Aw)
            _record_step(step, Aw, At)

    At_final = np.fft.fft(Aw)
    z_saved = np.asarray(z_list, dtype=float)
    p_peak_arr = np.asarray(p_peak_list, dtype=float)
    c_ph_arr = np.asarray(c_ph_list, dtype=float)
    c_out_arr = np.asarray(c_out_list, dtype=float)
    c_abs_arr = np.asarray(c_abs_list, dtype=float)
    omega_c_arr = np.asarray(omega_c_list, dtype=float)

    c_unabs = c_ph_arr + c_out_arr + c_abs_arr
    c0 = float(c_unabs[0]) if c_unabs[0] > 0.0 else 1.0
    c_ph_max_rel_drift = float(np.max(np.abs(c_unabs - c_unabs[0])) / c0)
    c_ph_valid_max_rel_drift = float(np.max(np.abs(c_ph_arr - c_ph_arr[0])) / c0)

    sc_metrics = pulse_fwhm_and_tsc(
        t_arr, np.abs(best_At_zsc) ** 2, t0=t0_val if t0_val > 0.0 else None
    )
    z_fiss_m = first_local_maximum_z(z_saved, p_peak_arr)
    if not fiss_found:
        best_At_zfiss = best_At_zsc.copy()
        best_Aw_zfiss = best_Aw_zsc.copy()
    fiss_metrics = pulse_fwhm_and_tsc(
        t_arr, np.abs(best_At_zfiss) ** 2, t0=t0_val if t0_val > 0.0 else None
    )

    return {
        "z": z_saved,
        "z_saved": z_saved,
        "z_mm": z_saved / milli,
        "t": t_arr,
        "Omega": Omega,
        "dz_actual_m": dz_actual,
        "n_steps": n_steps,
        "At": np.asarray(At_saved_list) if store_full_fields else None,
        "Aw": np.asarray(Aw_saved_list) if store_full_fields else None,
        "At_final": At_final,
        "Aw_final": Aw,
        "At_zSC": best_At_zsc,
        "Aw_zSC": best_Aw_zsc,
        "At_zfiss": best_At_zfiss,
        "Aw_zfiss": best_Aw_zfiss,
        "snapshots": snapshots,
        "P_peak": p_peak_arr,
        "P_peak_max": float(sc_metrics["P_peak"] or best_p_peak),
        "z_SC": best_z_sc,
        "z_SC_mm": best_z_sc / milli,
        "fwhm_s": float(sc_metrics["fwhm_s"] or 0.0),
        "fwhm_fs": float(sc_metrics["fwhm_s"] or 0.0) / femto,
        "t_SC": float(sc_metrics["t_SC_s"] or 0.0),
        "t_SC_s": float(sc_metrics["t_SC_s"] or 0.0),
        "t_SC_fs": float(sc_metrics["t_SC_s"] or 0.0) / femto,
        "F_SC": sc_metrics["F_SC"],
        "z_fiss": z_fiss_m,
        "z_fiss_mm": z_fiss_m / milli,
        "P_peak_fiss": float(fiss_metrics["P_peak"] or 0.0),
        "fwhm_fiss_fs": float(fiss_metrics["fwhm_s"] or 0.0) / femto,
        "t_SC_fiss_fs": float(fiss_metrics["t_SC_s"] or 0.0) / femto,
        "F_SC_fiss": fiss_metrics["F_SC"],
        "Omega_c": omega_c_arr,
        "Omega_c_rad_s": omega_c_arr,
        "Omega_c_rad_fs": omega_c_arr * femto,
        "Omega_c_THz": (omega_c_arr / (2.0 * pi)) / tera,
        "lambda_c_nm": (2.0 * pi * c / np.maximum(w0 + omega_c_arr, 1.0)) / nano,
        "C_ph": c_ph_arr,
        "C_ph_absorbed": float(cum_absorbed),
        "C_ph_absorbed_rel": float(cum_absorbed / c0),
        "C_ph_absorbed_trace": c_abs_arr,
        "C_ph_max_rel_drift": c_ph_max_rel_drift,
        "C_ph_valid_max_rel_drift": c_ph_valid_max_rel_drift,
        "raman_raw_integral": raman_raw_integral,
        "trace_z_mm": np.asarray(trace_z_list, dtype=float),
        "trace_Omega_rad_fs": Omega_trace_rad_fs,
        "trace_spectra_dB": np.asarray(trace_spec_db_list, dtype=float),
        "trace_t_ps": t_trace_ps,
        "trace_intensity_W": np.asarray(trace_int_list, dtype=float),
    }


def dispersion_beta2_and_zdw(
    kind: str,
    omega0: float,
    *,
    target_data: dict[str, Any] | str | Path | None = None,
    host: dict[str, Any] | str | Path | None = None,
    dz: float | None = None,
    dt: float | None = None,
) -> dict[str, float | None]:
    """
    Evaluate ``beta_2(omega_0)`` [s^2/m] and the blue-side zero-dispersion detuning ``Omega_ZDW`` [rad/s].

    Finds the root of ``beta_2(omega) = 0`` between the pump ``omega_0`` and the
    blue end of the valid dispersion range.

    Parameters
    ----------
    kind : {'target', 'host'}
        Dispersion operator type.
    omega0 : float
        Pump angular frequency ``omega_0`` [rad/s].
    target_data : dict, str, or Path, optional
        Target ``beta_2`` data for ``kind='target'``.
    host : dict, str, or Path, optional
        Host specification for ``kind='host'``.
    dz : float, optional
        Grid spacing ``dz`` [m] for ``kind='host'``.
    dt : float, optional
        Time step ``dt`` [s] for ``kind='host'``.

    Returns
    -------
    dict
        Dictionary with ``beta2_s2_m`` [s^2/m], ``beta2_ps2_m`` [ps^2/m],
        ``omega_zdw_rad_s`` [rad/s], ``Omega_zdw_rad_s`` [rad/s],
        ``Omega_zdw_rad_fs`` [rad/fs], and ``lambda_zdw_nm`` [nm].
    """
    w0 = float(omega0)
    kind_clean = str(kind).strip().lower()

    if kind_clean == "target":
        spline, _w_min, w_max = target_beta2_spline(target_data)
        b2_w0 = float(spline(w0))
        w_scan = np.linspace(w0, w_max, 2048)
        b2_scan = spline(w_scan)

        def b2_fun(w: float) -> float:
            return float(spline(w))

    elif kind_clean == "host":
        inner_host, dz_val, dt_val = _resolve_host_input(host, dz, dt)

        def kfun(w: np.ndarray | float) -> np.ndarray:
            return host_model.k_discrete(inner_host, w, dz_val, dt_val)

        tc0 = host_model.taylor_coefficients(kfun, w0)
        b2_w0 = float(tc0["beta2"])
        w_upper = min(4.0 * w0, 0.98 * pi / dt_val)
        w_scan_raw = np.linspace(w0, w_upper, 512)
        k_scan = kfun(w_scan_raw)
        finite_idx = np.flatnonzero(np.isfinite(k_scan))
        w_max = (
            float(w_scan_raw[finite_idx[-1]]) * 0.99
            if finite_idx.size > 2
            else w0 * 1.5
        )
        w_scan = np.linspace(w0, w_max, 256)
        b2_scan = np.array(
            [host_model.taylor_coefficients(kfun, float(w))["beta2"] for w in w_scan]
        )

        def b2_fun(w: float) -> float:
            return float(host_model.taylor_coefficients(kfun, float(w))["beta2"])

    else:
        raise ValueError(f"Unsupported dispersion kind {kind!r} for ZDW lookup.")

    omega_zdw: float | None = None
    sign_changes = np.flatnonzero((b2_scan[:-1] <= 0.0) & (b2_scan[1:] >= 0.0))
    if sign_changes.size > 0:
        idx = int(sign_changes[0])
        omega_zdw = float(
            brentq(b2_fun, float(w_scan[idx]), float(w_scan[idx + 1]), xtol=1.0e6)
        )

    if omega_zdw is not None:
        Omega_zdw = omega_zdw - w0
        lam_zdw_nm = (2.0 * pi * c / omega_zdw) / nano
    else:
        Omega_zdw = None
        lam_zdw_nm = None

    return {
        "beta2_s2_m": b2_w0,
        "beta2_ps2_m": b2_w0 / (pico**2),
        "omega_zdw_rad_s": omega_zdw,
        "Omega_zdw_rad_s": Omega_zdw,
        "Omega_zdw_rad_fs": (Omega_zdw * femto) if Omega_zdw is not None else None,
        "lambda_zdw_nm": lam_zdw_nm,
    }


def analyze_case_a_spectrum(
    Aw: np.ndarray,
    omega0: float,
    Omega: np.ndarray,
    valid_mask: np.ndarray,
    Omega_zdw_rad_s: float,
    sources: dict[str, Any],
    threshold_db: float = -40.0,
) -> dict[str, Any]:
    """
    Compute Case A spectral metrics at ``z = caseA_z_mm`` and compare with ``melchert_inferred``.

    Finds the dispersive-wave (DW) peak for ``Omega > Omega_ZDW`` and the
    outermost ``-40 dB`` spectral edges on the red and blue sides.

    Parameters
    ----------
    Aw : ndarray
        Spectral envelope ``A_Omega(z)`` [W^(1/2)] at ``z = caseA_z_mm``.
    omega0 : float
        Pump angular frequency [rad/s].
    Omega : ndarray
        FFT angular frequency offset grid [rad/s].
    valid_mask : ndarray of bool
        Boolean mask of valid dispersion bins.
    Omega_zdw_rad_s : float
        Blue-side zero-dispersion detuning ``Omega_ZDW`` [rad/s].
    sources : dict
        Loaded ``material_sources.json`` dictionary.
    threshold_db : float, optional
        Edge threshold in dB relative to the spectral maximum. Default ``-40.0``.

    Returns
    -------
    dict
        Dictionary of DW peak, ``-40 dB`` red/blue edges, and comparisons to
        ``melchert_inferred`` carrying ``evidence_class='INFERRED'``.
    """
    S = np.abs(Aw) ** 2
    valid = np.asarray(valid_mask, dtype=bool) & ((omega0 + Omega) > 0.0)
    s_max = float(np.max(S[valid])) if np.any(valid) else float(np.max(S))
    s_db = 10.0 * np.log10(np.maximum(S / max(s_max, 1.0e-30), 1.0e-30))

    dw_mask = valid & (Omega > float(Omega_zdw_rad_s))
    if np.any(dw_mask):
        dw_indices = np.flatnonzero(dw_mask)
        best_dw_idx = int(dw_indices[int(np.argmax(S[dw_indices]))])
        dw_peak_rad_s = float(Omega[best_dw_idx])
        dw_peak_db = float(s_db[best_dw_idx])
    else:
        dw_peak_rad_s = float("nan")
        dw_peak_db = float("nan")

    above_mask = valid & (s_db >= float(threshold_db))
    if np.any(above_mask):
        red_edge_rad_s = float(np.min(Omega[above_mask]))
        blue_edge_rad_s = float(np.max(Omega[above_mask]))
    else:
        red_edge_rad_s = float("nan")
        blue_edge_rad_s = float("nan")

    dw_peak_rad_fs = dw_peak_rad_s * femto
    red_edge_rad_fs = red_edge_rad_s * femto
    blue_edge_rad_fs = blue_edge_rad_s * femto

    inferred = sources["melchert_inferred"]
    ev_detail = str(inferred["evidence_class"])
    ref_dw_range = [float(x) for x in inferred["caseA_dw_peak_Omega_rad_per_fs"]]
    ref_dw_mid = 0.5 * (ref_dw_range[0] + ref_dw_range[1])
    ref_blue = float(inferred["caseA_blue_edge_minus40dB_Omega_rad_per_fs"])
    ref_red = float(inferred["caseA_red_edge_minus40dB_Omega_rad_per_fs"])

    return {
        "z_eval_mm": float(inferred["caseA_z_mm"]),
        "Omega_zdw_rad_fs": float(Omega_zdw_rad_s) * femto,
        "dw_peak_Omega_rad_fs": dw_peak_rad_fs,
        "dw_peak_wavelength_nm": (2.0 * pi * c / (omega0 + dw_peak_rad_s)) / nano,
        "dw_peak_dB": dw_peak_db,
        "red_edge_minus40dB_Omega_rad_fs": red_edge_rad_fs,
        "red_edge_minus40dB_wavelength_nm": (2.0 * pi * c / (omega0 + red_edge_rad_s))
        / nano,
        "blue_edge_minus40dB_Omega_rad_fs": blue_edge_rad_fs,
        "blue_edge_minus40dB_wavelength_nm": (2.0 * pi * c / (omega0 + blue_edge_rad_s))
        / nano,
        "melchert_comparison": {
            "evidence_class": "INFERRED",
            "evidence_note": ev_detail,
            "dw_peak_ref_range_rad_fs": ref_dw_range,
            "dw_peak_in_ref_range": bool(
                ref_dw_range[0] <= dw_peak_rad_fs <= ref_dw_range[1]
            ),
            "dw_peak_diff_from_mid_rad_fs": dw_peak_rad_fs - ref_dw_mid,
            "blue_edge_ref_rad_fs": ref_blue,
            "blue_edge_diff_rad_fs": blue_edge_rad_fs - ref_blue,
            "red_edge_ref_rad_fs": ref_red,
            "red_edge_diff_rad_fs": red_edge_rad_fs - ref_red,
        },
    }


def compute_convergence_metrics(
    res_coarse: dict[str, Any],
    res_fine: dict[str, Any],
    valid_mask: np.ndarray,
    *,
    case: str,
    z_eval_m: float | None = None,
    threshold_db: float = -40.0,
) -> dict[str, Any]:
    """
    Compare ``dz`` and ``dz / 2`` runs for peak-power trajectory and spectral convergence.

    Reports the maximum relative difference of ``P_peak(z)`` and the maximum
    difference of the ``3 mm`` (Case A) or ``z_SC`` (Case B) spectra in dB for
    bins above ``-40 dB``.

    Parameters
    ----------
    res_coarse : dict
        Output dictionary from :func:`propagate` at step size ``dz``.
    res_fine : dict
        Output dictionary from :func:`propagate` at step size ``dz / 2``.
    valid_mask : ndarray of bool
        Mask of valid frequency bins.
    case : {'A', 'B'}
        Case label selecting the spectral comparison distance (``3 mm`` for A,
        ``z_SC`` for B).
    z_eval_m : float, optional
        Snapshot distance [m] for Case A (``caseA_z_mm``).
    threshold_db : float, optional
        Spectral threshold in dB relative to peak. Default ``-40.0``.

    Returns
    -------
    dict
        Convergence summary dictionary.
    """
    p_c = np.asarray(res_coarse["P_peak"], dtype=float)
    p_f = np.asarray(res_fine["P_peak"], dtype=float)
    if p_c.shape != p_f.shape:
        p_c = np.interp(res_fine["z"], res_coarse["z"], p_c)
    p_peak_max_rel_diff = float(np.max(np.abs(p_c - p_f) / np.maximum(p_f, 1.0e-30)))

    if (
        case.upper() == "A"
        and z_eval_m is not None
        and z_eval_m in res_fine["snapshots"]
    ):
        Aw_c = res_coarse["snapshots"][z_eval_m]["Aw"]
        Aw_f = res_fine["snapshots"][z_eval_m]["Aw"]
        spec_z_mm = float(z_eval_m) / milli
    else:
        Aw_c = res_coarse["Aw_zSC"]
        Aw_f = res_fine["Aw_zSC"]
        spec_z_mm = float(res_fine["z_SC_mm"])

    S_c = np.abs(Aw_c) ** 2
    S_f = np.abs(Aw_f) ** 2
    valid = np.asarray(valid_mask, dtype=bool)
    max_c = float(np.max(S_c[valid])) if np.any(valid) else float(np.max(S_c))
    max_f = float(np.max(S_f[valid])) if np.any(valid) else float(np.max(S_f))
    db_c = 10.0 * np.log10(np.maximum(S_c / max(max_c, 1.0e-30), 1.0e-30))
    db_f = 10.0 * np.log10(np.maximum(S_f / max(max_f, 1.0e-30), 1.0e-30))

    above_40 = valid & (db_f >= float(threshold_db))
    if np.any(above_40):
        spec_max_diff_db = float(np.max(np.abs(db_c[above_40] - db_f[above_40])))
        spec_max_rel_diff = float(
            np.max(
                np.abs(S_c[above_40] / max_c - S_f[above_40] / max_f)
                / (S_f[above_40] / max_f)
            )
        )
    else:
        spec_max_diff_db = 0.0
        spec_max_rel_diff = 0.0

    return {
        "dz_coarse_um": float(res_coarse["dz_actual_m"]) / micro,
        "dz_fine_um": float(res_fine["dz_actual_m"]) / micro,
        "P_peak_max_rel_diff": p_peak_max_rel_diff,
        "spectrum_eval_z_mm": spec_z_mm,
        "spectrum_above_minus40dB_max_diff_dB": spec_max_diff_db,
        "spectrum_above_minus40dB_max_rel_diff": spec_max_rel_diff,
        "z_SC_diff_mm": float(res_coarse["z_SC_mm"] - res_fine["z_SC_mm"]),
        "t_SC_rel_diff": float(
            abs(res_coarse["t_SC_s"] - res_fine["t_SC_s"])
            / max(res_fine["t_SC_s"], 1.0e-30)
        ),
    }


def _execute_single_task(task: dict[str, Any]) -> dict[str, Any]:
    """
    Worker function executing one (case, dispersion, raman, wavelength, N) GNLSE task.

    Parameters
    ----------
    task : dict
        Serializable task specification dictionary.

    Returns
    -------
    dict
        Completed run dictionary with metrics, Melchert comparisons, convergence,
        and decimated traces for plotting.
    """
    t_wall_start = time.perf_counter()
    sources = load_material_sources(task["sources_json"])
    target_data = load_target_beta2(task["target_json"])

    n_t = int(task["n_t"])
    t_win_s = float(task["t_window_ps"]) * pico
    dT = t_win_s / n_t
    t = (np.arange(n_t, dtype=float) - (n_t // 2)) * dT
    Omega = 2.0 * pi * np.fft.fftfreq(n_t, d=dT)

    case_label = str(task["case"]).upper()
    disp_kind = str(task["dispersion"]).lower()
    raman_var = str(task["raman"]).lower()
    prefactor_kind = str(task["prefactor"]).lower()
    host_json = task.get("host_json")

    lam0_nm = float(task["wavelength_nm"])
    omega0 = 2.0 * pi * c / (lam0_nm * nano)
    t0_s = float(task["t0_fs"]) * femto
    P0_W = float(task["P0_W"])
    gamma = float(sources["gamma_W_per_m"]["value"])
    z_max_m = float(task["z_max_mm"]) * milli
    dz_m = float(task["dz_um"]) * micro
    z_save_m = float(task["z_save_mm"]) * milli
    trace_every_m = float(task["trace_every_mm"]) * milli
    gate_fs = float(task["gate_fs"])

    D, valid_mask = build_D(
        disp_kind,
        omega0,
        Omega,
        target_data=target_data,
        host_json=host_json,
        omega_min_frac=float(task["omega_min_frac"]),
        absorber_ramp_rad_fs=float(task["absorber_ramp_rad_fs"]),
        absorber_alpha_per_mm=float(task["absorber_alpha_per_mm"]),
    )
    p_kind_eff = prefactor_kind
    if p_kind_eff == "maxwell_1d" and disp_kind != "host":
        p_kind_eff = "standard"
    p_arr = build_p(
        p_kind_eff,
        omega0,
        Omega,
        host=host_json,
        valid_mask=valid_mask,
    )
    f_R, h_R, raman_info = build_raman(raman_var, n_t, dT, sources=sources)

    disp_info = dispersion_beta2_and_zdw(
        disp_kind,
        omega0,
        target_data=target_data,
        host=host_json,
    )
    beta2_used = float(disp_info["beta2_s2_m"])
    L_D_m = (t0_s**2) / abs(beta2_used)
    L_NL_m = 1.0 / (gamma * P0_W)
    N_actual = float(np.sqrt(L_D_m / L_NL_m))

    At0 = np.sqrt(P0_W) * sech(t / t0_s) + 0.0j
    z_eval_a_m = float(sources["melchert_inferred"]["caseA_z_mm"]) * milli
    snaps = (z_eval_a_m,) if (case_label == "A" and z_eval_a_m <= z_max_m) else ()

    res = propagate(
        At0,
        t,
        omega0,
        D,
        p_arr,
        gamma,
        f_R,
        h_R,
        z_max_m,
        dz_m,
        z_save_m,
        None,
        valid_mask=valid_mask,
        t0=t0_s,
        gate_fs=gate_fs,
        trace_every_m=trace_every_m,
        z_snapshots_m=snaps,
    )

    conv_summary: dict[str, Any] | None = None
    if not bool(task.get("no_convergence", False)):
        res_fine = propagate(
            At0,
            t,
            omega0,
            D,
            p_arr,
            gamma,
            f_R,
            h_R,
            z_max_m,
            0.5 * dz_m,
            z_save_m,
            None,
            valid_mask=valid_mask,
            t0=t0_s,
            gate_fs=gate_fs,
            trace_every_m=trace_every_m,
            z_snapshots_m=snaps,
        )
        conv_summary = compute_convergence_metrics(
            res,
            res_fine,
            valid_mask,
            case=case_label,
            z_eval_m=z_eval_a_m if snaps else None,
        )

    inferred = sources["melchert_inferred"]
    ev_inferred_note = str(inferred["evidence_class"])

    # Interpolate SSFS centroid at z = 3 mm (caseA_z_mm) and at z_max
    z_3mm_m = z_eval_a_m
    idx_3mm = int(np.argmin(np.abs(res["z"] - z_3mm_m)))
    ssfs_at_3mm = {
        "z_mm": float(res["z_mm"][idx_3mm]),
        "Omega_c_rad_fs": float(res["Omega_c_rad_fs"][idx_3mm]),
        "Omega_c_THz": float(res["Omega_c_THz"][idx_3mm]),
        "lambda_c_nm": float(res["lambda_c_nm"][idx_3mm]),
    }
    ssfs_at_zmax = {
        "z_mm": float(res["z_mm"][-1]),
        "Omega_c_rad_fs": float(res["Omega_c_rad_fs"][-1]),
        "Omega_c_THz": float(res["Omega_c_THz"][-1]),
        "lambda_c_nm": float(res["lambda_c_nm"][-1]),
    }

    run_out: dict[str, Any] = {
        "run_id": task["run_id"],
        "case": case_label,
        "dispersion": disp_kind,
        "raman": raman_var,
        "prefactor": p_kind_eff,
        "wavelength_nm": lam0_nm,
        "wavelength_tag": task.get("wavelength_tag", "default"),
        "omega0_rad_s": omega0,
        "omega0_rad_fs": omega0 * femto,
        "t0_fs": float(task["t0_fs"]),
        "P0_W": P0_W,
        "gamma_W_per_m": gamma,
        "beta2_w0_ps2_per_m": float(disp_info["beta2_ps2_m"]),
        "L_D_mm": L_D_m / milli,
        "L_NL_mm": L_NL_m / milli,
        "N_stated": int(task["N_stated"]),
        "N_actual": N_actual,
        "L_D_over_N_mm": (L_D_m / N_actual) / milli,
        "z_max_mm": float(task["z_max_mm"]),
        "dz_um": float(res["dz_actual_m"]) / micro,
        "raman_info": raman_info,
        "metrics": {
            "C_ph_initial": float(res["C_ph"][0]),
            "C_ph_max_rel_drift": float(res["C_ph_max_rel_drift"]),
            "C_ph_valid_max_rel_drift": float(res["C_ph_valid_max_rel_drift"]),
            "C_ph_absorbed": float(res["C_ph_absorbed"]),
            "C_ph_absorbed_rel": float(res["C_ph_absorbed_rel"]),
            "P_peak_max_W": float(res["P_peak_max"]),
            "peak_power_ratio": float(res["P_peak_max"] / P0_W),
            "z_SC_mm": float(res["z_SC_mm"]),
            "fwhm_SC_fs": float(res["fwhm_fs"]),
            "t_SC_fs": float(res["t_SC_fs"]),
            "F_SC": float(res["F_SC"]) if res["F_SC"] is not None else None,
            "z_fiss_mm": float(res["z_fiss_mm"]),
            "ssfs_at_3mm": ssfs_at_3mm,
            "ssfs_at_zmax": ssfs_at_zmax,
        },
        "convergence": conv_summary,
        "traces": {
            "z_saved_mm": res["z_mm"].tolist(),
            "P_peak_W": res["P_peak"].tolist(),
            "P_peak_over_P0": (res["P_peak"] / P0_W).tolist(),
            "Omega_c_rad_fs": res["Omega_c_rad_fs"].tolist(),
            "Omega_c_THz": res["Omega_c_THz"].tolist(),
            "lambda_c_nm": res["lambda_c_nm"].tolist(),
            "C_ph": res["C_ph"].tolist(),
            "trace_z_mm": res["trace_z_mm"].tolist(),
            "trace_Omega_rad_fs": res["trace_Omega_rad_fs"].tolist(),
            "trace_spectra_dB": res["trace_spectra_dB"].tolist(),
            "trace_t_ps": res["trace_t_ps"].tolist(),
            "trace_intensity_W": res["trace_intensity_W"].tolist(),
        },
        "wall_time_s": float(time.perf_counter() - t_wall_start),
    }

    if case_label == "A":
        l_fiss_est_mm = float(inferred["caseA_L_fiss_estimate_mm"])
        ld_over_n_mm = (L_D_m / N_actual) / milli
        fiss_comp = {
            "z_fiss_mm": float(res["z_fiss_mm"]),
            "L_D_over_N_used_mm": ld_over_n_mm,
            "diff_vs_L_D_over_N_mm": float(res["z_fiss_mm"] - ld_over_n_mm),
            "melchert_inferred_L_fiss_estimate_mm": l_fiss_est_mm,
            "diff_vs_melchert_inferred_mm": float(res["z_fiss_mm"] - l_fiss_est_mm),
            "evidence_class": "INFERRED",
            "evidence_note": ev_inferred_note,
        }
        run_out["metrics"]["fission_comparison"] = fiss_comp
        if z_eval_a_m in res["snapshots"] and disp_info["Omega_zdw_rad_s"] is not None:
            Aw_3mm = res["snapshots"][z_eval_a_m]["Aw"]
            run_out["metrics"]["caseA_3mm_spectrum"] = analyze_case_a_spectrum(
                Aw_3mm,
                omega0,
                Omega,
                valid_mask,
                float(disp_info["Omega_zdw_rad_s"]),
                sources,
            )

    elif case_label == "B":
        n_ord = int(task["N_stated"])
        cb_src = sources["pump_case_B"]
        z_sc = float(res["z_SC_mm"])
        t_sc = float(res["t_SC_fs"])
        f_sc = float(res["F_SC"] or 0.0)
        pk_ratio = float(res["P_peak_max"] / P0_W)
        z_fiss_b = float(res["z_fiss_mm"])
        t_fiss_b = float(res["t_SC_fiss_fs"])
        f_fiss_b = float(res["F_SC_fiss"] or 0.0)
        pk_fiss_ratio = float(res["P_peak_fiss"] / P0_W)
        run_out["metrics"]["first_compression_peak"] = {
            "z_mm": z_fiss_b,
            "t_SC_fs": t_fiss_b,
            "F_SC": f_fiss_b,
            "peak_power_ratio": pk_fiss_ratio,
        }

        comp_b: dict[str, Any] = {"N": n_ord}
        z_txt_key = f"result_N{n_ord}_zSC_mm"
        if z_txt_key in cb_src:
            z_ref_txt = float(cb_src[z_txt_key])
            t_ref_arxiv = float(cb_src[f"result_N{n_ord}_tSC_fs"])
            f_ref_arxiv = float(cb_src[f"result_N{n_ord}_FSC"])
            t_ref_jour = float(cb_src[f"result_N{n_ord}_journal_tSC_fs"])
            f_ref_jour = float(cb_src[f"result_N{n_ord}_journal_FSC"])
            pk_ref_inf = float(inferred[f"caseB_N{n_ord}"]["peak_power_ratio"])
            t_ref_match = (
                t_ref_jour if task.get("wavelength_tag") == "journal" else t_ref_arxiv
            )
            f_ref_match = (
                f_ref_jour if task.get("wavelength_tag") == "journal" else f_ref_arxiv
            )
            comp_b.update(
                {
                    "evidence_class": "text",
                    "z_SC_ref_mm": z_ref_txt,
                    "z_SC_diff_mm": z_sc - z_ref_txt,
                    "z_fiss_diff_mm": z_fiss_b - z_ref_txt,
                    "t_SC_ref_fs": t_ref_match,
                    "t_SC_diff_fs": t_sc - t_ref_match,
                    "t_SC_fiss_diff_fs": t_fiss_b - t_ref_match,
                    "F_SC_ref": f_ref_match,
                    "F_SC_diff": f_sc - f_ref_match,
                    "F_SC_fiss_diff": f_fiss_b - f_ref_match,
                }
            )
            comp_b["text_arxiv"] = {
                "evidence_class": "text",
                "z_SC_ref_mm": z_ref_txt,
                "z_SC_diff_mm": z_sc - z_ref_txt,
                "z_fiss_diff_mm": z_fiss_b - z_ref_txt,
                "t_SC_ref_fs": t_ref_arxiv,
                "t_SC_diff_fs": t_sc - t_ref_arxiv,
                "t_SC_fiss_diff_fs": t_fiss_b - t_ref_arxiv,
                "F_SC_ref": f_ref_arxiv,
                "F_SC_diff": f_sc - f_ref_arxiv,
                "F_SC_fiss_diff": f_fiss_b - f_ref_arxiv,
            }
            comp_b["text_journal"] = {
                "evidence_class": "text",
                "z_SC_ref_mm": z_ref_txt,
                "z_SC_diff_mm": z_sc - z_ref_txt,
                "z_fiss_diff_mm": z_fiss_b - z_ref_txt,
                "t_SC_ref_fs": t_ref_jour,
                "t_SC_diff_fs": t_sc - t_ref_jour,
                "t_SC_fiss_diff_fs": t_fiss_b - t_ref_jour,
                "F_SC_ref": f_ref_jour,
                "F_SC_diff": f_sc - f_ref_jour,
                "F_SC_fiss_diff": f_fiss_b - f_ref_jour,
            }
            comp_b["inferred"] = {
                "evidence_class": "INFERRED",
                "evidence_note": ev_inferred_note,
                "peak_power_ratio_ref": pk_ref_inf,
                "peak_power_ratio_diff": pk_ratio - pk_ref_inf,
                "peak_power_ratio_fiss_diff": pk_fiss_ratio - pk_ref_inf,
            }
        else:
            inf_key = f"caseB_N{n_ord}"
            if inf_key in inferred:
                inf_row = inferred[inf_key]
                z_ref_inf = float(inf_row["z_SC_mm"])
                t_ref_inf = float(inf_row["t_SC_fs"])
                f_ref_inf = float(inf_row["F_SC"])
                pk_ref_inf = float(inf_row["peak_power_ratio"])
                inf_dict = {
                    "evidence_class": "INFERRED",
                    "evidence_note": ev_inferred_note,
                    "z_SC_ref_mm": z_ref_inf,
                    "z_SC_diff_mm": z_sc - z_ref_inf,
                    "z_fiss_diff_mm": z_fiss_b - z_ref_inf,
                    "t_SC_ref_fs": t_ref_inf,
                    "t_SC_diff_fs": t_sc - t_ref_inf,
                    "t_SC_fiss_diff_fs": t_fiss_b - t_ref_inf,
                    "F_SC_ref": f_ref_inf,
                    "F_SC_diff": f_sc - f_ref_inf,
                    "F_SC_fiss_diff": f_fiss_b - f_ref_inf,
                    "peak_power_ratio_ref": pk_ref_inf,
                    "peak_power_ratio_diff": pk_ratio - pk_ref_inf,
                    "peak_power_ratio_fiss_diff": pk_fiss_ratio - pk_ref_inf,
                }
                comp_b.update(inf_dict)
                comp_b["inferred"] = inf_dict
        run_out["metrics"]["melchert_comparison"] = comp_b

    return run_out


def build_task_list(args: argparse.Namespace) -> list[dict[str, Any]]:
    """
    Construct the list of independent simulation tasks from CLI arguments and ``material_sources.json``.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.

    Returns
    -------
    list of dict
        List of task dictionaries to distribute across worker processes.
    """
    sources = load_material_sources(args.sources_json)
    case_sel = str(args.case).strip().upper()
    raman_list = [r.strip().lower() for r in str(args.raman).split(",") if r.strip()]
    disp_list = [
        d.strip().lower() for d in str(args.dispersion).split(",") if d.strip()
    ]

    tasks: list[dict[str, Any]] = []
    common = {
        "sources_json": str(Path(args.sources_json).resolve()),
        "target_json": str(Path(args.target_json).resolve()),
        "host_json": str(Path(args.host_json).resolve()) if args.host_json else None,
        "prefactor": str(args.prefactor),
        "t_window_ps": float(args.t_window_ps),
        "n_t": int(args.n_t),
        "z_save_mm": float(args.z_save_mm),
        "trace_every_mm": float(args.trace_every_mm),
        "gate_fs": float(args.gate_fs),
        "omega_min_frac": float(args.omega_min_frac),
        "absorber_ramp_rad_fs": float(args.absorber_ramp_rad_fs),
        "absorber_alpha_per_mm": float(args.absorber_alpha_per_mm),
        "no_convergence": bool(args.no_convergence),
    }

    if case_sel in ("A", "ALL"):
        ca = sources["pump_case_A"]
        for disp in disp_list:
            if disp == "host" and not args.host_json:
                raise ValueError(
                    "--host-json is required when --dispersion includes 'host'."
                )
            for raman_var in raman_list:
                run_id = f"caseA_{disp}_{raman_var}"
                tasks.append(
                    {
                        **common,
                        "run_id": run_id,
                        "case": "A",
                        "dispersion": disp,
                        "raman": raman_var,
                        "wavelength_nm": float(ca["wavelength_nm"]),
                        "wavelength_tag": f"{int(round(float(ca['wavelength_nm'])))}nm",
                        "t0_fs": float(ca["t0_fs"]),
                        "P0_W": float(ca["P0_W"]),
                        "N_stated": int(ca["soliton_order_N"]),
                        "z_max_mm": float(args.z_max_a_mm),
                        "dz_um": float(args.dz_um),
                    }
                )

    if case_sel in ("B", "ALL"):
        cb = sources["pump_case_B"]
        gamma = float(sources["gamma_W_per_m"]["value"])
        t0_fs = float(cb["t0_fs"])
        t0_s = t0_fs * femto
        beta2_stated = abs(float(cb["beta2_ps2_per_m"])) * (pico**2)
        # Case B uses dispersion 'target' and every requested Raman variant
        b_raman_list = raman_list
        b_disp = "target"
        for w_tag, w_key in (
            ("arxiv", "wavelength_nm_arxiv"),
            ("journal", "wavelength_nm_journal"),
        ):
            lam_nm = float(cb[w_key])
            for n_ord in cb["soliton_orders"]:
                n_int = int(n_ord)
                P0_W = (n_int**2) * beta2_stated / (gamma * (t0_s**2))
                for raman_var in b_raman_list:
                    suffix = "" if raman_var == "melchert" else f"_{raman_var}"
                    run_id = f"caseB_{w_tag}_{int(round(lam_nm))}nm_N{n_int}{suffix}"
                    tasks.append(
                        {
                            **common,
                            "run_id": run_id,
                            "case": "B",
                            "dispersion": b_disp,
                            "raman": raman_var,
                            "wavelength_nm": lam_nm,
                            "wavelength_tag": w_tag,
                            "t0_fs": t0_fs,
                            "P0_W": float(P0_W),
                            "N_stated": n_int,
                            "z_max_mm": float(args.z_max_b_mm),
                            "dz_um": float(args.dz_b_um),
                        }
                    )

    return tasks


def get_git_commit() -> str:
    """Return the current git commit SHA of the worktree."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(_STUDY_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for ``gnlse_diamond.py``."""
    parser = argparse.ArgumentParser(
        description="GNLSE reference simulations for the diamond effective-host replication study."
    )
    parser.add_argument(
        "--case",
        type=str,
        default="all",
        choices=["A", "B", "all", "a", "b"],
        help="Simulation case(s) to run: A, B, or all (default: all).",
    )
    parser.add_argument(
        "--raman",
        type=str,
        default="none,melchert,phonon_line",
        help="Comma-separated Raman variants: none,melchert,phonon_line.",
    )
    parser.add_argument(
        "--dispersion",
        type=str,
        default="target",
        help="Comma-separated dispersion operators: target[,host] (default: target).",
    )
    parser.add_argument(
        "--host-json",
        type=str,
        default=None,
        help="Path to host JSON file produced by fit_host.py (required for --dispersion host).",
    )
    parser.add_argument(
        "--prefactor",
        "--nonlinear-prefactor",
        dest="prefactor",
        type=str,
        default="standard",
        choices=["standard", "maxwell_1d", "none"],
        help="Nonlinear spectral prefactor p(Omega) (default: standard).",
    )
    parser.add_argument(
        "--z-max-a-mm",
        type=float,
        default=6.0,
        help="Propagation distance z_max [mm] for Case A (default: 6.0).",
    )
    parser.add_argument(
        "--z-max-b-mm",
        type=float,
        default=12.0,
        help="Propagation distance z_max [mm] for Case B (default: 12.0).",
    )
    parser.add_argument(
        "--z-save-mm",
        type=float,
        default=0.02,
        help="Metric save interval [mm] (default: 0.02).",
    )
    parser.add_argument(
        "--trace-every-mm",
        type=float,
        default=0.1,
        help="2D plotting trace save interval [mm] (default: 0.1).",
    )
    parser.add_argument(
        "--t-window-ps",
        type=float,
        default=32.0,
        help="Periodic temporal window T [ps] (default: 32.0).",
    )
    parser.add_argument(
        "--n-t",
        type=int,
        default=2**17,
        help="Number of temporal grid points N_t (default: 131072 = 2**17).",
    )
    parser.add_argument(
        "--dz-um",
        type=float,
        default=0.5,
        help="Integration step dz [um] for Case A (default: 0.5).",
    )
    parser.add_argument(
        "--dz-b-um",
        type=float,
        default=2.0,
        help="Integration step dz [um] for Case B (default: 2.0).",
    )
    parser.add_argument(
        "--gate-fs",
        type=float,
        default=60.0,
        help="Super-Gaussian (order 4) half-width [fs] for SSFS gating (default: 60.0).",
    )
    parser.add_argument(
        "--omega-min-frac",
        type=float,
        default=0.2,
        help="Low-frequency absorber threshold fraction omega/omega0 (default: 0.2).",
    )
    parser.add_argument(
        "--absorber-ramp-rad-fs",
        type=float,
        default=0.2,
        help="Spectral absorber sin^2 ramp width [rad/fs] (default: 0.2).",
    )
    parser.add_argument(
        "--absorber-alpha-per-mm",
        type=float,
        default=20.0,
        help="Maximum spectral absorber attenuation alpha [1/mm] (default: 20.0).",
    )
    parser.add_argument(
        "--no-convergence",
        action="store_true",
        help="Skip the dz/2 step-refinement convergence run.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum worker processes for ProcessPoolExecutor (default: os.cpu_count()).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/",
        help="Output directory (or .json file path) for gnlse_<tag>.json (default: results/).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Tag for output filename gnlse_<tag>.json.",
    )
    parser.add_argument(
        "--sources-json",
        type=str,
        default=str(DEFAULT_SOURCES_PATH),
        help="Path to material_sources.json.",
    )
    parser.add_argument(
        "--target-json",
        type=str,
        default=str(DEFAULT_TARGET_PATH),
        help="Path to melchert_fig1_beta2.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """
    CLI entry point running the requested GNLSE diamond study cases and writing ``gnlse_<tag>.json``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments (uses ``sys.argv[1:]`` when None).

    Returns
    -------
    Path
        Path to the written JSON output file.
    """
    args = parse_args(argv)
    t0_wall = time.perf_counter()
    tasks = build_task_list(args)
    n_workers = max(1, min(int(args.workers), len(tasks)))

    if n_workers == 1:
        runs = [_execute_single_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            runs = list(pool.map(_execute_single_task, tasks))

    if args.tag:
        tag = str(args.tag)
    else:
        case_norm = str(args.case).strip().upper()
        disp_norm = "_".join(
            d.strip().lower() for d in str(args.dispersion).split(",") if d.strip()
        )
        tag = (
            f"case{case_norm}_{disp_norm}"
            if case_norm in ("A", "B")
            else f"all_{disp_norm}"
        )

    payload = {
        "tag": tag,
        "git_commit": get_git_commit(),
        "settings": {
            "case": str(args.case).upper(),
            "raman": [r.strip() for r in str(args.raman).split(",") if r.strip()],
            "dispersion": [
                d.strip() for d in str(args.dispersion).split(",") if d.strip()
            ],
            "host_json": args.host_json,
            "prefactor": args.prefactor,
            "z_max_a_mm": float(args.z_max_a_mm),
            "z_max_b_mm": float(args.z_max_b_mm),
            "z_save_mm": float(args.z_save_mm),
            "trace_every_mm": float(args.trace_every_mm),
            "t_window_ps": float(args.t_window_ps),
            "n_t": int(args.n_t),
            "dz_um": float(args.dz_um),
            "dz_b_um": float(args.dz_b_um),
            "gate_fs": float(args.gate_fs),
            "omega_min_frac": float(args.omega_min_frac),
            "absorber_ramp_rad_fs": float(args.absorber_ramp_rad_fs),
            "absorber_alpha_per_mm": float(args.absorber_alpha_per_mm),
            "no_convergence": bool(args.no_convergence),
            "workers": n_workers,
        },
        "runs": {r["run_id"]: r for r in runs},
        "total_wall_time_s": float(time.perf_counter() - t0_wall),
    }

    out_arg = Path(args.out)
    if out_arg.suffix.lower() == ".json":
        out_path = out_arg
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_arg.mkdir(parents=True, exist_ok=True)
        out_path = out_arg / f"gnlse_{tag}.json"

    json_text = json.dumps(payload, indent=1) + "\n"
    out_path.write_text(json_text, encoding="utf-8")

    for r in runs:
        m = r["metrics"]
        conv_str = ""
        if r["convergence"] is not None:
            c_info = r["convergence"]
            conv_str = (
                f", dP_rel={c_info['P_peak_max_rel_diff']:.2e}, "
                f"dS_dB={c_info['spectrum_above_minus40dB_max_diff_dB']:.2e}"
            )
        print(
            f"[{r['run_id']}] N={r['N_actual']:.2f}, z_SC={m['z_SC_mm']:.3f} mm, "
            f"t_SC={m['t_SC_fs']:.2f} fs, F_SC={m['F_SC']:.1f}, "
            f"dC_ph={m['C_ph_max_rel_drift']:.2e}, C_abs={m['C_ph_absorbed']:.2e}, "
            f"hR_int={r['raman_info']['raw_integral']:.6f}{conv_str}"
        )

    return out_path


if __name__ == "__main__":
    main()
