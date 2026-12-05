# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Field-resolved 1D forward Maxwell equation (FME) model on the real electric
field ``E(z, T)`` with exact discrete FIT dispersion ``k_d(omega)``,
instantaneous ``chi^(3) E^3`` Kerr response, and delayed Raman response on
``E^2`` integrated via 4th-order Runge-Kutta in the interaction picture
(RK4IP, Hult 2007).
"""

from __future__ import annotations

import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_STUDY_DIR = os.path.dirname(_THIS_DIR)
if _STUDY_DIR not in sys.path:
    sys.path.insert(0, _STUDY_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import kerr_check as kc
import numpy as np
import run_periodic_soliton as r
from scipy.constants import c, epsilon_0, mu_0
from scipy.fft import fft, fftfreq, ifft, irfft, rfft, rfftfreq
from scipy.signal import hilbert
from scipy.signal.windows import tukey

from wakis.dispersive import Lorentz
from wakis.nonlinear import KerrMaterial


def _build_kerr_material(params: dict) -> KerrMaterial:
    """Construct the host ``KerrMaterial`` with its Lorentz pole and Raman parameters."""
    pole = Lorentz(
        delta_eps=float(params["delta_eps"]),
        omega_0=float(params["omega_p_rad_s"]),
        gamma=float(params["gamma_p_rad_s"]),
    )
    return KerrMaterial(
        eps_inf=float(params["eps_inf"]),
        chi3=float(params["chi3_m2_v2"]),
        f_R=0.18,
        tau_1=float(params["tau_1_s"]),
        tau_2=float(params["tau_2_s"]),
        poles=[pole],
    )


def fwd_setup(
    params: dict,
    *,
    coupling: str = "yee",
    coupling_scale: float = 1.0,
    f_cut_f0: float = 4.0,
    n_min_frac: float = 0.25,
    dz_scale: float = 1.0,
    k_mode: str = "discrete",
) -> dict:
    """
    Build the frequency grid, passband mask, linear dispersion, nonlinear coupling,
    Raman transfer function, and step size for the 1D forward Maxwell equation.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    coupling : {'yee', 'cont', 'const_n'}, optional
        Unidirectional nonlinear coupling coefficient ``C(omega)`` [H/m^2]:
        - ``'yee'`` (default): exact linearization of the 1D Yee/FIT operator
          ``mu_0 * (2 / dt)^2 * sin^2(omega * dt / 2) * dz / (2 * sin(k_d * dz))``,
        - ``'cont'``: continuous plane-wave coupling ``mu_0 * omega^2 / (2 * k_d(omega))``,
        - ``'const_n'``: constant-index coupling ``mu_0 * c * omega / (2 * n_0)``
          with ``n_0 = c * k_{0,d} / omega_0``.
    coupling_scale : float, optional
        Dimensionless multiplier on ``C(omega)`` [-]. Default ``1.0``.
    f_cut_f0 : float, optional
        High-frequency cutoff in units of ``f_0`` [-]. Default ``4.0``.
    n_min_frac : float, optional
        Minimum effective phase index ``(c * k_d / omega) / n_0`` [-] retained
        in the passband mask. Default ``0.25``.
    dz_scale : float, optional
        Multiplier on the target spatial step ``dz_target`` [-]. Default ``1.0``.
    k_mode : {'discrete', 'continuous'}, optional
        Dispersion relation mode (``'discrete'`` uses :func:`solve_discrete_k_grid`;
        ``'continuous'`` replaces ``k_d`` by ``omega * Re[sqrt(eps_lin(f))] / c``
        for mutation testing). Default ``'discrete'``.

    Returns
    -------
    dict
        Setup dictionary with keys:
        - ``T`` : ndarray, retarded time grid [s] of shape ``(N_T,)``
        - ``w_k`` : ndarray, positive angular frequency grid [rad/s] of shape ``(N_T // 2 + 1,)``
        - ``mask`` : ndarray of bool, active passband mask on ``rfft`` bins
        - ``k_d`` : ndarray, wavenumber ``k_d(omega_k)`` [rad/m] on ``rfft`` bins
        - ``Lin`` : ndarray of complex, linear operator ``-i * (k_d - omega * beta_1)`` [1/m]
        - ``C`` : ndarray, nonlinear coupling ``C(omega_k)`` [H/m^2] on ``rfft`` bins
        - ``H_R`` : ndarray of complex, Raman transfer function ``H_R(omega_k)`` [-]
        - ``h`` : float, spatial RK4IP step size [m]
        - ``steps_per_pass`` : int, spatial steps per box length ``L_dom`` [-]
        - ``dk_disc`` : float, discrete third-harmonic phase mismatch ``3 k_1 - k_3`` [rad/m]
    """
    if coupling not in ("yee", "cont", "const_n"):
        raise ValueError(
            f"Unknown coupling={coupling!r}; expected 'yee', 'cont', or 'const_n'."
        )
    if k_mode not in ("discrete", "continuous"):
        raise ValueError(
            f"Unknown k_mode={k_mode!r}; expected 'discrete' or 'continuous'."
        )

    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT

    f_k = rfftfreq(N_T, d=dT)
    w_k = 2.0 * np.pi * f_k

    f0 = float(params["f0_hz"])
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    dz = float(params["dz_m"])
    dt = float(params["dt_s"])
    omega_p = float(params["omega_p_rad_s"])
    L = float(params["L_dom_m"])
    n0 = c * k0d / w0

    mat = _build_kerr_material(params)
    k_d_disc, passband = r.solve_discrete_k_grid(mat, w_k, dz, dt, omega_p=omega_p)

    if k_mode == "continuous":
        f_safe = np.where(f_k > 1.0, f_k, 1.0)
        if omega_p > 0.0:
            fp_hz = omega_p / (2.0 * np.pi)
            near_pole = np.abs(f_safe - fp_hz) < 1.0e5
            f_safe = np.where(near_pole, fp_hz + 1.0e5, f_safe)
        eps_lin = np.asarray(mat.epsilon_linear(f_safe), dtype=complex)
        k_d = np.where(passband, w_k * np.real(np.sqrt(eps_lin)) / c, 0.0)
    else:
        k_d = k_d_disc

    n_phase = np.where(w_k > 0.0, c * k_d / np.where(w_k > 0.0, w_k, 1.0), 0.0)
    mask = (
        passband & (f_k <= float(f_cut_f0) * f0) & (n_phase >= float(n_min_frac) * n0)
    )

    Lin = np.where(mask, -1j * (k_d - w_k * b1), 0.0j)

    if coupling == "cont":
        denom = np.where(mask, 2.0 * k_d, 1.0)
        C_raw = np.where(mask, mu_0 * (w_k**2) / denom, 0.0)
    elif coupling == "yee":
        denom = np.where(mask, 2.0 * np.sin(k_d * dz), 1.0)
        num = mu_0 * ((2.0 / dt) ** 2) * (np.sin(0.5 * w_k * dt) ** 2) * dz
        C_raw = np.where(mask, num / denom, 0.0)
    else:
        C_raw = np.where(mask, mu_0 * c * w_k / (2.0 * n0), 0.0)

    C = float(coupling_scale) * C_raw
    H_R = np.asarray(mat.raman_susceptibility(w_k), dtype=complex)

    derived, _ = kc.compute_kerr_derived(params)
    dk_disc = float(derived["dk_disc"])
    dz_target = float(dz_scale) * min(float(params["dz_gnlse_m"]), 0.05 / abs(dk_disc))
    steps_per_pass = max(1, int(np.ceil(L / dz_target)))
    h = L / float(steps_per_pass)

    return {
        "T": T,
        "w_k": w_k,
        "mask": mask,
        "k_d": k_d,
        "Lin": Lin,
        "C": C,
        "H_R": H_R,
        "h": float(h),
        "steps_per_pass": int(steps_per_pass),
        "dk_disc": float(dk_disc),
    }


def field_from_envelope(params: dict, A0: np.ndarray) -> np.ndarray:
    """
    Convert a complex GNLSE envelope ``A_0(T)`` [W^(1/2)/m] to a real electric field ``E(0, T)`` [V/m].

    Evaluates ``E(0, T) = (E_0 / sqrt(I_0)) * Re[A_0(T) * exp(-i * omega_0 * T)]``
    on ``T = (arange(N_T) - N_T // 2) * dT``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    A0 : ndarray of complex
        Complex temporal envelope ``A_0(T)`` [W^(1/2)/m] of length ``N_T``.

    Returns
    -------
    ndarray of float
        Real electric field ``E(0, T)`` [V/m] of shape ``(N_T,)``.
    """
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    T = (np.arange(N_T, dtype=float) - (N_T // 2)) * dT
    w0 = float(params["omega0_rad_s"])
    s = float(params["E0_v_m"]) / np.sqrt(float(params["I0_w_m2"]))
    a0_arr = np.asarray(A0, dtype=complex)
    return np.asarray(s * np.real(a0_arr * np.exp(-1j * w0 * T)), dtype=float)


def envelope_mask(params: dict, setup: dict, A0: np.ndarray) -> np.ndarray:
    """
    Zero envelope spectral bins of ``A_0`` whose real-field frequency ``f_0 + Omega / (2*pi)`` lies off ``setup['mask']``.

    Uses the GNLSE Fourier convention ``Atil = ifft(A0)`` with
    ``Omega = 2 * pi * fftfreq(N_T, d=dT)``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    setup : dict
        Setup dictionary returned by :func:`fwd_setup`.
    A0 : ndarray of complex
        Complex temporal envelope ``A_0(T)`` [W^(1/2)/m] of length ``N_T``.

    Returns
    -------
    ndarray of complex
        Band-masked complex envelope ``A_0(T)`` [W^(1/2)/m] of shape ``(N_T,)``.
    """
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T
    f0 = float(params["f0_hz"])
    mask = np.asarray(setup["mask"], dtype=bool)

    Omega = 2.0 * np.pi * fftfreq(N_T, d=dT)
    f_real = f0 + Omega / (2.0 * np.pi)
    k_bin = np.rint(f_real * T_w).astype(int)
    in_range = (
        (k_bin >= 0) & (k_bin < mask.size) & (np.abs(f_real * T_w - k_bin) < 1.0e-6)
    )
    keep_env = np.zeros(N_T, dtype=bool)
    keep_env[in_range] = mask[k_bin[in_range]]

    atil = ifft(np.asarray(A0, dtype=complex))
    return np.asarray(fft(atil * keep_env), dtype=complex)


def raman_response(E: np.ndarray, H_R: np.ndarray) -> np.ndarray:
    """
    Evaluate the delayed Raman vibrational response ``S(T) = (h_R * E^2)(T)`` [V^2/m^2].

    Computes ``S = irfft(rfft(E^2) * H_R(omega_k), n=N_T)`` on the periodic ``T``
    grid in the ``exp(+i omega T)`` real-FFT convention with ``H_R(0) = 1``.

    Parameters
    ----------
    E : ndarray of float
        Real electric field ``E(T)`` [V/m] of length ``N_T``.
    H_R : ndarray of complex
        Raman susceptibility transfer function ``H_R(omega_k)`` [-] on ``rfft`` bins.

    Returns
    -------
    ndarray of float
        Delayed Raman state ``S(T)`` [V^2/m^2] of shape ``(N_T,)``.
    """
    e_arr = np.asarray(E, dtype=float)
    h_r = np.asarray(H_R, dtype=complex)
    return np.asarray(irfft(rfft(e_arr * e_arr) * h_r, n=e_arr.size), dtype=float)


def nl_polarization(
    E: np.ndarray,
    chi3: float,
    f_R: float,
    H_R: np.ndarray,
) -> np.ndarray:
    """
    Evaluate the real-field nonlinear polarization ``P_NL(T)`` [C/m^2].

    Computes ``P_NL = eps_0 * chi^(3) * [(1 - f_R) * E^2 + f_R * S] * E``,
    calling :func:`raman_response` only when ``f_R > 0``.

    Parameters
    ----------
    E : ndarray of float
        Real electric field ``E(T)`` [V/m] of length ``N_T``.
    chi3 : float
        Third-order susceptibility ``chi^(3)`` [m^2/V^2].
    f_R : float
        Fractional Raman contribution ``f_R`` [-].
    H_R : ndarray of complex
        Raman susceptibility transfer function ``H_R(omega_k)`` [-] on ``rfft`` bins.

    Returns
    -------
    ndarray of float
        Nonlinear polarization ``P_NL(T)`` [C/m^2] of shape ``(N_T,)``.
    """
    e_arr = np.asarray(E, dtype=float)
    chi3_f = float(chi3)
    if chi3_f == 0.0:
        return np.zeros_like(e_arr)
    f_r = float(f_R)
    e2 = e_arr * e_arr
    if f_r > 0.0:
        s_t = raman_response(e_arr, H_R)
        bracket = (1.0 - f_r) * e2 + f_r * s_t
    else:
        bracket = e2
    return epsilon_0 * chi3_f * bracket * e_arr


def locked_backward_wavenumber(params: dict, setup: dict) -> np.ndarray:
    """
    Evaluate the locked polarization wavenumber ``K(omega)`` [rad/m] on the ``rfft`` frequency grid.

    Near odd harmonic ``h = max(1, 2 * round((omega / omega_0 - 1) / 2) + 1)``,
    evaluates ``K(omega) = h * k_{0,d} + beta_1 * (omega - h * omega_0)``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    setup : dict
        Setup dictionary returned by :func:`fwd_setup`.

    Returns
    -------
    ndarray of float
        Locked driving wavenumber ``K(omega_k)`` [rad/m] on ``rfft`` bins.
    """
    w_k = np.asarray(setup["w_k"], dtype=float)
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    b1 = float(params["beta1_s_m"])
    h_harm = np.maximum(1.0, 2.0 * np.rint(0.5 * (w_k / w0 - 1.0)) + 1.0)
    return np.asarray(h_harm * k0d + b1 * (w_k - h_harm * w0), dtype=float)


def locked_backward_gain(params: dict, setup: dict) -> np.ndarray:
    """
    Compute the locked backward-projected spectral gain ``G_B(omega)`` [V*m^2/C] on ``rfft`` bins.

    Evaluates ``G_B(omega) = -C(omega) / (K(omega) + k_d(omega)) * mask`` and
    stores ``K_lock`` and ``G_B`` in ``setup``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    setup : dict
        Setup dictionary returned by :func:`fwd_setup`.

    Returns
    -------
    ndarray of float
        Locked backward spectral gain ``G_B(omega_k)`` [V*m^2/C] on ``rfft`` bins
        (zero outside ``setup['mask']``).
    """
    mask = np.asarray(setup["mask"], dtype=bool)
    k_d = np.asarray(setup["k_d"], dtype=float)
    C = np.asarray(setup["C"], dtype=float)
    k_lock = locked_backward_wavenumber(params, setup)
    setup["K_lock"] = k_lock
    denom = np.where(mask, k_lock + k_d, 1.0)
    g_b = np.where(mask, -C / denom, 0.0)
    setup["G_B"] = g_b
    return g_b


def total_field_from_forward(
    params: dict,
    setup: dict,
    F: np.ndarray,
    chi3: float,
    f_R: float = 0.0,
    bl_iters: int = 3,
) -> np.ndarray:
    """
    Reconstruct the total electric field ``E = F + B(E)`` [V/m] from the forward field ``F`` by fixed-point iteration.

    Iterates ``E_0 = F``, ``E_{j+1} = F + irfft(G_B * rfft(P_NL(E_j)), n=N_T)``
    for ``j = 0 .. bl_iters - 1``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    setup : dict
        Setup dictionary returned by :func:`fwd_setup`.
    F : ndarray of float
        Forward-projected real electric field ``F(T)`` [V/m] of length ``N_T``.
    chi3 : float
        Effective third-order susceptibility ``chi^(3)`` [m^2/V^2].
    f_R : float, optional
        Fractional Raman contribution ``f_R`` [-]. Default ``0.0``.
    bl_iters : int, optional
        Number of fixed-point iterations [-]. Default ``3``.

    Returns
    -------
    ndarray of float
        Total real electric field ``E(T)`` [V/m] of shape ``(N_T,)``.
    """
    f_arr = np.asarray(F, dtype=float)
    chi3_f = float(chi3)
    n_iters = int(bl_iters)
    if chi3_f == 0.0 or n_iters <= 0:
        return f_arr.copy()
    g_b = setup["G_B"] if "G_B" in setup else locked_backward_gain(params, setup)
    h_r = setup["H_R"]
    n_t = f_arr.size
    e_arr = f_arr
    for _ in range(n_iters):
        p_nl = nl_polarization(e_arr, chi3_f, f_R, h_r)
        e_arr = f_arr + np.asarray(irfft(g_b * rfft(p_nl), n=n_t), dtype=float)
    return e_arr


def solve_fwd_field(
    params: dict,
    A0: np.ndarray,
    *,
    f_R: float = 0.0,
    n_passes: int | None = None,
    coupling: str = "yee",
    coupling_scale: float = 1.0,
    chi3_scale: float = 1.0,
    f_cut_f0: float = 4.0,
    n_min_frac: float = 0.25,
    dz_scale: float = 1.0,
    k_mode: str = "discrete",
    backward_locked: bool = False,
    bl_iters: int = 3,
) -> dict:
    """
    Propagate the real electric field ``E(z, T)`` over ``n_passes`` domain transits via RK4IP.

    Integrates ``d_z X = Lin(omega) * X + Nl(X)`` on ``X = rfft(F)`` with fixed
    spatial step ``h = L_dom / steps_per_pass`` using the 4th-order Runge-Kutta
    in the Interaction Picture (RK4IP) integrator of Hult (2007). When
    ``backward_locked=True``, includes the pulse-locked backward-projected
    field ``B`` in ``E = F + B`` via fixed-point iteration in ``nl_op`` and
    outputs.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    A0 : ndarray of complex
        Initial complex envelope ``A_0(T)`` [W^(1/2)/m] of length ``N_T``.
    f_R : float, optional
        Raman fraction [-]. Default ``0.0``.
    n_passes : int, optional
        Number of periodic box passes [-]. Defaults to ``params['n_passes']``.
    coupling : {'yee', 'cont', 'const_n'}, optional
        Nonlinear coupling mode. Default ``'yee'``.
    coupling_scale : float, optional
        Multiplier on ``C(omega)`` [-]. Default ``1.0``.
    chi3_scale : float, optional
        Multiplier on ``params['chi3_m2_v2']`` [-]. Default ``1.0``.
    f_cut_f0 : float, optional
        High-frequency mask cutoff in units of ``f_0`` [-]. Default ``4.0``.
    n_min_frac : float, optional
        Minimum phase-index fraction ``(c * k_d / omega) / n_0`` [-]. Default ``0.25``.
    dz_scale : float, optional
        Multiplier on ``dz_target`` [-]. Default ``1.0``.
    k_mode : {'discrete', 'continuous'}, optional
        Linear dispersion mode. Default ``'discrete'``.
    backward_locked : bool, optional
        Whether to include the locked backward-projected field ``B`` (BFME).
        Default ``False``.
    bl_iters : int, optional
        Fixed-point iteration count for ``E = F + B(E)`` when
        ``backward_locked=True`` [-]. Default ``3``.

    Returns
    -------
    dict
        Dictionary with keys:
        - ``pass_E`` : list of ndarray, real fields ``E(k * L, T)`` [V/m] for ``k = 1 .. n_passes``
        - ``E0_field`` : ndarray, initial real field ``E(0, T)`` [V/m]
        - ``pass_flux_rel`` : list of float, relative change in ``sum_mask (k_d / omega) |X|^2`` per pass [-]
        - ``h_m`` : float, RK4IP spatial step size [m]
        - ``steps_per_pass`` : int, spatial steps per pass [-]
        - ``wall_time_s`` : float, elapsed wall time [s]
    """
    t_start = time.perf_counter()
    setup = fwd_setup(
        params,
        coupling=coupling,
        coupling_scale=coupling_scale,
        f_cut_f0=f_cut_f0,
        n_min_frac=n_min_frac,
        dz_scale=dz_scale,
        k_mode=k_mode,
    )

    N_T = int(params["N_T"])
    passes = int(params["n_passes"]) if n_passes is None else int(n_passes)
    mask = setup["mask"]
    Lin = setup["Lin"]
    C = setup["C"]
    H_R = setup["H_R"]
    k_d = setup["k_d"]
    w_k = setup["w_k"]
    h = float(setup["h"])
    steps_per_pass = int(setup["steps_per_pass"])

    chi3_eff = float(params["chi3_m2_v2"]) * float(chi3_scale)
    f_r = float(f_R)

    e0_raw = field_from_envelope(params, A0)
    X = rfft(e0_raw) * mask
    E0_field = np.asarray(irfft(X, n=N_T), dtype=float)
    if backward_locked:
        g_b = locked_backward_gain(params, setup)
        p_nl_0 = nl_polarization(E0_field, chi3_eff, f_r, H_R)
        f0_field = E0_field - np.asarray(irfft(g_b * rfft(p_nl_0), n=N_T), dtype=float)
        X = rfft(f0_field) * mask
        E0_field = total_field_from_forward(
            params,
            setup,
            np.asarray(irfft(X, n=N_T), dtype=float),
            chi3_eff,
            f_r,
            bl_iters,
        )

    flux_weights = np.where(mask, k_d / np.where(mask, w_k, 1.0), 0.0)
    flux_0 = float(np.sum(flux_weights * (np.abs(X) ** 2)))

    E_h = np.where(mask, np.exp(0.5 * h * Lin), 0.0j)
    nl_factor = -1j * C * mask

    if backward_locked:

        def nl_op(X_spec: np.ndarray) -> np.ndarray:
            if chi3_eff == 0.0:
                return np.zeros_like(X_spec)
            f_t = irfft(X_spec, n=N_T)
            e_t = total_field_from_forward(params, setup, f_t, chi3_eff, f_r, bl_iters)
            p_nl = nl_polarization(e_t, chi3_eff, f_r, H_R)
            return nl_factor * rfft(p_nl)

    else:

        def nl_op(X_spec: np.ndarray) -> np.ndarray:
            if chi3_eff == 0.0:
                return np.zeros_like(X_spec)
            e_t = irfft(X_spec, n=N_T)
            p_nl = nl_polarization(e_t, chi3_eff, f_r, H_R)
            return nl_factor * rfft(p_nl)

    pass_E: list[np.ndarray] = []
    pass_flux_rel: list[float] = []

    for _ in range(passes):
        for _ in range(steps_per_pass):
            XI = E_h * X
            k1 = E_h * nl_op(X)
            k2 = nl_op(XI + 0.5 * h * k1)
            k3 = nl_op(XI + 0.5 * h * k2)
            k4 = nl_op(E_h * (XI + h * k3))
            X = E_h * (XI + h * (k1 / 6.0 + k2 / 3.0 + k3 / 3.0)) + h * k4 / 6.0

        e_pass = np.asarray(irfft(X, n=N_T), dtype=float)
        if backward_locked:
            e_pass = total_field_from_forward(
                params, setup, e_pass, chi3_eff, f_r, bl_iters
            )
        pass_E.append(e_pass)
        flux_k = float(np.sum(flux_weights * (np.abs(X) ** 2)))
        pass_flux_rel.append(float(flux_k / flux_0 - 1.0) if flux_0 > 0.0 else 0.0)

    return {
        "pass_E": pass_E,
        "E0_field": E0_field,
        "pass_flux_rel": pass_flux_rel,
        "h_m": h,
        "steps_per_pass": steps_per_pass,
        "wall_time_s": float(time.perf_counter() - t_start),
    }


def maxwell_style_pass_analysis(
    params: dict,
    E_T: np.ndarray,
    T: np.ndarray,
    *,
    fc0_hz: float | None = None,
) -> dict:
    """
    Reproduce the Maxwell per-pass window, Tukey taper, padding, and envelope analysis on a periodic ``T`` trace.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    E_T : ndarray of float
        Real electric field trace ``E(T)`` [V/m] on the periodic ``T`` grid of length ``N_T``.
    T : ndarray of float
        Periodic retarded time grid ``T`` [s] of length ``N_T``.
    fc0_hz : float, optional
        Reference initial spectral centroid ``f_c(0)`` [Hz]. When ``None``,
        computed identically to Maxwell's ``fc_0`` from the ideal
        ``E_0 * sech(t / T_0) * cos(omega_0 * t)`` pulse on the window.

    Returns
    -------
    dict
        Dictionary of pass diagnostics:
        - ``i_peak``, ``i_peak_w_m2`` : float, Hilbert envelope peak intensity [W/m^2]
        - ``fc``, ``fc_hz`` : float, spectral centroid in ``[band_min, band_max]`` [Hz]
        - ``fc0``, ``fc0_hz`` : float, reference initial spectral centroid [Hz]
        - ``df_thz`` : float, frequency shift ``(fc - fc0) * 1e-12`` [THz]
        - ``i_peak_bandlimited``, ``i_peak_bl`` : float, band-limited ``(0 < f < 2 f_0)`` peak intensity [W/m^2]
        - ``th_fraction`` : float, third-harmonic ``[2.5 f_0, 3.5 f_0]`` energy fraction [-]
        - ``th_centroid_hz`` : float, third-harmonic spectral centroid [Hz]
        - ``low_fraction`` : float, low-frequency ``(0, 0.5 f_0]`` energy fraction [-]
        - ``t_c``, ``t_c_s`` : float, temporal centroid of band-limited analytic intensity on ``t_win`` [s]
    """
    e_arr = np.asarray(E_T, dtype=float)
    N_T = int(params["N_T"])
    T_w = float(params["T_w_s"])
    dT = T_w / N_T

    T_pass = float(params["steps_per_pass"]) * float(params["dt_s"])
    half = round(0.45 * T_pass / dT)
    win_len = 2 * half
    pad_len = 2 * round(T_pass / dT)

    w0 = float(params["omega0_rad_s"])
    f0 = float(params["f0_hz"])
    n0 = float(params["n_f0"])
    E0 = float(params["E0_v_m"])
    T0 = float(params["T0_s"])
    band_min = float(params["band_min_hz"])
    band_max = float(params["band_max_hz"])

    taper = tukey(win_len, alpha=0.15)

    if fc0_hz is None:
        t_init = (np.arange(win_len, dtype=float) - half) * dT
        e_init = (E0 / np.cosh(t_init / T0)) * np.cos(w0 * t_init) * taper
        e_init_pad = np.zeros(pad_len, dtype=float)
        e_init_pad[:win_len] = e_init
        _, _, fc0_val = r.compute_spectrum_and_centroid(
            e_init_pad, dT, band_min_hz=band_min, band_max_hz=band_max
        )
    else:
        fc0_val = float(fc0_hz)

    p = int(np.argmax(np.abs(hilbert(e_arr))))
    j = np.arange(-half, half, dtype=int)
    in_box = np.abs(j) < (N_T // 2)
    e_win = np.where(in_box, e_arr[(p + j) % N_T], 0.0)
    t_win = (p + j).astype(float) * dT

    e_tapered = e_win * taper
    _, _, intensity_win = r.extract_hilbert_envelope(e_tapered, t_win, w0, n0)
    i_peak = float(np.max(intensity_win))

    e_pad = np.zeros(pad_len, dtype=float)
    e_pad[:win_len] = e_tapered
    _, _, fc_val = r.compute_spectrum_and_centroid(
        e_pad, dT, band_min_hz=band_min, band_max_hz=band_max
    )

    win_diag = kc._compute_pass1_window_diagnostics(e_win, t_win, params)

    f_win = rfftfreq(win_len, d=dT)
    spec_rfft = rfft(e_tapered)
    keep_bins = np.flatnonzero((f_win > 0.0) & (f_win < 2.0 * f0))
    z_spec_full = np.zeros(win_len, dtype=complex)
    z_spec_full[keep_bins] = 2.0 * spec_rfft[keep_bins]
    z_analytic = ifft(z_spec_full)
    intensity_bl = 0.5 * c * epsilon_0 * n0 * (np.abs(z_analytic) ** 2)
    t_c = float(np.sum(t_win * intensity_bl) / np.sum(intensity_bl))

    df_thz = float((fc_val - fc0_val) * 1.0e-12)
    i_pk_bl = float(win_diag["i_peak_bandlimited"])

    return {
        "i_peak": i_peak,
        "i_peak_w_m2": i_peak,
        "fc": float(fc_val),
        "fc_hz": float(fc_val),
        "fc0": float(fc0_val),
        "fc0_hz": float(fc0_val),
        "df_thz": df_thz,
        "i_peak_bandlimited": i_pk_bl,
        "i_peak_bl": i_pk_bl,
        "th_fraction": float(win_diag["th_fraction"]),
        "th_centroid_hz": float(win_diag["th_centroid_hz"]),
        "low_fraction": float(win_diag["low_fraction"]),
        "t_c": t_c,
        "t_c_s": t_c,
    }


def coupling_log_slope(params: dict, coupling: str) -> float:
    """
    Evaluate ``d ln C / d ln omega`` at ``omega_0`` by central finite difference with step ``1e-4 * omega_0``.

    Parameters
    ----------
    params : dict
        Derived parameters dictionary from :func:`compute_derived_parameters`.
    coupling : {'yee', 'cont', 'const_n'}
        Nonlinear coupling mode.

    Returns
    -------
    float
        Logarithmic derivative ``d ln C / d ln omega`` at ``omega_0`` [-].
    """
    if coupling not in ("yee", "cont", "const_n"):
        raise ValueError(
            f"Unknown coupling={coupling!r}; expected 'yee', 'cont', or 'const_n'."
        )
    w0 = float(params["omega0_rad_s"])
    k0d = float(params["k0_discrete_rad_m"])
    dz = float(params["dz_m"])
    dt = float(params["dt_s"])
    omega_p = float(params["omega_p_rad_s"])
    n0 = c * k0d / w0

    mat = _build_kerr_material(params)
    dw = 1.0e-4 * w0
    w_pair = np.array([w0 - dw, w0 + dw], dtype=float)
    kd_pair, pb = r.solve_discrete_k_grid(mat, w_pair, dz, dt, omega_p=omega_p)
    if not np.all(pb):
        raise RuntimeError("Carrier finite-difference stencil fell outside passband.")

    if coupling == "cont":
        c_pair = mu_0 * (w_pair**2) / (2.0 * kd_pair)
    elif coupling == "yee":
        c_pair = (
            mu_0
            * ((2.0 / dt) ** 2)
            * (np.sin(0.5 * w_pair * dt) ** 2)
            * dz
            / (2.0 * np.sin(kd_pair * dz))
        )
    else:
        c_pair = mu_0 * c * w_pair / (2.0 * n0)

    return float(
        (np.log(c_pair[1]) - np.log(c_pair[0]))
        / (np.log(w_pair[1]) - np.log(w_pair[0]))
    )


def gnlse_t_centroid(I_T: np.ndarray, T: np.ndarray) -> float:
    """
    Compute the temporal intensity centroid of a GNLSE ``|A|^2`` profile unwrapped periodically about its peak.

    Parameters
    ----------
    I_T : ndarray of float
        Intensity profile ``|A(T)|^2`` [W/m^2] on the periodic ``T`` grid.
    T : ndarray of float
        Periodic retarded time grid ``T`` [s] of the same length.

    Returns
    -------
    float
        Intensity centroid ``t_c`` [s].
    """
    i_arr = np.asarray(I_T, dtype=float)
    t_arr = np.asarray(T, dtype=float)
    n_t = t_arr.size
    dT = float(t_arr[1] - t_arr[0])
    t_w = n_t * dT
    pk_idx = int(np.argmax(i_arr))
    t_pk = float(t_arr[pk_idx])
    t_rel = (t_arr - t_pk + 0.5 * t_w) % t_w - 0.5 * t_w
    return float(t_pk + np.sum(t_rel * i_arr) / np.sum(i_arr))
