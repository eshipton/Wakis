"""
Diamond Raman susceptibility variants, Maxwell-to-GNLSE envelope mapping, Kerr launch, and periodic-box memory.

Constructs the two diamond Raman response variants from ``sources/material_sources.json``:
- ``melchert``: effective broad Raman response used by Melchert et al. (2023) (``tau_1 = 4.0 fs``, ``tau_2 = 5.7 fs``),
- ``phonon_line``: physical optical-phonon line of diamond (``1332 cm^-1`` Stokes shift, ``6.8 ps`` dephasing time),
and maps the full-wave Maxwell ``KerrMaterial`` parameters to the GNLSE envelope parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
for _p in (str(STUDY_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
from scipy.constants import c, centi, epsilon_0, femto, milli, nano, pi, pico, tera  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from fit_host import (  # noqa: E402
    DEFAULT_COURANT,
    DEFAULT_DX_TRANSVERSE_NM,
    DEFAULT_DZ_NM,
    SOURCES_PATH,
    load_material_sources,
    make_grid,
)
from wakis.nonlinear import KerrMaterial  # noqa: E402

DEFAULT_BOX_T0_MULTIPLES = (23.0, 50.0, 100.0)
DEFAULT_FWHM_SPAN_LORENTZ = 5.0
DEFAULT_N_FINE_GRID = 200001
DEFAULT_TR_DIFF_FRAC = 1.0e-5
DEFAULT_MIN_FREQ_THZ = 1.0e-4
MELCHERT_SELF_STEEPENING = 1.0


def build_raman_materials(sources_path: Path = SOURCES_PATH) -> dict[str, KerrMaterial]:
    """
    Construct ``KerrMaterial`` instances for the ``melchert`` and ``phonon_line`` Raman variants.

    Parameters
    ----------
    sources_path : Path, optional
        Path to ``sources/material_sources.json``.

    Returns
    -------
    dict[str, KerrMaterial]
        Dictionary mapping ``'melchert'`` and ``'phonon_line'`` to their ``KerrMaterial`` objects.
    """
    ms = load_material_sources(sources_path)
    rm = ms["raman_melchert"]
    rp = ms["raman_phonon_line"]

    f_r = float(rm["f_R"])
    tau_1_mel = float(rm["tau_1_fs"]) * femto
    tau_2_mel = float(rm["tau_2_fs"]) * femto

    stokes_cm_inv = float(rp["stokes_shift_cm-1"])
    tau_1_ph = 1.0 / (2.0 * pi * c * (stokes_cm_inv / centi))
    tau_2_ph = float(rp["dephasing_time_ps"]) * pico

    return {
        "melchert": KerrMaterial(
            f_R=f_r, tau_1=tau_1_mel, tau_2=tau_2_mel, name="melchert"
        ),
        "phonon_line": KerrMaterial(
            f_R=f_r, tau_1=tau_1_ph, tau_2=tau_2_ph, name="phonon_line"
        ),
    }


def envelope_k_factor(f_maxwell: float, h2: complex | float = 0.0) -> complex:
    """
    Compute the Maxwell-to-envelope scale factor ``K = 1 - f/3 + f * H_R(2*omega0) / 3`` [-].

    Parameters
    ----------
    f_maxwell : float
        Full-wave Maxwell Raman fraction ``f`` [-].
    h2 : complex or float, optional
        Raman transfer function ``H_R(2 * omega0)`` [-] at twice the pump frequency.

    Returns
    -------
    complex
        Complex factor ``K`` [-].
    """
    f_val = float(f_maxwell)
    h2_val = complex(h2)
    return 1.0 - f_val / 3.0 + f_val * h2_val / 3.0


def envelope_f_from_maxwell_f(f_maxwell: float, h2: complex | float = 0.0) -> float:
    """
    Compute the GNLSE envelope Raman fraction ``f_env = (2/3) * f / Re(K)`` [-] from Maxwell ``f``.

    Parameters
    ----------
    f_maxwell : float
        Full-wave Maxwell Raman fraction ``f`` [-].
    h2 : complex or float, optional
        Raman transfer function ``H_R(2 * omega0)`` [-].

    Returns
    -------
    float
        Envelope Raman fraction ``f_env`` [-].
    """
    f_val = float(f_maxwell)
    re_k = float(np.real(envelope_k_factor(f_val, h2=h2)))
    return float(((2.0 / 3.0) * f_val) / re_k)


def solve_maxwell_f(f_env: float, h2: complex | float = 0.0) -> float:
    """
    Solve for the Maxwell Raman fraction ``f = 3 * f_env / (2 + f_env * (1 - Re(H2)))`` [-].

    Parameters
    ----------
    f_env : float
        Target GNLSE envelope Raman fraction ``f_env`` [-].
    h2 : complex or float, optional
        Raman transfer function ``H_R(2 * omega0)`` [-].

    Returns
    -------
    float
        Full-wave Maxwell Raman fraction ``f`` [-].
    """
    f_e = float(f_env)
    re_h2 = float(np.real(h2))
    return float((3.0 * f_e) / (2.0 + f_e * (1.0 - re_h2)))


def _raman_gain_spectrum(
    km: KerrMaterial, omega: np.ndarray | float
) -> np.ndarray | float:
    """
    Positive Stokes Raman gain profile ``|Im H_R(Omega)| = -Im H_R(Omega)`` [-] for ``Omega > 0``.

    In Wakis's ``exp(+i omega t)`` phasor convention, ``Im H_R(Omega) <= 0`` for ``Omega >= 0``;
    the Stokes gain profile is ``-Im H_R(Omega)``.
    """
    return -np.imag(km.raman_susceptibility(omega))


def compute_variant_properties(
    name: str,
    km: KerrMaterial,
    f_env_target: float,
    omega0: float,
    dt: float,
    t0_s: float,
    box_t0_multiples: tuple[float, ...] | list[float] = DEFAULT_BOX_T0_MULTIPLES,
    *,
    fwhm_span_lorentz: float = DEFAULT_FWHM_SPAN_LORENTZ,
    n_fine_grid: int = DEFAULT_N_FINE_GRID,
    tr_diff_frac: float = DEFAULT_TR_DIFF_FRAC,
    min_freq_thz: float = DEFAULT_MIN_FREQ_THZ,
) -> dict:
    """
    Compute spectral, envelope-mapping, and periodic-box memory properties of one Raman variant.

    Parameters
    ----------
    name : str
        Variant name (``'melchert'`` or ``'phonon_line'``).
    km : KerrMaterial
        Configured ``KerrMaterial`` instance.
    f_env_target : float
        Target GNLSE Raman fraction ``f_R`` [-].
    omega0 : float
        Pump carrier angular frequency [rad/s].
    dt : float
        FIT grid timestep [s].
    t0_s : float
        Input sech pulse duration ``t_0`` [s].
    box_t0_multiples : sequence of float, optional
        Periodic-box transit multiples ``m`` such that ``T_pass = m * t_0``.
    fwhm_span_lorentz : float, optional
        Half-width of fine frequency scan in units of the Lorentzian FWHM.
    n_fine_grid : int, optional
        Number of grid points in the fine frequency scan around the peak.
    tr_diff_frac : float, optional
        Relative step size for the central-difference derivative ``d Im H_R / d Omega`` at ``Omega = 0``.
    min_freq_thz : float, optional
        Minimum positive frequency bound [THz] for the fine scan.

    Returns
    -------
    dict
        Variant properties dictionary.
    """
    tau_1 = float(km.tau_1)
    tau_2 = float(km.tau_2)
    omega_r = float(km.omega_R)
    gamma_r = float(km.gamma_R)

    line_centre_hz = 1.0 / (2.0 * pi * tau_1)
    line_centre_thz = line_centre_hz / tera
    line_centre_cm_inv = (line_centre_hz / c) * centi

    fwhm_lor_hz = 1.0 / (pi * tau_2)
    fwhm_lor_thz = fwhm_lor_hz / tera
    fwhm_lor_cm_inv = (fwhm_lor_hz / c) * centi

    f_lo_thz = max(
        float(min_freq_thz), line_centre_thz - float(fwhm_span_lorentz) * fwhm_lor_thz
    )
    f_hi_thz = line_centre_thz + float(fwhm_span_lorentz) * fwhm_lor_thz
    f_grid_thz = np.linspace(f_lo_thz, f_hi_thz, int(n_fine_grid))
    om_grid = 2.0 * pi * f_grid_thz * tera
    im_profile = np.asarray(_raman_gain_spectrum(km, om_grid), dtype=float)

    idx_pk = int(np.argmax(im_profile))
    f_pk_thz = float(f_grid_thz[idx_pk])
    pk_val = float(im_profile[idx_pk])
    half_val = 0.5 * pk_val

    def half_diff(f_thz_val: float) -> float:
        return float(_raman_gain_spectrum(km, 2.0 * pi * f_thz_val * tera)) - half_val

    left_above = np.where(im_profile[: idx_pk + 1] < half_val)[0]
    if left_above.size > 0:
        i_left = int(left_above[-1])
        f_left_thz = float(
            brentq(half_diff, float(f_grid_thz[i_left]), float(f_grid_thz[i_left + 1]))
        )
    else:
        f_left_thz = float(f_grid_thz[0])

    right_below = np.where(im_profile[idx_pk:] < half_val)[0]
    if right_below.size > 0:
        i_right = idx_pk + int(right_below[0])
        f_right_thz = float(
            brentq(
                half_diff, float(f_grid_thz[i_right - 1]), float(f_grid_thz[i_right])
            )
        )
    else:
        f_right_thz = float(f_grid_thz[-1])

    fwhm_num_thz = float(f_right_thz - f_left_thz)
    fwhm_num_cm_inv = float(((fwhm_num_thz * tera) / c) * centi)

    # H_R(2 * omega0) continuous and discrete
    h2_cont = complex(km.raman_susceptibility(2.0 * omega0))
    h2_disc = complex(km.raman_susceptibility_discrete(2.0 * omega0, dt))

    # Envelope mapping
    f_maxwell_h2 = solve_maxwell_f(f_env_target, h2=h2_cont)
    f_maxwell_no_h2 = solve_maxwell_f(f_env_target, h2=0.0)
    f_maxwell_diff = float(f_maxwell_h2 - f_maxwell_no_h2)
    f_env_recomputed = envelope_f_from_maxwell_f(f_maxwell_h2, h2=h2_cont)

    k_complex = envelope_k_factor(f_maxwell_h2, h2=h2_cont)
    re_k = float(np.real(k_complex))
    im_k = float(np.imag(k_complex))
    im_over_re_k = float(im_k / re_k)

    f_maxwell_disc = solve_maxwell_f(f_env_target, h2=h2_disc)
    k_disc = envelope_k_factor(f_maxwell_disc, h2=h2_disc)

    # Raman time T_R = f_env * d Im H_R / d Omega at Omega = 0 [fs] by central difference
    d_om = float(tr_diff_frac) * min(omega_r, gamma_r)
    d_im_d_om = float(
        _raman_gain_spectrum(km, d_om) - _raman_gain_spectrum(km, -d_om)
    ) / (2.0 * d_om)
    t_r_s = float(f_env_target) * d_im_d_om
    t_r_fs = t_r_s / femto

    # Check impulse response value at t = tau_1 for completeness
    h_r_at_tau1 = float(km.raman_impulse_response(tau_1))

    # Periodic-box Raman memory
    memory_list = []
    memory_by_multiple = {}
    for m_val in box_t0_multiples:
        m_float = float(m_val)
        t_pass_s = m_float * float(t0_s)
        t_pass_fs = t_pass_s / femto
        res_amp = float(np.exp(-t_pass_s / tau_2))
        entry = {
            "box_t0_multiple": m_float,
            "t_pass_s": t_pass_s,
            "t_pass_fs": t_pass_fs,
            "residual_phonon_amplitude": res_amp,
        }
        memory_list.append(entry)
        key_str = f"{int(m_float)}" if m_float.is_integer() else f"{m_float:g}"
        memory_by_multiple[key_str] = entry

    return {
        "name": name,
        "f_R_target": float(f_env_target),
        "tau_1_s": tau_1,
        "tau_1_fs": tau_1 / femto,
        "tau_2_s": tau_2,
        "tau_2_fs": tau_2 / femto,
        "tau_2_ps": tau_2 / pico,
        "Omega_R_rad_s": omega_r,
        "Gamma_R_rad_s": gamma_r,
        "omega_R": omega_r,
        "gamma_R": gamma_r,
        "line_centre_thz": line_centre_thz,
        "line_centre_cm-1": line_centre_cm_inv,
        "lorentzian_fwhm_thz": fwhm_lor_thz,
        "lorentzian_fwhm_cm-1": fwhm_lor_cm_inv,
        "numerical_fwhm_thz": fwhm_num_thz,
        "numerical_fwhm_cm-1": fwhm_num_cm_inv,
        "fwhm_rel_diff": float(abs(fwhm_num_thz - fwhm_lor_thz) / fwhm_lor_thz),
        "gain_peak_freq_thz": f_pk_thz,
        "gain_peak_cm-1": float(((f_pk_thz * tera) / c) * centi),
        "gain_peak_im_hr": pk_val,
        "h_R_at_tau1_s_inv": h_r_at_tau1,
        "H_R_2omega0": {
            "continuous": {
                "real": float(np.real(h2_cont)),
                "imag": float(np.imag(h2_cont)),
                "abs": float(np.abs(h2_cont)),
            },
            "discrete": {
                "real": float(np.real(h2_disc)),
                "imag": float(np.imag(h2_disc)),
                "abs": float(np.abs(h2_disc)),
            },
        },
        "envelope_mapping": {
            "f_env_target": float(f_env_target),
            "f_maxwell": f_maxwell_h2,
            "f_maxwell_with_h2": f_maxwell_h2,
            "f_maxwell_without_h2": f_maxwell_no_h2,
            "f_maxwell_diff": f_maxwell_diff,
            "abs_f_maxwell_diff": abs(f_maxwell_diff),
            "f_env_recomputed": f_env_recomputed,
            "f_env_roundtrip_error": abs(f_env_recomputed - float(f_env_target)),
            "Re_K": re_k,
            "Im_K": im_k,
            "Im_K_over_Re_K": im_over_re_k,
            "abs_Im_K_over_Re_K": abs(im_over_re_k),
            "discrete": {
                "f_maxwell": f_maxwell_disc,
                "Re_K": float(np.real(k_disc)),
                "Im_K": float(np.imag(k_disc)),
                "Im_K_over_Re_K": float(np.imag(k_disc) / np.real(k_disc)),
            },
        },
        "T_R_fs": t_r_fs,
        "T_R_s": t_r_s,
        "periodic_box_memory": memory_list,
        "periodic_box_memory_by_multiple": memory_by_multiple,
    }


def _resolve_host_json_path(host_json: str | Path) -> Path:
    """Locate a host JSON file relative to current working directory or ``STUDY_DIR``."""
    cand = Path(host_json)
    if cand.exists():
        return cand.resolve()
    cand_study = STUDY_DIR / cand
    if cand_study.exists():
        return cand_study.resolve()
    cand_results = STUDY_DIR / "results" / cand.name
    if cand_results.exists():
        return cand_results.resolve()
    raise FileNotFoundError(f"Host JSON file not found: {host_json}")


def compute_kerr_and_host_launch(
    host_data: dict,
    variants: dict[str, dict],
    sources_path: Path = SOURCES_PATH,
) -> dict:
    """
    Compute Kerr susceptibility ``chi3``, soliton order ``N_fit``, 1D Maxwell launch, and self-steepening.

    Parameters
    ----------
    host_data : dict
        Loaded host JSON dictionary produced by ``fit_host.py``.
    variants : dict[str, dict]
        Computed Raman variant dictionaries (``'melchert'`` and ``'phonon_line'``).
    sources_path : Path, optional
        Path to ``sources/material_sources.json``.

    Returns
    -------
    dict
        Kerr and 1D launch parameters dictionary.
    """
    ms = load_material_sources(sources_path)
    case_a = ms["pump_case_A"]
    lam0_nm = float(case_a["wavelength_nm"])
    w0 = 2.0 * pi * c / (lam0_nm * nano)
    t0_s = float(case_a["t0_fs"]) * femto
    p0_w = float(case_a["P0_W"])
    n_melchert_paper = float(case_a["soliton_order_N"])
    gamma_wg = float(ms["gamma_W_per_m"]["value"])

    n2_info = ms["n2_m2_per_W"]
    n2_target = float(n2_info["telecom_measured"])
    invariance_note = str(n2_info["note"])

    pump = host_data["pump"]
    n0 = float(pump["n0"])
    ng = float(pump["ng"])
    b2_fit = float(pump["beta2"])
    b2_target = float(pump["target_beta2"])

    n_fit = float(np.sqrt(gamma_wg * p0_w * (t0_s**2) / abs(b2_fit)))
    n_target = float(np.sqrt(gamma_wg * p0_w * (t0_s**2) / abs(b2_target)))

    gamma_1d = float(w0 * n2_target / c)
    i0_w_m2 = float((n_fit**2) * abs(b2_fit) / (gamma_1d * (t0_s**2)))
    e0_v_m = float(np.sqrt(2.0 * i0_w_m2 / (c * epsilon_0 * n0)))
    l_d_m = float((t0_s**2) / abs(b2_fit))
    l_fiss_m = float(l_d_m / n_fit)

    shock_host = float(2.0 - ng / n0)
    shock_melchert = MELCHERT_SELF_STEEPENING

    chi3_by_variant = {}
    for v_name, v_dict in variants.items():
        re_k = float(v_dict["envelope_mapping"]["Re_K"])
        chi3_val = float((c * epsilon_0 * (n0**2) * n2_target) / ((3.0 / 4.0) * re_k))
        chi3_by_variant[v_name] = chi3_val
        v_dict["chi3_m2_per_V2"] = chi3_val

    chi3_no_raman = float((c * epsilon_0 * (n0**2) * n2_target) / (3.0 / 4.0))

    return {
        "n2_target_m2_per_W": n2_target,
        "invariance_note": invariance_note,
        "n0_discrete": n0,
        "ng_discrete": ng,
        "chi3_by_variant_m2_per_V2": chi3_by_variant,
        "chi3_melchert_m2_per_V2": chi3_by_variant["melchert"],
        "chi3_phonon_line_m2_per_V2": chi3_by_variant["phonon_line"],
        "chi3_kerr_only_m2_per_V2": chi3_no_raman,
        "gamma_waveguide_W_inv_m_inv": gamma_wg,
        "P0_W": p0_w,
        "t0_s": t0_s,
        "t0_fs": float(case_a["t0_fs"]),
        "beta2_fit_s2_per_m": b2_fit,
        "beta2_target_s2_per_m": b2_target,
        "N_fit": n_fit,
        "N_target": n_target,
        "N_paper": n_melchert_paper,
        "gamma_1D_m_per_W": gamma_1d,
        "I0_W_per_m2": i0_w_m2,
        "E0_V_per_m": e0_v_m,
        "L_D_m": l_d_m,
        "L_D_mm": l_d_m / milli,
        "L_fiss_m": l_fiss_m,
        "L_fiss_mm": l_fiss_m / milli,
        "self_steepening": {
            "s_host": shock_host,
            "s_melchert": shock_melchert,
            "diff": float(shock_host - shock_melchert),
        },
    }


def compute_diamond_raman(
    host_json: str | Path | dict | None = None,
    *,
    dz_nm: float = DEFAULT_DZ_NM,
    dx_transverse_nm: float = DEFAULT_DX_TRANSVERSE_NM,
    courant: float = DEFAULT_COURANT,
    box_t0_multiples: tuple[float, ...] | list[float] = DEFAULT_BOX_T0_MULTIPLES,
    sources_path: Path = SOURCES_PATH,
) -> dict:
    """
    Compute the full diamond Raman mapping and optional host Kerr/launch parameters.

    Parameters
    ----------
    host_json : str, Path, dict, or None, optional
        Host JSON path or parsed dictionary from ``fit_host.py``.
    dz_nm, dx_transverse_nm, courant : float, optional
        Grid parameters used when ``host_json`` is not provided.
    box_t0_multiples : sequence of float, optional
        Periodic-box transit multiples ``m`` for residual phonon memory ``exp(-m*t0/tau_2)``.
    sources_path : Path, optional
        Path to ``sources/material_sources.json``.

    Returns
    -------
    dict
        Complete diamond Raman analysis dictionary.
    """
    ms = load_material_sources(sources_path)
    case_a = ms["pump_case_A"]
    lam0_nm = float(case_a["wavelength_nm"])
    omega0 = 2.0 * pi * c / (lam0_nm * nano)
    t0_s = float(case_a["t0_fs"]) * femto
    f_env_target = float(ms["raman_melchert"]["f_R"])

    host_data = None
    host_path_str = None
    if isinstance(host_json, dict):
        host_data = host_json
    elif host_json is not None:
        resolved_host = _resolve_host_json_path(host_json)
        host_path_str = str(resolved_host)
        with resolved_host.open("r", encoding="utf-8") as fh:
            host_data = json.load(fh)

    if host_data is not None and "grid" in host_data:
        grid = dict(host_data["grid"])
    else:
        grid = make_grid(
            dz_nm=dz_nm, dx_transverse_nm=dx_transverse_nm, courant=courant
        )
    dt_s = float(grid["dt_s"])

    materials = build_raman_materials(sources_path=sources_path)
    variants_out = {}
    for v_name, km in materials.items():
        variants_out[v_name] = compute_variant_properties(
            name=v_name,
            km=km,
            f_env_target=f_env_target,
            omega0=omega0,
            dt=dt_s,
            t0_s=t0_s,
            box_t0_multiples=box_t0_multiples,
        )

    n2_info = ms["n2_m2_per_W"]
    kerr_base = {
        "n2_target_m2_per_W": float(n2_info["telecom_measured"]),
        "invariance_note": str(n2_info["note"]),
        "gamma_1D_m_per_W": float(omega0 * float(n2_info["telecom_measured"]) / c),
    }

    if host_data is not None:
        kerr_out = compute_kerr_and_host_launch(
            host_data, variants_out, sources_path=sources_path
        )
        self_steepening_out = kerr_out["self_steepening"]
    else:
        kerr_out = kerr_base
        self_steepening_out = None

    periodic_memory_summary = {
        v_name: v_dict["periodic_box_memory"] for v_name, v_dict in variants_out.items()
    }

    return {
        "inputs": {
            "sources_path": str(Path(sources_path).resolve()),
            "host_json": host_path_str,
            "pump_wavelength_nm": lam0_nm,
            "pump_omega0_rad_s": float(omega0),
            "t0_fs": float(case_a["t0_fs"]),
            "box_t0_multiples": [float(m) for m in box_t0_multiples],
        },
        "grid": grid,
        "variants": variants_out,
        "melchert": variants_out["melchert"],
        "phonon_line": variants_out["phonon_line"],
        "kerr": kerr_out,
        "self_steepening": self_steepening_out,
        "periodic_box_memory": periodic_memory_summary,
    }


def _parse_multiples(values: list[str] | str | tuple[float, ...]) -> list[float]:
    """Parse comma- or whitespace-separated box multiples from CLI."""
    if isinstance(values, str):
        tokens = values.split(",")
    else:
        tokens = []
        for item in values:
            tokens.extend(str(item).split(","))
    return [float(tok.strip()) for tok in tokens if tok.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``diamond_raman.py``."""
    parser = argparse.ArgumentParser(
        description="Compute diamond Raman variants, Maxwell-to-GNLSE mapping, and 1D Kerr launch parameters."
    )
    parser.add_argument(
        "--host-json",
        type=str,
        default=None,
        help="Optional fitted host JSON file from fit_host.py.",
    )
    parser.add_argument(
        "--dz-nm",
        type=float,
        default=DEFAULT_DZ_NM,
        help="Grid cell size dz [nm] (default: 25).",
    )
    parser.add_argument(
        "--dx-transverse-nm",
        type=float,
        default=DEFAULT_DX_TRANSVERSE_NM,
        help="Transverse cell size [nm] (default: 1000).",
    )
    parser.add_argument(
        "--courant",
        type=float,
        default=DEFAULT_COURANT,
        help="Courant number (default: 0.9).",
    )
    parser.add_argument(
        "--box-t0-multiples",
        nargs="+",
        default=[",".join(f"{v:g}" for v in DEFAULT_BOX_T0_MULTIPLES)],
        help="Periodic-box transit multiples m in T_pass = m * t0 (default: 23,50,100).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(STUDY_DIR / "results"),
        help="Output directory or JSON file path (default: results/).",
    )
    return parser


def main(argv: list[str] | None = None) -> Path:
    """CLI entry point for ``diamond_raman.py``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    multiples = _parse_multiples(args.box_t0_multiples)

    res = compute_diamond_raman(
        host_json=args.host_json,
        dz_nm=args.dz_nm,
        dx_transverse_nm=args.dx_transverse_nm,
        courant=args.courant,
        box_t0_multiples=multiples,
    )

    out_arg = Path(args.out)
    if out_arg.suffix == ".json":
        out_path = out_arg
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_arg.mkdir(parents=True, exist_ok=True)
        if args.host_json is not None:
            stem = Path(args.host_json).stem
            fname = f"diamond_raman_{stem}.json"
        else:
            fname = "diamond_raman.json"
        out_path = out_arg / fname

    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    main()
