# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Quantitative study of common-pole relaxed vector fitting, hold-out order
selection, Hamiltonian passivity assessment, and residue-perturbation passivity
enforcement (`wakis.vectorfit`).

Usage:
    python studies/vectorfit-macromodel/run_vectorfit_study.py [--quick] --out DIR
"""

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq, linear_sum_assignment

from wakis.vectorfit import RationalModel, vector_fit, vector_fit_auto


def _git_sha():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _match_relative_error(poles_est, poles_ref):
    p_est = np.asarray(poles_est, dtype=complex).ravel()
    p_ref = np.asarray(poles_ref, dtype=complex).ravel()
    denom = np.maximum(np.abs(p_ref)[None, :], np.finfo(float).tiny)
    cost = np.abs(p_est[:, None] - p_ref[None, :]) / denom
    r_idx, c_idx = linear_sum_assignment(cost)
    return float(np.max(cost[r_idx, c_idx]))


def _build_ladder():
    """Return `(freqs_hz, s_abcd, exact_poles, eval_abcd)` for the 5-pole ladder."""
    z0 = 50.0
    c1, rc1 = 1.2e-12, 4.0
    l1, rl1 = 6.8e-9, 1.5
    c2, rc2, rp = 2.2e-12, 4.0, 1000.0
    l2, rl2 = 5.6e-9, 1.5
    c3, rc3 = 1.0e-12, 4.0

    def eval_abcd(freqs):
        f_arr = np.atleast_1d(np.asarray(freqs, dtype=float))
        s = 2j * np.pi * f_arr
        n_f = s.size
        zero = np.zeros(n_f, dtype=complex)
        one = np.ones(n_f, dtype=complex)

        y1 = (s * c1) / (1.0 + s * rc1 * c1)
        z2 = rl1 + s * l1
        y3 = (s * c2) / (1.0 + s * rc2 * c2) + 1.0 / rp
        z4 = rl2 + s * l2
        y5 = (s * c3) / (1.0 + s * rc3 * c3)

        m1 = np.array([[one, zero], [y1, one]])
        m2 = np.array([[one, z2], [zero, one]])
        m3 = np.array([[one, zero], [y3, one]])
        m4 = np.array([[one, z4], [zero, one]])
        m5 = np.array([[one, zero], [y5, one]])

        abcd = m1
        for m_next in (m2, m3, m4, m5):
            abcd = np.einsum("ijk,jlk->ilk", abcd, m_next)

        a, b = abcd[0, 0], abcd[0, 1]
        c_el, d = abcd[1, 0], abcd[1, 1]
        denom = a + b / z0 + c_el * z0 + d
        s11 = (a + b / z0 - c_el * z0 - d) / denom
        s21 = 2.0 / denom
        s12 = 2.0 * (a * d - b * c_el) / denom
        s22 = (-a + b / z0 - c_el * z0 + d) / denom
        return np.stack([[s11, s12], [s21, s22]], axis=0).transpose(2, 0, 1)

    req1 = z0 + rc1
    req2 = rp + rc2
    req3 = z0 + rc3
    rpar1 = (z0 * rc1) / req1
    rpar2 = (rp * rc2) / req2
    rpar3 = (z0 * rc3) / req3

    a_state = np.array(
        [
            [-1.0 / (c1 * req1), 0.0, 0.0, -z0 / (c1 * req1), 0.0],
            [0.0, -1.0 / (c2 * req2), 0.0, rp / (c2 * req2), -rp / (c2 * req2)],
            [0.0, 0.0, -1.0 / (c3 * req3), 0.0, z0 / (c3 * req3)],
            [
                z0 / (l1 * req1),
                -rp / (l1 * req2),
                0.0,
                -(rl1 + rpar1 + rpar2) / l1,
                rpar2 / l1,
            ],
            [
                0.0,
                rp / (l2 * req2),
                -z0 / (l2 * req3),
                rpar2 / l2,
                -(rl2 + rpar2 + rpar3) / l2,
            ],
        ],
        dtype=float,
    )
    exact_poles = np.linalg.eigvals(a_state)
    freqs_hz = np.linspace(0.05e9, 6.0e9, 211)
    s_abcd = eval_abcd(freqs_hz)
    return freqs_hz, s_abcd, exact_poles, eval_abcd


def run_study(quick=False):
    t0 = time.perf_counter()
    freqs_hz, s_abcd, exact_poles, eval_abcd = _build_ladder()

    # 1. Exact 5-pole ladder fit on all 211 samples
    fit5 = vector_fit(freqs_hz, s_abcd, n_poles=5)
    pole_rel_err = _match_relative_error(fit5.poles_rad_s, exact_poles)
    s_fit5 = fit5.evaluate(freqs_hz)

    # State-space check on ladder
    a_ss, b_ss, c_ss, d_ss = fit5.to_state_space()
    eye_ss = np.eye(a_ss.shape[0], dtype=complex)
    s_vals = 2j * np.pi * freqs_hz
    s_ss = np.empty_like(s_fit5)
    for k, sk in enumerate(s_vals):
        s_ss[k] = c_ss @ np.linalg.solve(sk * eye_ss - a_ss, b_ss) + d_ss
    ss_max_diff = float(np.max(np.abs(s_ss - s_fit5)))

    # 2. Noiseless order scan on even/odd split (orders 1..10)
    f_even, s_even = freqs_hz[0::2], s_abcd[0::2]
    f_odd, s_odd = freqs_hz[1::2], s_abcd[1::2]
    noiseless_scan = []
    max_scan_order = 8 if quick else 10
    for order in range(1, max_scan_order + 1):
        m_ord = vector_fit(f_even, s_even, n_poles=order)
        pred_odd = m_ord.evaluate(f_odd)
        heldout_rms = float(np.sqrt(np.mean(np.abs(pred_odd - s_odd) ** 2)))
        noiseless_scan.append(
            {
                "n_poles": int(order),
                "fit_rms": float(m_ord.fit_info["rms_error"]),
                "heldout_rms": heldout_rms,
                "max_error": float(m_ord.fit_info["max_error"]),
                "cond": float(m_ord.fit_info["cond"]),
            }
        )

    # 3. Noisy order selection (5 seeds: 31..35, noise std = 1e-4)
    tol = 3e-4
    noise_std = 1e-4
    noisy_runs = []
    for seed in range(31, 36):
        rng = np.random.default_rng(seed)
        noise = noise_std * (
            rng.standard_normal(s_abcd.shape) + 1j * rng.standard_normal(s_abcd.shape)
        )
        s_noisy = s_abcd + noise
        auto_model = vector_fit_auto(
            freqs_hz, s_noisy, tol=tol, n_poles_min=2, n_poles_max=max_scan_order
        )
        ctrl_model = vector_fit(freqs_hz[0::2], s_noisy[0::2], n_poles=2)
        ctrl_rms = float(
            np.sqrt(
                np.mean(
                    np.abs(ctrl_model.evaluate(freqs_hz[1::2]) - s_noisy[1::2]) ** 2
                )
            )
        )

        # Full scan 1..max_scan_order for plotting held-out error vs order curves
        seed_scan = []
        for order in range(1, max_scan_order + 1):
            m_o = vector_fit(freqs_hz[0::2], s_noisy[0::2], n_poles=order)
            h_o = float(
                np.sqrt(
                    np.mean(np.abs(m_o.evaluate(freqs_hz[1::2]) - s_noisy[1::2]) ** 2)
                )
            )
            seed_scan.append(
                {
                    "n_poles": int(order),
                    "fit_rms": float(m_o.fit_info["rms_error"]),
                    "heldout_rms": h_o,
                }
            )

        noisy_runs.append(
            {
                "seed": int(seed),
                "selected_n_poles": int(auto_model.poles_rad_s.size),
                "heldout_rms": float(auto_model.fit_info["heldout_rms"]),
                "fit_rms": float(auto_model.fit_info["rms_error"]),
                "control_n2_heldout_rms": ctrl_rms,
                "scan": seed_scan,
            }
        )

    # 4. Passivity assessment & enforcement on scaled ladder model
    f_dense = np.linspace(0.0, 60.0e9, 20001)
    s_dense_ana = eval_abcd(f_dense)
    sigma_max_ana = float(np.max(np.linalg.svd(s_dense_ana, compute_uv=False)))
    passive_orig = fit5.is_passive()

    sig_dense_fit = np.linalg.svd(fit5.evaluate(f_dense), compute_uv=False)[:, 0]
    idx_pk = int(np.argmax(sig_dense_fit))
    f_lo_pk = float(f_dense[max(0, idx_pk - 1)])
    f_hi_pk = float(f_dense[min(f_dense.size - 1, idx_pk + 1)])
    f_fine = np.linspace(f_lo_pk, f_hi_pk, 1001)
    peak_sigma_orig = float(
        np.max(np.linalg.svd(fit5.evaluate(f_fine), compute_uv=False)[:, 0])
    )
    alpha = 1.04 / peak_sigma_orig

    scaled = RationalModel(
        poles_rad_s=fit5.poles_rad_s.copy(),
        residues=fit5.residues * alpha,
        d=fit5.d * alpha,
        z0_ohm=fit5.z0_ohm,
        fit_info=dict(fit5.fit_info),
    )
    ham_crossings = scaled.singular_value_crossings_hz()

    s_grid_scaled = scaled.evaluate(f_dense)
    sig_grid_scaled = np.linalg.svd(s_grid_scaled, compute_uv=False)
    bf_crossings = []
    for i in range(sig_grid_scaled.shape[1]):
        diff_i = sig_grid_scaled[:, i] - 1.0
        idx_cross = np.where(diff_i[:-1] * diff_i[1:] <= 0.0)[0]
        for idx in idx_cross:
            fa, fb = float(f_dense[idx]), float(f_dense[idx + 1])

            def _obj(f_val, sv_idx=i):
                s_pt = scaled.evaluate([f_val])[0]
                sv = np.linalg.svd(s_pt, compute_uv=False)
                return float(sv[sv_idx] - 1.0)

            bf_crossings.append(float(brentq(_obj, fa, fb, xtol=1e-6, rtol=1e-12)))
    bf_crossings = np.sort(np.asarray(bf_crossings, dtype=float))
    crossing_rel_err = float(
        np.max(np.abs(ham_crossings - bf_crossings) / np.maximum(bf_crossings, 1.0))
    )
    violations_before = scaled.passivity_violations()

    margin = 1e-3
    enforced, enf_info = scaled.enforce_passivity(freqs_hz, margin=margin)
    sig_dense_after = float(
        np.max(np.linalg.svd(enforced.evaluate(f_dense), compute_uv=False))
    )

    scale_uniform = 1.0 / (enf_info["sigma_peak_before"] * (1.0 + margin))
    uniform_model = RationalModel(
        poles_rad_s=scaled.poles_rad_s.copy(),
        residues=scaled.residues * scale_uniform,
        d=scaled.d * scale_uniform,
        z0_ohm=scaled.z0_ohm,
        fit_info=dict(scaled.fit_info),
    )

    s_scaled_inband = scaled.evaluate(freqs_hz)
    s_enforced_inband = enforced.evaluate(freqs_hz)
    s_uniform_inband = uniform_model.evaluate(freqs_hz)

    diff_pert = s_enforced_inband - s_scaled_inband
    diff_unif = s_uniform_inband - s_scaled_inband
    rms_pert = float(np.sqrt(np.mean(np.abs(diff_pert) ** 2)))
    max_pert = float(np.max(np.abs(diff_pert)))
    rms_unif = float(np.sqrt(np.mean(np.abs(diff_unif) ** 2)))
    max_unif = float(np.max(np.abs(diff_unif)))
    rms_ratio = rms_pert / rms_unif

    # Frequency sweep for passivity plotting (0 to 6 GHz)
    f_plot = np.linspace(0.0, 6.0e9, 241)
    sv_before = np.linalg.svd(scaled.evaluate(f_plot), compute_uv=False)
    sv_after_pert = np.linalg.svd(enforced.evaluate(f_plot), compute_uv=False)
    sv_after_unif = np.linalg.svd(uniform_model.evaluate(f_plot), compute_uv=False)

    ds_pert_plot = enforced.evaluate(f_plot) - scaled.evaluate(f_plot)
    ds_unif_plot = uniform_model.evaluate(f_plot) - scaled.evaluate(f_plot)
    ds_max_pert_f = np.max(np.abs(ds_pert_plot), axis=(1, 2))
    ds_max_unif_f = np.max(np.abs(ds_unif_plot), axis=(1, 2))
    ds_rms_pert_f = np.sqrt(np.mean(np.abs(ds_pert_plot) ** 2, axis=(1, 2)))
    ds_rms_unif_f = np.sqrt(np.mean(np.abs(ds_unif_plot) ** 2, axis=(1, 2)))

    wall_s = float(time.perf_counter() - t0)

    exact_sorted = exact_poles[np.argsort(exact_poles.imag)]
    fit_sorted = fit5.poles_rad_s[np.argsort(fit5.poles_rad_s.imag)]

    results = {
        "meta": {
            "git_sha": _git_sha(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
            "quick": bool(quick),
            "wall_time_s": wall_s,
        },
        "predictions": {
            "V2_ladder_exact_poles": (
                "5-pole relaxed vector fit recovers the 5x5 Kirchhoff state-matrix "
                "eigenvalues to <= 1e-6 relative with max |S_fit - S| <= 1e-8 and "
                "scaled condition number <= 1e8."
            ),
            "V4_holdout_order_selection": (
                "With complex Gaussian noise (sigma=1e-4 per real/imag entry, seeds "
                "31..35), hold-out order selection at tol=3e-4 chooses 5 <= n_poles <= 7 "
                "while n_poles=2 has held-out RMS >= 3e-3."
            ),
            "P2_hamiltonian_crossings": (
                "Imaginary-axis eigenvalues of the real scattering Hamiltonian matrix M "
                "match brute-force brentq singular-value crossings to <= 1e-6 relative."
            ),
            "P3_passivity_enforcement": (
                "Iterative residue perturbation enforces sigma_max(S(j*omega)) <= 1 "
                "across all frequencies with smaller in-band RMS change than uniform "
                "scaling by 1 / (sigma_peak * (1 + margin))."
            ),
        },
        "ladder_fit": {
            "n_poles": 5,
            "freqs_hz": freqs_hz.tolist(),
            "s11_abcd_abs": np.abs(s_abcd[:, 0, 0]).tolist(),
            "s21_abcd_abs": np.abs(s_abcd[:, 1, 0]).tolist(),
            "s11_fit_abs": np.abs(s_fit5[:, 0, 0]).tolist(),
            "s21_fit_abs": np.abs(s_fit5[:, 1, 0]).tolist(),
            "s11_abcd_deg": np.rad2deg(np.angle(s_abcd[:, 0, 0])).tolist(),
            "s21_abcd_deg": np.rad2deg(np.angle(s_abcd[:, 1, 0])).tolist(),
            "s11_fit_deg": np.rad2deg(np.angle(s_fit5[:, 0, 0])).tolist(),
            "s21_fit_deg": np.rad2deg(np.angle(s_fit5[:, 1, 0])).tolist(),
            "exact_poles_rad_s_real": exact_sorted.real.tolist(),
            "exact_poles_rad_s_imag": exact_sorted.imag.tolist(),
            "fitted_poles_rad_s_real": fit_sorted.real.tolist(),
            "fitted_poles_rad_s_imag": fit_sorted.imag.tolist(),
            "pole_rel_err": pole_rel_err,
            "rms_error": float(fit5.fit_info["rms_error"]),
            "max_error": float(fit5.fit_info["max_error"]),
            "cond": float(fit5.fit_info["cond"]),
            "residue_dynamic_range": float(fit5.fit_info["residue_dynamic_range"]),
            "n_iter": int(fit5.fit_info["n_iter"]),
            "state_space_max_diff": ss_max_diff,
            "noiseless_order_scan": noiseless_scan,
            "noisy_order_selection": {
                "noise_std": noise_std,
                "tol": tol,
                "seeds": noisy_runs,
            },
        },
        "passivity": {
            "orig_is_passive": bool(passive_orig),
            "orig_sigma_max_ana_dense": sigma_max_ana,
            "orig_sigma_peak_fit": peak_sigma_orig,
            "scale_alpha": float(alpha),
            "sigma_peak_before": float(enf_info["sigma_peak_before"]),
            "hamiltonian_crossings_hz": ham_crossings.tolist(),
            "bruteforce_crossings_hz": bf_crossings.tolist(),
            "crossing_rel_err": crossing_rel_err,
            "violation_bands_before": [
                {
                    "f_lo_hz": float(v[0]),
                    "f_hi_hz": float(v[1]),
                    "f_peak_hz": float(v[2]),
                    "sigma_peak": float(v[3]),
                }
                for v in violations_before
            ],
            "enforcement": {
                "margin": margin,
                "method": enf_info["method"],
                "n_iter": int(enf_info["n_iter"]),
                "is_passive_after": bool(enforced.is_passive()),
                "sigma_peak_after": float(enf_info["sigma_peak_after"]),
                "sigma_max_dense_after": sig_dense_after,
                "rms_change_perturbation": rms_pert,
                "max_change_perturbation": max_pert,
                "rms_change_uniform_scaling": rms_unif,
                "max_change_uniform_scaling": max_unif,
                "rms_ratio_vs_uniform": rms_ratio,
            },
            "curves": {
                "f_plot_hz": f_plot.tolist(),
                "sigma1_before": sv_before[:, 0].tolist(),
                "sigma2_before": sv_before[:, 1].tolist(),
                "sigma1_after_pert": sv_after_pert[:, 0].tolist(),
                "sigma2_after_pert": sv_after_pert[:, 1].tolist(),
                "sigma1_after_uniform": sv_after_unif[:, 0].tolist(),
                "sigma2_after_uniform": sv_after_unif[:, 1].tolist(),
                "delta_s_max_pert": ds_max_pert_f.tolist(),
                "delta_s_max_uniform": ds_max_unif_f.tolist(),
                "delta_s_rms_pert": ds_rms_pert_f.tolist(),
                "delta_s_rms_uniform": ds_rms_unif_f.tolist(),
            },
        },
    }

    print(
        f"Study ladder_fit: pole_rel_err={pole_rel_err:.3e}, "
        f"max_error={fit5.fit_info['max_error']:.3e}, "
        f"rms_error={fit5.fit_info['rms_error']:.3e}, "
        f"cond={fit5.fit_info['cond']:.3e}, "
        f"state_space_max_diff={ss_max_diff:.3e}"
    )
    for run in noisy_runs:
        print(
            f"Study noisy seed={run['seed']}: selected_n_poles={run['selected_n_poles']}, "
            f"heldout_rms={run['heldout_rms']:.3e}, "
            f"ctrl_n2_rms={run['control_n2_heldout_rms']:.3e}"
        )
    print(
        f"Study passivity: crossings_hz={ham_crossings.tolist()}, "
        f"crossing_rel_err={crossing_rel_err:.3e}, "
        f"method={enf_info['method']}, n_iter={enf_info['n_iter']}, "
        f"sigma_peak_before={enf_info['sigma_peak_before']:.6f}, "
        f"sigma_peak_after={enf_info['sigma_peak_after']:.6f}, "
        f"rms_pert={rms_pert:.3e}, rms_unif={rms_unif:.3e}, "
        f"rms_ratio={rms_ratio:.4f}"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run quick study mode.")
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory (or JSON file path) for study results.",
    )
    args = parser.parse_args()

    results = run_study(quick=args.quick)
    out_path = Path(args.out)

    if out_path.suffix.lower() == ".json":
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        std_file = out_path / "vectorfit_study.json"
        with open(std_file, "w") as fh:
            json.dump(results, fh, indent=2)
        if args.quick:
            quick_file = out_path / "vectorfit_study_quick.json"
            with open(quick_file, "w") as fh:
                json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
