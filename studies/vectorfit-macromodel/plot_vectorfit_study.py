# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Generate publication figures and summary statistics for the vector-fitting and
passivity study:
- `vectorfit_ladder_fit.png` (S-parameter fit, pole map, held-out error vs order)
- `vectorfit_passivity.png` (sigma_max(f) before/after with crossings; honest
  panel: |Delta S|(f) of the enforcement vs uniform scaling)

Usage:
    python studies/vectorfit-macromodel/plot_vectorfit_study.py --results FILE --outdir DIR
    python studies/vectorfit-macromodel/plot_vectorfit_study.py --results FILE --summary
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np

from wakis import figstyle


def _resolve_inputs(args):
    res_arg = args.results or args.in_path or (args.pos[0] if args.pos else None)
    out_arg = args.outdir or args.out or (args.pos[1] if len(args.pos) > 1 else None)
    if res_arg is None and out_arg is not None:
        res_arg = out_arg
    if res_arg is None:
        default_full = Path("out_full/vf/vectorfit_study.json")
        if args.summary and default_full.exists():
            res_arg = default_full
        else:
            raise ValueError(
                "Must provide --results FILE (or directory) and --outdir DIR."
            )

    res_path = Path(res_arg)
    if res_path.is_dir():
        cand_std = res_path / "vectorfit_study.json"
        cand_quick = res_path / "vectorfit_study_quick.json"
        if cand_std.exists():
            json_file = cand_std
        elif cand_quick.exists():
            json_file = cand_quick
        else:
            json_files = sorted(res_path.glob("*vectorfit*.json"))
            if not json_files:
                raise FileNotFoundError(f"No vectorfit JSON found in {res_path}")
            json_file = json_files[0]
        if out_arg is not None:
            out_dir = Path(out_arg)
        elif args.summary:
            out_dir = None
        else:
            out_dir = res_path
    else:
        json_file = res_path
        if out_arg is not None:
            out_dir = Path(out_arg)
        elif args.summary:
            out_dir = None
        else:
            out_dir = res_path.parent

    return json_file, out_dir


def print_summary(data):
    """Print full-study summary numbers from the study results dictionary."""
    meta = data["meta"]
    lf = data["ladder_fit"]
    pas = data["passivity"]
    enf = pas["enforcement"]
    curves = pas["curves"]

    freqs_hz = np.asarray(lf["freqs_hz"], dtype=float)
    f_even = freqs_hz[0::2]
    f_odd = freqs_hz[1::2]
    s11_abcd = np.asarray(lf["s11_abcd_abs"], dtype=float)
    s21_abcd = np.asarray(lf["s21_abcd_abs"], dtype=float)

    print("=== Vector-Fitting & Passivity Study Summary ===")
    print(
        f"meta: git_sha={meta['git_sha']}, quick={meta['quick']}, "
        f"wall_time_s={float(meta['wall_time_s']):.3f} s"
    )
    print(
        f"ladder_fit: n_poles={int(lf['n_poles'])}, n_freqs={freqs_hz.size} "
        f"(even_train={f_even.size}, odd_val={f_odd.size}), "
        f"f_range=[{freqs_hz[0] * 1e-9:.2f}, {freqs_hz[-1] * 1e-9:.2f}] GHz"
    )
    print(
        f"ladder_fit endpoints: |S11|({freqs_hz[0] * 1e-9:.2f} GHz)={s11_abcd[0]:.5f}, "
        f"|S21|({freqs_hz[0] * 1e-9:.2f} GHz)={s21_abcd[0]:.5f}, "
        f"|S11|({freqs_hz[-1] * 1e-9:.2f} GHz)={s11_abcd[-1]:.5f}, "
        f"|S21|({freqs_hz[-1] * 1e-9:.2f} GHz)={s21_abcd[-1]:.5f}"
    )
    print(
        f"ladder_fit metrics: n_iter={int(lf['n_iter'])}, "
        f"pole_rel_err={float(lf['pole_rel_err']):.3e}, "
        f"rms_error={float(lf['rms_error']):.3e}, "
        f"max_error={float(lf['max_error']):.3e}, "
        f"cond={float(lf['cond']):.2f} ({float(lf['cond']):.3e}), "
        f"residue_dynamic_range={float(lf['residue_dynamic_range']):.3f}, "
        f"state_space_max_diff={float(lf['state_space_max_diff']):.3e}"
    )

    ex_re = np.asarray(lf["exact_poles_rad_s_real"], dtype=float)
    ex_im = np.asarray(lf["exact_poles_rad_s_imag"], dtype=float)
    ft_re = np.asarray(lf["fitted_poles_rad_s_real"], dtype=float)
    ft_im = np.asarray(lf["fitted_poles_rad_s_imag"], dtype=float)
    scale_ghz = 2.0 * np.pi * 1e9
    for idx in range(ex_re.size):
        print(
            f"  pole[{idx}] exact=({ex_re[idx]:.6e} + j*{ex_im[idx]:.6e}) rad/s "
            f"[p/(2pi)=({ex_re[idx] / scale_ghz:.6f} + j*{ex_im[idx] / scale_ghz:.6f}) GHz], "
            f"fitted=({ft_re[idx]:.6e} + j*{ft_im[idx]:.6e}) rad/s"
        )

    print("noiseless_order_scan:")
    for row in lf["noiseless_order_scan"]:
        print(
            f"  M={int(row['n_poles']):2d}: fit_rms={float(row['fit_rms']):.3e}, "
            f"heldout_rms={float(row['heldout_rms']):.3e}, "
            f"max_error={float(row['max_error']):.3e}, "
            f"cond={float(row['cond']):.3e}"
        )

    noisy = lf["noisy_order_selection"]
    seeds = noisy["seeds"]
    sel_orders = [int(s["selected_n_poles"]) for s in seeds]
    h_vals = np.array([float(s["heldout_rms"]) for s in seeds], dtype=float)
    f_vals = np.array([float(s["fit_rms"]) for s in seeds], dtype=float)
    c_vals = np.array([float(s["control_n2_heldout_rms"]) for s in seeds], dtype=float)
    print(
        f"noisy_order_selection: noise_std={float(noisy['noise_std']):.1e}, "
        f"tol={float(noisy['tol']):.1e}, n_seeds={len(seeds)}, "
        f"selected_n_poles={sel_orders}"
    )
    for s in seeds:
        print(
            f"  seed={int(s['seed'])}: selected_n_poles={int(s['selected_n_poles'])}, "
            f"fit_rms={float(s['fit_rms']):.3e}, "
            f"heldout_rms={float(s['heldout_rms']):.3e}, "
            f"control_n2_heldout_rms={float(s['control_n2_heldout_rms']):.3e}"
        )
    print(
        f"  noisy summary: heldout_rms min={np.min(h_vals):.3e}, "
        f"max={np.max(h_vals):.3e}, mean={np.mean(h_vals):.3e}; "
        f"fit_rms min={np.min(f_vals):.3e}, max={np.max(f_vals):.3e}, "
        f"mean={np.mean(f_vals):.3e}; "
        f"control_n2_heldout_rms mean={np.mean(c_vals):.3e}"
    )

    ham_hz = np.asarray(pas["hamiltonian_crossings_hz"], dtype=float)
    bf_hz = np.asarray(pas["bruteforce_crossings_hz"], dtype=float)
    print(
        f"passivity assessment: orig_is_passive={pas['orig_is_passive']}, "
        f"orig_sigma_max_ana_dense={float(pas['orig_sigma_max_ana_dense']):.6f}, "
        f"orig_sigma_peak_fit={float(pas['orig_sigma_peak_fit']):.6f}, "
        f"scale_alpha={float(pas['scale_alpha']):.6f}, "
        f"sigma_peak_before={float(pas['sigma_peak_before']):.6f}"
    )
    for idx in range(ham_hz.size):
        print(
            f"  crossing[{idx}]: hamiltonian={ham_hz[idx] * 1e-9:.6f} GHz "
            f"({ham_hz[idx]:.2f} Hz), bruteforce={bf_hz[idx] * 1e-9:.6f} GHz "
            f"({bf_hz[idx]:.2f} Hz)"
        )
    print(f"  crossing_rel_err={float(pas['crossing_rel_err']):.3e}")
    for idx, vb in enumerate(pas["violation_bands_before"]):
        print(
            f"  violation_band[{idx}]: [{float(vb['f_lo_hz']) * 1e-9:.6f}, "
            f"{float(vb['f_hi_hz']) * 1e-9:.6f}] GHz, "
            f"f_peak={float(vb['f_peak_hz']) * 1e-9:.6f} GHz, "
            f"sigma_peak={float(vb['sigma_peak']):.6f}"
        )

    f_plot = np.asarray(curves["f_plot_hz"], dtype=float) * 1e-9
    ds_rms_pert = np.asarray(curves["delta_s_rms_pert"], dtype=float)
    ds_rms_unif = np.asarray(curves["delta_s_rms_uniform"], dtype=float)
    ds_max_pert = np.asarray(curves["delta_s_max_pert"], dtype=float)
    ds_max_unif = np.asarray(curves["delta_s_max_uniform"], dtype=float)
    print(
        f"passivity enforcement: method={enf['method']}, "
        f"margin={float(enf['margin']):.1e}, n_iter={int(enf['n_iter'])}, "
        f"is_passive_after={enf['is_passive_after']}, "
        f"sigma_peak_after={float(enf['sigma_peak_after']):.6f}, "
        f"sigma_max_dense_after={float(enf['sigma_max_dense_after']):.6f}"
    )
    print(
        f"  in-band delta_S: rms_change_perturbation={float(enf['rms_change_perturbation']):.3e} "
        f"({float(enf['rms_change_perturbation']):.6f}), "
        f"max_change_perturbation={float(enf['max_change_perturbation']):.3e} "
        f"({float(enf['max_change_perturbation']):.6f}), "
        f"rms_change_uniform_scaling={float(enf['rms_change_uniform_scaling']):.3e} "
        f"({float(enf['rms_change_uniform_scaling']):.6f}), "
        f"max_change_uniform_scaling={float(enf['max_change_uniform_scaling']):.3e} "
        f"({float(enf['max_change_uniform_scaling']):.6f}), "
        f"rms_ratio_vs_uniform={float(enf['rms_ratio_vs_uniform']):.4f} "
        f"({float(enf['rms_ratio_vs_uniform']) * 100.0:.2f}%)"
    )
    print(
        f"  curve endpoints: at {f_plot[0]:.2f} GHz -> "
        f"rms_pert={ds_rms_pert[0]:.3e}, max_pert={ds_max_pert[0]:.3e}, "
        f"rms_unif={ds_rms_unif[0]:.3e}, max_unif={ds_max_unif[0]:.3e}; "
        f"at {f_plot[-1]:.2f} GHz -> "
        f"rms_pert={ds_rms_pert[-1]:.3e}, max_pert={ds_max_pert[-1]:.3e}, "
        f"rms_unif={ds_rms_unif[-1]:.3e}, max_unif={ds_max_unif[-1]:.3e}"
    )


def plot_ladder_fit(data, out_dir):
    lf = data["ladder_fit"]
    n_poles = int(lf["n_poles"])
    f_ghz = np.asarray(lf["freqs_hz"], dtype=float) * 1e-9

    fig, axes = figstyle.new_figure(width_in=7.0, height_in=3.8, ncols=3)

    # (a) S-parameter fit
    ax = axes[0]
    s11_data = np.asarray(lf["s11_abcd_abs"], dtype=float)
    s21_data = np.asarray(lf["s21_abcd_abs"], dtype=float)
    s11_fit = np.asarray(lf["s11_fit_abs"], dtype=float)
    s21_fit = np.asarray(lf["s21_fit_abs"], dtype=float)

    ax.plot(
        f_ghz,
        s11_fit,
        color=figstyle.PALETTE[0],
        ls="-",
        lw=1.8,
        marker="none",
        label=f"$|S_{{11}}|$ VF ($M={n_poles}$)",
    )
    ax.plot(
        f_ghz[::8],
        s11_data[::8],
        color=figstyle.PALETTE[0],
        ls="none",
        marker="o",
        ms=4.2,
        mfc="none",
        label="$|S_{11}|$ ABCD",
    )
    ax.plot(
        f_ghz,
        s21_fit,
        color=figstyle.PALETTE[1],
        ls="--",
        lw=1.8,
        marker="none",
        label=f"$|S_{{21}}|$ VF ($M={n_poles}$)",
    )
    ax.plot(
        f_ghz[::8],
        s21_data[::8],
        color=figstyle.PALETTE[1],
        ls="none",
        marker="s",
        ms=4.2,
        mfc="none",
        label="$|S_{21}|$ ABCD",
    )
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("$|S_{ij}|$ [1]")
    ax.set_title("Data vs. fit", pad=10)
    figstyle.panel_label(ax, "(a)", x=-0.22, y=1.18)
    figstyle.spectrum_grid(ax)
    figstyle.place_legend_below(ax, ncol=1, y_offset=-0.32, fontsize=8.5)

    # (b) Pole map in s / (2*pi) [GHz]
    ax = axes[1]
    ex_re = np.asarray(lf["exact_poles_rad_s_real"], dtype=float) / (2.0 * np.pi * 1e9)
    ex_im = np.asarray(lf["exact_poles_rad_s_imag"], dtype=float) / (2.0 * np.pi * 1e9)
    ft_re = np.asarray(lf["fitted_poles_rad_s_real"], dtype=float) / (2.0 * np.pi * 1e9)
    ft_im = np.asarray(lf["fitted_poles_rad_s_imag"], dtype=float) / (2.0 * np.pi * 1e9)

    ax.plot(
        ex_re,
        ex_im,
        ls="none",
        marker="o",
        ms=6.5,
        mfc="none",
        mec=figstyle.PALETTE[7],
        mew=1.4,
        label=f"Kirchhoff ${n_poles}\\times {n_poles}$",
    )
    ax.plot(
        ft_re,
        ft_im,
        ls="none",
        marker="x",
        ms=6.0,
        color=figstyle.PALETTE[1],
        mew=1.6,
        label="Vector fit",
    )
    ax.axvline(0.0, color="#64748b", ls=":", lw=0.9)
    ax.set_xlim(min(float(np.min(ex_re)), -2.0) * 1.06, 0.15)
    ax.set_xlabel("$\\mathrm{Re}(p)/(2\\pi)$ [GHz]")
    ax.set_ylabel("$\\mathrm{Im}(p)/(2\\pi)$ [GHz]")
    ax.set_title("Pole map", pad=10)
    figstyle.panel_label(ax, "(b)", x=-0.22, y=1.18)
    figstyle.spectrum_grid(ax)
    figstyle.place_legend_below(ax, ncol=1, y_offset=-0.32, fontsize=8.5)

    # (c) Held-out RMS error vs order
    ax = axes[2]
    nl_scan = lf["noiseless_order_scan"]
    orders_nl = np.array([row["n_poles"] for row in nl_scan], dtype=int)
    heldout_nl = np.maximum(
        np.array([row["heldout_rms"] for row in nl_scan], dtype=float), 1e-16
    )

    seeds = lf["noisy_order_selection"]["seeds"]
    tol = float(lf["noisy_order_selection"]["tol"])
    orders_ny = np.array([row["n_poles"] for row in seeds[0]["scan"]], dtype=int)
    ny_matrix = np.array(
        [[row["heldout_rms"] for row in s_run["scan"]] for s_run in seeds],
        dtype=float,
    )
    ny_mean = np.mean(ny_matrix, axis=0)
    ny_min = np.min(ny_matrix, axis=0)
    ny_max = np.max(ny_matrix, axis=0)

    ax.semilogy(
        orders_nl,
        heldout_nl,
        color=figstyle.PALETTE[0],
        ls="-",
        marker="o",
        ms=4.2,
        label="Noiseless held-out",
    )
    ax.fill_between(
        orders_ny,
        ny_min,
        ny_max,
        color=figstyle.PALETTE[2],
        alpha=0.22,
    )
    ax.semilogy(
        orders_ny,
        ny_mean,
        color=figstyle.PALETTE[2],
        ls="--",
        marker="s",
        ms=4.2,
        label=f"Noisy ({len(seeds)} seeds)",
    )
    ax.axhline(
        tol,
        color=figstyle.PALETTE[1],
        ls=":",
        lw=1.2,
        label=f"Tol = {tol:.0e}",
    )
    ax.set_ylim(3e-16, 2.0)
    ax.set_xlabel("Order $M$ [poles]")
    ax.set_ylabel("Held-out RMS [1]")
    ax.set_title("Hold-out scan", pad=10)
    figstyle.panel_label(ax, "(c)", x=-0.26, y=1.18)
    figstyle.spectrum_grid(ax)
    figstyle.place_legend_below(ax, ncol=1, y_offset=-0.32, fontsize=8.5)

    figstyle.save(
        fig,
        Path(out_dir) / "vectorfit_ladder_fit.png",
        close=True,
        auto_legend_below=False,
    )


def plot_passivity(data, out_dir):
    pas = data["passivity"]
    curves = pas["curves"]
    enf = pas["enforcement"]
    f_ghz = np.asarray(curves["f_plot_hz"], dtype=float) * 1e-9
    peak_before = float(pas["sigma_peak_before"])

    fig, axes = figstyle.new_figure(width_in=7.0, height_in=3.8, ncols=2)

    # (a) Singular values before/after with Hamiltonian crossings
    ax = axes[0]
    s1_bef = np.asarray(curves["sigma1_before"], dtype=float)
    s1_pert = np.asarray(curves["sigma1_after_pert"], dtype=float)
    s1_unif = np.asarray(curves["sigma1_after_uniform"], dtype=float)

    ax.plot(
        f_ghz,
        s1_bef,
        color=figstyle.PALETTE[1],
        ls="-",
        lw=1.9,
        marker="none",
        label=f"$\\sigma_{{\\max}}$ before (peak {peak_before:.2f})",
    )
    ax.plot(
        f_ghz,
        s1_pert,
        color=figstyle.PALETTE[0],
        ls="--",
        lw=1.9,
        marker="none",
        label="$\\sigma_{\\max}$ residue pert.",
    )
    ax.plot(
        f_ghz,
        s1_unif,
        color=figstyle.PALETTE[2],
        ls="-.",
        lw=1.7,
        marker="none",
        label="$\\sigma_{\\max}$ uniform scaling",
    )
    ax.axhline(
        1.0,
        color=figstyle.INK,
        ls=":",
        lw=1.0,
        label="Passivity limit $\\sigma = 1$",
    )

    crossings_ghz = np.asarray(pas["hamiltonian_crossings_hz"], dtype=float) * 1e-9
    for idx, fc in enumerate(crossings_ghz):
        ax.axvline(
            fc,
            color=figstyle.PALETTE[4],
            ls=":",
            lw=1.2,
            label="Hamiltonian crossing" if idx == 0 else None,
        )

    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("$\\sigma_{\\max}(S)$ [1]")
    ax.set_title("Passivity & crossings", pad=10)
    figstyle.panel_label(ax, "(a)", x=-0.18, y=1.16)
    figstyle.spectrum_grid(ax)
    figstyle.place_legend_below(ax, ncol=1, y_offset=-0.34, fontsize=8.5)

    # (b) Honest panel: |Delta S|(f) of residue perturbation vs uniform scaling
    ax = axes[1]
    ds_rms_pert = np.asarray(curves["delta_s_rms_pert"], dtype=float)
    ds_rms_unif = np.asarray(curves["delta_s_rms_uniform"], dtype=float)
    ds_max_pert = np.asarray(curves["delta_s_max_pert"], dtype=float)
    ds_max_unif = np.asarray(curves["delta_s_max_uniform"], dtype=float)

    ratio = float(enf["rms_ratio_vs_uniform"])
    ax.plot(
        f_ghz,
        ds_rms_pert,
        color=figstyle.PALETTE[0],
        ls="-",
        lw=1.9,
        marker="none",
        label=f"Residue pert. RMS ({ratio:.2f}$\\times$ base)",
    )
    ax.plot(
        f_ghz,
        ds_rms_unif,
        color=figstyle.PALETTE[2],
        ls="--",
        lw=1.9,
        marker="none",
        label="Uniform scaling RMS",
    )
    ax.plot(
        f_ghz,
        ds_max_pert,
        color=figstyle.PALETTE[0],
        ls=":",
        lw=1.3,
        marker="none",
        label="Residue pert. $\\mathrm{max}_{i,j}\\,|\\Delta S_{ij}|$",
    )
    ax.plot(
        f_ghz,
        ds_max_unif,
        color=figstyle.PALETTE[2],
        ls="-.",
        lw=1.3,
        marker="none",
        label="Uniform scaling $\\mathrm{max}_{i,j}\\,|\\Delta S_{ij}|$",
    )
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("$|\\Delta S(f)|$ [1]")
    ax.set_title("Perturbation $|\\Delta S(f)|$", pad=10)
    figstyle.panel_label(ax, "(b)", x=-0.18, y=1.16)
    figstyle.spectrum_grid(ax)
    figstyle.place_legend_below(ax, ncol=1, y_offset=-0.34, fontsize=8.5)

    figstyle.save(
        fig,
        Path(out_dir) / "vectorfit_passivity.png",
        close=True,
        auto_legend_below=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", help="Path to vectorfit study JSON file or dir.")
    parser.add_argument("--in", dest="in_path", help="Alias for --results.")
    parser.add_argument("--indir", dest="in_path", help="Alias for --results.")
    parser.add_argument("--outdir", help="Output directory for PNG figures.")
    parser.add_argument("--out", help="Alias for --outdir.")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print quantitative summary from the study JSON.",
    )
    parser.add_argument("pos", nargs="*", help="Optional positional [results, outdir].")
    args = parser.parse_args()

    json_file, out_dir = _resolve_inputs(args)
    with open(json_file) as fh:
        data = json.load(fh)

    if args.summary:
        print_summary(data)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with figstyle.apply_style():
            plot_ladder_fit(data, out_dir)
            plot_passivity(data, out_dir)


if __name__ == "__main__":
    main()
