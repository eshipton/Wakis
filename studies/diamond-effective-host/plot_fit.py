"""
Plot effective 1D Lorentz host dispersion fits and diamond Raman susceptibility variants.

Generates publication-style figures in ``--out`` (default ``figures/``):
- ``fig_host_beta2.png`` (and ``.pdf``): top panel comparing fitted discrete and continuous ``beta2`` [fs^2/mm]
  against Melchert et al. (2023) Fig. 1 digitized points and the Richardson-extrapolated mode-solver curve;
  bottom panel showing relative ``beta2`` error with +/-2 % and +/-5 % guides.
- ``fig_raman_diamond.png`` (and ``.pdf``): peak-normalised ``Im H_R(Omega)`` on a logarithmic y-axis versus
  frequency [THz] for both diamond Raman variants, marking the Raman phonon line and pump bandwidth scale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.constants import c, centi, femto, milli, nano, pi, pico, tera  # noqa: E402

STUDY_DIR = Path(__file__).resolve().parent
REPO_ROOT = STUDY_DIR.parents[1]
for _p in (str(STUDY_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diamond_raman import build_raman_materials  # noqa: E402
from fit_host import (  # noqa: E402
    DEFAULT_BAND_HI_NM,
    DEFAULT_BAND_LO_NM,
    SOURCES_PATH,
    TARGETS_DIR,
    load_material_sources,
    load_target,
)

DEFAULT_DPI = 200
DEFAULT_TOP_LAM_MIN_NM = 500.0
DEFAULT_TOP_LAM_MAX_NM = 2600.0
DEFAULT_BOT_LAM_MIN_NM = 600.0
DEFAULT_BOT_LAM_MAX_NM = 1600.0
DEFAULT_GUIDE_1 = 0.02
DEFAULT_GUIDE_2 = 0.05
DEFAULT_Y_PAD_FRAC = 0.15
DEFAULT_BOT_YLIM = 0.25
DEFAULT_RAMAN_F_MIN_THZ = 0.05
DEFAULT_RAMAN_F_MAX_THZ = 80.0
DEFAULT_RAMAN_N_POINTS = 4000
DEFAULT_RAMAN_YMIN = 1.0e-5
DEFAULT_FIG_WIDTH_IN = 12.0
DEFAULT_HOST_FIG_HEIGHT_IN = 6.5
DEFAULT_RAMAN_FIG_HEIGHT_IN = 4.5
DEFAULT_LINEWIDTH_MAIN = 1.8
DEFAULT_LINEWIDTH_THIN = 1.0
DEFAULT_MARKER_SIZE = 4.5
DEFAULT_BAND_ALPHA = 0.15
DEFAULT_TARGET_CURVE_POINTS = 500


def _resolve_json_paths(paths: list[str | Path]) -> list[Path]:
    """Resolve input host JSON paths relative to current working directory or ``STUDY_DIR``."""
    resolved: list[Path] = []
    for p in paths:
        cand = Path(p)
        if cand.exists():
            resolved.append(cand.resolve())
            continue
        cand_study = STUDY_DIR / cand
        if cand_study.exists():
            resolved.append(cand_study.resolve())
            continue
        cand_res = STUDY_DIR / "results" / cand.name
        if cand_res.exists():
            resolved.append(cand_res.resolve())
            continue
        raise FileNotFoundError(f"Host JSON file not found: {p}")
    return resolved


def plot_host_beta2(
    host_records: list[dict],
    out_dir: Path,
    *,
    dpi: int = DEFAULT_DPI,
    top_lam_min_nm: float = DEFAULT_TOP_LAM_MIN_NM,
    top_lam_max_nm: float = DEFAULT_TOP_LAM_MAX_NM,
    bot_lam_min_nm: float = DEFAULT_BOT_LAM_MIN_NM,
    bot_lam_max_nm: float = DEFAULT_BOT_LAM_MAX_NM,
    band_lo_nm: float = DEFAULT_BAND_LO_NM,
    band_hi_nm: float = DEFAULT_BAND_HI_NM,
    guide_1: float = DEFAULT_GUIDE_1,
    guide_2: float = DEFAULT_GUIDE_2,
    y_pad_frac: float = DEFAULT_Y_PAD_FRAC,
    bot_ylim: float = DEFAULT_BOT_YLIM,
    fig_width_in: float = DEFAULT_FIG_WIDTH_IN,
    fig_height_in: float = DEFAULT_HOST_FIG_HEIGHT_IN,
    lw_main: float = DEFAULT_LINEWIDTH_MAIN,
    lw_thin: float = DEFAULT_LINEWIDTH_THIN,
    marker_size: float = DEFAULT_MARKER_SIZE,
    band_alpha: float = DEFAULT_BAND_ALPHA,
    n_target_points: int = DEFAULT_TARGET_CURVE_POINTS,
    sources_path: Path = SOURCES_PATH,
    targets_dir: Path = TARGETS_DIR,
) -> tuple[Path, Path]:
    """
    Create ``fig_host_beta2.png`` and ``fig_host_beta2.pdf`` comparing targets and fitted hosts.

    Parameters
    ----------
    host_records : list of dict
        Loaded host JSON dictionaries from ``fit_host.py``.
    out_dir : Path
        Output directory for the figures.
    dpi : int, optional
        Raster resolution in dots per inch (default: 200).
    top_lam_min_nm, top_lam_max_nm : float, optional
        Wavelength range [nm] for the top ``beta2`` panel.
    bot_lam_min_nm, bot_lam_max_nm : float, optional
        Wavelength range [nm] for the bottom relative-error panel.
    band_lo_nm, band_hi_nm : float, optional
        Fit band edges [nm] for shading.
    guide_1, guide_2 : float, optional
        Horizontal relative-error guide levels [-].
    y_pad_frac : float, optional
        Fractional padding added to the target data ``beta2`` range.
    bot_ylim : float, optional
        Symmetric y-axis limit for the relative-error panel [-].
    fig_width_in, fig_height_in : float, optional
        Figure dimensions [inches].
    lw_main, lw_thin, marker_size, band_alpha : float, optional
        Line widths, marker size, and shading opacity.
    sources_path, targets_dir : Path, optional
        Paths to material sources and targets directory.

    Returns
    -------
    png_path, pdf_path : tuple of Path
        Paths to the written ``.png`` and ``.pdf`` figures.
    """
    ms = load_material_sources(sources_path)
    pump_lam_nm = float(ms["pump_case_A"]["wavelength_nm"])
    zdw_melchert_nm = float(ms["zdw_paper_nm"]["lower"])

    t_mel = load_target(
        "melchert_fig1", sources_path=sources_path, targets_dir=targets_dir
    )
    t_rich = load_target(
        "modesolver_richardson", sources_path=sources_path, targets_dir=targets_dir
    )
    zdw_rich_nm = float(t_rich["reference_zdws_nm"]["zdw_richardson_nm"])

    scale_fs2_mm = femto**2 / milli

    mel_lam_nm = np.asarray(t_mel["wavelength_nm"], dtype=float)
    mel_b2_fs2_mm = np.asarray(t_mel["beta2_s2_per_m"], dtype=float) / scale_fs2_mm

    rich_min_nm, rich_max_nm = t_rich["wavelength_range_nm"]
    rich_lam_nm = np.linspace(
        max(float(top_lam_min_nm), float(rich_min_nm)),
        min(float(top_lam_max_nm), float(rich_max_nm)),
        int(n_target_points),
    )
    rich_w = 2.0 * pi * c / (rich_lam_nm * nano)
    rich_b2_fs2_mm = np.asarray(t_rich["beta2"](rich_w), dtype=float) / scale_fs2_mm

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(float(fig_width_in), float(fig_height_in)),
        gridspec_kw={"height_ratios": [2, 1]},
    )

    ax_top.axvspan(
        float(band_lo_nm),
        float(band_hi_nm),
        color="0.88",
        alpha=float(band_alpha) * 3.0,
        label=f"Fit band ({band_lo_nm:g}-{band_hi_nm:g} nm)",
    )
    ax_bot.axvspan(
        float(band_lo_nm),
        float(band_hi_nm),
        color="0.88",
        alpha=float(band_alpha) * 3.0,
    )

    ax_top.plot(
        mel_lam_nm,
        mel_b2_fs2_mm,
        "o",
        color="black",
        markersize=float(marker_size),
        label="Melchert 2023 Fig. 1 (digitized)",
        zorder=3,
    )
    ax_top.plot(
        rich_lam_nm,
        rich_b2_fs2_mm,
        "-",
        color="0.35",
        linewidth=float(lw_main),
        label="Mode-solver Richardson",
        zorder=3,
    )

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for idx, rec in enumerate(host_records):
        color = color_cycle[idx % len(color_cycle)]
        inp = rec["inputs"] if "inputs" in rec and rec["inputs"] else {}
        t_name = (
            inp["target"] if "target" in inp and inp["target"] else f"host_{idx + 1}"
        )
        f_mode = (
            inp["fit_mode"] if "fit_mode" in inp and inp["fit_mode"] else "discrete"
        )
        dz_val = rec["grid"]["dz_nm"]
        band_rec = rec["band"]
        label_base = (
            f"Fit ({t_name}, {f_mode}, dz={dz_val:g} nm, "
            f"band {band_rec['band_lo_nm']:g}-{band_rec['band_hi_nm']:g} nm)"
        )

        div = rec["divergence"]
        lam_arr = np.asarray(div["lambda_nm"], dtype=float)
        b2_disc = np.asarray(div["fit_beta2_discrete"], dtype=float) / scale_fs2_mm
        b2_cont = np.asarray(div["fit_beta2_continuous"], dtype=float) / scale_fs2_mm
        rel_err = np.asarray(div["rel_error"], dtype=float)

        mask_top = (lam_arr >= float(top_lam_min_nm)) & (
            lam_arr <= float(top_lam_max_nm)
        )
        ax_top.plot(
            lam_arr[mask_top],
            b2_disc[mask_top],
            "-",
            color=color,
            linewidth=float(lw_main),
            label=f"{label_base} discrete",
        )
        ax_top.plot(
            lam_arr[mask_top],
            b2_cont[mask_top],
            "--",
            color=color,
            linewidth=float(lw_thin),
            label=f"{label_base} continuous",
        )

        mask_bot = (lam_arr >= float(bot_lam_min_nm)) & (
            lam_arr <= float(bot_lam_max_nm)
        )
        ax_bot.plot(
            lam_arr[mask_bot],
            rel_err[mask_bot],
            "-",
            color=color,
            linewidth=float(lw_main),
            label=label_base,
        )

    ax_top.axhline(0.0, color="0.5", linewidth=float(lw_thin), linestyle=":")
    ax_top.axvline(
        pump_lam_nm,
        color="tab:red",
        linestyle="-.",
        linewidth=float(lw_thin),
        label=f"Pump ({pump_lam_nm:g} nm)",
    )
    ax_top.axvline(
        zdw_rich_nm,
        color="tab:purple",
        linestyle=":",
        linewidth=float(lw_thin),
        label=f"ZDW-Richardson ({zdw_rich_nm:.1f} nm)",
    )
    ax_top.axvline(
        zdw_melchert_nm,
        color="tab:green",
        linestyle="--",
        linewidth=float(lw_thin),
        label=f"Melchert lower ZDW ({zdw_melchert_nm:g} nm)",
    )

    target_all_b2 = np.concatenate([mel_b2_fs2_mm, rich_b2_fs2_mm])
    y_min_t = float(np.nanmin(target_all_b2))
    y_max_t = float(np.nanmax(target_all_b2))
    y_span = y_max_t - y_min_t
    ax_top.set_xlim(float(top_lam_min_nm), float(top_lam_max_nm))
    ax_top.set_ylim(
        y_min_t - float(y_pad_frac) * y_span, y_max_t + float(y_pad_frac) * y_span
    )
    ax_top.set_xlabel("Wavelength [nm]")
    ax_top.set_ylabel(r"$\beta_2$ [$\mathrm{fs^2/mm}$]")
    ax_top.set_title(
        "Effective 1D Lorentz Host Dispersion Fit vs Diamond Waveguide Targets"
    )
    ax_top.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize="x-small")
    ax_top.grid(True, alpha=float(band_alpha) * 2.0)

    ax_bot.axhline(0.0, color="0.4", linewidth=float(lw_thin))
    for g_val, ls in ((float(guide_1), "--"), (float(guide_2), ":")):
        pct = int(round(g_val / centi))
        ax_bot.axhline(
            g_val,
            color="0.4",
            linestyle=ls,
            linewidth=float(lw_thin),
            label=f"+/-{pct} %",
        )
        ax_bot.axhline(-g_val, color="0.4", linestyle=ls, linewidth=float(lw_thin))

    ax_bot.axvline(
        pump_lam_nm, color="tab:red", linestyle="-.", linewidth=float(lw_thin)
    )
    ax_bot.set_xlim(float(bot_lam_min_nm), float(bot_lam_max_nm))
    ax_bot.set_ylim(-float(bot_ylim), float(bot_ylim))
    ax_bot.set_xlabel("Wavelength [nm]")
    ax_bot.set_ylabel(r"Relative $\beta_2$ error [-]")
    ax_bot.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize="x-small")
    ax_bot.grid(True, alpha=float(band_alpha) * 2.0)

    fig.tight_layout()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_host_beta2.png"
    pdf_path = out_dir / "fig_host_beta2.pdf"
    fig.savefig(png_path, dpi=int(dpi))
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def plot_raman_diamond(
    out_dir: Path,
    *,
    dpi: int = DEFAULT_DPI,
    f_min_thz: float = DEFAULT_RAMAN_F_MIN_THZ,
    f_max_thz: float = DEFAULT_RAMAN_F_MAX_THZ,
    n_points: int = DEFAULT_RAMAN_N_POINTS,
    y_min: float = DEFAULT_RAMAN_YMIN,
    fig_width_in: float = DEFAULT_FIG_WIDTH_IN,
    fig_height_in: float = DEFAULT_RAMAN_FIG_HEIGHT_IN,
    lw_main: float = DEFAULT_LINEWIDTH_MAIN,
    lw_thin: float = DEFAULT_LINEWIDTH_THIN,
    marker_size: float = DEFAULT_MARKER_SIZE,
    band_alpha: float = DEFAULT_BAND_ALPHA,
    n_target_points: int = DEFAULT_TARGET_CURVE_POINTS,
    sources_path: Path = SOURCES_PATH,
) -> tuple[Path, Path]:
    """
    Create ``fig_raman_diamond.png`` and ``fig_raman_diamond.pdf`` for both diamond Raman variants.

    Parameters
    ----------
    out_dir : Path
        Output directory for the figures.
    dpi : int, optional
        Raster resolution in dots per inch (default: 200).
    f_min_thz, f_max_thz : float, optional
        Frequency scan bounds [THz].
    n_points : int, optional
        Number of frequency samples.
    y_min : float, optional
        Lower limit of the logarithmic y-axis [-].
    fig_width_in, fig_height_in : float, optional
        Figure dimensions [inches].
    lw_main, lw_thin, marker_size, band_alpha : float, optional
        Line widths, marker size, and shading opacity.
    sources_path : Path, optional
        Path to ``sources/material_sources.json``.

    Returns
    -------
    png_path, pdf_path : tuple of Path
        Paths to the written ``.png`` and ``.pdf`` figures.
    """
    ms = load_material_sources(sources_path)
    t0_s = float(ms["pump_case_A"]["t0_fs"]) * femto
    inv_t0_thz = (1.0 / (2.0 * pi * t0_s)) / tera

    materials = build_raman_materials(sources_path=sources_path)
    km_mel = materials["melchert"]
    km_ph = materials["phonon_line"]

    f_base_thz = np.linspace(float(f_min_thz), float(f_max_thz), int(n_points))
    f_ph_line_thz = (1.0 / (2.0 * pi * km_ph.tau_1)) / tera
    f_mel_line_thz = (1.0 / (2.0 * pi * km_mel.tau_1)) / tera
    f_thz = np.unique(np.concatenate([f_base_thz, [f_ph_line_thz, f_mel_line_thz]]))
    omega = 2.0 * pi * f_thz * tera

    im_mel = np.abs(np.imag(km_mel.raman_susceptibility(omega)))
    im_ph = np.abs(np.imag(km_ph.raman_susceptibility(omega)))
    im_mel_norm = im_mel / np.max(im_mel)
    im_ph_norm = im_ph / np.max(im_ph)

    fig, ax = plt.subplots(figsize=(float(fig_width_in), float(fig_height_in)))

    ax.axvspan(
        -inv_t0_thz,
        inv_t0_thz,
        color="tab:orange",
        alpha=float(band_alpha),
        label=rf"Pump width scale $\pm 1/(2\pi t_0)$ ($\pm {inv_t0_thz:.1f}$ THz)",
    )

    ax.plot(
        f_thz,
        im_mel_norm,
        "-",
        color="tab:blue",
        linewidth=float(lw_main),
        label=rf"Melchert ($\tau_1={km_mel.tau_1 / femto:.1f}$ fs, $\tau_2={km_mel.tau_2 / femto:.1f}$ fs)",
    )
    ax.plot(
        f_thz,
        im_ph_norm,
        "-",
        color="tab:red",
        linewidth=float(lw_main),
        label=rf"Phonon line ($\tau_1={km_ph.tau_1 / femto:.2f}$ fs, $\tau_2={km_ph.tau_2 / pico:.1f}$ ps)",
    )

    ax.plot(
        [f_ph_line_thz],
        [1.0],
        "o",
        color="black",
        markersize=float(marker_size) * (3.0 / 2.0),
        label=f"Diamond Raman line ({f_ph_line_thz:.2f} THz)",
        zorder=3,
    )
    ax.axvline(f_ph_line_thz, color="black", linestyle=":", linewidth=float(lw_thin))

    ax.set_yscale("log")
    ax.set_xlim(-inv_t0_thz, float(f_max_thz))
    ax.set_ylim(float(y_min), 2.0)
    ax.set_xlabel("Frequency detuning [THz]")
    ax.set_ylabel(r"Normalised $|\mathrm{Im}\,H_R(\Omega)|$ [-]")
    ax.set_title(
        rf"Diamond Raman Susceptibility Variants ($\tau_2 = {km_mel.tau_2 / femto:.1f}$ fs vs "
        rf"$\tau_2 = {km_ph.tau_2 / pico:.1f}$ ps)"
    )
    ax.legend(loc="lower right", fontsize="small")
    ax.grid(True, which="both", alpha=float(band_alpha) * 2.0)

    fig.tight_layout()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig_raman_diamond.png"
    pdf_path = out_dir / "fig_raman_diamond.pdf"
    fig.savefig(png_path, dpi=int(dpi))
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``plot_fit.py``."""
    parser = argparse.ArgumentParser(
        description="Plot effective 1D Lorentz host dispersion fits and diamond Raman response variants."
    )
    parser.add_argument(
        "host_jsons",
        nargs="*",
        help="Host JSON file(s) produced by fit_host.py.",
    )
    parser.add_argument(
        "--host-json",
        "--host-jsons",
        "--in",
        dest="opt_host_jsons",
        nargs="+",
        default=None,
        help="Optional flag form for host JSON file(s).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(STUDY_DIR / "figures"),
        help="Output directory for figures (default: figures/).",
    )
    parser.add_argument(
        "--dpi", type=int, default=DEFAULT_DPI, help="Figure DPI (default: 200)."
    )
    parser.add_argument(
        "--top-lam-min-nm",
        type=float,
        default=DEFAULT_TOP_LAM_MIN_NM,
        help="Top panel min wavelength [nm] (default: 500).",
    )
    parser.add_argument(
        "--top-lam-max-nm",
        type=float,
        default=DEFAULT_TOP_LAM_MAX_NM,
        help="Top panel max wavelength [nm] (default: 2600).",
    )
    parser.add_argument(
        "--bot-lam-min-nm",
        type=float,
        default=DEFAULT_BOT_LAM_MIN_NM,
        help="Bottom panel min wavelength [nm] (default: 600).",
    )
    parser.add_argument(
        "--bot-lam-max-nm",
        type=float,
        default=DEFAULT_BOT_LAM_MAX_NM,
        help="Bottom panel max wavelength [nm] (default: 1600).",
    )
    parser.add_argument(
        "--band-lo-nm",
        type=float,
        default=DEFAULT_BAND_LO_NM,
        help="Fit band lower wavelength [nm] (default: 700).",
    )
    parser.add_argument(
        "--band-hi-nm",
        type=float,
        default=DEFAULT_BAND_HI_NM,
        help="Fit band upper wavelength [nm] (default: 1300).",
    )
    parser.add_argument(
        "--guide-1",
        type=float,
        default=DEFAULT_GUIDE_1,
        help="Inner relative error guide (default: 0.02).",
    )
    parser.add_argument(
        "--guide-2",
        type=float,
        default=DEFAULT_GUIDE_2,
        help="Outer relative error guide (default: 0.05).",
    )
    return parser


def main(argv: list[str] | None = None) -> list[Path]:
    """CLI entry point for ``plot_fit.py``."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_paths: list[str | Path] = []
    if args.host_jsons:
        raw_paths.extend(args.host_jsons)
    if args.opt_host_jsons:
        raw_paths.extend(args.opt_host_jsons)

    if raw_paths:
        json_paths = _resolve_json_paths(raw_paths)
    else:
        cand_dir = STUDY_DIR / "results"
        json_paths = sorted(cand_dir.glob("host_*.json")) if cand_dir.exists() else []
        if not json_paths and Path("results").exists():
            json_paths = sorted(Path("results").glob("host_*.json"))

    host_records = []
    for jp in json_paths:
        with jp.open("r", encoding="utf-8") as fh:
            host_records.append(json.load(fh))

    out_dir = Path(args.out)
    written: list[Path] = []
    png_b2, pdf_b2 = plot_host_beta2(
        host_records,
        out_dir,
        dpi=args.dpi,
        top_lam_min_nm=args.top_lam_min_nm,
        top_lam_max_nm=args.top_lam_max_nm,
        bot_lam_min_nm=args.bot_lam_min_nm,
        bot_lam_max_nm=args.bot_lam_max_nm,
        band_lo_nm=args.band_lo_nm,
        band_hi_nm=args.band_hi_nm,
        guide_1=args.guide_1,
        guide_2=args.guide_2,
    )
    written.extend([png_b2, pdf_b2])

    png_r, pdf_r = plot_raman_diamond(out_dir, dpi=args.dpi)
    written.extend([png_r, pdf_r])
    return written


if __name__ == "__main__":
    main()
