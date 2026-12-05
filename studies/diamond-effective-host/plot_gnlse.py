# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Generate publication-style figures for the diamond waveguide GNLSE study:
- ``figures/fig_gnlse_caseA.png``: spectral (dB, -40..0) and temporal evolution
  vs ``z`` for each ``(dispersion, raman)`` of Case A, with dispersive-wave (DW)
  and soliton self-frequency shift (SSFS) markers.
- ``figures/fig_gnlse_caseB.png``: normalized peak power ``P_peak(z) / P_0`` for
  ``N = 10, 15, 20`` with Melchert's ``z_SC`` markers styled distinctly for
  ``text`` vs ``INFERRED`` evidence classes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_STUDY_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STUDY_DIR.parents[1]
for _p in (str(_STUDY_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gnlse_diamond import DEFAULT_SOURCES_PATH, load_material_sources  # noqa: E402


def _apply_paper_style() -> None:
    """Configure matplotlib rcParams for clean publication-style figures."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "figure.titlesize": 11,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": ":",
            "lines.linewidth": 1.4,
        }
    )


def load_gnlse_runs(
    inputs: list[str | Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Load and merge ``runs`` dictionaries from one or more ``gnlse_*.json`` files.

    Parameters
    ----------
    inputs : list of str or Path, optional
        JSON file paths or directories containing ``gnlse_*.json`` files.
        When None or empty, searches ``results/`` and
        ``studies/diamond-effective-host/results/``.

    Returns
    -------
    dict
        Mapping ``run_id -> run_dict`` across all discovered JSON files.
    """
    candidate_files: list[Path] = []
    if inputs:
        for item in inputs:
            p = Path(item)
            if p.is_dir():
                candidate_files.extend(sorted(p.glob("gnlse_*.json")))
            elif p.is_file():
                candidate_files.append(p)
    else:
        for d in (Path("results"), _STUDY_DIR / "results"):
            if d.is_dir():
                for f in sorted(d.glob("gnlse_*.json")):
                    if f.resolve() not in [c.resolve() for c in candidate_files]:
                        candidate_files.append(f)

    if not candidate_files:
        raise FileNotFoundError(
            "No gnlse_*.json files found. Provide --results <path> or run gnlse_diamond.py first."
        )

    merged_runs: dict[str, dict[str, Any]] = {}
    for fpath in candidate_files:
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        runs_obj = payload.get("runs", {})
        if isinstance(runs_obj, dict):
            for run_id, run_data in runs_obj.items():
                merged_runs[str(run_id)] = run_data
        elif isinstance(runs_obj, list):
            for run_data in runs_obj:
                merged_runs[str(run_data["run_id"])] = run_data
    return merged_runs


def plot_case_a(
    runs: dict[str, dict[str, Any]],
    sources: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = 200,
) -> Path | None:
    """
    Create ``fig_gnlse_caseA.png`` showing spectral and temporal evolution vs ``z``.

    For each ``(dispersion, raman)`` run of Case A, plots:
    1. Spectral evolution in dB (``[-40, 0]`` dB re max) vs detuning
       ``Omega = omega - omega_0`` [rad/fs] and propagation distance ``z`` [mm],
       with DW peak, ``-40 dB`` edges, ZDW, fission distance, and SSFS gated
       centroid trajectory markers.
    2. Temporal intensity evolution ``|A(z, t)|^2 / P_0`` [-] vs delay ``t`` [ps]
       and propagation distance ``z`` [mm].

    Parameters
    ----------
    runs : dict
        Merged dictionary of GNLSE run outputs.
    sources : dict
        Loaded ``material_sources.json`` dictionary.
    out_path : Path
        Destination file path for ``fig_gnlse_caseA.png``.
    dpi : int, optional
        Output image resolution in dots per inch. Default ``200``.

    Returns
    -------
    Path or None
        Path to the saved figure, or None if no Case A runs are present.
    """
    case_a_runs = [r for r in runs.values() if str(r.get("case", "")).upper() == "A"]
    if not case_a_runs:
        return None

    disp_order = {"target": 0, "host": 1, "taylor": 2}
    raman_order = {"none": 0, "melchert": 1, "phonon_line": 2}
    case_a_runs.sort(
        key=lambda r: (
            disp_order.get(str(r.get("dispersion", "")), 99),
            raman_order.get(str(r.get("raman", "")), 99),
            str(r.get("run_id", "")),
        )
    )

    inferred = sources["melchert_inferred"]
    z_ref_mm = float(inferred["caseA_z_mm"])
    dw_ref_range = [float(x) for x in inferred["caseA_dw_peak_Omega_rad_per_fs"]]
    blue_ref = float(inferred["caseA_blue_edge_minus40dB_Omega_rad_per_fs"])
    red_ref = float(inferred["caseA_red_edge_minus40dB_Omega_rad_per_fs"])
    l_fiss_ref_mm = float(inferred["caseA_L_fiss_estimate_mm"])

    n_rows = len(case_a_runs)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(11.0, max(3.2 * n_rows, 3.8)),
        squeeze=False,
        constrained_layout=True,
    )

    spec_vmin_db = -40.0
    spec_vmax_db = 0.0
    last_spec_mesh = None
    last_temp_mesh = None

    for row_idx, run in enumerate(case_a_runs):
        ax_spec = axes[row_idx, 0]
        ax_temp = axes[row_idx, 1]

        disp_label = str(run.get("dispersion", "target"))
        raman_label = str(run.get("raman", "melchert"))
        traces = run["traces"]
        metrics = run["metrics"]

        z_trace_mm = np.asarray(traces["trace_z_mm"], dtype=float)
        omega_trace = np.asarray(traces["trace_Omega_rad_fs"], dtype=float)
        spec_db = np.asarray(traces["trace_spectra_dB"], dtype=float)
        t_trace_ps = np.asarray(traces["trace_t_ps"], dtype=float)
        int_w = np.asarray(traces["trace_intensity_W"], dtype=float)
        P0_W = float(run.get("P0_W", 1.0))

        spec_clipped = np.clip(spec_db, spec_vmin_db, spec_vmax_db)
        last_spec_mesh = ax_spec.pcolormesh(
            omega_trace,
            z_trace_mm,
            spec_clipped,
            vmin=spec_vmin_db,
            vmax=spec_vmax_db,
            cmap="inferno",
            shading="auto",
        )

        # Overlay SSFS gated centroid trajectory for z >= z_fiss
        z_saved_mm = np.asarray(traces["z_saved_mm"], dtype=float)
        omega_c_rad_fs = np.asarray(traces["Omega_c_rad_fs"], dtype=float)
        z_fiss_mm = float(metrics.get("z_fiss_mm", 0.0))
        post_fiss = z_saved_mm >= z_fiss_mm
        if np.any(post_fiss):
            ax_spec.plot(
                omega_c_rad_fs[post_fiss],
                z_saved_mm[post_fiss],
                color="cyan",
                linestyle="-",
                linewidth=1.5,
                label=r"SSFS $\Omega_c(z)$",
            )

        # Fission distance lines
        ax_spec.axhline(
            z_fiss_mm,
            color="white",
            linestyle="--",
            linewidth=1.0,
            label=f"$z_{{\\mathrm{{fiss}}}} = {z_fiss_mm:.2f}$ mm",
        )
        ax_spec.axhline(
            l_fiss_ref_mm,
            color="lime",
            linestyle=":",
            linewidth=1.0,
            label=f"$L_D/N$ est. = {l_fiss_ref_mm:.2f} mm [INFERRED]",
        )

        # DW and -40 dB markers at z = caseA_z_mm
        spec_3mm = metrics.get("caseA_3mm_spectrum")
        if spec_3mm is not None:
            om_zdw = float(spec_3mm["Omega_zdw_rad_fs"])
            dw_sim = float(spec_3mm["dw_peak_Omega_rad_fs"])
            red_sim = float(spec_3mm["red_edge_minus40dB_Omega_rad_fs"])
            blue_sim = float(spec_3mm["blue_edge_minus40dB_Omega_rad_fs"])

            ax_spec.axvline(
                om_zdw,
                color="lightgray",
                linestyle="-.",
                linewidth=0.9,
                label=f"$\\Omega_{{\\mathrm{{ZDW}}}} = {om_zdw:.2f}$ rad/fs",
            )
            ax_spec.plot(
                [dw_sim],
                [z_ref_mm],
                marker="*",
                markersize=9,
                color="cyan",
                markeredgecolor="black",
                linestyle="None",
                label=f"Sim DW peak ({dw_sim:.2f} rad/fs)",
            )
            ax_spec.plot(
                [red_sim, blue_sim],
                [z_ref_mm, z_ref_mm],
                marker="o",
                markersize=5,
                color="cyan",
                markeredgecolor="black",
                linestyle="None",
                label="Sim $-40$ dB edges",
            )

        # Melchert INFERRED markers at z = caseA_z_mm
        ax_spec.plot(
            dw_ref_range,
            [z_ref_mm, z_ref_mm],
            color="yellow",
            linewidth=2.5,
            marker="|",
            markersize=8,
            label=(
                f"Melchert DW [{dw_ref_range[0]:.1f}, {dw_ref_range[1]:.1f}] "
                "rad/fs [INFERRED]"
            ),
        )
        ax_spec.plot(
            [red_ref, blue_ref],
            [z_ref_mm, z_ref_mm],
            marker="D",
            markersize=5,
            markerfacecolor="none",
            markeredgecolor="yellow",
            linestyle="None",
            label=(
                f"Melchert $-40$ dB ({red_ref:.2f}, {blue_ref:.2f}) rad/fs [INFERRED]"
            ),
        )

        ax_spec.set_title(f"Case A ({disp_label}, Raman: {raman_label}) — Spectrum")
        ax_spec.set_xlabel(r"Detuning $\Omega = \omega - \omega_0$ [rad/fs]")
        ax_spec.set_ylabel(r"Propagation distance $z$ [mm]")
        ax_spec.set_xlim(float(omega_trace[0]), float(omega_trace[-1]))
        ax_spec.set_ylim(float(z_trace_mm[0]), float(z_trace_mm[-1]))
        ax_spec.legend(loc="upper right", framealpha=0.75)

        # Temporal intensity panel (normalized to input peak power P0)
        norm_int = np.maximum(int_w / max(P0_W, 1.0e-30), 0.0)
        vmax_t = max(float(np.percentile(norm_int, 99.5)), 1.0)
        last_temp_mesh = ax_temp.pcolormesh(
            t_trace_ps,
            z_trace_mm,
            norm_int,
            vmin=0.0,
            vmax=vmax_t,
            cmap="magma",
            shading="auto",
        )
        ax_temp.axhline(
            z_fiss_mm,
            color="white",
            linestyle="--",
            linewidth=1.0,
            label=f"$z_{{\\mathrm{{fiss}}}} = {z_fiss_mm:.2f}$ mm",
        )
        ax_temp.axhline(
            l_fiss_ref_mm,
            color="lime",
            linestyle=":",
            linewidth=1.0,
            label=f"$L_D/N$ = {l_fiss_ref_mm:.2f} mm [INFERRED]",
        )
        ax_temp.set_title(
            f"Case A ({disp_label}, Raman: {raman_label}) — Temporal Intensity"
        )
        ax_temp.set_xlabel(r"Co-moving delay $t$ [ps]")
        ax_temp.set_ylabel(r"Propagation distance $z$ [mm]")
        ax_temp.set_xlim(float(t_trace_ps[0]), float(t_trace_ps[-1]))
        ax_temp.set_ylim(float(z_trace_mm[0]), float(z_trace_mm[-1]))
        ax_temp.legend(loc="upper right", framealpha=0.75)

    if last_spec_mesh is not None:
        fig.colorbar(
            last_spec_mesh,
            ax=axes[:, 0],
            label="Normalized spectral power [dB re max]",
            shrink=0.85,
        )
    if last_temp_mesh is not None:
        fig.colorbar(
            last_temp_mesh,
            ax=axes[:, 1],
            label=r"Normalized power $|A(z, t)|^2 / P_0$ [-]",
            shrink=0.85,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def plot_case_b(
    runs: dict[str, dict[str, Any]],
    sources: dict[str, Any],
    out_path: Path,
    *,
    dpi: int = 200,
) -> Path | None:
    """
    Create ``fig_gnlse_caseB.png`` showing ``P_peak(z) / P_0`` for ``N = 10, 15, 20``.

    Styles Melchert reference ``z_SC`` markers distinctly according to their
    evidence class:
    - ``text`` (``N = 15``, from ``pump_case_B.result_N15_zSC_mm``): solid vertical
      reference line and filled circle marker.
    - ``INFERRED`` (``N = 10, 20``, decoded from vector plot in ``melchert_inferred``):
      dashed vertical reference line and open diamond marker.

    Parameters
    ----------
    runs : dict
        Merged dictionary of GNLSE run outputs.
    sources : dict
        Loaded ``material_sources.json`` dictionary.
    out_path : Path
        Destination file path for ``fig_gnlse_caseB.png``.
    dpi : int, optional
        Output image resolution in dots per inch. Default ``200``.

    Returns
    -------
    Path or None
        Path to the saved figure, or None if no Case B runs are present.
    """
    case_b_runs = [r for r in runs.values() if str(r.get("case", "")).upper() == "B"]
    if not case_b_runs:
        return None

    case_b_runs.sort(
        key=lambda r: (
            str(r.get("wavelength_tag", "")),
            int(r.get("N_stated", 0)),
            str(r.get("run_id", "")),
        )
    )

    cb_src = sources["pump_case_B"]
    inferred = sources["melchert_inferred"]
    soliton_orders = [int(n) for n in cb_src["soliton_orders"]]
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    color_by_n = {
        n_val: palette[idx % len(palette)] for idx, n_val in enumerate(soliton_orders)
    }

    fig, ax = plt.subplots(figsize=(11.0, 5.5), constrained_layout=True)

    plotted_orders: set[int] = set()
    ref_curve_y: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for run in case_b_runs:
        n_ord = int(run["N_stated"])
        w_tag = str(run.get("wavelength_tag", "arxiv"))
        lam_nm = float(run.get("wavelength_nm", 0.0))
        traces = run["traces"]
        z_mm = np.asarray(traces["z_saved_mm"], dtype=float)
        p_ratio = np.asarray(traces["P_peak_over_P0"], dtype=float)

        if w_tag != "arxiv":
            continue
        raman_var = str(run.get("raman", ""))
        color = color_by_n.get(n_ord, "#333333")
        ls = {"melchert": "-", "phonon_line": "--", "none": ":"}.get(raman_var, "-.")
        label = f"Sim $N = {n_ord}$, Raman {raman_var} ($\\lambda_0 = {lam_nm:.0f}$ nm)"
        ax.plot(z_mm, p_ratio, color=color, linestyle=ls, linewidth=1.0, label=label)
        if n_ord not in ref_curve_y or w_tag == "arxiv":
            ref_curve_y[n_ord] = (z_mm, p_ratio)

        # Mark simulated z_SC and initial compression peak on the curve
        z_sc_sim = float(run["metrics"]["z_SC_mm"])
        pk_sim = float(run["metrics"]["peak_power_ratio"])
        ax.plot(
            [z_sc_sim],
            [pk_sim],
            marker="x",
            markersize=6,
            color=color,
            linestyle="None",
        )
        plotted_orders.add(n_ord)

    # Overlay Melchert reference z_SC markers styled by evidence class (text vs INFERRED)
    for n_ord in sorted(plotted_orders):
        color = color_by_n.get(n_ord, "#333333")
        z_txt_key = f"result_N{n_ord}_zSC_mm"
        inf_key = f"caseB_N{n_ord}"
        z_curve, p_curve = ref_curve_y[n_ord]

        if z_txt_key in cb_src:
            z_ref = float(cb_src[z_txt_key])
            y_at_zref = float(np.interp(z_ref, z_curve, p_curve))
            ax.axvline(
                z_ref,
                color=color,
                linestyle="-",
                linewidth=1.3,
                alpha=0.8,
                label=f"Melchert $N = {n_ord}$ $z_{{\\mathrm{{SC}}}} = {z_ref:.2f}$ mm [text]",
            )
            ax.plot(
                [z_ref],
                [y_at_zref],
                marker="o",
                markersize=7,
                markerfacecolor=color,
                markeredgecolor="black",
                linestyle="None",
                label=f"Melchert $N = {n_ord}$ $z_{{\\mathrm{{SC}}}}$ marker [text]",
            )
        elif inf_key in inferred:
            inf_row = inferred[inf_key]
            z_ref = float(inf_row["z_SC_mm"])
            y_at_zref = float(np.interp(z_ref, z_curve, p_curve))
            ax.axvline(
                z_ref,
                color=color,
                linestyle=":",
                linewidth=1.4,
                alpha=0.85,
                label=(
                    f"Melchert $N = {n_ord}$ $z_{{\\mathrm{{SC}}}} = {z_ref:.2f}$ mm "
                    "[INFERRED]"
                ),
            )
            ax.plot(
                [z_ref],
                [y_at_zref],
                marker="D",
                markersize=6.5,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.6,
                linestyle="None",
                label=f"Melchert $N = {n_ord}$ $z_{{\\mathrm{{SC}}}}$ marker [INFERRED]",
            )

    ax.set_title(
        r"Case B — Soliton Self-Compression Peak Power $P_{\mathrm{peak}}(z) / P_0$"
    )
    ax.set_xlabel(r"Propagation distance $z$ [mm]")
    ax.set_ylabel(r"Normalized peak power $P_{\mathrm{peak}}(z) / P_0$ [-]")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize="x-small")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``plot_gnlse.py``."""
    parser = argparse.ArgumentParser(
        description="Plot Case A and Case B GNLSE results for the diamond study."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Optional path(s) to gnlse_*.json files or results directory.",
    )
    parser.add_argument(
        "--in",
        "--input",
        "--results",
        "--json",
        dest="results_opt",
        action="append",
        default=[],
        help="Path to gnlse_*.json file or directory (default: results/).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="figures/",
        help="Output directory for figures (default: figures/).",
    )
    parser.add_argument(
        "--sources-json",
        type=str,
        default=str(DEFAULT_SOURCES_PATH),
        help="Path to material_sources.json.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Figure resolution in DPI (default: 200).",
    )
    parser.add_argument(
        "--dpi-case-a",
        type=int,
        default=100,
        help="Resolution of the tall 11 x 19.2 in Case A figure in DPI (default: 100, ~1.3 MB PNG).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Path | None]:
    """
    CLI entry point generating ``fig_gnlse_caseA.png`` and ``fig_gnlse_caseB.png``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments.

    Returns
    -------
    dict
        Dictionary mapping ``'caseA'`` and ``'caseB'`` to saved figure paths.
    """
    _apply_paper_style()
    args = parse_args(argv)
    all_inputs = list(args.inputs) + list(args.results_opt)
    runs = load_gnlse_runs(all_inputs if all_inputs else None)
    sources = load_material_sources(args.sources_json)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    path_a = plot_case_a(
        runs, sources, out_dir / "fig_gnlse_caseA.png", dpi=int(args.dpi_case_a)
    )
    path_b = plot_case_b(
        runs, sources, out_dir / "fig_gnlse_caseB.png", dpi=int(args.dpi)
    )
    return {"caseA": path_a, "caseB": path_b}


if __name__ == "__main__":
    main()
