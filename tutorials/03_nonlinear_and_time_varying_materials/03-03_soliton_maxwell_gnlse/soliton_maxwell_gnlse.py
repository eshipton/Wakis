# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

# %% [markdown]
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eshipton/Wakis/blob/main/tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/soliton_maxwell_gnlse.ipynb)
#
# # Tutorial 3.3 · Raman solitons in diamond: full Maxwell against the GNLSE (after Melchert et al. 2023)
#
# ---
#
# ### Abstract
#
# **Melchert et al. (2023) [1] model soliton compression, fission and the Raman self-frequency shift (SSFS) in a silica-clad diamond strip waveguide with the generalized nonlinear Schrödinger equation (GNLSE), an envelope equation for forward propagation. This tutorial replicates their case A (pump $1035\;\mathrm{nm}$, $t_0 = 20\;\mathrm{fs}$, soliton order $N = 7$) with a full, sub-cycle Maxwell solver (`wakis.SolverFIT3D` with `wakis.nonlinear.KerrMaterial`) in a 1D effective diamond medium. The medium is a causal, lossless Lorentz host whose poles are fitted on the *discrete* FIT dispersion relation, so the grid itself carries the waveguide's $\beta_2(\lambda)$ within $5\;\%$ from $890$ to $1195\;\mathrm{nm}$. Maxwell and four reductions — the GNLSE with the textbook shock term, the GNLSE with the derived 1D Maxwell shock factor, a field-resolved forward model (FME) and the same model with the locked backward-projected field (BFME) — are run from the same initial condition and reduced by the same code. All five agree on the fission distance ($0.365\;\mathrm{mm}$) and the dispersive wave ($\approx 417\;\mathrm{nm}$). The soliton centre at $2.76\;\mathrm{mm}$ is $1414\;\mathrm{nm}$ in Maxwell and $1441\;\mathrm{nm}$ in the Maxwell-consistent GNLSE; a model ladder splits this $27\;\mathrm{nm}$ gap into an envelope term, a negligible backward-field term, forward third-harmonic generation and a $4\;\mathrm{nm}$ residual. A controlled host at $T_0 = 15$–$60\;\mathrm{fs}$ dissects the same mechanisms one at a time, and exact lattice references show that the FIT Kerr/Raman update itself carries no bias.**
#
# ### Learning goals
#
# By the end of this tutorial you will be able to:
#
# 1. **Summarize** the GNLSE model and parameters of Melchert et al. (2023) [1, 7] for soliton fission and Raman self-frequency shift in a diamond strip waveguide [1, 2, 5].
# 2. **Build** a 1D effective host for a waveguide by fitting lossless Lorentz poles on the discrete FIT dispersion relation, and **state** its validity band and why no lossless Lorentz host can match a waveguide $\beta_2(\lambda)$ everywhere.
# 3. **Map** full Maxwell on a $z$-periodic ring of length $L$ onto the GNLSE on a periodic time window $T_w = L/v_g$, and place each probe record at its true distance $(p + 5/6)L$.
# 4. **Derive** the cycle average of the sub-cycle Kerr + Raman polarization ($2/3$ Raman weight, $f_{R,\mathrm{Maxwell}} = 3f_{\mathrm{env}}/(2 + f_{\mathrm{env}})$) and the 1D Maxwell self-steepening factor $2 - n_g/n_0$.
# 5. **Compare** Maxwell with the GNLSE, FME and BFME on fission, the dispersive wave and the SSFS of diamond case A, and **read** a model ladder as an error budget — including when two opposite errors cancel.
# 6. **Explain** why every forward model under-states the Kerr effect by $\Delta n/(2n_0)$, how the locked backward-projected field closes that gap, and how exact lattice Green functions prove that the FIT update itself is unbiased.
# 7. **Estimate** the $T_0^3$ cost of sub-cycle Maxwell soliton runs.
#
# **Prerequisites:** [Chapter 1 · Fields on a Grid](../../01_fields_on_a_grid/README.md) (Yee/FIT staggering, the Courant limit, periodic boundaries) and [Chapter 2 · Materials](../../02_materials/README.md), in particular [Tutorial 2.1 · Where dispersion comes from](../../02_materials/02-01_dispersion_physics/dispersion_physics.ipynb) (Lorentz poles and $n(\omega)$; the group index $n_g$ and $\beta_2$ are defined in Section 1 below). No background from Chapter 6 (guided waves) or Chapter 7 (periodic structures) is needed.
#
# ### Contents
#
# 1. [The Paper in One Page: Melchert et al. (2023)](#1.-The-Paper-in-One-Page:-Melchert-et-al.-(2023))
# 2. [Simulation Setup: Periodic Box and a Diamond Host on the Grid](#2.-Simulation-Setup:-Periodic-Box-and-a-Diamond-Host-on-the-Grid)
# 3. [Diamond Case A: Full Maxwell against Four Reductions](#3.-Diamond-Case-A:-Full-Maxwell-against-Four-Reductions)
# 4. [Why the Models Agree: Cycle Average and Self-Steepening](#4.-Why-the-Models-Agree:-Cycle-Average-and-Self-Steepening)
# 5. [Dissecting the Residual in a Controlled Host](#5.-Dissecting-the-Residual-in-a-Controlled-Host)
# 6. [Closing the Residual: Exact Lattice and the Locked Backward Field](#6.-Closing-the-Residual:-Exact-Lattice-and-the-Locked-Backward-Field)
# 7. [Performance Notes and $T_0^3$ Cost Scaling](#7.-Performance-Notes-and-$T_0^3$-Cost-Scaling)
# 8. [Limits & Failure Modes](#8.-Limits-&-Failure-Modes)
# 9. [Verified References](#9.-Verified-References)
#
# > [!NOTE]
# > **No simulation runs inside this notebook.** `python soliton_maxwell_gnlse.py --plot` (the default) runs `make_figures.py` and prints every table from the committed files in `data/`. The data came from Cloud Batch:
# > - **Diamond (Sections 2–3, 6.4):** `studies/diamond-effective-host/` — `fit_host.py` (host fit), `run_diamond_maxwell.py` via `production_maxwell.sh` (8 Maxwell runs, Batch `dh-mxprod`), `prod_refs.py` (GNLSE/FME/BFME references, Batch `dh-mxrefs`) and `analyze_prod.py` (`data/diamond/prod_comparison_metrics.json`). The raw traces ($\approx 130\;\mathrm{MB}$) stay on Cloud Storage; `extract_diamond_data.py` reduces them to `data/diamond/prod_reduced.npz` (the command is in its docstring).
# > - **Controlled host (Sections 5–6):** `studies/nonlinear-periodic-soliton/run_periodic_soliton.py` with `--box-t0-multiple 23 --dx-transverse-nm 1000 --nx-transverse 1 --nl-ex-edges-only --energy-gate-tol 3e-3`, the drivers in `studies/nonlinear-periodic-soliton/mapping_check/` (`mapping_check.py`, `seeded_check.py`, `launch_check.py`, `kerr_check.py`, `gnl_launch_check.py`, `fwd_field_check.py`, `lattice_kerr_check.py`), and `run_evolution.py` in this folder for the evolution maps.
# > - **Data layout:** files the studies already commit are copied into `data/` from `data/links.json` at start-up; the evolution maps, equivalence runs and batch summaries are committed in slim form (only what the figures read). `tutorial_data.py` documents both and fetches the full originals from Cloud Storage (`python tutorial_data.py fetch --dest FULL`).

# %%
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="IProgress not found")

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    import subprocess

    subprocess.run("apt-get -qq install -y xvfb > /dev/null", shell=True, check=False)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "wakis @ git+https://github.com/eshipton/Wakis.git@main",
        ],
        check=True,
    )

import matplotlib
import numpy as np

if not hasattr(sys, "ps1") and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

try:
    from IPython.display import Image, Markdown, display
except ImportError:

    def display(*_args, **_kwargs):
        """No-op outside a notebook."""

    def Image(*_args, **_kwargs):
        """Placeholder outside a notebook."""

    def Markdown(*_args, **_kwargs):
        """Placeholder outside a notebook."""


HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

DATA_DIR = HERE / "data"
FIG_DIR = HERE / "figures"

if (HERE / "tutorial_data.py").exists():
    # Files shared with the studies are committed once, under studies/; copy them into data/.
    from tutorial_data import link_study_data

    link_study_data(DATA_DIR)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Tutorial 3.3 (`--plot` is enabled by default)."""
    ap = argparse.ArgumentParser(
        description=(
            "Tutorial 3.3: Raman solitons in full Maxwell and in the GNLSE "
            "(after Melchert et al. 2023)"
        )
    )
    ap.add_argument(
        "--plot",
        action="store_true",
        default=True,
        help="Regenerate figures via make_figures.py if present and print result tables (default).",
    )
    ap.add_argument(
        "--no-plot",
        dest="plot",
        action="store_false",
        help="Skip running make_figures.py and only print result tables from data/.",
    )
    if argv is None:
        env_args = os.environ.get("WAKIS_TUTORIAL_ARGS")
        argv = shlex.split(env_args) if env_args else sys.argv[1:]
    args, _ = ap.parse_known_args(argv)
    return args


def maybe_run_make_figures(run_plot: bool = True) -> None:
    """Run `make_figures.py` if present in `HERE` when `run_plot` is True."""
    if not run_plot:
        return
    mk_path = HERE / "make_figures.py"
    if not mk_path.exists():
        print(
            f"SKIP: {mk_path.name} not present in checkout; reading committed data/ directly."
        )
        return
    spec = importlib.util.spec_from_file_location("make_figures", mk_path)
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "main"):
            mod.main([])


def show_figure(fig_name: str, width: int = 960, max_px: int = 1440) -> None:
    """Display `FIG_DIR / fig_name` with `display(Image(...))` if it exists, else print SKIP.

    The notebook embeds a display copy (at most `max_px` pixels wide, 256-colour palette) to keep the
    .ipynb small; the committed PNG in `figures/` keeps its full resolution.
    """
    path = FIG_DIR / fig_name
    if path.exists():
        data = path.read_bytes()
        try:
            import io

            from PIL import Image as PILImage

            with PILImage.open(path) as im:
                small = im.convert("RGB")
                if small.width > max_px:
                    new_size = (max_px, round(small.height * max_px / small.width))
                    small = small.resize(new_size, PILImage.LANCZOS)
                small = small.quantize(
                    256, method=PILImage.Quantize.MEDIANCUT, dither=PILImage.Dither.NONE
                )
                buf = io.BytesIO()
                small.save(buf, format="PNG", optimize=True)
                data = buf.getvalue()
        except ImportError:
            pass
        display(Image(data=data, format="png", width=width))
        print(f"FIG: displayed figures/{fig_name}")
    else:
        print(f"SKIP: figures/{fig_name} not found")


def show_markdown_file(md_name: str) -> None:
    """Display `FIG_DIR / md_name` as Markdown if it exists, else print SKIP."""
    path = FIG_DIR / md_name
    if path.exists():
        text = path.read_text(encoding="utf-8")
        display(Markdown(text))
        print(text)
    else:
        print(f"SKIP: figures/{md_name} not found")


def load_json(rel_path: str) -> dict:
    """Load a JSON file from `DATA_DIR / rel_path`."""
    return json.loads((DATA_DIR / rel_path).read_text(encoding="utf-8"))


def load_derived_numbers() -> dict | None:
    """Load `FIG_DIR / 'derived_numbers.json'` if generated by `make_figures.py`."""
    p = FIG_DIR / "derived_numbers.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def least_squares_s(y: np.ndarray | list[float], x: np.ndarray | list[float]) -> float:
    """Compute through-origin least-squares scale `s = sum(x * y) / sum(x^2)`."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    return float(np.sum(xa * ya) / np.sum(xa * xa))


_CLI_ARGS = parse_args()
if __name__ == "__main__":
    maybe_run_make_figures(run_plot=_CLI_ARGS.plot)

# %% [markdown]
# ---
#
# ## 1. The Paper in One Page: Melchert et al. (2023)
#
# Melchert et al. (2023) [1] investigate ultrashort soliton self-compression, fission, and supercontinuum generation in a $\mathrm{SiO_2}$-embedded single-crystal diamond strip waveguide of height $H = 950\;\mathrm{nm}$ and width $W = 875\;\mathrm{nm}$ [1, 2] (`data/diamond_wg_summary.json` `geometry_um`). Using `GNLStools` [7], they integrate the unidirectional Generalized Nonlinear Schrödinger Equation (GNLSE) for the complex pulse envelope $A(z, T)$ [$\mathrm{W^{1/2}}$] in the co-moving frame $T = t - \beta_1 z$ [1, 6, 7]:
#
# $$
# \boxed{\partial_z A(z, T) = i \sum_{m \ge 2} \frac{\beta_m}{m!} \left(i \partial_T\right)^m A(z, T) + i \gamma \left(1 + \frac{i}{\omega_0}\partial_T\right)\!\left[ A(z, T) \int_{-\infty}^{\infty} R(T') |A(z, T - T')|^2\,dT' \right],}
# $$
#
# with linear loss omitted in the main simulation runs, propagation constant Taylor coefficients $\beta_m = d^m\beta/d\omega^m|_{\omega_0}$ of $\beta(\omega) = \omega n(\omega)/c$ (inverse group velocity $\beta_1 = n_g / c = v_g^{-1}$, with group index $n_g = n + \omega\, dn/d\omega$, and group-velocity dispersion $\beta_2 = d\beta_1/d\omega$), optical self-steepening operator $(1 + i\omega_0^{-1}\partial_T)$, and normalized Kerr + single-Lorentzian Blow–Wood Raman response function [1, 3, 4, 6]:
#
# $$
# R(T) = (1 - f_R)\delta(T) + f_R h_R(T), \qquad h_R(T) = \Theta(T)\,\frac{\tau_1^2 + \tau_2^2}{\tau_1 \tau_2^2}\,e^{-T/\tau_2}\sin\!\left(\frac{T}{\tau_1}\right), \qquad \int_0^\infty h_R(T)\,dT = 1.
# $$
#
# For an input hyperbolic-secant pulse $A(0, T) = \sqrt{P_0}\,\mathrm{sech}(T / t_0)$ launched in anomalous group-velocity dispersion ($\beta_2 < 0$), the interplay between the dispersion length $L_D$ and the nonlinear length $L_{\mathrm{NL}}$ defines the soliton order $N$ [1, 6]:
#
# $$
# L_D = \frac{t_0^2}{|\beta_2|}, \qquad L_{\mathrm{NL}} = \frac{1}{\gamma P_0}, \qquad N^2 = \frac{L_D}{L_{\mathrm{NL}}} = \frac{\gamma P_0 t_0^2}{|\beta_2|}.
# $$
#
# The audited parameters from `data/melchert2023_parameters.json` (`scalars`) and `data/diamond_wg_summary.json` (`geometry_um`) are:
#
# - **Waveguide geometry & anomalous-GVD window:** diamond strip of height $H = 950\;\mathrm{nm}$ and width $W = 875\;\mathrm{nm}$ embedded in silica, exhibiting anomalous dispersion ($\beta_2 < 0$) between zero-dispersion wavelengths (ZDWs) at $843\;\mathrm{nm}$ and $2340\;\mathrm{nm}$.
# - **Nonlinear & diamond Raman parameters:** nonlinear waveguide parameter $\gamma = 9.6\;\mathrm{W^{-1}\,m^{-1}}$; diamond Raman fraction $f_R = 0.20$, vibrational period parameter $\tau_1 = 4.0\;\mathrm{fs}$, and damping time $\tau_2 = 5.7\;\mathrm{fs}$ [1, 5].
# - **Case A (near-ZDW supercontinuum generation; replicated in this tutorial):** pump wavelength $\lambda_0 = 1035\;\mathrm{nm}$, pulse duration $t_0 = 20\;\mathrm{fs}$, soliton order $N = 7$.
# - **Case B (anomalous-GVD soliton fission & Raman self-frequency shift):** pump wavelength $\lambda_0 = 1540\;\mathrm{nm}$ (arXiv v1; the journal says $1550\;\mathrm{nm}$), pulse duration $t_0 = 0.3\;\mathrm{ps}$, group-velocity dispersion $\beta_2 = -0.59\;\mathrm{ps^2/m}$, and soliton orders $N = 10, 15, 20$.
#
# The code cell below reads `data/melchert2023_parameters.json` and `data/diamond_wg_summary.json` and prints the complete audited parameter table.

# %%
melchert_params = load_json("melchert2023_parameters.json")
diamond_summary = load_json("diamond_wg_summary.json")
m_scalars = melchert_params["scalars"]
geom_um = diamond_summary["geometry_um"]

print("=== Audited Parameters of Melchert et al. (2023) ===")
print(
    f"  Waveguide cross-section : H = {geom_um['H'] * 1e3:.0f} nm, W = {geom_um['W'] * 1e3:.0f} nm "
    f"({diamond_summary['polarization']})"
)
print(
    f"  Paper ZDWs              : ZDW1 = {m_scalars['zdw1_nm']['value']:.0f} nm, "
    f"ZDW2 = {m_scalars['zdw2_nm']['value']:.0f} nm"
)
print(
    f"  Nonlinear coefficient   : gamma = {m_scalars['gamma_w_per_m']['value']:.1f} W^-1 m^-1"
)
print(
    f"  Diamond Raman response  : f_R = {m_scalars['f_R_diamond']['value']:.2f}, "
    f"tau_1 = {m_scalars['tau1_fs_diamond']['value']:.1f} fs, "
    f"tau_2 = {m_scalars['tau2_fs_diamond']['value']:.1f} fs"
)
print(
    f"  Case A                  : lambda0 = {m_scalars['caseA_lambda0_nm']['value']:.0f} nm, "
    f"t0 = {m_scalars['caseA_t0_fs']['value']:.0f} fs, N = {m_scalars['caseA_N']['value']:.0f}, "
    f"beta2 (digitized Fig. 1b) = {m_scalars['caseA_beta2_vector_ps2_per_m']['value']:.5f} ps^2/m"
)
print(
    f"  Case B                  : lambda0 = {m_scalars['caseB_lambda0_nm_arxiv']['value']:.0f} nm (arXiv v1), "
    f"t0 = {m_scalars['caseB_t0_ps']['value']:.1f} ps, "
    f"beta2 = {m_scalars['caseB_beta2_ps2_per_m']['value']:.2f} ps^2/m"
)

# %% [markdown]
# ---
#
# ## 2. Simulation Setup: Periodic Box and a Diamond Host on the Grid
#
# We model a **1D soliton in an effective medium**: the full-Maxwell runs use one transverse cell ($N_x = N_y = 1$), periodic in $x$ and $y$, so the field is a plane wave $E_x(z, t), H_y(z, t)$ in a homogeneous dispersive nonlinear medium. The waveguide enters only through that medium's dispersion (Section 2.2) and through the nonlinear coefficient, which is set so that the soliton order matches Melchert's $N = 7$.
#
# ### 2.1 The periodic box is the GNLSE time window
#
# - **Maxwell on a ring of length $L$:** periodic boundary conditions on $[0, L)$ make the field at $z = L$ equal to the field at $z = 0$; Maxwell's equations are integrated on a ring of circumference $L$.
# - **Allowed wavenumbers:** a harmonic $\exp(-ikz)$ must be single-valued on the ring, so
#   $$
#   k_m = \frac{2\pi m}{L}, \qquad m \in \mathbb{Z}, \qquad \Delta k = \frac{2\pi}{L},
#   $$
#   and each mode oscillates at the frequency $\omega(k_m)$ fixed by the medium's dispersion relation (on the grid, the discrete relation of Section 2.2).
# - **A pulse returns every $L/v_g$:** near the carrier, $\omega(k_m) \approx \omega_0 + v_g(k_m - k_0)$, so a pulse built from ring modes circulates at the group velocity $v_g = 1/\beta_1$ and passes a fixed probe once per transit time $T_w = L/v_g$.
# - **The ring is the GNLSE time window:** $\Delta\Omega = v_g\Delta k = 2\pi/T_w$, so a box $L = m\,v_g t_0$ is a periodic window $T_w = m\,t_0$.
# - **Initial-value problem in $t$ versus in $z$:** Maxwell (`SolverFIT3D`) fixes the wavenumbers $k_m$ at $t = 0$ and the medium assigns each its frequency; the GNLSE (and the FME/BFME of Section 3) fix the frequencies at $z = 0$ and assign each its wavenumber. This asymmetry is the root of the Kerr launch shift of Section 5.4.
#
# **Probe distances.** The pulse is launched centred at $z_c = z[N_z/2]$ and the probe sits at $z[N_z/3]$. In transit $p = 0, 1, 2, \dots$ the probe therefore records the pulse after a propagation distance
#
# $$
# d_p = \left[\left(\lfloor N_z/3\rfloor - \lfloor N_z/2\rfloor\right) \bmod N_z\right]\Delta z + pL \;\approx\; \left(p + \tfrac{5}{6}\right)L ,
# $$
#
# (exact to within one cell), not $(p + 1)L$. Every distance in this tutorial uses $d_p$ (`data/diamond/prod_comparison_metrics.json`, `runs.*.probe_z_mm`).
#
# **Diamond production runs.** The diamond runs use $\Delta z = 25\;\mathrm{nm}$ and a box of $100\,t_0$ (to $3\;\mathrm{mm}$) or $150\,t_0$ (to $6\;\mathrm{mm}$); a refitted $12.5\;\mathrm{nm}$ host repeats them. A box of $100\,t_0$ holds the whole soliton, its delay and the dispersive wave (Section 3). Each run launches the exact linear eigenmode of the grid (`launch="spectral"`): every box mode $k_m$ gets its discrete Yee–Lorentz frequency, the matching $H_y$ through the discrete wave impedance and the matching pole states. The grid is reduced to one transverse cell of $1\;\mu\mathrm{m}$ so that the 3D Courant limit becomes nearly the 1D one (Section 7).
#
# Figures `00a_setup_geometry.png` and `00b_setup_mesh_and_excitation.png` show the box, the probe, the Yee staggering and the launched pulse of the $25\;\mathrm{nm}$, box-$100\,t_0$ run; `00_setup_table.md` lists every parameter with its source file. The code cell prints the grid of all eight diamond runs.

# %%
show_figure("00a_setup_geometry.png")
show_figure("00b_setup_mesh_and_excitation.png")
show_markdown_file("00_setup_table.md")

dia_metrics = load_json("diamond/prod_comparison_metrics.json")
print("\n=== Diamond production runs (data/diamond/maxwell_meta/*.json) ===")
print(
    f"{'run':<34} | {'Nz':>6} | {'L [mm]':>7} | {'box [t0]':>8} | {'passes':>6} | "
    f"{'steps':>8} | {'wall [s]':>8} | {'ns/cell-step':>12} | {'max |E|/E0':>10}"
)
print("-" * 118)
for meta_path in sorted((DATA_DIR / "diamond" / "maxwell_meta").glob("*.json")):
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    g, tm, nl = meta["grid"], meta["timing"], meta["nonlinear"]
    print(
        f"{meta['tag']:<34} | {int(g['Nz']):6d} | {float(g['L_mm']):7.4f} | "
        f"{float(g['box_t0_multiple']):8.0f} | {int(g['n_passes']):6d} | {int(g['total_steps']):8d} | "
        f"{float(tm['total_wall_seconds']):8.0f} | {float(tm['ns_per_cell_step']):12.0f} | "
        f"{float(nl['max_abs_E_over_E0']):10.3f}"
    )
run25 = dia_metrics["runs"]["prod_dz25_melchert_z3"]
meta25 = load_json("diamond/maxwell_meta/maxwell_prod_dz25_melchert_z3.json")
L25_mm = float(meta25["grid"]["L_mm"])
nz25 = int(meta25["grid"]["Nz"])
dz25_mm = float(meta25["grid"]["dz_m"]) * 1e3
d0_mm = ((int(meta25["nonlinear"]["k_probe_index"]) - nz25 // 2) % nz25) * dz25_mm
print("\nProbe distances of prod_dz25_melchert_z3 [mm]: recorded, exact d_p, (p + 5/6) L, (p + 1) L:")
for p_idx, z_mm in enumerate(run25["probe_z_mm"]):
    print(
        f"  pass {p_idx}: {z_mm:.6f}  {d0_mm + p_idx * L25_mm:.6f}  "
        f"{(p_idx + 5 / 6) * L25_mm:.6f}  {(p_idx + 1) * L25_mm:.6f}"
    )

# %% [markdown]
# ---
#
# ### 2.2 A diamond host fitted on the discrete grid
#
# Melchert's waveguide has $\beta_2(\lambda)$ with zero-dispersion wavelengths at $843$ and $2340\;\mathrm{nm}$ and $\beta_2 = -130\;\mathrm{fs^2/mm}$ at the $1035\;\mathrm{nm}$ pump (digitized Fig. 1(b) [1], `data/diamond/melchert_fig1_beta2.json`). A 1D time-domain medium must produce this from causal poles. We use
#
# $$
# \boxed{\varepsilon(\omega) = \varepsilon_\infty + \frac{\Delta\varepsilon_{\mathrm{IR}}\,\omega_{\mathrm{IR}}^2}{\omega_{\mathrm{IR}}^2 - \omega^2} + \frac{\Delta\varepsilon_{\mathrm{UV}}\,\omega_{\mathrm{UV}}^2}{\omega_{\mathrm{UV}}^2 - \omega^2},}
# $$
#
# lossless (passive and causal), one pole below and one above the optical band. Two choices make it work:
#
# 1. **Fit the dispersion the grid realises, not the continuous one.** With the Lorentz ADE, the 1D FIT grid has the exact relation
#    $$
#    \frac{2}{\Delta z}\sin\frac{k_d\Delta z}{2} = \sqrt{\varepsilon_d(W)}\,\frac{W}{c}, \qquad W = \frac{2}{\Delta t}\sin\frac{\omega\Delta t}{2}.
#    $$
#    The fit varies the poles until $\beta_2 = d^2k_d/d\omega^2$ and $\beta_3$ match the target at the pump, $\beta_2 = 0$ at the lower ZDW, and the relative $\beta_2$ residual over $700$–$1300\;\mathrm{nm}$ is small (`studies/diamond-effective-host/fit_host.py`). Grid dispersion is not a small correction here: the fitted host evaluated with the *continuous* relation has $\beta_2$ off by $29\;\%$ at the pump, and a host fitted with the continuous relation gives the wrong sign on the $25\;\mathrm{nm}$ grid (printed below).
# 2. **Match only what the soliton feels.** Only relative group delay ($\beta_1$ differences), $\beta_2$ and $\beta_3$ enter the dynamics. The absolute index $n_0$ is free, which is why the fitted $n_0 = 1.807$ is not diamond's bulk index. One consequence: the 1D self-steepening factor $2 - n_g/n_0$ (Section 4.2) is $0.938$ for this host instead of the textbook $1$.
#
# Figure `01_diamond_host_dispersion.png` shows the result. The host matches $\beta_2$ at the pump to $0.8\;\%$ and $\beta_3$ to $0.3\;\%$, puts the ZDW at $841\;\mathrm{nm}$ (target $843\;\mathrm{nm}$), and stays within $5\;\%$ of the target from $890$ to $1195\;\mathrm{nm}$. Red of $\sim 1250\;\mathrm{nm}$ it becomes far more anomalous than the waveguide, and it has no second ZDW.
#
# **The grid realises the fit.** A linear Maxwell run (no $\chi^{(3)}$, four passes) measures the box-mode frequencies: they agree with the discrete relation to $2\times10^{-7}$, but with the continuous one only to $5\times10^{-3}$; the measured $\beta_2$ agrees with the host to $6.5\times10^{-5}$. Scaling the IR pole strength by $1.02$ makes the same check fail ($\beta_2$ off by $8.5\;\%$), so the check can fail (`data/diamond/maxwell_lin_dz25*.json`).

# %%
show_figure("01_diamond_host_dispersion.png")

host25 = load_json("diamond/host_melchert_fig1_discrete_dz25nm.json")
host25_cont = load_json("diamond/host_melchert_fig1_continuous_dz25nm.json")
pump = host25["pump"]
fs2mm = 1e30 * 1e-3  # s^2/m -> fs^2/mm
print("=== Fitted diamond host, 25 nm grid (data/diamond/host_melchert_fig1_discrete_dz25nm.json) ===")
print(f"  eps_inf = {host25['host']['eps_inf']:.4f}")
for pole in host25["host"]["poles_human"]:
    print(
        f"  {pole['kind']} pole: delta_eps = {pole['delta_eps']:.4f}, f = {pole['f_0_thz']:.2f} THz "
        f"(lambda = {pole['lambda_0_um']:.4f} µm), gamma = {pole['gamma_rad_s']}"
    )
print(
    f"  n0 = {pump['discrete']['n0']:.4f}, n_g = {pump['discrete']['ng']:.4f}, "
    f"shock factor 2 - n_g/n0 = {2 - pump['discrete']['ng'] / pump['discrete']['n0']:.4f}"
)
print(
    f"  beta2(1035 nm): fit {pump['discrete']['beta2'] * fs2mm:.2f}, target {pump['target_beta2'] * fs2mm:.2f} fs^2/mm "
    f"({abs(pump['discrete']['beta2'] / pump['target_beta2'] - 1) * 100:.2f} %)"
)
print(f"  beta3 rel. error: {abs(pump['discrete']['beta3'] / pump['target_beta3'] - 1) * 100:.2f} %")
print(f"  lower ZDW: fit {host25['zdw']['fit_lower_nm']:.1f} nm, target {host25['zdw']['target_zdw_nm']:.1f} nm")
dv = host25["divergence"]
print(
    f"  beta2 within 5 %: {dv['shortest_5pct_nm']:.0f}-{dv['longest_5pct_nm']:.0f} nm; "
    f"within 10 %: {dv['shortest_10pct_nm']:.0f}-{dv['longest_10pct_nm']:.0f} nm"
)
print(
    f"  same host, continuous relation: beta2(pump) = {pump['continuous']['beta2'] * fs2mm:.1f} fs^2/mm "
    f"({host25['discrete_vs_continuous']['pump_rel_diff'] * 100:.0f} % off)"
)
print(
    f"  host fitted with the continuous relation, run on the 25 nm grid: beta2(pump) = "
    f"{host25_cont['pump']['discrete']['beta2'] * fs2mm:+.1f} fs^2/mm"
)
print(
    f"  linear DW phase matching: fit {host25['dw_phase_matching']['fit_wavelength_pm_nm']:.1f} nm, "
    f"target {host25['dw_phase_matching']['target_wavelength_pm_nm']:.1f} nm"
)
print("\n=== Linear grid check (data/diamond/maxwell_lin_dz25*.json) ===")
for tag in ("maxwell_lin_dz25", "maxwell_lin_dz25_mut"):
    lin = load_json(f"diamond/{tag}.json")
    li = lin["linear"]
    print(
        f"  {tag:<22} IR pole x {lin['mutate_ir_pole_scale']}: max rel omega error "
        f"discrete {li['max_rel_err_omega_discrete']:.1e} / continuous {li['max_rel_err_omega_continuous']:.1e}, "
        f"beta2 rel err {li['rel_err_beta2']:.1e}, energy drift {li['max_rel_energy_drift']:.1e}"
    )

# %% [markdown]
# ---
#
# ### 2.3 Why the host has a validity band
#
# Could more poles extend the band? No, and the reason is structural. The effective permittivity of a lossless passive Lorentz host is a Pick (Stieltjes) function of $\omega^2$: on every interval free of poles, $\varepsilon(\omega)$ rises monotonically with a constrained curvature. A waveguide's $\beta(\omega) = \sqrt{\varepsilon_{\mathrm{core}}\omega^2/c^2 - k_t^2(\omega)}$ includes a frequency-dependent transverse wavenumber $k_t(\omega)$ and is not of that form; its upper ZDW comes from the mode spreading into the cladding. Prototypes with two IR or two UV poles did not change the residual (`studies/diamond-effective-host/NOTES.md`, Section 2). Matching the waveguide everywhere would need magnetic poles or a transverse structure, i.e. the waveguide itself (Chapter 6).
#
# The same mismatch is why fitting the waveguide's $n_{\mathrm{eff}}^2(\omega)$ directly fails: $\beta_2$ is a second derivative, so small curvature errors in $n_{\mathrm{eff}}$ become large $\beta_2$ errors. Figure `02_diamond_waveguide_zdw.png` and the tables below show the waveguide's mode-solver dispersion (a precomputed cross-section study, `data/diamond_wg_summary.json`) and the $\beta_2$ errors of unweighted and GVD-weighted $n_{\mathrm{eff}}^2$ fits; none meets $5\;\%$. Fitting $\beta_2$ on the discrete relation over a chosen band (Section 2.2) does, inside that band.

# %%
show_figure("02_diamond_waveguide_zdw.png")

print(
    "\n=== Diamond Strip Waveguide Mode-Solver Dispersion & ZDWs (data/diamond_wg_summary.json) ==="
)
neff_rich = diamond_summary["n_eff_extrapolated_richardson"]
p_obs = diamond_summary["observed_order_p"]
print(
    f"  Richardson n_eff(1035 nm) : {neff_rich['1035_nm']:.6f} (observed order p = {p_obs['1035_nm']:.3f})\n"
    f"  Richardson n_eff(1540 nm) : {neff_rich['1540_nm']:.6f} (observed order p = {p_obs['1540_nm']:.3f})"
)
for lvl, zdws in diamond_summary["zdw_per_level_nm"].items():
    print(
        f"  Mesh N = {lvl:>2s} cells/lambda  : ZDW1 = {zdws[0]:.2f} nm, ZDW2 = {zdws[1]:.2f} nm"
    )
z_rich = diamond_summary["zdw_richardson_extrapolated_nm"]
z_pap = diamond_summary["paper_zdw_nm"]
print(
    f"  Richardson extrapolated   : ZDW1 = {z_rich[0]:.2f} nm, ZDW2 = {z_rich[1]:.2f} nm"
)
print(
    f"  Melchert et al. (2023)    : ZDW1 = {z_pap[0]:.0f} nm, ZDW2 = {z_pap[1]:.0f} nm"
)

if "lorentz_fit" in diamond_summary:
    print(
        "\n=== Unweighted Lorentz Pole Fits to Diamond Waveguide n_eff^2 (lorentz_fit) ==="
    )
    print(
        f"{'Poles':>5} | {'RMS eps err':>11} | {'n_eff err 1035':>14} | {'beta2 spline 1035':>17} | "
        f"{'beta2 fit 1035':>14} | {'beta2 err 1035':>14} | {'beta2 err 1540':>14}"
    )
    print("-" * 105)
    for k_pole, mdata in diamond_summary["lorentz_fit"]["models"].items():
        c1035 = mdata["comparisons"]["pump_1035_nm"]
        c1540 = mdata["comparisons"]["pump_1540_nm"]
        print(
            f"{k_pole:>5s} | {mdata['fit_error'] * 100:10.2f}% | "
            f"{c1035['n_eff_rel_error'] * 100:13.3f}% | "
            f"{c1035['beta2_spline_fs2_per_mm']:17.2f} | "
            f"{c1035['beta2_lorentz_fs2_per_mm']:14.2f} | "
            f"{c1035['beta2_rel_error'] * 100:13.1f}% | "
            f"{c1540['beta2_rel_error'] * 100:13.1f}%"
        )

if "gvd_fit" in diamond_summary:
    gfit = diamond_summary["gvd_fit"]
    print(
        f"\n=== GVD-Weighted Multi-Pole Fits (criterion: {gfit['pass_criterion']}; "
        f"pass = {gfit['pass']}) ==="
    )
    print(
        f"{'Poles':>5} | {'GVD weight':>10} | {'RMS eps [%]':>11} | "
        f"{'beta2 err 1035 [%]':>18} | {'beta2 err 1540 [%]':>18} | {'Pole wavelengths [nm]'}"
    )
    print("-" * 100)
    for row in gfit["fits"]:
        poles_str = ", ".join(f"{lam:.1f}" for lam in row["pole_lambda_nm"])
        print(
            f"{row['n_poles']:5d} | {row['gvd_weight']:10.1f} | {row['fit_rms_eps_pct']:11.2f} | "
            f"{row['beta2_rel_err_pct_1035']:18.2f} | {row['beta2_rel_err_pct_1540']:18.2f} | {poles_str}"
        )

# %% [markdown]
# ---
#
# ### 2.4 Diamond Raman response and the nonlinear coefficient
#
# Melchert et al. use the single-Lorentzian $h_R$ of Section 1 with $f_R = 0.20$, $\tau_1 = 4.0\;\mathrm{fs}$, $\tau_2 = 5.7\;\mathrm{fs}$, citing Kardaś et al. [5]. This puts the line at $39.8\;\mathrm{THz}$ ($1327\;\mathrm{cm^{-1}}$, close to diamond's $1332\;\mathrm{cm^{-1}}$ optical phonon) but with a full width of $55.8\;\mathrm{THz}$: a broad band, not a line. The measured phonon has a lifetime of $6.8 \pm 0.9\;\mathrm{ps}$ (linewidth $1.56\;\mathrm{cm^{-1}}$) [8]. We therefore keep two variants (`data/diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json`):
#
# - **Melchert model** ($\tau_2 = 5.7\;\mathrm{fs}$): the replication target, used throughout Section 3.
# - **Phonon line** ($\tau_2 = 6.8\;\mathrm{ps}$, $\tau_1$ set by the $1332\;\mathrm{cm^{-1}}$ centre, $f_R = 0.20$ kept): physically closer, but its memory outlives the periodic box (Section 3.3). A $\tau_2 = 5.7\;\mathrm{ps}$ would give a $1.86\;\mathrm{cm^{-1}}$ line, inside the measured range, so Melchert's "fs" may be a unit slip; we could not check the cited source, and our GNLSE reproduces Melchert's case-B compression factors only with the fs value (`studies/diamond-effective-host/NOTES.md`, Sections 3–4). This is unverified.
#
# **From envelope to Maxwell parameters.** The GNLSE's $f_R$ is an envelope fraction. Section 4.1 shows that the real-field Raman term enters the envelope with weight $2/3$, so the Maxwell run uses
#
# $$
# f_{R,\mathrm{Maxwell}} = \frac{3 f_{\mathrm{env}}}{2 + f_{\mathrm{env}}\,[1 - \operatorname{Re}H_R(2\omega_0)]} = 0.27255 \quad (f_{\mathrm{env}} = 0.20),
# $$
#
# where the small $H_R(2\omega_0) \approx -7\times10^{-3}$ term is the Raman response at the second-harmonic beat. $\chi^{(3)}$ and the launch field $E_0$ follow from Melchert's $\gamma = 9.6\;\mathrm{W^{-1}m^{-1}}$ and $P_0$ through the 1D soliton condition, so the host gives $N = 7.03$ (Melchert's own curve: $7.00$) with $L_D = 3.10\;\mathrm{mm}$ and $L_D/N = 0.44\;\mathrm{mm}$. A 1D run is invariant under $n_2 \to a\,n_2$, $I_0 \to I_0/a$, so only $N$ matters.

# %%
raman25 = load_json("diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json")
print("=== Diamond Raman variants (data/diamond/diamond_raman_host_melchert_fig1_discrete_dz25nm.json) ===")
for var in ("melchert", "phonon_line"):
    rv = raman25[var]
    h2 = rv["H_R_2omega0"]["continuous"]
    em = rv["envelope_mapping"]
    print(
        f"  {var:<12}: f_R(env) = {rv['f_R_target']}, tau1 = {rv['tau_1_fs']:.3f} fs, tau2 = {rv['tau_2_fs']:.4g} fs, "
        f"centre = {rv['line_centre_thz']:.2f} THz ({rv['line_centre_cm-1']:.0f} cm^-1), "
        f"FWHM = {rv['lorentzian_fwhm_thz']:.4g} THz, T_R = {rv['T_R_fs']:.3g} fs"
    )
    print(
        f"  {'':<12}  H_R(2 w0) = {h2['real']:+.2e} {h2['imag']:+.1e} i -> f_Maxwell = {em['f_maxwell']:.5f} "
        f"(H2 = 0 formula: {em['f_maxwell_without_h2']:.5f})"
    )
kerr25 = raman25["kerr"]
print(
    f"  chi3 (Melchert variant) = {kerr25['chi3_melchert_m2_per_V2']:.4e} m^2/V^2, E0 = {kerr25['E0_V_per_m']:.4e} V/m, "
    f"N = {kerr25['N_fit']:.3f} (target curve {kerr25['N_target']:.3f}), L_D = {kerr25['L_D_mm']:.3f} mm, "
    f"L_D/N = {kerr25['L_fiss_mm']:.3f} mm"
)

# %% [markdown]
# ---
#
# ## 3. Diamond Case A: Full Maxwell against Four Reductions
#
# ### 3.1 What is compared
#
# All runs start from the same $\mathrm{sech}$ pulse in the same host (25 nm grid, Melchert Raman variant) and are reduced by the same code (`studies/diamond-effective-host/prod_metrics.py`): peak power $P/P_0$, the **soliton centre** (spectral centroid of the strongest soliton, gated $\pm 60\;\mathrm{fs}$ around it), the dispersive-wave peak and the $-40\;\mathrm{dB}$ spectral edges.
#
# | model | what it keeps | what it drops |
# |---|---|---|
# | **Maxwell FIT** (`SolverFIT3D`) | everything in 1D: real field, both directions, all harmonics, the grid's exact $k_d(\omega)$ | — |
# | **BFME + THG** | real-field forward equation with the locked backward-projected field, band to $4f_0$ | free backward waves |
# | **BFME** | as above, band to $2.75 f_0$ | forward third harmonic |
# | **FME** | real field, forward only, exact $k_d(\omega)$ and coupling $C(\omega)$ | locked backward field |
# | **GNLSE, $p(\Omega)$** | envelope with the host's discrete $k_d(\omega)$; 1D Maxwell shock factor $2 - n_g/n_0 = 0.938$ | real-field harmonics, backward field |
# | **GNLSE, shock 1** | envelope; textbook shock operator as in Melchert's code | also the host's shock factor |
#
# The FME/BFME are derived in Section 6; Section 4 derives the GNLSE coefficients from Maxwell. The GNLSE runs use a $32\;\mathrm{ps}$ window. The FME/BFME use the Maxwell box transit time as their periodic window, so they see the same pulse train as Maxwell.
#
# ### 3.2 Fission, dispersive wave and soliton self-frequency shift
#
# Figure `03_diamond_maxwell_vs_references.png`:
#
# - **(a) Compression and fission.** The $N = 7$ pulse compresses and fissions at $z = 0.365\;\mathrm{mm}$ in every reference (first maximum of $P(z)$; $P/P_0 = 3.37$–$3.48$), close to the estimate $L_D/N = 0.44\;\mathrm{mm}$. Maxwell's probes sample $P(z)$ only once per box transit, so they cannot resolve the maximum; at the two probes closest to it Maxwell is $3$–$6\;\%$ above the BFME, where $P(z)$ is steep, against $2\;\%$ at the first probe ($0.26\;\mathrm{mm}$). At fission the compressed pulse is shorter than one optical cycle — outside the validity of any envelope model, and the regime where the full-Maxwell run is the reference.
# - **(b) Soliton self-frequency shift.** After fission the strongest soliton red-shifts from $1035$ to about $1400\;\mathrm{nm}$ within $2\;\mathrm{mm}$ and then nearly stops (Section 3.3 explains why). At $2.76\;\mathrm{mm}$ the soliton centre is $1414\;\mathrm{nm}$ (Maxwell), $1418$ (BFME + THG), $1426$ (BFME), $1427$ (FME), $1441$ (GNLSE, $p(\Omega)$) and $1423\;\mathrm{nm}$ (GNLSE, shock 1).
# - **(c) Spectrum.** The dispersive wave sits at $\approx 417\;\mathrm{nm}$ in every model (Maxwell $417$, GNLSE $416$, BFME $417\;\mathrm{nm}$ at $2.76\;\mathrm{mm}$), and the $-40\;\mathrm{dB}$ edges of the references differ from Maxwell's by at most $19\;\mathrm{nm}$ on the red side and $3\;\mathrm{nm}$ on the blue side. The host's linear phase-matching estimate is $569\;\mathrm{nm}$ (target $546\;\mathrm{nm}$); the observed dispersive wave is bluer because it is phase-matched to the compressed, nonlinearly shifted soliton.
#
# **Energy bookkeeping.** The total electromagnetic energy of the Maxwell runs falls by $8$–$14\;\%$ over the run. That is not a numerical loss: Raman scattering converts photons to lower energy (and deposits the difference in the lattice), so photon number is the conserved quantity. The photon flux through the probe plane stays within $1.6\;\%$ in every run (printed below).
#
# **Is the grid converged?** The $12.5\;\mathrm{nm}$ runs use a separately fitted host ($n_0 = 2.652$, shock factor $0.958$), so 25 vs 12.5 nm is "refit + grid", not pure grid refinement. The Maxwell − BFME soliton-centre difference is $-12$ nm (25 nm) and $-14$ nm (12.5 nm) near $2.8\;\mathrm{mm}$: no discretization-dominated residual shows above the $\approx 2\;\mathrm{nm}$ level of these differences (`studies/diamond-effective-host/NOTES.md`, Section 7).

# %%
show_figure("03_diamond_maxwell_vs_references.png")

model_labels = {
    "maxwell": "Maxwell FIT",
    "bfme_fcut4": "BFME + THG",
    "bfme": "BFME",
    "fme": "FME",
    "bfme_tw8ps": "BFME, 8 ps window",
    "gnlse_mx1d": "GNLSE, p(Omega)",
    "gnlse_std": "GNLSE, shock 1",
}
for run_tag in ("prod_dz25_melchert_z3", "prod_dz25_melchert_z6"):
    print(f"\n=== {run_tag}: probe nearest 1/3/6 mm (data/diamond/prod_comparison_metrics.json) ===")
    print(
        f"{'z [mm]':>7} | {'model':<18} | {'P/P0':>6} | {'centre [nm]':>11} | {'DW [nm]':>7} | "
        f"{'-40 dB red/blue [nm]':>20} | {'delay [fs]':>10}"
    )
    print("-" * 98)
    for z_key, entries in dia_metrics["tables"][run_tag].items():
        for model_key, label in model_labels.items():
            if model_key not in entries:
                continue
            r = entries[model_key]
            print(
                f"{r['z_mm']:7.3f} | {label:<18} | {r['P_peak_over_P0']:6.3f} | {r['soliton_centre_nm']:11.1f} | "
                f"{r['dw_peak_nm']:7.1f} | {r['red_edge_40dB_guard_nm']:9.0f} / {r['blue_edge_40dB_guard_nm']:8.0f} | "
                f"{r['tau_peak_fs']:10.0f}"
            )

print("\n=== Fission: first local maximum of P(z) (prod_comparison_metrics.json, 'fission') ===")
for ref_name, fz in dia_metrics["fission"]["dz25_melchert"].items():
    if ref_name == "maxwell_probes_le_1mm":
        continue
    print(f"  {ref_name:<34} z = {fz['z_fiss_mm']:.4f} mm, P/P0 = {fz['P_fiss_over_P0']:.3f}")
print("  Maxwell probes (z <= 1 mm) against BFME of the same box:")
for e in dia_metrics["fission"]["dz25_melchert"]["maxwell_probes_le_1mm"]:
    print(f"    {e['run']}  z = {e['z_mm']:.3f} mm  Maxwell {e['maxwell_P']:.3f}  BFME {e.get('bfme', float('nan')):.3f}")

print("\n=== Photon and energy flux through the probe plane, max over passes ===")
for run_tag, rr in dia_metrics["runs"].items():
    print(
        f"  {run_tag:<30} photon flux {rr['probe_flux_photon_rel_maxabs'] * 100:5.2f} %, "
        f"energy flux (last) {rr['probe_flux_energy_rel_last'] * 100:+6.2f} %, "
        f"total EM energy (max drift) {rr['max_rel_energy_drift_total'] * 100:5.1f} %"
    )

# %% [markdown]
# ---
#
# ### 3.3 The host limit and the phonon-line variant
#
# **Why the shift stalls near $1400\;\mathrm{nm}$.** In Melchert's waveguide the soliton keeps shifting; in our host it stops. Figure `04_diamond_host_limit_and_raman_variants.png` (a) separates host from solver: the *same* GNLSE with Melchert's dispersion curve puts the soliton centre at $1611\;\mathrm{nm}$ at $3\;\mathrm{mm}$ and $1739\;\mathrm{nm}$ at $6\;\mathrm{mm}$, but with the fitted host at $1424$ and $1432\;\mathrm{nm}$. Fission is the same in both ($0.36\;\mathrm{mm}$). The soliton leaves the host's $5\;\%$ band at $1195\;\mathrm{nm}$; beyond it the host's $\beta_2$ runs away (Figure 01), the soliton's dispersion length shrinks and the $T_0^{-4}$ Raman shift drops. **Everything after fission in Section 3.2 is therefore a valid comparison of solvers in the same host, but not a replication of Melchert's long-distance spectra.** Within the band — fission, the dispersive wave, the first part of the SSFS — the host is a faithful stand-in.
#
# **Phonon-line variant.** Panel (b) repeats the comparison with the $6.8\;\mathrm{ps}$ phonon line. Here the solvers disagree by up to $175\;\mathrm{nm}$ (Maxwell $1221$ vs GNLSE $1396\;\mathrm{nm}$ at $2.76\;\mathrm{mm}$), and the cause is the box, not a solver: the phonon rings for picoseconds, and in a periodic box the pulse meets its own wake on every transit. The phonon amplitude left after one transit is $0.75$ for a $100\,t_0$ box ($2\;\mathrm{ps}$), against $4\times10^{-153}$ for the Melchert model. The BFME with the same $2\;\mathrm{ps}$ window gives $1378\;\mathrm{nm}$ and with an $8\;\mathrm{ps}$ window $1297\;\mathrm{nm}$: the answer depends on the window. Maxwell and BFME realise the memory with different phases (Maxwell's revisit time follows the slowing soliton, the BFME's window is fixed), so neither is the single-pulse result. **Phonon-line runs in a periodic box are not quantitative**; a single-pulse run needs a box of $\gtrsim 5\tau_2$ (about $34\;\mathrm{ps}$) or an absorbing, moving-window setup.

# %%
show_figure("04_diamond_host_limit_and_raman_variants.png")

gnl_caseA = load_json("diamond/gnlse_caseA_melchertfit_metrics.json")["runs"]
print("=== Host limit: GNLSE (shock 1, Melchert Raman) with Melchert's curve vs the fitted host ===")
for run_id, label in (("caseA_target_melchert", "Melchert curve"), ("caseA_host_melchert", "fitted host")):
    met = gnl_caseA[run_id]["metrics"]
    print(
        f"  {label:<15}: fission z = {met['z_fiss_mm']:.2f} mm, soliton centre "
        f"{met['ssfs_at_3mm']['lambda_c_nm']:.0f} nm at {met['ssfs_at_3mm']['z_mm']:.1f} mm, "
        f"{met['ssfs_at_zmax']['lambda_c_nm']:.0f} nm at {met['ssfs_at_zmax']['z_mm']:.1f} mm"
    )
print("\n=== Phonon-line variant at the probe nearest 3 mm (prod_dz25_phonon_line_z3) ===")
for model_key, r in dia_metrics["tables"]["prod_dz25_phonon_line_z3"]["3mm"].items():
    print(f"  {model_labels.get(model_key, model_key):<18} z = {r['z_mm']:.3f} mm, soliton centre {r['soliton_centre_nm']:.1f} nm")
print("\nResidual phonon amplitude after one box transit (diamond_raman_*.json, periodic_box_memory):")
for var in ("melchert", "phonon_line"):
    for m_row in raman25[var]["periodic_box_memory"]:
        print(
            f"  {var:<12} box {m_row['box_t0_multiple']:5.0f} t0 ({m_row['t_pass_fs']:6.0f} fs): "
            f"{m_row['residual_phonon_amplitude']:.3g}"
        )

# %% [markdown]
# ---
#
# ## 4. Why the Models Agree: Cycle Average and Self-Steepening
#
# ### 4.1 Cycle average of the Kerr + Raman polarization *(first-principles derivation of this project)*
#
# Why does a naive comparison between full Maxwell with Raman parameter $f_R$ and a standard GNLSE with the same $f_R$ disagree on the Raman self-frequency shift by roughly a factor of $2/3$? We derive the exact cycle-averaged envelope mapping from `wakis.nonlinear.KerrMaterial` (`studies/nonlinear-periodic-soliton/NOTES_raman_weight.md`).
#
# In `wakis.nonlinear.KerrMaterial`, the sub-cycle third-order nonlinear polarization for a scalar field $E(t)$ is
#
# $$
# P_{\mathrm{NL}}(t) = \varepsilon_0 \chi^{(3)} \left[(1 - f_R) E^2(t) + f_R S(t)\right] E(t), \qquad S(t) = (h_R * E^2)(t) = \int_0^\infty h_R(\tau) E^2(t - \tau)\,d\tau, \qquad \int_0^\infty h_R(\tau)\,d\tau = 1.
# $$
#
# **Step 1 — Real field and squared field in terms of the complex envelope:**
# Write the real optical electric field in terms of the slowly varying complex envelope $A(t)$ at carrier $\omega_0 = 2\pi f_0$:
#
# $$
# E(t) = \operatorname{Re}\!\left(A(t) e^{i\omega_0 t}\right) = \frac{1}{2}\left(A e^{i\omega_0 t} + A^* e^{-i\omega_0 t}\right).
# $$
#
# Squaring $E(t)$ separates into a baseband intensity term and a second-harmonic beat at $\pm 2\omega_0$:
#
# $$
# E^2(t) = \frac{1}{4}\left(A e^{i\omega_0 t} + A^* e^{-i\omega_0 t}\right)^2 = \frac{1}{2}|A|^2 + \frac{1}{4}\left(A^2 e^{2i\omega_0 t} + A^{*2} e^{-2i\omega_0 t}\right).
# $$
#
# **Step 2 — Fundamental phasor of the instantaneous Kerr term:**
# Multiplying $E^2(t)$ by $E(t) = \frac{1}{2}(A e^{i\omega_0 t} + A^* e^{-i\omega_0 t})$ and collecting the coefficient of $e^{i\omega_0 t}$ (recall $\operatorname{Re}(\tilde{P}_{\omega_0} e^{i\omega_0 t}) = \frac{1}{2}(\tilde{P}_{\omega_0} e^{i\omega_0 t} + \mathrm{c.c.})$) gives:
#
# - From the baseband part $\frac{1}{2}|A|^2 \times A$: contribution $\frac{1}{2}|A|^2 A$.
# - From the $2\omega_0$ beat $\frac{1}{4}A^2 e^{2i\omega_0 t} \times A^* e^{-i\omega_0 t}$: contribution $\frac{1}{4}|A|^2 A$.
#
# Summing both contributions yields the well-known real-field Kerr factor $\frac{1}{2} + \frac{1}{4} = \frac{3}{4}$:
#
# $$
# \left[(1 - f_R) E^3(t)\right]_{\omega_0} = \frac{3}{4}(1 - f_R)|A|^2 A.
# $$
#
# **Step 3 — Fundamental phasor of the delayed Raman convolution:**
# Convolving $E^2(t)$ with the real causal impulse response $h_R(t)$ (whose Fourier transform is $H_R(\omega) = \Omega_R^2 / (\Omega_R^2 - \omega^2 + 2i\Gamma_R \omega)$) yields
#
# $$
# S(t) = (h_R * E^2)(t) = \frac{1}{2}(h_R * |A|^2)(t) + \frac{1}{4}\left[H_R(2\omega_0) A^2 e^{2i\omega_0 t} + H_R^*(2\omega_0) A^{*2} e^{-2i\omega_0 t}\right].
# $$
#
# Multiplying $f_R S(t)$ by $E(t)$ and extracting the fundamental phasor at $+\omega_0$ gives
#
# $$
# \left[f_R S(t) E(t)\right]_{\omega_0} = \frac{1}{2} f_R (h_R * |A|^2) A + \frac{1}{4} f_R H_R(2\omega_0)|A|^2 A.
# $$
#
# Because the vibrational Raman resonance lies in the tens-of-terahertz regime ($\Omega_R \ll 2\omega_0$), the transfer function $H_R(2\omega_0)$ at twice the optical carrier is strongly suppressed: for the controlled host ($f_0 = 200\;\mathrm{THz}$) the $2\omega_0$ Raman term is `-7.3e-5` of the instantaneous Kerr coefficient (`NOTES_raman_weight.md`, derivation); for diamond $H_R(2\omega_0) \approx -7\times10^{-3}$ (Section 2.4), still a correction below $10^{-3}$ in $f_R$.
#
# **Step 4 — Combined envelope nonlinearity and the $2/3$ Raman weight:**
# Combining the instantaneous Kerr and delayed Raman fundamental phasors (and factoring out the Kerr prefactor $\frac{3}{4}\chi^{(3)}$) gives
#
# $$
# \frac{\tilde{P}_{\mathrm{NL}}(\omega_0)}{\varepsilon_0} = \frac{3}{4}\chi^{(3)}\left[(1 - f_R)|A|^2 + \frac{2}{3} f_R (h_R * |A|^2)\right] A = \frac{3}{4}\chi^{(3)}\left(1 - \frac{f_R}{3}\right)\left[(1 - f_{\mathrm{env}})|A|^2 + f_{\mathrm{env}} (h_R * |A|^2)\right] A.
# $$
#
# Matching the bracketed expression to the standard normalized GNLSE response $(1 - f_{\mathrm{env}})|A|^2 + f_{\mathrm{env}}(h_R * |A|^2)$ establishes the exact **Maxwell $\to$ GNLSE mapping**:
#
# $$
# \boxed{\gamma_{\mathrm{eff}} = \left(1 - \frac{f_R}{3}\right)\gamma, \qquad f_{\mathrm{env}} = f_{\mathrm{eff}} = \frac{2 f_R}{3 - f_R},}
# $$
#
# which is algebraically identical to integrating the GNLSE at unchanged $\gamma$ with a **Raman envelope weight $w = 2/3$**:
#
# $$
# \gamma_{\mathrm{eff}}(1 - f_{\mathrm{eff}}) = \gamma(1 - f_R), \qquad \gamma_{\mathrm{eff}} f_{\mathrm{eff}} = \frac{2}{3}\gamma f_R.
# $$
#
# Evaluating these expressions gives $f_{\mathrm{eff}} = 0.1277$ and $\gamma_{\mathrm{eff}} = 0.94\,\gamma$ for the controlled host's $f_R = 0.18$ (Section 5; `data/study/mapping_check.json`). Conversely, if a simulation targets a prescribed GNLSE envelope Raman fraction $f_{\mathrm{env}}$, the required sub-cycle Maxwell parameter is given by the **inverse map**:
#
# $$
# \boxed{f_{R,\mathrm{Maxwell}} = \frac{3 f_{\mathrm{env}}}{2 + f_{\mathrm{env}}}.}
# $$
#
# - **Diamond:** keeping the small $H_R(2\omega_0)$ term, the inverse map becomes $f_{R,\mathrm{Maxwell}} = 3f_{\mathrm{env}}/(2 + f_{\mathrm{env}}[1 - \operatorname{Re}H_R(2\omega_0)])$, which gives the $0.27255$ used for Melchert's $f_{\mathrm{env}} = 0.20$ (Section 2.4; it differs from the $H_R = 0$ formula by $1.7\times10^{-4}$). The exact lattice test of Section 6.2 confirms that the FIT update realises this $\gamma_{\mathrm{eff}}$ to five digits.
# - **Physical picture:** The instantaneous electronic Kerr response follows the rapid $2\omega_0$ carrier oscillations in $E^2(t)$ and receives the full $\frac{1}{2} + \frac{1}{4} = \frac{3}{4}$ factor. The heavy molecular/lattice Raman oscillator cannot follow the $2\omega_0$ optical beat and responds only to the cycle-averaged intensity $\langle E^2 \rangle = \frac{1}{2}|A|^2$ (factor $\frac{1}{2}$). Relative to the $\frac{3}{4}$ Kerr coefficient, the Raman contribution to the envelope equation is therefore weighted by $(1/2)/(3/4) = 2/3$.
# - **Consequence for the soliton launch:** Because the study defines the launch peak intensity $I_0 = |\beta_2| / (\gamma T_0^2)$ using the Kerr-only coefficient $\gamma$, launching the same $I_0$ into the Raman-active Maxwell medium ($f_R > 0$) produces an effective envelope soliton order $N^2 = \gamma_{\mathrm{eff}} / \gamma = 1 - f_R / 3 < 1$. The pulse therefore sheds a small dispersive wave and broadens slightly toward a fundamental soliton of the reduced $\gamma_{\mathrm{eff}}$, which is faithfully reproduced when the GNLSE uses the mapped parameters $(\gamma_{\mathrm{eff}}, f_{\mathrm{eff}})$.
#
# ---
#
# ### 4.2 Self-steepening in 1D Maxwell *(first-principles derivation of this project)*
#
# In a 1D plane-wave medium without backward-wave coupling (unidirectional reduction), Maxwell's curl equations for a forward wave along $+z$ reduce in the frequency domain to
#
# $$
# \partial_z \tilde{E}(z, \omega) = i k(\omega)\tilde{E}(z, \omega) + i \frac{\omega}{2 n(\omega) c \varepsilon_0}\tilde{P}_{\mathrm{NL}}(z, \omega), \qquad k(\omega) = \frac{\omega n(\omega)}{c}.
# $$
#
# Factoring out the carrier nonlinear coupling $\omega_0 / (2 n_0 c \varepsilon_0)$ defines the dimensionless frequency-dependent nonlinear prefactor $p(\Omega)$ at offset $\Omega = \omega - \omega_0$:
#
# $$
# p(\Omega) = \frac{\omega}{\omega_0}\frac{n_0}{n(\omega)} = \frac{\omega^2 k_0}{\omega_0^2 k(\omega)}.
# $$
#
# To find the first-order self-steepening slope (shock coefficient) around $\omega_0$, differentiate $\omega / n(\omega)$ with respect to $\omega$:
#
# $$
# \frac{d}{d\omega}\!\left(\frac{\omega}{n(\omega)}\right) = \frac{1}{n(\omega)} - \frac{\omega n'(\omega)}{n^2(\omega)} = \frac{2 n(\omega) - \left[n(\omega) + \omega n'(\omega)\right]}{n^2(\omega)} = \frac{2 n(\omega) - n_g(\omega)}{n^2(\omega)},
# $$
#
# where $n_g(\omega) = c\beta_1(\omega) = n(\omega) + \omega\,dn/d\omega$ is the group index. Taylor-expanding $p(\Omega) = (n_0 / \omega_0)[\omega / n(\omega)]$ to first order in $\Omega = \omega - \omega_0$ yields:
#
# $$
# \boxed{p(\Omega) = 1 + \left(2 - \frac{n_g}{n_0}\right)\frac{\Omega}{\omega_0} + \mathcal{O}\!\left(\frac{\Omega^2}{\omega_0^2}\right).}
# $$
#
# - **Comparison with the standard GNLSE:** The standard textbook GNLSE self-steepening operator $(1 + i\omega_0^{-1}\partial_T)$ in the time domain corresponds to $p_{\mathrm{std}}(\Omega) = 1 + \Omega/\omega_0$ in the frequency domain (shock factor $+1$). That approximation holds **only when $n_g = n_0$** (weakly dispersive bulk media far from resonance).
# - **Diamond host:** $2 - n_g/n_0 = 0.938$ ($n_0 = 1.807$, $n_g = 1.918$; `data/diamond/host_melchert_fig1_discrete_dz25nm.json`), $6\;\%$ below the textbook $1$. In the diamond comparison of Section 3 this alone moves the soliton centre by $+17\;\mathrm{nm}$ at $2.76\;\mathrm{mm}$ (Section 6.4).
# - **Controlled host (Section 5), a negative shock factor:** In the strongly dispersive single-pole Lorentz host ($f_p = 120\;\mathrm{THz}$, $f_0 = 200\;\mathrm{THz}$), the group index near the pole is more than twice the phase index, giving a negative shock factor $2 - n_g/n_0 = -0.178$ with $n_0 = 1.5$ and $n_g = 3.267$ (`data/batch/nlg30abx_summary.json`). In `run_periodic_soliton.py`, `solve_gnlse(..., nonlinear_prefactor="maxwell_1d")` applies the full unidirectional prefactor $p(\Omega) = \omega^2 k_0 / (\omega_0^2 k_d(\omega))$ evaluated with the discrete Yee wavenumber $k_d(\omega)$.
#

# %% [markdown]
# ---
#
# ## 5. Dissecting the Residual in a Controlled Host
#
# The diamond runs give one Maxwell–GNLSE gap, with every mechanism acting at once. To take that gap apart we use a **controlled host** where each mechanism can be switched and scanned cheaply: $N = 1$ to $3$ solitons at $T_0 = 15$, $30$ and $60\;\mathrm{fs}$, many passes through a $23\,T_0$ box, and many seeds of the same physics. Every result in Sections 5 and 6.1–6.3 comes from this host; Section 6.4 returns to diamond.
#
# ### 5.1 The controlled host
#
# A lossless single-pole Lorentz medium (Chapter 2, Tutorial 2.1),
#
# $$
# \varepsilon(\omega) = \varepsilon_\infty + \frac{\Delta\varepsilon\,\omega_p^2}{\omega_p^2 - \omega^2}, \qquad \omega_p = 2\pi f_p,
# $$
#
# with $f_p = 120\;\mathrm{THz}$ and the carrier at $f_0 = 200\;\mathrm{THz}$, on the upper polariton branch where $n(\omega)$ gives strong anomalous dispersion, and silica-like Raman parameters $f_R = 0.18$, $\tau_1 = 12.2\;\mathrm{fs}$, $\tau_2 = 32\;\mathrm{fs}$ [3, 4]. It is strongly dispersive near its pole ($n_g/n_0 = 2.18$), which makes the shock-factor and launch effects large and easy to measure. Figure `05_controlled_host_dispersion.png` compares its continuous and discrete dispersion; the code cell prints its parameters (`data/batch/nlg30abx_summary.json`) and the grid of the three study runs.

# %%
batch_files = {
    15: "batch/nlg15bx_summary.json",
    30: "batch/nlg30abx_summary.json",
    60: "batch/nlfast60_summary.json",
}
print(
    "\n=== Controlled host: periodic box & FIT grid across T0 (data/batch/*.json) ==="
)
print(
    f"{'T0 [fs]':>7} | {'Req. m':>6} | {'Eff. m':>8} | {'Nz':>5} | {'L_dom [µm]':>10} | "
    f"{'Passes':>6} | {'Steps/pass':>10} | {'Total steps':>11} | {'dt [fs]':>8} | {'Cells/lambda':>12}"
)
print("-" * 108)
for t0_fs, brel in batch_files.items():
    bdata = load_json(brel)
    case_key = bdata["reference_case_id"]
    cparams = bdata["cases"][case_key]["parameters"]
    cgrid = bdata["cases"][case_key]["grid"]
    req_m_val = cgrid["box_t0_multiple"]
    req_m_str = f"{req_m_val:6.1f}" if req_m_val is not None else f"{'3 L_D':>6s}"
    print(
        f"{t0_fs:7d} | {req_m_str} | {cgrid['box_t0_effective']:8.3f} | "
        f"{cgrid['Nz']:5d} | {cgrid['L_dom_m'] * 1e6:10.3f} | {cgrid['n_passes']:6d} | "
        f"{cgrid['steps_per_pass']:10d} | {cgrid['total_steps']:11d} | "
        f"{cparams['dt_fs']:8.5f} | {cgrid['cells_per_wavelength_in_medium']:12.2f}"
    )

# %%
show_figure("05_controlled_host_dispersion.png")

b30 = load_json("batch/nlg30abx_summary.json")
p30 = b30["cases"][b30["reference_case_id"]]["parameters"]

print(
    "\n=== Controlled single-pole Lorentz host parameters (data/batch/nlg30abx_summary.json) ==="
)
print(
    f"  eps_inf                   : {p30['eps_inf']}\n"
    f"  delta_eps                 : {p30['delta_eps']}\n"
    f"  Lorentz pole f_p          : {p30['f_p_hz'] * 1e-12:.1f} THz\n"
    f"  Carrier frequency f0      : {p30['f0_hz'] * 1e-12:.1f} THz (lambda_0 = {p30['wavelength_um']:.4f} µm)\n"
    f"  Phase index n0 at f0      : {p30['n_f0']:.4f} (eps(f0) = {p30['eps_f0_lossless']:.4f})\n"
    f"  Group index n_g           : discrete = {p30['n_g']:.6f}, continuous = {p30['n_g_cont']:.6f}\n"
    f"  Group velocity v_g        : discrete = {p30['vg_m_s']:.2f} m/s, continuous = {p30['vg_cont_m_s']:.2f} m/s\n"
    f"  GVD beta2 at f0           : discrete = {p30['beta2_s2_m'] * 1e24:.6f} ps^2/m, "
    f"continuous = {p30['beta2_cont_s2_m'] * 1e24:.6f} ps^2/m "
    f"(rel. diff = {p30['beta2_rel_diff_vs_cont'] * 100:.4f}%)\n"
    f"  TOD beta3 at f0           : discrete = {p30['beta3_s3_m'] * 1e36:.6f} ps^3/m, "
    f"continuous = {p30['beta3_cont_s3_m'] * 1e36:.6f} ps^3/m\n"
    f"  Kerr chi3                 : {p30['chi3_m2_v2']:.3e} m^2/V^2 (n2 = {p30['n2_m2_w']:.6e} m^2/W, "
    f"gamma = {p30['gamma_w_m']:.6e} W^-1 m^-1)\n"
    f"  Raman parameters          : f_R = {p30['f_R_raman']:.2f}, "
    f"tau_1 = {p30['tau_1_s'] * 1e15:.1f} fs, tau_2 = {p30['tau_2_s'] * 1e15:.1f} fs"
)

# %% [markdown]
# ---
#
# ### 5.2 Soliton dynamics in the controlled host
#
# **Fundamental soliton ($N = 1$) with Raman at $T_0 = 30\;\mathrm{fs}$.**
#
# When a fundamental soliton ($N = 1$) propagates in the presence of delayed Raman scattering ($f_R = 0.18$), intrapulse stimulated Raman scattering transfers energy continuously from the high-frequency (blue) wing of the pulse spectrum to its low-frequency (red) wing [3, 6]. As shown in Figure `06_controlled_host_evolution_N1_T30.png`:
#
# - The pulse preserves a single localized $\mathrm{sech}^2$ temporal intensity profile across all $12\,L_D$ of propagation while its spectral centroid shifts monotonically toward lower frequencies (the **soliton self-frequency shift**, SSFS).
# - Because the medium has anomalous dispersion ($\beta_2 < 0$), the red-shifting soliton slows down ($v_g$ decreases with decreasing frequency), tracing a parabolic delay trajectory in the co-moving frame $T = t - z/v_g(\omega_0)$.
# - Notice the structural sampling difference between the two solvers: the GNLSE integrates along $z$ and records the complex envelope continuously at arbitrary $z$ planes, whereas the periodic-box Maxwell simulation integrates in time $t$ and samples the optical field at the fixed probe $z_c$ once per periodic box transit (spacing $L$).
#
# **Higher-order solitons ($N = 2$ and $N = 3$) at $T_0 = 60\;\mathrm{fs}$: compression and fission.**
#
# For higher-order solitons ($N = 2$ and $N = 3$ at $T_0 = 60\;\mathrm{fs}$, shown in Figures `07_controlled_host_fission_N2_N3.png` and `08_controlled_host_temporal_N3.png`):
#
# 1. **Self-compression:** During the initial fraction of a dispersion length, self-phase modulation (SPM) broadens the spectrum and generates a positive frequency chirp across the central peak; anomalous GVD ($\beta_2 < 0$) compresses this chirped peak in time, producing a sharp rise in peak intensity.
# 2. **Soliton fission:** In an unperturbed NLSE ($\beta_3 = 0, f_R = 0$, no self-steepening), an integer-$N$ soliton would breathe periodically with period $z_0 = (\pi/2)L_D$. In the presence of third-order dispersion ($\beta_3$), self-steepening, and stimulated Raman scattering, the compressed pulse breaks apart (**fissions**) near the point of maximum compression into $N$ distinct fundamental solitons [1, 6].
# 3. **Raman-driven separation and deceleration:** Because the constituent fundamental solitons emerge with different peak powers and durations, and the Raman SSFS rate scales as $T_0^{-4}$, the most intense, shortest-duration constituent soliton experiences the strongest red-shift and the largest group-delay deceleration, cleanly separating from the weaker soliton components in both time and frequency.
#
# The evolution maps (`data/evolution/*.json`) are produced by `run_evolution.py`. If the evolution JSON files are present in `data/evolution/`, the code cell below prints their per-arm wall times and energy drifts; otherwise it prints a `SKIP` notice along with the committed $N = 1$ batch wall times and energy drifts.

# %%
show_figure("06_controlled_host_evolution_N1_T30.png")
show_figure("07_controlled_host_fission_N2_N3.png")
show_figure("08_controlled_host_temporal_N3.png")

evo_dir = DATA_DIR / "evolution"
evo_files = sorted(evo_dir.glob("*.json")) if evo_dir.exists() else []
if evo_files:
    print(
        "\n=== Evolution Runs: Per-Arm Wall Times & Energy Drifts (data/evolution/*.json) ==="
    )
    for ef in evo_files:
        edata = json.loads(ef.read_text(encoding="utf-8"))
        print(f"File: {ef.name}")
        for k, v in edata.items():
            if isinstance(v, dict) and "wall_time_s" in v and "energy_drift" in v:
                print(
                    f"  {k}: wall_time_s={v['wall_time_s']}, energy_drift={v['energy_drift']}"
                )
else:
    print(
        "\nSKIP: data/evolution/*.json not present in checkout "
        "(evolution maps are produced by run_evolution.py)."
    )

print(
    "\n=== Committed Batch N=1 Runs: Wall Times & Max Relative Energy Drifts (T0 = 30, 60 fs) ==="
)
for t0_fs in (30, 60):
    bdata = load_json(batch_files[t0_fs])
    row = bdata["sweep_table"][0]
    wt = row["wall_time_breakdown_s"]
    print(
        f"  T0 = {t0_fs:2d} fs : Maxwell M0 = {wt['maxwell_M0']:6.2f} s "
        f"(max |dU/U0| = {row['energy_drift_M0_max_abs_rel']:.4e}), "
        f"Maxwell M1 = {wt['maxwell_M1']:6.2f} s "
        f"(max |dU/U0| = {row['energy_drift_M1_max_abs_rel']:.4e}), "
        f"GNLSE G1 = {wt['gnlse_G1']:5.2f} s"
    )

# %% [markdown]
# ---
#
# ### 5.3 The SSFS scale $s$, baseline subtraction, and the unseeded error cancellation
#
# Even when $f_R = 0$ (no Raman scattering), the full-Maxwell run `M0` exhibits a non-zero spectral centroid shift $\Delta f_{\mathrm{M0}}$ from the very first pass (caused by the linear launch in a Kerr medium, analyzed in Section 5.4). To isolate the **Raman-induced** self-frequency shift from this $f_R = 0$ Kerr offset, we subtract the $f_R = 0$ baseline in both models before computing the least-squares through-origin scale factor $s$ across passes $k = 1, \dots, n_{\mathrm{passes}}$:
#
# $$
# \boxed{s = \frac{\sum_{k=1}^{n_{\mathrm{passes}}} x_k y_k}{\sum_{k=1}^{n_{\mathrm{passes}}} x_k^2}, \qquad y_k = \Delta f_{\mathrm{M1}}(z_k) - \Delta f_{\mathrm{M0}}(z_k), \quad x_k = \Delta f_{\mathrm{G}}(z_k) - \Delta f_{\mathrm{G0}}(z_k),}
# $$
#
# where $\Delta f_{\mathrm{G0}}$ is the $f_R = 0$ GNLSE run using the same self-steepening prefactor as $\Delta f_{\mathrm{G}}$.
#
# Comparing the unseeded and pass-1-seeded rows in the tables printed below reveals an important physical subtlety (`NOTES_raman_weight.md` item 7):
#
# - In the **unseeded comparison with the standard shock term** (`Gmap`, shock factor $+1$), $s$ satisfies the $2\;\%$ agreement criterion at all three pulse durations ($T_0 = 15, 30\text{ and }60\;\mathrm{fs}$).
# - However, when the unseeded GNLSE uses the physically derived 1D Maxwell shock prefactor (`Gmap_mx`, shock factor $2 - n_g/n_0 = -0.178$ with $n_0 = 1.5$ and $n_g = 3.267$ (`data/batch/nlg30abx_summary.json`)), the GNLSE Raman shift increases and the unseeded scale $s$ drops below unity at $T_0 = 15\;\mathrm{fs}$.
# - **Why?** The $2\;\%$ agreement of the unseeded standard-shock run is an **error cancellation**: using the wrong shock coefficient (the standard $+1$ factor instead of the host shock factor $2 - n_g/n_0$) lowers the GNLSE SSFS by roughly the same amount as the linear-launch deficit lowers the Maxwell SSFS! When we eliminate the launch mismatch by seeding the GNLSE directly with Maxwell's recorded pass-1 field (`data/study/seeded_summary.json`), `maxwell_1d` tracks Maxwell's subsequent per-pass Raman increments within the $2\;\%$ agreement criterion at every $T_0$ (see the table below), while the standard $+1$ shock term over-predicts them.
#
# Figure `09_ssfs_rate_vs_T0.png` and the code cell below print the complete SSFS scale tables across $T_0 = 15, 30\text{ and }60\;\mathrm{fs}$, confirm the algebraic equivalence of the $w = 2/3$ and $(\gamma_{\mathrm{eff}}, f_{\mathrm{eff}})$ mappings to machine precision, and verify the $T_0^{-4}$ scaling of the SSFS rate.

# %%
show_figure("09_ssfs_rate_vs_T0.png")

m_traces = load_json("study/maxwell_fast_traces.json")
map_check = load_json("study/mapping_check.json")
seeded_sum = load_json("study/seeded_summary.json")
derived_nums = load_derived_numbers()
if derived_nums is not None:
    print("\n=== Precomputed Derived Numbers (figures/derived_numbers.json) ===")
    for dk, dv in derived_nums.items():
        print(f"  {dk}: {dv}")

print(
    "\n=== Unseeded Baseline-Subtracted SSFS Scale s = sum(x*y)/sum(x^2) (data/study/*.json) ==="
)
print(
    f"Mapping parameters: f_R = {map_check['f_R']:.2f} -> "
    f"f_eff = {map_check['f_R_eff']:.4f}, gamma_scale = {map_check['gamma_scale']:.2f}"
)
print(
    f"{'T0 [fs]':>7} | {'M0 final [THz]':>14} | {'M1-M0 final [THz]':>17} | "
    f"{'s vs G1 (w=1)':>13} | {'s vs G23 (w=2/3)':>16} | "
    f"{'s vs Gmap (std)':>15} | {'final Gmap':>10} | "
    f"{'s vs Gmap_mx':>12} | {'final Gmap_mx':>13} | {'Rate [THz/mm]':>13}"
)
print("-" * 142)

t0_list_num = []
ssfs_rates_thz_mm = []
max_g23_vs_gmap_diff = 0.0

for t0_str in ("15", "30", "60"):
    tr = m_traces[t0_str]
    mc = map_check["pass_df_thz"][f"T0_{t0_str}fs"]
    z_mm = np.asarray(tr["z_um"], dtype=float) * 1e-3
    m0 = np.asarray(tr["M0_thz"], dtype=float)
    m1 = np.asarray(tr["M1_thz"], dtype=float)
    g0 = np.asarray(tr["G_G0_thz"], dtype=float)
    g1 = np.asarray(tr["G_G1_thz"], dtype=float)
    g23 = np.asarray(tr["G23"], dtype=float)
    g0_mc = np.asarray(mc["G0"], dtype=float)
    gmap = np.asarray(mc["Gmap"], dtype=float)
    g0_mx = np.asarray(mc["G0_mx"], dtype=float)
    gmap_mx = np.asarray(mc["Gmap_mx"], dtype=float)

    max_g23_vs_gmap_diff = max(max_g23_vs_gmap_diff, float(np.max(np.abs(g23 - gmap))))

    y = m1 - m0
    x_g1 = g1 - g0
    x_g23 = g23 - g0
    x_gmap = gmap - g0_mc
    x_gmap_mx = gmap_mx - g0_mx

    s_g1 = least_squares_s(y, x_g1)
    s_g23 = least_squares_s(y, x_g23)
    s_gmap = least_squares_s(y, x_gmap)
    s_gmap_mx = least_squares_s(y, x_gmap_mx)
    fin_gmap = float(y[-1] / x_gmap[-1])
    fin_gmap_mx = float(y[-1] / x_gmap_mx[-1])

    rate_m1_m0 = float(abs(y[-1]) / z_mm[-1])
    t0_list_num.append(float(t0_str))
    ssfs_rates_thz_mm.append(rate_m1_m0)

    print(
        f"{t0_str:>7s} | {m0[-1]:+14.3f} | {y[-1]:+17.3f} | "
        f"{s_g1:13.3f} | {s_g23:16.3f} | "
        f"{s_gmap:15.3f} | {fin_gmap:10.3f} | "
        f"{s_gmap_mx:12.3f} | {fin_gmap_mx:13.3f} | {rate_m1_m0:13.3f}"
    )

rate_slope = float(np.polyfit(np.log(t0_list_num), np.log(ssfs_rates_thz_mm), 1)[0])
print(
    f"\nMax |G23(w=2/3) - Gmap(gamma_eff, f_eff)| across all passes: {max_g23_vs_gmap_diff:.2e} THz"
)
print(
    f"Fitted log-log SSFS rate slope vs T0: {rate_slope:.3f} (analytic Gordon scaling guide: -4)"
)

print(
    "\n=== Steady-State Raman Init (M1s) & Pass-1-Seeded GNLSE Scale s (data/study/seeded_summary.json) ==="
)
print(
    f"{'T0 [fs]':>7} | {'Unseeded M1z vs Gmap':>20} | {'Unseeded M1s vs Gmap':>20} | "
    f"{'Unseeded M1s vs Gmap_mx':>23} | {'Seeded raw maxwell_1d':>21} | {'Seeded raw std shock':>20}"
)
print("-" * 124)
for t0_str in ("15", "30", "60"):
    sd = seeded_sum[f"T0_{t0_str}fs"]["pass_df_thz"]
    m0 = np.asarray(sd["M0"], dtype=float)
    m1z = np.asarray(sd["M1z"], dtype=float)
    m1s = np.asarray(sd["M1s"], dtype=float)
    g0 = np.asarray(sd["G0"], dtype=float)
    gmap = np.asarray(sd["Gmap"], dtype=float)
    g0_mx = np.asarray(sd["G0_mx"], dtype=float)
    gmap_mx = np.asarray(sd["Gmap_mx"], dtype=float)

    s_m1z_gmap = least_squares_s(m1z - m0, gmap - g0)
    s_m1s_gmap = least_squares_s(m1s - m0, gmap - g0)
    s_m1s_gmap_mx = least_squares_s(m1s - m0, gmap_mx - g0_mx)

    # Pass-1-seeded increments: M1z(k) - M1z(1) for k >= 2 vs seeded GNLSE shifts
    dm1z_inc = m1z[1:] - m1z[0]
    g_seed_mx = np.asarray(sd["G_seed_M1z_maxwell_1d"], dtype=float)
    g_seed_sh = np.asarray(sd["G_seed_M1z_shock"], dtype=float)
    s_seed_mx = least_squares_s(dm1z_inc, g_seed_mx)
    s_seed_sh = least_squares_s(dm1z_inc, g_seed_sh)

    print(
        f"{t0_str:>7s} | {s_m1z_gmap:20.3f} | {s_m1s_gmap:20.3f} | "
        f"{s_m1s_gmap_mx:23.3f} | {s_seed_mx:21.3f} | {s_seed_sh:20.3f}"
    )

# %% [markdown]
# ---
#
# ### 5.4 Where the controlled-host models part ways: the Kerr launch shift
#
# At $T_0 = 15\;\mathrm{fs}$ ($3$ optical cycles at $f_0 = 200\;\mathrm{THz}$), the unseeded comparison between linearly launched full Maxwell (`launch="spectral"`) and the mapped `maxwell_1d` GNLSE yields $s = 0.897$ (linear launch, 15 fs; `data/study/kerr_a1_ks0.json`). Systematic ablations in `studies/nonlinear-periodic-soliton/NOTES_raman_weight.md` trace this discrepancy to three distinct physical mechanisms.
#
# **Kerr launch shift: initial-value problem in $t$ vs initial-value problem in $z$.**
#
# Consider the canonical fundamental NLSE soliton solution:
#
# $$
# A(z, T) = \sqrt{I_0}\,\mathrm{sech}\!\left(\frac{T}{T_0}\right) \exp\!\left(i\,\frac{\gamma I_0}{2}\,z\right).
# $$
#
# Because of the nonlinear Kerr phase $\phi_{\mathrm{NL}}(z) = \gamma I_0 z / 2$, the soliton's spatial wavenumber at a fixed optical frequency $\omega$ is shifted above the linear dispersion curve by $\Delta k_{\mathrm{NL}} = +\gamma I_0 / 2$:
#
# $$
# k_{\mathrm{sol}}(\omega) = k_{\mathrm{lin}}(\omega) + \frac{\gamma I_0}{2}.
# $$
#
# Now recall the contrast established in Section 2.1 between how the two initial-value problems are initialized:
#
# - **The GNLSE** is an initial-value problem in $z$ (fixes $\omega$, assigns $k$): it is initialized at $z = 0$ with a prescribed temporal spectrum $\tilde{A}(0, \Omega)$ centered at $\omega_0$, and immediately acquires the nonlinear wavenumber $k_{\mathrm{lin}}(\omega) + \gamma I_0 / 2$ as it steps forward in $z$.
# - **Full Maxwell** is an initial-value problem in $t$ on the periodic ring of Section 2.1 (fixes $k_m = 2\pi m / L$, assigns $\omega$): when the linear spectral launch (`ks = 0`) assigns each spatial ring mode $k_m$ its **linear** dispersion frequency $\omega_{\mathrm{lin}}(k_m)$, inverting the soliton dispersion relation $k_{\mathrm{lin}}(\omega_{\mathrm{sol}}) + \gamma I_0 / 2 = k_m$ shows that the launched soliton actually oscillates at a carrier frequency lowered by
#
# $$
# \boxed{\Delta\omega_{\mathrm{launch}} = -v_g \frac{\gamma I_0}{2}, \qquad \Delta f_{\mathrm{launch}} = -\frac{v_g \gamma I_0}{4\pi}.}
# $$
#
# Because $I_0 = |\beta_2| / (\gamma T_0^2) \propto T_0^{-2}$, this Kerr launch red-shift grows quadratically as $T_0$ decreases! Launching at a red-shifted carrier in a strongly dispersive Lorentz medium alters both the local dispersion and the effective soliton order $N$, reducing the pass-1 peak intensity and slowing the subsequent $T_0^{-4}$ Raman shift.
#
# Three nonlinear launch remedies were tested (`NOTES_raman_weight.md` items 5, 9, 10):
#
# 1. **Uniform $k$-shifted soliton launch (`ks = 1`):** Shifts all periodic-box mode frequencies according to $k_d(\omega_m) + \gamma I_0 / 2 = k_m$. As printed below from `data/study/soliton_shift_check.json`, the measured pass-1 centroid change matches the analytical prediction $v_g \gamma I_0 / (4\pi)$ closely (see the table below).
# 2. **One-pass GNLSE nonlinear-ridge launch (`gnl1`, recommended):** Extracts the mode-dependent nonlinear phase $\psi(\Omega)$ accumulated over a single box transit $L$ of the `maxwell_1d` + quintic GNLSE at $f_R = 0$, and sets each box mode's frequency from the nonlinear dispersion relation $k_{\mathrm{lab}}(\omega) = k_d(\omega) + \psi(\omega - \omega_0)/L$ with Jacobian weight $d\omega / dk_{\mathrm{lab}}$. Because `gnl1` requires only one fast 1D GNLSE transit, it is the recommended practical launch for full-Maxwell soliton studies.
# 3. **Iterative Maxwell fixed-point eigen-launch (`eig`):** Refines the launched envelope and phase $\psi(\Omega)$ over band-limited full-Maxwell pass-1 fixed-point iterations at $f_R = 0$, then seeds both Maxwell and the GNLSE from the identical stationary input envelope $A_0(T)$.
#
# The code cell below prints the predicted vs measured Kerr launch shift (`soliton_shift_check.json`), the linear launch ablations (`launch_T0_*fs.json`), and the amplitude and resolution scans (`kerr_*.json`).

# %%
shift_chk = load_json("study/soliton_shift_check.json")
print(
    "\n=== Kerr Launch Frequency Shift: Predicted v_g*gamma*I0/(4*pi) vs Measured (soliton_shift_check.json) ==="
)
for k_tag, srow in shift_chk.items():
    print(
        f"  {k_tag}: predicted = {srow['pred_vg_kshift_over_2pi_thz']:+.4f} THz, "
        f"measured pass-1 centroid shift = {srow['meas_dfc_change_pass1_thz']:+.4f} THz "
        f"(ratio = {srow['ratio']:.4f})"
    )

print(
    "\n=== Linear Spectral Launch Ablations: s vs Gmap_mx and M0 Pass-1 Offset (launch_T0_*fs.json) ==="
)
l_files = {t0: load_json(f"study/launch_T0_{t0}fs.json") for t0 in (15, 30, 60)}
print(
    f"{'Launch variant':<20} | {'s (15 fs)':>9} | {'s (30 fs)':>9} | {'s (60 fs)':>9} | "
    f"{'M0 pass-1 dfc [GHz] (15 / 30 / 60 fs)':>38}"
)
print("-" * 98)
for lvar in l_files[15]["launch_variants"]:
    s_vals = []
    m0_ghz = []
    for t0 in (15, 30, 60):
        pdf = l_files[t0]["pass_df_thz"]
        y = np.asarray(pdf[f"M1_{lvar}"], dtype=float) - np.asarray(
            pdf[f"M0_{lvar}"], dtype=float
        )
        x = np.asarray(pdf["Gmap_mx"], dtype=float) - np.asarray(
            pdf["G0_mx"], dtype=float
        )
        s_vals.append(least_squares_s(y, x))
        m0_ghz.append(float(pdf[f"M0_{lvar}"][0]) * 1e3)
    print(
        f"{lvar:<20} | {s_vals[0]:9.3f} | {s_vals[1]:9.3f} | {s_vals[2]:9.3f} | "
        f"{m0_ghz[0]:+8.0f} / {m0_ghz[1]:+8.0f} / {m0_ghz[2]:+8.0f}"
    )

print(
    "\n=== Amplitude & Resolution Scan at T0 = 15 fs, f_R = 0 vs G0_mx (data/study/kerr_*.json) ==="
)
print(
    f"{'Tag':<18} | {'dx [nm]':>7} | {'Courant':>7} | {'Amp a':>7} | {'ks':>5} | "
    f"{'Peak gap':>9} | {'BL gap':>9} | {'Pass-1 dfc [THz]':>16}"
)
print("-" * 100)
kerr_scan_tags = (
    "kerr_a0.0001_ks0.json",
    "kerr_dx12.5_a0.0001_ks0.json",
    "kerr_a0.25_ks0.json",
    "kerr_a0.5_ks0.json",
    "kerr_a1_ks0.json",
    "kerr_a1.5_ks0.json",
    "kerr_a1_ks0.626.json",
    "kerr_a1_ks1.json",
    "kerr_dx12.5_ks0.json",
    "kerr_dx12.5_ks1.json",
    "kerr_dx50_ks0.json",
    "kerr_c0.45_ks0.json",
)
for fname in kerr_scan_tags:
    kd = load_json(f"study/{fname}")
    kp = kd["params"]
    m0_d = kd["maxwell"]["M0"]
    g0_mx_ipk = kd["pass_i_peak_w_m2"]["G0_mx"][0]
    pk_gap = float(kd["compare"]["peak_rel"]["G0_mx"][0])
    bl_gap = float(m0_d["i_peak_bandlimited"] / g0_mx_ipk - 1.0)
    dfc_1 = float(kd["compare"]["dfc_thz"]["G0_mx"][0])
    print(
        f"{kd['tag']:<18} | {kp['dx_nm']:7.1f} | {kp['courant']:7.2f} | "
        f"{kp['amp_scale']:7.4f} | {kp['k_shift_soliton']:5.3f} | "
        f"{pk_gap:+9.4f} | {bl_gap:+9.4f} | {dfc_1:+16.4f}"
    )

# %% [markdown]
# ---
#
# ### 5.5 Cascaded third-harmonic generation as a self-defocusing quintic term
#
# In full Maxwell, cubing the real optical field $E(z, t) = \operatorname{Re}[E_1 e^{i(\omega_0 t - k_1 z)}]$ produces a source polarization at the third harmonic $3\omega_0$ with amplitude $\frac{1}{4}\varepsilon_0 \chi^{(3)} E_1^3$. Because $3\omega_0$ lies well above the Lorentz pole on the upper polariton branch, the third harmonic is strongly phase-mismatched with respect to the fundamental soliton:
#
# $$
# \Delta k = 3 k_d(\omega_0) - k_d(3\omega_0) < 0.
# $$
#
# In the undepleted, large-phase-mismatch limit ($|\Delta k| L_D \gg 1$), the third-harmonic field is a **phase-locked bound wave** that travels with the fundamental envelope without free walk-off:
#
# $$
# E_3 = \frac{\kappa E_1^3}{\Delta k}, \qquad \kappa = \frac{9 \omega_0^2 \chi^{(3)}}{8 k_3 c^2}, \qquad k_3 = k_d(3\omega_0).
# $$
#
# Beating this locked third-harmonic wave $E_3 e^{3i\omega_0 t}$ against the conjugate fundamental $\frac{3}{4}\varepsilon_0 \chi^{(3)} E_1^{*2} E_3$ feeds back into the fundamental frequency $\omega_0 = 3\omega_0 - \omega_0 - \omega_0$. Relative to the primary Kerr polarization $\frac{3}{4}\varepsilon_0 \chi^{(3)} |E_1|^2 E_1$, the cascaded $\chi^{(3)}:\chi^{(3)}$ back-action modifies the effective Kerr coefficient at the pulse peak by the dimensionless ratio
#
# $$
# \boxed{r_3 = \frac{E_3}{E_1}\bigg|_{\mathrm{peak}} = \frac{9 \omega_0^2 \chi^{(3)} E_0^2}{8 k_3 c^2 \Delta k} = \left|\frac{E_3}{E_1}\right|\operatorname{sign}(\Delta k) < 0.}
# $$
#
# Because $\Delta k < 0$, $r_3 < 0$: cascaded third-harmonic generation acts as a **self-defocusing quintic nonlinearity** proportional to $|A|^4 A$, which enters the GNLSE nonlinear response via
#
# $$
# \boxed{R * |A|^2 \longrightarrow R * |A|^2 + c_5 |A|^4, \qquad c_5 = \frac{r_3}{I_0} < 0.}
# $$
#
# Integrating $|E_3(T)|^2 \propto \mathrm{sech}^6(T/T_0)$ relative to $|E_1(T)|^2 \propto \mathrm{sech}^2(T/T_0)$ predicts the locked third-harmonic energy fraction
#
# $$
# \frac{U_{3\omega_0}}{U_{\omega_0}} = \frac{\int_{-\infty}^{\infty}\mathrm{sech}^6(\tau)\,d\tau}{\int_{-\infty}^{\infty}\mathrm{sech}^2(\tau)\,d\tau}\,r_3^2.
# $$
#
# The code cell below reads `r3_disc`, `c5_disc`, and the predicted vs measured $3\omega_0$ energy fractions from `data/study/kerr_*.json` and `data/study/gnl_T*.json`.

# %%
print(
    "\n=== Cascaded Third-Harmonic Generation: r3, Quintic c5, and 3*w0 Energy Fraction ==="
)
print(
    f"{'Case / Tag':<18} | {'T0 [fs]':>7} | {'Amp a':>6} | {'dk_disc [rad/um]':>16} | "
    f"{'r3_disc':>10} | {'c5_disc [m^2/W]':>15} | {'Pred 3w0 frac':>13} | {'Meas 3w0 frac':>13}"
)
print("-" * 116)
thg_files = (
    "kerr_a0.25_ks0.json",
    "kerr_a0.5_ks0.json",
    "kerr_a1_ks0.json",
    "kerr_a1.5_ks0.json",
    "kerr_T30_ks0.json",
    "kerr_T60_ks1.json",
)
for fname in thg_files:
    kd = load_json(f"study/{fname}")
    kp = kd["params"]
    kder = kd["derived"]
    m0_th = kd["maxwell"]["M0"]["th_fraction"]
    print(
        f"{kd['tag']:<18} | {kp['t0_fs']:7.1f} | {kp['amp_scale']:6.2f} | "
        f"{kder['dk_disc'] * 1e-6:16.4f} | {kder['r3_disc']:+10.5f} | "
        f"{kder['c5_disc']:+15.4e} | {kder['f_th_pred_disc']:13.3e} | {m0_th:13.3e}"
    )

# %% [markdown]
# ---
#
# ### 5.6 The propagation residual at $15\;\mathrm{fs}$ ($T_0 = 3$ optical cycles)
#
# Combining the nonlinear launch corrections (Section 5.4) with the cascaded-THG quintic term (Section 5.5) yields the complete short-pulse error budget shown in Figure `10_error_budget_15fs.png` and printed in the table below:
#
# - Starting from the linear spectral launch (`ks = 0`), the baseline-subtracted SSFS scale against the mapped `maxwell_1d` GNLSE is $s = 0.897$ (linear launch, 15 fs; `data/study/kerr_a1_ks0.json`).
# - Replacing the linear launch by the matched fixed-point eigen-launch (`eig`) raises the scale to $s = 0.950$ and $0.965$ (matched launch without / with the quintic term, 15 fs; `data/study/gnl_T15_bl.json`).
# - At $T_0 = 30\;\mathrm{fs}$ and $T_0 = 60\;\mathrm{fs}$, both the recommended one-pass `gnl1` launch and the `eig` launch satisfy the $2\;\%$ agreement criterion with or without the quintic term (see the table printed below).
# - At $T_0 = 15\;\mathrm{fs}$ ($3$ optical cycles), after accounting for both the launch shift and the cascaded-THG quintic term, there remains a propagation residual about 3.5 % at 15 fs (1 - 0.965).
#
# Crucially, the ablations in `NOTES_raman_weight.md` (items 5, 9, 10) rule out numerical discretization and initialization artifacts as the source of this remaining $15\;\mathrm{fs}$ residual:
#
# 1. **Not the spatial or temporal grid:** Halving $\Delta x$ and $\Delta t$, doubling $\Delta x$, or halving the Courant number leaves the pass-1 peak gap and centroid offset virtually unchanged (`NOTES_raman_weight.md` item 9, printed in the table in Section 5.4 above).
# 2. **Not the initial Raman state:** Initializing the Raman oscillator at its steady state (`raman_init="steady"`) is already included in all `M1` runs of tests C, D, and E (`NOTES_raman_weight.md` item 5).
# 3. **Not the launch:** With the `eig` fixed-point launch, the pass-1 centroid offset between `M0` and `G0_mx_q` is reduced to a few gigahertz and the Hilbert peak gap to a fraction of a percent, yet the GNLSE pulse started from Maxwell's own stationary fixed-point envelope drifts in peak intensity over one pass (`NOTES_raman_weight.md` item 10). At $3$ optical cycles, full Maxwell and the envelope GNLSE have slightly different stationary soliton profiles.
#
# **What is left?** Section 6 takes this residual apart: a field-resolved forward model rules out the envelope approximation (6.1), exact lattice references rule out the FIT update (6.2), and the locked backward-projected field dropped by every forward model closes it (6.3).

# %%
show_figure("10_error_budget_15fs.png")

print(
    "\n=== Matched Launch (ks=0, ks=1, gnl1, eig) & Quintic Error Budget (data/study/kerr_*.json, gnl_T*.json) ==="
)
print(
    f"{'T0 [fs]':>7} | {'Launch':<8} | {'Peak vs G0_mx':>13} | {'Peak vs G0_mx_q':>15} | "
    f"{'BL vs G0_mx_q':>13} | {'dfc [THz]':>10} | {'s (no q)':>9} | {'s (+ q)':>9} | {'Residual 1-(s+q)':>16}"
)
print("-" * 120)

kerr_launch_map = {
    (15, "ks=0"): "study/kerr_a1_ks0.json",
    (15, "ks=1"): "study/kerr_a1_ks1.json",
    (30, "ks=0"): "study/kerr_T30_ks0.json",
    (30, "ks=1"): "study/kerr_T30_ks1.json",
    (60, "ks=1"): "study/kerr_T60_ks1.json",
}

for t0 in (15, 30, 60):
    for ks_label in ("ks=0", "ks=1"):
        if (t0, ks_label) not in kerr_launch_map:
            continue
        kd = load_json(kerr_launch_map[(t0, ks_label)])
        cmp_d = kd["compare"]
        m0_d = kd["maxwell"]["M0"]
        g0_mx_q_ipk = kd["pass_i_peak_w_m2"]["G0_mx_q"][0]
        pk_mx = float(cmp_d["peak_rel"]["G0_mx"][0])
        pk_mx_q = float(cmp_d["peak_rel"]["G0_mx_q"][0])
        bl_mx_q = float(m0_d["i_peak_bandlimited"] / g0_mx_q_ipk - 1.0)
        dfc = float(cmp_d["dfc_thz"]["G0_mx_q"][0])
        s_no_q = float(cmp_d["s_mx"])
        s_q = float(cmp_d["s_mx_q"])
        print(
            f"{t0:7d} | {ks_label:<8} | {pk_mx:+13.4f} | {pk_mx_q:+15.4f} | "
            f"{bl_mx_q:+13.4f} | {dfc:+10.4f} | {s_no_q:9.3f} | {s_q:9.3f} | "
            f"{(1.0 - s_q) * 100:15.2f}%"
        )

    gnl_d = load_json(f"study/gnl_T{t0}.json")
    gnl_bl_d = load_json(f"study/gnl_T{t0}_bl.json")
    for l_name, l_src in (
        ("gnl1", gnl_d["launches"]["gnl1"]),
        ("eig", gnl_bl_d["launches"]["eig"]),
    ):
        cmp_d = l_src["compare"]
        pk_mx = float(cmp_d["peak_gap"]["G0_mx"])
        pk_mx_q = float(cmp_d["peak_gap"]["G0_mx_q"])
        bl_mx_q = float(cmp_d["bl_gap"]["G0_mx_q"])
        dfc = float(cmp_d["dfc_thz"]["G0_mx_q"][0])
        s_no_q = float(cmp_d["s_mx"])
        s_q = float(cmp_d["s_mx_q"])
        print(
            f"{t0:7d} | {l_name:<8} | {pk_mx:+13.4f} | {pk_mx_q:+15.4f} | "
            f"{bl_mx_q:+13.4f} | {dfc:+10.4f} | {s_no_q:9.3f} | {s_q:9.3f} | "
            f"{(1.0 - s_q) * 100:15.2f}%"
        )

# %% [markdown]
# ---
#
# ## 6. Closing the Residual: Exact Lattice and the Locked Backward Field
#
# Section 5.6 left $3.5\;\%$ of the $15\;\mathrm{fs}$ Raman shift unexplained after the launch and the cascaded third harmonic were accounted for. Three suspects remain: the envelope reduction of the GNLSE, the FIT update itself, and the unidirectional reduction shared by every forward model. We test them one at a time (`studies/nonlinear-periodic-soliton/NOTES_raman_weight.md`, items 11–12).
#
# ### 6.1 A field-resolved forward model: the envelope is not the cause
#
# Start from the exact 1D wave equation with the real-field nonlinearity of `KerrMaterial`,
#
# $$
# \partial_z^2\hat E + k^2(\omega)\hat E = -\mu_0\omega^2\hat P_{\mathrm{NL}}, \qquad P_{\mathrm{NL}} = \varepsilon_0\chi^{(3)}\left[(1 - f_R)E^2 + f_R\,h_R * E^2\right]E .
# $$
#
# Split $\hat E = F e^{-ikz} + B e^{+ikz}$, drop $B$ and $\partial_z^2 F$: this gives the **forward Maxwell equation (FME)**
#
# $$
# \partial_z\hat E = -ik_d(\omega)\hat E - iC(\omega)\hat P_{\mathrm{NL}}, \qquad C(\omega) = \frac{\mu_0\omega^2}{2k(\omega)} ,
# $$
#
# integrated for the real field $E(z, T)$ with the grid's own $k_d(\omega)$ (`mapping_check/fwd_field.py`). Nothing is cycle-averaged: the $3/4$ factor, the $2/3$ Raman weight, the shock term ($d\ln C/d\ln\omega = 2 - n_g/n$) and third-harmonic generation all come out of $E^3$ and $C(\omega)$ by themselves. On the Yee grid the consistent coupling is $C_{\mathrm{yee}}(\omega) = \mu_0 W^2\Delta z/(2\sin k_d\Delta z)$, which is $0.3\;\%$ larger than $C$ at the carrier.
#
# **Result.** At $15\;\mathrm{fs}$ the FME and the $p(\Omega)$ + quintic GNLSE agree on the Raman shift to $0.1\;\%$, but Maxwell differs from both by the same amount: $s(\mathrm{Maxwell}/\mathrm{FME}) = 0.965$, equal to $s(\mathrm{Maxwell}/\mathrm{GNLSE})$. The envelope reduction is accurate even at three optical cycles; the missing $3.5\;\%$ lies outside every forward model.
#
# ### 6.2 The FIT Kerr/Raman update is exact on the lattice
#
# Is it the solver, then? Eliminating $H$ from the FIT update gives, for every lattice mode $(\omega, K)$, the exact discrete relation
#
# $$
# W(\omega)^2\left[\varepsilon_d(\omega)E + p_{\mathrm{NL}}\right] = c^2 Q(K)^2 E, \qquad W = \tfrac{2}{\Delta t}\sin\tfrac{\omega\Delta t}{2}, \quad Q = \tfrac{2}{\Delta z}\sin\tfrac{K\Delta z}{2},
# $$
#
# so a polarization component drives the field $E = W^2 p/(c^2Q^2 - W^2\varepsilon_d)$ — a closed-form lattice Green function. Three single-mode experiments on `SolverFIT3D` test it (`mapping_check/lattice_kerr_check.py`, `data/study/lattice_full.json`), each with deliberately wrong variants that must fail (Figure `11_lattice_exactness_and_bfme.png` (a)):
#
# - **Locked third harmonic:** measured amplitude equals the exact lattice Green function to $2.4\times10^{-8}$; a one-step-lagged $P_{\mathrm{NL}}$ misses by $0.28$, the continuum Green function by $0.016$, an $\varepsilon_\infty\chi^{(3)}$ normalisation by $0.75$.
# - **Self-phase modulation:** the frequency shift agrees with the exact relation to $3.6\times10^{-8}$ at small amplitude ($6\times10^{-4}$ at the soliton amplitude, where truncated cascaded terms remain); dropping the $3/4$ misses by $0.25$, Raman weight $1$ instead of $2/3$ by $0.06$ ($f_R = 0.18$). The measured $\gamma_{\mathrm{eff}}/\gamma$ is $0.93993$, the prediction $1 - f_R/3 + f_R\operatorname{Re}H_d(2\omega_0)/3 = 0.93993$.
# - **Raman gain of a weak Stokes probe:** growth rates agree with the $2\times2$ Stokes/anti-Stokes lattice determinant to $10^{-4}$–$5\times10^{-3}$; the conjugate $H_d$ (wrong sign convention) misses by order one.
#
# **Verdict: the FIT update has no bias.** It realises the exact lattice equations for the third harmonic, the SPM shift (with the $2/3$ Raman weight) and the Raman gain.
#
# ### 6.3 The locked backward-projected field and the $\Delta n/(2n_0)$ bias
#
# The SPM test above also measures what forward models get wrong. Exact Maxwell gives $k = (\omega/c)\sqrt{\varepsilon + \Delta\varepsilon}$; every forward model (GNLSE, FME) keeps only the term linear in $\Delta\varepsilon$:
#
# $$
# k \approx \frac{\omega}{c}\left(n + \frac{\Delta\varepsilon}{2n} - \frac{\Delta\varepsilon^2}{8n^3}\right) \quad\Rightarrow\quad \frac{\text{forward-model error}}{\text{Kerr shift}} = \frac{\Delta\varepsilon}{4n^2} = \frac{\Delta n}{2n_0}.
# $$
#
# At the $15\;\mathrm{fs}$ soliton peak $\Delta n/n_0 = 1.46\;\%$, so forward models overstate the Kerr effect by $0.73\;\%$; the lattice measurement finds $0.71\;\%$. In the field picture the missing piece is the particular solution for $B$: the nonlinear polarization drives a backward-projected field
#
# $$
# B = -\frac{C(\omega)\,\hat P_{\mathrm{NL}}}{K(\omega) + k_d(\omega)},
# $$
#
# **locked** to the pulse (it travels with it; it is not a backward-travelling wave, and it is below the $10^{-3}$ floor of a backward-wave diagnostic). It also explains why Maxwell's locked third harmonic is $1.19\times$ the forward-only one: the exact Green function $1/(K^2 - k_3^2)$ has $K + k_3$ where the forward model has $2k_3$. Because the peak index change of an $N = 1$ soliton is $\Delta n = 1/(k_{\mathrm{vac}}L_D) \propto T_0^{-2}$, the bias grows as $T_0^{-2}$ — exactly like the deficit of Section 5.
#
# **BFME.** Adding $B$ to the field that drives $P_{\mathrm{NL}}$ (three fixed-point iterations) gives the backward-locked FME. Figure `11_lattice_exactness_and_bfme.png` (b): at $15\;\mathrm{fs}$ the Maxwell/BFME scale is $s = 0.997$ (continuous coupling) and $0.988$ (Yee coupling), against $0.965$ and $0.956$ for the FME. With the Yee coupling — the lattice-consistent one — Maxwell and BFME agree within $1.4\;\%$ at every $T_0$. **The $15\;\mathrm{fs}$ deficit was a modelling gap of the forward reductions, not a FIT error.** Rule of thumb: when $\Delta n/n_0$ exceeds about $0.5\;\%$, a forward model must carry the locked backward field or state the $\Delta n/(2n_0)$ bias.

# %%
show_figure("11_lattice_exactness_and_bfme.png")

print("=== Exact lattice references for the FIT Kerr/Raman update (data/study/lattice_full.json) ===")
lattice = load_json("study/lattice_full.json")
for row in lattice["summary"]:
    if row["test"] == "raman":
        print(
            f"  {row['config']:<34} Raman gain: max rel err vs lattice determinant {row['max_rel_err_exact']:.1e}, "
            f"conjugate H_d {row['min_rel_err_conj_H']:.2f}"
        )
        continue
    wrong = {
        k: row[k]
        for k in (
            "rel_err_lagged",
            "rel_err_continuous",
            "rel_err_eps_inf_norm",
            "rel_err_fwd_only",
            "rel_err_raman_weight_1",
            "rel_err_no_three_quarters",
        )
        if row.get(k) is not None
    }
    wrong_txt = ", ".join(f"{k.replace('rel_err_', '')} {v:.2g}" for k, v in wrong.items())
    print(f"  {row['config']:<34} exact {row['rel_err_exact']:.1e} | wrong variants: {wrong_txt}")
    if row["test"] == "spm" and row.get("gamma_ratio_meas") is not None:
        print(
            f"  {'':<34} gamma_eff/gamma measured {row['gamma_ratio_meas']:.5f}, predicted {row['gamma_ratio_pred']:.5f}"
        )

print("\n=== Raman-shift scale s(Maxwell / forward model), FME vs BFME (data/study/{fwd,bfme}/fwd_T*.json) ===")
print(f"{'T0 [fs]':>7} | {'launch':<6} | {'FME cont':>8} | {'FME Yee':>8} | {'BFME cont':>9} | {'BFME Yee':>8}")
print("-" * 62)
for t0 in (15, 30, 60):
    for launch in ("eig", "gnl1"):
        fme = load_json(f"study/fwd/fwd_T{t0}_{launch}.json")["compare"]
        bfme = load_json(f"study/bfme/fwd_T{t0}_{launch}.json")["compare"]
        print(
            f"{t0:7d} | {launch:<6} | {fme['cont']['s_M_vs_U']:8.3f} | {fme['yee']['s_M_vs_U']:8.3f} | "
            f"{bfme['cont']['s_M_vs_U']:9.3f} | {bfme['yee']['s_M_vs_U']:8.3f}"
        )

# %% [markdown]
# ---
#
# ### 6.4 Diamond: the model ladder as an error budget
#
# Back to diamond case A. Ordering the models of Section 3 so that each differs from the previous one by a single physical ingredient turns the Maxwell–GNLSE gap into an error budget. Figure `12_diamond_model_ladder.png` (a), soliton centre at the $2.76\;\mathrm{mm}$ probe (box $100\,t_0$, 25 nm host; values from `data/diamond/prod_comparison_metrics.json`):
#
# | step | ingredient | change |
# |---|---|---|
# | GNLSE, shock 1 → GNLSE, $p(\Omega)$ | host shock factor $0.938$ instead of $1$ | $+17.3\;\mathrm{nm}$ |
# | GNLSE, $p(\Omega)$ → FME | real field with the exact coupling $C(\omega)$ instead of the cycle-averaged envelope | $-13.2\;\mathrm{nm}$ |
# | FME → BFME | locked backward-projected field | $-1.1\;\mathrm{nm}$ |
# | BFME → BFME + THG | forward third harmonic (band to $4f_0$) | $-8.5\;\mathrm{nm}$ |
# | BFME + THG → Maxwell | residual: everything the BFME + THG still omits | $-4.1\;\mathrm{nm}$ |
#
# Three lessons:
#
# 1. **The locked backward field is negligible in diamond** ($-1.1\;\mathrm{nm}$), unlike the $3\;\%$ effect in the $15\;\mathrm{fs}$ controlled host. The bias scales as $\Delta n/(2n_0)$, and in diamond case A it is evidently small; the BFME is still the safe default, since it costs no more than the FME.
# 2. **Third-harmonic generation matters even though its energy is tiny:** the energy above $2.75\,\omega_0$ is at most $3.1\times10^{-4}$ of the band energy (Melchert runs, last probe; printed below), yet THG moves the soliton by $-8.5\;\mathrm{nm}$, because it acts on the red-shifted soliton through its own third harmonic, which falls below $2.75\,\omega_0$.
# 3. **Beware cancellations.** The textbook GNLSE (shock 1, $1423\;\mathrm{nm}$) lands closer to Maxwell ($1414\;\mathrm{nm}$) than the Maxwell-consistent GNLSE ($1441\;\mathrm{nm}$). That is not because it is more accurate: its wrong shock factor ($+17\;\mathrm{nm}$ if corrected) happens to offset the envelope and THG terms of opposite sign. The same cancellation fooled the controlled-host study at first (Section 5.3).
#
# Panel (b): the dispersive-wave peak moves by only $\approx 2\;\mathrm{nm}$ across the whole ladder — linear phase matching dominates it, and all models share the same $k_d(\omega)$.

# %%
show_figure("12_diamond_model_ladder.png")

ladder_order = (
    ("gnlse_std", "GNLSE, shock 1"),
    ("gnlse_mx1d", "GNLSE, p(Omega)"),
    ("fme", "FME"),
    ("bfme", "BFME"),
    ("bfme_fcut4", "BFME + THG"),
    ("maxwell", "Maxwell FIT"),
)
lad = dia_metrics["tables"]["prod_dz25_melchert_z3"]["3mm"]
print(f"=== Diamond model ladder at z = {lad['maxwell']['z_mm']:.3f} mm (prod_comparison_metrics.json) ===")
prev = None
for key, label in ladder_order:
    centre = lad[key]["soliton_centre_nm"]
    step = "" if prev is None else f"  step {centre - prev:+6.1f} nm"
    print(f"  {label:<16} soliton centre {centre:7.1f} nm, DW peak {lad[key]['dw_peak_nm']:6.1f} nm{step}")
    prev = centre
print(
    f"  Maxwell - GNLSE(p(Omega)) = {lad['maxwell']['soliton_centre_nm'] - lad['gnlse_mx1d']['soliton_centre_nm']:+.1f} nm; "
    f"Maxwell - GNLSE(shock 1) = {lad['maxwell']['soliton_centre_nm'] - lad['gnlse_std']['soliton_centre_nm']:+.1f} nm"
)
for run_tag, rr in dia_metrics["runs"].items():
    if "melchert" in run_tag:
        print(
            f"  {run_tag:<26} energy above 2.75 w0 / band energy at the last probe: "
            f"{rr['third_harmonic_energy_fraction_last']:.1e}"
        )

# %% [markdown]
# ---
#
# ## 7. Performance Notes and $T_0^3$ Cost Scaling
#
# Stepping sub-cycle 3D Maxwell equations over $12\,L_D$ across $T_0 = 15, 30\text{ and }60\;\mathrm{fs}$ on CPU is made practical by five physics-preserving configuration flags in `run_periodic_soliton.py`:
#
# 1. **Periodic box sized in pulse widths (`--box-t0-multiple 23`):** Sizing the periodic domain as $L = m v_g T_0$ ($m = 23$) rather than a fixed multiple of the dispersion length $L_D = T_0^2 / |\beta_2|$ keeps $N_z \propto T_0$ instead of $N_z \propto T_0^2$. For longer pulses ($T_0 = 30, 60\;\mathrm{fs}$), $L_D$ grows quadratically while the localized soliton still needs only a window of $\sim 23\,T_0$ to prevent periodic wrap-around interference; the pulse simply makes more passes through a shorter box to cover $12\,L_D$.
# 2. **Single transverse cell (`--nx-transverse 1`):** Because the plane wave is uniform in $(x, y)$ with periodic transverse boundary conditions, reducing the transverse grid from $N_x = N_y = 2$ to $N_x = N_y = 1$ cuts the total 3D cell and node counts without changing the 1D longitudinal stencil.
# 3. **Enlarged transverse cell size (`--dx-transverse-nm 1000`):** In a 3D explicit FIT solver with vacuum Courant factor $s_{\mathrm{3D}}$, the maximum stable time step is
#    $$
#    \Delta t = \frac{s_{\mathrm{3D}}}{c \sqrt{\Delta x^{-2} + \Delta y^{-2} + \Delta z^{-2}}}.
#    $$
#    On a cubic grid ($\Delta x = \Delta y = \Delta z$), the 1D longitudinal Courant number is penalized by $1/\sqrt{3}$: $c\Delta t / \Delta z = s_{\mathrm{3D}} / \sqrt{3}$. Setting $\Delta x = \Delta y \gg \Delta z$ (`--dx-transverse-nm 1000` vs $\Delta z = 25\;\mathrm{nm}$) makes $\Delta x^{-2} + \Delta y^{-2} \ll \Delta z^{-2}$, raising $\Delta t$ by nearly $\sqrt{3}$ and cutting the required number of time steps per pass accordingly.
# 4. **Nonlinear & Lorentz updates on $E_x$ edges only (`--nl-ex-edges-only`):** Restricts the Lorentz ADE, Raman ADE, and Newton cubic solver to the active $E_x$ edges rather than iterating over zero $E_y, E_z$ components and transverse ghost edges.
# 5. **Energy-gate tolerance (`--energy-gate-tol 3e-3`):** Sets the lossless energy-conservation diagnostic threshold appropriately for the sub-cycle Raman run.
#
# **Diamond production cost.** The diamond runs of Section 3 took $337$–$396\;\mathrm{ns}$ per cell-step on one core and $20\;\mathrm{min}$ ($25\;\mathrm{nm}$, box $100\,t_0$) to $3.7\;\mathrm{h}$ ($12.5\;\mathrm{nm}$, box $150\,t_0$) each; all eight ran in parallel on one Batch VM (Section 2.1 table).
#
# ### Cost scaling ($\propto T_0^3$) and practical consequence for Melchert's Case B
#
# At fixed spatial resolution $\Delta z = \Delta x = 25\;\mathrm{nm}$ and time step $\Delta t$:
#
# - The periodic box length $L = m v_g T_0$ requires a longitudinal cell count that scales linearly with $T_0$:
#   $$
#   N_z = \frac{m v_g T_0}{\Delta z} \propto T_0.
#   $$
# - Propagating for a fixed number of dispersion lengths ($Z_{\mathrm{tot}} = 12\,L_D$ with $L_D = T_0^2 / |\beta_2|$) requires a total number of time steps that scales quadratically with $T_0$:
#   $$
#   N_{\mathrm{steps}} = \frac{12\,L_D}{v_g \Delta t} = \frac{12\,T_0^2}{|\beta_2| v_g \Delta t} \propto T_0^2.
#   $$
# - Consequently, the total number of space-time cell updates — and hence CPU wall time — scales **cubically** with pulse duration:
#   $$
#   \boxed{\mathrm{Cost}(T_0) = N_z \times N_{\mathrm{steps}} \propto T_0 \times T_0^2 = T_0^3, \qquad t_{\mathrm{wall}}(t_0) \approx t_{\mathrm{wall}}(T_{0,\mathrm{ref}})\left(\frac{t_0}{T_{0,\mathrm{ref}}}\right)^3.}
#   $$
#
# **Practical consequence:** Direct sub-cycle Maxwell integration of Melchert et al.'s Case B ($t_0 = 0.3\;\mathrm{ps}$) at $\Delta x = 25\;\mathrm{nm}$ is out of reach on CPU, as shown by evaluating the $T_0^3$ scaling formula from the $60\;\mathrm{fs}$ Maxwell wall time in the code cell below. This cubic barrier is precisely why validated envelope reductions (the GNLSE with the cycle-averaged Raman mapping of Section 4.1 and the unidirectional shock prefactor of Section 4.2) are indispensable for sub-picosecond waveguide soliton studies.
#
# Figure `13_performance.png` and the code cell below read `data/perf/eq_*.json`, `data/perf/prof_*.json`, and `data/batch/*.json` to print the equivalence checks, per-step timing breakdowns, end-to-end speedup, fitted $T_0$ cost exponent, and Case B extrapolation.

# %%
show_figure("13_performance.png")

print("\n=== Fast-Flag Equivalence Checks (data/perf/eq_*.json) ===")
print(
    f"{'File':<28} | {'Nz':>5} | {'Nx':>2} | {'dxt/dz':>6} | {'exonly':>6} | "
    f"{'Edges':>7} | {'dt [fs]':>8} | {'ms/step':>8} | {'Max |dProbe| [V/m]':>18} | {'Max |dEx| [V/m]':>15}"
)
print("-" * 122)

eq_bases = {}
for base_p in sorted((DATA_DIR / "perf").glob("eq_nz*_base.json")):
    b_ed = json.loads(base_p.read_text(encoding="utf-8"))
    eq_bases[int(b_ed["Nz"])] = b_ed
for eq_path in sorted((DATA_DIR / "perf").glob("eq_*.json")):
    ed = json.loads(eq_path.read_text(encoding="utf-8"))
    nz = int(ed["Nz"])
    b_ed = eq_bases[nz]
    if "probe" in ed:  # full arrays (tutorial_data.py fetch); committed files hold the max-abs differences
        d_probe = float(np.max(np.abs(np.asarray(ed["probe"]) - np.asarray(b_ed["probe"]))))
        d_ex = float(
            np.max(np.abs(np.asarray(ed["final_ex"]) - np.asarray(b_ed["final_ex"])))
        )
    else:
        d_probe = float(ed["probe_max_abs_diff_vs_base_v_m"])
        d_ex = float(ed["final_ex_max_abs_diff_vs_base_v_m"])
    print(
        f"{eq_path.name:<28} | {nz:5d} | {ed['Nx']:2d} | {ed['dxt_over_dz']:6.1f} | "
        f"{ed['exonly']!s:>6} | {ed['n_group_edges']:7d} | {ed['dt_fs']:8.5f} | "
        f"{ed['ms_per_step']:8.4f} | {d_probe:18.3e} | {d_ex:15.3e}"
    )

print("\n=== Per-Step Profile Breakdown Across Grid Sizes (data/perf/prof_*.json) ===")
print(
    f"{'Profile file':<28} | {'Nz':>5} | {'Nx':>2} | {'exonly':>6} | "
    f"{'Total ms/step':>13} | {'NL ms/step':>10} | {'Kerr Newton':>11} | {'Curl E+H':>9} | {'Speedup vs base':>15}"
)
print("-" * 118)
for nz in sorted(eq_bases):
    p_base = load_json(f"perf/prof_nz{nz}_base.json")
    base_ms = float(p_base["total_ms_per_step"])
    for suffix in ("base", "nx1", "exonly", "nx1_exonly"):
        pf_name = f"prof_nz{nz}_{suffix}.json"
        pd = load_json(f"perf/{pf_name}")
        ps = pd["per_step_ms"]
        tot_ms = float(pd["total_ms_per_step"])
        nl_ms = float(pd["nl_sections_ms"])
        kn_ms = float(ps["kerr_newton"])
        curl_ms = float(ps["curl_E_update"] + ps["curl_H_update"])
        sp = base_ms / tot_ms
        print(
            f"{pf_name:<28} | {pd['Nz']:5d} | {pd['Nx']:2d} | {pd['exonly']!s:>6} | "
            f"{tot_ms:13.4f} | {nl_ms:10.4f} | {kn_ms:11.4f} | {curl_ms:9.4f} | {sp:14.2f}x"
        )

old30_full = load_json("batch/nlv2c30_summary.json")
old30_row = old30_full["sweep_table"][0]
old30_dt_fs = float(
    old30_full["cases"][old30_full["reference_case_id"]]["parameters"]["dt_fs"]
)
fast30_row = load_json("batch/nlg30abx_summary.json")["sweep_table"][0]
old_m1_s = float(old30_row["wall_time_breakdown_s"]["maxwell_M1"])
fast_m1_s = float(fast30_row["wall_time_breakdown_s"]["maxwell_M1"])
old_m0_s = float(old30_row["wall_time_breakdown_s"]["maxwell_M0"])
fast_m0_s = float(fast30_row["wall_time_breakdown_s"]["maxwell_M0"])
print(
    f"\n=== End-to-End 30 fs Maxwell Speedup (nlv2c30_summary.json vs nlg30abx_summary.json) ===\n"
    f"  Baseline (Nx=2, all edges, dt={old30_dt_fs:.4f} fs): Nz = {old30_row['cells']}, "
    f"steps = {old30_row['steps']}, M0 = {old_m0_s:.2f} s, M1 = {old_m1_s:.2f} s\n"
    f"  Fast flags (23 T0 box, Nx=1, dxt=1000 nm, E_x only): Nz = {fast30_row['cells']}, "
    f"steps = {fast30_row['steps']}, M0 = {fast_m0_s:.2f} s ({old_m0_s / fast_m0_s:.1f}x), "
    f"M1 = {fast_m1_s:.2f} s ({old_m1_s / fast_m1_s:.1f}x)"
)

t0_arr = []
nz_arr = []
steps_arr = []
m0_wall_arr = []
m1_wall_arr = []
for t0_fs, brel in batch_files.items():
    row = load_json(brel)["sweep_table"][0]
    t0_arr.append(float(t0_fs))
    nz_arr.append(float(row["Nz"]))
    steps_arr.append(float(row["steps"]))
    m0_wall_arr.append(float(row["wall_time_breakdown_s"]["maxwell_M0"]))
    m1_wall_arr.append(float(row["wall_time_breakdown_s"]["maxwell_M1"]))

log_t0 = np.log(t0_arr)
exp_nz = float(np.polyfit(log_t0, np.log(nz_arr), 1)[0])
exp_steps = float(np.polyfit(log_t0, np.log(steps_arr), 1)[0])
exp_updates = float(
    np.polyfit(log_t0, np.log(np.array(nz_arr) * np.array(steps_arr)), 1)[0]
)
exp_m0_wall = float(np.polyfit(log_t0, np.log(m0_wall_arr), 1)[0])
exp_m1_wall = float(np.polyfit(log_t0, np.log(m1_wall_arr), 1)[0])

t0_caseB_fs = float(m_scalars["caseB_t0_ps"]["value"]) * 1e3
w60_m1_s = m1_wall_arr[-1]
extrap_caseB_s = w60_m1_s * ((t0_caseB_fs / t0_arr[-1]) ** 3)

print(
    f"\n=== Empirical Cost Scaling Across T0 = 15, 30, 60 fs (12 L_D total propagation) ===\n"
    f"  Fitted exponent of Nz vs T0             : {exp_nz:.3f} (theory: 1)\n"
    f"  Fitted exponent of N_steps vs T0        : {exp_steps:.3f} (theory: 2)\n"
    f"  Fitted exponent of (Nz * N_steps) vs T0 : {exp_updates:.3f} (theory: 3)\n"
    f"  Fitted exponent of M0 wall time vs T0   : {exp_m0_wall:.3f}\n"
    f"  Fitted exponent of M1 wall time vs T0   : {exp_m1_wall:.3f}\n"
    f"  T0^3 extrapolation to Melchert Case B (t0 = {m_scalars['caseB_t0_ps']['value']:.1f} ps) "
    f"from 60 fs M1 wall time ({w60_m1_s:.2f} s):\n"
    f"    t_wall(Case B) = t_wall({t0_arr[-1]:.0f} fs) * ({t0_caseB_fs:.0f} fs / {t0_arr[-1]:.0f} fs)^3 = {extrap_caseB_s:.1f} s "
    f"({extrap_caseB_s / 3600.0:.2f} hours per single M1 pass-study run)"
)

# %% [markdown]
# ---
#
# ## 8. Limits & Failure Modes
#
# 1. **The diamond host is valid only inside a band.** The fitted host matches Melchert's $\beta_2$ within $5\;\%$ from $890$ to $1195\;\mathrm{nm}$ ($10\;\%$: $755$–$1260\;\mathrm{nm}$), is more normal blue of $\sim 750\;\mathrm{nm}$ and far more anomalous red of $\sim 1250\;\mathrm{nm}$, and has no second ZDW (Section 2.2). Once the soliton passes $\sim 1200\;\mathrm{nm}$ the host under-predicts the Raman shift: GNLSE soliton centre $1424$ vs $1611\;\mathrm{nm}$ at $3\;\mathrm{mm}$ with the host vs Melchert's curve (Section 3.3). This is structural for lossless Lorentz hosts (a Pick function of $\omega^2$), not a fitting failure; more poles do not help (Section 2.3). Maxwell-vs-reduction comparisons in the same host stay valid beyond the band; replication of Melchert's long-distance spectra does not.
# 2. **1D effective medium, not the waveguide.** The plane-wave reduction treats the mode profile as frequency-independent: no $A_{\mathrm{eff}}(\omega)$, no modal $\gamma(\omega)$, no coupling to other modes or radiation, and the absolute index ($n_0 = 1.807$) is not diamond's. The host's self-steepening factor $2 - n_g/n_0 = 0.938$ is a property of this host, not of the waveguide, whose shock term would follow from $\gamma(\omega)$ (Chapter 6).
# 3. **Phonon-line Raman in a periodic box is not quantitative.** A $6.8\;\mathrm{ps}$ phonon keeps $0.75$ of its amplitude after one $100\,t_0$ transit, so the pulse meets its own wake every pass; Maxwell ($1221\;\mathrm{nm}$), BFME with $2$ and $8\;\mathrm{ps}$ windows ($1378$, $1297\;\mathrm{nm}$) and the $32\;\mathrm{ps}$ GNLSE ($1396\;\mathrm{nm}$) disagree at $2.76\;\mathrm{mm}$ (Section 3.3). A single-pulse result needs a box $\gtrsim 5\tau_2$ or an absorbing moving window. Melchert's $\tau_2 = 5.7\;\mathrm{fs}$ may be a fs/ps slip for the cited diamond data; this is unverified, and we follow the published value.
# 4. **The GNLSE is outside its validity at fission.** At the $0.365\;\mathrm{mm}$ fission point the compressed pulse is shorter than an optical cycle. The envelope model still agrees with the field-resolved models on $P(z)$ to a few percent, but there is no guarantee of that in general; near fission, Maxwell (or at least a field-resolved forward model) is the reference.
# 5. **Forward models carry a $\Delta n/(2n_0)$ Kerr bias.** Every unidirectional model (GNLSE, FME) drops the locked backward-projected field and overstates the Kerr effect by $\Delta n/(2n_0)$; at $\Delta n/n_0 = 1.46\;\%$ this costs $3.5\;\%$ of the Raman shift (controlled host, $15\;\mathrm{fs}$). The BFME removes it (Section 6.3). The BFME's locked-field wavenumber $K(\omega)$ assumes the spectrum near each harmonic moves at the pump group velocity, and it was tested only in 1D.
# 6. **Maxwell samples $z$ once per box transit.** The probe records at $d_p \approx (p + 5/6)L$, i.e. every $L$: $0.31\;\mathrm{mm}$ in the diamond runs, so it cannot resolve the fission maximum (Maxwell is $3$–$6\;\%$ above the BFME at the nearest probes, where $P(z)$ is steep). Using $(p + 1)L$ instead would shift every Maxwell point by $L/6$.
# 7. **25 nm vs 12.5 nm is not a pure grid study.** Each grid has its own fitted host (different $n_0$ and shock factor), so the comparison mixes refit and grid. The Maxwell − BFME differences agree to $\approx 2\;\mathrm{nm}$ between the two, which bounds the grid error at that level but does not give an order of convergence.
# 8. **One-number metrics.** The SSFS scale $s$ (Section 5.3) mixes the pass-1 offset with the per-pass rate in unseeded comparisons; the soliton centre is a gated centroid that can jump between solitons in multi-soliton states (seen in the phonon-line runs). Seeded comparisons and full trajectories (Figures 03, 04) are the safer evidence.
# 9. **The $T_0^3$ cost wall.** At fixed $\Delta z$, sub-cycle Maxwell cost grows as $T_0^3$ (Section 7); Melchert's case B ($t_0 = 0.3\;\mathrm{ps}$) is out of reach on CPU and stays an envelope problem.
#
# ---
#
# ## 9. Verified References
#
# 1. O. Melchert, S. Kinnewig, F. Dencker, D. Perevoznik, S. Willms, I. Babushkin, M. C. Wurz, U. Morgner, A. Demircan, "Soliton compression and supercontinuum spectra in nonlinear diamond photonics", Diamond Relat. Mater. 136, 109939 (2023), doi:10.1016/j.diamond.2023.109939; arXiv:2211.00492.
# 2. B. J. M. Hausmann, I. Bulu, V. Venkataraman, P. Deotare, M. Lončar, "Diamond nonlinear photonics", Nat. Photonics 8, 369-374 (2014), doi:10.1038/nphoton.2014.72.
# 3. K. J. Blow, D. Wood, "Theoretical description of transient stimulated Raman scattering in optical fibers", IEEE J. Quantum Electron. 25, 2665-2673 (1989), doi:10.1109/3.40655.
# 4. K. J. Hollenbeck, C. D. Cantrell, "Multiple-vibrational-mode model for fiber-optic Raman gain spectrum and response function", J. Opt. Soc. Am. B 19, 2886 (2002), doi:10.1364/JOSAB.19.002886.
# 5. T. M. Kardaś, B. Ratajska-Gadomska, W. Gadomski, A. Lapini, R. Righini, "The role of stimulated Raman scattering in supercontinuum generation in bulk diamond", Opt. Express 21, 24201-24209 (2013), doi:10.1364/OE.21.024201.
# 6. J. M. Dudley, G. Genty, S. Coen, "Supercontinuum generation in photonic crystal fiber", Rev. Mod. Phys. 78, 1135-1184 (2006), doi:10.1103/RevModPhys.78.1135.
# 7. O. Melchert, A. Demircan, GNLStools (MIT-licensed GNLSE code used by Melchert et al.), SoftwareX 20, 101232 (2022), doi:10.1016/j.softx.2022.101232.
# 8. F. C. Waldermann, B. J. Sussman, J. Nunn, V. O. Lorenz, K. C. Lee, K. Surmacz, K. H. Lee, D. Jaksch, I. A. Walmsley, P. Spizziri, P. Olivero, S. Prawer, "Measuring phonon dephasing with ultrafast pulses using Raman spectral interference", Phys. Rev. B 78, 155201 (2008), doi:10.1103/PhysRevB.78.155201.
#
# *Note on derivations:* The optical cycle-average ($w = 2/3$ Raman envelope weight, $\gamma_{\mathrm{eff}} = (1 - f_R/3)\gamma$, $f_{\mathrm{eff}} = 2 f_R / (3 - f_R)$) and 1D unidirectional Maxwell shock-factor ($2 - n_g/n_0$) derivations in Section 4, and the locked backward-field (BFME) analysis of Section 6, are first-principles derivations of this project (`studies/nonlinear-periodic-soliton/NOTES_raman_weight.md`), not taken from the literature.
