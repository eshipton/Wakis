# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Figures of Tutorial 3.1 (Kerr self-phase modulation) from ``data/summary.json`` and ``data/batch/*/runs``.

    python make_figures.py          # all figures into figures/

Every number drawn here comes from the summary (Batch runs) or from `spm_sim` formulas; nothing is typed in.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spm_sim as sim  # noqa: E402

FIG_DIR = HERE / "figures"
SUMMARY = sim.DATA_DIR / "summary.json"
RUNS = sim.DATA_DIR / "batch" / "main" / "runs"

COL = {
    "fit": "#D55E00",
    "analytic": "#111111",
    "full_envelope": "#0072B2",
    "gvd": "#009E73",
    "self_steepening": "#CC79A7",
    "spm_discrete": "#666666",
    "th": "#E69F00",
    "sky": "#56B4E9",
}
LABEL = {
    "fit": "FIT (full field)",
    "analytic": r"analytic SPM $A\,e^{-i\phi_{NL}|A|^2/|A_0|^2}$",
    "full_envelope": "envelope: GVD + self-steepening",
    "gvd": "envelope: GVD only",
    "self_steepening": "envelope: self-steepening only",
    "spm_discrete": "envelope: SPM only (discrete grid)",
}


def style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.6,
            "savefig.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def load_summary(path=SUMMARY):
    return json.loads(Path(path).read_text())


def panel(ax, s):
    ax.text(0.01, 0.98, s, transform=ax.transAxes, va="top", ha="left", fontweight="bold", fontsize=11)


def sweep_pairs(S):
    names = [f"spm_phi{p:.1f}pi_cpw40" for p in S["constants"]["phi_sweep_pi"]]
    return [S["pairs"][n] for n in names]


# ---------------------------------------------------------------------------------------------
def fig01_setup(S, out):
    c = S["constants"]
    h = S["host"]
    run = S["runs"]["spm_phi4.5pi_cpw40"]
    d = run["derived"]
    box_um = d["box_m"] * 1e6
    L_um = run["distance_m"] * 1e6
    fig = plt.figure(figsize=(11.0, 6.4))
    ax = fig.add_axes([0.04, 0.47, 0.92, 0.47])
    ax.set_xlim(-0.08 * box_um, 1.08 * box_um)
    ax.set_ylim(-1.75, 1.6)
    ax.axis("off")
    ax.add_patch(Rectangle((0, -1.0), box_um, 2.0, fc="#DCEBF7", ec="#0072B2", lw=1.4))
    z = np.linspace(0, box_um, 4000)
    zc = 0.5 * box_um
    zt0 = d["vg_m_s"] * c["t0_main_s"] * 1e6
    env = np.exp(-0.5 * ((z - zc) / zt0) ** 2)
    n_show = 40.0  # drawn carrier cycles across the box (the real pulse has many more)
    ax.plot(z, 0.85 * env * np.cos(2 * np.pi * n_show * (z - zc) / box_um), color=COL["fit"], lw=0.9)
    ax.plot(z, 0.85 * env, color="k", lw=1.0, ls="--")
    ax.text(zc - 2.6 * zt0, 0.6, "carrier drawn\nschematically", fontsize=7.5, ha="center", color="#666666")
    zp = (zc + L_um) % box_um
    ax.plot([zp, zp], [-1.0, 1.0], color="k", lw=1.8)
    ax.text(zp, 1.08, "probe $E_x(t)$\nafter distance $L$", ha="center", va="bottom", fontsize=9)
    ax.text(zc, -1.5, "launch at $t=0$: forward Gaussian pulse $E^0,\\ H^{-1/2},\\ p^0,\\ p^{-1}$",
            ha="center", va="top", fontsize=9)
    for x0, x1 in ((0.0, -0.06 * box_um), (box_um, 1.06 * box_um)):
        ax.annotate("", xy=(x1, 0), xytext=(x0, 0), arrowprops=dict(arrowstyle="->", lw=1.4, color="#0072B2"))
    ax.text(-0.065 * box_um, 0.15, "periodic", rotation=90, ha="center", fontsize=8.5, color="#0072B2")
    ax.text(1.065 * box_um, 0.15, "periodic", rotation=90, ha="center", fontsize=8.5, color="#0072B2")
    ax.add_patch(FancyArrowPatch((zc + 1.5 * zt0, 0.55), (zc + 3.2 * zt0, 0.55), arrowstyle="->",
                                 mutation_scale=14, lw=1.5))
    ax.text(zc + 2.35 * zt0, 0.62, "$v_g$", ha="center", fontsize=10)
    ax.annotate("", xy=(box_um, 1.45), xytext=(0, 1.45), arrowprops=dict(arrowstyle="<->", lw=1.0))
    ax.text(0.5 * box_um, 1.5,
            f"periodic box $L_{{box}}$ = {box_um:.0f} µm = 10 $v_g T_0$ ; pulse passes the probe after "
            f"$L$ = {L_um:.0f} µm ({L_um / box_um:.2f} boxes)", ha="center", va="bottom", fontsize=9)
    ax.text(0.0, -1.08,
            f"Kerr host everywhere: Lorentz pole + $\\chi^{{(3)}}$ = {c['chi3_m2_v2']:.1e} m²/V²,"
            f" $n_0$ = {h['n0']:.4f}, $n_2$ = {h['n2_m2_w']:.2e} m²/W", fontsize=8.5, va="top")
    ax.text(box_um, -1.08, "$E_x, H_y$ only; $1\\times1\\times N_z$ cells, periodic in $x, y$",
            fontsize=8.5, ha="right", va="top")
    ax.set_title("(a) Tutorial 3.1 setup: one plane-wave pulse in a periodic Kerr box", loc="left")

    # (b) host dispersion
    ax2 = fig.add_axes([0.07, 0.08, 0.40, 0.31])
    lam = np.linspace(0.38e-6, 2.2e-6, 600)
    ax2.plot(lam * 1e6, sim.host_index(sim.C0 / lam), color="k")
    for f, lab, col in ((sim.F0_HZ, r"pump $\omega_0$ (1550 nm)", COL["fit"]),
                        (3 * sim.F0_HZ, r"$3\omega_0$ (517 nm)", COL["th"])):
        ax2.plot(sim.C0 / f * 1e6, sim.host_index(f), "o", color=col, ms=7, label=lab)
    ax2.set_xlabel("vacuum wavelength λ [µm]")
    ax2.set_ylabel("refractive index $n$ [-]")
    ax2.set_title(f"(b) host: $\\Delta n_{{disp}} = n(3\\omega_0)-n(\\omega_0)$ = {h['delta_n_disp']:.4f}",
                  loc="left")
    ax2.legend(loc="upper right")

    # (c) length scales
    ax3 = fig.add_axes([0.56, 0.08, 0.40, 0.31])
    ax3.axis("off")
    pk = S["pairs"]["spm_phi4.5pi_cpw40"]
    lnl = run["distance_m"] / pk["phi_theory_rad"]
    rows = [
        ("pulse", f"$T_0$ = {c['t0_main_s'] * 1e15:.0f} fs (FWHM {1.665 * c['t0_main_s'] * 1e15:.0f} fs)"),
        ("propagation length", f"$L$ = {run['distance_m'] * 1e3:.3f} mm"),
        ("dispersion length", f"$L_D = T_0^2/|\\beta_2|$ = {h['dispersion_length_m'] * 1e3:.0f} mm"),
        ("nonlinear length (4.5π)", f"$L_{{NL}} = L/\\phi_{{max}}$ = {lnl * 1e6:.0f} µm"),
        ("SPM-GVD coupling (4.5π)", f"$\\phi_{{max}} L/L_D$ = {pk['phi_theory_rad'] * run['distance_m'] / h['dispersion_length_m']:.3f}"),
        ("peak index change (4.5π)", f"$n_2 I_0$ = {pk['delta_n_peak']:.2e}"),
        ("grid", f"{pk['cells_per_wavelength']:.0f} cells/λ at $\\omega_0$, $c\\Delta t/\\Delta z$ = 0.9"),
    ]
    for i, (a, b) in enumerate(rows):
        ax3.text(0.0, 1 - i * 0.14, a, fontsize=9, va="top")
        ax3.text(0.45, 1 - i * 0.14, b, fontsize=9, va="top")
    ax3.set_title("(c) length scales of the main sweep", loc="left")
    fig.savefig(out / "01_setup_schematic.png")
    plt.close(fig)


def fig02_grid(S, out):
    run = S["runs"]["spm_phi4.5pi_cpw40"]["derived"]
    dz = run["dz_m"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0))
    lam_med = sim.WAVELENGTH_M / run["n0"]
    z = np.arange(0, 1.0 * lam_med + dz, dz)
    zf = np.linspace(0, lam_med, 800)
    k1 = 2 * np.pi / lam_med
    k3 = 2 * np.pi * 3 * sim.F0_HZ * sim.host_index(3 * sim.F0_HZ) / sim.C0
    a.plot(zf * 1e9, np.cos(k1 * zf), color=COL["fit"], lw=1.2, label=r"pump carrier ($\omega_0$)")
    a.plot(z * 1e9, np.cos(k1 * z), "o", color=COL["fit"], ms=4, label=r"$E_x$ samples (primary edges)")
    a.plot(zf * 1e9, 0.5 * np.cos(k3 * zf) - 1.6, color=COL["th"], lw=1.2, label=r"third harmonic ($3\omega_0$)")
    a.plot(z * 1e9, 0.5 * np.cos(k3 * z) - 1.6, "s", color=COL["th"], ms=3.5)
    zh = z[:-1] + 0.5 * dz
    a.plot(zh * 1e9, np.full_like(zh, 1.25), "|", color=COL["full_envelope"], ms=8, label=r"$H_y$ (dual edges, $z+\Delta z/2$)")
    a.plot(z * 1e9, np.full_like(z, 1.25), "|", color="k", ms=8, mew=1.6)
    cpw3 = sim.C0 / (3 * sim.F0_HZ * sim.host_index(3 * sim.F0_HZ)) / dz
    a.set_title(f"(a) staggered 1D grid, Δz = {dz * 1e9:.1f} nm: "
                f"{lam_med / dz:.0f} cells/λ at ω₀, {cpw3:.1f} at 3ω₀", loc="left")
    a.set_xlabel("z [nm]")
    a.set_ylabel("field [arb.]")
    a.set_ylim(-2.4, 1.6)
    a.legend(loc="lower right", fontsize=7.5, ncol=2)
    cpw = np.geomspace(12, 120, 60)
    err1, err3, errk = [], [], []
    for cc in cpw:
        dzc = sim.WAVELENGTH_M / (run["n0"] * cc)
        dtc = 0.9 * dzc / sim.C0
        kd = sim.discrete_k(sim.F0_HZ, dzc, dtc)
        k = 2 * np.pi * sim.F0_HZ * sim.host_index(sim.F0_HZ) / sim.C0
        err1.append(abs(kd / k - 1))
        kd3 = sim.discrete_k(3 * sim.F0_HZ, dzc, dtc)
        err3.append(abs(kd3 / (2 * np.pi * 3 * sim.F0_HZ * sim.host_index(3 * sim.F0_HZ) / sim.C0) - 1))
        errk.append(abs(sim.discrete_kerr_coupling(sim.F0_HZ, dzc, dtc) / (k / (2 * run["n0"] ** 2)) - 1))
    b.loglog(cpw, err1, color=COL["fit"], label=r"phase index $k_d/k - 1$ at $\omega_0$")
    b.loglog(cpw, err3, color=COL["th"], label=r"same at $3\omega_0$")
    b.loglog(cpw, errk, color=COL["full_envelope"], label=r"Kerr coupling $(dk_d/d\varepsilon)/(k/2\varepsilon) - 1$")
    b.loglog(cpw, err1[0] * (cpw / cpw[0]) ** -2, "k:", label=r"$\propto$ cpw$^{-2}$")
    b.axvline(40, color="k", lw=0.8, ls="--")
    b.text(41, b.get_ylim()[0] * 3, "main runs", fontsize=8)
    b.set_xlabel(r"cells per wavelength at $\omega_0$ [-]")
    b.set_ylabel("relative error [-]")
    b.set_title("(b) exact discrete dispersion of the Yee + Lorentz-ADE host", loc="left")
    b.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "02_grid_and_discrete_dispersion.png")
    plt.close(fig)


def fig03_snapshot(S, out):
    r = sim.load_run(RUNS / "spm_phi4.5pi_cpw40")
    z = r["snapshot_z_m"]
    e = r["snapshot_ex_v_m"]
    e0 = r["derived"]["e0_v_m"]
    dz = r["derived"]["dz_m"]
    # spatial band split: fundamental |k| < 2 k_d, third harmonic 2 k_d .. 4 k_d
    kz = np.fft.fftfreq(len(e), dz) * 2 * np.pi
    kd = r["derived"]["k_d_rad_m"]
    E = np.fft.fft(e)
    e1 = np.fft.ifft(np.where(np.abs(kz) < 2 * kd, E, 0)).real
    e3 = np.fft.ifft(np.where((np.abs(kz) >= 2 * kd) & (np.abs(kz) < 4.5 * kd), E, 0)).real
    env3 = np.abs(np.fft.ifft(np.where((kz >= 2 * kd) & (kz < 4.5 * kd), 2 * E, 0)))
    k_pk = int(np.argmax(np.abs(e1)))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    axs[0].plot(z * 1e6, e / e0, color=COL["fit"], lw=0.3)
    axs[0].plot(z * 1e6, env3 / e0 * 20, color=COL["th"], lw=1.2, label=r"$|E_{3\omega}|/E_0 \times 20$")
    axs[0].set_xlabel("z [µm]")
    axs[0].set_ylabel(r"$E_x / E_0$ [-]")
    axs[0].set_title(r"(a) $E_x(z)$ at the probe time, $\phi_{max} = 4.5\pi$", loc="left")
    k_free = int(np.argmax(np.where(np.abs(np.arange(len(z)) - k_pk) > int(4 * r["config"]["t0_s"] * r["derived"]["vg_m_s"] / dz), env3, 0)))
    axs[0].annotate("bound 3ω wave\n(rides under the pump)", xy=(z[k_pk] * 1e6, env3[k_pk] / e0 * 20),
                    xytext=(z[k_pk] * 1e6 + 45, 0.72), arrowprops=dict(arrowstyle="->"), fontsize=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
    axs[0].annotate("free 3ω wave from the launch\n(slower, walked off)", xy=(z[k_free] * 1e6, env3[k_free] / e0 * 20),
                    xytext=(z[k_free] * 1e6 - 40, 0.45), arrowprops=dict(arrowstyle="->"), fontsize=8,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
    axs[0].legend(loc="upper right")
    w = int(round(1.2e-6 / dz))
    sl = slice(k_pk - w, k_pk + w)
    axs[1].plot(z[sl] * 1e6, e[sl] / e0, color=COL["fit"], label="total $E_x$")
    axs[1].plot(z[sl] * 1e6, e1[sl] / e0, color="k", ls="--", lw=1.0, label=r"$\omega_0$ band")
    axs[1].set_xlabel("z [µm]")
    axs[1].set_title("(b) carrier at the pulse peak", loc="left")
    axs[1].legend(loc="lower right", fontsize=7.5)
    axs[2].plot(z[sl] * 1e6, e3[sl] / e0, color=COL["th"])
    axs[2].set_xlabel("z [µm]")
    axs[2].set_ylabel(r"$E_{3\omega}/E_0$ [-]")
    axs[2].set_title(r"(c) bound third harmonic", loc="left")
    fig.tight_layout()
    fig.savefig(out / "03_field_snapshot.png")
    plt.close(fig)


def fig04_phase(S, out):
    P = sweep_pairs(S)
    i0 = np.array([p["peak_intensity_w_m2"] for p in P])
    phi_th = np.array([p["phi_theory_rad"] for p in P])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    ii = np.linspace(0, i0.max() * 1.08, 50)
    slope = phi_th[-1] / i0[-1]
    a.plot(ii * 1e-13, slope * ii / np.pi, color="k", label=r"$\phi_{NL} = k_0 n_2 I L$ ($n_2$ with 3/4)")
    a.plot(ii * 1e-13, slope * ii / np.pi * 4 / 3, color="k", ls=":", label="without the 3/4 (×4/3)")
    a.plot(i0 * 1e-13, [p["phase_rad"]["fit"] / np.pi for p in P], "o", color=COL["fit"], ms=7, label="FIT")
    m1 = S["pairs"]["mut_drop34_phi2.5pi"]
    m2 = S["pairs"]["mut_sign_phi2.5pi"]
    a.plot(m1["peak_intensity_w_m2"] * 1e-13, m1["phase_rad"]["fit"] / np.pi, "^", mfc="none", color=COL["fit"],
           ms=8, mew=1.6, label="FIT, mutation: chi3 × 4/3")
    a.plot(m2["peak_intensity_w_m2"] * 1e-13, m2["phase_rad"]["fit"] / np.pi, "v", mfc="none", color=COL["fit"],
           ms=8, mew=1.6, label="FIT, mutation: −chi3")
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel(r"peak intensity $I_0$ [GW/cm²]")
    a.set_ylabel(r"peak nonlinear phase $\phi_{NL}/\pi$ [-]")
    a.set_title(f"(a) nonlinear phase after L = {P[0]['distance_m'] * 1e3:.2f} mm", loc="left")
    a.legend(fontsize=7.5, loc="upper left")
    dn = np.array([p["delta_n_peak"] for p in P])
    for k in ("fit", "full_envelope", "gvd", "self_steepening", "spm_discrete"):
        b.plot(dn * 1e3, [100 * (p["phase_over_theory"][k] - 1) for p in P], "o-" if k == "fit" else ".-",
               color=COL[k], label=LABEL[k], ms=6 if k == "fit" else 5)
    rb = np.array([p["bound_th_ratio_predicted_discrete"] for p in P])
    env = np.array([p["phase_over_theory"]["full_envelope"] for p in P])
    b.plot(dn * 1e3, 100 * (env * (1 - rb) - 1), "--", color=COL["th"],
           label=r"envelope × (1 − $r_b$): cascaded THG")
    b.axhline(0, color="k", lw=0.6)
    b.set_xlabel(r"peak index change $n_2 I_0$ [$10^{-3}$]")
    b.set_ylabel(r"$\phi / (k_0 n_2 I_0 L) - 1$ [%]")
    b.set_title("(b) error budget: what moves the phase off the textbook line", loc="left")
    b.legend(fontsize=7.2)
    fig.tight_layout()
    fig.savefig(out / "04_nonlinear_phase_vs_intensity.png")
    plt.close(fig)


def fig05_spectra(S, out):
    P = sweep_pairs(S)
    fig, axs = plt.subplots(1, len(P), figsize=(13.5, 3.6), sharey=True)
    for ax, p in zip(axs, P):
        for k, ls, lw in (("analytic", "-", 1.0), ("full_envelope", "--", 1.2), ("fit", "-", 1.5)):
            s = p["spectra"][k]
            f = np.linspace(-s["half_band_hz"], s["half_band_hz"], len(s["power_norm"]))
            ax.plot(f * 1e-12, s["power_norm"], ls, color=COL[k], lw=lw, label=LABEL[k])
        sf = p["spectra"]["fit"]
        ax.plot(np.array(sf["peaks_offset_hz"]) * 1e-12, sf["peak_heights"], "v", color=COL["fit"], ms=5)
        ax.set_title(f"$\\phi_{{max}}$ = {p['phi_target_rad'] / np.pi:.1f}π: "
                     f"{sf['n_peaks']} peak{'s' if sf['n_peaks'] > 1 else ''} (M = {p['agrawal_peak_count']})", fontsize=9)
        ax.set_xlabel(r"$f - f_0$ [THz]")
    axs[0].set_ylabel("power spectral density [norm.]")
    axs[0].legend(fontsize=6.8, loc="lower left")
    fig.suptitle("SPM spectra after L: FIT vs the dispersionless analytic spectrum and the envelope model", y=1.0,
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "05_spm_spectra.png")
    plt.close(fig)


def convergence_table(S):
    cpws = S["constants"]["cpw_conv"]
    rows = []
    for c in cpws:
        nm = "spm_phi2.5pi_cpw40" if c == 40 else f"conv_cpw{c}"
        p = S["pairs"].get(nm)
        if p is not None:
            rows.append((c, p["phase_rad"]["fit"], p["phase_rad"]["spm_discrete"], p["phase_rad"]["full_envelope"],
                         p["spectra"]["fit"]["outer_separation_hz"]))
    return np.array(rows)


def richardson(T):
    """Order from the three finest grids and the extrapolated limit (h ~ 1/cpw)."""
    h = 1.0 / T[:, 0]
    y = T[:, 1]
    # least-squares fit y = y_inf + C h^p over the finest 4 points, p from successive ratios
    p_est = np.log(abs((y[-3] - y[-2]) / (y[-2] - y[-1]))) / np.log(h[-3] / h[-2]) if len(y) >= 3 else np.nan
    A = np.vstack([np.ones_like(h), h**2]).T
    y_inf = np.linalg.lstsq(A[-4:], y[-4:], rcond=None)[0][0]
    return float(p_est), float(y_inf)


def fig06_convergence(S, out):
    T = convergence_table(S)
    p_est, y_inf = richardson(T)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0))
    err = np.abs(T[:, 1] - y_inf)
    a.loglog(T[:, 0], err, "o-", color=COL["fit"], label=r"FIT $|\phi(h) - \phi_{h\to 0}|$")
    phi_th = S["pairs"]["spm_phi2.5pi_cpw40"]["phi_theory_rad"]
    a.loglog(T[:, 0], np.abs(T[:, 2] - phi_th), "s--", color=COL["spm_discrete"], ms=4,
             label=r"SPM with the grid's Kerr coupling $|\phi(h) - k_0 n_2 I_0 L|$")
    ref = err[-2] * (T[:, 0] / T[-2, 0]) ** -2
    a.loglog(T[:, 0], ref, "k:", label="order-2 guide")
    a.set_xlabel(r"cells per wavelength at $\omega_0$ [-]")
    a.set_ylabel("phase error [rad]")
    a.set_title(f"(a) convergence at $\\phi$ = 2.5π: observed order p = {p_est:.2f}", loc="left")
    a.legend(fontsize=7.5)
    phi_th = S["pairs"]["spm_phi2.5pi_cpw40"]["phi_theory_rad"]
    b.plot(T[:, 0], T[:, 1] / phi_th, "o-", color=COL["fit"], label="FIT")
    b.plot(T[:, 0], T[:, 3] / phi_th, "s--", color=COL["full_envelope"], label=LABEL["full_envelope"])
    b.axhline(y_inf / phi_th, color=COL["fit"], ls=":", lw=1, label=f"FIT extrapolated: {y_inf / phi_th:.4f}")
    b.axhline(1.0, color="k", lw=0.8, label=r"$k_0 n_2 I_0 L$")
    b.set_xscale("log")
    b.set_xlabel(r"cells per wavelength at $\omega_0$ [-]")
    b.set_ylabel(r"$\phi / (k_0 n_2 I_0 L)$ [-]")
    b.set_title("(b) the limit is not the textbook value: GVD + cascaded THG", loc="left")
    b.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "06_convergence.png")
    plt.close(fig)


def fig07_full_field(S, out):
    P = sweep_pairs(S)
    top = P[-1]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    a = axs[0]
    a.plot(np.array(top["wide_spectrum_f_hz"]) / sim.F0_HZ, top["wide_spectrum_db"], color=COL["fit"], lw=0.8)
    a.set_ylim(-140, 5)
    a.set_xlabel(r"$f / f_0$ [-]")
    a.set_ylabel("power spectral density [dB]")
    a.set_title(r"(a) full spectrum, $\phi_{max}$ = 4.5π: third harmonic", loc="left")
    a.annotate("THG at 3f₀", xy=(3.0, -45), xytext=(2.2, -20), arrowprops=dict(arrowstyle="->"))
    b = axs[1]
    dn = np.array([p["delta_n_peak"] for p in P])
    b.loglog(dn, [p["bound_th_ratio_measured"] for p in P], "o", color=COL["th"], ms=7, label="FIT (3ω band at the peak)")
    b.loglog(dn, [p["bound_th_ratio_predicted_discrete"] for p in P], "-", color="k",
             label=r"bound wave $\frac{\chi^{(3)}|E|^2/4}{\varepsilon(3\omega)-\varepsilon_K}$, discrete")
    b.loglog(dn, [p["bound_th_ratio_predicted_continuum"] for p in P], ":", color="k", label="same, continuum")
    b.set_xlabel(r"peak index change $n_2 I_0$ [-]")
    b.set_ylabel(r"$|E_{3\omega}| / |E_{\omega}|$ at the pulse peak [-]")
    b.set_title("(b) phase-mismatched third harmonic ∝ I", loc="left")
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.legend(fontsize=7.2)
    c = axs[2]
    phi = np.array([p["phi_theory_rad"] for p in P])
    c.plot(phi / np.pi, [p["peak_delay_fit_s"] * 1e15 for p in P], "o", color=COL["fit"], ms=7, label="FIT")
    c.plot(phi / np.pi, [p["peak_delay_full_envelope_s"] * 1e15 for p in P], "s--", color=COL["full_envelope"],
           ms=5, label=LABEL["full_envelope"])
    c.plot(phi / np.pi, [p["peak_delay_shock_formula_s"] * 1e15 for p in P], "k-",
           label=r"$3(2 - n_g/n_0)\,\phi_{max}/\omega_0$")
    c.set_xlabel(r"$\phi_{max} / \pi$ [-]")
    c.set_ylabel("delay of the intensity peak [fs]")
    c.set_title("(c) self-steepening: the peak lags", loc="left")
    c.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "07_full_field_thg_and_self_steepening.png")
    plt.close(fig)


def fig08_time_domain(S, out):
    P = sweep_pairs(S)
    top = P[-1]
    t = np.array(top["time_s"]) * 1e15
    fig, a = plt.subplots(1, 1, figsize=(6.5, 3.9))
    a.plot(t, np.array(top["intensity_lin_norm"]) ** 2, color="k", lw=1.0, label=r"$|A|^2$ linear run")
    a.plot(t, np.array(top["intensity_fit_norm"]) ** 2, color=COL["fit"], label=r"$|A|^2$ FIT, 4.5π")
    a.set_xlabel("time in the moving frame t [fs]")
    a.set_ylabel(r"$|A|^2/E_0^2$ [-]")
    a.set_xlim(-3 * top["t0_s"] * 1e15, 3 * top["t0_s"] * 1e15)
    a2 = a.twinx()
    ph = np.array(top["phase_profile_fit_rad"])
    dt = (t[1] - t[0]) * 1e-15
    finst = -np.gradient(ph, dt) / (2 * np.pi) * 1e-12
    finst[np.array(top["intensity_lin_norm"]) ** 2 < 0.02] = np.nan
    a2.plot(t, finst, color=COL["full_envelope"], lw=1.3, label=r"$\delta f(t) = -\frac{1}{2\pi}\partial_t\phi_{NL}$")
    a2.set_ylabel("instantaneous frequency shift [THz]", color=COL["full_envelope"])
    a2.grid(False)
    a.set_title("SPM chirp: red leading edge, blue trailing edge", loc="left")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "08_spm_chirp_time_domain.png")
    plt.close(fig)


def fig09_dispersive(S, out):
    p = S["pairs"]["spm_disp_t40fs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    for k, ls in (("analytic", "-"), ("full_envelope", "--"), ("fit", "-")):
        s = p["spectra"][k]
        f = np.linspace(-s["half_band_hz"], s["half_band_hz"], len(s["power_norm"]))
        a.plot(f * 1e-12, s["power_norm"], ls, color=COL[k], label=LABEL[k], lw=1.5 if k == "fit" else 1.1)
    h = S["host_disp_case"]
    a.set_title(f"(a) $T_0$ = {p['t0_s'] * 1e15:.0f} fs, $\\phi_{{max}}$ = 2.5π, "
                f"$\\phi_{{max}} L/L_D$ = {p['phi_theory_rad'] * p['distance_m'] / h['dispersion_length_m']:.2f}",
                loc="left")
    a.set_xlabel(r"$f - f_0$ [THz]")
    a.set_ylabel("power spectral density [norm.]")
    a.legend(fontsize=7.5)
    t = np.array(p["time_s"]) * 1e15
    b.plot(t, np.array(p["intensity_lin_norm"]) ** 2, color="k", lw=1.0, label="linear run")
    b.plot(t, np.array(p["intensity_fit_norm"]) ** 2, color=COL["fit"], label="FIT")
    b.set_xlim(-4 * p["t0_s"] * 1e15, 4 * p["t0_s"] * 1e15)
    b.set_xlabel("time in the moving frame t [fs]")
    b.set_ylabel(r"$|A|^2/E_0^2$ [-]")
    b.set_title("(b) normal GVD + SPM: the pulse broadens and flattens", loc="left")
    b.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "09_dispersive_case.png")
    plt.close(fig)


def setup_table(S, out):
    c = S["constants"]
    h = S["host"]
    d = S["runs"]["spm_phi4.5pi_cpw40"]["derived"]
    rows = [
        ("Domain", "1D periodic box", f"1 × 1 × {d['nz']} cells, L_box = {d['box_m'] * 1e6:.1f} µm (10 v_g T0)"),
        ("Discretization", "Δz, Δt", f"Δz = {d['dz_m'] * 1e9:.2f} nm (40 cells/λ at ω0), cΔt/Δz = 0.9, Δt = {d['dt_s'] * 1e18:.1f} as"),
        ("Boundary", "x, y, z", "periodic (plane wave; the pulse wraps around the box)"),
        ("Material", "host", f"ε∞ = {c['host_eps_inf']}, lossless Lorentz Δε = {c['host_delta_eps']} at {c['host_res_wavelength_m'] * 1e9:.0f} nm; n0 = {h['n0']:.4f}, n_g = {h['n_g']:.4f}"),
        ("Material", "Kerr", f"χ3 = {c['chi3_m2_v2']:.2e} m²/V², n2 = {h['n2_m2_w']:.3e} m²/W, instantaneous, Newton per-edge update"),
        ("Source", "initial condition", f"forward Gaussian, λ0 = {c['wavelength_m'] * 1e9:.0f} nm, T0 = {c['t0_main_s'] * 1e15:.0f} fs, E^0/H^-1/2/pole state from the discrete dispersion relation"),
        ("Monitor", "probe", f"E_x(t) after L = {S['runs']['spm_phi4.5pi_cpw40']['distance_m'] * 1e3:.4f} mm, one box period"),
        ("Variation", "intensity sweep", "φ_max = 0.5π … 4.5π (Agrawal Fig. 4.2 values), linear reference run"),
        ("Variation", "mutations", "χ3 × 4/3 (drop the 3/4) and −χ3 at φ = 2.5π"),
        ("Variation", "convergence", "16, 20, 28, 40, 56, 80 cells/λ at φ = 2.5π"),
        ("Variation", "dispersive case", f"T0 = {c['t0_disp_s'] * 1e15:.0f} fs, φ = 2.5π"),
    ]
    md = "| Category | Item | Specification |\n| :--- | :--- | :--- |\n"
    md += "".join(f"| {a} | {b} | {x} |\n" for a, b, x in rows)
    (out / "00_setup_table.md").write_text(md)


def make_all(out=FIG_DIR):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    S = load_summary()
    setup_table(S, out)
    for fn in (fig01_setup, fig02_grid, fig03_snapshot, fig04_phase, fig05_spectra, fig06_convergence,
               fig07_full_field, fig08_time_domain, fig09_dispersive):
        fn(S, out)
    print(f"figures written to {out}")


if __name__ == "__main__":
    make_all()
