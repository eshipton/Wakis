# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Figures of Tutorial 3.2 from ``data/*.json`` (written by ``run_batch.py``). Usage: ``python make_figures.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shg_maker as sm  # noqa: E402

DATA = HERE / "data"
FIG = HERE / "figures"
UM = 1.0e6

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.dpi": 170,
        "figure.dpi": 100,
    }
)
C_SIM, C_LAT, C_CON, C_SVEA, C_FUND = "black", "#d62728", "#1f77b4", "#2ca02c", "#7f7f7f"


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def _arrow(ax, x0, y0, x1, y1, color="k", lw=1.5, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12, color=color, lw=lw))


def fig_setup(res):
    """01: labelled setup schematic (not to scale; lengths quoted from the cpw = 40 run)."""
    lat, con = res["lattice"], res["continuum"]
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.set_xlim(-3.2, 11.0)
    ax.set_ylim(-1.9, 2.3)
    ax.axis("off")
    ax.add_patch(Rectangle((-3.0, -1.0), 0.7, 2.0, fc="#dddddd", ec="k"))
    ax.add_patch(Rectangle((10.1, -1.0), 0.7, 2.0, fc="#dddddd", ec="k"))
    ax.text(-2.65, 0, "CPML", rotation=90, ha="center", va="center")
    ax.text(10.45, 0, "CPML", rotation=90, ha="center", va="center")
    ax.add_patch(Rectangle((-2.3, -1.0), 2.3, 2.0, fc="#f4f4ff", ec="none"))
    ax.text(-1.15, -1.35, r"background $\varepsilon_{r}=\varepsilon_{2}$" + "\n(index-matched at $2\\omega$)",
            ha="center", va="top", fontsize=8.5)
    ax.add_patch(Rectangle((0.0, -1.0), 10.1, 2.0, fc="#ffe9c9", ec="k"))
    ax.text(5.0, 1.25, "x-cut LiNbO$_3$ (semi-infinite: exit face beyond the lock-in light cone)", ha="center")
    ax.plot([-1.6, -1.6], [-1.0, 1.0], color="#9467bd", lw=3)
    ax.text(-1.6, 1.15, "$J_x$ sheet\n(CW, $\\lambda_1$ = 1064 nm)", ha="center", va="bottom", fontsize=8.5)
    _arrow(ax, -1.4, 0.55, 0.6, 0.55, color=C_FUND)
    ax.text(-0.4, 0.68, r"$\omega$", color=C_FUND, ha="center")
    xs = np.linspace(0.0, 9.6, 400)
    lc = 2.2
    ax.plot(xs, -0.15 + 0.55 * np.abs(np.sin(np.pi * xs / (2 * lc))), color=C_LAT, lw=1.6)
    ax.text(7.9, 0.5, r"$|a_2(z)|$ at $2\omega$", color=C_LAT, fontsize=9, va="center")
    for j in (1, 2, 3, 4):
        ax.plot([j * lc, j * lc], [-0.95, -0.25], color="k", lw=0.6, ls=":")
    ax.annotate("", xy=(0, -0.55), xytext=(lc, -0.55), arrowprops=dict(arrowstyle="<->", lw=1))
    ax.text(lc / 2, -0.62, "$L_c$", ha="center", va="top")
    ax.annotate("", xy=(lc, -0.55), xytext=(3 * lc, -0.55), arrowprops=dict(arrowstyle="<->", lw=1))
    ax.text(2 * lc, -0.62, "fringe period $2L_c$", ha="center", va="top")
    for zp in np.linspace(0.3, 9.3, 16):
        ax.plot(zp, 0.85, marker="v", color="k", ms=3)
    ax.text(5.0, 0.72, "lock-in at every node", ha="center", va="top", fontsize=8)
    _arrow(ax, 0.4, -1.75, 1.4, -1.75)
    ax.text(1.5, -1.75, "$z$ (beam = crystal $-x$)", va="center", fontsize=8.5)
    _arrow(ax, 4.6, -1.75, 4.6, -1.15, color="#8c564b")
    ax.text(4.75, -1.65, "$x$ = c axis: $E_x$ pump and harmonic, $d_{\\rm eff}=d_{33}$", va="center",
            fontsize=8.5, color="#8c564b")
    ax.set_title(
        f"Tutorial 3.2 set-up: $n_e(\\omega)$ = {np.sqrt(con['eps1']):.4f}, $n_e(2\\omega)$ = "
        f"{np.sqrt(con['eps2']):.4f}, continuum $L_c$ = {con['lc'] * UM:.3f} µm (Zelmon 1997; "
        f"$d_{{33}}$ = {sm.D33_PM_PER_V} pm/V, Shoji 1997)"
    )
    fig.savefig(FIG / "01_setup_schematic.png", bbox_inches="tight")
    plt.close(fig)


def fig_mesh(res, summary):
    """02: the 1D FIT mesh at the entry face and the resolution table of the sweep."""
    lat = res["lattice"]
    dz = lat["dz"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    k = np.arange(-4, 6)
    z_nodes = (k + 0.5) * dz
    ax.axvspan(0, z_nodes[-1] / dz + 0.5, color="#ffe9c9", label="LiNbO$_3$ (edge fill weight 1)")
    for zn in z_nodes / dz:
        ax.axvline(zn, color="0.5", lw=0.8)
    ax.plot(z_nodes / dz, np.zeros_like(z_nodes), "o", color="k", label=r"primal nodes: $E_x$ samples")
    ax.plot((z_nodes[:-1] + 0.5 * dz) / dz, np.zeros(len(z_nodes) - 1), "s", mfc="w", color="#1f77b4",
            label=r"dual nodes: $H_y$ samples")
    ax.axvline(0, color="k", lw=2)
    ax.text(0.05, 0.62, "entry face $z=0$\n(mid-cell)", fontsize=8.5)
    for m in range(0, 3):
        ax.annotate(f"$m={m}$", ((m + 0.5), -0.12), ha="center", fontsize=8)
    ax.set_xlim(-4.2, 5.8)
    ax.set_ylim(-0.4, 1.0)
    ax.set_yticks([])
    ax.set_xlabel(r"$z/\Delta z$")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
    ax.set_title(
        f"1D FIT line along z (3 x 3 periodic cells transversally), cpw = 40:\n"
        f"$\\Delta z$ = {dz * 1e9:.2f} nm, $\\Delta t$ = {lat['dt'] * 1e18:.1f} as, $z_m=(m+1/2)\\Delta z$"
    )
    ax2.axis("off")
    rows = [
        [str(r["cpw"]), str(r["cpw"] // 2), f"{r['lc_over_dz']:.0f}", f"{100 * r['lc_rel_diff_lattice_vs_continuum']:+.2f}"]
        for r in summary["convergence"]
    ]
    tab = ax2.table(
        cellText=rows,
        colLabels=["cpw ($\\omega$)", "cpw ($2\\omega$)", "$L_c/\\Delta z$", "$L_c^{lat}/L_c-1$ [%]"],
        loc="center",
        cellLoc="center",
    )
    tab.scale(1.0, 1.25)
    ax2.set_title("Resolution sweep (cells per wavelength in LiNbO$_3$)")
    fig.tight_layout()
    fig.savefig(FIG / "02_mesh.png", bbox_inches="tight")
    plt.close(fig)


def fig_snapshot(res):
    """03: E_x(z) snapshot and its fundamental / second-harmonic parts."""
    s = res["snapshot"]
    z = np.asarray(s["z_m"]) * UM
    t = s["t_s"]
    omega = 2.0 * np.pi * sm.c / sm.LAMBDA1_M
    a1 = np.asarray(s["a1_re"]) + 1j * np.asarray(s["a1_im"])
    a2 = np.asarray(s["a2_re"]) + 1j * np.asarray(s["a2_im"])
    ex = np.asarray(s["ex_V_per_m"])
    e1 = np.real(a1 * np.exp(1j * omega * t))
    e2 = np.real(a2 * np.exp(2j * omega * t))
    lc = res["lattice"]["lc"] * UM
    zmax = res["inputs"]["n_lc"] * lc
    sel = z <= zmax
    inside = sel & (z > 0)
    ratio = np.max(np.abs(a2[inside])) / np.mean(np.abs(a1[inside]))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 5.4), sharex=True)
    ax1.plot(z[sel], ex[sel] / 1e6, color=C_SIM, lw=0.8, label="$E_x(z, t)$ (simulation)")
    ax1.plot(z[sel], e1[sel] / 1e6, color=C_FUND, lw=1.2, ls="--", label=r"fundamental Re$[a_1 e^{i\omega t}]$")
    ax1.set_ylabel("$E_x$ [MV/m]")
    ax1.axvspan(z[sel][0], 0, color="#f4f4ff")
    ax1.legend(loc="upper right", ncol=2)
    ax1.set_title(f"Field snapshot at t = {t * 1e15:.1f} fs (cpw = 40); peak $|a_2|/|a_1|$ = {ratio:.1e}")
    ax2.plot(z[sel], e2[sel] / 1e3, color=C_LAT, lw=0.8, label=r"harmonic Re$[a_2 e^{2i\omega t}]$")
    ax2.plot(z[sel], np.abs(a2[sel]) / 1e3, color="k", lw=1.2, label="envelope $|a_2|$")
    ax2.plot(z[sel], (ex[sel] - e1[sel]) / 1e3, color=C_SVEA, lw=0.6, alpha=0.6, label="$E_x$ - fundamental")
    for j in (1, 2, 3, 4):
        ax2.axvline(j * lc, color="0.4", ls=":", lw=0.8)
    ax2.set_ylabel("$E_x$ at $2\\omega$ [kV/m]")
    ax2.set_xlabel("z [µm] (crystal starts at z = 0; dotted: multiples of the lattice $L_c$)")
    ax2.axvspan(z[sel][0], 0, color="#f4f4ff")
    ax2.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "03_field_snapshot.png", bbox_inches="tight")
    plt.close(fig)


def fig_maker(res):
    """04: Maker fringes, simulation vs lattice Green sum vs continuum Green function vs continuum SVEA."""
    m, z, a1, a2 = sm.profile_arrays(res)
    p = sm.predictions(res, m, a1)
    lc_l, lc_c = res["lattice"]["lc"] * UM, res["continuum"]["lc"] * UM
    met = res["metrics"]
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(9.0, 6.0), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    zz = z * UM
    ax.plot(zz, p["lattice"] / 1e3, color=C_LAT, lw=2.2, label="lattice Green sum $S_m$ (exact on the grid)")
    ax.plot(zz, p["continuum"] / 1e3, color=C_CON, lw=1.4, ls="--", label="continuum Green function (Zelmon $n_e$)")
    ax.plot(zz, p["svea"] / 1e3, color=C_SVEA, lw=1.2, ls=":", label="continuum SVEA $|\\kappa| E_1^2 L\\,$sinc")
    step = max(1, len(zz) // 160)
    ax.plot(zz[::step], np.abs(a2[::step]) / 1e3, "o", ms=3.2, mfc="none", color=C_SIM, label="FIT simulation (lock-in)")
    for j, (zl, zc) in enumerate(((2 * lc_l, 2 * lc_c), (4 * lc_l, 4 * lc_c))):
        ax.axvline(zl, color=C_LAT, lw=0.8, ls=":")
        ax.axvline(zc, color=C_CON, lw=0.8, ls=":")
    ax.set_ylabel("$|a_2|$ [kV/m]")
    ax.set_ylim(top=1.45 * np.max(p["continuum"]) / 1e3)
    ax.legend(loc="upper center", fontsize=8, ncol=2)
    ax.set_title(
        f"Maker fringes in LiNbO$_3$ at cpw = {res['inputs']['cpw']}: period {met['fringe_period_sim_m'] * UM:.4f} µm "
        f"= $2L_c^{{lat}}$ ({100 * met['period_rel_err_vs_2lc_lattice']:+.4f} %), "
        f"vs $2L_c^{{cont}}$ {100 * met['period_rel_err_vs_2lc_continuum']:+.1f} %"
    )
    rel = np.abs(np.abs(a2) - p["lattice"]) / np.max(p["lattice"])
    axr.semilogy(zz, rel, color=C_SIM, lw=1, label="|sim - lattice| / max(lattice)")
    rel_c = np.abs(np.abs(a2) - p["continuum"]) / np.max(p["lattice"])
    axr.semilogy(zz, rel_c, color=C_CON, lw=1, ls="--", label="|sim - continuum| / max(lattice)")
    axr.set_ylabel("residual")
    axr.set_xlabel("depth z in the crystal [µm]  (dotted: 2$L_c$, 4$L_c$ lattice (red) and continuum (blue))")
    axr.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "04_maker_fringes.png", bbox_inches="tight")
    plt.close(fig)


def fig_pump(summary):
    """05: SH power vs pump power, log-log slope 2."""
    rows = summary["pump"]
    p1 = np.array([r["a1_abs_mean_V_per_m"] for r in rows]) ** 2
    p2 = np.array([r["a2_abs_at_lc_V_per_m"] for r in rows]) ** 2
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.loglog(p1 / p1[0], p2 / p2[0], "o", color=C_SIM, ms=7, mfc="none", label="FIT simulation, $z = L_c$")
    xg = np.array([1.0, p1[-1] / p1[0]])
    ax.loglog(xg, xg**2, color=C_LAT, lw=1.2, label="slope 2 (undepleted pump)")
    ax.loglog(xg, xg**1, color="0.6", lw=1, ls="--", label="slope 1 (for scale)")
    ax.set_xlabel(r"pump power $\propto |a_1|^2$ (relative)")
    ax.set_ylabel(r"SH power $\propto |a_2|^2$ (relative)")
    ax.set_title(f"Fitted slope {summary['pump_slope_P2_vs_P1']:.5f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "05_pump_scaling.png", bbox_inches="tight")
    plt.close(fig)


def fig_convergence(summary):
    """06: lattice vs continuum with resolution."""
    rows = summary["convergence"]
    cpw = np.array([r["cpw"] for r in rows], float)
    cpw_dense = np.geomspace(20, 320, 40)
    lc_dense = np.array([abs(sm.wavenumbers(x)["lc"] / sm.wavenumbers(None)["lc"] - 1.0) for x in cpw_dense])
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    ax.loglog(cpw_dense, lc_dense, color=C_LAT, lw=1.5, label=r"$|L_c^{lat}/L_c^{cont}-1|$ (analytic, lattice $k$)")
    ax.loglog(cpw, [abs(r["period_rel_err_vs_2lc_continuum"]) for r in rows], "o", color=C_CON, mfc="none", ms=7,
              label="simulated fringe period vs $2L_c^{cont}$")
    ax.loglog(cpw, [abs(r["period_rel_err_vs_2lc_lattice"]) for r in rows], "s", color=C_SIM, ms=5,
              label="simulated fringe period vs $2L_c^{lat}$")
    ax.loglog(cpw, [r["rel_err_lattice_near_lc"] for r in rows], "^", color=C_SIM, mfc="none", ms=6,
              label="$|a_2|$ sim vs lattice at $z = L_c$")
    ax.loglog(cpw, [r["rel_err_continuum_near_lc"] for r in rows], "v", color=C_CON, ms=6,
              label="$|a_2|$ sim vs continuum Green at $z = L_c$")
    ax.loglog(cpw, [r["rel_err_svea_near_lc"] for r in rows], "D", color=C_SVEA, mfc="none", ms=5,
              label="$|a_2|$ sim vs continuum SVEA at $z = L_c$")
    g = lc_dense[0] * (cpw_dense / cpw_dense[0]) ** -2
    ax.loglog(cpw_dense, 0.5 * g, color="k", lw=0.8, ls="--", label=r"$\propto$ cpw$^{-2}$")
    ax.set_xlabel("cells per fundamental wavelength in LiNbO$_3$ (cpw)")
    ax.set_ylabel("relative difference")
    ax.set_title("Continuum vs lattice: O(h$^2$) in the phase mismatch, amplified by $n/\\Delta n$")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "06_convergence.png", bbox_inches="tight")
    plt.close(fig)


def fig_deff():
    """07: d_eff of a rotated x-cut plate: closed form, tensor rotation, and the R^T mutant."""
    phi = np.linspace(-np.pi, np.pi, 361)
    dpar, dcr = sm.d_eff_closed_form_m_per_V(phi)
    pts = np.deg2rad(np.arange(-180, 181, 20))
    t = np.array([sm.d_eff_from_tensor_m_per_V(p) for p in pts])
    tm = np.array([sm.d_eff_from_tensor_m_per_V(p, transpose_mutant=True) for p in pts])
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(np.rad2deg(phi), dpar * 1e12, color=C_LAT, label=r"$d_{\rm par}$ closed form ($x\to x$)")
    ax.plot(np.rad2deg(phi), dcr * 1e12, color=C_CON, label=r"$d_{\rm cross}$ closed form ($x\to y$)")
    ax.plot(np.rad2deg(pts), t[:, 0] * 1e12, "o", color=C_LAT, mfc="none", label="rotate_chi2 + d_eff_m_per_V")
    ax.plot(np.rad2deg(pts), t[:, 1] * 1e12, "o", color=C_CON, mfc="none")
    ax.plot(np.rad2deg(pts), tm[:, 0] * 1e12, "x", color="0.4", label=r"mutant: $R^{T}$ instead of $R$")
    ax.plot(np.rad2deg(pts), tm[:, 1] * 1e12, "x", color="0.4")
    ax.set_xlabel(r"rotation of the x-cut plate about the beam, $\varphi$ [deg] (c axis from $x$)")
    ax.set_ylabel(r"$d_{\rm eff}$ [pm/V]")
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_title("LiNbO$_3$ (3m): $d_{33}$ = 25.2, $d_{31}$ = 4.6 pm/V (Shoji 1997), Kleinman symmetric")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "07_deff_rotation.png", bbox_inches="tight")
    plt.close(fig)


def fig_depletion():
    """08: phase-matched depleted-pump efficiency tanh^2 vs the undepleted law (analytic)."""
    from wakis.chi2 import shg_depleted_efficiency

    x = np.linspace(0, 3, 300)
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.plot(x, shg_depleted_efficiency(x, 1.0), color=C_LAT, lw=1.8, label=r"$\tanh^2(L/L_{NL})$ (depleted, $\Delta k=0$)")
    ax.plot(x, x**2, color=C_CON, ls="--", label=r"$(L/L_{NL})^2$ (undepleted)")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"$L / L_{NL}$")
    ax.set_ylabel(r"conversion efficiency $\eta$")
    ax.set_title("Pump depletion (Armstrong et al. 1962)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "08_pump_depletion.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    base = load("conv_cpw40")
    summary = load("summary")
    fig_setup(base)
    fig_mesh(base, summary)
    fig_snapshot(base)
    fig_maker(base)
    fig_pump(summary)
    fig_convergence(summary)
    fig_deff()
    fig_depletion()


if __name__ == "__main__":
    main()
