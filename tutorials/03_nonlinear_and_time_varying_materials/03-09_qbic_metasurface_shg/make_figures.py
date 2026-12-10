# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Figures of Tutorial 3.9 (SHG at a quasi-BIC of a slanted TiO2 grating on x-cut LN) from data/summary.json,
data/spectra.json and the field planes in data/shg/*.npz. The mesh figure builds one unit cell (< 1 s).

Usage::

    python make_figures.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402
from scipy.constants import epsilon_0  # noqa: E402

import qbic_analysis as qa  # noqa: E402
import qbic_model as qm  # noqa: E402

DATA = HERE / "data"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.6,
        "savefig.dpi": 170,
        "figure.dpi": 110,
    }
)
C_LN = "#9ecae1"
C_LN_DARK = "#2b6ca3"
C_SIO2 = "#e5e5e5"
C_TIO2 = "#f4c27a"
C_TIO2_DARK = "#b9770e"
C_PUMP = "#c0392b"
C_SH = "#1f5fbf"
C_GREY = "#555555"

NM = 1e9


def _summary():
    p = DATA / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def _save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


# ================================================================== 01 set-up schematic
def fig01_setup():
    fig, ax = plt.subplots(figsize=(9.4, 4.9))
    p, w, hb, hl = qm.PERIOD_M * NM, qm.WIDTH_M * NM, qm.H_TIO2_M * NM, qm.H_LN_M * NM
    x0, x1 = -1.5 * p, 2.45 * p
    ax.add_patch(Rectangle((x0, -700), x1 - x0, 700, fc=C_SIO2, ec="none"))
    ax.add_patch(Rectangle((x0, 0), x1 - x0, hl, fc=C_LN, ec=C_LN_DARK, lw=0.8))
    for k in (-1, 0, 1):
        v = qm.bar_vertices(qm.SLANT_DEG) * NM
        v[:, 0] += k * p
        ax.add_patch(Polygon(v, closed=True, fc=C_TIO2, ec=C_TIO2_DARK, lw=1.0))
    ax.text(x0 + 60, -350, "SiO$_2$ substrate", va="center", fontsize=9)
    ax.text(x0 + 60, 0.5 * hl, "x-cut LiNbO$_3$  610 nm", va="center", fontsize=9, color="#0b3c66")
    ax.text(-p + 0.0, hl + 0.5 * hb, "TiO$_2$\nnano-PER", ha="center", va="center", fontsize=8.5)
    # dimensions
    vb = qm.bar_vertices(qm.SLANT_DEG) * NM
    ax.annotate("", xy=(vb[3, 0], hl + hb + 45), xytext=(vb[2, 0], hl + hb + 45), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(0.5 * (vb[3, 0] + vb[2, 0]), hl + hb + 75, f"W = {w:.0f} nm", ha="center", fontsize=8.5)
    ax.annotate("", xy=(vb[1, 0] + 30, hl), xytext=(vb[1, 0] + 30, hl + hb), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(vb[1, 0] + 50, hl + 0.35 * hb, f"{hb:.0f} nm", fontsize=8.5)
    ax.annotate("", xy=(0, hl + hb + 230), xytext=(p, hl + hb + 230), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(0.5 * p, hl + hb + 265, f"P = {p:.0f} nm", ha="center", fontsize=8.5)
    # slant angle
    xv = vb[0, 0]
    ax.plot([xv, xv], [hl, hl + hb], ls=":", color="k", lw=0.8)
    ax.text(xv - 15, hl + hb - 90, r"$\alpha$ = 5$^\circ$", ha="right", fontsize=8.5)
    # pump and SH
    ax.add_patch(FancyArrowPatch((1.55 * p, 2350), (1.55 * p, 1450), arrowstyle="-|>", mutation_scale=14, color=C_PUMP, lw=2))
    ax.text(1.55 * p + 50, 2000, r"pump $\omega$, $\lambda\approx$1.765 $\mu$m" "\n" r"$E\parallel$ wires $\parallel Z$ (TE)", color=C_PUMP, fontsize=8.5)
    ax.plot(1.55 * p - 55, 1900, marker="o", ms=7, mfc="none", mec=C_PUMP)
    ax.plot(1.55 * p - 55, 1900, marker=".", ms=3, color=C_PUMP)
    ax.add_patch(FancyArrowPatch((0.1 * p, -150), (0.1 * p, -650), arrowstyle="-|>", mutation_scale=14, color=C_SH, lw=2))
    ax.text(0.1 * p + 40, -480, r"SH $2\omega$ (collected)", color=C_SH, fontsize=8.5)
    ax.add_patch(FancyArrowPatch((-0.55 * p, 1450), (-0.55 * p, 1900), arrowstyle="-|>", mutation_scale=12, color=C_SH, lw=1.4, ls="--"))
    ax.text(-0.55 * p - 40, 1700, r"SH $2\omega$ (air)", color=C_SH, fontsize=8.5, ha="right")
    # monitor / source planes
    pl_src, pl_r, pl_t = 1120 + 900, 1120 + 450, -700
    for yv, lab, col in ((pl_src, "source sheet $K_z$", C_PUMP), (pl_r, "monitor (reflection)", C_GREY), (pl_t, "monitor (transmission)", C_GREY)):
        ax.axhline(yv, xmin=0.02, xmax=0.55, ls="--", lw=0.9, color=col)
        ax.text(x0 + 40, yv + 25, lab, fontsize=7.5, color=col)
    # axes (grid and crystal)
    ox, oy = 1.85 * p, 200
    for dx, dy, lab in ((180, 0, "x  (crystal $-Y$)"), (0, 180, "y  (crystal $X$)")):
        ax.add_patch(FancyArrowPatch((ox, oy), (ox + dx, oy + dy), arrowstyle="-|>", mutation_scale=10, color="k", lw=1))
        ax.text(ox + dx + 10, oy + dy + 10, lab, fontsize=8)
    ax.plot(ox, oy, marker="o", ms=6, mfc="none", mec="k")
    ax.plot(ox, oy, marker=".", ms=2, color="k")
    ax.text(ox - 40, oy - 30, "z = wires\n= optic axis $Z$", fontsize=8, ha="right", va="center")
    ax.text(x0 + 40, 2450, "Bloch-periodic unit cell (x), CPML above and below (y); 1 cell along z", fontsize=8.5)
    ax.set_xlim(x0, x1)
    ax.set_ylim(-800, 2600)
    ax.set_aspect("equal")
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("y [nm]")
    ax.set_title("Set-up (Hou et al. 2026): TE pump, $E\\parallel Z$, drives $P_Z = \\varepsilon_0\\chi_{ZZZ}E_Z^2$, $\\chi_{ZZZ} = 2d_{33}$")
    _save(fig, "01_setup_schematic.png")


# ================================================================== 02 mesh
def fig02_mesh(n_per):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s, meta, _ = qm.build(qm.SLANT_DEG, cpw=20, n_per=n_per)
    n = s.N
    eps = 1.0 / (np.asarray(s.ieps.toarray())[2 * n : 3 * n] * epsilon_0)
    eps = eps.reshape(s.Nx, s.Ny, s.Nz, order="F")[:-1, :, 0]
    x = np.asarray(s.grid.x)[:-1] * NM
    y = np.asarray(s.grid.y) * NM
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axs[0]
    pm = ax.pcolormesh(np.r_[x, x[-1] + (x[1] - x[0])] - 0.5 * (x[1] - x[0]), np.r_[y, y[-1] + (y[1] - y[0])] - 0.5 * (y[1] - y[0]), eps.T, cmap="viridis", shading="flat")
    ax.axhspan(y[0], meta["y_pml_lo_m"] * NM, color="w", alpha=0.25, hatch="//", lw=0)
    ax.axhspan(meta["y_pml_hi_m"] * NM, y[-1], color="w", alpha=0.25, hatch="//", lw=0)
    pl = qm.planes(meta)
    for key, lab in (("y_src", "source"), ("y_refl", "R monitor"), ("y_trans", "T monitor")):
        ax.axhline(pl[key] * NM, color="w", ls="--", lw=0.9)
        ax.text(x[0] + 10, pl[key] * NM + 30, lab, color="w", fontsize=7.5)
    ax.text(x[0] + 10, meta["y_pml_hi_m"] * NM + 80, "CPML", color="w", fontsize=8)
    ax.text(x[0] + 10, y[0] + 80, "CPML", color="w", fontsize=8)
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("y [nm]")
    ax.set_title(f"$\\varepsilon_{{zz}}$ on the E$_z$ edges, 20 cpw ({meta['nx']} x {meta['ny']} cells)")
    fig.colorbar(pm, ax=ax, label=r"$\varepsilon_{zz}$ [-]", shrink=0.8)
    ax = axs[1]
    ax.pcolormesh(np.r_[x, x[-1] + (x[1] - x[0])] - 0.5 * (x[1] - x[0]), np.r_[y, y[-1] + (y[1] - y[0])] - 0.5 * (y[1] - y[0]), eps.T, cmap="viridis", shading="flat", edgecolors="k", linewidth=0.15)
    v = qm.bar_vertices(qm.SLANT_DEG) * NM
    ax.add_patch(Polygon(v, closed=True, fc="none", ec="w", lw=1.4, ls="--"))
    ax.axhline(0, color="w", lw=1.0, ls=":")
    ax.axhline(qm.H_LN_M * NM, color="w", lw=1.0, ls=":")
    ax.set_xlim(x[0] - 0.5 * (x[1] - x[0]), x[-1] + 0.5 * (x[1] - x[0]))
    ax.set_ylim(-250, qm.H_LN_M * NM + qm.H_TIO2_M * NM + 200)
    ax.set_aspect("equal")
    ax.set_xlabel("x [nm]")
    ax.set_title(
        f"zoom: h = {meta['h_m'] * NM:.1f} nm; slant offset {meta['slant_offset_m'] * NM:.0f} nm\n"
        "sub-cell fill on the walls, y nodes on both film interfaces"
    )
    ax.text(-460, 0.5 * qm.H_LN_M * NM, "LN ($n_e^2$)", color="w", fontsize=8.5)
    ax.text(-460, -150, "SiO$_2$", color="w", fontsize=8.5)
    _save(fig, "02_mesh_permittivity.png")


# ================================================================== 03 linear: calibration, Q(alpha), convergence
def fig03_linear(S):
    L = S["linear"]
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.9))
    ax = axs[0]
    rows = L["calib"]["rows"]
    n = [r["n_per"] for r in rows]
    ax.plot(n, [r["lam_te10_nm"] for r in rows], "o-", color=C_SH, label="TE$_{10}$ (BIC), this model")
    ax.plot(n, [r["lam_te20_nm"] for r in rows], "s-", color=C_PUMP, label="TE$_{20}$ (leaky), this model")
    ax.axhline(qm.LAM_TE10_BIC_PAPER_NM, color=C_SH, ls=":", lw=1.0, label="paper Fig. 1d TE$_{10}$")
    ax.axhline(qm.LAM_TE20_PAPER_NM, color=C_PUMP, ls=":", lw=1.0, label="paper Fig. 1d TE$_{20}$")
    ax.axvline(L["calib"]["n_per_star"], color="k", lw=0.8, ls="--")
    ax.text(L["calib"]["n_per_star"] + 0.005, ax.get_ylim()[0] + 1, f"$n_{{PER}}$ = {L['calib']['n_per_star']:.3f}", fontsize=8)
    ax.set_xlabel(r"TiO$_2$ nano-PER index $n_{PER}$ [-]")
    ax.set_ylabel(r"$\lambda$ at $k_x = 0$, $\alpha = 0$ [nm]")
    ax.set_title("(a) inferring the unreported $n_{PER}$")
    ax.legend(fontsize=7.5)
    ax = axs[1]
    qa_ = L["q_alpha"]
    a = np.array(qa_["alpha_deg"])
    ax.loglog(a, qa_["Q"], "o", color=C_SH, label="FIT ring-down (20 cpw)")
    ag = np.logspace(np.log10(a.min() * 0.8), np.log10(a.max() * 1.2), 100)
    ax.loglog(ag, qa_["Q0_sin2"] / np.sin(np.deg2rad(ag)) ** 2, "--", color="k", lw=1, label=rf"$Q_0/\sin^2\alpha$, $Q_0$ = {qa_['Q0_sin2']:.0f}")
    ax.loglog([qm.SLANT_DEG], [qm.Q_TE10_SIM_PAPER_5DEG], "*", ms=12, color=C_PUMP, label="paper: 'about $10^5$' at 5$^\\circ$")
    ax.set_xlabel(r"slant angle $\alpha$ [deg]")
    ax.set_xticks([2.5, 5, 10, 20])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(r"radiative $Q$ of TE$_{10}$ [-]")
    ax.set_title(f"(b) quasi-BIC: fitted slope {qa_['slope_alpha_le_10']:.2f} ($\\alpha\\leq 10^\\circ$)")
    ax.legend(fontsize=7.5)
    ax = axs[2]
    cv = L["convergence"]
    for key, col, mk in (("a5", C_SH, "o"), ("a10", C_PUMP, "s")):
        c = np.array(cv[key]["cpw"])
        q = np.array(cv[key]["Q"])
        ax.semilogx(c, q / q[-1], mk + "-", color=col, label=f"Q, $\\alpha$ = {key[1:]}$^\\circ$")
    c0 = np.array(cv["a0"]["cpw"])
    lam0 = np.array(cv["a0"]["lam_nm"])
    ax2 = ax.twinx()
    ax2.semilogx(c0, lam0 - lam0[-1], "^:", color="k", label=r"$\lambda_{BIC} - \lambda_{BIC}$(40 cpw)")
    ax2.set_ylabel(r"$\Delta\lambda_{BIC}$ [nm]")
    ax.set_xlabel("cells per wavelength in the highest-index material")
    ax.set_xticks([10, 15, 20, 30, 40])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(r"$Q / Q$(40 cpw) [-]")
    ax.set_title("(c) convergence")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="center right")
    fig.tight_layout()
    _save(fig, "03_bic_calibration_q_alpha_convergence.png")


# ================================================================== 04 spectra and oblique incidence
def fig04_spectra(S):
    spec = json.loads((DATA / "spectra.json").read_text())
    zoom = sorted((k for k in spec if k.startswith("zoom_")), key=lambda k: float(k.split("_a")[1].split("_")[0]))
    fig, axs = plt.subplots(1, 3 if zoom else 2, figsize=(15.4 if zoom else 10.6, 3.9))
    if zoom:
        ax = axs[1]
        fano = S["linear"].get("fano", {})
        for key, col in zip(zoom, (C_SH, C_PUMP, C_GREY)):
            lam = np.array(spec[key]["lam_nm"])
            a = float(key.split("_a")[1].split("_")[0])
            q = fano.get(key, {}).get("Q_ringdown")
            lam0 = fano.get(key, {}).get("lambda0_nm", lam[np.argmin(spec[key]["T0"])])
            x = (lam - lam0) / (lam0 / q) if q else lam - lam0
            lab = f"$\\alpha$ = {a:g}$^\\circ$"
            if key in fano:
                lab += f": $Q_{{Fano}}$ = {fano[key]['Q_fano']:.4g} (ring-down {q:.4g})"
            ax.plot(x, spec[key]["T0"], color=col, lw=1.3, label=lab)
        ax.set_xlabel(r"$(\lambda - \lambda_0)$ / linewidth $(\lambda_0/Q)$ [-]")
        ax.set_ylabel("$T_0$ [-]")
        ax.set_title("(b) resolved q-BIC Fano lines")
        ax.legend(fontsize=7.0)
    ax = axs[0]
    for key, col in (("spec_a0_c20", "k"), ("spec_a10_c20", C_SH), ("spec_a20_c20", C_PUMP)):
        if key in spec:
            a = key.split("_a")[1].split("_")[0]
            ax.plot(spec[key]["lam_nm"], spec[key]["T0"], color=col, lw=1.1, label=f"$\\alpha$ = {a}$^\\circ$")
    ax.set_xlabel(r"wavelength $\lambda$ [nm]")
    ax.set_ylabel("zero-order transmittance $T_0$ [-]")
    ax.set_title("(a) normal incidence: broad TE$_{20}$ dip, narrow q-BIC")
    ax.legend(fontsize=8)
    ax = axs[-1]
    th = S["linear"]["q_theta_a5"]
    t = np.array(th["theta_deg"])
    sel = t > 0
    ax.loglog(t[sel], np.array(th["Q"])[sel], "o-", color=C_SH, label=r"q-BIC (TE$_{10}$ branch)")
    ax.loglog(t[sel], np.array(th["Q_te20"])[sel], "s--", color=C_GREY, label=r"leaky TE$_{20}$ branch")
    ax.axhline(th["Q"][0], color=C_SH, lw=0.8, ls=":", label=r"q-BIC at $\theta = 0$")
    ax.axhspan(*qm.Q_LASER_RANGE, color=C_PUMP, alpha=0.15, label="ps-laser Q (paper)")
    ax.set_xlabel(r"incidence angle $\theta$ [deg] ($\alpha$ = 5$^\circ$, Bloch $k_x$)")
    ax.set_ylabel(r"$Q$ [-]")
    ax.set_title(r"(%s) tilting the pump mixes the q-BIC with TE$_{20}$" % ("c" if zoom else "b"))
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, "04_spectra_and_oblique_q.png")


# ================================================================== 05 fields
def fig05_fields(S, case="a10"):
    if not (DATA / "shg" / f"{case}_td.npz").exists():
        return
    js, ez = qa.load_run(case, "td")
    x = np.asarray(js["x_nodes_m"]) * NM
    y = np.asarray(js["y_nodes_m"]) * NM
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 4.6))
    sel = (y > -900) & (y < 1900)
    for ax, k, title, cmap in (
        (axs[0], 0, r"pump $|E_z(\omega)| / E_{inc}$", "magma"),
        (axs[1], 1, r"SH Re $E_z(2\omega)$ [V/m]", "RdBu_r"),
    ):
        f = ez[k][:, sel]
        if k == 0:
            data = np.abs(f) / js["e_inc_V_m"]
            vmin, vmax = 0, data.max()
        else:
            data = np.real(f)
            vmax = np.percentile(np.abs(data), 99.5)
            vmin = -vmax
        xx = np.r_[x, x[-1] + x[1] - x[0]]
        xx = np.r_[xx - (x[1] - x[0]) / 2]
        # two periods side by side for readability
        d2 = np.concatenate([data, data], axis=0)
        x2 = np.r_[xx[:-1], xx[:-1] + qm.PERIOD_M * NM, xx[-1] + qm.PERIOD_M * NM]
        yy = np.r_[y[sel] - (y[1] - y[0]) / 2, y[sel][-1] + (y[1] - y[0]) / 2]
        pm = ax.pcolormesh(x2, yy, d2.T, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
        for sh in (0, qm.PERIOD_M * NM):
            v = qm.bar_vertices(js["case"]["alpha_deg"]) * NM
            v[:, 0] += sh
            ax.add_patch(Polygon(v, closed=True, fc="none", ec="w" if k == 0 else "k", lw=0.9))
        ax.axhline(0, color="w" if k == 0 else "k", lw=0.6, ls=":")
        ax.axhline(qm.H_LN_M * NM, color="w" if k == 0 else "k", lw=0.6, ls=":")
        ax.set_aspect("equal")
        ax.set_xlabel("x [nm]")
        ax.set_title(title)
        fig.colorbar(pm, ax=ax, shrink=0.75)
    axs[0].set_ylabel("y [nm]")
    fig.suptitle(f"Steady state at the q-BIC, $\\alpha$ = {js['case']['alpha_deg']:g}$^\\circ$ (chi2 time-domain run, 20 cpw)", fontsize=10)
    fig.tight_layout()
    _save(fig, "05_pump_and_sh_fields.png")


# ================================================================== 06 SHG laws
def fig06_laws(S):
    sh = S["shg"]
    fig, axs = plt.subplots(1, 4, figsize=(15.0, 3.7))
    ax = axs[0]
    pw = sh["power_law"]
    i_inc = np.array(pw["I_inc"]) * 1e-7  # W/m^2 -> kW/cm^2
    ax.loglog(i_inc, pw["I_sh"], "o", color=C_SH, ms=7, label="chi2 FIT, $\\alpha$ = 10$^\\circ$")
    ax.loglog(i_inc, pw["I_sh"][1] * (i_inc / i_inc[1]) ** 2, "--", color="k", lw=1, label="slope 2")
    ax.set_xlabel("pump intensity [kW/cm$^2$]")
    ax.set_ylabel("SH intensity, substrate zero order [W/m$^2$]")
    ax.set_title(f"(a) undepleted: slope {pw['slope']:.4f}")
    ax.legend(fontsize=7.5)
    ax = axs[1]
    ev = sh["eta_vs_q"]
    q = np.array(ev["Q"])
    eta = np.array(ev["eta_m2_W"]) * qa.M2_PER_W_TO_CM2_PER_GW
    ax.loglog(q, eta, "o", color=C_SH, ms=7, label="chi2 FIT (CW)")
    for qq, ee, aa in zip(q, eta, ev["alpha_deg"]):
        ax.annotate(f"{aa:g}$^\\circ$", (qq, ee), textcoords="offset points", xytext=(4, -10), fontsize=7.5)
    qg = np.logspace(np.log10(q.min() * 0.7), np.log10(q.max() * 1.4), 50)
    ax.loglog(qg, ev["A_mean_m2_W"] * qa.M2_PER_W_TO_CM2_PER_GW * qg**2, "--", color="k", lw=1, label=r"$A\,Q^2$")
    ax.set_xlabel(r"radiative $Q$ (set by $\alpha$) [-]")
    ax.set_ylabel(r"$\eta = I_{2\omega}/I_\omega^2$ [cm$^2$/GW]")
    ax.set_title(f"(b) resonant law: slope {ev['slope']:.3f}")
    ax.legend(fontsize=7.5)
    ax = axs[2]
    det = sh["detuning"]
    dg = np.linspace(-4.5, 4.5, 400)
    ax.plot(dg, qa.tcmt_detuning(dg), "-", color="k", lw=1, label=r"TCMT $1/(1+\delta^2)^2$ (ring-down $Q$)")
    w = det["U_lorentz_width_hwhm"]
    ax.plot(dg, qa.tcmt_detuning(dg / w), "--", color=C_GREY, lw=1, label=f"same, width x{w:.2f} (fit to $U$)")
    ax.plot(det["delta_hwhm"], np.array(det["U_rel"]) ** 2, "s", mfc="none", color=C_SH, ms=8, label=r"$(U/U_0)^2$, pump energy in LN")
    ax.plot(det["delta_hwhm"], det["eta_rel"], "o", color=C_PUMP, ms=4, label=r"$\eta/\eta_0$, chi2 FIT")
    ax.set_xlabel(r"pump detuning $\delta$ [ring-down HWHM]")
    ax.set_ylabel(r"$\eta(\delta)/\eta(0)$ [-]")
    ax.set_title(f"(c) SH tracks $|E|^4$ (max dev {det['eta_over_U2_max_dev']:.3f})")
    ax.legend(fontsize=7.5)
    ax = axs[3]
    mu = sh["mutations"]
    labels, vals = [], []
    for k, lab in (("a10_d33only", "$d_{31}=d_{22}=0$"), ("a10_d33zero", "$d_{33}=0$"), ("a10_dzero", "$d=0$"), ("a0_over_a10", r"$\alpha=0$ (BIC)")):
        if mu.get(k) is not None:
            labels.append(lab)
            vals.append(max(mu[k], 1e-40))
    ax.barh(range(len(vals)), vals, color=[C_SH, C_PUMP, C_GREY, C_LN_DARK][: len(vals)])
    ax.set_xscale("log")
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels)
    ax.axvline(1.0, color="k", lw=0.8, ls="--")
    for i, v in enumerate(vals):
        ax.text(v * 1.5, i, f"{v:.2g}", va="center", fontsize=7.5)
    ax.set_xlabel(r"$I_{2\omega}$ / $I_{2\omega}$(full tensor, $\alpha$ = 10$^\circ$) [-]")
    ax.set_title("(d) mutations")
    fig.tight_layout()
    _save(fig, "06_shg_laws_and_mutations.png")


# ================================================================== 07 overlap check
def fig07_overlap(S):
    ov = {k: v for k, v in S["shg"]["overlap"].items() if "error" not in v}
    if not ov:
        return
    cases = [k for k in ("a0", "a5", "a7", "a10", "a14", "a20") if k in ov]
    a = [float(c[1:]) for c in cases]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for key, mk, lab in (("y_trans", "o", "substrate"), ("y_refl", "s", "air")):
        r = [abs(ov[c][key]["ratio_abs"] - 1.0) for c in cases]
        ph = [abs(ov[c][key]["phase_diff_rad"]) for c in cases]
        ax.semilogy(a, r, mk + "-", color=C_SH, label=f"$||E^{{TD}}|/|E^{{ov}}| - 1|$, {lab}")
        ax.semilogy(a, ph, mk + "--", color=C_PUMP, label=f"|phase difference| [rad], {lab}")
    ax.axhline(0.09, color=C_GREY, ls=":", lw=1)
    ax.text(0.5, 0.1, "10 cpw (solver test, alpha = 28 deg)", fontsize=7.5, color=C_GREY)
    ax.axhline(0.02, color="k", ls="-.", lw=0.8)
    ax.text(0.5, 0.022, "test gate", fontsize=7.5)
    ax.set_xlabel(r"slant angle $\alpha$ [deg] (0 = BIC, non-resonant)")
    ax.set_ylabel("discrepancy [-]")
    ax.set_title("zero-order SH: chi2 time domain vs reciprocity overlap of linear runs (20 cpw)", fontsize=9)
    ax.set_ylim(1e-4, 0.3)
    ax.legend(fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.86))
    _save(fig, "07_td_vs_overlap.png")


# ================================================================== 08 experiment
def fig08_experiment(S):
    ex = S.get("experiment")
    if not ex:
        return
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    q = np.array(ex["Q_rad"])
    for key, col, lab in (("inf", "k", r"lossless ($Q_{nr}=\infty$)"), ("10000", C_SH, r"$Q_{nr} = 10^4$"), ("3000", C_PUMP, r"$Q_{nr} = 3\times10^3$")):
        ax.loglog(q, ex["cases"][key]["eta_I_norm_cm2_GW"], color=col, label=lab)
    at = [r for r in ex.get("at_theta", []) if 0 < r["theta_deg"] <= 2.0]
    ax.plot([r["Q"] for r in at], [r["eta_I_norm_cm2_GW"] for r in at], "o", color="k", ms=5, mfc="w", zorder=5)
    for r in at:
        ax.annotate(f"$\\theta$={r['theta_deg']:g}$^\\circ$", (r["Q"], r["eta_I_norm_cm2_GW"]), textcoords="offset points",
                    xytext=(3, -11), fontsize=7)
    ax.axhline(ex["measured_cm2_GW"], color=C_GREY, ls="--", lw=1)
    ax.text(q[0] * 1.1, ex["measured_cm2_GW"] * 1.25, "measured max (Hou et al.)", fontsize=8, color=C_GREY)
    ax.axvspan(*qm.Q_LASER_RANGE, color=C_PUMP, alpha=0.12, label="ps-laser Q range")
    ax.set_xlabel(r"radiative $Q$ of the q-BIC (set by $\alpha$ or $\theta$) [-]")
    ax.set_ylabel(r"$\eta_{I,norm}$ (7 ps pulses) [cm$^2$/GW]")
    ax.set_title("FIT-calibrated TCMT vs the measured device")
    ax.legend(fontsize=7.5)
    _save(fig, "08_vs_experiment.png")


def main():
    S = _summary()
    fig01_setup()
    n_per = S["model"]["n_per"] if S else qm.N_PER_DEFAULT
    fig02_mesh(n_per)
    if S is None:
        return
    fig03_linear(S)
    if (DATA / "spectra.json").exists():
        fig04_spectra(S)
    if S.get("shg", {}).get("runs"):
        fig05_fields(S)
        if all(k in S["shg"] for k in ("power_law", "eta_vs_q", "detuning", "mutations")):
            fig06_laws(S)
        fig07_overlap(S)
        fig08_experiment(S)


if __name__ == "__main__":
    main()
