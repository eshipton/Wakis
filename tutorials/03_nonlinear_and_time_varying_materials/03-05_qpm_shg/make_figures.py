# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Figures of Tutorial 3.5 (QPM SHG in PPLN) from the Batch summaries in ``data/``.

Every theory curve is computed here from ``qpm_model`` (Zelmon Sellmeier, lattice sums, sinc^2); every
simulation point is read from ``data/<group>.json`` written by ``run_sweeps.py``. Also writes
``figures/derived_numbers.json`` with the headline numbers quoted in the notebook and checked by the test.

Usage::

    python make_figures.py            # all figures
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

import qpm_model as qm  # noqa: E402

DATA = HERE / "data"
FIG = HERE / "figures"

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
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)
C_QPM = "#0b5394"
C_PM = "#111111"
C_UN = "#c0392b"
C_M3 = "#2e8b57"
C_MUT = "#e69f00"
C_TH = "#555555"


def load(group):
    """Load ``data/<group>.json`` (``None`` if absent)."""
    p = DATA / f"{group}.json"
    return json.loads(p.read_text()) if p.exists() else None


def runs_by_name(group):
    d = load(group)
    return {r["name"]: r for r in d["runs"]} if d else {}


def profile(r):
    """Return z, a1, a2, pred arrays of a run with profiles."""
    p = r["profile"]
    z = np.asarray(p["z"])
    a1 = np.asarray(p["a1_re"]) + 1j * np.asarray(p["a1_im"])
    a2 = np.asarray(p["a2_re"]) + 1j * np.asarray(p["a2_im"])
    pr = np.asarray(p["pred_re"]) + 1j * np.asarray(p["pred_im"])
    return z, a1, a2, pr, np.asarray(p["s_edge"])


def savefig(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}")


# ------------------------------------------------------------------------------------------------
def fig01_setup():
    """Labelled setup schematic with poled domains and the phase-matching vector diagram."""
    cc = qm.continuum_coherence()
    lc_um = cc["Lc"] * 1e6
    fig = plt.figure(figsize=(11.0, 4.6))
    ax = fig.add_axes([0.02, 0.08, 0.66, 0.84])
    ax.set_xlim(-3.2, 13.6)
    ax.set_ylim(-2.3, 2.6)
    ax.axis("off")
    # CPML layers
    for x0 in (-3.1, 12.6):
        ax.add_patch(Rectangle((x0, -1.2), 0.9, 2.4, fc="#d9d9d9", ec="k", lw=0.8, hatch="///"))
        ax.text(x0 + 0.45, 1.3, "CPML", ha="center", va="bottom", fontsize=9)
    # background (index matched at 2w)
    ax.add_patch(Rectangle((-2.2, -1.2), 2.2, 2.4, fc="#f3f3f3", ec="k", lw=0.6))
    ax.text(-0.75, 0.95, "background\n" + r"$\varepsilon(2\omega)$", ha="center", va="top", fontsize=7.5)
    # domains
    n_dom = 12
    for i in range(n_dom):
        up = i % 2 == 0
        ax.add_patch(
            Rectangle((i, -1.2), 1.0, 2.4, fc="#cfe2f3" if up else "#f4cccc", ec="k", lw=0.6)
        )
        ax.annotate(
            "",
            xy=(i + 0.5, 0.75 if up else -0.75),
            xytext=(i + 0.5, -0.75 if up else 0.75),
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#073763" if up else "#990000"),
        )
    ax.text(0.5, 1.35, r"$+d_{33}$", ha="center", fontsize=9, color="#073763")
    ax.text(1.5, 1.35, r"$-d_{33}$", ha="center", fontsize=9, color="#990000")
    ax.text(6.0, 2.25, "PPLN crystal (congruent LiNbO$_3$, c axis along $x$, poled along $\\pm x$)", ha="center", fontsize=9.5)
    # period bracket
    ax.annotate("", xy=(2.0, -1.45), xytext=(4.0, -1.45), arrowprops=dict(arrowstyle="<->", lw=1.0))
    ax.text(3.0, -1.6, rf"$\Lambda = 2L_c \approx {2 * lc_um:.2f}\,\mu$m", ha="center", va="top", fontsize=9)
    ax.annotate("", xy=(5.0, -1.45), xytext=(6.0, -1.45), arrowprops=dict(arrowstyle="<->", lw=1.0))
    ax.text(5.5, -1.6, rf"$L_c={lc_um:.2f}\,\mu$m", ha="center", va="top", fontsize=9)
    # source
    ax.plot([-1.5, -1.5], [-1.2, 1.2], color="#7f6000", lw=2.2)
    ax.text(-1.5, -1.3, "current sheet\n1064 nm CW", ha="center", va="top", fontsize=8.5, color="#7f6000")
    # waves
    zz = np.linspace(-1.4, 12.4, 600)
    ax.plot(zz, 0.28 * np.sin(2 * np.pi * zz / 0.9) + 0.0, color="#7f6000", lw=1.0, alpha=0.8)
    zs = np.linspace(0, 12.4, 600)
    env = 0.08 * zs * (2 / np.pi) / 1.0
    ax.plot(zs, env * np.sin(2 * np.pi * zs / 0.45) - 0.0, color="#38761d", lw=0.9, alpha=0.9)
    ax.add_patch(FancyArrowPatch((12.0, -2.05), (13.4, -2.05), arrowstyle="-|>", mutation_scale=12, lw=1.2))
    ax.text(12.7, -1.95, "$z$, $\\mathbf{k}$", ha="center", va="bottom", fontsize=9)
    ax.text(-3.0, 2.0, "$E_x(\\omega)$ pump, $E_x(2\\omega)$ SH (type 0, $e+e\\to e$)", fontsize=9)
    ax.text(
        6.0,
        -2.2,
        "lock-in probes on every node of one $(x,y)$ column  |  periodic $x$, $y$ (1D)",
        ha="center",
        fontsize=8.5,
        color="#333333",
    )
    # vector diagram (broken axis: arrows start at x0, only the tips are to scale)
    bx = fig.add_axes([0.71, 0.18, 0.27, 0.62])
    k1, k2 = 2 * np.pi * cc["n1"] / qm.WAVELENGTH_FUND_M, 4 * np.pi * cc["n2"] / qm.WAVELENGTH_FUND_M
    x0 = 0.90
    r1 = 2 * k1 / k2
    rows = [
        (0.0, x0, r1, r"$2k_1$ (driving polarisation)", "#7f6000"),
        (-1.0, x0, 1.0, r"$k_2$ (free SH wave)", "#38761d"),
        (-2.0, r1, 1.0, r"$\Delta k = k_2 - 2k_1$", "k"),
        (-3.0, r1, 1.0, r"$K_G = 2\pi m/\Lambda$ (poling)", C_QPM),
    ]
    for y, xa, xb, lab, col in rows:
        bx.annotate("", xy=(xb, y), xytext=(xa, y), arrowprops=dict(arrowstyle="-|>", lw=1.8, color=col), annotation_clip=False)
        bx.text(x0, y + 0.22, lab, ha="left", fontsize=8.5, color=col)
    bx.axvline(r1, color="#999999", lw=0.6, ls=":")
    bx.axvline(1.0, color="#999999", lw=0.6, ls=":")
    bx.set_xlim(0.89, 1.01)
    bx.set_ylim(-3.5, 0.7)
    bx.set_yticks([])
    bx.set_xlabel(r"wavenumber / $k_2$ (axis starts at 0.89)")
    bx.set_title(rf"phase matching: $\Delta k = {cc['dk'] * 1e-6:.3f}$ rad/$\mu$m $= {100 * (1 - r1):.1f}\,\%$ of $k_2$", fontsize=9)
    bx.grid(False)
    fig.suptitle("Tutorial 3.5 set-up: first-order QPM SHG 1064 nm $\\to$ 532 nm in PPLN (schematic, not to scale)", fontsize=11)
    savefig(fig, "01_setup_schematic.png")


# ------------------------------------------------------------------------------------------------
def fig02_mesh_walls():
    """Grid around a domain wall: true square wave, cell averages, edge signs, staircase."""
    fit = qm.zelmon_poles()
    des = qm.grid_design(10, fit=fit)
    dz = des["dz"]
    per = 2.0 * des["Lc"]
    duty = 0.5
    n = int(1.3 * per / dz) + 4
    s_sub = qm.edge_signs_analytic(per, duty, dz, n)
    s_st = qm.edge_signs_analytic(per, duty, dz, n, staircase=True)
    pp = qm.PeriodicPoling(per, duty=duty, axis="z")
    z = np.arange(n) * dz
    zf = np.linspace(0, z[-1], 4000)
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    ax.plot(zf * 1e6, pp(0, 0, zf), color=C_TH, lw=1.0, label="poling $s(z)$ (PeriodicPoling)")
    ax.step(z * 1e6, s_sub, where="mid", color=C_QPM, lw=1.0, label="edge sign $s_e$ (octant, sub-cell)")
    ax.set_xlabel(r"$z$ [$\mu$m]")
    ax.set_ylabel("poling sign [-]")
    ax.set_title(rf"10 cells per SH wavelength: $\Delta z={dz * 1e9:.1f}$ nm, $L_c={des['Lc'] / dz:.2f}\,\Delta z$")
    ax.axvspan(per / 2 * 1e6 - 4 * dz * 1e6, per / 2 * 1e6 + 4 * dz * 1e6, color="#ffe599", alpha=0.6, label="zoom (right)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_ylim(-1.35, 1.35)
    # zoom on first wall
    ax = axs[1]
    zw = per * duty
    k0 = int(np.floor(zw / dz))
    ks = np.arange(k0 - 4, k0 + 6)
    for k in ks:
        ax.axvline(k * dz * 1e9, color="#999999", lw=0.6)
    cells_lo = ks[:-1] * dz
    cells_hi = ks[1:] * dz
    s_c = pp.cell_average(cells_lo, cells_hi)
    for lo, hi, sc in zip(cells_lo, cells_hi, s_c):
        ax.add_patch(Rectangle((lo * 1e9, 0), (hi - lo) * 1e9, sc, fc="#cfe2f3" if sc > 0 else "#f4cccc", ec="k", lw=0.5, alpha=0.9))
    ax.plot(ks * dz * 1e9, s_sub[ks], "o", color=C_QPM, ms=6, label="edge sign $s_e$ (E$_x$ at nodes)")
    ax.plot(ks * dz * 1e9, s_st[ks], "x", color=C_UN, ms=7, mew=1.6, label="staircase (cell-centre sampling)")
    zz = np.linspace(cells_lo[0], cells_hi[-1], 800)
    ax.plot(zz * 1e9, pp(0, 0, zz), color=C_TH, lw=1.0, ls="--", label="true wall")
    ax.axvline(zw * 1e9, color="k", lw=1.4)
    ax.text(zw * 1e9, 1.22, f"wall at {zw / dz - k0:.2f} $\\Delta z$\ninto cell", ha="center", fontsize=8)
    ax.set_xlabel(r"$z$ [nm] (grey lines: primary nodes, E$_x$ edges)")
    ax.set_ylabel("cell mean (bars) / edge sign [-]")
    ax.set_title("domain wall inside a cell: exact cell averages")
    ax.set_ylim(-1.35, 1.55)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.grid(False)
    fig.tight_layout()
    savefig(fig, "02_mesh_domain_walls.png")


# ------------------------------------------------------------------------------------------------
def fig03_growth():
    """SH growth along z: unpoled, QPM m = 1 and 3, ideal phase-matched, mutants; residual vs lattice."""
    g = runs_by_name("growth")
    o = runs_by_name("orders")
    if not g:
        print("SKIP fig03: data/growth.json missing")
        return {}
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    out = {}
    items = [
        ("ideal_pm", g, C_PM, "ideal phase matched ($\\Delta k=0$)", 1.0),
        ("qpm_m1", g, C_QPM, "QPM $m=1$, $D=0.5$", 2 / np.pi),
        ("m3_D0.500", o, C_M3, "QPM $m=3$, $D=0.5$", 2 / (3 * np.pi)),
        ("mutant_period_3Lc", g, C_MUT, "mutant: $\\Lambda = 3L_c$", None),
        ("unpoled", g, C_UN, "unpoled (single domain)", None),
    ]
    lc = g["qpm_m1"]["Lc_grid"]
    for name, src, col, lab, slope in items:
        if name not in src or "profile" not in src[name]:
            continue
        r = src[name]
        z, a1, a2, pr, _ = profile(r)
        y = np.abs(a2) / (r["kappa_sh"] * np.abs(a1) ** 2) / lc
        ax.plot(z / lc, y, color=col, lw=1.6, label=lab + " (FIT)")
        ax.plot(z / lc, np.abs(pr) / (r["kappa_sh"] * np.abs(a1) ** 2) / lc, color="w", lw=0.6, ls=(0, (2, 2)))
        if slope is not None:
            ax.plot(z / lc, slope * z / lc, color=col, lw=0.8, ls=":")
        out[name] = r["summary"]
    zz = np.linspace(0, 10, 400)
    ax.plot(zz, np.abs(np.sin(np.pi * zz / 2)) * 2 / np.pi, color=C_UN, lw=0.8, ls=":")
    ax.plot([], [], color="k", lw=0.8, ls=":", label="SVEA: $z$, $(2/m\\pi)z$, $|\\sin(\\Delta k z/2)|\\,2/\\Delta k$")
    ax.plot([], [], color="grey", lw=0.8, ls=(0, (2, 2)), label="lattice sum (white dashes on FIT)")
    for k in range(1, 11):
        ax.axvline(k, color="#bbbbbb", lw=0.5, zorder=0)
    ax.set_xlabel(r"$z / L_c$ (grid coherence length; vertical lines: domain walls of $m=1$)")
    ax.set_ylabel(r"$|a_2| / (\kappa_{2}|a_1|^2 L_c)$ [-]")
    ax.set_title("second-harmonic amplitude growth (1D FIT, 20 cells per SH wavelength)")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.5)
    ax = axs[1]
    for name, src, col, lab, _ in items:
        if name not in src or "profile" not in src[name]:
            continue
        r = src[name]
        z, a1, a2, pr, _ = profile(r)
        sel = z >= 0.5 * lc
        ax.semilogy(z[sel] / lc, np.abs(a2[sel] - pr[sel]) / np.max(np.abs(pr[sel])), color=col, lw=1.0, label=lab)
    q = g["qpm_m1"]["summary"]["bound_wave_wall_scale"]
    ax.axhline(q, color=C_QPM, ls="--", lw=1.0, label=f"one-wall bound-wave scale (QPM) {q:.1e}")
    ax.set_xlabel(r"$z / L_c$")
    ax.set_ylabel(r"$|a_2^{FIT} - a_2^{lattice}| / \max|a_2^{lattice}|$")
    ax.set_title("FIT vs exact lattice coupled-wave sum")
    ax.legend(fontsize=7.2, loc="lower right")
    ax.set_ylim(1e-6, 1e-1)
    fig.tight_layout()
    savefig(fig, "03_sh_growth_unpoled_qpm_pm.png")
    return out


# ------------------------------------------------------------------------------------------------
def tuning_theory_period(r_ref, u):
    """sinc^2 theory of the period sweep vs u = dK L / 2."""
    return (np.sin(u) / u) ** 2


def fig04_tuning():
    tp = load("tuning_period")
    tw = load("tuning_wavelength")
    if not tp:
        print("SKIP fig04: tuning data missing")
        return {}
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
    res = {}
    # ---- period
    ax = axs[0]
    runs = tp["runs"]
    r0 = runs[0]
    dk = r0["dk"]
    L = r0["inputs"]["n_lc"] * r0["Lc_design_grid"]
    per = np.array([r["inputs"]["period_m"] for r in runs])
    per0 = 2 * np.pi / dk
    gq = np.array([r["summary"]["g_end"] for r in runs])
    y = (gq / (2 / np.pi)) ** 2
    x = (per - per0) / per0
    o = np.argsort(x)
    x, y, per = x[o], y[o], per[o]
    # exact lattice (forward) grating sum for each period, analytic edge signs
    xf = np.linspace(x.min(), x.max(), 400)
    perf = per0 * (1 + xf)
    dz = r0["dz"]
    n_e = int(L / dz) + 2
    lat = np.array([(qm.grating_coefficient(qm.edge_signs_analytic(p, 0.5, dz, n_e), dk, dz, L) / (2 / np.pi)) ** 2 for p in perf])
    u = (dk - 2 * np.pi / perf) * L / 2
    sinc2 = np.where(np.abs(u) < 1e-12, 1.0, (np.sin(u) / np.where(u == 0, 1, u)) ** 2)
    ax.plot(xf * 100, sinc2, color=C_TH, lw=1.2, label=r"$\mathrm{sinc}^2(\Delta K L/2)$, $\Delta K=\Delta k-2\pi/\Lambda$")
    ax.plot(xf * 100, lat, color=C_QPM, lw=0.9, ls="--", label="lattice grating sum (finite domains)")
    ax.plot(x * 100, y, "o", color=C_QPM, ms=4.5, mfc="w", label="FIT")
    xh = qm.sinc2_fwhm_x()
    fwhm_th = 4 * xh / L * per0**2 / (2 * np.pi)  # dLambda for dK FWHM = 4 x_h / L
    fwhm_fit = _fwhm(x * per0, y)
    ax.axhline(0.5, color="#999999", lw=0.6)
    ax.set_xlabel(r"period detuning $(\Lambda-\Lambda_0)/\Lambda_0$ [%]")
    ax.set_ylabel(r"$|a_2(L)|^2 / |a_2^{QPM}(L)|^2$ [-]")
    ax.set_title(rf"period tuning, $L={L * 1e6:.1f}\,\mu$m $= {L / per0:.1f}\,\Lambda_0$")
    ax.text(0.02, 0.97, f"FWHM theory {fwhm_th / per0 * 100:.2f} %\nFWHM FIT {fwhm_fit / per0 * 100:.2f} %", transform=ax.transAxes, va="top", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="upper right")
    res["period_fwhm_theory_rel"] = fwhm_th / per0
    res["period_fwhm_fit_rel"] = fwhm_fit / per0
    res["period_max_dev_from_sinc2"] = float(np.max(np.abs(y - np.interp(x, xf, sinc2))))
    res["period_max_dev_from_lattice"] = float(np.max(np.abs(y - np.interp(x, xf, lat))))
    # ---- wavelength
    ax = axs[1]
    if tw:
        runs = tw["runs"]
        lam = np.array([r["inputs"]["wavelength_fund_m"] for r in runs])
        gq = np.array([r["summary"]["g_end"] for r in runs])
        o = np.argsort(lam)
        lam, gq = lam[o], gq[o]
        y = (gq / (2 / np.pi)) ** 2
        fit = qm.zelmon_poles()
        des = qm.grid_design(r0["inputs"]["cpw"], fit=fit)
        lf = np.linspace(lam.min(), lam.max(), 400)
        dK = np.array([qm.discrete_dk(lv, des, fit) for lv in lf]) - des["dk"]
        u = dK * L / 2
        th = np.where(np.abs(u) < 1e-12, 1.0, (np.sin(u) / np.where(u == 0, 1, u)) ** 2)
        # Sellmeier (continuum) acceptance with the physical period
        cc0 = qm.continuum_coherence()
        dkc = np.array([qm.continuum_coherence(lv)["dk"] for lv in lf]) - cc0["dk"]
        uc = dkc * L / 2
        thc = np.where(np.abs(uc) < 1e-12, 1.0, (np.sin(uc) / np.where(uc == 0, 1, uc)) ** 2)
        s_e = qm.edge_signs_analytic(per0, 0.5, dz, int(L / dz) + 2)
        lat_w = np.array([(qm.grating_coefficient(s_e, dkv, dz, L) / (2 / np.pi)) ** 2 for dkv in dK + des["dk"]])
        ax.plot(lf * 1e9, th, color=C_TH, lw=1.2, label=r"sinc$^2$, grid $\Delta k(\lambda)$ (ADE + leapfrog)")
        ax.plot(lf * 1e9, lat_w, color=C_QPM, lw=0.9, ls="--", label="lattice grating sum")
        ax.plot(lf * 1e9, thc, color=C_MUT, lw=1.0, ls="--", label=r"sinc$^2$, Zelmon continuum $\Delta k(\lambda)$")
        ax.plot(lam * 1e9, y, "s", color=C_QPM, ms=4.2, mfc="w", label="FIT")
        fw = _fwhm(lam, y)
        fw_th = _fwhm(lf, th)
        fw_c = _fwhm(lf, thc)
        ax.axhline(0.5, color="#999999", lw=0.6)
        ax.text(0.02, 0.97, f"FWHM FIT {fw * 1e9:.1f} nm\ngrid theory {fw_th * 1e9:.1f} nm\nZelmon {fw_c * 1e9:.1f} nm", transform=ax.transAxes, va="top", fontsize=8.5)
        res.update(
            {
                "lambda_fwhm_fit_m": fw,
                "lambda_fwhm_grid_theory_m": fw_th,
                "lambda_fwhm_zelmon_m": fw_c,
                "lambda_max_dev_from_sinc2": float(np.max(np.abs(y - np.interp(lam, lf, th)))),
                "lambda_max_dev_from_lattice": float(np.max(np.abs(y - np.interp(lam, lf, lat_w)))),
                "lambda_fwhm_times_L_zelmon_nm_cm": fw_c * 1e9 * L * 1e2,
            }
        )
        ax.set_xlabel("fundamental wavelength [nm] (grid and $\\Lambda$ fixed)")
        ax.set_ylabel(r"$(g(L)/g_1)^2$, $g=|a_2|/(\kappa_2|a_1|^2L)$")
        ax.set_title("wavelength acceptance of the same crystal")
        ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    savefig(fig, "04_tuning_curves.png")
    return res


def _fwhm(x, y):
    """Full width at half maximum of a sampled single-peaked curve (linear interpolation)."""
    x = np.asarray(x)
    y = np.asarray(y)
    i0 = int(np.argmax(y))
    half = 0.5 * y[i0]
    il = i0
    while il > 0 and y[il] > half:
        il -= 1
    ir = i0
    while ir < y.size - 1 and y[ir] > half:
        ir += 1
    xl = np.interp(half, [y[il], y[il + 1]], [x[il], x[il + 1]])
    xr = np.interp(half, [y[ir], y[ir - 1]], [x[ir], x[ir - 1]])
    return float(abs(xr - xl))


# ------------------------------------------------------------------------------------------------
def fig05_duty_orders():
    du = load("duty")
    o = runs_by_name("orders")
    if not du:
        print("SKIP fig05")
        return {}
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axs[0]
    D = np.array([r["inputs"]["duty"] for r in du["runs"]])
    gq = np.array([r["summary"]["g_end"] for r in du["runs"]])
    o_ = np.argsort(D)
    D, gq = D[o_], gq[o_]
    Df = np.linspace(0, 1, 300)
    ax.plot(Df, np.sin(np.pi * Df) ** 2, color=C_TH, label=r"$\sin^2(\pi D)$")
    ax.plot(D, (gq / (2 / np.pi)) ** 2, "o", color=C_QPM, mfc="w", label="FIT, $m=1$")
    ax.set_xlabel("duty cycle $D$ (fraction of the period with $+d_{33}$)")
    ax.set_ylabel(r"SH power at $L$ relative to $D=0.5$ [-]")
    ax.set_title("duty-cycle dependence (first order)")
    ax.legend()
    res = {"duty_max_dev_sin2": float(np.max(np.abs((gq / (2 / np.pi)) ** 2 - np.sin(np.pi * D) ** 2)))}
    ax = axs[1]
    for m, col in ((1, C_QPM), (2, C_MUT), (3, C_M3)):
        ax.plot(Df, np.abs(qm.qpm_fourier_coefficient(m, Df)), color=col, lw=1.2, label=rf"$|g_{m}|=\frac{{2}}{{{m}\pi}}|\sin({m}\pi D)|$")
    ax.plot(D, gq, "o", color=C_QPM, mfc="w", ms=5)
    devs = []
    for name, r in o.items():
        m = r["inputs"]["order"]
        d = r["inputs"]["duty"]
        col = C_MUT if m == 2 else C_M3
        ax.plot(d, r["summary"]["g_end"], "s", color=col, ms=6, mfc="w", mew=1.4)
        devs.append(abs(r["summary"]["g_end"] - abs(qm.qpm_fourier_coefficient(m, d))))
    ax.plot([], [], "ks", mfc="w", label="FIT, $m=2,3$")
    ax.set_xlabel("duty cycle $D$")
    ax.set_ylabel(r"$g(L)=|a_2|/(\kappa_2|a_1|^2L)$")
    ax.set_title("higher orders: $\\Lambda = 2mL_c$")
    ax.legend(fontsize=8)
    res["orders_max_abs_dev"] = float(max(devs)) if devs else None
    fig.tight_layout()
    savefig(fig, "05_duty_cycle_and_orders.png")
    return res


# ------------------------------------------------------------------------------------------------
def fig06_convergence():
    cv = runs_by_name("convergence")
    wl = runs_by_name("walls")
    fit = qm.zelmon_poles()
    cc = qm.continuum_coherence()
    fig, axs = plt.subplots(1, 3, figsize=(14.0, 4.2))
    res = {}
    # (a) grid coherence length error (analytic)
    ax = axs[0]
    cp = np.array([8, 10, 14, 20, 28, 40, 56, 80, 113, 160])
    lc_err = []
    k_err = []
    for c_ in cp:
        d = qm.grid_design(c_, fit=fit)
        lc_err.append(abs(d["Lc"] / cc["Lc"] - 1))
        k_err.append(abs(d["k2"] / d["k2_cont"] - 1))
    lc_err = np.array(lc_err)
    k_err = np.array(k_err)
    ax.loglog(cp, lc_err, "o-", color=C_QPM, label=r"$|L_c^{grid}/L_c - 1|$")
    ax.loglog(cp, k_err, "s-", color=C_TH, label=r"$|k_2^{grid}/k_2 - 1|$")
    ax.loglog(cp, lc_err[3] * (cp / cp[3]) ** -2, "k:", lw=0.9, label=r"$\propto h^2$")
    amp = float(np.median(lc_err / k_err))
    ax.set_xlabel("cells per SH wavelength in LN")
    ax.set_ylabel("relative error [-]")
    ax.set_title(f"grid dispersion amplified by $\\approx${amp:.0f} in $\\Delta k$")
    ax.legend(fontsize=8)
    res["lc_err_cpw20"] = float(lc_err[3])
    res["lc_amplification"] = amp
    res["lc_order"] = float(np.polyfit(np.log(cp[4:]), np.log(lc_err[4:]), 1)[0])
    # (b) FIT error vs lattice (grid design) and physical-period efficiency
    ax = axs[1]
    if cv:
        cps = sorted({r["inputs"]["cpw"] for r in cv.values()})
        eg = [cv[f"grid_cpw{int(c_)}"]["summary"]["rel_err_lattice"] for c_ in cps]
        ws = [cv[f"grid_cpw{int(c_)}"]["summary"]["bound_wave_wall_scale"] for c_ in cps]
        gs = [cv[f"sellmeier_cpw{int(c_)}"]["summary"]["g_end"] / (2 / np.pi) for c_ in cps]
        gg = [cv[f"grid_cpw{int(c_)}"]["summary"]["g_end"] / (2 / np.pi) for c_ in cps]
        # theory for the physical design: detuning dK = dk_grid - dk_sellmeier over L
        L = 10 * cc["Lc"]
        cpf = np.geomspace(min(cps), max(cps), 60)
        th, th_sinc = [], []
        for c_ in cpf:
            d = qm.grid_design(c_, fit=fit)
            u = (d["dk"] - cc["dk"]) * L / 2
            th_sinc.append(abs(np.sin(u) / u))
            th.append(qm.square_wave_coefficient(cc["period_m1"], 0.5, d["dk"], L) / (2 / np.pi))
        ax.semilogx(cpf, th, color=C_TH, lw=1.2, label="SVEA, Zelmon-period domains on the grid $\\Delta k$")
        ax.semilogx(cpf, th_sinc, color=C_TH, lw=0.8, ls=":", label=r"$|\mathrm{sinc}(\delta\Delta k\,L/2)|$")
        ax.semilogx(cps, gs, "o", color=C_UN, mfc="w", label="FIT, Zelmon period $\\Lambda=6.82\\,\\mu$m")
        ax.semilogx(cps, gg, "s", color=C_QPM, mfc="w", label="FIT, grid period $2L_c^{grid}$")
        ax.set_ylabel(r"$g(L)/(2/\pi)$, $L = 10\,L_c$")
        ax.set_xlabel("cells per SH wavelength in LN")
        ax.set_title("efficiency of a physically designed grating")
        ax.legend(fontsize=7.5, loc="lower right")
        ax2 = ax.inset_axes([0.12, 0.40, 0.40, 0.28])
        ax2.loglog(cps, eg, "o-", color=C_QPM, ms=3, label="FIT vs lattice")
        ax2.loglog(cps, ws, "--", color=C_TH, lw=0.9, label="one-wall bound wave")
        ax2.tick_params(labelsize=6.5)
        ax2.set_xticks([10, 20, 40])
        ax2.set_xticklabels(["10", "20", "40"])
        ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax2.set_ylim(1e-4, 1e-2)
        ax.set_xticks([10, 14, 20, 28, 40])
        ax.set_xticklabels(["10", "14", "20", "28", "40"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax2.legend(fontsize=6)
        ax2.set_title("error vs lattice (grid period)", fontsize=7)
        res["conv_cpw"] = cps
        res["conv_err_lattice"] = eg
        res["conv_wall_scale"] = ws
        res["conv_g_sellmeier_rel"] = gs
        res["conv_g_grid_rel"] = gg
    # (c) domain-wall resolution
    ax = axs[2]
    des20 = qm.grid_design(20, fit=fit)
    D = 0.1
    gth = abs(qm.qpm_fourier_coefficient(1, D))
    cpp = np.unique(np.geomspace(12, 1300, 160).astype(int))  # cells per period
    e_sub, e_st = [], []
    for M in cpp:
        dz = 2 * des20["Lc"] / M
        per = M * dz
        L = 10 * per
        n_e = int(L / dz) + 2
        dk = 2 * np.pi / per
        e_sub.append(abs(qm.grating_coefficient(qm.edge_signs_analytic(per, D, dz, n_e, crystal_length_m=L), dk, dz, L) / gth - 1))
        e_st.append(abs(qm.grating_coefficient(qm.edge_signs_analytic(per, D, dz, n_e, staircase=True, crystal_length_m=L), dk, dz, L) / gth - 1))
    ax.loglog(cpp, e_st, color=C_UN, lw=0.9, label="staircase (cell-centre sampling)")
    ax.loglog(cpp, e_sub, color=C_QPM, lw=1.2, label="sub-cell (PeriodicPoling)")
    ax.loglog(cpp, 0.5 * np.pi / np.tan(np.pi * D) / cpp, "k:", lw=0.8, label=r"$\pi\cot(\pi D)/(2M)$ (worst wall offset $\Delta z/2$)")
    ax.loglog(cpp, e_sub[10] * (cpp / cpp[10]) ** -2, "k--", lw=0.8, label=r"$\propto M^{-2}$")
    if wl:
        for name, r in wl.items():
            M = r["inputs"]["period_m"] / r["dz"]
            # edge signs read back from the solver's octant tables vs the exact square wave (same period)
            e = abs(r["summary"]["g_forward_edges"] / r["summary"]["g_square_wave_svea"] - 1)
            ax.loglog(M, e, "s" if r["inputs"]["staircase"] else "o", color=C_UN if r["inputs"]["staircase"] else C_QPM, mfc="w", ms=7, mew=1.5)
            res[f"walls_{name}_err"] = e
        ax.plot([], [], "ks", mfc="w", label="solver edge signs (FIT runs, $L=5.55\\Lambda$)")
    ax.set_xlabel(r"cells per poling period $M=\Lambda/\Delta z$ (commensurate)")
    ax.set_xticks([20, 50, 100, 200, 500, 1000])
    ax.set_xticklabels(["20", "50", "100", "200", "500", "1000"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(r"$|g_1/g_1^{ideal}-1|$, $D=0.1$")
    ax.set_title("domain-wall resolution")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_ylim(1e-7, 1)
    band = (cpp >= 80) & (cpp <= 125)  # worst case over a band: the staircase error oscillates with M
    res["walls_sub_err_M100"] = float(np.max(np.asarray(e_sub)[band]))
    res["walls_st_err_M100"] = float(np.max(np.asarray(e_st)[band]))
    fig.tight_layout()
    savefig(fig, "06_convergence.png")
    return res


# ------------------------------------------------------------------------------------------------
def fig07_phasor():
    """Complex-plane trajectory of a2/a1^2 (Armstrong et al. picture)."""
    g = runs_by_name("growth")
    if not g:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 4.6))
    lc = g["qpm_m1"]["Lc_grid"]
    for ax, names in ((axs[0], ("unpoled", "qpm_m1")), (axs[1], ("ideal_pm", "qpm_m1"))):
        for name in names:
            r = g[name]
            z, a1, a2, pr, s = profile(r)
            # slowly varying envelope: undo the e^{-i dk z} carried by a2 / a1^2 (Armstrong et al. picture)
            w = a2 / a1**2 * np.exp(1j * r["dk"] * z) / (r["kappa_sh"] * lc)
            col = {"unpoled": C_UN, "qpm_m1": C_QPM, "ideal_pm": C_PM}[name]
            sel = z <= (2.0 if ax is axs[0] else 10.0) * lc
            ax.plot(w[sel].real, w[sel].imag, color=col, lw=1.3, label=name.replace("_", " "))
            for k in range(1, 11):
                i = int(np.argmin(np.abs(z - k * lc)))
                if sel[i]:
                    ax.plot(w[i].real, w[i].imag, "o", color=col, ms=3)
        ax.set_aspect("equal")
        ax.set_xlabel(r"Re $a_2/(a_1^2\kappa_2 L_c)$")
        ax.set_ylabel(r"Im $a_2/(a_1^2\kappa_2 L_c)$")
        ax.legend(fontsize=8)
    axs[0].set_title("first $2L_c$: unpoled closes a circle of diameter $2/\\pi$;\nQPM flips at the wall and keeps going")
    axs[1].set_title("QPM: half circles that keep advancing (dots: walls)\nideal phase matching: straight line")
    fig.tight_layout()
    savefig(fig, "07_sh_phasor.png")


def main():
    derived = {}
    fig01_setup()
    fig02_mesh_walls()
    derived["growth"] = fig03_growth()
    derived["tuning"] = fig04_tuning()
    derived["duty_orders"] = fig05_duty_orders()
    derived["convergence"] = fig06_convergence()
    fig07_phasor()
    cc = qm.continuum_coherence()
    derived["zelmon"] = {k: float(v) for k, v in cc.items()}
    derived["fwhm_sinc2_x_over_pi"] = 2 * qm.sinc2_fwhm_x() / np.pi
    (FIG / "derived_numbers.json").write_text(json.dumps(derived, indent=1, default=float) + "\n")
    print("wrote figures/derived_numbers.json")


if __name__ == "__main__":
    main()
