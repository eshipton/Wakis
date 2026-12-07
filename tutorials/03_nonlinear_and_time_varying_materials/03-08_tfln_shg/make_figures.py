# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""
Figures of Tutorial 3.8 (SHG in X-cut thin-film LiNbO3) from the Batch summaries in ``data/``.

Theory curves and the mode profiles are computed here with ``tfln_model`` (small cross-section solves, a few
seconds each); every study point is read from ``data/<group>.json`` written by ``run_studies.py``. Also writes
``data/derived_numbers.json`` with the headline numbers quoted in the notebook and checked by the test.

Usage::

    python make_figures.py
"""

from __future__ import annotations

import json
import os
import sys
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
from scipy.constants import c as c_light  # noqa: E402

import tfln_model as tm  # noqa: E402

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
C_PUMP = "#c0392b"
C_SH = "#0b5394"
C_TH = "#333333"
C_ALT = "#e69f00"
C_GREEN = "#2e8b57"


def load(name):
    """Load ``data/<name>.json`` (``None`` if absent)."""
    p = DATA / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ridge_outline(ax, geom=None, **kw):
    """Draw the LN ridge + slab outline (um) on ``ax``."""
    g = dict(
        film_m=tm.FILM_M,
        top_width_m=tm.TOP_WIDTH_M,
        etch_m=tm.ETCH_M,
        sidewall_deg=tm.SIDEWALL_DEG,
    )
    g.update(geom or {})
    p = tm.ridge_polygons(**g, x_far=5e-6)
    style = dict(color="k", lw=0.9)
    style.update(kw)
    r = p["ridge"] * 1e6
    ax.plot(np.r_[r[:, 0], r[0, 0]], np.r_[r[:, 1], r[0, 1]], **style)
    t_slab = (g["film_m"] - g["etch_m"]) * 1e6
    ax.axhline(t_slab, **style)
    ax.axhline(0.0, **style)


# ------------------------------------------------------------------ figure 1: set-up schematic
def fig_setup():
    fig = plt.figure(figsize=(14.0, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.45, 0.75], wspace=0.12)
    arrow = dict(arrowstyle="<->", lw=0.9, shrinkA=0, shrinkB=0)
    blue = dict(fontsize=7.5, color=C_LN_DARK, va="center")
    # (a) cross-section
    ax = fig.add_subplot(gs[0])
    p = tm.ridge_polygons(x_far=3e-6)
    film = tm.FILM_M * 1e6
    t_slab = (tm.FILM_M - tm.ETCH_M) * 1e6
    w = tm.TOP_WIDTH_M * 1e6
    run = tm.ETCH_M * 1e6 / np.tan(np.deg2rad(tm.SIDEWALL_DEG))
    ax.add_patch(Rectangle((-2.5, -1.0), 5.0, 1.0, fc=C_SIO2, ec="none"))
    ax.add_patch(Polygon(p["ln"] * 1e6, closed=True, fc=C_LN, ec="k", lw=0.8))
    ax.text(-1.0, -0.35, "SiO$_2$ (Malitson)", ha="center", va="center", fontsize=9)
    ax.text(-1.85, 0.95, "air", fontsize=9)
    ax.text(0, 0.14, "X-cut LiNbO$_3$", ha="center", va="center", fontsize=9)
    ax.text(-1.85, 0.14, "slab", va="center", fontsize=8.5)
    # top width
    ax.annotate(
        "", xy=(-w / 2, film + 0.12), xytext=(w / 2, film + 0.12), arrowprops=arrow
    )
    for xx in (-w / 2, w / 2):
        ax.plot([xx, xx], [film, film + 0.16], color="k", lw=0.5)
    ax.text(
        0,
        film + 0.17,
        f"w = {tm.TOP_WIDTH_M * 1e9:.0f} nm",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )
    # etch depth on the left sidewall foot
    xe = -w / 2 - run - 0.12
    ax.plot([xe - 0.04, -w / 2], [film, film], color="k", lw=0.5, ls=":")
    ax.annotate("", xy=(xe, t_slab), xytext=(xe, film), arrowprops=arrow)
    ax.text(
        xe + 0.02,
        film + 0.04,
        f"etch {tm.ETCH_M * 1e9:.0f} nm*",
        ha="right",
        va="bottom",
        fontsize=8,
    )
    # film thickness over slab + ridge (right side)
    xf = w / 2 + run + 0.45
    ax.plot([w / 2, xf + 0.04], [film, film], color="k", lw=0.5, ls=":")
    ax.annotate("", xy=(xf, 0.0), xytext=(xf, film), arrowprops=arrow)
    ax.text(
        xf + 0.06,
        t_slab + 0.03,
        f"film\n{tm.FILM_M * 1e9:.0f} nm",
        ha="left",
        va="bottom",
        fontsize=8,
    )
    # wall angle (inside LN, at the right sidewall foot)
    xr = w / 2 + run
    th = np.linspace(np.pi - np.deg2rad(tm.SIDEWALL_DEG), np.pi, 20)
    ax.plot(xr + 0.12 * np.cos(th), t_slab + 0.12 * np.sin(th), color="k", lw=0.7)
    ax.text(
        xr - 0.16,
        t_slab + 0.02,
        f"{tm.SIDEWALL_DEG:.0f}°*",
        ha="right",
        va="bottom",
        fontsize=8,
    )
    # crystal axes
    o = np.array([0.45, -0.5])
    for d in ([0.35, 0.0], [0.0, 0.3]):
        ax.annotate(
            "",
            xy=o + d,
            xytext=o,
            arrowprops=dict(arrowstyle="->", lw=1.2, color=C_LN_DARK),
        )
    ax.plot(*o, "o", ms=6, mfc="w", mec=C_LN_DARK)
    ax.plot(*o, ".", ms=3, color=C_LN_DARK)
    ax.text(o[0] + 0.4, o[1], "x = Z (optic axis)", **blue)
    ax.text(o[0] + 0.06, o[1] + 0.32, "y = X", **blue)
    ax.text(o[0] - 0.1, o[1], "z = Y", ha="right", **blue)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-0.65, 1.1)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("(a) cross-section (Wang et al. 2018; * assumed)", fontsize=10)
    # (b) top view: poling and time-domain set-up
    ax = fig.add_subplot(gs[1])
    lam_, n_dom, x0 = 1.0, 6, 1.2
    x_end = x0 + n_dom * lam_ / 2
    for i in range(n_dom):
        ax.add_patch(
            Rectangle(
                (x0 + i * lam_ / 2, -0.36),
                lam_ / 2,
                0.72,
                fc=C_LN if i % 2 == 0 else "#f6c9a8",
                ec="k",
                lw=0.5,
            )
        )
        ax.text(
            x0 + (i + 0.5) * lam_ / 2,
            0.0,
            "+d" if i % 2 == 0 else "−d",
            ha="center",
            va="center",
            fontsize=8,
        )
    ax.add_patch(Rectangle((0.0, -0.36), x0, 0.72, fc=C_LN, ec="k", lw=0.5, alpha=0.5))
    ax.add_patch(
        Rectangle((x_end, -0.36), 0.6, 0.72, fc=C_LN, ec="k", lw=0.5, alpha=0.5)
    )
    ax.add_patch(Rectangle((-0.25, -0.6), 0.25, 1.2, fc="#d9d9d9", ec="none"))
    ax.add_patch(Rectangle((x_end + 0.6, -0.6), 0.25, 1.2, fc="#d9d9d9", ec="none"))
    ax.text(-0.13, 0.68, "CPML", ha="center", fontsize=8)
    ax.text(x_end + 0.72, 0.68, "CPML", ha="center", fontsize=8)
    ax.plot([0.45, 0.45], [-0.5, 0.5], color=C_PUMP, lw=2.2)
    ax.text(
        0.45,
        -0.66,
        "TE$_{00}$ mode source\n1550 nm, 10 W",
        ha="center",
        va="top",
        fontsize=8,
        color=C_PUMP,
    )
    for k in range(7):
        xp = x0 + k * n_dom * lam_ / 2 / 6
        ax.plot([xp, xp], [-0.45, 0.45], ls=":", color=C_SH, lw=1.0)
    ax.text(
        x0 + 1.6,
        -0.66,
        "lock-in mode probes (ω, 2ω)",
        ha="center",
        va="top",
        fontsize=8,
        color=C_SH,
    )
    ax.annotate("", xy=(x0 + lam_, 0.5), xytext=(x0, 0.5), arrowprops=arrow)
    ax.text(x0 + lam_ / 2, 0.55, "Λ", ha="center", va="bottom", fontsize=9)
    ax.annotate(
        "",
        xy=(x_end + 0.5, -1.25),
        xytext=(0.0, -1.25),
        arrowprops=dict(arrowstyle="->", lw=1.0),
    )
    ax.text(
        0.5 * (x_end + 0.5),
        -1.32,
        "z (propagation, crystal Y)",
        ha="center",
        va="top",
        fontsize=8.5,
    )
    ax.set_xlim(-0.35, x_end + 1.0)
    ax.set_ylim(-1.65, 0.95)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) top view: periodic poling (sign of d$_{ijk}$)", fontsize=10)
    # (c) phase-matching vector diagram
    ax = fig.add_subplot(gs[2])
    ax.add_patch(
        FancyArrowPatch(
            (0, 2.0),
            (1.6, 2.0),
            arrowstyle="-|>",
            mutation_scale=12,
            color=C_PUMP,
            lw=1.6,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (1.6, 2.0),
            (3.2, 2.0),
            arrowstyle="-|>",
            mutation_scale=12,
            color=C_PUMP,
            lw=1.6,
        )
    )
    ax.text(1.6, 2.15, "2β$_ω$", ha="center", color=C_PUMP)
    ax.add_patch(
        FancyArrowPatch(
            (0, 1.3),
            (3.75, 1.3),
            arrowstyle="-|>",
            mutation_scale=12,
            color=C_SH,
            lw=1.6,
        )
    )
    ax.text(1.9, 1.42, "β$_{2ω}$", ha="center", color=C_SH)
    ax.add_patch(
        FancyArrowPatch(
            (3.2, 0.6),
            (3.75, 0.6),
            arrowstyle="-|>",
            mutation_scale=10,
            color=C_TH,
            lw=1.4,
        )
    )
    ax.text(3.47, 0.4, "K = 2π/Λ", ha="center", va="top", fontsize=9, color=C_TH)
    ax.plot([3.2, 3.2], [0.5, 2.0], ls=":", color="0.5", lw=0.8)
    ax.plot([3.75, 3.75], [0.5, 1.3], ls=":", color="0.5", lw=0.8)
    ax.text(
        0.0,
        0.05,
        "QPM: β$_{2ω}$ − 2β$_ω$ = 2π/Λ\nmodal PM: n$_{2ω}$(mode m) = n$_ω$",
        fontsize=8.5,
        va="top",
    )
    ax.set_xlim(-0.1, 4.5)
    ax.set_ylim(-0.7, 2.5)
    ax.set_box_aspect(0.8)
    ax.axis("off")
    ax.set_title("(c) momentum balance", fontsize=10)
    fig.savefig(FIG / "01_setup_schematic.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figure 2: mesh and averaged permittivity
def fig_mesh():
    h = 30e-9
    xs = tm.CrossSection(h)
    lam = tm.LAM_PUMP_M
    ieps = xs.set_wavelength(lam)
    N = xs.solver.N
    eps = 1.0 / (ieps * 8.8541878128e-12)
    shp = (xs.solver.Nx, xs.solver.Ny, xs.solver.Nz)
    ex = eps[:N].reshape(shp, order="F")[:, :, 1]
    ey = eps[N : 2 * N].reshape(shp, order="F")[:, :, 1]
    x, y = xs.grid.x * 1e6, xs.grid.y * 1e6
    fig, axs = plt.subplots(
        1, 3, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.5, 1, 1]}
    )
    ax = axs[0]
    xm = 0.5 * (x[:-1] + x[1:])
    im = ax.pcolormesh(xm, y, ex[:-1, :].T, cmap="viridis", shading="nearest")
    ridge_outline(ax, color="w", lw=0.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(
        f"(a) ε$_{{xx}}$ on the E$_x$ edges, h = {h * 1e9:.0f} nm, λ = {lam * 1e9:.0f} nm"
    )
    fig.colorbar(im, ax=ax, shrink=0.8, label="ε$_{xx}$ (–)")
    zoom = (0.55, 1.05, 0.15, 0.75)
    ax.add_patch(
        Rectangle(
            (zoom[0], zoom[2]),
            zoom[1] - zoom[0],
            zoom[3] - zoom[2],
            fc="none",
            ec="w",
            lw=1.0,
        )
    )
    for ax, arr, lab, coords in (
        (
            axs[1],
            ex,
            "(b) zoom: ε$_{xx}$ (n$_e^2$ in LN)",
            (0.5 * (x[:-1] + x[1:]), y, ex[:-1, :]),
        ),
        (
            axs[2],
            ey,
            "(c) zoom: ε$_{yy}$ (n$_o^2$ in LN)",
            (x, 0.5 * (y[:-1] + y[1:]), ey[:, :-1]),
        ),
    ):
        im = ax.pcolormesh(
            coords[0],
            coords[1],
            coords[2].T,
            cmap="viridis",
            shading="nearest",
            vmin=1,
            vmax=4.9,
        )
        for xv in x:
            ax.axvline(xv, color="w", lw=0.25, alpha=0.6)
        for yv in y:
            ax.axhline(yv, color="w", lw=0.25, alpha=0.6)
        ridge_outline(ax, color="r", lw=1.0)
        ax.set_xlim(zoom[0], zoom[1])
        ax.set_ylim(zoom[2], zoom[3])
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_title(lab)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "02_mesh_permittivity.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figure 3: modes and overlap density
def fig_modes(derived):
    h = 15e-9
    xs = tm.CrossSection(h)
    r = tm.solve_pair(xs, tm.LAM_PUMP_M)
    (m1, e1) = r["_fields"]["w"][0]
    (m2, e2) = r["_fields"]["2w"][0]
    d = r["d_pm_V"]
    chi = tm.chi2_grid(d["d33"], d["d31"], d["d22"])
    fill = xs.ln_fill_cells()
    dens = fill * np.sum(
        np.conj(e2) * np.einsum("ijk,j...,k...->i...", 0.5 * chi, e1, e1), axis=0
    )
    x = 0.5 * (xs.grid.x[:-1] + xs.grid.x[1:]) * 1e6
    y = 0.5 * (xs.grid.y[:-1] + xs.grid.y[1:]) * 1e6
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.5))
    for ax, f, title in (
        (
            axs[0],
            np.real(e1[0]),
            f"(a) Re E$_x$, TE$_{{00}}$ at 1550 nm, n$_{{eff}}$ = {m1.neff:.4f}",
        ),
        (
            axs[1],
            np.real(e2[0]),
            f"(b) Re E$_x$, TE$_{{00}}$ at 775 nm, n$_{{eff}}$ = {m2.neff:.4f}",
        ),
        (axs[2], np.real(dens), "(c) overlap density Re[e$_{2ω}^*$·d:e$_ω$e$_ω$]"),
    ):
        v = np.max(np.abs(f))
        im = ax.pcolormesh(x, y, f.T, cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
        ridge_outline(ax, lw=0.8)
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-0.6, 1.0)
        ax.set_aspect("equal")
        ax.set_xlabel("x (µm)")
        ax.set_title(title, fontsize=9.5)
        cb = fig.colorbar(im, ax=ax, shrink=0.75)
        cb.set_label("V/m per √W" if ax is not axs[2] else "V$^2$/(m$^2$ W$^{3/2}$)")
    axs[0].set_ylabel("y (µm)")
    fig.tight_layout()
    fig.savefig(FIG / "03_modes_overlap.png", bbox_inches="tight")
    plt.close(fig)
    derived["modes_h15"] = {k: v for k, v in r.items() if k != "_fields"}


# ------------------------------------------------------------------ figure 4: convergence
def richardson(h, v, p=2.0):
    """Two finest points: v_inf = v1 + (v1 - v2)/((h2/h1)^p - 1)."""
    i = np.argsort(h)
    h1, h2 = h[i[0]], h[i[1]]
    v1, v2 = v[i[0]], v[i[1]]
    return v1 + (v1 - v2) / ((h2 / h1) ** p - 1.0)


def fig_convergence(derived):
    d = load("conv")
    if d is None:
        return
    pts = [p for p in d["points"] if abs(p["half_width_m"] - 2.5e-6) < 1e-9]
    big = [p for p in d["points"] if p["half_width_m"] > 3e-6]
    h = np.array([p["h_m"] for p in pts])
    order = np.argsort(h)
    h = h[order]
    pts = [pts[i] for i in order]
    n1 = np.array([p["neff_w"] for p in pts])
    n2 = np.array([p["neff_2w"] for p in pts])
    lam_ = np.array([p["period_m"] for p in pts]) * 1e6
    eta = np.array([p["eta_pm_full_pct"] for p in pts])
    n1_inf, n2_inf = richardson(h, n1), richardson(h, n2)
    lam_inf = tm.LAM_PUMP_M / (2 * (n2_inf - n1_inf)) * 1e6
    eta_inf = richardson(h, eta)
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.8))
    ax = axs[0]
    for v, vinf, col, lab in (
        (n1, n1_inf, C_PUMP, "n$_{eff}$(ω)"),
        (n2, n2_inf, C_SH, "n$_{eff}$(2ω)"),
    ):
        ax.loglog(h * 1e9, np.abs(v - vinf), "o-", color=col, label=lab)
    hh = np.array([h[0], h[-1]]) * 1e9
    ref = np.abs(n2[-1] - n2_inf)
    ax.loglog(hh, ref * (hh / hh[-1]) ** 2, "k--", lw=0.9, label="∝ h$^2$")
    ax.set_xticks([7.5, 10, 15, 20, 30, 50])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("cell size h (nm)")
    ax.set_ylabel("|n$_{eff}$(h) − n$_{eff}$(Richardson, 2 finest)|")
    ax.set_title("(a) effective indices")
    ax.legend()
    ax = axs[1]
    ax.plot(h * 1e9, lam_, "o-", color=C_TH, label="FIT modes")
    ax.axhline(lam_inf, color=C_GREEN, ls="--", label=f"Richardson {lam_inf:.3f} µm")
    ax.axhline(
        tm.PERIOD_WANG_M * 1e6, color=C_ALT, ls=":", label="Wang 2018 device, 4.1 µm"
    )
    for i, p in enumerate(big):
        ax.plot(
            p["h_m"] * 1e9,
            p["period_m"] * 1e6,
            "s",
            mfc="none",
            ms=9,
            color="k",
            label="domain 7.0 × 4.0 µm (default 5.0 × 2.8)" if i == 0 else None,
        )
    ax.set_xlabel("cell size h (nm)")
    ax.set_ylabel("QPM period Λ at 1550 nm (µm)")
    ax.set_title("(b) first-order QPM period")
    ax.legend(fontsize=7.5)
    ax = axs[2]
    ax.plot(h * 1e9, eta, "o-", color=C_SH, label="phase matched, full tensor")
    ax.plot(
        h * 1e9,
        np.array([p["eta_pm_d33_pct"] for p in pts]),
        "x--",
        color=C_PUMP,
        label="d33 only",
    )
    ax.axhline(eta_inf, color=C_GREEN, ls="--", label=f"Richardson {eta_inf:.0f}")
    ax.set_xlabel("cell size h (nm)")
    ax.set_ylabel("η$_{PM}$ (%/W/cm$^2$)")
    ax.set_title("(c) normalised efficiency (no QPM factor)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "04_convergence.png", bbox_inches="tight")
    plt.close(fig)
    derived["conv"] = {
        "h_nm": (h * 1e9).tolist(),
        "neff_w": n1.tolist(),
        "neff_2w": n2.tolist(),
        "period_um": lam_.tolist(),
        "eta_pm_pct": eta.tolist(),
        "neff_w_inf": float(n1_inf),
        "neff_2w_inf": float(n2_inf),
        "period_inf_um": float(lam_inf),
        "eta_pm_inf_pct": float(eta_inf),
        "big_domain": [
            {
                "h_nm": p["h_m"] * 1e9,
                "period_um": p["period_m"] * 1e6,
                "neff_w": p["neff_w"],
                "neff_2w": p["neff_2w"],
                "eta_pm_pct": p["eta_pm_full_pct"],
            }
            for p in big
        ],
    }


# ------------------------------------------------------------------ figure 5: spectrum vs the measured device
def _by_width(d):
    out = {}
    for p in d["points"]:
        out.setdefault(round(p["top_width_m"] * 1e9), []).append(p)
    for k in out:
        out[k].sort(key=lambda p: p["lam_pump_m"])
    return out


def _crossing(x, y, y0):
    """Linear interpolation of the first x where y crosses y0 (nan if none)."""
    s = np.sign(np.asarray(y) - y0)
    i = np.flatnonzero(s[:-1] * s[1:] <= 0)
    if i.size == 0:
        return float("nan")
    i = i[0]
    return float(x[i] + (y0 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))


def fig_spectrum(derived):
    d10, d75 = load("spectrum"), load("spectrum_h7p5")
    if d10 is None:
        return
    b10 = _by_width(d10)
    b75 = _by_width(d75) if d75 else None
    h1, h2 = d10.get("h_m", 10e-9), (d75 or {}).get("h_m", 7.5e-9)
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 5.0))
    out = {}
    for w, col in ((1440, C_SH), (1380, C_ALT)):
        pts = b10[w]
        lam = np.array([p["lam_pump_m"] for p in pts]) * 1e9
        L10 = np.array([p["period_m"] for p in pts]) * 1e6
        e10 = np.array([p["eta_pm_full_pct"] for p in pts])
        axs[0].plot(
            lam, L10, ":", color=col, lw=1.2, label=f"w = {w} nm, h = {h1 * 1e9:.1f} nm"
        )
        rec = {
            "lam_nm": lam.tolist(),
            "period_h10_um": L10.tolist(),
            "eta_pm_h10_pct": e10.tolist(),
        }
        if b75:
            p75 = b75[w]
            n1 = [
                richardson(np.array([h1, h2]), np.array([a["neff_w"], b["neff_w"]]))
                for a, b in zip(pts, p75)
            ]
            n2 = [
                richardson(np.array([h1, h2]), np.array([a["neff_2w"], b["neff_2w"]]))
                for a, b in zip(pts, p75)
            ]
            Lr = lam * 1e-9 / (2 * (np.array(n2) - np.array(n1))) * 1e6
            er = np.array(
                [
                    richardson(
                        np.array([h1, h2]),
                        np.array([a["eta_pm_full_pct"], b["eta_pm_full_pct"]]),
                    )
                    for a, b in zip(pts, p75)
                ]
            )
            axs[0].plot(lam, Lr, "-", color=col, label=f"w = {w} nm, Richardson")
            lam_q = _crossing(lam, Lr, tm.PERIOD_WANG_M * 1e6)
            eta_q = (
                float(np.interp(lam_q, lam, er)) if np.isfinite(lam_q) else float("nan")
            )
            axs[0].plot(lam_q, tm.PERIOD_WANG_M * 1e6, "o", color=col, mfc="w")
            axs[1].plot(
                lam,
                er * tm.qpm_factor(0.5),
                "-",
                color=col,
                label=f"w = {w} nm, D = 0.5",
            )
            axs[1].plot(
                lam,
                er * tm.qpm_factor(tm.DUTY_WANG),
                "--",
                color=col,
                label=f"w = {w} nm, D = {tm.DUTY_WANG}",
            )
            if np.isfinite(lam_q):
                axs[1].plot(
                    [lam_q, lam_q],
                    [eta_q * tm.qpm_factor(tm.DUTY_WANG), eta_q * tm.qpm_factor(0.5)],
                    "o",
                    color=col,
                    mfc="w",
                )
            rec.update(
                {
                    "period_rich_um": Lr.tolist(),
                    "eta_pm_rich_pct": er.tolist(),
                    "lam_qpm_4p1_nm": lam_q,
                    "eta_qpm_D05_at_lam_qpm_pct": eta_q * tm.qpm_factor(0.5),
                    "eta_qpm_D039_at_lam_qpm_pct": eta_q * tm.qpm_factor(tm.DUTY_WANG),
                }
            )
        out[str(w)] = rec
    axs[0].axhline(
        tm.PERIOD_WANG_M * 1e6,
        color=C_TH,
        ls="--",
        lw=0.9,
        label="Wang 2018 poling period 4.1 µm",
    )
    axs[0].set_xlabel("pump wavelength (nm)")
    axs[0].set_ylabel("first-order QPM period Λ (µm)")
    axs[0].set_title("(a) poling period; circles: QPM wavelength at Λ = 4.1 µm")
    axs[0].legend(fontsize=7.0, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax = axs[1]
    for val, ls, lab in (
        (tm.ETA_WANG_MEASURED, "-.", "Wang: measured, w = 1440 nm"),
        (tm.ETA_WANG_MEASURED_ALT, ":", "Wang: measured, w = 1380 nm"),
        (tm.ETA_WANG_THEORY_IDEAL, "--", "Wang: ideal theory (d33 = 25 pm/V)"),
        (
            tm.ETA_WANG_THEORY_IDEAL
            * (tm.d_coefficients_pm_V()["d33"] / tm.D33_WANG_PM_V) ** 2,
            (0, (5, 1, 1, 1, 1, 1)),
            "Wang ideal theory × (d33/25 pm/V)$^2$",
        ),
    ):
        ax.axhline(val, color="k", ls=ls, lw=0.9, label=lab)
    ax.set_xlabel("pump wavelength (nm)")
    ax.set_ylabel("η$_{QPM}$ (%/W/cm$^2$)")
    ax.set_title(
        "(b) normalised QPM efficiency (this work: d33 = 20.5 pm/V); circles at λ$_{QPM}$"
    )
    ax.set_ylim(1500, 4800)
    ax.legend(fontsize=7.0, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(FIG / "05_spectrum_vs_device.png", bbox_inches="tight")
    plt.close(fig)
    derived["spectrum"] = out


# ------------------------------------------------------------------ figure 6: geometry sensitivity
def fig_geometry(derived):
    d = load("geometry")
    if d is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.8))
    etches = sorted({p["etch_m"] for p in d["points"]})
    cols = plt.cm.viridis(np.linspace(0.0, 0.85, len(etches)))
    rows = []
    for e, col in zip(etches, cols):
        pts = sorted(
            [p for p in d["points"] if p["etch_m"] == e],
            key=lambda p: p["sidewall_deg"],
        )
        a = np.array([p["sidewall_deg"] for p in pts])
        axs[0].plot(
            a,
            [p["period_m"] * 1e6 for p in pts],
            "o-",
            color=col,
            label=f"etch {e * 1e9:.0f} nm",
        )
        axs[1].plot(
            a,
            [p["eta_pm_full_pct"] * tm.qpm_factor(0.5) for p in pts],
            "o-",
            color=col,
            label=f"etch {e * 1e9:.0f} nm",
        )
        rows += [
            {
                "etch_nm": e * 1e9,
                "wall_deg": p["sidewall_deg"],
                "period_um": p["period_m"] * 1e6,
                "eta_pm_pct": p["eta_pm_full_pct"],
            }
            for p in pts
        ]
    axs[0].axhline(
        tm.PERIOD_WANG_M * 1e6, color=C_TH, ls="--", lw=0.9, label="4.1 µm (Wang 2018)"
    )
    axs[0].plot(
        tm.SIDEWALL_DEG,
        [
            p["period_m"] * 1e6
            for p in d["points"]
            if p["etch_m"] == tm.ETCH_M and p["sidewall_deg"] == tm.SIDEWALL_DEG
        ][0],
        "*",
        ms=12,
        color="r",
        label="nominal (assumed)",
    )
    for ax, lab in (
        (axs[0], "Λ at 1550 nm (µm)"),
        (axs[1], "η$_{QPM}$, D = 0.5 (%/W/cm$^2$)"),
    ):
        ax.set_xlabel("sidewall angle from horizontal (deg)")
        ax.set_ylabel(lab)
        ax.legend(fontsize=7.5)
    axs[0].set_title(f"(a) poling period (h = {d.get('h_m', 10e-9) * 1e9:.0f} nm)")
    axs[1].set_title("(b) efficiency")
    fig.tight_layout()
    fig.savefig(FIG / "06_geometry_sensitivity.png", bbox_inches="tight")
    plt.close(fig)
    derived["geometry"] = rows


# ------------------------------------------------------------------ figure 7: modal phase matching vs QPM
def fig_modal(derived):
    d = load("modal")
    if d is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.2), sharey=True)
    out = {}
    from wakis.templates.photonics import slab_neff

    for ax, etch, title in (
        (axs[0], tm.ETCH_M, "(a) rib, 300 nm slab (Wang geometry)"),
        (axs[1], tm.FILM_M, "(b) fully etched ridge"),
    ):
        pts = sorted(
            [p for p in d["points"] if abs(p["etch_m"] - etch) < 1e-12],
            key=lambda p: p["top_width_m"],
        )
        w = np.array([p["top_width_m"] for p in pts]) * 1e6
        ax.plot(
            w,
            [p["neff_w"] for p in pts],
            "-",
            color=C_PUMP,
            lw=2,
            label="pump TE$_{00}$ (1550 nm)",
        )
        ws, ns, es = [], [], []
        for p, wi in zip(pts, w):
            for m in p["sh"]:
                ws.append(wi)
                ns.append(m["neff"])
                es.append(max(m["eta_pm_pct"], 1e-2))
        sc = ax.scatter(
            ws,
            ns,
            c=np.log10(es),
            cmap="magma_r",
            vmin=-1,
            vmax=4,
            s=14,
            label="SH modes (775 nm)",
        )
        best = []
        for p, wi in zip(pts, w):
            cand = [m for m in p["sh"] if abs(m["dn"]) < 0.005]
            if cand:
                m = max(cand, key=lambda m: m["eta_pm_pct"])
                best.append((wi, m["eta_pm_pct"], m["dn"]))
        if etch < tm.FILM_M:
            lam2 = 0.5 * tm.LAM_PUMP_M
            t_slab = tm.FILM_M - tm.ETCH_M
            ne2, no2 = (np.sqrt(v) for v in tm.eps_ln(lam2))
            n_s = np.sqrt(tm.eps_sio2(lam2))
            for n_core, pol, ls in ((ne2, "TE", "--"), (no2, "TM", ":")):
                ns_ = slab_neff(n_core, 1.0, t_slab, lam2, n_sub=n_s, polarization=pol)
                ax.axhline(
                    ns_,
                    color=C_TH,
                    ls=ls,
                    lw=1.0,
                    label=f"300 nm slab {pol}$_0$ at 775 nm (lateral leakage below)",
                )
                out[f"slab_{pol}_neff_775"] = float(ns_)
        ax.set_xlabel("top width w (µm)")
        ax.set_title(title)
        ax.legend(fontsize=7, loc="lower right")
        if best:
            bw, be, bd = max(best, key=lambda t: t[1])
            ax.text(
                0.03,
                0.97,
                f"best SH mode with |Δn| < 0.005:\nη$_{{PM}}$ = {be:.0f} %/W/cm$^2$ at w = {bw * 1e3:.0f} nm",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
                bbox=dict(fc="w", ec="0.6", lw=0.6),
            )
        out["full_etch" if etch == tm.FILM_M else "rib"] = {"best_candidates": best}
    axs[0].set_ylabel("effective index")
    cb = fig.colorbar(sc, ax=axs, shrink=0.85)
    cb.set_label("log$_{10}$ η$_{PM}$ (%/W/cm$^2$)")
    fig.savefig(FIG / "07_modal_phase_matching.png", bbox_inches="tight")
    plt.close(fig)
    derived["modal"] = out


# ------------------------------------------------------------------ figure 8-9: time-domain check
def _td(name):
    r = load(name)
    if r is None:
        return None
    r = dict(r)
    for k in ("a2", "a2_cmt", "a1"):
        r[k] = np.asarray(r[k + "_re"]) + 1j * np.asarray(r[k + "_im"])
    r["z"] = np.asarray(r["z_probe_m"])
    return r


def _resid(r, zmin_frac=0.15, zmax_frac=np.inf):
    """Max complex SH residual |a2_FIT - a2_CMT| / max |a2_CMT| over zmin < z/Lambda <= zmax."""
    sel = (r["z"] > zmin_frac * r["period_m"]) & (
        r["z"] <= zmax_frac * r["period_m"] * (1 + 1e-9)
    )
    return float(
        np.max(np.abs(r["a2"][sel] - r["a2_cmt"][sel]))
        / np.max(np.abs(r["a2_cmt"][sel]))
    )


def fig_td(derived):
    m = _td("td_h60")
    if m is None:
        return
    out = {}
    fig, axs = plt.subplots(1, 3, figsize=(14.0, 3.9))
    ax = axs[0]
    zz = m["z"] / m["period_m"]
    ax.plot(
        zz,
        np.array(m["P2_W"]) * 1e3,
        "o",
        color=C_SH,
        label="3D FIT (lock-in, TE$_{00}$ projection)",
    )
    ax.plot(
        zz,
        np.array(m["P2_cmt_W"]) * 1e3,
        "-",
        color=C_TH,
        label="CMT, same grid modes and cell signs",
    )
    eta_pm = (
        0.5
        * 2
        * np.pi
        * c_light
        / m["lam_m"]
        * 8.8541878128e-12
        * np.hypot(*m["O_full"])
    ) ** 2
    ax.plot(
        zz,
        eta_pm * tm.qpm_factor(0.5) * m["power_W"] ** 2 * (m["z"]) ** 2 * 1e3,
        ":",
        color=C_GREEN,
        label="(2/π)$^2$ η$_{PM}$ P$_1^2$ z$^2$",
    )
    ax.set_xlabel("z / Λ (poled section starts at 0)")
    ax.set_ylabel("SH power P$_2$ (mW)")
    ax.set_title(
        f"(a) SH growth, h = {m['h_m'] * 1e9:.0f} nm, P$_1$ = {m['power_W']:.0f} W"
    )
    ax.legend(fontsize=7.5)
    ax = axs[1]
    for name, mk, col in (("td_h60", "o", C_SH), ("td_h30", "s", C_PUMP)):
        r = _td(name)
        if r is None:
            continue
        sel = r["z"] > 0.15 * r["period_m"]
        err = np.abs(r["a2"] - r["a2_cmt"]) / np.abs(r["a2_cmt"])
        ax.plot(
            r["z"][sel] / r["period_m"],
            100 * err[sel],
            mk + "-",
            color=col,
            label=f"h = {r['h_m'] * 1e9:.0f} nm",
        )
        out[name] = {
            "resid_max": _resid(r),
            "resid_first_period": _resid(r, zmax_frac=1.0),
            "resid_spread": float(
                np.ptp(
                    (np.abs(r["a2"] - r["a2_cmt"]) / np.abs(r["a2_cmt"]))[
                        r["z"] > 0.15 * r["period_m"]
                    ]
                )
            ),
            "P1_mean_W": float(np.mean(r["P1_W"])),
            "P1_dev_max": float(np.max(np.abs(np.array(r["P1_W"]) / r["power_W"] - 1))),
            "P2_end_W": float(r["P2_W"][-1]),
            "P2_cmt_end_W": float(r["P2_cmt_W"][-1]),
            "period_um": r["period_m"] * 1e6,
            "neff_w": r["neff_w"],
            "neff_2w": r["neff_2w"],
            "grid": r["grid"],
            "t_run_s": r["t_run_s"],
            "n_steps": r["n_steps"],
        }
    ax.set_xlabel("z / Λ")
    ax.set_ylabel("|a$_2^{FIT}$ − a$_2^{CMT}$| / |a$_2^{CMT}$| (%)")
    ax.set_ylim(bottom=0)
    ax.set_title("(b) complex SH amplitude residual")
    ax.legend(fontsize=7.5)
    ax = axs[2]
    labels, ratios, cols = [], [], []
    for name, lab, col in (
        ("td_h60", "TE→TE\nfull tensor\n60 nm", C_SH),
        ("td_h30", "TE→TE\nfull tensor\n30 nm", C_SH),
        ("td_h60_tm_d31", "TM→TE\nd31 only\n60 nm", C_GREEN),
        ("td_h30_tm_d31", "TM→TE\nd31 only\n30 nm", C_GREEN),
    ):
        r = _td(name)
        if r is None:
            continue
        k = int(
            np.argmin(np.abs(r["z"] - r["period_m"]))
        )  # common station: one period into the grating
        labels.append(lab)
        ratios.append(float(r["P2_W"][k] / r["P2_cmt_W"][k]))
        cols.append(col)
        out.setdefault(name, {})
        out[name].update(
            {
                "P2_ratio_1period": ratios[-1],
                "P2_1period_W": float(r["P2_W"][k]),
                "P2_cmt_1period_W": float(r["P2_cmt_W"][k]),
                "power_W": r["power_W"],
                "pump_pol": r.get("pump_pol", "TE"),
                "resid_first_period": _resid(r, zmax_frac=1.0),
                "P1_dev_max": float(
                    np.max(np.abs(np.array(r["P1_W"]) / r["power_W"] - 1))
                ),
                "eta_pm_full_pct": r["eta_pm_full_pct"],
            }
        )
    ax.bar(range(len(labels)), ratios, color=cols)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.axhline(1.0, color="k", lw=0.8)
    for i, v in enumerate(ratios):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0.9, 1.1)
    ax.set_ylabel("P$_2^{FIT}$ / P$_2^{CMT}$ at z = Λ")
    ax.set_title("(c) d33 path and d31 path, two grids")
    for name in ("td_h60_d31", "td_h60_d22"):
        r = _td(name)
        if r is not None:
            out[name] = {
                "P2_end_W": float(r["P2_W"][-1]),
                "P2_cmt_end_W": float(r["P2_cmt_W"][-1]),
                "power_W": r["power_W"],
            }
    lin = _td("td_h60_lin")
    if lin is not None:
        out["td_h60_lin"] = {
            "P2_max_W": float(np.max(lin["P2_W"])),
            "P1_dev_max": float(
                np.max(np.abs(np.array(lin["P1_W"]) / lin["power_W"] - 1))
            ),
        }
    fig.tight_layout()
    fig.savefig(FIG / "08_td_check.png", bbox_inches="tight")
    plt.close(fig)
    # tuning
    runs = [("td_h60", 1.0)] + [
        (f"td_h60_s{t}", s)
        for t, s in (("08", 0.8), ("09", 0.9), ("11", 1.1), ("12", 1.2))
    ]
    pts = []
    for name, s in runs:
        r = _td(name)
        if r is not None:
            pts.append(
                (
                    r["period_m"] / r["period_qpm_grid_m"],
                    r["P2_W"][-1],
                    r["P2_cmt_W"][-1],
                    r,
                )
            )
    if len(pts) >= 3:
        pts.sort(key=lambda t: t[0])
        ref = [p for p in pts if abs(p[0] - 1) < 1e-9][0]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        s = np.array([p[0] for p in pts])
        ax.plot(s, [p[1] / ref[1] for p in pts], "o", color=C_SH, ms=7, label="3D FIT")
        ax.plot(
            s,
            [p[2] / ref[2] for p in pts],
            "x",
            color=C_TH,
            ms=9,
            label="CMT (same cell signs)",
        )
        r0 = ref[3]
        lam0 = r0["period_qpm_grid_m"]
        dbeta = 2 * np.pi / lam0

        def square_wave_integral(scale):
            """|int_0^{N s Lambda0} sq(z) e^{i dbeta z} dz| for a 50 % square wave of period s Lambda0 (continuum)."""
            per = scale * lam0
            edges = np.arange(0, 2 * int(r0["n_periods"]) + 1) * per / 2
            sign = np.where(np.arange(edges.size - 1) % 2 == 0, 1.0, -1.0)
            seg = (np.exp(1j * dbeta * edges[1:]) - np.exp(1j * dbeta * edges[:-1])) / (
                1j * dbeta
            )
            return abs(np.sum(sign * seg))

        ss = np.linspace(0.75, 1.25, 301)
        g = (
            np.array([square_wave_integral(x) for x in ss]) ** 2
            / square_wave_integral(1.0) ** 2
        )
        ax.plot(
            ss,
            g,
            "-",
            color=C_GREEN,
            lw=1.2,
            label="continuum square-wave integral, 3 periods",
        )
        ax.set_xlabel("Λ / Λ$_{QPM}$ (grid)")
        ax.set_ylabel("P$_2$(end) / P$_2$(matched)")
        ax.set_title(f"QPM tuning in 3D FIT (h = {r0['h_m'] * 1e9:.0f} nm, 3 periods)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "09_td_tuning.png", bbox_inches="tight")
        plt.close(fig)
        out["tuning"] = [
            {
                "scale": float(p[0]),
                "P2_td_rel": float(p[1] / ref[1]),
                "P2_cmt_rel": float(p[2] / ref[2]),
            }
            for p in pts
        ]
    derived["td"] = out


def main():
    derived = {}
    fig_setup()
    fig_mesh()
    fig_modes(derived)
    fig_convergence(derived)
    fig_spectrum(derived)
    fig_geometry(derived)
    fig_modal(derived)
    fig_td(derived)
    (DATA / "derived_numbers.json").write_text(
        json.dumps(derived, indent=1, default=float)
    )
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
