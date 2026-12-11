# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Figures of Tutorial 3.11 from ``data/summary.json`` and ``data/runs/*.json``. Usage: ``python make_figures.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from scipy.constants import c  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sideband_model as sm  # noqa: E402

from wakis import figstyle as fs  # noqa: E402

DATA = HERE / "data"
FIG = HERE / "figures"
MM, UM = 1e3, 1e6
C_FIT, C_GRN, C_CAE, C_CON = "#000000", "#D55E00", "#0072B2", "#009E73"
LINE_COL = {
    sm.Q_S: "#0072B2",
    sm.Q_P: "#000000",
    sm.Q_I: "#D55E00",
    sm.Q_L: "#CC79A7",
    sm.Q_THG: "#009E73",
}
LINE_NAME = {
    sm.Q_S: "signal $f_s$",
    sm.Q_P: "pump $f_p$",
    sm.Q_I: "idler $2f_p-f_s$",
    sm.Q_L: "$2f_s-f_p$",
    sm.Q_THG: "THG $3f_p$",
}


def load(name):
    return json.loads((DATA / "runs" / f"{name}.json").read_text())


def summary():
    return json.loads((DATA / "summary.json").read_text())


def lam_nm(q):
    return c / (q * sm.DF_HZ) * 1e9


def _plain_log_ticks(ax, ticks, axis="x"):
    """Plain-number major ticks on a log axis, no minor labels."""
    from matplotlib.ticker import (
        FixedLocator,
        FormatStrFormatter,
        NullFormatter,
        NullLocator,
    )

    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FormatStrFormatter("%g"))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())


LABEL = {"idler": "idler $2f_p-f_s$", "low": "$2f_s-f_p$", "thg": "THG $3f_p$"}


def _arrow(ax, x0, y0, x1, y1, color="k", lw=1.4):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=lw
        )
    )


# ---------------------------------------------------------------------------------------------------
def fig_setup():
    """Labelled 1D set-up (sheet source, entry medium, chi3 crystal, CPML) and the frequency comb."""
    fig, (ax, bx) = fs.new_figure(
        7.0, 4.6, nrows=2, gridspec_kw={"height_ratios": [1.15, 1.0]}
    )
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.2, 2.4)
    ax.axis("off")
    ax.add_patch(Rectangle((0.0, 0.3), 0.8, 1.4, color="#bbbbbb"))
    ax.add_patch(Rectangle((9.7, 0.3), 0.8, 1.4, color="#bbbbbb"))
    ax.text(0.4, 1.0, "CPML", rotation=90, ha="center", va="center")
    ax.text(10.1, 1.0, "CPML", rotation=90, ha="center", va="center")
    ax.add_patch(
        Rectangle((0.8, 0.3), 1.6, 1.4, facecolor="#f2f2f2", edgecolor="k", lw=0.6)
    )
    ax.text(
        1.9,
        1.0,
        "entry\nmedium\n(linear,\nindex-\nmatched\nat $f_p$)",
        ha="center",
        va="center",
        fontsize=8.5,
    )
    ax.add_patch(
        Rectangle((2.4, 0.3), 7.3, 1.4, facecolor="#dbe9f6", edgecolor="k", lw=0.8)
    )
    ax.text(
        6.0,
        1.85,
        "fused silica: Malitson Sellmeier (3 Lorentz poles) + $\\chi^{(3)}$, "
        "$n_2 = 1.9\\times10^{-20}$ m$^2$/W",
        ha="center",
        va="bottom",
    )
    ax.vlines([1.3], 0.3, 1.7, color="#D55E00", lw=2.5)
    ax.text(
        1.3,
        0.05,
        "current sheet\n$E_p\\sin\\omega_p t + E_s\\sin\\omega_s t$",
        ha="center",
        va="top",
        color="#D55E00",
    )
    _arrow(ax, 2.5, 1.0, 3.6, 1.0, color="#D55E00")
    ax.scatter(
        np.linspace(2.6, 7.6, 11), np.full(11, 0.85), marker="v", color="k", s=14
    )
    ax.text(
        5.1,
        0.7,
        "lock-in on every node: $a_q(z)$ at $f = q\\,\\delta f$",
        ha="center",
        va="top",
    )
    ax.annotate(
        "",
        xy=(7.8, 1.35),
        xytext=(2.4, 1.35),
        arrowprops=dict(arrowstyle="<->", lw=0.9),
    )
    ax.text(5.1, 1.42, "analysed depth $L$ (0.25 or 1.2 mm)", ha="center", va="bottom")
    ax.text(8.75, 1.0, "steady\nregion\nends", ha="center", va="center")
    ax.set_title(
        "1D plane wave along $z$, $E_x$ polarised, transverse cell periodic",
        loc="left",
        pad=22,
    )
    fs.panel_label(ax, "(a)", x=-0.06, y=1.3)
    # comb
    bx.set_xlim(0, 13.5)
    bx.set_ylim(0, 1.25)
    heights = {sm.Q_L: 0.35, sm.Q_S: 0.8, sm.Q_P: 1.0, sm.Q_I: 0.4, sm.Q_THG: 0.3}
    for q in range(1, 14):
        h = heights.get(q, 0.08)
        bx.vlines(
            [q], 0, h, color=LINE_COL.get(q, "#999999"), lw=2.4 if q in heights else 1.0
        )
        if q in heights:
            bx.text(
                q,
                h + 0.05,
                f"{LINE_NAME[q]}\n{lam_nm(q):.0f} nm",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    bx.set_xlabel("frequency / $\\delta f$   ($\\delta f = f_p/4$ = 48.4 THz)")
    bx.set_yticks([])
    bx.set_ylabel("amplitude (sketch)")
    bx.set_xticks(range(0, 14))
    fs.panel_label(bx, "(b)", x=-0.06, y=1.1)
    fig.tight_layout()
    fs.save(fig, FIG / "01_setup_schematic.png", close=True, auto_legend_below=False)


def fig_mesh_dispersion():
    """Grid sampling and the lattice phase mismatch vs cells per wavelength (sign flip of the FWM mismatch)."""
    fig, (ax, bx) = fs.new_figure(7.0, 3.1, ncols=2)
    dz, _ = sm.grid_steps(20)
    z = np.linspace(0, 1.6e-6, 800)
    for q, ls in ((sm.Q_P, "-"), (sm.Q_THG, "-")):
        k = sm.continuum_k(q)
        ax.plot(
            z * UM,
            np.cos(k * z),
            ls,
            color=LINE_COL[q],
            label=f"{LINE_NAME[q]} ({sm.LAMBDA_P_M * 4 / q * 1e9 / sm.index(q * sm.DF_HZ):.0f} nm in silica)",
        )
    zn = np.arange(0, 1.6e-6, dz)
    for q in (sm.Q_P, sm.Q_THG):
        ax.plot(zn * UM, np.cos(sm.continuum_k(q) * zn), "o", color=LINE_COL[q], ms=3)
    ax.set_xlabel("$z$ [µm]")
    ax.set_ylabel("$\\cos(kz)$")
    ax.set_title("20 cells per $\\lambda_p$ = 6.7 per $\\lambda_{THG}$", loc="left")
    fs.place_legend_below(ax, ncol=1)
    fs.panel_label(ax, "(a)")
    cpws = np.array([10, 14, 20, 28, 40, 56, 80, 113, 160])
    cont = sm.mismatches()
    dki = [sm.mismatches(int(n))["dk_idler"] for n in cpws]
    dkt = [sm.mismatches(int(n))["dk_thg"] for n in cpws]
    bx.semilogx(
        cpws,
        np.array(dki) / 1e3,
        "o-",
        color=LINE_COL[sm.Q_I],
        label="FWM $2k_p-k_s-k_i$ (lattice)",
    )
    bx.axhline(
        cont["dk_idler"] / 1e3,
        color=LINE_COL[sm.Q_I],
        ls="--",
        label="FWM, Malitson continuum",
    )
    bx.axhline(0, color="k", lw=0.6)
    bx.set_xlabel("cells per pump wavelength in silica")
    bx.set_ylabel("$\\Delta k_{\\rm FWM}$ [rad/mm]")
    b2 = bx.twinx()
    b2.semilogx(cpws, np.array(dkt) / cont["dk_thg"], "s:", color=LINE_COL[sm.Q_THG])
    b2.set_ylabel(
        "$\\Delta k_{\\rm THG}$ lattice / continuum", color=LINE_COL[sm.Q_THG]
    )
    bx.set_title("grid vs material dispersion", loc="left")
    fs.place_legend_below(bx, ncol=1)
    fs.panel_label(bx, "(b)")
    fig.tight_layout()
    fs.save(fig, FIG / "02_mesh_dispersion.png", close=True, auto_legend_below=False)


def fig_spectrum():
    """Output comb at the end of the 0.25 mm crystal: nominal vs chi3 = 0."""
    base, lin = load("base"), load("chi3_zero")
    fig, ax = fs.new_figure(7.0, 3.2)
    q = np.arange(1, sm.Q_MAX + 1)
    for r, col, mk, lab, off in (
        (base, "k", "o", "$\\chi^{(3)}$ nominal", -0.12),
        (lin, "#999999", "x", "$\\chi^{(3)} = 0$ (control)", 0.12),
    ):
        _, a = sm.profile_arrays(r)
        pw = np.abs(a[q, -1]) ** 2 / np.abs(a[sm.Q_P, -1]) ** 2
        ax.vlines(q + off, 1e-22, pw, color=col, lw=1.4)
        ax.plot(q + off, pw, mk, color=col, ms=5, label=lab)
    ax.set_yscale("log")
    ax.set_ylim(1e-22, 3)
    for qq in (sm.Q_L, sm.Q_S, sm.Q_P, sm.Q_I, sm.Q_THG):
        ax.text(
            qq,
            6,
            f"{lam_nm(qq):.0f} nm",
            ha="center",
            va="bottom",
            fontsize=8.5,
            rotation=90,
            color=LINE_COL[qq],
        )
    ax.set_xlabel("comb line $q$ ($f = q\\,\\delta f$, $\\delta f = f_p / 4$)")
    ax.set_ylabel("$|a_q|^2 / |a_p|^2$ at $z = 0.25$ mm")
    ax.set_xticks(q)
    fs.spectrum_grid(ax)
    fs.place_legend_below(ax, ncol=2)
    fig.tight_layout()
    fs.save(fig, FIG / "03_output_comb.png", close=True, auto_legend_below=False)


def fig_idler():
    """Idler and lower sideband along 1.2 mm at 20 and 40 cpw: FIT vs lattice Green vs coupled amplitudes,
    with the continuum (physical silica) prediction."""
    s = summary()
    phys = s["physical"]
    fig, axs = fs.new_figure(7.0, 5.4, nrows=2)
    for ax, name, title in (
        (axs[0], "main", "20 cells / pump wavelength"),
        (axs[1], "main40", "40 cells / pump wavelength"),
    ):
        r = load(name)
        z, a = sm.profile_arrays(r)
        m = r["metrics"]
        zg = np.asarray(z[: len(m["green_abs"]["idler"])])
        ax.plot(
            z * MM,
            np.abs(a[sm.Q_I]) / 1e3,
            color=C_FIT,
            lw=2.2,
            label="FIT idler (1240 nm)",
        )
        ax.plot(
            zg * MM,
            np.asarray(m["green_abs"]["idler"]) / 1e3,
            "--",
            color=C_GRN,
            lw=1.3,
            label="lattice Green's function",
        )
        ax.plot(
            np.asarray(m["coupled_z_m"]) * MM,
            np.asarray(m["coupled_abs"]["idler"]) / 1e3,
            ":",
            color=C_CAE,
            lw=1.8,
            label="coupled amplitudes (lattice $k$)",
        )
        ax.plot(
            z * MM,
            np.abs(a[sm.Q_L]) / 1e3,
            color=LINE_COL[sm.Q_L],
            lw=1.4,
            label="FIT $2f_s-f_p$ (3100 nm)",
        )
        ax.plot(
            np.asarray(phys["z_m"]) * MM,
            np.asarray(phys["idler_abs_V_m"]) / 1e3,
            "-.",
            color=C_CON,
            lw=1.4,
            label="idler, continuum silica (physical)",
        )
        dk = m["lattice_mismatch_rad_m"]["dk_idler"]
        ax.set_title(
            f"{title}: lattice $\\Delta k$ = {dk / 1e3:+.2f} rad/mm "
            f"(continuum {s['continuum_mismatch_rad_m']['dk_idler'] / 1e3:+.2f})",
            loc="left",
        )
        ax.set_ylabel("$|a|$ [kV/m]")
    axs[1].set_xlabel("depth $z$ [mm]")
    fs.place_legend_below(axs[1], ncol=2, y_offset=-0.3)
    fs.panel_label(axs[0], "(a)")
    fs.panel_label(axs[1], "(b)")
    fig.tight_layout()
    fs.save(fig, FIG / "04_idler_vs_length.png", close=True, auto_legend_below=False)


def fig_thg():
    """Third harmonic: first and last 60 um of the 1.2 mm crystal, FIT vs Green vs coupled amplitudes."""
    r = load("main")
    z, a = sm.profile_arrays(r)
    m = r["metrics"]
    zall = (np.arange(int(m["m_max"]) + 1) + 0.5) * r["layout"]["dz_m"]
    stride = max(1, int(np.ceil(len(zall) / 1500)))
    zg = zall[::stride][: len(m["green_abs"]["thg"])]
    zc = np.asarray(m["coupled_z_m"]) + zall[0]
    fig, (ax, bx) = fs.new_figure(7.0, 3.8, ncols=2, sharey=True)
    z_end = zall[-1] * UM
    for axx, (lo, hi) in ((ax, (0.0, 60.0)), (bx, (z_end - 60.0, z_end))):
        axx.plot(
            z * UM,
            np.abs(a[sm.Q_THG]),
            color=C_FIT,
            lw=2.0,
            label="FIT $3f_p$ (517 nm)",
        )
        axx.plot(
            zg * UM,
            m["green_abs"]["thg"],
            "--",
            color=C_GRN,
            lw=1.2,
            label="lattice Green's function",
        )
        axx.plot(
            zc * UM,
            m["coupled_abs"]["thg"],
            "o",
            color=C_CAE,
            ms=4,
            ls="none",
            label="coupled amplitudes (SVEA, 3 µm samples)",
        )
        axx.set_xlim(lo, hi)
        axx.set_xlabel("depth $z$ [µm]")
    lc = np.pi / abs(m["lattice_mismatch_rad_m"]["dk_thg"])
    lcc = np.pi / abs(summary()["continuum_mismatch_rad_m"]["dk_thg"])
    ax.set_title(f"entry: lattice $L_c$ = {lc * UM:.2f} µm", loc="left")
    bx.set_title(f"exit (continuum $L_c$ = {lcc * UM:.1f} µm)", loc="left")
    ax.set_ylabel("$|a_{3}|$ [V/m]")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(
        h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False
    )
    fs.panel_label(ax, "(a)", x=-0.25, y=1.12)
    fs.panel_label(bx, "(b)", x=-0.08, y=1.12)
    fig.subplots_adjust(bottom=0.16, wspace=0.12, top=0.86)
    fs.save(fig, FIG / "05_third_harmonic.png", close=True, auto_legend_below=False)


def fig_slopes():
    """Power scaling of idler / lower sideband / THG and the mutation ladder."""
    s = summary()
    fig, (ax, bx) = fs.new_figure(6.0, 7.0, nrows=2)
    runs = s["runs"]
    for names, key, mk, lab in (
        (("pp_half", "base", "pp_double"), "pump_abs_mean_V_m", "o", "vary $P_p$"),
        (("ps_half", "base", "ps_double"), "signal_abs_mean_V_m", "s", "vary $P_s$"),
    ):
        x = np.array([runs[n]["metrics"][key] ** 2 for n in names])
        x = x / x[1]
        for line, q in (("idler", sm.Q_I), ("low", sm.Q_L), ("thg", sm.Q_THG)):
            y = np.array([runs[n]["metrics"][line]["abs_end_V_m"] ** 2 for n in names])
            ax.loglog(
                x,
                y / y[1],
                mk + ("-" if mk == "o" else "--"),
                color=LINE_COL[q],
                ms=5,
                label=f"{LABEL[line]}, {lab}",
            )
    sl = s["slopes"]
    _plain_log_ticks(ax, [0.5, 1, 2])
    _plain_log_ticks(ax, [0.125, 0.25, 0.5, 1, 2, 4, 8], axis="y")
    ax.set_xlabel("input power / nominal")
    ax.set_ylabel("generated power / nominal")
    ax.set_title(
        f"slopes: idler {sl['idler_vs_pump']:.3f} / {sl['idler_vs_signal']:.3f}, "
        f"THG {sl['thg_vs_pump']:.3f}",
        loc="left",
    )
    fs.place_legend_below(ax, ncol=2, y_offset=-0.2)
    fs.panel_label(ax, "(a)")
    mu = s["mutations"]
    labels = ["$\\chi^{(3)}=0$", "factor ×4/3", "swap $P_p, P_s$"]
    keys = ["chi3_zero", "deg_4_3", "swap"]
    x = np.arange(len(keys))
    for i, (line, q) in enumerate(
        (("idler", sm.Q_I), ("low", sm.Q_L), ("thg", sm.Q_THG))
    ):
        vals = [max(mu[k][line], 1e-9) for k in keys]
        bx.bar(
            x + (i - 1) * 0.26, vals, width=0.25, color=LINE_COL[q], label=LABEL[line]
        )
    bx.set_yscale("log")
    bx.set_ylim(1e-9, 10)
    bx.axhline(1.0, color="k", lw=0.8)
    bx.set_xticks(x)
    bx.set_xticklabels(labels)
    bx.set_ylabel("amplitude / nominal")
    bx.set_title("mutations of the FIT update, $z$ = 0.25 mm", loc="left")
    fs.place_legend_below(bx, ncol=3, y_offset=-0.15)
    fs.panel_label(bx, "(b)")
    fig.tight_layout()
    fs.save(
        fig, FIG / "06_power_slopes_mutations.png", close=True, auto_legend_below=False
    )


def fig_convergence():
    """FIT vs its lattice reference (no grid error) and vs the continuum, as cpw grows."""
    s = summary()
    conv = s["convergence"]
    names = [n for n in ("cpw10", "base", "cpw40", "cpw80") if n in conv]
    cpw = np.array([conv[n]["cpw"] for n in names])
    fig, (ax, bx) = fs.new_figure(7.0, 3.1, ncols=2)
    for line, q in (("idler", sm.Q_I), ("thg", sm.Q_THG), ("low", sm.Q_L)):
        e = [s["runs"][n]["metrics"][line]["rel_err_green_norm_max"] for n in names]
        ax.loglog(cpw, e, "o-", color=LINE_COL[q], label=LABEL[line])
    _plain_log_ticks(ax, list(cpw))
    ax.set_xlabel("cells per pump wavelength")
    ax.set_ylabel("max |FIT − lattice Green| / max")
    ax.set_title("vs exact lattice reference", loc="left")
    fs.place_legend_below(ax, ncol=3)
    fs.panel_label(ax, "(a)")
    cont = s["continuum_mismatch_rad_m"]
    for key, q, lab in (("dk_idler", sm.Q_I, "FWM"), ("dk_thg", sm.Q_THG, "THG")):
        e = [
            abs(conv[n]["dk_lattice"][key] - cont[key]) / abs(cont[key]) for n in names
        ]
        bx.loglog(cpw, e, "o-", color=LINE_COL[q], label=f"$\\Delta k$ {lab}")
    bx.loglog(cpw, 3 * (cpw / cpw[0]) ** -2.0, "k:", label="$\\propto$ cpw$^{-2}$")
    _plain_log_ticks(bx, list(cpw))
    bx.set_xlabel("cells per pump wavelength")
    bx.set_ylabel("|lattice − continuum| / |continuum|")
    bx.set_title("lattice mismatch vs Malitson", loc="left")
    fs.place_legend_below(bx, ncol=3)
    fs.panel_label(bx, "(b)")
    fig.tight_layout()
    fs.save(fig, FIG / "07_convergence.png", close=True, auto_legend_below=False)


def fig_n2():
    """Measured n2 dispersion of fused silica vs the constant-chi3 model, and the physical idler conversion."""
    s = summary()
    rows = s["n2_dispersion"]
    lam = np.array([r["wavelength_m"] for r in rows]) * 1e9
    fig, (ax, bx) = fs.new_figure(7.0, 3.1, ncols=2)
    meas = np.array([r["n2_measured_m2_W"] for r in rows]) * 1e20
    ax.errorbar(
        lam,
        meas,
        yerr=meas * np.array([0.3 / 1.9, 0.3 / 2.3, 0.5 / 2.7]),
        fmt="o",
        color="k",
        capsize=3,
        label="measured (Moysés et al. 2026)",
    )
    ax.plot(
        lam,
        np.array([r["n2_model_m2_W"] for r in rows]) * 1e20,
        "s--",
        color=C_GRN,
        label="model: one $\\chi^{(3)}$ (from $n_2$ at 1028 nm, $n_0$ at 1550 nm)",
    )
    ax.set_xlabel("wavelength [nm]")
    ax.set_ylabel("$n_2$ [$10^{-20}$ m$^2$/W]")
    ax.set_title("instantaneous $\\chi^{(3)}$ has no dispersion", loc="left")
    fs.place_legend_below(ax, ncol=1)
    fs.panel_label(ax, "(a)")
    ph = s["physical"]
    zz = np.asarray(ph["z_m"])
    ii = (
        sm.intensity(np.asarray(ph["idler_abs_V_m"]), sm.Q_I)
        / ph["signal_intensity_W_m2"]
    )
    i_sv = (
        sm.intensity(np.asarray(ph["idler_svea_V_m"]), sm.Q_I)
        / ph["signal_intensity_W_m2"]
    )
    bx.plot(zz * MM, ii, color=C_CON, lw=2, label="coupled amplitudes")
    bx.plot(zz * MM, i_sv, "--", color="k", lw=1.2, label="undepleted sinc$^2$ law")
    bx.set_xlabel("crystal length [mm]")
    bx.set_ylabel("$I_i(L) / I_s(0)$")
    bx.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    bx.set_title(
        f"bulk silica, $I_p$ = {ph['pump_intensity_W_m2'] / 1e13:.0f} GW/cm$^2$",
        loc="left",
    )
    fs.place_legend_below(bx, ncol=1)
    fs.panel_label(bx, "(b)")
    fig.tight_layout()
    fs.save(
        fig,
        FIG / "08_n2_dispersion_and_conversion.png",
        close=True,
        auto_legend_below=False,
    )


def main():
    FIG.mkdir(exist_ok=True)
    fig_setup()
    fig_mesh_dispersion()
    if (DATA / "summary.json").exists():
        fig_spectrum()
        fig_idler()
        fig_thg()
        fig_slopes()
        fig_convergence()
        fig_n2()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
