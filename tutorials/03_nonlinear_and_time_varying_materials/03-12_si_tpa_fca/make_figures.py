# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Figures of Tutorial 3.12 from ``data/summary.json`` and ``data/runs/`` (no simulation; seconds)."""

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
import tpa_sim as sim  # noqa: E402
from wakis import figstyle as fs  # noqa: E402

FIG = HERE / "figures"
DATA = sim.DATA_DIR
GW_CM2 = 1e13  # W/m^2 per GW/cm^2


def load():
    return json.loads((DATA / "summary.json").read_text())


def env(name):
    with np.load(DATA / "runs" / f"{name}_env.npz") as z:
        return {k: z[k] for k in z.files}


def run(name):
    return sim.load_run(DATA / "runs" / name)


def fig_setup(S):
    """Labelled schematic: 1D silicon column, launched pulse, two probes, the four mechanisms."""
    fig, ax = fs.new_figure(7.0, 3.3)
    ax.set_xlim(-2, 100)
    ax.set_ylim(-1.9, 2.6)
    ax.axis("off")
    ax.add_patch(Rectangle((0, -0.5), 96, 1.0, facecolor="#d9d9d9", edgecolor="#1a1a1a", lw=1.0))
    ax.text(48, -0.85, r"bulk crystalline Si (Sellmeier poles), $n_0=3.478$, periodic $1\times1\times N_z$ FIT column ($E_x$, $H_y$)",
            ha="center", va="top", fontsize=9.5)
    z = np.linspace(2, 26, 400)
    zc, w = 13, 3.2
    ax.plot(z, 0.42 * np.exp(-0.5 * ((z - zc) / w) ** 2) * np.cos(2.2 * (z - zc)), color="#0072B2", lw=1.2,
            marker="none", ls="-")
    ax.annotate("", xy=(30, 0.0), xytext=(24, 0.0), arrowprops=dict(arrowstyle="->", lw=1.4))
    ax.text(0, 1.25, r"launch: Gaussian pulse, $T_0=50$ fs, $\lambda=1550$ nm", ha="left", fontsize=9.5)
    p1, p2 = 13 + 20 * 1.0, 13 + 60 * 1.0
    for p, lab in ((p1, "probe 1"), (p2, "probe 2")):
        ax.plot([p, p], [-0.5, 0.5], color="#D55E00", lw=2.0, marker="none", ls="-")
        ax.text(p, 0.62, lab, color="#D55E00", ha="center", fontsize=9.5)
    ax.add_patch(FancyArrowPatch((p1, -1.25), (p2, -1.25), arrowstyle="<->", mutation_scale=10, lw=1.0))
    ax.text(0.5 * (p1 + p2), -1.35, r"$\Delta L = 40\ \mu$m: FIT vs coupled-amplitude reference", ha="center",
            va="top", fontsize=9.5)
    txt = (r"TPA: $J=\kappa E^3$, $\kappa=\frac{2}{3}\beta(\varepsilon_0 c n_0)^2$, $\beta=0.5$ cm/GW" "\n"
           r"carriers: $\dot N = p_\mathrm{TPA}/(2\hbar\omega) - N/\tau_c$" "\n"
           r"FCA: $\sigma=\Delta\alpha(N)\,c\varepsilon_0 n_0$;  FCD: $\Delta\varepsilon=(n_0+\Delta n(N))^2-n_0^2$" "\n"
           r"Kerr: $n_2 = 2.3\times10^{-18}$ m$^2$/W (real $\chi^{(3)}$)")
    ax.text(62, 2.5, txt, ha="left", va="top", fontsize=9.0, linespacing=1.5)
    fs.save(fig, FIG / "01_setup_schematic.png", close=True, auto_legend_below=False)


def fig_mesh(S):
    """(a) grid sampling of the carrier at 20 cells per wavelength; (b) strip waveguide TE0 |E|^2 and core outline."""
    fig, axs = fs.new_figure(7.0, 3.0, ncols=2)
    cpw = 20
    dz = sim.WAVELENGTH_M / (sim.N_SI * cpw)
    z = np.arange(0, 2 * cpw + 1) * dz
    zf = np.linspace(0, z[-1], 800)
    k = 2 * np.pi * sim.N_SI / sim.WAVELENGTH_M
    axs[0].plot(zf * 1e9, np.cos(k * zf), color="#0072B2", lw=1.2, label=r"continuous $\cos(kz)$")
    axs[0].plot(z * 1e9, np.cos(k * z), "o", color="#D55E00", ms=3.5, label=r"$E_x$ edge samples")
    axs[0].set_xlabel("z (nm)")
    axs[0].set_ylabel(r"$E_x$ (norm.)")
    axs[0].set_title(rf"1D grid: {cpw} cells per $\lambda/n_\mathrm{{Si}}$, $\Delta z$ = {dz * 1e9:.1f} nm")
    fs.place_legend_below(axs[0], ncol=2)
    d = S["device"]["mode_map"]
    x, y, e2 = np.array(d["x_m"]) * 1e6, np.array(d["y_m"]) * 1e6, np.array(d["e2_norm"])
    im = axs[1].pcolormesh(x, y, e2.T, cmap="inferno", shading="auto")
    w, h = S["device"]["core_w_m"] * 1e6, S["device"]["core_h_m"] * 1e6
    axs[1].add_patch(Rectangle((-w / 2, -h / 2), w, h, fill=False, edgecolor="white", lw=1.2))
    axs[1].text(0, h / 2 + 0.05, "Si core 450 x 220 nm", color="white", ha="center", va="bottom", fontsize=9)
    axs[1].text(-0.95, -0.75, r"SiO$_2$", color="white", fontsize=9)
    m = S["device"]["modes"][-1]
    axs[1].set_title(rf"TE0 $|E_t|^2$ ($n_\mathrm{{eff}}$ = {m['neff']:.3f})", loc="left")
    axs[1].text(0.98, -0.75, f"staircase mesh {m['h_m'] * 1e9:.0f} nm", color="white", ha="right", fontsize=9)
    axs[1].set_xlabel(r"x ($\mu$m)")
    axs[1].set_ylabel(r"y ($\mu$m)")
    axs[1].set_aspect("equal")
    fig.colorbar(im, ax=axs[1], label=r"$|E_t|^2$ (norm.)")
    fs.save(fig, FIG / "02_grid_and_mode_mesh.png", close=True, auto_legend_below=False)


def fig_inverse_law(S):
    """1/T_peak vs I_1 for pure TPA (slope beta dL) and fluence transmission vs closed form."""
    A = S["analyses"]
    I_sw = S["constants"]["i_sweep_w_m2"]
    names = [f"tpa_I{I:.1e}" for I in I_sw]
    I1 = np.array([A[n]["peak_I1_w_m2"] for n in names])
    I2 = np.array([A[n]["peak_I2_w_m2"] for n in names])
    dL = A[names[0]]["delta_L_m"]
    fig, axs = fs.new_figure(7.0, 3.0, ncols=2)
    x = np.linspace(0, I1.max() * 1.05, 50)
    axs[0].plot(I1 / GW_CM2, I1 / I2, **fs.series_style(0, with_line=False), label="FIT (peak)")
    axs[0].plot(x / GW_CM2, 1 + sim.BETA_TPA_M_W * dL * x, **fs.series_style(1, with_marker=False),
                label=r"$1 + \beta\,\Delta L\, I_1$")
    slope = np.polyfit(I1, I1 / I2, 1)[0] / dL
    axs[0].set_xlabel(r"peak intensity at probe 1 $I_1$ (GW/cm$^2$)")
    axs[0].set_ylabel(r"$I_1/I_2$ (peak)")
    axs[0].set_title(rf"fit: $\beta$ = {slope * 1e11:.3f} cm/GW (input 0.500)")
    fs.place_legend_below(axs[0], ncol=2)
    Tf = np.array([A[n]["fluence_T_fit"] for n in names])
    Tc = np.array([A[n]["fluence_T_closed"] for n in names])
    axs[1].plot(I1 / GW_CM2, Tf, **fs.series_style(0, with_line=False), label="FIT")
    axs[1].plot(I1 / GW_CM2, Tc, **fs.series_style(1), label=r"closed form per time slice")
    axs[1].set_xlabel(r"$I_1$ (GW/cm$^2$)")
    axs[1].set_ylabel("fluence transmission probe 1 → 2")
    fs.place_legend_below(axs[1], ncol=2)
    fs.save(fig, FIG / "03_tpa_inverse_intensity_law.png", close=True, auto_legend_below=False)
    return slope


def fig_fc_pulse(S):
    """Pulse at probe 2 with free carriers (FIT vs reference vs TPA+Kerr only) and N(t) at probe 2."""
    fc = run("fc_I2.0e+15")
    e_fc, e_tk = env("fc_I2.0e+15"), env("tpa_kerr")
    t = (fc["t_s"] - fc["t_s"][np.argmax(sim.intensity(e_fc["a1"]))]) * 1e15
    fig, axs = fs.new_figure(7.0, 3.0, ncols=2)
    axs[0].plot(t, sim.intensity(e_fc["a1"]) / GW_CM2, color="#999999", lw=1.2, label="probe 1")
    axs[0].plot(t, sim.intensity(e_tk["a2"]) / GW_CM2, **fs.series_style(2, with_marker=False),
                label="probe 2, TPA+Kerr (no carriers)")
    axs[0].plot(t, sim.intensity(e_fc["a2"]) / GW_CM2, **fs.series_style(0, with_marker=False), label="probe 2, FIT")
    axs[0].plot(t, sim.intensity(e_fc["a_ref"]) / GW_CM2, color="k", ls=":", lw=1.6, label="probe 2, reference")
    axs[0].set_xlim(-200, 700)
    axs[0].set_xlabel("t (fs, from the probe-1 peak)")
    axs[0].set_ylabel(r"$I$ (GW/cm$^2$)")
    fs.place_legend_below(axs[0], ncol=2)
    t50 = run("fc_tau50fs")
    N_ref = sim.carrier_density(sim.intensity(env("fc_tau50fs")["a2"]), float(t50["t_s"][1] - t50["t_s"][0]),
                                tau_c=S["constants"]["tau_short_s"])
    N_ref_long = sim.carrier_density(sim.intensity(e_fc["a2"]), float(fc["t_s"][1] - fc["t_s"][0]))
    axs[1].plot(t, fc["carrier_density2_m3"] * 1e-6, **fs.series_style(0, with_marker=False),
                label=r"FIT, $\tau_c$ = 1 ns")
    axs[1].plot(t, N_ref_long * 1e-6, color="k", ls=":", lw=1.6, label="rate equation")
    axs[1].plot(t, t50["carrier_density2_m3"] * 1e-6, **fs.series_style(1, with_marker=False),
                label=r"FIT, $\tau_c$ = 50 fs")
    axs[1].plot(t, N_ref * 1e-6, color="k", ls=":", lw=1.6)
    axs[1].set_xlim(-200, 700)
    axs[1].set_xlabel("t (fs)")
    axs[1].set_ylabel(r"$N$ at probe 2 (cm$^{-3}$)")
    fs.place_legend_below(axs[1], ncol=2)
    fs.save(fig, FIG / "04_free_carrier_pulse_and_density.png", close=True, auto_legend_below=False)


def _spec(a, dt):
    n = 2**16
    A = np.fft.fftshift(np.abs(np.fft.fft(a, n)) ** 2)
    f = np.fft.fftshift(np.fft.fftfreq(n, dt))
    return f, A


def fig_spectra(S):
    """Spectra at probe 2: Kerr only, TPA+Kerr, with free carriers (blue shift), and the Delta n sign mutation."""
    fig, ax = fs.new_figure(7.0, 3.2)
    dt = float(run("kerr_only")["t_s"][1] - run("kerr_only")["t_s"][0])
    f1, A1 = _spec(env("fc_I2.0e+15")["a1"], dt)
    lam = sim.C0 / np.where(f1 > 0, f1, np.nan) * 1e9
    m = (lam > 1480) & (lam < 1640)
    norm = A1[m].max()
    ax.plot(lam[m], A1[m] / norm, color="#999999", lw=1.2, label="probe 1")
    for i, (nm, lab) in enumerate((("kerr_only", "Kerr only"), ("tpa_kerr", "TPA + Kerr"),
                                   ("fc_I2.0e+15", "TPA + Kerr + carriers"), ("mut_dn_sign", r"mutation: $+\Delta n$"))):
        e = env(nm)
        _, A2 = _spec(e["a2"], dt)
        _, Ar = _spec(e["a_ref"], dt)
        ax.plot(lam[m], A2[m] / norm, **fs.series_style(i, with_marker=False), label=f"FIT: {lab}")
        if nm != "mut_dn_sign":
            ax.plot(lam[m], Ar[m] / norm, color="k", ls=":", lw=1.0)
    ax.plot([], [], color="k", ls=":", lw=1.0, label="reference")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("spectral density (norm.)")
    fs.spectrum_grid(ax)
    fs.place_legend_below(ax, ncol=3)
    fs.save(fig, FIG / "05_spectra_blue_shift.png", close=True, auto_legend_below=False)


def fig_convergence(S):
    """(a) TPA-only fluence transmission vs the continuum closed form: second order; (b) FIT vs the spectral
    reference (which shares the grid's linear dispersion): flat floors, i.e. the nonlinear update error is below them."""
    A = S["analyses"]
    cpws = np.array(S["constants"]["cpw_conv"], float)

    def nm(tag, c):
        return f"{tag}_cpw{int(c)}" if c != 20 else f"{tag}_I2.0e+15"

    fig, axs = fs.new_figure(7.0, 3.2, ncols=2)
    e_closed = np.array([abs(A[nm("tpa", c)]["fluence_T_fit"] / A[nm("tpa", c)]["fluence_T_closed"] - 1) for c in cpws])
    axs[0].loglog(cpws, e_closed, **fs.series_style(0), label="FIT, TPA only")
    axs[0].loglog(cpws, e_closed[0] * (cpws / cpws[0]) ** -2, color="#777777", ls="--", lw=1.0, label=r"$\propto N_\lambda^{-2}$")
    p_closed = float(-np.polyfit(np.log(cpws), np.log(e_closed), 1)[0])
    axs[0].set_xlabel(r"cells per wavelength in Si $N_\lambda$")
    axs[0].set_ylabel(r"$|T_\mathrm{FIT}/T_\mathrm{closed}-1|$")
    axs[0].set_title(f"vs continuum closed form: order {p_closed:.2f}")
    fs.place_legend_below(axs[0], ncol=2)
    floors = {}
    for i, (tag, lab) in enumerate((("tpa", "TPA only"), ("fc", "TPA + Kerr + carriers"))):
        err = np.array([A[nm(tag, c)]["intensity_rel_l2"] for c in cpws])
        floors[tag] = err.tolist()
        axs[1].loglog(cpws, err, **fs.series_style(i), label=lab)
    axs[1].set_xlabel(r"$N_\lambda$")
    axs[1].set_ylabel(r"$\|I_\mathrm{FIT}-I_\mathrm{ref}\|_2/\|I_\mathrm{ref}\|_2$")
    axs[1].set_title("vs spectral reference (same grid dispersion)")
    fs.place_legend_below(axs[1], ncol=2)
    fs.save(fig, FIG / "06_convergence.png", close=True, auto_legend_below=False)
    return {"order_vs_closed_form": p_closed, "closed_form_err": e_closed.tolist(), "ref_floors": floors}


def fig_mutations(S):
    """Error against the physical reference for the physical run and each mutated material."""
    A = S["analyses"]
    rows = [("fc_I2.0e+15", "physical"), ("mut_beta0", r"$\beta=0$"), ("mut_tau0", r"$\tau_c=0$ (no carriers)"),
            ("mut_hw_x0.5", r"$\hbar\omega/2$"), ("mut_dn_sign", r"sign of $\Delta n$")]
    fig, ax = fs.new_figure(6.0, 3.0)
    v = [A[n]["envelope_rel_l2"] for n, _ in rows]
    ax.bar(range(len(rows)), v, color=["#009E73"] + ["#D55E00"] * (len(rows) - 1))
    ax.set_yscale("log")
    ax.set_xticks(range(len(rows)), [r for _, r in rows])
    ax.set_ylabel(r"$\|a_\mathrm{FIT}-a_\mathrm{ref}\|_2/\|a_\mathrm{ref}\|_2$")
    ax.set_title("probe-2 envelope error vs the physical reference (20 cells/λ)")
    for i, val in enumerate(v):
        ax.text(i, val * 1.15, f"{val:.2g}", ha="center", fontsize=9)
    fs.save(fig, FIG / "07_mutations.png", close=True, auto_legend_below=False)


def fig_device(S):
    """CW output vs input power of a 1 cm wire: TPA only (closed form) and TPA + free carriers."""
    D = S["device"]
    p_in = np.array(D["p_in_w"])
    fig, ax = fs.new_figure(4.8, 3.4)
    ax.loglog(p_in, p_in, color="#999999", lw=1.0, label="lossless")
    ax.loglog(p_in, D["p_out_tpa_w"], **fs.series_style(0, markevery=3), label="TPA only")
    ax.loglog(p_in, D["p_out_tpa_closed_w"], color="k", ls=":", lw=1.4, label=r"$P/(1+\beta L P/A_\mathrm{TPA})$")
    ax.loglog(p_in, D["p_out_tpa_fca_w"], **fs.series_style(1, markevery=3), label=r"TPA + FCA, $\tau_c$ = 1 ns")
    a = D["modes"][-1]["a_tpa_m2"]
    ax.set_title(rf"1 cm Si wire, $A_\mathrm{{TPA}}$ = {a * 1e12:.3f} $\mu$m$^2$ (FIT mode)")
    ax.set_xlabel("input power (W)")
    ax.set_ylabel("output power (W)")
    fs.place_legend_below(ax, ncol=2)
    fs.save(fig, FIG / "08_device_cw_transmission.png", close=True, auto_legend_below=False)


def main():
    S = load()
    fig_setup(S)
    fig_mesh(S)
    slope = fig_inverse_law(S)
    fig_fc_pulse(S)
    fig_spectra(S)
    conv = fig_convergence(S)
    fig_mutations(S)
    fig_device(S)
    derived = {"beta_fit_from_peaks_m_w": slope, "convergence": conv}
    (DATA / "figure_numbers.json").write_text(json.dumps(derived, indent=1) + "\n")
    print(json.dumps(derived, indent=1))


if __name__ == "__main__":
    main()
