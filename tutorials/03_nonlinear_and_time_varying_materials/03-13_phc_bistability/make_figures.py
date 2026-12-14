# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Figures of Tutorial 3.13 from ``data/`` (no simulation is run here, except the seconds-long PEC-box check)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse  # noqa: E402
import phc_sim as sim  # noqa: E402
import run_batch  # noqa: E402

FIG = HERE / "figures"
DATA = HERE / "data"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 160,
                     "axes.spines.top": False, "axes.spines.right": False})
C_UP, C_DN, C_CMT, C_ST = "#1f4e9c", "#c0392b", "#222222", "#7f7f7f"


def fig_setup(case):
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    x, y, h = sim.grid_nodes(case)
    a = sim.A_M
    pml = max(8, int(round(0.75 * case.cells_per_a))) * h
    xl, xh, yl, yh = x[0] / a, x[-1] / a, y[0] / a, y[-1] / a
    for xr, yr, r, kerr in sim.rods(case):
        if xl - 0.5 < xr / a < xh + 0.5 and yl - 0.5 < yr / a < yh + 0.5:
            ax.add_patch(Circle((xr / a, yr / a), r / a, fc="#d98c1f" if kerr else "#9a9a9a", ec="none"))
    p = pml / a
    for (x0, y0, w, hh) in [(xl, yl, p, yh - yl), (xh - p, yl, p, yh - yl), (xl, yl, xh - xl, p), (xl, yh - p, xh - xl, p)]:
        ax.add_patch(Rectangle((x0, y0), w, hh, fc="#4a7ab8", alpha=0.15, ec="none"))
    xs = -(case.nx_half - 2.0)
    ax.plot([xs, xs], [-1, 1], color="#b3001b", lw=2.5)
    ax.annotate("CW source $J_z(t)$", (xs, 1.0), (xs + 0.3, 2.3), color="#b3001b", fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#b3001b"))
    xo = case.n_barrier + 3.0
    ax.plot([xo, xo], [-2.5, 2.5], color="#1f4e9c", lw=2, ls="--")
    ax.annotate("output flux plane $P_\\mathrm{out}$", (xo, 2.5), (xo - 1.2, yh - 0.25), color="#1f4e9c", fontsize=9,
                ha="center", arrowprops=dict(arrowstyle="->", color="#1f4e9c"))
    ax.annotate(f"defect rod $r_d={case.rd_over_a:.2f}a$" if case.rd_over_a > 0 else "cavity (rod removed)", (0, 0),
                (-2.5, -yh + 1.2), fontsize=9, ha="center", arrowprops=dict(arrowstyle="->"))
    ax.annotate("line-defect waveguide", (-(case.n_barrier + 3), 0), (-(case.n_barrier + 4), yh - 0.6), fontsize=9,
                ha="center", arrowprops=dict(arrowstyle="->"))
    ax.text(xl + 0.2, yl + 0.15, "CPML (rods continue)", fontsize=8, color="#2b4f7f")
    ax.set_xlim(xl, xh)
    ax.set_ylim(yl, yh)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("$x / a$")
    ax.set_ylabel("$y / a$")
    ax.set_title(f"2D TM model: Si rods ($n={sim.N_SI}$, $r={sim.R_OVER_A}a$) in air, $a={sim.A_M * 1e9:.0f}$ nm; "
                 "orange rods carry $\\chi^{(3)}$", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "01_setup_schematic.png")
    plt.close(fig)


def fig_mesh(case):
    x, y, h = sim.grid_nodes(case)
    fl, fk = sim.cell_fill(x, y, sim.rods(case))
    a = sim.A_M
    sel_x = np.abs(0.5 * (x[1:] + x[:-1])) <= 1.6 * a
    sel_y = np.abs(0.5 * (y[1:] + y[:-1])) <= 1.1 * a
    f = (fl + fk)[np.ix_(sel_x, sel_y)]
    k = fk[np.ix_(sel_x, sel_y)]
    xs, ys = x[:-1][sel_x], y[:-1][sel_y]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    m = ax.pcolormesh(np.r_[xs, xs[-1] + h] / a, np.r_[ys, ys[-1] + h] / a, f.T, cmap="Greys", vmin=0, vmax=1,
                      edgecolors="#bbbbbb", linewidth=0.2)
    ax.contour((xs + 0.5 * h) / a, (ys + 0.5 * h) / a, k.T, levels=[0.5], colors="#d98c1f", linewidths=1.5)
    for xr, yr, r, kerr in sim.rods(case):
        if abs(xr) <= 2 * a and abs(yr) <= 1.5 * a:
            ax.add_patch(Circle((xr / a, yr / a), r / a, fc="none", ec="#b3001b", lw=0.8))
    fig.colorbar(m, ax=ax, label="Si area fill of the cell (octant averaging input)")
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("$x / a$")
    ax.set_ylabel("$y / a$")
    ax.set_title(f"Mesh near the cavity: {case.cells_per_a} cells per $a$ (red: exact rod outlines; "
                 "orange: $\\chi^{{(3)}}$ rods)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "02_mesh.png")
    plt.close(fig)


def _steady_curve(delta, pmax_in, sign=1.0):
    """Steady S-curve P_out / P0 vs P_in / P0 (all branches) for kappa sign ``sign``."""
    d = delta if sign > 0 else -delta
    p = np.linspace(0, 1.2 * pmax_in, 4000)
    pin = p * (1 + (d + p) ** 2)
    m = pin <= pmax_in
    return pin[m], p[m]


def fig_mode(lin_npz, summary):
    r = np.load(lin_npz)
    mode = np.asarray(r["mode_abs"], float)
    x0, x1, y0, y1 = (v / sim.A_M for v in r["mode_box"])
    s = summary["main"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    im = ax[0].imshow((mode / mode.max()).T ** 2, origin="lower", extent=(x0, x1, y0, y1), cmap="magma", aspect="equal")
    case = run_batch.cases()["main"]
    for xr, yr, rr, kerr in sim.rods(case):
        if x0 <= xr / sim.A_M <= x1 and y0 <= yr / sim.A_M <= y1:
            ax[0].add_patch(Circle((xr / sim.A_M, yr / sim.A_M), rr / sim.A_M, fc="none",
                                   ec="#7fd1ff" if kerr else "#bbbbbb", lw=0.7))
    fig.colorbar(im, ax=ax[0], label="$|\\tilde E_z|^2$ (normalised)")
    ax[0].grid(False)
    ax[0].set_xlabel("$x / a$")
    ax[0].set_ylabel("$y / a$")
    ax[0].set_title(f"Cavity mode (DFT of the ring-down), cpw {s['cpw_si']:.0f}", fontsize=10)
    pr = np.asarray(r["probe"], float)
    dt = float(r["dt_probe"])
    t = np.arange(pr.size) * dt
    env = np.abs(__import__("scipy.signal", fromlist=["hilbert"]).hilbert(pr))
    tau = s["tau_s"]
    ax[1].semilogy(t * 1e12, env / env.max(), color=C_UP, lw=0.8, label="FIT cavity probe envelope")
    i0 = int(0.5 * pr.size)
    ax[1].semilogy(t * 1e12, env[i0] / env.max() * np.exp(-(t - t[i0]) / tau), "--", color=C_CMT,
                   label=f"$e^{{-t/\\tau}}$, $Q = {s['Q']:.0f}$ (harmonic inversion)")
    ax[1].set_ylim(1e-4, 1.5)
    ax[1].set_xlabel("time [ps]")
    ax[1].set_ylabel("normalised envelope")
    ax[1].legend(fontsize=8, loc="lower left")
    ax[1].set_title(f"Ring-down: $f_0 = {s['f0_norm']:.4f}\\,c/a$", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "03_cavity_mode.png")
    plt.close(fig)


def fig_kappa(summary):
    s = summary["main"]
    z = np.load(DATA / "runs" / "main_ringdown.npz")
    U, w = z["U"], z["w_inst"]
    kp = s["kappa_pred"]
    w0 = s["ringdown"]["omega0_fit_over_lin"] * 2 * np.pi * s["f0_hz"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    tau = s["tau_s"]
    m = (U > 0.05 * U.max()) & (U < 0.9 * U.max())  # the regression window of fit_kappa (no Hilbert edges)
    U, w = U[m], w[m]
    ax[0].plot(U / (s["P0_pred_W_m"] * tau), (w - w0) * tau, ".", ms=2, color=C_UP, label="FIT ring-down")
    uu = np.linspace(0, U.max(), 50)
    ax[0].plot(uu / (s["P0_pred_W_m"] * tau), -kp * uu * tau, "-", color=C_CMT,
               label="perturbation theory, $-\\kappa U$ (no fit)")
    ax[0].plot(uu / (s["P0_pred_W_m"] * tau), -kp * uu * tau * 0.5 / 0.375, ":", color=C_DN,
               label="mutation: factor 1/2 (no 3/4)")
    ax[0].set_xlabel("stored energy $U / (P_0\\tau)$")
    ax[0].set_ylabel("$(\\omega_\\mathrm{inst} - \\omega_0)\\,\\tau$")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Kerr shift of the photonic-crystal cavity", fontsize=10)
    names = [n for n in ("cpw10", "cpw15", "main", "dt_half") if n in summary and summary[n].get("ringdown")]
    ax[1].bar(range(len(names)), [summary[n]["ringdown"]["kappa_over_pred"] for n in names], color=C_UP)
    ax[1].axhline(1.0, color=C_CMT, lw=1)
    ax[1].set_xticks(range(len(names)), [f"{n}\ncpw {summary[n]['cpw_si']:.0f}" for n in names], fontsize=8)
    ax[1].set_ylabel("$\\kappa_\\mathrm{FIT} / \\kappa_\\mathrm{pred}$")
    ax[1].set_ylim(0.8, 1.2)
    ax[1].set_title("Ring-down slope over mode-volume prediction", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "04_kerr_coefficient.png")
    plt.close(fig)


def _loop_axes(ax, name, summary, title=None, legend=True):
    s = summary[name]
    ser = np.load(DATA / "series" / f"{name}.npz")
    P0 = s["P0_ref_W_m"]
    t, pin, pout, cmt = ser["t"], ser["pin"] / P0, ser["pout"] / P0, ser["cmt_run"] / P0
    up = t < s["t_ramp_s"]
    ax.plot(pin[up], pout[up], color=C_UP, lw=1.6, label="FIT, power up")
    ax.plot(pin[~up], pout[~up], color=C_DN, lw=1.6, label="FIT, power down")
    ax.plot(pin, cmt, "--", color=C_CMT, lw=1.0, label="time-domain CMT, run's own $n_2$ (no fit)")
    sign = np.sign(s["n2_m2_w"]) if s["n2_m2_w"] else 0.0
    if sign:
        a, b = _steady_curve(s["delta"], pin.max(), sign)
        ax.plot(a, b, color=C_ST, lw=1.0, alpha=0.8, label="steady S-curve")
    else:
        ax.plot([0, pin.max()], [0, pin.max() * s["T_lorentz"]], color=C_ST, lw=1.0, label="linear, $1/(1+\\delta^2)$")
    ax.set_xlabel("$P_\\mathrm{in} / P_0$")
    ax.set_ylabel("$P_\\mathrm{out} / P_0$")
    ax.set_title(title or name, fontsize=10)
    if legend:
        ax.legend(fontsize=7, loc="upper left")


def fig_hysteresis(summary):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    s = summary["main"]
    _loop_axes(ax[0], "main", summary, f"Hysteresis loop, $\\delta = {s['delta']:.0f}$, cpw {s['cpw_si']:.0f}")
    th = s["steady_thresholds"]
    for k, c in (("P_in_up", C_UP), ("P_in_down", C_DN)):
        ax[0].axvline(th[k], color=c, ls=":", lw=0.8)
    ser = np.load(DATA / "series" / "main.npz")
    P0 = s["P0_ref_W_m"]
    tau = s["tau_s"]
    ax[1].plot(ser["t"] / tau, ser["pin"] / P0, color=C_ST, lw=1, label="$P_\\mathrm{in}$ (cavity plane)")
    ax[1].plot(ser["t"] / tau, ser["pout"] / P0, color=C_UP, lw=1.5, label="$P_\\mathrm{out}$, FIT")
    ax[1].plot(ser["t"] / tau, ser["cmt_pred"] / P0, "--", color=C_CMT, lw=1, label="$P_\\mathrm{out}$, CMT (no fit)")
    ax[1].set_xlabel("time $t / \\tau$")
    ax[1].set_ylabel("power / $P_0$")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Triangular power sweep: switching up and down", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "05_hysteresis_loop.png")
    plt.close(fig)


def fig_mutations(summary):
    names = [("delta_m1", "$\\delta=-1$ (below $\\sqrt{3}$): no loop"), ("delta_m2", "$\\delta=-2$: narrow loop"),
             ("mut_chi3_zero", "mutation $\\chi^{(3)}=0$: Lorentzian"),
             ("mut_n2_sign", "mutation $n_2<0$, $\\delta=-3$: no loop"),
             ("mut_n2_sign_blue", "$n_2<0$, $\\delta=+3$: mirrored loop")]
    names = [(n, t) for n, t in names if n in summary]
    fig, axs = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.4))
    for ax, (n, t) in zip(np.atleast_1d(axs), names):
        _loop_axes(ax, n, summary, t, legend=(n == names[0][0]))
    fig.tight_layout()
    fig.savefig(FIG / "06_detuning_and_mutations.png")
    plt.close(fig)


def fig_convergence(summary):
    names = [n for n in ("cpw10", "cpw15", "main") if n in summary]
    cpw = [summary[n]["cpw_si"] for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax[0].plot(cpw, [summary[n]["P0_fit_over_pred"] for n in names], "o-", color=C_UP, label="$P_0$ fitted to the FIT loop")
    ax[0].plot(cpw, [1 / summary[n]["ringdown"]["kappa_over_pred"] for n in names], "s--", color=C_DN,
               label="$1/\\kappa$ from the FIT ring-down")
    if "dt_half" in summary:
        ax[0].plot([summary["dt_half"]["cpw_si"]], [summary["dt_half"]["P0_fit_over_pred"]], "^", color="k",
                   label="cpw 10, $\\Delta t / 2$")
    ax[0].axhline(1, color=C_ST, lw=1)
    ax[0].set_xlabel("cells per wavelength in Si")
    ax[0].set_ylabel("FIT / mode-volume prediction")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Kerr power scale: FIT vs CMT prediction", fontsize=10)
    ax[1].plot(cpw, [summary[n]["f0_norm"] for n in names], "o-", color=C_UP)
    ax[1].set_xlabel("cells per wavelength in Si")
    ax[1].set_ylabel("$f_0$ [$c/a$]", color=C_UP)
    a2 = ax[1].twinx()
    a2.plot(cpw, [summary[n]["Q"] for n in names], "s--", color=C_DN)
    a2.set_ylabel("loaded $Q$", color=C_DN)
    ax[1].set_title("Grid's own resonance and $Q$ (why CMT uses FIT parameters)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "07_convergence.png")
    plt.close(fig)


def fig_slow(summary):
    """30 tau vs 90 tau sweeps (cpw 10): rate law of the up-switch and the upper-branch instability."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    r = summary["cpw10"]["P0_fit_over_pred"]
    for a, n, lab in ((ax[0], "cpw10", "30 $\\tau$ per half"), (ax[1], "slow", "90 $\\tau$ per half")):
        s = summary[n]
        z = np.load(DATA / "series" / f"{n}.npz")
        P0 = s["P0_ref_W_m"] * r  # P0 fitted to the 30-tau run of the same grid
        tau = s["tau_s"]
        a.plot(z["t"] / tau, z["pin"] / P0, color=C_ST, lw=1, label="$P_\\mathrm{in}$")
        a.plot(z["t"] / tau, z["pout"] / P0, color=C_UP, lw=1.4, label="$P_\\mathrm{out}$, FIT")
        cm = sim.cmt_dynamics(z["t"].astype(float), z["pin"].astype(float), tau, s["delta"], P0)
        a.plot(z["t"] / tau, cm / P0, "--", color=C_CMT, lw=1, label="CMT with the fitted $P_0$")
        a.set_xlabel("time $t / \\tau$")
        a.set_ylabel("power / $P_0$")
        a.set_title(f"cpw {s['cpw_si']:.0f}, $\\delta = {s['delta']:.0f}$, {lab}", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[1].annotate("upper-branch instability\n(not in single-mode CMT)", (85, 2.4), (100, 6.5), fontsize=8,
                   arrowprops=dict(arrowstyle="->"))
    fig.tight_layout()
    fig.savefig(FIG / "08_slow_sweep.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    case = run_batch.cases()["main"]
    fig_setup(case)
    fig_mesh(case)
    sp = DATA / "summary.json"
    if not sp.exists():
        return
    summary = json.loads(sp.read_text())
    if (DATA / "linear_main.npz").exists() and "main" in summary:
        fig_mode(DATA / "linear_main.npz", summary)
    if "main" in summary:
        fig_kappa(summary)
        fig_hysteresis(summary)
        fig_convergence(summary)
    fig_mutations(summary)
    if "slow" in summary and "cpw10" in summary:
        fig_slow(summary)


if __name__ == "__main__":
    main()
