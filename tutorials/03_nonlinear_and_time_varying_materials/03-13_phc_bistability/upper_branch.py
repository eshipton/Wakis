# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2026.                   #
# ########################################### #

"""Study of Tutorial 3.13: what ends the upper branch in slow sweeps?

Observation (Section 9, item 3 of the tutorial, runs of 2026-12-12): in the 90 tau sweep at ``P_in ~ 9.4 P_0``,
in the ``delta = -2`` run and in the mirrored ``n_2 < 0, delta = +3`` run, ``P_out`` dips and then stays about
15 % lower; the single-mode coupled-mode theory (CMT) has no such state.

A re-analysis of the committed data before any new run showed that the cavity probe of the nonlinear stage
(``Probes.p_idx[0]``, the centre of the defect rod) sits on a node of the cavity mode (``|E| = 5e-15`` of the
maximum in ``data/linear_main.npz``): its demodulated amplitude follows ``sqrt(P_in)`` with a constant phase
through both switches. The earlier statements "the cavity probe changes smoothly, no sideband, third harmonic
falls" were therefore made on a signal blind to the cavity mode and are void. This module records the right
signals.

Hypotheses
----------
(a) another mode of the device takes part: a second cavity mode driven parametrically by the Kerr pump
    (degenerate or non-degenerate four-wave mixing), possibly a mode of the other mirror parity in ``y``
    (structure and drive are exactly symmetric in ``y``, so such a mode can only grow from round-off), or a
    resonant third-harmonic channel;
(b) the finite access waveguides (Q 15-30 Fabry-Perot resonances between the cavity and the CPML): a
    frequency-dependent external coupling;
(c) Kerr in the waveguide rods (the Kerr region reaches the first column of the waveguide walls);
(d) numerical: time step, grid, source or CPML reflections.

Derivation for (b) (before the runs): the access sections are linear. At a fixed drive frequency every linear
resonator coupled to the Kerr mode can be eliminated exactly in the steady state (its amplitude is a linear
function of the drive and of the Kerr-mode amplitude), which leaves a single Kerr mode with complex, frequency-
fixed coupling constants: the steady state is again a cubic in ``|a|^2``, with at most two stable branches. So
(b) can rescale ``P_0`` and ``delta`` by a few per cent but cannot create a third, lasting state. It can only
make transients (`two_resonator_cmt` checks this numerically).

Pre-registered runs and predictions (written 2026-12-16, before any of these runs; all at 11 cpw, delta = -3,
``n_2 > 0`` unless noted; "event" = the first drop of ``P_out`` by more than 5 % of its value within one tau,
later than 5 tau after the up-switch):

============== ============================================== ==================================================
run            set-up                                          predictions
============== ============================================== ==================================================
slow_diag      repeat of the 90 tau triangle (``slow``) with   all: event again near 85 tau (round-off seeded
               the diagnostics below                           instabilities may move by a few tau on another
                                                               machine). (a, y-odd): the y-odd energy fraction
                                                               of the cavity box grows exponentially from the
                                                               round-off floor (< 1e-20) to > 1e-2 at the event;
                                                               (b), (c), (d): it stays at the floor.
                                                               3 omega: the third-harmonic power leaving the
                                                               closed box is < 1e-3 of P_in before and after;
                                                               a 3 omega channel needs > 0.1 (15 %).
hold           ramp 0 -> 9.4 P0 in 30 tau, hold 70 tau, ramp   (a): an event during the hold with an exponential
               down in 30 tau                                  precursor of constant rate gamma; the new state
                                                               is stationary or periodic. (b), (c), (d): no
                                                               event, or one without a precursor.
hold_seed9     hold + a y-odd component 1e-9 in the source     (a, y-odd): the event moves earlier by
hold_seed5     hold + a y-odd component 1e-5 in the source     ln(seed ratio) / gamma (gamma from ``hold``);
                                                               all others: onset unchanged within 2 tau.
hold_kerrcav   hold, Kerr only in the cavity rods (|i| <= 2,   (c): no event. Others: event persists.
               no Kerr in any waveguide-wall rod)
hold_long      hold, access waveguides 6 a longer each         (b): event moves or disappears (the Fabry-Perot
               (nx_half 16)                                    resonances move). Others: event persists.
hold_dt        hold, dt / 2                                    (d): event changes. Physical (a)-(c): persists
                                                               (onset may move if seeded by round-off).
hold_cpw15     hold (50 tau), 16 cpw                           (d): event disappears. Physical: persists.
modes_odd/even linear: pulse from a pair of point sources in   lists the y-odd (and y-even) cavity modes near
               the cavity (odd or even in y), harminv at four   f_0 with their Q (inputs for (a): a partner
               off-axis probes                                  mode near omega_d or near 2 omega_d - omega_x).
============== ============================================== ==================================================

Diagnostics of every nonlinear run (``diag_stage``): the original output flux, the net flux through the input
plane (x = -5 a, between source and cavity: reflected power), the fluxes through a closed box
(x = +-5 a, y = +-4.5 a), the projection of E_z on the cavity mode (the true cavity amplitude), the y-odd
fraction of the field energy in the cavity box, E_z at the cavity antinode and its mirror point, and windowed
(one tau) DFTs at omega_d and 3 omega_d on the four box sides (the third-harmonic power leaving the box).

Batch usage (one job per run; raw output in ``data/upper_branch_runs/``, untracked)::

    bin/batch-run tut313b-<run> <worktree> tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/data/upper_branch_runs \
        --machine c3-standard-4 -- bash -c 'cd tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability && python upper_branch.py <run>'

``<run>`` is a key of `studies` or ``modes`` (both parities).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phc_sim as sim  # noqa: E402

A = sim.A_M
OUT_DIR = sim.DATA_DIR / "upper_branch_runs"  # raw (untracked); processed copies go to data/upper_branch/


# --------------------------------------------------------------------------------------------------
# Run definitions
# --------------------------------------------------------------------------------------------------
@dataclass
class Study:
    """One diagnostic run: a `phc_sim.Case`, a power protocol and an optional y-odd seed.

    Attributes
    ----------
    protocol : str
        ``"triangle"`` (0 -> ``p_max`` -> 0, ``case.ramp_tau`` per half) or ``"hold"`` (0 -> ``p_hold`` in
        ``up_tau``, hold ``hold_tau``, back to 0 in ``down_tau``).
    p_hold : float
        Held input power [P0].
    seed_odd : float
        Amplitude of a y-odd source component relative to the even profile (0: none).
    """

    case: sim.Case
    protocol: str = "hold"
    p_hold: float = 9.4
    up_tau: float = 30.0
    hold_tau: float = 70.0
    down_tau: float = 30.0
    seed_odd: float = 0.0
    extra: dict = field(default_factory=dict)


def base_case(**kw):
    from run_batch import DESIGN

    c = sim.Case(name="ub", cells_per_a=14, **DESIGN)
    return replace(c, **kw)


def studies():
    slow = base_case(name="slow_diag", ramp_tau=90.0)
    hold = base_case(name="hold")
    return {
        "slow_diag": Study(slow, protocol="triangle"),
        "hold": Study(hold),
        "hold_seed9": Study(replace(hold, name="hold_seed9"), seed_odd=1e-9),
        "hold_seed5": Study(replace(hold, name="hold_seed5"), seed_odd=1e-5),
        "hold_kerrcav": Study(replace(hold, name="hold_kerrcav", kerr_cols=2)),
        "hold_long": Study(replace(hold, name="hold_long", nx_half=16)),
        "hold_dt": Study(replace(hold, name="hold_dt", cfln=0.45)),
        "hold_cpw15": Study(replace(hold, name="hold_cpw15", cells_per_a=20), hold_tau=50.0, down_tau=0.0),
    }


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------
def odd_profile(geo):
    """y-odd companion of `phc_sim.source_profile`: ``(y / s) exp(-y^2 / 2 s^2)``, ``s = 0.3 a``, ``|y| <= a``."""
    y = geo["y"]
    s = 0.3 * A
    p = (y / s) * np.exp(-0.5 * (y / s) ** 2)
    p[np.abs(y) > A] = 0.0
    return p


def power_protocol(t, st: Study, tau, P0, t_on):
    """Input power [W/m] of `st` at times ``t`` [s] (source-plane referred, as `phc_sim.triangle_power`)."""
    if st.protocol == "triangle":
        return sim.triangle_power(t, t_on, st.case.ramp_tau * tau, st.case.p_max * P0)
    t1 = st.up_tau * tau
    t2 = t1 + st.hold_tau * tau
    t3 = t2 + st.down_tau * tau
    s = np.where(t < t1, t / t1, np.where(t < t2, 1.0, np.clip((t3 - t) / max(t3 - t2, 1e-300), 0.0, 1.0)))
    return st.p_hold * P0 * s * sim.smooth_on(t, t_on)


def protocol_duration(st: Study, tau):
    if st.protocol == "triangle":
        return 2 * st.case.ramp_tau * tau + 2 * tau
    return (st.up_tau + st.hold_tau + st.down_tau) * tau + (2 * tau if st.down_tau > 0 else 0.0)


# --------------------------------------------------------------------------------------------------
# Linear mode search with point sources (both y parities)
# --------------------------------------------------------------------------------------------------
def local_modes(case: sim.Case, parity="odd", n_tau=12.0, verbose=True):
    """Harmonic inversion of the cavity region excited by a pair of point ``J_z`` pulses at ``(x0, +-y0)``.

    ``parity="odd"``: the two sources have opposite signs (only y-odd fields are excited); ``"even"``: equal
    signs. ``x0 != 0`` so both x parities are excited. Returns the modes ``(f [c/a], Q, |amplitude|, probe)``.
    """
    from wakis.resonances import harminv

    solver, geo = sim.build(case, sim.rods(case), n2_kerr=0.0)
    x, y = geo["x"], geo["y"]
    dt = float(solver.dt)
    N = solver.Nx * solver.Ny * solver.Nz
    ix = lambda v: int(np.argmin(np.abs(x - v)))  # noqa: E731
    iy = lambda v: int(np.argmin(np.abs(y - v)))  # noqa: E731
    i0, jp, jm = ix(0.13 * A), iy(0.21 * A), iy(-0.21 * A)
    src = np.array([2 * N + i0 + solver.Nx * jp, 2 * N + i0 + solver.Nx * jm])
    sgn = np.array([1.0, -1.0 if parity == "odd" else 1.0])
    pts = [(0.07, 0.27), (0.31, 0.17), (0.5, 0.5), (-0.2, 0.4)]
    pidx = [(ix(px * A), iy(py * A)) for px, py in pts]
    vw = sim.Views(solver)
    fc = 0.5 * (case.f_lo_norm + case.f_hi_norm) * sim.C0 / A
    df = 0.5 * (case.f_hi_norm - case.f_lo_norm) * sim.C0 / A
    t_src = sim.gaussian_pulse(0.0, fc, df)[1]
    tau_guess = 2 * case.q_guess / (2 * np.pi * 0.356 * sim.C0 / A)
    n_steps = int(np.ceil((t_src + n_tau * tau_guess) / dt))
    rec = np.empty((n_steps, len(pidx)))
    t0 = time.perf_counter()
    for n in range(n_steps):
        t = (n + 0.5) * dt
        s = sim.gaussian_pulse(t, fc, df)[0] if t < t_src else 0.0
        solver.J.array[src] = s * sgn
        solver.one_step()
        ez = vw.ez()
        rec[n] = [ez[i, j] for i, j in pidx]
    n_src = int(np.ceil(t_src / dt))
    modes = []
    for p in range(rec.shape[1]):
        r = harminv(rec[n_src:, p], dt, case.f_lo_norm * sim.C0 / A, case.f_hi_norm * sim.C0 / A, t0=n_src * dt)
        for f, q, a in zip(r.frequency, r.Q, np.abs(r.amplitude)):
            modes.append((float(f * A / sim.C0), float(q), float(a), p))
    if verbose:
        good = sorted((m for m in modes if m[1] > 50), key=lambda m: m[0])
        print(f"[modes {parity} {case.name}] {len(modes)} modes, {time.perf_counter() - t0:.0f} s; Q > 50:", flush=True)
        for m in good:
            print(f"   f = {m[0]:.5f} c/a, Q = {m[1]:9.1f}, |a| = {m[2]:.2e}, probe {m[3]}", flush=True)
    return {"parity": parity, "modes": modes, "probes_over_a": pts, "src_over_a": (0.13, 0.21), "n_steps": n_steps,
            "dt_s": dt, "probe_series_dec4": rec[::4].astype(np.float32)}


# --------------------------------------------------------------------------------------------------
# Nonlinear run with diagnostics
# --------------------------------------------------------------------------------------------------
class LineDFT:
    """Hann-windowed DFT of ``E_z`` and the tangential H on one line, at a set of angular frequencies.

    E is sampled at ``(n + 1) dt`` and H at ``(n + 1/2) dt`` after step ``n`` (H is updated first). The Hann
    window keeps the leakage of the strong ``omega`` line into the ``3 omega`` bin below ~1e-9 in power.
    """

    def __init__(self, omegas, n_pts, n_win):
        self.w = np.asarray(omegas, float)
        self.E = np.zeros((self.w.size, n_pts), complex)
        self.H = np.zeros_like(self.E)
        self.n = 0
        self.n_win = n_win
        self.wsum = 0.0

    def add(self, n, dt, e, h):
        wk = np.sin(np.pi * (self.n + 0.5) / self.n_win) ** 2
        pe = wk * np.exp(-1j * self.w * (n + 1) * dt)[:, None]
        ph = wk * np.exp(-1j * self.w * (n + 0.5) * dt)[:, None]
        self.E += pe * e[None, :]
        self.H += ph * h[None, :]
        self.n += 1
        self.wsum += wk

    def flush(self):
        """Phasors (2 / sum w) sum w x(t) exp(-i omega t), then reset."""
        e, h = 2.0 * self.E / self.wsum, 2.0 * self.H / self.wsum
        self.E[:] = 0
        self.H[:] = 0
        self.n = 0
        self.wsum = 0.0
        return e, h


def diag_stage(st: Study, lin, ref, verbose=True):
    """Power protocol of `st` with the diagnostics listed in the module docstring."""
    case = st.case
    solver, geo = sim.build(case, sim.rods(case), n2_kerr=case.n2_m2_w)
    dt = float(solver.dt)
    tau = lin["tau_s"]
    f_d = lin["f0_hz"] + case.delta / tau / (2 * np.pi)
    w_d = 2 * np.pi * f_d
    P0 = lin["P0_phys_W_m"]
    C = ref["C_cav"]
    t_on = 20.0 / f_d
    n_steps = int(np.ceil(protocol_duration(st, tau) / dt))
    x, y, h = geo["x"], geo["y"], geo["h"]
    prof = sim.source_profile(geo) + st.seed_odd * odd_profile(geo)
    isrc = sim.src_index(case, geo)
    vw = sim.Views(solver, isrc, prof)
    ix = lambda v: int(np.argmin(np.abs(x - v)))  # noqa: E731
    iy = lambda v: int(np.argmin(np.abs(y - v)))  # noqa: E731
    # flux lines
    i_out, i_in = ix((case.n_barrier + 3.0) * A), ix(-(case.n_barrier + 3.0) * A)
    j_top, j_bot = iy(4.5 * A), iy(-4.5 * A)
    j_narrow = np.nonzero(np.abs(y) <= 2.5 * A)[0]
    j_wide = np.arange(j_bot, j_top + 1)
    i_wide = np.arange(i_in, i_out + 1)
    # cavity box (symmetric index sets) and the real cavity mode on it
    bx = np.nonzero(np.abs(x) <= (case.n_barrier + 2.0) * A)[0]
    by = np.nonzero(np.abs(y) <= 3.0 * A)[0]
    assert np.allclose(y[by], -y[by][::-1]), "box not mirror symmetric in y"
    assert np.all(np.diff(bx) == 1) and np.all(np.diff(by) == 1)
    sbx, sby = slice(bx[0], bx[-1] + 1), slice(by[0], by[-1] + 1)
    m = lin["_mode"]
    phi = 0.5 * np.angle(np.sum(m * m))
    mode = np.real(m * np.exp(-1j * phi))
    mode /= np.sqrt(np.sum(mode**2))
    k_max = np.unravel_index(np.argmax(np.abs(mode)), mode.shape)
    p_anti = (bx[k_max[0]], by[k_max[1]])
    p_mirr = (bx[k_max[0]], by[::-1][k_max[1]])
    p_gap = (ix(0.5 * A), iy(0.5 * A))
    p_gapm = (ix(0.5 * A), iy(-0.5 * A))
    probes_idx = [p_anti, p_mirr, p_gap, p_gapm]
    # recorders
    nper = int(round(1.0 / (f_d * dt)))
    dec = max(1, nper // 4)
    pdec = 3
    names = ["out", "in", "outW", "inW", "top", "bot"]
    flux = {k: np.empty(n_steps) for k in names}
    amode = np.empty(n_steps)
    pin = np.empty(n_steps)
    n_dec = (n_steps + dec - 1) // dec
    odd2 = np.empty(n_dec)
    tot2 = np.empty(n_dec)
    probes = np.empty(((n_steps + pdec - 1) // pdec, len(probes_idx)), np.float32)
    n_w = max(1, int(round(tau / dt)))
    omegas = [w_d, 3 * w_d]
    dfts = {"inW": LineDFT(omegas, j_wide.size, n_w), "outW": LineDFT(omegas, j_wide.size, n_w),
            "top": LineDFT(omegas, i_wide.size, n_w), "bot": LineDFT(omegas, i_wide.size, n_w)}
    win_t, win_flux = [], []
    t0 = time.perf_counter()
    for n in range(n_steps):
        t = (n + 0.5) * dt
        P = float(power_protocol(np.array(t), st, tau, P0, t_on))
        pin[n] = P
        vw.set_source(np.sqrt(P / C) * np.sin(w_d * t))
        solver.one_step()
        ez, hx, hy = vw.ez(), vw.hx(), vw.hy()
        # x-normal planes: S_x = -E_z H_y (E averaged onto the H_y position)
        e_out = 0.5 * (ez[i_out] + ez[i_out + 1])
        e_in = 0.5 * (ez[i_in] + ez[i_in + 1])
        flux["out"][n] = -float(e_out[j_narrow] @ hy[i_out, j_narrow]) * h
        flux["in"][n] = -float(e_in[j_narrow] @ hy[i_in, j_narrow]) * h
        flux["outW"][n] = -float(e_out[j_wide] @ hy[i_out, j_wide]) * h
        flux["inW"][n] = -float(e_in[j_wide] @ hy[i_in, j_wide]) * h
        # y-normal lines: S_y = E_z H_x (E averaged onto the H_x position); outward = +y on top, -y at bottom
        e_top = 0.5 * (ez[i_wide, j_top] + ez[i_wide, j_top + 1])
        e_bot = 0.5 * (ez[i_wide, j_bot] + ez[i_wide, j_bot + 1])
        flux["top"][n] = float(e_top @ hx[i_wide, j_top]) * h
        flux["bot"][n] = -float(e_bot @ hx[i_wide, j_bot]) * h
        box = ez[sbx, sby]
        amode[n] = float(np.sum(box * mode))
        if n % dec == 0:
            k = n // dec
            tot2[k] = float(np.sum(box * box))
            d = box - box[:, ::-1]
            odd2[k] = 0.25 * float(np.sum(d * d))
        if n % pdec == 0:
            probes[n // pdec] = [ez[i, j] for i, j in probes_idx]
        dfts["inW"].add(n, dt, e_in[j_wide], hy[i_in, j_wide])
        dfts["outW"].add(n, dt, e_out[j_wide], hy[i_out, j_wide])
        dfts["top"].add(n, dt, e_top, hx[i_wide, j_top])
        dfts["bot"].add(n, dt, e_bot, hx[i_wide, j_bot])
        if (n + 1) % n_w == 0:
            row = {}
            for k, d in dfts.items():
                e, hh = d.flush()
                s = 0.5 * np.real(e * np.conj(hh)).sum(axis=1) * h  # time-averaged E_z H*: per omega
                row[k] = (-s if k in ("inW", "outW") else s) * (-1.0 if k == "bot" else 1.0)
            win_t.append((n + 1 - 0.5 * n_w) * dt)
            # outward power at omega and 3 omega: right side +S_x, left side -S_x, top +S_y, bottom -S_y
            win_flux.append([row["outW"], -row["inW"], row["top"], row["bot"]])
        if verbose and n % max(1, n_steps // 20) == 0:
            print(f"  [{case.name}] step {n}/{n_steps}, {time.perf_counter() - t0:.0f} s", flush=True)
    wall = time.perf_counter() - t0
    t_s = (np.arange(n_steps) + 1) * dt
    out = {"t_s": t_s[::dec], "pin_src_W_m": pin[::dec]}
    for k, v in flux.items():
        out[f"flux_{k}_W_m"] = sim.period_average(v, nper)[::dec]
    out["pout_W_m"] = out["flux_out_W_m"]
    out["amode"] = amode[::dec]  # instantaneous projection (demodulate at f_d for the cavity amplitude)
    out["amode_full_dec1_f32"] = amode.astype(np.float32)
    out["odd2"] = odd2
    out["tot2"] = tot2
    out["probes"] = probes
    out["win_t_s"] = np.asarray(win_t)
    out["win_flux_W_m"] = np.asarray(win_flux)  # (n_win, 4 sides [out, in, top, bot], 2 omegas [w, 3w])
    meta = {
        "f_d_hz": f_d, "P0_used_W_m": P0, "t_on_s": t_on, "dt_s": dt, "n_steps": n_steps, "decimation": dec,
        "probe_decimation": pdec, "nper": nper, "window_steps": n_w, "wall_s": wall, "s_per_step": wall / n_steps,
        "probes_xy_m": [[float(x[i]), float(y[j])] for i, j in probes_idx], "seed_odd": st.seed_odd,
        "protocol": st.protocol, "p_hold": st.p_hold, "up_tau": st.up_tau, "hold_tau": st.hold_tau,
        "down_tau": st.down_tau, "box_lines_m": {"x_out": float(x[i_out]), "x_in": float(x[i_in]),
                                                 "y_top": float(y[j_top]), "y_bot": float(y[j_bot])},
    }
    return meta, out


def run_study(name, out_dir: Path = OUT_DIR, verbose=True):
    """Linear stage, reference, mode search (``modes_*``) or diagnostic nonlinear run; writes json + npz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if name.startswith("modes"):
        c = base_case(name=name, q_guess=800.0)
        res = {}
        series = {}
        for par in ("odd", "even"):
            r = local_modes(c, par)
            series[f"probe_{par}"] = r.pop("probe_series_dec4")
            res[par] = r
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1, default=sim._jsonable))
        np.savez_compressed(out_dir / f"{name}.npz", **series)
        return res
    st = studies()[name]
    case = replace(st.case, extra={**st.case.extra, "ringdown": False})
    st = replace(st, case=case)
    lin = sim.linear_stage(case, verbose)
    tau = lin["tau_s"]
    f_d = lin["f0_hz"] + case.delta / tau / (2 * np.pi)
    ref = sim.reference_stage(case, f_d, verbose)
    meta, series = diag_stage(st, lin, ref, verbose)
    res = {"study": {k: v for k, v in asdict(st).items() if k != "case"}, "case": asdict(case),
           "linear": {k: v for k, v in lin.items() if not k.startswith("_")}, "reference": ref, "nonlinear": meta,
           "wall_s": time.perf_counter() - t0}
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1, default=sim._jsonable))
    np.savez_compressed(out_dir / f"{name}.npz", **series)
    return res


# --------------------------------------------------------------------------------------------------
# Coupled-mode theory with a linear access resonator (hypothesis b)
# --------------------------------------------------------------------------------------------------
def two_resonator_steady(pin_over_p0, delta, g, delta_f, gamma_f, eta=1.0):
    """Steady states of a Kerr mode coupled to a linear Fabry-Perot mode, all at the drive frequency.

    Drive-frame CMT in units of ``tau`` (Kerr mode) and ``P_0``; ``b`` Kerr-mode amplitude (``|b|^2 = p``),
    ``c`` access-resonator amplitude::

        0 = [-i (delta + |b|^2) - 1] b - i g c + sqrt(Pin)
        0 = [-i delta_f - gamma_f] c - i g b + eta sqrt(Pin)

    ``c`` is linear: ``c = (eta sqrt(Pin) - i g b) / (gamma_f + i delta_f)``. Substituting gives
    ``[A + i B - i |b|^2] b = S`` with complex constants, so ``|S|^2 = p [(A)^2 + (B - p)^2]``-type cubic in ``p``.

    Returns
    -------
    list of arrays of ``p = |b|^2`` (one array per input power): all real non-negative roots.
    """
    out = []
    for s in np.atleast_1d(pin_over_p0):
        sq = np.sqrt(s)
        den = gamma_f + 1j * delta_f
        # [-i (delta + p) - 1] b - i g (eta sq - i g b) / den + sq = 0
        # => [-1 - g^2 / den - i (delta + p)] b = -sq (1 - i g eta / den)
        a0 = -1.0 - g * g / den - 1j * delta  # constant part of the bracket
        rhs = -sq * (1.0 - 1j * g * eta / den)
        # |a0 - i p|^2 p = |rhs|^2 ; a0 = ar + i ai: (ar^2 + (ai - p)^2) p = |rhs|^2
        ar, ai = a0.real, a0.imag
        r = np.roots([1.0, -2 * ai, ar * ar + ai * ai, -abs(rhs) ** 2])
        r = np.sort(r[np.abs(r.imag) < 1e-9 * max(1.0, abs(rhs) ** 2)].real)
        out.append(r[r >= 0])
    return out


def two_resonator_dynamics(t_over_tau, pin_over_p0, delta, g, delta_f, gamma_f, eta=1.0, n_sub=4):
    """Time-domain version of `two_resonator_steady` (RK4); returns ``|b|^2`` [P_0 tau units], ``|c|^2``."""

    def rhs(y, s):
        b, c = y
        sq = np.sqrt(max(s, 0.0))
        db = (-1j * (delta + abs(b) ** 2) - 1.0) * b - 1j * g * c + sq
        dc = (-1j * delta_f - gamma_f) * c - 1j * g * b + eta * sq
        return np.array([db, dc])

    y = np.zeros(2, complex)
    pb = np.zeros(t_over_tau.size)
    pc = np.zeros(t_over_tau.size)
    for k in range(1, t_over_tau.size):
        hh = (t_over_tau[k] - t_over_tau[k - 1]) / n_sub
        for mm in range(n_sub):
            f = mm / n_sub
            s0 = pin_over_p0[k - 1] + (pin_over_p0[k] - pin_over_p0[k - 1]) * f
            s1 = pin_over_p0[k - 1] + (pin_over_p0[k] - pin_over_p0[k - 1]) * (f + 0.5 / n_sub)
            s2 = pin_over_p0[k - 1] + (pin_over_p0[k] - pin_over_p0[k - 1]) * (f + 1.0 / n_sub)
            k1 = rhs(y, s0)
            k2 = rhs(y + 0.5 * hh * k1, s1)
            k3 = rhs(y + 0.5 * hh * k2, s1)
            k4 = rhs(y + hh * k3, s2)
            y = y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        pb[k] = abs(y[0]) ** 2
        pc[k] = abs(y[1]) ** 2
    return pb, pc


def preflight_study(name, machine=None):
    """`wakis.estimate` preflight of one study run (c3-standard-4: 16 GB host, no GPU)."""
    from wakis.estimate import estimate, preflight

    c = base_case() if name.startswith("modes") else studies()[name].case
    x, y, _ = sim.grid_nodes(c)
    est = estimate((x.size, y.size, 2), steps=1, dtype="float64", backend="cpu", cpml=True)
    machine = machine or {"ram": 16e9, "gpu": 0.0}
    preflight(est, machine)
    print(f"preflight {name}: {x.size * y.size} cells, host {est.host_bytes / 1e9:.3f} GB (limits {machine})", flush=True)
    return est


if __name__ == "__main__":
    preflight_study(sys.argv[1])
    run_study(sys.argv[1])
