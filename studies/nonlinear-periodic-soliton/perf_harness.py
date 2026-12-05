"""Per-step profile and long-run stability harness for the periodic soliton Maxwell run.

Builds the same solver as ``run_maxwell_pass_study`` (Kerr + Raman + Lorentz, periodic
2x2xNz plane-wave grid, forward sech initial state) with optional variants, then

* ``profile``: steps ``--steps`` times with timers around every stage and reports the
  per-step breakdown (curl H, curl E, periodic copy, Lorentz ADE, Raman, Kerr solve,
  nonlinear gather/scatter, monitors, remaining Python overhead), plus the probe
  record so variants can be checked for bitwise/round-off equivalence.
* ``stability``: steps ``--steps`` times with optional seeded noise in every field
  component (transverse Nyquist modes included) and records max|E| and the total
  energy every ``--every`` steps.

Variants: ``--nx`` (transverse cells, 1 or 2), ``--dxt-factor`` (transverse cell size
over dz), ``--s1d`` (vacuum 1D Courant number c dt / dz; default: the study value
0.9/sqrt(3)), ``--exonly`` (nonlinear/Lorentz group restricted to E_x edges),
``--nz`` (override cell count of the periodic box).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.constants import c

import wakis
from wakis.dispersive import Lorentz
from wakis.nonlinear import KerrMaterial

import run_periodic_soliton as rps

T = {}


def _acc(key, dt):
    T[key] = T.get(key, 0.0) + dt


def timed(fn, key):
    def w(*a, **k):
        t0 = time.perf_counter()
        r = fn(*a, **k)
        _acc(key, time.perf_counter() - t0)
        return r

    return w


def build(args):
    specs = dict(T0_s=args.T0 * 1e-15)
    p = rps.compute_derived_parameters(specs)
    dz = p["dx_m"]
    Nz = int(args.nz) if args.nz else int(p["Nz"])
    Nx = Ny = int(args.nx)
    dxt = args.dxt_factor * dz
    s1d = args.s1d if args.s1d else 0.9 / np.sqrt(3.0)
    dt = s1d * dz / c
    s3d = c * dt * np.sqrt(2.0 / dxt**2 + 1.0 / dz**2)
    L_dom = Nz * dz
    vg, T0, E0 = p["vg_m_s"], p["T0_s"], p["E0_v_m"]
    Z_med, k0, omega0 = p["Z_medium_ohm"], p["k0_rad_m"], p["omega0_rad_s"]

    if args.force:  # must-fail control: bypass the engine's von Neumann guard
        KerrMaterial.is_stable = lambda self, *a, **k: True
    pole = Lorentz(delta_eps=p["delta_eps"], omega_0=p["omega_p_rad_s"], gamma=0.0)
    mat = KerrMaterial(
        eps_inf=p["eps_inf"], chi3=p["chi3_m2_v2"], f_R=args.f_R,
        tau_1=p["tau_1_s"], tau_2=p["tau_2_s"], poles=[pole], method="newton",
    )
    grid = wakis.GridFIT3D(0.0, Nx * dxt, 0.0, Ny * dxt, 0.0, L_dom,
                           Nx + 1, Ny + 1, Nz + 1, verbose=0)
    solver = wakis.SolverFIT3D(grid, dt=dt, bc_low=["periodic"] * 3,
                               bc_high=["periodic"] * 3, bg=[p["eps_inf"], 1.0, 0.0],
                               verbose=0)
    if args.exonly:
        idx = np.arange(solver.N, dtype=int)  # E_x block only
        solver._add_nonlinear_edges(mat, idx, np.ones(idx.size))
    else:
        solver.add_nonlinear_material(mat, center=None, size=None)

    z_e = np.asarray(solver.z, dtype=float)[:Nz]
    z_h = z_e + 0.5 * dz
    k_probe = Nz // 3
    z_c = float(z_e[k_probe])

    def env(z, t):
        d = (z - z_c - vg * t + 0.5 * L_dom) % L_dom - 0.5 * L_dom
        return E0 / np.cosh(d / (vg * T0))

    ex = np.zeros(Nz + 1)
    ex[:Nz] = env(z_e, 0.0) * np.cos(k0 * (z_e - z_c))
    ex[Nz] = ex[0]
    hy = np.zeros(Nz + 1)
    hy[:Nz] = env(z_h, 0.0) / Z_med * np.cos(k0 * (z_h - z_c))
    for i in range(Nx):
        for j in range(Ny + 1):
            solver.E[i, j, :, "x"] = ex
            solver.H[i, j, :, "y"] = hy

    chi_f0 = float(np.real(pole.chi_discrete(omega0, dt)))
    g = solver._nonlinear_groups[0]
    idx = g["idx"]
    Nxn, Nyn, Nzn = Nx + 1, Ny + 1, Nz + 1
    i_idx = idx % Nxn
    k_idx = (idx // (Nxn * Nyn)) % Nzn
    k_phys = np.where(k_idx == Nz, 0, k_idx)
    act = ((idx // solver.N) == 0) & (i_idx < Nx)
    ze = z_e[k_phys]
    p0 = np.where(act, chi_f0 * env(ze, 0.0) * np.cos(k0 * (ze - z_c)), 0.0)
    pm1 = np.where(act, chi_f0 * env(ze, -dt) * np.cos(k0 * (ze - z_c) + omega0 * dt), 0.0)
    a, xi, ze_, _, _ = g["lorentz"][0]
    g["lorentz"][0] = (a, xi, ze_, p0, pm1)
    info = dict(T0_fs=args.T0, Nz=Nz, Nx=Nx, dxt_over_dz=args.dxt_factor, s1d=s1d,
                s3d_vacuum=s3d, dt_fs=dt * 1e15, exonly=bool(args.exonly),
                n_group_edges=int(idx.size), N=int(solver.N),
                steps_per_pass=int(round(L_dom / vg / dt)),
                material_is_stable_3d=bool(mat.is_stable(dt, courant=s3d)) if not args.force else None)
    return p, solver, k_probe, info


def instrumented_nonlinear(solver, newton_iters):
    """Replica of NonlinearMixin._one_step_nonlinear (newton, edge, no Debye) with timers."""
    pc = time.perf_counter

    def step():
        groups = solver._nonlinear_groups
        t0 = pc()
        E_n = [solver.E.array[g["idx"]].copy() for g in groups]
        _acc("nl_gather", pc() - t0)
        solver._one_step_nonnl()
        E = solver.E.array
        for g, En in zip(groups, E_n):
            mat, w = g["material"], g["weight"]
            t0 = pc()
            acc = (E[g["idx"]] - En) * g["eps_s"] + g["a1"] * En
            _acc("nl_gather", pc() - t0)
            t0 = pc()
            for k, (al, xi, ze, pp, po) in enumerate(g["lorentz"]):
                pn = al * pp + xi * po + ze * En
                acc = acc - w * (pn - pp)
                g["lorentz"][k] = (al, xi, ze, pn, pp)
            _acc("lorentz_ade", pc() - t0)
            t0 = pc()
            if g["raman"] is not None:
                ar, xr, zr, sc, so = g["raman"]
                sn = ar * sc + xr * so + zr * (En * En)
                g["raman"][3], g["raman"][4] = sn, sc
                s_edge = sn
            else:
                s_edge = 0.0
            _acc("raman_ade", pc() - t0)
            t0 = pc()
            ci = (1.0 - mat.f_R) * mat.chi3_eff
            cr = mat.f_R * mat.chi3_eff
            if not g["initialized"]:
                g["initialized"] = True
                g["p_nl"] = ci * (En * En) * En
            b = w * ci
            a = g["den"] + w * cr * s_edge
            rhs = acc + w * g["p_nl"]
            # _solve_cubic_kerr_edge, with an iteration counter
            e2i = En * En
            d0 = a + b * e2i
            Ev = np.where(d0 > 1e-30, rhs / d0, rhs / a)
            for it in range(mat.max_iter):
                e2 = Ev * Ev
                der = a + 3.0 * b * e2
                if np.any(der <= 0.0):
                    raise FloatingPointError("non-hyperbolic")
                dE = ((a + b * e2) * Ev - rhs) / der
                Ev = Ev - dE
                if np.max(np.abs(dE)) <= mat.tol * (np.max(np.abs(Ev)) + 1e-30):
                    break
            newton_iters.append(it + 1)
            _acc("kerr_newton", pc() - t0)
            t0 = pc()
            g["p_nl"] = (ci * (Ev * Ev) + cr * s_edge) * Ev
            E[g["idx"]] = Ev
            _acc("nl_scatter_pnl", pc() - t0)

    return step


def profile(args):
    p, solver, k_probe, info = build(args)
    # wrap stages (instance attributes shadow the class methods used in _one_step)
    solver._update_H = timed(solver._update_H, "curl_H_update")
    solver._update_E = timed(solver._update_E, "curl_E_update")
    solver._one_step_periodic = timed(solver._one_step_periodic, "_base_step")
    solver._one_step_nonnl = timed(solver._one_step_nonnl, "_periodic_wrapper")
    iters = []
    nl_step = instrumented_nonlinear(solver, iters)

    # check the replica against the engine on a copy-free basis: first run 20 engine steps on
    # a twin solver and compare (done in a separate call below)
    Nxn, Nyn = info["Nx"] + 1, info["Nx"] + 1
    probe_idx = k_probe * (Nxn * Nyn)
    n = args.steps
    probe = np.empty(n)
    spp = info["steps_per_pass"]
    stride = max(1, spp // 10)
    t_loop0 = time.perf_counter()
    for s in range(n):
        t0 = time.perf_counter()
        probe[s] = solver.E.array[probe_idx]
        _acc("monitor_probe", time.perf_counter() - t0)
        t0 = time.perf_counter()
        nl_step()
        _acc("_one_step_total", time.perf_counter() - t0)
        if (s + 1) % stride == 0:
            t0 = time.perf_counter()
            solver.nonlinear_field_energy()
            rps._compute_lorentz_pole_energy(solver)
            rps._compute_backward_fraction(solver, p["Z_medium_ohm"])
            _acc("monitor_energy_bf", time.perf_counter() - t0)
    wall = time.perf_counter() - t_loop0
    base = T.pop("_base_step")
    wrap = T.pop("_periodic_wrapper")
    tot = T.pop("_one_step_total")
    nl_parts = sum(T.get(k, 0.0) for k in ("nl_gather", "lorentz_ade", "raman_ade",
                                            "kerr_newton", "nl_scatter_pnl"))
    T["base_step_other"] = base - T["curl_H_update"] - T["curl_E_update"]
    T["periodic_copy"] = wrap - base
    T["python_overhead_rest"] = wall - sum(v for v in T.values()) + 0.0
    # python_overhead_rest = loop overhead + nl step glue not inside timed sections
    out = dict(info, steps=n, wall_s=wall, per_step_ms={k: 1e3 * v / n for k, v in T.items()},
               total_ms_per_step=1e3 * wall / n, one_step_ms=1e3 * tot / n,
               nl_sections_ms=1e3 * nl_parts / n,
               newton_iters_mean=float(np.mean(iters)), newton_iters_max=int(np.max(iters)),
               probe_tail=probe[-200:].tolist(), probe_absmax=float(np.max(np.abs(probe))),
               final_ex_line=solver.E.to_matrix("x")[0, 0, :].tolist() if args.dump else None)
    return out


def equivalence(args):
    """Run the engine's own one_step (not the replica) for --steps and dump the probe."""
    p, solver, k_probe, info = build(args)
    Nxn = info["Nx"] + 1
    probe_idx = k_probe * (Nxn * Nxn)
    probe = np.empty(args.steps)
    t0 = time.perf_counter()
    for s in range(args.steps):
        probe[s] = solver.E.array[probe_idx]
        solver.one_step()
    wall = time.perf_counter() - t0
    ex = solver.E.to_matrix("x")[0, 0, : info["Nz"]].copy()
    return dict(info, steps=args.steps, wall_s=wall, ms_per_step=1e3 * wall / args.steps,
                probe=probe.tolist(), final_ex=ex.tolist())


def stability(args):
    p, solver, k_probe, info = build(args)
    rng = np.random.default_rng(1)
    if args.noise > 0:
        E0 = p["E0_v_m"]
        for F in (solver.E, solver.H):
            a = F.array
            scale = args.noise * E0 * (1.0 if F is solver.E else 1.0 / p["Z_medium_ohm"])
            a += scale * rng.standard_normal(a.size)
        # keep periodic copies consistent: one engine step fills them
    hist = []
    u0 = None
    t0 = time.perf_counter()
    for s in range(args.steps + 1):
        if s % args.every == 0:
            u = float(solver.nonlinear_field_energy()) + rps._compute_lorentz_pole_energy(solver)
            emax = float(np.max(np.abs(solver.E.array)))
            ey = float(np.max(np.abs(solver.E.array[solver.N:])))
            exm = solver.E.to_matrix("x")
            asym = float(np.max(np.abs(exm[0, 0, :] - exm[min(1, info["Nx"] - 1), 0, :])))
            u0 = u if u0 is None else u0
            hist.append([s, u / u0, emax, ey, asym])
            if not np.isfinite(emax) or emax > 1e3 * p["E0_v_m"]:
                break
        if s < args.steps:
            solver.one_step()
    h = np.asarray(hist)
    return dict(info, steps_done=int(h[-1, 0]), steps=args.steps, wall_s=time.perf_counter() - t0,
                noise=args.noise, max_rel_energy_dev=float(np.max(np.abs(h[:, 1] - 1.0))),
                final_rel_energy=float(h[-1, 1]), max_E_over_E0=float(np.max(h[:, 2]) / p["E0_v_m"]),
                max_EyEz=float(np.max(h[:, 3])), max_transverse_asym=float(np.max(h[:, 4])),
                blew_up=bool(not np.isfinite(h[-1, 2]) or h[-1, 2] > 1e3 * p["E0_v_m"]),
                history=h.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["profile", "equivalence", "stability"])
    ap.add_argument("--T0", type=float, default=15.0)
    ap.add_argument("--nz", type=int, default=0)
    ap.add_argument("--nx", type=int, default=2)
    ap.add_argument("--dxt-factor", type=float, default=1.0)
    ap.add_argument("--s1d", type=float, default=0.0)
    ap.add_argument("--exonly", action="store_true")
    ap.add_argument("--f_R", type=float, default=0.18)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {"profile": profile, "equivalence": equivalence, "stability": stability}[args.mode](args)
    res["args"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res))
    short = {k: v for k, v in res.items() if k not in ("probe", "final_ex", "probe_tail", "history", "final_ex_line")}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
