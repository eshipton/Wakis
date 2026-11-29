# copyright ################################# #
# This file is part of the wakis Package.     #
# Copyright (c) CERN, 2024.                   #
# ########################################### #

"""
Mutation verification suite (MA1-MA6) for `wakis.ringdown` and
`tests/test_130_ringdown_extrapolation.py`.

Applies each mutation as an in-process monkeypatch, runs its target tests via
`pytest.main([..., "-q", "-p", "no:cacheprovider"])`, prints
`mutation | targets | predicted | observed`, and exits with code 1 if any
target test fails to catch a mutation.
"""

import contextlib
import io
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tests.test_130_ringdown_extrapolation as test_mod
import wakis.ringdown as rd

TEST_FILE = os.path.join(ROOT, "tests", "test_130_ringdown_extrapolation.py")


def _fit_ringdown_mutated(
    signal,
    t_first_s,
    dt_s,
    fmax_hz,
    split=(0.5, 0.25, 0.25),
    rconds=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10),
    max_fit_samples=600,
    pencil=0.4,
    parsimony=2.0,
    alias_margin=2.0,
    *,
    mode,
):
    """Variant of `fit_ringdown` used only as a monkeypatch in MA3, MA4, MA6."""
    x = np.asarray(signal, dtype=float).ravel()
    t_first_s = float(t_first_s)
    dt_s = float(dt_s)
    fmax_hz = float(fmax_hz)
    D = rd.decimation_factor(dt_s, fmax_hz, alias_margin=alias_margin)
    L = x.size
    n_heldout = int(np.floor(split[2] * L))
    n_select = int(np.floor(split[1] * L))
    n_fit_raw = L - n_select - n_heldout
    n_fit = min(n_fit_raw, int(max_fit_samples) * D)
    fit_start = n_fit_raw - n_fit

    x_fit = x[fit_start:n_fit_raw]
    x_select = x[n_fit_raw : n_fit_raw + n_select]
    x_heldout = x[n_fit_raw + n_select :]
    t_ref_s = t_first_s + fit_start * dt_s
    x_fit_dec = x_fit[::D]

    dt_fit = np.arange(n_fit, dtype=float) * dt_s
    dt_select = np.arange(n_fit, n_fit + n_select, dtype=float) * dt_s
    dt_heldout = (
        np.arange(n_fit + n_select, n_fit + n_select + n_heldout, dtype=float) * dt_s
    )

    seen_orders = set()
    candidates = []
    fitted_models = []
    dt_dec = D * dt_s
    # MA4: forget to scale dt by D when converting log(u) to frequency F
    dt_for_log = dt_s if mode == "MA4" else dt_dec

    for rc in rconds:
        with np.errstate(all="ignore"):
            u = rd._matrix_pencil(x_fit_dec, dt_dec, float(rc), pencil)[0]
            F = np.log(u.astype(complex)) / (2j * np.pi * dt_for_log)
        keep = np.isfinite(F) & (F.imag > 0.0) & (np.abs(u) < 1.0)
        if mode == "MA6":
            # MA6: drop negative-frequency conjugate partners (keep Re F > 0 only)
            keep = keep & (F.real > 0.0)
        F = F[keep]
        n_poles = int(F.size)
        if n_poles == 0 or n_poles in seen_orders:
            continue
        seen_orders.add(n_poles)
        order = np.argsort(F.real)
        F = F[order]

        Z_fit = np.exp(2j * np.pi * dt_fit[:, None] * F[None, :])
        amp, *_ = np.linalg.lstsq(Z_fit, x_fit, rcond=None)
        y_fit = Z_fit @ amp
        y_select = rd._eval_poles_chunked(F, amp, dt_select)

        eps_fit = rd._rel_l2_error(y_fit, x_fit)
        eps_select = rd._rel_l2_error(y_select, x_select)
        candidates.append(
            {
                "rcond": float(rc),
                "n_poles": n_poles,
                "eps_fit": eps_fit,
                "eps_select": eps_select,
            }
        )
        fitted_models.append((float(rc), F, amp, eps_fit, eps_select))

    min_eps_select = min(c["eps_select"] for c in candidates)
    limit = float(parsimony) * min_eps_select
    eligible = [
        idx
        for idx, c in enumerate(candidates)
        if c["eps_select"] <= limit or not np.isfinite(min_eps_select)
    ]
    best_idx = min(
        eligible,
        key=lambda idx: (candidates[idx]["n_poles"], candidates[idx]["eps_select"]),
    )
    best_rc, best_F, best_amp, best_eps_fit, best_eps_select = fitted_models[best_idx]

    if mode == "MA3":
        # MA3: evaluate held-out error on the fit window instead of the held-out window
        eps_heldout = best_eps_fit
    else:
        y_heldout = rd._eval_poles_chunked(best_F, best_amp, dt_heldout)
        eps_heldout = rd._rel_l2_error(y_heldout, x_heldout)

    return rd.RingdownModel(
        complex_frequency_hz=best_F,
        amplitude=best_amp,
        t_ref_s=t_ref_s,
        dt_s=dt_s,
        decimation=D,
        rcond=best_rc,
        n_fit=n_fit,
        n_select=n_select,
        n_heldout=n_heldout,
        eps_fit=best_eps_fit,
        eps_select=best_eps_select,
        eps_heldout=eps_heldout,
        candidates=candidates,
    )


def _run_test_node(test_name):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = int(
            pytest.main(
                [f"{TEST_FILE}::{test_name}", "-q", "-s", "-p", "no:cacheprovider"]
            )
        )
    return code, buf.getvalue()


def main():
    mutations = [
        {
            "id": "MA1",
            "predicted": "tail returns zeros -> error equals tail fraction (>= 0.1) in I3, T1a, T4",
            "targets": [
                "test_i3_cut_point_independence",
                "test_t1a_exact_ringdown",
                "test_t4_stopper_synthetic_twoport",
            ],
        },
        {
            "id": "MA2",
            "predicted": "tail kernel time shifted by -dt/2 -> phase error pi*f*dt (~2-5% >> 1e-9) in I2, I3, T1a, T4",
            "targets": [
                "test_i2_tail_and_energy_against_bruteforce",
                "test_i3_cut_point_independence",
                "test_t1a_exact_ringdown",
                "test_t4_stopper_synthetic_twoport",
            ],
        },
        {
            "id": "MA3",
            "predicted": "held-out error evaluated on fit window -> eps_heldout ~ round-off instead of burst ratio in T3",
            "targets": ["test_t3_heldout_unseen_burst"],
        },
        {
            "id": "MA4",
            "predicted": "decimated pole not rescaled by D -> frequencies wrong by factor D in I4, T1a",
            "targets": [
                "test_i4_decimation_invariance",
                "test_t1a_exact_ringdown",
            ],
        },
        {
            "id": "MA5",
            "predicted": "energy guard skipped -> k=10 case stops prematurely in T5",
            "targets": ["test_t5_energy_guard"],
        },
        {
            "id": "MA6",
            "predicted": "negative-frequency partners dropped -> half of true poles unmatched and image error ~1/(4Q) in T1a, T4",
            "targets": [
                "test_t1a_exact_ringdown",
                "test_t4_stopper_synthetic_twoport",
            ],
        },
    ]

    all_caught = True
    print("mutation | targets | predicted | observed")
    print("-" * 100)

    for m in mutations:
        mid = m["id"]
        mp = pytest.MonkeyPatch()
        try:
            if mid == "MA1":
                mp.setattr(
                    rd.RingdownModel,
                    "tail",
                    lambda self, freqs_hz, t_tail_s: np.zeros(
                        np.atleast_1d(freqs_hz).size, dtype=complex
                    ),
                )
            elif mid == "MA2":

                def _tail_ma2(self, freqs_hz, t_tail_s):
                    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
                    if self.complex_frequency_hz.size == 0:
                        return np.zeros(freqs.size, dtype=complex)
                    t_tail_s = float(t_tail_s)
                    F = self.complex_frequency_hz
                    w = self.amplitude * np.exp(
                        2j * np.pi * F * (t_tail_s - self.t_ref_s)
                    )
                    theta = 2j * np.pi * (F[None, :] - freqs[:, None]) * self.dt_s
                    denom = -np.expm1(theta)
                    # Kernel phase off by half a step (-dt/2)
                    phase = np.exp(-2j * np.pi * freqs * (t_tail_s - 0.5 * self.dt_s))
                    return self.dt_s * phase * ((1.0 / denom) @ w)

                mp.setattr(rd.RingdownModel, "tail", _tail_ma2)
            elif mid in ("MA3", "MA4", "MA6"):
                orig_fit = rd.fit_ringdown

                def _patched_fit(*args, _mode=mid, **kwargs):
                    return _fit_ringdown_mutated(*args, mode=_mode, **kwargs)

                mp.setattr(rd, "fit_ringdown", _patched_fit)
                mp.setattr(test_mod, "fit_ringdown", _patched_fit)
                for mod_obj in list(sys.modules.values()):
                    if getattr(mod_obj, "fit_ringdown", None) is orig_fit:
                        mp.setattr(mod_obj, "fit_ringdown", _patched_fit)
            elif mid == "MA5":
                orig_init = rd.RingdownStopper.__init__

                def _init_no_guard(self, *args, _orig=orig_init, **kwargs):
                    _orig(self, *args, **kwargs)
                    self.energy_closure_min = None

                mp.setattr(rd.RingdownStopper, "__init__", _init_no_guard)

            outcomes = []
            caught_this = True
            for target in m["targets"]:
                code, out = _run_test_node(target)
                status = "FAILED (caught)" if code != 0 else "PASSED (NOT CAUGHT)"
                if code == 0:
                    caught_this = False
                # Extract printed metric line from test output if present
                metric_lines = [
                    line.strip()
                    for line in out.splitlines()
                    if any(
                        line.strip().startswith(tag)
                        for tag in (
                            "I2: n_brute=",
                            "I3: cut_point_rel_diff=",
                            "I4: D2=",
                            "T1a: max_pole_err=",
                            "T3: eps_select=",
                            "T4 clean:",
                            "T5: k=1",
                        )
                    )
                ]
                detail = metric_lines[0] if metric_lines else status
                outcomes.append(f"{target}: {status} [{detail}]")

            if not caught_this:
                all_caught = False
            obs_str = "; ".join(outcomes)
            print(f"{mid} | {', '.join(m['targets'])} | {m['predicted']} | {obs_str}")
        finally:
            mp.undo()

    return 0 if all_caught else 1


if __name__ == "__main__":
    sys.exit(main())
