"""
Tutorial 3.3 production analysis: Maxwell FIT (Batch dh-mxprod) vs BFME/FME vs GNLSE (Batch dh-mxrefs).

Reads the Maxwell probe traces in ``batch_prod/maxwell_prod`` and the reference reductions in
``batch_prod/refs`` (``prod_refs.py``), reduces the Maxwell probe windows with the same
``prod_metrics.reduce_snapshot`` used for the references, and writes

- ``results/prod_comparison_metrics.json`` (all numbers quoted in NOTES.md "Production results"),
- ``figures/fig_prod_*.png`` (+ ``.pdf``).

Probe geometry: the pulse is launched at ``z_c = z[nz // 2]`` and the probe sits at ``k_probe = nz // 3``,
so in box pass ``p`` the probe records the pulse after ``d_p = ((k_probe - nz // 2) mod nz) dz + p L =
(p + 5/6) L``. The window ``[n_c - S/2, n_c + S/2)`` (``n_c = d_p / (v_g dt)``, ``S`` steps per box
transit) is one box period of comoving time ``tau = t - d_p / v_g``. (The run JSONs label pass ``p`` with
``(p + 1) L``; that label is off by ``L / 6``.)

Run: ``python analyze_prod.py`` (a few seconds; reads ~60 MB of probe traces).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.constants import c, femto, milli, nano, pi, pico

_STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(_STUDY))
sys.path.insert(0, str(_STUDY.parents[1]))

import host_model  # noqa: E402
import prod_metrics as pm  # noqa: E402

MX_DIR = _STUDY / "batch_prod" / "maxwell_prod"
REF_DIR = _STUDY / "batch_prod" / "refs"
FIG_DIR = _STUDY / "figures"
OUT_JSON = _STUDY / "results" / "prod_comparison_metrics.json"
HOSTS = {"25": "results/host_melchert_fig1_discrete_dz25nm.json",
         "12p5": "results/host_melchert_fig1_discrete_dz12p5nm.json"}
RAMANS = ("melchert", "phonon_line")
TARGET_Z_MM = (1.0, 3.0, 6.0)
OMEGA0 = 2 * pi * c / 1035e-9


def w2nm(w: float) -> float:
    """Vacuum wavelength [nm] of angular frequency ``w`` [rad/s]."""
    return float(2 * pi * c / w / nano)


def load_host(dz: str) -> dict[str, Any]:
    """Host JSON with derived pump quantities."""
    hj = json.loads((_STUDY / HOSTS[dz]).read_text())
    hj["omega0"] = float(hj["pump"]["omega_0_rad_s"])
    hj["vg"] = 1.0 / float(hj["pump"]["discrete"]["beta1"])
    hj["w_zdw"] = 2 * pi * c / (float(hj["zdw"]["fit_lower_nm"]) * nano)
    return hj


def reduce_maxwell(dz: str, raman: str, zt: str, host: dict[str, Any]) -> dict[str, Any]:
    """Reduce every complete probe window of one Maxwell production run."""
    tag = f"prod_dz{dz}_{raman}_{zt}"
    meta = json.loads((MX_DIR / f"maxwell_{tag}.json").read_text())
    ex = np.load(MX_DIR / f"maxwell_{tag}_probe.npz")["ex_v_m"]
    g, nl = meta["grid"], meta["nonlinear"]
    nz, dzm, dt, S = g["Nz"], g["dz_m"], g["dt_s"], g["steps_per_pass"]
    L = nz * dzm
    d0 = ((nl["k_probe_index"] - nz // 2) % nz) * dzm
    E0 = nl["E0_V_per_m"]
    t0 = 20.0 * femto
    reds, zs, kept = [], [], []
    p = 0
    while True:
        d = d0 + p * L
        n_c = (d / L) * S
        i0 = int(round(n_c - S / 2))
        if i0 + S > ex.size:
            break
        seg = ex[i0:i0 + S]
        tau = (np.arange(i0, i0 + S) - n_c) * dt
        reds.append(pm.reduce_snapshot(pm.analytic_from_real(seg) / E0, dt, tau, w_off=0.0,
                                       omega0=host["omega0"], t0=t0, w_zdw=host["w_zdw"]))
        zs.append(d)
        kept.append(p)
        p += 1
    st = pm.stack_reductions(np.asarray(zs), reds)
    # energy / photon flux through the probe plane per window (all omega > 0, incl. third harmonic)
    edges = st["omega_bin_edges_rad_s"]
    wc = 0.5 * (edges[1:] + edges[:-1])
    k = host_model.k_discrete(host["host"], wc, dzm, dt)
    ok = np.isfinite(k) & (k > 0)
    esd = np.nan_to_num(st["esd_binned"].astype(float))
    flux_e = np.sum(np.where(ok, esd * k / wc, 0.0), axis=1)
    flux_ph = np.sum(np.where(ok, esd * k / wc**2, 0.0), axis=1)
    st["flux_energy_rel"] = flux_e / flux_e[0] - 1.0
    st["flux_photon_rel"] = flux_ph / flux_ph[0] - 1.0
    return {"tag": tag, "meta": meta, "red": st, "passes": kept, "L_m": L, "dt_s": dt, "S": S,
            "total_steps": g["total_steps"], "E0": E0}


def load_ref(name: str) -> dict[str, Any] | None:
    """Reference reduction (npz arrays + json meta) or None if missing."""
    f = REF_DIR / f"{name}.npz"
    if not f.exists():
        return None
    d = dict(np.load(f))
    d["meta"] = json.loads((REF_DIR / f"{name}.json").read_text())
    return d


def at_z(ref: dict[str, Any], z: float, key: str) -> Any:
    """Reference value of ``key`` at the grid point nearest ``z`` [m] (asserts |dz| < 2 um)."""
    i = int(np.argmin(np.abs(ref["z_m"] - z)))
    assert abs(ref["z_m"][i] - z) < 2e-6, (ref["meta"].get("name"), z, ref["z_m"][i])
    return ref[key][i]


def first_local_max(z: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """First local maximum of ``p(z)`` above ``p[0]``: (z, p) (``gnlse_diamond.first_local_maximum_z``)."""
    for i in range(1, p.size - 1):
        if p[i] > p[i - 1] and p[i] >= p[i + 1] and p[i] > p[0]:
            return float(z[i]), float(p[i])
    i = int(np.argmax(p))
    return float(z[i]), float(p[i])


EDGE_RED_LIMIT_NM = 2600.0  # host guard band (fit_host inputs.lambda_red_guard_nm)


def edges_in_guard(src: dict[str, Any], i: int, omega0: float) -> tuple[float, float]:
    """-40 dB spectral edges [nm] restricted to [omega(2600 nm), 2.75 omega0].

    The GNLSE shows an isolated narrow line near 3.75 um at about -46 dB (separated from the main
    spectrum by a < -90 dB gap) inside its low-frequency absorber ramp, outside the host guard band;
    Maxwell and BFME have nothing there. Edges are therefore read inside the guard band only.
    """
    e = src["omega_bin_edges_rad_s"]
    wc = 0.5 * (e[1:] + e[:-1])
    s = src["esd_binned"][i].astype(float)
    ok = np.isfinite(s) & (wc >= 2 * pi * c / (EDGE_RED_LIMIT_NM * nano)) & (wc <= 2.75 * omega0)
    thr = np.max(s[ok]) * 1e-4
    ia = np.flatnonzero(ok & (s >= thr))
    return w2nm(wc[ia[0]]), w2nm(wc[ia[-1]])


def row(src: dict[str, Any], i: int) -> dict[str, Any]:
    """Human-readable metrics of reduction ``src`` at index ``i``."""
    red_g, blue_g = edges_in_guard(src, i, OMEGA0)
    return {
        "red_edge_40dB_guard_nm": red_g,
        "blue_edge_40dB_guard_nm": blue_g,
        "z_mm": float(src["z_m"][i] / milli),
        "P_peak_over_P0": float(src["P_peak"][i]),
        "soliton_centre_nm": w2nm(src["omega_c_rad_s"][i]),
        "dw_peak_nm": w2nm(src["dw_peak_rad_s"][i]),
        "dw_peak_dB": float(src["dw_peak_dB"][i]),
        "red_edge_40dB_nm": w2nm(src["red_edge_rad_s"][i]),
        "blue_edge_40dB_nm": w2nm(src["blue_edge_rad_s"][i]),
        "blue_edge_clipped_at_band": bool(src["blue_edge_clipped"][i]),
        "tau_peak_fs": float(src["tau_peak_s"][i] / femto),
        "tau_lead_40dB_fs": float(src["tau_lead_s"][i] / femto),
        "tau_trail_40dB_fs": float(src["tau_trail_s"][i] / femto),
        "support_fills_window": bool(src["support_fills_window"][i]),
        "window_fs": float(src["window_s"][i] / femto),
        "e_above_band_over_e_band": float(src["e_above_band"][i] / src["e_band"][i]),
    }


def main() -> None:
    hosts = {dz: load_host(dz) for dz in HOSTS}
    out: dict[str, Any] = {"_note": "Generated by analyze_prod.py from batch_prod/maxwell_prod (dh-mxprod) and "
                                    "batch_prod/refs (dh-mxrefs). Band [0.2, 2.75] omega0; -40 dB thresholds; "
                                    "soliton centre = 60 fs gated centroid.",
                           "hosts": {}, "runs": {}, "fission": {}, "tables": {}}
    for dz, h in hosts.items():
        n0, ng = float(h["pump"]["discrete"]["n0"]), float(h["pump"]["discrete"]["ng"])
        out["hosts"][dz] = {"n0": n0, "ng": ng, "shock_factor_2_minus_ng_over_n0": 2 - ng / n0,
                            "beta2_fs2_per_mm": float(h["pump"]["discrete"]["beta2"]) / femto**2 * 1e-3,
                            "zdw_nm": float(h["zdw"]["fit_lower_nm"]),
                            "lambda_medium_over_dz": float(1035e-9 / n0 / h["grid"]["dz_m"])}

    mx: dict[str, Any] = {}
    for dz in HOSTS:
        for ram in RAMANS:
            for zt in ("z3", "z6"):
                r = reduce_maxwell(dz, ram, zt, hosts[dz])
                mx[(dz, ram, zt)] = r
                nl = r["meta"]["nonlinear"]
                out["runs"][r["tag"]] = {
                    "finite_fields": nl["finite_fields"], "has_nan_or_inf": nl["has_nan_or_inf"],
                    "max_abs_E_over_E0": nl["max_abs_E_over_E0"],
                    "max_rel_energy_drift_total": nl["max_rel_energy_drift"],
                    "final_rel_energy_drift_total": nl["pass_rel_energy_drift"][-1],
                    "wall_s": r["meta"]["timing"]["total_wall_seconds"],
                    "probe_z_mm": [float(z / milli) for z in r["red"]["z_m"]],
                    "probe_flux_energy_rel_last": float(r["red"]["flux_energy_rel"][-1]),
                    "probe_flux_photon_rel_last": float(r["red"]["flux_photon_rel"][-1]),
                    "probe_flux_photon_rel_maxabs": float(np.max(np.abs(r["red"]["flux_photon_rel"]))),
                    "third_harmonic_energy_fraction_last": float(
                        r["red"]["e_above_band"][-1] / (r["red"]["e_band"][-1] + r["red"]["e_above_band"][-1])),
                }

    refs = {}
    for f in sorted(REF_DIR.glob("*.npz")):
        refs[f.stem] = load_ref(f.stem)
        refs[f.stem]["meta"]["name"] = f.stem
    out["refs"] = {k: {kk: v["meta"].get(kk) for kk in ("kind", "raman", "prefactor", "f_cut_f0", "t_window_s",
                                                       "wall_s", "C_ph_absorbed_rel", "C_ph_max_rel_drift")}
                   for k, v in refs.items()}

    # production-check: driver reproduces the production BFME json
    pc = refs.get("bfme_dz25_melchert_prodcheck")
    if pc is not None:
        prod = json.loads((MX_DIR / "bfme_prod_dz25_z3.json").read_text())
        a = np.asarray(prod["runs"]["melchert_bfme"]["envelope_peak_w_m2"][:4])
        b = pc["check_envelope_peak_w_m2"][:4]
        out["bfme_driver_check"] = {"production_envelope_peak": a.tolist(), "rerun_envelope_peak": b.tolist(),
                                    "max_rel_diff": float(np.max(np.abs(b / a - 1)))}

    # fission (first local maximum of P_peak(z)) in the references, and Maxwell at the probes near it
    for dz in HOSTS:
        for ram in RAMANS:
            fz: dict[str, Any] = {}
            for name in (f"gnlse_dz{dz}_{ram}_standard", f"gnlse_dz{dz}_{ram}_maxwell_1d",
                         f"fme_dz{dz}_{ram}_box150", f"bfme_dz{dz}_{ram}_box150", f"bfme_dz{dz}_{ram}_box100",
                         f"bfme_dz{dz}_{ram}_tw8ps"):
                if name in refs:
                    zf, pf = first_local_max(refs[name]["z_m"], refs[name]["P_peak"])
                    fz[name] = {"z_fiss_mm": zf / milli, "P_fiss_over_P0": pf,
                                "P_max_over_P0_z_le_1mm": float(np.max(refs[name]["P_peak"][refs[name]["z_m"] <= 1e-3]))}
            pts = []
            for zt, box in (("z3", "box100"), ("z6", "box150")):
                r = mx[(dz, ram, zt)]["red"]
                for i, z in enumerate(r["z_m"]):
                    if z <= 1.0e-3:
                        e = {"run": zt, "z_mm": float(z / milli), "maxwell_P": float(r["P_peak"][i])}
                        for nm in (f"bfme_dz{dz}_{ram}_{box}", f"gnlse_dz{dz}_{ram}_maxwell_1d",
                                   f"gnlse_dz{dz}_{ram}_standard", f"fme_dz{dz}_{ram}_{box}"):
                            if nm in refs:
                                e[nm.split("_")[0] + ("_mx1d" if "maxwell_1d" in nm else "_std" if "standard" in nm else "")] = float(at_z(refs[nm], z, "P_peak"))
                        pts.append(e)
            fz["maxwell_probes_le_1mm"] = sorted(pts, key=lambda e: e["z_mm"])
            out["fission"][f"dz{dz}_{ram}"] = fz

    # comparison tables at the probe nearest 1, 3, 6 mm
    for (dz, ram, zt), r in mx.items():
        box = "box100" if zt == "z3" else "box150"
        st = r["red"]
        tab = {}
        for zt_mm in TARGET_Z_MM:
            if zt_mm > st["z_m"][-1] / milli + 0.5:
                continue
            i = int(np.argmin(np.abs(st["z_m"] / milli - zt_mm)))
            z = st["z_m"][i]
            ent = {"maxwell": row(st, i)}
            for lab, nm in (("bfme", f"bfme_dz{dz}_{ram}_{box}"), ("fme", f"fme_dz{dz}_{ram}_{box}"),
                            ("bfme_fcut4", f"bfme_dz{dz}_{ram}_box100_fcut4" if zt == "z3" else ""),
                            ("bfme_tw8ps", f"bfme_dz{dz}_{ram}_tw8ps"),
                            ("gnlse_mx1d", f"gnlse_dz{dz}_{ram}_maxwell_1d"),
                            ("gnlse_std", f"gnlse_dz{dz}_{ram}_standard")):
                if nm in refs and refs[nm]["z_m"][-1] >= z - 2e-6:
                    j = int(np.argmin(np.abs(refs[nm]["z_m"] - z)))
                    assert abs(refs[nm]["z_m"][j] - z) < 2e-6
                    ent[lab] = row(refs[nm], j)
            tab[f"{zt_mm:g}mm"] = ent
        out["tables"][r["tag"]] = tab

    # soliton-centre trajectories: Maxwell minus reference at every probe
    traj = {}
    for (dz, ram, zt), r in mx.items():
        box = "box100" if zt == "z3" else "box150"
        st = r["red"]
        d = {"z_mm": (st["z_m"] / milli).tolist(), "maxwell_nm": [w2nm(w) for w in st["omega_c_rad_s"]]}
        for lab, nm in (("bfme", f"bfme_dz{dz}_{ram}_{box}"), ("gnlse_mx1d", f"gnlse_dz{dz}_{ram}_maxwell_1d"),
                        ("gnlse_std", f"gnlse_dz{dz}_{ram}_standard")):
            if nm in refs:
                d[lab + "_nm"] = [w2nm(at_z(refs[nm], z, "omega_c_rad_s")) if z <= refs[nm]["z_m"][-1] + 2e-6
                                  else None for z in st["z_m"]]
        traj[r["tag"]] = d
    out["soliton_centre_traj"] = traj

    OUT_JSON.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT_JSON)
    make_figures(mx, refs, hosts)


def make_figures(mx: dict[Any, Any], refs: dict[str, Any], hosts: dict[str, Any]) -> None:
    """Paper-style comparison figures (wakis.figstyle)."""
    import matplotlib

    matplotlib.use("Agg")
    from wakis import figstyle as fs

    fs.apply_style()
    FIG_DIR.mkdir(exist_ok=True)
    C = fs.OKABE_ITO
    sty = {
        "gnlse_std": dict(color="#7f7f7f", ls=":", lw=1.6, label="GNLSE, shock 1", marker=""),
        "gnlse_mx1d": dict(color=C[1], ls="--", lw=1.6, label=r"GNLSE, Maxwell-1D shock $p(\Omega)$", marker=""),
        "fme": dict(color=C[2], ls="-.", lw=1.6, label="FME (forward only)", marker=""),
        "bfme": dict(color=C[5], ls="-", lw=1.8, label="BFME (+ locked backward)", marker=""),
        "maxwell": dict(color="#1a1a1a", ls="none", marker="o", ms=5, label="Maxwell FIT (probe)"),
    }

    # ---- Figure 1: 25 nm host, Melchert Raman: P_peak(z), soliton centre(z), spectrum and trace near 3 mm
    dz, ram = "25", "melchert"
    fig, axs = fs.new_figure(nrows=2, ncols=2, width_in=fs.FULL_WIDTH_IN, height_in=5.6)
    ax = axs[0, 0]
    for lab, nm in (("gnlse_std", f"gnlse_dz{dz}_{ram}_standard"), ("gnlse_mx1d", f"gnlse_dz{dz}_{ram}_maxwell_1d"),
                    ("fme", f"fme_dz{dz}_{ram}_box150"), ("bfme", f"bfme_dz{dz}_{ram}_box150")):
        r = refs[nm]
        sel = r["z_m"] <= 1.6e-3
        ax.plot(r["z_m"][sel] / milli, r["P_peak"][sel], **sty[lab])
    for zt, mk in (("z3", "o"), ("z6", "s")):
        st = mx[(dz, ram, zt)]["red"]
        sel = st["z_m"] <= 1.6e-3
        ax.plot(st["z_m"][sel] / milli, st["P_peak"][sel], ls="none", marker=mk, ms=5, mfc="white" if zt == "z6" else "#1a1a1a",
                mec="#1a1a1a", label=f"Maxwell FIT, box {'100' if zt == 'z3' else '150'} $t_0$")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel(r"peak power $P/P_0$")
    fs.panel_label(ax, "(a)")
    ax = axs[0, 1]
    for lab, nm in (("gnlse_std", f"gnlse_dz{dz}_{ram}_standard"), ("gnlse_mx1d", f"gnlse_dz{dz}_{ram}_maxwell_1d"),
                    ("fme", f"fme_dz{dz}_{ram}_box150"), ("bfme", f"bfme_dz{dz}_{ram}_box150")):
        r = refs[nm]
        ax.plot(r["z_m"] / milli, 2 * pi * c / r["omega_c_rad_s"] / nano, **sty[lab])
    for zt, mk in (("z3", "o"), ("z6", "s")):
        st = mx[(dz, ram, zt)]["red"]
        ax.plot(st["z_m"] / milli, 2 * pi * c / st["omega_c_rad_s"] / nano, ls="none", marker=mk, ms=5,
                mfc="white" if zt == "z6" else "#1a1a1a", mec="#1a1a1a")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("soliton centre wavelength [nm]")
    fs.panel_label(ax, "(b)")
    # spectrum at the box-150 probe nearest 3 mm
    st = mx[(dz, ram, "z6")]["red"]
    i3 = int(np.argmin(np.abs(st["z_m"] / milli - 3.0)))
    z3 = st["z_m"][i3]
    edges = st["omega_bin_edges_rad_s"]
    wc = 0.5 * (edges[1:] + edges[:-1])
    lam = 2 * pi * c / wc / nano
    ax = axs[1, 0]
    for lab, nm in (("gnlse_mx1d", f"gnlse_dz{dz}_{ram}_maxwell_1d"), ("bfme", f"bfme_dz{dz}_{ram}_box150")):
        s = at_z(refs[nm], z3, "esd_binned").astype(float)
        ax.plot(lam, 10 * np.log10(np.maximum(s / np.nanmax(s), 1e-12)), **{k: v for k, v in sty[lab].items()})
    s = st["esd_binned"][i3].astype(float)
    ax.plot(lam, 10 * np.log10(np.maximum(s / np.nanmax(s), 1e-12)), color="#1a1a1a", lw=1.0, marker="", label="Maxwell FIT")
    ax.axhline(-40, color="#7f7f7f", lw=0.8)
    ax.set_xlim(300, 2400)
    ax.set_ylim(-70, 3)
    ax.set_xlabel("wavelength [nm]")
    ax.set_ylabel("spectral density [dB]")
    ax.text(0.98, 0.95, f"z = {z3 / milli:.2f} mm", transform=ax.transAxes, ha="right", va="top")
    fs.panel_label(ax, "(c)")
    ax = axs[1, 1]
    for lab, nm in (("gnlse_mx1d", f"gnlse_dz{dz}_{ram}_maxwell_1d"), ("bfme", f"bfme_dz{dz}_{ram}_box150")):
        p = at_z(refs[nm], z3, "p_tau_binned").astype(float)
        tb = refs[nm]["tau_bin_edges_s"]
        ax.plot(0.5 * (tb[1:] + tb[:-1]) / pico, p, **sty[lab])
    tb = st["tau_bin_edges_s"]
    ax.plot(0.5 * (tb[1:] + tb[:-1]) / pico, st["p_tau_binned"][i3], color="#1a1a1a", lw=1.0, marker="")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 10)
    ax.set_xlim(-1.5, 1.5)
    ax.set_xlabel(r"comoving time $\tau$ [ps]")
    ax.set_ylabel(r"$P/P_0$ (2 fs bins)")
    ax.text(0.02, 0.95, "Maxwell: black", transform=ax.transAxes, ha="left", va="top")
    ax.text(0.98, 0.95, f"z = {z3 / milli:.2f} mm", transform=ax.transAxes, ha="right", va="top")
    fs.panel_label(ax, "(d)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig_prod_maxwell_vs_refs_dz25_melchert.{ext}", dpi=fs.DEFAULT_DPI)
    print("wrote fig 1")

    # ---- Figure 2: soliton centre vs z for both Raman variants, both grids, both boxes (Maxwell vs BFME vs GNLSE)
    fig, axs = fs.new_figure(nrows=1, ncols=2, width_in=fs.FULL_WIDTH_IN, height_in=3.4)
    for ax, ram, pl in ((axs[0], "melchert", "(a) Raman: Melchert model"), (axs[1], "phonon_line", "(b) Raman: 6.8 ps phonon line")):
        for dz, col in (("25", C[5]), ("12p5", C[1])):
            for zt, box, ls in (("z3", "box100", "-"), ("z6", "box150", "--")):
                nm = f"bfme_dz{dz}_{ram}_{box}"
                if nm in refs:
                    ax.plot(refs[nm]["z_m"] / milli, 2 * pi * c / refs[nm]["omega_c_rad_s"] / nano, color=col, ls=ls, lw=1.2, marker="")
                st = mx[(dz, ram, zt)]["red"]
                ax.plot(st["z_m"] / milli, 2 * pi * c / st["omega_c_rad_s"] / nano, ls="none",
                        marker="o" if zt == "z3" else "s", ms=4.5, mfc=col if zt == "z3" else "white", mec=col)
            nm = f"gnlse_dz{dz}_{ram}_maxwell_1d"
            ax.plot(refs[nm]["z_m"] / milli, 2 * pi * c / refs[nm]["omega_c_rad_s"] / nano, color=col, ls=":", lw=1.6, marker="")
        nm = f"bfme_dz25_{ram}_tw8ps"
        if nm in refs:
            ax.plot(refs[nm]["z_m"] / milli, 2 * pi * c / refs[nm]["omega_c_rad_s"] / nano, color="#7f7f7f", ls="-", lw=2.5, alpha=0.5, marker="")
        ax.set_xlabel("z [mm]")
        ax.set_title(pl, fontsize=fs.PT_TICK)
    axs[0].set_ylabel("soliton centre wavelength [nm]")
    from matplotlib.lines import Line2D

    hs = [Line2D([], [], color=C[5], lw=1.8, label="25 nm host"), Line2D([], [], color=C[1], lw=1.8, label="12.5 nm host"),
          Line2D([], [], color="#1a1a1a", ls="-", label=r"BFME, 2 ps window (box 100 $t_0$)"),
          Line2D([], [], color="#1a1a1a", ls="--", label=r"BFME, 3 ps window (box 150 $t_0$)"),
          Line2D([], [], color="#7f7f7f", lw=2.5, alpha=0.5, label="BFME, 8 ps window (25 nm)"),
          Line2D([], [], color="#1a1a1a", ls=":", label="GNLSE (32 ps, Maxwell-1D shock)"),
          Line2D([], [], color="#1a1a1a", marker="o", ls="none", label="Maxwell, box 100 $t_0$"),
          Line2D([], [], color="#1a1a1a", marker="s", mfc="white", ls="none", label="Maxwell, box 150 $t_0$")]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig_prod_soliton_centre_variants.{ext}", dpi=fs.DEFAULT_DPI)
    print("wrote fig 2")

    # ---- Figure 3: model ladder at the box-100 probe nearest 3 mm (25 nm host)
    fig, axs = fs.new_figure(nrows=1, ncols=2, width_in=fs.FULL_WIDTH_IN, height_in=3.2)
    ladder = (("GNLSE\nshock 1", "gnlse_dz25_{r}_standard"), ("GNLSE\nMx-1D", "gnlse_dz25_{r}_maxwell_1d"),
              ("FME", "fme_dz25_{r}_box100"), ("BFME", "bfme_dz25_{r}_box100"),
              ("BFME\n+THG", "bfme_dz25_{r}_box100_fcut4"), ("Maxwell", None))
    for ax, key, ylab in ((axs[0], "omega_c_rad_s", "soliton centre at z [nm]"),
                          (axs[1], "dw_peak_rad_s", "dispersive-wave peak at z [nm]")):
        for k, (ram, col) in enumerate((("melchert", C[5]), ("phonon_line", C[1]))):
            st = mx[("25", ram, "z3")]["red"]
            i3 = int(np.argmin(np.abs(st["z_m"] / milli - 3.0)))
            z3 = st["z_m"][i3]
            vals = []
            for lab, nm in ladder:
                if nm is None:
                    vals.append(w2nm(st[key][i3]))
                else:
                    nm = nm.format(r=ram)
                    vals.append(w2nm(at_z(refs[nm], z3, key)) if nm in refs else np.nan)
            x = np.arange(len(ladder)) + (k - 0.5) * 0.3
            ax.plot(x, vals, marker="o" if k == 0 else "s", color=col, ls="-", lw=1.0, markevery=1,
                    label=("Melchert Raman" if ram == "melchert" else "phonon line") + f", z = {z3 / milli:.2f} mm")
        ax.set_xticks(np.arange(len(ladder)))
        ax.set_xticklabels([lab for lab, _ in ladder], fontsize=8.5)
        ax.set_ylabel(ylab)
    fs.panel_label(axs[0], "(a)")
    fs.panel_label(axs[1], "(b)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig_prod_model_ladder_3mm.{ext}", dpi=fs.DEFAULT_DPI)
    print("wrote fig 3")


if __name__ == "__main__":
    main()
