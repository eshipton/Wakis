# Diamond effective 1D host for Tutorial 3.3 (Melchert et al. 2023, arXiv:2211.00492)

Every number below is copied from a committed results file (path in brackets) or from `sources/material_sources.json`.

## 1. Method
- The 1D FIT grid with lossless Lorentz ADE poles realises exactly
  (2/dz) sin(k dz/2) = sqrt(eps_c(W)) W/c, with W = (2/dt) sin(w dt/2) (`host_model.py`). The fit works on this discrete k_d.
- Host: eps_inf + 1 IR pole + 1 UV pole, gamma = 0 (causal, passive, lossless). Each candidate must pass
  `KerrMaterial.is_stable(dt, C3)` and k_d must be finite over 400-2600 nm.
- Objective: beta2 and beta3 at 1035 nm, beta2 = 0 at the target lower ZDW, and the relative beta2 residual over 700-1300 nm.
  Only relative beta1 (group delay) is matched. The absolute n0 and ng are free (`fit_host.py`).
- Targets:
  - `melchert_fig1`: digitized Fig. 1(b) polyline (INFERRED), parsed by `sources/extract_melchert_fig1.py`.
  - `modesolver_richardson`: our Richardson-extrapolated n_eff (wt-diamond-wg 55953a20).

## 2. Fit quality (dz = 25 nm unless stated) [results/host_*.json]
| target / grid | beta2(1035) fit vs target [fs^2/mm] | beta3 rel err | lower ZDW fit / target [nm] | band 700-1300 max / rms rel beta2 err | within 5 % | within 10 % |
|---|---|---|---|---|---|---|
| Melchert, 25 nm | -129.1 / -130.1 (0.78 %) | 0.28 % | 841.0 / 843.0 | 17 % / 6.7 % | 890-1195 nm | 755-1260 nm |
| Melchert, 12.5 nm | -128.8 / -130.1 (0.97 %) | 0.39 % | 840.7 / 843.0 | 15 % / 6.2 % | 885-1190 nm | 745-1255 nm |
| Mode solver, 25 nm | -134.4 / -140.1 (4.1 %) | 4.9 % | 852.0 / 854.8 | 21 % / 12 % | 1015-1185 nm | 835-1250 nm |
| Mode solver, ZDW forced 831.8 nm | -138.1 / -140.1 (1.4 %) | 3.6 % | 843.8 / 831.8 | 45 % / 19 % | 905-1170 nm | 890-1245 nm |
| Melchert, band 650-1400 nm | -128.8 / -130.1 (0.99 %) | 0.25 % | 840.1 / 843.0 | 28 % / 11 % | 890-1190 nm | 870-1255 nm |

- The mode solver's own curve has its lower ZDW at 854.8 nm. The ZDW-Richardson value (831.8 nm) extrapolates the ZDW per mesh level
  (observed order 1.49, not asymptotic). The 23 nm gap between the two is a Richardson artefact, not a fit error.
  With the ZDW forced to 831.8 nm, the band error doubles.
- Where the fit diverges: blue of ~750 nm the host is more normal (+25 % at 700 nm); red of ~1250 nm it is more anomalous
  (-10 % at 1255 nm, about -2x at 1600 nm). It has no upper ZDW. Widening the band to 650-1400 nm moves none of these edges.
- Why: the effective permittivity of a lossless passive Lorentz host is a Pick (Stieltjes) function of W^2. A waveguide
  beta(w) = sqrt(eps w^2/c^2 - k_t(w)^2) with a frequency-dependent k_t is not one. Adding poles (2 IR + 1 UV, 1 IR + 2 UV)
  did not change the residual in prototypes. More poles cannot fix this. Breaking the limit needs magnetic (mu) poles
  or a transverse structure.
- Grid dispersion is not optional. The same host evaluated with the continuous relation has beta2 29 % off at the pump
  (25 nm; 27 % at 12.5 nm). A host fitted with the continuous relation and run on the 25 nm grid has beta2 = +376 fs^2/mm,
  the wrong sign [host_melchert_fig1_continuous_dz25nm.json].
- Linear DW phase matching (D(Omega) = 0): fit 568.6 nm vs target 546.5 nm (Melchert, 25 nm).
- Host n0 = 1.807 and ng = 1.918 (Melchert, 25 nm). The 1D self-steepening factor 2 - ng/n0 = 0.938, against 1 in Melchert's GNLSE.

## 3. Diamond Raman [results/diamond_raman_host_melchert_fig1_discrete_dz25nm.json; sources/material_sources.json]
- Melchert's model (tex L416-417, cites Kardas et al. OE 21, 24201 (2013)): f_R = 0.20, tau1 = 4.0 fs, tau2 = 5.7 fs.
  - Line centre 39.79 THz (1327 cm^-1).
  - Lorentzian FWHM 55.8 THz (1863 cm^-1), which is not a narrow line.
  - T_R = 0.752 fs.
- Measured phonon line (Waldermann et al., PRB 78, 155201 (2008)): 1332 cm^-1, 1/Gamma = 6.8 +- 0.9 ps, linewidth 1.56 cm^-1.
  As `phonon_line`: tau1 = 3.986 fs, tau2 = 6.8 ps, FWHM 46.8 GHz, T_R = 9.3e-4 fs. f_R = 0.20 is kept: no independent
  diamond f_R was found.
- tau2 = 5.7 ps would give 1.86 cm^-1, inside the measured literature range of 1.1-4.75 cm^-1, so Melchert's "5.7 fs" may be a
  ps/fs slip. Kardas 2013 could not be read here (publisher bot check): UNVERIFIED.
  - The GNLSE of case B (Sec. 4) shows that Melchert's published numbers were produced with the fs value.
- H_R(2 w0) for the 40 THz line:
  - Melchert model: -7.02e-3 - 6.8e-4 i continuous, -7.07e-3 discrete.
  - Phonon line: -4.77e-3.
- Envelope-to-Maxwell mapping f_Maxwell = 3 f_env / (2 + f_env (1 - Re H2)):
  - 0.27255 (Melchert) and 0.27261 (phonon line), against 0.27273 for the H2 = 0 formula (diff 1.7e-4).
  - Im K / Re K = 6.8e-5.
  - The cycle-averaging assumption holds for diamond.
- chi3 = 1.0427e-21 m^2/V^2 (n2 = 8.2e-20 m^2/W, Hausmann 2014; 1D results are invariant to this choice at fixed N).
  E0 = 3.654e9 V/m.
- With the fitted beta2: N = 7.027 (target curve: 6.9999), L_D = 3.099 mm, L_D/N = 0.441 mm.
- Periodic-box caveat: the phonon line rings for ps. The residual phonon amplitude at the next pass is 0.93 (box 23 t0),
  0.86 (50 t0) and 0.75 (100 t0). The Melchert model's is 1e-35 at every box size. Narrow-line Maxwell runs in a periodic box
  therefore see a pulse train.

## 4. GNLSE reference [results/gnlse/*_metrics.json]
- Solver checks: N = 1 soliton holds to 1e-3 over 5 L_D; photon number conserved to 1e-6; Gordon SSFS law within 15 %.
  Each of these also has a mutation control. dz/2 convergence: P_peak 6e-5 (case A).
- Case B (Fig. 3, text values), first compression maximum:

| run | z_SC [mm] | F_SC |
|---|---|---|
| Melchert, N = 15, 1540 nm (text) | 6.33 | 56 |
| GNLSE, Melchert Raman | 6.36 | 57.3 |
| GNLSE, Melchert Raman, 1550 nm (journal: F_SC ~ 58) | 6.32 | 57.0 |
| GNLSE, phonon line | 6.26 | 53.2 |
| GNLSE, no Raman | 6.34 | 72.4 |

  - Against the INFERRED N = 10 / N = 20 values (z_SC 10.29 / 4.55 mm, F_SC 37.7 / 81.8):

| run | N = 10: z_SC [mm], F_SC | N = 20: z_SC [mm], F_SC |
|---|---|---|
| Melchert Raman | 10.32, 36.9 | 4.58, 83.9 |
| phonon line | 10.22, 38.3 | 4.50, 74.1 |
| no Raman | 10.32, 41.1 | 4.56, 127 |

  - Only the tau2 = 5.7 fs model reproduces all three F_SC values within 2.5 %.
  - The global P_peak maximum lies later (7.74 mm for N = 15). Melchert's z_SC is the first compression.
- Case A (Fig. 2(d-f), N = 7), with Melchert's curve vs the fitted host (standard shock, Melchert Raman):

| | fission z [mm] | soliton centroid at 3 mm | at 6 mm |
|---|---|---|---|
| Melchert curve | 0.36 | 1611 nm | 1739 nm |
| fitted host | 0.36 | 1424 nm | 1432 nm |

  - The L_D/N estimate is 0.44 mm.
  - The host reproduces fission but undershoots the SSFS once the soliton passes ~1200 nm, where the host beta2 runs away.
  - The Maxwell-1D shock factor changes the 3 mm centroid by 16 nm (1440 vs 1424 nm).
  - The plot-decoded Fig. 2(e) values (DW at Omega = 0.9-1.0 rad/fs; -40 dB edges -0.35 / +1.4 rad/fs; INFERRED) do not match
    the GNLSE with Melchert's own curve: DW 2.03 rad/fs, edges -0.99 / +2.54 rad/fs. The audit already flagged the Fig. 2/3
    axis decoding as unresolved, so these INFERRED references are not used as pass/fail.
  - The GNLSE envelope compresses below one optical cycle at fission. The GNLSE is outside its validity there, which is
    one reason the Maxwell run matters.

## 5. Maxwell smoke (Batch dh-mxsmoke; flags --box-t0-multiple 23 --dx-transverse-nm 1000 --nx-transverse 1 --nl-ex-edges-only) [results/maxwell_smoke/]
- Linear, 4 passes, box-mode frequencies vs the fitted discrete k_d:

| grid | max rel omega error, discrete / continuous relation | measured beta2 vs host [fs^2/mm] | energy drift |
|---|---|---|---|
| 25 nm | 2.0e-7 / 5.3e-3 | -129.086 vs -129.077 (6.5e-5) | 7e-14 |
| 12.5 nm | 1.9e-7 / 3.3e-3 | -128.830 vs -128.838 | 2e-14 |

  - The grid realises the fitted host.
  - Mutation (IR pole x 1.02): omega error 4.8e-3, beta2 off by 8.5 %. The check fails, as it must.
- Nonlinear, N = 7, 0.5 mm (past fission), 25 nm:

| Raman model | max\|E\|/E0 | energy drift |
|---|---|---|
| Melchert | 1.81 | 2.6 % |
| phonon line | 2.01 | 0.76 % |

  - Both runs are stable (no NaN). The drift is the Raman exchange.
- Timing: 0.45 us per cell-step (box 100, 25 nm) and 0.40 us (12.5 nm), single-threaded.

## 6. Production (launched as Batch dh-mxprod, `production_maxwell.sh`)
- Runs: 8 Maxwell runs (dz 25 / 12.5 nm x Raman melchert / phonon_line x z = 3 mm (box 100 t0) / 6 mm (box 150 t0)).
  Plus the Yee-coupled BFME and FME references (`bfme_diamond.py`, backward-locked, from wt-nlsoliton aace3604) for 25 nm, 3 mm.
- Estimate [results/maxwell_smoke/production_configs.json]:
  - 25 nm: 1.4e3 s (3 mm) and 2.9e3 s (6 mm, box 100).
  - 12.5 nm: 5.7e3 s and 1.1e4 s.
  - The 6 mm runs at box 150 take about 1.5x longer.
  - All runs on one n2-standard-16 (0.777 $/h from `sources/gcp_pricing_n2_us_central1.json`): about 4-5 h wall,
    about $4 in total, so each run costs well under $1.
- The probe trace is saved per run (`maxwell_<tag>_probe.npz`) for comparison with the GNLSE and the BFME.

## Limits
- The Lorentz host is only valid for beta2 within 5 % over 890-1195 nm (10 %: 755-1260 nm). The SSFS beyond 1200 nm and the
  blue DW band are not replicated.
- The narrow-line Raman model in a periodic box carries phonon memory between passes.
- Kardas 2013 tau2 units are unverified. f_R for the physical line is assumed.

## 7. Production results (Batch dh-mxprod + references dh-mxrefs) [results/prod_comparison_metrics.json]
- Run status: all 8 Maxwell runs and the BFME/FME job exited 0, no NaN/Inf. Max |E|/E0 = 1.81-2.01.
  - Total EM energy falls by 7.8-14.0 % (largest: 25 nm, Melchert, 6 mm). This is Raman loss, not a numerical error.
    The photon flux through the probe plane (sum of k|E(w)|^2/w^2 per box window) stays within 1.6 % (max over all
    probes and runs), while the energy flux falls by 7-15 %.
- References (`prod_refs.py`, 26 tasks, all ok). GNLSE: 32 ps window, standard (shock 1) and maxwell_1d prefactor.
  BFME/FME: periodic window = Maxwell box transit time (2 ps / 3 ps), f_cut 2.75 f0 (the host DW at ~417 nm = 2.48 w0
  lies above the production BFME cut of 2.2 f0), plus f_cut 4.0 (forward THG) and an 8 ps window.
  - All references sit on the grid z = k L/12. Every Maxwell probe lies on this grid to within 2 um.
  - Driver check: with the production settings it reproduces `bfme_prod_dz25_z3.json` envelope peaks to 2.5e-13.
- Probe distance: pass p records the pulse at (p + 5/6) L, because the probe sits at nz/3 and the launch at nz/2
  (arrival at 0.837-0.877 of each pass, checked in the trace). The `pass_z_mm` label in the run JSONs, (p + 1) L,
  is off by L/6.
- The 12.5 nm host is a separate fit (n0 = 2.652, ng = 2.763, shock factor 0.958) from the 25 nm one (n0 = 1.807,
  ng = 1.918, 0.938). 25 vs 12.5 nm is therefore a "refit + grid" comparison, not pure grid convergence.
- Reduction: `prod_metrics.py`, the same for all codes (tests: `test_prod_metrics.py`, mutation-checked).
  - Band [0.2, 2.75] w0. Soliton centre = 60 fs-gated centroid.
  - Spectral edges at -40 dB inside the 2600 nm guard. The GNLSE has an isolated -46 dB line near 3.75 um in its
    absorber ramp; Maxwell and BFME show nothing there.

Melchert Raman (tau2 = 5.7 fs), 25 nm host:

| z [mm] | model | P/P0 | soliton centre [nm] | DW peak [nm] | -40 dB edges red/blue [nm] | soliton delay / trailing -40 dB [fs] |
|---|---|---|---|---|---|---|
| 2.762 | Maxwell (box 100 t0) | 0.717 | 1414 | 417 | 1917 / 388 | 397 / 864 |
| 2.762 | BFME + THG (f_cut 4) | 0.714 | 1418 | 416 | 1927 / 388 | 397 / 865 |
| 2.762 | BFME | 0.703 | 1426 | 417 | 1907 / 388 | 395 / 874 |
| 2.762 | FME | 0.703 | 1427 | 417 | 1907 / 388 | 395 / 876 |
| 2.761 | GNLSE, maxwell_1d | 0.719 | 1441 | 416 | 1927 / 391 | 396 / 858 |
| 2.761 | GNLSE, shock 1 | 0.698 | 1423 | 418 | 1898 / 389 | 382 / 859 |
| 5.549 | Maxwell (box 150 t0) | 0.495 | 1425 | 423 | 1917 / 377 | 1051 / 1716 |
| 5.549 | BFME | 0.497 | 1432 | 415 | 1907 / 388 | 1043 / 1821 |
| 5.549 | GNLSE, maxwell_1d | 0.502 | 1444 | 414 | 1917 / 392 | 1053 / 1821 |
| 5.549 | GNLSE, shock 1 | 0.500 | 1429 | 423 | 1888 / 389 | 1005 / 1790 |
| 0.886 | Maxwell / BFME / GNLSE mx1d | 1.407 / 1.425 / 1.481 | 1052 / 1067 / 1075 | 428 / 426 / 424 | 1988/389, 1988/389, 1999/390 | 68 / 68 / 67 (delay) |

- Fission (first local maximum of P(z)): z = 0.364-0.365 mm, P/P0 = 3.374 (GNLSE std), 3.477 (GNLSE mx1d),
  3.408 (FME), 3.406 (BFME). At 12.5 nm: 0.3615-0.3617 mm, 3.366-3.429.
  - The Maxwell probes cannot resolve the maximum. At the probes nearest to it, Maxwell vs BFME is:
    - 25 nm: 3.308 vs 3.199 at 0.391 mm, 3.440 vs 3.250 at 0.573 mm.
    - 12.5 nm: 3.170 vs 3.066 at 0.398 mm.
  - So Maxwell is 3-8 % higher in this steep region, against 0.4-2 % before 0.27 mm.
- Model ladder at 2.762 mm (soliton centre):
  1. GNLSE shock 1 -> maxwell_1d: +18 nm.
  2. maxwell_1d -> FME (real field, exact k(w)): -14 nm.
  3. FME -> BFME (locked backward): -1 nm.
  4. BFME -> BFME + forward THG: -8 nm.
  5. BFME + THG -> Maxwell: -4 nm.
  - So BFME + THG closes the Maxwell-vs-GNLSE(mx1d) gap from 27 nm to 4 nm. The locked backward wave is negligible
    in diamond.
  - The THG energy above 2.75 w0 is only <= 3e-4 (Melchert runs, last probe) of the band energy. THG acts on the red-shifted soliton through
    its third harmonic, below 2.75 w0.
  - GNLSE shock 1 lies close to Maxwell (1423 vs 1414 nm) only by cancellation of opposite-sign offsets.
- Grid (refit) 25 vs 12.5 nm:
  - Maxwell - BFME soliton centre: -12 / -14 nm at ~2.8 mm and -7 / -9 nm at ~5.6-5.8 mm.
  - Maxwell - GNLSE mx1d: -27 / -21 nm.
  - DW peak: 417 vs 412-413 nm, which follows the refit host (DW of each host's references moves the same way).
  - No discretization-dominated residual is visible above the ~2 nm level of these differences.

Phonon line (tau2 = 6.8 ps), periodic-box memory:
- At 2.762 mm (25 nm): Maxwell soliton centre 1221 nm, against 1396 nm (GNLSE mx1d, 32 ps window, memory 0.009).
  - BFME with a 2 ps window (memory 0.75, the same as the box): 1378 nm. With an 8 ps window (memory 0.31): 1297 nm.
  - 12.5 nm, 2.875 mm: Maxwell 1184 nm vs GNLSE 1391 nm.
  - Box 100 t0 and box 150 t0 Maxwell agree with each other (Fig. 2b), but both carry large memory (0.75 / 0.64).
- Memory visibly matters:
  - On the first box transit (z = 0.261 mm, before Maxwell's pulse re-enters its own phonon wake),
    Maxwell = 1.726 P0 vs GNLSE 1.739-1.753.
  - The BFME, whose periodic window imposes the steady-state pulse-train memory from z = 0, gives 1.473 (-15 %).
  - Periodic Maxwell (revisit time L/v_soliton, which drifts by ~35-60 fs per pass) and periodic-T BFME (fixed T_w)
    realise the memory with different phases. Neither equals the single-pulse physics.
  - The gated "highest peak" centroid also jumps between solitons in this multi-soliton case (e.g. 956 nm at 3.67 mm).
- Conclusion: phonon-line Maxwell results in a 100-150 t0 periodic box are not quantitative. Use the Melchert variant
  for the Maxwell-vs-GNLSE story. A single-pulse phonon-line run needs a box of >= ~5 tau2 (34 ps, ~1700 t0, ~17x cells)
  or a non-periodic (absorbing / moving-window) setup.

Figures:
- `figures/fig_prod_maxwell_vs_refs_dz25_melchert.png`: P(z), soliton centre(z), spectrum and trace at 3.20 mm.
- `figures/fig_prod_soliton_centre_variants.png`: both Raman variants, both hosts, box/window sizes.
- `figures/fig_prod_model_ladder_3mm.png`: GNLSE -> FME -> BFME -> +THG -> Maxwell at 2.76 mm.
- Scripts: `prod_refs.py` (Batch), `analyze_prod.py` (local, seconds). Raw data (`batch_prod/`, 60 MB probes + 71 MB
  refs) stays uncommitted in `gs://cloud-code-511302-autoresearch/runs/{dh-mxprod,dh-mxrefs}`.
