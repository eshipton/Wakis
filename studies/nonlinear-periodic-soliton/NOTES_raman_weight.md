# Raman envelope weight and the Maxwell-to-GNLSE mapping (illustrative)

## Question
Which GNLSE parameters reproduce the Raman soliton self-frequency shift (SSFS) of the full-Maxwell FIT run?

## Derivation
Maxwell model (wakis `KerrMaterial`, `wakis/nonlinear.py` lines 17-20):
P_NL = eps0 chi3 [(1 - f_R) E^2 + f_R S] E, with S = h_R conv E^2 and the Blow-Wood h_R (int h_R dt = 1).

Write the real field as E = Re(A e^{+i w0 t}) = (A e^{i w0 t} + c.c.)/2. Then
E^2 = |A|^2/2 + (A^2 e^{2 i w0 t} + c.c.)/4.

- Kerr part: (1 - f_R) E^3 has the fundamental phasor (3/4)(1 - f_R)|A|^2 A.
- Raman part: S = (1/2) h_R conv |A|^2 + (1/4)[H_R(2 w0) A^2 e^{2 i w0 t} + c.c.],
  so S E has the fundamental phasor (1/2) f_R (h_R conv |A|^2) A + (1/4) f_R H_R(2 w0) |A|^2 A.
- H_R(w) = Omega_R^2 / (Omega_R^2 - w^2 + 2 i Gamma_R w) (exp(+i w t) convention).
  At w = 2 w0 (f0 = 200 THz) it is -1.219e-3 - 3.0e-5 i (analytic) and -1.223e-3 - 3.0e-5 i (discrete ADE, dt = 0.075 fs).
  The 2 w0 term changes the instantaneous coefficient by (1/3) f_R Re H_R(2 w0) = -7.3e-5 relative to the Kerr term. It is negligible.

Total envelope nonlinearity:
(3/4) chi3 [(1 - f_R)|A|^2 + (2/3) f_R h_R conv |A|^2] A
= (3/4) chi3 (1 - f_R/3) [(1 - f_eff)|A|^2 + f_eff h_R conv |A|^2] A,

with
- gamma_eff = gamma (1 - f_R/3) = 0.94 gamma,
- f_eff = 2 f_R / (3 - f_R) = 0.1277 for f_R = 0.18,
- the same h_R shape.

This mapping is algebraically the same equation as the GNLSE with Raman envelope weight w = 2/3 at the unchanged gamma:
gamma_eff (1 - f_eff) = gamma (1 - f_R) and gamma_eff f_eff = (2/3) gamma f_R.
A numerical run of the mapped GNLSE (gamma_override = 0.94 gamma, f_R = f_eff, w = 1) confirms this (table below).

### Launch amplitude in the code
- gamma = (w0/c) n2 with n2 = 3 chi3 / (4 c eps0 n0^2): the Kerr-only value, without f_R.
- I0 = |beta2| / (gamma T0^2) and E0 = sqrt(2 I0 / (c eps0 n0)) are the same for M0, M1, G0 and G1.
- So M1 (Maxwell with Raman) is launched with N^2 = gamma_eff/gamma = 0.94, N = 0.970. The pulse reshapes toward a broader soliton.
- The w = 2/3 (mapped) GNLSE is launched with the same I0, so it has the same N < 1 reshaping. The reshaping is physics of this launch, not a Maxwell-only error.

### Self-steepening coefficient
Reduce Maxwell to a 1D unidirectional plane-wave equation (no backward coupling):
d_z E(w) = i k(w) E(w) + i [w / (2 n(w) c eps0)] P_NL(w).
Relative to w0 the nonlinear coupling is p(Omega) = (w/w0)(n0/n(w)) = w^2 k0 / (w0^2 k(w)) ~ 1 + (Omega/w0)(2 - n_g/n0).
- The standard GNLSE uses 1 + Omega/w0 (shock factor 1).
- This Lorentz host (pole 120 THz, carrier 200 THz) has n0 = 1.5 and n_g = 3.267, so the Maxwell shock factor is 2 - n_g/n0 = -0.178.
- `solve_gnlse(..., nonlinear_prefactor="maxwell_1d")` uses p(Omega) with the discrete k_d(w). Its numerical slope is -0.1776, against 2 - n_g/n0 = -0.1776.
- Assumption: the unidirectional reduction holds; the measured backward-wave fraction is about 1e-3.

## Test
Settings (all-fast, identical for Maxwell and GNLSE): f_R = 0.18, dx = 25 nm, dt = 0.075 fs, `--box-t0-multiple 23 --dx-transverse-nm 1000 --nx-transverse 1 --nl-ex-edges-only --energy-gate-tol 3e-3`; 12 L_D at every T0 (4, 8, 16 passes at T0 = 15, 30, 60 fs).

Sources:
- Maxwell M0/M1 and GNLSE G0/G1: Batch jobs nlg15bx, nlg30abx, nlfast60 (summary.json). Per-pass traces copied to `mapping_check/mapping_out/maxwell_fast_traces.json`.
- GNLSE w = 2/3: job nlfastraman (`--gnlse-raman-check`).
- Mapped GNLSE and the `maxwell_1d` shock variant: job nlmap1, `mapping_check/mapping_check.py`, output `mapping_check/mapping_out/mapping_check.json`.
- Steady-state Raman init and seeded GNLSE: jobs nlseed15, nlseed30 and nlseed60, `mapping_check/seeded_check.py` (code by Gemini job nlseed1, reviewed). Per-pass output without the field windows is in `mapping_check/mapping_out/seeded_summary.json`. The M1z runs reproduce the earlier M1 traces to 1e-13 THz.

Metric: s = least-squares scale of the baseline-subtracted Maxwell shift (M1 - M0) against the baseline-subtracted GNLSE shift (Gx - G0x) over all passes, through the origin. G0x is the f_R = 0 GNLSE with the same shock term as Gx. "final" is the same ratio at the last pass.

| T0 (fs) | M0 final (THz) | M1 - M0 final (THz) | s vs G1 (w = 1) | s vs mapped GNLSE | final, mapped | s vs mapped + `maxwell_1d` | final, `maxwell_1d` |
|---|---|---|---|---|---|---|---|
| 15 | -0.364 | -2.732 | 0.684 | 0.982 | 1.007 | 0.910 | 0.908 |
| 30 | -0.108 | -1.147 | 0.608 | 1.007 | 1.022 | 0.969 | 0.971 |
| 60 | -0.044 | -0.257 | 0.549 | 0.996 | 1.004 | 0.993 | 0.995 |

- The mapped GNLSE (gamma_override = 0.94 gamma, f_R = f_eff, w = 1) equals the w = 2/3 GNLSE to 6e-14 THz on every pass. This confirms the algebraic identity.
- The h_R check: the discrete ADE transfer function H_R,d(w, dt) differs from the analytic H_R(w) by 4e-6, 3e-7 and 4e-8 at w = 1/T0 (T0 = 15, 30, 60 fs). The discrete Raman ADE is not a cause.
- An earlier 2x-resolution pair at T0 = 30 fs (dx = 25 nm and 12.5 nm, older non-fast settings, jobs nlv2c30 and nlv2c30x2) gave s vs G1 = 0.605 and 0.603. The Maxwell resolution error on s is about 0.3 %.

## Reading
1. The mapping is the answer to within about 2 %: gamma_eff = (1 - f_R/3) gamma, f_eff = 2 f_R/(3 - f_R), same h_R, same launch I0.
   With the standard shock term, s = 0.982, 1.007 and 0.996 at T0 = 15, 30 and 60 fs.
2. s must be computed on baseline-subtracted traces.
   - Without subtraction, M1 includes the f_R-independent Maxwell offset M0 (-0.364, -0.108 and -0.044 THz at the last pass). M0 is already at -0.31, -0.11 and -0.046 THz at the first pass.
   - This offset made Maxwell appear to overshoot the w = 2/3 GNLSE by 1.13, 1.12 and 1.18 (through-origin M1 against G_2/3).
   - It also raised the through-origin scale of M1 against G1 to 0.79 and 0.69 at T0 = 15 and 30 fs. Baseline-subtracted, the scale is 0.68 and 0.61. It reaches 0.55 at 60 fs because the N = 0.97 launch broadens the pulse, and SSFS falls as T^-4.
3. Residual structure (mapped GNLSE, standard shock). An affine fit (M1 - M0) = a + b (Gmap - G0) gives:
   - a = +152, +20 and +2 GHz: Maxwell has a constant deficit that is present from the first pass.
   - b = 1.054, 1.032 and 1.007: the rate is slightly higher. At T0 = 15 fs only 4 passes are available.
4. Self-steepening coefficient, unseeded comparison.
   - The Maxwell shock factor 2 - n_g/n0 = -0.178 increases the baseline-subtracted GNLSE SSFS by 10.9 %, 5.3 % and 0.9 % at the last pass. For comparison, switching the shock term off (factor 0) increases the w = 1 GNLSE shift by 4.6 %, 3.1 % and 0.7 % (final pass, not baseline-subtracted).
   - From the sech launch, Maxwell does not show this increase: s drops to 0.910, 0.969 and 0.993.
   - So, launched from the same nominal sech, Maxwell's Raman shift is lower than the unidirectional GNLSE's by 9 %, 3 % and 0.7 %, roughly in proportion to 1/T0^2. Item 6 shows that this is a launch effect, not a propagation-model error.
5. Test A: Raman state initialised at steady state (`run_maxwell_pass_study(raman_init="steady")`, M1s). S^0 and S^-1 come from the discrete Raman ADE run over 10 T0 + 10 tau_2 of launched-pulse history.
   - It changes M1 by -52, -3.0 and +0.1 GHz at pass 1 (-38, -2.6 and +0.1 GHz at the last pass).
   - The constant deficit a falls from +152 to +90 GHz at 15 fs, from +20 to +16 GHz at 30 fs, and stays at +2 GHz at 60 fs.
   - The zero Raman state explains about a third of the deficit at 15 fs and little at longer T0.

   | T0 (fs) | s vs mapped GNLSE, M1z (zero S) | s vs mapped GNLSE, M1s (steady S) | s vs mapped + `maxwell_1d`, M1s |
   |---|---|---|---|
   | 15 | 0.982 | 1.003 | 0.929 |
   | 30 | 1.007 | 1.011 | 0.973 |
   | 60 | 0.996 | 0.995 | 0.993 |

6. Test B: GNLSE seeded with Maxwell's recorded pass-1 field (`gnlse_seed_from_maxwell`, `mapping_check/seeded_check.py`).
   - Each seeded GNLSE starts from the pass-1 field of one Maxwell run and propagates the remaining (n_passes - 1) L_dom. It uses the mapped parameters for M1 seeds and f_R = 0 for the M0 seed.
   - Compared quantity: Maxwell increments M(k) - M(1) against the seeded GNLSE shifts, which are measured from the seed's own centroid. The launch therefore drops out.
   - Columns: "raw" compares the M1 increments with the seeded GNLSE alone. "M0-subtracted" uses [M1(k) - M1(1)] - [M0(k) - M0(1)] against G_seed(M1) - G_seed(M0).

   | T0 (fs) | raw, `maxwell_1d` | raw, standard shock | M0-subtracted, `maxwell_1d` | M0-subtracted, standard shock |
   |---|---|---|---|---|
   | 15 | 0.990 | 1.093 | 0.973 | 1.078 |
   | 30 | 1.020 | 1.064 | 1.030 | 1.079 |
   | 60 | 1.005 | 1.007 | 1.034 | 1.038 |

   The values are the same for the M1z and M1s seeds to within 0.001.
   - With the derived Maxwell coupling (`maxwell_1d`), the seeded GNLSE reproduces Maxwell's Raman shift increments to within 1-2 % at every T0 (raw column). The standard shock term over-predicts them by 9 % and 6 % at 15 and 30 fs.
   - The M0-subtracted column is up to 3 % further from 1 at 30 and 60 fs. M0 keeps drifting after pass 1 (-51, +1.7 and +2.0 GHz from pass 1 to the last pass), while the M0-seeded GNLSE drifts by only -3.6, +0.1 and 0.0 GHz. At 60 fs this Maxwell-only drift is about 1 % of the increment. Subtracting it therefore adds an error rather than removing one.
7. Conclusion on the 1/T0^2 residual after tests A and B (revised by test C, item 8).
   - The residual comes from the launch, not from propagation. Once the pulse has passed through Maxwell once, the faithful unidirectional GNLSE (gamma_eff, f_eff, `maxwell_1d` coupling) predicts Maxwell's further SSFS to within 1-2 %.
   - The zero initial Raman state explains at most a third of the launch deficit, at 15 fs. The rest is in the pulse that Maxwell actually launches.
   - The nominal sech launch is not the GNLSE's initial condition, because the snapshot uses H = E/Z(n0), the quasi-static pole state at f0 and a spatial rather than temporal profile. This launch mechanism is inferred, not isolated.
   - The 2 % agreement of the unseeded, standard-shock comparison (item 1) is a cancellation: the wrong shock coefficient (+1) offsets the launch deficit.

8. Test C: exact spectral Maxwell launch and ablations (jobs nllaunch15, nllaunch30 and nllaunch60; `mapping_check/launch_check.py`; code by Gemini job nlspec1, reviewed; output `mapping_check/mapping_out/launch_T0_*fs.json`).
   - `launch="spectral"` builds the start state from the box's DFT modes k_m. Each mode gets w_m from the discrete dispersion, amplitude a_m = (2 v_g/L) E^(w_m) of the temporal target E0 sech(t/T0) cos(w0 t) at z_c, H_y = E/Z_d with the discrete Yee impedance Z_d = mu_0 (dx/dt) sin(w dt/2)/sin(k dx/2) at the stored H level t = -dt/2, and the per-mode discrete pole state chi_d(w_m) E.
   - Ablations switch one ingredient back to the old recipe: `spectral_hz0` (H = E/Z(n0) at t = 0), `spectral_pcarrier` (carrier-only pole state) and `spectral_spatial` (amplitudes from the spatial sech snapshot).
   - Raman state is steady in all M1 runs. The default (`snapshot`) launch is bit-identical to before.
   - Unit test: in a linear run the spectral launch reproduces the target probe trace on [0, 2 T0] to 1.5e-3 E0; the snapshot launch misses by 5.0e-2 E0.

   s of (M1 - M0) against the mapped GNLSE with the `maxwell_1d` coupling. The pass criterion was s within 2 % at every T0.

   | Launch | 15 fs | 30 fs | 60 fs | M0 at pass 1 (GHz), 15 / 30 / 60 fs |
   |---|---|---|---|---|
   | snapshot (old) | 0.929 | 0.973 | 0.993 | -313 / -110 / -46 |
   | spectral (exact linear) | 0.897 | 0.960 | 0.990 | -407 / -111 / -28 |
   | spectral_hz0 | 0.889 | 0.958 | 0.992 | -511 / -130 / -30 |
   | spectral_pcarrier | 0.934 | 0.975 | 0.992 | +61 / -13 / -9 |
   | spectral_spatial | 0.909 | 0.964 | 0.990 | -679 / -188 / -63 |

   - The pass criterion fails. The exact linear launch does not remove the short-pulse deficit, and no single launch ingredient explains it: every variant stays 7-11 % low at 15 fs and 2.5-4 % low at 30 fs.
   - So the conclusion of item 7 that the residual comes from the launch is wrong for the linear launch approximations. The residual arises during the first pass whatever the linear launch. The seeded test still holds: started from Maxwell's own pass-1 field, the `maxwell_1d` GNLSE tracks Maxwell to 1-2 %.
   - The first-pass difference is present without Raman. With the spectral launch, Maxwell's M0 pulse has a lower peak than G0 (`maxwell_1d`) after pass 1: 4 % at 15 fs, 0.2-1 % at 30 fs and none at 60 fs. Its centroid offset at pass 1 (-0.41, -0.11 and -0.03 THz) scales roughly as T0^-2, which is also how I0 scales.
   - A broader Maxwell pulse at the same energy lowers the SSFS rate (SSFS goes as T^-4). This is consistent with the rate deficit b = 0.88, 0.96 and 1.00 of the spectral launch.
   - Candidate causes at this point: Kerr (intensity-dependent) physics outside the unidirectional GNLSE, or the launch being only the linear eigenmode (at 15 fs, Delta n_NL / n0 = n2 I0 / n0 = 1.5 %). Items 9 and 10 test both: about half of the 15 fs deficit is the linear launch in the Kerr medium; the other half arises during propagation, and cascaded third-harmonic generation is only part of it.
   - `spectral_pcarrier` gives the smallest M0 offset. Its per-mode pole state is inconsistent, so this is most likely a partial cancellation rather than a better launch.

9. Test D: cause of the M0 pass-1 deficit. The tests are amplitude, resolution, third-harmonic and nonlinear-launch scans (Batch jobs nlk-*, one point per job; `mapping_check/kerr_check.py`, driver by Gemini job nlkerr1, reviewed; output `mapping_check/kerr_out/kerr_<tag>.json`).
   - Every point runs M0 (spectral launch, f_R = 0) against six GNLSE variants: G0 (standard shock), G0_ss0 (no shock), G0_mx (`maxwell_1d`), G0_mxd (discrete Yee coupling p_disc), G0_mx_q (`maxwell_1d` plus the cascaded-THG quintic term) and G0_mx_fine (dz/2, 2 N_T).
   - Amplitude scale a multiplies I0 (N = sqrt(a)); the GNLSE gets the same I0.
   - New launch option `--k-shift-soliton ks`: the box modes get frequencies from k_d(w_m) + ks gamma I0/2 = k_m. With ks = 1 the launch carries the wavenumber of the N = 1 soliton instead of the linear one.
   - Quantities at pass 1: peak = I_M0/I_G - 1 (Hilbert envelope as before); BL = the same with the Maxwell envelope band-limited to f < 2 f0, so third-harmonic ripple is excluded; dfc = centroid of M0 minus centroid of G.

   Amplitude scan (T0 = 15 fs, dx = 25 nm, Courant 0.9, against G0_mx):

   | a | peak, ks = 0 | BL, ks = 0 | dfc (THz), ks = 0 | peak, ks = 1 | BL, ks = 1 | dfc (THz), ks = 1 |
   |---|---|---|---|---|---|---|
   | 1e-4 | +0.0000 | +0.0000 | +0.089 | | | |
   | 0.25 | +0.0017 | -0.0015 | -0.054 | +0.0058 | +0.0031 | +0.112 |
   | 0.5 | -0.0018 | -0.0091 | -0.185 | +0.0094 | +0.0017 | +0.148 |
   | 1 | -0.0398 | -0.0629 | -0.417 | -0.0044 | -0.0302 | +0.250 |
   | 1.5 | -0.0605 | -0.1051 | -0.578 | -0.0049 | -0.0651 | +0.419 |

   Resolution scan (T0 = 15 fs, a = 1, ks = 0, against G0_mx):

   | dx (nm), Courant | peak | BL | dfc (THz) | p_disc(w0) | linear limit (a = 1e-4): peak |
   |---|---|---|---|---|---|
   | 25, 0.9 | -0.0398 | -0.0629 | -0.417 | 1.00316 | +0.0000 |
   | 12.5, 0.9 (dx and dt halved) | -0.0416 | -0.0656 | -0.416 | 1.00079 | +0.0008 |
   | 50, 0.9 (doubled) | -0.0323 | -0.0511 | -0.418 | 1.01277 | |
   | 25, 0.45 (dt halved) | -0.0410 | -0.0628 | -0.416 | 1.00312 | |

   SSFS scale s of (M1 - M0) against (Gmap - G0), both with `maxwell_1d` coupling; "+ q" adds the quintic term to both GNLSE runs:

   | T0 (fs), launch | s | s + q |
   |---|---|---|
   | 15, ks = 0 | 0.897 | 0.912 |
   | 15, ks = 0.626 | 0.934 | 0.949 |
   | 15, ks = 1 | 0.956 | 0.971 |
   | 30, ks = 0 | 0.960 | 0.966 |
   | 30, ks = 1 | 0.984 | 0.990 |
   | 60, ks = 1 | 0.996 | 0.998 |

   Readings:
   - Not linear, not the grid, not the GNLSE dispersion.
     - In the linear limit (a = 1e-4) the M0 peak equals the GNLSE peak to 0.0000 at dx = 25 nm and to 0.0008 at 12.5 nm.
     - At a = 1, halving dx and dt, doubling dx, or halving dt alone leaves dfc at -0.416 to -0.418 THz and the peak gap between -3.2 % and -4.2 %.
     - The GNLSE already uses the exact discrete k_d(w) at the Maxwell (dz, dt) (`solve_discrete_k_grid` in `solve_gnlse`), so no rerun with discrete dispersion was needed.
     - The discrete Yee coupling (G0_mxd) moves the peak gap only from -0.0398 to -0.0437.
     - The GNLSE grid is converged: G0_mx_fine changes the peak by at most 1e-6.
   - The deficit is Kerr physics. It vanishes in the linear limit and grows with amplitude (Hilbert peak gap -0.18 %, -3.98 % and -6.05 % at a = 0.5, 1 and 1.5; dfc -0.417 and -0.578 THz at a = 1 and 1.5).
     - It does not follow a single power of I0. It turns on sharply near N = 1 because the N = 1 pulse is sensitive to a small change of its effective N.
     - The low-amplitude dfc values are not usable. In the linear limit the Maxwell centroid drifts by +0.089 to +0.92 THz over 4 passes while the GNLSE stays at 0. The dispersing pulse outgrows the analysis window, so this is a window artifact. Only the a >= 1 (soliton) centroids are clean.
   - First cause (about half of the 15 fs deficit, item 10): a launch problem in the nonlinear medium.
     - Maxwell is an initial-value problem in t. Its launch fixes the spatial spectrum k_m and assigns the linear frequencies w(k_m). The GNLSE fixes the temporal spectrum at z = 0.
     - A soliton has nonlinear wavenumber gamma I0/2 at fixed w. At fixed k the same soliton therefore has its frequency lowered by v_g gamma I0/2. The linearly launched Maxwell pulse is a soliton at a red-shifted carrier with a different effective N.
     - Test: the ks = 1 launch moves the pass-1 centroid by +0.666 THz at 15 fs and +0.167 THz at 30 fs. The prediction v_g k_shift/2 pi gives ratios 0.995 and 0.999 (`kerr_out/soliton_shift_check.json`).
     - It removes 89 % of the Hilbert peak gap at 15 fs (-0.0398 to -0.0044) and raises s from 0.897 to 0.956.
     - The same holds at dx = 12.5 nm: peak -0.0079, dfc +0.251 THz.
     - The uniform-k soliton launch is only approximate. It overshoots the centroid (+0.250 THz at 15 fs, +0.056 at 30 fs, +0.014 at 60 fs; about T0^-2). ks = 0.626 zeroes the centroid (-0.0004 THz) but gives a lower s (0.934), so the centroid offset itself does not set s; the peak, through T^-4, does.
   - Second cause: cascaded third-harmonic generation from the instantaneous chi3 E^3 term.
     - Derivation: the locked third harmonic is E3 = kappa E1^3/dk with kappa = 9 w0^2 chi3/(8 k3 c^2) and dk = 3 k_d(w0) - k_d(3 w0) < 0. Its back-action (3/4) chi3 E1*^2 E3 changes the effective Kerr coefficient by r3 = |E3/E1| with sign(dk). Here r3 = -0.0116, -0.0029 and -0.0007 at 15, 30 and 60 fs: a self-defocusing correction proportional to I0.
     - Check: the measured 3 w0 energy fraction of M0 at pass 1 is 8.1e-5 against 7.2e-5 predicted for the locked wave at a = 1 (6.0e-6 against 4.5e-6 at 30 fs). The linear floor is 1e-11. At a = 0.25, 0.5 and 1.5 the measured fraction is 1.7e-6, 8.7e-6 and 4.1e-4 (predicted 4.5e-6, 1.8e-5 and 1.6e-4). The order of magnitude agrees; the steeper measured growth follows the compression of the pulse at higher N.
     - Adding the term to the GNLSE as R -> R + c5 |A|^4 with c5 = r3/I0 (scaled by (1 - f_R)^2/gamma_scale for the mapped Raman run) reduces the peak gap from -0.0398 to -0.0245 and raises s by 0.015 (0.897 to 0.912; 0.956 to 0.971 with the soliton launch).
     - The third harmonic also biases the Hilbert peak upward by its ripple. The band-limited gap is 2.3 % larger than the Hilbert gap at a = 1 (BL -0.0629 against -0.0398). Earlier peak comparisons (item 8) therefore understate the fundamental-peak deficit.
   - The Kerr-generated backward wave is negligible. The backward-fraction diagnostic has a linear floor of 8.92e-4 at dx = 25 nm and 4.74e-4 at 12.5 nm, so the floor is a staggering artifact. The Kerr term adds at most 6e-5 at a = 1 and 6.4e-4 at a = 1.5.
   - Verdict against the 2 % criterion at 15 fs: not met. With both identified corrections (soliton launch and the cascaded-THG quintic term), s = 0.971 at 15 fs, 0.990 at 30 fs and 0.998 at 60 fs.
     - The 30 and 60 fs cases now pass.
     - The quintic term alone, which is the only correction that belongs in the GNLSE, brings 15 fs only to 0.912.
     - The remaining 3 % at 15 fs is not a launch effect. Item 10 builds launches that match the GNLSE initial condition (pass-1 centroid offset 0.007 THz instead of +0.250 THz) and s stays at 0.965.

10. Test E: GNLSE-consistent launches (jobs nlgnl15, nlgnl30, nlgnl60, and nlgnlb15, nlgnlb30, nlgnlb60 for the band-limited fixed point; `mapping_check/gnl_launch_check.py`; code by Gemini job nlgnl1, reviewed; output `mapping_check/gnl_out/gnl_T*.json` and `.npz`; the `.npz` files (21 MB) are not committed, they are in `gs://cloud-code-511302-autoresearch/data/tut33/b3b0c6f0/` and `tutorials/03_nonlinear_and_time_varying_materials/03-03_soliton_maxwell_gnlse/tutorial_data.py fetch` restores them).
   - Both launches set each box mode's frequency from a nonlinear dispersion relation k_lab(w) = k_d(w) + psi(w - w0)/L instead of k_d(w_m) = k_m.
     - psi is the nonlinear phase, beyond linear dispersion, that the pulse spectrum gains over one box length L.
     - The mode amplitudes come from the launch envelope A0(T), with the Jacobian dw/dk_lab.
     - H at t = -dt/2, the per-mode Lorentz pole state and the steady Raman state then follow as in the spectral launch (item 8), with the new frequencies. The default launches are unchanged.
   - Launch (i), `gnl1`: A0 = sech. psi comes from one box transit of the `maxwell_1d` + quintic GNLSE, f_R = 0. This needs only a GNLSE run, so a tutorial reader can use it.
   - Launch (ii), `eig`: a Maxwell fixed point with f_R = 0, started from gnl1. Each iteration runs Maxwell for one pass and extracts the pass-1 envelope with absolute timing.
     - The envelope is band-limited to |Omega| < 0.8 w0, which removes the third harmonic.
     - psi is re-measured from the ratio of the output and input spectra.
     - The update mixes 0.5 of the time- and phase-aligned output into the input. The energy is pinned to the N = 1 sech and the spectral centroid to w0.
     - There are 10 iterations. The relative residual between aligned output and input falls from 0.083 to 0.0039 at 15 fs, from 0.033 to 0.0054 at 30 fs and from 0.012 to 0.0050 at 60 fs.
     - The GNLSE comparison runs start from the same A0, so both models solve the same initial-value problem.
   - Unit tests (all able to fail; 20 tests pass in the Gemini job's verification run, including the 15 existing tests, so the defaults are unchanged):
     - In the linear limit (I0 x 1e-4) gnl1 reproduces the linear spectral launch to < 1e-3 of the mode spacing. At full amplitude it differs by > 0.1 of the spacing.
     - For the ideal NLSE soliton the mode frequencies lie on the straight line w0 + (k_m - k0 - gamma I0/2)/beta1 to < 1e-2 of the mode spacing; the linear launch fails the same check.
     - The mode override is bit-identical to `launch="spectral"`, and a 1e-3 frequency mutation changes the trace.
     - The envelope round trip recovers a chirped pulse; dropping the exp(-i k0 L) carrier phase fails.
     - The alignment residual is < 1e-6.
   - Pass-1 quantities against the GNLSE started from the same A0: peak = Hilbert peak gap, BL = band-limited peak gap, dfc = centroid offset of M0 against G0_mx_q (THz). s and s + q are as in item 9, against the mapped GNLSE without and with the quintic term. "res" is the final M0 pass-1 residual against A0; it includes the third harmonic.

   | T0 (fs), launch | peak vs G0_mx | peak vs G0_mx_q | BL vs G0_mx | BL vs G0_mx_q | dfc (THz) | s | s + q | res |
   |---|---|---|---|---|---|---|---|---|
   | 15, gnl1 | -0.0276 | -0.0121 | -0.0489 | -0.0338 | -0.0270 | 0.940 | 0.956 | 0.084 |
   | 15, eig | -0.0181 | -0.0027 | -0.0371 | -0.0220 | +0.0072 | 0.950 | 0.965 | 0.014 |
   | 30, gnl1 | +0.0012 | +0.0035 | -0.0045 | -0.0022 | +0.0009 | 0.983 | 0.990 | 0.034 |
   | 30, eig | +0.0026 | +0.0049 | -0.0038 | -0.0015 | +0.0022 | 0.984 | 0.991 | 0.006 |
   | 60, gnl1 | +0.0020 | +0.0023 | +0.0003 | +0.0006 | -0.0001 | 1.002 | 1.004 | 0.012 |
   | 60, eig | +0.0025 | +0.0028 | +0.0010 | +0.0013 | +0.0002 | 1.006 | 1.007 | 0.005 |

   The eig rows are the band-limited runs (`gnl_T*_bl.json`). Without the band limit (`gnl_T*.json`, eig block), s + q = 0.966, 0.991 and 1.007, and the iteration stalls near the third-harmonic level at 15 fs (residual 0.011).

   Readings:
   - The launch is now matched. At 15 fs the pass-1 centroid offset falls from -0.417 THz (linear launch) and +0.250 THz (ks = 1) to +0.007 THz (eig). The Hilbert peak gap against G0_mx_q falls to -0.3 %.
   - s does not follow. At 15 fs s + q = 0.956 (gnl1) and 0.965 (eig), against 0.971 for the cruder ks = 1 launch (item 9). The 2 % criterion still fails at 15 fs. It passes at 30 and 60 fs for both launches, with and without the quintic term.
   - The remaining 15 fs deficit appears during propagation, not at the launch.
     - Started from Maxwell's own fixed point (band-limited M0 pass-1 peak 0.999 of the input), the GNLSE pulse does not stay fixed. G0_mx_q reaches 1.021 and G0_mx 1.037 of the input peak after one pass.
     - Started from the sech (gnl1), Maxwell's band-limited peak falls to 0.950 of the input, against 0.983 (G0_mx_q) and 0.999 (G0_mx).
     - So at 15 fs the two models have different stationary pulses. The quintic term closes a third (gnl1) to two-fifths (eig) of the peak difference.
     - At 30 and 60 fs the same differences are below 0.5 %.
   - Budget at 15 fs (s against the `maxwell_1d` mapped GNLSE without the quintic term):
     - Linear launch 0.897. Matched launch 0.950, so the launch accounts for 0.053.
     - The quintic term adds 0.015 (0.965).
     - About 0.035 remains. It lies in the propagation model, at 3 optical cycles. It is not the launch, the grid (item 9) or the initial Raman state (item 5).
   - Candidates: the unidirectional reduction behind `maxwell_1d` (Kerr-induced backward wave), higher-order cascaded terms beyond the locked third harmonic, and the slowly-varying-envelope limit of the GNLSE nonlinear operator at T0 = 3 cycles. Item 11 rules out the envelope limit (a field-resolved forward model reproduces the GNLSE, not Maxwell). Item 12 locates the deficit in the unidirectional reduction: the forward models drop the backward-projected field that is locked to the pulse.
   - For a tutorial, launch (i) is the recommended launch. It costs one GNLSE transit and gives s within 2 % at 30 and 60 fs. At 15 fs it is within 4.4 % (with the quintic term).

11. Test F: field-resolved forward Maxwell equation (FME), no envelope (Batch jobs nlfwd15g, nlfwd15e, nlfwd15dz, nlfwd30g, nlfwd30e, nlfwd60g, nlfwd60e, nlfwd60m, and nlfwda0p5, nlfwda0p75, nlfwda1p5 with the Maxwell launches nlgnlb0p5, nlgnlb0p75, nlgnla1p5; `mapping_check/fwd_field.py`, `mapping_check/fwd_field_check.py`, `test_forward_field.py`; code by Gemini job nlfwd1, reviewed; output `mapping_check/fwd_out/fwd_<tag>.json`, Maxwell amplitude scan `mapping_check/gnl_out/gnl_T15_a<a>.json`).
   - Purpose: the `maxwell_1d` GNLSE makes two reductions, unidirectional propagation and the envelope (cycle-averaged) nonlinearity. The FME keeps the first and drops the second. If the FME agrees with Maxwell at 15 fs, the envelope reduction causes the deficit of item 10. If it agrees with the GNLSE instead, the cause is outside every forward model.
   - Derivation (1D host, E = E_x(z, t), time dependence exp(+i w t)):
     - Maxwell gives d_z^2 E = mu_0 d_t^2 D with D = eps_0 eps_lin E + P_NL and P_NL = eps_0 chi3 [(1 - f_R) E^2 + f_R h_R conv E^2] E, the real-field law of `KerrMaterial`. In frequency: d_z^2 E^ + k^2(w) E^ = -mu_0 w^2 P^_NL.
     - Write E^ = F exp(-i k z) + B exp(+i k z). Dropping the backward wave B and d_z^2 F gives d_z E^ = -i k E^ - i C(w) P^_NL with C(w) = mu_0 w^2 / (2 k(w)) = w / (2 eps_0 c n(w)). The dropped terms are of relative order Delta n_NL / n.
     - On the Yee grid, linearising the discrete operator (4/dz^2) sin^2(k dz/2) about k_d instead gives C_yee(w) = mu_0 (2/dt)^2 sin^2(w dt/2) dz / (2 sin(k_d dz)). It tends to C as dz, dt -> 0. At w0 it is p_disc(w0) = 1.0032 times the continuous value (item 9).
     - The model integrates X(z, w) = rfft E(z, T) in the frame T = t - beta1 z with Lin = -i (k_d(w) - w beta1), the discrete k_d at the Maxwell dz and dt, by RK4 in the interaction picture. P_NL is evaluated from the real E(T) on the GNLSE time grid (dT = 0.061 fs). The Raman term acts on E^2 with the Maxwell f_R = 0.18 and h_R, so no gamma_eff / f_eff mapping is used. Spectral support: the upper polariton passband up to 4 f0, excluding the band edge where n_d < 0.25 n0.
     - Neither the 3/4 factor nor a shock term is put in. The 3/4 comes from E^3 at the fundamental. The shock term comes from the w dependence of C: d ln C / d ln w = 2 - w k'/k = 2 - n_g/n, so C(w)/C(w0) = 1 + (2 - n_g/n0)(w - w0)/w0 + ..., the `maxwell_1d` prefactor of item 4. Third-harmonic generation and its back-action (the quintic term of item 9) are also contained, through C(3 w0) and E^3.
   - Checks of the model:
     - Linear limit (chi3 = 0, one pass, 15 fs): reproduces the GNLSE discrete-dispersion propagation to a relative L2 error < 1e-6 (`test_fwd_linear_limit_and_mutation`). With the continuous k(w) instead of k_d the error exceeds 1e-3.
     - Invariant: for f_R = 0 with C = mu_0 w^2/(2 k_d) the 1D Poynting flux sum (k_d/w)|X|^2 is conserved; after 4 passes at 15 fs it changes by 4.6e-12.
     - Step size: halving dz at 15 fs changes none of the table quantities in the 4th decimal (`fwd_T15_eig_dzhalf.json`).
     - The shock factor emerges. From the same eig launch, a straight-line fit of the last-pass intensity-centroid drift against the GNLSE shock factor (no shock, `maxwell_1d`, standard: 0, 2 - n_g/n0 = -0.178, 1) gives the FME (continuous C) an implied factor of -0.198, -0.184 and -0.180 at 15, 30 and 60 fs. The control with the constant-index coupling w/(2 eps_0 c n0) gives 0.926, 0.979 and 0.994, i.e. the standard factor 1. With C_yee (log slope -0.161 at w0) the implied factor is -0.174, -0.158 and -0.153.
     - 60 fs, against the `maxwell_1d` + quintic GNLSE from the eig launch (continuous C): pass-1 peak gap +0.0012 and band-limited gap -0.0001, against +0.0028 and +0.0013 for Maxwell; s of (U1 - U0) against (Gmap_mx_q - G0_mx_q) = 0.999, against 1.007 for Maxwell. All three are inside the Maxwell agreement, also for the gnl1 launch. With C_yee the gaps also pass but s = 1.014 does not, because C_yee carries the 0.3 % larger nonlinear coefficient that the GNLSE does not have.
     - Mutation: C x 4/3 (the 3/4 factor removed) gives a pass-1 peak gap of +0.109 and s = 3.2 at 60 fs and fails every check.
   - Results. U0/U1 = FME with f_R = 0 / 0.18, launched from the same envelope A0 as the Maxwell runs M0/M1 of item 10. Gaps are pass 1, M0 against U0. s(M/U) = least-squares scale of (M1 - M0) on (U1 - U0) over all passes. The last two columns compare the FME with the GNLSE (band-limited gap of U0 against G0_mx_q; s of (U1 - U0) against (Gmap_mx_q - G0_mx_q)). Continuous C; C_yee in brackets.

   | T0 (fs), launch | peak gap M0/U0 | BL gap M0/U0 | s(M/U) | s(M/G), item 10 | BL gap U0/G0_mx_q | s(U/G) |
   |---|---|---|---|---|---|---|
   | 15, gnl1 | -0.027 (-0.032) | -0.033 (-0.036) | 0.963 (0.955) | 0.956 | -0.001 (+0.002) | 0.992 (1.001) |
   | 15, eig | -0.019 (-0.023) | -0.021 (-0.024) | 0.965 (0.956) | 0.965 | -0.001 (+0.002) | 1.001 (1.010) |
   | 30, gnl1 | -0.001 (-0.003) | -0.002 (-0.004) | 0.993 (0.980) | 0.990 | -0.000 (+0.002) | 0.997 (1.010) |
   | 30, eig | -0.000 (-0.003) | -0.001 (-0.003) | 0.991 (0.978) | 0.991 | -0.000 (+0.002) | 0.999 (1.013) |
   | 60, gnl1 | +0.001 (-0.000) | +0.001 (-0.000) | 1.005 (0.990) | 1.004 | -0.000 (+0.001) | 0.999 (1.014) |
   | 60, eig | +0.002 (+0.001) | +0.001 (+0.000) | 1.009 (0.994) | 1.007 | -0.000 (+0.001) | 0.999 (1.014) |

   - Verdict on the envelope reduction: it is not the cause. At 15 fs (3 optical cycles) the FME and the `maxwell_1d` + quintic GNLSE agree on the Raman shift to 0.1 % (s = 1.001) and on the band-limited pass-1 peak to 0.1 %. Maxwell differs from both by the same amount: s(M/U) = 0.965 equals s(M/G) = 0.965, and the band-limited peak gap is -2.1 % against the FME. The GNLSE with the quintic term is therefore an accurate reduction of the forward field equation even at 3 cycles.
   - Test of Kerr-induced backward coupling, 15 fs eig launch at amplitude a = 0.5, 0.75, 1 and 1.5 (I0 scaled by a, Maxwell eig iteration redone at each a; continuous C):

   | a | peak gap M0/U0 | BL gap M0/U0 | s(M/U) | s(U/G) | M0 backward fraction (max) | eig residual |
   |---|---|---|---|---|---|---|
   | 0.5 | +0.009 | +0.008 | 0.967 | 1.044 | 6.1e-4 | 0.096 |
   | 0.75 | -0.005 | -0.008 | 0.973 | 1.000 | 7.5e-4 | 0.050 |
   | 1 | -0.019 | -0.021 | 0.965 | 1.001 | 8.6e-4 | 0.014 |
   | 1.5 | -0.016 | -0.020 | 0.950 | 1.005 | 1.24e-3 | 0.012 |

     - The a = 0.5 Maxwell launch needed `--power-floor 1e-4`; the default 1e-6 gave a non-monotonic k_lab (job nlgnla0p5 failed). At a = 0.5 and 0.75 the pulse is not a soliton and the eig iteration did not converge (residual column), so the launches there are only approximately matched; both models still start from the same A0.
     - The peak gap grows with amplitude and changes sign between a = 0.5 and 0.75, so part of the M0 peak difference is Kerr-dependent. The Raman deficit is not: s(M/U) is 0.967, 0.973, 0.965 and 0.950, with no trend toward 1 as a falls by a factor 3. A backward-wave coupling is at least first order in Delta n_NL, which is proportional to a, so it would have to shrink by about 3 from a = 1.5 to 0.5.
     - The Maxwell backward fraction rises from 6.1e-4 to 1.24e-3 over the scan, against the 8.9e-4 linear floor at dx = 25 nm (item 9). It stays at the 1e-3 level.
     - Conclusion: a free backward-travelling wave does not explain the 15 fs Raman deficit. The deficit is 3-5 % at every amplitude tested. The inference drawn here, that the deficit lies in how the Maxwell grid realises the nonlinear response, was wrong: item 12 shows that the FIT update is exact and that the deficit is the locked backward-projected field, which the FME drops. The a = 0.5 and 0.75 launches are not converged solitons, so the flat s(M/U) there was weak evidence against amplitude scaling.
   - A second, independent Maxwell-FME difference: the third-harmonic energy fraction of M0 at pass 1 is 0.69-0.78 of the FME's at every amplitude and pulse length (8.8e-5 against 1.27e-4 at 15 fs, 6.1e-6 against 8.7e-6 at 30 fs, 4.0e-7 against 5.5e-7 at 60 fs; 2.6e-6/3.3e-6, 3.1e-5/4.2e-5 and 3.9e-4/5.6e-4 at a = 0.5, 0.75 and 1.5). The FME uses the same k_d(3 w0) as Maxwell. Item 12 shows that this is not a weaker drive: the Maxwell locked third harmonic equals the exact lattice Green function (it is 1.19 times the forward-only one), and the in-band energy difference comes from the free third-harmonic wave, which differs between Maxwell's initial-value problem in t and the FME's in z.
   - Next steps: (i) derive the discrete transfer function of the FIT Kerr/Raman update at w0, 3 w0 and Omega ~ 1/T0 and compare it with C(w) and H_R; (ii) a Raman-only Maxwell test (weak probe, f_R = 1) that measures the Raman gain at Omega ~ 1/T0 against the FME; (iii) repeat the 15 fs eig comparison at dt/2 only, which changes the time discretisation but not k_d.

12. Test G: exact lattice references for the FIT Kerr/Raman update, and the locked backward-projected field (Batch jobs nllatfull, nlbf15e, nlbf15g, nlbf30e, nlbf30g, nlbf60e, nlbf60g, nlbfa05, nlbfa075, nlbfa15; `mapping_check/lattice_kerr_check.py`, `test_lattice_kerr.py`, the `backward_locked` option of `mapping_check/fwd_field.py` and `--backward-locked` of `fwd_field_check.py`; code by Gemini jobs nllat1 and nlbfme1, reviewed; output `mapping_check/lattice_out/lattice_full.json`, `mapping_check/bfme_out/fwd_<tag>.json`).
   - Purpose: item 11 left two Maxwell-FME differences (s = 0.965 at 15 fs; third-harmonic energy 0.69-0.78 of the FME's). Either the FIT update realises the nonlinear response with a bias, or the forward models leave out a piece of exact Maxwell. The tests below isolate one piece each.
   - Code reading (`_one_step_nonlinear`, unchanged on develop apart from the chi2 path through `_solve_local_poly`): the update solves D^(n+1) - D^n = dt curl H^(n+1/2) with D^n = eps_0 [eps_inf E^n + P_L^n + chi3 ((1 - f_R)(E^n)^2 + f_R S^n) E^n], all at the integer level n. The Lorentz ADE is driven by E^n only (it does not see P_NL, which is correct for D = eps_inf E + P_L(E) + P_NL). The normalisation is eps_0 chi3 E^3 (not eps_0 eps_inf chi3). The Raman ADE is centred at n with source (E^n)^2, so S = H_d * E^2 on the lattice with no time shift. Eliminating H, each (w, K) component obeys W(w)^2 (eps_d(w) E + p_NL)/c^2 = Q(K)^2 E with W = (2/dt) sin(w dt/2), Q = (2/dz) sin(K dz/2): a polarisation component p drives the locked field E = W^2 p / (c^2 Q^2 - W^2 eps_d).
   - Method: `SolverFIT3D` on a 1D periodic box (E_x only, as in the soliton runs), single spatial Fourier modes launched as exact lattice eigenmodes (E, H at -dt/2, Lorentz and Raman states). Complex mode amplitudes c_K(t) are fitted with tones by variable projection. Every prediction is closed form; each has deliberately wrong variants that must fail.
   - T1, locked third harmonic (f_R = 0, chi3 A^2 = 1e-5 with the Lorentz host, 1e-6 without; relative error of the complex amplitude):

   | host | exact lattice Green | P_NL one step lagged | continuum Green | eps_inf chi3 normalisation | forward-only (FME) | abs(E3_meas / E3_fwd) |
   |---|---|---|---|---|---|---|
   | Lorentz | 2.4e-8 | 0.282 | 0.0162 | 0.746 | 0.189 | 1.189 |
   | none (n = 1.5) | 0.0 (below fit noise) | 0.281 | 1.13 | 0.556 | - | - |

     - The Maxwell third harmonic is exactly the lattice Green function. It is 1.19 times the forward-only locked amplitude: the exact Green function 1/(K^2 - k3^2) = 1/((K - k3)(K + k3)) has K + k3 instead of 2 k3 (continuum value 2 k3/(3 k1 + k3) = 1.137; the lattice value is larger).
     - So the lower third-harmonic energy of Maxwell in item 11 is not a weak drive. Derived (not separately tested): the free third-harmonic wave differs between the two initial-value problems. In Maxwell (t-problem) it sits at the frequency of wavenumber 3 k1, about 2.3 f0, outside the [2.5, 3.5] f0 band of `th_fraction`; in the FME (z-problem) it sits at 3 f0, inside the band. With the locked factor included, the band ratio M0/U0 falls to 0.48-0.61 (bfme_out), consistent with Maxwell counting only the locked wave.
   - T2, self-phase modulation at fixed K (relative error of the frequency shift w - w_lin; chi3 A^2 = 0.0875 reproduces the 15 fs soliton peak, Delta n/n0 = 1.46 %):

   | f_R | chi3 A^2 | exact lattice | forward relation, Yee coupling | forward, continuous coupling | Raman weight 1 instead of 2/3 | no 3/4 | eps_inf normalisation |
   |---|---|---|---|---|---|---|---|
   | 0 | 1e-4 | 3.6e-8 | +8.3e-6 | -3.4e-3 | - | 0.250 | 0.746 |
   | 0 | 0.03 | 7.9e-5 | +2.5e-3 | -8.7e-4 | - | 0.249 | 0.742 |
   | 0 | 0.0875 | 6.0e-4 | +7.1e-3 | +3.8e-3 | - | 0.246 | 0.736 |
   | 0.18 | 1e-4 | 2.6e-8 | +7.8e-6 | -3.4e-3 | 0.060 | 0.225 | 0.746 |
   | 0.18 | 0.0875 | 4.3e-4 | +6.7e-3 | +3.4e-3 | 0.059 | 0.222 | 0.736 |
   | 1 | 1e-4 | 1.5e-8 | +5.5e-6 | -3.4e-3 | 0.334 | - | 0.746 |
   | 1 | 0.0875 | 4.3e-5 | +4.8e-3 | +1.5e-3 | 0.331 | - | 0.739 |

     - The exact lattice relation c^2 Q^2 = W^2 [eps_d + Re(p1/A)] (including the cascaded third-harmonic back-action) holds to 4e-8 at small amplitude and to 6e-4 at the soliton amplitude, where the truncated O(A^6) cascaded terms remain. No host: 3.9e-5 at 1e-4.
     - Effective gamma: shift(f_R = 0.18)/shift(f_R = 0) = 0.93993 measured against 0.93993 predicted (1 - f_R/3 + f_R Re H_d(2 w0)/3); 0.66628 against 0.66626 for f_R = 1. The mapping gamma_eff = (1 - f_R/3) gamma of this note is what Maxwell does.
     - The forward (FME/GNLSE) dispersion relation K = k_d + G p1/A, which is linear in the index change, overestimates the nonlinear shift by 7.1e-3 at the soliton amplitude (Yee coupling; 6.7e-3 with f_R = 0.18). This is the missing O(Delta eps^2) term of k = (w/c) sqrt(eps + Delta eps): relative size Delta eps/(4 n^2) = Delta n/(2 n0) = 7.3e-3 at Delta n/n0 = 1.46 %.
   - T3, Raman gain of a weak Stokes probe (f_R = 1, chi3 A_p^2 = 0.02, Lorentz host, q = 1..8 box modes, Omega = 16-122 Trad/s): the measured complex Stokes frequency agrees with the root of the 2x2 (Stokes + anti-Stokes) lattice determinant to 1e-4-4e-4 for q = 2-7, 1.1e-3 for q = 8 and 4.9e-3 for q = 1 (the slowest growth, fit residual 2e-3 on the anti-Stokes mode). Measured growth rates 0.82-1.54e12 1/s match the prediction (q = 4: 1.5422e12 against 1.5429e12). The conjugate H_d (wrong sign convention) misses by 1.0-1.7. The Stokes-only root misses by 3-49 %: the anti-Stokes coupling is not negligible. The continuous H_R gives the same rel_err as H_d to 1e-5, so the time sampling of the Raman ADE is not a cause. The direct Raman-state check (S mode at q kappa against H_d(-Omega)(A_p/2)(A_s + B)) holds to 9e-5-6.8e-4 for q = 2-8, and the one-step-lagged S misses by 2.8e-3-9.4e-3; at q = 1 neither passes (5.1e-3 and 6.3e-3), a fit limit.
   - Verdict on the solver: no bias. The FIT Kerr/Raman update realises the exact lattice equations for the third harmonic, the SPM shift (including the 2/3 Raman weight and gamma_eff) and the Raman gain. No change to `wakis/nonlinear.py` is needed.
   - The cause of the 15 fs deficit: the forward reduction. The exact 1D split E = F + B has a backward-projected part driven by P_NL. Its particular solution B = -C P / (K + k) is locked to the pulse (not a backward-travelling wave, and below the 8.9e-4 floor of the backward-fraction diagnostic). The FME and GNLSE drop it. It supplies the O(Delta eps^2) SPM term (-Delta n/(2 n0) = -0.73 % of the Kerr strength at the 15 fs peak) and the 2 k3/(K + k3) factor of the locked third harmonic. Since the peak index change of an N = 1 soliton is Delta n = n2 I0 = 1/(k_vac L_D), both scale as T0^-2, like the deficit (Delta n/n0 = (3/8) chi3 A^2/n0^2 = 1.46 % at 15 fs).
   - BFME: the FME with B = -C(w) P(E)/(K(w) + k_d(w)) added to the field that drives P_NL and that is output, K(w) = h k0d + b1 (w - h w0) near odd harmonic h, solved by 3 fixed-point iterations. Tests: bit-identical when off; CW nonlinear wavenumber equal to k_d (sqrt(1 + Delta eps/n_d^2) - 1) to < 3e-4 (FME misses by > 3e-3); locked third-harmonic ratio BFME/FME = 2 k3/(3 k1 + k3) to < 1e-3. Results (same Maxwell M0/M1 and launches as items 10-11; s(M/U) is item 11's metric; continuous coupling, Yee coupling in brackets):

   | T0 (fs), launch | peak gap M0/U0 | BL gap M0/U0 | s(M/U), BFME | s(M/U), FME (item 11) | s(M/G_qb) | s(M/G_q) (item 10) |
   |---|---|---|---|---|---|---|
   | 15, gnl1 | -0.002 (-0.007) | -0.006 (-0.009) | 0.995 (0.986) | 0.963 (0.955) | 0.971 | 0.956 |
   | 15, eig | +0.005 (+0.001) | +0.006 (+0.003) | 0.997 (0.988) | 0.965 (0.956) | 0.981 | 0.965 |
   | 30, gnl1 | +0.003 (+0.000) | +0.002 (+0.000) | 1.007 (0.994) | 0.993 (0.980) | 0.996 | 0.990 |
   | 30, eig | +0.003 (+0.001) | +0.003 (+0.001) | 1.006 (0.993) | 0.991 (0.978) | 0.997 | 0.991 |
   | 60, gnl1 | +0.001 (+0.000) | +0.001 (+0.000) | 1.009 (0.994) | 1.005 (0.990) | 1.005 | 1.004 |
   | 60, eig | +0.002 (+0.001) | +0.002 (+0.001) | 1.013 (0.998) | 1.009 (0.994) | 1.009 | 1.007 |

   Amplitude scan at 15 fs, eig launch:

   | a | BL gap M0/U0, BFME | s(M/U), BFME | s(M/U), FME (item 11) | s(M/G_qb) |
   |---|---|---|---|---|
   | 0.5 | +0.008 (+0.008) | 0.973 (0.966) | 0.967 (0.960) | 1.011 |
   | 0.75 | +0.003 (+0.001) | 0.995 (0.986) | 0.973 (0.965) | 0.982 |
   | 1 | +0.006 (+0.003) | 0.997 (0.988) | 0.965 (0.956) | 0.981 |
   | 1.5 | +0.040 (+0.037) | 0.994 (0.989) | 0.950 (0.945) | 0.978 |

     - The criterion is met at 15 fs: s(M/U) = 0.997 (eig) and 0.995 (gnl1) with the continuous coupling, 0.988 and 0.986 with the Yee coupling, against 0.965 and 0.963 without the locked field. The band-limited pass-1 peak gap falls from -2.1 % (item 11) to +0.6 % (+0.3 % Yee).
     - The correction acts where the deficit was: it moves s by +3.2 % at 15 fs, +1.4 % at 30 fs and +0.4 % at 60 fs (eig, continuous), and it closes the s deficit at a = 0.75 and 1.5 as well. At a = 1.5 the peak is not closed: the band-limited gap changes sign, from -2.0 % (item 11) to +4.0 %. At a = 0.5 (no soliton, unconverged eig launch, residual 0.096) s stays at 0.973.
     - At 30 and 60 fs the BFME with the continuous coupling now overshoots slightly (1.006-1.013), and the Yee-coupled BFME, which is the lattice-consistent one, gives 0.986-0.998 at every T0 (within 1.4 %). The Yee coupling should be the default for comparisons with FIT.
     - Envelope counterpart: the GNLSE with quintic coefficient c5_disc 2 k3/(3 k1 + k3) - n2/(2 n0) (G_qb) gives s(M/G_qb) = 0.981 (eig) and 0.971 (gnl1) at 15 fs, against 0.965 and 0.956 with c5_disc alone. It reproduces about half of the BFME correction (s(U/G_qb) = 0.984 at 15 fs eig, continuous): the quintic term treats the sqrt correction as instantaneous and Kerr-only, which is an approximation for the Raman part and the pulse shape.
   - What this changes: the tutorial and any GNLSE/FME comparison of a strongly nonlinear Maxwell run (Delta n/n0 above ~0.5 %) must include the locked backward-projected field, or state the O(Delta n/(2 n0)) bias. The 15 fs deficit was a modelling gap of the forward reductions, not a FIT error.
   - Limits: only the 1D plane-wave case and this Lorentz host were tested. K(w) for the locked field assumes the pulse spectrum near each harmonic moves at the pump group velocity. The free third-harmonic explanation of the th_fraction difference is derived, not measured.

## Mapping for the tutorial
To obtain an envelope-equivalent Raman fraction f_env in Maxwell, set f_R (Maxwell) = 3 f_env / (2 + f_env) and launch with gamma_eff = (1 - f_R/3) gamma. For f_env = 0.18 this gives f_R = 0.248 and gamma_eff = 0.917 gamma.

## Limits
- T0 = 15 fs is 3 optical cycles. The envelope approximation is weak there, and the launch residual (items 4-7) is largest there.
- At 15 fs about half of the residual comes from launching a linear eigenmode into the Kerr medium (items 9 and 10). The other half arises during propagation: from the same input pulse, the GNLSE and Maxwell disagree on the pass-1 peak by 2 to 5 %. The cascaded-THG quintic term removes part of it (item 9). With a matched launch and the quintic term s = 0.965. The remaining 3.5 % is not the envelope reduction (item 11). It is the locked backward-projected field that every forward model drops (item 12): adding it to the field-resolved model gives s(M/U) = 0.997 (continuous coupling) and 0.988 (Yee coupling) at 15 fs.
- The `maxwell_1d` coupling assumes unidirectional plane-wave propagation and uses the discrete k_d(w). It omits the discrete-grid form of the coupling coefficient, an O((k dx)^2) effect of 0.3 % in the nonlinear coefficient at 40 cells per wavelength (p_disc(w0) = 1.0032); in the field-resolved model it changes s by about 1 % (item 11).
- s is a single scale. In the unseeded comparisons it mixes the deficit present from pass 1 with the rate difference (item 3). The seeded comparison (item 6) separates them.
- Only the Lorentz host of this study was tested. The shock factor 2 - n_g/n0 is host-specific; it is 1 only when n_g = n0.

## References
- K. J. Blow and D. Wood, "Theoretical description of transient stimulated Raman scattering in optical fibers," IEEE J. Quantum Electron. 25(12), 2665-2673 (1989), doi:10.1109/3.40655 (Crossref-verified).
- K. J. Hollenbeck and C. D. Cantrell, "Multiple-vibrational-mode model for fiber-optic Raman gain spectrum and response function," J. Opt. Soc. Am. B 19(12), 2886 (2002), doi:10.1364/JOSAB.19.002886 (Crossref-verified).
- Melchert f_R = 0.20 convention: [reference to verify; not found in Crossref by bibliographic search].
- The cycle-average and shock-factor derivations above are first-principles derivations, without literature citations. The frequency-dependent shock time in fibre GNLSE models has prior art, which has not yet been checked against a primary source.

## Corrections
- An earlier handback stated the v1 final difference as -2.45 THz. The correct value is M1 - G1 = +2.45 THz at 24 L_D (M1 = -4.84 THz, G1 = -7.29 THz).
