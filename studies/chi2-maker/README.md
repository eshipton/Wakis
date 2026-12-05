# Chi(2) Maker-Fringe Lattice Green's-Function Diagnostics

## Overview

`maker_diagnostics.py` reproduces the 1D dispersive-slab second-harmonic generation
(SHG) Maker-fringe setup of `tests/test_141_chi2_edge.py::test_maker_fringes_dispersive_slab`
and compares the lock-in complex second-harmonic amplitude $a_2(z_m)$ against:

1. **1D lattice Green's-function sum** (`wakis.chi2.shg_lattice_green_sum_m`):
   $$\frac{a_{2, m}}{a_{1, m}^2} = -i \kappa_{\mathrm{sh}} S_m, \qquad
   S_m = \Delta z \left[ \frac{1 - e^{-i \Delta k \Delta z (m + 1)}}{1 - e^{-i \Delta k \Delta z}}
   + \frac{e^{-i \sigma}}{1 - e^{-i \sigma}} \right],$$
   with $\Delta k = k_2 - 2 k_1$, $\sigma = (k_2 + 2 k_1) \Delta z$, and 0-based slab node
   index $m \ge 0$ at $z_m = (m + 1/2) \Delta z$.
2. **Slowly-varying-envelope approximation (SVEA)**:
   $$a_{2, \mathrm{SVEA}}(z) = -i \kappa_{\mathrm{sh}} a_1^2 \frac{\sin(\Delta k z / 2)}{\Delta k / 2} e^{-i \Delta k z / 2},$$
   which omits the backward-generated (bound-wave) sum over $j > m$ and differs from the
   full 1D boundary-value solution at $z = L_c$ by the resolution-independent model ratio
   $\sim \Delta k / (2 (k_2 + 2 k_1))$.

## Usage

```bash
python studies/chi2-maker/maker_diagnostics.py --out /tmp/m.json
python studies/chi2-maker/maker_diagnostics.py --window hann --entry matched --out /tmp/m_matched.json
```

Parameters (`run(cpw=40, delta_eps=0.79, extra_periods=0, n_avg=6, window="rect", entry="bg_eps2")`):

- `--cpw`: cells per fundamental continuum wavelength at $f_0$ (default `40`).
- `--delta-eps`: Lorentz pole strength $\Delta\varepsilon$ at $3 f_0$ (default `0.79`).
- `--extra-periods`: additional fundamental periods before the lock-in window starts (default `0`).
- `--n-avg`: lock-in window length in fundamental periods (default `6`).
- `--window`: `"rect"` or `"hann"` (periodic Hann window normalised for unit pure-tone gain).
- `--entry`: `"bg_eps2"` (background $\varepsilon_2$) or `"matched"` (linear `DispersiveMaterial` with identical pole on $-10 \Delta z < z < 0$).
- `--out`: path to output JSON file.

## Diagnostic results (Cloud Batch job `chi2-maker-sweep2`, `bash studies/chi2-maker/sweep.sh`)

One factor varied at a time from the test set-up (40 cells per wavelength, Lorentz `delta_eps = 0.79`, rectangular
6-period window, background `eps2`). Errors are the max relative amplitude error at the planes nearest `Lc`;
phases are the max lock-in phase residual on planes with `z < 2 Lc`, `|a2| > 0.2 max`. JSON in `results/`.

| Run | Factor | `Lc/dz` | err vs lattice | err vs SVEA | `dk/(2(k2+2k1))` | phase vs lattice [rad] | phase vs SVEA [rad] |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | test set-up | 117.2 | 1.07e-4 | 1.966e-2 | 2.04e-2 | 1.1e-3 | 0.039 |
| later12 | window 12 periods later | 117.2 | 5.5e-5 | 1.968e-2 | 2.04e-2 | 5.8e-4 | 0.039 |
| later24 | window 24 periods later | 117.2 | 6.5e-6 | 1.969e-2 | 2.04e-2 | 4.9e-4 | 0.039 |
| avg12 | 12-period rectangular window | 117.2 | 1.43e-4 | 1.983e-2 | 2.04e-2 | 5.8e-4 | 0.038 |
| hann12 | 12-period Hann window | 117.2 | 3.2e-6 | 1.968e-2 | 2.04e-2 | 5.2e-5 | 0.038 |
| matched | entry face index matched at w and 2w | 117.2 | 2.3e-4 | 1.954e-2 | 2.04e-2 | 2.7e-3 | 0.041 |
| cpw20 | 20 cells per wavelength | 51.5 | 1.41e-4 | 1.969e-2 | 2.31e-2 | 2.0e-3 | 0.039 |
| cpw60 | 60 cells per wavelength | 180.2 | 7.6e-5 | 1.969e-2 | 2.00e-2 | 1.2e-3 | 0.038 |
| cpw80 | 80 cells per wavelength | 242.3 | 1.37e-4 | 1.977e-2 | 1.98e-2 | 1.2e-3 | 0.038 |
| de040 | weaker pole, `delta_eps = 0.40` | 191.9 | 2.46e-4 | 1.249e-2 | 1.27e-2 | 1.5e-3 | 0.023 |
| de120 | stronger pole, `delta_eps = 1.20` | 90.2 | 5.41e-4 | 2.485e-2 | 2.62e-2 | 2.7e-3 | 0.048 |

Reading:

- The SVEA error does not converge with resolution (1.97 % at 20, 40, 60 and 80 cells per wavelength): it is a
  model error, not an O(h^2) discretisation error. It tracks the bound-wave estimate `dk/(2(k2+2k1))` when the
  dispersion is changed (1.25 % / 1.97 % / 2.49 % for `delta_eps` = 0.40 / 0.79 / 1.20). The exact lattice sum
  (`shg_lattice_green_sum_m`) evaluated at the test parameters gives a SVEA ratio of 1.0197, the measured value.
- Transients, windowing and the entry face are not the cause: a later window, a longer or Hann window and an
  index-matched entry all leave the SVEA error at 1.95-1.98 %, and the fundamental amplitude is uniform in the slab
  (ripple below 3e-5 in every run, so no Fresnel standing wave inside).
- The residual against the lattice law (1e-4 in the test set-up) is the slow transient plus rectangular-window
  leakage: it falls to 6.5e-6 with a window 24 periods later and to 3.2e-6 with a Hann window.
