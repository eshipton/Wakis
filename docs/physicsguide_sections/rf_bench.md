# Cross-Solver RF Benchmark Suite (`wakis.benchmarks.rf`)

## 1. Purpose

`wakis.benchmarks.rf` is a cross-solver radio-frequency (RF) and microwave
benchmark suite (`SUITE_VERSION = "0.1"`) designed so that any electromagnetic
solver arm (Cartesian staircase or conformal FIT, unstructured finite elements,
or an external solver in its own process) can run the same physical problems
and be summarized by one accuracy-gated speed score per `(solver arm, machine)`.

The design rests on eight pre-registered decisions:

* **D1 (Solver-independent references)**: Every active and control case is
  scored against an analytic or semi-analytic reference that is independent of
  every time-domain or finite-element solver being scored and has a certified
  numerical uncertainty at most `gate / 100`. Self-convergence of a solver on a
  fine mesh is a diagnostic, never a reference.
* **D2 (Complex max-norm for S-parameters, dB max-norm for RCS)**: Waveguide
  S-parameters are evaluated by the maximum complex modulus difference over the
  band and over `{S11, S21}` at the case reference planes (`s_max_abs`).
  Monostatic co-polarised radar cross section (RCS) is evaluated in decibels
  (`rcs_max_abs_db`).
* **D3 (Geometric-mean time-to-accuracy score)**: For a scored arm, the suite
  score is `1000` times the geometric mean over `SCORED` of
  `reference_time_s / time_to_accuracy_s`. Incomplete runs (`complete = False`)
  receive `score = None` and record `partial_score` under a separate key so
  that incomplete results are never ranked alongside complete ones.
* **D4 (Two modes, one formula)**: `ladder` mode interpolates time-to-accuracy
  across an arm's resolution ladder and certifies the coarsest rung from which
  the arm stays at or below the gate; `pinned` mode runs only the certified
  rung stored in a reference file to compare machines with the reference arm
  `wakis-cart-conformal`.
* **D5 (Timing statistics)**: Each rung time is the geometric mean over `R`
  fresh-process repeats (`R >= 3` for ranked comparisons); two scores closer
  than `2` combined standard errors in log-score are reported as `UNRESOLVED`.
* **D6 (Counted solver time)**: Counted time is `setup_s + solve_s + post_s`
  measured by `time.perf_counter` in a fresh process (`OMP_NUM_THREADS=1` for
  single-core CPU arms), excluding Python startup/import (`import_s`) and
  reference evaluation.
* **D7 (Arms own numerical choices)**: Cases hold only physical problem data;
  solver arms choose and record meshing, absorber padding, time window, and
  sub-cell port de-embedding, and report results at the exact case frequencies.
* **D8 (External-solver process and licence boundary)**: External solvers live
  outside `wakis/`, run as separate subprocesses in their own virtual
  environment, and exchange only plain JSON, Touchstone, and CSV files.

---

## 2. Conventions

* **Time harmonic convention**: $\exp(+j \omega t)$, matching the Wakis
  discrete Fourier transform kernel $\exp(-2 \pi j f t)$ and Touchstone I/O in
  `wakis.sparameters`. A forward-travelling waveguide mode along $+z$ varies as
  $\exp(-j \beta z)$.
* **Waveguide S-parameters**: Unit-power $\mathrm{TE}_{10}$ modal S-parameters
  with port 1 at $z = -L_{\mathrm{ref}}$, port 2 at $z = +L_{\mathrm{ref}}$,
  and the obstacle centred at $z = 0$. With port 1 excited,
  $S_{11} = b_1 / a_1$ and $S_{21} = b_2 / a_1$.
* **Radar cross section (RCS)**: Co-polarised monostatic backscatter cross
  section
  $$\sigma = \lim_{R \to \infty} 4 \pi R^2 \frac{|\mathbf{E}_{\mathrm{sca}} \cdot \hat{\mathbf{p}}|^2}{|\mathbf{E}_{\mathrm{inc}}|^2} \quad [\mathrm{m}^2].$$
* **Units in field names**: `freq_hz` [Hz], `radius_m` [m], `rcs_m2` [$\mathrm{m}^2$],
  `err_db` [dB], `total_s` [s], `peak_rss_bytes` [bytes], and vacuum speed of
  light $c_0 =$ `scipy.constants.c`.

---

## 3. Cases and Reference Derivations

### 3.1 Case Configuration (`wakis/benchmarks/rf/cases.py`)

The following table lists the pre-registered case configuration (geometry,
bands, gates, and resolution ladders are configuration, not measurements):

| Name | Status | Geometry (SI configuration) | Band & points | Quantity & metric | Gate (targets) | Resolution ladder |
|---|---|---|---|---|---|---|
| `sphere-rcs` | `active` | PEC sphere, `radius_m = 0.05`, vacuum; plane wave along `+z`, `E` along `x` | $x = k a = 0.5 \dots 3.0$, 26 points (step $0.1$), $f = x c_0 / (2 \pi a)$ | Monostatic co-pol RCS, `rcs_max_abs_db` | `0.5` dB (`0.5, 0.2, 0.1`) | `cells_per_radius`: `6, 8, 11, 15, 21` |
| `wr90-empty` | `control` | PEC guide `a_m = 22.86e-3`, `b_m = 10.16e-3`, `l_ref_m = 0.020` | $8.2 \dots 12.4\text{ GHz}$, 43 points (step $0.1\text{ GHz}$) | $\mathrm{TE}_{10}$ $S_{11}, S_{21}$, `s_max_abs` | `0.05` (`0.05, 0.02, 0.01`) | `cells_across_a`: `13, 20, 31, 46, 61` |
| `wr90-slab` | `active` | Same WR-90 guide; lossless slab $\varepsilon_r = 2.5$, $\mu_r = 1$, `thickness_m = 0.012` ($z = \pm 0.006\text{ m}$) | Same ($8.2 \dots 12.4\text{ GHz}$, 43 points) | $\mathrm{TE}_{10}$ $S_{11}, S_{21}$, `s_max_abs` | `0.05` (`0.05, 0.02, 0.01`) | `cells_across_a`: `13, 20, 31, 46, 61` |
| `wr90-post` | `active` | Same WR-90 guide; full-height circular PEC post `radius_m = 1.5e-3` along $y$, centre $x = a/2, z = 0$ | Same ($8.2 \dots 12.4\text{ GHz}$, 43 points) | $\mathrm{TE}_{10}$ $S_{11}, S_{21}$, `s_max_abs` | `0.05` (`0.05, 0.02, 0.01`) | `cells_across_a`: `13, 20, 31, 46, 61` |
| `microstrip-line`, `hairpin-filter`, `patch-antenna`, `patch-thin-substrate` | `staged` | `geometry = None` | — | `s_max_abs` | — | — |

The scored case tuple is `SCORED = ("sphere-rcs", "wr90-slab", "wr90-post")`.
`wr90-empty` is a control case that measures an arm's port-reflection and grid-
dispersion floor. Staged cases raise `ValueError("staged")` in
`RFCase.evaluate`, `run_task`, and `batch-plan`.

### 3.2 PEC Sphere Mie Reference (`wakis/analytic/pec_sphere.py`)

With Riccati-Bessel functions $\psi_n(x) = x j_n(x)$,
$\chi_n(x) = -x y_n(x)$, and $\xi_n(x) = \psi_n(x) - i \chi_n(x)$ (evaluated
via `scipy.special.spherical_jn` and `spherical_yn` with exact derivative
identities $\psi_n'(x) = j_n(x) + x j_n'(x)$ and
$\chi_n'(x) = -(y_n(x) + x y_n'(x))$), the $|m| \to \infty$ PEC limit of the
Bohren & Huffman (1983, ch. 4) multipole coefficients is

$$a_n(x) = \frac{\psi_n'(x)}{\xi_n'(x)}, \qquad b_n(x) = \frac{\psi_n(x)}{\xi_n(x)}, \qquad n = 1, \dots, N,$$

truncated at $N = \lfloor x + 4 x^{1/3} + 2 \rfloor + 10$ (Wiscombe 1980 plus a
10-term safety margin). The efficiencies in `pec_sphere_efficiencies` are

$$Q_{\mathrm{sca}}(x) = \frac{2}{x^2} \sum_{n=1}^{N} (2n + 1)\left(|a_n|^2 + |b_n|^2\right), \qquad Q_{\mathrm{ext}}(x) = \frac{2}{x^2} \sum_{n=1}^{N} (2n + 1)\,\mathrm{Re}(a_n + b_n),$$

$$Q_{\mathrm{back}}(x) = \frac{1}{x^2} \left|\sum_{n=1}^{N} (2n + 1)(-1)^n (a_n - b_n)\right|^2 = \frac{\sigma_{\mathrm{back}}}{\pi a^2},$$

where the modal sum inside $Q_{\mathrm{back}}$ is computed by `_backscatter_sum`
and `pec_sphere_rcs_m2(a, f) = Q_back(2 pi f a / c0) * pi * a**2`. Since
$\psi_n(x)$ and $\chi_n(x)$ are real for real $x$, $\mathrm{Re}(a_n) = |a_n|^2$
and $\mathrm{Re}(b_n) = |b_n|^2$, so $Q_{\mathrm{ext}} = Q_{\mathrm{sca}}$
identically (verified to $2.196 \times 10^{-16}$ in
`test_m2_pec_sphere_lossless_identity`).

#### Derivation of the Rayleigh Limit ($x \ll 1$)

For $x \to 0$, $j_1(x) = \frac{x}{3}[1 - \frac{x^2}{10} + O(x^4)]$ and
$y_1(x) = -\frac{1}{x^2}[1 + \frac{x^2}{2} + O(x^4)]$, giving
$\psi_1(x) = \frac{x^2}{3} + O(x^4)$, $\psi_1'(x) = \frac{2x}{3} + O(x^3)$,
$\chi_1(x) = \frac{1}{x} + O(x)$, and $\chi_1'(x) = -\frac{1}{x^2} + O(1)$.
Therefore the $n = 1$ electric and magnetic dipole coefficients are

$$a_1(x) = \frac{2x/3}{i/x^2}\left[1 + O(x^2)\right] = -\frac{2i}{3} x^3 + O(x^5), \qquad b_1(x) = \frac{x^2/3}{-i/x}\left[1 + O(x^2)\right] = +\frac{i}{3} x^3 + O(x^5),$$

which correspond physically to the induced electric dipole moment
$\mathbf{p} = 4\pi \varepsilon_0 a^3 \mathbf{E}_0$ and the induced magnetic
dipole moment $\mathbf{m} = -2\pi a^3 \mathbf{H}_0$ of a conducting sphere
expelling the interior magnetic flux ($b_1 = -\frac{1}{2} a_1$). Higher
multipoles scale as $a_n, b_n = O(x^{2n+1})$. In the backward direction
($\theta = \pi$), the electric and magnetic dipole radiation fields interfere
constructively through $a_1 - b_1 = -i x^3 + O(x^5)$:

$$Q_{\mathrm{back}}(x) = \frac{\left|3(-1)^1(a_1 - b_1) + O(x^5)\right|^2}{x^2} = \frac{|3 i x^3|^2}{x^2}\left[1 + O(x^2)\right] = 9 x^4 \left[1 + O(x^2)\right].$$

In total scattering, the orthogonal multipoles add in power:

$$Q_{\mathrm{sca}}(x) = \frac{2}{x^2} \cdot 3\left(|a_1|^2 + |b_1|^2\right) + O(x^6) = \frac{6}{x^2}\left(\frac{4}{9} + \frac{1}{9}\right)x^6 = \frac{10}{3} x^4 \left[1 + O(x^2)\right].$$

Both asymptotic coefficients ($9 x^4$ and $\frac{10}{3} x^4$) and the $x^2$
relative correction bound are verified in `test_m1_pec_sphere_rayleigh_limit`.

#### Derivation of the Geometrical-Optics Limit ($x \gg 1$)

In the high-frequency stationary-phase limit ($x = k a \to \infty$), specular
reflection from the front apex of a smooth PEC sphere with principal radii of
curvature $R_1 = R_2 = a$ and reflection coefficient $|\Gamma| = 1$ yields a
backscatter cross section $\sigma_{\mathrm{back}} = \pi R_1 R_2 |\Gamma|^2 = \pi a^2$,
while the Franz creeping waves diffracted around the shadow boundary decay
exponentially with $x^{1/3}$. Consequently,

$$\lim_{x \to \infty} Q_{\mathrm{back}}(x) = \lim_{x \to \infty} \frac{\sigma_{\mathrm{back}}}{\pi a^2} = 1,$$

verified in `test_m4_pec_sphere_optical_limit` where
$\max |Q_{\mathrm{back}} - 1|$ drops from `0.047117` on $x \in [20, 30]$ to
`0.011458` on $[40, 60]$ and `0.000275` on $[150, 200]$.

### 3.3 Waveguide Dielectric Slab (`wakis/analytic/rect_waveguide.py`)

A homogeneous lossless dielectric slab ($\varepsilon_r, \mu_r = 1$, thickness
$d$, faces at $z = \pm d/2$) filling the entire cross-section of a PEC
rectangular waveguide of width $a$ is transversally uniform and therefore
does not couple the $\mathrm{TE}_{10}$ mode to higher-order waveguide modes.
With empty-guide propagation constant
$\beta_1 = \sqrt{k^2 - (\pi / a)^2}$ (`wakis.templates.formulas.te10_beta`),
slab propagation constant $\beta_2 = \sqrt{\varepsilon_r k^2 - (\pi / a)^2}$,
and $\mathrm{TE}_{10}$ wave-impedance ratio
$\zeta = Z_2 / Z_1 = \beta_1 / \beta_2$ (`_slab_impedance_ratio`), standard
transmission-line cascade analysis across thickness $\theta = \beta_2 d$
followed by de-embedding from the slab faces $z = \mp d/2$ to the port
reference planes $z = \mp L_{\mathrm{ref}}$ via
$P = \exp(-j \beta_1 (2 L_{\mathrm{ref}} - d))$ gives (`te10_slab_s_params`):

$$D = 2 \cos\theta + j\left(\zeta + \zeta^{-1}\right)\sin\theta, \qquad S_{11} = \frac{j(\zeta - \zeta^{-1})\sin\theta}{D} P, \qquad S_{21} = \frac{2}{D} P.$$

At the half-wave resonance $\beta_2(f^*) d = \pi$ ($f^* = 8.922555\text{ GHz}$
for $\varepsilon_r = 2.5, d = 12\text{ mm}$ in WR-90), $\sin\theta = 0$ and
$|S_{11}(f^*)| = 4.475 \times 10^{-16}$ (`test_w2_slab_half_wave_zero`).

#### Derivation of the Thin-Slab Limit ($d \to 0, L_{\mathrm{ref}} = 0$)

For $\beta_2 d \ll 1$ and $L_{\mathrm{ref}} = 0$, expanding
$\sin(\beta_2 d) = \beta_2 d + O(d^3)$, $\cos(\beta_2 d) = 1 + O(d^2)$, and
$P = 1 + j \beta_1 d + O(d^2)$ yields

$$S_{11} = \frac{j(\zeta - \zeta^{-1})\beta_2 d}{2} + O(d^2) = \frac{j(\beta_1^2 - \beta_2^2)d}{2\beta_1} + O(d^2) = -j\frac{(\varepsilon_r - 1)k^2 d}{2\beta_1} + O(d^2) \equiv S_{11,\mathrm{thin}} + O(|S_{11,\mathrm{thin}}|^2).$$

Physically, the thin dielectric sheet acts as a shunt capacitive susceptance
$B / Y_0 = (\varepsilon_r - 1)k^2 d / \beta_1 > 0$, producing a negative
imaginary reflection coefficient in the $\exp(+j \omega t)$ convention. Inverting
$\zeta \mapsto \zeta^{-1}$ (`MU5`) flips the sign of $S_{11,\mathrm{thin}}$
while leaving $|S_{11}|^2$ and $|S_{21}|^2$ unchanged; `test_w4_thin_slab_limit_and_sign`
catches this sign inversion (`max_diff = 5.274e-06 <= max_bound = 1.055e-05`).

### 3.4 Waveguide Inductive Post by Auxiliary Sources (`wakis/analytic/rect_waveguide.py`)

For a full-height circular PEC post of radius $r$ centred at $(x_0, 0)$ with
axis parallel to $\mathbf{E} = E_y(x, z)\hat{\mathbf{y}}$, the field is
independent of $y$ and satisfies the 2D Helmholtz equation
$(\partial_x^2 + \partial_z^2 + k^2) E_y = 0$ with Dirichlet boundary conditions
$E_y = 0$ on the waveguide walls $x = 0, a$ and on the post boundary
$(x - x_0)^2 + z^2 = r^2$ (Leviatan et al. 1983; Kaklamani & Anastassiu 2002).

#### Parallel-Plate Green's Function and Kummer Acceleration

The 2D Dirichlet Green's function solving $(\nabla_{xz}^2 + k^2) G = -\delta(x - x')\delta(z - z')$
with outgoing radiation in $\pm z$ has the modal expansion

$$G(x, z; x', z') = \sum_{n=1}^{\infty} \frac{e^{-\gamma_n |\Delta z|}}{a \gamma_n} \sin(k_{x,n} x)\sin(k_{x,n} x'), \qquad k_{x,n} = \frac{n \pi}{a}, \qquad \gamma_n = \sqrt{k_{x,n}^2 - k^2},$$

where `_gamma` selects the principal branch $\mathrm{Re}\,\gamma_n \ge 0$ with
$\gamma_1 = +j \beta_1$ for the propagating $n = 1$ mode ($\exp(-j \beta_1 |\Delta z|)$).
When $\Delta z = z - z' = 0$ (as happens for pairs on the post cross-section),
$1 / (a \gamma_n) \sim 1 / (n \pi)$ decays only as $O(n^{-1})$. Subtracting the
static ($k = 0$) series term-by-term (Kummer transformation) and summing the
static part in closed form via
$\Lambda(u, v) = \sum_{n=1}^\infty \frac{e^{-n u}}{n}\cos(n v) = -\frac{1}{2}\ln(1 - 2 e^{-u}\cos v + e^{-2u})$
(`_static_log_sum`) gives (`parallel_plate_green`):

$$G_N(x, z; x', z') = \sum_{n=1}^{N} \left[\frac{e^{-\gamma_n |\Delta z|}}{a \gamma_n} - \frac{e^{-k_{x,n} |\Delta z|}}{n \pi}\right] \sin(k_{x,n} x)\sin(k_{x,n} x') + \frac{\Lambda(u, v_-) - \Lambda(u, v_+)}{2\pi},$$

where $u = \pi |\Delta z| / a$ and $v_\mp = \pi(x \mp x') / a$.

#### Derivation of the Kummer Tail Bound

For $n > N > k a / \pi$ and $\Delta z = 0$, expanding
$(1 - (k / k_{x,n})^2)^{-1/2} - 1 = \frac{1}{2}(k / k_{x,n})^2 + \dots$ shows
that each subtracted modal coefficient is bounded by

$$\left|\frac{e^{-\gamma_n |\Delta z|}}{a \gamma_n} - \frac{e^{-k_{x,n} |\Delta z|}}{n \pi}\right| \le \frac{1}{a \gamma_n} - \frac{1}{n \pi} \approx \frac{(k a)^2}{2 \pi^3 n^3}.$$

Since $|\sin(k_{x,n} x)\sin(k_{x,n} x')| \le 1$, summing over $n \ge N + 1$
and bounding the sum by the integral $\int_N^\infty n^{-3}\,dn = \frac{1}{2 N^2}$
yields the truncation bound

$$|G_N(x, z; x', z') - G(x, z; x', z')| \le \frac{(k a)^2}{4 \pi^3 N^2}.$$

At $10\text{ GHz}$ in WR-90 with $N = 4000$, this bound is $1.157 \times 10^{-8}$,
and the measured difference $|G_{4000} - G_{8000}|$ at $\Delta z = 0$ is
$6.661 \times 10^{-16}$ (`test_g2_parallel_plate_green_kummer_tail_bound`).

#### Auxiliary-Source System and Reference Certificate

`inductive_post_s_params` places $n_{\mathrm{fil}} = 24$ auxiliary filaments at
$(x_q, z_q) = (x_0 + \kappa r \cos t_q, \kappa r \sin t_q)$,
$t_q = 2\pi(q + 1/2)/n_{\mathrm{fil}}$, $\kappa = 0.5$, and enforces
$E_y(x_p, z_p) = 0$ in least squares (`numpy.linalg.lstsq`) at
$n_{\mathrm{match}} = 2 n_{\mathrm{fil}} = 48$ boundary points
$t_p = 2\pi p / n_{\mathrm{match}}$ under incident field
$E_{\mathrm{inc}}(x, z) = \sin(\pi x / a)e^{-j \beta_1 z}$:

$$\sum_{q=0}^{n_{\mathrm{fil}}-1} G(x_p, z_p; x_q, z_q) c_q = -\sin(\pi x_p / a)e^{-j \beta_1 z_p}.$$

From the $n = 1$ modal projection $w_q = c_q \sin(\pi x_q / a) / (j \beta_1 a)$,
the S-parameters referred to $z = \mp L_{\mathrm{ref}}$ are

$$S_{11} = e^{-2 j \beta_1 L_{\mathrm{ref}}} \sum_{q=0}^{n_{\mathrm{fil}}-1} w_q e^{-j \beta_1 z_q}, \qquad S_{21} = e^{-2 j \beta_1 L_{\mathrm{ref}}} \left(1 + \sum_{q=0}^{n_{\mathrm{fil}}-1} w_q e^{+j \beta_1 z_q}\right).$$

At every frequency, `inductive_post_s_params` checks that the 2-norm condition
number satisfies $\mathrm{cond}(A) \le 10^{10}$ (measured maximum on the WR-90
band: `1.826e+05`, `max_abs_weight = 5.083e-01`, `test_p6_post_conditioning_and_radius_monotonicity`)
and that the off-grid boundary residual at 97 points
$\theta_i = 2\pi(i + 0.37)/97$ satisfies `boundary_residual <= 1e-6` (measured
maximum: `5.483e-09`, `test_p2_post_boundary_residual`), raising `RuntimeError`
otherwise. The reference certificate `inductive_post_uncertainty` takes the
maximum over the band of $|S(n_{\mathrm{fil}}=24) - S(n_{\mathrm{fil}}=16)|$,
$|S(\kappa=0.5) - S(\kappa=0.3)|$, $|S(N=4000) - S(N=8000)|$, and
$||S_{11}|^2 + |S_{21}|^2 - 1|$, yielding `1.055e-11` (`<= 1e-9` and
$2.110 \times 10^{-10}$ of the `0.05` gate, `test_p3_post_reference_certificate`
and `test_h1_registry_and_reference_uncertainties`).

---

## 4. Metrics and Gates

* **S-parameter metric (`s_max_abs`, `wakis.benchmarks.rf.metrics.s_error_abs`)**:
  $$\mathrm{s\_max\_abs} = \max_{f \in \mathrm{band}} \max\left(|S_{11}(f) - S_{11,\mathrm{ref}}(f)|,\; |S_{21}(f) - S_{21,\mathrm{ref}}(f)|\right).$$
  A magnitude-in-dB metric is blind to time-convention conjugation, phase errors,
  and reference-plane shifts, and diverges at reflection zeros: in
  `test_h4_wrong_solvers_fail_and_near_misses_pass`, conjugating the slab and
  post reference S-matrices gives zero magnitude-in-dB difference
  (`mag_db_diff = 0.000e+00`) while `s_max_abs` is `1.9342` (`wr90-slab`) and
  `1.9530` (`wr90-post`), failing the `0.05` gate. Shifting the ports by
  `1.143e-3` m gives `0.2541` (`wr90-slab`) and `0.4402` (`wr90-post`, both
  failing), whereas a `5e-5` m shift gives `0.0112` and `0.0195` (both passing).
* **RCS metric (`rcs_max_abs_db`, `wakis.benchmarks.rf.metrics.rcs_error_db`)**:
  $$\mathrm{rcs\_max\_abs\_db} = \max_{f \in \mathrm{band}} \left|10 \log_{10}\frac{\sigma(f)}{\sigma_{\mathrm{ref}}(f)}\right| \quad [\mathrm{dB}].$$
  On the `sphere-rcs` band ($x = 0.5 \dots 3.0$), $Q_{\mathrm{back}}$ has no
  zeros: its first resonance peak is $Q_{\mathrm{back}} = 3.637567$ at
  $x = 1.00$ ($f = 0.9543\text{ GHz}$) and the first minimum after it is
  $Q_{\mathrm{back}} = 0.311533$ at $x = 1.70$ ($f = 1.6223\text{ GHz}$). A
  $1\%$ radius perturbation ($1.01 a$) produces a maximum error of `0.5770` dB
  across the band (`test_m7_pec_sphere_band_structure`), which already exceeds
  the `0.5` dB gate; `1.05 a` gives `2.7207` dB (fail) and `1.005 a` gives
  `0.2912` dB (pass, `test_h4_wrong_solvers_fail_and_near_misses_pass`).

---

## 5. Suite Score and Timing Statistics

### 5.1 Time-to-Accuracy and Geometric-Mean Score (`wakis/benchmarks/rf/score.py`)

For each case $c \in \mathrm{SCORED}$ and solver arm:

1. **Counted time (`total_time_s`)**: $t = t_{\mathrm{setup}} + t_{\mathrm{solve}} + t_{\mathrm{post}}$ [s].
2. **Per-rung aggregation (`rung_times`)**: Over $R$ repeats on one rung, repeat
   errors must agree within $10^{-6}$ relative (`ValueError("nondeterministic")`
   otherwise). The rung time is the geometric mean
   $t_k = \exp\left(\frac{1}{R}\sum_{r=1}^R \ln t_{k,r}\right)$ with log
   standard error $s_k = \mathrm{std}(\ln t_{k,\cdot}, \mathrm{ddof}=1) / \sqrt{R}$
   for $R \ge 2$.
3. **Time-to-accuracy (`time_to_accuracy`)**: Rungs are ordered by resolution.
   If no rung on the ladder passes `gate`, `time_to_accuracy` returns
   `tta_s = None` (`kind = "not_reached"`) and `score_records` records the case
   under `invalid` with reason `"gate never passed"` before any rung-time
   ordering check. When the gate is passed, `interp_to_target` interpolates
   $\ln t$ vs $\ln e$ only between the two bracketing rungs after the last rung
   $j$ above `gate` and rung $j + 1$ (`kind = "interpolated"`, requiring only
   that the two bracketing rung times are positive, with log standard error
   $\sqrt{(1 - w)^2 s_j^2 + w^2 s_{j+1}^2}$ where $w$ is the log-error
   interpolation weight), returns the coarsest rung time when all rungs pass
   (`kind = "upper_bound"`), or returns `tta_s = None` when the finest rung
   fails (`kind = "not_reached"`). In `pinned` mode (`pinned_times`),
   only the `certified_rung` from a reference file is evaluated, and every
   repeat must pass the gate and match the reference error within $10^{-6}$
   relative (`"result drift"` otherwise).
4. **Suite score (`suite_score`)**: With speed ratios $r_c = T_{\mathrm{ref},c} / T_c$,
   $$\mathrm{score} = 1000 \exp\left(\frac{1}{C} \sum_{c \in \mathrm{SCORED}} \ln r_c\right), \qquad s_{\ln S} = \frac{1}{C}\sqrt{\sum_{c \in \mathrm{SCORED}} s_c^2},$$
   summed in sorted case-name order with `math.fsum` (`_mean_log_ratio`). By
   Fleming & Wallace (1986), the geometric mean is the unique summary of
   normalized ratios whose relative ranking of two arms is invariant to the
   choice of reference times (`test_ts3_score_reference_invariance`; broken by
   the arithmetic-mean mutation `MU6`).
5. **What "one score per machine" means**: The score of a machine is the
   `pinned` score of the reference arm `wakis-cart-conformal` on that machine
   (keyed by `machine_type` plus `cpu` model string).
6. **Resolution criterion (`compare_scores`)**: For two complete scores sharing
   `suite_version` and `reference` with $R \ge 3$ repeats each,
   $z = |\ln S_a - \ln S_b| / \sqrt{s_{\ln S_a}^2 + s_{\ln S_b}^2}$; if
   $z < 2$ (or $R < 3$ or missing standard errors), the comparison returns
   `"UNRESOLVED"` (`test_ts7_compare_scores_resolution_rules`).

---

## 6. Harness, Records, External-Tool Protocol, and Licence Boundary

* **Arms (`wakis/benchmarks/rf/arms/`)**:
  * `SphereCartesianArm` (`sphere_cartesian.py`): uniform Cartesian FIT grid
    with `q` cells per sphere radius, `TFSFSource`, `Near2FarMonitor` in the
    scattered-field region, 10-cell CPML, `GaussianSource` spanning the band,
    `stop_when_energy_decayed=1e-6`, and a triangulated sphere with facet sag
    below $10^{-4} a$ scaled to exact volume $\frac{4}{3}\pi a^3$. Provides
    `conformal="pec"` (`wakis-cart-conformal`) and `conformal=False`
    (`wakis-cart-staircase`).
  * `WaveguideCartesianArm` (`waveguide_cartesian.py`): Cartesian FIT grid with
    `q` cells across $a$, PEC transverse walls, 10-cell longitudinal CPML,
    $\mathrm{TE}_{10}$ `ModeSource`, and two `ModeMonitor` planes near
    $z = \mp L_{\mathrm{ref}}$ de-embedded over sub-cell distances via
    `deembed_s` and `wakis.templates.formulas.te10_beta`. For `wr90-slab` and
    `wr90-empty`, mesh planes coincide with $z = \pm d/2$ so both arms are
    identical. For `wr90-post`, `wakis-cart-conformal` uses
    `GridFIT3D(..., conformal="pec")` on an area-scaled STL cylinder and
    `wakis-cart-staircase` uses edge-wise staircase (`wakis.templates.shapes.Cylinder`).
* **Runner and Privacy (`wakis/benchmarks/rf/runner.py`)**:
  `preflight_task` checks `arm.plan` through `wakis.estimate.estimate` and
  `preflight(..., raise_error=False)`. Tasks that do not fit are marked
  `skipped = True` without building the solver (`test_h6_h7_privacy_and_preflight_skip`).
  `machine_info` records only `machine_type`, `provisioning`, `cpu`, `cores`,
  `ram_bytes`, `os`, `arch`, `python`, `numpy`, and `scipy`; usernames,
  hostnames, home paths, and absolute paths are never written to JSON records,
  and tracebacks go only to `stdout`.
* **External Protocol and GPL Boundary (`wakis/benchmarks/rf/external.py`, `studies/rf-bench/external/`)**:
  `ExternalArm` writes `case.json`, invokes
  `COMMAND --case-json PATH --out DIR` as a subprocess (`shell=False`), and
  reads `DIR/result.s2p` (`_read_sparams`) or `DIR/rcs.csv` plus optional
  `DIR/cost.json`. External solvers (including GPL-licensed finite-element
  codes) live outside `wakis/`, run in their own virtual environment, and are
  never imported by Wakis (`test_h8_static_import_and_leakage_boundaries`).

---

## 7. Verification and Mutation Table

### 7.1 Test Suites

* **`tests/test_155_rf_bench_refs.py` (20 tests, fast)**:
  * `test_m1_pec_sphere_rayleigh_limit`: Rayleigh $9 x^4$ and $\frac{10}{3} x^4$ limits and slope `3.999992`.
  * `test_m2_pec_sphere_lossless_identity`: $Q_{\mathrm{ext}} = Q_{\mathrm{sca}}$ to `2.196e-16`.
  * `test_m3_pec_sphere_independent_mie_limit`: comparison with `mie_efficiencies(1j * M, x)[3]` for $M \in \{10^3, 10^4\}$ verifying the $1/|m|$ surface-impedance convergence ratio (`9.970` to `10.019`).
  * `test_m4_pec_sphere_optical_limit`: $Q_{\mathrm{back}} \to 1$ as $x \to \infty$ (`0.000275` on $[150, 200]$).
  * `test_m5_pec_sphere_truncation`: truncation stability (`7.819e-16`).
  * `test_m6_pec_sphere_scale_invariance`: dimensional scaling $\sigma(s a, f / s) = s^2 \sigma(a, f)$ (`2.022e-15`).
  * `test_m7_pec_sphere_band_structure`: interior resonance peak (`3.637567` at $x = 1.00$), minimum (`0.311533` at $x = 1.70$), and $1\%$ radius sensitivity (`0.5770` dB).
  * `test_w1_slab_unitarity`: slab unitarity (`6.661e-16`).
  * `test_w2_slab_half_wave_zero`: half-wave reflection zero at $f^* = 8.922555\text{ GHz}$ (`4.475e-16`).
  * `test_w3_slab_independent_airy_equivalence`: agreement with `slab_reflection_transmission` (`6.661e-16`).
  * `test_w4_thin_slab_limit_and_sign`: thin-slab magnitude and capacitive sign (`5.274e-06 <= 1.055e-05`).
  * `test_w5_empty_guide_limit`: $\varepsilon_r = 1$ limit (`1.391e-15`).
  * `test_g1_parallel_plate_green_against_images`: agreement with the 801-term Hankel image series at complex $k a = 4 - 0.5j$ (`<= 2.841e-15`).
  * `test_g2_parallel_plate_green_kummer_tail_bound`: Kummer tail difference `6.661e-16 <= 1.157e-08`.
  * `test_p1_post_unitarity`, `test_p2_post_boundary_residual`, `test_p3_post_reference_certificate`: post unitarity (`3.331e-15`), boundary residual (`5.483e-09`), and certificate (`1.055e-11`).
  * `test_p4_post_symmetry_and_inductive_signs`: lossless symmetry $|\mathrm{Re}(S_{11} S_{21}^*)| = 1.636 \times 10^{-15}$ and inductive signs $\mathrm{Re}\,S_{11} < 0, \mathrm{Im}\,S_{11} > 0, \mathrm{Im}\,S_{21} > 0$.
  * `test_p5_post_mirror_symmetry`: mirror symmetry between $x_0 = 0.37 a$ and $0.63 a$ (`1.388e-14`).
  * `test_p6_post_conditioning_and_radius_monotonicity`: $\mathrm{cond} \le 1.826 \times 10^5$, $\max |c_q| = 0.5083$, and monotonic $|S_{11}(10\text{ GHz})|$ over $r \in \{0.5, 1.0, 1.5, 2.5\}\text{ mm}$.
* **`tests/test_155_rf_bench_score.py` (17 tests, fast)**:
  Covers `H1`-`H9` and `T-S1` through `T-S9` (registry, gate boundary, far-field and de-embedding identities, conjugated/shifted wrong-solver rejection, subprocess `fake_external_solver.py` round-trip, score invariance, hash-seed determinism, non-monotone ladder interpolation, non-monotone staircase incomplete/passing ladders, privacy, preflight skipping, AST import allowlist, and `batch-plan`).
* **`tests/test_155_rf_bench_arms.py` (9 tests, slow)**:
  * `test_a1_sphere_rcs_conformal_convergence`: `sphere-rcs` conformal error drops from `1.2799` dB (`q=6`) to `0.6547` dB (`q=8`) and `0.4167` dB (`q=11`, ratio `3.0715`).
  * `test_a2_sphere_rcs_staircase_vs_conformal`: at `q=8`, staircase error (`2.4598` dB) exceeds conformal error (`0.6547` dB).
  * `test_a3_sphere_rcs_empty_control`: empty-box scattered-field control (`max_rcs = 2.990e-32` $\mathrm{m}^2 \le 2.447 \times 10^{-7}\ \mathrm{m}^2$).
  * `test_a4_sphere_rcs_window_floor`: `energy_decay` `1e-6` vs `1e-8` at `q=6` (`1.27992` dB vs `1.27992` dB, difference `0.00000` dB).
  * `test_a5_wr90_empty_control`: `wr90-empty` at `q=20` gives `error = 0.02607` and $\max |S_{11}| = 0.00026$.
  * `test_a6_wr90_slab_convergence`: `wr90-slab` error drops from `0.13861` (`q=13`) to `0.04743` (`q=20`) and `0.01819` (`q=31`, ratio `7.6187`).
  * `test_a7_wr90_post_convergence_and_power_balance`: `wr90-post` conformal error drops from `0.10981` (`q=13`) to `0.08298` (`q=20`), below staircase at `q=20` (`0.26090`), with `power_balance_max = 0.00090`.
  * `test_a8_wr90_slab_window_floor`: `wr90-slab` at `q=13` with `energy_decay` `1e-6` vs `1e-8` (`0.138611` vs `0.138611`, difference `0.000000`).
  * `test_a9_record_and_cost_invariants`: verifies cost keys, `cells == product(preflight['cells'])`, `gate_pass == (error <= gate)`, and `synthetic is False` across all 13 non-empty runs.

### 7.2 Mutation Verification (`studies/rf-bench/run_mutations.py`)

| Mutation | Target helper | Target tests | Predicted | Observed |
|---|---|---|---|---|
| `MU1` | `_backscatter_sum` with $(a_n + b_n)$ | `M1, M3` | `M1:FAIL, M3:FAIL` | `M1:FAIL, M3:FAIL` |
| `MU2` | `_backscatter_sum` without $(-1)^n$ | `M1, M3, M4` | `M1:PASS, M3:FAIL, M4:FAIL` | `M1:PASS, M3:FAIL, M4:FAIL` |
| `MU3` | `_static_log_sum` with opposite sign | `G1, G2` | `G1:FAIL, G2:PASS` | `G1:FAIL, G2:PASS` |
| `MU4` | `_gamma` conjugated (incoming waves) | `G1, P1, P4` | `G1:FAIL, P1:FAIL, P4:FAIL` | `G1:FAIL, P1:FAIL, P4:FAIL` |
| `MU5` | `_slab_impedance_ratio` inverted | `W4, W1, W3` | `W4:FAIL, W1:PASS, W3:PASS` | `W4:FAIL, W1:PASS, W3:PASS` |
| `MU6` | `_mean_log_ratio` as $\ln$ of arithmetic mean | `T-S3, T-S1, T-S2` | `T-S3:FAIL, T-S1:PASS, T-S2:PASS` | `T-S3:FAIL, T-S1:PASS, T-S2:PASS` |
| `MU7` | `_gate_pass` always `True` | `H2, H4` | `H2:FAIL, H4:FAIL` | `H2:FAIL, H4:FAIL` |
| `MU8` | `score.interp_to_target` first-crossing rule | `T-S6` | `T-S6:FAIL` | `T-S6:FAIL` |
| `MU9` | `_read_sparams` conjugating | `H5` | `H5:FAIL` | `H5:FAIL` |
| `MU10` | `rcs_from_farfield` without $4\pi$ | `H3` | `H3:FAIL` | `H3:FAIL` |

`MU2` illustrates why a low-frequency Rayleigh limit test (`M1`) alone is
insufficient: at $x \ll 1$ only the $n = 1$ dipole term contributes, so dropping
$(-1)^n$ leaves $|(-1)^1|^2 = 1$ unchanged in `M1` while failing `M3` and `M4`.
Similarly, `MU3` passes `G2` because the closed-form static sum cancels in the
truncation difference $G_{4000} - G_{8000}$ while failing the image-series check
`G1`, and `MU5` passes the power checks `W1, W3` while failing the phase-sensitive
thin-slab check `W4`.

---

## 8. Results

### 8.1 Result Schemas

Uncontended multi-repeat timing ladders are executed on standard-provisioned
Cloud Batch VMs from the plan generated by `run_rf_bench.py batch-plan`.
Result files use the following JSON schemas and keys:

* **Per-run record (`schema = "rfbench-record/1"`)**:
  `suite_version`, `case`, `arm`, `rung`, `resolution`, `repeat`, `metrics`
  (`metric`, `error`, `error_unit`, `gate`, `gate_pass`, `target_pass`,
  `argmax_freq_hz`, `reference_uncertainty`, `diagnostics`, `spectra`),
  `cost` (`setup_s`, `solve_s`, `post_s`, `total_s`, `cells`, `unknowns`,
  `steps`, `dt_s`, `peak_rss_bytes`, `baseline_rss_bytes`, `n_solves`,
  `backend`, `threads`, `info`), `machine` (`machine_type`, `provisioning`,
  `cpu`, `cores`, `ram_bytes`, `os`, `arch`, `python`, `numpy`, `scipy`),
  `commit`, `preflight` (`cells`, `steps_est`, `host_bytes`, `gpu_bytes`,
  `seconds_est`, `fits`, `problems`), `synthetic`, `timing_valid`, `import_s`,
  `wall_s`.
* **Quick / merged suite (`schema = "rfbench-suite/1"`)**:
  `suite_version`, `quick`, `predictions`, `records`, `table`, `self_check`.
* **Reference file (`schema = "rfbench-reference/1"`)**:
  `suite_version`, `arm`, `machine` (`machine_type`, `cpu`), `cases`
  (`certified_rung`, `resolution`, `time_s`, `ln_time_se`, `error`,
  `n_repeats`).
* **Score file (`schema = "rfbench-score/1"`)**:
  `suite_version`, `arm`, `mode`, `reference`, `score`, `complete`,
  `partial_score`, `ln_score_se`, `ratios`, `times_s`, `invalid`, `n_cases`,
  `n_repeats`, `time_to_accuracy`.

### 8.2 Full-Study Results (`rfb_merged.json`, `rfb_reference.json`, `rfb_score_wakis-cart-conformal.json`)

Every number in this section is printed from `rfb_merged.json` (`120` records:
`4` cases $\times$ `2` arms $\times$ `5` rungs $\times$ `3` fresh-process
repeats on standard-provisioned `n2-standard-4`, `Intel(R) Xeon(R) CPU @ 2.80GHz`,
`OMP_NUM_THREADS=1`, `synthetic = False`) by:

```bash
python studies/rf-bench/plot_rf_bench.py \
    --results rfb_merged.json --reference rfb_reference.json --summary
```

#### Per-Rung Error, Cell Count, and Counted Time

| Case | Arm | Rung | $q$ | Grid cells | Steps | Error | Gate | Pass | Median time [s] | Geomean time [s] ($\mathrm{SE}(\ln t)$) | Worst $f$ [GHz] / diagnostic |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `sphere-rcs` | `wakis-cart-conformal` | 0 | 6 | 175,616 (0.18M) | 1,865 | 1.2799 dB | 0.5 dB | False | 58.95 | 58.87 (0.0054) | 2.4811 GHz ($ka = 2.60$) |
| `sphere-rcs` | `wakis-cart-conformal` | 1 | 8 | 216,000 (0.22M) | 2,094 | 0.6547 dB | 0.5 dB | False | 83.36 | 83.62 (0.0034) | 2.3857 GHz ($ka = 2.50$) |
| `sphere-rcs` | `wakis-cart-conformal` | 2 | 11 | 287,496 (0.29M) | 2,388 | 0.4167 dB | 0.5 dB | True | 130.58 | 131.44 (0.0180) | 2.8628 GHz ($ka = 3.00$) |
| `sphere-rcs` | `wakis-cart-conformal` | 3 | 15 | 512,000 (0.51M) | 3,050 | 0.1537 dB | 0.5 dB | True | 269.10 | 269.43 (0.0120) | 2.7674 GHz ($ka = 2.90$) |
| `sphere-rcs` | `wakis-cart-conformal` | 4 | 21 | 1,061,208 (1.06M) | 3,945 | 0.0707 dB | 0.5 dB | True | 723.41 | 721.11 (0.0063) | 2.7674 GHz ($ka = 2.90$) |
| `sphere-rcs` | `wakis-cart-staircase` | 0 | 6 | 175,616 (0.18M) | 1,719 | 6.6359 dB | 0.5 dB | False | 44.89 | 45.06 (0.0044) | 2.6720 GHz ($ka = 2.80$) |
| `sphere-rcs` | `wakis-cart-staircase` | 1 | 8 | 216,000 (0.22M) | 601 | 2.4598 dB | 0.5 dB | False | 20.68 | 20.80 (0.0127) | 2.6720 GHz ($ka = 2.80$) |
| `sphere-rcs` | `wakis-cart-staircase` | 2 | 11 | 287,496 (0.29M) | 751 | 2.2201 dB | 0.5 dB | False | 34.17 | 34.36 (0.0065) | 2.7674 GHz ($ka = 2.90$) |
| `sphere-rcs` | `wakis-cart-staircase` | 3 | 15 | 512,000 (0.51M) | 1,001 | 1.1475 dB | 0.5 dB | False | 69.23 | 69.63 (0.0071) | 2.7674 GHz ($ka = 2.90$) |
| `sphere-rcs` | `wakis-cart-staircase` | 4 | 21 | 1,061,208 (1.06M) | 1,401 | 1.1167 dB | 0.5 dB | False | 244.81 | 246.38 (0.0183) | 2.7674 GHz ($ka = 2.90$) |
| `wr90-slab` | `wakis-cart-conformal` | 0 | 13 | 4,368 | 17,645 | 0.1386 | 0.05 | False | 11.38 | 11.39 (0.0104) | 12.4000 GHz ($\Delta P_{\max} = 0.00043$) |
| `wr90-slab` | `wakis-cart-conformal` | 1 | 20 | 14,760 | 24,269 | 0.0474 | 0.05 | True | 42.29 | 42.76 (0.0187) | 12.4000 GHz ($\Delta P_{\max} = 0.00119$) |
| `wr90-slab` | `wakis-cart-conformal` | 2 | 31 | 51,212 | 34,323 | 0.0182 | 0.05 | True | 177.24 | 181.45 (0.0240) | 12.4000 GHz ($\Delta P_{\max} = 0.00073$) |
| `wr90-slab` | `wakis-cart-conformal` | 3 | 46 | 150,880 | 46,875 | 0.0078 | 0.05 | True | 882.69 | 884.72 (0.0099) | 12.4000 GHz ($\Delta P_{\max} = 0.00098$) |
| `wr90-slab` | `wakis-cart-conformal` | 4 | 61 | 345,870 (0.35M) | 60,240 | 0.0044 | 0.05 | True | 3184.78 | 3175.48 (0.0222) | 12.4000 GHz ($\Delta P_{\max} = 0.00085$) |
| `wr90-slab` | `wakis-cart-staircase` | 0 | 13 | 4,368 | 17,645 | 0.1386 | 0.05 | False | 14.05 | 14.05 (0.0164) | 12.4000 GHz ($\Delta P_{\max} = 0.00043$) |
| `wr90-slab` | `wakis-cart-staircase` | 1 | 20 | 14,760 | 24,269 | 0.0474 | 0.05 | True | 41.52 | 42.27 (0.0251) | 12.4000 GHz ($\Delta P_{\max} = 0.00119$) |
| `wr90-slab` | `wakis-cart-staircase` | 2 | 31 | 51,212 | 34,323 | 0.0182 | 0.05 | True | 233.83 | 233.00 (0.0044) | 12.4000 GHz ($\Delta P_{\max} = 0.00073$) |
| `wr90-slab` | `wakis-cart-staircase` | 3 | 46 | 150,880 | 46,875 | 0.0078 | 0.05 | True | 859.01 | 860.23 (0.0128) | 12.4000 GHz ($\Delta P_{\max} = 0.00098$) |
| `wr90-slab` | `wakis-cart-staircase` | 4 | 61 | 345,870 (0.35M) | 60,240 | 0.0044 | 0.05 | True | 2830.93 | 2846.41 (0.0138) | 12.4000 GHz ($\Delta P_{\max} = 0.00085$) |
| `wr90-post` | `wakis-cart-conformal` | 0 | 13 | 4,836 | 2,901 | 0.1098 | 0.05 | False | 3.51 | 3.50 (0.0140) | 12.4000 GHz ($\Delta P_{\max} = 0.00071$) |
| `wr90-post` | `wakis-cart-conformal` | 1 | 20 | 14,760 | 4,151 | 0.0830 | 0.05 | False | 10.01 | 10.28 (0.0281) | 12.4000 GHz ($\Delta P_{\max} = 0.00090$) |
| `wr90-post` | `wakis-cart-conformal` | 2 | 31 | 51,212 | 6,501 | 0.0200 | 0.05 | True | 41.20 | 41.39 (0.0076) | 12.4000 GHz ($\Delta P_{\max} = 0.00092$) |
| `wr90-post` | `wakis-cart-conformal` | 3 | 46 | 150,880 | 8,951 | 0.0055 | 0.05 | True | 172.74 | 171.74 (0.0066) | 12.4000 GHz ($\Delta P_{\max} = 0.00122$) |
| `wr90-post` | `wakis-cart-conformal` | 4 | 61 | 345,870 (0.35M) | 11,651 | 0.0048 | 0.05 | True | 508.72 | 509.78 (0.0054) | 12.4000 GHz ($\Delta P_{\max} = 0.00133$) |
| `wr90-post` | `wakis-cart-staircase` | 0 | 13 | 4,836 | 2,851 | 0.4790 | 0.05 | False | 3.16 | 3.17 (0.0158) | 12.4000 GHz ($\Delta P_{\max} = 0.00083$) |
| `wr90-post` | `wakis-cart-staircase` | 1 | 20 | 14,760 | 3,801 | 0.2609 | 0.05 | False | 8.01 | 7.94 (0.0099) | 12.4000 GHz ($\Delta P_{\max} = 0.00090$) |
| `wr90-post` | `wakis-cart-staircase` | 2 | 31 | 51,212 | 5,801 | 0.2207 | 0.05 | False | 39.24 | 39.56 (0.0106) | 12.4000 GHz ($\Delta P_{\max} = 0.00105$) |
| `wr90-post` | `wakis-cart-staircase` | 3 | 46 | 150,880 | 8,351 | 0.0813 | 0.05 | False | 172.02 | 171.36 (0.0077) | 12.4000 GHz ($\Delta P_{\max} = 0.00107$) |
| `wr90-post` | `wakis-cart-staircase` | 4 | 61 | 345,870 (0.35M) | 11,101 | 0.1067 | 0.05 | False | 516.78 | 515.43 (0.0138) | 12.4000 GHz ($\Delta P_{\max} = 0.00118$) |
| `wr90-empty` | `wakis-cart-conformal` | 0 | 13 | 4,368 | 9,651 | 0.0720 | 0.05 | False | 8.13 | 8.09 (0.0092) | 12.4000 GHz ($\Delta P_{\max} = 0.00082$) |
| `wr90-empty` | `wakis-cart-conformal` | 1 | 20 | 14,760 | 13,051 | 0.0261 | 0.05 | True | 25.27 | 25.48 (0.0145) | 12.4000 GHz ($\Delta P_{\max} = 0.00048$) |
| `wr90-empty` | `wakis-cart-conformal` | 2 | 31 | 51,212 | 19,251 | 0.0100 | 0.05 | True | 127.03 | 128.25 (0.0149) | 12.4000 GHz ($\Delta P_{\max} = 0.00101$) |
| `wr90-empty` | `wakis-cart-conformal` | 3 | 46 | 150,880 | 27,851 | 0.0044 | 0.05 | True | 486.98 | 490.84 (0.0088) | 12.3000 GHz ($\Delta P_{\max} = 0.00091$) |
| `wr90-empty` | `wakis-cart-conformal` | 4 | 61 | 345,870 (0.35M) | 37,001 | 0.0026 | 0.05 | True | 1370.53 | 1355.27 (0.0136) | 12.4000 GHz ($\Delta P_{\max} = 0.00093$) |
| `wr90-empty` | `wakis-cart-staircase` | 0 | 13 | 4,368 | 9,651 | 0.0720 | 0.05 | False | 8.09 | 8.06 (0.0106) | 12.4000 GHz ($\Delta P_{\max} = 0.00082$) |
| `wr90-empty` | `wakis-cart-staircase` | 1 | 20 | 14,760 | 13,051 | 0.0261 | 0.05 | True | 24.16 | 24.07 (0.0046) | 12.4000 GHz ($\Delta P_{\max} = 0.00048$) |
| `wr90-empty` | `wakis-cart-staircase` | 2 | 31 | 51,212 | 19,251 | 0.0100 | 0.05 | True | 128.97 | 129.40 (0.0049) | 12.4000 GHz ($\Delta P_{\max} = 0.00101$) |
| `wr90-empty` | `wakis-cart-staircase` | 3 | 46 | 150,880 | 27,851 | 0.0044 | 0.05 | True | 556.33 | 556.31 (0.0038) | 12.3000 GHz ($\Delta P_{\max} = 0.00091$) |
| `wr90-empty` | `wakis-cart-staircase` | 4 | 61 | 345,870 (0.35M) | 37,001 | 0.0026 | 0.05 | True | 1377.43 | 1382.31 (0.0041) | 12.4000 GHz ($\Delta P_{\max} = 0.00093$) |

#### Certified Reference Rungs and Ladder Suite Scores

* **Reference file (`rfb_reference.json`, `wakis-cart-conformal` on `n2-standard-4`)**:
  * `sphere-rcs`: certified rung `2` (`q = 11`, `287,496` cells), `error = 0.417020 dB`, `time_s = 123.679 s` (`ln_time_se = 0.00049`).
  * `wr90-slab`: certified rung `1` (`q = 20`, `14,760` cells), `error = 0.047437`, `time_s = 46.668 s` (`ln_time_se = 0.02084`).
  * `wr90-post`: certified rung `2` (`q = 31`, `51,212` cells), `error = 0.020044`, `time_s = 41.247 s` (`ln_time_se = 0.02023`).
* **Conformal ladder score (`wakis-cart-conformal`, `rfb_score_wakis-cart-conformal.json`)**:
  * `complete = True`, `score = 1475.41` (`1475.4116`, `1475`), `ln_score_se = 0.00924` (`0.009`, `1 SE = 13.64`, `±2 SE` interval `[1448.38, 1502.95]`).
  * Per-case log-log interpolated `time_to_accuracy` and speed ratios $T_{\mathrm{ref},c} / T_c$:
    * `sphere-rcs`: `tta_s = 109.53 s` (`ln_tta_se = 0.01086`), speed ratio `1.1292`.
    * `wr90-slab`: `tta_s = 40.07 s` (`ln_tta_se = 0.01781`), speed ratio `1.1648`.
    * `wr90-post`: `tta_s = 16.89 s` (`ln_tta_se = 0.01828`), speed ratio `2.4418`.
* **Staircase ladder score (`wakis-cart-staircase`, `rfb_score_wakis-cart-staircase.json`)**:
  * `complete = False`, `score = None`, `partial_score = 1165.38`, `invalid = {"sphere-rcs": "gate never passed", "wr90-post": "gate never passed"}`.
  * On `wr90-slab`, mesh planes coincide with the planar slab faces $z = \pm 6\text{ mm}$, so staircase and conformal produce identical S-parameter errors (`0.1386` down to `0.0044`); staircase crosses the `0.05` gate at `tta_s = 40.05 s` (`ln_tta_se = 0.02385`, speed ratio `1.1654`).
  * On `sphere-rcs`, staircase never passes the `0.5 dB` gate: even at the finest rung `q = 21` (`1,061,208` / `1.06M` cells, median time `244.81 s`), the error is `1.1167 dB` (`1.12 dB`, $2.23\times$ above gate). The staircase baseline improved because upstream PR #117 samples `primal_masks` at edge midpoints instead of the previous 8-corner cell occupancy. Rungs 1 (`20.68 s` median, `601` steps) and 2 (`34.17 s` median, `751` steps) finish faster than rung 0 (`44.89 s` median, `1,719` steps) because the `1e-6` energy-decay stopping criterion terminates in fewer steps at `q = 8, 11` than at `q = 6`.
  * On `wr90-post`, staircase is non-convergent at the finest rung: the error decreases from `0.4790` (`q = 13`) to `0.2609` (`q = 20`), `0.2207` (`q = 31`), and `0.0813` (`q = 46`, `150,880` cells), then rebounds to `0.1067` at `q = 61` (`345,870` cells, median time `516.78 s`), never passing the `0.05` gate because discrete grid-line snapping of the circular post radius (`1.5 mm`) does not converge monotonically in effective radius as $q$ varies.
* **Outcomes of Pre-Registered Predictions (`PREDICTIONS`)**:
  * **P1** (`sphere-rcs` conformal reaches `0.5 dB` at or before `q = 15`): confirmed at rung 2 (`q = 11`, `0.4167 dB`), refining to `0.1537 dB` (`q = 15`) and `0.0707 dB` (`q = 21`).
  * **P2** (`sphere-rcs` staircase does not reach `0.5 dB` on the ladder): confirmed (`1.1167 dB`, `1.12 dB` at `q = 21`, `1.06M` cells).
  * **P3** (`wr90-slab` second-order convergence, reaches `0.05` at or before `q = 31`): confirmed at rung 1 (`q = 20`, `0.0474 <= 0.05`), dropping from `0.1386` (`q = 13`) to `0.0044` (`q = 61`, empirical order $p \approx 2.23$).
  * **P4** (`wr90-post` conformal reaches `0.05` at or before `q = 46`; staircase worse at every resolution): confirmed at rung 2 (`q = 31`, conformal `0.0200 <= 0.05` vs staircase `0.2207`).
  * **P5** (`wr90-empty` error `<= 0.05` from `q = 20`): confirmed (`0.0261` at `q = 20`, `0.0100` at `q = 31`, `0.0044` at `q = 46`, `0.0026` at `q = 61`).
  * **P6** (`sphere-rcs` worst dB error not at the Rayleigh end): the non-Rayleigh part is confirmed across all rungs (`ka = 2.50 \dots 3.00`, never at the $ka = 0.50$ Rayleigh boundary); for both conformal ($ka = 2.50 \dots 3.00$) and edge-midpoint staircase ($ka = 2.80 \dots 2.90$), the worst dB errors sit at the high-frequency end where grid dispersion and boundary-step phase errors are largest rather than near the $ka = 1.70$ Mie minimum.

---

## 9. Limits & Failure Modes

1. **Case-mix and suite-version dependence**: The suite score depends on the
   scored case set `SCORED` and `SUITE_VERSION`; scores from different suite
   versions cannot be compared (`compare_scores` raises `ValueError`).
2. **Geometric mean hides single-case regressions**: A geometric mean can remain
   near `1000` when one case speeds up and another regresses by the same factor;
   always inspect the per-case `ratios` alongside `score`.
3. **Single-core CPU baseline**: The CPU arms run with `OMP_NUM_THREADS=1` and
   measure single-core throughput rather than multi-core or GPU scalability.
4. **VM and CPU-generation timing scatter**: Cloud VMs of the same `machine_type`
   can be scheduled on different CPU generations or experience host noise;
   timing runs require standard (non-spot) uncontended provisioning, $R \ge 3$
   repeats, and a `(machine_type, cpu)` key.
5. **Log-log interpolation assumes a smooth ladder**: `time_to_accuracy`
   interpolates linearly in $\ln t$ vs $\ln e$ between the last rung above the
   gate and the next finer rung; oscillatory convergence between rungs can shift
   the interpolated crossing.
6. **Max-norm metrics are governed by the worst frequency**: Both `s_max_abs`
   and `rcs_max_abs_db` take the maximum error over the band, so a narrowband
   phase or resonance error at a single frequency sets the entire case error.
7. **Steep dB sensitivity near the Mie minimum**: Near the first minimum of the
   PEC sphere backscatter curve ($x = 1.70$, $Q_{\mathrm{back}} = 0.311533$), a
   small absolute scattered-field error translates into a large decibel error.
8. **Idealised lossless/PEC references**: All three active references assume
   perfect conductors and lossless dielectrics; conductor surface resistance and
   dielectric loss tangents are not exercised in Milestone 1.
9. **Auxiliary-source conditioning**: In `inductive_post_s_params`, choosing
   $\kappa$ too small or $n_{\mathrm{fil}}$ too large makes the collocation
   matrix $A$ exponentially ill-conditioned; the solver guards against this by
   raising `RuntimeError` if $\mathrm{cond}(A) > 10^{10}$ or
   `boundary_residual > 1e-6`.
10. **Analytic-$\beta$ sub-cell de-embedding**: `WaveguideCartesianArm`
    de-embeds from the snapped monitor planes to $z = \mp L_{\mathrm{ref}}$
    using the continuum $\mathrm{TE}_{10}$ propagation constant
    `wakis.templates.formulas.te10_beta`; the sub-cell distance is at most
    $\Delta z / 2$, so the difference between discrete and continuum $\beta$ over
    half a cell is $O(h^3)$.
11. **Pinned rungs are certified for the reference arm only**: `pinned` mode
    evaluates the `certified_rung` of the reference arm `wakis-cart-conformal`
    to compare machines and is not a cross-discretisation comparison.
12. **Self-reported external solver timing**: `ExternalArm` uses `setup_s`,
    `solve_s`, and `post_s` from the external tool's `cost.json` (while also
    recording `external_wall_s` from the parent process).
13. **Staged cases have no reference or geometry yet**: `microstrip-line`,
    `hairpin-filter`, `patch-antenna`, and `patch-thin-substrate` are registered
    as `staged` placeholders (`geometry = None`) for Milestones 2 and 3.
14. **Quasi-static microstrip formulas are sanity bounds only**: Closed-form
    quasi-static microstrip approximations (Hammerstad & Jensen 1980) do not capture
    full-wave dispersion or radiation at the $100\times$ reference margin required
    by D1 and may only serve as sanity bounds for staged cases.
15. **Observable coverage**: Only $\mathrm{TE}_{10}$ $S_{11}, S_{21}$ and
    monostatic co-polarised backscatter RCS are gated in Milestone 1; bistatic
    RCS, cross-polarisation, near fields, and radiation patterns are diagnostic
    or staged.
16. **Non-monotone step counts under energy-decay termination**: Because
    time-domain runs terminate when the domain energy decays by $10^{-6}$,
    coarse staircase grids with lingering spurious resonances can require more
    time steps than intermediate grids (on `sphere-rcs`, staircase takes
    `1,719` steps and `44.89 s` at `q = 6` vs `601` steps and `20.68 s` at
    `q = 8`, and `751` steps and `34.17 s` at `q = 11`). `score_records`
    therefore checks whether a ladder passes the gate before inspecting rung
    times and interpolates only between the two bracketing rungs.
17. **Staircase non-convergence on curved waveguide obstacles**: On `wr90-post`,
    edge-wise staircase snapping of the circular post ($r = 1.5\text{ mm}$)
    causes the effective electrical radius to jump non-monotonically with grid
    spacing, so the error rebounds from `0.0813` at `q = 46` (`150,880` cells)
    to `0.1067` at `q = 61` (`345,870` cells) without reaching the `0.05` gate.

---

## 10. References

* C. F. Bohren, D. R. Huffman, Absorption and Scattering of Light by Small
  Particles, Wiley (1983), 10.1002/9783527618156 (ch. 4; PEC limit taken in
  this brief).
* W. J. Wiscombe, Improved Mie scattering algorithms, Appl. Opt. 19(9), 1505
  (1980), 10.1364/AO.19.001505.
* Y. Leviatan, P. G. Li, A. T. Adams, J. Perini, Single-post inductive obstacle
  in rectangular waveguide, IEEE Trans. Microwave Theory Tech. 31(10), 806-812
  (1983), 10.1109/TMTT.1983.1131610 (filament solution of the post problem).
* D. I. Kaklamani, H. T. Anastassiu, Aspects of the method of auxiliary sources
  (MAS) in computational electromagnetics, IEEE Antennas Propag. Mag. 44(3),
  48-64 (2002), 10.1109/MAP.2002.1028734.
* N. Marcuvitz, Waveguide Handbook, MIT Radiation Laboratory Series vol. 10,
  McGraw-Hill (1951); IEE reprint (1986), 10.1049/PBEW021E.
* P. J. Fleming, J. J. Wallace, How not to lie with statistics: the correct way
  to summarize benchmark results, Commun. ACM 29(3), 218-221 (1986),
  10.1145/5666.5673.
* E. Hammerstad, O. Jensen, Accurate models for microstrip computer-aided
  design, IEEE MTT-S Int. Microwave Symp. Dig., 407-409 (1980),
  10.1109/MWSYM.1980.1124303 (staged microstrip case, sanity bound only).
