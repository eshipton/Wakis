### ⏱️ Adaptive stopping and time-domain ring-down extrapolation: `wakis.ringdown` and `wakis.sparameters.s_matrix`

High-$Q$ resonant structures—such as microwave cavity filters, coupled-resonator networks, and weakly loaded accelerating cavities—ring for $\mathcal{O}(Q)$ RF cycles after a broadband pulse excitation has ended. Computing frequency-domain scattering parameters $S_{ij}(f)$ by plain discrete-time Fourier summation requires either stepping until the stored electromagnetic energy has fully decayed (`stop_when_energy_decayed` in `SolverFIT3D.emsolve`, `wakis/routines.py`) or accepting the $\operatorname{sinc}$-like windowing ripples of a truncated record. `wakis.ringdown` (`wakis/ringdown.py`) and `wakis.sparameters.s_matrix(..., extrapolate=True)` (`wakis/sparameters.py`) Periodically fit the free port-voltage ring-down with a sum of damped complex exponentials via the matrix pencil method [Hua & Sarkar, 1990; Sarkar & Pereira, 1995], validate each candidate model out-of-sample on later time windows it was not fitted on, stop the time-stepping loop once the extrapolated S-matrix column is converged and energy-consistent, and append the closed-form discrete geometric-series tail to the recorded Fourier sum [Ko & Mittra, 1991; Dey & Mittra, 1998; Mandelshtam & Taylor, 1997].

---

#### 1. Conventions and Kurokawa power-wave formulation

**Time-harmonic and discrete Fourier conventions.** Throughout Wakis (`wakis.lumped`, `wakis.resonances`), time-harmonic phasors follow the $\exp(+j\omega t)$ convention. For a uniformly sampled signal $x(t_n)$ at sample times $t_n = t_{\text{first}} + n\Delta t$ ($n = 0, \dots, N-1$), `dtft` (`wakis/ringdown.py`) and `_dtft` (`wakis/lumped.py`) evaluate the Riemann-sum discrete-time Fourier transform

```math
X(f) = \Delta t \sum_{n=0}^{N-1} x(t_n)\,\exp(-2\pi j f t_n) \quad [\text{signal units}\cdot\text{s}] \tag{1.1}
```

in time chunks of at most `chunk = 4096` samples so that the full outer-product kernel $\exp(-2\pi j \mathbf{f}\,\mathbf{t}^T)$ is never allocated in memory at once.

**Damped exponential ring-down model.** During the free ring-down (after all impressed sources have ended), the signal is modelled as a sum of damped complex exponentials (`RingdownModel` in `wakis/ringdown.py`):

```math
x(t) = \sum_{k=1}^{K} c_k \exp\!\big(2\pi j F_k (t - t_{\text{ref}})\big), \qquad F_k = f_k + j g_k \quad [\text{Hz}], \tag{1.2}
```

where decaying modes satisfy $g_k = \operatorname{Im} F_k > 0$, with oscillation frequency $f_k = \operatorname{Re} F_k$ [Hz] (`RingdownModel.frequency_hz`), quality factor $Q_k = f_k / (2 g_k)$ [dimensionless] (`RingdownModel.q`), amplitude $1/e$ decay time $\tau_k = 1 / (2\pi g_k)$ [s] (`RingdownModel.decay_time_s`), per-step multiplier $u_k = \exp(2\pi j F_k \Delta t)$ [dimensionless], and continuous-time Laplace pole $p_k = 2\pi j F_k = -2\pi g_k + 2\pi j f_k$ [$\text{rad/s}$] ($\operatorname{Re} p_k < 0$). The complex amplitudes $c_k$ [signal units] are always referred to the start of the fit window $t_{\text{ref}} = t_{\text{fit},0}$ (`RingdownModel.t_ref_s`), never to $t = 0$, avoiding $\exp(+2\pi g_k t_{\text{ref}})$ floating-point overflow for strongly damped poles extracted from late time windows. For a real signal $x(t)$, every oscillating mode appears as a conjugate pair $(+f_k + j g_k,\, c_k)$ and $(-f_k + j g_k,\, \overline{c_k})$, alongside any non-oscillating purely imaginary poles ($f_k = 0,\, g_k > 0$).

**Port voltages, impressed currents, and why only $V_i(f)$ needs a tail.** A `LumpedPort` (`wakis/lumped.py`) of reference impedance $Z_0 > 0$ [$\Omega$] across a gap records at the half-step instants $t_{n+1/2} = (n + 1/2)\Delta t$ the time-centred port voltage $V^{n+1/2} = (V^n + V^{n+1})/2$ [V] and the impressed Norton source current $I_s^{n+1/2}$ [A]. Because the port current entering the structure is $I = I_s - V / Z_0$, the Kurokawa incident and reflected power waves [Kurokawa, 1965] (`LumpedPort.power_waves`) satisfy (derived by substituting $I = I_s - V / Z_0$ into the Kurokawa definitions $a = (V + Z_0 I)/(2\sqrt{Z_0})$ and $b = (V - Z_0 I)/(2\sqrt{Z_0})$):

```math
a(f) = \frac{V(f) + Z_0 I(f)}{2\sqrt{Z_0}} = \frac{\sqrt{Z_0}}{2}\,I_s(f) \quad [\sqrt{\text{W}}\cdot\text{s}], \qquad
b(f) = \frac{V(f) - Z_0 I(f)}{2\sqrt{Z_0}} = \frac{V(f)}{\sqrt{Z_0}} - a(f) \quad [\sqrt{\text{W}}\cdot\text{s}]. \tag{1.3}
```

In column $j$ of `wakis.sparameters.s_matrix`, only port $j$ is driven ($I_{s,i} \equiv 0$ for $i \ne j$, so $a_i(f) \equiv 0$ for $i \ne j$). Consequently, every entry of the $j$-th S-matrix column is determined directly by the port voltage spectrum $V_i(f)$ and the driven source current spectrum $I_{s,j}(f)$:

```math
S_{ij}(f) = \frac{b_i(f)}{a_j(f)} = \frac{V_i(f)}{\sqrt{Z_{0,i}}\,a_j(f)} - \delta_{ij}. \tag{1.4}
```

Let $n_{\text{free}}$ be one plus the last timestep index at which any port's recorded source current $I_s$ is non-zero (`GaussianSource` in `wakis/sources.py` is identically zero for $t > \text{end\_time}$). For all $n \ge n_{\text{free}}$, $I_s^{n+1/2} = 0$, so $I_{s,j}(f)$ and $a_j(f)$ are known exactly once step $n_{\text{free}} - 1$ is completed and have zero tail. Only the port voltages $V_i(f)$ require a ring-down tail $T_i(f)$. If a source never turns off (such as `ContinuousSource` with `end_time = inf`), $n_{\text{free}}$ advances with the step count $N$, the free ring-down length $N - n_{\text{free}}$ remains below the check threshold $L_0$, no early stop occurs, and no tail is added.

---

#### 2. Discrete LTI recurrence, grid dispersion, and open/PML spectra

**Exactness of the exponential model for the discrete solver.** Once all impressed sources have ended ($n \ge n_{\text{free}}$), the explicit FIT leapfrog update coupled with semi-implicit lumped $R/L/C$ elements (`LumpedElement` in `wakis/lumped.py`), linear dispersive media, or convolutional PML (CPML) auxiliary variables forms a finite-dimensional linear time-invariant (LTI) discrete recurrence $\mathbf{x}^{n+1} = \mathbf{U}\,\mathbf{x}^n$ on the state vector $\mathbf{x}^n$. For any diagonalisable transition operator $\mathbf{U}$, every linear readout of the state—and in particular every time-centred port voltage $V_i^{n+1/2}$—is an exact finite sum of geometric progressions $\sum_k c_k u_k^n$ where $u_k = \exp(2\pi j F_k \Delta t)$ are the eigenvalues of $\mathbf{U}$ (a defective $\mathbf{U}$ introduces polynomial-exponential terms $n u^n$ that manifest as an elevated out-of-sample residual on the validation windows). Fitting in the time domain after $n_{\text{free}}$ therefore targets the exact autonomous dynamics of the discrete scheme, whereas rational fitting of a truncated spectrum mixes the forced and free responses and fits the $\operatorname{sinc}$-convolved windowing artifacts.

**Discrete dispersion and port loading.** For a lossless cavity mode with discrete curl-curl spatial eigenvalue $\Omega^2$ [$\text{rad}^2/\text{s}^2$], leapfrog time-stepping yields the characteristic polynomial $u + u^{-1} = 2 - \Omega^2 \Delta t^2$, or $\sin(\omega_d \Delta t / 2) = \Omega \Delta t / 2$: the eigenvalue $u = \exp(\pm j\omega_d \Delta t)$ lies on the unit circle with spatial dispersion shift $\mathcal{O}(h^2)$ (downward) and temporal dispersion shift $\mathcal{O}(\Delta t^2)$ (upward). Adding the semi-implicit port resistor (`LumpedElement.post_step`) moves the poles inside the unit circle ($|u_k| < 1$, $g_k > 0$), and the time-centred voltage $V^{n+1/2} = (V^n + V^{n+1})/2$ is the exact discrete quantity whose square divided by $Z_0$ equals the electromagnetic energy dissipated by the port during step $n$. Because a long reference time-domain simulation has the exact same discrete eigenvalues $u_k$, `fit_ringdown` and `RingdownModel.tail` apply no continuous dispersion correction: the extrapolated spectrum converges to the infinite-time spectrum of the discrete FIT system, and the extracted $(f_k, Q_k)$ are properties of that discrete system.

**CPML continuum states and source truncation.** CPML absorbing layers append auxiliary memory variables that introduce strongly damped poles depending on the PML profile parameters; these poles represent a discrete rational approximation of the radiation branch cut of an open structure. While isolated high-$Q$ leaky resonances remain insensitive to the PML, radiation continua and near-cutoff waveguide tails decay algebraically rather than as a short sum of exponentials. On such signals the required pencil order grows with window length, the out-of-sample held-out error stays above tolerance, and `RingdownStopper` declines to stop early—helping on port-dominated discrete-spectrum ring-downs while doing no harm on open low-$Q$ structures (`test_l1_low_q_open_line_no_harm`). Similarly, because `GaussianSource` is truncated at $\pm 5\sigma_t$ (a step discontinuity of relative magnitude $\exp(-12.5) \approx 3.7\times 10^{-6}$), grid modes up to the temporal Nyquist frequency $1/(2\Delta t)$ are excited at the $10^{-6}$ level; under decimation these modes alias into the passband and set a physical noise floor on the fit.

---

#### 3. Closed-form discrete tail, continuous limit, error amplification, and tail energy

**Exact discrete Fourier tail.** Suppose $N$ samples ($n = 0, \dots, N-1$) have been recorded up to $t_{\text{last}} = t_{\text{first}} + (N - 1)\Delta t$, so the first unrecorded sample is at $t_{\text{tail}} = t_{\text{last}} + \Delta t = t_{\text{first}} + N\Delta t$. Summing the discrete model (1.2) over all unrecorded steps $t_{\text{tail}} + m\Delta t$ ($m = 0, 1, 2, \dots$) for decaying poles ($g_k = \operatorname{Im} F_k > 0 \iff |u_k| < 1$) yields the exact geometric series (`RingdownModel.tail`, derived by factoring out the $m = 0$ term at $t = t_{\text{tail}}$ and summing $\sum_{m=0}^\infty \exp(m\,\theta_k(f)) = 1 / (1 - \exp(\theta_k(f)))$):

```math
T(f) = \Delta t \sum_{k=1}^{K} c_k \exp\!\big(2\pi j F_k (t_{\text{tail}} - t_{\text{ref}})\big)\,\frac{\exp(-2\pi j f t_{\text{tail}})}{1 - \exp\!\big(\theta_k(f)\big)}, \qquad
\theta_k(f) = 2\pi j (F_k - f)\Delta t, \tag{3.1}
```

where the sum runs over all kept poles (both conjugate partners of each oscillating mode and all decaying real poles), and $1 - \exp(\theta_k(f))$ is evaluated as `-np.expm1(theta_k(f))` to avoid catastrophic cancellation near high-$Q$ resonances where $|\theta_k(f)| \ll 1$. The extrapolated spectrum is $X_{\text{ext}}(f) = X_{\text{trunc}}(f) + T(f)$.

**Continuous midpoint limit and half-step phase sensitivity.** Expanding the discrete denominator of Eq. (3.1) for $|\theta_k(f)| \ll 1$ gives (derived from the Laurent expansion $\theta / (1 - e^\theta) = -\theta e^{-\theta/2} / (2\sinh(\theta/2)) = -e^{-\theta/2}(1 - \theta^2 / 24 + \mathcal{O}(\theta^4))$):

```math
\frac{\Delta t}{1 - \exp(\theta_k(f))} = \frac{j}{2\pi (F_k - f)}\,\exp\!\big(-\tfrac{1}{2}\theta_k(f)\big)\left(1 + \frac{\theta_k(f)^2}{24} + \mathcal{O}(\theta_k^4)\right). \tag{3.2}
```

For $f \approx F_k$, the factor $\exp(-\theta_k(f)/2)$ combines with $\exp(2\pi j F_k t_{\text{tail}})\exp(-2\pi j f t_{\text{tail}})$ to shift the effective lower limit of the continuous Laplace integral from $t_{\text{tail}}$ to $t_{\text{tail}} - \Delta t / 2$: because the recorded port voltages $V^{n+1/2}$ sit at the cell midpoints $(n + 1/2)\Delta t$, the Riemann sum (1.1) is the second-order midpoint rule on $[0, N\Delta t]$, and the continuous tail integral starts at $N\Delta t = t_{\text{tail}} - \Delta t / 2$, the exact end of step $N - 1$. Shifting $t_{\text{tail}}$ by $-\Delta t / 2$ in the Fourier kernel $\exp(-2\pi j f t_{\text{tail}})$ alone without shifting the amplitude evolution multiplies $T(f)$ by $\exp(+j\pi f \Delta t)$, introducing a first-order relative error $\approx \pi f \Delta t$ (several percent at 20–40 cells per wavelength; verified by mutation `MA2`).

**Amplified tail mass and out-of-sample error estimate.** Near a high-$Q$ resonance ($f \approx f_k$), the tail magnitude scales as $|T_k(f_k)| \propto \tau_k = 1 / (2\pi g_k)$, so a small complex frequency error $\delta F_k$ perturbs the resonant tail by the relative amount $|\delta T_k| / |T_k| \approx 2\pi \tau_k |\delta F_k|$. Over a validation window of duration $T_{\text{val}} = (n_{\text{select}} + n_{\text{heldout}})\Delta t$ (`RingdownModel.t_val_s`), a pole error $\delta F_k$ produces a phase/amplitude drift of order $2\pi |\delta F_k| T_{\text{val}} \lesssim \varepsilon_{\text{heldout}}$. Eliminating $|\delta F_k|$ yields $|\delta T_k| / |T_k| \lesssim \varepsilon_{\text{heldout}} \max(1, \tau_k / T_{\text{val}})$, which motivates the amplified tail mass (`RingdownModel.tail_amplified`):

```math
A(f) = \Delta t \sum_{k=1}^{K} \max\!\left(1,\, \frac{\tau_k}{T_{\text{val}}}\right) |c_k|\,\frac{\exp\!\big(-2\pi g_k (t_{\text{tail}} - t_{\text{ref}})\big)}{\big|1 - \exp(\theta_k(f))\big|} \quad [\text{signal units}\cdot\text{s}]. \tag{3.3}
```

This quantity provides an observable error estimate $\varepsilon_{\text{heldout},i}\,A_i(f) / (\sqrt{Z_{0,i}}|a_j(f)|)$ (not a rigorous upper bound; its effectivity ratio is measured in `test_t1b_noisy_ringdown` and in the study JSON).

**Closed-form discrete tail energy.** The remaining discrete energy in a port voltage tail from $t_{\text{tail}}$ to $\infty$ is (`RingdownModel.tail_energy`, derived by expanding $|x_{\text{model}}(t_{\text{tail}} + m\Delta t)|^2 = \sum_{k,l} w_k \overline{w_l} (u_k \overline{u_l})^m$ and summing the geometric series over $m \ge 0$):

```math
E_{\text{tail}} = \Delta t \sum_{m=0}^{\infty} \big|x_{\text{model}}(t_{\text{tail}} + m\Delta t)\big|^2
= \Delta t\,\operatorname{Re}\sum_{k=1}^{K}\sum_{l=1}^{K} \frac{w_k\,\overline{w_l}}{1 - u_k\,\overline{u_l}} \quad [\text{signal units}^2\cdot\text{s}], \tag{3.4}
```

where $w_k = c_k \exp\!\big(2\pi j F_k (t_{\text{tail}} - t_{\text{ref}})\big)$ and $1 - u_k\overline{u_l} = 1 - \exp\!\big(2\pi j (F_k - \overline{F_l})\Delta t\big)$ is evaluated with `-np.expm1`. Dividing $E_{\text{tail},i}$ by $Z_{0,i}$ gives the total electromagnetic energy [J] that port $i$ will dissipate for $t \ge N\Delta t$ under the fitted model.

---

#### 4. Three-window fitting and adaptive stopping rule

**Subsampling without filtering (`decimation_factor`).** Because the explicit CFL timestep $\Delta t$ on a 3D grid is much smaller than the Nyquist interval $1/(2 f_{\max})$ of the excited RF band, `decimation_factor(dt_s, fmax_hz, alias_margin=2.0)` selects the integer stride

```math
D = \max\!\left(1,\, \left\lfloor \frac{1}{2\,\text{alias\_margin}\,f_{\max}\,\Delta t} \right\rfloor\right), \tag{4.1}
```

keeping the decimated Nyquist frequency $1/(2 D\Delta t) \ge \text{alias\_margin}\,f_{\max}$. A sum of exponentials subsampled every $D$-th step remains an exact sum of exponentials with per-stride multipliers $u_k^D = \exp(2\pi j F_k D\Delta t)$, requiring no low-pass filter (which would convolve the ring-down with a filter impulse response). The complex frequency is recovered from the principal logarithm $F_k = \ln(u_k^D) / (2\pi j D\Delta t)$ for $|\operatorname{Re} F_k| < 1/(2 D\Delta t)$, while the linear least-squares amplitude fit and all validation norms use every sample at full rate ($\Delta t$), so any aliased out-of-band pole produces a large full-rate residual.

**Three-window causal split and parsimony selection (`fit_ringdown`).** Given a free ring-down slice of length $L = N - n_{\text{free}}$, `fit_ringdown` partitions the samples in strict time order without overlap:
1. `n_heldout = floor(L / 4)` (last quarter), `n_select = floor(L / 4)` (third quarter), and `n_fit_raw = L - n_select - n_heldout` (first half), with the fit window trimmed to its last $n_{\text{fit}} = \min(n_{\text{fit,raw}},\, \text{max\_fit\_samples}\cdot D)$ samples (`max_fit_samples = 600`, `t_ref_s` at the start of the trimmed fit window). Fewer than 24 decimated fit samples raises `ValueError`; an identically zero fit window returns an empty `RingdownModel` with zero tail and zero residuals.
2. For each singular-value cutoff `rcond` in $(10^{-2}, 10^{-3}, \dots, 10^{-10})$, the per-stride multipliers are extracted via `wakis.resonances._matrix_pencil(x_fit[::D], D * dt_s, rcond, pencil=0.4)[0]`, converted to $F_k = \ln(u_k^D)/(2\pi j D\Delta t)$, and filtered to finite decaying poles ($\operatorname{Im} F_k > 0$ and $|u_k^D| < 1$). Duplicate pole counts are skipped. Full-rate complex amplitudes $c_k$ are solved by linear least squares on the $n_{\text{fit}}$ fit samples, and relative $L_2$ residuals $\varepsilon_{\text{fit}}, \varepsilon_{\text{select}} = \|x_{\text{model}} - x\|_2 / \|x\|_2$ are evaluated on the fit and selection windows.
3. Among all candidates satisfying $\varepsilon_{\text{select}} \le \text{parsimony}\cdot\min \varepsilon_{\text{select}}$ (`parsimony = 2.0`), the candidate with the fewest poles is chosen.
4. Its relative $L_2$ residual $\varepsilon_{\text{heldout}}$ is evaluated once on the unseen held-out window, and the exact validated model is used for `tail` without refitting on the validation data.

**Geometric check schedule and four-part stop criterion (`RingdownStopper`).** During `SolverFIT3D.emsolve(..., stop_condition=stopper)`, `RingdownStopper` performs $O(1)$ work per step and runs check $c \in \{0, 1, 2, \dots\}$ when $N - n_{\text{free}}$ first reaches $L_c = \lceil L_0\,\text{growth}^c \rceil$ with $L_0 = 2\,\text{min\_fit\_samples}\,D$ (`min_fit_samples = 120`, `growth = 1.25`). At each check, the running Fourier sums $X_i(f)$ and $I_{s,j}(f)$ are updated incrementally over the newly recorded steps since the previous check, each port voltage is fitted via `fit_ringdown`, and the solver stops if and only if all four machine-observable criteria hold (`tol_s = 1e-3`):

1. **Extrapolated S-column stability**: the last `n_stable = 2` consecutive check-to-check changes $\Delta S = \max_{i,f} |S_{ij}^{(c)}(f) - S_{ij}^{(c-1)}(f)|$ satisfy $\Delta S \le \text{tol}_S$ (requiring at least 3 checks).
2. **Amplified out-of-sample error estimate**: $\text{err}_{\text{est}} = \max_{i,f} \varepsilon_{\text{heldout},i}\,A_i(f) / (\sqrt{Z_{0,i}}|a_j(f)|) \le \text{tol}_S$.
3. **Passivity veto** (when `passive=True`, default): $\text{column\_power\_max} = \max_f \sum_i |S_{ij}(f)|^2 \le 1 + \text{passivity\_margin}$ (`passivity_margin = 10 * tol_s = 1e-2`).
4. **Energy-closure guard** (when `energy_closure_min=0.5` is not `None` and `solver.field_energy` is available):
   ```math
   \text{energy\_closure} = \frac{\sum_{i=1}^{P} E_{\text{tail},i} / Z_{0,i}}{W_{\text{field}}} \ge \text{energy\_closure\_min}. \tag{4.2}
   ```
   For a lossless structure whose only dissipation is the port resistors, Poynting's theorem equates the remaining domain energy $W_{\text{field}}$ (`SolverFIT3D.field_energy`, evaluated from $\mathbf{E}^{n+1}$ and $\mathbf{H}^{n+1/2}$) to the total future port energy $\sum_i E_{\text{tail},i}/Z_{0,i}$ up to the leapfrog half-step staggering ripple $\le \pi f_{\max}\Delta t$. When wave energy is still in flight along a delay line or trapped in an unprobed region before reaching the ports, $E_{\text{tail},i} \approx 0$ while $W_{\text{field}} > 0$, giving $\text{energy\_closure} \ll 0.5$ and preventing a premature stop before the echo arrives (`test_e1_echo_line_energy_guard`).

If `emsolve` reaches `Nt` or stops via `stop_when_energy_decayed` before `RingdownStopper` triggers, `RingdownStopper.finalize` performs a final check at $N$ (provided $N - n_{\text{free}} \ge L_0$) and applies the tail if and only if criteria (2) and (3) hold; otherwise it returns the plain truncated Fourier sum.

---

#### 5. Verification suite and mutation testing

The implementation is verified by `tests/test_130_ringdown_extrapolation.py` and the six-mutation suite `studies/td-extrapolation/run_mutations.py`:

| Test | Target / Physical Property |
| :--- | :--- |
| `test_i1_dtft_chunked` | Chunked `dtft` (`chunk=97`) matches the direct outer-product sum and `wakis.lumped._dtft` to $\le 10^{-13}$ relative on $N = 1013$ samples. |
| `test_i2_tail_and_energy_against_bruteforce` | `RingdownModel.tail` and `RingdownModel.tail_energy` on a 7-pole model (3 conjugate pairs + 1 real pole, $t_{\text{ref}} \ne 0$, samples at $(n + 1/2)\Delta t$) match brute-force summation until $|u|^n < 10^{-17}$ to $\le 10^{-12}$ relative. |
| `test_i3_cut_point_independence` | On the 5-mode + 1 real-pole synthetic signal SY, `dtft(x[:N1]) + tail(N1)` equals `dtft(x[:N2]) + tail(N2)` for $(N_1, N_2) = (3001, 6007)$ to $\le 10^{-9}$ of the spectral peak. |
| `test_i4_decimation_invariance` | Poles fitted on SY ($N = 3001$) with `alias_margin=2.0` and `alias_margin=4.0` have distinct decimation strides $D$ and agree to $\le 10^{-8}$ relative. |
| `test_t1a_exact_ringdown` | On exact SY ($N = 6007$), `extrapolated_dtft` matches all 11 true poles to $\le 10^{-9}$ relative and the exact infinite spectrum to $\le 10^{-9}$ of peak (while truncation error is $\ge 0.1$), with imaginary-to-real time-domain RMS ratio $\le 10^{-8}$. |
| `test_t1b_noisy_ringdown` | On SY with additive white Gaussian noise ($\sigma = 10^{-4}\max|x|$, seeds 11–15, $N = 12011$), extrapolated error is $\le 5\times 10^{-3}$ of peak with effectivity ratio $\text{err}/\text{err}_{\text{est}} \le 5$. |
| `test_t3_heldout_unseen_burst` | On a 3-mode ring-down with an unmodelled burst starting at the held-out boundary $t_b$, $\varepsilon_{\text{select}} \le 10^{-8}$ while $\varepsilon_{\text{heldout}}$ matches $\|\text{burst}\|_2 / \|x\|_2$ on the held-out window within $10\%$. |
| `test_t4_stopper_synthetic_twoport` | `RingdownStopper` on a 4-mode synthetic two-port stops at $n_{\text{stop}} < 20000$ with $\max|S - S_{\text{exact}}| \le 10^{-6}$ (clean) and $\le 3\times 10^{-3}$ (noisy, seeds 21–25), while truncation at $n_{\text{stop}}$ has error $\ge 0.1$ and incremental `dtft` sums match batch `dtft` to $\le 10^{-12}$. |
| `test_t5_energy_guard` | On the T4 signals with a stub `field_energy()` returning $k$ times the exact remaining port energy, $k = 1$ stops with $|\text{energy\_closure} - 1| \le 0.01$, whereas $k = 10$ ($\text{energy\_closure} \approx 0.1 < 0.5$) is vetoed through 40,000 steps (`converged == False`). |
| `test_h1_emsolve_stop_condition_hook` | `SolverFIT3D.emsolve(stop_condition=lambda s, n: n == 122)` halts at `solver.Nt == 123` with 123 port samples. |
| `test_i5_power_wave_identities` | Power-wave identities (1.3) agree with `LumpedPort.power_waves` to $\le 10^{-12}$ relative on the parallel-plate TEM line. |
| `test_l1_low_q_open_line_no_harm` | On the low-$Q$ CPML-terminated two-port line, `s_matrix(..., extrapolate=True, stop_when_energy_decayed=1e-6)` takes the same number of steps as legacy `s_matrix` and agrees to $\le 10^{-10}$. |
| `test_c1_reference_converged` – `test_c5_fitted_poles_vs_perturbation_theory` | Slow 3D PEC cavity benchmark ($62\times 6\times 46\text{ mm}$, $31\times 3\times 23$ cells, two $y$-ports with $R = 5\text{ k}\Omega$, $N_{\text{ref}} = 300000$): reference convergence (`C1`), adaptive stopping in $\le N_{\text{ref}}/10$ steps with $\max|S_{\text{ext}} - S_{\text{ref}}| \le 3\times 10^{-3}$ (`C2`), unitarity defect $\le 5\times 10^{-3}$ and reciprocity $\le 3\times 10^{-3}$ (`C3`, `C6`), energy closure within $\pi f_{\max}\Delta t + 0.02$ (`C4`), and fitted $(f_k, Q_k)$ matching perturbation theory for all in-band $\text{TM}_{m0p}$ modes (`C5`). |
| `test_e1_echo_line_energy_guard` | Slow $1.10\text{ m}$ PEC-shorted TEM delay line ($580$ cells): every check before the round-trip echo $t_{\text{echo}} = 2 L / c_0$ has $\text{energy\_closure} < 0.5$, preventing premature termination until after the echo returns (`max|S11 - S11_ref| <= 3e-3`). |

**Mutation coverage (`studies/td-extrapolation/run_mutations.py`).** Each mutation is injected in-process via `pytest.MonkeyPatch` without any test-only branches in production code:

| Mutation ID | Injected Fault | Target Tests | Physical / Mathematical Effect |
| :--- | :--- | :--- | :--- |
| `MA1` | `RingdownModel.tail` returns zeros | `test_i3_cut_point_independence`, `test_t1a_exact_ringdown`, `test_t4_stopper_synthetic_twoport` | Extrapolated spectrum reduces to the truncated spectrum; error equals the missing tail fraction ($\ge 0.1$). |
| `MA2` | Kernel phase uses $t_{\text{tail}} - \Delta t / 2$ instead of $t_{\text{tail}}$ | `test_i2_tail_and_energy_against_bruteforce`, `test_i3_cut_point_independence`, `test_t1a_exact_ringdown`, `test_t4_stopper_synthetic_twoport` | Multiplies $T(f)$ by $\exp(+j\pi f \Delta t)$, creating a first-order phase error $\approx \pi f \Delta t \gg 10^{-9}$. |
| `MA3` | `eps_heldout` evaluated on the fit window | `test_t3_heldout_unseen_burst` | $\varepsilon_{\text{heldout}}$ drops to machine round-off instead of the unseen burst ratio $\|\text{burst}\|_2 / \|x\|_2$. |
| `MA4` | Decimated pole frequency not divided by $D$ ($F = \ln u / (2\pi j \Delta t)$) | `test_i4_decimation_invariance`, `test_t1a_exact_ringdown` | Extracted frequencies are scaled by the decimation factor $D$, failing decimation invariance and pole matching. |
| `MA5` | Energy-closure guard skipped (`energy_closure_min = None`) | `test_t5_energy_guard` | The $k = 10$ unprobed-energy case stops prematurely despite $90\%$ of the energy residing outside the port model. |
| `MA6` | Negative-frequency conjugate poles ($\operatorname{Re} F < 0$) dropped in `fit_ringdown` | `test_t1a_exact_ringdown`, `test_t4_stopper_synthetic_twoport` | Negative-frequency poles are unmatched and the missing conjugate image tail $\sim 1/(4 Q)$ violates the $10^{-9}$ and $10^{-6}$ accuracy bounds. |

---

#### 6. Study pipeline and output schema

The benchmark study (`studies/td-extrapolation/run_ringdown_study.py`, merged and summarized by `studies/td-extrapolation/merge_results.py --summary` and plotted by `studies/td-extrapolation/plot_ringdown_study.py`) evaluates five arms under `arms.<arm_name>`:
* **Cavity port-impedance scan** (`arms.cavity_r1500`, `arms.cavity_r5000`, `arms.cavity_r15000` with $R \in \{1.5, 5, 15\}\text{ k}\Omega$ and $N_{\text{ref}} = 60 R/\Omega$): records `ref_convergence_diff`, `n_stop`, `n_free`, `decimation`, `err_ext_max`, `err_trunc_stop_max`, `err_est_stop`, `effectivity_stop`, `tail_fraction_max`, `unitarity_defect_ext`, `unitarity_defect_trunc_stop`, `energy_closure_stop`, `energy_closure_bound`, per-mode table `pole_table[*].{mode, f_analytic_hz, f_fit_hz, rel_err_f, q_analytic, q_fit, rel_err_q}`, log-spaced offline convergence trajectories `convergence_curve[*].{n_steps, err_trunc, err_ext, err_est, effectivity}`, energy-decay comparison `energy_levels[*].{decay_threshold, n_steps, err_trunc}`, `energy_level_for_3e_3`, `n_steps_trunc_3e_3`, and timing/break-even metrics `timing.{adaptive_total_s, adaptive_step_s, adaptive_fit_s, mean_total_s, se_total_s, mean_step_s, mean_fit_s, ms_per_step, ref_wall_s, est_trunc_3e_3_wall_s, speedup_vs_trunc_3e_3, time_ratio_se, time_verdict, breakeven_cells}` (plotted in `ringdown_extrapolation_cavity.png` and `ringdown_extrapolation_cavity_convergence.png`).
* **Open low-$Q$ transmission line** (`arms.line_open`): records `nt_legacy`, `nt_extrapolate`, and `max_s_diff` (plotted in panel (c) of `ringdown_extrapolation_limits.png`).
* **PEC-shorted echo delay line** (`arms.line_echo`): records `t_echo_ns`, `guard_on.{n_steps, t_stop_ns, converged, err_max, info}`, and `guard_off.{n_steps, t_stop_ns, converged, err_max, info}` (plotted in panels (a)–(b) of `ringdown_extrapolation_limits.png`).

---

#### 7. Results

All numbers below are produced from the full-study output (`out_full/merged.json`, `git_sha = 8de8756f`, `n2-highmem-8`, `Intel(R) Xeon(R) CPU @ 2.80GHz`, Python `3.12.15`, NumPy `2.5.5`, SciPy `1.18.1`, `quick = False`) and printed directly by `python studies/td-extrapolation/merge_results.py --summary out_full/merged.json`:

**Cavity port-impedance scan ($R \in \{1.5, 5, 15\}\text{ k}\Omega$).** On the $62\times 6\times 46\text{ mm}$ PEC cavity ($31\times 3\times 23 = 2139$ cells, $\Delta t = 1.926\text{ ps}$, $f_{\max} = 10.5\text{ GHz}$, $201$ frequencies over $3.5\text{–}8.5\text{ GHz}$, decimation $D = 12$, source turn-off at $n_{\text{free}} = 551$ or $t_{\text{free}} = 1.06\text{ ns}$), the loaded quality factor $Q \propto R$ scales by a factor of $10$ across the three arms while `RingdownStopper` ($\text{tol}_S = 10^{-3}$) stops at the exact same check $n_{\text{stop}} = 6176$ ($t_{\text{stop}} = 11.89\text{ ns}$, with causal windows fit $[1.06, 6.48]\text{ ns}$, selection $[6.48, 9.19]\text{ ns}$, and held-out $[9.19, 11.89]\text{ ns}$):

| Metric | $R = 1.5\text{ k}\Omega$ (`cavity_r1500`) | $R = 5\text{ k}\Omega$ (`cavity_r5000`) | $R = 15\text{ k}\Omega$ (`cavity_r15000`) |
| :--- | :--- | :--- | :--- |
| Analytic mode $Q$ range ($\text{TM}_{101}\text{–}\text{TM}_{301}$) | $53.2\text{–}177.6$ | $177.4\text{–}591.9$ | $532.3\text{–}1775.8$ |
| Reference steps $N_{\text{ref}}$ ($\max|\Delta S_{\text{ref}}|$ at $0.75 N_{\text{ref}}$) | $90000$ ($4.95\times 10^{-8}$) | $300000$ ($1.64\times 10^{-8}$) | $900000$ ($7.86\times 10^{-9}$) |
| Adaptive stop $n_{\text{stop}}$ (% of $N_{\text{ref}}$) | $6176$ ($6.86\%$) | $6176$ ($2.06\%$) | $6176$ ($0.69\%$) |
| Extrapolated error `err_ext_max` ($\max|S_{\text{ext}} - S_{\text{ref}}|$) | $3.14\times 10^{-6}$ | $1.24\times 10^{-5}$ | $3.18\times 10^{-5}$ |
| Truncated error at $n_{\text{stop}}$ `err_trunc_stop_max` | $0.247$ | $0.739$ | $0.864$ |
| Error estimate `err_est_stop` | $5.08\times 10^{-6}$ | $4.09\times 10^{-5}$ | $8.25\times 10^{-5}$ |
| Effectivity at $n_{\text{stop}}$ (41-point curve range) | $0.618$ ($[0.033, 0.618]$) | $0.302$ ($[0.023, 0.760]$) | $0.386$ ($[0.030, 0.801]$) |
| Tail fraction `tail_fraction_max` | $0.247$ | $0.739$ | $0.864$ |
| Unitarity defect `unitarity_defect_ext` (vs. truncated at $n_{\text{stop}}$) | $2.28\times 10^{-6}$ ($0.380$) | $3.90\times 10^{-6}$ ($0.587$) | $1.53\times 10^{-5}$ ($0.666$) |
| Energy closure `energy_closure_stop` ($\|\text{closure}-1\|$ vs. bound $0.0835$) | $1.0265$ ($0.0265$) | $1.0188$ ($0.0188$) | $1.0104$ ($0.0104$) |
| Plain truncation steps for $\le 3\times 10^{-3}$ `n_steps_trunc_3e_3` (energy level) | $27001$ ($10^{-7}$, $4.37\times n_{\text{stop}}$) | $85501$ ($10^{-7}$, $13.84\times n_{\text{stop}}$) | $212001$ ($10^{-6}$, $34.33\times n_{\text{stop}}$) |
| Adaptive wall time: step + fit = total ($\pm\text{SE}$) | $0.763 + 1.125 = 1.889 \pm 0.007\text{ s}$ | $0.758 + 1.050 = 1.808 \pm 0.017\text{ s}$ | $0.757 + 1.107 = 1.863 \pm 0.064\text{ s}$ |
| Estimated plain-truncation wall time ($\le 3\times 10^{-3}$) / Reference wall time | $3.34\text{ s}$ / $9.21\text{ s}$ | $10.50\text{ s}$ / $31.20\text{ s}$ | $25.98\text{ s}$ / $92.08\text{ s}$ |
| Net wall-clock speedup `speedup_vs_trunc_3e_3` (`time_verdict`) | $1.77 \pm 0.01\times$ (`RESOLVED`) | $5.81 \pm 0.06\times$ (`RESOLVED`) | $13.94 \pm 0.48\times$ (`RESOLVED`) |
| Break-even grid size `breakeven_cells` (on $2139$-cell test bed) | $935$ cells ($934.8$) | $231$ cells ($230.6$) | $94$ cells ($93.9$) |
| Max relative pole error $\max\|\Delta f / f\|$ / $\max\|\Delta Q / Q\|$ | $2.69\times 10^{-3}$ / $2.09\times 10^{-2}$ | $2.92\times 10^{-3}$ / $2.14\times 10^{-3}$ | $2.95\times 10^{-3}$ / $2.68\times 10^{-3}$ |

* **Pole extraction vs. perturbation theory (`pole_table`)**: Across all five in-band modes ($\text{TM}_{101}$ at $4.0576\text{ GHz}$, $\text{TM}_{201}$ at $5.8309\text{ GHz}$, $\text{TM}_{102}$ at $6.9512\text{ GHz}$, $\text{TM}_{301}$ at $7.9514\text{ GHz}$, and $\text{TM}_{202}$ at $8.1151\text{ GHz}$), the matrix pencil recovers the resonant frequencies to $\le 2.95\times 10^{-3}$ relative (bounded by the second-order FIT grid dispersion shift on the $2\text{ mm}$ mesh) and the loaded quality factors to $\le 2.68\times 10^{-3}$ relative for $R \ge 5\text{ k}\Omega$ ($\le 2.09\times 10^{-2}$ at $R = 1.5\text{ k}\Omega$).
* **PEC-shorted echo delay line (`line_echo`)**: On the $1.10\text{ m}$ shorted parallel-plate line ($\Delta t = 2.353\text{ ps}$, round-trip echo time $t_{\text{echo}} = 7.34\text{ ns}$), disabling the energy-closure guard (`guard_off`, `energy_closure_min=None`) causes the stopper to trigger prematurely during the quiet pre-echo interval at $n_{\text{stop}} = 2201$ ($t_{\text{stop}} = 5.18\text{ ns} < t_{\text{echo}}$, `energy_closure` $= 4.65\times 10^{-13}$), missing the entire reflected pulse and producing `err_max` $= 0.997$ ($0.9969$). With the guard enabled (`guard_on`, `energy_closure_min=0.5`), all $4$ pre-echo checks have `energy_closure` $\le 2.34\times 10^{-12}$ and all $12$ checks prior to multi-reflection capture have `energy_closure` $\le 3.16\times 10^{-3} < 0.5$, vetoing early termination until `energy_closure` rises to $0.667 \ge 0.5$ and stopping at $n_{\text{stop}} = 25917$ ($t_{\text{stop}} = 60.98\text{ ns}$) with `err_max` $= 1.93\times 10^{-6}$.
* **Open low-$Q$ transmission line (`line_open`)**: On the CPML-terminated matched line, both legacy `s_matrix` and `s_matrix(..., extrapolate=True)` run `nt_legacy = [501, 501]` and `nt_extrapolate = [501, 501]` steps (`converged = False`, `tail_applied = False`) and produce identical scattering matrices with `max_s_diff` $= 4.72\times 10^{-16}$.

---

#### 8. Limits & failure modes

* **Error estimate is an observable indicator, not a rigorous upper bound**: The amplified tail mass $A(f)$ in Eq. (3.3) scales the held-out time-domain residual $\varepsilon_{\text{heldout}}$ by $\max(1, \tau_k / T_{\text{val}})$ for the poles extracted on the fit window (yielding effectivity ratios in $[0.023, 0.801]$ across all cavity checks). Weakly coupled modes whose amplitude lies below the noise floor (or below the $\sim 10^{-6}$ source-truncation floor) during the fit window are not extracted and cannot contribute to $A(f)$.
* **Energy not yet seen by the ports and heuristic nature of `energy_closure_min`**: Port voltages only observe waves that have reached the port gaps. In long delay lines, multi-reflection echoes, or weakly coupled side cavities, energy still in flight does not appear in $V_i$ (as demonstrated by `line_echo`, where `guard_off` stops at $5.18\text{ ns} < t_{\text{echo}} = 7.34\text{ ns}$ with `energy_closure` $= 4.65\times 10^{-13}$ and `err_max` $= 0.997$, whereas `guard_on` waits until `energy_closure` $= 0.667 \ge 0.5$ at $60.98\text{ ns}$ and achieves `err_max` $= 1.93\times 10^{-6}$). The energy-closure guard $\sum_i (E_{\text{tail},i}/Z_{0,i}) / W_{\text{field}} \ge \text{energy\_closure\_min}$ (`0.5` by default) detects unmodelled field energy in lossless port-terminated structures, but it is a heuristic threshold: in structures with substantial internal ohmic, dielectric, or radiative PML losses, the ports dissipate less than half of $W_{\text{field}}$, so `energy_closure` remains below `0.5` and the simulation falls back to `stop_when_energy_decayed` or `Nt`.
* **Radiating/open structures and waveguide cutoff tails**: Near a waveguide cutoff or in open radiative problems, the late-time Green's function decays algebraically ($t^{-1/2}$ or $t^{-3/2}$) rather than as a finite sum of exponentials. The matrix pencil approximates the branch cut by a cluster of poles whose required order grows with window length, keeping $\varepsilon_{\text{heldout}}$ large so no early stop occurs (on `line_open`, both legacy and `extrapolate=True` take $501$ steps per column with `max_s_diff` $= 4.72\times 10^{-16}$).
* **Closely spaced modes and beat periods**: Resolving a quasi-degenerate mode pair separated by $\Delta f$ requires a fit window duration comparable to the beat period $1/\Delta f$; checks taken at $T_{\text{fit}} \ll 1/\Delta f$ merge the pair into a single effective pole until later checks widen the window.
* **Aliasing if `fmax_hz` is set below the excited spectrum**: Decimation uses no low-pass filter so that the discrete exponential model remains exact. If `fmax_hz` is specified below a strongly excited high-frequency resonance, that resonance can alias into the fitted band; `RingdownStopper` defaults `fmax_hz` to $\max(\max(\text{freqs\_hz}),\, f_0 + 3 f_{\text{width}})$ for a `GaussianSource` to cover the excited spectrum.
* **Continuous sources, nonlinear media, and time-varying media**: Sources that never turn off (`end_time = inf`), Kerr/saturable nonlinearities (`wakis.nonlinear`), or time-varying permittivities (`wakis.time_varying`) violate the autonomous LTI assumption for $n \ge n_{\text{free}}$ and cannot be extrapolated by a fixed-pole exponential sum.
* **Single-precision (`float32`), MPI, and CUDA-graph paths**: Running the solver in `float32` raises the matrix-pencil singular-value floor to $\sim 10^{-6}$. MPI port reductions (`LumpedElement._reduce` and `SolverFIT3D.field_energy`) are wired into `RingdownStopper` but not covered by multi-rank tests, and CUDA-graph capture in `SolverFIT3D.emsolve` (`wakis.gpu_fused.FusedLoop`) is automatically disabled when `stop_condition` is passed.
* **SVD fit overhead on tiny meshes and independent per-port poles**: Because `fit_ringdown` computes the SVD of a Hankel matrix of up to `max_fit_samples = 600` decimated samples across 9 `rcond` values per port, its cumulative wall-clock cost ($1.050\text{–}1.125\text{ s}$ across the checks up to $n_{\text{stop}} = 6176$) is comparable to the stepping time ($0.757\text{–}0.763\text{ s}$ at $0.123\text{–}0.124\text{ ms/step}$) on the $2139$-cell test grid, with measured break-even grid sizes of $935$, $231$, and $94$ cells at $R = 1.5, 5, 15\text{ k}\Omega$ (already $2.3\times\text{–}22.8\times$ smaller than the $2139$-cell test cavity, and orders of magnitude below practical $10^5\text{–}10^7$-cell 3D meshes). Each port is currently fitted independently rather than via a common-pole block-Hankel MIMO matrix pencil.
* **Reference impedance of weakly coupled cavity benchmarks**: In the cavity test bed (`test_c1`–`test_c5`), setting the port impedance to $R = 5\text{ k}\Omega$ achieves weak port loading ($Q \sim 10^2\text{–}10^3$) while referencing the scattering matrix $S$ directly to $Z_0 = 5\text{ k}\Omega$.

---

#### 9. References

* Y. Hua and T. K. Sarkar, "Matrix pencil method for estimating parameters of exponentially damped/undamped sinusoids in noise," *IEEE Trans. Acoust. Speech Signal Process.* **38**(5), 814–824 (1990), doi:10.1109/29.56027.
* T. K. Sarkar and O. Pereira, "Using the matrix pencil method to estimate the parameters of a sum of complex exponentials," *IEEE Antennas Propag. Mag.* **37**(1), 48–55 (1995), doi:10.1109/74.370583.
* V. A. Mandelshtam and H. S. Taylor, "Harmonic inversion of time signals and its applications," *J. Chem. Phys.* **107**, 6756–6769 (1997), doi:10.1063/1.475324.
* W. L. Ko and R. Mittra, "A combination of FD-TD and Prony's methods for analyzing microwave integrated circuits," *IEEE Trans. Microw. Theory Techn.* **39**(12), 2176–2181 (1991), doi:10.1109/22.106561.
* S. Dey and R. Mittra, "Efficient computation of resonant frequencies and quality factors of cavities via a combination of the finite-difference time-domain technique and the Pade approximation," *IEEE Microw. Guided Wave Lett.* **8**(12), 415–417 (1998), doi:10.1109/75.746760.
* K. Kurokawa, "Power waves and the scattering matrix," *IEEE Trans. Microw. Theory Techn.* **13**(2), 194–202 (1965), doi:10.1109/TMTT.1965.1125964.
