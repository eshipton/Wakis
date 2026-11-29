# Common-Pole Rational Macromodeling and Passivity Enforcement (`wakis.vectorfit`)

`wakis.vectorfit` constructs compact, stable, passive state-space and pole-residue macromodels of multiport scattering matrices $S(f)$ computed by `wakis.sparameters.s_matrix` or loaded from Touchstone files (`wakis.sparameters.read_touchstone`). It implements relaxed vector fitting with real-coefficient conjugate-symmetric bases [Gustavsen & Semlyen 1999; Gustavsen 2006], fast multiport QR compression [Deschrijver et al. 2008], exact global passivity assessment via the scattering Hamiltonian eigenvalue test [Boyd et al. 1989; Grivet-Talocia 2004; Gustavsen & Semlyen 2008], and iterative singular-value residue perturbation with a guaranteed uniform-scaling fallback [Dhaene et al. 2009; Grivet-Talocia & Gustavsen 2015].

---

## 1. Physical Problem and Conventions

### 1.1 Phasor, Laplace, and Power-Wave Conventions

Following the time-harmonic convention $\exp(+j\omega t)$ used throughout Wakis (`wakis.lumped`, `wakis.resonances`, `wakis.sparameters`), the complex Laplace frequency variable is

```math
s = 2\pi j f = j\omega \quad [\text{rad/s}], \tag{1.1}
```

implemented by `_laplace_s(freqs_hz)`. For an $N$-port electromagnetic structure with real port reference impedance $Z_0 > 0$ [$\Omega$] (`z0_ohm`, default $50\;\Omega$), the Kurokawa power waves [Kurokawa 1965] at port $i \in \{1, \dots, N\}$ are

```math
a_i = \frac{V_i + Z_{0,i} I_i}{2\sqrt{Z_{0,i}}}, \qquad
b_i = \frac{V_i - Z_{0,i} I_i}{2\sqrt{Z_{0,i}}}, \qquad
b(s) = S(s)\,a(s). \tag{1.2}
```

### 1.2 Common-Pole Proper Rational Macromodel (`RationalModel`)

`RationalModel` represents the $N \times N$ scattering matrix $S(s)$ in pole-residue form with a common pole set $\{p_1, \dots, p_M\}$ shared across all $N^2$ port pairs:

```math
S(s) = D + \sum_{m=1}^{M} \frac{R_m}{s - p_m}, \tag{1.3}
```

where:

* $p_m \in \mathbb{C}$ [rad/s] (`poles_rad_s`, shape `(M,)`) are the model poles. Causality and asymptotic stability require every pole to lie strictly in the open left half-plane, $\operatorname{Re} p_m < 0$ [Triverio et al. 2007].
* $R_m \in \mathbb{C}^{N \times N}$ [rad/s] (`residues`, shape `(M, N, N)`) are the multiport residue matrices.
* $D \in \mathbb{R}^{N \times N}$ [dimensionless] (`d`, shape `(N, N)`) is the real asymptotic direct-coupling matrix $\lim_{\omega \to \infty} S(j\omega) = D$. Because passive scattering parameters are bounded as $\omega \to \infty$, $S(s)$ is proper and contains no linear $s E$ term.

To guarantee a real time-domain impulse response $h(t) = D\,\delta(t) + \sum_{m=1}^{M} R_m \exp(p_m t)\,\Theta(t) \in \mathbb{R}^{N \times N}$, the poles and residues satisfy conjugate symmetry:

1. Every purely real pole $p_m \in \mathbb{R}$ ($\operatorname{Im} p_m = 0$) has a real residue matrix $R_m \in \mathbb{R}^{N \times N}$.
2. Every complex pole $p_m = \sigma_m + j\omega_m$ with $\omega_m > 0$ appears together with its complex-conjugate partner $p_{m+1} = p_m^* = \sigma_m - j\omega_m$ in `poles_rad_s`, and their residue matrices satisfy $R_{m+1} = R_m^*$ (`_partner_residue`). Consequently,

```math
S(-f) = S(f)^* \quad \forall f \in \mathbb{R}. \tag{1.4}
```

### 1.3 Relation to Discrete-Time Ring-Down Poles

A time-domain leapfrog simulation with timestep $\Delta t$ [s] produces a discrete-time transfer function rational in $z^{-1} = \exp(-s \Delta t)$ rather than $s$. In the discrete geometric tail of `wakis.ringdown`, each discrete resonance with complex frequency $F_k = f_k + j g_k$ [Hz] ($g_k > 0$) and continuous-time equivalent Laplace pole $p_k = 2\pi j F_k = -2\pi g_k + 2\pi j f_k$ [rad/s] contributes a term proportional to

```math
\frac{\Delta t}{1 - \exp\bigl((p_k - s)\Delta t\bigr)} = \frac{1}{s - p_k} + \frac{\Delta t}{2} + \frac{(s - p_k)\Delta t^2}{12} + \mathcal{O}\bigl((s - p_k)^3 \Delta t^4\bigr). \tag{1.5}
```

Therefore, fitting the continuous-time rational model (1.3) to a time-domain S-parameter spectrum recovers poles $p_m$ that agree with $2\pi j F_k$ up to $\mathcal{O}((\omega \Delta t)^2)$, while the frequency-independent $\Delta t / 2$ midpoint terms are absorbed into the direct-coupling matrix $D$.

---

## 2. Relaxed Vector Fitting Algorithm

### 2.1 Real-Coefficient Conjugate-Symmetric Basis

Suppose at a given iteration the candidate pole set of total order $M = M_{\text{real}} + 2 M_{\text{pair}}$ is partitioned by `_parse_pole_structure` into $M_{\text{real}}$ real poles $p_r < 0$ and $M_{\text{pair}}$ complex-conjugate pairs $(p_c, p_c^*)$ with $p_c = \sigma_c + j\omega_c$ ($\sigma_c < 0$, $\omega_c > 0$). Rather than solving in complex variables and imposing conjugate constraints a posteriori, `_build_real_basis` defines $M$ basis functions $\phi_1(s), \dots, \phi_M(s)$ with strictly real expansion coefficients [Gustavsen & Semlyen 1999]:

* For each real pole $p_r$:

```math
\phi_r(s) = \frac{1}{s - p_r}, \qquad c_r \in \mathbb{R} \implies R_r = c_r. \tag{2.1}
```

* For each complex-conjugate pair $(p_c, p_c^*)$ with $p_c = \sigma_c + j\omega_c$:

```math
\phi_{c,a}(s) = \frac{1}{s - p_c} + \frac{1}{s - p_c^*} = \frac{2(s - \sigma_c)}{(s - \sigma_c)^2 + \omega_c^2}, \qquad
\phi_{c,b}(s) = \frac{j}{s - p_c} - \frac{j}{s - p_c^*} = \frac{-2\omega_c}{(s - \sigma_c)^2 + \omega_c^2}. \tag{2.2}
```

With real coefficients $(c_{c,a}, c_{c,b}) \in \mathbb{R}^2$, the partial fraction pair is

```math
c_{c,a}\,\phi_{c,a}(s) + c_{c,b}\,\phi_{c,b}(s) = \frac{c_{c,a} + j c_{c,b}}{s - p_c} + \frac{c_{c,a} - j c_{c,b}}{s - p_c^*}, \tag{2.3}
```

so the residue at $p_c$ is $R_c = c_{c,a} + j c_{c,b}$ and the residue at $p_c^*$ is $R_c^* = c_{c,a} - j c_{c,b}$.

### 2.2 Relaxed Pole Relocation and Fast Multiport QR Compression

Let $H_e(s_k)$ ($e \in \{1, \dots, N^2\}$, $k \in \{1, \dots, K\}$) denote the $E = N^2$ flattened port responses at the $K$ frequency samples $s_k = 2\pi j f_k$. Vector fitting introduces a scalar rational weight function sharing the current poles $\{p_m\}$ and shared across all $E$ responses [Gustavsen & Semlyen 1999; Gustavsen 2006]:

```math
\sigma(s) = \sum_{m=1}^{M} q_m \phi_m(s) + q_0, \qquad (q_1, \dots, q_M, q_0) \in \mathbb{R}^{M+1}, \tag{2.4}
```

and solves the linearized homogeneous relation $(\sigma H_e)(s_k) \approx \sum_{m=1}^{M} c_{e,m} \phi_m(s_k) + d_e$:

```math
\sum_{m=1}^{M} c_{e,m} \phi_m(s_k) + d_e - H_e(s_k)\left[\sum_{m=1}^{M} q_m \phi_m(s_k) + q_0\right] \approx 0. \tag{2.5}
```

To avoid the trivial solution $(c_e, d_e, q, q_0) = 0$ without pinning $q_0 = 1$ (which biases pole relocation when noise is present and the initial poles are far from their true locations), Gustavsen's relaxed non-triviality condition [Gustavsen 2006] appends the real constraint row

```math
w_{\text{relax}}\,\operatorname{Re}\sum_{k=1}^{K}\left[\sum_{m=1}^{M} q_m \phi_m(s_k) + q_0\right] = w_{\text{relax}}\,K, \qquad
w_{\text{relax}} = \frac{\sqrt{\sum_{e=1}^{E} \|H_e\|_2^2}}{K}. \tag{2.6}
```

Because $(c_e, d_e) \in \mathbb{R}^{M+1}$ is private to response $e$ while $\tilde{q} = (q_1, \dots, q_M, q_0)^T \in \mathbb{R}^{M+1}$ is global, `vector_fit` compresses the coupled system using one reduced QR factorization per response [Deschrijver et al. 2008]:

1. Form $\Phi_0 = [\phi_1(s), \dots, \phi_M(s), 1] \in \mathbb{C}^{K \times (M+1)}$, stack real and imaginary parts into $X_1 = \begin{bmatrix} \operatorname{Re}\Phi_0 \\ \operatorname{Im}\Phi_0 \end{bmatrix} \in \mathbb{R}^{2K \times (M+1)}$, and normalize the columns of $X_1$ to unit $2$-norm via `_normalize_columns`.
2. For each response $e = 1, \dots, E$, form $\Phi_{q,e} = -\operatorname{diag}(H_e)\Phi_0$, stack real and imaginary parts into $X_{2,e} \in \mathbb{R}^{2K \times (M+1)}$, compute the reduced QR factorization

```math
\begin{bmatrix} X_{1,\text{scaled}} & X_{2,e} \end{bmatrix} = Q_e \begin{bmatrix} R_{11,e} & R_{12,e} \\ 0 & R_{22,e} \end{bmatrix}, \tag{2.7}
```

and retain only the $(M+1) \times (M+1)$ block $R_{22,e}$ multiplying $\tilde{q}$.
3. Stack $R_{22,1}, \dots, R_{22,E}$ together with the relaxed row (2.6) into $M_q \in \mathbb{R}^{(E(M+1)+1)\times(M+1)}$, normalize its columns to unit $2$-norm (`_normalize_columns`), solve in least squares for $\tilde{q}_{\text{scaled}}$, and divide by the column norms to recover $\tilde{q} = (q, q_0)$.

### 2.3 Pole Relocation via Real Companion State Matrix

Let $A_0 \in \mathbb{R}^{M \times M}$ be the block-diagonal matrix with $1 \times 1$ block $[p_r]$ for each real pole and $2 \times 2$ block

```math
A_{0,c} = \begin{bmatrix} \sigma_c & \omega_c \\ -\omega_c & \sigma_c \end{bmatrix}, \qquad
b_{0,c} = \begin{bmatrix} 2 \\ 0 \end{bmatrix} \tag{2.8}
```

for each complex-conjugate pair $p_c = \sigma_c + j\omega_c$ ($\omega_c > 0$), with $b_{0,r} = 1$ for each real pole. Direct inversion gives

```math
(s I_2 - A_{0,c})^{-1} b_{0,c} = \frac{1}{(s - \sigma_c)^2 + \omega_c^2} \begin{bmatrix} s - \sigma_c & \omega_c \\ -\omega_c & s - \sigma_c \end{bmatrix} \begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} \phi_{c,a}(s) \\ \phi_{c,b}(s) \end{bmatrix}, \tag{2.9}
```

so $(s I_M - A_0)^{-1} b_0 = \phi(s)$ holds identically across all real and complex-pair columns. By the matrix determinant lemma,

```math
\sigma(s) = q_0 + q^T (s I_M - A_0)^{-1} b_0 = q_0\,\frac{\det\bigl(s I_M - (A_0 - q_0^{-1} b_0 q^T)\bigr)}{\det(s I_M - A_0)}. \tag{2.10}
```

Thus the zeros of $\sigma(s)$—which become the updated poles of $S(s)$—are the eigenvalues of the real $M \times M$ matrix

```math
H_{\text{pole}} = A_0 - \frac{1}{q_0}\,b_0 q^T \in \mathbb{R}^{M \times M}. \tag{2.11}
```

Because $H_{\text{pole}}$ is real, its eigenvalues are automatically real or occur in exact complex-conjugate pairs. Any eigenvalue with $\operatorname{Re} p \ge 0$ is reflected into the open left half-plane ($\operatorname{Re} p \mapsto -|\operatorname{Re} p|$) by `_canonicalize_poles`. Iteration terminates when the optimal-assignment maximum relative pole shift (`_max_relative_pole_shift`) satisfies $\max_m |p_m^{(\text{new})} - p_m^{(\text{old})}| / |p_m^{(\text{new})}| < \text{tol\_pole}$ (default $10^{-10}$) or `n_iter` (default $20$) is reached.

When `initial_poles_rad_s` is `None`, `_initial_poles` places $\lfloor M/2 \rfloor$ conjugate pairs with $\operatorname{Im} p$ linearly spaced over $2\pi[f_{\min}, f_{\max}]$ and $\operatorname{Re} p = -\operatorname{Im} p / 100$, plus one real pole at $-2\pi f_{\max}$ when $M$ is odd [Gustavsen & Semlyen 1999].

### 2.4 Residue Identification and Hold-Out Order Selection (`vector_fit_auto`)

Once the poles $\{p_m\}$ are fixed, `_solve_residues` assembles the real stacked basis matrix $X_1 \in \mathbb{R}^{2K \times (M+1)}$, scales every column to unit $2$-norm via `_normalize_columns`, records the scaled $2$-norm condition number `cond = np.linalg.cond(X_1_scaled)`, and solves the linear least-squares problem for all $N^2$ responses simultaneously.

`vector_fit_auto(freqs_hz, S, tol, n_poles_min=2, n_poles_max=40, **kw)` performs automatic model-order selection without data leakage:

1. The frequency samples are split into even-indexed training samples (`freqs_hz[0::2]`, `S[0::2]`) and odd-indexed held-out validation samples (`freqs_hz[1::2]`, `S[1::2]`).
2. Candidate orders $M = \text{n\_poles\_min}, \text{n\_poles\_min} + 1, \dots, \text{n\_poles\_max}$ are fitted on the even samples only and evaluated on the odd samples to compute `heldout_rms`.
3. The first candidate satisfying $\text{heldout\_rms} \le \text{tol}$ is returned immediately (or the candidate minimizing `heldout_rms` if `tol` is not reached). The returned `RationalModel` is the exact model validated on the even samples.

---

## 3. Real State-Space Realization and Passivity

### 3.1 Multiport Real State-Space Realization (`to_state_space`)

`RationalModel.to_state_space()` constructs a real state-space quadruple $(A, B, C, D)$ of state dimension $n_x = M N$ by repeating each pole block $N$ times (Kronecker product with $I_N$):

* For each real pole $p_r \in \mathbb{R}$ with real residue $R_r \in \mathbb{R}^{N \times N}$:

```math
A_r = p_r I_N \in \mathbb{R}^{N \times N}, \qquad
B_r = I_N \in \mathbb{R}^{N \times N}, \qquad
C_r = R_r \in \mathbb{R}^{N \times N}. \tag{3.1}
```

* For each complex-conjugate pair $(p_c, p_c^*)$ with $p_c = \sigma_c + j\omega_c$ ($\omega_c > 0$) and residue $R_c = \operatorname{Re} R_c + j\operatorname{Im} R_c \in \mathbb{C}^{N \times N}$ (`_pair_state_space_blocks`):

```math
A_c = \begin{bmatrix} \sigma_c I_N & \omega_c I_N \\ -\omega_c I_N & \sigma_c I_N \end{bmatrix} \in \mathbb{R}^{2N \times 2N}, \qquad
B_c = \begin{bmatrix} 2 I_N \\ 0_{N \times N} \end{bmatrix} \in \mathbb{R}^{2N \times N}, \qquad
C_c = \begin{bmatrix} \operatorname{Re} R_c & \operatorname{Im} R_c \end{bmatrix} \in \mathbb{R}^{N \times 2N}. \tag{3.2}
```

Multiplying out $C_c (s I_{2N} - A_c)^{-1} B_c$ gives

```math
\begin{aligned}
C_c (s I_{2N} - A_c)^{-1} B_c
&= \begin{bmatrix} \operatorname{Re} R_c & \operatorname{Im} R_c \end{bmatrix}
   \frac{1}{(s - \sigma_c)^2 + \omega_c^2}
   \begin{bmatrix} (s - \sigma_c) I_N & \omega_c I_N \\ -\omega_c I_N & (s - \sigma_c) I_N \end{bmatrix}
   \begin{bmatrix} 2 I_N \\ 0 \end{bmatrix} \\
&= \frac{2\operatorname{Re}(R_c)(s - \sigma_c) - 2\omega_c\operatorname{Im}(R_c)}{(s - \sigma_c)^2 + \omega_c^2}
 = \frac{R_c}{s - p_c} + \frac{R_c^*}{s - p_c^*}.
\end{aligned} \tag{3.3}
```

Summing over all blocks plus $D \in \mathbb{R}^{N \times N}$ proves $C(s I_{MN} - A)^{-1} B + D = S(s)$ with strictly real matrices $(A, B, C, D)$.

### 3.2 Derivation of the Scattering Hamiltonian Eigenvalue Test

A stable, real rational scattering macromodel is passive if and only if $I_N - S(j\omega)^H S(j\omega) \succeq 0$ for all $\omega \in \mathbb{R}$, or equivalently $\sigma_{\max}(S(j\omega)) \le 1$ for all $\omega \ge 0$ [Triverio et al. 2007; Grivet-Talocia & Gustavsen 2015].

Suppose $\sigma_{\max}(D) < 1$ so that $R = D^T D - I_N$ and $Q = D D^T - I_N$ are nonsingular. A singular value $\sigma_i(S(j\omega_0))$ equals $1$ at angular frequency $\omega_0$ if and only if there exist non-zero right and left singular vectors $u, v \in \mathbb{C}^N$ satisfying

```math
S(j\omega_0)\,u = v, \qquad S(j\omega_0)^H\,v = u. \tag{3.4}
```

Because $(A, B, C, D)$ are real matrices, $S(j\omega_0)^H = B^T(-j\omega_0 I - A^T)^{-1} C^T + D^T$. Define the auxiliary state vectors

```math
x = (j\omega_0 I - A)^{-1} B u \implies j\omega_0 x = A x + B u, \tag{3.5a}
```

```math
y = (-j\omega_0 I - A^T)^{-1} C^T v \implies j\omega_0 y = -A^T y - C^T v. \tag{3.5b}
```

In terms of $(x, y)$, Eq. (3.4) reads

```math
v = C x + D u, \qquad u = B^T y + D^T v. \tag{3.6}
```

Substituting $v = C x + D u$ into the second equation of (3.6) gives $u = B^T y + D^T C x + D^T D u$, or $(D^T D - I_N) u = -(D^T C x + B^T y)$. With $R = D^T D - I_N$ and $Q = D D^T - I_N$, together with the push-through identity $I_N - D(D^T D - I_N)^{-1} D^T = -(D D^T - I_N)^{-1} = -Q^{-1}$, solving for $u$ and $v$ yields

```math
u = -R^{-1}(D^T C x + B^T y), \qquad
v = (I_N - D R^{-1} D^T) C x - D R^{-1} B^T y = -Q^{-1} C x - D R^{-1} B^T y. \tag{3.7}
```

Substituting Eq. (3.7) into Eqs. (3.5a)–(3.5b) gives the linear eigenvalue problem $j\omega_0 \begin{bmatrix} x \\ y \end{bmatrix} = M \begin{bmatrix} x \\ y \end{bmatrix}$ with the $2 n_x \times 2 n_x$ real scattering Hamiltonian matrix (`_hamiltonian_matrix`) [Boyd et al. 1989; Grivet-Talocia 2004]:

```math
M = \begin{bmatrix}
A - B R^{-1} D^T C & -B R^{-1} B^T \\
C^T Q^{-1} C & -A^T + C^T D R^{-1} B^T
\end{bmatrix}, \qquad
R = D^T D - I_N, \quad Q = D D^T - I_N. \tag{3.8}
```

Note that this test relies on $(A, B, C, D)$ being the real state-space realization of Section 3.1, and it detects any singular value $\sigma_i(S(j\omega_0)) = 1$ ($i = 1, \dots, N$), not only the largest singular value $\sigma_{\max}$.

* `singular_value_crossings_hz()`: computes the eigenvalues $\lambda$ of $M$, selects candidates on the positive imaginary axis satisfying $|\operatorname{Re}\lambda| \le 10^{-8}|\lambda|$ and $\operatorname{Im}\lambda > 0$, evaluates the singular values of $S(j\operatorname{Im}\lambda)$, and retains frequencies $f = \operatorname{Im}\lambda / (2\pi)$ where $\min_i |\sigma_i(S(2\pi j f)) - 1| \le 10^{-6}$.
* `passivity_violations()`: partitions $[0, \infty)$ at the crossing frequencies $0 < f_1 < \dots < f_L$ into $[0, f_1]$, $[f_k, f_{k+1}]$, and $[f_L, \infty)$ (tested at midpoint or $2 f_L$). Intervals where $\sigma_{\max} > 1$ at the test point are marked as violating, adjacent violating intervals (which occur when a secondary singular value $\sigma_2$ crosses $1$ inside a band where $\sigma_1 > 1$) are merged, and the peak `(f_peak_hz, sigma_peak)` on each merged band is found by bounded scalar maximization (`scipy.optimize.minimize_scalar`).
* `is_passive()`: returns `True` iff $\operatorname{Re} p_m < 0$ for all $m$, $\sigma_{\max}(D) \le 1$, and `passivity_violations()` is empty.

### 3.3 Iterative Residue Perturbation and Uniform-Scaling Fallback (`enforce_passivity`)

`RationalModel.enforce_passivity(freqs_hz, margin=1e-3, max_iter=50, n_band=21)` enforces $\sigma_{\max}(S(j\omega)) \le 1$ while keeping the poles fixed:

1. **Passive fast path**: If `self.is_passive()` is already `True`, the model is returned unchanged (`rms_change = 0.0`, `n_iter = 0`).
2. **Asymptotic feedthrough clipping**: If $\sigma_{\max}(D) > 1 - \text{margin}$, the singular values of $D$ are clipped to $1 - \text{margin}$.
3. **Iterative singular-value residue perturbation** (up to `max_iter` iterations, default $50$):
   * Locate all violating bands via `passivity_violations()`. If none remain and `is_passive()` holds, stop.
   * Sample each violating band at `n_band` (default $21$) uniform frequencies plus its peak $f_{\text{peak}}$, and form the sorted union $f_{\text{union}}$ of these band samples with the caller's `freqs_hz`.
   * At every frequency $f_q \in f_{\text{union}}$, compute the singular value decomposition $S(2\pi j f_q) = U_q \operatorname{diag}(\sigma_q) V_q^H$ and form the excess matrix

```math
\Delta S_{\text{viol}}(2\pi j f_q) = U_q\,\operatorname{diag}\!\bigl(\max(\sigma_q - (1 - \text{margin}),\, 0)\bigr)\,V_q^H, \tag{3.9}
```

   which vanishes at all passive frequencies where $\sigma_{\max} \le 1 - \text{margin}$.
   * Fit $\Delta S_{\text{viol}}$ over $f_{\text{union}}$ in linear least squares using `_solve_residues(..., include_d=False)` with the model's fixed poles (conjugate-symmetric residues only, $D = 0$), and subtract the fitted residue perturbation $\Delta R_m$ from $R_m$. (This singular-value clipping of a fixed-pole scattering model follows the concept of Dhaene, Deschrijver & Stevens [2009], implemented here as a simplified unweighted least-squares variant over $f_{\text{union}}$.)
4. **Guaranteed uniform-scaling fallback**: If any violation persists after `max_iter` iterations, both $R_m$ and $D$ are scaled uniformly by $1 / (\sigma_{\text{peak,before}}(1 + \text{margin}))$, which is guaranteed passive everywhere, and `info["method"]` is reported as `"uniform_scaling_fallback"` instead of `"residue_perturbation"`.

---

## 4. Verification and Mutation Analysis

### 4.1 Verification Suite (`tests/test_131_vectorfit_passivity.py`)

The test suite exercises `wakis.vectorfit` on analytical and circuit benchmarks over $f \in [0.05, 6]\;\text{GHz}$ ($211$ samples; $61$ samples in `V3`), where the 2-port lossy ladder `LD` ($Z_0 = 50\;\Omega$) consists of:

* Shunt branch 1: $C_1 = 1.2\;\text{pF}$ in series with $R_{c1} = 4\;\Omega$,
* Series branch 2: $L_1 = 6.8\;\text{nH}$ in series with $R_{l1} = 1.5\;\Omega$,
* Shunt branch 3: ($C_2 = 2.2\;\text{pF}$ in series with $R_{c2} = 4\;\Omega$) in parallel with $R_p = 1\;\text{k}\Omega$ to ground,
* Series branch 4: $L_2 = 5.6\;\text{nH}$ in series with $R_{l2} = 1.5\;\Omega$,
* Shunt branch 5: $C_3 = 1.0\;\text{pF}$ in series with $R_{c3} = 4\;\Omega$.

Its exact poles are computed independently from the eigenvalues of the $5 \times 5$ Kirchhoff state matrix for the state vector $[v_{C1}, v_{C2}, v_{C3}, i_{L1}, i_{L2}]^T$ of the doubly terminated network.

| Test ID | Function in `tests/test_131_vectorfit_passivity.py` | Physical / Numerical Property Verified | Pre-Registered Threshold |
| :--- | :--- | :--- | :--- |
| `V1` | `test_v1_exact_rational_recovery` | 2-port 7-pole ($3$ conjugate pairs + $1$ real pole, seed $5$) exact recovery and conjugate symmetry $S(-f) = S(f)^*$ | Pole rel. err $\le 10^{-8}$, $\max\|S_{\text{fit}} - S\| \le 10^{-10}$, realness err $\le 10^{-13}$ |
| `V2` | `test_v2_ladder_poles_and_conditioning` | 5-pole ladder pole recovery vs $5\times 5$ Kirchhoff state matrix, fit accuracy, scaled condition number, and passivity ($20001$-point grid up to $60\;\text{GHz}$) | Pole rel. err $\le 10^{-6}$, max err $\le 10^{-8}$, $\mathrm{cond} \le 10^8$, analytic $\sigma_{\max} \le 1 - 10^{-3}$, `is_passive()` `True` |
| `V3` | `test_v3_rc_load_convention` | 1-port parallel RC load ($C = 2\;\text{pF} \parallel 50\;\Omega$, $\tau = Z_0 C$), $S_{11}(s) = -1 + (2/\tau)/(s + 2/\tau)$ verifying $s = 2\pi j f$ sign and $2\pi$ factor | Pole, residue, and $D$ rel. err $\le 10^{-8}$ |
| `V4` | `test_v4_order_selection_with_noise` | `vector_fit_auto(tol=3e-4)` on ladder + complex Gaussian noise ($\sigma = 10^{-4}$ per real/imag entry, seeds $31\dots 35$) vs under-fitted $M=2$ control | Selected order $5 \le M \le 7$, held-out RMS $\le 3\times 10^{-4}$, control $M=2$ held-out RMS $\ge 3\times 10^{-3}$ |
| `P1` | `test_p1_state_space_realization` | Equivalence of real state-space transfer function $C(sI - A)^{-1}B + D$ and pole-residue evaluation on 7-pole 2-port model | $\max\|S_{\text{ss}} - S_{\text{direct}}\| \le 10^{-12}$ |
| `P2` | `test_p2_hamiltonian_crossings_and_violation_bands` | `singular_value_crossings_hz` on ladder scaled to $\sigma_{\text{peak}} = 1.04$ vs brute-force `brentq` crossings of all singular values; violation band bracketing peak | Equal crossing count ($\ge 1$), rel. err $\le 10^{-6}$, peak inside band |
| `P3` | `test_p3_passivity_enforcement` | `enforce_passivity(margin=1e-3)` on scaled ladder vs uniform scaling by $1/(\sigma_{\text{peak}}(1 + \text{margin}))$; invariance of already-passive model | `is_passive()` `True`, dense $\sigma_{\max} \le 1$, `method == "residue_perturbation"`, RMS change $<$ uniform scaling |
| `X1` | `test_x1_touchstone_and_npz_roundtrip` | `write_touchstone` / `read_touchstone` and `.npz` `save` / `load` round-trip | Touchstone max err $\le 10^{-10}$, `.npz` arrays exact |

### 4.2 Mutation Suite (`studies/vectorfit-macromodel/run_mutations.py`)

`studies/vectorfit-macromodel/run_mutations.py` applies six targeted monkeypatches (`MB1`–`MB6`) to `wakis.vectorfit` in-process and runs the corresponding tests in `tests/test_131_vectorfit_passivity.py`:

| Mutation | Monkeypatched Component | Target Tests | Derived Physical / Numerical Effect | Result |
| :--- | :--- | :--- | :--- | :--- |
| `MB1_hamiltonian_cqc_sign_flip` | Negate bottom-left $C^T Q^{-1} C$ block in `_hamiltonian_matrix` | `test_p2_hamiltonian_crossings_and_violation_bands` | Perturbs characteristic polynomial of $M$, rotating imaginary-axis singular-value crossing eigenvalues into the complex plane so crossings are missed | Caught |
| `MB2_enforce_passivity_noop` | `RationalModel.enforce_passivity` returns `self` unchanged | `test_p3_passivity_enforcement` | Scaled ladder retains $\sigma_{\text{peak}} = 1.04 > 1$, failing `enforced.is_passive()` | Caught |
| `MB3_partner_residue_unconjugated` | `_partner_residue` returns $R$ instead of $R^*$ | `test_v1_exact_rational_recovery` | Breaks conjugate symmetry of complex pole pairs, violating $S(-f) = S(f)^*$ and distorting $S(f)$ | Caught |
| `MB4_no_column_scaling` | `_normalize_columns` returns unscaled columns | `test_v2_ladder_poles_and_conditioning` | Cauchy columns $\sim 1/|s| \sim 10^{-10}\;\text{s/rad}$ against unit constant column yield $\mathrm{cond}(X_1) > 10^9 > 10^8$ | Caught |
| `MB5_pair_b_c_swapped` | Swap roles of $B$ and $C$ for pairs (`[2I; 0]` on output $C$) in `_pair_state_space_blocks` | `test_p1_state_space_realization` | Antisymmetry of $\pm\omega I_N$ off-diagonal in $(sI - A_c)^{-1}$ flips sign of $2\omega\operatorname{Im} R_c$ in Eq. (3.3), breaking state-space equivalence | Caught |
| `MB6_s_without_two_pi` | `_laplace_s` returns $j f$ instead of $2\pi j f$ | `test_v2_ladder_poles_and_conditioning`, `test_v3_rc_load_convention` | Fitted poles and residues are scaled by $1/(2\pi)$, failing reference pole comparisons | Caught |

---

## 5. Study and Figures (`studies/vectorfit-macromodel/`)

`studies/vectorfit-macromodel/run_vectorfit_study.py` and `studies/vectorfit-macromodel/plot_vectorfit_study.py` quantify pole accuracy, hold-out order selection under additive noise, Hamiltonian crossing accuracy, and the in-band perturbation tradeoff between iterative residue perturbation and uniform scaling.

### 5.1 Pre-Registered Study Predictions (`predictions`)

* `predictions.V2_ladder_exact_poles`: 5-pole relaxed vector fitting on the 2-port lossy LC ladder (`ladder_fit`) recovers the $5 \times 5$ Kirchhoff state-matrix eigenvalues to relative error $\le 10^{-6}$ (`ladder_fit.pole_rel_err`) with maximum S-matrix error $\le 10^{-8}$ (`ladder_fit.max_error`) and scaled least-squares condition number $\le 10^8$ (`ladder_fit.cond`).
* `predictions.V4_holdout_order_selection`: Under complex Gaussian noise with standard deviation $10^{-4}$ on real and imaginary parts across seeds $31\dots 35$ (`ladder_fit.noisy_order_selection.seeds`), `vector_fit_auto` with `tol = 3e-4` selects $5 \le M \le 7$ (`selected_n_poles`) with `heldout_rms <= 3e-4`, whereas an under-fitted $M = 2$ model yields `control_n2_heldout_rms >= 3e-3`.
* `predictions.P2_hamiltonian_crossings`: On the ladder macromodel scaled by `passivity.scale_alpha` so that `passivity.sigma_peak_before = 1.04`, the positive imaginary-axis eigenvalues of $M$ (`passivity.hamiltonian_crossings_hz`) agree with brute-force `brentq` crossings (`passivity.bruteforce_crossings_hz`) of all singular values to relative error $\le 10^{-6}$ (`passivity.crossing_rel_err`).
* `predictions.P3_passivity_enforcement`: Iterative residue perturbation (`passivity.enforcement.method == "residue_perturbation"`) restores global passivity (`passivity.enforcement.is_passive_after == True`, `passivity.enforcement.sigma_max_dense_after <= 1.0`) with smaller in-band RMS change (`passivity.enforcement.rms_change_perturbation`) than uniform scaling (`passivity.enforcement.rms_change_uniform_scaling`, ratio `passivity.enforcement.rms_ratio_vs_uniform < 1.0`).

### 5.2 Study Output Schema and Figures

Running

```bash
python studies/vectorfit-macromodel/run_vectorfit_study.py --quick --out <dir>
python studies/vectorfit-macromodel/plot_vectorfit_study.py --results <dir>/vectorfit_study.json --outdir <dir> --summary
```

writes `vectorfit_study.json` (and `vectorfit_study_quick.json` in `--quick` mode), prints the quantitative summary via `--summary`, and renders two figures:

1. `vectorfit_ladder_fit.png`:
   * Panel (a) (`Data vs. fit`): $|S_{11}(f)|$ and $|S_{21}(f)|$ from the ABCD chain (`ladder_fit.s11_abcd_abs`, `ladder_fit.s21_abcd_abs`) vs the $M = 5$ rational model (`ladder_fit.s11_fit_abs`, `ladder_fit.s21_fit_abs`) over `ladder_fit.freqs_hz`.
   * Panel (b) (`Pole map`): Complex $s$-plane pole map comparing the $5 \times 5$ Kirchhoff eigenvalues (`ladder_fit.exact_poles_rad_s_real`, `ladder_fit.exact_poles_rad_s_imag`) against `poles_rad_s` (`ladder_fit.fitted_poles_rad_s_real`, `ladder_fit.fitted_poles_rad_s_imag`).
   * Panel (c) (`Hold-out scan`): Held-out RMS validation error vs model order $M$ for noiseless data (`ladder_fit.noiseless_order_scan[*].heldout_rms`) and noisy data across seeds $31\dots 35$ (`ladder_fit.noisy_order_selection.seeds[*].scan[*].heldout_rms`) against `ladder_fit.noisy_order_selection.tol`.
2. `vectorfit_passivity.png`:
   * Panel (a) (`Passivity & crossings`): Largest singular value $\sigma_{\max}(S(f))$ vs frequency (`passivity.curves.f_plot_hz`) before enforcement (`passivity.curves.sigma1_before`), after residue perturbation (`passivity.curves.sigma1_after_pert`), and after uniform scaling (`passivity.curves.sigma1_after_uniform`), with vertical markers at `passivity.hamiltonian_crossings_hz`.
   * Panel (b) (`Perturbation |\Delta S(f)|`): Entrywise RMS and maximum perturbation $|\Delta S(f)|$ for iterative residue perturbation (`passivity.curves.delta_s_rms_pert`, `passivity.curves.delta_s_max_pert`) versus uniform scaling (`passivity.curves.delta_s_rms_uniform`, `passivity.curves.delta_s_max_uniform`). Residue perturbation localizes $|\Delta S(f)|$ to the violating low-frequency band (`passivity.violation_bands_before`) and reduces the overall in-band RMS error (`passivity.enforcement.rms_ratio_vs_uniform`), while concentrating the peak correction near the passivity violation.

### 5.3 Results

Executing `python studies/vectorfit-macromodel/plot_vectorfit_study.py --results out_full/vf/vectorfit_study.json --summary` on the full-study dataset (`quick = False`, `wall_time_s = 1.244 s`, `git_sha = d59e8bd82122695e6cf41a94e7f3d452d6c498fe`) yields the following quantitative results:

* **5-pole lossy LC ladder recovery (`ladder_fit`, `V2`)**:
  Over $211$ uniform frequency samples in $f \in [0.05, 6.00]\;\text{GHz}$ ($106$ even training samples and $105$ odd validation samples), the ABCD reference magnitudes transition from $|S_{11}(0.05\;\text{GHz})| = 0.00635$ and $|S_{21}(0.05\;\text{GHz})| = 0.94642$ to $|S_{11}(6.00\;\text{GHz})| = 0.85323$ and $|S_{21}(6.00\;\text{GHz})| = 0.00524$. Relaxed vector fitting with $M = 5$ poles converges in `n_iter = 2` iterations and recovers the five eigenvalues of the $5 \times 5$ Kirchhoff state matrix—one real pole at $p_2 = -1.127205\times 10^{10}\;\text{rad/s}$ ($p_2/(2\pi) = -1.794003\;\text{GHz}$) and two complex-conjugate pairs at $p_{1,3} = (-8.828434\times 10^{9} \pm j\,7.933474\times 10^{9})\;\text{rad/s}$ ($p_{1,3}/(2\pi) = (-1.405089 \pm j\,1.262652)\;\text{GHz}$) and $p_{0,4} = (-4.233122\times 10^{9} \pm j\,1.442666\times 10^{10})\;\text{rad/s}$ ($p_{0,4}/(2\pi) = (-0.673722 \pm j\,2.296074)\;\text{GHz}$)—to maximum relative error `pole_rel_err = 2.162e-15` (threshold $\le 10^{-6}$). The fitted macromodel attains entrywise RMS error `rms_error = 2.795e-15`, maximum error `max_error = 2.237e-14` (threshold $\le 10^{-8}$), column-scaled residue least-squares condition number `cond = 42.66` (`4.266e+01`, threshold $\le 10^8$), residue dynamic range `residue_dynamic_range = 3.923`, and real state-space realization consistency `state_space_max_diff = 1.163e-15` (threshold $\le 10^{-12}$).
* **Noiseless and noisy hold-out order selection (`noiseless_order_scan`, `noisy_order_selection`, `V4`)**:
  In the noiseless even/odd hold-out scan across orders $M = 1 \dots 10$, `heldout_rms` drops monotonically across the under-fitted orders—`5.298e-01` ($M = 1$), `3.028e-01` ($M = 2$), `1.277e-01` ($M = 3$), and `1.998e-02` ($M = 4$)—to `2.685e-15` at the true order $M = 5$ (`fit_rms = 2.923e-15`, `max_error = 2.243e-14`, `cond = 4.267e+01`). For $M = 6 \dots 10$, `heldout_rms` remains at the floating-point floor (`2.484e-15` to `2.663e-15`) while the scaled basis condition number increases from `8.000e+06` ($M = 6$) and `3.367e+10` ($M = 7$) to `7.546e+15` ($M = 10$). Under complex Gaussian noise with `noise_std = 1.0e-04` and threshold `tol = 3.0e-04` across all $5$ seeds ($31 \dots 35$), `vector_fit_auto` selects `selected_n_poles = 5` on every seed (`[5, 5, 5, 5, 5]`), with `heldout_rms` in `[1.350e-04, 1.477e-04]` (mean `1.412e-04`: `1.477e-04`, `1.455e-04`, `1.400e-04`, `1.350e-04`, `1.377e-04` for seeds $31 \dots 35$) and `fit_rms` in `[1.352e-04, 1.435e-04]` (mean `1.398e-04`), whereas the under-fitted $M = 2$ control yields `control_n2_heldout_rms = 3.028e-01` on all $5$ seeds (threshold $\ge 3 \times 10^{-3}$).
* **Hamiltonian passivity assessment and residue-perturbation enforcement (`passivity`, `P2`, `P3`)**:
  The unscaled $M = 5$ ladder model is passive (`orig_is_passive = True`) with dense peak singular value `orig_sigma_max_ana_dense = 0.951255` (`orig_sigma_peak_fit = 0.951255`). Scaling $R_m$ and $D$ by `scale_alpha = 1.093292` raises the peak singular value to `sigma_peak_before = 1.040000` at $f_{\text{peak}} = 0.000000\;\text{GHz}$. The $20 \times 20$ real scattering Hamiltonian matrix identifies two positive-frequency unit-singular-value crossings at `0.764126 GHz` (`764126036.84 Hz`, where $\sigma_2(S) = 1$) and `1.727062 GHz` (`1727061770.49 Hz`, where $\sigma_1(S) = 1$), agreeing with brute-force `brentq` crossings (`764126036.84 Hz` and `1727061770.49 Hz`) to relative error `crossing_rel_err = 2.387e-13` (threshold $\le 10^{-6}$) and defining the merged violation band $[0.000000, 1.727062]\;\text{GHz}$. `enforce_passivity(freqs_hz, margin=1e-3)` converges in `n_iter = 7` iterations via `"residue_perturbation"` (`is_passive_after = True`, `sigma_peak_after = 0.999835`, `sigma_max_dense_after = 0.999835`). Across $f \in [0.05, 6.00]\;\text{GHz}$, residue perturbation produces an in-band RMS change of `rms_change_perturbation = 1.075e-02` (`0.010754`, `max_change_perturbation = 3.848e-02`) versus `rms_change_uniform_scaling = 2.570e-02` (`0.025700`, `max_change_uniform_scaling = 4.079e-02`) for uniform scaling, achieving `rms_ratio_vs_uniform = 0.4184` ($41.84\%$ of the uniform-scaling RMS perturbation). At the $0.00\;\text{GHz}$ violation peak, residue perturbation and uniform scaling apply similar corrections (`rms_pert = 2.726e-02`, `max_pert = 3.851e-02` vs `rms_unif = 2.885e-02`, `max_unif = 4.079e-02`), while at $6.00\;\text{GHz}$ inside the passive region residue perturbation reduces $|\Delta S|$ to `rms_pert = 3.211e-03` (`max_pert = 3.823e-03`) compared with `rms_unif = 2.600e-02` (`max_unif = 3.677e-02`) for uniform scaling.

---

## 6. Limits & Failure Modes

* **Interleaved hold-out order selection requires smooth frequency sampling**: `vector_fit_auto` splits `freqs_hz` into even training samples and odd validation samples. If the frequency grid is too coarse relative to a high-$Q$ resonance linewidth ($\Delta f \gtrsim f_k / Q_k$), a narrow resonance peak can fall primarily on an odd sample and be under-resolved on the even training grid.
* **Out-of-band passivity relies on the rational model's analytic extrapolation**: While the Hamiltonian eigenvalue test (`singular_value_crossings_hz`, `passivity_violations`) certifies $\sigma_{\max}(S(j\omega)) \le 1$ across the entire continuous frequency axis $\omega \in [0, \infty)$, any passivity violation detected outside the sampled band `[f_min, f_max]` is a property of the extrapolated low-order model; physical waveguide or cavity modes above `f_max` are not represented.
* **Residue perturbation is non-optimal and can fall back to uniform scaling**: The fixed-pole least-squares clipping loop in `enforce_passivity` is a simplified heuristic inspired by Dhaene, Deschrijver & Stevens [2009], not a constrained convex $H_2$-optimal or Hamiltonian-eigenvalue perturbation solver [Grivet-Talocia 2004; Gustavsen & Semlyen 2001; Gustavsen 2010]. For models with severe passivity violations or tightly coupled poles where `max_iter` iterations do not eliminate all violating bands, `enforce_passivity` falls back to `"uniform_scaling_fallback"`, which guarantees passivity at the cost of global attenuation across the band.
* **Lossless asymptotic feedthrough ($\sigma_i(D) = 1$) is excluded from the Hamiltonian matrix**: When any singular value of $D$ equals $1$ (a structure that is lossless at $\omega \to \infty$), $R = D^T D - I_N$ and $Q = D D^T - I_N$ in Eq. (3.8) are singular and `singular_value_crossings_hz()` raises `ValueError`. In `enforce_passivity`, singular values of $D$ exceeding $1 - \text{margin}$ are clipped prior to running the Hamiltonian loop.
* **Continuous-$s$ vs discrete-time dispersion ($\mathcal{O}((\omega\Delta t)^2)$)**: Fitting a continuous-time rational function of $s = 2\pi j f$ to a discrete-time FDTD/FIT spectrum introduces the $\mathcal{O}((\omega\Delta t)^2)$ mapping difference of Eq. (1.5) between $z^{-1} = \exp(-s\Delta t)$ and a finite-order rational function of $s$.
* **No propagation delay extraction**: `RationalModel` does not factor out port-to-port propagation delays $\exp(-s\tau_{ij})$. Electrically long transmission lines or delay lines with large phase winding $\omega \tau_{ij} \gg \pi$ require high pole counts to approximate the delay rational-polynomially.

---

## 7. References

1. Y. Hua and T. K. Sarkar, "Matrix pencil method for estimating parameters of exponentially damped/undamped sinusoids in noise," *IEEE Trans. Acoust., Speech, Signal Process.* **38**(5), 814–824 (1990), doi:[10.1109/29.56027](https://doi.org/10.1109/29.56027).
2. T. K. Sarkar and O. Pereira, "Using the matrix pencil method to estimate the parameters of a sum of complex exponentials," *IEEE Antennas Propag. Mag.* **37**(1), 48–55 (1995), doi:[10.1109/74.370583](https://doi.org/10.1109/74.370583).
3. K. Kurokawa, "Power waves and the scattering matrix," *IEEE Trans. Microw. Theory Techn.* **13**(2), 194–202 (1965), doi:[10.1109/TMTT.1965.1125964](https://doi.org/10.1109/TMTT.1965.1125964).
4. B. Gustavsen and A. Semlyen, "Rational approximation of frequency domain responses by vector fitting," *IEEE Trans. Power Deliv.* **14**(3), 1052–1061 (1999), doi:[10.1109/61.772353](https://doi.org/10.1109/61.772353).
5. B. Gustavsen, "Improving the pole relocating properties of vector fitting," *IEEE Trans. Power Deliv.* **21**(3), 1587–1592 (2006), doi:[10.1109/TPWRD.2005.860281](https://doi.org/10.1109/TPWRD.2005.860281).
6. D. Deschrijver, M. Mrozowski, T. Dhaene, and D. De Zutter, "Macromodeling of multiport systems using a fast implementation of the vector fitting method," *IEEE Microw. Wireless Compon. Lett.* **18**(6), 383–385 (2008), doi:[10.1109/LMWC.2008.922585](https://doi.org/10.1109/LMWC.2008.922585).
7. S. Boyd, V. Balakrishnan, and P. Kabamba, "A bisection method for computing the H-infinity norm of a transfer matrix and related problems," *Math. Control Signals Syst.* **2**(3), 207–219 (1989), doi:[10.1007/BF02551385](https://doi.org/10.1007/BF02551385).
8. S. Grivet-Talocia, "Passivity enforcement via perturbation of Hamiltonian matrices," *IEEE Trans. Circuits Syst. I* **51**(9), 1755–1769 (2004), doi:[10.1109/TCSI.2004.834527](https://doi.org/10.1109/TCSI.2004.834527).
9. B. Gustavsen and A. Semlyen, "Enforcing passivity for admittance matrices approximated by rational functions," *IEEE Trans. Power Syst.* **16**(1), 97–104 (2001), doi:[10.1109/59.910786](https://doi.org/10.1109/59.910786).
10. B. Gustavsen and A. Semlyen, "Fast passivity assessment for S-parameter rational models via a half-size test matrix," *IEEE Trans. Microw. Theory Techn.* **56**(12), 2701–2708 (2008), doi:[10.1109/TMTT.2008.2007319](https://doi.org/10.1109/TMTT.2008.2007319).
11. T. Dhaene, D. Deschrijver, and N. Stevens, "Efficient algorithm for passivity enforcement of S-parameter-based macromodels," *IEEE Trans. Microw. Theory Techn.* **57**(2), 415–420 (2009), doi:[10.1109/TMTT.2008.2011201](https://doi.org/10.1109/TMTT.2008.2011201).
12. B. Gustavsen, "Fast passivity enforcement for S-parameter models by perturbation of residue matrix eigenvalues," *IEEE Trans. Adv. Packag.* **33**(1), 257–265 (2010), doi:[10.1109/TADVP.2008.2010508](https://doi.org/10.1109/TADVP.2008.2010508).
13. P. Triverio, S. Grivet-Talocia, M. S. Nakhla, F. G. Canavero, and R. Achar, "Stability, causality, and passivity in electrical interconnect models," *IEEE Trans. Adv. Packag.* **30**(4), 795–808 (2007), doi:[10.1109/TADVP.2007.901567](https://doi.org/10.1109/TADVP.2007.901567).
14. S. Grivet-Talocia and B. Gustavsen, *Passive Macromodeling: Theory and Applications*, Wiley (2015), doi:[10.1002/9781119140931](https://doi.org/10.1002/9781119140931).
