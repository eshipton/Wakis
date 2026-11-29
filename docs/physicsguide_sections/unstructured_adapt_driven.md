# S-parameter-driven adaptive mesh refinement for 3D tetrahedral FIT

Code: `wakis/unstructured/freqdomain.py` (`WavePort`, `rect_te10_port`, `port_faces`, `port_weights`, `driven_system`,
`DrivenSolution`, `solve_driven`, `guide_mesh`), `wakis/unstructured/adapt_driven.py` (`prolong_edges`,
`driven_residual_indicator`, `delta_s_converged`, `DrivenAdaptResult`, `adapt_driven`),
`wakis/unstructured/waveguide_refs.py` (`slab_s_matrix`, `iris_coupling_matrix`, `iris_s_matrix_mm`).
Tests: `tests/test_124_unstructured_adapt_driven.py`.
Mutation audit: `studies/unstructured-adapt-driven/run_mutations.py`.
Study: `studies/unstructured-adapt-driven/` (`run_driven_study.py`, `merge_results.py`, `plot_driven_study.py`).

## 1. Conventions and scope

We consider a lossless three-dimensional waveguide or cavity structure $\Omega \subset \mathbb{R}^3$ excited at a single
frequency $f$ $[\mathrm{Hz}]$ ($\omega = 2\pi f$, vacuum wavenumber $k_0 = \omega / c_0$) through $P$ planar waveguide
ports $\Gamma_1, \dots, \Gamma_P \subset \partial\Omega$, with the remainder of the boundary
$\Gamma_{\mathrm{PEC}} = \partial\Omega \setminus \bigcup_{p=1}^P \Gamma_p$ modelled as a perfect electric conductor
($\mathbf{n} \times \mathbf{E} = \mathbf{0}$).

Throughout `wakis.unstructured.freqdomain`, `wakis.unstructured.adapt_driven`, and `wakis.unstructured.waveguide_refs`:
* **Time-harmonic convention**: All phasors follow the Wakis convention $\exp(+j\omega t)$ (`wakis.unstructured.ports3d.dtft`),
  so a forward wave propagating in $+\zeta$ varies as $\exp(-j\beta\zeta)$.
* **SI units in public names**: Public parameters, attributes, and history keys carry explicit SI units:
  `f_hz` $[\mathrm{Hz}]$, `beta_per_m` $[\mathrm{m}^{-1}]$, `admittance_s` $[\mathrm{S}]$, `h_m`, `h_min_m`, `h_max_m`
  $[\mathrm{m}]$, `eta2_v2_per_m` $[\mathrm{V}^2/\mathrm{m}]$, and `mem_est_bytes` $[\mathrm{bytes}]$.
* **Discrete degrees of freedom**: The electric field phasor is expanded in lowest-order Whitney 1-forms (first-kind
  Nédélec edge elements [Nédélec, 1980; Monk, 2003])
  $$\mathbf{u}_h(\mathbf{x}) = \sum_{e \in \mathcal{E}} e_e\,\mathbf{W}_e(\mathbf{x}),$$
  where $e_e = \int_e \mathbf{E} \cdot \mathrm{d}\boldsymbol{\ell}$ $[\mathrm{V}]$ is the edge voltage oriented from
  the lower to the higher global node index (`SimplexMesh.edges`).
* **Lossless media**: Relative permittivity $\varepsilon_r > 0$ and relative permeability $\mu_r > 0$ are real and
  piecewise constant per tetrahedron (`cell_materials`). Conductive media ($\sigma \ne 0$), dispersive materials,
  complex material parameters, or PEC-tagged cells raise `NotImplementedError` (`_validate_lossless_materials`);
  interior PEC obstacles are modelled by removing their cells from the mesh (`guide_mesh(..., obstacle="iris")`).

## 2. Frequency-domain driven Whitney system and modal waveguide ports

### 2.1 Why frequency-domain Whitney solve (Decision D1)

Adaptive mesh refinement for single-frequency driven S-parameters solves the frequency-domain curl–curl system directly
with the consistent Whitney Hodge (`whitney_mass_matrices` in `wakis/unstructured/solver3d.py`) rather than stepping in
the time domain:
1. With lowest-order Whitney 1-forms and 2-forms, the discrete system is a conforming $H(\mathrm{curl}; \Omega)$
   Nédélec Galerkin discretisation, so $H(\mathrm{curl})$ a-posteriori residual theory and the exact nested Galerkin
   identities of Section 4 hold to machine precision.
2. Longest-edge bisection (`bisect` in `wakis/unstructured/adapt.py`) creates co-spherical and non-Delaunay face pairs
   with negative circumcentric dual lengths, which the diagonal Voronoi Hodge (`UnstructuredFIT3D(..., hodge="voronoi")`)
   refuses.
3. Explicit leapfrog time stepping on a locally graded mesh pays $\Delta t \propto h_{\min}$ globally, the existing
   time-domain modal ports (`wakis/unstructured/ports3d.py`) require `hodge="voronoi"` and refuse local time stepping
   (`lts`), and extracting $S(f)$ from a finite time-domain ringdown introduces window/truncation and leapfrog
   dispersion errors of the same magnitude as the adaptive stopping tolerance `tol`.
4. In the frequency domain, a single sparse factorization (`scipy.sparse.linalg.splu`) per adaptive pass serves all $P$
   port excitations. Once adaptation finishes, the final mesh can be exported to the time domain via
   `wakis.unstructured.adapt.voronoi_export`.

### 2.2 Rank-one modal waveguide ports with analytic mode data (Decision D2)

Each port $p \in \{1, \dots, P\}$ (`WavePort`, constructed for rectangular $\mathrm{TE}_{10}$ guides by
`rect_te10_port`) is a planar union $\Gamma_p$ of boundary triangles (`port_faces`) with outward unit normal
$\mathbf{n}$ and inward propagation coordinate $\zeta = -\mathbf{n}$. The port mode enters as closed-form data:
* a real, tangential, $L^2(\Gamma_p)$-orthonormal electric mode profile $\mathbf{e}_{t,p}(\mathbf{x})$ $[\mathrm{m}^{-1}]$
  satisfying
  $$\mathbf{n} \cdot \mathbf{e}_{t,p} = 0, \qquad \int_{\Gamma_p} |\mathbf{e}_{t,p}|^2\,\mathrm{d}S = 1, \qquad
  \nabla_{\Gamma_p} \cdot \mathbf{e}_{t,p} = 0 \quad (\mathrm{TE}/\mathrm{TEM}),$$
* a propagation constant $\beta_p(f) > 0$ $[\mathrm{m}^{-1}]$ and real positive modal wave admittance
  (`WavePort.admittance_s`, `_te_admittance`):
  $$Y_p = \frac{\beta_p(f)}{\omega \mu_0 \mu_r} \qquad [\mathrm{S}],$$
  raising `ValueError` when the port mode is below cutoff ($\beta_p^2 \le 0$).

For a rectangular waveguide of broad-wall vector $\mathbf{a}$ ($a = |\mathbf{a}|$) and narrow-wall vector $\mathbf{b}$
($b = |\mathbf{b}|$) with origin $\mathbf{x}_0$, `rect_te10_port` defines the $\mathrm{TE}_{10}$ mode:

$$\mathbf{e}_t(\mathbf{x}) = \sqrt{\frac{2}{ab}}\,\sin\!\left(\frac{\pi ((\mathbf{x} - \mathbf{x}_0)\cdot\hat{\mathbf{a}})}{a}\right)\hat{\mathbf{b}}, \qquad
\beta(f) = \sqrt{\varepsilon_r \mu_r k_0^2 - \left(\frac{\pi}{a}\right)^2}.$$

Providing analytic port data ensures that the boundary functional $\ell_p(\mathbf{v}) = \int_{\Gamma_p} \mathbf{e}_{t,p} \cdot \mathbf{v}\,\mathrm{d}S$
has no discrete port-eigensolver error (which an interior residual estimator cannot detect and which would stall $S$
when the port triangulation is not refined). Higher-order waveguide modes not carried by the single-mode rank-one port
operator see the natural boundary condition $\mathbf{n} \times \mathbf{H} = \mathbf{0}$ (a magnetic wall at the port
plane); the mode-matching reference of Section 6 solves this exact truncated boundary-value problem.

### 2.3 Weak formulation, discrete assembly, and S-matrix extraction

On port $\Gamma_p$, let the modal voltage and inward modal current be

$$V_p(\mathbf{E}) = \int_{\Gamma_p} \mathbf{E} \cdot \mathbf{e}_{t,p}\,\mathrm{d}S \quad [\mathrm{V}], \qquad
I_p = I_{s,p} - Y_p V_p(\mathbf{E}) \quad [\mathrm{A}],$$

where $I_{s,p}$ $[\mathrm{A}]$ is the Norton equivalent modal source current and the tangential magnetic field on
$\Gamma_p$ satisfies the single-mode impedance condition $\mathbf{n} \times \mathbf{H} = I_p \mathbf{e}_{t,p}$.
Multiplying $\nabla \times (\mu^{-1}\nabla \times \mathbf{E}) - \omega^2 \varepsilon \mathbf{E} = \mathbf{0}$ by a test
function $\mathbf{v} \in H(\mathrm{curl}; \Omega)$ whose tangential trace vanishes on $\Gamma_{\mathrm{PEC}}$,
integrating by parts over $\Omega$, and substituting $\mathbf{n} \times (\mu^{-1}\nabla \times \mathbf{E}) = -j\omega \mathbf{n} \times \mathbf{H} = -j\omega I_p \mathbf{e}_{t,p}$
on $\Gamma_p$ yields the weak formulation:

$$\int_\Omega (\mu_0 \mu_r)^{-1}(\nabla \times \mathbf{E}) \cdot (\nabla \times \mathbf{v})\,\mathrm{d}V
- \omega^2 \int_\Omega \varepsilon_0 \varepsilon_r \mathbf{E} \cdot \mathbf{v}\,\mathrm{d}V
+ j\omega \sum_{p=1}^P Y_p V_p(\mathbf{E})\,\ell_p(\mathbf{v})
= j\omega \sum_{p=1}^P I_{s,p}\,\ell_p(\mathbf{v}),$$

where $\ell_p(\mathbf{v}) = \int_{\Gamma_p} \mathbf{e}_{t,p} \cdot \mathbf{v}\,\mathrm{d}S$.

In `driven_system(mesh, f_hz, w, y_s, free, materials=None)`:
* **Free edges**: Every edge belonging to a non-port boundary face ($\Gamma_{\mathrm{PEC}}$, which includes the rim of
  every port) is fixed to zero; all remaining edges (interior edges and edges strictly interior to $\Gamma_p$) form the
  index set `free` of size $N = \text{n\_dofs}$.
* **Port weight matrix**: For each port $p$ and edge $e$, `port_weights(mesh, faces, e_t)` integrates
  $$w_p[e] = \ell_p(\mathbf{W}_e) = \int_{\Gamma_p} \mathbf{e}_{t,p}(\mathbf{x}) \cdot \mathbf{W}_e(\mathbf{x})\,\mathrm{d}S$$
  over every triangle $F \subset \Gamma_p$ using a $4 \times 4$ Duffy-collapsed Gauss–Legendre rule (`_duffy_tri_rule(4)`
  from `numpy.polynomial.legendre.leggauss`) and the Whitney basis function
  $\mathbf{W}_e = s_e(\lambda_a \nabla\lambda_b - \lambda_b \nabla\lambda_a)$ of the tetrahedron owning $F$.
* **Discrete linear system**: With $\mathbf{K} = \mathbf{C}^T \mathbf{M}_2 \mathbf{C}$ and $(\mathbf{M}_1, \mathbf{M}_2)$
  from `whitney_mass_matrices`, the discrete system on the free edges (`_drv_system`) is
  $$\mathbf{A}(\omega)\,\mathbf{e} = j\omega\,\mathbf{W}\,\mathbf{I}_s, \qquad
  \mathbf{A}(\omega) = \mathbf{K} - \omega^2 \mathbf{M}_1 + j\omega\,\mathbf{W}\,\mathrm{diag}(\mathbf{Y})\,\mathbf{W}^T, \qquad
  \mathbf{V} = \mathbf{W}^T \mathbf{e}.$$
  Because $\mathbf{K}$, $\mathbf{M}_1$, $\mathbf{W}$, and $\mathbf{Y}$ are real, $\mathbf{A}(\omega)$ is **complex
  symmetric** ($\mathbf{A}(\omega)^T = \mathbf{A}(\omega)$, not Hermitian). Since $j\omega\,\mathbf{W}\,\mathrm{diag}(\mathbf{Y})\,\mathbf{W}^T$
  is a low-rank ($P \ll N$) boundary update on the port cliques, `solve_driven` factors the sparse real interior block
  $\mathbf{A}_0 = \mathbf{K} - \omega^2 \mathbf{M}_1$ with `splu` and applies the exact $P \times P$ Woodbury identity
  to obtain the unit-current solutions $\mathbf{U} = \mathbf{A}(\omega)^{-1}(j\omega\mathbf{W})$ without port-clique
  fill-in.
* **Power waves and S-matrix**: In `solve_driven`, stored edge voltages `sol.e[:, p]` are scaled to a unit incident
  Kurokawa power wave $a_p = 1\,\sqrt{\mathrm{W}}$ at port $p$ ($a_q = 0$ for $q \ne p$), corresponding to Norton source
  current $I_{s,p} = 2\sqrt{Y_p}$ [Kurokawa, 1965]. Passing the resulting port voltages $V_{q,p} = (\mathbf{W}^T \mathbf{e})_{q,p}$
  and inward net currents $I_{q,p} = \delta_{qp} I_{s,p} - Y_q V_{q,p}$ to `wakis.unstructured.ports3d.s_matrix` yields
  $$\mathbf{S} = 2\,\mathbf{Y}^{1/2}\left(\mathbf{W}^T \mathbf{U}\right)\mathbf{Y}^{1/2} - \mathbf{I}, \qquad
  \mathbf{U} = \mathbf{A}(\omega)^{-1}(j\omega\mathbf{W}),$$
  verified to machine precision in `test_d1_empty_guide`. Because $\mathbf{A} = \mathbf{A}^T$ and $\mathbf{K} - \omega^2 \mathbf{M}_1$
  is real symmetric, reciprocity ($\mathbf{S} = \mathbf{S}^T$) and lossless power balance ($\mathbf{S}^H \mathbf{S} = \mathbf{I}$)
  hold algebraically on *any* mesh to round-off and therefore do not test spatial accuracy.

## 3. Driven residual error indicator

### 3.1 Element, interior-jump, and port-boundary terms

For a single port excitation $p$ with unit-incident-wave discrete solution $\mathbf{u}_h = \sum_e e_{e,p} \mathbf{W}_e$
($\mathrm{V}/\mathrm{m}$), cellwise constant curl $\mathbf{B}_T = \nabla \times \mathbf{u}_h|_T$ ($\mathrm{V}/\mathrm{m}^2$),
and net inward modal current $I_q = I_{s,q} - Y_q V_q$ ($\mathrm{A}$) at port $q$,
`driven_residual_indicator(mesh, sol, p, materials=None, return_parts=False)` evaluates for each tetrahedron $T \in \mathcal{T}_h$
[Monk, 1998; Beck, Hiptmair, Hoppe & Wohlmuth, 2000; Schöberl, 2008]:

$$\begin{aligned}
\eta_{p,T}^2 &= h_T^2\,\mu_T\,\left\|k_0^2 \varepsilon_T \mathbf{u}_h\right\|_{L^2(T)}^2 \\
&\quad + \sum_{F \subset \partial T \cap \Omega} \frac{1}{2}\,h_F \left(
\mu_F \left\|[\![\mathbf{n}_F \times (\mu_r^{-1}\mathbf{B}_h)]\!]\right\|_{L^2(F)}^2
+ \frac{k_0^2}{\varepsilon_F} \left\|[\![\varepsilon_r \mathbf{u}_h \cdot \mathbf{n}_F]\!]\right\|_{L^2(F)}^2
\right) \\
&\quad + \sum_{q=1}^P \sum_{F \subset \partial T \cap \Gamma_q} h_F \left(
\mu_T \left\|\mathbf{n}_F \times (\mu_T^{-1}\mathbf{B}_T) + j\omega \mu_0 I_q \mathbf{e}_{t,q}\right\|_{L^2(F)}^2
+ \frac{k_0^2}{\varepsilon_T} \left\|\varepsilon_T \mathbf{u}_h \cdot \mathbf{n}_F\right\|_{L^2(F)}^2
\right) \qquad [\mathrm{V}^2/\mathrm{m}],
\end{aligned}$$

where $h_T = \max_{e \subset T} L_e$ and $h_F = \max_{e \subset F} L_e$ are the longest edge lengths of cell $T$ and
face $F$, $\mu_F = \tfrac{1}{2}(\mu_{T_+} + \mu_{T_-})$ and $\varepsilon_F = \tfrac{1}{2}(\varepsilon_{T_+} + \varepsilon_{T_-})$
are the arithmetic averages across an interior face, and $|z|^2 = z \bar{z}$ for complex vectors.

### 3.2 Derivation and quadrature

Let $\mathcal{R}_p(\mathbf{v}) \in H_{\Gamma_{\mathrm{PEC}}}(\mathrm{curl}; \Omega)'$ denote the weak residual functional
of excitation $p$:

$$\mathcal{R}_p(\mathbf{v}) = \int_\Omega \left(\mu_r^{-1}\nabla\times\mathbf{u}_h \cdot \nabla\times\mathbf{v} - k_0^2 \varepsilon_r \mathbf{u}_h \cdot \mathbf{v}\right)\mathrm{d}V
+ j\omega \mu_0 \sum_{q=1}^P (Y_q V_q - I_{s,q}) \int_{\Gamma_q} \mathbf{e}_{t,q} \cdot \mathbf{v}\,\mathrm{d}S.$$

By Galerkin orthogonality, $\mathcal{R}_p(\mathbf{v}_h) = 0$ for every discrete Whitney function $\mathbf{v}_h$.
Decomposing the interpolation error of a test function into a regular vector part and a scalar potential part,
$\mathbf{v} - \Pi_h \mathbf{v} = \mathbf{z} + \nabla\phi$ with $\mathbf{n} \times \mathbf{z} = \mathbf{0}$ and
$\phi = 0$ on $\Gamma_{\mathrm{PEC}}$ [Schöberl, 2008]:
1. **Curl test ($\mathbf{z}$)**: Integrating $(\mu_r^{-1}\nabla\times\mathbf{u}_h, \nabla\times\mathbf{z})$ by parts on
   each tetrahedron $T$ yields
   $$\int_T \mu_T^{-1}\mathbf{B}_T \cdot (\nabla\times\mathbf{z})\,\mathrm{d}V
   = \int_T \nabla\times(\mu_T^{-1}\mathbf{B}_T) \cdot \mathbf{z}\,\mathrm{d}V
   - \int_{\partial T} \left(\mathbf{n}_T \times (\mu_T^{-1}\mathbf{B}_T)\right) \cdot \mathbf{z}\,\mathrm{d}S.$$
   Inside $T$, $\mathbf{B}_T$ is constant so $\nabla\times(\mu_T^{-1}\mathbf{B}_T) = \mathbf{0}$, leaving the volume
   term $-k_0^2 \varepsilon_T \mathbf{u}_h$ (`_drv_element_term`), the tangential jump $[\![\mathbf{n}_F \times (\mu_r^{-1}\mathbf{B}_h)]\!]$
   on interior faces, no boundary term on $\Gamma_{\mathrm{PEC}}$ (where $\mathbf{n} \times \mathbf{z} = \mathbf{0}$),
   and on each port face $F \subset \Gamma_q$ (with outward unit normal $\mathbf{n}_F$ and $I_q = I_{s,q} - Y_q V_q$)
   the residual of the natural port boundary condition (`_drv_port_residual`):
   $$-\int_F \left(\mathbf{n}_F \times (\mu_T^{-1}\mathbf{B}_T) + j\omega \mu_0 I_q \mathbf{e}_{t,q}\right) \cdot \mathbf{z}\,\mathrm{d}S.$$
2. **Gradient test ($\nabla\phi$)**: Since $\nabla\times(\nabla\phi) = \mathbf{0}$ and $\nabla_{\Gamma_q} \cdot \mathbf{e}_{t,q} = 0$
   with $\mathbf{e}_{t,q} \cdot \boldsymbol{\nu}_{\partial\Gamma_q} = 0$ on the PEC port rim (or $\phi = 0$ on
   $\Gamma_{\mathrm{PEC}}$), we have $\int_{\Gamma_q} \mathbf{e}_{t,q} \cdot \nabla\phi\,\mathrm{d}S = 0$. Integrating
   $-k_0^2 \int_T \varepsilon_T \mathbf{u}_h \cdot \nabla\phi\,\mathrm{d}V$ by parts on each cell $T$ and using
   $\nabla \cdot (\varepsilon_T \mathbf{u}_h)|_T = 0$ for affine Whitney 1-forms gives the interior normal displacement
   jump $[\![\varepsilon_r \mathbf{u}_h \cdot \mathbf{n}_F]\!]$ and the port normal residual
   $\varepsilon_T \mathbf{u}_h \cdot \mathbf{n}_F$ on $F \subset \Gamma_q$.
3. **Quadrature**: The element $L^2(T)$ norm uses the exact $P_1$ tetrahedral mass matrix
   $\int_T \lambda_i \lambda_j\,\mathrm{d}V = |T|(1 + \delta_{ij})/20$; the interior face jumps use the exact face area
   and $P_1$ triangle mass matrix $\int_F \lambda_i \lambda_j\,\mathrm{d}S = |F|(1 + \delta_{ij})/12$; the port terms use
   the $4 \times 4$ Duffy-collapsed Gauss–Legendre triangle rule (`_duffy_tri_rule(4)`).
4. **Dimensional scaling (`test_i1_scaling`) and port consistency (`test_i2_port_term`)**: Under $\mathbf{x} \mapsto s\mathbf{x}$
   and $f \mapsto f/s$ at fixed edge voltages $\mathbf{e}$, we have $k_0 \mapsto k_0/s$, $\beta \mapsto \beta/s$,
   $Y_p \mapsto Y_p$, $\mathbf{e}_{t,p} \mapsto s^{-1}\mathbf{e}_{t,p}$, $V_p \mapsto V_p$, $I_p \mapsto I_p$,
   $\mathbf{u}_h \mapsto s^{-1}\mathbf{u}_h$, and $\mathbf{B}_T \mapsto s^{-2}\mathbf{B}_T$, so $\mathbf{S}$ is
   invariant while every contribution to $\eta_{p,T}^2$ scales as $s^{-1}$. On a smooth waveguide mode, the port
   residual $\mathbf{n} \times (\mu_T^{-1}\mathbf{B}_T) + j\omega \mu_0 I_q \mathbf{e}_{t,q}$ and normal component
   $\varepsilon_T \mathbf{u}_h \cdot \mathbf{n}$ are $\mathcal{O}(h)$, so the port sum $\sum_T \eta_{p,T,\mathrm{port}}^2$
   is $\mathcal{O}(h^3)$ (shrinking by $1/8$ per $h$-halving; with the wrong sign on the $I_q \mathbf{e}_{t,q}$ data term
   the two $\mathcal{O}(1)$ traces add instead of cancelling, giving $\mathcal{O}(h)$ and a ratio of $\approx 1/2$).

### 3.3 Multi-port marking and non-conjugation caveat (Decision D3)

Because $\mathbf{A}(\omega)$ is complex symmetric, the adjoint problem for the scattering matrix entry $S_{qp}$ is
 identical to the forward problem driven from port $q$ (Section 4.1). By Cauchy–Schwarz on the bilinear error form,
$|S_{qp} - S_{qp,h}| \lesssim \eta_q \eta_p$, where $\eta_p = (\sum_T \eta_{p,T}^2)^{1/2}$. Marking tetrahedra on the
summed indicator

$$\eta_T^2 = \sum_{p=1}^P \eta_{p,T}^2$$

drives every factor $\eta_p$ down simultaneously without solving any extra adjoint systems.

**Caveat**: The symmetric bilinear form $a(\cdot, \cdot)$ governing $S_{qp}$ is *not* complex-conjugated. Consequently,
oscillatory travelling-wave phase errors in the smooth waveguide sections partially cancel in $S_{qp} - S_{qp,h}$ while
contributing without cancellation to the positive norms in $\eta_{p,T}^2$. Thus $\eta_T^2$ is goal-oriented in structure
(combining the primal and dual port excitations), not a sharp dual-weighted residual (DWR) bound [Becker & Rannacher, 2001;
Ingelström & Bondeson, 2003; Mommer & Stevenson, 2009].

## 4. Galerkin identities for $S$ and why $\Delta S$ is not an error bound

### 4.1 Continuous-discrete and nested pass-to-pass identities

Define the complex-symmetric (unconjugated) bilinear form on $H_{\Gamma_{\mathrm{PEC}}}(\mathrm{curl}; \Omega)$:

$$a(\mathbf{u}, \mathbf{v}) = \frac{1}{j\omega}\int_\Omega (\mu_0 \mu_r)^{-1}(\nabla\times\mathbf{u})\cdot(\nabla\times\mathbf{v})\,\mathrm{d}V
+ j\omega \int_\Omega \varepsilon_0 \varepsilon_r \mathbf{u}\cdot\mathbf{v}\,\mathrm{d}V
+ \sum_{r=1}^P Y_r\,\ell_r(\mathbf{u})\,\ell_r(\mathbf{v}).$$

For unit-incident-wave solutions $\mathbf{u}_p$ ($I_{s,p} = 2\sqrt{Y_p}$), the weak equation is
$a(\mathbf{u}_p, \mathbf{v}) = 2\sqrt{Y_p}\,\ell_p(\mathbf{v})$, and $S_{qp} = \sqrt{Y_q}\,\ell_q(\mathbf{u}_p) - \delta_{qp} = \tfrac{1}{2}a(\mathbf{u}_q, \mathbf{u}_p) - \delta_{qp}$.
By Galerkin orthogonality $a(\mathbf{u}_p - \mathbf{u}_{p,h}, \mathbf{v}_h) = 0$ for all $\mathbf{v}_h \in V_h$ (assuming
exact port data):

$$S_{qp} - S_{qp,h} = \frac{1}{2}\,a(\mathbf{u}_q - \mathbf{u}_{q,h},\; \mathbf{u}_p - \mathbf{u}_{p,h}).$$

Similarly, for two **nested** discrete Whitney spaces $V_H \subset V_h$ produced by longest-edge bisection without
curved-boundary node projection (`project=None`), let $\mathbf{P}: V_H \to V_h$ be the exact edge prolongation operator
(`prolong_edges(mesh_coarse, mesh_fine, parent, e_coarse)`), which evaluates fine edge voltages by midpoint integration
$e_{\mathrm{fine}}[e] = (\mathbf{x}_{\mathrm{hi}} - \mathbf{x}_{\mathrm{lo}}) \cdot \mathbf{u}_H(\mathbf{m}_e)$ inside
each fine cell's coarse parent tetrahedron. For the unit-current discrete solutions
$\mathbf{u}_{H,p} = \mathbf{e}_{H,p}/(2\sqrt{Y_p})$ and $\mathbf{u}_{h,p} = \mathbf{e}_{h,p}/(2\sqrt{Y_p})$ with
increment $\boldsymbol{\delta}_p = \mathbf{u}_{h,p} - \mathbf{P}\mathbf{u}_{H,p}$ (which vanishes identically on fixed
PEC edges, `test_n1_nesting`), Galerkin orthogonality $\mathbf{v}_H^T \mathbf{P}^T \mathbf{A}_h \boldsymbol{\delta}_p = 0$
yields the exact pass-to-pass identity (`test_n2_ds_identity`):

$$S_{h,qp} - S_{H,qp} = \frac{2\sqrt{Y_q Y_p}}{j\omega}\,\boldsymbol{\delta}_q^T \mathbf{A}_h \boldsymbol{\delta}_p,$$

where $\boldsymbol{\delta}_q^T$ is the ordinary transpose (not conjugate transpose) and $\mathbf{A}_h$ is the fine-mesh
operator (`sol.a_free`).

Three physical consequences follow directly from this identity:
1. **Zero remeshing noise on nested passes**: A nested pass-to-pass change $\Delta S = \mathbf{S}_h - \mathbf{S}_H$
   depends solely on the discrete field increment $\boldsymbol{\delta}$; if no cells are bisected ($\boldsymbol{\delta} = \mathbf{0}$),
   $\Delta S = \mathbf{0}$ identically (`test_n3_null_pass`). If old interior nodes are moved (`MD2`), $V_H \not\subset V_h$
   and the identity fails at $\mathcal{O}(1)$ relative error.
2. **Non-monotonicity of $|\Delta S_k|$**: Because $\boldsymbol{\delta}_q^T \mathbf{A}_h \boldsymbol{\delta}_p$ is a
   complex symmetric form in which the positive curl stiffness $\mathbf{K}$ and negative mass term $-\omega^2 \mathbf{M}_1$
   compete in sign, $|\Delta S_k|$ is not guaranteed to decrease monotonically with pass index $k$ (`test_a2_indicator_monotone`),
   motivating the requirement of `min_converged_passes=2` consecutive passes below `tol`.
3. **Why raw $|\Delta S_k|$ understates the true error (Decision D5)**: Along an asymptotic convergence curve
   $E_k = |\mathbf{S}_k - \mathbf{S}_{\mathrm{ref}}| \approx C N_k^{-p}$ with step contraction factor
   $r_k = (N_{k-1}/N_k)^p < 1$, the triangle inequality gives
   $$\Delta S_k \approx E_{k-1} - E_k = E_k\left(\frac{1}{r_k} - 1\right) \implies
   E_k \approx \Delta S_k\,\frac{r_k}{1 - r_k}.$$
   For typical 3D Dörfler bulk growth ($N_k / N_{k-1} \approx 1.35$–$1.55$) at the optimal rate $p = 2/3$, we have
   $r_k \approx 0.75$–$0.82$ and $r_k / (1 - r_k) \approx 3$–$4.5$, so raw $|\Delta S_k|$ is 3 to 4.5 times smaller than
   the true error $E_k$ (`test_c1_loop`, `test_a3_extrapolated_estimate`). `adapt_driven` records both raw `delta_s` and
   rate-extrapolated `err_extrap` at every pass and supports stopping on either via `criterion="delta_s"` or
   `criterion="extrapolated"`.

## 5. Adaptive loop (`adapt_driven`)

At each pass $k = 0, 1, \dots, \text{max\_passes} - 1$, `adapt_driven` executes:
1. **Pre-solve memory guard**: Computes `mem_est_bytes = 2 * estimate_memory(mesh, eigen=True)` (factor 2 accounting for
   complex storage); if `mesh.n_cells > 20000` (or `max_memory_bytes` is set) and `mem_est_bytes > max_memory_bytes`,
   prints the reason and terminates with `stop_reason="memory"`.
2. **Driven solve and indicator evaluation**: Calls `solve_driven(mesh, f_hz, ports, materials)` and evaluates
   `driven_residual_indicator(mesh, sol, p, materials)` for every port $p = 0, \dots, P-1$, recording per-port totals
   `eta2_v2_per_m` and elementwise sum $\eta_T^2 = \sum_p \eta_{p,T}^2$.
3. **Stopping criteria (checked in strict order)**:
   - `"converged"`: `delta_s_converged(values, tol, min_passes, min_converged_passes)` is `True` (where `values` is the
     pass history of `delta_s` for `criterion="delta_s"` or `err_extrap` for `criterion="extrapolated"`), setting
     `converged=True`;
   - `"max_passes"`: $k + 1 \ge \text{max\_passes}$;
   - `"max_dofs"`: $N_k \ge \text{max\_dofs}$ on the current mesh, or $N_{k+1} > \text{max\_dofs}$ on the bisected mesh;
   - `"memory"`: $2 \times \text{estimate\_memory}(\text{next\_mesh}, \text{eigen=True}) > \text{max\_memory\_bytes}$;
   - `"nothing_marked"`: the marking strategy returns zero cells (or `bisect` performs zero bisections).
4. **Marking and nested refinement (Decision D4)**: Marks cells via `dorfler_mark(eta2_total, theta=theta)` (default
   $\theta = 0.5$ [Dörfler, 1996]), `"uniform"`, or a user callable `marking(mesh, eta2_total, it)`, and refines via
   `bisect(mesh, marked, face_patch=cur_fp, project=project)` [Rivara, 1984], propagating `info["face_patch"]` from pass
   to pass.

## 6. Reference solutions and validation geometries

### 6.1 Test bed geometry and mesh variants (`guide_mesh`, Decisions D6 & D7)

The validation test bed (`guide_mesh(h_m, n_x=(4, 5), n_y=4, n_z=(3, 1, 4), obstacle="iris", flip_z=False, jitter=0.0, seed=0)`)
is a standard WR-90 rectangular waveguide at $f = 10\,\mathrm{GHz}$ with base cube spacing $h = 2.54\,\mathrm{mm}$:
* Broad wall $a = 9h = 22.86\,\mathrm{mm}$, narrow wall $b = 4h = 10.16\,\mathrm{mm}$, total length $L = 8h = 20.32\,\mathrm{mm}$;
* Asymmetric one-sided thick inductive (H-plane) PEC iris occupying $0 \le x \le x_1 = 4h$, $0 \le y \le b$, and
  $d_1 \le z \le d_1 + t$ with $d_1 = 3h$, $t = 1h$, $d_2 = 4h$ ($d_1 \ne d_2$ so $S_{11} \ne S_{22}$ in phase), and
  aperture width $w = a - x_1 = 5h = 12.70\,\mathrm{mm}$ (below $\mathrm{TE}_{10}$ cutoff at $10\,\mathrm{GHz}$).
* All boundaries and interfaces are axis-aligned planes, eliminating curved-surface faceting error while introducing two
  re-entrant PEC edges at $x = x_1, z \in \{d_1, d_1 + t\}$ with interior angle $3\pi/2$, where $\mathbf{E} \sim r^{2/3}$
  and $\mathbf{H} \sim r^{-1/3}$.

To test remeshing-noise hypotheses across genuinely unrelated starting meshes (Decision D7):
* `flip_z=True` builds the $z$-mirrored Kuhn grid and mirrors $z \mapsto L - z$ back, switching every cube to the
  opposite $z$-diagonal Kuhn orbit. (Mirroring in $y$ is a symmetry of the $\mathrm{TE}_{m0}$ problem, and an $x$-mirror
  of the Kuhn diagonal equals a $y$-mirror of the $z$-flipped diagonal, which would trivially reproduce $S$ to round-off.)
* `jitter > 0` displaces every mesh node by $\mathrm{jitter} \cdot h \cdot \mathcal{U}(-1, 1)$ (`default_rng(seed)`) along
  each coordinate axis that is not pinned by an axis-aligned constraint face (`wakis.unstructured.improve.constraint_faces`),
  preserving all boundary, port, and iris/slab planes exactly and raising `ValueError` if any tetrahedron's signed volume
  falls below $0.05\,h^3/6$.

### 6.2 Full-cross-section dielectric/magnetic slab (`slab_s_matrix`)

For `obstacle="slab"`, the region $d_1 \le z \le d_1 + t$ fills the cross-section with homogeneous lossless media
$(\varepsilon_r, \mu_r)$. Because $\varepsilon_r, \mu_r$ are constant across $(x, y)$, the $\mathrm{TE}_{10}$ mode does
not couple to higher modes and the exact S-matrix (`slab_s_matrix`) follows from transmission-line impedance matching
[Marcuvitz, 1951]:

$$\beta_0 = \sqrt{k_0^2 - (\pi/a)^2}, \qquad \beta_1 = \sqrt{\varepsilon_r \mu_r k_0^2 - (\pi/a)^2}, \qquad
Z_0 = \frac{\omega \mu_0}{\beta_0}, \qquad Z_1 = \frac{\omega \mu_0 \mu_r}{\beta_1},$$

$$G = \frac{Z_1 - Z_0}{Z_1 + Z_0}, \qquad P = e^{-j\beta_1 t}, \qquad
s_{11} = \frac{G(1 - P^2)}{1 - G^2 P^2}, \qquad s_{21} = \frac{P(1 - G^2)}{1 - G^2 P^2},$$

$$S_{11} = s_{11} e^{-2j\beta_0 d_1}, \qquad S_{22} = s_{11} e^{-2j\beta_0 d_2}, \qquad
S_{21} = S_{12} = s_{21} e^{-j\beta_0(d_1 + d_2)}.$$

### 6.3 Mode-matching reference for the H-plane iris (`iris_coupling_matrix`, `iris_s_matrix_mm`)

Because the H-plane iris geometry and $\mathrm{TE}_{10}$ excitation are independent of $y$, the exact electric field has
the scalar form $\mathbf{E}(x, z) = E_y(x, z)\,\hat{\mathbf{y}}$ expanded in 1D transverse sine modes [Wexler, 1967;
Mittra, Itoh & Li, 1972]:
* Main-guide modes on $[0, a]$ ($m = 1, \dots, M$):
  $$\phi_m(x) = \sqrt{\frac{2}{a}}\,\sin\!\left(\frac{m\pi x}{a}\right), \qquad
  \gamma_m = \sqrt{\left(\frac{m\pi}{a}\right)^2 - k_0^2} \quad (= +j\beta_m \text{ when propagating}).$$
* Aperture modes on $[x_1, a]$ ($n = 1, \dots, N$, $w = a - x_1$, with relative-convergence ratio
  $N = \max(1, \mathrm{round}(M w / a))$ [Mittra, Itoh & Li, 1972]):
  $$\psi_n(x) = \sqrt{\frac{2}{w}}\,\sin\!\left(\frac{n\pi(x - x_1)}{w}\right), \qquad
  g_n = \sqrt{\left(\frac{n\pi}{w}\right)^2 - k_0^2}.$$
* Closed-form modal overlap matrix (`iris_coupling_matrix`, verified against 400-node Gauss–Legendre quadrature in
  `test_m1_coupling`):
  $$C_{mn} = \int_{x_1}^a \phi_m(x)\,\psi_n(x)\,\mathrm{d}x = \frac{2}{\sqrt{aw}} \begin{cases}
  \dfrac{B_n \sin(A_m x_1)}{B_n^2 - A_m^2}, & A_m \ne B_n, \\[8pt]
  \dfrac{w}{2}\cos(A_m x_1), & A_m = B_n,
  \end{cases} \qquad A_m = \frac{m\pi}{a}, \quad B_n = \frac{n\pi}{w},$$
  where the degenerate case $A_m = B_n$ occurs whenever $m/a = n/w$ (e.g. $m = 9, n = 5$ on the WR-90 test bed).

Taking local $z = 0$ at the front face of the iris ($z = t$ at the back face), the tangential electric field in the
three regions is expanded as

$$\begin{aligned}
E_y^{\mathrm{I}}(x, z) &= \sum_{m=1}^M \left(F_m e^{-\gamma_m z} + B_m e^{\gamma_m z}\right)\phi_m(x) \qquad (z \le 0), \\
E_y^{\mathrm{II}}(x, z) &= \sum_{n=1}^N \left(P_n e^{-g_n z} + Q_n e^{g_n(z - t)}\right)\psi_n(x) \qquad (0 \le z \le t), \\
E_y^{\mathrm{III}}(x, z) &= \sum_{m=1}^M \left(T_m e^{-\gamma_m(z - t)} + R_m e^{\gamma_m(z - t)}\right)\phi_m(x) \qquad (z \ge t).
\end{aligned}$$

To match the exact finite-domain boundary condition of Section 2.2 (where mode $m = 1$ is absorbed at the ports $z = -d_1$
and $z = t + d_2$ while higher modes $m \ge 2$ see a natural magnetic wall $\partial_z E_y = 0$), the incoming and
reflected amplitudes at the ports satisfy

$$F_m = s_m + G_{1,m} B_m, \qquad R_m = G_{3,m} T_m, \qquad s_m = \delta_{m1} e^{-\gamma_1 d_1},$$

$$G_{1,1} = G_{3,1} = 0, \qquad G_{1,m} = e^{-2\gamma_m d_1}, \quad G_{3,m} = e^{-2\gamma_m d_2} \quad (m \ge 2).$$

Projecting continuity of $E_y$ onto $\{\phi_m\}_{m=1}^M$ and continuity of $\partial_z E_y$ across the aperture onto
$\{\psi_n\}_{n=1}^N$ at $z = 0$ and $z = t$ yields the $(2M + 2N) \times (2M + 2N)$ dense linear system for
$(\mathbf{B}, \mathbf{P}, \mathbf{Q}, \mathbf{T})$:

$$\begin{aligned}
(1 + G_{1,m}) B_m - \sum_{n=1}^N C_{mn}\left(P_n + e^{-g_n t} Q_n\right) &= -s_m, \\
\sum_{m=1}^M C_{mn}\gamma_m(1 - G_{1,m}) B_m + g_n P_n - g_n e^{-g_n t} Q_n &= \sum_{m=1}^M C_{mn}\gamma_m s_m, \\
(1 + G_{3,m}) T_m - \sum_{n=1}^N C_{mn}\left(e^{-g_n t} P_n + Q_n\right) &= 0, \\
\sum_{m=1}^M C_{mn}\gamma_m(G_{3,m} - 1) T_m + g_n e^{-g_n t} P_n - g_n Q_n &= 0,
\end{aligned}$$

from which $S_{11} = B_1 e^{-\gamma_1 d_1}$ and $S_{21} = T_1 e^{-\gamma_1 d_2}$ (and $S_{22}, S_{12}$ by swapping
$d_1 \leftrightarrow d_2$). At fixed $N/M$, the truncation error is second order in $M$ (`test_m2_order`), and
`iris_s_matrix_mm(..., n_modes=576, richardson=True)` returns the Richardson-extrapolated matrix
$\mathbf{S}_M + (\mathbf{S}_M - \mathbf{S}_{M/2})/3$ together with `err_est = max |S_M - S_{M/2}| / 3`.

## 7. Verification and mutation audit

### 7.1 Verification suite (`tests/test_124_unstructured_adapt_driven.py`)

All thresholds are pre-registered in `_prereg()`. Every test prints the measured quantities on which it asserts:

| Test ID | Test function | Property verified | Measured values printed by pytest |
| --- | --- | --- | --- |
| M1 | `test_m1_coupling` | Closed-form $C_{mn}$ matches 400-node Gauss–Legendre quadrature for $m \le 18, n \le 10$ (including resonant $m=9, n=5$) within `1e-10` | `max_\|C_closed - C_quad\| = 1.921e-14 <= 1.000e-10`, `C[9,5] = +0.7453559925 (\|diff\| = 1.854e-14)` |
| M2 | `test_m2_order` | Mode-matching second-order convergence ratio $d(72\to 144)/d(144\to 288) \in [3.5, 4.5]$ and Richardson agreement $(144, 288)$ vs $(288, 576) \le 10^{-6}$ | `d(72->144) = 7.8384e-05`, `d(144->288) = 1.9724e-05`, `ratio = 3.9741`, `rich_diff = 2.3573e-08 <= 1.000e-06`, `err_est_576 = 1.6495e-06` |
| M3 | `test_m3_limits` | Empty-guide limit $x_1 = 0$ ($N=M$), reciprocity $S_{12}=S_{21}$, and unitarity $\mathbf{S}^H\mathbf{S}=\mathbf{I}$ within `1e-10` | `empty_err = 1.804e-16`, `recip_err = 1.167e-15`, `unit_err = 8.660e-15` |
| D1 | `test_d1_empty_guide` | Empty guide (`n_z=(3,1,3)`) at L0 and L3: unitarity $\le 10^{-9}$, reciprocity $\le 10^{-10}$, `ports3d.s_matrix` identity $\le 10^{-10}$, $\exp(-j\beta L)$ phase convention, and $h$-halving error ratio $\le 0.5$ | L0 (`1593` DOFs): `pwr_def = 7.806e-16`, `rec_def = 4.441e-16`, `id_err = 1.837e-16`, `err = 4.0148e-03`; L3 (`13440` DOFs): `pwr_def = 4.441e-15`, `rec_def = 2.685e-15`, `id_err = 2.380e-16`, `err = 1.3420e-03`, `ratio = 0.3343 <= 0.5` |
| D2 | `test_d2_slab` | Dielectric/magnetic slab (`[2.2, 1.3]`, `n_z=(2,2,3)`) at L0 and L3 against `slab_s_matrix`: unitarity, reciprocity, and $h$-halving error ratio $\le 0.5$ | L0: `err = 3.6257e-02`; L3: `err = 8.3966e-03`, `ratio = 0.2316 <= 0.5` |
| I1 | `test_i1_scaling` | Spatial/frequency scaling $\mathbf{x} \mapsto 10^{-3}\mathbf{x}, f \mapsto 10^3 f$ on iris L0 leaves $\mathbf{S}$ invariant and scales $\eta_T^2$ cellwise by $10^3$ within `1e-8` | `\|S_s - S_0\| = 9.507e-15`, `cellwise_rel_err = 7.716e-15` ($p=0$), `1.446e-14` ($p=1$) |
| I2 | `test_i2_port_term` | Empty-guide port residual sum at L3 vs L0 shrinks by $\le 0.25$ ($\mathcal{O}(h^3)$ predicts $0.125$) | `port_sum(L0) = 5.6281e+03`, `port_sum(L3) = 6.9252e+02`, `ratio = 0.1230 <= 0.25` |
| I3 | `test_i3_effectivity` | Empty-guide effectivity $\theta = \eta_0 / \|\|\|\mathbf{u} - \mathbf{u}_h\|\|\| \in [1, 20]$ ($5\times 5\times 5$ Duffy rule) and $\theta(\mathrm{L3})/\theta(\mathrm{L0}) \in [0.8, 1.25]$ | `theta(L0) = 6.2980`, `theta(L3) = 5.8152`, `theta(L3)/theta(L0) = 0.9233` |
| N1 | `test_n1_nesting` | 3 adaptive passes on iris: bitwise node prefix preservation, `prolong_edges` field match at fine centroids $\le 10^{-11}$, and zero prolonged trace on fixed fine edges | `0->1`: `nodes = 450->579`, `field_rel_err = 2.046e-15`, `fixed_edge_rel_err = 0.000e+00`; `1->2`: `nodes = 579->776`, `field_rel_err = 2.106e-15`, `fixed_edge_rel_err = 6.497e-17` |
| N2 | `test_n2_ds_identity` | Nested $\Delta S$ quadratic identity holds within `1e-6 * max |dS|` across consecutive passes | `0->1`: `max_\|dS\| = 2.1476e-02`, `abs_dev = 1.732e-12`, `rel_dev = 8.067e-11`; `1->2`: `max_\|dS\| = 1.3990e-02`, `abs_dev = 1.297e-12`, `rel_dev = 9.274e-11` |
| N3 | `test_n3_null_pass` | Null refinement pass leaves $\mathbf{S}$ unchanged to `1e-12` and reports `stop_reason="nothing_marked"` | `null_diff = 0.000e+00`, `stop_reason = 'nothing_marked'` |
| C0 | `test_c0_delta_s_converged` | `delta_s_converged` prefix behavior for `min_converged_passes=2` vs `1` | `prefixes(min_conv=2) = [False, False, False, False, False, True]`, `len3(min_conv=1) = True` |
| C1 | `test_c1_loop` | `adapt_driven` stopping reasons `"converged"` (`tol=0.03`), `"max_dofs"`, `"max_passes"`, history keys, and `err_ref / tol` | Converged in `3` passes (`delta_s = 2.1476e-02, 1.3990e-02 < 0.03`), `err_ref/tol = 1.268` (`err_ref = 3.8026e-02`) |
| A1 | `test_a1_adaptive_vs_uniform` | Iris adaptive ($\theta=0.5$, `max_dofs=20000`) beats uniform at $N_A$, achieves $N_U(\mathrm{err}_A)/N_A \ge 0.5\sqrt{N_A/N_0}$, and has end-to-end slope $\le -0.5$ | `N_0 = 1663`, `err_0 = 7.3146e-02`, `N_A = 16353`, `err_A = 1.6054e-02 < err_U(N_A) = 2.8600e-02` (`ratio = 1.781`), `N_U(err_A) = 59363.4` (`uncensored`), `N_U/N_A = 3.630 >= 1.568`, `slope = -0.6634 <= -0.5` |
| A2 | `test_a2_indicator_monotone` | $\eta_p^2$ decreases strictly at every pass for both ports; reports passes where $|\Delta S_k|$ increased | `passes = 7`, `eta0^2 = 1.0099e+06 -> 2.0388e+05`, `eta1^2 = 1.2639e+06 -> 2.4949e+05`, `n_delta_s_increases = 1/5` |
| A3 | `test_a3_extrapolated_estimate` | Rate-extrapolated estimate `err_extrap / err_ref` in $[1/3, 3]$ for passes $k \ge 2$ | Passes `2..6`: `err_extrap/err_ref = [1.279, 0.623, 0.774, 1.706, 1.181]`, `delta_s/err_ref = [0.368, 0.177, 0.180, 0.442, 0.400]` |
| N4 | `test_n4_control_validity` | 4 unrelated start-mesh variants have inter-variant scatter $n_k \ge 10^{-9}$ and converge toward $\mathbf{S}_{\mathrm{ref}}$ | `K = 4`, `min(n_k) = 2.0137e-03`, `n_k = [0.010396, 0.00785, 0.003248, 0.002014]` |
| N5 | `test_n5_remeshing_noise_hypothesis` | Hypothesis H-N ($G - 2\,\mathrm{SE} > 0$) on late steps across 4 variants to $8\,000$ DOFs | Strict `xfail`: `K = 4`, `late_steps = [2]`, `G = +0.0017`, `SE = 0.0671`, `G - 2*SE = -0.1325`, `verdict = UNRESOLVED`, `phi_k = [0.381, 0.200, 0.352]` |

### 7.2 Mutation audit (`studies/unstructured-adapt-driven/run_mutations.py`)

`run_mutations.py` monkeypatches the internal helpers at call time and runs the target tests in-process via `pytest.main`.
All 8 mutations are caught:

| Mutation | Patched helper | Predicted failure mechanism | Observed failure in `run_mutations.py` |
| --- | --- | --- | --- |
| MD1 | `adapt._dorfler_order` | Sort indicators ascending (marks smallest-error cells, skipping iris edges) $\to$ A1 fails | `test_a1_adaptive_vs_uniform`: KILLED (`assert 0.030506998501987213 > 0.03240895372117108`) |
| MD2 | `adapt_driven.bisect` | Perturb unconstrained old nodes by $0.05\,h_{\min}\mathcal{U}(-1, 1)$ after bisection $\to$ N1 and N2 fail | `test_n1_nesting`: KILLED (`AssertionError: N1 pass 0->1: old nodes were modified or reordered`); `test_n2_ds_identity`: KILLED (`assert 0.5895532117593613 <= 1e-06`) |
| MD3a | `adapt_driven._drv_face_weights` | Drop face diameter $h_F$ from face weights $\to$ I1 scaling fails by factor $1/s = 10^3$ | `test_i1_scaling`: KILLED (`assert 998.965490372876 <= 1e-08`) |
| MD3b | `adapt_driven._drv_port_residual` | Flip sign of modal current data term $j\omega\mu_0 I_q \mathbf{e}_{t,q}$ $\to$ I2 ratio $\approx 0.5 > 0.25$ | `test_i2_port_term`: KILLED (`assert 0.5007145984924546 <= 0.25`) |
| MD4 | `freqdomain._drv_system` | Return $\overline{\mathbf{A}} = \mathbf{K} - \omega^2\mathbf{M}_1 - j\omega\mathbf{W}\mathbf{Y}\mathbf{W}^T$ $\to$ $S_{11} \to -2$, D1 power/convention fail | `test_d1_empty_guide`: KILLED (`assert 3.998797852769788 <= 1e-09`) |
| MD5 | `freqdomain._te_admittance` | Return TM admittance $\omega\varepsilon_0/\beta$ instead of $\beta/(\omega\mu_0\mu_r)$ $\to$ mismatched port stalls D1 convergence | `test_d1_empty_guide`: KILLED (`assert 1.0678985741210523 <= 0.5`) |
| MD6 | `waveguide_refs.iris_coupling_matrix` | Set resonant $A_m = B_n$ entries to zero $\to$ M1 fails at $(m=9, n=5)$ | `test_m1_coupling`: KILLED (`assert 0.7453559924999485 <= 1e-10`) |
| MD8 | `adapt_driven.delta_s_converged` | Ignore `min_converged_passes` (check only last 1 pass) $\to$ C0 fails at prefix of length 3 | `test_c0_delta_s_converged`: KILLED (`assert [False, False..., False, True] == [False, False... False, False]`) |

## 8. Study design and results (`studies/unstructured-adapt-driven/`)

### 8.1 Pipeline and merged JSON schema

The study pipeline (`run_driven_study.py`, `merge_results.py`, `plot_driven_study.py`) evaluates the pre-registered
predictions `predictions.P1`–`predictions.P6` across nine arms (`slab`, `uniform`, `adaptive`, `theta03`, `theta07`,
`random0`, `random1`, `random2`, and start-mesh `variant_J` runs) and writes the merged JSON schema:
* `meta`: `git_sha`, `machine`, `platform`, `cpu_model`, `omp_num_threads`, `numpy_version`, `scipy_version`,
  `peak_rss_bytes`, `max_memory_gb`, `max_memory_bytes`, `quick`.
* `reference`: `M`, `N`, `M_half`, `N_half`, `s_re`, `s_im`, `max_diff`, `err_est`, `richardson_error_estimate`.
* `predictions`: verbatim pre-registered predictions `P1`–`P6`.
* `arms.<arm>.history`: per-pass records containing all keys of Section 5 (`n_cells`, `n_dofs`, `s_re`, `s_im`,
  `delta_s`, `err_extrap`, `growth`, `eta2_v2_per_m`, `err_ref`, `power_defect`, `reciprocity_defect`, `n_marked`,
  `n_bisections`, `closure_rounds`, `min_radius_ratio`, `h_min_m`, `h_max_m`, `mem_est_bytes`, `t_assemble_s`,
  `t_factor_s`, `t_solve_s`, `t_estimate_s`, `t_mark_s`, `t_refine_s`, `t_total_s`, `cum_wall_s`).
* `slope_summary`: least-squares log–log slopes (`tail_slope_fit`, `end_to_end_slope_fit`) with standard errors
  `slope_se` and fitted index/DOF ranges (`index_range`, `dof_range`).
* `dof_ratios`: equal-error DOF savings `dof_ratio_nu_over_na` ($N_U(\mathrm{err}_A)/N_A$) with `interpolation_dof_range`,
  `censored` flag, and equal-DOF error ratios (`equal_dof.error_ratio_uniform_over_arm`).
* `extrapolation_table`: per-pass `delta_s`, `err_extrap`, `err_ref`, `ratio_delta_s_over_err_ref`, and
  `ratio_err_extrap_over_err_ref`.
* `noise_table`: inter-variant scatter `n_k`, nested steps `d_k_per_variant`, cross-mesh steps `c_k_values`, noise-to-step
  ratios `phi_k` per step, late-step log-ratio mean `G`, standard error `SE`, and hypothesis verdict `verdict`
  (`SUPPORTED`, `REFUTED`, or `UNRESOLVED` within $2\,\mathrm{SE}$).
* `stop_decision_table`: stopping pass, DOFs, and `err_ref_over_tol` across a logarithmic grid of `tol` for nested
  variant chains (`nested`) and cross-variant chains (`cross`).
* `time_to_error`: cumulative adaptive wall time `adapt_cum_wall_s` vs single finest uniform solve time
  `uniform_finest_single_solve_s`.

### 8.2 Results

Running `python studies/unstructured-adapt-driven/merge_results.py --summary out_full/merged.json` prints the full-study
numbers summarized below ($f = 10\,\mathrm{GHz}$, base spacing $h = 2.54\,\mathrm{mm}$; Richardson-extrapolated mode-matching
reference with $M = 576, N = 320$ vs $M_{1/2} = 288, N_{1/2} = 160$ giving $S_{11} = +0.884877 + 0.042738j$,
$S_{21} = -0.159090 - 0.435725j$, $S_{22} = +0.649167 - 0.602840j$, `max_diff = 4.9486e-06`, and `err_est = 1.6495e-06`).
On the smooth dielectric/magnetic slab control (`slab`, $\varepsilon_r = 2.2, \mu_r = 1.3$, $6$ uniform passes from
$1\,593$ to $57\,132$ DOFs), `err_ref` drops from `3.6257e-02` to `2.3518e-03` with log–log slope `-0.7353 ± 0.0720`
(spatial order `2.2058` in $h$, consistent with smooth $P_1$ rate $N^{-2/3}$).

1. **Adaptive vs uniform error at equal DOFs**: All H-plane iris arms start from the same coarse mesh at pass $0$
   ($1\,632$ cells, $N_0 = 1\,663$ free-edge DOFs, `err_ref = 7.3146e-02`). Interpolating both error histories in
   $\log_{10}$–$\log_{10}$ space without extrapolation (`_loglog_interp_with_bracket`) at $25\,000$, $100\,000$, and
   $231\,000$ DOFs (plus the final adaptive pass at $N_A = 231\,102$ DOFs):

   | Arm | $\mathrm{err}_{\mathrm{ref}}(25\mathrm{k})$ | $\mathrm{err}_U / \mathrm{err}_{\mathrm{arm}}(25\mathrm{k})$ | $\mathrm{err}_{\mathrm{ref}}(100\mathrm{k})$ | $\mathrm{err}_U / \mathrm{err}_{\mathrm{arm}}(100\mathrm{k})$ | $\mathrm{err}_{\mathrm{ref}}(231\mathrm{k})$ | $\mathrm{err}_U / \mathrm{err}_{\mathrm{arm}}(231\mathrm{k})$ | Final pass $(N_{\mathrm{final}},\; \mathrm{err}_{\mathrm{ref}})$ |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | `uniform` | `2.4546e-02` | `1.000x` | `1.3332e-02` | `1.000x` | `9.7527e-03` | `1.000x` | pass 7: `239,868`, `9.6140e-03` |
   | `adaptive` ($\theta=0.5$) | `1.2957e-02` | `1.894x` | `4.9558e-03` | `2.690x` | `3.1564e-03` | `3.090x` | pass 13: `231,102`, `3.1558e-03` (`3.090x` vs `9.7511e-03`) |
   | `theta03` ($\theta=0.3$) | `9.3024e-03` | `2.639x` | `4.3514e-03` | `3.064x` | — | — | pass 19: `222,842`, `2.5880e-03` (`3.820x` vs `9.8869e-03`) |
   | `theta07` ($\theta=0.7$) | `1.5989e-02` | `1.535x` | `7.1123e-03` | `1.875x` | — | — | pass 9: `167,830`, `5.8762e-03` (`1.874x` vs `1.1012e-02`) |
   | `random0` | `2.6239e-02` | `0.935x` | `1.5531e-02` | `0.858x` | — | — | pass 9: `200,338`, `1.1408e-02` (`0.902x` vs `1.0295e-02`) |
   | `random1` | `2.4710e-02` | `0.993x` | `1.4255e-02` | `0.935x` | — | — | pass 8: `156,861`, `1.1831e-02` (`0.955x` vs `1.1299e-02`) |
   | `random2` | `2.4993e-02` | `0.982x` | `1.3921e-02` | `0.958x` | — | — | pass 8: `155,678`, `1.1894e-02` (`0.953x` vs `1.1331e-02`) |

   Because the finest uniform mesh ($239\,868$ DOFs, `err_ref = 9.6140e-03`) does not reach the final errors of
   `adaptive` (`3.1558e-03`), `theta03` (`2.5880e-03`), or `theta07` (`5.8762e-03`), their equal-error DOF ratios
   $N_U(\mathrm{err}_A)/N_A$ are right-censored at $N_U = 239\,868$ (`>= 1.038`, `>= 1.076`, and `>= 1.429`); at pass 9
   of `adaptive` (`51,737` DOFs, `err_ref = 9.6669e-03`, `variant_0`), the uncensored equal-error DOF ratio is
   $N_U(\mathrm{err}_A)/N_A = 236\,430.1 / 51\,737 = 4.570$ (compared with $\sqrt{N_A / N_0} = 5.578$).

2. **Fitted log–log slopes with standard error (`slope_summary`)**: Compared against the pre-registered predictions
   `P1_uniform = -4/9 = -0.4444` (from $\mathbf{H} \sim r^{-1/3}$ at the $3\pi/2$ iris edges) and
   `P2_adaptive = -2/3 = -0.6667`:
   * `uniform`: tail slope `-0.4140 ± 0.0074` (passes `1..7`, `3,567..239,868` DOFs), end-to-end `-0.4131 ± 0.0055`
     (passes `0..7`, `1,663..239,868` DOFs).
   * `adaptive` ($\theta = 0.5$): tail slope `-0.6804 ± 0.0488` (passes `7..13`, `24,758..231,102` DOFs), end-to-end
     `-0.6311 ± 0.0156` (passes `0..13`, `1,663..231,102` DOFs), recovering the optimal $N^{-2/3}$ rate within $1\,\mathrm{SE}$.
   * `theta03` ($\theta = 0.3$): tail slope `-0.6645 ± 0.0512` (passes `10..19`, `24,330..222,842` DOFs), end-to-end
     `-0.6533 ± 0.0157` (passes `0..19`, `1,663..222,842` DOFs).
   * `theta07` ($\theta = 0.7$): tail slope `-0.5602 ± 0.0859` (passes `5..9`, `23,273..167,830` DOFs), end-to-end
     `-0.5378 ± 0.0224` (passes `0..9`, `1,663..167,830` DOFs); wider bulk marking ($\theta = 0.7$) refines more of
     the smooth interior per pass and transitions more slowly toward $-2/3$.
   * `random0`, `random1`, `random2`: tail slopes `-0.4050 ± 0.0141`, `-0.4017 ± 0.0067`, and `-0.4123 ± 0.0133`;
     end-to-end slopes `-0.3860 ± 0.0071`, `-0.4046 ± 0.0038`, and `-0.4080 ± 0.0042`.

3. **Time-to-error vs the finest uniform solve (`time_to_error`)**: The finest uniform solve (pass 7, $208\,896$ cells,
   $239\,868$ DOFs) reaches `target_uniform_err_ref = 9.6140e-03` in `799.72 s` single-solve wall time (`1009.31 s`
   cumulative wall time across passes `0..7`):
   * `theta03` ($\theta = 0.3$) reaches `err_ref = 9.2699e-03 <= 9.6140e-03` at pass 10 ($24\,330$ DOFs) in `14.07 s`
     cumulative wall time (`5.54 s` single-pass time), a `56.85x` cumulative speedup (`ratio_adapt_cum_over_uniform_single = 0.0176x`).
   * `adaptive` ($\theta = 0.5$) reaches `err_ref = 7.1212e-03 <= 9.6140e-03` at pass 10 ($74\,925$ DOFs) in `124.93 s`
     cumulative wall time (`61.43 s` single-pass time), a `6.40x` cumulative speedup (`ratio = 0.1562x`; pass 9 at
     $51\,737$ DOFs reaches `9.6669e-03` in `63.49 s`).
   * `theta07` ($\theta = 0.7$) reaches `err_ref = 7.1921e-03 <= 9.6140e-03` at pass 8 ($97\,019$ DOFs) in `248.22 s`
     cumulative wall time (`172.54 s` single-pass time), a `3.22x` cumulative speedup (`ratio = 0.3104x`).

4. **Random-marking control (`random0`–`random2`) and honest $|\Delta S_k|$ vs extrapolated error**:
   * **Random-marking control**: Marking the same number of tetrahedra as Dörfler ($\theta = 0.5$) at random leaves the
     iris re-entrant edges under-resolved; all three seeds exhibit the uniform-refinement slope ($\approx -0.40$ to
     $-0.41$), have slightly higher error than uniform refinement at equal DOFs (`err_U / err_arm = 0.858x`–`0.993x`,
     equal-error DOF ratios $N_U / N_{\mathrm{rand}} = 0.763, 0.886, 0.880 < 1$), and fail to reach `9.6140e-03` before
     the DOF cap (`1.1408e-02` at $200\,338$ DOFs in `797.12 s`, `1.1831e-02` at $156\,861$ DOFs in `483.27 s`, and
     `1.1894e-02` at $155\,678$ DOFs in `443.23 s`).
   * **Honest $|\Delta S_k|$ vs rate-extrapolated estimate**: Across passes `1..13` of `adaptive` ($\theta = 0.5$),
     raw `delta_s / err_ref` spans `[0.072, 0.503]` (median `0.319`), whereas the rate-extrapolated estimate
     $|\Delta S_k|\,r_k/(1 - r_k)$ spans `[0.292, 2.142]` (median `0.889` for passes $k \ge 2$). In `stop_decision_table`
     across the 16 variant chains, stopping on raw $|\Delta S_k| < \mathrm{tol}$ with `min_converged_passes=2` yields
     median `err_ref / tol` between `1.444` and `2.827` for $\mathrm{tol} \in [0.005, 0.02828]$ (peaking at `2.827`
     nested / `2.804` cross at $\mathrm{tol} = 0.01000$).

5. **Remeshing-noise hypothesis test (`noise_table`) — open question (`UNRESOLVED`)**: Across `n_variants = 16`
   independent start-mesh variants (`variant_0`–`variant_15`, $K = 9$ common passes from $1\,663$ to $37\,122$–$56\,307$
   DOFs), the inter-variant scatter $n_k$ shrinks from `9.1802e-03` at pass $0$ to `6.2343e-04` at pass $8$, and the
   noise-to-step ratio $\phi_k = n_{k+1} / \mathrm{median}(d_k)$ stays below unity at every step (`phi_k` in
   `[0.0920, 0.3594]`, median `0.2645`). On the late steps `late_steps = [4, 5, 6, 7]`, the mean log-ratio of cross-mesh
   step $c_k$ to nested step $d_k$ is $G = +0.0219 \pm 0.0744$ ($\mathrm{SE}$), yielding the $2\,\mathrm{SE}$ interval
   $[-0.1270,\, +0.1708]$ and verdict `UNRESOLVED`. Because $\phi_k \approx 0.09$–$0.36 < 1$ under bulk Dörfler marking,
   any systematic excess of cross-mesh steps over nested steps ($\sim \tfrac{1}{2}\ln(1 + \phi_k^2) \approx 0.004$–$0.06$)
   is smaller than the inter-variant sampling standard error `SE = 0.0744` at $J = 16$; whether remeshing noise
   significantly perturbs pass-to-pass $\Delta S$ stopping therefore remains an open question, not a positive result.

## 9. Limits & failure modes

1. **Lossless media only**: `freqdomain` and `adapt_driven` require real $\varepsilon_r, \mu_r > 0$ with $\sigma = 0$
   and no dispersive poles or PEC-tagged cells (`NotImplementedError`).
2. **Analytic single-mode port data**: Port modes are supplied as closed-form functions (`WavePort`). Replacing them with
   discrete 2D port eigenmodes (`PortPlane.te_modes`) would introduce a boundary-data discretisation error that the
   interior residual indicator cannot see and that stalls S-parameter convergence unless the port faces are refined in
   lockstep.
3. **Magnetic-wall condition for uncarried higher modes**: The rank-one port admittance absorbs only the specified fundamental
   mode and presents a natural magnetic wall ($\mathbf{n} \times \mathbf{H} = \mathbf{0}$) to all higher-order modes
   $m \ge 2$. Evanescent higher modes excited at a discontinuity must either decay over the port stand-off distances
   $d_1, d_2$ or be compared against a reference solving the same finite boundary-value problem.
4. **Indefinite operator and pollution at high frequency**: For $k_0 > 0$ the Maxwell curl–curl operator is indefinite;
   a-posteriori reliability and efficiency hold only once the mesh resolves the wavelength ($k_0 h \ll 1$) [Chaumont-Frelet & Vega, 2022],
   and the estimator constants remain unknown functions of mesh shape regularity and material contrast.
5. **Non-conjugated bilinear form (indicator not sharp for $S$)**: Because $S_{qp} - S_{qp,h} = \tfrac{1}{2}a(\mathbf{u}_q - \mathbf{u}_{q,h}, \mathbf{u}_p - \mathbf{u}_{p,h})$
   is unconjugated, phase errors in propagating waves can cancel in $S$ while contributing in full to $\eta_p^2$.
   Signed dual-weighted residual (DWR) indicators are not implemented.
6. **Single-frequency adaptation**: Each `adapt_driven` run adapts the mesh at a single frequency `f_hz`; broadband
   frequency sweeps over resonant structures require combining indicators across multiple frequencies.
7. **$\Delta S$ is a stagnation measure, not an error bound**: Raw $|\Delta S_k|$ understates the true error by
   $r_k / (1 - r_k)$ during normal convergence and can be arbitrarily small when a broken or empty marker refines nothing
   near the singularity (`P5`, `MD1`, `test_n3_null_pass`).
8. **Curved-boundary projection breaks nesting**: Passing a non-trivial surface projector `project` to `adapt_driven`
   moves new boundary nodes off the coarse chords, so $V_H \not\subset V_h$ and the exact pass-to-pass $\Delta S$
   identity of Section 4.1 no longer holds.
9. **Straight-sided tetrahedra**: With `project=None`, polyhedral faceting error on curved boundaries is invisible to the
   PDE residual indicator.
10. **Isotropic longest-edge bisection**: `bisect` refines tetrahedra isotropically in 3D along the vertical iris edges
    $y \in [0, b]$ even though the field is $y$-invariant; anisotropic edge-aligned refinement would reduce the DOF count
    further.
11. **No general 3D LEB quality theorem**: While Kuhn meshes generate at most 3 similarity classes under LEB, no general
    3D lower bound on `min_radius_ratio` is proved for arbitrary unstructured starting meshes.
12. **Direct sparse LU scaling**: Memory and factorization work of 3D direct sparse LU (`splu`) grow superlinearly with
    cell count ($\sim n_{\mathrm{tets}}^{1.7}$ in `estimate_memory`).
13. **Adapted meshes are non-Delaunay**: Bisection creates non-Delaunay faces with negative Voronoi dual lengths;
    exporting the adapted mesh to explicit time-domain FIT requires `wakis.unstructured.adapt.voronoi_export`.
14. **Outside the fixed-mesh exact-adjoint chain**: Combinatorial mesh bisection is non-differentiable and sits outside
    the fixed-topology discrete adjoint gradient pipeline (`wakis/unstructured/adjoint.py`).

## 10. References

- R. Beck, R. Hiptmair, R. H. W. Hoppe and B. Wohlmuth, "Residual based a posteriori error estimators for eddy current computation", *ESAIM: M2AN* **34**(1), 159–182 (2000), [doi:10.1051/m2an:2000136](https://doi.org/10.1051/m2an:2000136).
- R. Becker and R. Rannacher, "An optimal control approach to a posteriori error estimation in finite element methods", *Acta Numerica* **10**, 1–102 (2001), [doi:10.1017/S0962492901000010](https://doi.org/10.1017/S0962492901000010).
- T. Chaumont-Frelet and P. Vega, "Frequency-explicit a posteriori error estimates for finite element discretizations of Maxwell's equations", *SIAM J. Numer. Anal.* **60**(4), 1774–1798 (2022).
- W. Dörfler, "A convergent adaptive algorithm for Poisson's equation", *SIAM J. Numer. Anal.* **33**(3), 1106–1124 (1996), [doi:10.1137/0733054](https://doi.org/10.1137/0733054).
- P. Ingelström and A. Bondeson, "Goal-oriented error estimation and $h$-adaptivity for Maxwell's equations", *Comput. Methods Appl. Mech. Engrg.* **192**, 2597–2616 (2003).
- J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley (2014).
- K. Kurokawa, "Power waves and the scattering matrix", *IEEE Trans. Microwave Theory Tech.* **13**(2), 194–202 (1965), [doi:10.1109/TMTT.1965.1125964](https://doi.org/10.1109/TMTT.1965.1125964).
- N. Marcuvitz, *Waveguide Handbook*, McGraw-Hill (1951).
- R. Mittra, T. Itoh and T.-S. Li, "Analytical and numerical studies of the relative convergence phenomenon arising in the solution of an integral equation by the moment method", *IEEE Trans. Microwave Theory Tech.* **20**(2), 96–104 (1972).
- M. S. Mommer and R. Stevenson, "A goal-oriented adaptive finite element method with convergence rates", *SIAM J. Numer. Anal.* **47**(2), 861–886 (2009).
- P. Monk, "A posteriori error indicators for Maxwell's equations", *J. Comput. Appl. Math.* **100**(2), 173–190 (1998).
- P. Monk, *Finite Element Methods for Maxwell's Equations*, Oxford University Press (2003).
- J.-C. Nédélec, "Mixed finite elements in $\mathbb{R}^3$", *Numer. Math.* **35**, 315–341 (1980), [doi:10.1007/BF01396415](https://doi.org/10.1007/BF01396415).
- M.-C. Rivara, "Algorithms for refining triangular grids suitable for adaptive and multigrid techniques", *Int. J. Numer. Methods Eng.* **20**(4), 745–756 (1984), [doi:10.1002/nme.1620200412](https://doi.org/10.1002/nme.1620200412).
- J. Schöberl, "A posteriori error estimates for Maxwell equations", *Math. Comp.* **77**(262), 633–649 (2008), [doi:10.1090/S0025-5718-07-02030-3](https://doi.org/10.1090/S0025-5718-07-02030-3).
- A. Wexler, "Solution of waveguide discontinuities by modal analysis", *IEEE Trans. Microwave Theory Tech.* **15**(9), 508–517 (1967).
