# Shape derivatives by mesh morphing and reduced-basis derivative tuning for 3D tetrahedral FIT

Code: `wakis/unstructured/shape.py` (`LOCAL_EDGES`, `whitney_element_matrices`, `whitney_element_derivatives`, `whitney_element_second_derivatives`, `ShapeProblem`, `laplace_velocity`, `volume_ratio`, `morph_range`, `IrisCavity`, `iris_cavity_filter`), `wakis/unstructured/tuning.py` (`TuningModel`, `build_tuning_model`, `s_taylor`, `resonance`), `wakis/unstructured/solver3d.py::UnstructuredFIT3D`, `wakis/unstructured/ports3d.py::PortPlane`.
Tests: `tests/test_132_unstructured_shape_tuning.py`.
Mutation audit: `studies/unstructured-shape-tuning/run_mutations.py`.
Study: `studies/unstructured-shape-tuning/` (`run_shape_tuning_study.py`, `merge_results.py`, `plot_shape_tuning.py`).

## 1. Problem statement, conventions, driven system, and scattering matrix

### 1.1 Boundary-value problem and discrete conventions

On a bounded polyhedral domain $\Omega(\mathbf{p}) \subset \mathbb{R}^3$ parametrised by geometric dimensions $\mathbf{p} = (p_1, \dots, p_{n_{\mathrm{par}}})^T$ with boundary $\partial\Omega = \Gamma_{\mathrm{PEC}} \cup \Gamma_{\mathrm{PMC}} \cup \bigcup_{q=1}^P \Gamma_q$, we solve the time-harmonic curl–curl equation in the non-PEC tetrahedra under the $\exp(+i\omega t)$ time convention (matching `wakis.unstructured.ports3d.dtft`):

$$\nabla \times \left(\mu_r^{-1} \nabla \times \mathbf{E}\right) - k_0^2\,\varepsilon_r\,\mathbf{E} = \mathbf{0} \quad \text{in }\Omega, \qquad
\mathbf{n} \times \mathbf{E} = \mathbf{0} \quad \text{on }\Gamma_{\mathrm{PEC}}, \qquad
\mathbf{n} \times \left(\mu_r^{-1} \nabla \times \mathbf{E}\right) = \mathbf{0} \quad \text{on }\Gamma_{\mathrm{PMC}},$$

where $\omega = 2\pi f$ $[\mathrm{rad/s}]$, $k_0 = \omega / c_0$ $[\mathrm{m}^{-1}]$, and $\varepsilon_r, \mu_r \in \mathbb{R}_{>0}$ are lossless, non-dispersive, cellwise-constant relative permittivity and permeability.

Discretising $\Omega$ with `UnstructuredFIT3D(mesh, materials, bc="pmc", hodge="whitney", stability=False)` (`wakis/unstructured/solver3d.py`) expands the electric field in lowest-order Whitney 1-forms (first-kind Nédélec edge elements [Nédélec, 1980; Bossavit, 1988; Clemens & Weiland, 2001; Monk, 2003]),

$$\mathbf{E}_h(\mathbf{x}) = \sum_{e \in \mathcal{E}_{\mathrm{free}}} u_e\,\mathbf{W}_e(\mathbf{x}), \qquad
u_e = \int_e \mathbf{E}_h \cdot \mathrm{d}\boldsymbol{\ell} \quad [\mathrm{V}],$$

where each primal edge $e = (i_{\min}, i_{\max})$ is oriented from its lower to its higher global node index (`SimplexMesh.edges` in `wakis/unstructured/mesh.py`), and edges belonging to PEC-tagged cells (`solver.pec_cells`) are fixed to zero, leaving $n_{\mathrm{free}} = |\mathcal{E}_{\mathrm{free}}|$ free edge-voltage degrees of freedom $\mathbf{u} \in \mathbb{C}^{n_{\mathrm{free}}}$. Public API arguments and dictionary keys carry explicit physical units: `f_hz`, `freqs_hz` $[\mathrm{Hz}]$, `nodes_m`, `xyz_m` $[\mathrm{m}]$, `kc_per_m` $[\mathrm{m}^{-1}]$, parameter offsets `dp` in the unit of each parameter ($[\mathrm{m}]$ for lengths), and dimensionless nodal velocity fields `vel` $[\mathrm{m/m}]$.

### 1.2 Waveguide ports, driven system, and power-wave $S$-matrix

From the semi-discrete FIT equations (`wakis/unstructured/ports3d.py`)

$$\mathbf{M}_1 \frac{\mathrm{d}\mathbf{u}}{\mathrm{d}t} = \mathbf{C}_f^T \mathbf{M}_\nu \mathbf{b} - \mathbf{j}, \qquad
\frac{\mathrm{d}\mathbf{b}}{\mathrm{d}t} = -\mathbf{C}_f \mathbf{u}, \qquad
\mathbf{j} = \mathbf{W}\left(\operatorname{diag}(\mathbf{Y})\mathbf{V} - \mathbf{I}_s\right), \qquad
\mathbf{V} = \mathbf{W}^T \mathbf{u},$$

substituting $\mathbf{u}(t) = \operatorname{Re}\{\mathbf{u}\exp(+i\omega t)\}$ and eliminating $\mathbf{b} = -(\mathbf{C}_f \mathbf{u})/(i\omega)$ gives the driven frequency-domain system solved by `ShapeProblem.solve`:

$$\mathbf{A}(\omega)\,\mathbf{u} = i\omega\,\mathbf{W}\,\mathbf{I}_s, \qquad
\mathbf{A}(\omega) = \mathbf{K} - \omega^2 \mathbf{M}_1 + i\omega\,\mathbf{W}\operatorname{diag}(\mathbf{Y}(\omega))\mathbf{W}^T,$$

where $\mathbf{K} = \mathbf{C}_f^T \mathbf{M}_\nu \mathbf{C}_f \in \mathbb{R}^{n_{\mathrm{free}} \times n_{\mathrm{free}}}$ and $\mathbf{M}_1 \in \mathbb{R}^{n_{\mathrm{free}} \times n_{\mathrm{free}}}$ are real symmetric positive semi-definite and positive definite, respectively, so $\mathbf{A}(\omega) = \mathbf{A}(\omega)^T$ is **complex symmetric** (not Hermitian).

At each waveguide port $q \in \{1, \dots, P\}$ (`PortPlane(solver, point, normal, hodge="whitney")`):
* `PortPlane.te_modes(1)` solves the 2D cross-section eigenproblem $\mathbf{K}_{\Gamma_q}\boldsymbol{\phi}_q = k_{c,q}^2 \mathbf{M}_{G,q}\boldsymbol{\phi}_q$ for the fundamental $\mathrm{TE}$ cutoff wavenumber $k_{c,q}$ $[\mathrm{m}^{-1}]$ and mode vector $\boldsymbol{\phi}_q$, normalised so that $\boldsymbol{\phi}_q^T \mathbf{M}_{G,q}\boldsymbol{\phi}_q = 1$ ($\mathbf{M}_{G,q}$ dimensionless).
* To remove the arbitrary eigenvector sign, $\boldsymbol{\phi}_q$ is negated whenever $\sum_{e \in \mathcal{E}(\Gamma_q)} \phi_{q,e}(\boldsymbol{\tau}_e \cdot \mathbf{p}) < 0$, where $\boldsymbol{\tau}_e$ is the unit edge tangent (`mesh.edge_tangent[plane.edges]`) and $\mathbf{p}$ is the reference `polarization` vector (default $\hat{\mathbf{y}}$). With identical polarization at both ends of an empty guide of length $\ell$, $S_{21} \to \exp(-i\beta\ell)$ (`test_c1_empty_guide_phase_convention`).
* The port weight column is $\mathbf{W}_{:,q} = \mathrm{to\_global}(\mathbf{1}_{\mathrm{free}} \odot \mathbf{M}_{G,q}\boldsymbol{\phi}_q)|_{\mathrm{free}} \in \mathbb{R}^{n_{\mathrm{free}}}$, and the modal wave admittance above cutoff ($k_0 > k_{c,q}$) is (`ShapeProblem.port_admittance`)

$$Y_q(\omega) = \frac{\beta_q(\omega)}{\omega \mu_0} = \frac{\sqrt{(\omega / c_0)^2 - k_{c,q}^2}}{\omega \mu_0} \quad [\mathrm{S}],$$

evaluated with the **discrete** cutoff wavenumber $k_{c,q}$ (`ValueError` when $\omega / c_0 \le k_{c,q}$).

Exciting port $e$ with unit impressed modal current $I_{s,q} = \delta_{qe}$ $[\mathrm{A}]$ produces the solution matrix $\mathbf{U} = [\mathbf{U}_{:,1}, \dots, \mathbf{U}_{:,P}] = \mathbf{A}(\omega)^{-1}(i\omega\mathbf{W}) \in \mathbb{C}^{n_{\mathrm{free}} \times P}$, port voltages $\mathbf{V} = \mathbf{W}^T \mathbf{U}$, and structure-inward port currents $\mathbf{I} = \mathbf{I}_s - \operatorname{diag}(\mathbf{Y})\mathbf{V}$. Referring Kurokawa power waves [Kurokawa, 1965] (`wakis.unstructured.ports3d.power_waves`) to the real matched modal admittance $\mathbf{Y}(\omega)$ gives $\mathbf{a} = \tfrac{1}{2}\mathbf{Y}^{-1/2}\mathbf{I}_s = \tfrac{1}{2}\mathbf{Y}^{-1/2}$ and $\mathbf{b} = \mathbf{Y}^{1/2}\mathbf{V} - \tfrac{1}{2}\mathbf{Y}^{-1/2}$, yielding

$$\mathbf{S}(\omega) = \mathbf{b}\,\mathbf{a}^{-1} = 2\,\mathbf{Y}(\omega)^{1/2}\left(\mathbf{W}^T \mathbf{U}\right)\mathbf{Y}(\omega)^{1/2} - \mathbf{I}_P, \qquad
S_{qe} = 2\sqrt{Y_q Y_e}\,\mathbf{W}_{:,q}^T \mathbf{U}_{:,e} - \delta_{qe}.$$

### 1.3 Reciprocity and the Cayley unitarity identity

1. **Reciprocity ($\mathbf{S} = \mathbf{S}^T$)**: Because $\mathbf{A}(\omega) = \mathbf{A}(\omega)^T$ is complex symmetric, $\mathbf{A}(\omega)^{-1}$ is complex symmetric, so $(\mathbf{W}^T \mathbf{A}^{-1} \mathbf{W})^T = \mathbf{W}^T \mathbf{A}^{-1} \mathbf{W}$ and therefore $\mathbf{S}^T = \mathbf{S}$ to round-off.
2. **Cayley unitarity identity ($\mathbf{S}^H \mathbf{S} = \mathbf{I}_P$)**: Let $\mathbf{B}(\omega) = \mathbf{K} - \omega^2 \mathbf{M}_1 \in \mathbb{R}^{n_{\mathrm{free}} \times n_{\mathrm{free}}}$ (real symmetric) and $\widehat{\mathbf{W}}(\omega) = \sqrt{\omega}\,\mathbf{W}\,\mathbf{Y}(\omega)^{1/2} \in \mathbb{R}^{n_{\mathrm{free}} \times P}$ (real for all frequencies above cutoff). When $\omega^2$ is not a closed-cavity eigenvalue of $(\mathbf{K}, \mathbf{M}_1)$, $\mathbf{B}$ is invertible and $\mathbf{T} = \widehat{\mathbf{W}}^T \mathbf{B}^{-1} \widehat{\mathbf{W}} \in \mathbb{R}^{P \times P}$ is **real symmetric**. Writing $\mathbf{A} = \mathbf{B} + i\widehat{\mathbf{W}}\widehat{\mathbf{W}}^T$ and applying the Woodbury identity to $2\mathbf{Y}^{1/2}\mathbf{W}^T \mathbf{U}\mathbf{Y}^{1/2} = 2i\,\widehat{\mathbf{W}}^T (\mathbf{B} + i\widehat{\mathbf{W}}\widehat{\mathbf{W}}^T)^{-1}\widehat{\mathbf{W}}$ gives

$$2i\,\widehat{\mathbf{W}}^T \left(\mathbf{B}^{-1} - i\mathbf{B}^{-1}\widehat{\mathbf{W}}(\mathbf{I}_P + i\mathbf{T})^{-1}\widehat{\mathbf{W}}^T \mathbf{B}^{-1}\right)\widehat{\mathbf{W}}
= 2i\left(\mathbf{T} - i\mathbf{T}(\mathbf{I}_P + i\mathbf{T})^{-1}\mathbf{T}\right)
= 2i\,\mathbf{T}(\mathbf{I}_P + i\mathbf{T})^{-1},$$

and therefore

$$\mathbf{S} = 2i\,\mathbf{T}(\mathbf{I}_P + i\mathbf{T})^{-1} - (\mathbf{I}_P + i\mathbf{T})(\mathbf{I}_P + i\mathbf{T})^{-1}
= -\left(\mathbf{I}_P - i\mathbf{T}\right)\left(\mathbf{I}_P + i\mathbf{T}\right)^{-1}.$$

Because $\mathbf{T} = \mathbf{T}^T \in \mathbb{R}^{P \times P}$, $\mathbf{S}$ is the Cayley transform of the real symmetric reactance matrix $\mathbf{T}$:

$$\mathbf{S}^H \mathbf{S} = (\mathbf{I}_P - i\mathbf{T})^{-1}(\mathbf{I}_P + i\mathbf{T})(\mathbf{I}_P - i\mathbf{T})(\mathbf{I}_P + i\mathbf{T})^{-1} = \mathbf{I}_P.$$

Thus **$\mathbf{S}$ is unitary and symmetric to machine precision for every tetrahedral mesh, every frequency above cutoff, and every mesh morph**. Because the reduced tuning model (Section 5) projects $\mathbf{K}$ and $\mathbf{M}_1$ onto a **real** basis $\mathbf{Q} \in \mathbb{R}^{n_{\mathrm{free}} \times r}$, its reduced matrices $\widehat{\mathbf{K}}(\Delta\mathbf{p})$ and $\widehat{\mathbf{M}}(\Delta\mathbf{p})$ are also real symmetric and its reduced port matrix $\widehat{\mathbf{W}} = \mathbf{Q}^T \mathbf{W}$ is real; the exact same Cayley factorization holds for the reduced system. Consequently, unitarity and reciprocity of a tuned $\mathbf{S}(\Delta\mathbf{p})$ hold by algebraic structure and provide **no evidence of accuracy**; the full-space residual `TuningModel.residual` is the accuracy indicator.

## 2. Whitney element matrices and their analytic vertex derivatives

### 2.1 Element matrices as functions of the vertex coordinates

Consider a positively oriented tetrahedron $T$ with vertices $\mathbf{x}_0, \mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3 \in \mathbb{R}^3$ (rows of `xyz_m[n]`). Define the $3 \times 3$ edge matrix

$$\mathbf{E} = \begin{bmatrix} (\mathbf{x}_1 - \mathbf{x}_0)^T \\ (\mathbf{x}_2 - \mathbf{x}_0)^T \\ (\mathbf{x}_3 - \mathbf{x}_0)^T \end{bmatrix}, \qquad
V_T = \frac{\det(\mathbf{E})}{6} \quad [\mathrm{m}^3].$$

Since $\lambda_j(\mathbf{x}_k) = \delta_{jk}$ for $j, k \in \{1, 2, 3\}$ and $\lambda_0 = 1 - \lambda_1 - \lambda_2 - \lambda_3$, the constant barycentric gradients $\mathbf{g}_i = \nabla\lambda_i$ $[\mathrm{m}^{-1}]$ satisfy $\mathbf{E}\,[\mathbf{g}_1, \mathbf{g}_2, \mathbf{g}_3] = \mathbf{I}_3$, so $\mathbf{g}_1, \mathbf{g}_2, \mathbf{g}_3$ are the columns of $\mathbf{E}^{-1}$ (rows of $\mathbf{E}^{-T}$) and $\mathbf{g}_0 = -(\mathbf{g}_1 + \mathbf{g}_2 + \mathbf{g}_3)$, with Gram matrix $\Gamma_{ij} = \mathbf{g}_i \cdot \mathbf{g}_j$ $[\mathrm{m}^{-2}]$.

For the six local edges $p = (a, b)$ in `LOCAL_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))`, the local Whitney 1-form is $\mathbf{W}_p = \lambda_a \mathbf{g}_b - \lambda_b \mathbf{g}_a$ with constant curl $\nabla \times \mathbf{W}_p = 2\,\mathbf{g}_a \times \mathbf{g}_b$. Using the Lagrange identity $(\mathbf{g}_a \times \mathbf{g}_b)\cdot(\mathbf{g}_c \times \mathbf{g}_d) = \Gamma_{ac}\Gamma_{bd} - \Gamma_{ad}\Gamma_{bc}$ and exact barycentric integration $\int_T \lambda_i \lambda_j\,\mathrm{d}V = V_T m_{ij}$ with $m_{ij} = (1 + \delta_{ij})/20$, the unscaled $6 \times 6$ element matrices returned by `whitney_element_matrices(xyz_m)` are (`p = (a, b)`, `q = (c, d)`):

$$K_e[p, q] = \int_T (\nabla \times \mathbf{W}_p)\cdot(\nabla \times \mathbf{W}_q)\,\mathrm{d}V
= 4\,V_T\left(\Gamma_{ac}\Gamma_{bd} - \Gamma_{ad}\Gamma_{bc}\right) \quad [\mathrm{m}^{-1}],$$

$$M_e[p, q] = \int_T \mathbf{W}_p \cdot \mathbf{W}_q\,\mathrm{d}V
= V_T\left(m_{ac}\Gamma_{bd} - m_{ad}\Gamma_{bc} - m_{bc}\Gamma_{ad} + m_{bd}\Gamma_{ac}\right) \quad [\mathrm{m}].$$

With global edge-orientation signs $s_{T,p} = +1$ if $\mathrm{cells}[T, a] < \mathrm{cells}[T, b]$ else $-1$, summing over all non-PEC tetrahedra $T \in \mathcal{T}_{\mathrm{live}}$ and restricting to $\mathcal{E}_{\mathrm{free}}$ gives (`ShapeProblem.assemble`)

$$\mathbf{K} = \sum_{T \in \mathcal{T}_{\mathrm{live}}} \frac{1}{\mu_0 \mu_T}\,\mathbf{P}_T^T \left(\mathbf{s}_T \mathbf{s}_T^T \odot \mathbf{K}_{e,T}\right)\mathbf{P}_T, \qquad
\mathbf{M}_1 = \sum_{T \in \mathcal{T}_{\mathrm{live}}} \varepsilon_0 \varepsilon_T\,\mathbf{P}_T^T \left(\mathbf{s}_T \mathbf{s}_T^T \odot \mathbf{M}_{e,T}\right)\mathbf{P}_T,$$

which equal `solver.K` and `solver.M1` to machine precision (`test_e1_assemble_matches_solver`: relative differences $4.115 \times 10^{-16}$ and $2.091 \times 10^{-16}$).

### 2.2 First and second directional derivatives along a nodal velocity

Let the four vertices of $T$ move as $\mathbf{x}_j(t) = \mathbf{x}_j + t\,\mathbf{v}_j$. Because $\sum_{j=0}^3 \lambda_j(\mathbf{x}) = 1$ and $\sum_{j=0}^3 \mathbf{x}_j \lambda_j(\mathbf{x}) = \mathbf{x}$, the affine deformation map on $T$ is $\boldsymbol{\Phi}_t(\mathbf{x}) = \mathbf{x} + t\sum_{j=0}^3 \mathbf{v}_j \lambda_j(\mathbf{x})$ with constant Jacobian

$$\mathbf{F}(t) = \nabla\boldsymbol{\Phi}_t = \mathbf{I}_3 + t\,\mathbf{D}, \qquad
\mathbf{D} = \sum_{j=0}^3 \mathbf{v}_j \otimes \mathbf{g}_j, \qquad
D_{\alpha\beta} = \sum_{j=0}^3 v_{j,\alpha}\,g_{j,\beta}.$$

Consequently, $\mathbf{E}(t) = \mathbf{E}\,\mathbf{F}(t)^T$, $V_T(t) = V_T \det\mathbf{F}(t)$, and $\mathbf{g}_i(t) = \mathbf{F}(t)^{-T}\mathbf{g}_i$. Differentiating at $t = 0$ via Jacobi's formula $\left.\tfrac{\mathrm{d}}{\mathrm{d}t}\det(\mathbf{I}_3 + t\mathbf{D})\right|_{t=0} = \operatorname{tr}(\mathbf{D})$ and $\left.\tfrac{\mathrm{d}}{\mathrm{d}t}(\mathbf{I}_3 + t\mathbf{D}^T)^{-1}\right|_{t=0} = -\mathbf{D}^T$ yields the closed-form derivatives implemented in `_volume_derivative`, `_gram_derivative`, and `whitney_element_derivatives`:

$$\mathrm{d}V_T = V_T \operatorname{tr}(\mathbf{D}), \qquad
\mathrm{d}\mathbf{g}_i = -\mathbf{D}^T \mathbf{g}_i, \qquad
\mathrm{d}\Gamma_{ij} = \mathrm{d}\mathbf{g}_i \cdot \mathbf{g}_j + \mathbf{g}_i \cdot \mathrm{d}\mathbf{g}_j = -\mathbf{g}_i^T \left(\mathbf{D} + \mathbf{D}^T\right)\mathbf{g}_j,$$

$$\mathrm{d}K_e[p, q] = 4\,\mathrm{d}V_T\left(\Gamma_{ac}\Gamma_{bd} - \Gamma_{ad}\Gamma_{bc}\right)
+ 4\,V_T\left(\mathrm{d}\Gamma_{ac}\Gamma_{bd} + \Gamma_{ac}\mathrm{d}\Gamma_{bd} - \mathrm{d}\Gamma_{ad}\Gamma_{bc} - \Gamma_{ad}\mathrm{d}\Gamma_{bc}\right),$$

$$\mathrm{d}M_e[p, q] = \mathrm{d}V_T\left(m_{ac}\Gamma_{bd} - m_{ad}\Gamma_{bc} - m_{bc}\Gamma_{ad} + m_{bd}\Gamma_{ac}\right)
+ V_T\left(m_{ac}\mathrm{d}\Gamma_{bd} - m_{ad}\mathrm{d}\Gamma_{bc} - m_{bc}\mathrm{d}\Gamma_{ad} + m_{bd}\mathrm{d}\Gamma_{ac}\right).$$

For the **second directional derivative** along $(\mathbf{v}_a, \mathbf{v}_b)$, `whitney_element_second_derivatives` applies the complex-step derivative approximation [Squire & Trapp, 1998; Martins, Sturdza & Alonso, 2003] directly to the analytic first derivative:

$$\mathrm{D}_2\left(\mathbf{X};\,\mathbf{v}_a, \mathbf{v}_b\right) = \frac{\operatorname{Im}\,\mathrm{D}_1\left(\mathbf{X} + i h\,\mathbf{v}_b;\,\mathbf{v}_a\right)}{h}, \qquad h = 10^{-30}.$$

Because `whitney_element_matrices` and `whitney_element_derivatives` use only complex-analytic algebraic operations (`+`, `-`, `*`, `/`, `np.einsum`, `np.linalg.inv`, `np.linalg.det`—never `abs`, `conj`, `.real`, or coordinate comparisons, and edge orientation signs come solely from integer node indices), the complex-step second derivative suffers no subtractive cancellation and is exact to floating-point round-off. Because the mesh morph $\mathbf{X}(\Delta\mathbf{p}) = \mathbf{X}_0 + \sum_i \Delta p_i\,\mathbf{V}_i$ is linear in $\Delta\mathbf{p}$, $\partial^2 \mathbf{A}/\partial p_i \partial p_j$ equals $\mathrm{D}_2(\mathbf{X}_0;\,\mathbf{V}_i, \mathbf{V}_j)$ with no $\partial^2 \mathbf{X}/\partial p_i \partial p_j$ curvature term.

### 2.3 Exact invariance and scaling identities

The element and assembled derivatives obey five exact identities (`test_e3_derivative_identities`):
1. **Rigid translation** ($\mathbf{v}_j = \mathbf{c}$): $\mathbf{D} = \mathbf{c} \otimes \sum_{j=0}^3 \mathbf{g}_j = \mathbf{0}$, so $\mathrm{d}V_T = 0$, $\mathrm{d}\Gamma_{ij} = 0$, and $\mathrm{d}\mathbf{K}_e = \mathrm{d}\mathbf{M}_e = \mathbf{0}$.
2. **Infinitesimal rigid rotation** ($\mathbf{v}_j = \boldsymbol{\Omega} \times (\mathbf{x}_j - \mathbf{x}_c) = \widehat{\boldsymbol{\Omega}}(\mathbf{x}_j - \mathbf{x}_c)$ with skew-symmetric $\widehat{\boldsymbol{\Omega}}^T = -\widehat{\boldsymbol{\Omega}}$): since $\sum_{j=0}^3 (\mathbf{x}_j - \mathbf{x}_c) \otimes \mathbf{g}_j = \mathbf{I}_3$, we have $\mathbf{D} = \widehat{\boldsymbol{\Omega}}$, so $\operatorname{tr}(\mathbf{D}) = 0$ and $\mathbf{D} + \mathbf{D}^T = \mathbf{0}$, giving $\mathrm{d}V_T = 0$ and $\mathrm{d}\mathbf{K}_e = \mathrm{d}\mathbf{M}_e = \mathbf{0}$.
3. **Uniform dilation first derivative** ($\mathbf{v}_j = \mathbf{x}_j - \mathbf{x}_c$): $\mathbf{D} = \mathbf{I}_3$, so $\mathrm{d}V_T = 3 V_T$ and $\mathrm{d}\Gamma_{ij} = -2\Gamma_{ij}$. Because $K_e$ is homogeneous of degree $1$ in $V_T$ and degree $2$ in $\Gamma$, $\mathrm{d}\mathbf{K}_e = (3 - 2 \times 2)\mathbf{K}_e = -\mathbf{K}_e$ ($\mathrm{d}\mathbf{K} = -\mathbf{K}$); because $M_e$ is degree $1$ in $V_T$ and degree $1$ in $\Gamma$, $\mathrm{d}\mathbf{M}_e = (3 - 2 \times 1)\mathbf{M}_e = +\mathbf{M}_e$ ($\mathrm{d}\mathbf{M} = +\mathbf{M}$).
4. **Uniform dilation second derivative**: under $\mathbf{X}(s) = \mathbf{x}_c + s(\mathbf{X}_0 - \mathbf{x}_c)$, $\mathbf{K}(s) = s^{-1}\mathbf{K}_0$ and $\mathbf{M}(s) = s\,\mathbf{M}_0$, so $\mathrm{d}^2\mathbf{K}/\mathrm{d}s^2|_{s=1} = +2\mathbf{K}_0$ and $\mathrm{d}^2\mathbf{M}/\mathrm{d}s^2|_{s=1} = \mathbf{0}$.
5. **Schwarz symmetry**: $\mathrm{D}_2(\mathbf{X};\,\mathbf{v}_a, \mathbf{v}_b) = \mathrm{D}_2(\mathbf{X};\,\mathbf{v}_b, \mathbf{v}_a)$.

### 2.4 Why analytic element derivatives instead of finite differences of $\mathbf{A}$

Differentiating the element matrices analytically rather than differencing reassembled sparse matrices $\mathbf{A}(\mathbf{X} \pm d\,\mathbf{V})$ is essential for three reasons:
1. **No step-size trade-off between truncation and round-off**: A central difference of assembled matrices incurs truncation error $\mathcal{O}(d^2 \|\nabla\mathbf{V}\|_\infty^2)$ and subtractive round-off $\mathcal{O}(\epsilon_{\mathrm{mach}}\|\mathbf{A}\| / d)$—and for second derivatives, $\mathcal{O}(\epsilon_{\mathrm{mach}}\|\mathbf{A}\| / d^2)$, which loses half the IEEE-754 mantissa digits at the optimal step $d \sim \epsilon_{\mathrm{mach}}^{1/4} h$. On a locally refined mesh (`test_v3_local_bisection_stiffening`), no single step size $d$ simultaneously suits the smallest and largest tetrahedra.
2. **All-node adjoint gradient in one pass**: Evaluating the analytic element derivative along the 12 unit vertex displacements of each tetrahedron and contracting with the forward and adjoint edge voltages yields the complete nodal sensitivity map $\partial S_{qe}/\partial \mathbf{x}_n$ for every node in the mesh without assembling per-node matrices.
3. **Shared CSR sparsity pattern**: Every derivative matrix $\mathbf{K}_i, \mathbf{M}_i, \mathbf{K}_{ij}, \mathbf{M}_{ij}$ is accumulated into the exact same precomputed CSR `(indptr, indices)` arrays as $\mathbf{K}_0$ and $\mathbf{M}_0$.

## 3. Direct and adjoint shape derivatives of the $S$-matrix

When every port plane moves only by a rigid translation along its normal (`ShapeProblem.check_velocity`), the 2D port mesh metric, $\mathrm{TE}_{10}$ eigenmode $\boldsymbol{\phi}_q$, cutoff $k_{c,q}$, admittance $Y_q(\omega)$, and port weight matrix $\mathbf{W}$ are strictly invariant ($\mathrm{d}\mathbf{W}/\mathrm{d}p_i = \mathbf{0}$ and $\mathrm{d}\mathbf{b}/\mathrm{d}p_i = \mathbf{0}$). Thus $\mathbf{A}_i \equiv \partial\mathbf{A}/\partial p_i = \mathbf{K}_i - \omega^2 \mathbf{M}_i$.

* **Direct method (`ShapeProblem.ds_direct`)**: Differentiating $\mathbf{A}(\omega)\mathbf{U}_{:,e} = i\omega\mathbf{W}_{:,e}$ gives

  $$\frac{\partial \mathbf{U}_{:,e}}{\partial p_i} = -\mathbf{A}(\omega)^{-1}\left(\mathbf{A}_i\,\mathbf{U}_{:,e}\right), \qquad
  \frac{\partial S_{qe}}{\partial p_i} = 2\sqrt{Y_q Y_e}\,\mathbf{W}_{:,q}^T \frac{\partial \mathbf{U}_{:,e}}{\partial p_i},$$

  requiring one sparse LU factorization of $\mathbf{A}(\omega)$ and $n_{\mathrm{par}} P$ back-substitutions.
* **Adjoint method and nodal gradient (`ShapeProblem.ds_adjoint`)**: Solving the **transposed** (never conjugated) adjoint system (`ShapeProblem._adjoint_field`)

  $$\mathbf{A}(\omega)^T \boldsymbol{\lambda}_q = \mathbf{W}_{:,q} \quad \Longrightarrow \quad
  \frac{\partial S_{qe}}{\partial p_i} = -2\sqrt{Y_q Y_e}\,\boldsymbol{\lambda}_q^T \mathbf{A}_i\,\mathbf{U}_{:,e}.$$

  Evaluating $\mathbf{A}_i$ elementwise for the unit displacement of each local vertex $j \in \{0, 1, 2, 3\}$ and Cartesian coordinate $a \in \{0, 1, 2\}$ of every non-PEC tetrahedron $T$ and scattering to the global node indices yields the nodal sensitivity tensor $\mathbf{G}[q, e, n, a] = \partial S_{qe}/\partial x_{n,a}$ $[\mathrm{m}^{-1}]$. The derivative with respect to any number of design velocity fields $\mathbf{V}_i$ is then the inner product $\partial S_{qe}/\partial p_i = \sum_{n,a} G[q, e, n, a]\,V_{i,n,a}$. By complex symmetry of $\mathbf{A}$, $\boldsymbol{\lambda}_q = \mathbf{U}_{:,q}/(i\omega)$, and by translation invariance of all element matrices, $\sum_{n=1}^{n_{\mathrm{nodes}}} \mathbf{G}[q, e, n, :] \cdot \mathbf{t} = 0$ for any constant vector $\mathbf{t} \in \mathbb{R}^3$ (`test_g1_direct_vs_adjoint_and_identities`).

## 4. Mesh morphing by weighted $P_1$ Laplace velocity extension

A geometric parameter $p_i$ is specified by a pair `(dirichlet_mask, dirichlet_value)` of shape `(n_nodes, 3)` built from analytic coordinate predicates on the initial mesh (`iris_cavity_filter`). Nodes on moving planar boundaries have prescribed displacement components; nodes on fixed planar walls have their normal displacement constrained to $0$ while tangential components remain free to slide along the wall.

`laplace_velocity(mesh, dirichlet_mask, dirichlet_value, stiffen=1.0)` extends the prescribed boundary values to unconstrained interior node components by assembling the scalar $P_1$ stiffness matrix over **all** tetrahedra (including PEC cells so they do not invert):

$$L_{mn} = \sum_{T \ni m, n} \kappa_T\,V_T\left(\mathbf{g}_{T,m} \cdot \mathbf{g}_{T,n}\right), \qquad
\kappa_T = \left(\frac{\bar{V}}{V_T}\right)^{\mathrm{stiffen}}, \qquad
\bar{V} = \frac{1}{n_{\mathrm{cells}}} \sum_{T} V_T,$$

and solving $\mathbf{L}_{ff}\mathbf{v}_{f,c} = -\mathbf{L}_{fd}\mathbf{v}_{d,c}$ independently for each Cartesian component $c \in \{x, y, z\}$ (`_extend_interior`).
* With `stiffen = 0` ($\kappa_T = 1$), $\mathbf{L}$ is the standard unweighted $P_1$ stiffness matrix: since any affine function $\mathbf{v}(\mathbf{x}) = \mathbf{A}_{\mathrm{aff}}\mathbf{x} + \mathbf{b}_{\mathrm{aff}}$ is harmonic ($\nabla \cdot \nabla \mathbf{v} = \mathbf{0}$) and lies in the $P_1$ finite-element space, Dirichlet boundary values from an affine field are reproduced exactly at every interior node (`test_v1_laplace_affine_and_constant_reproduction`: relative error $2.135 \times 10^{-15}$).
* With `stiffen > 0` (default `stiffen = 1.0`, inverse-volume weighting [Stein, Tezduyar & Benney, 2003; Jasak & Tuković, 2006]), the spatially varying coefficient $\kappa_T$ breaks linear precision on non-uniform meshes (though constant fields are still reproduced to $2.696 \times 10^{-15}$), in exchange for stiffening small elements so that mesh deformation is absorbed by large bulk cells (`test_v3_local_bisection_stiffening`: on a mesh locally bisected around the moving edge of iris 2, `stiffen=1` reduces the mean Frobenius norm $\|\mathbf{D}\|_F$ on the $10\%$ smallest cells from $116.14$ to $77.37$ and increases the valid `morph_range` span from $6.266\,\mathrm{mm}$ to $8.140\,\mathrm{mm}$).

`volume_ratio(mesh, vel, dp)` evaluates $V_T(\Delta p)/V_T(0) = \det(\mathbf{E}_T(\Delta p))/(6 V_T(0))$ for every cell, and `morph_range(mesh, vel, min_volume_ratio=0.3)` scans geometrically spaced $|\Delta p|$ and bisects to find the largest interval $(\Delta p_-, \Delta p_+)$ around $0$ on which $\min_T V_T(\Delta p)/V_T(0) \ge 0.3$.

## 5. Reduced-basis derivative tuning model and error orders

### 5.1 Reduced-order model construction (`build_tuning_model`, `TuningModel`)

Given velocity fields $\mathbf{V}_1, \dots, \mathbf{V}_{n_{\mathrm{par}}}$ and a frequency band `freqs_hz`, `build_tuning_model` constructs a fast surrogate for $\mathbf{S}(\Delta\mathbf{p}, f)$ [Weile et al., 1999; de la Rubia, Razafison & Maday, 2009; Hess & Benner, 2013]:
1. **System-matrix Taylor expansion**: Assemble $\mathbf{K}_0, \mathbf{M}_0$, the $n_{\mathrm{par}}$ first derivatives $\mathbf{K}_i, \mathbf{M}_i$, and (for `order=2`) the $n_{\mathrm{par}}(n_{\mathrm{par}}+1)/2$ second derivatives $\mathbf{K}_{ij}, \mathbf{M}_{ij}$ at $\Delta\mathbf{p} = \mathbf{0}$.
2. **Solution and parameter-derivative snapshots**: At each selected expansion frequency $f_{\mathrm{exp}}$, factorize $\mathbf{A}_0(\omega_{\mathrm{exp}})$ once and solve for the $P$-column blocks

   $$\mathbf{X}_0 = \mathbf{A}_0^{-1}(i\omega_{\mathrm{exp}}\mathbf{W}), \qquad
   \mathbf{X}_i = -\mathbf{A}_0^{-1}(\mathbf{A}_i \mathbf{X}_0), \qquad
   \mathbf{X}_{ij} = -\mathbf{A}_0^{-1}(\mathbf{A}_{ij}\mathbf{X}_0 + \mathbf{A}_i \mathbf{X}_j + \mathbf{A}_j \mathbf{X}_i),$$

   retaining the blocks selected by `basis` (default `("x0", "xi", "xij")`).
3. **Real orthonormal Galerkin basis**: Split all collected complex columns into their real and imaginary parts, normalize each non-zero column to unit Euclidean norm, and truncate the thin singular value decomposition at $\sigma_k \ge \mathrm{svd\_rtol}\,\sigma_1$ ($\mathrm{svd\_rtol} = 10^{-10}$) to obtain $\mathbf{Q} \in \mathbb{R}^{n_{\mathrm{free}} \times r}$ with $\mathbf{Q}^T \mathbf{Q} = \mathbf{I}_r$.
4. **Greedy expansion-frequency selection**: Project $\widehat{\mathbf{K}}_0 = \mathbf{Q}^T \mathbf{K}_0 \mathbf{Q}$, $\widehat{\mathbf{M}}_0 = \mathbf{Q}^T \mathbf{M}_0 \mathbf{Q}$, and $\widehat{\mathbf{W}} = \mathbf{Q}^T \mathbf{W}$, solve the $r \times r$ reduced system $\widehat{\mathbf{A}}_0(f)\mathbf{y}_e = i\omega\widehat{\mathbf{W}}_{:,e}$ across the band, and evaluate the full-space relative residual using sparse matvecs only:

   $$\rho(\mathbf{0}, f) = \max_{1 \le e \le P} \frac{\left\|\mathbf{A}_0(f)\mathbf{Q}\mathbf{y}_e(f) - i\omega\mathbf{W}_{:,e}\right\|_2}{\left\|i\omega\mathbf{W}_{:,e}\right\|_2}.$$

   Starting from the band midpoint `freqs_hz[len(freqs_hz) // 2]`, `_pick_expansion` repeatedly adds the frequency maximizing $\rho(\mathbf{0}, f)$ until $\max_f \rho(\mathbf{0}, f) < \mathrm{tol\_residual}$ (`converged = True`) or `max_expansions` is reached.
5. **Slider evaluation and online residual indicator**: For any slider offset $\Delta\mathbf{p}$, `TuningModel.s_matrix(dp, matrix="taylor")` forms the $r \times r$ reduced matrices

   $$\widehat{\mathbf{K}}(\Delta\mathbf{p}) = \widehat{\mathbf{K}}_0 + \sum_{i} \Delta p_i\,\widehat{\mathbf{K}}_i + \frac{1}{2}\sum_{i,j} \Delta p_i \Delta p_j\,\widehat{\mathbf{K}}_{ij}, \qquad
   \widehat{\mathbf{M}}(\Delta\mathbf{p}) = \widehat{\mathbf{M}}_0 + \sum_{i} \Delta p_i\,\widehat{\mathbf{M}}_i + \frac{1}{2}\sum_{i,j} \Delta p_i \Delta p_j\,\widehat{\mathbf{M}}_{ij},$$

   (or projects the reassembled $\mathbf{K}(\mathbf{X}(\Delta\mathbf{p})), \mathbf{M}(\mathbf{X}(\Delta\mathbf{p}))$ when `matrix="exact"`) and solves the $r \times r$ dense system at each frequency. `TuningModel.residual(dp)` evaluates $\rho(\Delta\mathbf{p}, f)$ against the **exactly reassembled** sparse matrix $\mathbf{A}(\mathbf{X}(\Delta\mathbf{p}), f)$ using the Taylor-model reduced solution $\mathbf{Q}\mathbf{y}_e(\Delta\mathbf{p}, f)$.

### 5.2 Derivation of asymptotic error orders

1. **Galerkin output superconvergence at exact matrices ($\mathcal{O}(|\Delta\mathbf{p}|^{2m+2})$)**: For the exact morphed system $\mathbf{A}(\Delta\mathbf{p})\mathbf{u}_e = \mathbf{b}_e$ ($\mathbf{b}_e = i\omega\mathbf{W}_{:,e}$) and its Galerkin approximation $\tilde{\mathbf{u}}_e = \mathbf{Q}\mathbf{y}_e$ satisfying $\mathbf{Q}^T(\mathbf{A}\tilde{\mathbf{u}}_e - \mathbf{b}_e) = \mathbf{0}$, the exact adjoint for output port $q$ satisfies $\mathbf{A}^T \boldsymbol{\lambda}_q = \mathbf{W}_{:,q}$, i.e. $\boldsymbol{\lambda}_q = \mathbf{u}_q / (i\omega)$ by complex symmetry, with Galerkin adjoint $\tilde{\boldsymbol{\lambda}}_q = \tilde{\mathbf{u}}_q / (i\omega) \in \operatorname{range}(\mathbf{Q})$. By Galerkin orthogonality $\tilde{\boldsymbol{\lambda}}_q^T (\mathbf{A}\tilde{\mathbf{u}}_e - \mathbf{b}_e) = 0$,

   $$\mathbf{W}_{:,q}^T \mathbf{u}_e - \mathbf{W}_{:,q}^T \tilde{\mathbf{u}}_e
   = \boldsymbol{\lambda}_q^T \mathbf{A}(\mathbf{u}_e - \tilde{\mathbf{u}}_e)
   = (\boldsymbol{\lambda}_q - \tilde{\boldsymbol{\lambda}}_q)^T \mathbf{A}(\mathbf{u}_e - \tilde{\mathbf{u}}_e).$$

   When $\operatorname{range}(\mathbf{Q})$ contains all parameter derivatives of $\mathbf{u}$ up to order $m$ at $f_{\mathrm{exp}}$, both the primal error $\|\mathbf{u}_e(\Delta\mathbf{p}) - \tilde{\mathbf{u}}_e(\Delta\mathbf{p})\|$ and the adjoint error $\|\boldsymbol{\lambda}_q(\Delta\mathbf{p}) - \tilde{\boldsymbol{\lambda}}_q(\Delta\mathbf{p})\|$ are $\mathcal{O}(|\Delta\mathbf{p}|^{m+1})$, so their product is $\mathcal{O}(|\Delta\mathbf{p}|^{2m+2})$: the reduced model with exact matrices matches the derivatives of $\mathbf{S}$ up to order $2m + 1$ ($2m+1 = 5$, error $\mathcal{O}(|\Delta\mathbf{p}|^6)$ for $m = 2$). At non-expansion band frequencies, the error is bounded by the square of the subspace residual $\mathcal{O}(\rho(\mathbf{0}, f)^2)$.
2. **Matrix-truncation dominance ($\mathcal{O}(|\Delta\mathbf{p}|^3)$ and $k^3 / Q^2$ scaling)**: With the `order=2` Taylor expansion of $\mathbf{K}(\Delta\mathbf{p})$ and $\mathbf{M}(\Delta\mathbf{p})$, the neglected third-order element-geometry terms introduce a relative matrix perturbation $\delta\mathbf{A} / \|\mathbf{A}\| = \mathcal{O}(\varepsilon^3)$ where $\varepsilon \sim |\Delta p| / L$ is the characteristic strain. By cavity perturbation theory [Slater, 1946], the induced relative resonance-frequency error is $\delta f_0 / f_0 \sim c_3 \varepsilon^3$. Near a resonance of loaded quality factor $Q = f_0 / \mathrm{FWHM}$, $|\mathrm{d}S_{21}/\mathrm{d}f| \sim 2 / \mathrm{FWHM} = 2Q / f_0$, so the peak band error in $S$ is

   $$\max_f \left|S_{\mathrm{model}} - S_{\mathrm{full}}\right| \sim 2Q\,\frac{|\delta f_0|}{f_0} \sim 2 c_3 Q\,\varepsilon^3.$$

   For a shift of $k$ linewidths, the frequency shift is $\Delta f_0 = k\,\mathrm{FWHM} = (k / Q) f_0$, so the required strain is $\varepsilon \sim |\Delta f_0|/f_0 = |k|/Q$, and the model error at fixed linewidth multiple $k$ scales as

   $$\max_f \left|S_{\mathrm{model}} - S_{\mathrm{full}}\right| \sim 2 c_3 Q \left(\frac{|k|}{Q}\right)^3 = \frac{2 c_3 |k|^3}{Q^2}.$$

   Thus at a fixed number of linewidths $|k|$, the second-order matrix model becomes **more accurate** as $Q$ increases ($\propto Q^{-2}$, Prediction P5).
3. **Why an $\mathbf{x}_0$-only basis already tracks a moving resonance to $\mathcal{O}(|\Delta\mathbf{p}|^2)$**: Because the mesh nodes move with the cavity walls, the morphed Whitney basis functions $\mathbf{W}_e(\mathbf{x}; \Delta\mathbf{p})$ convect the fundamental cavity mode with the geometry. In the moving edge-voltage coordinates, the eigenvector of the shifted cavity differs from the nominal eigenvector $\mathbf{x}_0$ only by $\mathcal{O}(\varepsilon)$ interior distortion, so the Rayleigh quotient of $\mathbf{K}(\Delta\mathbf{p}), \mathbf{M}(\Delta\mathbf{p})$ on $\operatorname{span}(\mathbf{X}_0)$ already captures the first-order resonance shift $\mathrm{d}f_0/\mathrm{d}p$ exactly and leaves an $\mathcal{O}(|\Delta\mathbf{p}|^2)$ frequency error (`test_t6_basis_ablation`).
4. **Closed-form failure of the direct Taylor series of $S$ (`s_taylor`, Control D7)**: For a single Lorentzian transmission pole $S_{21}(f, p) = [1 + 2i(f - f_0(p))/\mathrm{FWHM}]^{-1}$ shifted by $\Delta f_0 = (\mathrm{d}f_0/\mathrm{d}p)\Delta p = k\,\mathrm{FWHM}$, the exact value at the old resonance frequency $f = f_0(0)$ is $S_{21,\mathrm{exact}} = (1 - 2ik)^{-1}$, whereas the first-order Taylor expansion of $S_{21}$ around $\Delta p = 0$ at fixed $f = f_0(0)$ gives

   $$S_{21,\mathrm{Taylor1}}(f_0(0)) = 1 + 2ik, \qquad
   \left|S_{21,\mathrm{Taylor1}}\right| = \sqrt{1 + 4k^2} > 1 \quad (k \ne 0),$$

   violating passivity for every non-zero shift, with error magnitude

   $$\left|S_{21,\mathrm{Taylor1}}(f_0(0)) - S_{21,\mathrm{exact}}(f_0(0))\right|
   = \left|1 + 2ik - \frac{1}{1 - 2ik}\right|
   = \frac{4k^2}{\sqrt{1 + 4k^2}}$$

   (`test_t2_s_taylor_control_failure`).

## 6. Verification and mutation audit

### 6.1 Verification suite (`tests/test_132_unstructured_shape_tuning.py`)

All 21 tests in `tests/test_132_unstructured_shape_tuning.py` pass without `xfail`:

| Test ID | Test function | Physical / mathematical property verified | Measured values printed by pytest |
| --- | --- | --- | --- |
| E1 | `test_e1_assemble_matches_solver` | `ShapeProblem.assemble()` equals `solver.K` and `solver.M1` to $\le 10^{-12}$ relative | `rel_diff_K = 4.115e-16`, `rel_diff_M = 2.091e-16` |
| E2 | `test_e2_element_first_derivative_vs_complex_step` | Analytic `whitney_element_derivatives` vs complex step ($h = 10^{-30}$) for random nodal velocity (`seed=3`) to $\le 10^{-12}$ relative | `rel_dKe = 1.764e-15`, `rel_dMe = 1.525e-15`, `rel_dvol = 1.010e-15` |
| E3 | `test_e3_derivative_identities` | Translation, infinitesimal rotation, dilation 1st & 2nd derivatives ($\mathrm{d}\mathbf{K}=-\mathbf{K}, \mathrm{d}\mathbf{M}=\mathbf{M}, \mathrm{d}^2\mathbf{K}=2\mathbf{K}, \mathrm{d}^2\mathbf{M}=\mathbf{0}$), and mixed symmetry to $\le 10^{-10}$ | `err_tr = 2.017e-13`, `err_rot = 5.841e-15`, `err_dil1 = 2.332e-15`, `err_dil2 = 1.273e-14`, `err_sym = 2.111e-15` |
| E4 | `test_e4_mixed_second_derivative_vs_fd` | Mixed $(\mathbf{V}_{\mathrm{len}}, \mathbf{V}_{\mathrm{gap}})$ second derivative vs 4-point assembled difference ($d = 10^{-3}h$, $\le 10^{-2}$) and central difference of analytic 1st derivative ($\le 10^{-5}$) | `fd4: rel_K = 7.184e-04, rel_M = 4.028e-04`; `cd1: rel_K = 2.907e-07, rel_M = 2.155e-07` |
| C1 | `test_c1_empty_guide_phase_convention` | Empty WR-90 guide ($\ell = 5h$) at continuum $\beta\ell = \pi/2$ gives $|S_{21} - (-i)| \le 0.1$ and $|S_{11}| \le 0.05$ | $f = 8.8217\,\mathrm{GHz}$, $S_{21} = -0.0020 - 1.0000i$, $|S_{21}-(-i)| = 1.9772 \times 10^{-3}$, $|S_{11}| = 4.1201 \times 10^{-3}$ |
| C2 | `test_c2_unitarity_and_reciprocity` | Unitarity $\|\mathbf{S}^H\mathbf{S} - \mathbf{I}\|_{\max} \le 10^{-10}$ and reciprocity $\|\mathbf{S} - \mathbf{S}^T\|_{\max} \le 10^{-10}$ at 7 frequencies | `max_unitarity_err = 4.441e-15`, `max_reciprocity_err = 4.847e-16` |
| C3 | `test_c3_guards` | Below-cutoff raises `ValueError`; $\sigma \ne 0$ raises `NotImplementedError`; port-shearing velocity raises `ValueError` in `check_velocity`, `ds_direct`, and `build_tuning_model` | `guards verified at f_cut = 6.5460 GHz` |
| C4 | `test_c4_morphed_assembly_matches_rebuilt_mesh` | Morphed assembly at $\Delta\mathbf{p} = (0.2h, 0.2h)$ matches rebuilt `SimplexMesh` and `ShapeProblem` | `rel_K = 0.000e+00`, `rel_M = 0.000e+00`, `rel_W = 0.000e+00`, `err_S = 0.000e+00` |
| V1 | `test_v1_laplace_affine_and_constant_reproduction` | `stiffen=0` reproduces boundary affine field at all interior nodes to $\le 10^{-12}$; `stiffen=1` reproduces constants to $\le 10^{-12}$ | `err_affine_stiffen0 = 2.135e-15`, `err_const_stiffen1 = 2.696e-15` |
| V2 | `test_v2_morph_range_brackets_threshold` | `morph_range` endpoints satisfy $\min(\mathrm{volume\_ratio}) \ge 0.3$ at $0.98\times$ and $< 0.3$ at $1.05\times$ (when below `dp_cap`) | `cavity_length`: $[-12.300, +55.880]\,\mathrm{mm}$ ($\mathrm{vr}(0.98\times) = 0.3140, \mathrm{vr}(1.05\times) = 0.2650$ at $\Delta p_-$); `iris_gap`: $[-4.010, +3.824]\,\mathrm{mm}$ ($\mathrm{vr}(0.98\times) = 0.3140, \mathrm{vr}(1.05\times) = 0.2650$) |
| V3 | `test_v3_local_bisection_stiffening` | P8: after 2 local `bisect` rounds near iris 2 edge ($7\,536$ cells), `stiffen=1` lowers mean $\|\mathbf{D}\|_F$ on smallest $10\%$ cells and does not shrink `morph_range` | `mean_frob(stiffen=1) = 77.3717 < mean_frob(stiffen=0) = 116.1410` (`ratio = 0.6662`), `span1 = 8.140 mm >= span0 = 6.266 mm` |
| V4 | `test_v4_extension_independence` | P6: at $f_{\mathrm{hi}} = f_0 + \tfrac{1}{2}\mathrm{FWHM}$, `ds_direct` with Laplace extension vs linear ramp differs by $\le 0.05$ relative | $f_{\mathrm{hi}} = 9.21155\,\mathrm{GHz}$, $|\mathrm{d}S_{21}/\mathrm{d}L|_{\mathrm{lap}} = 2135.544\,\mathrm{m}^{-1}$, $|\mathrm{d}S_{21}/\mathrm{d}L|_{\mathrm{ramp}} = 2137.222\,\mathrm{m}^{-1}$, `rel_diff = 8.1730e-04` |
| G1 | `test_g1_direct_vs_adjoint_and_identities` | `ds_direct` vs `ds_adjoint` contraction, $\boldsymbol{\lambda}_q = \mathbf{U}_{:,q}/(i\omega)$, and translation identity $\sum_n \mathbf{G}_n \cdot \mathbf{t} = 0$ at $f_0 - \tfrac{1}{2}\mathrm{FWHM}, f_0, f_0 + \tfrac{1}{2}\mathrm{FWHM}$ ($\le 10^{-9}$) | `max_rel_adj = 3.497e-15`, `max_rel_lam = 3.103e-15`, `max_rel_tr = 1.242e-14` |
| G2 | `test_g2_direct_vs_morphed_finite_differences` | P1: central differences at $d = 10^{-3}h$ and $d/2$ give error ratio $\in [3.5, 4.5]$ and Richardson error $\le 10^{-6}$ on both parameters and on the bisected mesh of V3 | `cavity_length`: `err(d)=5.779e-05, err(d/2)=1.445e-05, ratio=4.0000, err_rich=8.359e-10`; `iris_gap`: `err(d)=4.745e-05, err(d/2)=1.186e-05, ratio=4.0000, err_rich=5.829e-10`; `bisected iris_gap`: `err(d)=3.515e-05, err(d/2)=8.787e-06, ratio=4.0000, err_rich=3.372e-10` |
| T0 | `test_t0_nominal_band_convergence` | Greedy tuning build converges in $\le 12$ expansions and matches full solve on the 81-point band at $\Delta\mathbf{p} = \mathbf{0}$ to $\le 10^{-8}$ | `converged = True`, `n_exp = 5`, `rank = 50`, `cond_max = 6.035e+03`, `err_dp0 = 2.094e-13` |
| T1 | `test_t1_resonance_tracking_and_structure` | P3, P4, P7 at $k \in \{-2, -1, +1, +2\}$: shift $\ge 0.8|k|\,\mathrm{FWHM}$, $\min\mathrm{vr} \ge 0.5$, `err_model` $\le 0.02$, `err_exact` $\le 0.1\,\mathrm{err\_model}$, unitarity & symmetry $\le 10^{-10}$ | $k=-2$: `shift=2.080 FWHM, err_model=3.2789e-03, err_exact=1.4593e-09`; $k=-1$: `shift=1.014 FWHM, err_model=4.3731e-04, err_exact=2.1922e-11`; $k=+1$: `shift=0.970 FWHM, err_model=4.8558e-04, err_exact=1.9945e-11`; $k=+2$: `shift=1.891 FWHM, err_model=4.0919e-03, err_exact=1.2129e-09`; `unit <= 2.776e-15`, `sym <= 1.433e-15` |
| T2 | `test_t2_s_taylor_control_failure` | P3 control: `s_taylor(order=1)` error $\ge \tfrac{1}{2}\cdot 4k^2/\sqrt{1+4k^2}$ and $\max|S_{21}| > 1$ at $|k|=2$ | $k=-2$: `err_t1=3.8806 (>=1.9403), max|S21|=4.1211, err_t2=15.5016`; $k=-1$: `err_t1=1.8587 (>=0.8944), max|S21|=2.3093, err_t2=3.5865`; $k=+1$: `err_t1=1.8755 (>=0.8944), max|S21|=2.3205, err_t2=3.6464`; $k=+2$: `err_t1=3.8928 (>=1.9403), max|S21|=4.1162, err_t2=15.4954` |
| T3 | `test_t3_matrix_truncation_order` | P2: $\log_2(\mathrm{err}(2\Delta p_{\mathrm{LW}})/\mathrm{err}(\Delta p_{\mathrm{LW}})) \in [2.5, 3.5]$ for both signs | `order_neg = 2.9065` (`4.373e-04 -> 3.279e-03`), `order_pos = 3.0750` (`4.856e-04 -> 4.092e-03`) |
| T4 | `test_t4_two_parameter_move` | Diagonal move $\Delta\mathbf{p} = (0.5\Delta p_{\mathrm{LW}}, 0.1h)$ has $\|\mathrm{shift}\| \le 2\,\mathrm{FWHM}$ and `err_diag` $\le 0.02$ | $\Delta\mathbf{p} = (0.234, 0.254)\,\mathrm{mm}$, `|shift| = 0.971 FWHM`, `err_diag = 5.6173e-04` |
| T5 | `test_t5_residual_error_indicator` | `residual(0)` $< 10^{-6}$ and `residual` grows monotonically from $k=0 \to 1 \to 2$ | `max_res(0) = 1.389e-07 < 1.0e-06 < max_res(1) = 5.778e-05 < max_res(2) = 4.739e-04` |
| T6 | `test_t6_basis_ablation` | P4: full-basis exact-matrix error $\le 0.1\times$ `("x0",)` exact-matrix error at $k=\pm 1$; `("x0", "xi")` Taylor error within factor $2$ of full basis | $k=-1$: `err_ex_full=2.192e-11 vs err_ex_x0=2.723e-03 (ratio=8.052e-09), ratio_tay=0.9992`; $k=+1$: `err_ex_full=1.995e-11 vs err_ex_x0=2.770e-03 (ratio=7.201e-09), ratio_tay=1.0007` |

### 6.2 Mutation audit (`studies/unstructured-shape-tuning/run_mutations.py`)

`run_mutations.py` monkeypatches the nine private helpers in `wakis.unstructured.shape` and `wakis.unstructured.tuning` at call time and runs the target tests in-process. All 9 mutations are killed:

| Mutation | Patched helper | Derived effect & predicted failure | Observed failure in `run_mutations.py` |
| --- | --- | --- | --- |
| MU1 | `shape._volume_derivative` | Returns zeros: drops the $\mathrm{d}V_T = V_T\operatorname{tr}(\mathbf{D})$ term in $\mathrm{d}K_e, \mathrm{d}M_e$, changing dilation derivatives from $(-\mathbf{K}, +\mathbf{M})$ to $(-4\mathbf{K}, -2\mathbf{M})$ (error $3\mathbf{K}$ and $3\mathbf{M}$): E2 and E3 fail by $\mathcal{O}(1)$ | `test_e2_element_first_derivative_vs_complex_step`: KILLED (`assert 1.0295848341871314 <= 1e-12`); `test_e3_derivative_identities`: KILLED (`assert 3.000000000000001 <= 1e-10`) |
| MU2 | `shape._gram_derivative` | Flips sign of $\mathrm{d}\Gamma_{ij}$: reverses the metric derivative term in $\mathrm{d}K_e, \mathrm{d}M_e$: E2 fails by $\mathcal{O}(1)$ | `test_e2_element_first_derivative_vs_complex_step`: KILLED (`assert 4.059169668374263 <= 1e-12`) |
| MU3 | `ShapeProblem._adjoint_field` | Returns $\boldsymbol{\lambda}_q^*$ instead of $\boldsymbol{\lambda}_q$: on the resonance flank where $\mathbf{U}$ has $\mathcal{O}(1)$ phase, $\boldsymbol{\lambda}_q^{*T}\mathbf{A}_i\mathbf{U}_e$ misses the complex phase of $\mathrm{d}S/\mathrm{d}p$: G1 fails by $\mathcal{O}(1)$ | `test_g1_direct_vs_adjoint_and_identities`: KILLED (`assert 1.9918895187485455 <= 1e-09`) |
| MU4 | `shape._extend_interior` | Returns Dirichlet boundary data with zeros at all interior nodes: interior nodes fail to follow the affine field: V1 fails by $\mathcal{O}(1)$ | `test_v1_laplace_affine_and_constant_reproduction`: KILLED (`assert 0.9877896356119604 <= 1e-12`) |
| MU5 | `shape._stiffness_weight` | Flips stiffening exponent sign ($\kappa_T = (\bar{V}/V_T)^{-\mathrm{stiffen}}$), softening small elements so they absorb more strain than under `stiffen=0`: V3 fails with $\|\mathbf{D}\|_F(\mathrm{stiffen}=1) > \|\mathbf{D}\|_F(\mathrm{stiffen}=0)$ | `test_v3_local_bisection_stiffening`: KILLED (`assert 149.75148921433922 < 116.14095275229194`) |
| MU6 | `tuning._pick_expansion` | Returns `argmin(residuals)` instead of `argmax(residuals)`: repeatedly re-selects the already converged midpoint frequency, so `converged` stays `False` after `max_expansions=12`: T0 fails | `test_t0_nominal_band_convergence`: KILLED (`assert False`) |
| MU7 | `tuning._second_order_terms` | Returns zero matrices: reduces the matrix Taylor expansion to first order with error $\mathcal{O}(|\Delta\mathbf{p}|^2) \sim Q(k/Q)^2 = k^2/Q$: T3 slope drops to $\approx 1.91 < 2.5$ and T1 error at $|k|=2$ rises to $0.0724 > 0.02$ | `test_t3_matrix_truncation_order`: KILLED (`assert 2.5 <= 1.9073679316901568`); `test_t1_resonance_tracking_and_structure`: KILLED (`assert 0.07242826925150911 <= 0.02`) |
| MU8 | `ShapeProblem.system_matrix` | Subtracts the port admittance term ($\mathbf{A} \to \mathbf{A}^*$ while keeping $+i\omega\mathbf{W}$ on the RHS): $\mathbf{U}' = -\mathbf{U}^*$, so $\mathbf{S}' = -\mathbf{S}^* - 2\mathbf{I}$ and $\mathbf{S}'^H\mathbf{S}' = 5\mathbf{I} + 4\operatorname{Re}\mathbf{S} \ne \mathbf{I}$: C2 unitarity and C1 fail by $\mathcal{O}(1)$ | `test_c2_unitarity_and_reciprocity`: KILLED (`assert 7.389359258180923 <= 1e-10`); `test_c1_empty_guide_phase_convention`: KILLED (`assert 2.004120077070998 <= 0.05`) |
| MU9 | `ShapeProblem.assemble_second_derivative` | Returns zero matrices when `vel_a is not vel_b`: off-diagonal mixed second derivative $\mathbf{K}_{12}, \mathbf{M}_{12}$ vanishes: E4 fails with relative error $1$ | `test_e4_mixed_second_derivative_vs_fd`: KILLED (`assert inf <= 0.01`) |

## 7. Study design and results schema

### 7.1 Study arms and schema

The full study (`studies/unstructured-shape-tuning/run_shape_tuning_study.py`, merged via `merge_results.py` into `results/shape_tuning_study.json` and plotted by `plot_shape_tuning.py`) runs six arms (`deriv`, `tuning`, `ablation`, `extension`, `qscan`, `cost`) and records pre-registered predictions `predictions.P1`–`predictions.P9` verbatim alongside computed verdicts in `verdicts.P1`–`verdicts.P9`:

1. **Arm `deriv` (`arms.deriv`)**: Evaluates `ds_direct`, `ds_adjoint`, and central finite differences at steps $d \in \{10^{-2}, 10^{-3}, 5\times 10^{-4}, 10^{-4}\}\,h$ plus Richardson extrapolations across the resonance for `refine` $\in \{1, 2, 3\}$ (`arms.deriv.levels[*].frequencies[*].parameters.{cavity_length,iris_gap}`), guarding any solve above $2 \times 10^4$ tetrahedra with `wakis.unstructured.estimate_memory(mesh, eigen=True)`. Also records the resonance derivative sweep (`arms.deriv.resonance_curve_refine1`), the step-size truncation/round-off V-curve (`arms.deriv.fd_step_scan_refine1`), and the mid-height nodal sensitivity map $|\mathbf{G}_{21,n}|$ (`arms.deriv.midheight_cut_refine1`).
2. **Arm `tuning` (`arms.tuning`)**: Sweeps `cavity_length` across $k \in \{\pm 0.25, \pm 0.5, \pm 1, \pm 2, \pm 3\}$ linewidths (`arms.tuning.k_sweep`), `iris_gap` across $80\%$ of its `morph_range` (`arms.tuning.gap_sweep`), and the two-parameter diagonal move (`arms.tuning.diagonal_move`), recording errors for the second-order matrix model (`err_order2`), first-order matrix model (`err_order1`), exact-matrix model (`err_exact`), and $S$-Taylor orders 1 and 2 (`err_s_taylor1`, `err_s_taylor2`), together with `residual_max`, `unitarity_err`, `symmetry_err`, `max_abs_s21`, least-squares log–log slopes (`arms.tuning.slopes`), transmission curves at $k \in \{-2, 0, +2\}$ (`arms.tuning.curves_s21`), and mid-height cut geometry and velocity fields (`arms.tuning.setup_cut`).
3. **Arm `ablation` (`arms.ablation`)**: Crosses basis choices `{("x0",), ("x0", "xi"), ("x0", "xi", "xij")}` against matrix modes `{"order1", "order2", "exact"}` (`arms.ablation.combinations`), recording `errors_by_k` and `fitted_order_pos` (`verdicts.P4`).
4. **Arm `extension` (`arms.extension`)**: Compares `ds_direct` under Laplace extension (`stiffen=0` and `stiffen=1`) against the analytic linear ramp $v_z = \operatorname{clip}((z - z_2)/(z_3 - z_2), 0, 1)$ across `refine` levels (`arms.extension.p6_extension_levels`, `verdicts.P6`) and records the local bisection stiffening metrics (`arms.extension.p8_bisected_stiffening`, `verdicts.P8`).
5. **Arm `qscan` (`arms.qscan`)**: Sweeps iris windows `window` $\in \{(2, 5), (2, 6), (2, 7), (1, 7)\}$ (`arms.qscan.windows`), recording loaded $Q = f_0 / \mathrm{FWHM}$, $\Delta p_{\mathrm{LW}}$, model errors at $|k| = 1, 2$, and the $Q^{-2}$ scaling ratios (`arms.qscan.scaling_summary`, `verdicts.P5`).
6. **Arm `cost` (`arms.cost`)**: Benchmarks 3 repeated timings of `build_tuning_model` (`arms.cost.model_build`), a full 81-point band re-solve (`arms.cost.full_band_resolve`), and 81-point slider moves with `matrix="taylor"` (`arms.cost.slider_move_taylor`) and `matrix="exact"` (`arms.cost.slider_move_exact`), reporting speedups and $2\,\mathrm{SE}$ resolution status in `arms.cost.ratios` (`verdicts.P9`).

### 7.2 Results

Running `python studies/unstructured-shape-tuning/merge_results.py --summary out_full/merged.json` prints the full-study verdicts `verdicts.P1`–`verdicts.P9` and per-arm metrics from `out_full/merged.json`. All nine pre-registered predictions are **confirmed**:

| ID | Pre-registered prediction | Verdict | Full-study measured values (`merged.json['verdicts']`) |
| --- | --- | --- | --- |
| P1 | Direct vs adjoint $\le 10^{-9}$; central-difference ratio $d/(d/2) \in [3.5, 4.5]$; Richardson relative error $\le 10^{-6}$ | `confirmed` | `max_rel_direct_vs_adjoint = 4.519864512217816e-15`, `fd_ratio_range = [3.999651014241889, 4.0000628451318105]`, `max_richardson_rel_error = 3.4089022005559294e-09` |
| P2 | $\log_2(\mathrm{err}(2\Delta p_{\mathrm{LW}})/\mathrm{err}(\Delta p_{\mathrm{LW}})) \in [2.5, 3.5]$ for `order2` and $\in [1.5, 2.5]$ for `order1`; exact-matrix full-basis slope reported | `confirmed` | `log2_ratio_order2_pos = 3.0749979731118553`, `log2_ratio_order2_neg = 2.9064771418290998`, `log2_ratio_order1_pos = 2.064052513879766`, `log2_ratio_order1_neg = 1.9073679316786574`, `exact_slope_pos = 4.399719990884129` |
| P3 | Model error $\le 0.02$ at $|k| \in \{1, 2\}$; $S$-Taylor 1 error $\ge \tfrac{1}{2}\cdot 4k^2/\sqrt{1+4k^2}$ and $\max|S_{21}| > 1$ at $|k|=2$ | `confirmed` | `max_model_err_abs_k_1_2 = 0.004091924304614931`, `s_taylor1_exceeds_half_one_pole = True`, `max_abs_s21_taylor1_at_k2 = 4.1211408138684105` |
| P4 | Exact-matrix error $\le 0.1\times$ `order2` error at $|k|=1$; `("x0", "xi")` within factor $2$ of full basis for `order2`; `("x0",)` exact-matrix error $\ge 10\times$ worse than full basis and $\mathcal{O}(|\Delta p|^2)$ | `confirmed` | `max_exact_over_order2_at_k1 = 5.016269395013317e-08`, `max_x0_xi_over_full_order2_at_k1 = 1.00067741834595`, `min_x0_over_full_exact_at_k1 = 124114451.70654008`, `x0_exact_slope_pos = 2.004852433849192` |
| P5 | Fixed-linewidth `order2` error scales as $Q^{-2}$ across iris windows within a factor of $3$ between widest and narrowest windows | `confirmed` | `scaling_factor_k1 = 2.3098103935590677`, `scaling_factor_k2 = 2.7091306827676815`, `slope_err_k1_vs_q = -2.2434876651432334`, `slope_err_k2_vs_q = -2.290664254262645` |
| P6 | Laplace interior extension vs analytic linear ramp differs by $\le 0.05$ relative at `refine=1` and decreases at `refine=2` | `confirmed` | `refine1_rel_diff = 0.0008171925510410542`, `refine2_rel_diff = 0.00037131693762642426` |
| P7 | Tuned $\mathbf{S}$ is unitary and symmetric to $\le 10^{-10}$ for every $\Delta\mathbf{p}$ | `confirmed` | `max_unitarity_err = 3.108638136510672e-15`, `max_symmetry_err = 1.926964694222131e-15` |
| P8 | On locally bisected mesh, `stiffen=1` lowers mean $\|\mathbf{D}\|_F$ on smallest $10\%$ cells vs `stiffen=0` without shrinking `morph_range` | `confirmed` | `frob_ratio_stiffen1_over_0 = 0.6661875664642702`, `span_stiffen1_m = 0.008139646660444573`, `span_stiffen0_m = 0.006266127028127368` |
| P9 | Online slider move (`matrix="taylor"`) is faster than a full-band re-solve (`RESOLVED` beyond $2\,\mathrm{SE}$ over 3 repeats) | `confirmed` | `build_over_full_band = 0.23131182935132394`, `full_band_over_slider_taylor = 497.6204326388925`, `ms_per_band_move_taylor = 9.023334666655577` |

Detailed arm-by-arm full-study findings printed by `merge_results.py --summary out_full/merged.json`:

* **Shape derivatives across mesh levels (`arms.deriv`, `verdicts.P1`)**:
  - At `refine=1` ($7\,260$ cells, $3\,197$ free edges, $h = 2.54\,\mathrm{mm}$, $f_0 = 9.16793\,\mathrm{GHz}$, $\mathrm{FWHM} = 87.1258\,\mathrm{MHz}$, $Q = 105.23$, $\mathrm{d}f_0/\mathrm{d}L = -185.917\,\mathrm{GHz/m}$, $\Delta p_{\mathrm{LW}} = 0.4686\,\mathrm{mm}$), `ds_direct` and `ds_adjoint` agree across all 5 band frequencies to `max_rel_adj = 4.520e-15`, the central-difference truncation ratio between $d = 10^{-3}h$ and $d = 5\times 10^{-4}h$ spans `[3.99965, 4.00006]`, and Richardson extrapolation agrees with `ds_direct` to `max_rich_err = 3.409e-09`.
  - At `refine=2` ($42\,240$ cells, $28\,540$ free edges, $h = 1.27\,\mathrm{mm}$, $f_0 = 9.09670\,\mathrm{GHz}$, $\mathrm{FWHM} = 105.7089\,\mathrm{MHz}$, $Q = 86.05$, $\mathrm{d}f_0/\mathrm{d}L = -173.194\,\mathrm{GHz/m}$, $\Delta p_{\mathrm{LW}} = 0.6104\,\mathrm{mm}$), direct and adjoint derivatives agree to `max_rel_adj = 2.573e-14`, central-difference ratios span `[3.99964, 4.00006]`, and the maximum Richardson relative error drops to `1.205e-10`. Level `refine=3` ($126\,324$ cells) is skipped by the `estimate_memory` preflight guard (`9.910 GB > budget=2.000 GB`).
  - In the 10-step scan `fd_step_scan_refine1` at $f_{\mathrm{hi}} = 9.21150\,\mathrm{GHz}$ ($d/h \in [10^{-7}, 10^{-1}]$), the fitted truncation slope over $d/h \in [5\times 10^{-4}, 10^{-1}]$ is `1.9789 +/- 0.0111`; the relative central-difference error reaches a minimum of `3.162e-09` for `cavity_length` (at $d/h = 10^{-6}$) and `4.630e-09` for `iris_gap` (at $d/h = 10^{-5}$) before subtractive round-off increases the error at $d/h = 10^{-7}$ to `6.669e-08` and `7.877e-08`.
* **Resonance tracking and asymptotic error scaling (`arms.tuning`, `verdicts.P2`, `verdicts.P3`, `verdicts.P7`)**:
  - Greedy subspace construction converges in `n_expansions = 5` frequencies with reduced dimension `rank = 50`, maximum reduced condition number `cond_max = 6.035e+03`, nominal band error `err_dp0 = 2.688e-13`, and nominal residual `residual_dp0_max = 1.389e-07`.
  - Across $k \in \{-3, -2, -1, -0.5, -0.25, +0.25, +0.5, +1, +2, +3\}$ linewidths ($\Delta p = k\,\Delta p_{\mathrm{LW}}$ from $-1.4059\,\mathrm{mm}$ to $+1.4059\,\mathrm{mm}$, shifting $f_0$ by $+3.197\,\mathrm{FWHM}$ to $-2.773\,\mathrm{FWHM}$ with $\min_T V_T(\Delta p)/V_T(0) \ge 0.9200$), the second-order matrix model error `err_order2` is `7.1184e-06` ($k=-0.25$), `7.3144e-06` ($k=+0.25$), `5.6186e-05` ($k=-0.5$), `5.9300e-05` ($k=+0.5$), `4.3731e-04` ($k=-1$), `4.8558e-04` ($k=+1$), `3.2789e-03` ($k=-2$), `4.0919e-03` ($k=+2$), `1.0447e-02` ($k=-3$), and `1.4490e-02` ($k=+3$). Least-squares log–log slopes over $|k| \in [0.25, 2.0]$ are `3.0417 +/- 0.0090` (`order2_pos`) and `2.9503 +/- 0.0120` (`order2_neg`) vs `2.0392 +/- 0.0071` (`order1_pos`) and `1.9506 +/- 0.0118` (`order1_neg`).
  - By contrast, the direct Taylor series of $\mathbf{S}$ (`s_taylor`) fails as soon as the resonance shifts by a fraction of a linewidth: at $|k|=1$, `err_s_taylor1` is `1.8587` ($k=-1$) and `1.8755` ($k=+1$) with $\max|S_{21}| = 2.3093$ and $2.3205$; at $|k|=2$, `err_s_taylor1` reaches `3.8806` ($k=-2$) and `3.8928` ($k=+2$) with $\max|S_{21}| = 4.1211$ and $4.1162$ (`err_s_taylor2 = 15.5016` and `15.4954`).
  - On the two-parameter diagonal move $\Delta\mathbf{p} = (0.234, 0.254)\,\mathrm{mm}$ (`shift_FWHM = 0.971`), the second-order model error is `err_order2 = 5.6173e-04` (`residual_max = 2.750e-04`). Across all moves, unitarity and reciprocity hold to `max_unitarity_err = 3.109e-15` and `max_symmetry_err = 1.927e-15` (`verdicts.P7`).
* **Basis and matrix-order ablation (`arms.ablation`, `verdicts.P4`)**:
  - With the full basis `x0+xi+xij` (`rank = 50`), replacing the second-order matrix Taylor expansion by exact morphed matrices reduces the error at $k = \pm 1$ from `4.3731e-04` / `4.8558e-04` to `2.1937e-11` / `1.9890e-11` (`max_exact_over_order2_at_k1 = 5.016e-08`), with fitted log–log slope `5.7622 +/- 0.0971` over $k \in [0.5, 2.0]$ (matching the $\mathcal{O}(|\Delta p|^{2m+2}) = \mathcal{O}(|\Delta p|^6)$ Galerkin superconvergence rate).
  - Dropping second-derivative snapshots (`x0+xi`, `rank = 28`) gives exact-matrix slope `3.9662 +/- 0.0108` ($\mathcal{O}(|\Delta p|^4)$ for $m=1$), while leaving the second-order matrix-Taylor error unchanged to four digits (`4.3697e-04` at $k=-1$, `4.8591e-04` at $k=+1$, ratio `1.0007`), confirming that third-order matrix truncation dominates subspace error.
  - Keeping only nominal snapshots (`x0`, `rank = 10`) with exact matrices gives error `2.7226e-03` ($k=-1$) and `2.7697e-03` ($k=+1$)—`1.241e+08` times larger than the full basis—with slope `2.0049 +/- 0.0010`, confirming that morphed Whitney elements convect the cavity mode to first order so that an $\mathbf{x}_0$-only basis already achieves $\mathcal{O}(|\Delta p|^2)$ tracking.
* **Quality-factor scaling (`arms.qscan`, `verdicts.P5`)**:
  - Across iris windows `[2, 5]` ($f_0 = 9.54419\,\mathrm{GHz}$, $\mathrm{FWHM} = 13.1453\,\mathrm{MHz}$, $Q = 726.05$, $\Delta p_{\mathrm{LW}} = 57.68\,\mu\mathrm{m}$, `err_k1 = 8.8990e-06`, `err_k2 = 7.1538e-05`), `[2, 6]` ($Q = 105.23$, $\Delta p_{\mathrm{LW}} = 468.63\,\mu\mathrm{m}$, `err_k1 = 4.8558e-04`, `err_k2 = 4.0919e-03`), and `[2, 7]` ($f_0 = 8.70654\,\mathrm{GHz}$, $\mathrm{FWHM} = 311.3697\,\mathrm{MHz}$, $Q = 27.96$, $\Delta p_{\mathrm{LW}} = 2356.10\,\mu\mathrm{m}$, `err_k1 = 1.3859e-02`, `err_k2 = 1.3067e-01`; window `[1, 7]` is skipped because its lower half-power point lies outside the frequency window), $Q$ changes by `q_ratio = 25.9657` (`q_ratio_sq = 674.218`) while the fixed-linewidth error changes by `1557.32` at $|k|=1$ (`scaling_factor_k1 = 2.3098`, log–log slope `-2.2435 +/- 0.1262` vs $Q$) and `1826.55` at $|k|=2$ (`scaling_factor_k2 = 2.7091`, slope `-2.2907 +/- 0.1428` vs $Q$).
* **Interior velocity extension and inverse-volume stiffening (`arms.extension`, `verdicts.P6`, `verdicts.P8`)**:
  - Comparing `ds_direct` with `stiffen=1` Laplace extension against the analytic linear ramp gives `rel_stiffen1_vs_ramp = 8.1719e-04` at `refine=1` ($h = 2.54\,\mathrm{mm}$; `rel_stiffen0_vs_ramp = 7.9695e-04`, `rel_stiffen1_vs_0 = 2.0350e-05`) and decreases by more than $2\times$ at `refine=2` ($h = 1.27\,\mathrm{mm}$) to `rel_stiffen1_vs_ramp = 3.7132e-04` (`rel_stiffen0_vs_ramp = 3.5239e-04`, `rel_stiffen1_vs_0 = 1.8928e-05`).
  - On the locally bisected mesh around the iris-2 edge (`n_cells = 7536`, smallest $10\%$ = `753` cells), `stiffen=1` reduces the mean velocity-gradient Frobenius norm $\|\mathbf{D}\|_F$ from `116.1410` (`stiffen=0`) to `77.3717` (`ratio = 0.6662`) while expanding the valid `morph_range` span from `6.2661 mm` to `8.1396 mm`.
* **Offline build and online slider cost (`arms.cost`, `verdicts.P9`)**:
  - On `refine=1` ($7\,260$ cells, $3\,197$ free edges, $81$ band frequencies, $n_{\mathrm{exp}} = 5$ LU factorizations, $60$ back-substitutions, reduced rank $r = 50$), building the tuning model takes `1.0386 +/- 0.0079 s` vs `4.4902 +/- 0.0103 s` for a single 81-frequency full-band solve (`build_over_full_band = 0.2313`, `RESOLVED`). An online 81-frequency slider evaluation takes `9.0233 +/- 0.1060 ms` with `matrix="taylor"` (`full_band_over_slider_taylor = 497.62`, `RESOLVED`) and `22.0257 +/- 0.0970 ms` with `matrix="exact"` (`full_band_over_slider_exact = 203.86`).

![H-plane iris-coupled waveguide cavity filter setup, mesh, and Laplace velocity fields](../img/unstructured_shape_tuning_setup.png)

![Resonance tracking across two linewidths and log-log model error scaling](../img/unstructured_shape_tuning_tracking.png)

![Direct, adjoint, and Richardson shape derivatives, FD step V-curve, and nodal gradient map](../img/unstructured_shape_tuning_derivative.png)

## 8. Limits & failure modes

1. **Lossless, non-dispersive media only**: `ShapeProblem` supports only real, scalar, cellwise-constant $\varepsilon_r, \mu_r$ with $\sigma = 0$; conductive materials ($\sigma \ne 0$), `DispersiveMaterial` poles, complex permittivities, and lossy outer boundaries (`bc="abc"`) raise `NotImplementedError`.
2. **Rigid waveguide ports**: Every design velocity field must move port faces only by a rigid translation along the port normal (`ShapeProblem.check_velocity` raises `ValueError` otherwise). Shape perturbations that alter a port's cross-sectional dimensions, cutoff wavenumber $k_{c,q}$, modal profile $\boldsymbol{\phi}_q$, or reference plane de-embedding require differentiating the 2D port eigenproblem and are not implemented.
3. **Axis-aligned planar moving faces without a live CAD kernel**: Parameter masks in `iris_cavity_filter` are defined by coordinate predicates on planar axis-aligned faces (`x = const`, `y = const`, `z = const`). Curved moving boundaries and live OpenCASCADE BREP surface derivatives are out of scope.
4. **Fixed mesh connectivity and no topology changes**: Mesh morphing $\mathbf{X}(\Delta\mathbf{p}) = \mathbf{X}_0 + \sum_i \Delta p_i\,\mathbf{V}_i$ preserves the initial vertex-cell connectivity. Topological changes (appearing/disappearing slots, merging irises) cannot be represented.
5. **Valid only inside `morph_range` and local around $\Delta\mathbf{p} = \mathbf{0}$**: Large displacements eventually compress or invert tetrahedra ($V_T(\Delta\mathbf{p})/V_T(0) \le 0$). Even inside `morph_range`, the second-order matrix Taylor expansion has truncation error $\mathcal{O}(|\Delta\mathbf{p}|^3) \propto |k|^3 / Q^2$ (reaching `1.449e-02` at $k = +3$ on the nominal $Q = 105.23$ cavity and `1.307e-01 > 0.02` at $k = +2$ on the wide low-$Q$ window `[2, 7]` with $Q = 27.96$); users should monitor `TuningModel.residual(dp)` and confirm final designs with a full solve (`ShapeProblem.s_matrix`).
6. **Derivatives are exact with respect to the discrete morphed problem**: `ds_direct` and `ds_adjoint` differentiate the discrete Whitney system on the morphed mesh $\mathbf{X}(\Delta\mathbf{p})$. Because shearing or stretching tetrahedra also alters their spatial discretisation error, the discrete derivative differs from the continuum shape derivative by $\mathcal{O}(h^2)$ (`verdicts.P6`: `8.1719e-04` relative difference between Laplace and linear-ramp interior extensions at `refine=1`, dropping to `3.7132e-04` at `refine=2`).
7. **Unitarity and reciprocity do not certify accuracy**: As proved by the Cayley identity in Section 1.3, any real-basis Galerkin projection of $(\mathbf{K}, \mathbf{M}_1, \mathbf{W})$ produces a unitary and symmetric $S$-matrix to machine precision ($\le 10^{-14}$) even when the basis or matrix Taylor expansion is completely inaccurate. Always use `TuningModel.residual(dp)` rather than $\|\mathbf{S}^H\mathbf{S} - \mathbf{I}\|$ as an error indicator.
8. **Single-mode port boundary condition**: Only the fundamental $\mathrm{TE}_{10}$ port mode is absorbed at each port plane; higher-order evanescent modes see the natural PMC boundary on the port face. Ports must therefore be placed several evanescent decay lengths away from iris discontinuities.
9. **Mode crossings, splitting, and poles leaving the band**: The tuning model and `resonance` tracker are validated on an isolated fundamental resonance staying inside the frequency band; degenerate mode splitting, avoided crossings, or resonances shifted outside `freqs_hz` are not covered.
10. **Quadratic parameter scaling and cubic reduced-solve scaling**: A second-order Taylor model with $n_{\mathrm{par}}$ geometric parameters assembles and stores $1 + n_{\mathrm{par}} + n_{\mathrm{par}}(n_{\mathrm{par}}+1)/2 = \mathcal{O}(n_{\mathrm{par}}^2)$ sparse matrices and basis derivative blocks, and each online frequency evaluation solves a dense $r \times r$ complex system in $\mathcal{O}(r^3)$ operations, which is intended for $n_{\mathrm{par}} \lesssim 10$ tuning sliders rather than high-dimensional topology optimization (use `ds_adjoint` for many parameters).
11. **Superlinear 3D sparse direct LU fill-in**: Full-space factorizations use `scipy.sparse.linalg.splu` (`SuperLU`), whose memory grows superlinearly as $\sim 20\,n_{\mathrm{tets}}^{1.7}$ bytes (`wakis.unstructured.estimate.estimate_memory`).
12. **Lowest-order Whitney elements only**: The element matrices and derivatives are implemented for first-order Nédélec edge elements ($p = 1$), with no higher-order curl-conforming basis functions and no near-to-far-field radiation operators.
13. **Whitney Hodge only (Voronoi Hodge not differentiated)**: The circumcentric Voronoi dual measures used in explicit time stepping are not smooth functions of vertex positions on cospherical/Kuhn meshes and require Delaunay meshes; all shape derivatives and tuning models in `wakis.unstructured.shape` and `wakis.unstructured.tuning` apply exclusively to the consistent Whitney Hodge.

## 9. References

- J.-C. Nédélec, "Mixed finite elements in $\mathbb{R}^3$", *Numer. Math.* **35**, 315–341 (1980), [doi:10.1007/BF01396415](https://doi.org/10.1007/BF01396415).
- A. Bossavit, "Whitney forms: a class of finite elements for three-dimensional computations in electromagnetism", *IEE Proc. A* **135**(8), 493–500 (1988).
- M. Clemens and T. Weiland, "Discrete electromagnetism with the finite integration technique", *Prog. Electromagn. Res. (PIER)* **32**, 65–87 (2001).
- K. Kurokawa, "Power waves and the scattering matrix", *IEEE Trans. Microwave Theory Tech.* **13**(2), 194–202 (1965), [doi:10.1109/TMTT.1965.1125964](https://doi.org/10.1109/TMTT.1965.1125964).
- J. C. Slater, "Microwave electronics", *Rev. Mod. Phys.* **18**(4), 441–512 (1946), [doi:10.1103/RevModPhys.18.441](https://doi.org/10.1103/RevModPhys.18.441).
- J. Sokołowski and J.-P. Zolésio, *Introduction to Shape Optimization: Shape Sensitivity Analysis*, Springer (1992).
- M. C. Delfour and J.-P. Zolésio, *Shapes and Geometries: Metrics, Analysis, Differential Calculus, and Optimization*, 2nd ed., SIAM (2011).
- W. Squire and G. Trapp, "Using complex variables to estimate derivatives of real functions", *SIAM Rev.* **40**(1), 110–112 (1998), [doi:10.1137/S003614459631241X](https://doi.org/10.1137/S003614459631241X).
- J. R. R. A. Martins, P. Sturdza and J. J. Alonso, "The complex-step derivative approximation", *ACM Trans. Math. Softw.* **29**(3), 245–262 (2003), [doi:10.1145/838250.838251](https://doi.org/10.1145/838250.838251).
- K. Stein, T. Tezduyar and R. Benney, "Mesh moving techniques for fluid-structure interactions with large displacements", *J. Appl. Mech.* **70**(1), 58–63 (2003), [doi:10.1115/1.1530635](https://doi.org/10.1115/1.1530635).
- H. Jasak and Ž. Tuković, "Automatic mesh motion for the unstructured finite volume method", *Trans. FAMENA* **30**(2), 1–20 (2006).
- V. de la Rubia, U. Razafison and Y. Maday, "Reliable fast frequency sweep for microwave devices via the reduced-basis method", *IEEE Trans. Microwave Theory Tech.* **57**(12), 2923–2937 (2009).
- M. W. Hess and P. Benner, "Fast evaluation of time-harmonic Maxwell's equations using the reduced basis method", *IEEE Trans. Microwave Theory Tech.* **61**(6), 2265–2274 (2013).
- D. S. Weile, E. Michielssen, E. Grimme and K. Gallivan, "A method for generating rational interpolant reduced order models of two-parameter linear systems", *Appl. Math. Lett.* **12**(5), 93–102 (1999).
- V. Akçelik, K. Ko, L.-Q. Lee, Z. Li, C.-K. Ng and L. Xiao, "Shape determination for deformed electromagnetic cavities", *J. Comput. Phys.* **227**(3), 1722–1738 (2008).
- P. Monk, *Finite Element Methods for Maxwell's Equations*, Oxford University Press (2003).
