# 📚 Physics guide

This section provides the theoretical foundations behind Wakis, offering a clear and concise explanation of the physics principles and numerical methods that power the simulation engine.

We begin by revisiting Maxwell’s equations in their integral form and explaining how they are discretized using the Finite Integration Technique (FIT) on a structured Cartesian grid. The formulation naturally leads to Maxwell Grid Equations (MGEs), which are solved in time using a leapfrog scheme. The fields and material properties are represented on a Yee-type staggered lattice, and anisotropic or spatially varying materials are handled via sparse metric tensors.

Boundary conditions (PEC, PMC, periodic, Mur ABC, PML, and CPML) are discussed along with the treatment of sources and initial conditions. We also describe geometry import and staggered material sampling for embedded CAD models.

Finally, we cover the implementation aspects, including GPU acceleration with CuPy and parallelization with mpi4py, enabling high-resolution 3D simulations across multiple devices.

```{contents}
:depth: 3
```

## 1. Introduction

### 🎯 Motivation

In modern accelerators, precise knowledge of beam-coupling impedance and wakefields is essential to ensure beam quality, mitigate heating, and optimize component design. Analytical methods, while powerful, often fall short for realistic 3D geometries — this is where full electromagnetic solvers like Wakis become indispensable.

### 📖 Background

The evaluation of **beam-coupling impedance** and **wakefields** is fundamental to the design and operation of particle accelerators. As charged particle bunches traverse beamline components, they interact with material boundaries and geometric discontinuities, generating electromagnetic fields collectively known as **wakefields**.

These wakefields can:
- Degrade beam quality and cause **coherent instabilities**
- Induce **energy spread** and **emittance growth**
- Lead to **beam-induced heating** and **power loss** in accelerator components

In the **frequency domain**, the response of a structure to the passing beam is quantified by its **beam-coupling impedance** — a complex-valued function that encapsulates how each device stores and dissipates electromagnetic energy. The inverse Fourier transform of this impedance yields the **wake function**, describing the time-domain interaction between successive charged particles.

Accurate computation of the impedance and wake function is essential for:
- Predicting **collective beam dynamics**, such as instabilities and bunch deformation
- Estimating **power deposition** and guiding the **mechanical design** of beamline components

```{seealso}
* **🎯 Beam dynamic simulations**

To simulate collective beam dynamics and stability using impedance models, you can use the CERN-developed Python package [**Xsuite**](https://github.com/xsuite/xsuite), an open-source macroparticle tracking simulation code suite.
```

```{seealso}
* **💡 Beam Induced Heating**

The **dissipated power** due to beam-induced heating can be estimated using [BIHC](https://github.com/ImpedanCEI/BIHC), a tool within the Wakis ecosystem. It takes as input the impedance profile of a device and the beam spectrum, returning power loss predictions that are critical for **vacuum design**, **cooling**, and **material compliance**.
```



#### Analytical vs Numerical Approaches


Analytical methods offer elegant and accurate solutions for the beam-coupling impedance of **simplified geometries**. These are invaluable for physical insight and quick estimates in idealized cases such as:

- **Resistive wall pipes**
  Analytical expressions exist for round and elliptical beam pipes, characterizing impedance due to finite wall conductivity [Yokoya, 1993](https://cds.cern.ch/record/248630), [Migliorati et al., 2019](https://cds.cern.ch/record/2705426).

- **RF cavities**
  Resonant mode impedance and wake contributions can be calculated using modal expansion or equivalent circuits [Hofmann & Zotter, 1990](https://cds.cern.ch/record/196446), [Jensen, 2014](https://cds.cern.ch/record/1982429).

- **Tapers and step transitions**
  Important for matching sections and bellows, these can be described with slowly varying cross-section approximations [Yokoya, 1990](https://cds.cern.ch/record/210347), [Stupakov, 2007](https://link.aps.org/doi/10.1103/PhysRevSTAB.10.094401), [Palumbo et al., 1994](https://arxiv.org/abs/physics/0309023).


However, real-world accelerator components like:
- Beam Position Monitors (BPMs)
- Injection kickers
- RF-shielded bellows
- Complex collimators or cavities

...often have **no analytical solution**. These must be addressed through **full 3D numerical simulations** of Maxwell’s equations [Maxwell, 1865](https://royalsocietypublishing.org/doi/10.1098/rstl.1865.0008), using finite differences, finite elements, or finite integration.

```{tip}
* **🧑‍🏫 Why Use Time-Domain Solvers?**

Wakis employs a **time-domain approach** using the Finite Integration Technique (FIT), which offers key benefits:
- **Broadband response** in a single simulation
- Natural support for transient excitation (e.g., Gaussian bunch)
- Efficient use of explicit solvers with GPU and MPI support

This makes Wakis well-suited for impedance characterization across a **wide frequency range**, complementing frequency-domain solvers.

For a broader overview of impedance modeling, see [Metral et al., 2020](https://cds.cern.ch/record/2743945).
```


## 3. Electromagnetic Formulation

### ⚡🧲 Maxwell's Equations (Integral Form)

Wakis numerically solves Maxwell's equations in their **integral form**, which is fundamental to the Finite Integration Technique (FIT). This approach preserves the physical laws in their conservative form and naturally fits the discretization on structured grids.

The time-domain integral form of Maxwell's equations is:

```math
\begin{align}
\oint_{\partial A} \mathbf{E}\cdot \mathrm{d}\mathbf{s} &= -\iint_{A}\frac{\partial \mathbf{B}}{\partial t}\cdot \mathrm{d}\mathbf{A} \tag{1a}\\[6pt]
\oint_{\partial A} \mathbf{H}\cdot \mathrm{d}\mathbf{s} &= \iint_{A}\left(\frac{\partial \mathbf{D}}{\partial t} + \mathbf{J}\right)\cdot \mathrm{d}\mathbf{A} \tag{1b}\\[6pt]
\iint_{\partial V} \mathbf{B}\cdot \mathrm{d}\mathbf{A} &= 0 \tag{1c}\\[6pt]
\iint_{\partial V} \mathbf{D}\cdot \mathrm{d}\mathbf{A} &= \iiint_{V}\rho\, \mathrm{d}V \tag{1d}\\[6pt]
\mathbf{D} = \varepsilon \mathbf{E},\quad
\mathbf{B} &= \mu \mathbf{H},\quad
\mathbf{J} = \sigma \mathbf{E} + \rho\mathbf{v} \tag{1e}
\end{align}
```

These laws describe:

- The evolution of electric $`\mathbf{E}`$ and magnetic $`\mathbf{H}`$ fields over time via their circulation around surfaces (Eqs. 1a–1b) and fluxes (magnetic flux density $`\mathbf{B}`$, electric displacement field $`\mathbf{D}`$)
- The coupling to sources through current density $`\mathbf{J}`$ and charge density $`\rho`$ (Eqs. 1b, 1d),
- The absence of magnetic monopoles (Eq. 1c),
- And the constitutive relations of the materials (Eq. 1e), which relate the physical fields to the medium’s electromagnetic properties: permittivity $`\varepsilon`$, permeability $`\mu`$, and conductivity $`\sigma`$, with $`\mathbf{v}`$ denoting the velocity of moving charges.

In these equations, $`\varepsilon`$, $`\mu`$, $`\sigma`$ can be considered tensors and frequency independent. To account for frequency or time dependency, the multiplication should be exchanged for a convolution $`\ast`$.

### 🧱 Discretization with the Finite Integration Technique (FIT)

Wakis discretizes the integral form of Maxwell's equations using the **Finite Integration Technique (FIT)** on a structured three-dimensional Cartesian grid.

$$
N_\text{comp} = N_xN_yN_z, \qquad
N_\text{phys} = (N_x-1)(N_y-1)(N_z-1)
$$

Here $N_x$, $N_y$, and $N_z$ count stored primal nodes and computational
cells; the final computational cell on each axis has zero primal extent. Mesh
refinement and HDF5 loading preserve this convention: an axis array of length
$N_x$ defines $N_x$ computational cells and $N_x-1$ physical intervals.
MPI partitions the global primal nodes along $z$ and adds neighboring nodes
for ghost exchange at internal interfaces. The beam origin remains the global
low boundary, as in a serial simulation.

This approach maps:
- Line integrals → to grid **edges**
- Surface integrals → to grid **faces**
- Volume integrals → to grid **cells**


The resulting discretization yields the **Maxwell Grid Equations (MGE)**, which evolve the fields on a **staggered Yee-like lattice**. Specifically:
- $`\vec{E}`$ and $`\vec{H}`$ components are stored on **edges**
- $`\vec{D}`$ and $`\vec{B}`$ components are defined on **faces**
- Scalar quantities such as charge density reside at **cell centers**

This structure ensures that discrete curl, divergence, and gradient operators obey their continuous counterparts' conservation properties, which is critical for numerical stability and accuracy. By adopting the **Yee staggered grid** formulation and initially charge-free conditions, the divergence equations (1c–1d) are **satisfied implicitly** by construction.


#### Maxwell Grid Equations (MGE)

Following the FIT numerical method, the continuous Maxwell equations are converted into discrete update rules for the electric and magnetic fields:

```math
\begin{align}
\mathbf{C}\mathbf{D}_s \, \mathbf{e} &= -\mathbf{D}_A \, \frac{\partial (\mathbf{M}_{\mu} \mathbf{h})}{\partial t}  \tag{2a} \\[6pt]
\widetilde{\mathbf{C}}\widetilde{\mathbf{D}}_s \, \mathbf{h} &= \widetilde{\mathbf{D}}_A \left( \frac{\partial (\mathbf{M}_{\varepsilon} \mathbf{e})}{\partial t} + \mathbf{M}_{\sigma} \mathbf{e} + \mathbf{j}_{\text{src}} \right)  \tag{2b} \\[6pt]
\end{align}
```

Where:
- $`\mathbf{C}`$ is the discrete **curl matrix**
- $`\mathbf{C}^T`$ is its transpose (used for magnetic curl)
- $`\mathbf{D}_s`$, $`\widetilde{\mathbf{D}}_s`$, $`\mathbf{D}_A`$, and $`\widetilde{\mathbf{D}}_A`$ are diagonal matrices representing cell edge lengths and face areas in the primal and dual~($`\sim`$) grids.
- The electromagnetic fields $`\mathbf{e}, \mathbf{h}, \mathbf{j}`$ are stored in memory as **1D vectors** of length $`\{3N_\text{cells}\}`$ stored in **lexicographic order**, encapsulated in the `Field` class.


The numerical method is implemented in `SolverFIT3D` class. The curl matrices are $`\{3N_{cells}\times3N_{cells}\}`$  sparse matrices with bands of +1 and -1. They are implemented efficiently in Wakis using `scipy.sparse` CSR format. The diagonal matrices also benefit from the `scipy.sparse.diags` object for optimized storage.

The electromagnetic fields are stored in a `numpy`-based `Field` object in Wakis:
- Supports `.toarray()` and `.fromarray()` for optimized modification during the time-stepping
- `.from_matrix()`, `.to_matrix()` to go from 1d to 3d matrix,automatically reshaped to the simulation grid dimensions.
- Interoperates with CuPy and MPI through magic methods and flags.
- `.inspect()` and other handy plotting methods
- Custom magic methods for multiplication, addition, division: `__div__`, `__add__`, `__mul__`
- `__getitem__`, `__setitem__` Getters and setters to access the 3D coordinates on-the-fly: apply intial conditions, sources, save states...

```{tip}
Thank's to the `Field` class, fields are stored in memory-continuous arrays for optimized performance, but can be accessed as a 3D matrix.
```

Some examples on how to access and operate `Field`s:
```python
# modify field slice in z-direction
solver.E[100, 20:30, :, 'z'] = 0.

# access cell value of the 123456th cell in lexico-graphic order
solver.H[123456]

# sum or multiply two field objects, keeping the Field
E_tot = solver_1.E + solver_2.E

# Calculate the energy (T_00)
T_00 = 0.5*(solver.E.get_abs()**2 + solver.H.get_abs()**2)

# Inspect the 3 components of the field in one line
solver.J.inspect()
```

`get_abs()` averages each component to the cell centres $(x_{i+1/2}, y_{j+1/2}, z_{k+1/2})$ before taking the norm, so `E` and `H` in `T_00` refer to the same points. The centres are midpoints of the primal nodes, so the average of the two neighbouring samples is exact for linear fields and second order for smooth fields, also on non-uniform grids. An index-wise norm would combine components from different edges (E, J) or faces (H), an $O(h)$ error.


This formulation enables stable, explicit time stepping and modular extensions to lossy media, materials, and sources.

#### Material tensors and grid information

Wakis distinguishes between **primal** and **dual** grid geometries as part of its Finite Integration Technique (FIT) formulation. The grid operations are implemented in Wakis' `GridFIT3D` class. Each quantity is mapped to a geometric entity and stored as a sparse diagonal matrix to enable fast, memory-efficient computations:

| Quantity                  | Description                                    |
|--------------------------|------------------------------------------------|
| $`\mathbf{M}_\varepsilon^{-1}`$ | Diagonal matrix of inverse permittivities              |
| $`\mathbf{M}_\mu^{-1}`$    | Diagonal matrix of inverse permeabilities      |
| $`\mathbf{M}_\sigma`$      | Diagonal matrix of electrical conductivities   |
| $`\mathbf{D}_s`$, $`\widetilde{\mathbf{D}}_s`$, $`\mathbf{D}_A`$, and $`\widetilde{\mathbf{D}}_A`$ | Edge lengths and face areas (primal/dual) |

To support **anisotropic materials** and **imported geometries**, Wakis stores the raw material data in structured `Field` objects — similar to 3D tensors — where values can be specified independently along the **x, y, and z directions** for each cell.

Before time-stepping, these directional fields are assembled into the corresponding **sparse diagonal matrices** using `scipy.sparse.diags`. This preserves the **locality of FIT updates** while enabling efficient CPU and GPU execution.

Wakis also supports spatially varying media and embedded materials from CAD imports through binary sampling at staggered field locations. Subpixel interface averaging is not supported.

### 🕒 Time-Stepping Routine

Wakis uses the **Leapfrog scheme**, a second-order accurate and explicit time integrator. This method updates the magnetic and electric fields in a staggered fashion:

```math
\begin{align}
\mathbf{h}^{n+1} &= \mathbf{h}^n - \Delta t \, \widetilde{\mathbf{D}}_s \, \mathbf{M}_\mu^{-1} \, \mathbf{D}_A^{-1} \, \mathbf{C} \, \mathbf{e}^{n+0.5} \tag{3a} \\[6pt]
\mathbf{e}^{n+1.5} &= \mathbf{e}^{n+0.5} + \Delta t \, \mathbf{D}_s \, \widetilde{\mathbf{M}}_\varepsilon^{-1} \, \widetilde{\mathbf{D}}_A^{-1} \, \widetilde{\mathbf{C}} \, \mathbf{h}^n
- \widetilde{\mathbf{M}}_\varepsilon^{-1} \, \mathbf{j}_{\text{src}}^n
- \widetilde{\mathbf{M}}_\varepsilon^{-1} \, \widetilde{\mathbf{M}}_\sigma \, \mathbf{e}^{n+0.5} \tag{3b}
\end{align}
```

Where:
- $`\mathbf{C}`$ and $`\widetilde{\mathbf{C}}`$ are discrete curl matrices on the primal and dual grids
- $`\mathbf{D}_s`$, $`\mathbf{D}_A`$ are diagonal matrices containing metric coefficients (edge lengths and face areas)
- Material properties enter through $`\mathbf{M}_\mu`$, $`\mathbf{M}_\varepsilon`$, and $`\mathbf{M}_\sigma`$

The timestep $`\Delta t`$ is constrained by:
- The **Courant–Friedrichs–Lewy (CFL)** condition
- Material relaxation times (for dispersive or lossy media)

Most matrix operations are precomputed and cached, enabling large-scale simulations with modest memory usage (~20M cells in <8 GB RAM/GPU).

**Composing models in one step.** How dispersive, magnetic, nonlinear, gain, time-varying, tensor, network and beam models are ordered and combined in one leapfrog step (phase order derived from the flux increments, row ownership with paint/yield/exclusive policies, the generated compatibility matrix, MPI halo, checkpoint state, limits) is in [`physicsguide_sections/step_composition.md`](physicsguide_sections/step_composition.md).

### 🔌 Sources and Initial Conditions

Wakis allows arbitrary initial conditions on $`\vec{E}`$, $`\vec{H}`$, and $`\vec{J}`$. Sources can be defined in multiple ways:
- **User-defined time-dependent callbacks** placed after each step
- **Predefined source types**: particle beams, dipoles, plane waves, and pulses, available in `wakis.sources`

#### Prescribed waveform sources

These sources impose a waveform on selected field or current components at fixed grid indices. Their profiles can be separated into three factors:

$$
S(u,v,w,t) = A\,P(u,v)\,G(w,t)\,C(w,t),
$$

where $P(u,v)$ is the transverse profile, $G(w,t)$ is the temporal envelope, and $C(w,t)$ is the carrier. The envelope determines the pulse duration and spectral width, while the carrier sets its central frequency. A source with $C(w,t)=1$ is a carrier-free broadband pulse.

The predefined plane sources use these factors as follows:

| Source | Temporal envelope $G(w,t)$ | Transverse profile $P(u,v)$ | Carrier $C(w,t)$ | Injected fields |
|---|---|---|---|---|
| `PlaneWave` | Constant, optionally time limited | Uniform on the selected plane | $\cos(\omega t-kw+\phi)$ | Matched TM fields |
| `GaussianPacket` | Gaussian | Gaussian | None, $C(t)=1$ | Either $E_x$ or $H_y$ |
| `WavePacket` | Gaussian | Gaussian | $\cos(\omega t-kw+\phi)$ | Matched TM fields, normal or oblique |
| `Pulse` | Harris, Gaussian, or rectangular | Defined by the selected indices | None | One selected component of $\mathbf{E}$, $\mathbf{H}$, or $\mathbf{J}$ |

For `GaussianPacket`, the value imposed at the plane $z=z_s$ is

$$
S(x,y,t) = A
\exp\left[-\frac{x^2+y^2}{2\sigma_{xy}^2}\right]
\exp\left[-\frac{(\beta c t-t_{\mathrm{inj}})^2}{2\sigma_z^2}\right].
$$

The pulse peaks at $t=t_{\mathrm{inj}}/(\beta c)$. Selecting `field="E"` imposes $E_x=S$ with amplitude in V/m; selecting `field="H"` preserves the existing convention $H_y=-S$ with amplitude in A/m. Only the selected field is prescribed, and Maxwell's equations evolve the companion field. This differs from `WavePacket`, which explicitly imposes an impedance-matched electric and magnetic pair with an oscillating carrier.

The source arrays are sampled at their staggered field positions: $E_x$ at an $x$-edge midpoint and primal $y,z$ nodes; $H_y$ at $x,z$ edge midpoints and a primal $y$ node. A tilted `WavePacket` also samples $E_z$ at a primal $x,y$ node and a $z$-edge midpoint. Its electric and magnetic amplitudes therefore obey the impedance relation for the underlying continuous packet, rather than at identical array indices.

`PlaneWave` uses the same component positions for its carrier phase and finite-duration window; the half-cell offset delays the magnetic sample at normal incidence.

`PlaneWave` and `WavePacket` use the same TM polarization and propagation angle $\theta$, measured from $+z$ towards $+x$. The propagation direction is

$$
\hat{\mathbf{k}}=(\sin\theta,0,\cos\theta), \qquad
\mathbf{H}=H_y(0,1,0), \qquad
\mathbf{E}=\mu_0\beta c H_y(\cos\theta,0,-\sin\theta).
$$

The source frame uses coordinates $(u,v,w)$: $w$ follows the propagation direction and $(u,v)$ span the transverse plane. Global Cartesian coordinates remain $(x,y,z)$, while $s$ is reserved for the distance between a source particle and an observation or integration point. On the injection plane, $w=x\sin\theta$, $u=x\cos\theta$, and $v=y$. Consequently, $\mathbf{k}\cdot\mathbf{E}=0$ and $\mathbf{E}\times\mathbf{H}$ points along $\hat{\mathbf{k}}$. The default $\theta=0$ gives the normal-incidence $E_x/H_y$ packet.

The `Beam` source does not belong to this table because it prescribes a moving physical current distribution rather than a fixed-location waveform. The resulting fields are generated self-consistently by Maxwell's equations and the surrounding structure.

#### Common waveform-source lifecycle

The predefined waveform sources inherit from `WaveformSource` (`Source` remains an alias for compatibility). Their common update sequence is:

1. Resolve mesh-dependent defaults once through `_initialize()`.
2. Evaluate the shared spatial profile, temporal envelope, and carrier helpers.
3. Compute and inject the physical field components explicitly in each concrete
   source's `update()` method.

With `injection="hard"`, which preserves the previous default behavior, the source replaces the selected field components. With `injection="soft"`, it adds to the existing field values. Plotting methods use the same shared profile and carrier helpers as the simulation updates.

`WaveformSource` provides the reusable transformation from global Cartesian coordinates $(x,y,z)$ to source-frame coordinates $(u,v,w)$. `PlaneWave` and `WavePacket` use this transformation while keeping their polarization equations explicit in their own `update()` methods.

#### Beam source for wakefield simulations

`Beam` is the main excitation used for wakefield and beam-coupling impedance simulations. Calling `SolverFIT3D.wakesolve()` constructs it automatically from the bunch parameters stored in `WakeSolver`. It can also be passed directly to `emsolve()` when only the time-domain fields are needed.

A rigid Gaussian bunch moving in the positive $z$ direction is represented in the continuum by

$$
J_z(x,y,z,t) =
\frac{qv}{\sqrt{2\pi}\sigma_z}
\delta(x-x_{\mathrm{src}})\delta(y-y_{\mathrm{src}})
\exp\left[-\frac{(z-vt-s_0)^2}{2\sigma_z^2}\right],
$$

with:
- $v=\beta c$: beam velocity
- $s_0=z_{\min}-vt_{\mathrm{inj}}$: initial bunch-center offset
- $q$: total bunch charge in C
- $\sigma_z$: rms bunch length in m
- $(x_{\mathrm{src}},y_{\mathrm{src}})$: transverse source position

On the discrete grid, the transverse delta functions are deposited in the source cell by dividing the line current by its transverse cell area. The bunch current drives the solver fields, and those fields contain both the direct beam field and the wake scattered by the geometry. Wake potentials and impedances are then obtained from the fields sampled along the test trajectory, as described in Section 4.

This source supports both **ultra-relativistic** ($\beta \approx 1$) and **low-beta** scenarios.

```{warning}
First-order Mur ABCs are not sufficient for open-boundary wakefield simulations driven by `Beam`. Mur assumes an outgoing plane wave close to normal incidence with a single propagation speed. A moving bunch also produces broadband, co-propagating space-charge and transverse/TEM-like field components that do not satisfy this approximation, so appreciable fields can be reflected from the longitudinal boundary and contaminate the computed wake.

CPML is the recommended longitudinal absorber for beam-driven simulations because it handles broadband, low-frequency, evanescent, and non-normal field content more effectively. The simpler PML remains available, but its absorption is less robust.
```

With PML or CPML boundaries, the bunch current is injected only into the physical domain and excluded from the absorbing layer. Abruptly truncating the current would otherwise violate the discrete continuity relation and generate parasitic fields. Wakis therefore uses a Total-Field/Scattered-Field (TF/SF) formulation [M.C. Balk et al., 2006].

The computational domain is divided into total-field and scattered-field regions, with the TF/SF boundary offset by one cell from the CPML interface. The beam is injected strictly within the total-field region, where the total field is defined as:

$$E^t = E^s + E^i$$

At each TF/SF boundary, curl corrections add or subtract the incident fields. A **2D Poisson solve** supplies transverse electric-field templates, scaled by the instantaneous bunch current.

- **Assumptions:** $\beta=1$, vacuum wave impedance, and straight vacuum pipe cross-sections at both injection planes.
- **Potential boundary:** zero potential on the outer transverse boundary and at nodes incident to PEC electric edges, including longitudinal edges.
- **Staggering:** E and H profiles use their respective sample positions and times.
- **Cutoff:** injection ends when the bunch centre passes the exit plane by **8σ**. The omitted charge is approximately $6.2\times10^{-16}$ of the bunch, compared with $2.9\times10^{-7}$ at 5σ. The later cutoff reduces the residual amplified by transverse wake integration.

```{tip}
#### ⚙️ Source callbacks

A source callback can be easily created as:
- A function like `def update(solver, time)` placed in a `for` loop after each step `solver.one_step()`.
- A class with the method `Source.update(solver, time)`, passed to the `solver.emsolve()` routine.
```

#### Soft current sources: `CurrentSource`

Sources that overwrite a field value every timestep (*hard* sources, e.g. `Dipole`, `Pulse` or `PlaneWave` with `field='E'`) pin the field at the source cells. Any wave scattered back onto them is reflected as if by a small obstacle, which spoils antenna, scattering and resonance calculations. A *soft* source instead prescribes an impressed electric current density $`\mathbf{J}_s`$, which only adds a forcing term to Ampère's law [Taflove & Hagness, 2005; Oskooi & Johnson, 2013]:

```math
\widehat{\mathbf{e}}^{\,n+1} = \widehat{\mathbf{e}}^{\,n} + \Delta t\, \mathbf{M}_{\varepsilon}^{-1}\left(\widetilde{\mathbf{C}}\,\widehat{\mathbf{h}}^{\,n+1/2} - \mathbf{j}_s^{\,n+1/2}\right)
```

The field equations stay linear in $`\mathbf{J}_s`$, so the source is transparent to incoming fields and the fields of several sources superpose. `CurrentSource` evaluates its time profile at $`t + \Delta t/2`$, the time level at which $`\mathbf{j}`$ enters the update. It adds only the change of its current since the previous step, so it coexists with the ohmic current $`\sigma\mathbf{E}`$ and with other sources sharing the same edges.

**Normalization.** The amplitude is integrated over the directions in which the source has zero size. For a point source along $`c`$ on edge $`i`$, the current density is

```math
J_{s,c} = \frac{I\ell\; s(t)}{L_{c,i}\,\widetilde{A}_{c,i}},
```

where $`I\ell`$ [A m] is the current moment of a Hertzian dipole, $`L_{c,i}`$ is the primary edge length and $`\widetilde{A}_{c,i}`$ the dual facet area pierced by the edge, both taken from the (possibly non-uniform) mesh. The radiated fields are therefore independent of the mesh. In free space such a dipole radiates [Jackson, 1999, Ch. 9]

```math
P = \frac{\eta_0 k^2 |I\ell|^2}{12\pi},
```

which Wakis reproduces to second order in the mesh size; see `tests/test_017_current_sources.py`. Line, sheet and volume sources have amplitudes in A, A/m and A/m², respectively. An optional `amp_func(x, y, z)` shapes the spatial profile, e.g. a mode profile or a phase gradient.

**Time profiles.**
- `GaussianSource(frequency, fwidth)`: $`s(t) = \frac{1}{\omega_0}\frac{d}{dt}\left[g(t)\sin\omega_0\tau\right]`$ with $`g(t)=e^{-\tau^2/2\sigma_t^2}`$, $`\sigma_t = 1/(2\pi f_w)`$, $`\tau = t - t_0`$. Its spectrum is Gaussian with standard deviation $`f_w`$, and `fourier_transform(f)` returns it analytically for normalizing frequency-domain results. Taking the time derivative makes $`\int s\,dt = 0`$. A Gaussian-modulated cosine would deposit a small net charge, leaving a static dipole field that never decays and corrupts Fourier transforms of the fields.
- `ContinuousSource(frequency, ramp_time)`: a sinusoid switched on with a $`\sin^2`$ ramp to avoid broadband transients.
- `CustomSource(func)`: an arbitrary user-defined $`s(t)`$.

`SolverFIT3D.emsolve` accepts a single source or a list of sources.

References:
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005).
- A. Oskooi and S. G. Johnson, "Electromagnetic wave source conditions", in *Advances in FDTD Computational Electrodynamics*, Artech House (2013), [arXiv:1301.5366](https://arxiv.org/abs/1301.5366).
- J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley (1999).

### 📡 Frequency-domain monitors: `DFTMonitor` and `FluxMonitor`

Frequency-domain quantities are obtained from a single broadband run by accumulating running discrete Fourier transforms of the time-domain fields [Taflove & Hagness, 2005; Oskooi et al., 2010]:

```math
\mathbf{F}(f) = \sum_n \mathbf{F}(t_n)\, e^{-2\pi i f t_n}\, \Delta t ,
```

which approximates the continuous transform with the same convention as `GaussianSource.fourier_transform`, so spectra can be divided by the source spectrum directly. Each sample is transformed at its own position and time level: after the step starting at $`t = n\Delta t`$, the electric field (and $`\mathbf{J}`$) is known at $`t_n = (n+1)\Delta t`$ and the magnetic field at $`t_n = (n+\tfrac12)\Delta t`$. Because radiated power is the small real part of a large reactive near-field quantity, mis-centring by half a step introduces errors of order $`\omega \Delta t`$ times the reactive power.

`DFTMonitor(frequencies, components, center, size)` stores the transform of any $`E`$, $`H`$ or $`J`$ component on a point, line, plane or volume, at the components' native staggered locations.

`FluxMonitor(frequencies, center, size)` computes the Poynting flux spectrum through a plane (one zero `size` entry; positive along $`+\hat{n}`$) or out of a closed box (all entries non-zero; positive outwards):

```math
\Phi(f) = \operatorname{Re}\sum_{\text{faces}} \sum_{\text{samples}} \left[E_b(f)\, H_c^*(f) - E_c(f)\, H_b^*(f)\right] \Delta A ,
```

for a face normal to $`a`$ with tangential directions $`(b, c)`$ in cyclic order. The tangential $`E`$ samples lie on the grid plane nearest to the requested position. The $`H`$ components, which share their in-plane position with the $`E`$ component they multiply but are staggered half a cell along the normal, are averaged from both sides onto that plane. The area element of each product is the primary edge length of the $`E`$ component times the dual width in the other tangential direction, the same metric used by the curl operators. On a closed box, samples on the edges shared by two faces receive half weight (trapezoidal rule); without this, the energy is over-counted by several percent for small boxes.

By Parseval's theorem the energy crossing the surface is $`2\int_0^\infty \Phi(f)\,df`$. For a source with spectrum $`S(f)`$, the time-averaged power at frequency $`f`$ under harmonic excitation of unit amplitude is $`P(f) = \Phi(f)/(2|S(f)|^2)`$. The tests in `tests/test_018_flux_monitors.py` verify that:
- the flux out of a box around a dipole equals the work done by the source, $`-\operatorname{Re}[E(f)\,I\ell^*(f)]`$, to 0.1% (discrete Poynting theorem), independently of the box size;
- it matches the Hertzian dipole power to second order in the mesh size;
- slab transmission and reflection follow the Airy formula with $`R+T=1`$ to $`10^{-5}`$.

**Discrete Poynting theorem in the time domain.** Because the dual curl is the transpose of the primary curl, the leapfrog scheme conserves the energy $`W^n = \tfrac12\sum \varepsilon V_e (E^n)^2 + \tfrac12\sum \mu V_h H^{n-1/2}H^{n+1/2}`$ exactly. Restricted to a box (control volumes $`V_e`$, $`V_h`$ cut by the box faces, i.e. weights 1/2 on the faces and 1/4 on the edges), the balance per step is

```math
\frac{W^{n+1}-W^n}{\Delta t} + \Phi^{n+1/2} + \sum \sigma E^n \bar E\, V_e = -\sum J^{n+1/2}\bar E\, V_e, \qquad \bar E = \tfrac12(E^n + E^{n+1}),
```

where $`\Phi^{n+1/2}`$ is exactly the surface sum used by `FluxMonitor` (tangential $`\bar E`$ on the face nodes times $`H^{n+1/2}`$ averaged across the face, trapezoidal weights on the box edges) and the ohmic term carries the explicit $`\sigma E^n`$ of the update. `tests/test_029_energy_balance.py` verifies the identity to $`10^{-14}`$ in a conducting medium where radiation and ohmic loss each take about half of the work done by a dipole, and the plane-wave attenuation $`\alpha = -\operatorname{Im}k`$, $`k = \omega\sqrt{\mu_0\varepsilon_0(1 - i\sigma/\omega\varepsilon_0)}`$, to 1 %.

With MPI, each rank accumulates the samples in its own subdomain. `FluxMonitor.get_flux` sums over ranks, whereas `DFTMonitor.get_field` returns rank-local samples.

References:
- A. F. Oskooi, D. Roundy, M. Ibanescu, P. Bermel, J. D. Joannopoulos and S. G. Johnson, "MEEP: A flexible free-software package for electromagnetic simulations by the FDTD method", *Comput. Phys. Commun.* **181**, 687 (2010), [doi:10.1016/j.cpc.2009.11.008](https://doi.org/10.1016/j.cpc.2009.11.008).

### 🛰️ Near-to-far-field transformation: `Near2FarMonitor`

**Surface equivalence.** If a closed surface $`S`$ encloses all sources and scatterers, the field outside $`S`$ equals the field radiated in the unbounded background medium by the equivalent surface currents [Balanis 2016, Sec. 12.2; Taflove & Hagness 2005, Ch. 8]

```math
\mathbf{J}_s = \hat{n}\times\mathbf{H}, \qquad \mathbf{M}_s = -\hat{n}\times\mathbf{E},
```

with $`\hat{n}`$ the outward normal. `Near2FarMonitor` is a `FluxMonitor` on a closed box, so the tangential DFT samples, the half-cell averaging of $`H`$ onto the $`E`$ plane and the trapezoidal area weights are exactly those of the flux computation. For a face normal to $`a`$ the sample of $`E_b`$ carries the product $`E_b H_c`$; at this point the currents are $`J_b\,\Delta A = -w\,H_c`$ and $`M_c\,\Delta A = -w\,E_b`$, where $`w = \pm\Delta A`$ is the signed weight of that product in $`\Phi(f)`$ (and similarly for $`E_c H_b`$). No further interpolation is needed.

**Radiation vectors.** With the $`e^{+j\omega t}`$ convention implied by the $`e^{-2\pi i f t}`$ DFT kernel, the far-field radiation vectors are [Balanis 2016, Sec. 12.3]

```math
\mathbf{N}(\hat{r}) = \sum_p \mathbf{J}_p\,\Delta A_p\, e^{+jk\,\mathbf{r}'_p\cdot\hat{r}}, \qquad
\mathbf{L}(\hat{r}) = \sum_p \mathbf{M}_p\,\Delta A_p\, e^{+jk\,\mathbf{r}'_p\cdot\hat{r}},
```

with $`k = \omega\sqrt{\varepsilon_r\mu_r}/c`$ and $`\eta = \eta_0\sqrt{\mu_r/\varepsilon_r}`$ of the background (default: the solver background). The far field is $`\mathbf{E} = \mathbf{F}(\hat r)\,e^{-jkR}/R`$ with

```math
\mathbf{F} = -\frac{jk}{4\pi}\left[\eta\,(\mathbf{N} - (\mathbf{N}\cdot\hat r)\hat r) + \mathbf{L}\times\hat r\right], \quad
E_\theta = -\frac{jk e^{-jkR}}{4\pi R}(L_\phi + \eta N_\theta), \quad
E_\phi = \frac{jk e^{-jkR}}{4\pi R}(L_\theta - \eta N_\phi),
```

and $`\mathbf{H} = \hat r\times\mathbf{E}/\eta`$. The sums are vectorized over frequencies, surface points and directions, chunked to bound memory. The continuum $`k`$ is used in the phase; the mismatch with the discrete dispersion relation is $`O((k\Delta)^2)`$ per unit of electrical box size.

**Ground planes.** For a box face lying on an infinite PEC plane (e.g. the $`z_{min}`$ boundary), the face is dropped and each remaining current element is accompanied by its image: tangential electric and normal magnetic currents are reversed [Balanis 2016, Sec. 4.7]. The result is valid in the half-space containing the box.

**Antenna metrics** [Balanis 2016, Ch. 2; IEEE Std 145-2013]:
- radiation intensity $`U(\theta,\phi) = R^2|\mathbf{E}|^2/\eta = |\mathbf{F}|^2/\eta`$;
- radiated power $`P_{rad} = \oint U\,d\Omega`$, evaluated with Gauss–Legendre quadrature in $`\cos\theta`$ and the uniform rule in $`\phi`$ (exact for the band-limited patterns of a finite source; default order $`\max(24, kR_{max}+16)`$), over the physical half-space when a ground plane is set;
- directivity $`D = 4\pi U/P_{rad}`$, gain $`G = 4\pi U/P_{in}`$ and radiation efficiency $`e_{rad} = P_{rad}/P_{in} = G/D`$, where the accepted power $`P_{in}`$ is supplied by the user, e.g. the source work $`-\operatorname{Re}[E(f)I\ell^*(f)]`$ or the flux through a box tightly around the feed;
- co-/cross-polarization with Ludwig's third definition: $`E_{co} = E_\theta\cos\phi - E_\phi\sin\phi`$, $`E_{cross} = E_\theta\sin\phi + E_\phi\cos\phi`$ for an $`x`$ reference [Ludwig 1973];
- circular components $`E_{R,L} = (E_\theta \pm jE_\phi)/\sqrt2`$ and axial ratio $`AR = (|E_R|+|E_L|)/\big||E_R|-|E_L|\big|`$;
- half-power beamwidth from a pattern cut by linear interpolation of the $`-3`$ dB points.

All quantities share the normalization of $`\Phi(f)`$ (no factor 1/2); ratios such as $`D`$, $`G`$ and $`e_{rad}`$ are normalization free.

**Validation** (`tests/test_021_near2far.py`, 20–30 cells per wavelength, CPML):
- Hertzian dipole: pattern $`\propto\sin\theta`$ to 0.6%, $`D(90°)`$ and $`D_{max}`$ equal to 1.5 within 1%, absolute $`|E_\theta|`$ to 1.2%, HPBW 90°, $`P_{rad}`$ equal to the box flux to 0.3%.
- Dipole at height $`h`$ above a PEC ground plane: pattern equals the free-space pattern times $`|2\cos(kh\cos\theta)|`$ (vertical) or $`|2\sin(kh\cos\theta)|`$ (horizontal) to 0.6%; $`P_{rad}`$ equals the source work to 0.6% and follows the image-theory ratio below to 2%. Ludwig-3 components of the horizontal dipole are checked analytically.
- The local density of states (source work, no near-to-far transformation) near the ground plane matches, for $`u = 2kh`$,

```math
\frac{P_\perp(h)}{P_0} = 1 + 3\left[\frac{\sin u}{u^3} - \frac{\cos u}{u^2}\right], \qquad
\frac{P_\parallel(h)}{P_0} = 1 - \frac32\left[\frac{\sin u}{u} + \frac{\cos u}{u^2} - \frac{\sin u}{u^3}\right],
```

which follow from adding the field of the image dipole at the source, $`P = -\tfrac12\operatorname{Re}[(E_{self}+E_{image})\,I\ell^*]`$, using the exact Hertzian dipole fields [Balanis 2016, Sec. 4.2] (cf. the ground effects of Balanis 2016, Sec. 4.7).
- Purcell factor of a dipole midway between two PEC plates a gap $`d`$ apart. The images lie at distances $`md`$ ($`m \neq 0`$) with equal signs (perpendicular dipole) or signs $`(-1)^m`$ (parallel dipole). Summing the mutual terms above with the Fourier series of the Bernoulli polynomials, $`\sum_m \cos(mx)/m^2 = \pi^2/6 - \pi x/2 + x^2/4`$, $`\sum_m \sin(mx)/m^3 = \pi^2x/6 - \pi x^2/4 + x^3/12`$ and $`\sum_m \sin(mx)/m = (\pi - x)/2`$ for $`0 < x < 2\pi`$ [Abramowitz & Stegun 1964, Sec. 23.1], gives

```math
\frac{P_\perp}{P_0} = \frac{3\pi}{2kd}\quad (0<kd<2\pi), \qquad
\frac{P_\parallel}{P_0} = \frac{3\pi}{2kd}\left[1 + \left(\frac{\pi}{kd}\right)^2\right]\quad (\pi<kd<3\pi),
```

and $`P_\parallel = 0`$ for $`kd<\pi`$, the single-mode (TEM, resp. TE$`_1`$+TM$`_1`$) results of the waveguide mode sum. The simulation agrees to 0.03 at $`kd/\pi = 1.15`$–$`1.75`$. Both PEC plates lie on the domain bounds (see *Grid conventions*).

**Differentiability.** The far field is linear in the recorded spectra: for each frequency, $`\mathbf{F}(\hat r_i) = \sum_p G_{ip}\,[\,-w_p H_p,\ -w_p E_p\,]`$ with $`G_{ip}`$ the dense kernel $`-\tfrac{jk}{4\pi} e^{jk\mathbf{r}'_p\cdot\hat r_i}`$ times the projections $`\eta(\mathbb{1}-\hat r_i\hat r_i^T)\hat e_{J,p}`$ and $`\hat e_{M,p}\times\hat r_i`$. `Near2FarMonitor.surface_currents()` returns the points, axes and current elements, so objectives such as $`D(\hat r_0) = 4\pi|\mathbf F(\hat r_0)|^2 / \sum_i w_i|\mathbf F(\hat r_i)|^2`$ can be written in JAX on top of the DFT data.

References:
- C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley (2016), Ch. 2, 4, 6 and 12.
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), Ch. 8.
- A. C. Ludwig, "The definition of cross polarization", *IEEE Trans. Antennas Propag.* **21**(1), 116–119 (1973).
- IEEE Standard for Definitions of Terms for Antennas, IEEE Std 145-2013.
- M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, NBS (1964), Sec. 23.1.

### 🔔 Resonances by harmonic inversion: `harminv` and `ResonanceMonitor`

After a broadband excitation has ended, a field probe in a resonator or open cavity rings down as a sum of damped exponentials, one per resonance in the band (the eigenmode content of CST, or Harminv in Meep):

```math
x(t) = \sum_k a_k\, e^{2\pi i \tilde f_k t}, \qquad \tilde f_k = f_k + i g_k, \qquad Q_k = \frac{f_k}{2 g_k} .
```

The phasor convention is that of the rest of Wakis ($`e^{+i\omega t}`$), so decaying modes have $`\operatorname{Im}\tilde f_k = g_k > 0`$; the field decays as $`e^{-2\pi g_k t}`$ (`Resonances.decay_rate` $`= 2\pi g_k`$) and the stored energy as $`e^{-\omega_k t/Q_k}`$. A real signal contains each mode at $`\pm f_k`$; only $`f_k`$ inside the window is returned, and the real signal is $`2\operatorname{Re}[a_k e^{2\pi i\tilde f_k t}]`$. Fourier transforming the ring-down resolves $`f_k`$ only to $`\sim 1/T`$ for a record of length $`T`$ and gives $`Q`$ only through a Lorentzian fit to a record much longer than the decay time; harmonic inversion fits the model directly and reaches round-off precision for noiseless signals, independently of $`T`$ as long as the modes are resolved by the information content of the signal.

**Filter diagonalization** (`method="fdm"`, default) [Wall & Neuhauser, 1995; Mandelshtam & Taylor, 1997]. With samples $`c_n = x(t_0 + n\Delta t)`$, $`n = 0\dots 2M+2`$, the signal is written as $`c_n = \sum_k d_k u_k^n`$, $`u_k = e^{2\pi i\tilde f_k\Delta t}`$, i.e. as an autocorrelation $`c_n = (\Phi_0, \hat U^n \Phi_0)`$ of a propagator $`\hat U`$ with eigenvalues $`u_k`$. In a basis of $`K`$ windowed Fourier vectors with $`z_j = e^{2\pi i\varphi_j\Delta t}`$, $`\varphi_j`$ uniform in the window (spacing $`\approx 1/(1.1\,(M+1)\Delta t)`$, a little finer than the Fourier resolution of the half record), the matrix elements

```math
U^{(p)}_{jj'} = \sum_{n,m=0}^{M} z_j^{-n} z_{j'}^{-m}\, c_{n+m+p}, \qquad p = 0, 1, 2,
```

have closed forms costing $`O(N)`$ per basis vector [Mandelshtam & Taylor, 1997]. The generalized eigenproblem $`U^{(1)}B_k = u_k U^{(0)}B_k`$ gives the $`u_k`$; with $`B_k^T U^{(0)} B_k = 1`$ the amplitudes are $`d_k = (\sum_j B_{jk} \sum_{n=0}^M c_n z_j^{-n})^2`$, and the error estimate compares $`u_k^2`$ with $`B_k^T U^{(2)} B_k`$, reported as a frequency error $`|B_k^TU^{(2)}B_k/u_k^2 - 1|/(4\pi\Delta t)`$. $`U^{(0)}`$ is often near-singular (more basis vectors than modes), so Wakis solves the eigenproblem in the span of its singular vectors above `rcond` times the largest singular value (a regularization of the original method; set `rcond` near the relative noise level). The cost is $`O(NK + K^3)`$, so long, finely sampled FDTD records need no decimation. Modes outside the window leak into it; the basis extends 10 % beyond the window to keep modes near the edges accurate.

**Matrix pencil** (`method="pencil"`) [Hua & Sarkar, 1990]: the Hankel matrix $`Y_{jl} = c_{j+l}`$ with $`L+1`$ columns ($`L \approx 0.4N`$) has rank equal to the number of exponentials; the right singular vectors $`V`$ (rank set by `rcond`) satisfy $`V_{2} = V_{1}T^{-1}\operatorname{diag}(u)T`$ for the blocks without the last/first row, so the $`u_k`$ are the eigenvalues of $`V_1^+ V_2`$ and the amplitudes follow from least squares. The cost is $`O(N^3)`$: use it for short (decimated) records or as an independent cross-check. Its error column is the Cramér–Rao bound of a single undamped tone [Rife & Boorstyn, 1974] with the fit residual as noise, a rough guide only.

Modes outside $`[f_\text{min}, f_\text{max}]`$, with error above `max_rel_error` times the window width, or with amplitude below `min_rel_amplitude` times the largest are discarded (spurious fits of noise have large errors and small amplitudes).

**Usage in simulations.** `ResonanceMonitor(component, center, size, t_start)` records one component (or the sum over a small region) at its native time level after every step for $`t \ge t_\text{start}`$; start after the source has ended so that the record is a free ring-down. Place the probe away from nodal lines of the modes of interest and excite with a source whose spectrum covers the band. For high-$`Q`$ modes a record of a few periods of the beat between neighbouring modes suffices; low-$`Q`$ modes need the record to start before they have decayed below the noise.

**Validation** (`tests/test_028_resonances.py`):
- synthetic signals (two modes $`0.3/T`$ apart, i.e. below the Fourier resolution, plus a $`Q=200`$ mode): both methods recover $`f`$ to $`10^{-10}`$, $`Q`$ to $`10^{-6}`$ and the complex amplitudes to $`10^{-8}`$; with white noise of $`10^{-5}`$ of the peak the isolated mode keeps $`f`$ to $`10^{-8}`$ and $`Q`$ to $`10^{-4}`$, and the close pair stays separated;
- PEC box $`100\times80\times60`$ mm, 5 mm cells: all 8 modes with $`E_z \ne 0`$ in 2–5 GHz match the leapfrog dispersion relation (including $`\Delta t`$) to $`10^{-9}`$ (observed $`\sim 10^{-12}`$), and $`Q > 10^9`$;
- the same box filled with $`\sigma = 10^{-3}`$ S/m: each mode obeys the exact discrete relation $`z^2 + (\Omega^2\Delta t^2 - 2 + s)z + 1 - s = 0`$, $`z = e^{2\pi i\tilde f\Delta t}`$, $`s = \sigma\Delta t/\varepsilon_0`$, obtained by eliminating $`H`$ from the updates with the explicit loss term $`\sigma E^n`$ ($`Q`$ to $`10^{-6}`$), and the continuum $`Q = \omega\varepsilon_0/\sigma`$ to $`O(s) = 5\cdot10^{-4}`$;
- a square PEC cavity loaded with a dielectric slab whose face lies between grid nodes (exact transcendental reference): with subcell averaging of $`\varepsilon`$ the error falls at second order ($`-0.23\,\%, -0.060\,\%, -0.017\,\%`$ at 15, 30, 60 cells), staircasing is first order and ten times larger;
- radiation-limited TM$`_{4}`$ whispering-gallery mode of a 2D dielectric disk ($`n=3`$, $`R = 100`$ mm) against the exact complex root of $`n J_4'(nkR)/J_4(nkR) = H_4^{(2)\prime}(kR)/H_4^{(2)}(kR)`$ ($`f = 0.9902`$ GHz, $`Q = 164.2`$): with subcell averaging of $`\varepsilon`$ the errors are $`-0.34\,\%, -0.13\,\%, -0.08\,\%`$ in $`f`$ and $`+2.6\,\%, +0.85\,\%, +0.5\,\%`$ in $`Q`$ at 6, 4, 3 mm (second order), from a 60 ns record ($`\approx`$ one decay time); a Lorentzian fit to the spectrum of a 400 ns ring-down agrees with harminv to $`5\cdot10^{-4}`$ in $`Q`$.

**Differentiability.** The extracted $`\tilde f_k`$ are smooth functions of the recorded samples away from mode crossings, but the eigen-decomposition is not part of the adjoint layer. For inverse design of resonances, use objectives on DFT data instead (e.g. $`|E(f_0)|^2`$ near the target frequency, or the ratio of field energy at $`f_0`$ to the source spectrum) and use `harminv` to analyse the optimized structure.

References:
- M. R. Wall and D. Neuhauser, "Extraction, through filter-diagonalization, of general quantum eigenvalues or classical normal mode frequencies from a small number of residues or a short-time segment of a signal. I. Theory and application to a quantum-dynamics model", *J. Chem. Phys.* **102**, 8011–8022 (1995), [doi:10.1063/1.468999](https://doi.org/10.1063/1.468999).
- V. A. Mandelshtam and H. S. Taylor, "Harmonic inversion of time signals and its applications", *J. Chem. Phys.* **107**, 6756–6769 (1997), [doi:10.1063/1.475324](https://doi.org/10.1063/1.475324).
- Y. Hua and T. K. Sarkar, "Matrix pencil method for estimating parameters of exponentially damped/undamped sinusoids in noise", *IEEE Trans. Acoust., Speech, Signal Process.* **38**(5), 814–824 (1990), [doi:10.1109/29.56027](https://doi.org/10.1109/29.56027).
- D. C. Rife and R. R. Boorstyn, "Single-tone parameter estimation from discrete-time observations", *IEEE Trans. Inf. Theory* **20**(5), 591–598 (1974), [doi:10.1109/TIT.1974.1055282](https://doi.org/10.1109/TIT.1974.1055282).
- D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley (2012), Sec. 6.3 (rectangular cavity modes and $`Q`$ of a lossy filling).


**Ring-down extrapolation and adaptive stopping.** Early stopping of time-domain S-parameter runs from a validated pole fit of the ring-down, with the analytic tail added to the DFT (`wakis.ringdown`: `fit_ringdown`, `extrapolated_dtft`, `RingdownStopper`), is derived and verified in [`physicsguide_sections/td_extrapolation.md`](physicsguide_sections/td_extrapolation.md). Passive rational macromodels of the resulting S-parameters by relaxed vector fitting with Hamiltonian passivity enforcement and Touchstone export (`wakis.vectorfit`: `vector_fit`, `RationalModel`) are in [`physicsguide_sections/vectorfit_macromodel.md`](physicsguide_sections/vectorfit_macromodel.md).
### 🌈 Dispersive materials (auxiliary differential equations)

Metals at optical frequencies, Lorentz dielectrics and lossy RF substrates have a frequency-dependent permittivity. `DispersiveMaterial` models it as a sum of poles plus a static conductivity:

```math
\varepsilon_r(\omega) = \varepsilon_\infty + \sum_p \chi_p(\omega) + \frac{\sigma}{i\omega\varepsilon_0},
\qquad
\chi^{\mathrm{L}}(\omega) = \frac{\Delta\varepsilon\,\omega_0^2}{\omega_0^2-\omega^2+i\gamma\omega},\quad
\chi^{\mathrm{D}}(\omega) = -\frac{\omega_p^2}{\omega^2-i\gamma\omega},\quad
\chi^{\mathrm{Deb}}(\omega) = \frac{\Delta\varepsilon}{1+i\omega\tau},
```

for Lorentz (`Lorentz(delta_eps, omega_0, gamma)`), Drude (`Drude(omega_p, gamma)`, the Lorentz pole with $`\omega_0 = 0`$ and $`\Delta\varepsilon\,\omega_0^2 \to \omega_p^2`$) and Debye (`Debye(delta_eps, tau)`) poles. Angular frequencies are in rad/s (`wakis.materials.EV` converts eV to rad/s) and $`\tau`$ in s.

**Sign convention.** Wakis transforms time signals with the kernel $`e^{-i\omega t}`$ (`DFTMonitor`, `GaussianSource.fourier_transform`), so phasors follow $`x(t) = \operatorname{Re}[X e^{+i\omega t}]`$ and a passive medium has $`\operatorname{Im}\varepsilon_r \le 0`$. Optical tables quoting $`\tilde n = n + i k`$ ($`k \ge 0`$) use the opposite convention; `eps_from_nk(n, k)` returns $`(n - ik)^2`$.

**Time-domain model.** Each pole has a polarization $`P_p`$ obeying an auxiliary differential equation (ADE) [Taflove & Hagness, 2005, ch. 9],

```math
\ddot P_p + \gamma_p \dot P_p + \omega_{0,p}^2 P_p = \varepsilon_0 \Delta\varepsilon_p\,\omega_{0,p}^2 E \quad\text{(Lorentz/Drude)},\qquad
\tau_p \dot P_p + P_p = \varepsilon_0 \Delta\varepsilon_p E \quad\text{(Debye)},
```

and enters Ampère's law as a polarization current:

```math
\varepsilon_0\varepsilon_\infty \dot E = \nabla\times H - J - \sigma E - \sum_p \dot P_p .
```

**Discretization.** The polarizations live on the same edges and integer time levels as $`E`$. Second-order poles use central differences at $`t^n`$, which gives the explicit update

```math
P^{n+1} = \alpha P^n + \xi P^{n-1} + \zeta E^n,\quad
\alpha = \frac{2-\omega_0^2\Delta t^2}{1+\gamma\Delta t/2},\;
\xi = \frac{\gamma\Delta t/2-1}{1+\gamma\Delta t/2},\;
\zeta = \frac{\varepsilon_0\Delta\varepsilon\,\omega_0^2\Delta t^2}{1+\gamma\Delta t/2},
```

the polarization form of the Lorentz ADE [Taflove & Hagness, 2005, ch. 9]. Debye poles and the conductivity use the trapezoidal (Crank–Nicolson) rule centred at $`t^{n+1/2}`$, $`P^{n+1} = \kappa P^n + \beta(E^{n+1}+E^n)`$ with $`\kappa = (1-\Delta t/2\tau)/(1+\Delta t/2\tau)`$ and $`\beta = \varepsilon_0\Delta\varepsilon\,(\Delta t/2\tau)/(1+\Delta t/2\tau)`$, so they impose no timestep restriction (unlike the explicit conductivity of non-dispersive materials, which requires $`\Delta t < \varepsilon/\sigma`$). Ampère's law at $`t^{n+1/2}`$,

```math
\varepsilon_0\varepsilon_\infty\frac{E^{n+1}-E^n}{\Delta t} = (\tilde C H)^{n+1/2} - J^n - \sigma\frac{E^{n+1}+E^n}{2} - \sum_p \frac{P_p^{n+1}-P_p^n}{\Delta t},
```

is then solved locally for $`E^{n+1}`$ (a scalar division per edge). In Wakis this is implemented as a correction applied after the unchanged non-dispersive step (any backend: standard, CPML, MKL, GPU, MPI): from the provisional $`E^\star`$ computed with the solver's $`\varepsilon_s`$, the curl contribution is recovered exactly as $`\Delta t(\tilde C H - J)/\varepsilon_0 = \varepsilon_{r,s}(E^\star - E^n)`$, so CPML and TFSF terms are carried along. Only the dispersive edges are touched (index arrays and a few auxiliary arrays per pole); non-dispersive simulations are unaffected.

**Interfaces and mixtures.** An edge with fill fraction $`w`$ gets the arithmetic mean $`\varepsilon_r^{\mathrm{eff}} = (1-w)\varepsilon_{r,\mathrm{bg}} + w\,\varepsilon_r(\omega)`$, which is again a pole model: $`\varepsilon_\infty \to (1-w)\varepsilon_{r,\mathrm{bg}} + w\varepsilon_\infty`$ and all pole strengths and $`\sigma`$ scaled by $`w`$. `add_dispersive_material` uses $`w = 1/2`$ for tangential edges lying on a box face (second-order interface treatment, as in the slab test of the flux monitors); STL solids use the subpixel volume fraction already used for `ieps`.

**Discrete permittivity.** With $`z = e^{i\omega\Delta t}`$ the scheme behaves exactly like a Yee scheme with the vacuum operator $`\tilde\Omega = 2\sin(\omega\Delta t/2)/\Delta t`$ in a medium of permittivity

```math
\varepsilon_d(\omega) = \varepsilon_\infty + \sum_{\mathrm{L}} \frac{\Delta\varepsilon\,\omega_0^2}{\omega_0^2-\tilde\Omega^2+i\gamma\sin(\omega\Delta t)/\Delta t}
+ \sum_{\mathrm{Deb}} \frac{\Delta\varepsilon}{1+2i\tau\tan(\omega\Delta t/2)/\Delta t}
+ \frac{\sigma\cos(\omega\Delta t/2)}{i\tilde\Omega\varepsilon_0},
```

returned by `DispersiveMaterial.epsilon_discrete(f, dt)`; $`\varepsilon_d = \varepsilon_r + O(\Delta t^2)`$.

**Stability.** For a lossless Drude pole the coupled Yee–ADE scheme is stable iff $`(\omega_p\Delta t/2)^2 + C^2 \le \varepsilon_\infty`$, and for a lossless Lorentz pole iff $`(\omega_0\Delta t/2)^2 \le (\varepsilon_\infty - C^2)/(\varepsilon_s - C^2)`$, with $`C = c\Delta t\sqrt{\sum_i \Delta x_i^{-2}} \le 1`$ the vacuum Courant number and $`\varepsilon_s = \varepsilon_\infty+\Delta\varepsilon`$ (Wakis derivation from the discrete dispersion relation $`\tilde\Omega^2\varepsilon_d = c^2\tilde K^2`$, requiring all roots on the unit circle for $`c^2\tilde K^2\Delta t^2/4 \in [0, C^2]`$). Damping only helps. For general multi-pole models, `DispersiveMaterial.is_stable(dt, courant)` evaluates the spectral radius of the single-mode amplification matrix over all grid wavenumbers; `add_dispersive_material` raises if the solver's $`\Delta t`$ is unstable. In practice the poles must be time-resolved ($`\omega_0\Delta t, \omega_p\Delta t \lesssim 1`$), which is always the case for optical metals meshed at a few nm; the default `cfln=0.5` leaves margin for strong poles (e.g. silicon's 0.3 µm Sellmeier pole requires $`\Delta t \lesssim 8\times10^{-17}`$ s).

**Material library and fitting** (`wakis/material_library.py`). `dispersive_lib` (populated by `wakis.material_library`) provides 62 canonical optical and RF dispersive materials (160 keys including lowercase chemical-formula and shorthand aliases). Metadata for any entry can be queried with `wakis.material_library.info(name)` (returning citation, model type, validity wavelength range in µm, relative RMS fit error if fitted, and ADE stability at the reference optical step $`\Delta t = 5\times10^{-17}`$ s / 50 as and Courant number $`C = 0.5`$), and all registered names can be listed with `wakis.material_library.list_materials(include_aliases=False, category=None)`. For uniaxial crystals (registered as `'<name> o'` and `'<name> e'`), `wakis.material_library.uniaxial_crystal(name, axis='z')` returns the $`(\varepsilon_x, \varepsilon_y, \varepsilon_z)`$ permutation of `(o, o, e)` for a crystal optic axis along `x`, `y`, or `z` (note that `SolverFIT3D.add_dispersive_material` and `wakis.tensor_dispersive` currently take a single scalar `DispersiveMaterial` per solid/box). A Sellmeier term $`B\lambda^2/(\lambda^2 - C^2)`$ is mapped to a lossless Lorentz pole with $`\Delta\varepsilon = B`$, $`\omega_0 = 2\pi c/C`$, $`\gamma=0`$. `fit_poles(f, eps, n_lorentz, n_drude, n_debye)` fits tabulated data from the CC0 `refractiveindex.info` database by nonlinear least squares on the relative complex error; every parameter is optimized through its logarithm, so the fitted model is passive ($`\operatorname{Im}\varepsilon_r\le 0`$ for all $`\omega`$) and causal by construction.

![Dispersive metals library vs source data](img/008_material_library_metals.png)

![Dispersive dielectrics and semiconductors library vs source data](img/008_material_library_dielectrics.png)

| Material (`aliases`) | Model | Range [µm] | Source | Fit error | Stability (`dt = 50 as`, `C = 0.5`) |
|---|---|---|---|---|---|
| `alas` (`aluminium arsenide`, `aluminum arsenide`) | Sellmeier | 0.56–2.2 | Fern & Onton, *J. Appl. Phys.* **42**, 3499 (1971) | — (formula) | Stable ($\Delta t_{\max}\approx 122$ as) |
| `aln e` (`aluminium nitride e`, `aluminum nitride e`) | Sellmeier | 0.22–5.0 | Pastrňák & Roskovcová, *Phys. Status Solidi* **14**, K5 (1966) | — (formula) | Stable ($\Delta t_{\max}\approx 158$ as) |
| `aln o` (`aluminium nitride o`, `aluminum nitride o`) | Sellmeier | 0.22–5.0 | Pastrňák & Roskovcová, *Phys. Status Solidi* **14**, K5 (1966) | — (formula) | Stable ($\Delta t_{\max}\approx 168$ as) |
| `aluminium` (`aluminum`, `al`, `aluminium rakic`, `al rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 88.5$ as) |
| `bab2o4 e` (`bbo e`, `beta-bab2o4 e`) | Sellmeier | 0.188–5.2 | Tamošauskas et al., *Opt. Mater. Express* **8**, 1410 (2018) | — (formula) | Stable ($\Delta t_{\max}\approx 57.2$ as) |
| `bab2o4 o` (`bbo o`, `beta-bab2o4 o`) | Sellmeier | 0.188–5.2 | Tamošauskas et al., *Opt. Mater. Express* **8**, 1410 (2018) | — (formula) | Unstable at 50 as (UV pole at 62.7 nm); stable for $\Delta t \le 43$ as |
| `beryllium` (`be`, `beryllium rakic`, `be rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 65.5$ as) |
| `bk7` (`nbk7`, `n-bk7`, `schott bk7`) | Sellmeier | 0.3–2.5 | SCHOTT Optical Glass Catalog (2017) | — (formula) | Stable ($\Delta t_{\max}\approx 57.2$ as) |
| `c-si` (`crystalline silicon`, `si green`) | Lorentz (fit) | 0.4–1.0 | Green & Keevers, *Prog. Photovolt.* **3**, 189 (1995) | 0.0025 | Stable ($\Delta t_{\max}\approx 72.1$ as) |
| `caco3 e` (`calcite e`) | Sellmeier | 0.204–2.172 | Ghosh, *Opt. Commun.* **163**, 95 (1999) | — (formula) | Stable ($\Delta t_{\max}\approx 81.2$ as) |
| `caco3 o` (`calcite o`) | Sellmeier | 0.204–2.172 | Ghosh, *Opt. Commun.* **163**, 95 (1999) | — (formula) | Stable ($\Delta t_{\max}\approx 108$ as) |
| `caf2` (`calcium fluoride`) | Sellmeier | 0.23–9.7 | Malitson, *Appl. Opt.* **2**, 1103 (1963) | — (formula) | Unstable at 50 as (UV pole at 50.3 nm); stable for $\Delta t \le 39$ as |
| `cawo4 e` (`calcium tungstate e`) | Sellmeier | 0.45–4.0 | Bond, *J. Appl. Phys.* **36**, 1674 (1965) | — (formula) | Stable ($\Delta t_{\max}\approx 77.5$ as) |
| `cawo4 o` (`calcium tungstate o`) | Sellmeier | 0.45–4.0 | Bond, *J. Appl. Phys.* **36**, 1674 (1965) | — (formula) | Stable ($\Delta t_{\max}\approx 76.5$ as) |
| `cdte` (`cadmium telluride`) | Sellmeier | 0.86–2.5 | Marple, *J. Appl. Phys.* **35**, 539 (1964) | — (formula) | Stable ($\Delta t_{\max}\approx 565$ as) |
| `cellulose` (—) | Sellmeier | 0.4368–1.052 | Sultanova et al., *Acta Phys. Pol. A* **116**, 585 (2009) | — (formula) | Stable ($\Delta t_{\max}\approx 66.5$ as) |
| `chromium` (`cr`, `chromium rakic`, `cr rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 81.2$ as) |
| `copper` (`cu`, `copper rakic`, `cu rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 88.5$ as) |
| `copper jc` (`cu jc`) | Lorentz–Drude (fit) | 0.4–0.8 | Johnson & Christy, *Phys. Rev. B* **6**, 4370 (1972) | 0.0850 | Stable ($\Delta t_{\max}\approx 345$ as) |
| `copper jc wide` (`cu jc wide`) | Lorentz–Drude (fit) | 0.3–1.94 | Johnson & Christy, *Phys. Rev. B* **6**, 4370 (1972) | 0.1179 | Stable ($\Delta t_{\max}\approx 225$ as) |
| `diamond` (`c`) | Sellmeier | 0.226–0.76 | Peter, *Z. Phys.* **15**, 358 (1923) | — (formula) | Unstable at 50 as (UV pole at 106 nm); stable for $\Delta t \le 42$ as |
| `fr4` (`fr-4`) | Debye (fit) | $1.50\times10^4$–$3.00\times10^6$ (0.1–20 GHz) | Djordjević et al., *IEEE Trans. EMC* **43**, 662 (2001) | 0.0013 | Unconditionally stable Crank–Nicolson Debye update ($C \le 1$) |
| `fused silica` (`sio2`, `silica`) | Sellmeier | 0.21–6.7 | Malitson, *J. Opt. Soc. Am.* **55**, 1205 (1965) | — (formula) | Stable ($\Delta t_{\max}\approx 51.2$ as) |
| `gaas` (`gallium arsenide`) | Sellmeier | 0.97–17.0 | Skauli et al., *J. Appl. Phys.* **94**, 6447 (2003) | — (formula) | Stable ($\Delta t_{\max}\approx 345$ as) |
| `gan e` (`gallium nitride e`) | Sellmeier | 0.35–10.0 | Barker & Ilegems, *Phys. Rev. B* **7**, 743 (1973) | — (formula) | Stable ($\Delta t_{\max}\approx 10$ fs) |
| `gan o` (`gallium nitride o`) | Sellmeier | 0.35–10.0 | Barker & Ilegems, *Phys. Rev. B* **7**, 743 (1973) | — (formula) | Stable ($\Delta t_{\max}\approx 245$ as) |
| `gap` (`gallium phosphide`) | Lorentz (fit) | 0.54–4.0 | Bond, *J. Appl. Phys.* **36**, 1674 (1965) | 0.0053 | Stable ($\Delta t_{\max}\approx 88.5$ as) |
| `germanium` (`ge`) | Sellmeier | 2.5–12.0 | Barnes & Piltch, *J. Opt. Soc. Am.* **69**, 178 (1979) | — (formula) | Stable ($\Delta t_{\max}\approx 455$ as) |
| `gold` (`au`, `gold rakic`, `au rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Unstable at 50 as (UV pole at 13.32 eV); stable for $\Delta t \le 47$ as |
| `gold jc` (`au jc`) | Lorentz–Drude (fit) | 0.4–0.8 | Johnson & Christy, *Phys. Rev. B* **6**, 4370 (1972) | 0.0445 | Stable ($\Delta t_{\max}\approx 340$ as) |
| `gold jc wide` (`au jc wide`) | Lorentz–Drude (fit) | 0.25–1.94 | Johnson & Christy, *Phys. Rev. B* **6**, 4370 (1972) | 0.0795 | Stable ($\Delta t_{\max}\approx 210$ as) |
| `inp` (`indium phosphide`) | Sellmeier | 0.95–10.0 | Pettit & Turner, *J. Appl. Phys.* **36**, 2081 (1965) | — (formula) | Stable ($\Delta t_{\max}\approx 585$ as) |
| `linbo3 e` (`lithium niobate e`) | Sellmeier | 0.4–5.0 | Zelmon et al., *J. Opt. Soc. Am. B* **14**, 3319 (1997) | — (formula) | Stable ($\Delta t_{\max}\approx 68.5$ as) |
| `linbo3 o` (`lithium niobate o`) | Sellmeier | 0.4–5.0 | Zelmon et al., *J. Opt. Soc. Am. B* **14**, 3319 (1997) | — (formula) | Stable ($\Delta t_{\max}\approx 65.5$ as) |
| `mgf2 e` (`magnesium fluoride e`) | Sellmeier | 0.2–7.0 | Dodge, *Appl. Opt.* **23**, 1980 (1984) | — (formula) | Unstable at 50 as (UV pole at 36.8 nm); stable for $\Delta t \le 30$ as |
| `mgf2 o` (`magnesium fluoride o`) | Sellmeier | 0.2–7.0 | Dodge, *Appl. Opt.* **23**, 1980 (1984) | — (formula) | Unstable at 50 as (UV pole at 43.4 nm); stable for $\Delta t \le 35$ as |
| `nickel` (`ni`, `nickel rakic`, `ni rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 72.1$ as) |
| `palladium` (`pd`, `palladium rakic`, `pd rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 108$ as) |
| `platinum` (`pt`, `platinum rakic`, `pt rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Unstable at 50 as (UV pole at 9.249 eV); stable for $\Delta t \le 49$ as |
| `pmma` (`polymethyl methacrylate`, `acrylic`) | Sellmeier | 0.4368–1.052 | Sultanova et al., *Acta Phys. Pol. A* **116**, 585 (2009) | — (formula) | Stable ($\Delta t_{\max}\approx 65.5$ as) |
| `polycarbonate` (`pc`) | Sellmeier | 0.4368–1.052 | Sultanova et al., *Acta Phys. Pol. A* **116**, 585 (2009) | — (formula) | Stable ($\Delta t_{\max}\approx 81.2$ as) |
| `polystyrene` (`ps`) | Sellmeier | 0.4368–1.052 | Sultanova et al., *Acta Phys. Pol. A* **116**, 585 (2009) | — (formula) | Stable ($\Delta t_{\max}\approx 78.5$ as) |
| `quartz e` (`crystalline sio2 e`, `sio2 e`) | Sellmeier | 0.198–2.0531 | Ghosh, *Opt. Commun.* **163**, 95 (1999) | — (formula) | Stable ($\Delta t_{\max}\approx 74.5$ as) |
| `quartz o` (`crystalline sio2 o`, `sio2 o`) | Sellmeier | 0.198–2.0531 | Ghosh, *Opt. Commun.* **163**, 95 (1999) | — (formula) | Stable ($\Delta t_{\max}\approx 74.5$ as) |
| `ro4350b` (`rogers ro4350b`) | Debye (fit) | $1.50\times10^4$–$3.00\times10^6$ (0.1–20 GHz) | Rogers Corp. / Djordjević et al., *IEEE Trans. EMC* **43**, 662 (2001) | 0.0003 | Unconditionally stable Crank–Nicolson Debye update ($C \le 1$) |
| `sapphire e` (`al2o3 e`) | Sellmeier | 0.2–5.0 | Malitson & Dodge, *J. Opt. Soc. Am.* **62**, 1405 (1972) | — (formula) | Unstable at 50 as (UV pole at 74.0 nm); stable for $\Delta t \le 43$ as |
| `sapphire o` (`al2o3 o`) | Sellmeier | 0.2–5.0 | Malitson & Dodge, *J. Opt. Soc. Am.* **62**, 1405 (1972) | — (formula) | Unstable at 50 as (UV pole at 72.7 nm); stable for $\Delta t \le 43$ as |
| `si3n4` (`silicon nitride`, `sin`, `si3n4 luke`) | Sellmeier | 0.31–5.504 | Luke et al., *Opt. Lett.* **40**, 4823 (2015) | — (formula) | Stable ($\Delta t_{\max}\approx 72.1$ as; IR pole at 1239.8 µm is benign) |
| `si3n4 philipp` (`silicon nitride philipp`) | Sellmeier | 0.207–1.24 | Philipp, *J. Electrochem. Soc.* **120**, 295 (1973) | — (formula) | Stable ($\Delta t_{\max}\approx 76.5$ as) |
| `silicon` (`si`) | Sellmeier | 1.357–11.04 | Salzberg & Villa, *J. Opt. Soc. Am.* **47**, 244 (1957) | — (formula) | Stable ($\Delta t_{\max}\approx 72.1$ as; IR pole at 1104 µm is benign) |
| `silver` (`ag`, `silver rakic`, `ag rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Unstable at 50 as (UV pole at 20.29 eV); stable for $\Delta t \le 38$ as |
| `silver jc` (`ag jc`) | Lorentz–Drude (fit) | 0.4–0.8 | Johnson & Christy, *Phys. Rev. B* **6**, 4370 (1972) | 0.0095 | Stable ($\Delta t_{\max}\approx 245$ as) |
| `silver jc wide` (`ag jc wide`) | Lorentz–Drude (fit) | 0.3–1.94 | Johnson & Christy, *Phys. Rev. B* **6**, 4370 (1972) | 0.0986 | Stable ($\Delta t_{\max}\approx 268$ as) |
| `tio2 ald` (`titanium dioxide ald`) | Lorentz (fit) | 0.4–1.69 | Sarkar et al., *ACS Appl. Mater. Interfaces* **11**, 13752 (2019) | 0.0001 | Stable ($\Delta t_{\max}\approx 88.5$ as) |
| `tio2 e` (`rutile e`) | Sellmeier | 0.43–1.53 | DeVore, *J. Opt. Soc. Am.* **41**, 416 (1951) | — (formula) | Stable ($\Delta t_{\max}\approx 315$ as) |
| `tio2 o` (`rutile o`) | Sellmeier | 0.43–1.53 | DeVore, *J. Opt. Soc. Am.* **41**, 416 (1951) | — (formula) | Stable ($\Delta t_{\max}\approx 285$ as) |
| `titanium` (`ti`, `titanium rakic`, `ti rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 65.5$ as) |
| `tungsten` (`w`, `tungsten rakic`, `w rakic`) | Lorentz–Drude (Rakić) | 0.2–12.4 | Rakić et al., *Appl. Opt.* **37**, 5271 (1998) | — (formula) | Unstable at 50 as (UV pole at 7.498 eV); stable for $\Delta t \le 43$ as |
| `y2o3` (`yttria`) | Sellmeier | 0.25–9.6 | Nigara, *Jpn. J. Appl. Phys.* **7**, 404 (1968) | — (formula) | Stable ($\Delta t_{\max}\approx 78.5$ as) |
| `yag` (`y3al5o12`) | Sellmeier | 0.4–5.0 | Zelmon et al., *Appl. Opt.* **37**, 4933 (1998) | — (formula) | Stable ($\Delta t_{\max}\approx 54.5$ as) |
| `zns` (`zinc sulfide`) | Sellmeier | 0.405–13.0 | Debenham, *Appl. Opt.* **23**, 2238 (1984) | — (formula) | Stable ($\Delta t_{\max}\approx 685$ as) |
| `znse` (`zinc selenide`) | Sellmeier | 0.54–18.2 | Connolly et al., *Proc. SPIE* **0181**, 141 (1979) | — (formula) | Stable ($\Delta t_{\max}\approx 94.5$ as) |

**Validation** (`tests/test_025_dispersive.py`, `tests/test_057_material_library.py`): Lorentz, Drude (across the plasma edge) and conductive Debye slabs reproduce the analytic Fabry–Pérot reflectance and transmittance with $`\varepsilon(\omega)`$ to $`<10^{-2}`$ (Drude: $`2\times10^{-3}`$) with second-order convergence in the cell size; a spatially uniform field reproduces $`\varepsilon_d(\omega)`$ to $`10^{-8}`$; the stability check matches the closed-form limits; a lossless Lorentz medium stays bounded for $`4\times10^4`$ steps; fits recover generating parameters to $`10^{-6}`$; all 62 library entries match their source formulas ($`\le 10^{-6}`$ relative in $`n`$) or source tabulated data ($`\le`$ stated fit error) at $`\ge 20`$ wavelengths across their validity ranges, fail under a 1% perturbation of their dominant pole coefficient, and satisfy passivity ($`\operatorname{Im}\varepsilon\le 0`$) everywhere.

References:
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), ch. 9.
- A. D. Rakić, A. B. Djurišić, J. M. Elazar and M. L. Majewski, "Optical properties of metallic films for vertical-cavity optoelectronic devices", *Appl. Opt.* **37**, 5271–5283 (1998), [doi:10.1364/AO.37.005271](https://doi.org/10.1364/AO.37.005271).
- P. B. Johnson and R. W. Christy, "Optical constants of the noble metals", *Phys. Rev. B* **6**, 4370–4379 (1972), [doi:10.1103/PhysRevB.6.4370](https://doi.org/10.1103/PhysRevB.6.4370).
- I. H. Malitson, "Interspecimen comparison of the refractive index of fused silica", *J. Opt. Soc. Am.* **55**, 1205–1208 (1965), [doi:10.1364/JOSA.55.001205](https://doi.org/10.1364/JOSA.55.001205).
- C. D. Salzberg and J. J. Villa, "Infrared refractive indexes of silicon, germanium and modified selenium glass", *J. Opt. Soc. Am.* **47**, 244–246 (1957).
- M. A. Green and M. J. Keevers, "Optical properties of intrinsic silicon at 300 K", *Prog. Photovolt.: Res. Appl.* **3**, 189–192 (1995).
- T. Skauli et al., "Improved dispersion relations for GaAs and applications to nonlinear optics", *J. Appl. Phys.* **94**, 6447–6455 (2003).
- K. Luke, Y. Okawachi, M. R. E. Lamont, A. L. Gaeta and M. Lipson, "Broadband mid-infrared frequency comb generation in a $\mathrm{Si_3N_4}$ microresonator", *Opt. Lett.* **40**, 4823–4826 (2015).
- H. R. Philipp, "Optical properties of silicon nitride", *J. Electrochem. Soc.* **120**, 295–300 (1973).
- N. Sultanova, S. Kasarova and I. Nikolov, "Dispersion properties of optical polymers", *Acta Phys. Pol. A* **116**, 585–587 (2009).
- G. Tamošauskas, G. Beresnevičius, D. Gadonas and A. Dubietis, "Transmittance and phase matching of BBO crystal in the 3–5 µm range", *Opt. Mater. Express* **8**, 1410–1418 (2018).
- D. E. Zelmon, D. L. Small and D. Jundt, "Infrared corrected Sellmeier coefficients for congruently grown lithium niobate", *J. Opt. Soc. Am. B* **14**, 3319–3322 (1997).
- G. Ghosh, "Dispersion-equation coefficients for the refractive index and birefringence of calcite and quartz crystals", *Opt. Commun.* **163**, 95–102 (1999).
- I. H. Malitson and M. J. Dodge, "Refractive index and birefringence of synthetic sapphire", *J. Opt. Soc. Am.* **62**, 1405 (1972).
- A. R. Djordjević, R. M. Biljić, V. D. Likar-Smiljanić and T. K. Sarkar, "Wideband frequency-domain characterization of FR-4 and time-domain causality", *IEEE Trans. Electromagn. Compat.* **43**, 662–667 (2001).

#### 🧲 Dispersive permeability

Soft ferrites (NiZn, MnZn), magnetic metamaterials and RF absorbers exhibit a frequency-dependent, lossy and possibly anisotropic permeability $\mu(\omega)$. `DispersiveMaterial` models diagonal magnetic dispersion alongside (or independently of) electric dispersion via `mu_inf`, `mu_poles`, and `sigma_m`:

```math
\mu_r(\omega) = \mu_\infty + \sum_p \chi_{m,p}(\omega) + \frac{\sigma_m}{i\omega\mu_0},
\qquad
\chi_m^{\mathrm{L}}(\omega) = \frac{\Delta\mu\,\omega_0^2}{\omega_0^2-\omega^2+i\gamma\omega},\quad
\chi_m^{\mathrm{D}}(\omega) = -\frac{\omega_p^2}{\omega^2-i\gamma\omega},\quad
\chi_m^{\mathrm{Deb}}(\omega) = \frac{\Delta\mu}{1+i\omega\tau},
```

using the same pole classes (`Lorentz(delta_eps, omega_0, gamma)`, `Drude(omega_p, gamma)`, `Debye(delta_eps, tau)`), where `delta_eps` represents the magnetic susceptibility strength $\Delta\mu$ when passed in `mu_poles`, and $\sigma_m$ $[\Omega/\text{m}]$ is the magnetic conductivity.

**Time-domain model and exact duality with the electric ADE.** Each magnetic pole introduces a reduced magnetization $m_p$ ($M_p = \mu_0 m_p$, with the same units $[\text{A/m}]$ as $H$) obeying

```math
\ddot m_p + \gamma_p \dot m_p + \omega_{0,p}^2 m_p = \Delta\mu_p\,\omega_{0,p}^2 H \quad\text{(Lorentz/Drude)},\qquad
\tau_p \dot m_p + m_p = \Delta\mu_p H \quad\text{(Debye)},
```

which enters Faraday's law as a magnetization current:

```math
\mu_0\mu_\infty \dot H = -\nabla\times E - M_{\mathrm{src}} - \sigma_m H - \mu_0 \sum_p \dot m_p .
```

On the staggered Yee/FIT grid, $H$ and $m_p$ live on dual-grid edges and half-integer time levels $t^{n-1/2}$. Discretizing by exact duality with `_ade_coefficients` ($E^n \to H^{n-1/2}$, $\varepsilon_\infty \to \mu_\infty$, $\sigma/\varepsilon_0 \to \sigma_m/\mu_0$) — explicit central differences at $t^{n-1/2}$ for Lorentz/Drude poles and the Crank–Nicolson trapezoidal rule centred at $t^n$ for Debye poles and $\sigma_m$ — yields

```math
m^{n+1/2} = \alpha m^{n-1/2} + \xi m^{n-3/2} + \zeta H^{n-1/2},\qquad
m_{\mathrm{Deb}}^{n+1/2} = \kappa m_{\mathrm{Deb}}^{n-1/2} + \beta\left(H^{n+1/2}+H^{n-1/2}\right),
```

with $\alpha = (2-\omega_0^2\Delta t^2)/(1+\gamma\Delta t/2)$, $\xi = (\gamma\Delta t/2-1)/(1+\gamma\Delta t/2)$, $\zeta = \Delta\mu\,\omega_0^2\Delta t^2/(1+\gamma\Delta t/2)$, $\kappa = (1-\Delta t/2\tau)/(1+\Delta t/2\tau)$, and $\beta = \Delta\mu(\Delta t/2\tau)/(1+\Delta t/2\tau)$. From the provisional $H^\star$ produced by the unmodified non-dispersive $H$ step (with solver inverse permeability $\mu_s^{-1}$, including any impressed magnetic current $M_{\mathrm{src}}$ and TFSF terms), the curl contribution is recovered locally as $-\Delta t(\nabla\times E + M_{\mathrm{src}})/\mu_0 = \mu_{r,s}(H^\star - H^{n-1/2})$ and corrected in place before the $E$ update (and before ` _mpi_communicate(self.H)` in MPI runs so halo exchanges carry the physical $H^{n+1/2}$).

**Dual-grid registration and diagonal anisotropy.** Dual edges have their own staggered coordinates: $H_x$ at $(x_i, y_j+\Delta y_j/2, z_k+\Delta z_k/2)$, $H_y$ at $(x_i+\Delta x_i/2, y_j, z_k+\Delta z_k/2)$, and $H_z$ at $(x_i+\Delta x_i/2, y_j+\Delta y_j/2, z_k)$. `add_dispersive_material(material, center, size)` selects dual edges inside the box and assigns weight $w = 1/2$ to tangential $H$ edges lying on a box face. Diagonal anisotropy is specified by passing a 3-tuple `mu_inf=(mu_x, mu_y, mu_z)`, a dictionary `mu_poles={'x': [...], 'y': [...], 'z': [...]}`, and/or a 3-tuple `sigma_m=(sigma_mx, sigma_my, sigma_mz)`; each active $H$ component then forms its own ADE group.

**Discrete permeability and conserved energy.** Substituting a harmonic plane wave $H^{n-1/2} \propto e^{i\omega(n-1/2)\Delta t}$ gives the exact discrete permeability (`DispersiveMaterial.mu_discrete(f, dt)`):

```math
\mu_d(\omega) = \mu_\infty + \sum_{\mathrm{L}} \frac{\Delta\mu\,\omega_0^2}{\omega_0^2-\tilde\Omega^2+i\gamma\sin(\omega\Delta t)/\Delta t}
+ \sum_{\mathrm{Deb}} \frac{\Delta\mu}{1+2i\tau\tan(\omega\Delta t/2)/\Delta t}
+ \frac{\sigma_m\cos(\omega\Delta t/2)}{i\tilde\Omega\mu_0},
```

which satisfies $\mu_d(\omega) = \mu_r(\omega) + O(\Delta t^2)$ and equals `epsilon_discrete(f, dt)` of the dual electric material to machine precision. In a closed PEC cavity with a Lorentz-$\mu$ medium, the exact discrete quadratic energy

```math
\mathcal{E}^n = \frac{1}{2}\langle E^n, M_E E^n\rangle + \frac{1}{2}\langle H^{n+1/2}, M_H\mu_\infty H^{n-1/2}\rangle
+ \frac{1}{2\Delta\mu\,\omega_0^2}\left\langle\frac{m^{n+1/2}-m^{n-1/2}}{\Delta t}, M_H\frac{m^{n+1/2}-m^{n-1/2}}{\Delta t}\right\rangle
+ \frac{1}{2\Delta\mu}\langle m^{n+1/2}, M_H m^{n-1/2}\rangle,
```

with $M_E = \operatorname{diag}(L\tilde A/\varepsilon)$ and $M_H = \operatorname{diag}(\mu_0 A\tilde L)$, satisfies the exact one-step energy balance

```math
\mathcal{E}^n - \mathcal{E}^{n-1} = -\frac{\gamma\Delta t}{\Delta\mu\,\omega_0^2}\left\langle \frac{m^{n+1/2}-m^{n-3/2}}{2\Delta t}, M_H \frac{m^{n+1/2}-m^{n-3/2}}{2\Delta t}\right\rangle \le 0,
```

conserving $\mathcal{E}^n$ to round-off ($\sim 10^{-14}$) when $\gamma = 0$ and decaying monotonically at every step when $\gamma > 0$.

**Joint electric–magnetic stability.** In a medium with both electric and magnetic poles, `DispersiveMaterial.is_stable(dt, courant)` builds the companion amplification matrix of a plane wave at normalized grid wavenumber $s = c\Delta t|\tilde{\mathbf{K}}|/2 \in [0, C]$ coupling $(E, P_{\mathrm{L}}, P_{\mathrm{L}}^{\mathrm{old}}, P_{\mathrm{Deb}})$ and $(H, m_{\mathrm{L}}, m_{\mathrm{L}}^{\mathrm{old}}, m_{\mathrm{Deb}})$ across one full step $\mathbf{y}^{n+1} = \mathbf{M}_{\mathrm{E}}^{-1}\mathbf{N}_{\mathrm{E}}\mathbf{M}_{\mathrm{H}}^{-1}\mathbf{N}_{\mathrm{H}}\mathbf{y}^n$, checking all three polarization pairs $(E_a, H_b)$ when the medium is diagonally anisotropic. For a purely magnetic material this reduces to the exact dual of the electric stability condition.

**Natural ferromagnetic resonance and Snoek's law.** In an unmagnetized polycrystalline ferrite (such as NiZn or MnZn ferrite tiles used in accelerator cavities and RF loads), internal anisotropy fields $H_a$ provide a restoring torque on the domain magnetization $M_s$. Small-signal precession around $H_a$ is governed by the linearized Landau–Lifshitz–Gilbert equation averaged over random grain orientations, which takes the Lorentz form above with resonance frequency $\omega_0 = \gamma_g\mu_0 H_a$ ($f_r = \omega_0/2\pi$) and static susceptibility $\Delta\mu = \mu_s - \mu_\infty = \frac{2}{3}M_s/H_a$. Eliminating the anisotropy field $H_a$ yields **Snoek's law** [Snoek, 1948]:

```math
(\mu_s - 1)\, f_r = \frac{2}{3}\frac{\gamma_g \mu_0 M_s}{2\pi},
```

where $\gamma_g/(2\pi) \approx 28\ \text{GHz/T}$ is the electron gyromagnetic ratio. Because saturation magnetization $\mu_0 M_s$ is bounded by material chemistry ($\sim 0.3\text{–}0.5\ \text{T}$ in spinels), increasing the low-frequency permeability $\mu_s$ through composition or sintering necessarily lowers the natural resonance frequency $f_r$ at which magnetic losses $-\mu''(f)$ peak. At lower frequencies where domain-wall relaxation dominates over spin precession, the overdamped limit ($\omega_0\to\infty$ with $\gamma/\omega_0^2 = \tau$) reduces to the Debye pole (`Debye(delta_mu, tau)`).

| Lorentz ferrite $\mu'(f), -\mu''(f)$ and Snoek's limit | Ferrite slab $R(f), T(f)$ vs analytic transfer matrix |
| --- | --- |
| ![](img/dispersive_mu_lorentz_ferrite.png) | ![](img/dispersive_mu_slab_rt.png) |

**Adjoint transposition.** Because the magnetic ADE correction is local, linear and explicit, its exact conjugate transpose (`_DispersiveTranspose(..., field="H", prefix="m", s_key="mu_s")`) is applied in `AdjointStepper._base_step` between the reversed $E$ half-step and the reversed $H$ half-step. The one-step dot-product identity $\langle U x, y\rangle = \langle x, U^H y\rangle$ holds to $\sim 10^{-14}$ across PEC, CPML and complex Bloch boundaries.

**Limits & failure modes:**
- **No gyrotropic (off-diagonal Polder tensor) response:** Biased ferrites under an external DC magnetic field $\mathbf{H}_0$ have a non-reciprocal, antisymmetric permeability tensor $\boldsymbol{\mu}(\omega)$ with off-diagonal $\pm i\kappa(\omega)$ coupling $H_x \leftrightarrow H_y$. `DispersiveMaterial` only supports diagonal tensors ($\mu_{xx}, \mu_{yy}, \mu_{zz}$).
- **No saturation, hysteresis, or nonlinearity:** The ADE updates are strictly linear in $H$; B–H curve saturation, remanence, and power-dependent FMR linewidth broadening are not modelled.
- **No subpixel (Kottke) averaging of $\mu$ yet:** For STL solids with `conformal='all'` or `'tensor'`, subcell harmonic/arithmetic tensor averaging is currently implemented for $\varepsilon$ only. When a solid has `material.has_magnetic`, Wakis emits a `UserWarning` and falls back to plain cell-volume-fraction weighting on $H$.
- **Unsupported steppers in Milestone A:** `scheme='tete'`, `fused=True` (fused GPU kernels), and `SubgridFIT2D` raise `NotImplementedError` when a magnetic dispersive material is registered.

**Validation** (`tests/test_056_dispersive_mu.py`, `examples/008_dispersive_mu_slab.py`): `mu_discrete` and `is_stable` agree with the dual electric material to $10^{-14}$; a spatially uniform magnetic current reproduces $\mu_d(\omega)$ to $10^{-8}$; Lorentz-$\mu$, Debye-$\mu$ (with $\sigma_m$), and mixed $(\varepsilon(\omega), \mu(\omega))$ slabs match the exact transfer-matrix reflectance and transmittance with second-order grid convergence; an impedance-matched $\varepsilon(\omega) = \mu(\omega)$ slab suppresses $|R|$ by orders of magnitude with $O(\Delta z)$ dual-grid interface convergence; a diagonal $\mu_{xx}(\omega)$ slab affects only the polarization with $H\parallel\hat{\mathbf{x}}$ while the orthogonal polarization matches vacuum to $10^{-14}$; a lossless Lorentz-$\mu$ PEC cavity conserves the discrete energy $\mathcal{E}^n$ to $<10^{-12}$ over $10^4$ steps and splits each bare cavity mode into two branches matching $k_{mnp}^2 = (\tilde\Omega/c)^2\mu_d(\omega)$ via `harminv` to $<10^{-4}$; adjoint dot-product tests reach $10^{-14}$ and design gradients match finite differences to $<10^{-5}$.

References:
- J. L. Snoek, "Dispersion and absorption in magnetic ferrites at frequencies above one Mc/s", *Physica* **14**(4), 207–217 (1948), [doi:10.1016/0031-8914(48)90038-X](https://doi.org/10.1016/0031-8914(48)90038-X).
- D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley (2012), Ch. 9 (ferrite materials and gyromagnetic resonance).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), Ch. 9.

### 🔋 Lumped elements, discrete ports and S-parameters

**Lumped elements.** `LumpedElement(component, center, size, R, L, C)` places a resistor, inductor and/or capacitor (in parallel) across a gap between two conductors. It occupies a box of primary edges along `component`: edges along the axis are in series, edges side by side are in parallel. With $`\ell`$ the gap length and $`A`$ the cross-section of the box (so that $`\ell A = \sum_e \Delta l_e \Delta \tilde A_e`$ over the edges, with $`\Delta l_e`$ the primary edge length and $`\Delta \tilde A_e`$ the dual face area), the element is the uniform block material

```math
\sigma = \frac{\ell}{R A}, \qquad \varepsilon_C = \frac{C \ell}{A}, \qquad \frac{\partial J_L}{\partial t} = \Gamma E, \quad \Gamma = \frac{\ell}{L A},
```

whose voltage $`V = -\sum_e g_e E_e`$, with $`g_e = \Delta l_e \Delta \tilde A_e / A`$, and current reproduce $`I = V/R + \frac{1}{L}\int V dt + C\, dV/dt`$ [Piket-May et al., 1994; Taflove & Hagness, 2005]. $`V`$ is the potential of the high-coordinate end of the gap minus the low end. On each element edge the update of Ampère's law becomes

```math
(\varepsilon + \varepsilon_C)\frac{E^{n+1} - E^n}{\Delta t} = (\tilde{C} H)^{n+1/2} - J^{n+1/2} - \sigma \frac{E^{n+1} + E^n}{2} - J_L^{n+1/2}, \qquad J_L^{n+1/2} = J_L^{n-1/2} + \Delta t\, \Gamma E^n .
```

The resistive current is averaged in time (semi-implicit), which is stable for any $`R`$; the explicit form $`\sigma E^n`$ is unstable once $`\sigma \Delta t / \varepsilon > 2`$, which is reached by ordinary resistors in millimetre cells. Solving for $`E^{n+1}`$ and writing $`E^* = E^n + \Delta t\,\varepsilon^{-1}(\tilde{C}H - J)`$ for the result of the unmodified solver step:

```math
E^{n+1} = a\, E^n + b\,(E^* - E^n), \qquad \alpha = \frac{\sigma \Delta t}{2(\varepsilon + \varepsilon_C)}, \quad a = \frac{1-\alpha}{1+\alpha}, \quad b = \frac{\varepsilon}{(\varepsilon + \varepsilon_C)(1+\alpha)} .
```

Wakis implements this as a local, linear correction applied by the element right after `one_step` (`post_step`), while $`J_L`$ and any source current enter the solver's `J` before the step (`update`). The step functions themselves are untouched, so the element works with every backend (standard, MKL, CPML, GPU). The inductor update is explicit, like a Drude current; it is stable while $`\Delta t \sqrt{\Gamma/\varepsilon} \ll 2`$, which holds for nanohenry inductors in millimetre cells. The parallel elements are an adaptation to the FIT edge formulation; series RLC branches are not implemented.

**Discrete port.** `LumpedPort(src_time, component, center, size, impedance=Z0, amplitude=V_s)` is a resistor $`Z_0`$ in parallel with a soft current source $`I_s(t) = V_s s(t)/Z_0`$ (Norton form of a voltage source with internal impedance $`Z_0`$). The port records the time-centred voltage $`\bar V^{n+1/2} = (V^n + V^{n+1})/2`$ and the current delivered into the structure out of the positive terminal, $`I^{n+1/2} = I_s^{n+1/2} - \bar V^{n+1/2}/Z_0`$, both at $`t_{n+1/2}`$. These are the exact discrete charges flowing through the source and resistor, so charge is conserved and the displacement current of the gap cell is attributed to the structure; with this choice, the impedance of a uniform line seen from a port node is $`Z/\cos(\beta\Delta z/2)`$, i.e. second-order accurate. Their Fourier transforms $`X(f) = \sum_n X^{n+1/2} e^{-2\pi i f t_{n+1/2}} \Delta t`$ give

```math
Z_\text{in} = \frac{V}{I}, \qquad a = \frac{V + Z_0 I}{2\sqrt{Z_0}}, \qquad b = \frac{V - Z_0 I}{2\sqrt{Z_0}}, \qquad S_{11} = \frac{b}{a} = \frac{Z_\text{in} - Z_0}{Z_\text{in} + Z_0},
```

the power waves of Kurokawa (1965) for a real reference impedance; $`|a|^2 - |b|^2`$ is the power delivered to the structure. By construction $`a = \sqrt{Z_0}\, I_s / 2`$, the wave launched by the source. For $`N`$ ports, `wakis.sparameters.s_matrix` runs $`N`$ simulations, each driving one port $`j`$ while the others are passive matched terminations, and returns $`S_{ij} = b_i / a_j`$. All quantities are plain arrays computed from the recorded time series by the formulas above.

**Touchstone.** `write_touchstone` and `read_touchstone` store S-parameters in the Touchstone v1 `.sNp` format (frequency in Hz, real/imaginary pairs, two-port order $`S_{11}, S_{21}, S_{12}, S_{22}`$, one matrix row per line for more ports); `to_skrf_network` converts to a scikit-rf `Network` when scikit-rf is installed.

**Energy-decay stopping criterion.** `emsolve(Nt, ..., stop_when_energy_decayed=1e-4)` stops once all sources have ended (`end_time`) and the field energy

```math
W = \frac12 \sum_e \varepsilon_e E_e^2 \Delta l_e \Delta\tilde A_e + \frac12 \sum_f \mu_f H_f^2 \Delta \tilde l_f \Delta A_f
```

has decayed below the given fraction of its maximum (-40 dB here), as the steady-state energy criterion of commercial FIT solvers. Truncating the DFT then changes the spectra by a relative amount of order $`\sqrt{W/W_\text{max}}`$ or less.

**Validation** (`tests/test_022_lumped_ports.py`): a port in the middle of a matched parallel-plate line ($`Z = \eta_0 d/w`$) measures $`Z_\text{in} = Z/2`$ to 0.5% at 30 cells per wavelength and the discrete-line value $`Z/(2\cos(\beta\Delta z/2))`$ to 0.2%; shunt resistors from $`Z/1000`$ to $`10Z`$ give $`\Gamma = (R\|Z - Z)/(R\|Z + Z)`$ to $`1.3\times10^{-3}`$; de-embedded inductors and capacitors match $`j\omega L`$ and $`1/(j\omega C)`$ to 1%; a parallel LC tank is transparent at $`1/(2\pi\sqrt{LC})`$; a two-port S-matrix matches the ABCD-matrix result and is reciprocal; the -40 dB criterion stops after 1/8 of the steps with a $`3\times10^{-5}`$ change in $`Z_\text{in}`$.

References:
- M. Piket-May, A. Taflove and J. Baron, "FD-TD modeling of digital signal propagation in 3-D circuits with passive and active loads", *IEEE Trans. Microw. Theory Techn.* **42**(8), 1514 (1994), [doi:10.1109/22.297814](https://doi.org/10.1109/22.297814).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005).
- K. Kurokawa, "Power waves and the scattering matrix", *IEEE Trans. Microw. Theory Techn.* **13**(2), 194 (1965), [IEEE Xplore 1125964](https://ieeexplore.ieee.org/document/1125964).
- Touchstone File Format Specification, Rev. 1.1, EIA/IBIS Open Forum (2002).

### 🔀 Magnetic currents, waveguide modes and mode ports

#### Magnetic current sources: `MagneticCurrentSource`

An impressed magnetic current density $`\mathbf{M}`$ [V/m²] enters Faraday's law as the dual of $`\mathbf{J}`$ in Ampère's law [Harrington, 1961]:

```math
\mu\,\partial_t \mathbf{H} = -\nabla\times\mathbf{E} - \mathbf{M},
\qquad
\widehat{\mathbf{h}}^{\,n+1/2} = \widehat{\mathbf{h}}^{\,n-1/2} - \Delta t\, \mathbf{M}_{\mu}^{-1}\left(\mathbf{C}\,\widehat{\mathbf{e}}^{\,n} + \mathbf{m}_s^{\,n}\right).
```

The leapfrog H update from $`(n-\tfrac12)\Delta t`$ to $`(n+\tfrac12)\Delta t`$ is centred at $`n\Delta t`$, so $`\mathbf{M}`$ is sampled at $`t = n\Delta t`$ (the time passed to `source.update`), whereas $`\mathbf{J}`$ is sampled at $`t + \Delta t/2`$. $`\mathbf{M}`$ lives on the H samples (on the node along its own direction, at cell midpoints transversally). `MagneticCurrentSource` mirrors `CurrentSource`: the amplitude is integrated over the zero-size directions with the dual edge length along the current and the primary widths transversally, so a point, line, sheet and volume source have units of V m, V, V/m and V/m². `solver.M` is allocated by the first magnetic source; otherwise the H update is unchanged.

**Huygens sheets.** By the equivalence principle [Harrington, 1961; Taflove & Hagness, 2005, Ch. 5], the surface currents $`\mathbf{K} = \hat{\mathbf{n}}\times\mathbf{H}_{inc}`$ and $`\mathbf{M}_s = -\hat{\mathbf{n}}\times\mathbf{E}_{inc}`$ on a surface radiate the incident field on the side $`\hat{\mathbf{n}}`$ points to and cancel it on the other side. On the staggered grid this is exactly the total-field/scattered-field correction: $`\mathbf{K}`$ sits on the E plane $`z_0`$ and carries $`\mathbf{H}_{inc}`$ of the H plane $`z_0 - \Delta z/2`$ at time $`t+\Delta t/2`$, and $`\mathbf{M}_s`$ sits on that H plane and carries $`\mathbf{E}_{inc}(z_0, t)`$. For a plane wave $`E_x = s(t - z/c)`$ along $`+z`$ this gives $`K_x(t) = -s(t + \Delta t/2 + \Delta z/2c)/\eta_0`$ and $`M_{s,y}(t) = -s(t)`$. `tests/test_023_modes.py` checks that such a sheet radiates a broadband pulse with backward/forward flux below $`10^{-3}`$ (observed: $`\sim10^{-11}`$–$`10^{-9}`$ with CPML, $`\le 3\times10^{-6}`$ with Mur ABC, limited by the boundary reflection) for 35–170 cells per wavelength.

#### Waveguide mode solver: `solve_modes`

For a guide that is uniform along the normal $`a`$ of a grid plane (transverse axes $`b, c`$ with $`\hat b\times\hat c = \hat a`$), fields of the 3D scheme vary as $`e^{i(\omega t - \beta a)}`$. The forward difference of a sample on the $`a`$-nodes and the backward difference of a sample on the $`a`$-midpoints then both reduce to $`-i\tilde\beta`$, with

```math
\tilde\beta = \frac{2}{\Delta a}\sin\frac{\beta\Delta a}{2},\qquad
\tilde\omega = \frac{2}{\Delta t}\sin\frac{\omega\Delta t}{2},
```

when the half-cell phase is absorbed in the amplitudes of the midpoint samples ($`E_a`$, $`H_b`$, $`H_c`$), and the leapfrog time derivative reduces to $`i\tilde\omega`$ [Taflove & Hagness, 2005, Ch. 4]. With $`U_b, U_c`$ the primary forward differences (node to midpoint, divided by $`L`$) and $`V_b, V_c`$ the dual backward differences (divided by $`\tilde L`$), exactly as in the curl matrices $`\mathbf{C}`$ and $`\widetilde{\mathbf{C}}`$, eliminating $`E_a = (V_b H_c - V_c H_b)/(i\tilde\omega\varepsilon_a)`$ and $`H_a = -(U_b E_c - U_c E_b)/(i\tilde\omega\mu_a)`$ gives

```math
\tilde\beta\begin{pmatrix}H_b\\H_c\end{pmatrix} = Q\begin{pmatrix}E_b\\E_c\end{pmatrix},\quad
Q = \frac{1}{\tilde\omega}\begin{pmatrix} V_b\mu_a^{-1}U_c & -\tilde\omega^2\varepsilon_c - V_b\mu_a^{-1}U_b\\ \tilde\omega^2\varepsilon_b + V_c\mu_a^{-1}U_c & -V_c\mu_a^{-1}U_b\end{pmatrix},
```

```math
\tilde\beta\begin{pmatrix}E_b\\E_c\end{pmatrix} = P\begin{pmatrix}H_b\\H_c\end{pmatrix},\quad
P = \frac{1}{\tilde\omega}\begin{pmatrix} -U_b\varepsilon_a^{-1}V_c & \tilde\omega^2\mu_c + U_b\varepsilon_a^{-1}V_b\\ -\tilde\omega^2\mu_b - U_c\varepsilon_a^{-1}V_c & U_c\varepsilon_a^{-1}V_b\end{pmatrix},
```

and the eigenproblem $`\tilde\beta^2\,\mathbf{e} = PQ\,\mathbf{e}`$ for the transverse E samples. This is the Yee-mesh finite-difference mode solver of Zhu & Brown [2002], here built from Wakis' own material tensors (`ieps`, `imu`), metric lengths ($`L`$, $`\tilde L`$) and boundary masks: PEC (and the PEC-terminated CPML/PML faces) removes the tangential E samples on the walls, PMC is the natural boundary (as in 3D, see *Grid conventions*), periodic axes wrap, conductors with `ieps = 0` remove their E samples, and the ghost samples beyond the last node are excluded. A port `size` smaller than the domain puts electric walls on the port edges (e.g. to exclude CPML layers). The eigenvalues closest to $`n_{max}^2\tilde\omega^2/c^2`$ are found with shift-invert Arnoldi (`scipy.sparse.linalg.eigs`), and $`\beta = (2/\Delta a)\arcsin(\tilde\beta\Delta a/2)`$. Because the same discrete operators are used, a mode is an exact eigenmode of the 3D time stepping of a uniform guide: the TE10 propagation constant matches the discrete dispersion relation $`(\tilde\omega/c)^2 = \tilde k_x^2 + \tilde\beta^2`$ to $`10^{-9}`$ and the continuum $`\sqrt{k^2-(\pi/a)^2}`$ to grid-dispersion accuracy; the TE0 effective index of a dielectric slab converges at second order to the solution of $`\tan(\kappa d/2) = \gamma/\kappa`$ [Snyder & Love, 1983].

**Power normalization.** The `FluxMonitor` (and the discrete Poynting theorem of the Yee scheme) pairs the E plane with H averaged from the two neighbouring H planes, which for a mode is $`\bar{\mathbf{h}} = \mathbf{h}\cos(\beta\Delta a/2)`$. Modes are normalized to unit time-averaged power,

```math
\tfrac12\operatorname{Re}\sum \left(e_b\,\bar h_c^* - e_c\,\bar h_b^*\right)\Delta A = 1\ \text{W},
```

with the `FluxMonitor` area elements. The PEC walls sit on the domain bounds: a guide meshed with $`N`$ cells has width $`N\Delta`$ (legacy grids, `boundary_at_domain_edge=False`: $`(N-1)\Delta`$).

Assumptions and limits: lossless isotropic materials uniform along $`a`$ within one cell of the plane, a locally uniform mesh along $`a`$, and serial (non-MPI) runs. Only propagating modes ($`\tilde\beta^2 > 0`$) are returned.

#### Mode source and mode decomposition: `ModeSource`, `ModeMonitor`

`ModeSource` is a Huygens sheet whose incident field is the mode $`(\mathbf{e}, \mathbf{h})`$ computed at the source frequency, with the time profile $`s(t)`$: $`\mathbf{K} = \hat{\mathbf{a}}\times\mathbf{h}\,s(t + \Delta t/2 + \tau)`$ on the E plane and $`\mathbf{M}_s = -n\,\hat{\mathbf{a}}\times\mathbf{e}\,s(t)`$ on the H plane behind it, with $`n=\pm1`$ the direction and $`\tau = \beta\Delta a/(2\omega)`$ the phase delay of the half cell between the planes [Oskooi & Johnson, 2013]. At the mode frequency the injection is exact to round-off; away from it the mode profile, the wave impedance and the phase velocity change, and a backward wave of relative amplitude $`\sim |\Delta Z/2Z|`$ leaks (e.g. TE10 with a mode at $`1.5f_c`$: $`3\times10^{-5}`$ at $`1.5f_c`$, $`1.4\times10^{-2}`$ at $`1.45 f_c`$, $`8\times10^{-2}`$ at $`1.3f_c`$). The launched transverse field is $`\mathbf{E}_t = A\,s(t)\,\mathbf{e}`$, so the forward mode amplitude is $`a_+(f) = A\,S(f)`$ and a time-harmonic source of amplitude $`A`$ [√W] carries $`A^2`$ W.

`ModeMonitor` projects the Fourier-transformed transverse fields on a plane ($`\mathbf{H}`$ averaged as in `FluxMonitor`) on the modes solved at each monitored frequency, using the orthogonality relation of lossless guides $`\tfrac12\int \mathbf{e}_m\times\bar{\mathbf{h}}_n^*\cdot\hat{\mathbf{a}}\,dA = \delta_{mn}`$ [Snyder & Love, 1983; Pozar, 2012]:

```math
a_\pm = \frac14\sum\left[\left(\mathbf{E}\times\bar{\mathbf{h}}^*\right)\pm\left(\mathbf{e}^*\times\bar{\mathbf{H}}\right)\right]\cdot\hat{\mathbf{a}}\,\Delta A,
```

so that $`\mathbf{E}_t = \sum (a_+ + a_-)\,\mathbf{e}`$ and $`\bar{\mathbf{H}}_t = \sum (a_+ - a_-)\,\bar{\mathbf{h}}`$. The amplitudes have units of √W·s; $`|a_\pm|^2/|S|^2`$ is the time-harmonic power in the mode and a single forward mode gives the `FluxMonitor` flux $`\Phi = 2|a_+|^2`$ exactly. S-parameters between ports and modes follow as ratios of amplitudes, e.g. $`S_{21} = a_+^{(2)}/a_+^{(1)}`$.

Validation (`tests/test_023_modes.py`, PEC guide $`a = 20\Delta`$, CPML ends): downstream $`|a_+|^2 = |S|^2`$ within $`0.7\%`$ over $`1.3`$–$`1.7 f_c`$ ($`5\times10^{-5}`$ at the mode frequency), flux $`= 2|a_+|^2`$ to $`10^{-8}`$, residual backward amplitude (CPML reflection) $`<1.3\times10^{-4}`$; TE20 injection excites no TE10.

**Differentiability.** All terms are linear in the fields: the M term transposes like the J term ($`\mathbf{h} \mathrel{-}= \Delta t\,\mathbf{M}_\mu^{-1}\mathbf{m}`$, adjoint source on the adjoint H update), and $`a_\pm`$ are linear functionals of the DFT fields with fixed weights $`\tfrac14\bar{\mathbf{h}}^*\Delta A`$ and $`\tfrac14\mathbf{e}^*\Delta A`$, so $`\partial|a_\pm|^2/\partial\mathbf{E}^*`$ and $`\partial|a_\pm|^2/\partial\mathbf{H}^*`$ give the adjoint DFT sources directly. The dependence of the mode profile on the permittivity of the port plane is not differentiated.

References:
- R. F. Harrington, *Time-Harmonic Electromagnetic Fields*, McGraw-Hill (1961).
- Z. Zhu and T. G. Brown, "Full-vectorial finite-difference analysis of microstructured optical fibers", *Opt. Express* **10**, 853 (2002), [doi:10.1364/OE.10.000853](https://doi.org/10.1364/OE.10.000853).
- A. W. Snyder and J. D. Love, *Optical Waveguide Theory*, Chapman & Hall (1983).
- D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley (2012).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), Ch. 4 (numerical dispersion) and Ch. 5 (incident wave source conditions, TF/SF).
- A. Oskooi and S. G. Johnson, "Electromagnetic wave source conditions", arXiv:1301.5366 (2013).

### 🎯 Total-field/scattered-field plane-wave source: `TFSFSource`

`TFSFSource` launches an axis-aligned plane wave into a box. Inside the box the solver holds the total field $`\psi = \psi^{inc} + \psi^{sca}`$; outside it holds only the scattered field. The incident field is

```math
\mathbf{E}^{inc}(\mathbf{r},t) = A\, s\!\left(t - \frac{\hat{\mathbf{k}}\cdot(\mathbf{r}-\mathbf{r}_0)}{v}\right)\hat{\mathbf{p}},\qquad
\mathbf{H}^{inc} = \frac{\hat{\mathbf{k}}\times\mathbf{E}^{inc}}{\eta},\qquad v = \frac{c}{\sqrt{\varepsilon_r}},\ \eta = \sqrt{\frac{\mu_0}{\varepsilon_0\varepsilon_r}},
```

with $`\mathbf{r}_0`$ on the box face where the wave enters. A scatterer of any material (conformal, tensor-averaged, dispersive, lossy) inside the box sees the plane wave. A closed `FluxMonitor` outside the box measures the scattered power, and one inside measures the extinction minus scattering, i.e. minus the absorbed power. So $`\sigma_{sca}(f) = \Phi_{sca}(f)/\Phi_{inc}(f)`$, with $`\Phi_{inc}`$ from `incident_flux_density(f)`.

```python
src = wakis.TFSFSource(wakis.sources.GaussianSource(f0, df), size=(Lx, Ly, Lz),
                       direction="+z", polarization="x")
src.prepare(solver)                       # snaps the box to grid nodes
(x0, x1), (y0, y1), (z0, z1) = src.box_bounds()
scat = wakis.FluxMonitor(f, size=(x1 - x0 + 6 * h, ...))   # box in the SF region
solver.emsolve(Nt, source=[src], monitors=[scat])
sigma_sca = scat.get_flux() / src.incident_flux_density(f)  # [m^2]
```

**The equivalence principle, continuous and discrete.** Oskooi & Johnson [2013, §4.2.1] write Maxwell's equations as $`\mathcal{M}\psi = \partial_t(\psi + \chi*\psi) + \xi`$ for the six-vector $`\psi = (\mathbf{E},\mathbf{H})`$ and currents $`\xi = (\mathbf{J},\mathbf{K})`$. The field that equals $`\psi^{inc}`$ in a region $`\Omega`$ and vanishes outside solves the source-free equations away from $`\partial\Omega`$. On $`\partial\Omega`$ its jump creates a surface delta function in $`\mathcal{M}\psi`$, which the surface currents of their Eq. (4.4) cancel:

```math
\mathbf{J}_s = \hat{\mathbf{n}}\times\mathbf{H}^{inc},\qquad \mathbf{K}_s = -\hat{\mathbf{n}}\times\mathbf{E}^{inc}\qquad(\hat{\mathbf{n}}\ \text{the inward normal}).
```

They also note: "Essentially the same derivation applied to the discretized curl operator, M, yields the source terms in the total-field/scattered field approach [1], with the source currents being a discrete or “Kronecker” delta function" (p. 68; [1] is Taflove & Hagness). Repeating that derivation on the FIT matrices gives the form Wakis implements.

Write the solver step (see *Time-Stepping Routine*) as

```math
\mathbf{h}^{n+1/2} = \mathbf{h}^{n-1/2} - \Delta t\,\mathbf{A}\,\mathbf{e}^{n},\qquad
\mathbf{e}^{n+1} = \mathbf{e}^{n} + \Delta t\,\mathbf{B}\,\mathbf{h}^{n+1/2} - \Delta t\,\mathbf{M}_\varepsilon^{-1}\mathbf{j}^{n+1/2},
```

with $`\mathbf{A} = \mathbf{D}_A^{-1}\mathbf{M}_\mu^{-1}\mathbf{C}\mathbf{D}_s`$ and $`\mathbf{B} = \mathbf{M}_\varepsilon^{-1}\tilde{\mathbf{D}}_A^{-1}\mathbf{C}^{T}\tilde{\mathbf{D}}_s`$. Let $`\mathbf{P}_e`$ and $`\mathbf{P}_h`$ be the diagonal 0/1 matrices that select the total-field samples: an E or H sample belongs to the box if its position (edge midpoint or node, see *Grid conventions*) lies in the closed box. The stored state is

```math
\mathbf{u} = \mathbf{P}\,\psi^{tot} + (\mathbf{1}-\mathbf{P})\,\psi^{sca} = \psi^{tot} - (\mathbf{1}-\mathbf{P})\,\psi^{inc}.
```

Two assumptions are made:
1. $`\psi^{tot}`$ obeys the solver update everywhere.
2. $`\psi^{inc}`$ obeys the background update $`\mathbf{A}_0, \mathbf{B}_0`$, which equals $`\mathbf{A}, \mathbf{B}`$ on every row that couples across $`\partial\Omega`$ (homogeneous background at the box surface).

Then for H rows inside the box $`\mathbf{u}`$ must be updated with $`\mathbf{A}\psi^{tot} = \mathbf{A}\mathbf{u} + \mathbf{A}(\mathbf{1}-\mathbf{P}_e)\psi^{inc}`$. For rows outside, $`\psi^{sca} = \psi^{tot}-\psi^{inc}`$ gives $`\mathbf{A}\mathbf{u} - \mathbf{A}\mathbf{P}_e\psi^{inc}`$. Combining both cases:

```math
\boxed{\ \mathbf{h}^{n+1/2} \mathrel{+}= -\Delta t\,\big(\mathbf{P}_h\mathbf{A} - \mathbf{A}\mathbf{P}_e\big)\,\mathbf{e}^{inc,n},\qquad
\mathbf{e}^{n+1} \mathrel{+}= \Delta t\,\big(\mathbf{P}_e\mathbf{B} - \mathbf{B}\mathbf{P}_h\big)\,\mathbf{h}^{inc,n+1/2}\ }
```

These are the commutators of the curl operators with the region masks. They are nonzero only where $`\mathbf{A}`$ or $`\mathbf{B}`$ couples a sample inside the box to one outside, i.e. on the two sample layers at the box surface. They are the discrete equivalent currents: $`-\Delta t\,\mathbf{M}_\mu^{-1}\mathbf{k}_s`$ with $`\mathbf{k}_s = \mathbf{D}_A^{-1}(\mathbf{P}_h\mathbf{C}-\mathbf{C}\mathbf{P}_e)\mathbf{D}_s\,\mathbf{e}^{inc}`$, and $`-\Delta t\,\mathbf{M}_\varepsilon^{-1}\mathbf{j}_s`$ with $`\mathbf{j}_s = -\tilde{\mathbf{D}}_A^{-1}(\mathbf{P}_e\mathbf{C}^T-\mathbf{C}^T\mathbf{P}_h)\tilde{\mathbf{D}}_s\,\mathbf{h}^{inc}`$. For a single face these reduce to $`\mathbf{K}_s = -\hat{\mathbf{n}}\times\mathbf{E}^{inc}`$ on the H plane half a cell outside the face and $`\mathbf{J}_s = \hat{\mathbf{n}}\times\mathbf{H}^{inc}`$ on the E plane of the face. The box edges and corners need no special treatment, because the commutator handles any mask.

**Exact discrete cancellation.** Substituting $`\mathbf{u} = 0`$ outside and $`\mathbf{u} = \psi^{inc}`$ inside shows that the scattered region stays exactly zero, and the total field stays exactly $`\psi^{inc}`$, provided $`\psi^{inc}`$ satisfies the discrete background update on the total-field rows. That is the condition Oskooi & Johnson state in §4.2.2: "even if the incident field ψ⁺ solves the exact Maxwell's equations, it will not solve the discretized Maxwell's equations without modification" (p. 69). `TFSFSource` therefore uses an auxiliary 1D FIT line (their "bootstrap" idea, done on the fly). Its construction:
- It runs along the propagation axis $`a`$, with nodes at the 3D nodes and with $`\Delta l_i = x_{i+1}-x_i`$ and $`\Delta\tilde l_i = (\Delta l_{i-1}+\Delta l_i)/2`$, the same arrays as the 3D grid. Graded meshes along $`a`$ are therefore reproduced bit-for-bit.
- It uses the 3D $`\Delta t`$ and the background $`\varepsilon`$, $`\mu`$.
- Its time levels are those of the 3D step: e at $`n\Delta t`$, h at $`(n+\tfrac12)\Delta t`$.

A field uniform in the transverse directions has zero transverse differences, so the 3D curl of $`(E_p(a), H_q(a))`$ reduces exactly to the 1D one:

```math
H_q^{n+1/2}\big|_{i+1/2} = H_q^{n-1/2}\big|_{i+1/2} - \frac{\Delta t\, s}{\mu\,\Delta l_i}\left(E_p^n|_{i+1} - E_p^n|_i\right),\qquad
E_p^{n+1}\big|_i = E_p^{n}\big|_i - \frac{\Delta t\, s}{\varepsilon\,\Delta\tilde l_i}\left(H_q^{n+1/2}|_{i+1/2} - H_q^{n+1/2}|_{i-1/2}\right),
```

with $`s = \epsilon_{qap}`$ (Levi-Civita) and $`H_q = \pm s E_p/\eta`$ for propagation along $`\pm a`$. The line is driven by its own 1D TF/SF boundary one cell upstream of the box entry plane, using the analytic $`s(t)`$. One cell is the closest position at which the sample $`H_q|_{i_0-1/2}`$, which the 3D E correction reads, is still an ordinary total-field sample of the line. Both ends end in 96-cell graded matched absorbers ($`\sigma_m/\mu = \sigma_e/\varepsilon`$, cubic grading).

The corrections are precomputed as two sparse matrices, from line samples to the surface rows. They are built from the grid lengths, $`\mathbf{C}`$ and the solver's `imu`. Each step the source:
1. adds $`-\Delta t(\mathbf{P}_h\mathbf{A}-\mathbf{A}\mathbf{P}_e)\mathbf{e}^{inc,n}`$ to H before the step. This term is independent of the fields, so adding it before the curl update is identical to adding it after.
2. advances the line H to $`n+\tfrac12`$.
3. writes the equivalent current $`\mathbf{j}_s(\mathbf{h}^{inc,n+1/2})`$ into `solver.J` (only the change since the previous step, as `CurrentSource` does).
4. advances the line E to $`n+1`$.

The H correction must use $`\mathbf{e}^{inc}`$ at $`n\Delta t`$ and the E correction $`\mathbf{h}^{inc}`$ at $`(n+\tfrac12)\Delta t`$. Using $`\mathbf{e}^{inc,n+1}`$ instead is the classic half-step TF/SF leakage bug, and the tests check that it fails loudly.

**Outputs and normalization.** The entry-plane values are recorded every step: E at $`(n+1)\Delta t`$ on the entry node, and H at $`(n+\tfrac12)\Delta t`$ averaged from the two neighbouring dual samples, as `FluxMonitor` does. `incident_fields(f)` returns their DFTs with the monitor convention $`F(f) = \sum_n F(t_n)e^{-2\pi i f t_n}\Delta t`$. `incident_flux_density(f)` returns $`\Phi_{inc} = \hat{\mathbf{k}}\cdot\operatorname{Re}(\mathbf{E}\times\mathbf{H}^*) = |E|^2\cos(k\Delta l/2)/\eta`$ per m², in the units of `FluxMonitor.get_flux()` per m², so that cross-sections are plain ratios. The entry-plane spectrum differs from $`A\,S(f)`$ only by the grid dispersion over the one cell between injection and entry plane, $`\sim(k\Delta l)^3/24`$ rad. The 3D sees exactly the recorded field.

**Validation** (`tests/test_039_tfsf_planewave.py`):
- *Vacuum leakage.* In an empty domain, $`\max|\psi_{SF}|/\max|\psi_{TF}|`$ over the run (E and $`\eta_0`$H) is $`6\times10^{-16}`$–$`1.2\times10^{-15}`$ in float64. This holds for all six directions and both polarizations, on uniform grids and on grids graded along the axis (cell sizes $`0.62`$–$`1.38\,h`$). With CPML it is $`2\times10^{-15}`$ (float64) and $`6\times10^{-7}`$ (float32).
- *Mutation tests.* These show the leakage test can fail. Using $`\mathbf{e}^{inc,n+1}`$ in the H correction (half-step error) gives leakage 0.31. Shifting $`E^{inc}`$ one cell against $`H^{inc}`$ gives 0.92. Shifting both by one cell on a graded grid gives 0.98. On a uniform grid a common shift is only a translated discrete plane wave, and its leakage stays at $`10^{-15}`$.
- *Total field.* Inside the box the total field equals the line field to $`10^{-12}`$ relative.
- *Energy, lossless.* For an $`\varepsilon_r = 4`$ sphere, the net flux through a closed box inside the TF region is $`<3\times10^{-8}`$ of the incident power on a box face.
- *Energy, lossy.* For a lossy sphere ($`\sigma = 0.05`$ S/m), the absorbed power $`-\Phi_{tot}`$ equals the volume Ohmic loss $`\sum\sigma|E(f)|^2\Delta V`$ to $`3\times10^{-4}`$.
- *Mie.* The cross-section of a conformal sphere approaches Mie theory: +6.5–7.5 % at 3.5 cells per radius, +4.8–5.4 % at 4.9 cells.
- *Inverse design.* The adjoint gradient of the scattered flux with respect to a design block inside the box matches central finite differences to $`10^{-10}`$, because the source is an additive forcing independent of the fields.

The study `studies/tfsf/` compares this with Huygens face sheets driven by the continuum incident field, as in hand-built Meep TF/SF sources. With the exact staggered registration (J on the face carries $`H^{inc}`$ half a cell outside, K there carries $`E^{inc}`$ of the face node), the only error left is the dispersion mismatch: the leaked power falls as $`(kh)^4`$, $`1.4\times10^{-4}`$ of the face power at 20 cells per wavelength. Referencing both sheets to the face plane adds the half-cell offset: the power then falls as $`(kh)^2`$, $`5\times10^{-2}`$ at 20 cells per wavelength. The same sheets driven by the 1D-line values leak at round-off, which shows that the commutator corrections are exactly the discrete equivalent currents.

**Limits & Failure Modes.**
- *Axis-aligned incidence only.* Oblique incidence needs a discrete plane wave with the 3D grid's anisotropic dispersion; Tan & Potter [2010] and Ch. 3 of Taflove, Oskooi & Johnson (eds.) [2013], cited in Oskooi & Johnson §4.2.2, describe the discrete plane-wave line for this. Not implemented.
- *Homogeneous, lossless, non-magnetic background at the box surface.* Every sample in the correction stencil must carry the background `ieps`, `imu = 1/μ0` and `sigma = 0`; otherwise the source raises. Objects may cross the scattered-field region, but the incident field is not computed for them. For a layered background (substrate) or a waveguide, $`\psi^{inc}`$ is not a 1D plane wave.
- *Box inside the non-PML region.* Each box face must be at least one node from the domain edge, or $`n_{pml}+1`$ nodes from a (C)PML face. Along a periodic axis transverse to the propagation, a box covering the whole period has no faces on that axis (normal incidence on periodic structures). The propagation axis cannot be periodic, and Bloch phases are not supported.
- *Box snapping.* The faces snap to the nearest grid nodes; `box_bounds()` returns the faces used. Place flux monitors from these bounds, at least one node inside or outside. A monitor face that coincides with the TF/SF surface or cuts a staircased object gives meaningless net fluxes (observed: $`2\times10^{-2}`$ instead of $`10^{-8}`$).
- *Source truncation.* A `GaussianSource` cut at $`5\sigma_t`$ has a small DC component that leaves a static field of $`\sim3\times10^{-7}`$ in the line and the total-field region. This is a property of the incident pulse, not leakage; use `cutoff=8` for cleaner spectra.
- *Not supported.* MPI (raises `NotImplementedError`), complex Bloch fields with $`k\neq0`$, and the legacy beam TF/SF of `source_type='tfsf'` (independent).
- *Cost.* Two sparse products on the surface rows (O(box surface)) and a 1D line of $`(N_a + 200)`$ samples per step: about 1 % per step on a $`64^3`$ CPML grid with a $`32^3`$ box on CPU.

References:
- A. Oskooi and S. G. Johnson, "Electromagnetic wave source conditions", Ch. 4 in A. Taflove, A. Oskooi and S. G. Johnson (eds.), *Advances in FDTD Computational Electrodynamics: Photonics and Nanotechnology*, Artech House (2013), [arXiv:1301.5366](https://arxiv.org/abs/1301.5366): Eq. (4.4) and §4.2.1 (equivalence principle), §4.2.2 (discretization and dispersion of equivalent currents).
- D. E. Merewether, R. Fisher and F. W. Smith, "On implementing a numeric Huygens' source scheme in a finite difference program to illuminate scattering bodies", *IEEE Trans. Nucl. Sci.* **27**(6), 1829 (1980).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), Ch. 5.
- J. B. Schneider, "Plane waves in FDTD simulations and a nearly perfect total-field/scattered-field boundary", *IEEE Trans. Antennas Propag.* **52**(12), 3280 (2004).
- T. Tan and M. Potter, "FDTD discrete planewave (FDTD-DPW) formulation for a perfectly matched source in TFSF simulations", *IEEE Trans. Antennas Propag.* **58**(8), 2641 (2010).
- C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light by Small Particles*, Wiley (1983) (Mie coefficients used in the tests).

### 🧊🔚 Boundary Conditions

Wakis supports several boundary condition (BC) types:
- **PEC (Perfect Electric Conductor)**: masks tangential electric-field degrees of freedom, enforcing $\vec{E}_{\parallel} = 0$ at the selected face.
- **PMC (Perfect Magnetic Conductor)**: uses the natural boundary of the staggered FIT grid. Tangential magnetic-field samples lie inside the first and last physical half-cells, rather than on the wall, so no interior H sample is masked. The high-side ghost samples have zero primal area. Tangential electric-field samples on a PMC face remain free.
- **Periodic**: connects opposite faces so fields repeat across the boundary. The last physical cell wraps to the first node, and the boundary half-cells form one dual cell. Both faces of an axis must be periodic. All three directions work in serial runs but periodic $z$ is not supported with MPI.
- **ABC**: a first-order Mur radiation condition for selected domain faces.
- **PML**: a finite, graded, electrically lossy layer terminated by the usual electric boundary mask.
- **CPML**: a convolutional absorbing layer that adds auxiliary curl-correction fields.
- **Bloch**: a periodic axis whose wrap-around coupling carries the phase $`e^{ik_aL}`$ of a prescribed Bloch wavevector (complex fields); see below.

#### Periodic stencil

For an axis with $N_x$ stored primal nodes, the $N_x-1$ physical cells span
$x_0$ to $x_{N_x-1}$. On a periodic axis, the two endpoint nodes represent
the same location. The final physical forward difference and the terminal
computational row are therefore

$$
(P_x u)_{N_x-2} = u_0-u_{N_x-2}, \qquad
(P_x u)_{N_x-1} = 0.
$$

The dual width of the identified seam node combines the half-cells on either
side:

$$
\widetilde L_{x,0} = \frac{\Delta x_0+\Delta x_{N_x-2}}{2}.
$$

The high stored plane is a copy for node-centred field components and an
inactive ghost plane for components centred in primal cells. Wakis assembles
the periodic metric corrections in solver-owned copies of the dual metrics
when the solver is initialized, so the input grid can be reused with different
boundary conditions. The solver aliases the primal metrics as `solver.L` and
`solver.iA`, and owns the corrected dual metrics as `solver.tL` and `solver.itA`.
This endpoint representation is a Wakis adaptation
of the staggered-grid placement introduced by [Yee (1966)](https://doi.org/10.1109/TAP.1966.1138693).

#### Mur ABC implementation

The `abc` boundary applies the first-order Mur radiation condition to the
tangential electric field on any selected low or high face. It approximates the
one-way wave equation normal to that face,

```math
\frac{\partial E_t}{\partial t} + v\frac{\partial E_t}{\partial n} = 0,
```

where $`E_t`$ is a tangential electric-field component, $`n`$ is the outward face
normal, and the wave speed is taken from the homogeneous background material,

```math
v = \frac{1}{\sqrt{\varepsilon_{\mathrm{bg}}\mu_{\mathrm{bg}}}}.
```

For a low face, Wakis updates the boundary plane after the usual electric and
magnetic field step as

```math
E_t^{n+1}(0) = E_t^n(1) + r_{\mathrm{lo}}
\left[E_t^{n+1}(1) - E_t^n(0)\right],
```

and, for the corresponding high face,

```math
E_t^{n+1}(N_z-1) = E_t^n(N_z-2) + r_{\mathrm{hi}}
\left[E_t^{n+1}(N_z-2) - E_t^n(N_z-1)\right].
```

The face-local coefficient uses the adjacent normal cell spacing, $`\Delta x`$,
$`\Delta y`$, or $`\Delta z`$ as appropriate,

```math
r = \frac{v\Delta t - \Delta z}{v\Delta t + \Delta z}.
```

Only the previous boundary and adjacent-interior tangential-electric-field
planes are stored, so the additional memory scales with the active boundary
area rather than the domain volume. This implementation leaves the FIT curl
topology and metric operators unchanged. It assumes a homogeneous background
material at the absorbing boundary and cannot be combined with PML or CPML
faces. When ABC faces are selected on more than one axis, they share edges;
Wakis emits a warning because those edge values currently follow the explicit
`x`, `y`, then `z` face-update order. It is most appropriate for waves close to
normal incidence. CPML remains the preferred absorber for oblique, broadband,
low-frequency, or evanescent fields.

#### PML implementation

An ideal PML is impedance matched to the adjacent medium while attenuating outgoing waves. For an interface between media A and B, the reflection coefficient is

```math
\Gamma = \frac{\eta_B - \eta_A}{\eta_B + \eta_A},
```

where $`\eta = \sqrt{\mu/\varepsilon}`$ is the wave impedance. In a matched electric-and-magnetic lossy medium, the damping rates satisfy

```math
\frac{\sigma_{\mathrm{el}}}{\varepsilon}
= \frac{\sigma_{\mathrm{mag}}}{\mu}.
```

This preserves the impedance while introducing attenuation. Equivalently, a PML can be formulated through complex coordinate stretching [Gedney et al., 2000]:

$$
S_{\mathrm{PML}} = 1 + \frac{\sigma}{j\omega\varepsilon_0}.
$$

The current Wakis `pml` boundary is a deliberately simple adiabatic absorber rather than a complete matched, stretched-coordinate PML. It adds a geometrically graded artificial electric conductivity to the PML cells and uses the regular electric-current update. The inverse permittivity in those cells is set to the vacuum value, and no corresponding artificial magnetic conductivity is applied. Consequently, its effectiveness depends on layer thickness and the low-conductivity ramp; it is not expected to be reflectionless, especially for oblique incidence, broadband pulses, or non-vacuum material at the interface.

#### CPML implementation

Convolutional PML (CPML) improves absorption of grazing-incidence, low-frequency, and evanescent fields by using a complex-frequency-shifted coordinate stretch [Gedney et al., 2000]:

$$
S_{\mathrm{PML}} = \kappa + \frac{\sigma}{\alpha + j\omega\varepsilon_0}.
$$

Here $`\kappa \geq 1`$ scales the coordinate stretch, $`\sigma`$ is the graded conductivity, and $`\alpha`$ is a non-negative frequency-shift parameter. Wakis constructs $`\sigma`$, $`\kappa`$, and $`\alpha`$ on both primal and dual field locations with a polynomial distance profile. It converts them into recursion coefficients and stores only the CPML auxiliary fields needed to correct curl terms inside each boundary layer.

The layer thickness `n_pml` counts physical cells. Along an axis with $N$
stored nodes and $m$ high-side CPML cells, the interface is at $x_{N-m-1}$.
Electric profiles use nodes $N-m,\ldots,N-1$, while magnetic profiles use
physical edges $N-m-1,\ldots,N-2$, evaluated at
$(x_i+x_{i+1})/2$. Their high-side auxiliary corrections therefore use separate
node and edge index ranges. The terminal plane has no forward physical edge
and receives no magnetic CPML correction. Using the actual endpoint midpoint
also preserves this placement on nonuniform meshes.

CPML is therefore distinct from the scalar `pml` path: it does not modify the bulk material conductivity tensor to absorb waves, and its auxiliary convolution fields make it the preferred absorbing boundary for the beam and TF/SF workflows. As with all finite layers, its practical reflection level still depends on the number of cells and the selected profile parameters.


#### Bloch-periodic (Floquet) boundaries

A structure that repeats with lattice vector $`\mathbf{L}`$ (a metasurface or grating unit cell, a photonic crystal) supports fields that repeat up to a phase, the Floquet-Bloch condition [Yeh, Yariv & Hong, 1977; Taflove & Hagness, 2005]:

```math
\mathbf{F}(\mathbf{r} + \mathbf{L}) = \mathbf{F}(\mathbf{r})\, e^{i\,\mathbf{k}\cdot\mathbf{L}} ,
```

where $`\mathbf{k}`$ is the Bloch wavevector. A single unit cell then represents the infinite periodic structure for the chosen $`\mathbf{k}`$. In Wakis, `bc_low`/`bc_high = 'bloch'` on an axis together with `k_bloch=(kx, ky, kz)` [rad/m] applies this condition with $`L`$ the domain length along that axis. `k_bloch = 0` reduces to `'periodic'`.

**Discretization.** A periodic axis has no ghost layer: the forward difference of the last sample wraps to the first one. For a Bloch axis the wrapped sample carries the phase $`p = e^{ik_aL}`$; e.g. for $`x`$,

```math
(\mathbf{P}_x f)_{N_x-1} = p\, f_0 - f_{N_x-1}
```

(for $`N_x = 1`$ the cell couples to itself, $`(p-1) f_0`$). The primary curl $`\mathbf{C}`$ is assembled from these complex $`\mathbf{P}_a`$. The dual curl, which acts on $`H`$ and needs the sample *before* the first one, $`f_{-1} = f_{N_x-1}\,e^{-ik_aL}`$, is exactly the Hermitian transpose:

```math
\widetilde{\mathbf{C}} = \mathbf{C}^{H} \quad(=\mathbf{C}^{T} \text{ for real } \mathbf{C}).
```

Wakis always builds the dual operators with $`\mathbf{C}^H`$ (also in the CPML derivative operators), so real simulations are unchanged. The leapfrog scheme with $`\mathbf{C}`$ and $`\mathbf{C}^H`$ conserves the same discrete energy as the real scheme and has the same CFL limit. Using $`\mathbf{C}^T`$ instead would be inconsistent and unstable. This is a direct transcription of the continuous Bloch condition onto the FIT stencil, i.e. the "direct field" periodic boundary of FDTD [Taflove & Hagness, 2005].

**Complex fields.** For $`\mathbf{k} \neq 0`$ the phase is complex, so the fields must be complex: pass `dtype=np.complex128` (or `np.complex64`). Material tensors and $`\Delta t`$ keep the matching real precision. Complex fields cost about twice the memory and work of real ones. Real-field behaviour and performance are unchanged when Bloch faces are not used.

**Which part is physical.** The update operator has complex coefficients only through the Bloch phase. Its complex conjugate solves the same problem with $`-\mathbf{k}`$. Hence $`\operatorname{Re}\mathbf{F}(t) = (\mathbf{F}+\mathbf{F}^*)/2`$ is a real, physical field: the superposition of the $`+\mathbf{k}`$ and $`-\mathbf{k}`$ Bloch solutions of the infinite structure. It is *not* itself Bloch-periodic with $`\mathbf{k}`$. The cleaner reading is in the frequency domain. Wakis' monitors use $`F(f) = \int F(t)e^{-2\pi i f t}dt`$, i.e. phasors with time dependence $`e^{+2\pi i f t}`$. Each spectral component $`\mathbf{F}(\mathbf{r}, f)`$ of a complex Bloch run is the phasor of a physical time-harmonic field $`\operatorname{Re}[\mathbf{F}(\mathbf{r}, f)e^{2\pi i f t}]`$ that satisfies the Bloch condition with $`\mathbf{k}`$. For $`f>0`$ its tangential phase varies as $`e^{i(2\pi f t + \mathbf{k}\cdot\mathbf{r})}`$, so its phase fronts travel along $`-\mathbf{k}`$. For $`f<0`$ they travel along $`+\mathbf{k}`$. A real source time profile (e.g. `GaussianSource`) excites both signs of $`f`$ with conjugate-symmetric spectra, as in Meep's complex-field mode [Oskooi et al., 2010]. Positive and negative frequencies are two independent mirror-image waves with the same angle $`|\sin\theta|`$. For mirror-symmetric structures (or quantities like band frequencies, which satisfy $`\omega(\mathbf{k}) = \omega(-\mathbf{k})`$ by time reversal) they give identical results. Wakis' convention is therefore: **report results at $`f > 0`$, and interpret them as waves with tangential wavevector $`-\mathbf{k}_\text{bloch}`$** (or equivalently pass $`-\mathbf{k}`$ to describe a wave travelling along $`+\mathbf{k}`$). With complex fields the flux spectra at $`\pm f`$ are independent and the energy is $`\int_{-\infty}^{\infty}\Phi(f)\,df`$.

**Oblique incidence.** A plane wave hitting a periodic cell (normal $`z`$) at polar angle $`\theta`$ and azimuth $`\phi`$ has tangential wavevector $`\mathbf{k}_\parallel = n k_0 \sin\theta\,(\cos\phi, \sin\phi, 0)`$. It is launched by a sheet `CurrentSource` spanning the cell, with `amp_func = exp(1j k_par . r)`, in a complex simulation with `k_bloch = k_par` and absorbing (CPML) faces along $`z`$. Phase matching fixes $`\mathbf{k}_\parallel`$, not $`\theta`$. A broadband pulse therefore probes a different angle at each frequency:

```math
\theta(f) = \arcsin\frac{c\,|\mathbf{k}_\parallel|}{2\pi f n},
```

and frequencies below the cutoff $`f_c = c|\mathbf{k}_\parallel|/(2\pi n)`$ are evanescent (`wakis.bloch.incidence_angle` and `k_parallel` implement these relations). Near $`f_c`$ the normal group velocity vanishes and these components linger in the cell. Use a source band that stays clear of $`f_c`$, or run long enough for them to decay; otherwise their truncation leaks into the DFT. Results at a fixed angle need one run per frequency, or interpolation over several $`\mathbf{k}_\parallel`$.

**Validation** (`tests/test_024_bloch.py`):
- A cell of length $`L`$ and a supercell of length $`2L`$ (phase $`e^{2ikL}`$) with Bloch-phased sources agree to round-off, with $`\mathbf{F}(x+L) = \mathbf{F}(x)e^{ikL}`$ (complex128: $`10^{-12}`$; complex64: $`10^{-4}`$). With $`\mathbf{C}^T`$ instead of $`\mathbf{C}^H`$ this fails.
- The normal wavenumber of a Bloch-phased sheet wave matches the scheme's discrete dispersion relation to $`10^{-3}`$. Its angle matches $`\theta(f)`$ to $`0.1^\circ`$.
- s- and p-polarized reflectance of an $`n = 2`$ half-space at $`22^\circ`$–$`36^\circ`$ (fixed $`k_\parallel`$) matches the Fresnel equations within 0.6% at $`\geq 44`$ cells per wavelength. The error is second order in the mesh size.
- The bands of a 1D photonic crystal ($`n = 1.5/3`$ half-period layers, 80 cells per period) match the Yeh–Yariv–Hong dispersion relation
```math
\cos(kL) = \cos(k_1 d_1)\cos(k_2 d_2) - \tfrac12\left(\tfrac{n_1}{n_2}+\tfrac{n_2}{n_1}\right)\sin(k_1d_1)\sin(k_2d_2)
```
within 0.2% for the first four bands.

**Limitations.** Bloch faces along the MPI-decomposed $`z`$ axis are not supported (as for periodic). GPU and MKL backends receive complex sparse matrices but are untested. Plotting routines expect real fields: plot `np.real(...)` of the field arrays. The `'pml'` and Mur `'abc'` faces are not designed for oblique Bloch waves; use `'cpml'`.

**Adjoint.** The Bloch step is linear, with update matrices $`\mathbf{A}_H = \Delta t\,\mathbf{M}_\mu^{-1}\mathbf{C}`$ (for $`H`$) and $`\mathbf{A}_E = \Delta t\,\mathbf{M}_\varepsilon^{-1}\mathbf{C}^H`$ (for $`E`$), where the metric/material matrices are real and diagonal. For a real objective of complex fields, the discrete adjoint runs backwards in time with the Hermitian transposes $`\mathbf{A}_H^H = \Delta t\,\mathbf{C}^H\mathbf{M}_\mu^{-1}`$ and $`\mathbf{A}_E^H = \Delta t\,\mathbf{C}\,\mathbf{M}_\varepsilon^{-1}`$. These are the same Bloch curls with the same $`\mathbf{k}`$: the adjoint $`E`$ is driven by $`\mathbf{C}^H`$ (the dual curl, which carries the conjugate phase $`e^{-ikL}`$ on the wrap-around) and the adjoint $`H`$ by $`\mathbf{C}`$ (phase $`e^{+ikL}`$), with the diagonal metrics applied before rather than after the curl. The plain transpose $`\mathbf{A}^T = \overline{\mathbf{A}^H}`$, used by holomorphic/JAX-style complex transposes, corresponds instead to the scheme with $`-\mathbf{k}`$.

References:
- P. Yeh, A. Yariv and C.-S. Hong, "Electromagnetic propagation in periodic stratified media. I. General theory", *J. Opt. Soc. Am.* **67**, 423–438 (1977), [doi:10.1364/JOSA.67.000423](https://doi.org/10.1364/JOSA.67.000423).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), chapter on periodic structures.
- A. F. Oskooi et al., "MEEP: A flexible free-software package for electromagnetic simulations by the FDTD method", *Comput. Phys. Commun.* **181**, 687 (2010), [doi:10.1016/j.cpc.2009.11.008](https://doi.org/10.1016/j.cpc.2009.11.008).


### 🌈 Diffraction orders of periodic structures: `DiffractionMonitor`

**Floquet (Rayleigh) expansion.** In a homogeneous region above or below a structure that is periodic with periods $`P_b, P_c`$ along the transverse axes $`(b, c)`$ of a plane normal to $`a`$ ($`x, y`$ for a $`z`$-normal plane), the field of a Bloch-periodic solution is a discrete sum of plane waves, the diffraction orders [Petit 1980; Moharam & Gaylord 1981]:

```math
\mathbf{E}(\mathbf{r}) = \sum_{m,n} \left[\mathbf{E}^{\uparrow}_{mn} e^{i k_{a,mn} a} + \mathbf{E}^{\downarrow}_{mn} e^{-i k_{a,mn} a}\right] e^{i \mathbf{k}_{t,mn}\cdot\mathbf{r}}, \qquad
\mathbf{k}_{t,mn} = \mathbf{k}_\text{inc} + 2\pi\left(\tfrac{m}{P_b}, \tfrac{n}{P_c}\right),
```

with $`k_{a,mn} = \sqrt{n^2 k_0^2 - |\mathbf{k}_{t,mn}|^2}`$. Orders with real $`k_{a,mn}`$ propagate at the polar angle $`\sin\theta_{mn} = |\mathbf{k}_{t,mn}|/(n k_0)`$ (grating equation); the others are evanescent. Order labels refer to physical waves $`e^{i(\mathbf{k}\cdot\mathbf{r}-\omega t)}`$, as in RCWA codes such as fmmax and S4. For real periodic fields $`\mathbf{k}_\text{inc} = 0`$. For complex Bloch fields, following the Bloch convention above, the spectral component at $`f>0`$ is the wave with $`\mathbf{k}_\text{inc} = -\mathbf{k}_\text{bloch}`$, and the one at $`f<0`$ its mirror image with $`+\mathbf{k}_\text{bloch}`$. Since the DFT phasors of Wakis have time dependence $`e^{+2\pi i f t}`$, the order $`(m, n)`$ appears in the monitor data with the spatial phase $`e^{i\mathbf{q}\cdot\mathbf{r}}`$, $`\mathbf{q} = -\operatorname{sign}(f)\,\mathbf{k}_t`$. The complex amplitudes returned keep the $`e^{+2\pi i f t}`$ convention of the other monitors: conjugate them to compare phases with an $`e^{-i\omega t}`$ code.

**Discrete transform and Parseval.** `DiffractionMonitor(frequencies, center, size)` is a `FluxMonitor` plane spanning the whole unit cell, so it accumulates the same samples: $`E_b`$ and $`\bar H_c`$ ($`H_c`$ averaged across the plane) at the $`b`$-edge midpoints, $`E_c`$ and $`\bar H_b`$ at the $`c`$-edge midpoints. Each sampled component $`F`$ is transformed at its own sample positions $`\mathbf{r}_j`$ (a uniform transverse mesh with $`N_b \times N_c`$ cells is required):

```math
\hat F_{mn} = \frac{1}{N_b N_c}\sum_j F(\mathbf{r}_j)\, e^{-i\mathbf{q}_{mn}\cdot\mathbf{r}_j}.
```

The Bloch condition makes $`F(\mathbf{r}_j)e^{-i\mathbf{q}_{00}\cdot\mathbf{r}_j}`$ exactly periodic on the samples, so this is an exact DFT and the $`N_bN_c`$ orders of one DFT period represent the samples exactly. Because the area elements of `FluxMonitor` are uniform ($`\Delta A = A/N_bN_c`$, $`A = P_bP_c`$) and $`E_b`$, $`\bar H_c`$ share their positions, Parseval's theorem turns the monitor flux into a sum over orders,

```math
\Phi(f) = \sum_{m,n} \Phi_{mn}, \qquad \Phi_{mn} = A\,\operatorname{Re}\left[\hat E_{b}\hat{\bar H}_{c}^{*} - \hat E_{c}\hat{\bar H}_{b}^{*}\right]_{mn},
```

exactly (`get_power()['net']`; verified to $`10^{-15}`$ relative).

**Up/down and TE/TM split with the discrete plane waves.** Let $`\hat{\mathbf{k}}`$ be the unit vector of the physical tangential wavevector of the order (the $`b`$ axis at normal incidence) and $`\hat{\mathbf{s}} = \hat{\mathbf{a}}\times\hat{\mathbf{k}}`$, and project the tangential transforms on them: $`E_k, E_s, \bar H_k, \bar H_s`$. In the uniform FIT mesh, a plane wave $`e^{i(\mathbf{q}\cdot\mathbf{r} + \omega t)}`$ is an exact solution when the continuous wavenumbers are replaced by the discrete ones [Taflove & Hagness 2005, Ch. 4]

```math
\Omega = \frac{2}{\Delta t}\sin\frac{\omega\Delta t}{2},\quad K_d = \frac{2}{\Delta_d}\sin\frac{q_d\Delta_d}{2},\quad K_a^2 = \Omega^2\varepsilon\mu - K_b^2 - K_c^2 ,
```

with $`k_a = (2/\Delta_a)\arcsin(K_a\Delta_a/2)`$, and the transverse fields of each polarization are tied by real admittances: for the wave travelling along $`\pm\hat{\mathbf{a}}`$ ("up"/"down"), TE ($`\mathbf{E}\parallel\hat{\mathbf{s}}`$) has $`H_k = \mp Y_\text{TE}E_s`$ and TM ($`\mathbf{H}\parallel\hat{\mathbf{s}}`$) has $`H_s = \pm Y_\text{TM}E_k`$, with

```math
Y_\text{TE} = \frac{K_a}{|\Omega|\mu},\qquad Y_\text{TM} = \frac{|\Omega|\varepsilon}{K_a},
```

independently of the sign of $`f`$. The average of $`H`$ across the plane (half a cell on each side) multiplies it by $`\gamma = \cos(k_a\Delta_a/2) = \sqrt{1 - (K_a\Delta_a/2)^2}`$. Writing the sampled fields as the sum of an up and a down wave and solving the $`2\times2`$ systems gives the power-normalized amplitudes

```math
a^{\uparrow\downarrow}_{s} = \tfrac12\sqrt{A\gamma Y_\text{TE}}\left(E_s \mp \frac{\bar H_k}{\gamma Y_\text{TE}}\right),\qquad
a^{\uparrow\downarrow}_{p} = \tfrac12\sqrt{A\gamma Y_\text{TM}}\left(E_k \pm \frac{\bar H_s}{\gamma Y_\text{TM}}\right).
```

For a propagating order the cross terms between the up and down waves cancel because the admittances are real, so $`\Phi_{mn} = |a^\uparrow_s|^2 + |a^\uparrow_p|^2 - |a^\downarrow_s|^2 - |a^\downarrow_p|^2`$ exactly, and TE and TM carry orthogonal powers. The amplitudes are in √(W s²): $`|a|^2`$ is in the units of `FluxMonitor.get_flux` (for a harmonic source of amplitude $`S(f)`$, the time-averaged power is $`|a|^2/2|S|^2`$). Order efficiencies are ratios $`|a|^2/\Phi_\text{inc}`$, so the source spectrum cancels. Their phases are those of $`E_s`$ and of $`E_k`$ (the TM field along $`\hat{\mathbf{p}}`$, whose tangential part points along $`+\hat{\mathbf{k}}`$ for both directions), referred to the plane and to the transverse origin of the coordinates. Evanescent orders are not decomposed (zero amplitudes; their contribution remains in `'net'`). Orders are returned on the smallest box of $`(m, n)`$ containing every order propagating at some monitored frequency (`orders`, `propagating`); `order_angles()` gives $`\theta_{mn}`$ and the azimuth of $`\mathbf{k}_t`$ from the continuum relation.

**Discrete or continuum $`k_a`$.** The identity $`\sum\Phi_{mn} = \Phi`$ and the power balance up − down = net hold for any real admittance, but only the discrete $`K_a`$, $`\Omega`$ and $`\gamma`$ make the split exact for the waves of the scheme. With the continuum $`k_a`$, $`\omega`$ and no $`\gamma`$, a single up-going wave leaks a spurious down-going wave of relative power $`\sim(k\Delta)^4`$: measured above the lamellar grating below, $`3.9\times10^{-5}`$ ($`0`$ order) and $`1.6\times10^{-5}`$ ($`\pm1`$) at 20 cells per wavelength, $`2.4\times10^{-6}`$ and $`1.0\times10^{-6}`$ at 40, against $`\leq 8\times10^{-9}`$ (the CPML reflection) with the discrete relations. Wakis uses the discrete relations.

**Polarization conventions.** TE (s) has $`\mathbf{E}\parallel\hat{\mathbf{s}} = \hat{\mathbf{a}}\times\hat{\mathbf{k}}`$, perpendicular to the plane of incidence; TM (p) has $`\mathbf{H}\parallel\hat{\mathbf{s}}`$. At normal incidence the plane of incidence is degenerate and $`\hat{\mathbf{k}} = \hat{\mathbf{b}}`$ is used, so that for a $`z`$-normal plane TE is $`E_y`$ and TM is $`E_x`$, as in invrs-gym and fmmax at zero azimuth. (fmmax's "TE"/"TM" amplitudes are the $`H_x`$/$`H_y`$ components of each order. They coincide with s/p for planes of incidence containing $`x`$ and differ otherwise; invrs-gym's grating efficiencies sum the two output polarizations of each order, which is basis independent and equals `get_power()['up'/'down']`.) Circular amplitudes are

```math
a_L = \frac{a_p + i\,d\,\sigma\,a_s}{\sqrt2},\qquad a_R = \frac{a_p - i\,d\,\sigma\,a_s}{\sqrt2},
```

with $`d = +1`$ (up) or $`-1`$ (down) and $`\sigma = \operatorname{sign}(f)`$ for the $`e^{+2\pi i f t}`$ phasors. $`L`$ is positive helicity (the field rotates counter-clockwise about the propagation direction, i.e. by the right-hand rule) and $`R`$ negative helicity: the optics convention [Born & Wolf 1999], which matches the RHCP/LHCP basis of the invrs-gym meta-atom library for its transmitted waves. $`|a_L|^2 + |a_R|^2 = |a_s|^2 + |a_p|^2`$.

**Normalization.** The incident flux is most simply the up-going $`(0,0)`$ power on a second monitor between the source and the structure, which also measures the reflected orders as down-going waves in the same run; alternatively use the flux of a reference run without the structure. Powers are fluxes, so transmission into a medium different from the incidence medium needs no impedance factor (invrs-gym's library rescales its amplitudes by $`\sqrt{n_\text{sub}/n_\text{amb}}`$ for the same reason). A sheet `CurrentSource` spanning the cell launches the incident plane wave in both directions; give it the phase profile $`e^{i\mathbf{k}_\text{bloch}\cdot\mathbf{r}}`$ at oblique incidence.

**Validation** (`tests/test_033_diffraction.py`; fmmax 1.7.1 references from `benchmarks/diffraction_fmmax_reference.py`, run in the invrs-gym environment, converged to $`<6\times10^{-5}`$ in the number of Fourier orders):
- Dielectric slab ($`n=1.5`$) in a 3D periodic cell with the $`(\pm1, 0)`$ orders open: only $`(0,0)`$ carries power ($`<10^{-20}`$), it is TM for an $`E_x`$ sheet, $`T`$ matches the Airy formula within $`1.7\times10^{-3}`$ at $`\geq17`$ cells per wavelength in the slab, $`R+T = 1`$ within $`5\times10^{-6}`$, $`\sum_{mn}\Phi_{mn} = \Phi`$ to $`10^{-15}`$, and the down-going wave above the slab (CPML reflection) is $`<10^{-10}`$ of the incident.
- Lamellar grating (period $`1.5\lambda_0`$, teeth $`\varepsilon=4`$, height $`0.5\lambda_0`$, fill 0.5, on $`\varepsilon=2.25`$, incidence from the substrate; 5 reflected and 3 transmitted orders at normal incidence). Maximum absolute efficiency error against fmmax at 20, 40, 80 cells per $`\lambda_0`$: TE $`2.0\times10^{-2}`$, $`5.1\times10^{-3}`$, $`1.3\times10^{-3}`$; TM $`2.3\times10^{-2}`$, $`5.6\times10^{-3}`$, $`1.3\times10^{-3}`$ (second order). At 80 cells/$`\lambda_0`$:

| | fmmax | Wakis |
|---|---|---|
| TE, $`R_0`$, $`R_{\pm1}`$, $`R_{\pm2}`$ | 0.21484, 0.10495, 0.02761 | 0.21612, 0.10393, 0.02777 |
| TE, $`T_0`$, $`T_{\pm1}`$ | 0.12414, 0.19795 | 0.12409, 0.19807 |
| TM, $`R_0`$, $`R_{\pm1}`$, $`R_{\pm2}`$ | 0.02369, 0.04904, 0.04949 | 0.02398, 0.04899, 0.05030 |
| TM, $`T_0`$, $`T_{\pm1}`$ | 0.07843, 0.35040 | 0.07709, 0.35012 |

- Same grating at $`15^\circ`$ incidence in the substrate (complex Bloch fields, $`\mathbf{k}_\text{bloch} = -\mathbf{k}_\parallel`$; reflected orders $`-2\ldots1`$, transmitted $`-2\ldots0`$): maximum error $`2.2\times10^{-2}`$, $`5.1\times10^{-3}`$, $`1.2\times10^{-3}`$ (TE) and $`1.8\times10^{-2}`$, $`4.5\times10^{-3}`$, $`1.1\times10^{-3}`$ (TM) at 20, 40, 80 cells/$`\lambda_0`$; e.g. TE $`T_{-1}`$ = 0.44775 vs 0.44821, TM $`R_1`$ = 0.18890 vs 0.18981. The $`f<0`$ spectrum reproduces the mirror-image incidence ($`\eta_m(-f) = \eta_{-m}(f)`$ to $`10^{-9}`$), and the specular order leaves at $`15^\circ`$.
- Half-wave plate ($`n_x=1.5`$, $`n_y=1.2`$): an $`E_x - iE_y`$ sheet in a complex run launches pure $`L`$ at $`f>0`$ and pure $`R`$ at $`f<0`$ ($`<10^{-14}`$ of the other handedness); the transmitted $`L`$/$`R`$ powers follow $`|t_x \pm t_y|^2/4`$ (Airy amplitudes) within $`10^{-3}`$, with 99.99 % conversion at the design frequency.

**Adjoint.** The amplitudes are linear functionals of the DFT accumulators already returned by `FluxMonitor` as raw outputs (`'E0'`, `'H0'`, `'E1'`, `'H1'` = $`E_b`$, $`\bar H_c`$, $`E_c`$, $`\bar H_b`$), with fixed weights (DFT matrices, projections and admittances, which depend only on the homogeneous medium at the plane). No new transposed update is needed: the adjoint sources are those of `FluxMonitor` driven by the cotangents of these arrays. `wakis.inverse.diffraction_orders(raw, monitor, polarization)` evaluates the same formulas in JAX, so efficiency objectives such as $`|a^\uparrow_{s,(1,0)}|^2/\Phi_\text{inc}`$ are differentiated exactly; the gradient agrees with finite differences to $`\sim10^{-8}`$ for real periodic and complex Bloch fields.

**Limitations.** The medium on and next to the plane must be homogeneous, isotropic and lossless (no dispersive material), the transverse mesh uniform and the mesh spacing along the normal equal on both sides of the plane. Place the plane far enough from the structure for the evanescent orders to decay if propagating-order sums are compared with the flux. With MPI only planes normal to $`z`$ are supported (untested), and the GPU path is untested.

References:
- R. Petit (ed.), *Electromagnetic Theory of Gratings*, Springer (1980).
- M. G. Moharam and T. K. Gaylord, "Rigorous coupled-wave analysis of planar-grating diffraction", *J. Opt. Soc. Am.* **71**, 811–818 (1981), [doi:10.1364/JOSA.71.000811](https://doi.org/10.1364/JOSA.71.000811).
- V. Liu and S. Fan, "S4: A free electromagnetic solver for layered periodic structures", *Comput. Phys. Commun.* **183**, 2233–2244 (2012), [doi:10.1016/j.cpc.2012.04.026](https://doi.org/10.1016/j.cpc.2012.04.026).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), Ch. 4 (numerical dispersion).
- M. Born and E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press (1999).
- fmmax (Fourier modal method in JAX, MIT), https://github.com/facebookresearch/fmmax; invrs-gym, https://github.com/invrs-io/gym.

### 📐 Oblique incidence at constant angle and Floquet ports: `wakis.floquet`

**The $`k_\parallel`$–$`\omega`$ picture.** A single time-domain Bloch simulation fixes the tangential Bloch wavevector $`\mathbf{k}_\parallel = k_\parallel(\cos\phi, \sin\phi, 0)`$ across the entire pulse bandwidth (the spectral-FDTD formulation of [Aminian & Rahmat-Samii, 2006]). In the $`(k_\parallel, f)`$ plane, one Bloch run samples a **vertical line** $`k_\parallel = \text{const}`$, along which the incidence angle in a medium of refractive index $`n`$ varies with frequency as

```math
\theta(f) = \arcsin\!\left(\frac{c\,k_\parallel}{2\pi f n}\right), \qquad \omega = \frac{c\,k_\parallel}{n\sin\theta}.
```

Conversely, a curve of **constant incidence angle** $`\theta`$ is a **slanted ray** through the origin, $`k_\parallel(f; \theta) = (2\pi f n / c)\sin\theta`$. To obtain broadband reflectance, transmittance, diffraction-order efficiencies, and Floquet-port S-parameters at one or more constant angles $`\theta \in [\theta_{\min}, \theta_{\max}]`$ over a frequency band $`[f_{\min}, f_{\max}]`$, `wakis.floquet` (`FloquetCell`, `AngleSweep`, `resample_constant_angle`) covers the target $`(\theta, f)`$ wedge with a uniform grid of $`N_k`$ vertical fixed-$`k_\parallel`$ lines:

```math
k_{\parallel,\min} = \frac{2\pi f_{\min} n}{c}\sin\theta_{\min}, \qquad
k_{\parallel,\max} = \frac{2\pi f_{\max} n}{c}\sin\theta_{\max}, \qquad
\Delta k_\parallel = \frac{k_{\parallel,\max} - k_{\parallel,\min}}{N_k - 1}.
```

| $`(k_\parallel, f)`$ sampling & constant-$`\theta`$ rays | Constant-$`\theta`$ grating efficiencies vs RCWA |
| :---: | :---: |
| ![](img/oblique_floquet_sampling.png) | ![](img/oblique_grating_efficiencies.png) |

*Figures generated by `examples/011_oblique_grating.py` for a lossless lamellar dielectric grating ($`P = 1.5\lambda_0 = 0.45\text{ m}`$, $`h = 0.25\lambda_0 = 0.075\text{ m}`$, $`\varepsilon_\text{ridge} = 2.25`$ in air, TE incidence at $`\theta = 15^\circ`$, $`N_k = 7`$, `run_time_cycles = 120`). Summing over all propagating orders ($`m \in \{-2, -1, 0, +1, +2\}`$), the total energy $`\sum_m (R_m + T_m)`$ equals $`1.000000`$ for 1D RCWA (maximum residual $`7.8\times 10^{-15}`$) and lies in $`[0.9981, 1.0022]`$ for Wakis (maximum residual $`2.2\times 10^{-3}`$). Interpolated points adjacent to Rayleigh/Wood anomalies have larger per-order interpolation errors: across the $`m = -2`$ guided-mode resonance Fano step at $`\lambda \approx 0.297\text{ m}`$ and $`0.305\text{ m}`$ ($`|\Delta T_{-1}| = 1.3\times 10^{-2}`$ and $`8.1\times 10^{-3}`$, $`|\Delta T_{+1}| = 6.0\times 10^{-3}`$ at $`0.305\text{ m}`$) and on the $`m = +1`$ cutoff-straddling interval at $`\lambda \approx 0.330\text{ m}`$ ($`|\Delta T_{+1}| = 2.6\times 10^{-3}`$).*

**Constant-angle resampling and cubic error bound.** Each $`k_\parallel`$ task is an independent standard Bloch simulation that records the complex order amplitudes and powers on `DiffractionMonitor` planes at the target frequencies $`f_j`$. Because the tasks share no state, `AngleSweep.run(processes=...)` executes them in parallel via `multiprocessing`, while `AngleSweep.cli()` provides `--list-tasks`, `--task <id> --output <file.npz>`, and `--collect <files...>` for cluster/batch array jobs. At each fixed frequency $`f_j`$ and target angle $`\theta`$, `resample_constant_angle` evaluates the target wavevector $`k_\text{target} = (2\pi f_j n / c)\sin\theta`$ by 4-point cubic Lagrange interpolation on the uniform $`k_\parallel`$ grid (with local phase-slope gauge alignment for complex amplitudes). For a smooth response $`g(k_\parallel)`$, the pointwise interpolation error is fourth-order in $`\Delta k_\parallel`$:

```math
\left|g(k_\text{target}) - P_3(k_\text{target})\right| \le C_4\,(\Delta k_\parallel)^4 \max_{k_\parallel}\left|\frac{\partial^4 g}{\partial k_\parallel^4}\right|, \qquad
C_4 = \begin{cases} \tfrac{3}{128} & \text{(interior interval)}, \\[2pt] \tfrac{1}{24} & \text{(boundary interval)}. \end{cases}
```

`sampling_density` reports $`\Delta k_\parallel`$, the equivalent mid-band angular step $`\Delta\theta = \Delta k_\parallel / (n k_0 \cos\theta)`$, and the error factors $`C_4(\Delta k_\parallel)^4`$. Two strict invariants protect the resampling near cutoffs:
1. **No extrapolation:** if $`k_\text{target} \notin [k_{\parallel,\min}, k_{\parallel,\max}]`$, `resample_constant_angle` returns `NaN` rather than extrapolating past the sampled $`k_\parallel`$ range.
2. **Rayleigh-anomaly masking and cutoff-straddling interpolation:** diffraction orders turn from evanescent to propagating along the hyperbolic Rayleigh (Wood) cutoff curves $`|\mathbf{k}_\parallel + \mathbf{G}_{mn}| = n_\text{out} k_0`$, where $`k_{z,mn} = \sqrt{n_\text{out}^2 k_0^2 - |\mathbf{k}_\parallel + \mathbf{G}_{mn}|^2}`$ has a square-root branch point. `resample_constant_angle` masks non-propagating samples, returns `NaN` on any grid interval $`[k_i, k_{i+1}]`$ straddling an order appearance/disappearance, and shifts the 4-point cubic stencil inside the contiguous propagating segment away from the branch-point endpoint. In `AngleSweepResult.resample()`, when an order is propagating in the continuum at $`k_\text{target}`$ (`kz > 0`) inside a cutoff-straddling interval $`[k_i, k_{i+1}]`$, its efficiency is interpolated in the normal wavenumber $`q = k_{z,mn}(k_\parallel)`$ anchored by the exact threshold zero $`\eta_{mn}(q = 0) = 0`$ at the Rayleigh cutoff, and the interior orders' stencil sum is reconciled with the raw FDTD total energy at each $`k_\parallel`$ node.

**Floquet ports and generalized S-matrix.** `FloquetPort` wraps a `DiffractionMonitor` in the homogeneous lower (`side="below"`, port 1) or upper (`side="above"`, port 2) half-space of a unit cell. Each propagating Floquet harmonic $`i = (\text{port}, m, n, \text{pol})`$ with $`\text{pol} \in \{\text{TE}, \text{TM}\}`$ (represented by `FloquetMode`) is normalized to unit time-averaged power across the unit-cell area $`A = P_x P_y`$ using the discrete FIT wave admittances of `DiffractionMonitor`, and its phase is de-embedded from the monitor plane $`z_\text{mon}`$ to a stated port reference plane $`z_\text{ref}`$ via the discrete normal wavenumber $`k_{a,mn} = (2/\Delta_a)\arcsin\!\sqrt{1 - \gamma_{mn}^2}`$:

```math
a_i(f) = w^\text{in}_i(f)\,e^{\mp i\,\operatorname{sign}(f)\,k_{a,mn}(z_\text{ref} - z_\text{mon})}, \qquad
b_i(f) = w^\text{out}_i(f)\,e^{\pm i\,\operatorname{sign}(f)\,k_{a,mn}(z_\text{ref} - z_\text{mon})}.
```

Exciting the cell in incident mode $`j`$ with complex amplitude $`a_j(f)`$ yields the generalized scattering-matrix column $`S_{ij}(f) = b_i(f)/a_j(f)`$ (`s_parameters_from_ports`), and `floquet_s_matrix` assembles the full multi-mode matrix $`\mathbf{S}(f)`$. For a lossless reciprocal structure:
- **Passivity / unitarity:** energy conservation gives $`\sum_i |S_{ij}(f)|^2 = 1`$ for every incident column $`j`$, and full orthogonality $`\mathbf{S}^\dagger(f)\mathbf{S}(f) = \mathbf{I}`$ across all propagating port modes.
- **Lorentz reciprocity:** with the canonical unit-modulus basis sign factor on negative tangential wavevectors ($`\mathbf{k}_{t,\tilde{i}}(-\mathbf{k}_0) = -\mathbf{k}_{t,i}(+\mathbf{k}_0)`$, where $`\tilde{i} = (\text{port}_i, -m_i, -n_i, \text{pol}_i)`$), the scattering matrix obeys $`S_{ij}(+\mathbf{k}_0) = S_{\tilde{j}\tilde{i}}(-\mathbf{k}_0)`$ (`reciprocal_s_matrix`).

**Design rationale vs split-field FDTD.** Broadband oblique incidence in FDTD can be approached in two ways:
1. **Split-field / sine–cosine oblique FDTD** [Roden et al., 1998]: transforms Maxwell's equations into auxiliary field variables at a fixed angle $`\theta`$ so a single time-domain run covers a frequency band at constant $`\theta`$. However, the modified update equations introduce $`\sin\theta`$-dependent cross-derivatives that alter the time-stepping stencil, require specialized PML formulations, and degrade the Courant stability limit as $`\Delta t \propto \cos^2\theta / (1 + \sin\theta)`$ (vanishing at grazing incidence).
2. **Fixed-$`k_\parallel`$ Bloch sweep + resampling (`wakis.floquet`):** reuses the standard, verified complex-field FIT Bloch solver (`SolverFIT3D` + `DiffractionMonitor`) completely unchanged. Each $`k_\parallel`$ run preserves the full 3D FIT Courant step $`\Delta t`$ regardless of angle, uses standard CPML absorbers, and is embarrassingly parallel across $`k_\parallel`$ tasks.

**Limits & failure modes:**
- **Cost scaling with $`N_k`$:** total work scales linearly with the number of $`k_\parallel`$ runs $`N_k`$. Narrow bands or small angular ranges need only $`N_k = 4\text{–}7`$ runs, whereas wide bands spanning large angular ranges require proportionally more $`k_\parallel`$ samples to maintain a target $`\Delta k_\parallel`$.
- **Grazing angles ($`\theta \to 90^\circ`$):** near the light line $`k_\parallel \to n k_0`$, the angular Jacobian $`\partial\theta/\partial k_\parallel = 1/(n k_0 \cos\theta)`$ diverges so many $`k_\parallel`$ samples are required to resolve a given $`\Delta\theta`$. Simultaneously, the normal group velocity $`v_{gz} = (c/n)\cos\theta \to 0`$, requiring longer time integration and thicker CPML layers to absorb grazing waves.
- **Rayleigh (Wood) anomalies and guided-mode resonances:** when a diffraction order grazes ($`k_{a,mn} = 0`$), its square-root branch point in $`k_\parallel`$ breaks $`C^4`$ smoothness and its vanishing normal group velocity (or coupling to leaky guided-mode resonances in the grating layer) causes long-lived ringing in the time domain. Sufficient integration time (`run_time_cycles`) is required so resonant fields decay before the DFT ends, and interpolated points adjacent to a Rayleigh cutoff or guided-mode resonance Fano step exhibit larger per-order errors (e.g. $`|\Delta T_{-1}| \approx 0.008\text{–}0.013`$ at $`\lambda \approx 0.305, 0.297\text{ m}`$ and $`|\Delta T_{+1}| \approx 0.003`$ at $`\lambda \approx 0.330\text{ m}`$ in `examples/011_oblique_grating.py` with $`N_k = 7`$) unless $`\Delta k_\parallel`$ is refined locally.

**Validation** (`tests/test_061_oblique_floquet.py`):
- Dielectric slab ($`\varepsilon_r = 2.25`$, $`d = 8\text{ cm}`$) over $`1.0\text{–}1.3\text{ GHz}`$ at constant $`\theta = 30^\circ`$ and $`60^\circ`$ (TE & TM, $`N_k = 7`$): $`R(f)`$, $`T(f)`$, and complex $`S_{11}(f)`$ match the analytical transfer matrix (`slab_rt`) within $`6\times10^{-3}`$; TM reflection vanishes at Brewster's angle $`\theta_B = \arctan(1.5) \approx 56.31^\circ`$ ($`R_\text{TM} < 10^{-3}`$); total internal reflection from $`n_1 = 1.5 \to n_2 = 1.0`$ at $`\theta = 52^\circ > \theta_c = 41.81^\circ`$ gives $`R = 1`$ within $`2\times10^{-3}`$ and `NaN`-masked transmission; shifting the resampling index by 1 (`index_shift=1`) fails as required.
- Lossless sinusoidal and lamellar gratings: $`\sum_{m}(R_m + T_m) = 1`$ within $`6\times10^{-3}`$; order angles match the grating equation to $`10^{-12}\text{ rad}`$; first-order efficiencies of a shallow sinusoidal grating ($`a = 0.15\Delta z`$) match Rayleigh perturbation theory (`rayleigh_sinusoidal_grating`); broadband constant-angle efficiencies of a lamellar grating match 1D RCWA (`rcwa_1d_grating`, cross-checked against `fmmax` 1.7.1 to $`2\times10^{-4}`$) within $`4\times10^{-3}`$.
- Cubic interpolation convergence: refining $`N_k = 5 \to 9 \to 17`$ reduces the constant-$`\theta`$ error by $`>14\times`$ per halving of $`\Delta k_\parallel`$ (fourth-order $`\mathcal{O}(\Delta k_\parallel^4)`$).
- Generalized $`6\times6`$ Floquet S-matrix ($`m \in \{-1, 0, +1\}`$ on ports 1 & 2) of an asymmetric dielectric grating: at the coarse test grid $`(N_x=24, N_z=100)`$ ($`\Delta x \approx \lambda_0/14.5`$, $`\Delta z \approx \lambda_0/33`$, 6 cells across the grating thickness), unitarity holds to $`\|\mathbf{S}^\dagger\mathbf{S} - \mathbf{I}\|_\infty = 1.3\times10^{-3}`$ and Lorentz reciprocity to $`|S_{ij}(+k_{x0}) - S_{\tilde{j}\tilde{i}}(-k_{x0})| < 10^{-3}`$. The slight column-power deviation $`\sum_i |S_{ij}|^2 = 1.0013`$ ($`+1.3\times 10^{-3}`$) arises from second-order FIT spatial dispersion across the 6-cell grating thickness and finite DFT window ($`+8.8\times 10^{-4}`$ on the net monitor flux ratio) plus evanescent $`|m| \ge 2`$ near-field reactive cross-flux ($`-4.1\times 10^{-4}`$) at monitors placed $`0.31\lambda_0`$ from the grating faces when restricting $`\mathbf{S}`$ to propagating modes; doubling the grid resolution to $`(N_x=48, N_z=200)`$ reduces $`|\sum_i |S_{ij}|^2 - 1|`$ by more than $`3\times`$ to $`4.2\times 10^{-4}`$.

References:
- A. Aminian and Y. Rahmat-Samii, "Spectral FDTD: a novel computational technique for the analysis of periodic structures", *IEEE Trans. Antennas Propag.* **54**(6), 1818–1825 (2006), [doi:10.1109/TAP.2006.875484](https://doi.org/10.1109/TAP.2006.875484).
- J. A. Roden, S. D. Gedney, M. P. Kesler, J. G. Maloney, and P. H. Harms, "Time-domain analysis of periodic structures at oblique incidence: orthogonal and nonorthogonal FDTD implementations", *IEEE Trans. Microw. Theory Tech.* **46**(4), 420–427 (1998), [doi:10.1109/22.664143](https://doi.org/10.1109/22.664143).
- M. G. Moharam, E. B. Pommet, E. B. Grann, and T. K. Gaylord, "Stable implementation of the rigorous coupled-wave analysis for surface-relief gratings: enhanced transmittance matrix approach", *J. Opt. Soc. Am. A* **12**(5), 1077–1086 (1995), [doi:10.1364/JOSAA.12.001077](https://doi.org/10.1364/JOSAA.12.001077).

### 📥🗿 Geometry Importing & Embedded Boundaries

Wakis uses [PyVista](https://docs.pyvista.org/) to classify imported solids at the staggered electric and magnetic sample locations.

```{note}
**Added in v0.9.0:** primal and dual material masks, physical Field coordinates, and TF/SF PEC boundary completion.
```

**Sampling methods:**

- The default `"auto"` uses `"voxelize_rectilinear"` for uniform spacing and signed distance for nonuniform spacing.
- The `"legacy"` method inserts each interval's actual midpoint and uses PyVista's signed distance. Samples at distance $d \leq 0$ belong to the solid. The distance sign assumes a closed surface with outward-facing triangle winding.

Both use one shared **2× reference lattice**: even indices are primal nodes; odd indices are interior dual nodes.

- **Primal grid:** `x`, `y`, `z`.
- **Dual (tilde) grid:** `tx`, `ty`, `tz`, corresponding to $\tilde{x}$, $\tilde{y}$, $\tilde{z}$.

The dual arrays include the domain endpoints. Field samples use their interior entries, `tx[1:-1]`, `ty[1:-1]`, and `tz[1:-1]`:

| Component | Primal: E/J, ε, σ | Dual: H, μ |
| --- | --- | --- |
| x | `(tx[1:-1], y, z)` | `(x, ty[1:-1], tz[1:-1])` |
| y | `(x, ty[1:-1], z)` | `(tx[1:-1], y, tz[1:-1])` |
| z | `(x, y, tz[1:-1])` | `(tx[1:-1], ty[1:-1], z)` |

Primal and dual refer to the edges carrying E and H; their component coordinates mix the two grids as shown above.

**Storage and allocation:**

- Each solid has boolean Fields in `grid.primal_masks` and `grid.dual_masks`, bound to the matching coordinate dictionaries.
- Each Field contains three Fortran-ordered component blocks. Together they store **6N booleans per solid**, where $N=N_xN_yN_z$.
- Inactive terminal planes are false; other boundary samples are classified directly.
- The solver assigns inverse permittivity/conductivity from primal masks and inverse permeability from dual masks. Later solids overwrite earlier assignments; other samples retain background coefficients.

This is a **staircase point classification**, without interface averaging or conformal boundaries. Subpixel smoothing and SIBC are not supported. Scalar cell labels are no longer generated. Mask plots use the selected primal/dual Field component: the 3D plot shows occupied display voxels, while the slice plot builds only the selected 2D plane. Display voxels span halfway between neighboring samples and are truncated at domain boundaries; they do not change the material sampling.

**PEC consistency for TF/SF:**

The scalar incident model sets $E_z=0$, but the sampled staircase wall can
leave longitudinal vacuum edges at nodes where the potential has a conductor
boundary reaction. The discrete magnetic curl then drives $E_z$ on those
edges. Longitudinal completion aligns the time-domain wall with this model.

During TF/SF initialization, before material matrices and conductivity timestep
limits are built, Wakis completes **only z-directed edges throughout the domain**.
A candidate edge needs a sampled three-edge PEC path around an adjacent $xz$
or $yz$ face: the two transverse sides and the opposite longitudinal side.
For example, the positive-$x$ detour requires

$$
\varepsilon^{-1}_{x,i,j,k}=0,\qquad
\varepsilon^{-1}_{z,i+1,j,k}=0,\qquad
\varepsilon^{-1}_{x,i,j,k+1}=0.
$$

The three other transverse neighbours supply equivalent alternatives. All
conditions use the original sampled edges; newly completed edges do not
propagate completion to further neighbours.

This rule never joins separate sampled conductors because an existing PEC path
already connects the candidate's endpoints. It is more conservative than global
connectivity: longer or remote paths do not authorize completion.
Only Boolean masks for one adjacent pair of transverse planes are needed,
using auxiliary storage proportional to $N_xN_y$. No connectivity graph or
component labels are constructed for completion. Transverse inverse-permittivity
coefficients, material masks, permeability, conductivity, and inactive terminal
storage remain unchanged. **Direct-source simulations do not apply completion.**

Completion still changes the effective longitudinal PEC wall. It can close a
sampled vacuum or dielectric edge with an existing three-edge PEC detour,
including a slot in a connected conductor. It cannot reconstruct
unresolved geometry or guarantee preservation of every physical gap. Refine
narrow features and do not assume identical TF/SF and direct-source materials.

This completion rule is a **Wakis adaptation**. The underlying edge/node
representation and discrete gradient/curl identities follow
[Clemens and Weiland (2001)](https://doi.org/10.2528/PIER00080103).

| STL geometry | Imported material mask |
| ----- | ---- |
|  ![](img/STL_solid.png)     |  ![](img/STL_mask.png)    |

Future versions aim to include a more advanced meshing algorithm for improved fidelity near corners and edges.

### 🟢 Conformal FIT: partially filled cells, subpixel dielectrics and thin sheets

Staircased cell masks move a curved or oblique boundary by up to a cell. The resulting error in resonant frequencies, phase and impedances is first order in the cell size $`\Delta`$. `GridFIT3D(conformal=...)` and `GridFIT3D(sheets=...)` instead keep the boundary inside the cells. They change only the metric and material coefficients of the FIT update, so the time step stays linear in the fields. All of it is opt-in, and the default staircase path and its regression data are unchanged. The implementation is in `wakis/conformal.py`.

**Geometry.** For every STL solid (triangulated, oriented outwards) Wakis computes exact intersections with the grid for the polygonal surface:

- the sections of the surface with the node planes $`w=w_k`$, as oriented segments with the solid on their left;
- for each primary edge, the length inside the solid along its grid line. With the crossings $`c_m`$ of the line and $`s_m=\pm1`$ for entering or leaving, the inside length up to $`x`$ is $`F(x)=\sum_m s_m (x-c_m)_+`$, evaluated with cumulative sums;
- for each primary face, the area inside the solid, from Green's theorem $`A = \tfrac12\oint (u\,dv - v\,du)`$ over the boundary of (section ∩ face). This boundary is the section contour split at the grid lines, plus the inside parts of the face sides, which contribute $`\Delta u\,\ell_\text{right} + \Delta v\,\ell_\text{top}`$ in face-local coordinates;
- for each E edge, the volume fraction of the solid in its dual cell. It is integrated exactly in $`x,y`$ (section areas) and with `conformal_subsamples` midpoint planes along $`z`$, which is exact for geometry extruded along $`z`$.

Degenerate positions, such as faces on node planes or vertices on grid lines, are resolved by evaluating the geometry with two opposite shifts of $`10^{-7}\Delta`$. The maximum of the two results (or the minimum, for holes in a PEC background) makes surfaces belong to the conductor. A 100³ grid with a sphere of $`8\times10^4`$ triangles takes about 1.3 s of geometry work plus 1.2 s for the stability estimate below.

**Conformal PEC (Dey–Mittra / PBA type).** Faraday's law on a face is integrated only over its part outside the conductor. With $`\ell_e`$ the open part of the edge length $`L_e`$ and $`A_f`$ the open part of the face area,

```math
\mu A_f \frac{d H_f}{dt} = -\sum_{e\in\partial f} \pm\, \ell_e E_e ,
```

that is, `solver.L` holds $`\ell_e`$ and `solver.iA` holds $`1/A_f`$, while the dual (E) update is unchanged. Edges with $`\ell_e=0`$ get `ieps = 0`. With a PEC background (`bg='pec'`) the conductor is everything outside the non-PEC solids, so an accelerator cavity given as a vacuum STL is conformal too. This is the locally conformal FDTD of Dey and Mittra [Dey & Mittra, 1997], written in FIT form as in the Perfect Boundary Approximation [Krietenstein et al., 1998]. Overlapping PEC solids are combined with the maximum of their covered lengths and areas, which is an approximation of the union.

**Stability treatment (Wakis choice).** A small open area $`A_f`$ makes the face "stiff" and, with $`\ell`$ of order $`\Delta`$, reduces the stable time step without bound. The update can be written as $`\mathbf H' = \mathbf H - \Delta t\,\mathbf A\mathbf E`$, $`\mathbf E' = \mathbf E + \Delta t\,\mathbf B\mathbf H'`$ with $`\mathbf B\mathbf A = \mathbf D_1\mathbf C^H\mathbf D_2\mathbf G\,\mathbf C\mathbf D_4`$, where $`\mathbf D_1 = \varepsilon^{-1}/\tilde A`$, $`\mathbf D_2 = \tilde L`$, $`\mathbf D_4 = \ell`$ and $`\mathbf G = \mu^{-1}\cdot`$(inverse face areas). This product is similar to the Hermitian positive semi-definite $`\mathbf R\mathbf C^H\mathbf D_2\mathbf G\mathbf C\mathbf R`$, $`\mathbf R=(\mathbf D_4\mathbf D_1)^{1/2}`$, as long as $`\mathbf D_2\mathbf G`$ is symmetric positive semi-definite. The leapfrog is then stable for $`\Delta t < 2/\sqrt{\lambda_\max}`$, with a conserved discrete energy. Wakis keeps this structure and replaces $`\operatorname{diag}(1/A_f)`$ by

```math
\mathbf G = \mathbf T^T \operatorname{diag}(1/\hat A)\,\mathbf T,\qquad \hat A = \mathbf T A .
```

Here a face is unstable when $`A_f < \tfrac12\,\theta\,\max_e(\ell_e h_{\perp,e})`$, with $`h_{\perp,e}`$ the face size perpendicular to edge $`e`$. This is the criterion of the legacy Wakis ECT solver, used here with $`\theta=0.5`$. An unstable face sends its flux to stable in-plane neighbours along its longest open edge, with weights $`(2,-1)`$ to the first and second neighbour. Its field is then the linear extrapolation $`H_u = 2H_1 - H_2`$, a uniform field is reproduced exactly, and the second-order convergence of Dey–Mittra is kept. Plain cell merging (weight 1) costs an $`O(\Delta)`$ error: the TE11 error of a circular cavity at 96 cells across went from $`6\times10^{-5}`$ to $`1.2\times10^{-3}`$. Faces without stable neighbours fall back to the area $`\theta A_\text{stab}`$.

The time step is then $`\Delta t = \min(\Delta t_\text{default}, \texttt{cfln}\cdot 2/\sqrt{\lambda_\max})`$. $`\lambda_\max`$ is computed with Lanczos iterations (with a 1 % margin, see *Tensor subpixel averaging* for the recurrence) and stored in `solver.conformal_dt_max`. A user-given `dt` above the limit triggers a warning. In the tests the limit is 0.85–1.0 times the Yee limit for curved PEC (0.86 for the sphere, independent of resolution), so with the default `cfln=0.5` the step is reduced by at most about 15 %. For the patch template it is 0.67 times the Yee limit (thin substrate cells and the sheet-edge correction of faces next to the edge, see below).

**Conformal dielectrics (`conformal=True` or `'all'`).** On each E edge the inverse permittivity is the diagonal of the anisotropic subpixel average [Farjadpour et al., 2006; Kottke et al., 2008]

```math
\varepsilon^{-1}_{cc} = n_c^2\,\langle\varepsilon^{-1}\rangle + (1-n_c^2)\,\langle\varepsilon\rangle^{-1},
```

with $`\langle\cdot\rangle`$ the volume average over the dual cell of the edge and $`\mathbf n`$ the normal of the nearest surface triangle. Later solids replace earlier ones where they overlap: $`f_j \leftarrow f_j(1-f_k)`$. The conductivity is averaged arithmetically, and `imu` keeps the cell masks. FIT has one E component per edge, so the off-diagonal terms $`n_xn_y(\langle\varepsilon^{-1}\rangle-\langle\varepsilon\rangle^{-1})`$ are dropped. The method is therefore second order when $`\mathbf E`$ is parallel or normal to the interface (dielectric rod in a cavity, TM0: errors $`1.2\times10^{-4}`$, $`3.5\times10^{-5}`$, $`3\times10^{-6}`$ at 24/48/96 cells, against $`2\times10^{-2}`$, $`5\times10^{-3}`$, $`1.6\times10^{-3}`$ for the staircase). It is only first order for $`\mathbf E`$ crossing a curved interface obliquely: for the TE1 mode of the same cavity the error is $`4.6\times10^{-3}`$, $`2.1\times10^{-3}`$, $`1.0\times10^{-3}`$, comparable to the staircase. `conformal='pec'` keeps the conformal PEC and assigns each dielectric edge the material with the largest share of its dual cell.

**Thin PEC sheets.** A sheet is a planar zero-thickness polygon (`sheets={name: PolyData}`, `rectangle_sheet`, or an STL solid with material `'sheet'`). It must lie on a node plane normal to x, y or z; oblique sheets are not supported. The open lengths and areas of the edges and faces in its plane are computed from the polygon outline as above, so a sheet edge between nodes cuts its edges and faces partially. This coverage alone still leaves the edge $`0.15`$–$`0.37\,\Delta`$ too far out, depending on its position between the nodes, because the field at a knife edge is singular, $`\propto r^{-1/2}`$. The empirical one-third-cell rule of `patch_antenna` comes from this offset.

**Knife-edge correction (Wakis adaptation of the static-field corrections of [Shorthouse & Railton, 1992]).** Near a straight sheet edge along $`t`$, with $`s`$ pointing away from the metal and $`w`$ normal to the sheet, the static field is $`F=\sqrt{\zeta}`$, $`\zeta = s + i w`$, with the branch cut on the metal. $`\operatorname{Re}F`$ is the potential of the field with charge at the edge, and also $`E_t`$ of the field with current along the edge; $`\operatorname{Im}F`$ is its stream function. Every material coefficient within 1.5 cells of an axis-aligned sheet edge is scaled by the ratio of its exact voltage-to-flux relation for $`F`$ to the standard FIT one:

| quantity | exact relation used | factor on |
| --- | --- | --- |
| $`E_s`$, $`E_w`$ (charge at the edge) | $`e = \Delta\operatorname{Re}F`$ along the edge, $`d = \Delta\operatorname{Im}F`$ across its dual face | `ieps` |
| $`E_t`$ (current along the edge) | $`e = \operatorname{Re}F`$ at the node, $`d = \iint_{\tilde A}\operatorname{Re}F`$ (closed form) | `ieps` |
| $`H_s`$, $`H_w`$ faces | $`b = \Delta\operatorname{Re}F`$ along the face, $`h = \Delta\operatorname{Im}F`$ along its dual edge | inverse face area |

Dual faces and edges keep their FIT position. Where one crosses the sheet, the principal branch goes around the tip, so the discrete Gauss and Ampère laws exclude the charge and current on the sheet piece inside the dual cell. With this convention the static singular field solves the discrete equations exactly. Unstable faces next to the edge redistribute their flux with the ratio of the knife-edge fields instead of the linear extrapolation. Objects at the sheet corners (beyond the ends of an edge) are not corrected, except $`E_t`$ edges that reach beyond the corner: these are corrected on the part beside the sheet. The factors are kept in `solver.conformal_ieps_factor`, so that materials written later (templates) are corrected the same way. `sheet_edge_correction=False` disables the correction.

In a PEC box with a fin, the effective edge position is within $`0.004\Delta`$ of the physical one for any position of the edge between nodes when the charge is at the edge, against $`0.15`$–$`0.37\Delta`$ without the correction. When the current runs along the edge it is within $`0.02`$–$`0.04\Delta`$, against $`0.12`$–$`0.33\Delta`$. The correction is exact only for the singular term. Regular fields near the edge, such as a uniform $`E_w`$ through a sheet that does not perturb it, see $`O(\Delta^2)`$ perturbations of the order of $`10^{-3}`$ at 15 cells across a cavity. At patch corners the field has a stronger singularity, which is not modelled. In a 3D air patch (2 mm cells, sweep of the patch width) the corrected resonance still moves by up to 1 % when a non-radiating edge approaches a node from below. The sweep of the length, where the radiating edges carry the charge, is smooth. This residual edge-position dependence is the main limitation of the sheet model.

**Differentiability.** All conformal quantities are fixed coefficients: $`\ell`$ in `solver.Ds`, the non-diagonal $`\mathbf G`$ in `solver.iDa` (and in the CPML derivative operators), and the corrected `ieps`. The update stays linear. `AdjointStepper` transposes the solver's own operators, so the adjoint remains exact, including the non-diagonal redistribution (dot-product identity $`\le 10^{-13}`$ relative for PEC and CPML in `tests/test_028_conformal.py`). The geometry itself (STL, sheet outline) is not differentiated. A `MaterialGrid` design region overlapping conformal dielectrics or sheet edges would overwrite their `ieps`; keep design regions away from them.

**MPI.** Each rank computes the conformal geometry of its z slab (ghost layers included). The redistribution groups of x and y faces (an unstable face and its receivers) extend up to two cells along z, so a group can straddle a slab face. Built on the slab alone, the two ranks chose different groups, and the global operator was neither the serial one nor symmetric: a PEC ball on 3 ranks was unstable. Each rank therefore gathers the open lengths and areas of a window of `MPI_HALO` = 8 layers around its owned layers from the ranks that own them, builds $`\mathbf G`$ on that window and keeps the rows of its slab. A row of $`\mathbf G`$ couples faces up to 4 layers apart and depends on the classification of faces up to 6 layers away and on their edges one layer further, so 7 layers fix it. Entries in columns outside the owned layers (faces of other ranks, and the high ghost layer, whose flux needs E beyond the slab) act every step on $`\mu^{-1}\mathbf C\mathbf D_s\mathbf e`$ of those faces, computed by their owner and exchanged with one `Alltoallv` (`conformal.ConformalHalo`). The MPI fields then equal the serial ones (test_048 at 2 to 6 ranks). The `Alltoallv` is a collective, so these runs synchronise all ranks once per step. The stable time step is estimated on each slab's principal block of $`\mathbf G`$ and the minimum is taken over the ranks. A principal block cannot have a larger eigenvalue than the whole operator (Cauchy interlacing), so this estimate can lie slightly above the global limit, as the per-slab estimate did before. The MPI adjoint raises when such remote couplings exist. `scheme='tete'` has none (x and y faces are not redistributed).

**Limitations.** GPU is untested. SIBC and PML are rejected (CPML works). `save_to_h5` and `mpi_gather_asGrid` do not carry `conformal`/`sheets`. The permeability is not averaged. Merged faces assume a uniform $`\mu`$. The ±shift convention makes edges and faces lying exactly on a PEC surface closed.

**Legacy cell masks (corrected 2026-10-19).** `_apply_stl_materials` first writes the legacy staircase: a cell with any of its 8 nodes inside a PEC solid gets `ieps = 0` on its lower-corner edges, which thickens the solid by up to a cell towards −x, −y, −z (upstream behaviour, issue #92). The conformal step then rewrites `ieps` and `sigma` on every edge from the conformal geometry (PEC solids enter only through $`\ell`$; edges with $`\ell = 0`$ get `ieps = 0`). Until 2026-10-19 this rewrite ran only when a dielectric solid was present or the background was PEC. With PEC-only STL solids in a non-PEC background (also with `sheets` only), the legacy zeros survived on edges with $`\ell > 0`$, and the conformal PEC was worse than the staircase and first order: TM010 of a PEC tube $`+5.8`$ %, $`+2.8`$ % at 8/16 cells per radius (staircase $`+4.8`$ %, $`+2.2`$ %); B4 dipole resonance −6.0 % at $`h_t = a`$. Fixed: $`-2.3\times10^{-3}`$, $`-5.5\times10^{-4}`$ (order 2.1), `tests/test_048_conformal_pec_mask.py`. Reviving the open edges lowers the stable step of PEC-only geometries slightly (rotated box: 0.96 → 0.86 of the Yee limit; sphere: 0.97 → 0.88), inside the 0.85–1.0 range quoted above.

**Validation** (`tests/test_028_conformal.py`, all in the time domain with a matrix-pencil fit of the ring-down and the leapfrog dispersion removed):

| Case | Mesh | Reference | Staircase / plain | Conformal |
| --- | --- | --- | --- | --- |
| PEC sphere, TM11 ($`x=2.7437`$) | 16/24/32 cells across $`2a`$ | analytic | −12 %, −10 %, −8 % (1st order) | $`3.1\times10^{-3}`$, $`9.2\times10^{-4}`$, $`4.8\times10^{-4}`$ (order 2.6) |
| PEC circular cavity TE11/TM01 (2D, eigenvalues) | 24/48/96 across $`2.4b`$ | analytic | 13 %, 6.6 %, 3.4 % | $`1.1\times10^{-3}`$, $`2.5\times10^{-4}`$, $`6\times10^{-5}`$ (order 2) |
| Rod-loaded cavity TM0, $`\varepsilon_r=4`$ | 24/48/96 | Bessel matching | $`2\times10^{-2}`$ … $`1.6\times10^{-3}`$ ('pec') | $`1.2\times10^{-4}`$ … $`3\times10^{-6}`$ ('all') |
| Fin in a PEC box, edge at 51 mm | 2 mm (edge mid-cell) / 1 mm (on node) | fine-mesh Richardson | $`4.5`$/$`5.4\times10^{-3}`$ and $`2.1`$/$`3.0\times10^{-3}`$ | $`1.1\times10^{-4}`$/$`9\times10^{-6}`$ and $`6.2`$/$`1.9\times10^{-4}`$ |
| Patch template, FR-4, 15/20/30 cells/λ (slow) | edges between nodes | Δ→0 extrapolation −2.3 % vs TLM | −7.3/−6.0 % at 20/30 (no correction), −2.5/−2.7 % (empirical $`\Delta/3`$) | −3.4/−2.4/−3.1 % (`thin_sheet=True`, no correction) |
| PEC STL tube in vacuum, TM010 (non-PEC background, PEC-only solids; `test_048`) | 8/16 cells per radius | analytic | $`+4.8\times10^{-2}`$, $`+2.2\times10^{-2}`$ | $`-2.3\times10^{-3}`$, $`-5.5\times10^{-4}`$ (order 2.1; before the 2026-10-19 fix $`+5.8`$/$`+2.8\times10^{-2}`$, order 1.05) |
| Stability: PEC ball + rod + sheet, 20 000 steps | 14×12×12 | bounded energy | — | no growth |

References:
- S. Dey and R. Mittra, "A locally conformal finite-difference time-domain (FDTD) algorithm for modeling three-dimensional perfectly conducting objects", *IEEE Microwave and Guided Wave Letters* **7**(9), 273–275 (1997).
- B. Krietenstein, R. Schuhmann, P. Thoma and T. Weiland, "The Perfect Boundary Approximation technique facing the big challenge of high precision field computation", *Proc. LINAC'98*, Chicago, pp. 860–862 (1998), [JACoW TH4041](https://epaper.kek.jp/l98/PAPERS/TH4041.PDF).
- A. Farjadpour, D. Roundy, A. Rodriguez, M. Ibanescu, P. Bermel, J. D. Joannopoulos, S. G. Johnson and G. W. Burr, "Improving accuracy by subpixel smoothing in the finite-difference time domain", *Opt. Lett.* **31**, 2972–2974 (2006), [doi:10.1364/OL.31.002972](https://doi.org/10.1364/OL.31.002972).
- C. Kottke, A. Farjadpour and S. G. Johnson, "Perturbation theory for anisotropic dielectric interfaces, and application to subpixel smoothing of discretized numerical methods", *Phys. Rev. E* **77**, 036611 (2008), [doi:10.1103/PhysRevE.77.036611](https://doi.org/10.1103/PhysRevE.77.036611).
- D. B. Shorthouse and C. J. Railton, "The incorporation of static field solutions into the finite difference time domain algorithm", *IEEE Trans. Microwave Theory Tech.* **40**(5), 986–994 (1992).

### 🧊 Tensor subpixel averaging: `conformal='tensor'` and `MaterialGrid(smoothing='tensor')`

The diagonal average of `conformal='all'` is first order whenever $`\mathbf E`$ crosses a curved or oblique dielectric interface, because it drops the off-diagonal entries of the averaged tensor. `conformal='tensor'` keeps them. It is opt-in; without it every code path, operator and regression result is unchanged. The implementation is in `wakis/tensor_averaging.py`.

**Averaged tensor** [Farjadpour et al., 2006; Kottke et al., 2008]. For a pixel cut by a planar interface with unit normal $`\mathbf n`$ and fill fraction $`f`$, the effective inverse permittivity that makes the first-order perturbation of the eigenfrequencies vanish is

```math
\mathbf T = \langle\varepsilon^{-1}\rangle\,\mathbf n\mathbf n^T + \langle\varepsilon\rangle^{-1}(\mathbf I - \mathbf n\mathbf n^T)
= \langle\varepsilon\rangle^{-1}\mathbf I + a\,\mathbf n\mathbf n^T,\qquad a = \langle\varepsilon^{-1}\rangle - \langle\varepsilon\rangle^{-1} \ge 0 .
```

Every E edge $`e`$ (component $`c`$) has its own pixel, the dual cell of `conformal='all'`, with $`f_e`$, $`\mathbf n_e`$ and $`a_e`$. Its diagonal entry $`T_{cc}(e)`$ is exactly the 'all' value, kept in `solver.ieps`.

**Symmetric corner (octant) operator (Wakis construction).** The off-diagonal entries couple $`E_c`$ to the other two D components, which live on other edges. Each primary cell is split into eight octants, one per corner. The octant at a corner contains one x, one y and one z edge: the three edges leaving that corner into the cell. With $`\mathbf W = \operatorname{diag}(\ell\tilde A)`$ the energy weights of the E edges (open length times dual area), the material operator is

```math
\mathbf E = \mathbf N\mathbf D,\qquad \mathbf N = \operatorname{diag}(\varepsilon^{-1}) + \mathbf W^{-1}\mathbf S,\qquad
S_{ab} = \sum_{o\ni a,b} \frac{V_o}{8}\,s_o\,\tfrac12\big(T_{ij}(a) + T_{ij}(b)\big),
```

for the edges $`a`$ (component $`i`$) and $`b`$ (component $`j\ne i`$) of each octant $`o`$ of a cell of volume $`V_o`$. For a uniform $`T_{ij}`$ this is $`E_i \mathrel{+}= T_{ij}\,\overline{D_j}`$, with $`\overline{D_j}`$ the average of the four $`D_j`$ around the $`E_i`$ edge. That is the off-diagonal interpolation of Meep [Farjadpour et al., 2006; Oskooi et al., 2010]. Averaging $`T_{ij}`$ over the two edges makes $`\mathbf S`$, and so $`\mathbf W\mathbf N`$, symmetric, as in the symmetric FDTD schemes for anisotropic dielectrics [Werner & Cary, 2007]. The pixel tensors come from the conformal geometry: $`f_e`$ is the exact dual-cell fraction and $`\mathbf n_e`$ the normal of the nearest surface triangle.

**Positive definiteness and stability.** With the per-octant share $`d_{o,e} = \varepsilon^{-1}_e W_e/\tilde V_e`$ of the diagonal ($`\tilde V_e = \sum_{o\ni e} V_o/8`$),

```math
\mathbf W\mathbf N = \sum_o \frac{V_o}{8}\,\mathbf P_o^T\big(\mathbf D_o + s_o\mathbf t_o\big)\mathbf P_o + \operatorname{diag}\big(\mathbf W\varepsilon^{-1} - \textstyle\sum_o \tfrac{V_o}{8}\mathbf P_o^T\mathbf D_o\mathbf P_o\big),
```

where $`\mathbf P_o`$ picks the three octant edges, $`\mathbf D_o = \operatorname{diag}(d_o)`$ and $`\mathbf t_o`$ is the off-diagonal $`3\times3`$ block. The last term is zero for edges inside the domain and non-negative at partial (conformal PEC) edges. The scale $`s_o\le1`$ is reduced only where $`\lambda_\min(\mathbf D_o^{-1/2}\mathbf t_o\mathbf D_o^{-1/2}) < -0.99`$, so every octant block is positive definite and $`\mathbf W\mathbf N`$ is SPD. Couplings to edges with $`\varepsilon^{-1}=0`$ (PEC, ghost cells) are dropped. In all tests $`s_o = 1`$ everywhere ($`\lambda_\max \le 0.4`$). Then the update $`\mathbf H' = \mathbf H - \Delta t\mathbf A\mathbf E`$, $`\mathbf E' = \mathbf E + \Delta t\,\mathbf N\tilde{\mathbf A}^{-1}\mathbf C^H\tilde{\mathbf L}\mathbf H'`$ conserves a discrete energy and is stable for $`\Delta t < 2/\sqrt{\lambda_\max(\mathbf B\mathbf A)}`$. $`\mathbf B\mathbf A`$ is similar to a Hermitian PSD matrix, so its eigenvalues are real. With $`\mathbf N = \mathbf W^{-1}(\mathbf W\operatorname{diag}(\varepsilon^{-1}) + \mathbf S)`$, $`\mathbf S = \mathbf W\mathbf K`$ Hermitian, the nonzero eigenvalues of $`\mathbf B\mathbf A = \mathbf N\tilde{\mathbf A}^{-1}\mathbf C^H\tilde{\mathbf L}\mathbf G\mathbf C\mathbf L`$ equal those of $`\mathbf P\mathbf Q`$ (cyclic permutation), $`\mathbf P = \mathbf L\mathbf N\tilde{\mathbf A}^{-1} = \tilde{\mathbf A}^{-1}(\mathbf W\operatorname{diag}(\varepsilon^{-1}) + \mathbf S)\tilde{\mathbf A}^{-1}`$ and $`\mathbf Q = \mathbf C^H\tilde{\mathbf L}\mathbf G\mathbf C`$, both Hermitian PSD ($`\mathbf L\mathbf W^{-1} = \tilde{\mathbf A}^{-1}`$). $`\mathbf P\mathbf Q`$ is self-adjoint in the $`\mathbf P`$-semi-inner product, and the Lanczos recurrence for $`\mathbf P^{1/2}\mathbf Q\mathbf P^{1/2}`$ needs only products with $`\mathbf P`$ and $`\mathbf Q`$: $`\beta_{j+1}\mathbf r_{j+1} = \mathbf Q\mathbf z_j - \alpha_j\mathbf r_j - \beta_j\mathbf r_{j-1}`$, $`\mathbf z_j = \mathbf P\mathbf r_j`$, $`\alpha_j = \mathbf z_j^H\mathbf Q\mathbf z_j`$, $`\beta_{j+1}^2 = \tilde{\mathbf r}^H\mathbf P\tilde{\mathbf r}`$ [Saad, *Numerical Methods for Large Eigenvalue Problems*, 2nd ed., SIAM 2011, ch. 6] (`wakis._lanczos`; for the diagonal case $`\mathbf P`$ is diagonal and this is the usual Lanczos for $`\mathbf R\mathbf C^H\mathbf D_2\mathbf G\mathbf C\mathbf R`$). It stops when the residual estimate of the largest Ritz pair is below $`10^{-3}\theta`$ (the ARPACK criterion), runs only on the edges with $`P_{ee}>0`$, stores five vectors and uses multi-threaded sparse products (or CuPy with `use_gpu`). Converged tightly it agrees with Arnoldi iterations on $`\mathbf B\mathbf A`$ itself to $`10^{-9}`$ (test); at the default tolerance both scatter by $`\sim10^{-5}`$. $`\Delta t = \min(\Delta t_\text{default}, \texttt{cfln}\cdot 2/\sqrt{\lambda_\max})`$ (`solver.conformal_dt_max`). A cheap a-priori bound also holds: each octant block is at most $`(1+\mu_\max)\mathbf D_o`$, $`\mu_\max = \max_o \lambda_\max(s_o\mathbf D_o^{-1/2}\mathbf t_o\mathbf D_o^{-1/2}) < 2`$, so the tensor step is stable at $`\Delta t_\text{diag}/\sqrt{1+\mu_\max} > 0.57\,\Delta t_\text{diag}`$. With the default `cfln = 0.5` the time step is therefore never reduced by the tensor; it was unchanged in all tests.

**Time step (Wakis construction).** $`\mathbf N`$ differs from the diagonal only on the coupled edges $`R`$, so the step is the solver's own diagonal step followed by a local correction:

```math
\mathbf E^* = \mathbf E^n + \Delta t\,\varepsilon^{-1}(\mathbf C^H\ldots\mathbf H - \mathbf J),\qquad
\mathbf E^{n+1}_R = \mathbf E^*_R + \mathbf K'(\mathbf E^*_R - \mathbf E^n_R),\qquad
K'_{ab} = \frac{S_{ab}}{W_a\,\varepsilon^{-1}_b} .
```

This works for every backend and step variant (NumPy/MKL, CuPy with `cupyx` sparse, CPML, TFSF, conductivity, Bloch phases on wrapped couplings), costs one sparse product on $`|R|`$ edges per step and keeps the step linear. With MPI the couplings reach one $`z`$ layer into the ghost layers; the E ghost layers are exchanged once more after the correction. Couplings to edges of dispersive (ADE) groups are dropped, so dispersive solids keep the diagonal average and the corrections act on disjoint edges.

**Adjoint.** The correction is linear in $`(\mathbf E^*, \mathbf E^n)`$, so `AdjointStepper` adds its transpose:

```math
\boldsymbol\lambda_{E^*,R} = (\mathbf I + \mathbf K'^H)\boldsymbol\lambda_{E^{n+1},R},\qquad \boldsymbol\lambda_{E^n,R} \mathrel{+}= -\mathbf K'^H\boldsymbol\lambda_{E^{n+1},R} .
```

The dot-product identity holds to $`10^{-17}`$ relative (PEC and CPML). For the gradient, the step is $`\mathbf E^{n+1} = \mathbf E^n + \mathbf N\mathbf g^n`$ with $`\mathbf g^n = \Delta t(\ldots)`$ the increment of $`\mathbf D`$, recorded on the design and coupled edges. Then $`\partial F/\partial\varepsilon^{-1}_a = \sum_n \lambda^{n+1}_a g^n_a`$ and $`\partial F/\partial S_{ab} = \sum_n (\lambda^{n+1}_a g^n_b/W_a + \lambda^{n+1}_b g^n_a/W_b)`$, with $`\boldsymbol\lambda^{n+1}`$ the adjoint of the corrected $`\mathbf E^{n+1}`$.

**Density designs: `MaterialGrid(..., smoothing='tensor')` (Wakis adaptation).** For a density $`\rho`$ (normally filtered and projected) the design edges take, instead of the arithmetic interpolation, the averaged tensor of a pixel with fill fraction $`f_e = \operatorname{clip}(\mathbf P\rho, 0, 1)`$ and normal from the density gradient $`\mathbf g_e = \mathbf G\rho`$ (trilinear interpolation of nodal central differences):

```math
\mathbf T_e = \frac{\mathbf I}{\langle\varepsilon\rangle} + a\,\mathbf m\mathbf m^T,\quad
\mathbf m = \frac{\mathbf g}{\sqrt{|\mathbf g|^2+\delta^2}},\quad
\langle\varepsilon\rangle = \varepsilon_\min + \Delta\varepsilon f,\quad
\langle\varepsilon^{-1}\rangle = \frac{1-f}{\varepsilon_\min} + \frac{f}{\varepsilon_\max},
```

with $`\delta = 10^{-2}/h_\text{design}`$, so that $`\mathbf m`$ is the unit normal at an interface ($`|\mathbf g|\sim 1/h`$) and goes smoothly to zero (isotropic arithmetic mean) in uniform regions. Using the density as fill fraction and its gradient as normal is the idea of Meep's `MaterialGrid(do_averaging=True)` [Oskooi et al., 2010; Hammond et al., 2021]. The subpixel-smoothed projection of [Hammond et al., 2025] goes further and also derives the fill fraction from the filtered density and its gradient; it is not implemented here. $`\mathbf T_e`$ enters as above: diagonal in `ieps`, off-diagonals through the corner couplings. The map $`\rho\mapsto(\varepsilon^{-1}, \mathbf S)`$ is smooth, and `MaterialGrid.vjp` applies the exact chain rule through $`f`$ ($`\partial\langle\varepsilon\rangle^{-1}/\partial f = -\Delta\varepsilon/\langle\varepsilon\rangle^2`$, $`\partial\langle\varepsilon^{-1}\rangle/\partial f = 1/\varepsilon_\max - 1/\varepsilon_\min`$) and $`\mathbf m`$ ($`\partial m_i/\partial g_k = \delta_{ik}/\sqrt q - g_ig_k/q^{3/2}`$, $`q = |\mathbf g|^2+\delta^2`$). The octant scales $`s_o`$ are treated as constants, which is exact as long as no octant is clamped (`solver.tensor_operator.n_clamped == 0`). The finite-difference check agrees to $`\le 10^{-6}`$ relative. `apply` raises if $`\Delta t`$ exceeds the a-priori bound above (never with `cfln` $`\le 0.5`$).

**Limitations.** One E component per edge remains: the D components of the corner reconstruction lie on both sides of the interface in a cut cell. Some modes therefore still converge at first order, but with a much smaller constant. The prototype study found the same for every Cartesian variant; only interface-conforming meshes remove it. Dispersive pixels get the diagonal of the averaged tensor at every frequency, without couplings (see "Dispersive subpixel averaging" below for why). The MPI adjoint does not support the tensor correction. `field_energy` still uses the diagonal permittivity. The geometry (normals, fill fractions of STL solids) is not differentiated. Memory: $`\mathbf K'`$ has about 5.3 nonzeros per coupled edge and about 14 per primary cell touching an anisotropic edge (2.6 coupled edges per such cell; dielectric sphere at 16–32 cells across). In CSR that is about 0.2 kB per interface cell, plus one stored increment per coupled edge and step in an adjoint run.

**Validation** (`tests/test_035_tensor_averaging.py`; leapfrog dispersion removed, eigenvalues of the discrete operators as a cross-check):

| Case | Mesh | Reference | `'all'` (diagonal) | `'tensor'` |
| --- | --- | --- | --- | --- |
| 2D rod in a square PEC box, $`\varepsilon_r=6`$, TE dipole mode (eigenvalues) | 32/64/128/192 cells across | Delaunay FIT with interface nodes, Richardson | $`2.7, 1.2, 0.43, 0.16\times10^{-3}`$ | $`1.3, 1.4, 0.48, 0.26\times10^{-4}`$ |
| same, TE $`n=0`$ mode ($`\mathbf E`$ tangential, oblique to the grid) | 32/64/128/192 | same | $`6.6, 3.9, 2.0, 1.35\times10^{-3}`$ (order 0.8) | $`2.1, 0.50, 0.17, 0.089\times10^{-3}`$ (order 1.6) |
| same, TE mode 4 | 32/64/128/192 | same | $`1.05, 0.53, 0.25, 0.16\times10^{-3}`$ | $`6.8, 2.4, 0.87, 0.47\times10^{-4}`$ |
| same, TM (E$`_z`$) | 32 | same | $`5.7\times10^{-5}`$ | identical time series |
| 3D dielectric sphere ($`\varepsilon_r=6`$, radius $`b/2`$) in a PEC sphere, TM$`_1`$ (two probes, max) | 16/24/32/48/64 cells across $`2b`$ | Riccati–Bessel matching | $`1.4, 0.96, 0.71, 0.48, 0.37\times10^{-2}`$ (1st order) | $`2.9, 0.82, 0.80, 0.39, 0.31\times10^{-4}`$ (at the level of the PEC wall error and the grid splitting of the degenerate mode) |
| same, TE$`_1`$ ($`\mathbf E`$ tangential to the sphere, oblique to the grid) | 16/24/32/48 | same | $`7.3, 6.8, 5.9, 4.3\times10^{-3}`$ (order 0.5) | $`7.2, 3.3, 1.8, 0.81\times10^{-3}`$ (order 2) |
| Stability: dielectric ball and rod, PEC ball, sheet; 20 000 steps | 14×12×12 | bounded energy | — | no growth |
| Adjoint dot product, PEC and CPML | 14×12×12 | $`\langle U x,y\rangle = \langle x,U^Ty\rangle`$ | — | $`\sim10^{-17}`$ |
| `MaterialGrid(smoothing='tensor')` gradient vs central differences | 9×9 design, 2D TE | $`h=10^{-5}`$ | — | $`\le 10^{-6}`$ |

References:
- A. Oskooi, D. Roundy, M. Ibanescu, P. Bermel, J. D. Joannopoulos and S. G. Johnson, "Meep: A flexible free-software package for electromagnetic simulations by the FDTD method", *Comput. Phys. Commun.* **181**, 687–702 (2010), [doi:10.1016/j.cpc.2009.11.008](https://doi.org/10.1016/j.cpc.2009.11.008).
- G. R. Werner and J. R. Cary, "A stable FDTD algorithm for non-diagonal, anisotropic dielectrics", *J. Comput. Phys.* **226**(1), 1085–1101 (2007).
- A. Hammond, A. Oskooi, S. G. Johnson and S. Ralph, "Photonic topology optimization with semiconductor-foundry design-rule constraints", *Opt. Express* **29**(15), 23916–23938 (2021), [doi:10.1364/OE.431188](https://doi.org/10.1364/OE.431188).
- A. M. Hammond, A. Oskooi, I. M. Hammond, M. Chen, S. E. Ralph and S. G. Johnson, "Unifying and accelerating level-set and density-based topology optimization by subpixel-smoothed projection", [arXiv:2503.20189](https://arxiv.org/abs/2503.20189) (2025).
- Farjadpour et al. (2006) and Kottke et al. (2008): see "Conformal FIT" above.

### 🪙 Dispersive subpixel averaging: metals and dispersive dielectrics at interfaces

Kottke averaging (sections above) is derived for frequency-independent media. A cell cut by the surface of a metal or of a Lorentz/Debye dielectric needs the averaged permittivity at every frequency. Before this section was implemented, conformal modes averaged only $`\varepsilon_\infty`$ and put the poles on the staircased cell mask. This is also what Meep does: "Meep only does subpixel averaging of the *instantaneous* (i.e., infinite frequency) part of $`\varepsilon`$ and $`\mu`$. The dispersive part is not averaged at all" (Meep documentation, *Subpixel Smoothing*, "What about Dispersive Materials?"). For a Drude metal with $`\varepsilon_\infty=1`$ in vacuum, that is the staircase. The implementation is in `wakis/tensor_dispersive.py`. It is used automatically for STL solids with a `DispersiveMaterial` when `conformal='all'` or `'tensor'`, and by `MaterialGrid(material=..., smoothing='tensor')`.

**Averaged permittivity of a dispersive pixel.** A pixel with fill fractions $`f_m`$ (background included) and interface normal $`\mathbf n`$ is a laminate on the pixel scale. The tangential field sees the parallel combination and the normal field the series combination [Kottke et al., 2008]:

```math
\varepsilon_t(\omega) = \sum_m f_m\varepsilon_m(\omega),\qquad
\frac{1}{\varepsilon_n(\omega)} = \sum_m \frac{f_m}{\varepsilon_m(\omega)},\qquad
T_{cc}(\omega) = \frac{n_c^2}{\varepsilon_n(\omega)} + \frac{1-n_c^2}{\varepsilon_t(\omega)} .
```

$`\varepsilon_t`$ is again a pole model, with the pole strengths scaled by $`f_m`$. $`1/\varepsilon_n`$ is not: its poles are the zeros of $`\sum_m f_m/\varepsilon_m`$, which depend on $`f`$. For a Drude metal ($`\varepsilon_\infty`$, $`\omega_p`$, $`\gamma`$) in a dielectric $`\varepsilon_d`$ it is a Lorentz pole (Wakis derivation):

```math
\varepsilon_n(\omega) = \frac{\varepsilon_d\varepsilon_\infty}{A} + \frac{f\,\varepsilon_d^2\omega_p^2/A^2}{\Omega^2-\omega^2+i\gamma\omega},\qquad
A = f\varepsilon_d + (1-f)\varepsilon_\infty,\quad \Omega^2 = \frac{(1-f)\,\omega_p^2}{A} .
```

Here $`f`$ is the metal fraction. Re-fitting such effective poles per cell is the route of the dispersive contour-path method [Mohammadi et al., 2008], which uses Z-transforms. For multi-pole metals (gold: one Drude and five Lorentz poles) it needs a root search per cell, and the effective numerators are no longer of Lorentz form.

**Sub-capacitor network (Wakis construction).** Wakis instead realizes the series combination directly. This is the auxiliary-field idea of splitting the normal field per medium; Deinega and Valuev [2007] split $`E`$ into a parallel part and two normal parts, each driving its own polarization current (method as summarized by Hamm et al. [2014]). On edge $`c`$, $`T_{cc}(\omega)`$ is the elastance of capacitors in series that share the edge's displacement $`D`$:

- one series capacitor per dispersive material $`m`$, weight $`c_k = n_c^2 f_m`$, with the material's own model;
- one tangential capacitor, weight $`c_k = 1-n_c^2`$, with the mixed model $`\varepsilon_t`$ (static part $`\sum_m f_m\varepsilon_{\infty,m}`$, poles of material $`m`$ with multiplier $`\mu = f_m`$).

Each capacitor has a voltage $`u_k`$ and polarizations $`p`$ driven by $`u_k`$ through the unchanged ADEs of `wakis.dispersive`, so the edge field is the sum of the capacitor voltages:

```math
\frac{D}{\varepsilon_0} = \varepsilon_{\infty,k}\,u_k + \sum_p \mu_{kp}\,p_{kp},\qquad
E_c = \sum_k c_k u_k\ (+\ \text{static series terms of non-dispersive media}) .
```

Inside a material ($`f=1`$, no normal) a single tangential capacitor remains, identical to the bulk ADE update. Series capacitors of non-dispersive media are static and stay in `ieps`. The instantaneous part $`\sum_k c_k/\varepsilon_{\infty,k}`$ is exactly the $`\varepsilon_\infty`$-averaged `ieps` that `wakis.conformal` already computes. The network therefore adds only the dynamic remainder, as a local correction after the unchanged solver step (any backend):

```math
\Delta Q_k = \sum_e b_{ke}\,\frac{D_e^{n+1}-D_e^n}{\varepsilon_0} = \sum_e b_{ke}\,\varepsilon_{r,s,e}(E^*_e-E^n_e),\qquad
E^{n+1}_e = E^*_e + \sum_k c_{ek}\Big(u_k^{n+1}-u_k^n-\frac{\Delta Q_k}{\varepsilon_{\infty,k}}\Big).
```

$`u^{n+1}`$ follows from the discretization of Section "Dispersive materials" applied to each capacitor. Lorentz and Drude poles are explicit, $`p^{n+1} = \alpha p^n+\xi p^{n-1}+\zeta u^n`$. Debye poles and the conductivity use the trapezoidal rule, which gives one scalar division per capacitor:

```math
u^{n+1} = \frac{(\varepsilon_\infty-\mu\beta-\mu\hat\sigma)\,u^n + \Delta Q - \sum_L\mu(p_L^{n+1}-p_L^n) - \sum_D\mu(\kappa-1)p_D^n}{\varepsilon_\infty+\mu\beta+\mu\hat\sigma} .
```

The discrete edge permittivity is then the exact Kottke combination of the *discrete* bulk permittivities $`\varepsilon_d(\omega)`$ of `DispersiveMaterial.epsilon_discrete`. For lossless Drude and Lorentz media the whole scheme equals the continuous-time one at the frequency $`2\sin(\omega\Delta t/2)/\Delta t`$, which the validation below uses to remove the leapfrog error exactly. The update is linear in $`(E^*, E^n, u, p)`$. Its transpose, in `AdjointStepper` through `NetworkTranspose`, is

```math
\lambda_{u'} = \lambda_{u}^{\mathrm{ext}} + \mathbf C^T\lambda_{E'} + \textstyle\sum_D\beta\lambda_{p_D'},\quad
\lambda_{\mathrm{acc}} = \lambda_{u'}/\mathrm{den},\quad
\lambda_{E^*} \mathrel{+}= \varepsilon_{r,s}\mathbf B^T\big(\lambda_{\mathrm{acc}} - \mathbf C^T\lambda_{E'}/\varepsilon_\infty\big),
```

with the pole multipliers transposed as in `_DispersiveTranspose`. Memory: 1.3–1.4 capacitors per edge with a dispersive share (sphere at 16–24 cells across). That is about 65 B per such edge for a one-pole material and 170 B for gold (6 poles), and the run time goes up by 15 % (Drude) to 40 % (gold) for a sphere filling 6 % of the box.

**Passivity and stability (Wakis proof sketch).** Write the state as the displacements $`\mathbf D`$ (edges), $`\mathbf H`$, the capacitor polarizations $`\mathbf P`$ and velocities. The stored electric energy is

```math
U = \tfrac12\mathbf D^T\mathbf R\,\mathbf D + \sum_k \frac{V_k}{2}\Big[\frac{(q_k - \sum_p\mu_{kp}P_{kp})^2}{\varepsilon_0\varepsilon_{\infty,k}} + \sum_p\frac{\mu_{kp}\,\omega_{0,p}^2}{\varepsilon_0 S_p}P_{kp}^2\Big],\qquad q_k = \mathbf b_k\cdot\mathbf D,
```

where $`\mathbf R\succeq 0`$ is the static elastance of the non-dispersive series parts (diagonal) and $`V_k`$ the capacitor's share of the dual volume. Every term is a positive semi-definite quadratic form, so the semi-discrete system is passive whenever every material is ($`\gamma,\tau,\sigma\ge0`$, $`S_p = \Delta\varepsilon\,\omega_0^2`$ or $`\omega_p^2 \ge 0`$). In the lossless case the update is exactly the leapfrog of $`\ddot{\mathbf X} = -\mathbf M^{-1}\nabla^2U\,\mathbf X`$ for $`\mathbf X = (\mathbf D,\mathbf P)`$: the D rows come from the curl–curl operator, and the P rows are the explicit central-difference ADEs. $`\mathbf M^{-1} = \operatorname{diag}(\mathbf C^H\tilde{\mathbf D}\ldots\mathbf C,\ \varepsilon_0 S_p/\mu)`$ is symmetric positive semi-definite, so $`\mathbf M^{-1}\nabla^2 U`$ has real non-negative eigenvalues. The step is stable iff $`\Delta t^2\lambda_{\max}/4 \le 1`$. A capacitor holds poles of total strength $`\Omega_k^2 = \sum_p\mu_p S_p/\varepsilon_{\infty,k}`$, and for the parallel mixture this is a weighted mediant bounded by the materials' bulk $`\Omega_m^2 = \sum_p S_p/\varepsilon_{\infty,m}`$. The bounds $`(q-\sum P)^2 \le (1+\theta)q^2 + (1+\theta^{-1})(\sum\mu S)(\sum P^2/\mu S)`$ split $`U`$ into a field part, which is at most $`(1+\theta)`$ times the static ($`\varepsilon_\infty`$-averaged) operator, and independent oscillators. Optimizing $`\theta`$ gives the sufficient condition

```math
r^2 + \frac{(\Delta t\,\Omega_{\max}/2)^2}{1-(\Delta t\,\omega_{0,\max}/2)^2} \le 1,\qquad r = \frac{\Delta t}{\Delta t_\text{static}},
```

with $`\Delta t_\text{static}`$ the Lanczos/Arnoldi limit of the $`\varepsilon_\infty`$-averaged conformal operators (`solver.conformal_dt_max`). For a single lossless Drude pole in bulk this is exactly the sharp condition $`(\omega_p\Delta t/2)^2 + C^2 \le \varepsilon_\infty`$ of Section "Dispersive materials". The weights $`c_k`$ and fractions $`f`$ cancel, so subpixel averaging never tightens the time step beyond the bulk materials. `DispersiveNetwork.stability_bound` evaluates the condition, and the solver raises if it fails. Damping ($`\gamma`$, central differences) and the trapezoidal Debye and conductivity terms only remove energy. For Debye and $`\sigma`$ this is shown numerically (decay test below), not by the bound. The energy argument needs the network to be a sum of positive forms $`\mathbf b_k\mathbf b_k^T`$ ($`\mathbf C = \mathbf W^{-1}\mathbf B^T\operatorname{diag}(V)`$). The diagonal network has this form; the full tensor below does not.

**Why dispersive pixels get no off-diagonal couplings (Wakis analysis).** The full averaged tensor is $`\mathbf T(\omega) = z_t(\mathbf I-\mathbf n\mathbf n^T) + z_n\mathbf n\mathbf n^T`$, with $`z_t = 1/\varepsilon_t`$ and $`z_n = 1/\varepsilon_n`$. For one pixel it is positive real. The Cartesian operator of `conformal='tensor'`, however, takes the diagonal of each edge from that edge's own pixel and the off-diagonal entries from averages over neighbouring pixels. In an octant block the elastance $`z_t(f_a)`$ of pixel $`a`$ then multiplies the coefficient matrix $`\begin{pmatrix}1-n_a^2 & -n_an_b/2\\ -n_an_b/2 & 0\end{pmatrix}`$, which is indefinite. Where $`z_t(f_a)`$ has a pole, the block is not positive real. That happens at the mixture's epsilon-near-zero frequency $`(1-f_a)\varepsilon_1 + f_a\varepsilon_2(\omega)=0`$, which exists in some cut cell at every frequency where a metal has $`\operatorname{Re}\varepsilon<0`$. Equivalently, the off-diagonal coefficient $`a = z_n - z_t`$ alone has $`\operatorname{Im}a = -f\operatorname{Im}\varepsilon_2\,(|\varepsilon_2|^{-2}-|\varepsilon_t|^{-2}) < 0`$ (active) whenever $`|\varepsilon_t|<|\varepsilon_2|`$.

This was tested directly. `studies/tensor-dispersive/coupled.py` adds the dispersive off-diagonals $`T_{ij}(\omega)`$ to the corner couplings with the same capacitor engine (linear, exact transpose). On short runs it reproduces the static full-tensor accuracy for a Lorentz rod (second order: $`-1.9\times10^{-3}`$ at 32 cells to $`-8.5\times10^{-5}`$ at 192, against $`+6.1\times10^{-3}`$ to $`+1.8\times10^{-3}`$ for the diagonal). But in the 24–32 cell rod of the long-run tests, the field grows exponentially:

| Medium | Growth of $`\lVert E\rVert`$ |
| --- | --- |
| Lossless Drude | $`10^{32}`$ in $`2\times10^4`$ steps |
| Lossy Drude ($`\gamma = 0.05\,\omega_p`$) | $`10^{56}`$ in $`5\times10^4`$ steps |
| Lossless Lorentz | $`10^{39}`$ in $`5\times10^4`$ steps |

It is bounded for Debye and for a strongly damped Lorentz pole. Positive-real alternatives that share one tensor per octant are first order and less accurate than the diagonal. Two were tested on the frozen-$`\varepsilon`$ eigenvalues of the dielectric rod of `tests/test_035` (TE $`n=0`$): the exact octant fraction and normal ($`1.0\times10^{-2}`$, $`6.4\times10^{-3}`$, $`3.5\times10^{-3}`$, $`1.7\times10^{-3}`$ at 32–256 cells), and the average of the two edge tensors ($`1.5\times10^{-2}`$, $`7.7\times10^{-3}`$, $`3.9\times10^{-3}`$ at 32–128). The edge-pixel tensor gives $`-2.1\times10^{-3}`$ to $`-5.8\times10^{-5}`$ and the diagonal $`6.7\times10^{-3}`$ to $`1.0\times10^{-3}`$. The prototype reproduces the Wakis `'all'`/`'tensor'` numbers of `test_035` to two digits. A passive coupling needs the cross terms of the tangential part, $`-z_t n_in_j`$, to be carried by a positive form whose diagonal mixes the tangential elastances of pixels offset along the normal by half a cell. For a smooth field, full coupling forces a 50 % mixture, a series (harmonic) average across the interface instead of the parallel one, which is first order. Dispersive pixels therefore keep the provably passive diagonal, and non-dispersive pixels in `'tensor'` mode keep their full tensor.

**Accuracy for metals.** Kottke averaging rests on first-order perturbation theory, and its error constant contains $`1/\varepsilon_t`$ and $`\varepsilon_n`$. For $`\operatorname{Re}\varepsilon_m<0`$ these diverge in cells whose fraction is near the mixture's ENZ ($`\varepsilon_t = 0`$) or series pole ($`1/\varepsilon_n = 0`$). Such cells are local resonators near the frequencies of interest. The plasmon error therefore converges only at first order and not monotonically with the mesh. For dielectric-like media (Debye, Lorentz below resonance) the network has the accuracy of the static diagonal average. Okada and Cole [2012] report the same shift of surface-plasmon resonances by interpolated effective permittivities. For second-order plasmonics, use the interface-conforming `wakis.unstructured` solver ($`1.3\times10^{-5}`$ on the Drude rod below).

**Validation** (`tests/test_038_tensor_dispersive.py`; studies in `studies/tensor-dispersive/`, 2D on 8 CPU cores and 3D on the L4 GPU of the project VM). Frequencies are from harmonic inversion of the ring-down after a symmetric dipole pulse, with the leapfrog error removed. "Cells" means cells inside the cavity (rod) or in the box (sphere).

| Case | Reference | Staircase | Previous `'all'` ($`\varepsilon_\infty`$ only, = Meep) | Dispersive diagonal (this) |
| --- | --- | --- | --- | --- |
| 2D lossless Drude rod, $`k_pa=4`$, $`b=a/2`$, PEC cavity, TE $`n=1`$ plasmon ($`\varepsilon=-0.20`$); cells 1.5k / 6.0k / 10.6k / 23.9k / 42.5k / 95.7k | Bessel matching | $`+0.13`$ (spurious dominant mode), $`-5.2\times10^{-3}`$, $`+2.5\times10^{-3}`$, $`+9.7\times10^{-4}`$, $`+8.8\times10^{-4}`$, $`-1.5\times10^{-4}`$ | $`-1.5\times10^{-2}`$, $`+1.4\times10^{-2}`$, $`+1.5\times10^{-2}`$, $`+1.0\times10^{-2}`$, $`+7.7\times10^{-3}`$, $`+6.5\times10^{-3}`$; spurious modes of comparable amplitude | $`-1.0\times10^{-2}`$, $`-3.9\times10^{-3}`$, $`-2.9\times10^{-3}`$, $`-2.1\times10^{-3}`$, $`-1.7\times10^{-3}`$, $`-1.2\times10^{-3}`$; one dominant mode |
| 2D lossless Lorentz rod ($`\varepsilon(\omega_\text{ref})=6`$, test_035 geometry), TE $`n=0`$; 32/64/128/192 cells across | Delaunay FIT, Richardson | — | $`-4.2\times10^{-2}`$, $`-2.1\times10^{-2}`$, $`-1.0\times10^{-2}`$, $`-6.7\times10^{-3}`$ | $`+6.1\times10^{-3}`$, $`+3.6\times10^{-3}`$, $`+1.8\times10^{-3}`$, $`+1.2\times10^{-3}`$ (= static diagonal Kottke, order 1) |
| Conductive Debye slab, faces 0.3 cells off the nodes, $`R(f)`$ 0.6–1.4 GHz | Fabry–Pérot | $`1.6\times10^{-2}`$ | — | $`2.9\times10^{-3}`$ |
| 3D lossless Drude sphere ($`b=a/2`$, $`k_pa=6`$) in a PEC sphere; 16/24/32/48 cells across $`2b`$ (47k–1.2M cells), GPU | Riccati–Bessel matching | TM$`_1`$ ($`ka=4.52995`$): none at 16, $`+9.2\times10^{-3}`$ at 24, $`-9.9\times10^{-3}`$ at 48 (crowded spectrum, not run at 32) | TM$`_1`$: $`-1.4\times10^{-3}`$, —, $`+1.4\times10^{-2}`$, — (crowded) | TM$`_1`$ (weakly excited): $`-1.7\times10^{-2}`$, $`-9.9\times10^{-4}`$, $`-6.0\times10^{-3}`$, $`+3.4\times10^{-4}`$ (erratic); TM$`_3`$ ($`ka=5.29458`$, dominant): $`-3.1\times10^{-3}`$, $`-1.8\times10^{-3}`$, $`-1.9\times10^{-3}`$, $`-8.5\times10^{-4}`$ |
| 3D isolated lossless Drude sphere ($`k_p=4`$ m$`^{-1}`$, $`b=0.2`$ m), dipole LSPR with CPML, 16/24/32 cells across $`2b`$ (1.7M/5.8M/13.8M cells), GPU | complex Mie pole of $`a_1`$, $`kb = 0.4287+0.0110i`$ (quasi-static $`0.462`$) | 24 cells: $`\operatorname{Re}k`$ $`+1.8\times10^{-2}`$, $`\operatorname{Im}k`$ 86 % low (previous `'all'` identical) | — | $`\operatorname{Re}k`$: $`+5.6\times10^{-3}`$, $`-9.1\times10^{-4}`$, $`-1.7\times10^{-2}`$ (not monotone); $`\operatorname{Im}k`$ (radiative damping) 45–62 % low, independently of the domain size (0.75/1.5 m), the CPML thickness (10/30 cells) and the mesh (unresolved, see limitations) |
| Bulk (filled box), Drude + Lorentz + Debye + $`\sigma`$ | old ADE | — | — | identical to rounding |
| Long runs, $`5\times10^4`$ steps: lossless Drude, Lorentz, Drude + Lorentz | bounded | — | — | max/min of $`\lVert E\rVert`$ < 3 |
| Lossy (Drude, Lorentz, Debye, $`\sigma`$) | decaying | — | — | $`<0.1`$ of initial after $`3\times10^4`$ steps, never above |
| Adjoint dot product, `'all'`/`'tensor'`, PEC/CPML, all pole types | $`\langle Ux,y\rangle = \langle x,U^Ty\rangle`$ | — | — | $`\le 5\times10^{-17}`$; $`>10^{-8}`$ with one transposed coefficient perturbed by $`10^{-3}`$ |
| `MaterialGrid(material=Drude+Lorentz+Debye+σ, smoothing='tensor')`, 9×9 design, PEC/CPML | central differences, $`h=10^{-5}`$ | — | — | $`2\times10^{-10}`$ to $`9\times10^{-9}`$ |

For the Drude rod, the time-domain staircase results here differ from the "Wakis staircase" column of the unstructured-FIT table ($`2.8\times10^{-3}`$ at 42.5k). That table used a different source and probe and picked the strongest mode in a crowded spectrum. With the dipole filter used here, the staircase spectrum is dominated by spurious modes up to 64 cells (strongest mode $`+13`$ %), and from 96 cells on it settles at $`\sim9\times10^{-4}`$. The new diagonal converges monotonically, but slowly (order 0.7–1 in $`h`$): at 42.5k and 95.7k cells it is 4.6 and 5.2 times more accurate than the previous `'all'`, but 2 and 8 times less accurate than the staircase. The staircase error changes sign and is not monotone. For a lossless plasmon, Kottke averaging does not beat a fine staircase; its benefits are a clean spectrum at coarse meshes, monotone convergence, and smooth dependence on the geometry, which matters for gradients.

**`MaterialGrid(material=M, smoothing='tensor')`.** The design edges get the diagonal network of a pixel between `eps_min` and `M`, with fraction $`f = \operatorname{clip}(\mathbf P\rho)`$ and normal $`\mathbf m`$ from the density gradient (as in "Tensor subpixel averaging"). Each edge has a tangential capacitor ($`c=1-m_c^2`$, $`\varepsilon_\infty = (1-f)\varepsilon_\min + f\varepsilon_{\infty,M}`$, $`\mu=f`$) and a series capacitor ($`c = m_c^2 f`$). `ieps` holds the static Kottke value with $`\varepsilon_{\infty,M}`$. No off-diagonal couplings are created. The design parameters enter the step only through `ieps`, $`c`$, $`\varepsilon_\infty`$ and $`\mu`$, so `AdjointSimulation` records $`\Delta Q`$, $`u^n`$, $`u^{n+1}`$ and the pole sums $`L=\sum_L(p'-p)`$ and $`D_s=\sum_D(\kappa-1)p`$ per capacitor and step, and accumulates

```math
\frac{\partial F}{\partial c} = \sum_n\lambda_E\Big(u'-u-\frac{\Delta Q}{\varepsilon_\infty}\Big),\quad
\frac{\partial F}{\partial\varepsilon_\infty} = \sum_n\Big[\lambda_{u'}\frac{u-u'}{\mathrm{den}} + \lambda_E\frac{c\,\Delta Q}{\varepsilon_\infty^2}\Big],\quad
\frac{\partial F}{\partial\mu} = \sum_n\lambda_{u'}\frac{-L_s u - L - D_s - L_s u'}{\mathrm{den}},
```

plus $`\partial F/\partial\,\mathtt{ieps} = \sum_n\lambda_E\varepsilon_0\Delta Q`$. Here $`L_s = \sum_D\beta + \sigma\Delta t/2\varepsilon_0`$ and $`\lambda_{u'}`$ is the total adjoint of the new capacitor voltage. The chain rule through $`f`$ and $`\mathbf m`$ follows `MaterialGrid._network_vjp`. The stored record takes $`5\times2\times8`$ B per design edge and step.

**Limitations and failure modes.**

- First order for metals, with a non-monotone error (resonant cut cells). No off-diagonal couplings on dispersive pixels (proved non-passive, observed unstable).
- One normal per edge (the last solid cutting the dual cell); several dispersive solids in one cell are mixed with the conformal overlap rule.
- Not covered:
  - MPI: each rank builds the network of its slab, as the ADE groups do.
  - The MPI adjoint.
  - Bloch phases (the network is real).
  - `field_energy`, which omits the capacitor energies.
  - Gradients of STL geometry.
- A dispersive tensor design cannot be combined with conformal dispersive solids in the same solver. Its design edges carry no couplings, even where $`\rho`$ selects the dielectric.
- The radiative damping of the open Drude sphere comes out ~45 % below the Mie pole for every setting tried, while its real part agrees to $`10^{-3}`$. The cause is not identified (a check against a non-dispersive dielectric sphere is the next step); use the real parts only.
- `conformal='pec'` and staircase grids keep the previous behaviour: poles on the cell mask, with the edges of the face weighted 1/2 by `add_dispersive_material`.

References:
- A. Deinega and I. Valuev, "Subpixel smoothing for conductive and dispersive media in the finite-difference time-domain method", *Opt. Lett.* **32**(23), 3429–3431 (2007), [doi:10.1364/OL.32.003429](https://doi.org/10.1364/OL.32.003429).
- A. Mohammadi, H. Nadgaran and M. Agio, "Contour-path effective permittivities for the two-dimensional finite-difference time-domain method", *Opt. Express* **13**(25), 10367–10381 (2005), [doi:10.1364/OPEX.13.010367](https://doi.org/10.1364/OPEX.13.010367).
- A. Mohammadi, T. Jalali and M. Agio, "Dispersive contour-path algorithm for the two-dimensional finite-difference time-domain method", *Opt. Express* **16**(10), 7397–7406 (2008), [doi:10.1364/OE.16.007397](https://doi.org/10.1364/OE.16.007397).
- J. Hamm, F. Renn and O. Hess, "Dispersive media subcell averaging in the FDTD method using corrective surface currents", *IEEE Trans. Antennas Propag.* **62**(2), 832–838 (2014), [doi:10.1109/TAP.2013.2292073](https://doi.org/10.1109/TAP.2013.2292073), [arXiv:1303.1403](https://arxiv.org/abs/1303.1403).
- A. Okada and D. Cole, "Effective permittivity for FDTD calculation of plasmonic materials", *Micromachines* **3**(1), 168–179 (2012), [doi:10.3390/mi3010168](https://doi.org/10.3390/mi3010168).
- C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light by Small Particles*, Wiley (1983), ch. 4 (Mie coefficients of a sphere).
- Kottke et al. (2008): see "Conformal FIT"; the ADE discretization: see "Dispersive materials".

#### ⏱️ Time-varying media and photonic time crystals: `wakis.time_varying`

When material parameters change in time—at an abrupt temporal interface $\varepsilon_r(t) = \varepsilon_1 \to \varepsilon_2$, in a temporal slab ($\varepsilon_1 \to \varepsilon_2 \to \varepsilon_1$), under periodic modulation $\varepsilon_r(t) = \bar{\varepsilon}_r(1 + m\cos\Omega t)$ (a photonic time crystal, PTC), or during rapid plasma creation $\omega_p(t)$—spatial translation invariance in a homogeneous region preserves the wavevector $\mathbf{k}$ while breaking time-translation invariance (frequency conversion and non-conservation of electromagnetic energy) [Morgenthaler, 1958; Mendonça & Shukla, 2002; Galiffi et al., 2022].

**Temporal boundary conditions ($\mathbf{D}$ and $\mathbf{B}$ continuity).** Integrating Ampère–Maxwell's and Faraday's laws over an infinitesimal interval $[t_0 - \delta t,\, t_0 + \delta t]$ across a temporal jump at $t_0$ in a source-free, finite-conductivity medium gives

```math
\mathbf{D}(t_0^+) - \mathbf{D}(t_0^-) = \lim_{\delta t\to 0}\int_{t_0-\delta t}^{t_0+\delta t}\bigl(\nabla\times\mathbf{H} - \sigma(t)\mathbf{E}\bigr)\,dt = \mathbf{0},\qquad
\mathbf{B}(t_0^+) - \mathbf{B}(t_0^-) = -\lim_{\delta t\to 0}\int_{t_0-\delta t}^{t_0+\delta t}\nabla\times\mathbf{E}\,dt = \mathbf{0}.
```

Because bounded $\mathbf{E}$ and $\mathbf{H}$ have finite spatial curls, the fluxes $\mathbf{D} = \varepsilon_0\varepsilon_r(t)\mathbf{E} + \mathbf{P}$ and $\mathbf{B} = \mu_0\mu_r(t)\mathbf{H}$ are continuous across a temporal interface, whereas $\mathbf{E}$ and $\mathbf{H}$ jump instantaneously as $E(t_0^+) = (\varepsilon_1/\varepsilon_2)E(t_0^-)$ and $H(t_0^+) = (\mu_1/\mu_2)H(t_0^-)$.

**Time-level centering and $\mathbf{D}$-conserving FIT update.** On the leapfrog grid:
- $\mathbf{E}^n$, $\mathbf{D}^n = \varepsilon_0\varepsilon_{\text{eff}}(t^n)\mathbf{E}^n$, and Drude/Lorentz auxiliary polarizations $\mathbf{p}_k^n = \mathbf{P}_k^n/\varepsilon_0$ live at integer times $t^n = n\Delta t$.
- $\mathbf{H}^{n+1/2}$, $\mathbf{B}^{n+1/2} = \mu_0\mu_{\text{eff}}(t^{n+1/2})\mathbf{H}^{n+1/2}$, and $\sigma(t^{n+1/2})$ live at half-integer times $t^{n+1/2} = (n + \tfrac{1}{2})\Delta t$.

Let $E^\star$ be the provisional electric field returned by the underlying non-dispersive step with static reference permittivity $\varepsilon_s = 1/(\varepsilon_0\,\text{ieps})$, so $\Delta d_{\text{curl}} = \varepsilon_s(E^\star - E^n) = \frac{\Delta t}{\varepsilon_0}\bigl[(\widetilde{\mathbf{C}}\mathbf{H})^{n+1/2} - \mathbf{J}_{\text{src}}^{n+1/2}\bigr]$. Integrating $\partial_t\mathbf{D} + \sigma(t)\mathbf{E} = \nabla\times\mathbf{H} - \mathbf{J}_{\text{src}}$ over $[t^n, t^{n+1}]$ yields (`TimeVaryingMixin._one_step_time_varying`, Wakis adaptation of the conservative flux form to the `DispersiveMixin` post-step wrapper):

```math
\varepsilon_{\text{eff}}(t^{n+1})E^{n+1} - \varepsilon_{\text{eff}}(t^n)E^n + \hat{s}^{n+1/2}(E^{n+1} + E^n) + w\sum_k(p_k^{n+1} - p_k^n) = \Delta d_{\text{curl}},\qquad \hat{s}^{n+1/2} = \frac{w\,\sigma(t^{n+1/2})\Delta t}{2\varepsilon_0},
```

where $\varepsilon_{\text{eff}}(t) = (1 - w)\varepsilon_{\text{bg}} + w\,\varepsilon_r(t)$. Across a lossless dielectric switch ($\sigma = 0$, no poles), $D^{n+1} = D^n + \varepsilon_0\Delta d_{\text{curl}}$ holds to machine precision, and in the static limit ($\varepsilon_r, \sigma$ constant) the update reduces identically to `DispersiveMixin._one_step_dispersive`. For a `TimeVaryingDrude` pole, newborn electrons at an ionization front are created at rest ($\mathbf{J}_p$ continuous), governed by $\ddot{p}_k + \gamma(t)\dot{p}_k + \omega_0^2(t)p_k = \omega_p^2(t)E$ [Wilks et al., 1988; Mendonça, 2001].

**Temporal Fresnel coefficients, energy, and wave action.** A forward wave $\propto e^{i(kz - \omega_1 t)}$ in $(\varepsilon_1, \mu_1)$ encountering an abrupt switch to $(\varepsilon_2, \mu_2)$ at $t_0$ converts to $\omega_2 = \omega_1(n_1/n_2)$ and splits into forward ($+k$, time-refracted) and backward ($-k$, time-reflected) waves (`temporal_fresnel_coefficients`) [Morgenthaler, 1958; Mendonça & Shukla, 2002; Galiffi et al., 2022]:

```math
\tau_D = \frac{D_+}{D_0} = \frac{1}{2}\!\left(1 + \frac{\eta_1}{\eta_2}\right),\quad
\rho_D = \frac{D_-}{D_0} = \frac{1}{2}\!\left(1 - \frac{\eta_1}{\eta_2}\right),\quad
\tau_E = \frac{\varepsilon_1}{\varepsilon_2}\tau_D,\quad
\rho_E = \frac{\varepsilon_1}{\varepsilon_2}\rho_D,
```

with $\eta_i = \sqrt{\mu_i/\varepsilon_i}$ and $n_i = \sqrt{\varepsilon_i\mu_i}$. Total electromagnetic energy changes by $W_2/W_1 = \frac{1}{2}\bigl(\frac{\varepsilon_1}{\varepsilon_2} + \frac{\mu_1}{\mu_2}\bigr)$, whereas the wave action $(W_+ - W_-)/\omega_2 = W_1/\omega_1$ is conserved. A double temporal interface ($\varepsilon_1 \to \varepsilon_2 \to \varepsilon_1$ of duration $\Delta t_{\text{slab}}$) forms a temporal Fabry–Pérot cavity with phase $\phi = \omega_2\Delta t_{\text{slab}}$ (`temporal_slab_coefficients`) [Moussa et al., 2023].

**Photonic time crystals (Floquet/Mathieu momentum gap).** Under periodic modulation $\varepsilon_r(t) = \bar{\varepsilon}_r(1 + m\cos\Omega t)$, eliminating $H^{n+1/2}$ from the $\mathbf{D}$-conserving FIT leapfrog yields the exact symplectic central difference of Hill's equation:

```math
\frac{D_k^{n+1} - 2D_k^n + D_k^{n-1}}{\Delta t^2} + \frac{c_0^2\tilde{K}^2}{\varepsilon_r(t^n)}D_k^n = 0,\qquad \tilde{K} = \frac{2}{\Delta z}\sin\!\left(\frac{k\Delta z}{2}\right).
```

Counter-propagating modes $\pm k$ couple parametrically around $\omega_0(k_c) \approx \Omega/2$, opening a momentum band gap of width $\Delta k / k_c = m/2 + \mathcal{O}(m^2)$ in which $\operatorname{Re}\omega_F(k) = \Omega/2$ is locked and $\gamma(k) = \operatorname{Im}\omega_F(k)$ reaches $\gamma_{\max} = m\Omega/8 + \mathcal{O}(m^3)$ (`ptc_floquet_bandstructure`, `ptc_mathieu_gap_analytic`) [Lyubarov et al., 2022; Galiffi et al., 2022].

**Limitations:** Serial CPU only (`use_gpu=False`, `use_mpi=False`, `scheme='yee'`, `fused=False`); explicit Courant stability requires $\max_t\bigl(v_{\max}(t)\Delta t\sqrt{\Delta x^{-2}+\Delta y^{-2}+\Delta z^{-2}}\bigr) \le 1$ at all times $t$.

References:
- F. R. Morgenthaler, "Velocity modulation of electromagnetic waves", *IRE Trans. Microw. Theory Tech.* **6**(2), 167–172 (1958), [doi:10.1109/TMTT.1958.1124533](https://doi.org/10.1109/TMTT.1958.1124533).
- J. T. Mendonça and P. K. Shukla, "Time refraction and time reflection: two basic concepts", *Phys. Scr.* **65**(2), 160–163 (2002), [doi:10.1238/Physica.Regular.065a00160](https://doi.org/10.1238/Physica.Regular.065a00160).
- E. Galiffi, R. Tirole, S. Yin, H. Li, S. Vezzoli, P. A. Huidobro, M. G. Silveirinha, R. Sapienza, A. Alù and J. B. Pendry, "Photonics of time-varying media", *Adv. Photonics* **4**(1), 014002 (2022), [doi:10.1117/1.AP.4.1.014002](https://doi.org/10.1117/1.AP.4.1.014002), [arXiv:2111.08640](https://arxiv.org/abs/2111.08640).
- M. Lyubarov, Y. Lumer, A. Dikopoltsev, E. Lustig, Y. Sharabi and M. Segev, "Amplified emission and lasing in photonic time crystals", *Science* **377**(6604), 425–428 (2022), [doi:10.1126/science.abo3324](https://doi.org/10.1126/science.abo3324), [arXiv:2201.12116](https://arxiv.org/abs/2201.12116).
- H. Moussa, G. Xu, S. Yin, E. Galiffi, Y. Ra'di and A. Alù, "Observation of temporal reflection and broadband frequency translation at photonic time interfaces", *Nat. Phys.* **19**, 863–868 (2023), [doi:10.1038/s41567-023-01975-y](https://doi.org/10.1038/s41567-023-01975-y), [arXiv:2208.07236](https://arxiv.org/abs/2208.07236).
- S. C. Wilks, J. M. Dawson and W. B. Mori, "Frequency up-conversion of electromagnetic radiation with use of an overdense plasma", *Phys. Rev. Lett.* **61**(3), 337–340 (1988), [doi:10.1103/PhysRevLett.61.337](https://doi.org/10.1103/PhysRevLett.61.337).

### 🔺 Unstructured FIT: triangles, tetrahedra and the Voronoi dual

The Cartesian solver represents a curved material interface either as a staircase (first order) or, with `conformal=True`, by partially filled cells. Its subpixel permittivity is diagonal, so it is only first order when $`\mathbf E`$ crosses a curved interface obliquely (TE modes of a dielectric rod, plasmonic surfaces). `wakis.unstructured` instead uses a mesh whose faces follow the interfaces: triangles in 2D and tetrahedra in 3D, each cell filled with one material. Body-fitted structured (nonorthogonal) FIT is the other route to curved boundaries [Schuhmann & Weiland, 2000; Cooke et al., 2006]; for curved interfaces a simplicial mesh keeps a diagonal material matrix and a Yee-like time step. `wakis.unstructured` is a separate solver core (`UnstructuredFIT2D`, `UnstructuredFIT3D`) and does not change `SolverFIT3D`.

**Grid doublet.** FIT is defined on any cell complex, not only on Cartesian grids [Clemens & Weiland, 2001]. The primal grid $`G`$ is the simplicial mesh (nodes, edges, faces, cells). The dual grid $`\tilde G`$ is its circumcentric (Voronoi) dual: dual nodes at the cell circumcentres, a dual edge through every primal face (circumcentre to circumcentre) and a dual face around every primal edge (the polygon of the circumcentres of the cells around that edge). Each dual edge is orthogonal to its primal face, and each dual face to its primal edge. This orthogonal "Delaunay–Voronoi grid doublet" is what keeps the material matrices diagonal [Clemens & Weiland, 2001]. Triangular FIT of this kind goes back to [van Rienen & Weiland, 1985]; on tetrahedra it is the Yee-like scheme of [Bossavit & Kettunen, 1999].

**Maxwell grid equations.** With $`\mathbf e`$ the voltages on the oriented primal edges, $`\mathbf b`$ the magnetic fluxes through the primal faces, $`\mathbf C`$ the face–edge incidence matrix (discrete curl), $`\mathbf D`$ the cell–face incidence matrix (discrete divergence) and $`\mathbf G`$ the edge–node incidence matrix (discrete gradient):

```math
\frac{d\mathbf b}{dt} = -\mathbf C\,\mathbf e,\qquad
\mathbf M_\varepsilon \frac{d\mathbf e}{dt} = \mathbf C^T\mathbf M_\nu\,\mathbf b - \mathbf j,\qquad
\mathbf D\,\mathbf C = 0,\quad \mathbf C\,\mathbf G = 0 .
```

The incidence matrices are integer and mesh independent, so $`\mathbf D\mathbf b = 0`$ holds to round-off at every step. Only the Hodge (material) matrices carry metric and material:

```math
M_\varepsilon[e] = \frac{\varepsilon_0}{L_e}\sum_{T\ni e}\varepsilon_T\,\tilde A_{e,T},\qquad
M_\nu[f] = \frac{1}{A_f}\sum_{T\ni f}\frac{\tilde h_{f,T}}{\mu_0\mu_T}.
```

Here $`L_e`$ and $`A_f`$ are the primal edge length and face area, $`\tilde A_{e,T}`$ is the part of the dual face of $`e`$ inside cell $`T`$ (two right triangles $`m_e`$–$`c_f`$–$`c_T`$ per face of $`T`$ through $`e`$), and $`\tilde h_{f,T}`$ is the part of the dual edge of $`f`$ inside $`T`$ (the signed distance from the face circumcentre $`c_f`$ to $`c_T`$). The permittivities add in parallel over the dual face, because tangential $`\mathbf E`$ is continuous. The reluctivities add in series along the dual edge, because normal $`\mathbf B`$ is continuous. Both are exact for interfaces made of mesh faces. When a circumcentre lies outside its cell (the cell is not well-centred), the pieces are signed. On edges where materials meet, the dual face is therefore split by clipping its pieces against the angular sectors of the cells around the edge in the bisector plane, which gives the exact area in each material (Wakis choice, `SimplexMesh._clip_interface_dual_areas`).

2D uses the same construction per unit length: TM has $`E_z`$ on the nodes with mass $`\varepsilon_0\sum_T\varepsilon_T\tilde A_{n,T}`$ and stiffness weights $`\sum_T \tilde h_{e,T}/(\mu_0\mu_T L_e)`$. TE has $`H_z`$ on the nodes, the electric flux $`d_e`$ through the primal edges, and the dual-edge voltage $`v_e=\sum_T \tilde h_{e,T}\,E_{e,T}`$ with $`E_{e,T}=d_e/(L_e\varepsilon_0\varepsilon_T)`$. The normal $`D`$ is continuous across the edge, so $`1/\varepsilon`$ is averaged in series along the dual edge, which is the correct interface condition when $`\mathbf E`$ crosses the interface. The weights $`\tilde h_{e,T}/L_e = \tfrac12\cot\theta_T`$ are the cotangent (P1 finite-element) weights.

**Delaunay requirement and fallbacks.** Summed over all cells, $`\tilde A_e`$ and $`\tilde h_f`$ are non-negative for interior objects of a Delaunay mesh (empty circumspheres). `SimplexMesh.diagnostics()` reports negative or tiny dual measures and cells that are not well-centred. The solvers refuse non-positive masses. Fallbacks:
- 2D, `hodge="barycentric"`: lumped barycentric node masses $`A_T/3`$ (positive on any mesh). The cotangent stiffness is the exact element stiffness (the symmetric Whitney Hodge [Schuhmann, Schmidt & Weiland, 2002] projected on node differences reduces to it) and is positive semi-definite on any mesh. The scheme stays stable for $`\Delta t < 2/\sqrt{\lambda_\max(\mathbf M^{-1}\mathbf K)}`$ and converges on non-Delaunay meshes (test with jittered nodes and flipped edges).
- 3D, `hodge="whitney"`: the consistent Whitney 1-form and 2-form mass matrices (exact integrals of products of barycentric coordinates; non-diagonal, positive definite on any mesh; the lowest-order Nédélec element, cf. the consistent tetrahedral material operators of [Cinalli et al., 2004]). The explicit update then needs one sparse solve with $`\mathbf M_\varepsilon`$ per step (factorized once).

**Degenerate Voronoi faces and the time step.** 3D Delaunay meshes contain edges whose Voronoi face is nearly degenerate (nearly co-spherical node sets), even when the cell quality is good. A tiny $`\tilde A_e`$ gives a tiny capacitance and collapses the explicit time step ($`\Delta t\,c/h \approx 0.002`$–$`0.02`$ in the tests). Edges with $`\tilde A_e < \tau L_e^2`$ (default $`\tau = 10^{-2}`$, `massless_tol`) are therefore treated as massless (Wakis choice). Their voltages $`\mathbf e_s`$ follow from the quasi-static constraint $`(\mathbf C^T\mathbf M_\nu\mathbf b)_s = 0`$, i.e. $`\mathbf K_{ss}\mathbf e_s = -\mathbf K_{sf}\mathbf e_f`$ with $`\mathbf K = \mathbf C^T\mathbf M_\nu\mathbf C`$ (sparse LU, factorized once). The eliminated system is a Schur complement, still symmetric positive semi-definite, so the leapfrog keeps a conserved energy. The time step rises to $`\Delta t\,c/h\approx 0.13`$–$`0.17`$ ($`h`$ = lattice spacing of `ball_mesh`; the Cartesian Yee limit is $`0.58`$). The neglected capacitance changes the dielectric-sphere modes by $`4`$–$`7\times10^{-4}`$ at $`\tau = 10^{-2}`$ ($`h = a/7`$ to $`a/10`$). This is small against the TM1 error but comparable to the TE1 error, whose field is tangential on the interface where most massless edges are. $`\tau = 3\times10^{-3}`$ halves this shift at a 40 % smaller time step.

**Time stepping and stability.** Leapfrog, $`\mathbf b^{n+1/2} = \mathbf b^{n-1/2} - \Delta t\,\mathbf C\mathbf e^n`$, then $`\mathbf e^{n+1}`$ from Ampère's law with the sources at $`t^{n+1/2}`$. $`\Delta t = \mathrm{cfl}\cdot2/\sqrt{\lambda_{\max}}`$, with $`\lambda_\max`$ of $`\mathbf M_\varepsilon^{-1}\mathbf K`$ from Lanczos iterations (`scipy.sparse.linalg.eigsh`). Conductivity and absorbing-boundary conductances are integrated semi-implicitly (average of $`\mathbf e^n`$ and $`\mathbf e^{n+1}`$). Every update is local and linear.

**Boundaries.** PEC: the voltages of all boundary edges are zero (removed from the unknowns). PMC is natural: the dual faces and edges end on the boundary. The first-order Silver–Müller condition $`\mathbf H_t = \hat{\mathbf n}\times\mathbf E/\eta`$ closes the open dual face of every boundary edge with its boundary segment $`\tilde\ell_e`$ (the in-face distances from $`m_e`$ to the circumcentres of the adjacent boundary faces). This adds a conductance $`\tilde\ell_e/(\eta L_e)`$ on boundary edges; in 2D TM it is $`\ell_n/\eta`$ on boundary nodes and in TE $`\eta\,\ell_n`$. It is exact at normal incidence and reflects a few percent on the curved outer boundaries tested. A CFS-PML is planned (`docs/unstructured_roadmap.md`).

**Sources and monitors.** A point dipole $`I\ell(t)\,\hat{\mathbf d}\,\delta(\mathbf r-\mathbf r_0)`$ is projected on the edges of its tetrahedron with the Whitney functions, $`i_e = I\ell\,\hat{\mathbf d}\cdot\mathbf W_e(\mathbf r_0)`$. This is the Galerkin projection, so the radiated field does not depend on the mesh size. In 2D the analogous projections use P1 hat functions (TM line current, TE magnetic line current) and Raviart–Thomas functions (TE in-plane dipole). Distributed currents use $`i_e = \tilde A_e\,\mathbf J(m_e)\cdot\hat{\mathbf t}_e`$. Probes interpolate with the same functions, and DFT monitors accumulate $`\sum_n u^n e^{-i\omega t_n}\Delta t`$ as `DFTMonitor` does.

**Dispersive media.** Drude, Lorentz and Debye poles use the ADEs and coefficients of `wakis.dispersive` (same conventions, $`e^{+i\omega t}`$). In 3D and in 2D TM the dispersive part of a dual face (fraction $`\tilde A_{e,m}/\tilde A_e`$ in material $`m`$) carries its own polarization in parallel with the rest. This is the edge update of `DispersiveMixin` with the fill fraction replaced by the exact dual-face fraction. In 2D TE every dual-edge segment inside a dispersive triangle carries its own field $`E_{e,T}`$ and polarization. The normal $`D`$ is shared, so $`E_{e,T}^{n+1} = (d_e/(L_e\varepsilon_0) - \sum p^{n+1})/\varepsilon_\infty`$ (series), which is exact for a field crossing a metal surface. `UnstructuredFIT2D.dispersive_eigenmode` solves the nonlinear eigenproblem $`\mathbf K(\omega)\mathbf u = \omega^2\mathbf M\mathbf u`$ by a secant iteration on the frequency.

**Eigenmodes.** `eigenmodes(n, f_target)` solves $`\mathbf K\mathbf e=\omega^2\mathbf M_\varepsilon\mathbf e`$ by shift-invert Lanczos (SuperLU of $`\mathbf K-\sigma\mathbf M_\varepsilon`$, $`\sigma = (2\pi f_\text{target})^2`$). The static null space $`\mathbf e=\mathbf G\phi`$ is projected out $`\mathbf M_\varepsilon`$-orthogonally inside the operator (discrete Poisson solve), so it is never returned. The `n` modes closest to $`\sigma`$ are returned; choose $`\sigma`$ so that $`\omega^2 < 2\sigma`$ for the wanted modes.

**Mesh generation.** `disk_mesh` and `ball_mesh` (pure Python) place nodes on every interface (rings, or Fibonacci points on spheres) and on a hexagonal or body-centred-cubic lattice elsewhere. They triangulate with `scipy.spatial.Delaunay`, smooth with optimal-Delaunay (ODT) sweeps [Chen & Xu, 2004], and remove lattice nodes inside the diametral ball of any shell triangle. The shell triangles are then Delaunay faces, so every interface is exactly a union of mesh faces. By default each interior interface is moved radially so that its polygon (polyhedron) encloses the exact area (volume) of its circle (sphere). This removes the leading geometric error of the inscribed polygon while keeping second order; the outer 3D boundary stays inscribed. For general geometry, `gmsh_mesh` drives the external generator gmsh (GPL; imported only when called, never a dependency) and reads its `.msh` file with meshio. Any meshio-readable file can be loaded with `SimplexMesh.read` (cell tags from `gmsh:physical`).

**Memory and run time** (measured on a 32-core VM): mesh, solver and time stepping use about 2.1 kB per tetrahedron. A leapfrog step costs about 45 ns per tetrahedron (single process, SciPy sparse). A shift-invert eigensolve adds the SuperLU fill-in, about 0.3 GB at 1.5×10⁴ tetrahedra and 1.7 GB at 4.5×10⁴. `wakis.unstructured.estimate_memory(mesh, eigen=True)` returns the calibrated estimate.

**Validation** (`tests/test_034_unstructured_*.py`; the convergence studies ran on the VM). "Cells" counts triangles or tetrahedra for the unstructured solver and Cartesian cells inside the cavity for Wakis (one Cartesian cell ≈ two triangles or about five tetrahedra in unknowns).

| Case | Unstructured FIT (cells: error) | Wakis staircase | Wakis conformal |
| --- | --- | --- | --- |
| 2D rod ($`\varepsilon_r=6`$, $`b=a/2`$) in PEC cavity, TM (E tangential) | 705: $`1.2\times10^{-4}`$; 2 860: $`2.5\times10^{-5}`$; 11 540: $`5.6\times10^{-6}`$; 46 269: $`1.2\times10^{-6}`$ (order 2) | 665: $`7.5\times10^{-2}`$ … 42 539: $`9.8\times10^{-3}`$ (order 1) | 665: $`1.3\times10^{-4}`$; 10 635: $`1.2\times10^{-5}`$; 42 539: $`1.2\times10^{-5}`$ |
| 2D rod, TE (E crosses the interface) | 705: $`2.0\times10^{-4}`$; 2 860: $`4.7\times10^{-5}`$; 11 540: $`1.6\times10^{-5}`$; 46 269: $`4.4\times10^{-6}`$ (order 2) | 665: 0.11 … 42 539: $`1.5\times10^{-2}`$ (order 1) | 665: $`4.9\times10^{-3}`$; 2 659: $`2.2\times10^{-3}`$; 10 635: $`1.2\times10^{-3}`$; 42 539: $`5.7\times10^{-4}`$ (order 1) |
| 2D rod with inscribed rings (as in the `nfit-study` prototype) | TM and TE: 2 860: $`4.4\times10^{-4}`$; 46 269: $`2.7\times10^{-5}`$ (order 2) | | |
| 2D rod, barycentric fallback | TM 46 269: $`1.9\times10^{-6}`$; TE: $`4.3\times10^{-6}`$ (order 2) | | |
| 2D lossless Drude rod ($`k_p a = 4`$), TE $`n=1`$ mode ($`ka = 3.64691`$, $`\varepsilon(\omega)=-0.20`$) | eigen: 705: $`7.4\times10^{-4}`$; 2 860: $`2.2\times10^{-4}`$; 11 540: $`4.8\times10^{-5}`$; 46 269: $`1.3\times10^{-5}`$ (order 2). Time domain + harmonic inversion: $`9.4\times10^{-4}`$, $`2.1\times10^{-4}`$, $`5.8\times10^{-5}`$ (0.5 s, 1.5 s, 5.4 s) | 665: $`8.5\times10^{-3}`$; 2 659: $`3.7\times10^{-3}`$; 10 635: $`2.6\times10^{-3}`$; 42 539: $`2.8\times10^{-3}`$ (stalls) | 665: $`8.9\times10^{-3}`$; 2 659: $`1.2\times10^{-3}`$; 10 635: $`5.7\times10^{-3}`$; 42 539: $`6.3\times10^{-3}`$ (no convergence) |
| 3D PEC sphere, TE11 ($`ka=4.4934`$, triplet mean) | 2 355: $`-1.6\times10^{-2}`$; 12 293: $`-5.7\times10^{-3}`$; 44 579: $`-2.0\times10^{-3}`$; 73 555: $`-1.4\times10^{-3}`$ (order 2.2 in $`h`$) | | |
| 3D PEC sphere, TM11 ($`ka=2.7437`$) | $`\le 3.4\times10^{-4}`$ from 12 293 tetrahedra on (dispersion and inscribed-wall errors cancel; $`-2.7\times10^{-3}`$ at 1 339) | | |
| 3D $`\varepsilon_r=4`$ sphere ($`b=a/2`$) in PEC sphere, TM1 (E crosses the surface, $`ka=2.16342`$) | 2 116: $`-9.9\times10^{-3}`$; 11 548: $`-3.4\times10^{-3}`$; 42 124: $`-1.2\times10^{-3}`$; 69 892: $`-7.9\times10^{-4}`$ (order 2.0 in $`h`$) | 5 438: 0.14; 43 506: $`7.2\times10^{-2}`$; 103 124: $`5.6\times10^{-2}`$ | 5 438: $`5.9\times10^{-3}`$; 43 506: $`3.0\times10^{-3}`$; 103 124: $`2.3\times10^{-3}`$ (order 1 in $`h`$) |
| same, TE1 ($`ka=3.02433`$) | $`\le 2.5\times10^{-3}`$ on all meshes, $`1.5\times10^{-3}`$ at 69 892 (not monotone: massless-edge capacitance and mesh noise; $`6\times10^{-4}`$ at 36 056 with `massless_tol=0`) | 12 891: $`6.3\times10^{-3}`$; 103 124: $`4.4\times10^{-2}`$ | 12 891: $`3.4\times10^{-3}`$; 103 124: $`2.1\times10^{-3}`$ |
| 3D cavity filled with a lossless Drude plasma ($`k_pa=3`$) | TM11 triplet at $`\omega^2=\omega_c^2+\omega_p^2`$ within $`6\times10^{-4}`$ (time domain, leapfrog error) | | |
| Discrete identities, stability | $`\max\vert \mathbf D\mathbf b\vert /\max\vert \mathbf b\vert  \approx 2\times10^{-14}`$; energy bounded over $`5\times10^4`$ (2D) and $`10^4`$ (3D) steps; time-domain resonances match the eigen-solver to $`2\times10^{-5}`$ after the exact leapfrog correction $`\sin(\omega_{td}\Delta t/2)=\omega\Delta t/2`$ | | |
| 2D line source, Silver–Müller boundary at $`3\lambda`$ (16 nodes/λ) | $`\vert E_z\vert `$ within 8 % of the exact $`H_0^{(2)}`$ Green's function at 4 radii (PEC: errors up to 100 %) | | |

The unstructured mesh is second order in both polarizations. Where $`\mathbf E`$ crosses a curved interface it is more accurate than the Cartesian conformal method at equal cell counts, and the gap grows with refinement. At about $`4.5\times10^4`$ cells: 2D TE rod $`4.4\times10^{-6}`$ against $`5.7\times10^{-4}`$ (130×), Drude plasmon $`1.3\times10^{-5}`$ against $`6\times10^{-3}`$, and 3D TM1 $`1.2\times10^{-3}`$ against $`3.0\times10^{-3}`$ (2.5×). For tangential $`\mathbf E`$ (2D TM) the Cartesian conformal method is about as accurate per cell up to $`10^4`$ cells. A triangle carries about half the unknowns of a square cell (TM: one node per two triangles), and a tetrahedron about a fifth of the unknowns of a Cartesian cell (three edges). A 3D step costs 45 ns per tetrahedron. The time step is $`\Delta t\,c/h\approx0.12`$–$`0.17`$ ($`h`$ = lattice spacing), against $`0.58`$ for the Cartesian grid.

![Unstructured meshes and the plasmon mode](img/unstructured_meshes.png)
![2D convergence](img/unstructured_convergence_2d.png)
![3D convergence](img/unstructured_convergence_3d.png)

**Differentiability.** The update is linear with fixed sparse operators: $`\mathbf C`$, the diagonal $`\mathbf M_\nu`$, the diagonal coefficients of `CapacitiveUpdate` and, when present, the fixed Schur complement of the massless edges. The adjoint is the transposed leapfrog (see the roadmap), and frequency-domain outputs are plain arrays from the DFT data. The derivative of the Hodge with respect to a cell permittivity is the fixed sparse map $`\partial M_\varepsilon[e]/\partial\varepsilon_T = \varepsilon_0\tilde A_{e,T}/L_e`$ (`mesh.dual_area_partial`).

**Limitations.** No PML yet (first-order absorbing boundary only). No GPU or MPI. The 3D time step is about 4 times below the Cartesian Yee step at equal lattice spacing. Dispersive eigenmodes exist only in 2D TE; 3D dispersive cases run in the time domain. Polyhedral PEC walls stay inscribed. The eigensolver uses SuperLU, whose fill-in limits it to about $`10^5`$ tetrahedra.

**Adaptive mesh refinement.** A-posteriori error indicators, Dörfler bulk marking and Rivara longest-edge bisection for 3D tetrahedral cavity eigenmodes (`wakis.unstructured.adapt`) are derived and verified in [`physicsguide_sections/unstructured_adapt.md`](physicsguide_sections/unstructured_adapt.md).
Single-frequency S-parameter-driven adaptive refinement with modal waveguide ports (`wakis.unstructured.freqdomain`, `wakis.unstructured.adapt_driven`, `wakis.unstructured.waveguide_refs`) is derived and verified in [`physicsguide_sections/unstructured_adapt_driven.md`](physicsguide_sections/unstructured_adapt_driven.md).
Shape derivatives by mesh morphing and a reduced-order derivative-tuning model for frequency-domain tetrahedral FIT (`wakis.unstructured.shape`, `wakis.unstructured.tuning`) are derived and verified in [`physicsguide_sections/unstructured_shape_tuning.md`](physicsguide_sections/unstructured_shape_tuning.md).

References:
- M. Clemens and T. Weiland, "Discrete electromagnetism with the Finite Integration Technique", *Progress In Electromagnetics Research* **32**, 65–87 (2001).
- U. van Rienen and T. Weiland, "Triangular discretization method for the evaluation of RF-fields in cylindrically symmetric cavities", *IEEE Trans. Magn.* **21**(6), 2317–2320 (1985).
- A. Bossavit and L. Kettunen, "Yee-like schemes on a tetrahedral mesh, with diagonal lumping", *Int. J. Numer. Model.* **12**(1/2), 129–142 (1999).
- R. Schuhmann and T. Weiland, "The nonorthogonal finite integration technique applied to 2D- and 3D-eigenvalue problems", *IEEE Trans. Magn.* **36**(4), 897–901 (2000).
- R. Schuhmann, P. Schmidt and T. Weiland, "A new Whitney-based material operator for the finite integration technique on triangular grids", *IEEE Trans. Magn.* **38**(2), 409–412 (2002).
- M. Cinalli, F. Edelvik, R. Schuhmann and T. Weiland, "Consistent material operators for tetrahedral grids based on geometric principles", *Int. J. Numer. Model.* **17**, 487–507 (2004).
- S. J. Cooke, R. Shtokhamer, A. A. Mondelli and B. Levush, "A finite integration method for conformal, structured-grid, electromagnetic simulation", *J. Comput. Phys.* **215**, 321–347 (2006).
- L. Chen and J. Xu, "Optimal Delaunay triangulations", *J. Comput. Math.* **22**(2), 299–308 (2004).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005).

### ⏱️ Local time stepping (LTS) for the unstructured leapfrog

**Why.** An explicit leapfrog is stable for $`\Delta t < 2/\sqrt{\lambda_\max(\mathbf M^{-1}\mathbf K)}`$, and $`\lambda_\max`$ is set by the smallest (or most strongly coupled, or least massive) cells. On a graded mesh the whole domain then pays the time step of the finest region. In the graded Mie-cylinder meshes (`studies/mie-cylinder-graded`) the size field keeps equal cells per *local* wavelength: $`h_\text{in}`$ inside the $`n=2`$ cylinder, $`h_\text{out}=2h_\text{in}`$ in the far vacuum. Both regions have the same local step limit, about twice that of the thin vacuum band of size $`h_\text{in}`$ around the cylinder, which alone sets the global $`\Delta t`$. `UnstructuredFIT2D(..., lts=2)` lets that band take two half steps while everything else takes one step of $`2\Delta t`$.

**Second-order form.** Eliminating the edge fluxes from the 2D leapfrog (TM: $`\mathbf v^{n+1/2}=\mathbf v^{n-1/2}-\Delta t\,\mathbf G\mathbf y^n`$, $`\mathbf M(\mathbf y^{n+1}-\mathbf y^n)=\Delta t\,\mathbf G^T\mathbf S\mathbf v^{n+1/2}`$; TE is the same with the roles of the half and integer levels swapped) gives

```math
\mathbf y^{n+1}-2\mathbf y^n+\mathbf y^{n-1} = -\Delta t^2\,\mathbf A\,\mathbf y^n,\qquad \mathbf A=\mathbf M^{-1}\mathbf K,\quad \mathbf K=\mathbf G^T\mathbf S\mathbf G,
```

with $`\mathbf y`$ = $`E_z`$ (TM) or $`H_z`$ (TE) on the free nodes, $`\mathbf M`$ the diagonal node mass and $`\mathbf S`$ the diagonal edge stiffness (`solver.stiff`).

**Diaz–Grote LTS** [Diaz & Grote, 2009]. Let $`\mathbf P`$ be the diagonal 0/1 projector on the fine nodes $`F`$. Exactly, $`\mathbf y(t_n+\tau)+\mathbf y(t_n-\tau)`$ is twice the even solution $`\mathbf w(\tau)`$ of $`\mathbf w''=-\mathbf A\mathbf y`$. Freeze the coarse part of the force at $`t_n`$ and keep the fine part live:

```math
\mathbf w''(\tau) = -\mathbf A(\mathbf I-\mathbf P)\,\mathbf y^n-\mathbf A\mathbf P\,\mathbf w(\tau),\qquad \mathbf w(0)=\mathbf y^n,\ \mathbf w'(0)=0,\qquad \mathbf y^{n+1}=-\mathbf y^{n-1}+2\mathbf w(\Delta t).
```

Integrating $`\mathbf w`$ with $`p`$ leapfrog substeps of $`\Delta t/p`$ gives $`\mathbf w(\Delta t)=\mathbf y^n-\tfrac{\Delta t^2}{2}\mathbf A\,r(\mathbf X)\,\mathbf y^n`$ with $`\mathbf X=\Delta t^2\mathbf P\mathbf A`$, i.e.

```math
\boxed{\ \mathbf y^{n+1}-2\mathbf y^n+\mathbf y^{n-1}=-\Delta t^2\,\mathbf A\,r(\mathbf X)\,\mathbf y^n\ }
```

with $`r`$ a polynomial of degree $`p-1`$, $`r(0)=1`$. The p-substep leapfrog for a scalar mode $`\lambda`$ inside $`F`$ gives $`x\,r(x) = 2-2T_p(1-x/2p^2)`$, $`x=\Delta t^2\lambda`$ ($`T_p`$ the Chebyshev polynomial). For $`p=2`$: $`r(\mathbf X)=\mathbf I-\mathbf X/16`$, one extra product with the rows of $`\mathbf A`$ on $`F`$ per coarse step.

**Stabilization.** For $`\nu=0`$, $`x\,r(x)`$ reaches the stability bound 4 at interior points ($`x=8`$ for $`p=2`$): modes inside $`F`$ at mid-spectrum are marginal, and coupled modes near the interface can exceed the bound. This is the instability "at certain time steps" that Grote, Michel & Sauter [2021] remove with a stabilized LTS. Wakis uses the damped Chebyshev polynomial of leapfrog–Chebyshev schemes [Carle, Hochbruck & Sturm, 2020] (Wakis choice of the exact form; the form used in [Grote, Michel & Sauter, 2021] was not checked against it):

```math
x\,r(x) = 2-2\,\frac{T_p(\delta-\beta x)}{T_p(\delta)},\qquad \delta=1+\frac{\nu}{p^2},\quad \beta=\frac{T_p(\delta)}{2T_p'(\delta)} .
```

$`\beta`$ gives $`r(0)=1`$ (consistency). For $`\delta-\beta x\in[-1,\delta]`$, $`0\le x\,r(x)\le 2+2/T_p(\delta)<4`$, so modes inside $`F`$ keep a margin; the range is $`x\le 2(1+\delta)T_p'(\delta)/T_p(\delta)`$ ($`16\to 14.94`$ for $`p=2`$, $`\nu=0.15`$, i.e. the fine substep may use 96.6 % of its own limit). Default $`\nu=0.15`$: $`\max x\,r(x)=3.735`$, $`\rho\ge0.966`$. $`r(\mathbf X)\mathbf y`$ is evaluated with the three-term recurrence of the divided difference $`D_k(s)=(T_k(\delta)-T_k(s))/(\delta-s)`$: $`\mathbf d_{k+1}=2\delta\mathbf d_k-2\beta\mathbf X\mathbf d_k+2T_k(\delta)\mathbf y-\mathbf d_{k-1}`$, $`\mathbf d_0=0`$, $`\mathbf d_1=\mathbf y`$, $`r(\mathbf X)\mathbf y=2\beta\,\mathbf d_p/T_p(\delta)`$. Off $`F`$, $`\mathbf X\mathbf d=0`$, so $`\mathbf d_k=D_k(\delta)\mathbf y`$ in closed form and only the rows of $`\mathbf A`$ on $`F`$ (columns: $`F`$ and its first neighbours, the implicit buffer) are touched: $`p-1`$ sparse products of size $`\approx 7|F|`$.

**Energy and stability (proof).** $`\mathbf K\,r(\mathbf X)=\sum_j c_j\Delta t^{2j}\mathbf K(\mathbf P\mathbf M^{-1}\mathbf K)^j`$, and $`\big(\mathbf K(\mathbf P\mathbf M^{-1}\mathbf K)^j\big)^T=(\mathbf K\mathbf M^{-1}\mathbf P)^j\mathbf K=\mathbf K(\mathbf P\mathbf M^{-1}\mathbf K)^j`$ because $`\mathbf P`$ and $`\mathbf M`$ are diagonal. So $`\mathbf K_p=\mathbf K\,r(\mathbf X)`$ is symmetric, and the LTS is an ordinary leapfrog with the symmetric stiffness $`\mathbf K_p`$. Multiplying the scheme by $`(\mathbf y^{n+1}-\mathbf y^{n-1})^T\mathbf M`$ telescopes into the conserved quantity

```math
E^{n+1/2}=\tfrac12\Big[\mathbf w^T\big(\mathbf M-\tfrac{\Delta t^2}{4}\mathbf K_p\big)\mathbf w+\bar{\mathbf y}^T\mathbf K_p\bar{\mathbf y}\Big],\qquad \mathbf w=\frac{\mathbf y^{n+1}-\mathbf y^n}{\Delta t},\ \bar{\mathbf y}=\frac{\mathbf y^{n+1}+\mathbf y^n}{2}
```

(`lts.modified_energy`; the energy of the time-differentiated field). It is a norm, and the scheme is stable, iff $`\mathbf K_p\succeq0`$ and $`\rho=\tfrac{\Delta t}{2}\sqrt{\lambda_\max(\mathbf M^{-1}\mathbf K_p)}<1`$. Wakis does not rely on an a-priori CFL bound: at setup it computes $`\rho`$ by Lanczos on the symmetric $`\mathbf M^{-1/2}\mathbf K_p\mathbf M^{-1/2}`$ (`lts.stability_ratio`) and accepts the partition only if $`\rho\le\rho_\max=0.98`$. Leapfrog dispersion then holds mode by mode, $`\sin(\omega\Delta t/2)=\tfrac{\Delta t}2\sqrt{\lambda(\mathbf M^{-1}\mathbf K_p)}`$, which is how the tests compare LTS and global eigenfrequencies.

**First-order form.** The solver keeps its (node field, edge flux) state; only the flux update changes: TM $`\mathbf v\mathrel{-}=\Delta t\,\mathbf G\,r(\mathbf X)\mathbf u`$, TE $`\mathbf v\mathrel{+}=\Delta t\,(\mathbf G\,r(\mathbf X)\mathbf u-\dots)`$, implemented as $`\mathbf G\mathbf u+\mathbf G_{:,F}\,\delta\mathbf u_F`$ (`_grad`). Sources, the scattered-field plane wave, node losses and monitors are unchanged and run at the coarse step.

**Partition.** Node rates $`g_n=\sum_m|K_{nm}|/M_n`$ (Gershgorin: $`\max_n g_n\ge\lambda_\max`$) are scaled so that $`\max g_n=\lambda_\max`$; node $`n`$ is fine if $`\Delta t^2 g_n>4`$. The node-local estimate cannot resolve a few % of CFL margin, so a repair loop follows: while $`\rho>\rho_\max`$, if the top Lanczos mode lives mostly on $`F`$ and its buffer, $`F`$ grows by one layer of neighbours; otherwise (a mode of the coarse region itself) $`\Delta t`$ shrinks by $`0.995\,\rho_\max/\rho`$. On the graded Mie meshes this gives $`\Delta t=1.94`$–$`1.97\times`$ the global step with 5–23 % of the nodes fine (`solver.lts_info`).

**Adjoint.** The step is linear and $`r(\mathbf X)^T=r(\mathbf X^T)`$, $`\mathbf X^T=\Delta t^2\mathbf K\mathbf M^{-1}\mathbf P`$, evaluated with the same recurrence (`LocalTimeStepping.apply_T`). `lts.linear_step` / `lts.linear_step_T` are the source-free step and its exact transpose; the dot-product test holds to $`10^{-15}`$ (tests).

**Cost.** Per coarse step: one full step plus $`p-1`$ products with $`\mathbf A_{F,:}`$ and one with $`\mathbf G_{:,F}`$. With fine fraction $`f`$ and $`\Delta t_\text{LTS}=s\,\Delta t`$, the work relative to global stepping is about $`(1+c\,(p-1)f)/s`$ with $`c\approx0.5`$.

**Cartesian graded grids (`SolverFIT3D`, not implemented).** The same polynomial applies to $`\mathbf e''=-\mathbf M_\varepsilon^{-1}\mathbf C^T\mathbf M_\nu\mathbf C\,\mathbf e`$ with $`\mathbf P`$ on edges: $`\mathbf h^{n+1/2}=\mathbf h^{n-1/2}-\Delta t\,\mathbf M_\mu^{-1}\mathbf C\,r(\mathbf X)\mathbf e^n`$. Needed: the rows of $`\mathbf M_\varepsilon^{-1}\mathbf C^T\mathbf M_\nu\mathbf C`$ on $`F`$ as a sparse matrix (CuPy for GPU), the Lanczos check on the 3D operator, CPML and dispersive/conformal ADE edges kept outside $`F`$ (or stepped at the fine rate), and the MPI halo extended by one layer for the extra product. On a rectilinear grid the local limit depends on $`1/\Delta x^2+1/\Delta y^2+1/\Delta z^2`$, so every cell on a fine strip is fine: only ~22 % of the cells of the graded Mie grid are coarse in both directions, so LTS would save about 10 % there. The larger Cartesian use case is conformal small cells (cut cells with small $`\tilde A_e`$), which LTS would place in $`F`$ instead of reducing the global step.

**Tetrahedra (`UnstructuredFIT3D`, not implemented).** With the diagonal Voronoi Hodge the construction is identical on edges ($`\mathbf K=\mathbf C^T\mathbf M_\nu\mathbf C`$). Two complications: the massless-edge Schur complement makes $`\mathbf K`$ non-local (each product needs the sparse LU solve), so $`F`$ must avoid edges coupled to massless edges or the Schur complement must be restricted to $`F`$; and the Whitney Hodge has a non-diagonal $`\mathbf M_\varepsilon`$, for which $`\mathbf P\mathbf M^{-1}`$ is not local and $`\mathbf K_p`$ loses its symmetry unless the mass is lumped on $`F`$.

**Limits & failure modes.**
- Two levels only: $`p`$ is any integer, but a single coarse/fine ratio. Meshes with a continuum of sizes would need the multi-level recursion [Diaz & Grote, 2015].
- Dispersive media: Lorentz and Drude poles are allowed, Debye poles are refused. With these poles the polarization at $`t^{n+1}`$ depends only on past fields, so in the second-order form it is a force frozen over the coarse step, like a source. The LTS operator is built from the $`\varepsilon_\infty`$ Hodge. The poles are stepped at the coarse $`\Delta t`$, so $`\omega_p\Delta t`$ must pass the von Neumann check of `DispersiveMaterial.is_stable` at the LTS ratio $`\rho`$; the solver enforces this. For Rakić gold at $`h = 4`$ nm this allows $`p = 2`$ but not $`p = 3`$. There is no energy proof for the coupled system. It is checked numerically instead: the dense one-step amplification matrix (fields and ADE states) of a Drude rod inside $`F`$ has spectral radius $`1 + O(10^{-7})`$ (round-off, the same as global stepping) for TE and TM, lossless and lossy. Removing the fine substeps gives 1.8. A too-fast pole is refused.
- Lossy nodes or edges in $`F`$ (ABC, absorber) are refused at setup, since the loss is not part of the energy proof. The radial CFS-PML is allowed only if $`F`$, its buffer and their edges lie outside the layer (checked); the PML layer itself steps at the coarse $`\Delta t`$.
- Sources inside $`F`$ are sampled at the coarse step: second order, but a pulse with spectral content near the fine Nyquist rate is aliased. Monitors also record at the coarse rate.
- The coarse step is $`\le p\times`$ the global step and the fine substep uses at most 96.6 % ($`\nu=0.15`$, $`p=2`$) of its limit; $`\rho\ge0.966`$ is the floor set by the damped polynomial.
- The time error in the coarse region grows with the larger step (about $`(\Delta t_\text{LTS}/\Delta t)^2\approx4\times`$ the global time error in the cavity tests, still second order). Where the spatial error dominates (the Mie meshes) the total error is unchanged; where the time error dominates, LTS loses accuracy.
- $`\nu=0`$ (the unstabilized Diaz–Grote polynomial) gives $`\rho=1`$ to Lanczos precision: the modified energy is still conserved, but it is no longer a norm and the field energy beats up to ~300× (study figure b).
- The partition is node based. A 2D triangle mesh with a few slivers produces small isolated $`F`$ sets; the repair loop handles their interface modes but each Lanczos check costs a few hundred operator products at setup.

References:
- J. Diaz and M. J. Grote, "Energy conserving explicit local time stepping for second-order wave equations", *SIAM J. Sci. Comput.* **31**(3), 1985–2014 (2009), doi:10.1137/070709414.
- M. J. Grote and T. Mitkova, "Explicit local time-stepping methods for Maxwell's equations", *J. Comput. Appl. Math.* **234**(12), 3283–3302 (2010), doi:10.1016/j.cam.2010.04.028.
- M. J. Grote and T. Mitkova, "High-order explicit local time-stepping methods for damped wave equations", *J. Comput. Appl. Math.* **239**, 270–289 (2013), doi:10.1016/j.cam.2012.09.046.
- J. Diaz and M. J. Grote, "Multi-level explicit local time-stepping methods for second-order wave equations", *Comput. Methods Appl. Mech. Engrg.* **291**, 240–265 (2015), doi:10.1016/j.cma.2015.03.027.
- M. J. Grote, M. Mehlin and S. A. Sauter, "Convergence analysis of energy conserving explicit local time-stepping methods for the wave equation", *SIAM J. Numer. Anal.* **56**(2), 994–1021 (2018), doi:10.1137/17M1121925.
- M. J. Grote, S. Michel and S. A. Sauter, "Stabilized leapfrog based local time-stepping method for the wave equation", *Math. Comp.* **90**(332), 2603–2643 (2021), doi:10.1090/mcom/3650.
- C. Carle, M. Hochbruck and A. Sturm, "On leapfrog-Chebyshev schemes", *SIAM J. Numer. Anal.* **58**(4), 2404–2433 (2020), doi:10.1137/18M1209453.
- Related lead (not read; authors per search result only): "Local time-integration for Friedrichs' systems", arXiv:2503.05282 (2025), leapfrog-based local integration with a scaled and shifted Chebyshev filter, covering Maxwell.
- S. Piperno, "Symplectic local time-stepping in non-dissipative DGTD methods applied to wave propagation problems", *ESAIM: M2AN* **40**(5), 815–841 (2006), doi:10.1051/m2an:2006035.
- E. Montseny, S. Pernet, X. Ferrières and G. Cohen, "Dissipative terms and local time-stepping improvements in a spatial high order Discontinuous Galerkin scheme for the time-domain Maxwell's equations", *J. Comput. Phys.* **227**(14), 6795–6820 (2008), doi:10.1016/j.jcp.2008.03.032.
- R. A. Chilton and R. Lee, "Conservative and provably stable FDTD subgridding", *IEEE Trans. Antennas Propag.* **55**(9), 2537–2549 (2007), doi:10.1109/TAP.2007.904092.
- J.-P. Bérenger, "A Huygens subgridding for the FDTD method", *IEEE Trans. Antennas Propag.* **54**(12), 3797–3804 (2006), doi:10.1109/TAP.2006.886519.

### 🔷 Polygonal FIT: hybrid square/triangle meshes and Voronoi cells

`wakis.unstructured.PolyMesh` and `PolygonFIT2D` extend the 2D unstructured FIT from triangles to cells that are arbitrary simple polygons: triangles, rectangles, Voronoi polygons, or any mix of them. In 2D every unknown lives on a node or an edge (TM: $`E_z`$ on nodes and $`b_e`$ through edges; TE: $`H_z`$ on nodes and $`d_e`$ through edges), so the topology needs only the edge–node incidence $`\mathbf G`$. Cells enter only through the Hodge (material) operators.

**Dual geometry.** Each cell $`C`$ has a dual point $`c_C`$. The dual edge of primal edge $`e`$ inside $`C`$ is the segment from $`c_C`$ to its foot $`x_{e,C}`$ on the line of $`e`$, with signed length $`h_{e,C}`$ (positive when $`c_C`$ is on the cell side). The foot position $`s_{e,C}`$ is measured along $`e`$ from its first node. The dual cell of node $`n`$ inside $`C`$ is the quadrilateral $`(n, x_{e_1,C}, c_C, x_{e_2,C})`$, of area $`A_{n,C}=\tfrac12\sum_{e\ni n} s^{(n)}_{e,C}\,h_{e,C}`$. These pieces tile each cell exactly, for any choice of $`c_C`$.

**Orthogonality.** The diagonal Hodge is consistent when the dual edge crosses $`e`$ as one straight segment perpendicular to it, i.e. when both cells of $`e`$ have the same foot ($`s_{e,C_1}=s_{e,C_2}`$). `PolyMesh.orthogonality_defect` $`=|s_{e,C_1}-s_{e,C_2}|/L_e`$ measures this. It is zero for:
- Delaunay triangles with circumcentres (feet at the edge midpoints): `PolygonFIT2D` then reproduces `UnstructuredFIT2D` to round-off (test);
- rectangles with their centres (midpoints);
- **hybrids of the two**: the shared edges between a square and a triangle have midpoint feet on both sides. So a square bulk joined to a Delaunay triangle patch is orthogonal everywhere, with no special interface treatment;
- **Voronoi polygons with their generators as dual points.** Neighbouring generators are mirror images across the shared Voronoi edge, so the dual edge is the Delaunay edge. Its foot is the midpoint of the generator pair, not of the Voronoi edge. Then $`h_{e,C}=|p_i-p_j|/2>0`$ and the node masses are Delaunay triangle areas, positive for every point set. The well-centredness condition of the triangle-primal mesh never arises.

**Maxwell grid equations** (per unit length, $`w_C=1/(\mu_0\mu_C)`$ for TM and $`1/(\varepsilon_0\varepsilon_C)`$ for TE):

```math
\dot{\mathbf b}=-\mathbf G\mathbf e_z,\quad \mathbf M_\varepsilon\dot{\mathbf e}_z=\mathbf G^T\mathbf S\,\mathbf b-\mathbf i;\qquad
\dot{\mathbf d}=\mathbf G\mathbf h_z-\mathbf i_e,\quad \mathbf M_\mu\dot{\mathbf h}_z=-\mathbf G^T\mathbf S\,\mathbf d-\mathbf k,
```

with diagonal node masses $`M_\varepsilon[n]=\varepsilon_0\sum_C\varepsilon_C A_{n,C}`$ (and $`M_\mu`$ likewise). Only the node mass is inverted, so the edge Hodge $`\mathbf S`$ only needs to be symmetric positive (semi)definite, not diagonal:
- `hodge="orthogonal"`: $`S_{ee}=\sum_C w_C h_{e,C}/L_e`$ (series average along the dual edge, the exact interface condition for the normal flux);
- `hodge="mfd"` (any convex polygons): the mimetic inner product $`\mathbf M_C=\mathbf R\mathbf R^T/|C|+\gamma(\mathbf I-\mathbf N(\mathbf N^T\mathbf N)^{-1}\mathbf N^T)`$ per cell, with $`N_e=L_e\mathbf n_e^T`$, $`R_e=(\mathbf m_e-\mathbf x_C)^T`$ and $`\gamma=\operatorname{tr}(\mathbf R\mathbf R^T)/(|C|\,n_C)`$. Since $`\mathbf R^T\mathbf N=|C|\mathbf I`$ (divergence theorem), $`\mathbf M_C\mathbf N=\mathbf R`$: the matrix is exact for uniform fields and SPD [Brezzi, Lipnikov & Shashkov, 2005]. The node masses then use the median dual (centroid and edge midpoints). On triangles $`\mathbf G\mathbf u`$ is uniform in each cell, so the stability term never acts and the stiffness equals the cotangent one; only the masses differ (test). On randomly distorted quadrilaterals (where the diagonal Hodge is rejected as non-orthogonal) cavity modes converge at second order. This is the same family as the geometric/cell-method constitutive matrices of the Codecasa–Specogna–Trevisan group (see `notes/lit/fit_meshing_sota.md`); it is not new.

The leapfrog is stable for $`\Delta t<2/\sqrt{\lambda_\max(\mathbf M^{-1}\mathbf G^T\mathbf S\mathbf G)}`$, with $`\lambda_\max`$ from Lanczos.

**Hybrid meshes** (`hybrid_circles_mesh`). Axis-aligned squares fill the bulk ($`h_\text{out}`$) and the inside of every circular scatterer ($`h_\text{in}`$). Squares are removed where they come within the patch distance of an interface, leaving a staircase-bounded hole. The hole is filled with a Delaunay triangle patch built from the square nodes on the staircase (fixed), an area-preserving ring on each interface and staggered graded rings. Ring points stay outside the circumcircles of the squares, which keeps every staircase edge a Delaunay edge (verified by an exact area check). A few Laplacian sweeps then smooth the free points. Optionally (`gap_cells`), narrow gaps are refined: $`h\le\max(h_\min,w/n_\text{gap})`$ with $`w`$ the local gap width. With `outer_radius`, the domain is a disk with a thin $`h_\text{out}`$ triangle annulus at the boundary, so that a first-order ABC can be used on the same domain as the triangle arms. This is the mesh-level analogue of the hybrid FDTD/FETD methods [Rylander & Bondeson, 2000]. Here the junction needs no special treatment: the same FIT operators apply on both sides and the dual is orthogonal across the shared edges. A related FE construction that reduces to FIT on rectangles is [Egger & Radu, arXiv:2209.10432].

**Voronoi-primal meshes** (`voronoi_disk_mesh`). The generators sit on staggered rings, which gives hexagonal cells, and on a hexagonal lattice in the core. Each interface circle is straddled by a mirrored pair of rings at $`r_k\mp\delta`$ with equal angles. The Voronoi edge of each pair lies on the circle's tangent, so the cells conform to the interface (tangent polygon, area-preserving radius $`\rho=r\sqrt{\pi/(n\tan(\pi/n))}`$). Mirrored seeding is the idea behind conforming Voronoi meshers such as VoroCrust [Abdelkader et al., 2020]. The outer boundary is a mirrored pair whose outer cells are discarded. Nearly cocircular generators produce very short Voronoi edges with a huge $`h/L`$, which set the global time step. Options:
- `lloyd`: Lloyd sweeps of the free generators;
- `collapse`: edges shorter than `collapse`$`\cdot|p_i-p_j|`$ are collapsed to a point. This is the $`L\to0`$ limit of their stiffness (equal node values). It moves the merged vertex by at most $`L/2`$ and leaves the neighbouring edges orthogonal only to $`O`$(`collapse`). The study uses `collapse=0.1`, `lloyd=10`; 6–17 % of the edges then have an orthogonality defect.

**Absorbing boundaries.** First-order Silver–Müller on boundary nodes. On a square region of squares there is also a split-field (Berenger) PML: the node field splits as $`u=u_x+u_y`$, where $`u_x`$ collects the contributions of the $`x`$-directed edges ($`G_x^T`$) and is damped by $`s_x(x)`$, and the flux of an $`x`$-directed edge is damped by the same $`s_x`$ (matched, $`\sigma/\varepsilon=\sigma^*/\mu`$). The profile is cubic, with $`s_\max=(m+1)\,c\ln(1/R_0)/(2d)`$. On a point-source pulse, a 12-cell layer reflects 0.4 % of the direct signal; without the magnetic (edge) loss it reflects 24 % (test).

**Plane-wave source** (scattered field, as `UnstructuredFIT2D.add_plane_wave`). TM uses the node current $`(M_\varepsilon-\varepsilon_0\varepsilon_bA_n)\,\dot E_\text{inc}`$. TE puts $`-(1-\varepsilon_b/\varepsilon_C)\,\mathbf g_{e,C}\cdot\mathbf E_\text{inc}`$ on each dual-edge segment of a scatterer cell. Here $`\mathbf g_{e,C}`$ is the segment vector, $`c_C\to`$ foot ($`=h_{e,C}\mathbf n_e`$, orthogonal Hodge) or centroid $`\to`$ midpoint (the vector that makes the mimetic matrix exact, $`\mathbf M_C\mathbf N=\mathbf R`$). **Dispersive and lossy scatterers** (new): the auxiliary equations must see the total field.
- In TM the nodes touching such cells are advanced in total-field form ($`u_\text{tot}=u_s+E_\text{inc}`$, with the background current $`\varepsilon_0\varepsilon_bA_n\dot E_\text{inc}`$).
- In TE each dispersive segment is driven by $`D_n=d_e/L_e+\varepsilon_0\varepsilon_bE_\text{inc}\cdot\mathbf n_e`$ and contributes $`h_{e,C}(E_{e,C}-E_\text{inc}\cdot\mathbf n_e)`$.

A Drude cylinder ($`\varepsilon_\infty=4`$, $`\omega_p=1.37\times10^{16}`$ s⁻¹, $`a=30`$ nm) reproduces the series $`Q_\text{sca}`$ to 1.4 % RMS (TE, through the localized surface plasmon resonance (LSPR) at 320 nm) and 0.8 % (TM). Dropping the $`\varepsilon_b E_\text{inc}`$ term gives > 10 % error (test).

**Interpolation.** Probes use mean-value coordinates [Floater, 2003], which reproduce linear fields on any polygon. Points within round-off of an edge use the 1D edge weights; this avoids a 0/0 that turned results into NaN on the cloud machines.

**Numerical dispersion at equal unknowns** (`studies/mie-cylinder-polyfit/dispersion.py`, Bloch analysis, derived). The table gives the worst-angle phase-velocity error at 3000 unknowns per $`\lambda^2`$:

| lattice (unknowns per area) | semi-discrete | leapfrog at 0.95 CFL | $`c\Delta t/h`$ |
|---|---|---|---|
| squares, $`3/h^2`$ | $`1.6\times10^{-3}`$ | $`9.0\times10^{-4}`$ | 0.672 |
| equilateral triangles, $`4.62/h^2`$ | $`1.9\times10^{-3}`$ | $`3.8\times10^{-4}`$ | 0.776 |
| regular hexagons (Voronoi primal), $`1.92/h^2`$ | $`7.9\times10^{-4}`$ | $`3.2\times10^{-4}`$ | 0.672 |

At equal unknowns the honeycomb (hexagonal primal) has half the semi-discrete error of squares or triangles. In the leapfrog, the temporal error partly cancels the spatial one on triangles and hexagons, but less so on squares.

**Mie benchmark** ($`n=2`$, $`x=2`$–10, results in `studies/mie-cylinder-polyfit/README.md`): at 1 % RMS Q_sca error, on the same domain (disk + ABC) as graded triangles, the hybrid needs 1.40×/1.34× fewer unknowns and 1.22×/1.13× less work (TM/TE). On the same square + PML domain as graded conformal Cartesian it needs 1.40×/1.25× fewer unknowns and 1.28×/1.06× less work. Its time per unknown-step is 0.73–0.84× that of the triangle solver on the same machine. Against the best triangle baseline (compact disk with radial CFS-PML) it is equal in TM work and 1.14× worse in TE, because the split PML forces a square domain. The Voronoi mesh needs 1.95× fewer unknowns and 1.87× less work than graded triangles in TM, but misses 1 % in TE (1.02 % at res 40). On the plasmonic cases (B2, B3; `studies/benchmark-polygon`) the hybrid matches graded triangles in TE and is cheapest to 0.1 % on the Au TM case. Its gap refinement reaches a 5 % gap-enhancement error on the 2 nm dimer with at least 2.6× fewer unknowns than the triangle baseline's first converged rung.

#### Limits & Failure Modes
- **Non-orthogonal meshes.** The diagonal Hodge is only consistent on orthogonal pairs, and the solver refuses meshes with defect > `ortho_tol`. The Voronoi arm deliberately overrides this (`ortho_tol=inf`) after edge collapse. The local $`O`$(`collapse`) inconsistency is the most likely cause of its slower convergence at fine resolution (see the study).
- **Mimetic Hodge.** The constant $`\gamma`$ is a choice. On rectangles the mimetic matrix is about 1.7× less accurate than the diagonal Hodge (cavity test), so prefer `orthogonal` whenever the mesh allows it. Dispersive TE needs the orthogonal Hodge. Non-convex cells are not supported, and the median-dual masses can be negative on them.
- **Global time step.** The hybrid inner squares have $`h_\text{in}`$, so $`\Delta t`$ equals that of the graded Cartesian grid. Gap refinement lowers $`\Delta t`$ for the whole mesh (local time stepping is a separate branch).
- **PML.** Split-field only, and only on axis-aligned edges (the square bulk). It is not a CFS-PML, so evanescent and grazing waves at low frequency are absorbed less well (a 10-cell layer reflects ≈ 2 % at $`x=2`$ in the study). Use `bc='pec'` behind it; the ABC loss is not applied on PML nodes.
- **Mesh generators** handle circles only (any number, including narrow gaps). The Voronoi generator handles concentric circles only. Edge collapse can degenerate a cell when `collapse` > 0.3 (it raises).
- **Plane wave:** PEC and magnetic scatterers are not supported. Conductivity is supported in TM only (TE: use a Drude pole).
- **Fast structured path:** not used. A NumPy stencil update on squares costs 3.3–4.5 ns per unknown-step against 4.9–6.3 ns for the sparse incidence update on the same grid (1.4–1.5×, three n2 machines; 1.5× on a laptop). It would apply only to the square part of a hybrid run, beside the source, DFT and PML costs, so the expected gain is ≈ 1.2×. That did not justify a second code path with interface bookkeeping (decision recorded).
- **Gap refinement:** `gap_cells` fixes the cells across a gap, independent of the bulk h. A convergence ladder must scale it, otherwise the gap error stalls (B3, 2 nm gap: 1.1 % then 2.9 %).

**Extension to 3D.** Hexahedra and tetrahedra cannot share faces, so the 3D hybrid `wakis.hybrid` (milestone 1: a tetrahedral box patch in the Cartesian grid) couples them through hanging tetrahedral edges on the Nédélec trace of the Cartesian squares; see [`physicsguide_sections/hybrid_cart_tet.md`](physicsguide_sections/hybrid_cart_tet.md).

References:
- T. Rylander and A. Bondeson, "Stable FEM-FDTD hybrid method for Maxwell's equations", *Comput. Phys. Commun.* **125**, 75–82 (2000).
- H. Egger and B. Radu, "A Yee-like finite element scheme for Maxwell's equations on hybrid grids", arXiv:2209.10432 (2022).
- F. Brezzi, K. Lipnikov and M. Shashkov, "Convergence of mimetic finite difference methods for diffusion problems on polyhedral meshes", *SIAM J. Numer. Anal.* (2005).
- M. S. Floater, "Mean value coordinates", *Comput. Aided Geom. Des.* **20**(1), 19–27 (2003).
- A. Abdelkader et al., "VoroCrust: Voronoi meshing without clipping", *ACM Trans. Graph.* **39**(3) (2020), arXiv:1902.08767.
- J.-P. Berenger, "A perfectly matched layer for the absorption of electromagnetic waves", *J. Comput. Phys.* **114**, 185–200 (1994).

### 📐 Quadtree squares with a conforming triangle band (subtri)

`wakis.unstructured.subtri` (`subtri_circles_mesh`, `SubTriFIT2D`) combines the 2:1-balanced quadtree Cartesian
refinement of `wakis.subgrid.QuadMesh` with the orthogonal square/triangle hybrid of `PolygonFIT2D`
[Rylander & Bondeson, 2000; Venkatarayalu et al., 2007]. In `hybrid_circles_mesh`, the uniform outer and inner square
grids force the interface band to bridge $`h_\text{out}`$ to $`h_\text{in}`$ with graded triangles; in `wakis.subgrid`,
hanging-node squares refine locally by powers of 2 in the bulk, but curved interfaces crossing squares require subpixel
averaging that drops to first order when $`\mathbf E`$ crosses a curved metal boundary. The `subtri` construction uses
each mesh where its Hodge operator is exact:

- **Quadtree Cartesian squares** (2:1 balanced, refinement ratio 2 per level, $`L \ge 0`$ levels from coarse spacing
  $`H = 2^L h`$ down to finest spacing $`h`$, graded with margin $`\text{grade}\cdot s`$, default $`\text{grade} = 2`$) fill
  the background bulk and the scatterer interiors.
- **Finest squares inside scatterers:** by default (`inner_fine=True`), all quadtree cells intersecting a scatterer
  disk are refined to the finest level $`h`$, so dispersive metals and high-index interiors are resolved at spacing $`h`$.
- **Conforming Delaunay triangle band:** only finest-level squares within $`\pm\,\text{band}\cdot h`$ (default
  $`\text{band} = 2`$) of a circular material interface—together with finest-level squares in narrow inter-circle gaps
  where the local target size $`\max(h_\min, (d_1 + d_2)/\text{gap\_cells}) < h`$ (default $`h_\min = h/8`$)—are removed
  and replaced by a conforming Delaunay triangle band (`scipy.spatial.Delaunay` with 4 Laplacian smoothing sweeps on
  free vertices) whose interface rings enclose the exact circle areas.
- **Split-field PML on coarse squares:** outside the physical box $`[-L_\text{in}, L_\text{in}]^2`$, `pml_cells` layers
  of unrefined coarse squares of size $`H`$ carry the Berenger split-field PML [Berenger, 1994], terminated by PEC
  (`bc="pec"`).

**Discretization and operator composition.** The primary scalar field $`\mathbf u`$ ($`E_z`$ in TM, $`H_z`$ in TE) is stored
on the master (free) nodes (`solver.free`, excluding PEC-fixed and hanging nodes). Each hanging node $`h`$ on a
coarse/fine quadtree side is constrained by linear interpolation of the master nodes along its side, with multi-level
2:1 chains composed in `QuadMesh.P`:

```math
\tilde u_h = \sum_a P_{ha}\,u_a, \qquad \sum_a P_{ha} = 1, \quad P_{ha} \ge 0, \qquad \tilde{\mathbf u} = \mathbf P\,\mathbf u .
```

Here $`\mathbf P`$ (`solver.Pf`, obtained by restricting the full $`n_\text{nodes} \times n_\text{nodes}`$ prolongation
matrix to the free columns) maps the master-node vector $`\mathbf u`$ to the full nodal field $`\tilde{\mathbf u}`$
(`solver.node_field`). Every leaf cell side is its own primal edge in `PolyMesh`: along a coarse/fine quadtree
interface, the coarse side of length $`2s`$ (a single-cell edge in `mesh.interface_edges`) and the two collinear fine
sides of length $`s`$ are distinct edges, each owned by its leaf cell.

With $`\mathbf G`$ the integer edge–node incidence matrix of the composite `PolyMesh`, the restricted discrete gradient is

```math
\mathbf K = \mathbf G\,\mathbf P
```

(stored as `solver.G`, with exact transpose `solver.GT` $`= \mathbf K^T = \mathbf P^T \mathbf G^T`$). The edge Hodge is
diagonal (`hodge="orthogonal"`),

```math
\mathbf S = \operatorname{diag}(s_e), \qquad s_e = \sum_{C \ni e} w_C\,\frac{h_{e,C}}{L_e}, \qquad w_C = \begin{cases} (\mu_0\mu_C)^{-1} & \text{(TM)}, \\ (\varepsilon_0\varepsilon_C)^{-1} & \text{(TE)}, \end{cases}
```

where $`L_e`$ is the length of edge $`e`$ and $`h_{e,C}`$ is the signed distance from the circumcentre of cell $`C`$ to $`e`$
(half the side length on a square; the signed circumcentre-to-edge distance on a triangle). At every edge $`e`$ shared
between a finest-level square and a band triangle, both the square centre and the triangle circumcentre project onto
the midpoint of $`e`$ ($`s_{e,C_1} = s_{e,C_2} = L_e/2`$, `orthogonality_defect` $`< 10^{-6}`$). The dual edge is therefore
orthogonal to $`e`$ and the diagonal Hodge $`\mathbf S`$ is exact across the square/triangle junction, exactly as in
`hybrid_circles_mesh`.

Let $`m_i = \varepsilon_0 \sum_{C \ni i} \varepsilon_C A_{i,C}`$ (TM) or $`\mu_0 \sum_{C \ni i} \mu_C A_{i,C}`$ (TE) denote
the dual-area material integral on mesh node $`i`$. The master-node mass is lumped via `_lump` (`solver.mass`) as

```math
\mathbf d = \mathbf P^T \mathbf m, \qquad \mathbf D = \operatorname{diag}(\mathbf P^T \mathbf m) .
```

Because $`\mathbf m > 0`$ on live cells, $`\mathbf P \ge 0`$, and every master node has $`P_{aa} = 1`$, the lumped mass
matrix $`\mathbf D`$ is diagonal and strictly positive.

The construction rule that makes the quadtree prolongation and the polygonal Hodge compose cleanly is enforced in
`subtri_circles_mesh`: only finest-level ($`L`$) squares are removed to form the hole, every kept square touching the
hole closure is at level $`L`$, and no hole-boundary vertex is a hanging node. Consequently, triangles only touch
finest-level squares and no triangle vertex is a hanging node, so

```math
\mathbf P_\text{raw} = \begin{pmatrix} \mathbf P_q & \mathbf 0 \\ \mathbf 0 & \mathbf I_\text{tri} \end{pmatrix}, \qquad \mathbf P\big|_\text{band} = \mathbf I .
```

Hanging-node constraints act exclusively between axis-aligned squares, while the Delaunay triangle band sees the
identity prolongation $`\mathbf P = \mathbf I`$.

**Stability theorem.** On a lossless, source-free mesh without PML (`linear_step`), the TM leapfrog updates the
dual-edge magnetic flux $`\mathbf v^{n+1/2}`$ and the master-node electric field $`\mathbf u^n`$ by

```math
\mathbf v^{n+1/2} = \mathbf v^{n-1/2} - \Delta t\,\mathbf K\,\mathbf u^n, \qquad
\mathbf D\,\mathbf u^{n+1} = \mathbf D\,\mathbf u^n + \Delta t\,\mathbf K^T \mathbf S\,\mathbf v^{n+1/2}
```

(TE is analogous, $`\mathbf D\,\mathbf u^{n+1} = \mathbf D\,\mathbf u^n - \Delta t\,\mathbf K^T \mathbf S\,\mathbf v^{n+1/2}`$
followed by $`\mathbf v^{n+3/2} = \mathbf v^{n+1/2} + \Delta t\,\mathbf K\,\mathbf u^{n+1}`$). Eliminating $`\mathbf v`$
gives the second-order wave update

```math
\mathbf u^{n+1} - 2\mathbf u^n + \mathbf u^{n-1} = -\Delta t^2\,\mathbf A\,\mathbf u^n, \qquad
\mathbf A = \mathbf D^{-1} \mathbf K^T \mathbf S\,\mathbf K .
```

*Theorem.* For any prolongation matrix $`\mathbf P \ge 0`$ with $`\mathbf D = \operatorname{diag}(\mathbf P^T \mathbf m) \succ 0`$
and any diagonal $`\mathbf S \succ 0`$, the operator $`\mathbf A = \mathbf D^{-1}\mathbf K^T \mathbf S \mathbf K`$ with
$`\mathbf K = \mathbf G \mathbf P`$ is self-adjoint and positive semi-definite in the $`\mathbf D`$ inner product
$`\langle \mathbf x, \mathbf y \rangle_{\mathbf D} = \mathbf x^T \mathbf D \mathbf y`$. The staggered quadratic form

```math
E^n = \frac{1}{2}(\mathbf u^n)^T \mathbf D\,\mathbf u^n + \frac{1}{2}(\mathbf v^{n-1/2})^T \mathbf S\,\mathbf v^{n+1/2}
```

is an exact invariant of the leapfrog step ($`E^{n+1} = E^n`$), and is positive definite on $`(\mathbf u^n, \mathbf v^{n+1/2})`$
if and only if $`\Delta t^2 \lambda_\max(\mathbf A) < 4`$.

*Proof.* The stiffness matrix $`\mathbf K_\text{stiff} = \mathbf K^T \mathbf S \mathbf K = \mathbf P^T \mathbf G^T \mathbf S \mathbf G \mathbf P`$
is symmetric and satisfies $`\mathbf x^T \mathbf K_\text{stiff} \mathbf x = \|\mathbf S^{1/2}\mathbf K \mathbf x\|_2^2 \ge 0`$.
For any $`\mathbf x, \mathbf y`$,

```math
\langle \mathbf x, \mathbf A \mathbf y \rangle_{\mathbf D} = \mathbf x^T \mathbf D (\mathbf D^{-1} \mathbf K^T \mathbf S \mathbf K \mathbf y) = \mathbf x^T \mathbf K^T \mathbf S \mathbf K \mathbf y = \langle \mathbf A \mathbf x, \mathbf y \rangle_{\mathbf D},
```

so $`\mathbf A`$ is self-adjoint and positive semi-definite in the $`\mathbf D`$ inner product, with real spectrum
$`\lambda(\mathbf A) = \lambda(\mathbf D^{-1/2}\mathbf K^T \mathbf S \mathbf K \mathbf D^{-1/2}) \ge 0`$. Taking the
Euclidean inner product of $`\mathbf D(\mathbf u^{n+1} - \mathbf u^n) = \Delta t\,\mathbf K^T \mathbf S \mathbf v^{n+1/2}`$
with $`\frac{1}{2}(\mathbf u^{n+1} + \mathbf u^n)`$ and substituting
$`\mathbf K \mathbf u^n = -(\mathbf v^{n+1/2} - \mathbf v^{n-1/2})/\Delta t`$ and
$`\mathbf K \mathbf u^{n+1} = -(\mathbf v^{n+3/2} - \mathbf v^{n+1/2})/\Delta t`$ gives

```math
\frac{1}{2}(\mathbf u^{n+1})^T \mathbf D\,\mathbf u^{n+1} - \frac{1}{2}(\mathbf u^n)^T \mathbf D\,\mathbf u^n
= \frac{\Delta t}{2}(\mathbf K \mathbf u^{n+1} + \mathbf K \mathbf u^n)^T \mathbf S\,\mathbf v^{n+1/2}
= -\frac{1}{2}(\mathbf v^{n+3/2} - \mathbf v^{n-1/2})^T \mathbf S\,\mathbf v^{n+1/2} .
```

Since $`\mathbf S`$ is symmetric, $`(\mathbf v^{n+3/2})^T \mathbf S \mathbf v^{n+1/2} = (\mathbf v^{n+1/2})^T \mathbf S \mathbf v^{n+3/2}`$,
so rearranging yields $`E^{n+1} = E^n`$. Eliminating $`\mathbf v^{n-1/2} = \mathbf v^{n+1/2} + \Delta t\,\mathbf K \mathbf u^n`$
and completing the square in $`\mathbf v^{n+1/2}`$ gives the algebraic identity

```math
E^n = \frac{1}{2}(\mathbf u^n)^T \!\left(\mathbf D - \frac{\Delta t^2}{4}\mathbf K^T \mathbf S \mathbf K\right)\! \mathbf u^n
+ \frac{1}{2}\!\left(\mathbf v^{n+1/2} + \frac{\Delta t}{2}\mathbf K \mathbf u^n\right)^{\!T} \mathbf S \!\left(\mathbf v^{n+1/2} + \frac{\Delta t}{2}\mathbf K \mathbf u^n\right) .
```

Because $`\mathbf S \succ 0`$, the second term is non-negative and vanishes only on the subspace
$`\mathbf v^{n+1/2} = -\frac{\Delta t}{2}\mathbf K \mathbf u^n`$. Thus $`E^n`$ is a positive-definite norm on the state if
and only if $`\mathbf D - \frac{\Delta t^2}{4}\mathbf K^T \mathbf S \mathbf K \succ 0`$, which is equivalent to
$`\Delta t^2 \lambda_\max(\mathbf A) < 4`$. $`\square`$

Hence the leapfrog is unconditionally energy-conserving and stable up to the CFL limit
$`\Delta t_\max = 2/\sqrt{\lambda_\max(\mathbf A)}`$ for *any* $`\mathbf P \ge 0`$ with the same $`\mathbf P`$ on both sides
($`\mathbf K = \mathbf G \mathbf P`$ and $`\mathbf K^T = \mathbf P^T \mathbf G^T`$). It is the Galerkin symmetry between
prolongation and restriction, not the interpolation weights, that gives stability; the linear interpolation weights
$`(1/2, 1/2)`$ give consistency. A mutant that scales a hanging-node row of $`\mathbf P`$ to sum to $`1.1`$ violates
partition of unity but preserves $`\mathbf K^T = (\mathbf G \mathbf P)^T`$, and still conserves $`E^n`$ to machine
precision; a one-sided $`(1, 0)`$ injection mutant also remains stable, but drops to first-order accuracy.

**Local time stepping.** Because $`\mathbf K_\text{stiff} = \mathbf K^T \mathbf S \mathbf K`$ is symmetric and $`\mathbf D`$
is diagonal, the two-level stabilized leapfrog–Chebyshev scheme of the "Local time stepping (LTS) for the unstructured
leapfrog" section (`wakis.unstructured.lts.build_lts`, [Diaz & Grote, 2009; Grote, Michel & Sauter, 2021]) applies
directly (`SubTriFIT2D(..., lts=p)`). At setup (`_setup_lts`), the fine master-node set $`F`$ (`lts.F`) is selected from
the scaled Gershgorin row rates $`g_i = \sum_j |(K_\text{stiff})_{ij}| / D_i`$ of $`\mathbf A`$ ($`\Delta t_c^2 g_i > 4\theta`$,
followed by the Lanczos repair loop until $`\rho \le \rho_\max = 0.98`$). In `subtri` meshes, $`F`$ captures the narrow-gap
triangles and the finest interface band, while the remaining master nodes advance with the coarse step
$`\Delta t = p\,\Delta t_\text{fine}`$.

In first-order form (`_grad`), the flux step replaces $`\mathbf K \mathbf u`$ by

```math
\mathbf K\,r(\mathbf X)\,\mathbf u = \mathbf K\,\mathbf u + \mathbf K_{:,F}\,\delta\mathbf u_F, \qquad
\mathbf X = \Delta t^2 \mathbf P_F \mathbf D^{-1} \mathbf K_\text{stiff},
```

where $`\mathbf P_F`$ is the $`0/1`$ diagonal projector onto $`F`$, $`r(\mathbf X)`$ is the damped Chebyshev polynomial of
degree $`p-1`$, and $`\mathbf K_{:,F}`$ (`solver._G_F`) holds the columns of $`\mathbf K`$ in $`F`$. Exactly as in the LTS
section, $`\mathbf K_\text{stiff}\,r(\mathbf X) = \sum_j c_j \Delta t^{2j} \mathbf K_\text{stiff}(\mathbf P_F \mathbf D^{-1} \mathbf K_\text{stiff})^j`$
is symmetric because $`\mathbf P_F`$ and $`\mathbf D`$ are diagonal, so the modified energy (`lts.modified_energy`) is
conserved whenever $`\rho = \frac{\Delta t}{2}\sqrt{\lambda_\max(\mathbf D^{-1}\mathbf K_\text{stiff}\,r(\mathbf X))} < 1`$.

In the benchmark arm (`SubTriArm` with `lts="auto"`), the step ratio $`p`$ is chosen per mesh from $`\{2, 3, 4\}`$
(compared against global stepping $`p = 1`$) by minimizing the unknown-weighted work rate (`lts_work_per_step() / dt`):

```math
\frac{W_\text{step}}{\Delta t} = \frac{N_\text{unknowns} + (p - 1)\big(|F| + |E_F|\big)}{\Delta t},
```

where $`N_\text{unknowns} = |\text{free}| + N_\text{edges}`$ and $`|E_F|`$ is the number of edges incident to $`F`$
(non-zero rows of $`\mathbf K_{:,F}`$). Each candidate $`p`$ is subject to `check_dispersive_stability` for the explicit
ADE of any dispersive metal at the *coarse* time step $`\Delta t`$ and Courant ratio $`\rho`$ (since the auxiliary
polarization poles are advanced once per coarse step); candidates that violate the ADE stability bound or push $`F`$ into
the PML are skipped.

**Exact adjoint.** On a lossless, non-dispersive solver without PML, the leapfrog step is a linear map
$`(\mathbf u, \mathbf v) \mapsto (\mathbf u_1, \mathbf v_1)`$ implemented in pure functional form by `linear_step`. Its
exact Euclidean transpose `linear_step_T` pulls back a co-state $`(\bar{\mathbf u}_1, \bar{\mathbf v}_1) \mapsto (\bar{\mathbf u}, \bar{\mathbf v})`$
using $`\mathbf K^T = (\mathbf G \mathbf P)^T`$ (`solver.GT`) and $`r(\mathbf X)^T = r(\mathbf X^T)`$ (`solver.lts.apply_T`):

```math
\begin{aligned}
\text{TM:}\quad \bar{\mathbf v} &= \bar{\mathbf v}_1 + \Delta t\,\mathbf S \mathbf K \mathbf D^{-1}\bar{\mathbf u}_1, &\qquad
\bar{\mathbf u} &= \bar{\mathbf u}_1 - \Delta t\,r(\mathbf X)^T \mathbf K^T \bar{\mathbf v}, \\
\text{TE:}\quad \bar{\mathbf u} &= \bar{\mathbf u}_1 + \Delta t\,r(\mathbf X)^T \mathbf K^T \bar{\mathbf v}_1, &\qquad
\bar{\mathbf v} &= \bar{\mathbf v}_1 - \Delta t\,\mathbf S \mathbf K \mathbf D^{-1}\bar{\mathbf u} .
\end{aligned}
```

The discrete adjoint dot-product identity $`\langle \mathcal A \mathbf x, \mathbf y \rangle = \langle \mathbf x, \mathcal A^T \mathbf y \rangle`$
holds to machine precision (relative residual $`\sim 10^{-17}`$).

**Verification** (`tests/test_subtri.py`):
- **Linear exactness:** $`\mathbf G \mathbf P`$ reproduces the exact edge differences of a linear field across all edges (including edges incident to hanging nodes) to $`< 10^{-12}`$ relative error; perturbing one hanging-node weight in $`\mathbf P`$ raises the error above $`10^{-3}`$.
- **Energy conservation:** relative drift of the staggered leapfrog energy is $`< 10^{-15}`$ over $`2\times 10^4`$ `one_step()` calls ($`3.7\times 10^{-16}`$ in TM, $`1.9\times 10^{-15}`$ in TE) and $`< 10^{-10}`$ over $`10^5`$ steps; perturbing a single entry of $`\mathbf G^T`$ (`solver.GT`) by $`1\%`$ breaks $`\mathbf K^T = (\mathbf G \mathbf P)^T`$ symmetry and produces a relative energy drift of $`\sim 3\text{–}6\times 10^{-4}`$.
- **PEC cavity with a virtual interface circle:** on $`[-a, a]^2`$ with a virtual circle of radius $`0.45a`$ ($`L = 1`$, $`\text{band} = 2`$), the maximum relative error of the 4 lowest TM eigenfrequencies at $`h = a/6, a/12, a/24, a/48`$ is $`1.21\times 10^{-2}`$, $`5.36\times 10^{-3}`$, $`1.70\times 10^{-3}`$, and $`4.54\times 10^{-4}`$ (observed convergence order $`1.66`$ from $`a/12 \to a/24`$, then $`1.90`$ from $`a/24 \to a/48`$); the $`(1, 0)`$ hanging-node injection mutant degrades the orders to $`0.68`$ and $`1.09`$.
- **Spurious interface reflection:** for a point-source pulse in vacuum impinging on a two-level ($`L = 2`$, $`h = H/4`$) refinement patch and triangle band at coarse spacings $`H = \lambda/8, \lambda/12, \lambda/16`$, the peak reflected signal relative to the direct pulse is $`R = 1.61\times 10^{-2}`$, $`5.91\times 10^{-3}`$, and $`3.73\times 10^{-3}`$, with fitted log–log slope $`2.14`$; the $`(1, 0)`$ injection mutant gives slope $`1.15`$.
- **Adjoint dot-product test:** $`|\langle \mathcal A \mathbf x, \mathbf y \rangle - \langle \mathbf x, \mathcal A^T \mathbf y \rangle| / (\|\mathcal A \mathbf x\|\,\|\mathbf y\|) \le 1.3\times 10^{-17}`$ across TM and TE, both with and without two-level LTS; mutants that omit $`\mathbf P`$ in the transpose or omit `lts.apply_T` fail with residuals of $`5\times 10^{-4}`$ to $`9\times 10^{-3}`$.

#### Limits & Failure Modes
- **Pre-asymptotic rates from moving coarse/fine boundaries.** The hanging-node interface is first-order consistent locally (truncation error $`O(h)`$ along the coarse/fine side). Although the global error is second order in the cavity and reflection tests above, pre-asymptotic rates below $`2`$ occur on refinement ladders where the quadtree level boundaries shift across the domain as $`h`$ decreases (e.g. $`1.66`$ before reaching $`1.90`$ in the cavity test).
- **Piecewise-constant materials on squares (staircase).** Squares carry a single cell tag with no subpixel averaging: every curved material interface, dielectric as well as metallic, must sit inside the conforming triangle band. A mesh in which a curved material interface crosses squares is first order.
- **Triangle quality and tiny dual edges.** The Delaunay band is smoothed by constrained Laplacian sweeps, but near-cocircular vertices in narrow inter-cylinder gaps can still produce near-degenerate Voronoi dual edges (down to $`\sim 0.001\,h`$). These shrink the global CFL step $`\Delta t_\max`$ and can make the least-squares edge-flux patch reconstruction ill-conditioned; `subtri_circles_mesh` emits a `RuntimeWarning` whenever the minimum dual-edge length falls below $`0.05\,h`$.
- **Two-level LTS only.** The Chebyshev LTS partitioning has a single fine/coarse step ratio $`p`$, not one time-step level per quadtree refinement level. Intermediate quadtree levels either advance with the coarse step $`\Delta t`$ or are absorbed into the fine set $`F`$.
- **Dispersive ADE stepped at the coarse $`\Delta t`$.** Auxiliary polarization poles are updated once per coarse step, so the admissible LTS ratio $`p`$ is constrained by the explicit ADE stability limit at $`\Delta t = p\,\Delta t_\text{fine}`$: for Rakić Au/Ag models this limits the usable $`p`$ (e.g. $`p = 4`$ is rejected on some B3 dimer meshes), and TM Debye poles are not supported with LTS (`NotImplementedError`).
- **Split-field PML restricted to coarse squares.** The Berenger split-field PML requires axis-aligned coarse squares of size $`H`$: no hanging nodes, triangle edges, or LTS fine/buffer nodes may lie inside or touch the PML layer (`ValueError` at setup). All quadtree refinement and grading margins must fit strictly inside the inner PML box $`[-L_\text{in}, L_\text{in}]^2`$.
- **2D circular interfaces only.** The mesher `subtri_circles_mesh` is 2D and supports non-overlapping circular interfaces only; general smooth curves require a signed-distance hole mask and a curve-arclength ring generator.
- **LTS work accounting.** The cost metric `lts_work_per_step()` reports the unknown-weighted operation count $`N_\text{unknowns} + (p - 1)(|F| + |E_F|)`$ per coarse step rather than hardware FLOPs or memory traffic; wall-clock runtime (`run_s`, `setup_s`) is recorded separately.

References:
- J. Diaz and M. J. Grote, "Energy conserving explicit local time stepping for second-order wave equations", *SIAM J. Sci. Comput.* **31**(3), 1985–2014 (2009), doi:10.1137/070709414.
- M. J. Grote, S. Michel and S. A. Sauter, "Stabilized leapfrog based local time-stepping method for the wave equation", *Math. Comp.* **90**(332), 2603–2643 (2021), doi:10.1090/mcom/3650.
- T. Rylander and A. Bondeson, "Stable FEM-FDTD hybrid method for Maxwell's equations", *Comput. Phys. Commun.* **125**, 75–82 (2000).
- N. V. Venkatarayalu, R. Lee, Y.-B. Gan and L.-W. Li, "A stable FDTD subgridding method based on finite element formulation with hanging variable", *IEEE Trans. Antennas Propag.* **55**(3), 907–915 (2007).
- J.-P. Berenger, "A perfectly matched layer for the absorption of electromagnetic waves", *J. Comput. Phys.* **114**, 185–200 (1994).

### 🌀 Curvilinear FIT: body-fitted O-grids and multi-block meshes (time domain)

`wakis.curvilinear` is a 2D time-domain FIT solver (`CurvilinearFIT2D`, TM and TE) on structured, body-fitted quadrilateral meshes: O-grids around round objects, optionally joined to a Cartesian outer block. It is the nonorthogonal FIT (NFIT) of [Holland, 1983; Schuhmann & Weiland, 2000] in matrix form: the topological operators are those of every FIT grid, and only the material (Hodge) matrix sees the metric.

**Unknowns and grid equations.** Per unit length in $`z`$, as in `UnstructuredFIT2D`: TM has $`E_z`$ on the nodes and the magnetic flux $`b_e`$ through every primal edge (times $`\hat z`$); TE has $`H_z`$ on the nodes and the electric flux $`d_e`$:

```math
\text{TM: } \dot{\mathbf b} = -\mathbf G\mathbf e,\quad \mathbf M\dot{\mathbf e} = \mathbf G^T\mathbf W\mathbf b;\qquad
\text{TE: } \dot{\mathbf d} = \mathbf G\mathbf h,\quad \mathbf M\dot{\mathbf h} = -\mathbf G^T\mathbf W\mathbf d .
```

$`\mathbf G`$ is the integer edge–node incidence. $`\mathbf M`$ is diagonal (lumped dual areas times $`\varepsilon`$ or $`\mu`$). $`\mathbf W`$ maps fluxes to dual-edge voltages. Because $`\mathbf W`$ is assembled in the flux→voltage direction, the explicit leapfrog never inverts a non-diagonal matrix: the only "inverse" in the scheme is the diagonal $`\mathbf M^{-1}`$. This is the observation of [Schuhmann & Weiland, 2000] that the NFIT interpolation formulas *are* the inverse material matrices.

**The Hodge as a sum of field components.** Each cell contributes components $`q`$ with a reconstruction row $`\mathbf r_q`$ (one Cartesian or normal component of $`\mathbf B`$ or $`\mathbf D`$ from the fluxes of the cell's sides), a weight $`w_q`$ (area) and a material $`p_q`$ ($`\mu`$ for TM, $`\varepsilon`$ for TE):

```math
\mathbf W=\sum_q \frac{w_q}{p_q}\,\mathbf r_q^T\mathbf r_q,\qquad
\tfrac12\mathbf b^T\mathbf W\mathbf b=\sum_q \frac{w_q}{2p_q}(\mathbf r_q\mathbf b)^2 \approx \int\frac{|\mathbf B|^2}{2\mu}\,dA .
```

$`\mathbf W`$ is therefore symmetric positive semi-definite *by construction*, which is the stability property [Schuhmann & Weiland, 2000] attribute to the "symmetric evaluation" of the metric. Two cell types:

- *General quadrilateral* (straight sides; core of the O-grid, circle-to-square transition block). At each of the 4 corners the in-plane vector is reconstructed from the fluxes of the two sides meeting there: with length-weighted side normals $`\mathbf N_1,\mathbf N_2`$, $`\mathbf B_c = [\mathbf N_1\ \mathbf N_2]^{-T}(b_1, b_2)`$, exact for a uniform field; weight $`A/4`$. $`\mathbf W`$ then couples the two edges at each corner: about 7 non-zeros per row (banded on a structured block). On rectangles the coupling vanishes and $`\mathbf W`$ is the diagonal standard-FIT matrix (tested).
- *Polar sector* $`r_0<r<r_1`$, $`\theta_0<\theta<\theta_1`$ (exact arcs). The cell is orthogonal, so each side contributes one normal component $`b_e/L_e`$ on its half dual edge: diagonal, i.e. standard FIT in cylindrical coordinates with exact arc lengths and sector areas. Node areas are the exact quarter-sector shares.

The flux through an edge depends only on its end points ($`b_e = A_z(j)-A_z(i)`$ in TM; likewise $`d_e`$ from $`H_z`$ in TE), so a chord in one cell and an arc in the neighbouring cell describe the same unknown. Polar and general cells can therefore be mixed freely. Material interfaces are rings of the mesh: a cell holds one material, normal $`B`$ ($`D`$) is continuous across the shared edge, and $`1/p`$ is averaged in series along the dual edge, which is the correct interface condition for TE where $`\mathbf E`$ crosses the interface (no subpixel averaging needed).

**Time stepping and stability.** Standard leapfrog. With a symmetric $`\mathbf W`$ the quantity $`\tfrac12\mathbf b^{n+1/2}\!\cdot\!\mathbf W\mathbf b^{n+1/2}+\tfrac12\mathbf e^{n+1}\!\cdot\!\mathbf M\mathbf e^{n}`$ (TM; TE analogous) is conserved exactly; it is positive for $`\Delta t<2/\sqrt{\lambda_\max}`$ with $`\lambda_\max`$ of $`\mathbf M^{-1}\mathbf G^T\mathbf W\mathbf G`$ (Lanczos). Measured: relative drift $`7\times10^{-16}`$ over 1500 steps; with an asymmetric $`\mathbf W`$ (mutation) the energy drifts or the run blows up.

**Mesh generation** (`ogrid_mesh`, `ogrid_cartesian_mesh`, `radial_nodes`). The O-grid has a "butterfly" core inside $`r_t`$: a square of $`n_\theta/4\times n_\theta/4`$ cells and four transition blocks (linear transfinite interpolation) to the circle $`r_t`$, then polar rings whose radii are graded and contain every interface, extraction circle and PML boundary exactly. The four singular nodes of the core (valence 3) have 135° corners. Laplacian smoothing moves them towards 120° but shrinks the nearby cells and *lowers* the time step (0.72 → 0.39 $`c\Delta t/h`$ at 300 sweeps), so it is off by default. The number of transition layers is chosen so that the layer thickness on the square's diagonal is about one core cell. For the Mie cylinder the core sits inside the dielectric ($`r_t=0.9a`$), where the wave is slower, so it does not limit $`\Delta t`$: $`c\Delta t/h_\text{in}=0.68`$–$`0.71`$ against the 2D Yee limit $`0.95/\sqrt2=0.67`$ of the Cartesian grid at the same $`h_\text{in}`$. In a vacuum core the core cells limit $`\Delta t`$ to about $`0.4\,h/c`$.

The multi-block mesh adds a transition block from the outer polar circle to a square (straight-sided general cells) and a Cartesian frame of rectangles outside it, conforming node by node at the square.

**Radial PML.** Complex coordinate stretching [Chew & Weedon, 1994] in polar coordinates, $`\tilde r=r+\frac1{i\omega}\int_{r_0}^r\sigma\,dr'`$, gives $`s_r = 1+\sigma/(i\omega)`$ along $`r`$ and $`s_\varphi=\tilde r/r = 1+\bar\sigma/(i\omega)`$, $`\bar\sigma=\frac1r\int_{r_0}^r\sigma`$, along $`\varphi`$ [Teixeira & Chew, 1997]. In FIT language stretching only rescales lengths, so on the diagonal (polar) cells of the layer a node mass gets the factor $`s_r s_\varphi`$ and an edge Hodge entry $`s_\perp/s_\parallel`$ ($`s_\parallel`$ along the edge). With $`e^{+i\omega t}`$ this gives local auxiliary updates: per PML edge $`\dot h+\sigma_\parallel h = c_e(\dot b+\sigma_\perp b)`$ (Crank–Nicolson), per PML node $`M(\dot e + (\sigma_r+\bar\sigma)e + \sigma_r\bar\sigma\,\psi)=(\mathbf G^T\mathbf h)`$ with $`\dot\psi=e`$. The Cartesian PML of the multi-block mesh is the same with $`(s_x,s_y)`$. Profile $`\sigma=\sigma_\max\xi^3`$, $`\sigma_\max = 4c\ln(10^6)/(2d)`$. PML edges must have diagonal Hodge rows (checked). Reflection of a point-source pulse against a large-domain reference: $`2\times10^{-4}`$ (10 cells of $`\lambda/20`$), $`1.2\times10^{-5}`$ (20 cells), $`5\times10^{-5}`$ (12 cells of $`\lambda/12`$, test); without the $`s_\varphi`$ factor (a Cartesian-style stretch on a curved layer) $`6`$–$`7\times10^{-3}`$.

**Plane-wave source** (scattered field). The incident field enters only through the constitutive relation of non-background cells, $`D_s = D-\varepsilon_0\varepsilon_bE_\text{inc}`$. TM: the node update runs on the total field $`e_s+E_\text{inc}`$ at nodes touching the scatterer, with the source term $`\varepsilon_0\varepsilon_bA_n\dot E_\text{inc}`$. TE: every Hodge component $`q`$ in the scatterer computes $`E_{\text{tot},q}`$ from $`D_{s,q}+\varepsilon_0\varepsilon_b\,\mathbf E_\text{inc}\cdot\hat{\mathbf n}_q`$ at its quadrature point and contributes $`E_{\text{tot},q}-\mathbf E_\text{inc}\cdot\hat{\mathbf n}_q`$ to the voltages. Both forms hold unchanged for dispersive scatterers: the ADE simply acts on the total field.

**Dispersive media.** Drude/Lorentz/Debye poles with the ADE coefficients of `wakis.dispersive`. TM: the node update `CapacitiveUpdate` with the exact dispersive fraction of each node area (as in `UnstructuredFIT2D`). TE: each Hodge component of a dispersive cell carries its own $`E_q`$ and polarization, $`E_q^{n+1}=(D_q/\varepsilon_0-\sum p^{n+1})/\varepsilon_\infty`$, and $`\mathbf W`$ for the stability estimate uses $`\varepsilon_\infty`$. Lorentz cylinder ($`\varepsilon=4.05`$–$`6.73`$, lossy, $`x=2`$–$`10`$): Q_sca RMS error 1.9 % / 0.9 % (TM, res 14/20) and 2.4 % / 1.1 % (TE) against the series with the same $`\varepsilon(\omega)`$.

**Validation and cost** (`tests/test_046_curvilinear_nfit.py`, study `studies/mie-cylinder-nfit/`, one Batch run per n2-standard-2):

| Case | Curvilinear FIT (O-grid) | Best baseline |
| --- | --- | --- |
| Rod ($`\varepsilon_r=6`$, $`b=a/2`$) in a PEC cavity, first 4 modes, TM/TE | RMS error $`7.4\times10^{-4}`$ / $`9.1\times10^{-4}`$ at $`n_\theta=128`$, $`1.3\times10^{-4}`$ / $`1.5\times10^{-4}`$ at 256 (orders 1.1 → 2.5, pre-asymptotic) | |
| Empty square cavity on the multi-block mesh (O-grid + transition + Cartesian), TM | first 6 modes within 1 % at 708 cells | analytic |
| Energy, 1500 steps, symmetric $`\mathbf W`$ / asymmetric mutant | drift $`7\times10^{-16}`$ / $`>10^{-4}`$ or blow-up | |
| Radial PML, 10 cells of $`\lambda/20`$; 20 cells; no $`s_\varphi`$ | $`2\times10^{-4}`$; $`1.2\times10^{-5}`$; $`6.3\times10^{-3}`$ | |
| B1 Mie cylinder $`n=2`$, x = 2–10, 1 % RMS Q_sca (3000 fs window), TM | 158k unknowns, $`1.7\times10^{10}`$ work, 319 s | graded triangles + PML: 244k, $`3.3\times10^{10}`$, 561 s; Cartesian graded conformal: 366k, $`5.1\times10^{10}`$, 1406 s |
| same, TE | 176k, $`2.0\times10^{10}`$, 297 s | triangles: 215k, $`2.7\times10^{10}`$, 470 s; Cartesian: 307k, $`3.9\times10^{10}`$, 1138 s |
| B2 Au nanocylinder TE (LSPR), 0.1 % Q_ext NRMS | 19.6k unknowns, $`1.05\times10^{9}`$ work, 31 s (radial $`h/2`$, outer $`\le 2h`$; tuned on B2) | uniform triangles: 88k, $`2.6\times10^{9}`$, 64–72 s |
| B3 Au dimer, 5 % gap enhancement (9-point stencil) | 14k / 23k / 56k unknowns (g = 10/5/2 nm) | graded triangles: below 5 % from 6k / 7k / 35k |
| Coated cylinder (20 nm, $`n=3.5`$ shell), 1 % RMS | TM 165k, TE 248k | triangles: TM 191k, TE 221k; Cartesian sub-cell: stalls at 1.1 % / 3.4 % |

A structured body-fitted mesh wins where the geometry is radial: about 1.2–1.6× fewer unknowns and 1.3–1.9× less work than graded triangles on the dielectric cylinder, and 4.5× fewer unknowns with 2.5× less work than uniform triangles on the plasmonic cylinder. It loses where a feature needs local refinement in the angular direction (dimer gap: 3–8× worse than graded triangles), because refinement in a structured block runs along whole grid lines.

![Curvilinear meshes](../studies/mie-cylinder-nfit/figures/a_meshes.png)
![B1 cost to accuracy](../studies/mie-cylinder-nfit/figures/g_error_vs_cost_3000fs.png)

**3D extension (not implemented).** Everything above carries over to curvilinear hexahedra: the topological curl and divergence of the structured block are unchanged; the edge and face Hodges are sums over the 8 corners of each hexahedron of $`\mathbf r_q^T\mathbf r_q\,w_q/p_q`$ with the field vector reconstructed from the 3 edges (or 3 faces) meeting at the corner (Schuhmann–Weiland's banded NFIT matrices, ~19 non-zeros per row); a hexahedron with orthogonal corners reduces to standard FIT. Directly relevant to Wakis's users: body-fitted O-grids of round beam pipes, tapers and elliptical cavity cells (accelerator cavities), where the staircase or cut-cell wall is the dominant wake-impedance error; extruding the 2D O-grid along $`z`$ (prisms of polar sectors and butterfly cores) gives a beam-pipe mesh whose $`z`$ lines stay orthogonal, so only the transverse Hodge is non-diagonal and a moving-window/wake solver needs no change in $`z`$. Open questions: the butterfly core on the beam axis (the beam passes through it; its 135° cells cost a factor ~2 in $`\Delta t`$ in vacuum unless the core is enlarged or the axis region uses smaller cells with local time stepping), conforming joins to the Cartesian Wakis grid (the multi-block construction above), and GPU kernels for the banded Hodge.

**Limits & failure modes.**
- *Geometry class.* An O-grid is natural for round (or smoothly star-shaped) bodies, coatings and concentric layers; clusters of round bodies need one box per body (B3 dimers: boxes must tile a rectangle, implemented for equal cylinders on a line). Corners, re-entrant shapes and arbitrary CAD need an unstructured mesher (triangles) or block decomposition by hand; there is no automatic multi-block mesher.
- *Time step.* Cells shrink towards the core: a vacuum core limits $`c\Delta t/h`$ to about 0.4; Laplacian smoothing of the core makes it worse. Thin radial layers (a 20 nm shell, a 0.5 nm gap layer) reduce $`\Delta t`$ in proportion to their optical thickness. The azimuthal spacing grows with $`r`$ (fixed $`n_\theta`$), so a large outer O-grid is under-resolved azimuthally ($`2.5\,h_\text{in}`$ at $`r = 2.5a`$ in the baseline domain) — use a compact domain or the multi-block Cartesian outer block.
- *Area bookkeeping.* A ring where exact arcs (polar cells) meet straight chords (core or transition cells) double-counts or misses the circular segments, $`O((h/r)^2)`$ relative (0.13 % of the cylinder area at $`h=a/10`$ in the dimer mesh). Second order is kept, but the constant can be lowered by giving those cells curved sides.
- *Corner Hodge on skewed cells* is consistent (exact for uniform fields) but its error constant grows with skew; the rod-in-cavity convergence is pre-asymptotic (orders 1.1, 1.5, 2.5 from $`n_\theta=32`$ to 256).
- *PML* only on diagonal-Hodge cells (polar rings or rectangles); the radial PML needs the $`s_\varphi`$ factor (without it the reflection is 100× larger). Evanescent fields are not absorbed (standard PML limit).
- *Not implemented:* PEC objects with the plane-wave source, magnetic media with the plane wave, TE conductivity (use a Drude pole), local time stepping, GPU, adjoint (the update is linear with fixed sparse operators, so the transposed leapfrog applies as for `UnstructuredFIT2D`).

References:
- R. Holland, "Finite-difference solution of Maxwell's equations in generalized nonorthogonal coordinates", *IEEE Trans. Nucl. Sci.* **30**(6), 4589–4591 (1983).
- R. Schuhmann and T. Weiland, "The nonorthogonal finite integration technique applied to 2D- and 3D-eigenvalue problems", *IEEE Trans. Magn.* **36**(4), 897–901 (2000).
- S. J. Cooke, R. Shtokhamer, A. A. Mondelli and B. Levush, "A finite integration method for conformal, structured-grid, electromagnetic simulation", *J. Comput. Phys.* **215**, 321–347 (2006).
- W. C. Chew and W. H. Weedon, "A 3D perfectly matched medium from modified Maxwell's equations with stretched coordinates", *Microw. Opt. Technol. Lett.* **7**(13), 599–604 (1994).
- F. L. Teixeira and W. C. Chew, "Systematic derivation of anisotropic PML absorbing media in cylindrical and spherical coordinates", *IEEE Microw. Guided Wave Lett.* **7**(11), 371–373 (1997).

### 🔲 Local Cartesian refinement (subgridding): `wakis.subgrid`

A rectilinear grid that must resolve a small feature (a thin fin, a nanogap, a metal surface) carries the fine spacing along every row and column that crosses it. In the graded Mie study, 78 % of the cells of the graded grid were fine along at least one axis. Subgridding refines only the cells near the feature: a coarse Cartesian grid holds nested patches refined by an integer ratio $`r`$ (2 or 3), recursively (quadtree, `max_level` levels). `wakis.subgrid` is a 2D prototype (TM and TE). The 3D plan is at the end of this section.

**Mesh** (`QuadMesh`). Every leaf cell is an axis-aligned rectangle. Its corners lie on the lattice that splits each coarse interval into $`r^{L}`$ parts, so the topology is exact integer arithmetic, and the coarse grid may itself be graded. Where a coarse leaf borders finer leaves, the fine corners inside a coarse side are *hanging nodes*. They are not unknowns. Each takes the linear interpolant of the two end nodes of that side, which is the trace of the coarse cell's bilinear field. This keeps the scalar field continuous. The constraints form the prolongation $`\mathbf P`$ (all nodes × free nodes, rows sum to 1, $`\mathbf u_\text{all} = \mathbf P\mathbf u`$). Edges are the sides of the leaf cells. Along an interface, the coarse side and the $`r`$ collinear fine sides are *different* edges, each belonging to its own cell. Balance (no side touches leaves two levels finer) is enforced by refining offending cells.

**Grid equations.** Both polarizations use one scalar node field $`u`$ and one edge flux $`f`$ per unit length. In TM, $`u=E_z`$ and $`f_e = L_e\mu(\mathbf H\times\hat{\mathbf t})_z`$; the node mass comes from $`\varepsilon`$ and the edge Hodge from $`\mu`$. In TE, $`u=H_z`$ and $`f_e = L_e\varepsilon(\hat{\mathbf t}\times\mathbf E)_z`$; the node mass comes from $`\mu`$ and the edge Hodge from $`\varepsilon`$. With $`\mathbf G`$ the edge–node incidence of the composite mesh and $`\mathbf K = \mathbf G\mathbf P`$:

```math
\mathbf f^{n+1/2} = \mathbf f^{n-1/2} - \Delta t\,\mathbf K\mathbf u^n,\qquad
\mathbf D(\mathbf u^{n+1}-\mathbf u^n) = \Delta t\,\mathbf K^T\mathbf W\mathbf f^{n+1/2},
```

with $`\mathbf D = \mathbf P^T\mathbf m`$ and $`\mathbf W`$ diagonal. Here $`\mathbf m`$ holds the dual-cell masses of all nodes (a quarter of each adjacent cell), and $`\mathbf D`$ is the row-sum lumping of $`\mathbf P^T\,\mathrm{diag}(\mathbf m)\,\mathbf P`$, which uses $`\mathbf P\mathbf 1 = \mathbf 1`$. The edge Hodge is $`W_e = L^*_e/(\mu L_e)`$, with $`L^*_e`$ the sum of the half widths of the cells that own the edge. On a uniform grid this is exactly Yee/FIT. On the composite mesh it is the conforming bilinear ($`Q_1`$) finite-element scheme with trapezoidal lumping of mass and stiffness and hanging-node constraints. The coarse-to-fine map $`\mathbf P`$ and the fine-to-coarse map $`\mathbf P^T`$ are therefore exact transposes, a Galerkin interface operator in the spirit of [Venkatarayalu et al., 2007] and [Chilton & Lee, 2007]. Three properties follow:

- **Stability.** $`\mathbf D^{-1}\mathbf K^T\mathbf W\mathbf K`$ is self-adjoint and positive semi-definite in the $`\mathbf D`$ inner product. The leapfrog conserves $`\mathcal E = \tfrac12\mathbf f^{n+1/2}\cdot\mathbf W\mathbf f^{n+1/2}+\tfrac12\mathbf u^n\cdot\mathbf D\mathbf u^{n+1}`$ exactly. It is stable iff $`\Delta t < 2/\sqrt{\lambda_\max}`$, and $`\lambda_\max`$ is computed at setup by Lanczos. Over $`10^5`$ steps on a 3-level mesh with dielectrics crossing both interfaces, $`\mathcal E`$ stays constant to $`2\times10^{-15}`$. Two mutations break it. A non-transposed restriction, where hanging nodes inject into the coarse update, grows by $`10^{12}`$ within 4 000 steps even at half the CFL limit. A time step 2 % above the computed limit also diverges.
- **Second order.** Cavity eigenfrequencies with an off-centre patch converge at order 2.0, and their errors lie between those of the coarse and the fine grid. The interface reflection falls as $`N^{-2}`$ ($`N`$ = coarse cells per wavelength) at every angle, for both 2:1 and 3:1. At 2:1 it is 0.47 % at normal incidence, 0.19 % at 30° and 0.69 % at 60° for $`N = 20`$, and 5 % at 75°. The mutation in which a hanging node copies one neighbour instead of interpolating is first order: the reflection falls only as $`N^{-1}`$, and the eigenvalue convergence order drops below 1.
- **Exact adjoint.** Every update is linear with fixed sparse matrices. `linear_step_T` is the exact transpose of a step and passes the dot-product test to $`10^{-13}`$; a transpose that omits $`\mathbf P`$ fails it.

The reflection is measured in the frequency domain. The leapfrog steady state satisfies $`(\mathbf K^H\mathbf W\mathbf K - \tilde\omega^2\mathbf D)\mathbf u = \mathbf b`$ exactly, with $`\tilde\omega = 2\sin(\omega\Delta t/2)/\Delta t`$. A strip two coarse cells high with Bloch phase $`e^{-ik_y L_y}`$ represents an infinite straight interface (`wakis.subgrid.interface.bloch_reflection`). The fit uses the exact discrete wavenumber of the coarse grid, so the result contains no coarse-grid dispersion, and the floor of the measurement without an interface is below $`10^{-5}`$.

**Materials (sub-pixel).** Cells cut by an interface are sampled with $`n_\text{sub}\times n_\text{sub}`$ points per quarter cell and per half strip. TM node masses average $`\varepsilon`$ arithmetically, because $`E_z`$ is tangential to every interface. For the TE edge Hodge, $`D_n`$ is continuous across a strip and $`E_t`$ along it. Each column $`k`$ across the edge therefore gives $`R_k=\int dn/\varepsilon`$ (series), and the columns combine in parallel: $`W_e = 1/(\varepsilon_0 L_e\,\overline{R_k^{-1}})`$. The background is a lossless dielectric $`\varepsilon_b`$ (vacuum by default).

**Sources, PML, dispersion.** The plane wave enters in scattered-field form, so no TF/SF box is needed.
- TM: $`-\mathbf P^T[(\mathbf m-\mathbf m_b)\circ(\mathbf u_\text{inc}^{n+1}-\mathbf u_\text{inc}^n)]`$, the discrete time derivative.
- TE: the constitutive relation $`E_s = D_s/\varepsilon - (1-\varepsilon_b/\varepsilon)E_\text{inc}`$ integrated over each column, $`g = W f - c_e E_{\text{inc},n}`$.

A Bérenger split-field PML (cubic grading) fills the coarse frame. Drude and Lorentz poles use the ADEs of `wakis.dispersive`, driven by the total field. In TM they sit on the nodes, mixed by the area fraction of the dual cell (exact, since $`E_z`$ is tangential). In TE they sit on the edges, with the series-per-column rule given in the limits below. A Lorentz cylinder reproduces the dispersive series to 9.5 % RMS at res 10 and 5 % at res 14 (`test_052`); without the pole dynamics the error is more than 3× larger.

**Local time stepping.** The interface operator is symmetric, so the stabilized leapfrog–Chebyshev LTS of `wakis.unstructured.lts` (sibling branch `feature/unstructured-lts`; [Diaz & Grote, 2009], with damping) applies without change: `SubgridFIT2D(..., lts=p)` feeds the flux update with $`r(\mathbf X)\mathbf u`$. With $`p=2`$ on the Mie benchmark, only the fine *vacuum* band takes two sub-steps (4–11 % of the nodes). The dielectric (where $`v=c/2`$) and the coarse grid take the coarse step. The step count halves, and the stability ratio is 0.975–0.98 (computed by Lanczos at setup). The dielectric then runs at about twice its previous Courant number, and the leapfrog's temporal dispersion cancels more of the spatial dispersion. This *also* halves the Mie error. The effect is generic: the triangle LTS study sees the same, and global-$`\Delta t`$ runs at Courant 0.5, 0.7 and 0.95 give 2.36 %, 2.31 % and 2.20 %. It is not specific to subgridding.

**Benchmark (B1, Mie cylinder n = 2, x = 2–10).** Global $`\Delta t`$, a 2:1 patch on the coarse cells within $`a+2h_\text{in}`$, and $`h_\text{out}=2h_\text{in}`$: the same fine band and coarse size as the graded arms. To reach 1 % RMS error in TM (TE), the compact subgrid needs:
- 175k (164k) unknowns and $`7.2\times10^9`$ ($`6.5\times10^9`$) unknown-steps;
- against graded triangles with the radial PML, 240k (245k) unknowns and $`1.07\times10^{10}`$ ($`1.11\times10^{10}`$): 1.4–1.5× fewer unknowns and 1.5–1.7× less work;
- against the compact graded rectilinear grid, 362k (347k) unknowns and $`1.67\times10^{10}`$ ($`1.56\times10^{10}`$): 2.1× fewer unknowns and 2.3–2.4× less work.

With LTS ($`p=2`$) the subgrid reaches 1 % with 88k (105k) unknowns and $`1.4\times10^9`$ ($`1.8\times10^9`$) unknown-steps, in 16 s (22 s) on one core. Tables, wall times and the LTS caveat are in `studies/mie-cylinder-subgrid`.

**Plasmonic and gap benchmarks** (`studies/subgrid-benchmarks`, shared store arms `subgrid-2to1*`). Against graded conformal Cartesian, the subgrid needs:
- 1.8–2× fewer unknowns for 1 % Q_ext error on the Au/Ag nanocylinder in TE (B2);
- 1.5–3.8× fewer for a 10 % gap-enhancement error on the Au dimer (B3);
- 16–52× fewer on a Si nanogap dimer with a 2–5 nm gap (S1), with LTS 50–200× less time.

Against graded triangles it is on par on S1 at 5 % but 4–5× more expensive on B2/B3 TE. There E crosses curved metal surfaces, and the diagonal sub-pixel Hodge converges at first order in h.

**Limits & failure modes.**
- **Spurious interface reflection.** It is second order but not zero: 2 % at 10 coarse cells per wavelength at normal incidence, rising toward grazing incidence (14 % at 75° for $`N=10`$). Keep strong fields and resonant features at least a few fine cells away from level jumps, and keep at least about 10 coarse cells per local wavelength.
- **Ratio.** Ratios above 3 were not tested; reflection grows mildly from 2:1 to 3:1 (+20 %). Multi-level meshes are balanced automatically; unbalanced meshes are resolved recursively but are not validated.
- **Time step.** With global $`\Delta t`$ the smallest cell sets the step everywhere. Without LTS, subgridding reduces unknowns but not steps.
- **LTS with dispersive media.** The ADE runs at the coarse step. With the Rakić Au/Ag models, whose Lorentz poles reach $`\omega_0 \approx 2\times10^{16}`$ rad/s, the coarse step of $`p=4`$ fails the ADE stability check or, in some runs, diverges, even though the Lanczos check of the lossless operator passes. LTS is therefore not usable for the plasmonic benchmarks until the ADE of the fine set is sub-stepped as well.
- **Local time stepping.** The LTS is two-level (one ratio $`p`$). A deep multi-level patch puts all levels below the coarse CFL into $`F`$. Its stability proof covers the lossless, source-free system: the PML must stay outside $`F`$ and its buffer (checked), and with ADE media inside $`F`$ stability is only tested, not proven.
- **Materials.** The TE Hodge is diagonal: the series/parallel strip rule is exact for interfaces aligned with the grid and first order for oblique ones, as with the diagonal conformal averaging of `SolverFIT3D`. For dispersive TE media every column of a cut edge carries its own metal-segment field and polarization, in series with the host: $`E_m = ((g + b\,p/\varepsilon_\infty)/R - p)/\varepsilon_\infty`$ and $`g = Wf - W\varepsilon_0\sum_k w_k b_k p_k/(\varepsilon_\infty R_k) - c_e E_\text{inc}`$. This is exact for a flat metal surface aligned with the grid and passive by construction. A setup guard checks $`b_k/\varepsilon_\infty \le R_k`$, because inconsistent column data made the semi-discrete system active during development. At curved metal surfaces the error is still first order. On B2-Au-TE the error falls from 5.1 % to 1.6 % as h goes from 4 nm to 1 nm, about as accurate per h as the conformal Cartesian arm, while body-fitted triangles reach 0.2 % at 1 nm.
- **PML.** The split-field PML is not covered by the energy proof. It runs only on the coarse frame and is not included in `linear_step_T`, so its adjoint, and those of the ADE and the sources, remain to be written.
- **Performance.** This is a SciPy-sparse prototype: about 15–25 ns per unknown-step on one core, including the per-step DFT on the extraction circles. There is no GPU or MPI path.

**Photonic integrated circuit geometry, mode ports, monitors and S-parameters (`SubgridPhotonicCircuit`).** The 2D effective-index photonics kit (`wakis.templates.photonics`) maps to `polarization="TE"` in `SubgridFIT2D`: `PhotonicCircuit(two_d=True)` sets $\varepsilon_z^{-1}=0$ on a single-layer periodic-$z$ grid, decoupling the in-plane electric / out-of-plane magnetic $(E_x, E_y, H_z)$ subsystem (`TE_z`), where the `SubgridFIT2D` node scalar is $u = H_z$ and the edge fluxes represent $D_y$ on $x$-edges ($g_x = L_y^* E_y$) and $-D_x$ on $y$-edges ($g_y = -L_x^* E_x$). `PolySlabGeometry` adapts `PolySlab` lists to the sub-pixel material sampler using vectorized point-in-polygon winding tests and signed distance to polygon edges (`refine_boxes`, `refine_near_polygons`, `choose_refinement`). Soft node and edge current sources (`SubgridFIT2D.add_current`) enter `one_step`, `linear_step` and `linear_step_T` identically with an exact transpose (`<u1, ub1> + <f1, fb1> + <q1, qb1> = <u, ub> + <f, fb> + <q, qb>`). `solve_port_modes_2d` solves the discrete 1D Yee waveguide eigenproblem on port cross-sections (handling coarse/fine transition nodes when a refinement patch runs along the waveguide core), `SubgridModeSource` injects a unidirectional mode via two staggered transverse sheets, and `SubgridModeMonitor`, `SubgridDFTMonitor` and `SubgridFluxMonitor` accumulate running DFTs to extract $a_\pm(\omega)$, Poynting flux and complex S-parameters in `SubgridPhotonicCircuit.run_s_parameters` (also accessible via `PhotonicCircuit(..., backend="subgrid")`, with `lts=p` passthrough).

**Extension to 3D (`SolverFIT3D`, plan).** Milestone 1 (CPU) is implemented as `wakis.subgrid3d`; derivation, verification and limits are in [`physicsguide_sections/subgrid3d.md`](physicsguide_sections/subgrid3d.md). The plan below remains the roadmap for the later milestones.
- **Mesh.** `GridFIT3D` keeps its non-uniform coarse tensor grid and gains an octree of refined boxes, nested and balanced, of ratio 2 or 3.
- **Unknowns.** In 3D, $`\mathbf e`$ lives on edges. Hanging *edges* on a coarse face take the Nédélec trace of the coarse face: fine edge voltages are fixed fractions of the parallel coarse edge, and of the coarse face's neighbouring edges for transverse fine edges inside the face. This yields $`\mathbf P_e`$ (all fine and coarse edges × free edges). The curl becomes $`\mathbf C\mathbf P_e`$, Ampère uses $`\mathbf P_e^T`$, and the masses are row-sum lumped, $`\mathbf M_\varepsilon = \mathbf P_e^T\mathbf m_\varepsilon`$.
- **Properties.** The same proof gives energy conservation, CFL stability and an exact transpose, as in the hexahedral hanging-variable FETD of Venkatarayalu et al. $`\mathbf D\mathbf b = 0`$ holds for the fine faces because $`\mathbf b`$ is updated from $`\mathbf C\mathbf P_e\mathbf e`$.
- **Data layout.** Keep each patch as a dense Cartesian block (one Yee update kernel per block) and apply $`\mathbf P_e`$ and $`\mathbf P_e^T`$ as thin sparse coupling operators on the block surfaces only. This keeps the GPU kernels and the existing conformal/tensor material code per block.
- **MPI.** Assign whole blocks to ranks (the coarse slab decomposition plus patch ownership by centre). Only the surface couplings and the coarse halos are exchanged, and patches that straddle a slab boundary are split on coarse-cell lines.
- **LTS.** Two-level Chebyshev LTS per patch level (substeps $`p=r^\ell`$) needs one extra product of the fine block operator per substep, which also maps onto block kernels.
- **Cost.** The leading cost is the coarse-fine surface (about $`6 r^2`$ edges per coarse face).
- **Validation.** Repeat the cavity energy, dot-product and Bloch-reflection tests of this section in 3D before any physics runs.

References:
- P. Thoma and T. Weiland, "A consistent subgridding scheme for the finite difference time domain method", *Int. J. Numer. Model.* **9**(5), 359–374 (1996).
- W. Podebrad, M. Clemens and T. Weiland, "New flexible subgridding scheme for the finite integration technique", *IEEE Trans. Magn.* **39**(3), 1662–1665 (2003).
- J.-P. Bérenger, "A Huygens subgridding for the FDTD method", *IEEE Trans. Antennas Propag.* **54**(12), 3797–3804 (2006).
- R. A. Chilton and R. Lee, "Conservative and provably stable FDTD subgridding", *IEEE Trans. Antennas Propag.* **55**(9), 2537–2549 (2007).
- N. V. Venkatarayalu, R. Lee, Y.-B. Gan and L.-W. Li, "A stable FDTD subgridding method based on finite element formulation with hanging variable", *IEEE Trans. Antennas Propag.* **55**(3), 907–915 (2007).
- F. Collino, T. Fouquet and P. Joly, "Conservative space-time mesh refinement methods for the FDTD solution of Maxwell's equations", *J. Comput. Phys.* **211**(1), 9–35 (2006).
- F. Bekmambetova, X. Zhang and P. Triverio, "A dissipative systems theory for FDTD with application to stability analysis and subgridding", *IEEE Trans. Antennas Propag.* **65**(2), 751–762 (2017); 3D: **66**(12), 7156–7170 (2018).
- Y. Cheng et al., "A stable FDTD subgridding scheme with SBP-SAT for transient TM analysis", *J. Comput. Phys.* **494**, 112510 (2023).
- J. Diaz and M. J. Grote, "Energy conserving explicit local time stepping for second-order wave equations", *SIAM J. Sci. Comput.* **31**(3), 1985–2014 (2009).

### 🎓 High-order time-domain schemes: nodal DGTD on curved triangles and the Cartesian (2,4) scheme

**Why.** Yee/FIT is second order in space and time. Its phase velocity error is $`\delta v/v \approx -(kh)^2/24`$ per axis (the leapfrog adds $`+(\omega\Delta t)^2/24`$). For a resonator, the phase error accumulates over $`Q`$ round trips and shows up as a shifted resonance. In the Mie studies, for $`x = ka > 6`$ the error of both conformal Cartesian and triangular FIT is dominated by these bulk shifts, not by the interface. Halving the error costs $`2^{d/2}\cdot 2^{1/2}`$ more work in $`d = 2`$ dimensions (unknowns × steps $`\propto h^{-3}`$). A scheme of order $`q`$ needs $`h \propto \varepsilon^{1/q}`$, so its cost to reach a small target $`\varepsilon`$ falls like $`\varepsilon^{-3/q}`$ instead of $`\varepsilon^{-3/2}`$. `wakis.highorder` holds two 2D prototypes that test this. Both are separate solver cores and do not change FIT.

**Nodal DGTD (`DGTD2D`).** Both polarizations are one system for $`(u, v_x, v_y)`$ with coefficients $`(a, b)`$:

```math
a\,\partial_t u = \partial_x v_y - \partial_y v_x,\qquad
b\,\partial_t v_x = -\partial_y u,\qquad
b\,\partial_t v_y = \partial_x u ,
```

with TM: $`u = E_z`$, $`\mathbf v = \mathbf H`$, $`a = \varepsilon`$, $`b = \mu`$, and TE: $`u = H_z`$, $`\mathbf v = -\mathbf E`$, $`a = \mu`$, $`b = \varepsilon`$ (duality).

- **Discretization.** On every triangle, the fields are polynomials of degree $`p`$ in a nodal (Lagrange) basis on Warburton's warp-and-blend nodes [Warburton, 2006]. The derivatives are exact on the polynomial space. Elements couple only through a numerical flux on their faces. This is the strong form of [Hesthaven & Warburton, 2002; 2008]:

```math
\mathbf M_J \frac{d q}{dt} = \mathbf M_J\,\nabla\!\cdot\!F(q) + \oint \ell\,\mathbf n\cdot(F^* - F^-)\,ds .
```

- **Upwind flux.** Projected on the face normal, the system is the 1D pair $`a\,\partial_t u = \partial_\xi H_\tau`$, $`b\,\partial_t H_\tau = \partial_\xi u`$, with $`H_\tau = n_x v_y - n_y v_x`$ the tangential component. Its characteristics are $`u \mp Z H_\tau`$ with $`Z = \sqrt{b/a}`$. Solving the Riemann problem between the media $`(-)`$ and $`(+)`$ (continuity of $`u^*`$ and $`H_\tau^*`$) gives

```math
H_\tau^* - H_\tau^- = \frac{Z^+\,[H_\tau] + \alpha\,[u]}{Z^+ + Z^-},\qquad
u^* - u^- = \frac{Y^+\,[u] + \alpha\,[H_\tau]}{Y^+ + Y^-},
```

  with $`[f] = f^+ - f^-`$ and $`Y = 1/Z`$. $`\alpha = 1`$ is the exact upwind flux for piecewise-constant media; it dissipates only unresolved modes. $`\alpha = 0`$ is the impedance-weighted central flux, which conserves energy. The flux couples only *tangential* fields, which are continuous across every interface. The normal-field jump of TE at a dielectric or metal interface is therefore free inside the discretization, with no averaging.
- **Curved elements.** Faces that are chords of a mesh circle are curved isoparametrically. The element nodes move by the Szabó–Babuška blend $`\mathbf d = 4\lambda_i\lambda_j\,\boldsymbol\delta(\xi)/(1-\xi^2)`$, with $`\xi = \lambda_j - \lambda_i`$ and $`\boldsymbol\delta`$ the arc-minus-chord displacement of the edge. The blend is smooth, so the polynomial interpolant of the map converges at order $`p+1`$. The metric terms come from the interpolated map at the nodes. The $`J`$-weighted mass matrix and the face mass matrices with the varying line Jacobian come from Gauss cubature, so every curved element has its own lift matrix.
  - The first version blended radially from the opposite vertex: $`\mathbf d = (\lambda_i+\lambda_j)\,\Delta(t)`$, $`t = \lambda_j/(\lambda_i+\lambda_j)`$. That map is only Lipschitz at the opposite vertex, and it cut the circular-cavity convergence of $`p = 4`$ from about 5 to about 2. `test_curved_elements_restore_high_order` guards this.
- **Time stepping.** The 5-stage, 4th-order, 2N-storage Runge–Kutta of [Carpenter & Kennedy, 1994]. $`\Delta t`$ is set from the spectral radius of the semi-discrete operator, computed by ARPACK on the matrix-free operator, times the scheme's imaginary-axis limit $`\beta \approx 3.34`$ and a CFL factor. On the same mesh $`\Delta t \propto h/p^2`$, so high $`p`$ pays in steps what it saves in unknowns.
- **Absorbing boundaries.** The first-order Silver–Müller condition (zero exterior state in the flux) is used on a disk, with the reflections de-embedded by the harmonic extraction. The other option is a complex-frequency-shifted stretched-coordinate PML in a rectangular frame:
  - $`1/s_q = 1 - \sigma_q/(s+\alpha+\sigma_q)`$ acts on each weak derivative $`\partial_q f`$ through an auxiliary field $`\Psi`$ with $`\dot\Psi = \sigma_q\,\partial_q f - (\sigma_q+\alpha)\Psi`$;
  - the weak derivative includes the lifted flux term, split by components: $`v^* - v^- = \hat{\mathbf t}\,(H_\tau^*-H_\tau^-)`$;
  - four auxiliary fields live on the PML elements only.

  A first version without the CFS shift and with direct $`\sigma`$ damping of $`\mathbf v`$ gave an $`O(1)`$ low-frequency error in a 1000 fs Mie run.
- **Plane-wave source.** The scattered-field formulation $`a\,\partial_t u_s = \partial_x v_{s,y} - \partial_y v_{s,x} - (a - a_b)\,\partial_t u_{inc}`$, plus the analogous source for $`\mathbf v`$ in TE. It is a volume source on the nodes of the non-background elements. It is exact for curved elements because the flux only sees continuous tangential components.
- **Dispersive media.** `DispersiveMaterial` with Lorentz/Drude ($`\dot J = -\gamma J - \omega_0^2 P + \varepsilon_0 S\,E`$, $`\dot P = J`$), Debye and conductivity. The poles are driven by the *total* field $`E_s + E_{inc}`$ and are integrated by the same RK scheme. The ADE is solved without a time-discrete permittivity (no $`\sin(\omega\Delta t/2)`$ factors): the time error is RK4's $`O(\Delta t^4)`$.
- **Adjoint compatibility.** The semi-discrete system $`\dot X = A X + f(t)`$ is linear. `operator_matrix()` assembles $`A`$ exactly as a sparse matrix by probing the matrix-free operator with a distance-2 colouring of the elements: about $`n_{colours}\cdot N_p\cdot n_{fields}`$ applications, independent of the mesh size. The discrete adjoint of an LSRK step is the same scheme applied to $`A^T`$ in reverse. `test_operator_matrix_and_adjoint_dot_product` checks $`\langle y, S x\rangle = \langle S^T y, x\rangle`$ to $`10^{-12}`$; a mutation (using $`A`$ instead of $`A^T`$) fails. This is a different structure from FIT's leapfrog adjoint (it needs the stage vectors, i.e. 5 states per step to checkpoint), but it is equally exact.
- **GPU suitability.** All work is dense element-local GEMMs ($`[D_r; D_s]\,(N_p\times 3K)`$, lift $`N_p\times 3N_{fp}`$) plus gathers, which is the textbook GPU pattern. Arithmetic intensity grows with $`p`$, so DG is *more* GPU-friendly than FIT's memory-bound sparse updates. The numpy prototype runs on one CPU core.

**Cartesian (2,4) (`FDTD24`).** The Yee staggering with the fourth-order staggered difference

```math
\partial_x f\big|_{i+1/2} \approx \frac{1}{h}\Big[\tfrac98\,(f_{i+1}-f_i) - \tfrac1{24}\,(f_{i+2}-f_{i-1})\Big],
```

[Yefet & Petropoulos, 2001; Hwang & Cangellaris, 2003] gives a spatial phase error of $`-\tfrac{3}{640}(kh)^4`$. The leapfrog stability limit drops by $`6/7`$ ($`\max|\text{symbol}| = 9/8 + 1/24`$).

- **Time error.** With leapfrog, the time error $`+(\omega\Delta t)^2/24`$ dominates the (2,4) spatial error at practical CFL numbers. At 14 cells per dielectric wavelength it is about 7 times larger. Option `time_scheme='lsrk4'` integrates the same semi-discrete operator, including the CPML auxiliaries in ADE form, with LSRK4.
  - Yoshida's 4th-order symplectic composition [Yoshida, 1990] was tried and abandoned: its negative sub-step turns the CPML into an amplifier, and the run went unstable.
- **Interfaces.** Sub-pixel averaging is the Hwang–Cangellaris/Farjadpour type. TM uses the area-averaged $`\varepsilon`$ ($`E_z`$ is tangential). TE uses the diagonal of the averaged inverse tensor, $`(\varepsilon^{-1})_{ii} = n_i^2\langle\varepsilon^{-1}\rangle + (1-n_i^2)/\langle\varepsilon\rangle`$. Both are at best second order, so the interface caps the (2,4) scheme at second order once the bulk error is gone. The study measures where that happens.
- **Source and loss.** The scattered-field source is written in constitutive form: $`E_s = \kappa D_s/\varepsilon_0 + (\kappa - 1)E_{inc}`$ with $`\kappa = \varepsilon_{\rm eff}^{-1}`$. A conductivity is handled by Crank–Nicolson on $`D_s`$, driven by the total field. PEC walls use image ghosts (integer-point fields odd, half-point fields even), so the wide stencil keeps 4th order at a PEC wall.
- **Adjoint and GPU.** Every update is a sum of difference operators and diagonal scalings, so it is linear and transposable like Yee, and it is as GPU-friendly as Yee: the stencil is twice as wide, the memory traffic per cell is the same, and there are about 1.5 times as many flops.

**Results** (study `studies/highorder-mie/`, benchmark arms in `studies/highorder-bench/`). The numbers are in the study README: unknowns, work and uncontended time to reach 2 %, 1 % and 0.1 % RMS error in $`Q_{sca}`$, against the best second-order baselines (graded triangle FIT with PML, graded conformal Cartesian FIT).

#### Limits & Failure Modes

- **Straight-sided DG elements are second order at curved interfaces.** With polygonal interfaces, DG at $`p = 4`$ stalls at about 3 % RMS on the Mie cylinder (B1), the same as a coarse FIT mesh. High order needs the geometry to high order too. Curved elements are supported for circles only (any number, including the outer boundary). General curves need a CAD projection.
- **Cost per unknown.** A DG unknown costs 5 RHS evaluations per step and dense element operations, with $`\Delta t \propto h/p^2`$. Measured on one n2 core, it is 150–300 ns per unknown-step on one n2 core vs 17–35 ns for the numpy Yee/(2,4) leapfrog and ~19 ns for triangle FIT. DG wins only where its error per unknown falls much faster, at tight tolerances or electrically large problems; the study quantifies the crossover. At loose tolerances (a few %), graded FIT is cheaper.
- **Time step set by the smallest element.** Global RK has no local time stepping. A small element at a gap or a thin feature sets $`\Delta t`$ for the whole mesh (B3 gaps).
- **Upwind dissipation.** $`\alpha = 1`$ damps unresolved modes, which is welcome, but it also damps resolved high-Q resonances slightly. $`\alpha = 0`$ conserves energy but leaves spurious modes undamped.
- **Mesh quality.** The force-equilibrium mesher (`circles_mesh`) keeps circle chords Delaunay through a node clearance. It does not handle circles that touch or overlap. A gap narrower than the local $`h`$ is forced to one element across.
- **PML.** It is rectangular and needs vacuum or background in the frame. Its reflection is set by the element resolution of the $`\sigma`$ profile (about $`10^{-3}`$ field error for 2 elements of $`p = 3`$; under $`10^{-4}`$ for 4). No curved elements may lie inside it.
- PML late-time growth: fine-mesh runs with the rectangular CFS-PML (p = 3 at λ_d/6, p = 4 at λ_d/4) grow after several hundred fs; halving the CFL does not help and the same meshes without PML are stable, so the instability is in the discrete PML (open question; use the de-embedded ABC disk for long windows).
- **(2,4) scheme.** The sub-pixel averaging is second order at best. The diagonal TE tensor drops the off-diagonal terms, so TE is first order near oblique interfaces. With leapfrog the scheme is second order in time; it needs LSRK4 or a small CFL to be 4th order. Its benefit disappears once the interface error dominates. Metals were not implemented in `FDTD24`; the mixed-cell averaging problem of conformal Cartesian metals is unchanged.

References:
- J. S. Hesthaven and T. Warburton, "Nodal high-order methods on unstructured grids I. Time-domain solution of Maxwell's equations", *J. Comput. Phys.* **181**, 186–221 (2002), doi:10.1006/jcph.2002.7118.
- J. S. Hesthaven and T. Warburton, *Nodal Discontinuous Galerkin Methods: Algorithms, Analysis, and Applications*, Springer (2008), doi:10.1007/978-0-387-72067-8.
- T. Warburton, "An explicit construction of interpolation nodes on the simplex", *J. Eng. Math.* **56**, 247–262 (2006), doi:10.1007/s10665-006-9086-6.
- M. H. Carpenter and C. A. Kennedy, "Fourth-order 2N-storage Runge–Kutta schemes", NASA TM-109112 (1994).
- M. Ainsworth, "Dispersive and dissipative behaviour of high order discontinuous Galerkin finite element methods", *J. Comput. Phys.* **198**, 106–130 (2004), doi:10.1016/j.jcp.2004.01.004.
- K. Busch, M. König and J. Niegemann, "Discontinuous Galerkin methods in nanophotonics", *Laser Photonics Rev.* **5**, 773–809 (2011), doi:10.1002/lpor.201000045.
- W. J. Gordon and C. A. Hall, "Construction of curvilinear co-ordinate systems and applications to mesh generation", *Int. J. Numer. Methods Eng.* **7**, 461–477 (1973), doi:10.1002/nme.1620070405.
- A. Yefet and P. G. Petropoulos, "A staggered fourth-order accurate explicit finite difference scheme for the time-domain Maxwell's equations", *J. Comput. Phys.* **168**, 286–315 (2001), doi:10.1006/jcph.2001.6691.
- K.-P. Hwang and A. C. Cangellaris, "Computational efficiency of Fang's fourth-order FDTD schemes", *Electromagnetics* **23**, 89–102 (2003), doi:10.1080/02726340390159450.
- K.-P. Hwang and A. C. Cangellaris, "Effective permittivities for second-order accurate FDTD equations at dielectric interfaces", *IEEE Microw. Wireless Compon. Lett.* **11**, 158–160 (2001), doi:10.1109/7260.916329.
- Z. Zhao and G. W. Wei, "High-order FDTD methods via derivative matching for Maxwell's equations with material interfaces", *J. Comput. Phys.* **200**, 60–103 (2004), doi:10.1016/j.jcp.2004.03.008.
- H. Yoshida, "Construction of higher order symplectic integrators", *Phys. Lett. A* **150**, 262–268 (1990), doi:10.1016/0375-9601(90)90092-3.
- J. A. Roden and S. D. Gedney, "Convolution PML (CPML)", *Microw. Opt. Technol. Lett.* **27**, 334–339 (2000).
- F. Rapetti and A. Bossavit, "Whitney forms of higher degree", *SIAM J. Numer. Anal.* **47**, 2369–2386 (2009), doi:10.1137/070705489 (the high-order FIT route, not implemented; see the study README).

### 📏 Benchmark suite: plasmonic cylinders, a gap dimer and a dipole

`wakis.benchmarks` collects cases that every mesh and scheme can be scored on with the same references, metrics and cost accounting. The cases, the arm interface and the baseline arms are described in `wakis/benchmarks/README.md`; baselines are in `studies/benchmarks/`. The cross-solver 3D RF benchmark suite (`wakis.benchmarks.rf`, `studies/rf-bench/`) is derived and verified in [`physicsguide_sections/rf_bench.md`](physicsguide_sections/rf_bench.md). This section derives the three new pieces: the multi-cylinder reference, the dispersive scattered-field source on triangles, and the thin-wire reference.

#### Multiple scattering by parallel cylinders (T-matrix with Graf's theorem)

In the exp(−iωt) convention, around cylinder $`j`$ (centre $`\mathbf r_j`$, radius $`a_j`$) the exciting and scattered scalar fields ($`E_z`$ for TM, $`H_z`$ for TE) are

```math
u_{\mathrm{exc},j}=\sum_n a^j_n J_n(k\rho_j)e^{in\theta_j},\qquad u_{s,j}=\sum_n b^j_n H^{(1)}_n(k\rho_j)e^{in\theta_j},\qquad b^j_n=-c^j_n a^j_n,
```

with $`c_n`$ the single-cylinder Mie coefficient. Graf's addition theorem (DLMF 10.23.7) re-expands the wave scattered by cylinder $`l`$ about $`\mathbf r_j`$ for $`\rho_j<d_{jl}`$:

```math
H_m(k\rho_l)e^{im\theta_l}=\sum_n H_{m-n}(kd_{jl})e^{i(m-n)\phi_{jl}}J_n(k\rho_j)e^{in\theta_j},
```

where $`(d_{jl},\phi_{jl})`$ is the polar form of $`\mathbf r_j-\mathbf r_l`$. The plane wave $`e^{ik(x\cos\phi+y\sin\phi)}`$ gives $`a^{j,\mathrm{inc}}_n=e^{i\mathbf k\cdot\mathbf r_j}i^ne^{-in\phi}`$, and the coupled system is $`b^j+C^j\sum_{l\ne j}T^{jl}b^l=-C^ja^{j,\mathrm{inc}}`$.

The raw coefficients span hundreds of orders of magnitude. $`a_n`$ grows like $`(2/kd)^{|n|}`$ and $`b_n`$ decays like $`(ka/2)^{|n|}`$, so the raw system loses all accuracy for $`N\gtrsim20`$ in a close dimer. Rescaling to surface amplitudes $`\alpha_n=a_nJ_n(ka_j)`$ and $`\beta_n=b_nH_n(ka_j)`$ gives $`O(1)`$ diagonal factors $`c_nH_n/J_n`$ and translation blocks of size $`\sim(4a_ja_l/d^2)^{|n|}\le1`$. The rescaled system is well conditioned up to $`N=60`$, the largest order before $`H_{2N}`$ overflows. The multipole series of two cylinders converges like $`q^N`$ with the bipolar ratio $`q=(d/2-x_0)/(d/2+x_0)`$, $`x_0=\sqrt{d^2/4-a^2}`$. For $`a=20`$ nm and $`g=2`$ nm this gives $`q\approx0.57`$, and the gap field converges to $`10^{-6}`$ at $`N=60`$.

The cross sections follow from the far-field amplitude $`f(\theta)=\sum_je^{-ik\hat r\cdot\mathbf r_j}\sum_nb^j_n(-i)^ne^{in\theta}`$:
- $`C_\mathrm{sca}=\frac{2}{\pi k}\oint|f|^2d\theta`$;
- $`C_\mathrm{ext}=-\frac4k\,\mathrm{Re}\,f(\phi)`$ (optical theorem).

The absorption of each cylinder follows independently from its local power balance, $`C^j_\mathrm{abs}=-\frac4k\sum_n[\mathrm{Re}(\bar a^j_nb^j_n)+|b^j_n|^2]`$.

Tests (`tests/test_bench_multicylinder.py`):
- Graf's identity holds to $`10^{-12}`$.
- A single offset cylinder reproduces the series to $`10^{-10}`$.
- Lossless clusters satisfy $`C_\mathrm{ext}=C_\mathrm{sca}`$, and lossy ones satisfy $`\sum_jC^j_\mathrm{abs}=C_\mathrm{ext}-C_\mathrm{sca}`$ to $`10^{-9}`$.
- The solution is reciprocal, $`f(\theta;\phi)=f(\phi+\pi;\theta+\pi)`$.
- The large-separation limit is recovered.
- A mutated translation phase breaks the energy balance. Reciprocity alone does *not* catch it: the mirrored operator is still symmetric.

#### Dispersive scatterers in the scattered-field formulation (triangles)

The incident wave $`(\mathbf E_i,\mathbf H_i)`$ solves Maxwell's equations in the lossless host, $`\partial_t(\varepsilon_0\varepsilon_b\mathbf E_i)=\nabla\times\mathbf H_i`$. In a dispersive cell the total field obeys $`\partial_t\mathbf D=\nabla\times\mathbf H`$ with $`\mathbf D=\varepsilon_0\varepsilon_\infty\mathbf E+\mathbf P[\mathbf E]`$, and the poles are driven by the **total** field. Write $`\mathbf E=\mathbf E_s+\mathbf E_i`$, $`\mathbf H=\mathbf H_s+\mathbf H_i`$ and $`\mathbf D_s=\mathbf D-\varepsilon_0\varepsilon_b\mathbf E_i`$. Then

```math
\partial_t\mathbf D_s=\nabla\times\mathbf H_s,\qquad \mathbf D_s=\varepsilon_0\varepsilon_\infty\mathbf E_s+\varepsilon_0(\varepsilon_\infty-\varepsilon_b)\mathbf E_i+\mathbf P[\mathbf E_s+\mathbf E_i].
```

The equivalent current is therefore $`\mathbf J_\mathrm{eq}=\varepsilon_0(\varepsilon_\infty-\varepsilon_b)\partial_t\mathbf E_i+\partial_t\mathbf P[\mathbf E_s+\mathbf E_i]`$. The incident field polarises the metal, and that polarisation current radiates the scattered field.

**TM** ($`E_z`$ on nodes, tangential everywhere). The node update $`C_0(u'-u)+c\sum_p(p'-p)=\Delta t\,r`$ of the total field, with $`u=u_s+E_i`$, becomes the existing source $`i_n=(C_0-\varepsilon_0\varepsilon_bA_n)(E_i^{n+1}-E_i^n)/\Delta t`$. The only addition is that the ADEs are driven by $`u_s^n+E_i^n`$; Debye poles additionally use $`u'+u`$ at levels $`n+1`$ and $`n`$.

**TE** (in-plane $`E`$, crossing interfaces). Each dual-edge segment $`(e,T)`$ of a dispersive triangle carries the total normal field $`E_{e,T}`$. The flux $`d_e`$ of $`\mathbf D_s`$ gives the total normal displacement $`D_n/\varepsilon_0=d_e/(\varepsilon_0L_e)+\varepsilon_bE_{i,n}(m_{e,T})`$. The segment ADE is then the total-field one, and the curl sees only the scattered voltage $`v_e=\sum_Th_{e,T}(E_{e,T}-E_{i,n})`$. Here $`E_{i,n}=\mathbf E_i\cdot\mathbf n_e`$ at the segment midpoint, evaluated at level $`n`$ for the voltage and $`n+1`$ for the segment update.

The incident field at all targets comes from a tabulated pulse with linearly interpolated delays (`DelayTable`). Absorbed power is checked independently through $`P_\mathrm{abs}=\frac{\omega\varepsilon_0}{2}\int(-\mathrm{Im}\,\varepsilon)|\mathbf E|^2dA`$:
- TM uses the dispersive node areas.
- TE uses $`\sum h_{e,T}L_e|E_{e,T}|^2`$. For a uniform field this equals $`\int|\mathbf E|^2dA`$ on any triangle.

On the Rakić gold cylinder this power equals the exact $`C_\mathrm{abs}`$ within 3 % at $`h=a/5`$. Driving the poles with the scattered field only (the mutation) gives errors above 30 % (`tests/test_bench_dispersive_planewave.py`).

The radial CFS-PML of `UnstructuredFIT2D` now accepts dispersive interiors. Its explicit step routes the interior dispersive dofs through their ADE updates; the layer itself must stay non-dispersive.

#### Thin-wire dipole reference (Hallén's equation)

In the exp(+jωt) convention, $`E_z=(\partial_z^2+k^2)A_z/(j\omega\mu\varepsilon)`$, and the tangential field vanishes on the wire except across the feed. A uniform generator field $`-V/g`$ over $`|z|<g/2`$ gives

```math
\int_{-L/2}^{L/2}I(z')\frac{e^{-jkR}}{R}dz'=C\cos kz-j\frac{4\pi V}{\eta}\,G_g(z),\qquad R=\sqrt{(z-z')^2+a^2},
```

with $`G_g(z)=\sin k|z|\sin(kg/2)/(kg)`$ outside the gap and $`(1-\cos(kg/2)\cos kz)/(kg)`$ inside. As $`g\to0`$ this tends to the delta-gap $`\tfrac12\sin k|z|`$.

Discretization:
- piecewise-linear current with $`I=0`$ at the ends;
- matching at the interior nodes and one end;
- the $`1/R`$ part integrated analytically ($`\int T/R=\sqrt{u^2+a^2}+\dots\,\mathrm{asinh}(u/a)`$), the remainder by Gauss quadrature.

Checks (`tests/test_bench_thin_wire.py`):
- The radiated power of the computed current equals $`\mathrm{Re}(VI^*)/2`$ to $`2\times10^{-3}`$.
- The λ/2 impedance tends to the induced-EMF value $`73.1+j42.5`$ Ω as $`a\to0`$ (Balanis, *Antenna Theory*, sec. 4.6 and eqs. 8-60).
- The B4 resonance is stable to $`0.1`$ % for $`N=150`$–$`300`$.

#### Limits & Failure Modes

- **Reduced-kernel MoM.** It is ill-posed for segments shorter than the radius: the reactance oscillates, as seen at $`a=0.01\lambda`$ with $`N\ge100`$. Keep $`\Delta\gtrsim a`$, or use the exact kernel. Even at $`\Delta\approx1.5a`$ the reactance drifts by about 1 Ω over $`N=150`$–$`300`$; B4 reports this spread.
- **Delta-gap feed.** The input reactance does not converge, because the gap capacitance grows as $`\Delta\to0`$. Benchmark Z_in only with a finite gap, the same one in the reference and in the arm.
- **Power balance is blind to reactive errors.** It tests the radiating part of the solution only. A wrong reactive kernel term still conserves power, as the mutation test shows. Reactive errors are caught by the induced-EMF limit and N-convergence tests instead.
- **De-embedding needs symmetry.** Boundary-reflection de-embedding needs a diagonal S-matrix, i.e. a rotationally symmetric scatterer centred on the origin. For the dimer (B3), arms must absorb well; `boundary_reflection` reports the residual.
- **Weak lossless scatterers.** Q_ext − Q_sca is a small difference of nearly equal terms, set by the phase error of the outer mesh. Use Q_sca or the volume absorption to check them.
- **Metal–host averaging.** Subpixel averaging of a metal and its host produces mixed-cell permittivities that cross zero or have poles inside the band. Conformal Cartesian TE then converges non-monotonically: B2-Au-TE gives 2.3 %, 2.0 %, 2.9 % and 1.3 % Q_ext NRMS at h = 4, 2.9, 2 and 1.4 nm.
- **Legacy STL staircase on wires.** The legacy staircase marks every cell touched by the solid (any of its 8 nodes inside) and zeroes the cell's lower-corner edges. This thickens a wire by up to a cell, biased towards −x/−y; the B4 dipole then resonates 6.2 % low at h_t = a. Use conformal PEC (fixed in 8d58fec; B4 f_res within 0.05–0.13 % of the MoM/NEC reference for h_z = 1 mm) or edge-wise assignment (`conformal='edges'` in the B4 arm, as `wakis.templates`; −1.2 … −1.7 %).

### 🧱 Prism FIT: extruded triangle meshes (`PrismFIT3D`)

Planar devices are layered in $`z`$ (substrate, core, cladding, metal films) and have arbitrary shapes in the plane: waveguides, rings, metasurface pillars, patch antennas, printed circuits. The Cartesian grid staircases or sub-pixel-averages the curved in-plane boundaries, and a tetrahedral mesh resolves them but pays for the unstructured third direction. `wakis.unstructured.PrismFIT3D` takes the tensor product of a 2D triangle mesh with a 1D, possibly non-uniform, $`z`$ grid. It is exact-topology FIT, with a conforming in-plane geometry, a structured $`z`$ direction and diagonal material matrices. The idea of an unstructured planar grid times layers goes back to the planar generalized Yee algorithm of Gedney and Lansing for MMICs [Gedney & Lansing, 1995; Gedney, Lansing & Rascoe, 1996]. The generalized Yee algorithm uses a non-orthogonal dual with interpolation; here the dual is the orthogonal Voronoi one, as in [Hano & Itoh, 1996] and the Delaunay–Voronoi FIT of [Clemens & Weiland, 2001].

**Cell complex.** Let the triangle mesh have nodes $`n`$, edges $`e`$ and triangles $`t`$, with incidences $`\mathbf G_2`$ (edge–node) and $`\mathbf C_2`$ (triangle–edge), and let the levels be $`z_0<\dots<z_K`$. The primal objects and their fields are:

| primal object | field | dual object (Hodge) |
| --- | --- | --- |
| horizontal edge $`(e, l)`$ | $`e_h`$ [V] | 2D dual edge $`h_e`$ × $`\Delta z^*_l`$ |
| vertical edge $`(n, k+\tfrac12)`$ | $`e_v`$ [V] | 2D Voronoi cell $`A_n`$ × (layer) |
| triangle face $`(t, l)`$ | $`b_z`$ [Wb] | vertical segment $`\Delta z^*_l`$ |
| vertical quad $`(e, k+\tfrac12)`$ | $`b_q`$ [Wb] | 2D dual edge $`h_e`$ at mid-layer |
| prism $`(t, k+\tfrac12)`$ | material | — |

Here $`\Delta z^*_l`$ is the dual spacing at level $`l`$, the half-sum of the adjacent layers. The curl is a Kronecker assembly:

```math
\mathbf C = \begin{pmatrix} \mathbf C_2\otimes\mathbf I_L & 0\\ \mathbf I_{E}\otimes\mathbf S & \mathbf G_2\otimes\mathbf I_K\end{pmatrix},\qquad
\mathbf G = \begin{pmatrix} \mathbf G_2\otimes\mathbf I_L\\ \mathbf I_N\otimes(-\mathbf S)\end{pmatrix},
```

where $`\mathbf S`$ ($`K\times L`$) is the level difference, $`S_{k,k}=1`$ and $`S_{k,k+1}=-1`$, with wrap-around for periodic $`z`$. Then $`\mathbf C\mathbf G = 0`$ and $`\mathbf D\mathbf C = 0`$ hold exactly, because $`\mathbf C_2\mathbf G_2 = 0`$ and $`\mathbf S + (-\mathbf S) = 0`$. The time step never forms $`\mathbf C`$: it is two sparse products with $`K`$ right-hand sides ($`\mathbf C_2 e_h`$ and $`\mathbf G_2 e_v`$ on $`(n_\text{2D}\times K)`$ arrays) and two contiguous differences along $`z`$. The $`z`$ direction is as cheap as in a Cartesian code, and the sparse index overhead is amortized over the layers. On one core of a Cloud Batch n2 machine the step costs 7–12 ns per unknown (all edge and face dofs), the same range as `SolverFIT3D` counted the same way (6 dofs per cell: 5–11 ns); the gain of the prism layout is in unknowns, not in the cost per unknown.

**Hodge matrices.** The 2D Voronoi dual edge of $`e`$ is perpendicular to $`e`$, and the $`z`$ dual is perpendicular to the levels. Every dual edge is therefore parallel to its primal face normal and every dual face perpendicular to its primal edge, so the Hodge matrices are diagonal. Each prism holds one material and every interface is a union of primal faces. The capacitance of an edge sums $`\varepsilon`$ over the parts of its dual face in each prism (parallel averaging). This is exact for the tangential $`E`$ that a conforming edge carries, including edges on the surface of the rod and on the levels between layers. The reluctance of a face sums $`h/\mu`$ over the parts of its dual edge (series averaging), which is exact for the normal $`B`$:

```math
C_{e,l} = \frac{\varepsilon_0}{L_e}\sum_{t}\sum_{k\in\{l-1,l\}} \varepsilon_{t,k}\,h_{e,t}\,\frac{\Delta z_k}{2},\qquad
C_{n,k} = \frac{\varepsilon_0}{\Delta z_k}\sum_t \varepsilon_{t,k}A_{n,t},
```
```math
\nu_{t,l} = \frac{1}{A_t}\sum_{k\in\{l-1,l\}}\frac{\Delta z_k/2}{\mu_0\mu_{t,k}},\qquad
\nu_{e,k} = \frac{1}{L_e\,\Delta z_k}\sum_t\frac{h_{e,t}}{\mu_0\mu_{t,k}} .
```

**Nearly cocircular triangles.** A horizontal edge has a capacitance proportional to its 2D dual length, $`h_e = \tfrac{L_e}{2}(\cot\alpha_1+\cot\alpha_2)`$. A right angle opposite an edge makes $`h_e\to 0`$, and the in-plane curl then gives that edge a frequency $`\omega^2\sim L_e/(A_t h_e)\to\infty`$. This does not happen in the 2D TE solver, whose $`H_z`$ lives on the nodes and where a short dual edge only weakens a stiffness. On the ring/lattice meshes of `disk_mesh`, about 1.5 % of the edges have $`h_e/L_e<0.05`$; they cut the stable time step by 5–14× (prism $`c\,\Delta t/h = 0.04`$ instead of 0.36 on an ideal hexagonal lattice). Two remedies are combined:

1. ODT smoothing (`wakis.unstructured.smoothing.odt_smooth`, Chen & Xu 2004). Interface and boundary nodes stay fixed, and free nodes move to the area-weighted mean of their triangles' circumcentres, which drives the mesh towards equilateral triangles.
2. Merging (`PrismMesh(merge_tol=0.05)`, `PolygonComplex2D`). The two triangles of a non-interface edge with $`h_e\le`$ `merge_tol` $`L_e`$ become one polygonal cell (default `merge_tol = 0.05`). For $`h_e = 0`$ the quadrilateral is cocircular, its Voronoi dual node is unique, and the complex stays exactly orthogonal. For small $`h_e`$ the merge is an $`O(h_e/L_e)`$ perturbation of the dual. The cell–edge incidence of the polygon is the sum of the two triangle rows, so the removed edge cancels in the horizontal curl. A merged edge keeps its vertical quad: its horizontal voltage is replaced by the path sum through one of its two triangles (a "virtual voltage", so $`\mathbf C\mathbf G = 0`$ still holds), which keeps the node (TM) Laplacian exact.

On the rod-cavity mesh at $`h = a/10`$, merging with `merge_tol = 0.05` raises $`c\Delta t/h`$ from 0.04 to about 0.2 and does not degrade accuracy (0.68 % RMS of 20 resonances at $`h = a/10`$, 0.35 % at $`a/14`$). Negative quad reluctances are set to zero (no energy, still stable); only the horizontal-edge capacitance needs the `dual_floor` clamp.

**Boundaries and sources.**

- *$`z`$ ends:* PEC (tangential $`e_h=0`$ on the end levels), PMC (natural, half dual cells) or periodic.
- *Lateral boundary:* PEC, PMC or the first-order Silver–Müller ABC. The ABC is a conductance $`l_\text{surf}/(\eta L)`$ on the boundary edges: $`\Delta z^*`$ for horizontal edges, half the adjacent boundary edges for vertical ones.
- *Lateral absorber:* the matched lossy annulus of the 2D solver, $`\sigma_e/\varepsilon = \sigma_m/\mu = s(r)`$, Crank–Nicolson averaged.
- *z PML:* a Berenger split field. The $`z`$-derivative parts of $`e_h`$ and $`b_q`$ (the only fields with a $`\partial_z`$) decay at $`s(z)`$ in the PML layers. Because prism edges are either in-plane or vertical, the uniaxial stretching needs no tensor coupling. The matched condition holds in any medium, so slabs and waveguides may run into the PML.
- *Sources:* point dipoles on the prism Whitney functions (2D Whitney times linear in $`z`$; $`\lambda_n/\Delta z`$ for vertical edges) and distributed currents.
- *Lumped ports:* a Norton resistor block on vertical edges, semi-implicit and stable for any $`R`$.
- *Dispersive media:* the ADEs of `wakis.dispersive`, through the same local capacitive update as the triangle/tetrahedron solvers, with the vacuum capacitance of the dispersive part of each dual face.
- *Monitors and GPU:* running DFTs, energy, $`\mathbf D\mathbf b`$ and a shift-invert eigensolver with the gradient null space projected out. `use_gpu=True` runs the step with CuPy sparse products; it is lossless or lossy, with absorbers and PML, and has no dispersive media yet.

**Exactness checks.** The discrete energy $`W^n = \tfrac12 e^n\mathbf M_\varepsilon e^n + \tfrac12 b^{n-1/2}\mathbf M_\nu b^{n+1/2}`$ is constant to $`10^{-16}`$, and $`\mathbf D b = 0`$ to round-off. One periodic layer reproduces the eigenfrequencies of the 2D triangle TM solver to $`10^{-9}`$: $`e_v`$ is $`E_z`$ on the nodes and $`b_q`$ the in-plane flux of the edges. The in-plane horizontal edges with $`b_z`$ on the triangles form the *edge-based* 2D TE scheme. It is the dual of the solver's node-based TE ($`H_z`$ on nodes) and exact for the tangential $`E`$ at interfaces.

**Validation: dielectric rod in a PEC cavity.** A rod (radius $`b`$, $`\varepsilon`$) spanning a closed circular PEC cavity (radius $`a`$, height $`h`$) is the 3D analogue of the shared cylinder benchmark. The relation $`k^2 = k_t^2 + (p\pi/h)^2`$ holds only for homogeneous filling or for $`p = 0`$, where only TM modes exist. For $`p\ge1`$ the rod couples $`E_z`$ and $`H_z`$ into hybrid HE/EH modes. Their exact wavenumbers solve the continuity of $`E_\varphi`$ and $`H_\varphi`$ at $`r = b`$ with $`E_z(a) = E_\varphi(a) = 0`$:

```math
\Big(\frac{\beta n}{b}\Big)^2\Big(\frac1{k_1^2}-\frac1{k_2^2}\Big)^2
= k^2\Big(\frac{P}{k_1^2}-\frac{Q_H}{k_2^2}\Big)\Big(\frac{\varepsilon P}{k_1^2}-\frac{Q_E}{k_2^2}\Big),
```

with $`\beta = p\pi/h`$, $`k_1^2 = \varepsilon k^2-\beta^2`$ and $`k_2^2 = k^2-\beta^2`$. $`P`$ is the logarithmic derivative of $`J_n(k_1 r)`$ at $`b`$; $`Q_E`$ and $`Q_H`$ are those of the outer radial functions $`J_n(k_2r)Y_n(k_2a)-Y_n(k_2r)J_n(k_2a)`$ and $`\partial_a[\,\cdot\,]`$. This is `wakis.unstructured.analytic.rod_cavity_hybrid`, evaluated in a pole-free form that continues to modified Bessel functions for $`k_i^2<0`$. It reproduces the empty cavity to $`10^{-14}`$ and `rod_in_cavity` (TM) for $`p = 0`$. The naive $`k_t^2+\beta^2`$ list is off by more than 2 % RMS for $`\varepsilon = 4`$. With $`\varepsilon = 4`$, $`b = a/2`$ and $`h = a`$, the prism solver's 20 lowest modes converge at second order: 0.68 % RMS at $`h = a/10`$ and 0.35 % at $`a/14`$, observed order 1.88. Series-averaging the interface edges (the mutation test) is 1.7–1.9× worse.

**Limits & failure modes.**

- *Extrusion only.* Geometry must be $`z`$-invariant within each layer: vertical sidewalls. Sloped sidewalls, spheres and general 3D shapes need tetrahedra or the Cartesian conformal solver. Layer boundaries must be levels. A thin layer forces a thin $`\Delta z`$ everywhere in the plane, and $`\Delta t`$ shrinks with it, since the leapfrog time step depends on the smallest $`\Delta z`$ and the smallest in-plane dual edges.
- *2D mesh quality governs $`\Delta t`$; merging must stay small.* Without smoothing and merging, near-right angles collapse the time step. Merging is a local $`O(h_e/L_e)`$ change of the dual geometry: with `merge_tol = 0.15` the Si ring showcase merges whole bands of nearly square cells inside the strip and its resonances converge to values 0.4–0.7 % too high (a resolution-independent bias, found against the BOR reference); with 0.05 (default) the bias is below the discretization error. Interface edges are never merged.
- *First-order lateral absorber.* The matched isotropic annulus plus ABC is not a PML. It reflects several percent at low $`kr`$ (as in 2D), so open problems need a generous absorber or the closed-box/resonance formulation. Only the $`z`$ direction has a true (split-field) PML, and the split-field PML has the known weak instabilities of Berenger's formulation for long runs [Bécache & Joly, 2002].
- *Sources and probes on merged polygons* lose the removed edge's contribution: an error of order the merge tolerance at that point only.
- *No Bloch phase in $`z`$ yet* (periodic only at $`k_z = 0`$). No dispersive media on the GPU or inside the PML.

### Surface impedance boundary condition (SIBC)

```{note}
**Unavailable in v0.9.0:** the previous SIBC implementation and its scalar surface-mask helper have been removed. `use_sibc=True` raises `NotImplementedError`.
```

Use **resolved bulk conductivity** for lossy conductors, or **PEC** when the perfect-conductor approximation is appropriate. Bulk simulations must resolve the field penetration into the wall; no surface-impedance model is currently provided.

### 🚀 GPU and MPI Parallelization

Wakis supports heterogeneous architecture computing thanks to open-source packages like:
- **GPU acceleration** using [**CuPy**](https://cupy.dev/) and `cupyx.scipy.sparse`
- Drop-in replacement of NumPy/SciPy operations when `use_gpu=True`
- **MPI parallelization** using [**mpi4py**](https://mpi4py.readthedocs.io/)
- Efficient longitudinal domain decomposition with ghost-cell synchronization
- Equal $`z`$ slabs: the global $`z`$ node count must be divisible by the number of ranks (`Nz % size == 0`, uniform or explicit `z`), otherwise `GridFIT3D` raises a `ValueError`; it is never rounded, so an MPI run uses the same grid as the serial run
- Seamless integration with **multi-GPU** setups using both `cupy` and `mpi4py` memory passing protocols

```{note}
#### 👩‍💻 Developer Notes about Wakis
- Fully open-source and available on [GitHub](https://github.com/ImpedanCEI/wakis)
- Packaged on [PyPI](https://pypi.org/project/wakis/)
- Documented with `Sphinx` and hosted on `ReadTheDocs`: [https://wakis.readthedocs.io/](https://wakis.readthedocs.io/)
- Includes **CI/CD**, with end-to-end tests running nightly on GitHub actions, tagged **versioned releases**, and numerous **ready-to-run examples** in both Python scripts and notebooks, inluding a dedicated [playground](https://github.com/ImpedanCEI/CEI-logo) repository.
```

### 🎯 Adjoint method and inverse design

Inverse design optimizes many parameters, here the permittivity of every edge of a design region, to maximize an objective $`F`$ of the simulated fields [Molesky et al., 2018]. In photonics, computational inverse design and adjoint shape optimization applied to electromagnetic design were pioneered by Owen D. Miller's group at Yale ([millergroup.yale.edu](https://millergroup.yale.edu)) and collaborators [Miller, 2012; Lalau-Keraly et al., 2013], who extended the framework to high-NA achromatic metalenses [Chung & Miller, 2020], community validation benchmarks for photonics inverse design [Chen et al., 2024], and fundamental computational bounds on light–matter interactions via local conservation laws and sparse quadratically constrained quadratic programs (QCQPs) [Kuang & Miller, 2020; Gertler et al., 2025]. Finite differences would need one simulation per parameter; the adjoint method gives the full gradient $`dF/d\boldsymbol\rho`$ from one forward and one adjoint (backward-in-time) simulation [Giles & Pierce, 2000]. As in automatic-differentiation frameworks for Maxwell solvers [Hughes et al., 2019], the solver gradient is exposed as a vector-Jacobian product that composes with automatically differentiated parametrizations and objectives. Wakis differentiates the *discrete* time stepping itself (discretize-then-differentiate), so the gradient is exact for the simulated fields up to rounding, not an approximation of the continuous gradient. This is a Wakis implementation of the standard discrete adjoint of a linear explicit time integrator.

**Forward step.** With the state $`\mathbf x^n = (\widehat{\mathbf h}^{n-1/2}, \widehat{\mathbf e}^{n})`$, $`\mathbf A`$ = `tDsiDmuiDaC`, $`\mathbf B = \mathbf D_\varepsilon \mathbf K`$ = `itDaiDepsDstC` ($`\mathbf D_\varepsilon = \mathrm{diag}(\varepsilon^{-1})`$ = `ieps`) and $`\mathbf S = \mathrm{diag}(\Delta t\,\sigma\varepsilon^{-1})`$ for ohmic loss, the leapfrog step of Section *Time-Stepping Routine* is

```math
\mathbf h' = \mathbf h - \Delta t\,\mathbf A\,\mathbf e, \qquad
\mathbf e' = (\mathbf 1 - \mathbf S)\,\mathbf e + \Delta t\,\mathbf B\,\mathbf h' - \Delta t\,\mathbf D_\varepsilon \mathbf j_s ,
```

i.e. $`\mathbf x^{n+1} = \mathbf U \mathbf x^n + \mathbf b^n`$ with $`\mathbf U`$ independent of time and of the sources.

**Adjoint step.** For the Lagrangian $`F - \sum_n \boldsymbol\lambda^{n+1}\cdot(\mathbf x^{n+1} - \mathbf U\mathbf x^n - \mathbf b^n)`$, stationarity with respect to $`\mathbf x^n`$ gives $`\boldsymbol\lambda^n = \mathbf U^T \boldsymbol\lambda^{n+1} + \partial F/\partial \mathbf x^n`$, run backwards from $`\boldsymbol\lambda^{N_t} = \partial F/\partial \mathbf x^{N_t}`$. Transposing the two half steps in reverse order:

```math
\boldsymbol\lambda_h = \boldsymbol\lambda_h' + \Delta t\,\mathbf B^T \boldsymbol\lambda_e', \qquad
\boldsymbol\lambda_e = (\mathbf 1 - \mathbf S)\,\boldsymbol\lambda_e' - \Delta t\,\mathbf A^T \boldsymbol\lambda_h .
```

The objective sensitivities are added to $`\boldsymbol\lambda'`$ *before* the transposed step that consumes them: those of $`\mathbf e`$ sampled at $`(n+1)\Delta t`$ and of $`\mathbf h`$ sampled at $`(n+\tfrac12)\Delta t`$ belong to the state after step $`n`$.

**Parameter gradient.** $`\varepsilon^{-1}`$ enters a step only as a factor of the electric increment, $`\mathbf q^n = \mathbf e^{n+1} - \mathbf e^n = \Delta t\,\mathbf D_\varepsilon(\mathbf K \mathbf h' - \mathbf j_s - \sigma \mathbf e^n)`$ (also with CPML, where the auxiliary terms are inside the same bracket). Hence, for each design edge $`i`$,

```math
\frac{dF}{d\varepsilon^{-1}_i} = \operatorname{Re}\sum_{n=0}^{N_t-1} \overline{\lambda_{e^*,i}^{n+1}}\, \frac{q_i^n}{\varepsilon^{-1}_i},
```

where $`\boldsymbol\lambda_{e^*}`$ is the adjoint of the electric field produced by the solver step itself, before the lumped and dispersive corrections below (it equals $`\boldsymbol\lambda_e^{n+1}`$ on edges without such corrections, which is always the case on design edges). The conjugate and real part are only active for complex fields. The forward run stores $`q^n_i/\varepsilon^{-1}_i`$ on the design edges only ($`N_t \times N_\text{design}`$ values, optionally in float32), which avoids storing or recomputing the whole field history.

**Monitor objectives.** Every frequency-domain output is a running DFT of a fixed sparse linear functional of the state after each step,

```math
X_m(f) = \sum_{n=0}^{N_t-1} w_n(f)\, (\mathbf W \mathbf x^{n+1})_m, \qquad w_n(f) = \Delta t\, e^{-2\pi i f (n\Delta t + \tau)},
```

with $`\tau = \Delta t`$ for $`\mathbf e`$ and $`\Delta t/2`$ for $`\mathbf h`$. `AdjointSimulation.forward` returns these accumulators ("raw outputs") and the adjoint run adds $`\mathbf W^H\big(\sum_f \overline{w_n(f)}\, G_m(f)\big)`$ to $`\boldsymbol\lambda^{n+1}`$, where $`G = \partial F/\partial\operatorname{Re}X + i\,\partial F/\partial\operatorname{Im}X`$ (the real part for real fields: $`\partial F/\partial x^n = \operatorname{Re}(w_n \bar G)`$). The sampling matrices $`\mathbf W`$ are: a selection of samples (`DFTMonitor`, the tangential E of `FluxMonitor`, `Near2FarMonitor` and `ModeMonitor`); the average $`\tfrac12(\mathbf h_\text{above} + \mathbf h_\text{below})`$ of the two H planes around the surface (their H accumulators); for a lumped element, the row $`-\tfrac12 g_e`$ of the voltage $`\bar V^{n+1/2} = -\sum_e g_e (E_e^n + E_e^{n+1})/2`$ sampled at $`\tau = \Delta t/2`$, where the $`E^n`$ half is a functional of the state after step $`n-1`$ ($`\tau = 3\Delta t/2`$, not sampled after the last step, $`E^0 = 0`$), and the row $`-(A/\ell)\, g_e`$ of the inductor current $`I_L`$ on the state $`J_L^{n+1/2}`$. Flux $`\Phi = \sum \operatorname{Re}(E\bar H)\,w`$, mode amplitudes $`a_\pm = \tfrac14\sum(E\times\bar{\mathbf h} \pm \bar{\mathbf e}\times H)\cdot\hat a\,\Delta A`$, the far field (linear in the surface currents $`-wH`$, $`-wE`$) and the port current $`I = I_s - V/Z_0`$ (or $`V/R + I_L + 2\pi i f C V`$ for an element) are explicit functions of the raw outputs, written in JAX (`flux`, `mode_amplitudes`, `farfield`, `power_waves`), so automatic differentiation provides $`G`$ for objectives such as mode transmission, directivity or $`|S_{21}|^2`$. JAX's cotangent of a complex output is $`\bar G`$, which the JAX binding conjugates. Mode profiles are not differentiated (port planes must lie outside the design).

**CPML.** The convolutional variables $`\psi`$ are part of the state. Each curl term of `_one_step_cpml` has the form $`H_T \leftarrow H_T - \Delta t\,\mu_T^{-1} s\,(D E_S + \psi')`$ with $`\psi' = b\,\psi + c\,(D E_S)|_\text{face}`$ (and analogously for $`E`$ with $`\varepsilon^{-1}`$ and the dual operators). With $`\kappa = -\Delta t\,\mu^{-1}\boldsymbol\lambda_h`$, the transposed term is

```math
\tilde\mu = \mu_\psi' + s\,\kappa_T|_\text{face}, \qquad
\mu_\psi = b\,\tilde\mu, \qquad
\boldsymbol\lambda_{e,S} \mathrel{+}= D^T\!\left(s\,\kappa_T + c\,\tilde\mu|^\text{scatter}_\text{face}\right),
```

applied to the electric half step first (using $`\nu = \Delta t\,\varepsilon^{-1}\boldsymbol\lambda_e'`$) and then to the magnetic one.

**Complex (Bloch) fields.** With complex states the step is complex-linear, $`\mathbf x' = \mathbf U\mathbf x`$ with $`\mathbf U`$ built from the Bloch curls $`\mathbf C`$ and $`\mathbf C^H`$ and real diagonal metrics. A real objective is a function of the real pair $`(\operatorname{Re}\mathbf x, \operatorname{Im}\mathbf x)`$; with the multiplier $`\boldsymbol\lambda = \partial F/\partial\operatorname{Re}\mathbf x + i\,\partial F/\partial\operatorname{Im}\mathbf x`$, the real transpose of the pair map is the Hermitian transpose, $`\boldsymbol\lambda^n = \mathbf U^H\boldsymbol\lambda^{n+1}`$: every sparse operator is replaced by its conjugate transpose (`A.conj().T`), the real coefficients ($`\varepsilon^{-1}`$, $`\sigma`$, CPML $`b`$, $`c`$, lumped and ADE coefficients) are unchanged, and the dot-product identity holds for the complex inner product $`\langle\mathbf a,\mathbf b\rangle = \sum\bar a_k b_k`$. Since $`\varepsilon^{-1}`$ is real, $`dF/d\varepsilon^{-1} = \operatorname{Re}\sum_n \bar\lambda\, q/\varepsilon^{-1}`$ (above). Positive and negative frequencies are independent outputs.

**Impressed currents.** $`\mathbf j_s`$, the magnetic current $`\mathbf m`$ ($`\mathbf h' = \mathbf h - \Delta t\,\mathbf A\mathbf e - \Delta t\,\mathbf D_\mu\mathbf m`$) and the J/M sheets of `ModeSource` are in $`\mathbf b^n`$: they do not depend on the state and drop out of $`\mathbf U^H`$. Nothing design-dependent enters them as long as the mode-source plane lies outside the design region (the mode profile is solved once from the permittivity of that plane).

**Lumped elements.** Each element modifies its edges $`e`$ after the solver step (Section *Lumped elements*): $`J_L' = J_L + \Delta t\,\Gamma E_e`$ enters $`\mathbf j`$ before the step, $`E^*_e`$ is the solver result and $`E'_e = a E_e + b (E^*_e - E_e)`$. The inductor current $`J_L`$ is part of the state. Transposing in reverse order, with $`\lambda'`$ the multipliers after the step:

```math
\lambda_{e^*,e} = b\,\lambda'_{E,e}, \qquad
\lambda_{J_L} = \lambda'_{J_L} - \Delta t\,\varepsilon^{-1}_e\,\lambda_{e^*,e}, \qquad
\lambda_{E,e} \mathrel{+}= (a-b)\,\lambda'_{E,e} + \Delta t\,\Gamma\,\lambda_{J_L},
```

where the solver-step transpose is applied to $`(\lambda'_H, \lambda_{e^*})`$; the second relation is the transpose of the $`-\Delta t\,\varepsilon^{-1}\mathbf j`$ term. The port source current is in $`\mathbf b^n`$. `AdjointSimulation` runs the forward loop of `emsolve` (`update`, `one_step`, `post_step`, monitors).

**Dispersive media.** On the edges of a dispersive group (Section *Dispersive materials*) the correction is $`\mathrm{acc} = (E^*_e - E_n)\varepsilon_s + a_1 E_n - w\sum_L(p'_L - p_L) - w\sum_D(\kappa-1)p_D`$, $`p'_L = \alpha p_L + \xi p_{L,\text{old}} + \zeta E_n`$, $`p'_{L,\text{old}} = p_L`$, $`E'_e = \mathrm{acc}/d`$, $`p'_D = \kappa p_D + \beta(E'_e + E_n)`$, with $`E_n = E^n_e`$ and the polarizations in the state. The transpose is

```math
\begin{aligned}
\lambda_\text{acc} &= \Big(\lambda'_{E,e} + \sum_D \beta\lambda'_{p_D}\Big)/d, \qquad \lambda_{e^*,e} = \varepsilon_s\,\lambda_\text{acc},\\
\lambda_{p_D} &= \kappa\lambda'_{p_D} - w(\kappa-1)\lambda_\text{acc}, \qquad \tilde\lambda_L = \lambda'_{p_L} - w\lambda_\text{acc},\\
\lambda_{p_L} &= \alpha\tilde\lambda_L + \lambda'_{p_{L,\text{old}}} + w\lambda_\text{acc}, \qquad \lambda_{p_{L,\text{old}}} = \xi\tilde\lambda_L,\\
\lambda_{E,e} &\mathrel{+}= (a_1 - \varepsilon_s)\lambda_\text{acc} + \sum_D\beta\lambda'_{p_D} + \sum_L\zeta\tilde\lambda_L .
\end{aligned}
```

**Dispersive design.** `MaterialGrid(..., material=disp)` makes the fill fraction $`w = \mathbf P\rho`$ of a dispersive material over the background $`\varepsilon_\text{min}`$ the design variable (as a partially filled edge of `add_dispersive_material`): $`\varepsilon_e = (1-w)\varepsilon_\text{min} + w\varepsilon_\infty`$, $`a_1 = \varepsilon_e - w s`$, $`d = \varepsilon_e + w s`$ with $`s = \sigma\Delta t/(2\varepsilon_0) + \sum_D\beta`$, and the pole terms scale with $`w`$. $`w`$ enters only the correction, so

```math
\frac{dF}{dw_i} = \operatorname{Re}\sum_n \overline{\lambda_{\text{acc},i}^{n+1}}\Big[(\Delta\varepsilon - s)E^n_i - \sum_L (p'_L - p'_{L,\text{old}})_i - \sum_D(\kappa-1)p_{D,i}^n - (\Delta\varepsilon + s)E^{n+1}_i\Big],
```

$`\Delta\varepsilon = \varepsilon_\infty - \varepsilon_\text{min}`$ (derivative of acc minus $`E' \partial d/\partial w`$); the bracket is stored per step on the design edges, and $`dF/d\rho = \mathbf P^T dF/dw`$. Stability is checked for the pure material; intermediate $`w`$ mixes two stable media, which is stable in all tested cases but not proven.

**Design parametrization.** `MaterialGrid` maps a density $`\rho \in [0,1]`$ on a regular design grid to $`\varepsilon_r = \varepsilon_\text{min} + (\varepsilon_\text{max}-\varepsilon_\text{min})\,\mathbf P\rho`$ on the design edges, with $`\mathbf P`$ the sparse trilinear interpolation matrix, so

```math
\frac{dF}{d\rho} = (\varepsilon_\text{max}-\varepsilon_\text{min})\,\mathbf P^T\!\left[\frac{dF}{d\varepsilon^{-1}} \cdot \left(-\frac{1}{\varepsilon_0\varepsilon_r^2}\right)\right].
```

Filtering and projection are written in JAX: `conic_filter` [Bourdin, 2001], `gaussian_filter` and `tanh_projection` [Wang et al., 2011], so that jax.grad composes them with the simulation (`jax_simulation`, a `jax.custom_vjp` around the NumPy solver).

**GPU and MPI.** The adjoint runs on the backend of the forward solver. With `use_gpu=True` the adjoint variables, the transposed operators $`\mathbf A^H`$, $`\mathbf B^H`$ (CuPy CSR matrices), the CPML, lumped and dispersive coefficients, the monitor adjoint sources and the stored increments $`q^n/\varepsilon^{-1}`$ all stay on the GPU, in float64 like the forward run, so the GPU gradient is as exact as the CPU one. When $`N_t N_\text{design}`$ stored values would exceed half of the free GPU memory, they are kept in host memory instead (one row copied per step; `store_on_host` forces either choice), and `store_dtype=np.float32` halves them.

With MPI, each of the $`P`$ ranks holds a slab of $`z`$-planes plus one ghost plane on each interior side, and the forward step is, on the stacked local arrays,

```math
\mathbf x' = \mathbf R\,\mathbf X_E\,\mathbf L_E\,\mathbf X_H\,\mathbf L_H\,\mathbf Q\,\mathbf x ,
```

where $`\mathbf Q`$ copies each owned plane into the ghost plane of the neighbouring rank, $`\mathbf L_H`$ and $`\mathbf L_E`$ are the local half steps (they read the ghost planes), $`\mathbf X_H`$ and $`\mathbf X_E`$ are the ghost exchanges of `SolverFIT3D._mpi_communicate` (the ghost values computed locally are discarded and replaced by the owner's values) and $`\mathbf R`$ keeps the owned planes. The output is ghost-consistent, so this is the exact global step $`\mathbf U`$, and

```math
\mathbf U^T = \mathbf Q^T\,\mathbf L_H^T\,\mathbf X_H^T\,\mathbf L_E^T\,\mathbf X_E^T\,\mathbf R^T .
```

$`\mathbf R^T`$ extends by zeros, $`\mathbf L^T`$ are the local transposed half steps above, and $`\mathbf Q^T`$ and $`\mathbf X^T`$ are both the reverse exchange: the adjoint held on each ghost plane is sent to the rank that owns the plane, added there and zeroed. The transposed step therefore performs, in reverse order of the forward exchanges, a reverse exchange of $`\boldsymbol\lambda_h`$ after $`\mathbf B^H`$ ($`\mathbf X_H^T`$) and of $`\boldsymbol\lambda_e`$ after $`\mathbf A^H`$ ($`\mathbf Q^T`$); a reverse exchange of the incoming $`\boldsymbol\lambda`$ also moves to their owners the adjoint sources of monitor samples read on ghost planes (e.g. the H average of a flux plane on a subdomain interface). Each rank stores the increments of the design edges it owns, so $`dF/d\rho = \sum_r \mathbf P_r^T (\cdot)`$ is summed over the ranks, and the monitor outputs of all ranks are concatenated along their sample axis (in rank order, i.e. along $`z`$ for a `DFTMonitor`) so that every rank evaluates the same objective. This is the standard transposition of a halo exchange in a distributed linear operator, written out for the Wakis update order.

**Fused GPU kernels.** On a solver built with `fused=True` (`wakis/gpu_fused.py`, see `docs/performance.md`) the forward step evaluates, per edge $`i`$ of component $`T`$, the two derivative terms $`p_a = (\mathbf D_a \mathbf e_{S_a})_i`$ and $`p_b = (\mathbf D_b \mathbf e_{S_b})_i`$ from one merged sparse row, updates the $`\psi`$ entries owned by that edge and the field. The transposed step uses the same split: for the electric half step, with $`\nu = \Delta t\,\varepsilon^{-1}\boldsymbol\lambda_e`$,

```math
\tilde\mu_a = \mu_{\psi_a}' + \nu_i,\quad \tilde\mu_b = \mu_{\psi_b}' - \nu_i,\qquad
\beta_{a,i} = \nu_i + c_a\tilde\mu_a,\quad \beta_{b,i} = -\nu_i + c_b\tilde\mu_b,\qquad
\mu_{\psi} = b\,\tilde\mu,
```

then $`\boldsymbol\lambda_h \leftarrow \boldsymbol\lambda_h' + [\mathbf D_a^H\;\mathbf D_b^H]\,[\boldsymbol\beta_a;\boldsymbol\beta_b]`$ with the stored transpose of the merged rows (and the same for the magnetic half step with $`\kappa = -\Delta t\,\mu^{-1}\boldsymbol\lambda_h`$ and the loss factor on $`\boldsymbol\lambda_e`$). This is algebraically the transposed step above (only the order of floating-point additions differs), so the fused adjoint is exact to rounding: the dot-product test gives $`<10^{-12}`$ relative on PEC, lossy, periodic, CPML, mixed, Bloch, tensor-averaged and dispersive solvers, and fails for a $`10^{-3}`$ change of one transposed entry (`tests/test_049_gpu_fused.py`).

**Validation** (`tests/test_020_adjoint.py`): the dot-product identity $`\langle \mathbf U\mathbf x, \mathbf y\rangle = \langle \mathbf x, \mathbf U^T\mathbf y\rangle`$ holds to $`\sim 10^{-17}`$ relative to $`\sum|U x||y|`$ for PEC, periodic, lossy and CPML steps; adjoint gradients match central finite differences to $`10^{-8}`$–$`10^{-10}`$ with $`h=10^{-4}`$, and the difference scales as $`h^2`$, i.e. it is the finite-difference truncation error. `tests/test_026_adjoint_features.py` repeats the dot-product test against the real time loop (element `update`, `one_step`, `post_step`), including the auxiliary states, for magnetic currents, lumped R/L/C elements and ports (PEC and CPML), Lorentz + Drude + Debye media with conductivity (PEC and CPML) and complex Bloch fields (PEC and CPML): $`\le 1.4\times10^{-16}`$ relative. Finite-difference checks ($`h = 10^{-4}`$) of jax.grad through flux, far-field intensity, mode amplitudes ($`a_+`$, $`a_-`$, with a `ModeSource`), DFT fields with a magnetic source, $`|S_{21}|^2`$ plus a lumped RLC current, a dispersive medium beside the design, a dispersive design material and Bloch fields (including $`-f_0`$) agree to $`10^{-10}`$–$`2\times10^{-8}`$ relative. Both files pass unchanged with `--gpu` (L4 GPU, same float64 tolerances). `tests/test_032_mpi_adjoint.py` (run under `mpiexec -n 2`, 4 and 8) checks the distributed transposed step with the global inner product ($`\le 10^{-17}`$ relative, PEC with loss and periodic $`x`$, $`y`$) and an `AdjointSimulation` whose design region, DFT line and flux planes cross the subdomain interfaces: outputs, objective and gradient equal the serial run to $`\le 5\times10^{-15}`$ relative and a central finite difference to $`1.3\times10^{-10}`$. Without the reverse exchanges the same tests fail by $`1.5\times10^{-3}`$ (dot product) and 35% (gradient).

**Limitations.** The adjoint supports CPU and GPU runs with PEC/PMC/periodic/Bloch/CPML boundaries, ohmic loss, dispersive media, lumped elements and ports, and electric, magnetic and mode sources. With MPI it supports the standard step (tested with PEC and periodic $`x`$, $`y`$ boundaries and ohmic loss) with `DFTMonitor` and `FluxMonitor` objectives; CPML, lumped elements, dispersive media, `ModeMonitor`, `Near2FarMonitor` and `LumpedReadout` raise `NotImplementedError` under MPI. ABC (Mur), PML, TFSF injection and SIBC raise `NotImplementedError`, as do `J` components of `DFTMonitor`, lumped elements sharing edges with each other or with dispersive media, and design regions overlapping lumped elements or (other) dispersive media. Only isotropic $`\varepsilon`$ (or the fill fraction of one dispersive material) is designed; mode profiles and $`\Delta t`$ must not depend on the design.

#### Memory ladder: checkpointing and time reversal

The gradient needs one design-edge *row* per step during the backward sweep: $`q^n/\varepsilon^{-1}`$ (or the ADE sensitivity, or the sub-capacitor terms of a dispersive tensor design), in decreasing $`n`$. Storing them costs $`N_t N_\text{design}`$ values. The ceviche WDM challenge at $`r=1`$ needs 92.7 GB in float32 (56 587 steps × 409 600 design edges). A 3D lens is in the same range. `AdjointSimulation(memory=...)` (module `wakis.inverse.memory`) offers four ways to obtain the rows. Only the first three are exact.

| `memory` | Rows obtained by | Memory | Extra forward steps | Exact? |
|---|---|---|---|---|
| `'store'` (default) | stored in the forward run | $`N_t N_d`$ | 0 | yes |
| `'checkpoint'` | replay from binomial snapshots | $`s\,S + (b+1) N_d`$ | $`\le b\,t(\lceil N_t/b\rceil - 1, s)`$ | yes, bitwise |
| `'reverse'` | reversed leapfrog from the final state | $`N_t \times`$ (interface layers + source supports) $`+\,3S`$ | 0 | yes; round-off 1e-15 |
| `'nyquist'` | every $`d`$-th row, Lanczos-sinc interpolation | $`N_t N_d/d`$ | 0 | **no** (approximate, opt-in) |

Here $`S`$ is the size of one snapshot, $`s`$ the number of snapshot slots and $`b`$ the block length. `'auto'` stores the rows when they fit in `memory_budget_gb`; otherwise it picks `'checkpoint'` with the $`(s, b)`$ that `plan_checkpoints` finds for the budget.

**Checkpointing.** Step $`n`$ is a deterministic function of the state $`\mathbf x^n`$. That state includes the fields, the CPML $`\psi`$, the conduction current bookkeeping $`J`$/$`J_\text{old}`$, the ADE polarizations, the sub-capacitor network, the lumped-element currents and recorded signals, and the internal state of each source: incremental $`J_\text{old}`$, the TF/SF incident line, and the mode-source terms. `SolverState` copies all of it. Replaying step $`n`$ from a restored $`\mathbf x^n`$ therefore performs the same floating-point operations in the same order and gives the same row bit for bit. The steps are grouped into blocks of $`b`$ steps. The rows of one block are recorded during replay and consumed in reverse order. The blocks are reversed by the binomial schedule of Griewank & Walther's `revolve` [Griewank & Walther, 2000]: with $`s`$ slots (counting the one that holds the start state), $`l`$ blocks are reversed with

```math
t(l,s) = r\,l - \binom{s+r}{s+1} + l,\qquad r = \min\{r : \tbinom{s+r}{s} \ge l\}
```

forward block evaluations. This is revolve's `numforw` count plus the $`l`$ recording passes. The first advance is $`\binom{s+r-2}{s}`$, clipped to the feasible range $`[\,l-\binom{s-1+r}{s-1},\ \binom{s+r-1}{s}\,]`$. This rule and the closed form equal a brute-force dynamic-programming optimum for all $`l<120`$, $`s\le 6`$ (`tests/test_045`). A halving rule fails the same check. Step 0 initializes the sources (mode solves, TF/SF line), so its row is kept and the snapshots start at $`\mathbf x^1`$; that first snapshot is persistent, so `vjp` can run several times per forward. The forward run lays down the first descent of the schedule and records the last block, which the backward sweep needs first. Rows are kept in the solver's precision, so the gradient equals `'store'` with `store_dtype=float64` bitwise.

**Time reversal.** Without loss, dispersion, lumped elements or tensor averaging, the step on the interior edges $`I`$ (those not in a CPML slab) is exactly invertible:

```math
\mathbf e^n_I = \mathbf e^{n+1}_I - \Delta t\,(\mathbf B\,\mathbf h^{n+1/2} - \varepsilon^{-1}\mathbf j^n)_I,\qquad
\mathbf h^{n-1/2}_I = \mathbf h^{n+1/2}_I + \Delta t\,(\mathbf A\,\mathbf e^n + \mu^{-1}\mathbf m^n)_I - \mathbf h_c^n|_I ,
```

where $`\mathbf h_c`$ is the H correction that a `TFSFSource` adds before the step. The CPML is dissipative and cannot be reversed. The rows of $`\mathbf B`$ on $`I`$ read $`\mathbf h`$ on $`I`$ and on the layer $`G_H`$ just outside it; $`\mathbf A`$ reads $`\mathbf e`$ on $`I\cup G_E`$. Each forward step therefore records $`\mathbf h^{n+1/2}[G_H]`$, $`\mathbf e^n[G_E]`$ and the impressed $`\mathbf j^n`$, $`\mathbf m^n`$, $`\mathbf h_c^n`$ on their supports. These are surfaces, not volumes. FDTDX [Mahlau et al., 2024/2026] records the same kind of data: the field values at the boundary between the PML and the inner volume. The idea was first demonstrated by Tang et al. (2023). TorchFDTD (arXiv 2609.30039 v1) offers both checkpoint replay and reversal for lossless problems. The backward sweep starts from the final state and steps each row out as $`(\mathbf e^{n+1}-\mathbf e^n)_d/\varepsilon^{-1}_d`$. No forward step is recomputed: each adjoint step is paired with one reversed step, which costs about as much as a forward step. If the problem has loss, dispersion, lumped elements, tensor averaging, an unknown source type or MPI, `'reverse'` warns and falls back to `'checkpoint'`.

**Approximate storage.** `'nyquist'` (needs `decimation`) keeps every $`d`$-th row and interpolates the rest with a 6-lobe Lanczos-windowed sinc. Park, Miller & Chung (arXiv 2607.08159) store forward fields at Nyquist intervals for band-limited objectives and report more than 100× storage reduction. Lossy compression with error control is the corresponding approach in full-waveform inversion [Kukreja et al., 2022]: ZFP up to about 100× with minor effect on convergence. Neither is exact, so neither is a default, and claim C5 does not cover them.

**Validation** (`tests/test_045_adjoint_memory.py`; CPU on an n2/g2 VM and GPU on an L4):
- Checkpointing with three settings ($`s=3`$; $`s=2, b=11`$; $`s=5, b=1`$) and a repeated `vjp`, over 14 physics cases: CPML, PEC with loss, flux, near-to-far, mode source/monitor, magnetic current, lumped RLC and ports, dispersive medium, dispersive design, Bloch, tensor smoothing (PEC and CPML), dispersive tensor network, and TF/SF. Every replayed row equals the forward row bitwise (`verify_replay`), and the gradient equals `'store'` bitwise. The exception is the ModeSource case, whose forward run is not reproducible between runs because ARPACK starts from a random vector; there the gradient agrees to $`<10^{-12}`$ and the observed run-to-run spread is 2e-17.
- Time reversal agrees with `'store'` to $`3\times10^{-16}`$ to $`2\times10^{-15}`$ relative (max over the design) on the lossless cases. These are CPML, flux, near-to-far, mode, magnetic current, Bloch and TF/SF.
- Mutation checks:
  - Scaling one recorded H or E interface-layer step by 1.5 changes the gradient by $`7\times10^{-3}`$, and one source-current step by $`3\times10^{-5}`$.
  - Leaving the CPML $`\psi`$ or the source state out of the snapshot makes replayed rows differ.
  - Halving splits are measurably suboptimal.
- Measured memory (tracemalloc, forward + `vjp`, 2D CPML, $`N_t=1200`$): checkpointing saves 6.77 MB, against the 6.80 MB predicted from `memory_stats`; on the L4 the CuPy pool hook measures 6.74 MB. In the ceviche-bend-sized study, the measured peak is the prediction plus a constant 0.10 GB of solver arrays (`studies/adjoint-memory`). There, checkpointing cuts the gradient memory 12–60× for 1.5–1.9× the wall time, and `reverse` costs 1.22×. All suites pass on CPU and GPU: 40 tests, plus 47 adjoint regression tests on the GPU.

**Round-off of the reversed leapfrog.** The gradient error relative to `'store'` stays at $`(0.3`$–$`5)\times10^{-15}`$ from $`N_t=250`$ to $`64\,000`$, both in the open CPML domain and in a closed lossless PEC cavity (`studies/adjoint-memory/roundoff.png`). That is below the random-walk estimate $`\epsilon\sqrt{N_t}`$. The reversed map is the inverse of a neutrally stable (unit-modulus) map, so local rounding errors are neither amplified nor damped, and they enter the gradient through a DFT-weighted sum.

**Limits & Failure Modes.**
- Checkpointing is bitwise only if the forward step is deterministic. Mode solves with random starts (ARPACK) or non-deterministic GPU reductions (atomics in CuPy sparse kernels, if any) make the forward itself irreproducible at the 1e-17 level; replay is then exact relative to *its own* run. State added to the solver or to a new source class must be visible to `SolverState`: array, container and scalar attributes of sources are captured generically, solver attributes by name. The `verify_replay` test detects omissions.
- Time reversal is exact only for a lossless interior. Any $`\sigma>0`$ (including a lossy background), dispersive media, lumped elements, tensor averaging, PEC/CPML design overlap or MPI falls back. The records grow as $`N_t \times`$ surface area. For a 3D lens with a TF/SF box, the TF/SF face currents dominate (26 GB at $`N_t=4000`$ in the projection), so checkpointing is the better rung there. Recomputing the design-independent source terms by a source-only replay instead of recording them would remove that term (not implemented).
- The reversal is tested in float64 only. In float32 the round-off floor rises to about 1e-7 and its growth with $`N_t`$ is untested.
- `'nyquist'` aliases when the decimation is too coarse: with $`d=40`$ on the test case the gradient error exceeds 1e-2. It also has edge effects at the start and end of the run. Use it only as a labelled approximation.
- `plan_checkpoints` minimizes recomputed steps, not wall time. Restoring a snapshot from host memory, or holding snapshots on the GPU, is not costed.

References:
- M. B. Giles and N. A. Pierce, "An introduction to the adjoint approach to design", *Flow, Turbulence and Combustion* **65**, 393–415 (2000).
- O. D. Miller, "Photonic Design: From Fundamental Solar Cell Physics to Computational Inverse Design", PhD thesis, UC Berkeley (2012), [arXiv:1308.0212](https://arxiv.org/abs/1308.0212).
- C. M. Lalau-Keraly, S. Bhargava, O. D. Miller and E. Yablonovitch, "Adjoint shape optimization applied to electromagnetic design", *Opt. Express* **21**, 21693 (2013), [doi:10.1364/OE.21.021693](https://doi.org/10.1364/OE.21.021693).
- S. Molesky, Z. Lin, A. Y. Piggott, W. Jin, J. Vučković and A. W. Rodriguez, "Inverse design in nanophotonics", *Nat. Photonics* **12**, 659–670 (2018), [doi:10.1038/s41566-018-0246-9](https://doi.org/10.1038/s41566-018-0246-9).
- T. W. Hughes, I. A. D. Williamson, M. Minkov and S. Fan, "Forward-mode differentiation of Maxwell's equations", *ACS Photonics* **6**, 3010–3016 (2019), [arXiv:1908.10507](https://arxiv.org/abs/1908.10507).
- H. Chung and O. D. Miller, "High-NA achromatic metalenses by inverse design", *Opt. Express* **28**, 6945 (2020), [doi:10.1364/OE.385440](https://doi.org/10.1364/OE.385440).
- Z. Kuang and O. D. Miller, "Computational Bounds to Light–Matter Interactions via Local Conservation Laws", *Phys. Rev. Lett.* **125**, 263607 (2020), [doi:10.1103/PhysRevLett.125.263607](https://doi.org/10.1103/PhysRevLett.125.263607).
- M. Chen, R. E. Christiansen, J. A. Fan, G. Işiklar, J. Jiang, S. G. Johnson, W. Ma, O. D. Miller, A. Oskooi, M. F. Schubert, F. Wang, I. A. D. Williamson, W. Xue and Y. Zhou, "Validation and characterization of algorithms and software for photonics inverse design", *J. Opt. Soc. Am. B* **41**, A161 (2024), [doi:10.1364/JOSAB.506412](https://doi.org/10.1364/JOSAB.506412).
- L. Gertler, Z. Kuang, C. Christie, H. Li and O. D. Miller, "Many photonic design problems are sparse QCQPs", *Sci. Adv.* **11**, eadl3237 (2025), [doi:10.1126/sciadv.adl3237](https://doi.org/10.1126/sciadv.adl3237).
- B. Bourdin, "Filters in topology optimization", *Int. J. Numer. Methods Eng.* **50**, 2143–2158 (2001), [doi:10.1002/nme.116](https://doi.org/10.1002/nme.116).
- F. Wang, B. S. Lazarov and O. Sigmund, "On projection methods, convergence and robust formulations in topology optimization", *Struct. Multidiscip. Optim.* **43**, 767–784 (2011), [doi:10.1007/s00158-010-0602-y](https://doi.org/10.1007/s00158-010-0602-y).
- A. Griewank and A. Walther, "Algorithm 799: revolve: an implementation of checkpointing for the reverse or adjoint mode of computational differentiation", *ACM Trans. Math. Softw.* **26**, 19–45 (2000), [doi:10.1145/347837.347846](https://doi.org/10.1145/347837.347846).
- Y. Mahlau, F. Schubert, K. Bethmann et al., "A flexible framework for large-scale FDTD simulations: open-source inverse design for 3D nanostructures", [arXiv:2412.12360](https://arxiv.org/abs/2412.12360); Y. Mahlau, F. Schubert, L. Berg and B. Rosenhahn, "FDTDX: High-Performance Open-Source FDTD Simulation with Automatic Differentiation", *J. Open Source Softw.* (2026), [doi:10.21105/joss.08912](https://doi.org/10.21105/joss.08912).
- R. Tang, J. Lim, M. Ossiander, X. Yin and F. Capasso, "Time Reversal Differentiation of FDTD for Photonic Inverse Design", *ACS Photonics* **10**, 4140–4150 (2023), [doi:10.1021/acsphotonics.3c00694](https://doi.org/10.1021/acsphotonics.3c00694).
- H. Park, "TorchFDTD", [arXiv:2609.30039](https://arxiv.org/abs/2609.30039) (v1, 2026).
- M. Park, O. D. Miller and H. Chung, "Nyquist-Sampled Time-Domain Adjoint FDTD for Memory-Efficient Broadband Nanophotonic Inverse Design", [arXiv:2607.08159](https://arxiv.org/abs/2607.08159) (2026).
- N. Kukreja, J. Hückelheim, M. Louboutin, J. Washbourne, P. H. J. Kelly and G. J. Gorman, "Lossy checkpoint compression in full waveform inversion: a case study with ZFPv0.5.5 and the overthrust model", *Geosci. Model Dev.* **15**, 3815–3829 (2022), [doi:10.5194/gmd-15-3815-2022](https://doi.org/10.5194/gmd-15-3815-2022).

### 🔲 Subpixel-smoothed projection (SSP)

Density-based topology optimization maps the design variables $\rho$ to a filtered field $\tilde\rho = k * \rho$ and then to a projected density $\hat\rho = P_{\beta,\eta}(\tilde\rho)$, with the tanh projection $P_{\beta,\eta}(x) = [\tanh\beta\eta + \tanh\beta(x-\eta)]/[\tanh\beta\eta + \tanh\beta(1-\eta)]$ [Wang et al., 2011]. As $\beta\to\infty$ the design becomes binary, but $dP/d\tilde\rho$ goes to zero everywhere except on the level set $\tilde\rho=\eta$, where it diverges. The optimizer then gets either no gradient or an ill-conditioned one. This is why $\beta$ is raised in stages ("$\beta$-continuation") and why the last stages of our invrs-gym pipeline use a straight-through estimator (STE). The subpixel-smoothed projection of Hammond et al. [2025] removes the root cause. The binary design $\hat\rho$ is discontinuous in *space*, while the interface it describes moves smoothly with $\rho$. Smoothing $\hat\rho$ over a ball of radius $R \approx \Delta x/2$ around each sample therefore gives a density that is binary except within $R$ of interfaces and is a smooth function of the interface position, even at $\beta = \infty$.

**Derivation.** $\tilde\rho$ varies on the filter scale $\tilde R \gg \Delta x$, so inside the smoothing ball it is linear, $\tilde\rho(\mathbf x') \approx \tilde\rho(\mathbf x) + \nabla\tilde\rho\cdot(\mathbf x'-\mathbf x)$. The level set $\tilde\rho = \eta$ is then a plane at signed distance

$$
d = \frac{\eta - \tilde\rho(\mathbf x)}{\|\nabla\tilde\rho(\mathbf x)\|}
$$

($d>0$ on the void side). For $\beta=\infty$ the convolution of the step $\hat\rho$ with a radial kernel $k(r)$ of support $R$ is the kernel-weighted fill of the half-space beyond that plane, a function $F(d)$ alone (Eq. 9 of the paper). Choosing the parabolic kernel $k \propto 1-(r/R)^2$: the kernel mass in a slab at height $s$ is $A(s) = 2\pi\int_s^R k(r)\,r\,dr \propto (R^2-s^2)^2$, so $F(d) = \int_d^R A / \int_{-R}^R A$, i.e.

$$
F(d) = \tfrac12 - \tfrac{15}{16}u + \tfrac58 u^3 - \tfrac{3}{16}u^5, \qquad u = d/R \in [-1,1],
$$

with $F = 1$ for $u\le-1$ and $0$ for $u\ge1$. $F' = -\tfrac{15}{16R}(1-u^2)^2$ and $F''$ vanish at $u=\pm1$, so $F$ is $C^2$ and $F(-d) = 1-F(d)$. (`tests/test_060` checks this kernel-to-$F$ identity by direct quadrature of Eq. 9 to $2\times10^{-4}$, and that a top-hat kernel gives a different $F$.) For finite $\beta$ the paper defines

$$
\hat{\tilde\rho} = \begin{cases}
(1-F)\,P\big(\tilde\rho - R g F\big) + F\,P\big(\tilde\rho + R g (1-F)\big), & |d| < R,\\
P(\tilde\rho), & \text{otherwise},
\end{cases}\qquad g = \|\nabla\tilde\rho\|.
$$

Three properties follow by algebra and are what make it a drop-in projection:
- $\beta\to0^+$ ($P$ is the identity): $\hat{\tilde\rho} = \tilde\rho - RgF(1-F) + RgF(1-F) = \tilde\rho$, so there is no projection.
- $\beta=\infty$: the "minus" point has $\tilde\rho - RgF - \eta = -g\,(d + RF(d))$. Its derivative in $d$ is $1 - \tfrac{15}{16}(1-u^2)^2 \ge \tfrac1{16}$ and it vanishes at $d=-R$, so the minus point is always on the void side ($P=0$). Likewise the plus point is always on the solid side ($P=1$). Hence $\hat{\tilde\rho} = F(d)$: exactly the smoothed fill fraction, and exactly 0 or 1 farther than $R$ from the level set.
- **Same threshold:** for $\eta=\tfrac12$, $\hat{\tilde\rho} > \tfrac12 \Leftrightarrow \tilde\rho > \tfrac12$ for every $\beta$ (at $d=0$, $F=\tfrac12$, and $P$ is antisymmetric about $\tfrac12$). Thresholding, length-scale repair and imageruler measurement therefore see the same binary design as with the tanh projection.

**Sample spacing and the frozen gradient.** At $\beta=\infty$, a straight interface moving by $x_0$ through samples of spacing $\Delta x$ changes the material sum at the rate

$$
\frac{dM}{dx_0} = \sum_i \frac{15}{16R}\big(1-u_i^2\big)^2, \qquad u_i = \frac{x_i - x_0}{R},
$$

whose average over one cell is exactly 1 (the area rate of the true interface; Poisson summation of $\int F' = -1$). If $2R < \Delta x$, interface positions midway between samples have no sample within $R$ and the gradient is exactly zero: the paper's reason for $R = 0.55\,\Delta x$. The rate is not uniform, though. For $R = 0.55\,\Delta x$ it ripples between 0.10 (midway) and 1.70 (on a sample). With $R = 0.75\,\Delta x$ it ripples between 0.77 and 1.25, and with $R = \Delta x$ between 0.94 and 1.06 (figure (b) of `studies/ssp`). A larger $R$ trades a thicker gray layer for a more uniform shape derivative.

**Implementation.**
- `wakis.inverse.smoothed_projection` (JAX) and `wakis.inverse.projection.smoothed_projection` (NumPy, with the explicit vector-Jacobian product `smoothed_projection_vjp`) act on a regular grid. $\nabla\tilde\rho$ is taken by central differences (wrapped on periodic axes).
- The VJP has two paths: the pointwise partials $\partial\hat{\tilde\rho}/\partial\tilde\rho$ and $\partial\hat{\tilde\rho}/\partial g$ (through $F$, $d$ and the two projected points), and the transpose of the difference stencil applied to $(\partial\hat{\tilde\rho}/\partial g)\, \nabla\tilde\rho/g$.
- The zero-gradient case uses the double-`where` guard, so plateaus give finite gradients.
- `MaterialGrid(..., projection_beta=β, projection_eta, projection_radius)` evaluates SSP at every E edge. The input `rho` is then the filtered density; $\tilde\rho$ is interpolated by $\mathbf P$, its gradient by the matrices $\mathbf G_k = \mathbf P\mathbf D_k$ of the tensor smoothing, and $R = 0.55$ times the largest mesh step of the design box.
- The result $f$ replaces $\mathbf P\rho$ as the fill fraction (permittivity, dispersive weight, or the tensor fill with the normal $\mathbf G\rho/|\mathbf G\rho|$), and $dF/d\rho = \mathbf P^T(\partial_{\tilde\rho} f \odot dF/df) + \sum_k \mathbf G_k^T(\partial_g f\, (\mathbf G_k\rho)/g \odot dF/df)$.
- The gray layer is therefore one *mesh* cell even when the design grid is coarser or finer than the mesh. For the out-of-plane field of 2D (Ez) problems, $\mathbf E$ is tangential to every interface, so the arithmetic mean $\varepsilon = \varepsilon_\text{min} + \Delta\varepsilon\, F$ of a gray edge is the correct effective medium of the sub-cell interface.
- In the invrs-gym bridge (`invrs_wakis.lengthscale`, branch `ssp`) SSP acts on the gym pixel grid ($R = 0.55$ px). The gradient there comes from the filter evaluated one pixel beyond the design, so boundary pixels see the same padded surroundings as the filter.

**Validation** (`tests/test_060_subpixel_projection.py`, invrs-wakis `tests/test_ssp.py`):
- The hand-written NumPy VJP equals `jax.vjp` of the independent JAX version to $10^{-13}$ and central differences to $10^{-6}$ ($\beta = 4, 32, \infty$; periodic and anisotropic spacing). A $16/17$ error in $F'$ breaks the finite-difference match.
- `MaterialGrid` SSP gradients from the exact adjoint match central differences of the full simulation to $<10^{-5}$ (measured $10^{-7}$–$10^{-9}$) for isotropic (Ez) and tensor-smoothed (TE) designs at $\beta = 8, 16, \infty$. Dropping the $\|\nabla\tilde\rho\|$ path of the VJP breaks the match.
- latent → conic filter → SSP(∞) → `jax_simulation`: `jax.grad` equals the NumPy chain (adjoint → SSP VJP → filter pullback) to $10^{-10}$ and finite differences to $10^{-5}$.
- A straight level set moved by a fraction of a cell at $\beta=\infty$ changes the simulated objective, and the adjoint $dF/dx_0$ matches its finite difference to $10^{-4}$. With the step projection ($R\to0$) the objective is constant within the cell and the gradient is exactly zero.
- The interface-motion rate equals the analytic sum above to $10^{-12}$. With $R = 0.45$ px it vanishes for some positions.
- Convergence to the binary design: for a disk on 32–512 px grids, the gray-pixel fraction and the $L^1$ distance to the binary indicator fall as $O(\Delta x)$ (fitted order $1\pm0.1$). With tanh at $\beta=32$, about 6 % of the pixels stay gray at every resolution.

**Limits & failure modes.**
- **Topology changes.** Where two interfaces approach within $\sim R$, or $\tilde\rho$ has a saddle or extremum on the level set, $g\to0$, $|d|\to\infty$ and SSP falls back to $P(\tilde\rho)$. At $\beta=\infty$ the fallback is the step, which is discontinuous and has zero gradient. So at $\beta=\infty$ SSP does shape optimization (fixed topology): holes cannot nucleate and merging features jump. The paper's schedule (a few finite-$\beta$ stages, then $\infty$) is needed.
- **Non-uniform convergence in $\beta$.** At such saddle points $|\hat{\tilde\rho}_\beta - \hat{\tilde\rho}_\infty|$ stays $O(1)$ for every finite $\beta$. It converges in the mean, not uniformly (`test_limits_and_threshold`).
- **Shape-derivative ripple.** With $R = 0.55\,\Delta x$ the gradient with respect to interface position varies 17× with the sub-cell position (see above). Optimizers see a modulated, not a uniform, shape gradient. $R \ge 0.75\,\Delta x$ reduces the ripple to ±25 %.
- **Linearization error.** $F(d)$ assumes a planar interface within $R$. Curvature radius $\rho_c$ gives $O(R/\rho_c)$ errors in the fill. These are small when the filter radius is several $\Delta x$ (the usual case), large for 1–2 px features.
- **The gray layer is real material.** The simulated design is $\varepsilon(F)$ on one cell per interface. A binary (thresholded) evaluation, such as the official invrs-gym evaluator or a staircased fabrication mask, differs from it by the staircasing error, $O(\Delta x)$ in the interface position. For the 2D Ez case the gray layer is the more accurate model of the smooth shape, but the score is computed on the staircase. Our pipeline closes this gap with a final STE stage that simulates the repaired binary design and back-propagates the SSP gradient.
- **Not a length-scale constraint.** SSP does not impose minimum widths. The filter makes small features unlikely, and `repair` (imageruler morphology) guarantees them. SSP leaves both unchanged because it has the same threshold.

References:
- A. M. Hammond, A. Oskooi, I. M. Hammond, M. Chen, S. E. Ralph and S. G. Johnson, "Unifying and accelerating level-set and density-based topology optimization by subpixel-smoothed projection", *Opt. Express* **33**, 33620 (2025), [arXiv:2503.20189](https://arxiv.org/abs/2503.20189) (Eqs. 7–12 and Appendix A verified against the arXiv v3 text; implemented from the equations).
- F. Wang, B. S. Lazarov and O. Sigmund, "On projection methods, convergence and robust formulations in topology optimization", *Struct. Multidiscip. Optim.* **43**, 767–784 (2011).

### 🧰 Design templates: setup rules and design formulas

`wakis.templates` (user guide: [templates.md](templates.md)) builds complete simulations from a declarative description. It adds no new field update; this section documents the automatic setup rules, the material assignment on the FIT edges and the closed-form design formulas used to configure and validate the templates.

**Setup rules.** The cell size in a material $`(\varepsilon_r, \mu_r)`$ is $`\Delta \le c/(f_\text{max}\sqrt{\varepsilon_r\mu_r}\,N)`$ with $`N`$ cells per wavelength; the leapfrog phase error per wavelength is $`\approx(\pi/N)^2/6`$ for small $`\Delta`$ [Taflove & Hagness, 2005, Ch. 4], 0.4 % for $`N=20`$. Mesh axes are piecewise uniform with nodes on all structure faces and lumped-port gaps (a tensor-product mesh): each interval between faces gets the size required by the densest material whose extent covers it, at least `min_cells_per_feature` cells, and the size field is limited to grow by a factor `grading` per cell. The distance to the CPML is $`\lambda(f_\text{min})/4`$ and the CPML has $`\max(10, \lambda(f_\text{min})/(8\Delta))`$ cells (polynomial grading of order 4, $`R_0 = 10^{-8}`$). The run stops with the energy criterion of `emsolve(stop_when_energy_decayed=...)`.

**Material assignment.** Solids are written directly into the inverse-permittivity tensor at the staggered E-edge positions (E along its edge midpoint, on the nodes transversally). PEC removes every edge in the closed solid (`ieps = 0`), so a zero-thickness box is a metal sheet and a zero-radius cylinder a wire along one line of edges. Dielectric edges lying on a face get the arithmetic mean of the two permittivities (tangential $`\mathbf E`$ continuous), as in `add_dispersive_material`; on periodic axes faces on the cell boundary are matched with their periodic image. Dispersive boxes use the ADE update of `add_dispersive_material` on their interior edges, while their face edges keep the averaged permittivity at the band centre. The STL import of `GridFIT3D` is not used because its cell masks attach a cell to the three edges leaving its lower corner, which cannot represent zero-thickness metal.

**Graded meshes (workaround).** The update of an E sample on node $`i`$ needs the dual edge length centred on that node, $`\tilde L_i = (x_{i+1}-x_{i-1})/2`$. `GridFIT3D` currently stores $`\tilde L_i = (x_{i+2}-x_i)/2`$, i.e. the dual length of node $`i+1`$, which is exact only on uniform meshes; on a graded mesh it acts as a local material error of the order of the grading ratio minus one. `Simulation.build` overwrites `grid.tL` and `grid.itA` with the node-centred values (unchanged on uniform meshes) and meshes periodic axes uniformly. With this correction a slab on a graded mesh reproduces the Airy transmittance to 0.016, as on a uniform mesh, instead of 0.059.

**Metal sheet edges.** The field of a zero-thickness PEC sheet ending on a mesh node fringes as if the sheet extended about a third of a cell further. For a patch antenna this lowers the resonance at first order in the cell size (observed: $`\delta \approx 0.37\Delta`$ per edge from a two-mesh study). `patch_antenna` therefore meshes the patch smaller by $`\Delta/3`$ per edge (`edge_correction`); this empirical correction is a Wakis choice validated by the mesh study below, not a published method. `patch_antenna(thin_sheet=True)` replaces it by a conformal sheet of the physical patch size with the knife-edge correction (see "Conformal FIT"), which needs no empirical parameter: −3.4 %, −2.4 % and −3.1 % vs TLM at 15, 20 and 30 cells/λ. This is within about 1 % of the Δ→0 extrapolation (−2.3 %), against −6 to −7 % for the uncorrected staircased patch, but not better than the empirical correction (−2.5 %, −2.7 %). The remaining scatter comes from the patch corners and from the edges carrying current along them (see "Conformal FIT"), so `thin_sheet` stays opt-in.

**Patch antenna (transmission-line model)** [Balanis, 2016, Sec. 14.2]. For substrate permittivity $`\varepsilon_r`$ and height $`h`$, design frequency $`f_r`$:

```math
W = \frac{c}{2f_r}\sqrt{\frac{2}{\varepsilon_r+1}},\qquad
\varepsilon_\text{eff} = \frac{\varepsilon_r+1}{2} + \frac{\varepsilon_r-1}{2}\left(1+12\frac{h}{W}\right)^{-1/2},
```

```math
\frac{\Delta L}{h} = 0.412\,\frac{(\varepsilon_\text{eff}+0.3)(W/h+0.264)}{(\varepsilon_\text{eff}-0.258)(W/h+0.8)},\qquad
L = \frac{c}{2f_r\sqrt{\varepsilon_\text{eff}}} - 2\Delta L ,
```

the fringing extension $`\Delta L`$ being Hammerstad's formula. The edge resistance is $`R_\text{in}(0) = 1/(2(G_1+G_{12}))`$ with

```math
G_1 = \frac{I_1}{120\pi^2},\quad I_1 = \int_0^\pi \left[\frac{\sin(\tfrac{k_0W}{2}\cos\theta)}{\cos\theta}\right]^2\sin^3\theta\,d\theta,\qquad
G_{12} = \frac{1}{120\pi^2}\int_0^\pi \left[\frac{\sin(\tfrac{k_0W}{2}\cos\theta)}{\cos\theta}\right]^2 J_0(k_0L\sin\theta)\sin^3\theta\,d\theta,
```

and a probe or inset feed at distance $`y_0`$ from the radiating edge sees $`R_\text{in}(y_0) = R_\text{in}(0)\cos^2(\pi y_0/L)`$. The two-slot directivity is $`D = D_0\,2/(1+g_{12})`$ with $`D_0 = (k_0W)^2/I_1`$ and $`g_{12} = G_{12}/G_1`$. These are engineering approximations: the TLM resonance is typically within a few percent of measurements, and the edge resistance is less accurate.

**Dipole (induced EMF)** [Balanis, 2016, Sec. 8.5]. A centre-fed dipole of length $`l`$ and radius $`a`$ with sinusoidal current has $`Z_\text{in} = (R_r + jX_m)/\sin^2(kl/2)`$,

```math
R_r = \frac{\eta}{2\pi}\Big\{C + \ln kl - \text{Ci}(kl) + \tfrac12\sin kl\,[\text{Si}(2kl)-2\text{Si}(kl)] + \tfrac12\cos kl\,[C+\ln(kl/2)+\text{Ci}(2kl)-2\text{Ci}(kl)]\Big\},
```

```math
X_m = \frac{\eta}{4\pi}\Big\{2\text{Si}(kl) + \cos kl\,[2\text{Si}(kl)-\text{Si}(2kl)] - \sin kl\,[2\text{Ci}(kl)-\text{Ci}(2kl)-\text{Ci}(2ka^2/l)]\Big\},
```

with $`C`$ Euler's constant; $`l=\lambda/2`$ gives $`73.1+42.5j\,\Omega`$, and the reactance vanishes at $`l\approx0.47`$–$`0.48\lambda`$ for thin wires.

**Waveguides.** TE10 cutoff $`f_c = c/(2a)`$ and $`\beta = \sqrt{k^2-(\pi/a)^2}`$ [Pozar, 2012, Ch. 3]. A thin symmetric inductive diaphragm of opening $`d`$ is approximately a shunt susceptance $`B/Y_0 = -(\lambda_g/a)\cot^2(\pi d/2a)`$, so $`S_{11} = -jb/(2+jb)`$ [Marcuvitz, 1951; Pozar, 2012].

**Thin films.** Normal-incidence $`R`$ and $`T`$ of a slab of index $`n`$ and thickness $`d`$ between media of index $`n_0`$ follow from the characteristic matrix $`\begin{pmatrix}\cos\delta & j\sin\delta/n\\ jn\sin\delta & \cos\delta\end{pmatrix}`$, $`\delta = k_0nd`$ [Born & Wolf, 1999, Sec. 1.6]; for a lossless slab in vacuum $`T = 1/(1+\tfrac14(n-1/n)^2\sin^2\delta)`$ (Airy).

**Slab waveguide.** The fundamental TE mode of a symmetric slab solves $`\tan(\kappa d/2) = \gamma/\kappa`$, $`\kappa = k_0\sqrt{n_1^2-n_\text{eff}^2}`$, $`\gamma = k_0\sqrt{n_\text{eff}^2-n_2^2}`$ [Snyder & Love, 1983].

**Validation** (`tests/test_027_templates.py`; fast tests < 25 s each):

| Template | Mesh | Reference | Result |
| --- | --- | --- | --- |
| Dielectric slab cell ($`\varepsilon_r=4`$, 10 mm, 2–12 GHz) | 20 cells/λ, graded | Airy | $`\lvert\Delta T\rvert, \lvert\Delta R\rvert < 0.017`$, $`\lvert R+T-1\rvert < 4\times10^{-3}`$ |
| PEC patch array (p = 15 mm, 12 mm patches) | 20 cells/λ | qualitative | $`R = 0.20`$ at $`0.2c/p`$, $`R = 0.995`$ at $`0.95c/p`$, $`\lvert R+T-1\rvert < 4\times10^{-4}`$ |
| WR-90, empty, 1.25–1.9 $`f_c`$ | 20 cells across $`a`$ | $`S_{21}=1`$, TE10 $`\beta`$ | $`\lvert\lvert S_{21}\rvert-1\rvert < 0.011`$, $`\lvert S_{11}\rvert < 3\times10^{-3}`$, $`\beta`$ = discrete dispersion to $`10^{-3}`$ |
| WR-90, 12 mm inductive iris | same | lossless, $`B/Y_0`$ model | $`\lvert S_{11}\rvert^2+\lvert S_{21}\rvert^2 = 1 \pm 0.015`$, $`\lvert S_{11}\rvert`$ within 0.05 of the model |
| Si slab 220 nm in SiO2, 1395–1705 nm (Sellmeier Si) | 11 cells across the core | slab eigenvalue equation | $`T = 1\pm1.3\times10^{-3}`$, $`n_\text{eff}`$ within 0.25 % |
| Half-wave dipole, zero-radius wire | 20/30 and 40/60 cells/λ | 0.47–0.48 λ, 73 Ω, 2.15 dBi | resonant $`L/\lambda`$ = 0.434/0.445 → 0.466 and 0.452/0.460 → 0.476 extrapolated; $`R_\text{in} = 72.6`$–$`72.9\,\Omega`$; $`D = 2.10`$–$`2.20`$ dBi |
| Patch, $`\varepsilon_r=2.2`$, $`h=3.2`$ mm | 15 cells/λ, 2 across $`h`$ | TLM | resonance −3.1 %, $`\lvert S_{11}\rvert = -12`$ dB, $`D = 8.0`$ dBi |
| Patch, FR-4 4.4, $`h=1.6`$ mm (slow) | 20 / 30 cells/λ, 3 / 4 across $`h`$ | TLM (resonance, 50 Ω feed), 6.0 dBi | resonance −2.5 % / −2.7 %, $`\lvert S_{11}\rvert = -11.0`$ dB, $`D = 6.4`$ / $`6.5`$ dBi |

Without the edge correction the FR-4 patch resonates 7.3 % (20 cells/λ) and 6.0 % (30 cells/λ) below the TLM value, which extrapolates to −2.3 % for $`\Delta\to0`$, consistent with the corrected results.

**Differentiability.** The templates only configure existing features; their outputs ($`S`$-parameters, flux ratios, mode amplitudes, far-field directivity) are the plain-array outputs of `LumpedPort`, `FluxMonitor`, `ModeMonitor` and `Near2FarMonitor`, whose adjoint sources are documented in their sections. The graded-mesh dual lengths enter the operators as fixed metric coefficients. The optimizer wrapper is gradient-free (`scipy.optimize`); gradient-based optimization of a template geometry would go through `wakis.inverse` with a `MaterialGrid` design region.

References:
- C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley (2016): Sec. 8.5 (induced-EMF dipole impedance), Sec. 14.2 (rectangular patch, transmission-line and cavity models).
- E. O. Hammerstad, "Equations for microstrip circuit design", *Proc. 5th European Microwave Conference*, 268–272 (1975), [doi:10.1109/EUMA.1975.332206](https://doi.org/10.1109/EUMA.1975.332206).
- D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley (2012).
- N. Marcuvitz, *Waveguide Handbook*, MIT Radiation Laboratory Series vol. 10, McGraw-Hill (1951).
- M. Born and E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press (1999).
- A. W. Snyder and J. D. Love, *Optical Waveguide Theory*, Chapman & Hall (1983).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005).

## 4. Wake potential, impedance, and wake factors

Wakis computes beam coupling impedance from time-domain electromagnetic field simulations by evaluating the wakefields generated by a moving charged particle (or bunch) as it traverses an accelerator structure.

### 📚 Wake function and wake potential

Wakis uses $`s>0`$ for a test particle behind the source and $`v=\beta c`$ for
the beam velocity. The transverse source and test positions are
$`\mathbf r_s=(x_s,y_s)`$ and $`\mathbf r_t=(x_t,y_t)`$.

The **wake function** $`\mathbf w(\mathbf r_s,\mathbf r_t,s)`$ is the response
of the structure to a point source. It is a Green function normalized by the
source charge $`q_s`$:

```math
\mathbf w(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q_s}\int_{-\infty}^{\infty}
\left[\mathbf E(\mathbf r_t,z,t)
+v\,\mathbf e_z\times\mathbf B(\mathbf r_t,z,t)\right]
_{t=(z+s)/v}\,dz .
```

Its longitudinal component contains only $`E_z`$,

```math
w_\parallel(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q_s}\int_{-\infty}^{\infty}
E_z(\mathbf r_t,z,t=(z+s)/v)\,dz ,
```

while the transverse component is given by the transverse Lorentz force,

$$
\mathbf w_\perp(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q_s}\int_{-\infty}^{\infty}
\left[\mathbf E_\perp(\mathbf r_t,z,t)
+v\,\mathbf e_z\times\mathbf B(\mathbf r_t,z,t)\right]
_{t=(z+s)/v}\,dz .
$$

Wakis does not integrate the transverse Lorentz force directly; it obtains
$\mathbf W_\perp$ from $W_\parallel$ with the Panofsky–Wenzel theorem,
$\mathbf W_\perp(s)=-\nabla_\perp\int_{-\infty}^{s}W_\parallel(s')\,ds'$
($\partial_s\mathbf W_\perp=-\nabla_\perp W_\parallel$), in
`WakeSolver.calc_trans_WP`.
Both are quoted in $\mathrm{V/C}$, or more commonly $\mathrm{V/pC}$. A test charge
$q_t$ receives an integrated voltage $q_s w$ and an energy change proportional
to $q_tq_s w$; the sign depends on the charge and wake conventions.

A simulation uses a finite bunch rather than a point source. Let
$\lambda(s)$ be its **charge-normalized longitudinal profile** (by default a
Gaussian $\lambda(s)=\frac{1}{\sqrt{2\pi}\sigma_z}\exp[-s^2/(2\sigma_z^2)]$ in
`WakeSolver`),

```math
\int_{-\infty}^{\infty}\lambda(s)\,ds=1,
\qquad [\lambda]=\mathrm{m}^{-1}.
```

The resulting **wake potential** is the convolution of the wake function with
the normalized bunch distribution,

$$
W_{\parallel,\perp}(\mathbf r_s,\mathbf r_t,s)
=\int_{-\infty}^{\infty}
w_{\parallel,\perp}(\mathbf r_s,\mathbf r_t,s')\,\lambda(s-s')\,ds'
=\int_{-\infty}^{\infty}
w_{\parallel,\perp}(\mathbf r_s,\mathbf r_t,s-s')\,\lambda(s')\,ds'.
$$

By linearity of Maxwell's equations, integrating the longitudinal electric
field $E_z$ generated by the distributed bunch of total charge $q$ along the
test trajectory directly yields the longitudinal wake potential:

$$
W_\parallel(\mathbf r_s,\mathbf r_t,s)
=\frac{1}{q}\int_{-\infty}^{\infty}
E_z(\mathbf r_t,z,t=(z+s)/v)\,dz .
$$

Thus $w$ denotes the point-charge Green's function and $W$ the response to the
bunch profile. `WakeSolver.WP`, `WPx`, and `WPy` store the latter in
$\mathrm{V/pC}$. This distinction follows the definitions in
M. Dohlus and R. Wanzenberg, "An Introduction to Wake Fields and Impedances", in *Proceedings of the CAS-CERN Accelerator School: Intensity Limitations in Particle Beams*, Geneva, 2–11 November 2015, ed. W. Herr, CERN Yellow Reports: School Proceedings, Vol. 3/2017, CERN-2017-006-SP, pp. 15–41, https://doi.org/10.23730/CYRSP-2017-003.15 and
L. Teofili, P. Arpaia, F. Giordano, I. Lamas, G. Rumolo, B. Salvant, C. Zannini, and M. Migliorati, "Wake-function, impedance, and energy loss determination for two countermoving particle beams," Phys. Rev. Accel. Beams 24, 041001 (2021), https://doi.org/10.1103/PhysRevAccelBeams.24.041001.

On the symmetric Wakis grid, the longitudinal electric field and beam current are
located at $(x_i,y_j,z_{k+1/2})$, where
$z_{k+1/2}=(z_k+z_{k+1})/2$. Electric fields are stored at $t_n=n\Delta t$,
while the beam deposits $J_z$ at $t_n+\Delta t/2$. Its transverse location
snaps to the nearest primal x/y nodes. The current density is normalized by
the transverse dual-cell area at those nodes.

`wakesolve` saves physical $E_z$ edges only: HDF5 `z` contains their midpoints,
and `dz` their lengths. Domain boundaries follow from the end midpoints:
$z_\min=z_{1/2}-\Delta z_0/2$ and
$z_\max=z_{N-3/2}+\Delta z_{N-2}/2$ for $N$ primal nodes.
The zero-length high-side edge contributes no physical integral.
For a bunch entering the low boundary $z_\min$ at time $t_i$, the discrete
longitudinal integration samples the trajectory

$$
t_k(s)=t_i+\frac{z_{k+1/2}-z_\min+s}{v}, \qquad
W_\parallel(s)=\frac{1}{q}\sum_k E_z(x_t,y_t,z_{k+1/2},t_k(s))\,\Delta z_k.
$$

Because $E_z$ is stored at discrete steps $t_n=n\Delta t$ while the test
charge arrives at $z_{k+1/2}$ at $t_k(s)=t_0+(i_0+w)\Delta t$ with
$i_0=\lfloor(t_k(s)-t_0)/\Delta t\rfloor$ and $w\in[0,1)$, `WakeSolver`
interpolates $E_z$ linearly between the two bracketing stored steps
$t_{i_0}$ and $t_{i_0+1}$ (and uses the last stored step when
$i_0=N_t-1$). This makes the time sampling second order in $\Delta t$,
matching the leapfrog scheme; taking the nearest earlier step
$E_z(t_{i_0})$ alone would be first order in $\Delta t$. `skip_cells` removes
the same physical edges and lengths at both ends; it does not move the
bunch's reference origin. The 1D integration and the central point of the
transverse stencil follow the same trajectory.

Wakis obtains the transverse wake potential from the 3D longitudinal wake
potential using the Panofsky--Wenzel relation. With the $`s`$ and force signs
used in Wakis,

```math
\frac{\partial\mathbf W_\perp}{\partial s}
=-\nabla_\perp W_\parallel,
```

and therefore

```math
W_{\perp,\alpha}(s)
=-\frac{\partial}{\partial\alpha}
\int_{-\infty}^{s}W_\parallel(s')\,ds',
\qquad \alpha=x,y.
```

The transverse gradient is evaluated with second-order finite differences.

#### Transverse decomposition

Wakis supports transverse wake analysis:

```math
W_{\perp,\alpha}(\mathbf r_s,\mathbf r_t,s)
=W_{C,\alpha}(s)
+W_{D,\alpha}(s)\Delta\alpha_s
+W_{Q,\alpha}(s)\Delta\alpha_t
+\mathcal O(\lVert\mathbf r\rVert^2),
\qquad \alpha=x,y.
```

- $`W_D`$: **dipolar wake**, linear in source offset
- $`W_Q`$: **quadrupolar wake**, linear in test offset
- $`W_C`$: **coherent term**, for asymmetric geometries

They can be separated by sampling field responses at multiple
$`(x_s,y_s,x_t,y_t)`$ combinations, either by displacing the beam source or the
integration path.


### 🔁 From Wake to Impedance

The beam-coupling impedance is the Fourier transform of the point-charge wake
function. Because $W_{\parallel,\perp}=w_{\parallel,\perp}*\lambda$, the
convolution theorem gives
$\widetilde W_{\parallel,\perp}(f)=\widetilde w_{\parallel,\perp}(f)\,\widetilde\lambda(f)$,
so Wakis recovers the point-charge impedance from the bunch wake potential
$W(s)$ and normalized bunch profile $\lambda(s)$ by deconvolution. Define the
spatial Fourier transform

```math
\widetilde g(f)=\int_{-\infty}^{\infty}
g(s)e^{-i2\pi f s/v}\,ds .
```

The charge-normalized bunch spectrum $`\widetilde\lambda(f)`$ is dimensionless.
With the Wakis sign convention, the impedances are

- **Longitudinal impedance** in $`\Omega`$:

$$
Z_\parallel(f)
=-\frac{1}{v}\int_{-\infty}^{\infty}w_\parallel(s)e^{-i2\pi f s/v}\,ds
=-\frac{\widetilde w_\parallel(f)}{v}
=-\frac{\widetilde W_\parallel(f)}
{v\,\widetilde\lambda(f)}
$$

- **Transverse impedance of the simulated offset** in $`\Omega`$:

$$
Z_{\perp,\alpha}(f)
=\frac{i}{v}\int_{-\infty}^{\infty}w_{\perp,\alpha}(s)e^{-i2\pi f s/v}\,ds
=i\frac{\widetilde w_{\perp,\alpha}(f)}{v}
=i\frac{\widetilde W_{\perp,\alpha}(f)}
{v\,\widetilde\lambda(f)},
\qquad \alpha=x,y.
$$

`WakeSolver.Zx` and `Zy` contain this offset-dependent transverse impedance.
For a purely dipolar wake, division by the corresponding nonzero source
offset gives the commonly quoted dipolar impedance,

```math
Z_{\perp,\alpha}^{\mathrm{dip}}(f)
=\frac{Z_{\perp,\alpha}(f)}{\Delta\alpha_s},
\qquad [Z_{\perp}^{\mathrm{dip}}]=\Omega/\mathrm m.
```

Wakis uses `numpy.fft` and zero-padding. No window is applied automatically.

### ⚖️ Loss and kick factors

The bunch **loss factor** is the bunch-profile-weighted longitudinal wake
potential:

```math
k_\parallel
=\frac{\displaystyle\int W_\parallel(s)\lambda(s)\,ds}
{\displaystyle\int\lambda(s)\,ds}.
```

Because `WakeSolver.lambdas` is normalized, the denominator is ideally one;
it is retained in the numerical implementation to account for sampling or a
truncated profile. `calc_loss_factor()` returns the signed value in
$`\mathrm{V/pC}`$.

For a source offset $`\Delta\alpha_s\ne0`$, the dipolar **kick factor** is

```math
k_{\perp,\alpha}
=\frac{1}{\Delta\alpha_s}
\frac{\displaystyle\int W_{\perp,\alpha}(s)\lambda(s)\,ds}
{\displaystyle\int\lambda(s)\,ds},
\qquad \alpha=x,y.
```

`calc_kick_factors()` returns signed $`k_x`$ and $`k_y`$ in
$`\mathrm{V/(pC\,m)}`$. A kick factor is undefined for a zero source offset, so
the corresponding result is `None`. In asymmetric structures, a coherent or
quadrupolar contribution may also be present; a single-offset division should
then not be interpreted as a pure dipolar coefficient.

### 🚄 Dispersion-free wake computation: the explicit TE/TM scheme (`scheme='tete'`)

`SolverFIT3D(..., scheme='tete')` replaces the Yee leapfrog by the explicit
TE/TM scheme of Dohlus and Zagorodnov [J. Comput. Phys. 228, 2822 (2009),
arXiv:0901.1053], the explicit successor of the implicit TE/TM scheme of
Zagorodnov and Weiland [J. Comput. Phys. 207, 69 (2005); Phys. Rev. ST
Accel. Beams 8, 042001 (2005)]. At the time step $`c\Delta t=\Delta z`$ waves
along $`z`$ propagate at exactly $`c`$, so an ultrarelativistic bunch does not
emit numerical Cherenkov radiation. The default (`scheme='yee'`) is
unchanged.

#### Why Yee radiates

In vacuum the Yee scheme obeys

```math
\frac{\sin^2(\omega\Delta t/2)}{c^2\Delta t^2}
=\frac{\sin^2(k_x\Delta x/2)}{\Delta x^2}
+\frac{\sin^2(k_y\Delta y/2)}{\Delta y^2}
+\frac{\sin^2(k_z\Delta z/2)}{\Delta z^2}.
```

Along $`z`$ the phase velocity equals $`c`$ only for $`c\Delta t=\Delta z`$, which
violates the 3D Courant limit
$`c\Delta t\le(\Delta x^{-2}+\Delta y^{-2}+\Delta z^{-2})^{-1/2}`$. For any
stable step, short waves along $`z`$ are slower than the bunch: the bunch field
(a plane-wave-like TEM "pancake") is continually re-radiated behind it. The
phase error over a length $`L`$ grows as
$`L\,\delta k\sim L\,\Delta z^2/\sigma_z^3`$ [Dohlus & Zagorodnov, eq. (12)],
so Yee needs $`\Delta z\lesssim\sigma_z^{3/2}L^{-1/2}`$ for a fixed accuracy,
while a scheme without longitudinal dispersion only needs
$`\Delta z\propto\sigma_z`$.

#### The scheme

Split the fields into the subsystems (relative to $`z`$)
$`u=(h_x,h_y,e_z)`$ ("TM") and $`v=(e_x,e_y,h_z)`$ ("TE"), and split the FIT
operators $`A=`$ `tDsiDmuiDaC` ($`\partial_t h=-Ae`$) and $`B=`$
`itDaiDepsDstC` ($`\partial_t e=Bh-\varepsilon^{-1}j`$) into their
longitudinal parts $`A_L`$, $`B_L`$ (the $`P_z`$ couplings $`e_{x,y}\leftrightarrow h_{y,x}`$) and their transverse parts ($`A_T: e_z\to h_{xy}`$,
$`A_Z: e_{xy}\to h_z`$, $`B_T: h_z\to e_{xy}`$, $`B_Z: h_{xy}\to e_z`$). One step
is a leapfrog between TE and TM in which each subsystem's transverse
dynamics is integrated with a symmetric (Störmer–Verlet) split:

```math
\begin{aligned}
l_E &= B_L h_{xy}^{n}, &
e_{xy} &\mathrel{+}= \tfrac{\Delta t}{2}\,(B_T h_z + l_E - \varepsilon^{-1}j_{xy}^{n}),\\
h_z^{n+1/2} &= h_z^{n-1/2}-\Delta t\,A_Z e_{xy}, &
e_{xy}^{n+1/2} &= e_{xy} + \tfrac{\Delta t}{2}\,(B_T h_z^{n+1/2} + l_E - \varepsilon^{-1}j_{xy}^{n}),\\
l_H &= A_L e_{xy}^{n+1/2}, &
h_{xy} &\mathrel{-}= \tfrac{\Delta t}{2}\,(A_T e_z^{n} + l_H),\\
e_z^{n+1} &= e_z^{n}+\Delta t\,(B_Z h_{xy}-\varepsilon^{-1}j_z^{n+1/2}), &
h_{xy}^{n+1} &= h_{xy} - \tfrac{\Delta t}{2}\,(A_T e_z^{n+1} + l_H).
\end{aligned}
```

This is the detailed form on p. 7 of Dohlus & Zagorodnov with the step cut
before the TE block instead of the TM block (the sequence of sub-updates is
identical). Wakis stores $`e_z,h_x,h_y`$ at integer and $`e_x,e_y,h_z`$ at
half-integer times, so $`E_z`$, the field the wake post-processing integrates,
is sampled at the same instants $`n\Delta t`$ as with Yee. The longitudinal
terms $`l_E`$, $`l_H`$ are evaluated once per step, so a step costs 4/3 of the
Yee sparse matrix-vector work (not the 5/3 of 10 independent sub-updates
quoted in the paper).

Dispersion relation in vacuum on a uniform grid [eq. (27)], verified to
$`10^{-12}`$ by the Fourier symbol of the six sub-updates and by measurement
(`tests/test_045_tete.py`):

```math
\frac{\sin^2(\omega\Delta t/2)}{c^2\Delta t^2}
=\frac{\sin^2(k_z\Delta z/2)}{\Delta z^2}
+\Big(\frac{\sin^2(k_x\Delta x/2)}{\Delta x^2}
+\frac{\sin^2(k_y\Delta y/2)}{\Delta y^2}\Big)
\Big(1-\frac{c^2\Delta t^2}{\Delta z^2}\sin^2\frac{k_z\Delta z}{2}\Big).
```

For $`k_x=k_y=0`$ and $`c\Delta t=\Delta z`$ it gives $`\omega=ck_z`$ for every
$`k_z`$ (both polarisations).

#### Stability

With the energy method (the step is $`B_e(y^{n+1}-y^n)/\Delta t+Ay^n=f`$ with
skew $`A`$), the scheme conserves the discrete energy
$`\tfrac12\langle Q_e y,y\rangle`$, $`Q_e=B_e-\tfrac{\Delta t}{2}A`$, and is
stable if $`Q_e>0`$ [Dohlus & Zagorodnov, sec. 4.4], i.e.

```math
\Delta t\le\frac{2}{\sqrt{\lambda_{\max}(B_LA_L)}},\qquad
\Delta t\le\frac{2}{\sqrt{\lambda_{\max}(B_ZA_T)}},\qquad
\Delta t\le\frac{2}{\sqrt{\lambda_{\max}(B_TA_Z)}},
```

which on a uniform staircase grid in vacuum reads [eq. (25)]

```math
c\Delta t\le\Delta z,\qquad c\Delta t\le(\Delta x^{-2}+\Delta y^{-2})^{-1/2}.
```

So the magic step needs $`\Delta z\le(\Delta x^{-2}+\Delta y^{-2})^{-1/2}`$,
e.g. $`\Delta x=\Delta y\ge\sqrt2\,\Delta z`$: the transverse mesh may be
coarser than the longitudinal one, which suits beam-pipe geometries. The
solver certifies the step with Gershgorin bounds,
$`\lambda_{\max}(XY)\le\max_i(|X||Y|\mathbf 1)_i`$, of the three operators
(`wakis.tete.gershgorin_limits`). They are tight on uniform staircase grids
(they reproduce the two conditions above) and cost one sparse product, so no
eigenvalue solve is needed; a time step above the bound raises
`ValueError`. The test suite checks that the limit is sharp: at $`0.99`$ of the
transverse limit the one-step map has spectral radius 1, at $`1.03`$ it grows.

**Conformal PEC.** The conformal grid of the Yee path sub-samples the face
areas from the STL surface and stabilises small faces by linear
extrapolation from two neighbours (weights $`2,-1`$). Both raise
$`\lambda_{\max}(B_LA_L)`$ above $`4c^2/\Delta z^2`$, and merging a small face
normal to $`x`$ or $`y`$ with a neighbour couples two $`(x,y)`$ columns, so the
bunch self-field is no longer an exact travelling solution. Measured stable
steps relative to $`\Delta z/c`$ ($`\Delta x=2\Delta z`$):

| geometry | Yee conformal operators | x/y faces merged (weight 1) | TE/TM recipe below |
|---|---|---|---|
| round pipe, $`r=5\Delta x`$, longitudinal | 0.887 | 1.000 | 1.000 |
| pillbox + pipes ($`\Delta z`$ = 0.8 mm), longitudinal | – | 0.861 (sub-sampled areas) | 1.000 |

With `scheme='tete'` the conformal setup therefore

1. gives the faces normal to $`x`$ and $`y`$ the trapezoidal open area
   $`A=\Delta z\,(l_{k}+l_{k+1})/2`$ from the open lengths of their two
   transverse edges and does not redistribute them. Every row of $`B_LA_L`$
   then sums to $`\frac{\tilde l}{\varepsilon\mu\tilde A}\big[\frac{l_{k+1}+l_k}{A_r}+\frac{l_k+l_{k-1}}{A_l}\big]=4c^2/\Delta z^2`$,
   and Gershgorin's theorem gives $`\lambda_{\max}(B_LA_L)\le4c^2/\Delta z^2`$
   for any wall shape;
2. restores the transverse (TM) stability lost by the small unmerged faces
   by scaling the rows of $`B_Z`$, i.e. $`\varepsilon^{-1}`$ of the $`e_z`$ edges next
   to them, by $`s=\min\big(1,(2/\Delta t)^2/r\big)`$, $`r=|B_Z||A_T|\mathbf 1`$
   (Gershgorin bound of $`B_ZA_T`$); if the TE limit is also too small, the
   rows of $`A_Z`$ ($`\mu^{-1}`$ of $`h_z`$) are scaled the same way (the z faces
   keep the extrapolating redistribution of the Yee path, whose absolute
   weights inflate the Gershgorin sums). Only $`e_z`$
   and $`h_z`$, which vanish in the TEM self-field, get heavier, so the
   self-field stays exact and the longitudinal operator is untouched.

The trapezoidal area is exact for walls that are invariant or linear along
$`z`$ (pipes, tapers); for faces cut by a wall normal to $`z`$ (cavity end
plates) it is a local first-order area error, and the mass scaling is a
local first-order error for fields with $`E_z`$ ($`H_z`$) next to small cut
faces. On the study pillbox ($`\Delta x=2\Delta z`$) 184 (0.8 mm) and 504
(0.4 mm) $`e_z`$ edges (smallest factors 0.43 and 0.07) and 1032 and 4772 $`h_z`$
faces (about 2 % of them; smallest factors 0.60 and 0.53) were scaled. On a
small conformal pipe the Arnoldi eigenvalues confirm the certified limits
(`tests/test_045_tete.py`). The conformal `Beam` TFSF template is built from the
solver's own operators (`Beam.tfsf_template='operator'`, the default for
TE/TM), which equals the staircase Poisson template to $`10^{-12}`$ on
staircase grids.

#### Source consistency

The self-field of a bunch with $`v=c`$ in a uniform pipe is a TEM wave
$`E_\perp=-\nabla_\perp\phi\,\lambda(z-ct)`$, $`H_\perp=\hat z\times E_\perp/Z_0`$,
$`E_z=0`$. On the grid it is an exact discrete solution of the TE/TM scheme
at $`c\Delta t=\Delta z`$ if (i) $`\phi`$ solves the discrete transverse Poisson
problem (as in the TFSF injection of `Beam`), (ii) the 1D longitudinal
leapfrog at Courant number 1 shifts any sampled profile by exactly one cell
per step, and (iii) the current that drives $`e_z`$ matches the transverse
curl of $`h`$ used in the $`e_z`$ update. Because the $`e_z`$ kick sees
$`h_{xy}`$ after one half kick, i.e. the average of $`h_{xy}`$ at $`t^n`$ and
$`t^{n+1}`$, condition (iii) requires the trapezoidal current
$`j_z^{n+1/2}=\tfrac12[j_z(t^n)+j_z(t^{n+1})]`$ instead of the midpoint value
(the difference is $`O(\Delta z^2\lambda'')`$). `Beam` uses this average in
TE/TM mode and samples the injected TFSF fields at the TE/TM time levels
($`E_\perp`$ at $`t+\Delta t/2`$, $`H_\perp`$ at $`t`$). With these, the smooth
pipe gives $`|W|\lesssim10^{-8}`$ V/pC (round-off) where Yee gives 1–170 V/pC
(table below).

The TFSF injection of `Beam` stops when the bunch centre is
`Beam.tfsf_truncation` $`\sigma_z`$ (default 5) past the downstream plane; the
truncated tail leaves a residual field of $`e^{-n^2/2}`$ of the peak
($`3.7\times10^{-6}`$ at 5). The study and tests use 8.

**Charge conservation.** The scheme conserves the modified discrete charge
$`q_e^{n+1/2}=P_x^e\frac{e_x^{n+1}+e_x^{n}}{2}+P_y^e\frac{e_y^{n+1}+e_y^n}{2}+(I+\tfrac{\Delta t^2}{4}r_0)P_z^e e_z^{n+1/2}`$ to second order
[Dohlus & Zagorodnov, eq. (35)]; a rigid beam current therefore does not
accumulate spurious static charge.

#### Exact adjoint

Every sub-update is a shear $`x_i\mathrel{+}=\alpha\,Mx_j`$ (or a diagonal loss
factor), so the step $`U`$ is linear and its Hermitian transpose is the
composition of the transposed shears in reverse order, including the z-CPML
auxiliary variables (`wakis.tete.TeteTranspose`, used by
`wakis.inverse.AdjointStepper`). The dot-product test
$`\langle Ux,y\rangle=\langle x,U^Hy\rangle`$ holds to $`\sim10^{-15}`$ (PEC, lossy,
periodic, z-CPML, complex Bloch) and fails at $`5\times10^{-7}`$ when one
transposed block is perturbed by $`10^{-3}`$. `AdjointSimulation` (design
gradients) is not supported: $`\varepsilon^{-1}`$ enters three sub-updates per
step, and the single-increment gradient formula of the Yee path does not
apply.

#### Validation (`studies/dispersion-free-wake/`)

All runs on NVIDIA L4 (`float64`, $`q=1\text{ nC}`$, $`\Delta x=\Delta y=2\Delta z`$; "Yee 0.99" = Yee at `cfln=0.99`, "Yee 0.5" = Wakis default `cfln=0.5`; wakes integrated with linear time interpolation of $`E_z`$, see note below).

**Smooth PEC pipe** ($`16\text{ mm}`$ square, $`\Delta z=0.4\text{ mm}`$, CPML + TFSF self-field; exact wake $`0`$), $`\max |W(s)|`$ [V/pC]:

| $`\sigma_z`$ | $`L = 0.05\text{ m}`$ | $`0.1\text{ m}`$ | $`0.2\text{ m}`$ | $`0.4\text{ m}`$ | $`0.8\text{ m}`$ |
|---|---|---|---|---|---|
| 1.6 mm, TE/TM | 3.7e-10 | 8.3e-10 | 1.6e-9 | 3.3e-9 | 6.5e-9 |
| 1.6 mm, Yee 0.99 | 1.18 | 2.82 | 6.08 | 12.4 | 25.1 |
| 1.6 mm, Yee 0.5 | 2.86 | 6.79 | 15.1 | 31.5 | 64.3 |
| 0.8 mm, TE/TM | 1.4e-9 | 3.1e-9 | 6.9e-9 | 1.4e-8 | 2.7e-8 |
| 0.8 mm, Yee 0.99 | 15.6 | 33.8 | 71.0 | 148 | 301 |
| 0.8 mm, Yee 0.5 | 37.6 | 78.5 | 162 | 328 | 660 |

Conformal round pipe $`r=6\text{ mm}`$, $`\sigma_z=0.8\text{ mm}`$: TE/TM 3.1e-9 ($`L=0.1\text{ m}`$) and 1.2e-8 ($`0.4\text{ m}`$); Yee 0.99 58.7 and 253; Yee 0.5 86.4 and 365 V/pC. TE/TM residuals are round-off (they grow linearly with the number of steps); $`|k_\parallel|\le 3\times10^{-10}\text{ V/pC}`$ for TE/TM.

**Closed rectangular PEC cavity** ($`32\times32\times96\text{ mm}`$, beam through the end walls, analytic modal wake, `studies/dispersion-free-wake/analytic_box.py`). Relative loss-factor error $`|k/k_\text{analytic}-1|`$:

| $`\sigma_z`$ | $`\sigma_z/\Delta z`$ | TE/TM | Yee 0.99 | Yee 0.5 |
|---|---|---|---|---|
| 3.2 mm | 4 / 8 / 24 | 9.5e-3 / 2.3e-3 / 2.6e-4 | 1.5e-2 / 3.9e-3 / 4.2e-4 | 3.4e-2 / 8.4e-3 / 9.3e-4 |
| 1.6 mm | 2 / 4 / 12 | 2.6e-2 / 5.4e-3 / 5.7e-4 | 6.5e-2 / 1.4e-2 / 1.5e-3 | 1.5e-1 / 3.1e-2 / 3.2e-3 |
| 0.8 mm | 1 / 2 / 6 | 1.0e-1 / 2.5e-2 / 2.3e-3 | 4.8e-1 / 1.0e-1 / 9.5e-3 | 1.5 / 2.7e-1 / 2.3e-2 |

Long-range wake (RMS error over $`s\in[5\sigma_z,0.29\text{ m}]`$) at $`\sigma_z=0.8\text{ mm}`$, $`\sigma_z/\Delta z=3`$: TE/TM 0.12, Yee 0.99 0.21, Yee 0.5 0.48; at $`\sigma_z=3.2\text{ mm}`$, $`\sigma_z/\Delta z=8`$: 0.033 / 0.029 / 0.057 (cavity-mode dispersion, set by the transverse mesh, dominates there: no TE/TM advantage).

**Conformal pillbox** ($`R=16\text{ mm}`$, gap $`16\text{ mm}`$, pipes $`r=5\text{ mm}`$, CPML + TFSF). Reference: finest runs, $`\Delta z=0.1\text{ mm}`$. Finest TE/TM vs finest Yee loss factors [V/pC]: $`\sigma_z=3.2\text{ mm}`$ 1.940 / 1.927; $`1.6\text{ mm}`$ 3.197 / 3.174; $`0.8\text{ mm}`$ 5.340 / 5.384; $`0.4\text{ mm}`$ 6.671 / 9.205 (Yee not converged: $`\sigma_z/\Delta z=4`$). The reference uncertainty is about 0.7 % for $`\sigma_z\ge 0.8\text{ mm}`$ (the two conformal models differ at first order). Relative error vs the finest TE/TM run:

| $`\sigma_z`$ | $`\sigma_z/\Delta z`$ | TE/TM | Yee 0.99 |
|---|---|---|---|
| 3.2 mm | 4 / 8 / 16 | 7.6e-3 / 1.1e-2 / 5.1e-3 | 2.4e-2 / 6.0e-3 / 4.4e-3 |
| 1.6 mm | 2 / 4 / 8 | 2.3e-2 / 1.1e-2 / 5.6e-3 | 1.4e-1 / 8.5e-3 / 1.1e-3 |
| 0.8 mm | 1 / 2 / 4 | 5.5e-2 / 3.3e-2 / 1.1e-2 | 2.8 / 4.2e-1 / 8.0e-2 |
| 0.4 mm | 0.5 / 1 / 2 | 1.4e-1 / 9.8e-2 / 2.1e-2 | 27 / 10 / 2.1 |

For long bunches ($`\sigma_z/\Delta z\ge 4`$) both schemes agree within the 0.7 % reference uncertainty and the TE/TM conformal recipe (trapezoidal areas, mass scaling) converges no faster than the Yee conformal model; for short bunches ($`\sigma_z/\Delta z\le 4`$) Yee errors grow to 8 %–1000 %, TE/TM stays at 1–14 %.

- **Equal work (cells $`\times`$ steps)** for a 1 % loss-factor error on the box cavity at $`\sigma_z=0.8\text{ mm}`$: TE/TM 2.0e9 ($`\sigma_z/\Delta z=3`$), Yee 0.99 3.9e10 ($`\sigma_z/\Delta z=6`$), i.e. $`19\times`$; Yee 0.5 above 7.8e10 (2.3 % there). At $`\sigma_z=3.2\text{ mm}`$ and 1e-3: TE/TM 2.1e9, Yee 0.99 about 8e9 ($`4\times`$).
- **Cost per step** (median, same grid, PEC box, $`\Delta x=\Delta y=2\Delta z`$): L4 GPU 1.05 M cells: Yee 2.85 ms, TE/TM 4.63 ms ($`1.63\times`$); 8.4 M cells: 26.1 ms vs 61.9 ms ($`2.37\times`$); CPU (SciPy, one VM core set) 1.05 M cells: 67 ms vs 117 ms ($`1.74\times`$). TE/TM takes a $`1.24\times`$ larger $`\Delta t`$ than Yee 0.99 ($`2.47\times`$ larger than Yee 0.5), so per simulated time it costs $`1.32\times`$ (GPU 1 M) to $`1.92\times`$ (GPU 8 M) of Yee 0.99. The TE/TM GPU step is not yet fused into custom kernels (the Yee step is), which explains most of the gap to the $`4/3`$ sparse-work ratio. Combined with the $`19\times`$ work saving, the wall-time saving at equal accuracy for short bunches is about $`10\times`$.
- **Post-processing.** The Wakis wake integral samples $`E_z`$ at index `int(t/dt)` (up to one step early), a first-order time error that vanishes for TE/TM at $`c\Delta t=\Delta z`$ but not for Yee. On the box at $`\sigma_z=3.2\text{ mm}`$, $`\sigma_z/\Delta z=4`$ it raises the Yee 0.99 loss-factor error from 1.5 % (interpolated) to 7.8 %. The study stores both; the tables use the interpolated values (`studies/dispersion-free-wake/wake_interp.py`).

![Spurious wake in a smooth PEC pipe: Yee vs TE/TM](../studies/dispersion-free-wake/figures/pipe_spurious_wake.png)

![Closed rectangular PEC cavity wake convergence and equal-work comparison](../studies/dispersion-free-wake/figures/box_cavity_convergence.png)

![Conformal pillbox cavity wake convergence](../studies/dispersion-free-wake/figures/pillbox_convergence.png)

![Numerical phase-velocity error vs propagation angle](../studies/dispersion-free-wake/figures/dispersion_vs_angle.png)

#### Limits and failure modes

- **Only the $`z`$ direction is dispersion-free.** Off-axis waves have
  dispersion comparable to Yee (larger between ~30° and 60° on
  $`\Delta x=2\Delta z`$; see `figures/dispersion_vs_angle.png`). Cavity modes
  and transverse resonances keep a second-order error in the transverse
  cell size.
- **Magic step requires $`\Delta z\le(\Delta x^{-2}+\Delta y^{-2})^{-1/2}`$**
  and a uniform $`\Delta z`$ (with a graded $`z`$ mesh the step is set by the
  smallest $`\Delta z`$ and only those cells are dispersion-free). If the
  transverse limit is smaller, the solver refuses the magic step; with an
  explicit smaller `dt` the scheme runs with longitudinal dispersion
  ($`v_{ph}<c`$, like Yee but smaller).
- **Periodic $`z`$ with an even number of cells**: the Nyquist mode
  $`k_z\Delta z=\pi`$ is a double root of the amplification polynomial at
  $`c\Delta t=\Delta z`$, so its amplitude can grow linearly (not
  exponentially) if excited (random initial fields); smooth bunches excite it
  only at round-off level.
- **Conformal grids** change the x/y face areas and the merging rule for the
  TE/TM run (see above), so Yee and TE/TM runs on the same conformal grid do
  not share exactly the same geometry model; transverse small-cell limits
  can still forbid the magic step on coarse transverse meshes.
- **Not supported** (raise `NotImplementedError`): CPML on x/y faces, PML,
  Mur ABC, SIBC, dispersive (ADE) materials, tensor averaging
  (`conformal='tensor'`), lumped elements, magnetic current sources,
  plane-wave TFSF without CPML, design gradients (`AdjointSimulation`), and
  the TE/TM adjoint with MPI. MPI forward runs are supported (z slabs, two
  ghost exchanges per step, equal to the serial run to $`10^{-10}`$).
- **Conductivity** ($`\sigma>0`$) is treated explicitly as in the Yee path
  ($`j=\sigma e`$ at the start of each sub-update); first order in time, and
  the conductivity time-constant check of the solver may lower $`\Delta t`$
  below the magic step (a warning is printed).
- **Time levels**: $`e_x,e_y,h_z`$ are stored half a step later than with Yee;
  field monitors that mix components see this half-step offset.
- **Wakis post-processing** samples $`E_z(z,t)`$ with `int(ts/dt)`
  (truncation); at $`c\Delta t=\Delta z`$ the sampling instants fall on the
  grid exactly, so round-off can shift a sample by one step for both schemes.

### 🌀 Linear plasma wakefield in a plasma-filled pipe

A rigid bunch that crosses a plasma displaces the plasma electrons, which then oscillate at the plasma frequency behind it: a plasma wakefield [Chen et al., 1985]. In the linear regime this is an ordinary dispersive-medium wakefield problem, so Wakis can compute it with the beam source of the wake solver and a Drude material (`wakis.plasma`, example `examples/007_linear_plasma_wakefield.py`, test `tests/test_037_plasma_wake.py`).

**Plasma model.** A cold, collisionless, unmagnetized electron fluid with immobile ions, linearized around the uniform density $`n_p`$, carries the current $`\partial_t \mathbf J_p = \varepsilon_0\omega_p^2\mathbf E - \nu \mathbf J_p`$ with $`\omega_p = \sqrt{n_p e^2/(\varepsilon_0 m_e)}`$ (`plasma_frequency(n)`), i.e. the Drude permittivity $`\varepsilon(\omega) = 1 - \omega_p^2/(\omega^2 - i\nu\omega)`$ of Section *Dispersive materials*. `cold_plasma(omega_p, collision_rate=0)` returns this `DispersiveMaterial`; its ADE is exactly the linearized fluid momentum equation, integrated with the scheme and stability limit given there ($`(\omega_p\Delta t/2)^2 + C^2 \le 1`$).

**Linear wake of a rigid bunch.** Let a bunch with line density $`\lambda(\xi)`$ (charge $`q = \int\lambda\,d\xi`$) move at $`v = c`$ along $`z`$ at the transverse position $`\mathbf r_0`$ inside a perfectly conducting circular pipe of radius $`a`$ filled with plasma; all fields depend on $`\mathbf r_\perp`$ and $`\xi = z - ct`$. With $`e^{i(kz - \omega t)}`$, $`\omega = kc`$, Maxwell's equations with $`\nabla\cdot(\varepsilon\mathbf E) = \rho_b/\varepsilon_0`$ give for $`E_z`$ (a short Wakis derivation of the result of [Keinigs & Jones, 1987], whose unbounded-plasma form is also reviewed in [Esarey et al., 2009])

```math
\left(\nabla_\perp^2 - k_p^2\right)\tilde E_z = \frac{i k\, k_p^2}{k^2 - k_p^2}\,\frac{\tilde\lambda(k)\,\delta(\mathbf r_\perp - \mathbf r_0)}{\varepsilon_0},
\qquad k_p = \frac{\omega_p}{c},
```

because $`\partial_z^2 + \varepsilon\,\omega^2/c^2 = -k_p^2`$ for every $`k`$ when $`v = c`$. The transverse Green function with $`g = 0`$ on the wall, $`(\nabla_\perp^2 - k_p^2) g = -2\pi\delta(\mathbf r_\perp - \mathbf r_0)`$, follows from Graf's addition theorem for $`K_0`$ [DLMF §10.44(ii)]:

```math
g(\mathbf r_\perp;\mathbf r_0) = K_0(k_p|\mathbf r_\perp - \mathbf r_0|) - \sum_{m\ge0} \epsilon_m \cos m(\phi-\phi_0)\, \frac{K_m(k_p a)}{I_m(k_p a)}\, I_m(k_p r_0)\, I_m(k_p r),
\qquad \epsilon_0 = 1,\ \epsilon_{m>0} = 2
```

(`pipe_green_function`; $`g = K_0`$ for $`a\to\infty`$). Inverting the Fourier transform with the causal prescription $`\omega \to \omega + i0`$ (poles at $`k = \pm k_p`$ below the real axis, so nothing ahead of the bunch) gives

```math
E_z(\mathbf r_\perp, \xi) = -\frac{k_p^2\, g}{2\pi\varepsilon_0}\int_\xi^\infty \lambda(\xi')\cos k_p(\xi - \xi')\,d\xi' ,
```

and Faraday's law, $`\partial_\xi(E_x - cB_y) = \partial_x E_z`$ (Panofsky–Wenzel for $`v=c`$), gives the transverse force per unit charge on a test particle moving at $`c`$,

```math
\mathbf F_\perp = \mathbf E_\perp + c\,\hat{\mathbf z}\times\mathbf B = \frac{k_p\,\nabla_\perp g}{2\pi\varepsilon_0}\int_\xi^\infty \lambda(\xi')\sin k_p(\xi' - \xi)\,d\xi' .
```

For a Gaussian bunch centred at $`\xi = 0`$ both integrals are closed-form, $`\int_\xi^\infty\lambda e^{-ik_p\xi'}d\xi' = \tfrac q2 e^{-k_p^2\sigma_z^2/2}\operatorname{erfc}\!\big((\xi + ik_p\sigma_z^2)/\sqrt2\sigma_z\big)`$ (`linear_wake`). Far behind the bunch the wake is an undamped cosine,

```math
E_z \to -\frac{q\,k_p^2\, g}{2\pi\varepsilon_0}\, e^{-k_p^2\sigma_z^2/2}\cos k_p\xi ,
```

(`wake_amplitude`). For a given bunch length and a density scan at fixed $`k_p a`$, $`k_p r`$, the amplitude $`\propto (k_p\sigma_z)^2 e^{-k_p^2\sigma_z^2/2}`$ is maximal at $`k_p\sigma_z = \sqrt2`$ [Esarey et al., 2009]. A positive bunch is decelerated ($`E_z<0`$ at its centre). In impedance language the point-charge wake per unit length is that of an undamped resonator at $`\omega_p`$ (a Wakis restatement): $`w'_\parallel(\xi) = (k_p^2 g/2\pi\varepsilon_0)\cos k_p\xi`$ behind the charge, i.e. $`R'/Q = Z_0 k_p g/(2\pi)`$ per unit length, with $`\operatorname{Re}Z_\parallel'(\omega)`$ a delta function at $`\omega_p`$ for an infinitely long pipe.

**Simulation setup and discretization.** `Beam` drives a line current $`J_z`$ in one column of grid nodes, so the simulated field is the response of the lattice transverse operator: it is singular on the beam line and differs from $`K_0`$ by $`O(h^2/r^2)`$ near it; compare at $`r \gtrsim a/4`$ or at fixed physical radii under refinement. The pipe is a vacuum STL cylinder in a PEC background (`bg='pec'`, `GridFIT3D(conformal='pec')` for cut-cell walls) and the plasma is added to every open edge with `solver.add_dispersive_material(cold_plasma(omega_p), center, size)` (box faces placed between E samples so that no edge is half-filled). Two transients must be kept out of the comparison window:
* *entrance*: a bunch with $`v=c`$ emerging from the PEC end wall into vacuum does not radiate, but at the vacuum–plasma boundary its unscreened field reorganizes into the screened one and emits transition radiation in TM modes of the plasma-filled pipe (cut-off $`\sqrt{\omega_p^2 + (c\,j_{0n}/a)^2}`$). These travel with group velocity $`<c`$ and fall behind the bunch as it advances; at a distance $`D`$ from the entrance only frequencies $`\omega \gtrsim \omega_c\sqrt{D/2|\xi|}`$ arrive within $`|\xi|`$ of the bunch, and they are suppressed by the bunch spectrum. Short bunches have more spectrum above cut-off and are the worst case: for $`k_p\sigma_z = 0.5`$ and a window of $`3\lambda_p`$, a 12 $`\lambda_p`$ pipe shows 8–17 % RMS deviation, 24 and 36 $`\lambda_p`$ pipes about 2 %, and the residual is a chirped transient that starts at $`\xi\approx-2\lambda_p`$ (over $`2\lambda_p`$ behind the bunch the deviation is 0.4–0.6 % at 48 cells per $`\lambda_p`$, but 2.3 % at 32 cells per $`\lambda_p`$, where the transient reaches closer to the bunch; see `docs/img/plasma_wake_ez.png`). The tests use a vacuum entrance of one $`\lambda_p`$, $`D \ge 15\lambda_p`$ and windows of 2–3 $`\lambda_p`$. An adiabatic density up-ramp (2 $`\lambda_p`$) did not reduce the transient.
* *exit*: stop when the bunch is about one $`\lambda_p`$ before the exit wall; nothing propagates ahead of a bunch moving at $`c`$.
The field is then read along $`z`$ at one time, $`\xi = z - z_\mathrm{bunch}(t)`$ with $`z_\mathrm{bunch} = z_\min + c(t - t_i)`$ (`Beam.ti`), $`E_z`$ on the $`z`$ midpoints at $`t^{n+1}`$ and $`H`$ half a step earlier. The Drude ADE shifts the oscillation frequency to $`2\arcsin(\omega_p\Delta t/2)/\Delta t`$ and the grid dispersion changes the effective $`k_p`$ by $`O((k_p h)^2)`$; both are below $`10^{-3}`$ at 20 cells per $`\lambda_p`$.

**Validation** (`tests/test_037_plasma_wake.py`, $`k_p a = 2`$, $`\lambda_p = 1`$ mm, cubic cells; slow cases run on an NVIDIA L4):

Errors of $`E_z(\xi)`$ behind an on-axis bunch, $`k_p\sigma_z = 1`$, 24 $`\lambda_p`$ pipe, window $`-3\lambda_p<\xi<-3\sigma_z`$: relative error of the fitted amplitude of $`A\cos(k\xi+\phi)`$ (the wavenumber error is $`\le 2\times10^{-4}`$ in all runs, decreasing with $`h`$):

| cells per $`\lambda_p`$ (per $`a`$) | staircase $`r\approx a/2`$ | staircase $`r\approx 3a/4`$ | conformal $`r\approx a/4`$ | conformal $`r\approx a/2`$ | conformal $`r\approx 3a/4`$ |
|---|---|---|---|---|---|
| 24 (7.6) | +4.9 % | +16.8 % | +2.1 % | +0.73 % | +0.26 % |
| 32 (10.2) | +2.5 % | +10.1 % | +1.0 % | +0.40 % | +0.54 % |
| 48 (15.3) | +2.3 % | +5.7 % | +0.47 % | +0.15 % | +0.11 % |
| 64 (20.4) | +1.3 % | +4.5 % | +0.26 % | +0.08 % | +0.05 % |

The staircased wall converges at first order (effective radius error $`\sim h`$, largest near the wall); with conformal PEC the error converges at second order and is dominated near the beam line by the lattice Green function ($`r = a/4`$ is only 2–5 cells). At 48 cells per $`\lambda_p`$ with conformal walls, $`k_p\sigma_z = 0.5,\ \sqrt2,\ 2`$ give amplitude errors of 0.1–0.7 % and RMS deviations of 0.1–0.6 % over two plasma periods; the wake is undamped as predicted. For an offset bunch ($`x_0 = \lambda_p/8`$), $`F_x = E_x - cB_y`$ at 6.5 cells on either side agrees to 0.8 % (48 cells per $`\lambda_p`$; at $`\lambda_p/16`$ from the beam: 5.4 %, 2.9 %, 1.6 % at 32, 48, 64 cells per $`\lambda_p`$). The CI test (20 cells per $`\lambda_p`$, < 15 s on a laptop CPU) checks 2.5 % in amplitude at $`a/2`$ and the staircase–conformal difference near the wall.

![Linear plasma wake behind a Gaussian bunch, Wakis vs theory](img/plasma_wake_ez.png)

![Wake amplitude vs bunch length and radius](img/plasma_wake_amplitude.png)

**Limits.** The model is the *linear, cold, rigid-beam* response: (i) linear plasma response, valid when the perturbed density is small, $`|\delta n| \ll n_p`$ (for a narrow bunch this requires a bunch density well below $`n_p`$ over the plasma skin depth); the results scale linearly with $`q`$; (ii) cold plasma: no thermal pressure, so the wake does not propagate and has no Landau damping (add $`\nu>0`$ for collisional damping); (iii) immobile ions, valid for times short compared with the ion plasma period; (iv) a rigid bunch at exactly $`v = c`$ (`Beam(beta=1)`, the default; the formulas above assume $`v=c`$): no beam evolution, no self-modulation, hosing, or beam loading by a witness bunch (other than as an additional prescribed source). The nonlinear blowout regime ($`n_b \gtrsim n_p`$, electron cavitation, wave breaking) needs a particle-in-cell or quasi-static code [Esarey et al., 2009].

**Relation to proton-driven (AWAKE-type) plasma wakefields.** Proton-driven plasma wakefield acceleration was proposed by [Caldwell et al., 2009]; the AWAKE experiment at CERN drives a wake with 400 GeV SPS proton bunches in a rubidium plasma about 10 m long and has accelerated externally injected electrons up to 2 GeV [Adli et al., 2018]. The linear formula above shows why the proton bunch cannot drive the wake directly: its length is many plasma wavelengths, $`k_p\sigma_z \gg 1`$, so $`e^{-k_p^2\sigma_z^2/2}`$ cancels the wake of the smooth bunch. AWAKE therefore relies on the seeded self-modulation of the long bunch into micro-bunches spaced by $`\lambda_p`$ that drive the wake resonantly [Kumar, Pukhov & Lotov, 2010]; the growth of the resulting transverse wakefields from a seed level below 15 MV/m to above 300 MV/m was observed at plasma densities of $`2.1\times10^{14}`$ and $`7.7\times10^{14}\ \mathrm{cm^{-3}}`$ [Turner et al., 2019]. Self-modulation is an instability of a *deformable* beam and is outside this rigid-beam model; Wakis can however compute the linear wake of any *prescribed* bunch train or truncated profile with the same setup (e.g. several `Beam` sources), which is the seed and the linear drive term of that process.

References:
- P. Chen, J. M. Dawson, R. W. Huff and T. Katsouleas, "Acceleration of electrons by the interaction of a bunched electron beam with a plasma", *Phys. Rev. Lett.* **54**, 693–696 (1985), [doi:10.1103/PhysRevLett.54.693](https://doi.org/10.1103/PhysRevLett.54.693).
- R. Keinigs and M. E. Jones, "Two-dimensional dynamics of the plasma wakefield accelerator", *Phys. Fluids* **30**, 252–263 (1987).
- E. Esarey, C. B. Schroeder and W. P. Leemans, "Physics of laser-driven plasma-based electron accelerators", *Rev. Mod. Phys.* **81**, 1229–1285 (2009), [doi:10.1103/RevModPhys.81.1229](https://doi.org/10.1103/RevModPhys.81.1229).
- NIST Digital Library of Mathematical Functions, §10.44(ii), Addition theorems for modified Bessel functions, [dlmf.nist.gov/10.44](https://dlmf.nist.gov/10.44).
- A. Caldwell, K. Lotov, A. Pukhov and F. Simon, "Proton-driven plasma-wakefield acceleration", *Nature Phys.* **5**, 363–367 (2009).
- N. Kumar, A. Pukhov and K. Lotov, "Self-modulation instability of a long proton bunch in plasmas", *Phys. Rev. Lett.* **104**, 255003 (2010), [doi:10.1103/PhysRevLett.104.255003](https://doi.org/10.1103/PhysRevLett.104.255003).
- E. Adli et al. (AWAKE Collaboration), "Acceleration of electrons in the plasma wakefield of a proton bunch", *Nature* **561**, 363–367 (2018), [doi:10.1038/s41586-018-0485-4](https://doi.org/10.1038/s41586-018-0485-4).
- M. Turner et al. (AWAKE Collaboration), "Experimental observation of plasma wakefield growth driven by the seeded self-modulation of a proton bunch", *Phys. Rev. Lett.* **122**, 054801 (2019), [doi:10.1103/PhysRevLett.122.054801](https://doi.org/10.1103/PhysRevLett.122.054801).


### Thin sheets (surface conductivity)

A conducting or dispersive film of thickness $`t`$ much smaller than the grid spacing can be modelled as a zero-thickness surface carrying a tangential surface current density $`\mathbf{J}_s(\omega) = \sigma_s(\omega)\,\mathbf{E}_t`$ [A/m], across which the tangential electric field is continuous and the tangential magnetic field jumps by $`\hat{\mathbf{n}} \times (\mathbf{H}^+ - \mathbf{H}^-) = \mathbf{J}_s`$ (`wakis.subcell`, `solver.add_sheet`, `SheetMaterial`, `resistive_sheet`, `graphene_sheet`, `metal_sheet`, example `examples/010_thin_sheets_and_wires.py`, test `tests/test_058_thin_sheets_and_wires.py`).

**FIT integral derivation.** Consider a sheet lying on an axis-aligned primary grid plane $`w = w_{k_0}`$ (for instance $`z = z_{k_0}`$, with tangential coordinates $`(u, v) = (x, y)`$). Every tangential primary electric edge $`e`$ on that plane (say an $`E_u`$ edge along $`\Delta u_i`$ at node $`(v_j, w_{k_0})`$) is pierced orthogonally by the dual facet $`\tilde{A}_e = \tilde{L}_{v,j}\,\tilde{L}_{w,k_0}`$. In the Finite Integration Technique, Ampère's law integrated over $`\tilde{A}_e`$ is

```math
\oint_{\partial \tilde{A}_e} \mathbf{H}\cdot d\tilde{\mathbf{s}}
= \frac{d}{dt}\int_{\tilde{A}_e} \mathbf{D}\cdot d\tilde{\mathbf{A}}
+ \int_{\tilde{A}_e} \mathbf{J}_s\,\delta(w - w_{k_0})\cdot d\tilde{\mathbf{A}} .
```

The intersection of the sheet $`w = w_{k_0}`$ with the dual facet $`\tilde{A}_e`$ is the in-plane dual edge of length $`\tilde{L}_{\text{in-plane},e} = \tilde{L}_{v,j}`$ (weighted by the subcell coverage fraction $`f_e \in [0, 1]`$ when the sheet patch covers only a fraction of $`\Delta u_i \times \tilde{L}_{v,j}`$). Integrating the Dirac delta across the normal dual edge $`\tilde{L}_{w,k_0}`$ therefore yields the total sheet current through $`\tilde{A}_e`$:

```math
I_{s,e} = \sigma_s\,E_e\,\left(f_e\,\tilde{L}_{\text{in-plane},e}\right) .
```

Dividing Ampère's integral equation by the dual facet area $`\tilde{A}_e = \tilde{L}_{\text{in-plane},e}\,\tilde{L}_{\perp,e}`$ (which Wakis applies via the diagonal inverse dual area matrix `itDa`) gives the sheet current density term in the point-form $`E_e`$ update:

```math
\frac{I_{s,e}}{\tilde{A}_e}
= \sigma_s\,E_e\,\underbrace{\left(f_e\,\tilde{L}_{\text{in-plane},e}\,\mathrm{itA}_e\right)}_{w_e = f_e / \tilde{L}_{\perp,e}} ,
```

where $`\tilde{L}_{\perp,e} = \tilde{L}_{w,k_0} = \tfrac{1}{2}(\Delta w_{k_0-1} + \Delta w_{k_0})`$ is the dual-edge length crossing the sheet. `solver.add_sheet` computes $`w_e = f_e\,\tilde{L}_{\text{in-plane},e}\,\mathrm{itA}_e`$ directly from `grid.tL` and `grid.itA` and registers the edges as a zero-thickness ADE group (`_register_sheet_group`) whose semi-implicit Crank–Nicolson update is unconditionally passive for any $`\sigma_s \ge 0`$ without reducing the Courant time step.

**Equivalence with the $`\sigma = \sigma_s / \Delta`$ volume shortcut and where the shortcut fails.**
- *When they coincide:* For a full tangential edge ($`f_e = 1`$) lying on a grid plane $`w = w_{k_0}`$ of a **uniform** grid ($`\Delta w_{k_0-1} = \Delta w_{k_0} = \Delta_\perp`$), the dual-edge length crossing the sheet is $`\tilde{L}_{\perp,e} = \Delta_\perp`$, so $`w_e\,\sigma_s = \sigma_s / \Delta_\perp`$ is algebraically identical to assigning a volumetric conductivity $`\sigma = \sigma_s / \Delta_\perp`$ to those tangential edges.
- *Where the volume shortcut fails:*
  1. **Non-uniform meshes:** When $`\Delta w_{k_0-1} \ne \Delta w_{k_0}`$, the dual facet area is $`\tilde{A}_e = \tilde{L}_{\text{in-plane},e}\,\tilde{L}_{w,k_0}`$ with $`\tilde{L}_{w,k_0} = \tfrac{1}{2}(\Delta w_{k_0-1} + \Delta w_{k_0})`$. Replacing $`1/\tilde{L}_{w,k_0}`$ by $`1/\Delta w_{k_0}`$ (single-cell volume thickness) introduces an $`O(\Delta w_{k_0} / \tilde{L}_{w,k_0} - 1)`$ error in the sheet conductance (`test_resistive_sheet_transmission_reflection`).
  2. **Edges not in the sheet plane (normal $`E_\perp`$ edges):** A voxelized slab of thickness $`\Delta_\perp`$ and isotropic bulk conductivity $`\sigma = \sigma_s/\Delta_\perp`$ also damps the normal electric field components $`E_w`$ crossing the slab, whereas a physical zero-thickness sheet carries only tangential surface current $`\mathbf{J}_s = \sigma_s \mathbf{E}_t`$ and leaves $`E_w`$ unperturbed.
  3. **Off-grid or tilted sheets:** If a sheet at $`w_0 \notin \{w_k\}`$ is distributed onto the two adjacent planes $`w_{k_0}`$ and $`w_{k_0+1}`$, those planes are separated by $`\Delta w_{k_0}`$ and form an artificial Fabry–Pérot interferometer with an $`O((k\Delta w)^2)`$ phase error (and staircasing dispersion if tilted across axes). Exactness requires that the sheet lie on a primary grid plane (use `GridFIT3D(..., snap_points=...)` to snap a grid plane to $`w_0`$, or use the unstructured/conformal solvers for curved surfaces).

**Supported sheet models (`wakis.subcell`).**
1. **Constant resistive sheet and PEC limit:** `resistive_sheet(sigma_s=..., R_s=...)` sets a constant sheet conductivity $`\sigma_s = 1/R_s`$ [S] ($`R_s`$ in $`\Omega/\text{sq}`$). Passing `sigma_s='pec'` or `sigma_s=np.inf` takes the $`\sigma_s \to \infty`$ limit by zeroing `ieps` and `E` on the tangential sheet edges and scaling the corresponding rows of `itDaiDepsDstC`, which reproduces an explicit PEC plate to machine precision (`test_pec_sheet_matches_pec_plate_to_roundoff`).
2. **Dispersive $`\sigma_s(\omega)`$ and graphene intraband Drude model:** `SheetMaterial(poles, sigma_s, chi_s_inf)` represents any sum of `Drude`, `Lorentz`, and `Debye` surface susceptibility poles $`\chi_s(\omega) = \sigma_{s,\text{disp}}(\omega)/(j\omega\varepsilon_0)`$ [m] integrated via the surface ADE of `wakis.dispersive`. For doped monolayer graphene at chemical potential $`E_F`$ [eV], temperature $`T`$ [K], and relaxation time $`\tau = 1/\gamma`$ [s], the Kubo intraband weight is
   ```math
   D = \frac{2 e^2 k_B T}{\pi\hbar^2}\ln\!\left[2\cosh\!\left(\frac{|E_F|}{2 k_B T}\right)\right]
   \xrightarrow{|E_F|\gg k_B T} \frac{e^2 |E_F|}{\pi\hbar^2},
   ```
   giving the Drude surface conductivity (`graphene_sheet(E_F, tau, T)`):
   - in Wakis's engineering phasor convention $`\exp(+j\omega t)`$ ($`\partial_t \leftrightarrow +j\omega`$):
     ```math
     \sigma_s^{(+)}(\omega) = \frac{D}{\gamma + j\omega} = \frac{-j\,e^2 |E_F|}{\pi\hbar^2(\omega - j/\tau)} ,
     ```
   - in the physics convention $`\exp(-i\omega t)`$ ($`\partial_t \leftrightarrow -i\omega`$):
     ```math
     \sigma_s^{(-)}(\omega) = \frac{D}{\gamma - i\omega} = \frac{i\,e^2 |E_F|}{\pi\hbar^2(\omega + i/\tau)} = \left[\sigma_s^{(+)}(\omega)\right]^* .
     ```
   Both conventions satisfy passivity, $`\operatorname{Re}\sigma_s(\omega) \ge 0`$.
3. **Thin metal traces ($`t \ll \delta`$ vs $`t \gg \delta`$):** `metal_sheet(sigma, thickness, mode='auto', f0=..., f_range=..., n_poles=3)` supports two physical regimes:
   - *Electrically thin trace ($`t \ll \delta`$, `mode='thin'`):* uniform current across the thickness, constant sheet resistance $`R_s = 1/(\sigma t)`$ ($`\sigma_s = \sigma t`$).
   - *Thick skin-effect regime ($`t \gg \delta`$, `mode='sibc'`):* Leontovich surface impedance
     ```math
     Z_s(\omega) = \frac{1 + j}{\sigma\,\delta(\omega)} = \sqrt{\frac{j\omega\mu_0\mu_r}{\sigma}},
     \qquad \delta(\omega) = \sqrt{\frac{2}{\omega\mu_0\mu_r\sigma}},
     \qquad \sigma_s(\omega) = \frac{1}{Z_s(\omega)} = \sqrt{\frac{\sigma}{j\omega\mu_0\mu_r}} .
     ```
     Because $`\sigma_s(\omega) \propto (j\omega)^{-1/2}`$ has a branch cut rather than a single rational pole, two passive Drude realizations are provided:
     - **Narrowband (`n_poles=1` at centre frequency $`f_0`$):** a single Drude pole with $`\gamma = \omega_0 = 2\pi f_0`$ and $`\sigma_{s,0} = \sigma\,\delta(\omega_0)`$, which matches $`\sigma_s(\omega_0) = \tfrac{1}{2}(1-j)\sigma\delta(\omega_0)`$ and $`Z_s(\omega_0)`$ **exactly** at $`f_0`$ and remains within $`5\%`$ in $`|Z_s|`$ over the $`\approx 30\%`$ fractional band $`[0.85 f_0,\,1.15 f_0]`$.
     - **Wideband (`n_poles=N` over `f_range=(fmin, fmax)`):** a Gauss–Legendre Stieltjes quadrature of the branch-cut integral $`(j\omega)^{-1/2} = \frac{2}{\pi}\int_0^\infty \frac{du}{u^2 + j\omega}`$ refined by non-negative log-least-squares over $`[f_{\min}, f_{\max}]`$. Every pole has $`\gamma_k > 0`$ and $`\omega_{p,k}^2 > 0`$ (strictly passive for all $`\omega`$), achieving $`< 2.5\%`$ relative error in $`Z_s(\omega)`$ across a $`3:1`$ frequency band with $`N = 3`$ poles (`test_metal_sheet_thin_and_sibc`).

**Validation** (`tests/test_058_thin_sheets_and_wires.py`, `examples/010_thin_sheets_and_wires.py`):
- *Free-space resistive sheet:* normal-incidence $`|t(f)|`$, $`T(f)`$, $`R(f)`$, and absorption $`A(f) = 1 - R - T`$ match $`t = 1/(1 + \eta_0\sigma_s/2)`$ and $`r = -(\eta_0\sigma_s/2)/(1 + \eta_0\sigma_s/2)`$ to $`< 0.8\%`$ in amplitude and $`< 1.5\%`$ in power for $`\eta_0\sigma_s \in \{0.5, 2, 4\}`$, including on a non-uniform mesh where $`\tilde{L}_{z,k_0} = 1.4\,\Delta z_0 \ne \Delta z_{k_0} = 1.7\,\Delta z_0`$ (where the naive uniform-grid shortcut $`\sigma_s/\Delta z_0`$ fails by $`> 25\%`$).
- *Salisbury screen:* a $`R_s = \eta_0 = 376.73\ \Omega/\text{sq}`$ sheet placed $`d = \lambda_0/4`$ in front of a PEC wall gives $`R(f_0) = 1.37\times 10^{-4}`$ at $`f_0 = 3\text{ GHz}`$ and matches $`R_{\text{analytic}}(f) = |\cot(kd)/(\cot(kd) - 2j)|^2`$ across $`1.5`$–$`4.5\text{ GHz}`$ (`max |dR| = 2.7e-2`); mutating the dual-edge length factor by $`2\times`$ spoils the impedance match to $`R(f_0) = 0.111`$.
- *Graphene Drude sheet:* time-domain FIT $`T(f)`$ and $`R(f)`$ match the analytic Drude sheet formulas to $`< 1.5\%`$ across the band while satisfying $`R(f) + T(f) < 1`$.

![Salisbury screen reflectance and dispersive Drude graphene sheet spectra](img/thin_sheet_salisbury_reflection.png)

**Limits & failure modes.**
- *Axis-aligned grid plane required for zero-thickness exactness.* If `position` does not coincide with a primary grid node along the normal axis, `add_sheet` emits a `UserWarning` and snaps to the nearest grid plane $`w_{k_0}`$ ($`O(\Delta_\perp)`$ position shift). Use `GridFIT3D(..., snap_points=...)` to place a grid plane at the exact sheet coordinate.
- *High-frequency Drude plasma stability.* While pure ohmic sheet conductivity $`\sigma_s`$ and Debye poles are unconditionally stable under Crank–Nicolson averaging, explicit second-order Drude/Lorentz poles require $`\omega_{p,\text{eff}}\Delta t = (\omega_{p,s}/\sqrt{\tilde{L}_\perp})\Delta t < 2\sqrt{1 - C^2}`$; `add_sheet` checks this via `_check_dispersive_stable` and raises `ValueError` if a smaller `dt` or `cfln` is needed.
- *Skin-effect SIBC band of validity.* The 1-pole narrowband model (`n_poles=1`) has $`|Z_s| \propto \omega^{-1}`$ for $`\omega \gg \omega_0`$ and $`\text{const}`$ for $`\omega \ll \omega_0`$, so it is accurate to $`< 5\%`$ only within $`\approx \pm 15\%`$ of $`f_0`$; for broadband pulses use `f_range=(fmin, fmax)` with `n_poles >= 3`. Within the $`\mathbf{J}_s = \sigma_s \mathbf{E}_t`$ sheet topology, a thin metal trace carries the sum of the top and bottom surface currents (symmetric shunt admittance) without blocking direct transmission through the sheet plane; modelling an opaque finite-thickness shield requires either two sheets separated by a PEC core or `sigma_s='pec'`.


### Thin wires

A straight or bent wire of radius $`a \ll \Delta_\perp`$ running along primary grid edges has radial electric and azimuthal magnetic fields that vary as $`1/\rho`$ inside the four cells surrounding the wire:

```math
H_\phi(\rho) \simeq \frac{I}{2\pi\rho}, \qquad
E_\rho(\rho) \simeq \frac{q'}{2\pi\varepsilon\,\rho}, \qquad
a \le \rho \lesssim \Delta_\perp .
```

Simply setting $`E_z = 0`$ on the wire edges ignores the $`\ln(\Delta_\perp/a)`$ magnetic flux and radial electric voltage stored between $`\rho = a`$ and $`\rho = \Delta_\perp/2`$, making the simulated wire behave as if it had an effective radius $`a_{\text{eff}} \approx 0.20\,\Delta_\perp`$ independent of $`a`$ (`wakis.subcell`, `solver.add_thin_wire`, example `examples/010_thin_sheets_and_wires.py`, test `tests/test_058_thin_sheets_and_wires.py`).

**Contour-path / in-cell inductance derivation and symmetric FIT Hodge form.** Consider a wire segment along the $`z`$ axis at transverse node $`(x_i, y_j)`$ with radius $`a < \tfrac{1}{2}\min(\Delta x, \Delta y)`$. Integrating Faraday's law over the primary face $`A_{y;i,j,k} = [x_i, x_{i+1}] \times [z_k, z_{k+1}]`$ with $`E_z(x_i, y_j, z) = 0`$ on the wire surface $`\rho = a`$ gives [Umashankar, Beker & Taflove, 1987; Taflove & Hagness, Ch. 10]:

```math
\mu\,\frac{\partial}{\partial t}\int_a^{\Delta x}\! H_y(\rho)\,\Delta z\,d\rho
= \Delta z\,\big[E_z(\Delta x) - 0\big] + \int_a^{\Delta x}\!\big[E_x(z_k) - E_x(z_{k+1})\big]\,d\rho .
```

Substituting the quasi-static profile $`H_y(\rho) = H_y(\Delta x/2)\,\frac{\Delta x/2}{\rho}`$ into the flux integral yields

```math
\int_a^{\Delta x}\! H_y(\rho)\,d\rho
= H_y(\Delta x/2)\,\frac{\Delta x}{2}\ln\!\left(\frac{\Delta x}{a}\right)
= m_x\,\Delta x\,H_y(\Delta x/2),
\qquad
m_x = \frac{1}{2}\ln\!\left(\frac{\Delta x}{a}\right) .
```

In FIT operator language [Noda & Yokoyama, 2002], this contour-path integral is equivalent to multiplying the permeability on the four circulating magnetic faces around each wire segment ($`H_u(i, j, k)`$, $`H_u(i, j-1, k)`$, $`H_v(i, j, k)`$, $`H_v(i-1, j, k)`$) by $`m = \tfrac{1}{2}\ln(\Delta_\perp/a)`$, i.e. scaling their inverse permeability entries in `imu` (and the corresponding rows of `tDsiDmuiDaC`) by

```math
\mathrm{imu}_{\text{loop}} \;\leftarrow\; \frac{\mathrm{imu}_{\text{loop}}}{m},
\qquad
m = \frac{1}{2}\ln\!\left(\frac{\Delta_\perp}{a}\right) .
```

Similarly, integrating Gauss's law / the radial voltage $`\int_a^{\Delta_\perp} E_\rho(\rho)\,d\rho = m\,\Delta_\perp\,E_\rho(\Delta_\perp/2)`$ along the non-wire primary $`\mathbf{E}`$ edges incident to a wire node of degree $`d`$ ($`d = 2`$ at interior and $`90^\circ`$-bend nodes, $`d = 1`$ at wire ends where the axial fringe field enhances the tip capacitance by a factor of 2, and $`d \ge 3`$ at multi-wire junctions) scales their inverse permittivity `ieps` by [Noda & Yokoyama, 2002; Railton & Holland, 1990]

```math
\mathrm{ieps}_{\text{node}} \;\leftarrow\; w_{\text{node}}\,\mathrm{ieps}_{\text{node}},
\qquad
w_{\text{node}} = \frac{2}{d}\,m = \frac{1}{d}\ln\!\left(\frac{\Delta_\perp}{a}\right) .
```

To prevent the increased `ieps` at wire ends ($`d = 1`$, where $`w_{\text{node}} = 2m > m`$) from raising the local numerical wave speed above $`c_0`$ and violating the vacuum Courant limit, the four magnetic faces containing each scaled node edge have their `imu` bounded by $`\mathrm{imu} \leftarrow \min(\mathrm{imu},\,\mathrm{imu}_0 / w_{\text{node}})`$, so $`(\mu_{\text{eff}}\varepsilon_{\text{eff}})^{-1/2} \le c_0`$ everywhere and the standard solver time step $`\Delta t`$ stays stable without reduction.

**Lossy wires and lumped/delta-gap feeds.**
- *PEC vs lossy wire segments:* On active wire segments, `material='pec'` sets `ieps = 0` and `E = 0`. Passing `sigma` [S/m] or `R_per_m` [$`\Omega`$/m] (`R_per_m = 1 / (pi * a**2 * sigma)`) registers a semi-implicit conductive ADE update with weight $`\mathrm{itA}_e`$ and conductance per unit length $`G' = 1 / R_{\text{per\_m}}`$ [S$`\cdot`$m], which adds the wire resistance $`R\,\Delta z = R'\,\Delta z`$ in parallel with the cell capacitance while keeping the $`\ln(\Delta_\perp/a)`$ magnetic inductance around the wire.
- *Delta-gap / lumped feeds (`wakis.lumped`):* A `LumpedPort` or `LumpedElement` placed on a wire segment (either passed via `gap=port` in `solver.add_thin_wire` or attached automatically when `port._set_edges(solver)` runs via `solver._reopen_thin_wire_edges`) leaves `ieps` at its background value on the gap edge while preserving the thin-wire magnetic Hodge scaling $`1/m`$ on the four circulating $`\mathbf{H}`$ faces around the gap.

**Validation** (`tests/test_058_thin_sheets_and_wires.py`, `examples/010_thin_sheets_and_wires.py`):
- *Half-wave dipole input impedance vs Hallén MoM (`wakis.analytic.thin_wire.hallen_dipole`):* For a dipole of length $`L = 0.48\,\lambda_0`$ at $`f_0 = 1\text{ GHz}`$ ($`N_{\text{seg}} = 15`$, $`\Delta x = \Delta y = \Delta z = L/15`$) at two subcell radii $`a = \Delta/10`$ ($`\Omega = 2\ln(L/a) = 10.02`$) and $`a = \Delta/50`$ ($`\Omega = 13.24`$):
  - First resonance ($`\operatorname{Im}Z_{\text{in}} = 0`$): $`f_{\text{res}}(\Delta/10) = 0.9800\text{ GHz}`$ (Hallén MoM: $`0.9700\text{ GHz}`$, $`1.0\%`$ diff) and $`f_{\text{res}}(\Delta/50) = 0.9925\text{ GHz}`$ (Hallén MoM: $`0.9950\text{ GHz}`$, $`0.25\%`$ diff), capturing the upward resonance shift as the wire becomes thinner.
  - Input impedance at $`f_0 = 1.0\text{ GHz}`$: $`Z_{\text{FIT}}(\Delta/50) = 78.7 + 5.9j\ \Omega`$ vs Hallén MoM $`73.2 + 5.9j\ \Omega`$; reactance slope $`dX_{\text{in}}/df`$ increases by $`1.49\times`$ from $`a = \Delta/10`$ to $`a = \Delta/50`$ (MoM: $`1.45\times`$).
  - *Mutation check:* Setting `correction=False` (zeroing `ieps` on the wire without the $`\ln(\Delta/a)`$ Hodge correction) makes $`Z_{\text{in}}(f)`$ completely independent of $`a`$ ($`\|Z(\Delta/50) - Z(\Delta/10)\|_\infty = 0`$) and shifts the apparent resonance to $`0.925\text{ GHz}`$ (corresponding to the fat staircase radius $`a_{\text{eff}} \approx 0.20\,\Delta`$).
  - *Grid convergence:* Refining a fixed physical wire ($`a = 0.5\text{ mm}`$, $`L = 0.48\,\lambda_0`$) from $`N_{\text{seg}} = 9`$ to $`N_{\text{seg}} = 15`$ reduces the relative $`L^2`$ error $`\|Z_{\text{FIT}} - Z_{\text{MoM}}\|_2 / \|Z_{\text{MoM}}\|_2`$ over $`0.88`$–$`1.12\text{ GHz}`$ from $`0.172`$ to $`0.123`$.
- *Discrete energy and exact adjoint:* In a closed PEC cavity containing a lossless sheet and a PEC thin wire, the integer-time leapfrog energy invariant $`\widetilde{W}^n = \tfrac{1}{2}\langle \mathbf{E}^n, \boldsymbol{\varepsilon}\mathbf{E}^n\rangle + \tfrac{1}{2}\langle \mathbf{H}^{n-1/2}, \boldsymbol{\mu}\mathbf{H}^{n+1/2}\rangle`$ is conserved to $`< 10^{-14}`$ relative, and decays monotonically at every step when the sheet and wire are lossy (`test_energy_conservation_and_decay`). Because `add_sheet` and `add_thin_wire` modify only the linear Hodge diagonals (`ieps`, `imu`) and the linear `_dispersive_groups` ADE state, `AdjointStepper` satisfies the dot-product identity $`\langle \mathbf{U}\mathbf{x}, \mathbf{y}\rangle = \langle \mathbf{x}, \mathbf{U}^H\mathbf{y}\rangle`$ to $`\sim 10^{-15}`$ with a dispersive sheet, a thin wire, and a lumped RLC load on the wire all active simultaneously, and `AdjointSimulation.vjp` matches central finite differences ($`h = 10^{-4}`$) of a `DFTMonitor` objective with respect to a `MaterialGrid` design region next to a dispersive sheet to $`< 10^{-7}`$ relative (`test_adjoint_dot_product_and_fd_gradient`).

![Thin-wire dipole input resistance and reactance vs Hallén MoM for two subcell radii](img/thin_wire_dipole_impedance.png)

**Limits & failure modes.**
- *Radius range $`0 < a < \Delta_\perp / 2`$ (recommended $`10^{-4}\Delta_\perp \lesssim a \lesssim 0.25\,\Delta_\perp`$).* At $`a = \Delta_\perp/e^2 \approx 0.135\,\Delta_\perp`$, $`m = \tfrac{1}{2}\ln(\Delta_\perp/a) = 1`$ (the uncorrected grid-edge wire). For $`a \ge 0.5\,\Delta_\perp`$ the logarithm $`\ln(\Delta_\perp/a)`$ is non-positive or smaller than the cell half-width and `add_thin_wire` raises `ValueError`; fat wires with $`a \gtrsim 0.3\,\Delta_\perp`$ should be modelled as resolved/conformal 3D conductors instead.
- *Axis-aligned grid-edge segments only.* Each segment of `points` must lie along the $`x`$, $`y`$, or $`z`$ axis; oblique wires not aligned with grid lines require staircase approximation or an unstructured mesh.
- *Single-cell delta-gap feed capacitance.* Driving a thin wire across one grid cell of length $`\Delta z`$ imposes a gap of width $`\Delta z`$; for very fine grids ($`\Delta z \to 0`$ at fixed $`a`$), the knife-edge gap capacitance $`C_{\text{gap}} \sim \varepsilon_0 a \ln(a/\Delta z)`$ grows slowly unless the excitation is distributed over a fixed physical gap length [Taflove & Hagness, §10.4].

References:
- K. R. Umashankar, B. Beker and A. Taflove, "Calculation and experimental validation of induced currents on coupled wires in an arbitrary shaped cavity", *IEEE Trans. Antennas Propag.* **35**, 1248–1257 (1987), [doi:10.1109/TAP.1987.1144000](https://doi.org/10.1109/TAP.1987.1144000).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House, Ch. 10 (2005).
- T. Noda and S. Yokoyama, "Thin wire representation in finite difference time domain surge simulation", *IEEE Trans. Power Del.* **17**, 840–847 (2002), [doi:10.1109/TPWRD.2002.1022813](https://doi.org/10.1109/TPWRD.2002.1022813).
- C. J. Railton and R. Holland, "The treatment of thin wires in the FDTD method", *IEEE Trans. Antennas Propag.* **38**, 1112–1119 (1990).
- G. W. Hanson, "Dyadic Green's functions and guided surface waves for a surface conductivity model of graphene", *J. Appl. Phys.* **103**, 064302 (2008), [doi:10.1063/1.2891452](https://doi.org/10.1063/1.2891452).


### Active gain media and four-level laser dynamics (`wakis.gain`)

Active optical amplifiers and lasers require coupling Maxwell's equations in the time domain to the non-equilibrium population kinetics of the gain medium so that population inversion, gain saturation, mode competition, relaxation oscillations, and spatial hole burning emerge self-consistently without linear negative-conductance blow-up. `wakis.gain` (`FourLevelGain`, `SaturableGain`, `solver.add_gain_material`, example `examples/012_fabry_perot_laser.py`, test `tests/test_063_gain_media.py`) implements two auxiliary differential equation (ADE) models coupled to `SolverFIT3D` using the same capture-before / update-after electric-field hook architecture as `wakis.dispersive`.

**Four-level two-electron atomic system (`FourLevelGain`).** Following S.-H. Chang and A. Taflove, *Opt. Express* **12**(16), 3827–3833 (2004), [doi:10.1364/OPEX.12.003827](https://doi.org/10.1364/OPEX.12.003827) [Eqs. (3)–(5); see also Nagra & York, 1998], each atom has four electronic energy levels $`E_0 < E_1 < E_2 < E_3`$ with level population densities $`N_0(\mathbf{r}, t), N_1(\mathbf{r}, t), N_2(\mathbf{r}, t), N_3(\mathbf{r}, t)`$ [m$`^{-3}`$]. Two dipole transitions are coupled to the macroscopic electric field $`\mathbf{E}(\mathbf{r}, t)`$: the lasing transition $`1 \leftrightarrow 2`$ at resonance angular frequency $`\omega_a = (E_2 - E_1)/\hbar`$ and homogeneous dephasing rate $`\gamma_a`$ [rad/s], and the optional pump transition $`0 \leftrightarrow 3`$ at $`\omega_b = (E_3 - E_0)/\hbar`$ and dephasing rate $`\gamma_b`$. Their macroscopic polarization densities $`\mathbf{P}_a`$ and $`\mathbf{P}_b`$ [C/m$`^2`$] satisfy damped harmonic oscillator equations driven by the instantaneous population differences $`(N_1 - N_2)`$ and $`(N_0 - N_3)`$:

```math
\frac{\partial^2 \mathbf{P}_a}{\partial t^2} + \gamma_a \frac{\partial \mathbf{P}_a}{\partial t} + \omega_a^2 \mathbf{P}_a = \kappa_a \big(N_1 - N_2\big)\,\mathbf{E}, \qquad
\frac{\partial^2 \mathbf{P}_b}{\partial t^2} + \gamma_b \frac{\partial \mathbf{P}_b}{\partial t} + \omega_b^2 \mathbf{P}_b = \kappa_b \big(N_0 - N_3\big)\,\mathbf{E},
```

where the classical radiative oscillator coupling constants are

```math
\kappa_a = \frac{6\pi\varepsilon_0 c^3}{\omega_a^2 \tau_{21}}, \qquad
\kappa_b = \frac{6\pi\varepsilon_0 c^3}{\omega_b^2 \tau_{30}} \qquad \left[\text{C}^2 / (\text{kg}\cdot\text{m}^3)\right].
```

The population densities evolve according to the coupled four-level rate equations with external pumping rate $`W_p`$ [s$`^{-1}`$] ($`0 \to 3`$), nonradiative/spontaneous decay lifetimes $`\tau_{32}, \tau_{30}, \tau_{21}, \tau_{10}`$ [s], and field-driven stimulated/absorption transition rates $`\frac{1}{\hbar\omega_a}\mathbf{E}\cdot\frac{\partial\mathbf{P}_a}{\partial t}`$ and $`\frac{1}{\hbar\omega_b}\mathbf{E}\cdot\frac{\partial\mathbf{P}_b}{\partial t}`$:

```math
\begin{aligned}
\frac{\partial N_3}{\partial t} &= W_p N_0 - \left(\frac{1}{\tau_{32}} + \frac{1}{\tau_{30}}\right) N_3 + \frac{1}{\hbar\omega_b}\,\mathbf{E}\cdot\frac{\partial \mathbf{P}_b}{\partial t}, \\[4pt]
\frac{\partial N_2}{\partial t} &= \frac{N_3}{\tau_{32}} - \frac{N_2}{\tau_{21}} + \frac{1}{\hbar\omega_a}\,\mathbf{E}\cdot\frac{\partial \mathbf{P}_a}{\partial t}, \\[4pt]
\frac{\partial N_1}{\partial t} &= \frac{N_2}{\tau_{21}} - \frac{N_1}{\tau_{10}} - \frac{1}{\hbar\omega_a}\,\mathbf{E}\cdot\frac{\partial \mathbf{P}_a}{\partial t}, \\[4pt]
\frac{\partial N_0}{\partial t} &= \frac{N_1}{\tau_{10}} + \frac{N_3}{\tau_{30}} - W_p N_0 - \frac{1}{\hbar\omega_b}\,\mathbf{E}\cdot\frac{\partial \mathbf{P}_b}{\partial t} .
\end{aligned}
```

When `pauli_exclusion=True` [Chang & Taflove 2004, Eqs. (5a)–(5d)], each relaxation or pumping transition $`i \to j`$ is multiplied by the Pauli blocking factor $`(1 - N_j / N_{\text{site}})`$. Summing the four rate equations gives $`\frac{\partial}{\partial t}(N_0 + N_1 + N_2 + N_3) = 0`$ identically: total atomic density $`N_{\text{total}} = \sum_{i=0}^3 N_i`$ is an exact local invariant.

**Susceptibility, sign convention, and steady-state gain saturation.** In Wakis's engineering phasor convention $`\exp(+i\omega t)`$ ($`\partial_t \leftrightarrow +i\omega`$), a frozen population state $`(N_0, N_1, N_2, N_3)`$ yields the complex relative permittivity

```math
\varepsilon_r(\omega) = \varepsilon_\infty + \chi_a(\omega) + \chi_b(\omega) + \frac{\sigma}{i\omega\varepsilon_0}, \qquad
\chi_a(\omega) = \frac{(\kappa_a / \varepsilon_0)\,(N_1 - N_2)}{\omega_a^2 - \omega^2 + i\gamma_a\omega} .
```

- *Unpumped / normal population ($`N_1 > N_2`$):* $`\operatorname{Im}\chi_a(\omega) < 0`$, so $`\mathbf{E}\cdot\dot{\mathbf{P}}_a > 0`$ (the field loses energy to the medium while promoting atoms $`1 \to 2`$), matching a passive `wakis.dispersive.Lorentz` pole with $`\Delta\varepsilon_a = \kappa_a(N_1 - N_2)/(\varepsilon_0\omega_a^2) > 0`$.
- *Population inversion ($`\Delta N_a \equiv N_2 - N_1 > 0`$):* $`\operatorname{Im}\chi_a(\omega) > 0`$, so $`\mathbf{E}\cdot\dot{\mathbf{P}}_a < 0`$ (stimulated emission amplifies the field while depleting $`N_2 \to N_1`$). At line centre $`\omega = \omega_a`$ ($`|\chi_a| \ll \varepsilon_\infty`$), the power gain coefficient $`g(\omega_a) = 2\operatorname{Im}k(\omega_a)`$ is

```math
g(\omega_a) = \sigma_{21}\,\Delta N_a, \qquad
\sigma_{21} = \frac{\kappa_a}{\varepsilon_0 c \sqrt{\varepsilon_\infty}\,\gamma_a} = \frac{6\pi c^2}{\sqrt{\varepsilon_\infty}\,\omega_a^2 \tau_{21} \gamma_a} \quad [\text{m}^2].
```

Under continuous-wave illumination of cycle-averaged optical intensity $`I = \tfrac{1}{2}c\varepsilon_0\sqrt{\varepsilon_\infty}|\mathbf{E}_0|^2`$ [W/m$`^2`$] at $`\omega_a`$, the cycle-averaged stimulated transition rate is $`W_{\text{stim}} = \sigma_{21} I / (\hbar\omega_a)`$, and the steady state of the four-level rate equations gives homogeneous saturation (`FourLevelGain.steady_state_inversion`, `FourLevelGain.saturation_intensity`):

```math
\Delta N_a(W_p, I) = \frac{\Delta N_a(W_p, 0)}{1 + I / I_{\text{sat}}}, \qquad
\Delta N_a(W_p, 0) = N_{\text{total}}\,\frac{W_p (\tau_3 / \tau_{32})(\tau_{21} - \tau_{10})}{1 + W_p\tau_3\big[1 + (\tau_{10} + \tau_{21})/\tau_{32}\big]},
```

with $`\tau_3^{-1} = \tau_{32}^{-1} + \tau_{30}^{-1}`$ and effective saturation intensity

```math
I_{\text{sat}} = \frac{\hbar\omega_a}{\sigma_{21}\,\tau_{\text{sat}}}, \qquad
\tau_{\text{sat}} = \tau_{21}\,\frac{1 + W_p\tau_3(1 + \tau_{10}/\tau_{32})}{1 + W_p\tau_3\big[1 + (\tau_{10} + \tau_{21})/\tau_{32}\big]}
\;\xrightarrow{\tau_{10},\tau_{32} \ll \tau_{21}}\; \frac{\tau_{21}}{1 + W_p\tau_{21}} .
```

Population inversion ($`\Delta N_a > 0`$) requires $`\tau_{21} > \tau_{10}`$ (upper lasing level lifetime longer than lower lasing level lifetime).

**Saturable-gain Lorentz model (`SaturableGain`).** For teaching and reduced-order amplifier studies where full four-level population dynamics are not required, `SaturableGain(omega_0, gamma, g0, I_sat)` integrates a single Lorentz polarization whose oscillator strength saturates homogeneously with the local optical intensity $`I(\mathbf{r}, t)`$ [Siegman, 1986, Chs. 2, 7]:

```math
\frac{\partial^2 \mathbf{P}}{\partial t^2} + \gamma \frac{\partial \mathbf{P}}{\partial t} + \omega_0^2 \mathbf{P}
= \varepsilon_0\,\frac{\Delta\varepsilon_0\,\omega_0^2}{1 + I / I_{\text{sat}}}\,\mathbf{E}, \qquad
\Delta\varepsilon_0 = -\frac{c\sqrt{\varepsilon_\infty}\,\gamma\,g_0}{\omega_0^2},
```

coupled to the cycle-averaging low-pass intensity filter $`\tau_I \frac{\partial I}{\partial t} + I = c\varepsilon_0\sqrt{\varepsilon_\infty}|\mathbf{E}(\mathbf{r}, t)|^2`$ (default $`\tau_I = 5 \times 2\pi/\omega_0`$, suppressing $`2\omega_0`$ carrier-wave ripple). A monochromatic plane wave propagating along $`+z`$ through a homogeneous saturable slab of length $`L`$ obeys $`dI/dz = g_0 I / (1 + I/I_{\text{sat}})`$, whose exact integral is given in closed form by the principal Lambert $`W_0`$ branch (`amplified_intensity`):

```math
\ln\!\left(\frac{I_{\text{out}}}{I_{\text{in}}}\right) + \frac{I_{\text{out}} - I_{\text{in}}}{I_{\text{sat}}} = g_0 L
\quad\Longleftrightarrow\quad
I_{\text{out}} = I_{\text{sat}}\,W_0\!\left(\frac{I_{\text{in}}}{I_{\text{sat}}}\,\exp\!\left(\frac{I_{\text{in}}}{I_{\text{sat}}} + g_0 L\right)\right) .
```

**Time-level centering, half-step coupling, and $`O(\Delta t^2)`$ discretization.** On the Yee/FIT time grid, magnetic fluxes $`\mathbf{H}^{n-1/2}`$ live at half-integer times $`t^{n-1/2} = (n - \tfrac{1}{2})\Delta t`$, whereas electric voltages $`\mathbf{E}^n`$, normalized polarizations $`\mathbf{p}_{a,b}^n = \mathbf{P}_{a,b}^n / \varepsilon_0`$, populations $`\mathbf{N}^n = (N_0^n, N_1^n, N_2^n, N_3^n)^T`$, and filtered intensity $`I^n`$ are collocated at integer times $`t^n = n\Delta t`$. Within each solver step $`n \to n+1`$:

1. *Faraday update centred at $`t^n`$:* $`\mathbf{H}^{n-1/2} \to \mathbf{H}^{n+1/2}`$ from $`\nabla \times \mathbf{E}^n`$.
2. *Polarization update centred at $`t^n`$:* Using second-order central differences for $`\partial_t^2 \mathbf{p}`$ and $`\partial_t \mathbf{p}`$,
   ```math
   \mathbf{p}_a^{n+1} = \alpha_a \mathbf{p}_a^n + \xi_a \mathbf{p}_a^{n-1} + \zeta_{a,0}\big(N_1^n - N_2^n\big)\,\mathbf{E}^n,
   ```
   with
   ```math
   \alpha_a = \frac{2 - (\omega_a\Delta t)^2}{1 + \tfrac{1}{2}\gamma_a\Delta t}, \qquad
   \xi_a = \frac{\tfrac{1}{2}\gamma_a\Delta t - 1}{1 + \tfrac{1}{2}\gamma_a\Delta t}, \qquad
   \zeta_{a,0} = \frac{(\kappa_a / \varepsilon_0)\,\Delta t^2}{1 + \tfrac{1}{2}\gamma_a\Delta t},
   ```
   and identically for $`\mathbf{p}_b^{n+1}`$ (or $`\zeta_0 / (1 + I^n/I_{\text{sat}})`$ for `SaturableGain`). The discrete susceptibility realized by this stencil at frequency $`\omega`$ (`FourLevelGain.chi_discrete`, `SaturableGain.chi_discrete`) is
   ```math
   \chi_{a,d}(\omega, \Delta t) = \frac{(\kappa_a / \varepsilon_0)\,(N_1 - N_2)}{\omega_a^2 - \widetilde{\omega}^2 + i\gamma_a \frac{\sin(\omega\Delta t)}{\Delta t}}, \qquad
   \widetilde{\omega} = \frac{2}{\Delta t}\sin\!\left(\frac{\omega\Delta t}{2}\right) = \omega + O(\Delta t^2) .
   ```
3. *Ampère update centred at the half-step $`t^{n+1/2}`$:* With edge fill fraction $`w_e \in (0, 1]`$, effective high-frequency permittivity $`\varepsilon_{e} = (1 - w_e)\varepsilon_{\text{bg}} + w_e\varepsilon_\infty`$, and semi-implicit conductivity $`\hat{\sigma}_e = \tfrac{1}{2}w_e\sigma\Delta t / \varepsilon_0`$, the non-dispersive step $`E_e^*`$ is corrected locally via
   ```math
   E_e^{n+1} = \frac{\varepsilon_{s,e}\big(E_e^* - E_e^n\big) + (\varepsilon_e - \hat{\sigma}_e)E_e^n - w_e\big(p_{a,e}^{n+1} - p_{a,e}^n\big) - w_e\big(p_{b,e}^{n+1} - p_{b,e}^n\big)}{\varepsilon_e + \hat{\sigma}_e} .
   ```
4. *Population rate update centred at the half-step $`t^{n+1/2}`$:* Evaluating the electric field and polarization current at $`t^{n+1/2}`$,
   ```math
   \mathbf{E}^{n+1/2} = \frac{\mathbf{E}^{n+1} + \mathbf{E}^n}{2}, \qquad
   \left.\frac{\partial \mathbf{P}_a}{\partial t}\right|^{n+1/2} = \varepsilon_0\,\frac{\mathbf{p}_a^{n+1} - \mathbf{p}_a^n}{\Delta t}, \qquad
   S_a^{n+1/2} = \frac{1}{\hbar\omega_a}\,\mathbf{E}^{n+1/2}\cdot\left.\frac{\partial \mathbf{P}_a}{\partial t}\right|^{n+1/2},
   ```
   the linear relaxation/pumping matrix $`\mathbf{M}`$ ($`\mathbf{1}^T\mathbf{M} = \mathbf{0}`$) is integrated by the second-order Crank–Nicolson trapezoidal rule:
   ```math
   \left(\mathbf{I} - \frac{\Delta t}{2}\mathbf{M}\right)\mathbf{N}^{n+1}
   = \left(\mathbf{I} + \frac{\Delta t}{2}\mathbf{M}\right)\mathbf{N}^n + \Delta t\,\mathbf{S}^{n+1/2}, \qquad
   \mathbf{S}^{n+1/2} = \begin{pmatrix} -S_b^{n+1/2} \\ -S_a^{n+1/2} \\ +S_a^{n+1/2} \\ +S_b^{n+1/2} \end{pmatrix} .
   ```
   Because $`\mathbf{1}^T\mathbf{M} = \mathbf{0}`$ and $`\mathbf{1}^T\mathbf{S}^{n+1/2} = 0`$, left-multiplying by $`\mathbf{1}^T`$ gives $`\mathbf{1}^T\mathbf{N}^{n+1} = \mathbf{1}^T\mathbf{N}^n = N_{\text{total}}`$ to machine precision at every step, and the precomputed $`4\times 4`$ propagators $`\mathbf{A}_{\text{rate}} = (\mathbf{I} - \tfrac{1}{2}\Delta t\mathbf{M})^{-1}(\mathbf{I} + \tfrac{1}{2}\Delta t\mathbf{M})`$ and $`\mathbf{B}_{\text{rate}} = \Delta t(\mathbf{I} - \tfrac{1}{2}\Delta t\mathbf{M})^{-1}`$ advance all gain cells in a single vectorized matrix product. In a closed PEC domain with $`\sigma = 0`$, the discrete leapfrog electromagnetic energy $`W_{\text{EM}}^n = \tfrac{1}{2}\sum\varepsilon_0\varepsilon_e (E^n)^2\Delta V_E + \tfrac{1}{2}\sum\mu_0\mu_r H^{n-1/2}H^{n+1/2}\Delta V_H`$ satisfies the exact per-step identity
   ```math
   \frac{W_{\text{EM}}^{n+1} - W_{\text{EM}}^n}{\Delta t}
   + \sum_e w_e \Delta V_{E,e}\,\mathbf{E}_e^{n+1/2}\cdot\left.\frac{\partial \mathbf{P}_e}{\partial t}\right|^{n+1/2} = 0
   ```
   to machine round-off ($`\sim 10^{-15}`$).

**1D Fabry–Pérot laser threshold, relaxation oscillations, and spatial hole burning.** In a Fabry–Pérot resonator of active length $`L_{\text{cav}}`$ bounded by mirrors of power reflectances $`R_1`$ and $`R_2`$ (such as quarter-wave distributed Bragg reflectors `dbr_reflectance`), round-trip amplitude balance $`\sqrt{R_1 R_2}\exp(g_{\text{th}} L_{\text{cav}}) = 1`$ sets the threshold power gain coefficient and threshold inversion (`fabry_perot_threshold_gain`, `FourLevelGain.threshold_pump_rate`):

```math
g_{\text{th}} = \frac{1}{2 L_{\text{cav}}}\ln\!\left(\frac{1}{R_1 R_2}\right) + \alpha_{\text{int}}, \qquad
\Delta N_{\text{th}} = \frac{g_{\text{th}}}{\sigma_{21}} .
```

Above threshold ($`r \equiv \Delta N_0(W_p)/\Delta N_{\text{th}} > 1`$), stimulated emission clamps the modal gain at $`g_{\text{th}}`$ after a train of damped relaxation oscillations at angular frequency $`\omega_{\text{RO}} \simeq \sqrt{(r - 1)/(\tau_p \tau_{\text{sat}})}`$:
- *Spatially homogenized saturation (`spatial_averaging=True`, fast carrier diffusion):* the inversion is uniform across the cavity and clamps at $`\Delta N_{\text{ss}} = \Delta N_{\text{th}}`$, giving normalized intracavity intensity $`s(r) = I_{\text{tot}}/I_{\text{sat}} = r - 1`$.
- *Local standing-wave saturation (`spatial_averaging=False`, default):* the standing-wave mode profile $`I(z) = 2 I_{\text{tot}}\sin^2(kz)`$ burns periodic spatial holes at the field antinodes while leaving the nodes undepleted:
  ```math
  \Delta N(z) = \frac{\Delta N_0(W_p)}{1 + 2 s \sin^2(kz)}, \qquad
  \Delta N_{\text{th}} = \frac{1}{\pi}\int_0^\pi \Delta N(z)\,2\sin^2\theta\,d\theta = \frac{\Delta N_0(W_p)}{s}\left(1 - \frac{1}{\sqrt{1 + 2s}}\right),
  ```
  which solves in closed form to (`fabry_perot_laser_output`, [Siegman, 1986, §8.3])
  ```math
  s(r) = \frac{4r - 1 - \sqrt{8r + 1}}{4}, \qquad
  \frac{\langle\Delta N(z)\rangle_z}{\Delta N_{\text{th}}} = \frac{r}{\sqrt{1 + 2s(r)}} = \frac{1 + \sqrt{8r + 1}}{4} \quad (r \ge 1) .
  ```
  For a symmetric cavity ($`R_1 = R_2 = R`$), the single-side output intensity exiting each mirror is $`I_{\text{out}} = \tfrac{1}{2}\ln(1/R)\,s(r)\,I_{\text{sat}}`$.

**Validation** (`tests/test_063_gain_media.py`, `examples/012_fabry_perot_laser.py`):
1. *Unpumped ground-state absorption (`test_ground_state_passive_lorentz`):* With $`W_p = 0`$ and all atoms in the lower level of the active transition, `FourLevelGain` and `SaturableGain` match the continuous $`\varepsilon(\omega)`$ and discrete $`\varepsilon_d(\omega, \Delta t)`$ of `wakis.dispersive.Lorentz` to $`1.8\times 10^{-15}`$, produce identical 3D FIT slab reflectance/transmittance time series to machine precision ($`< 10^{-13}`$), and agree with the analytic Fabry–Pérot slab formulas to $`< 5\times 10^{-3}`$ in $`T(f)`$.
2. *Small-signal single-pass amplification (`test_small_signal_gain_slab`):* In a pumped $`L = 4\ \mu\text{m}`$ slab at $`f_0 = 300\text{ THz}`$ ($`W_p = 5\times 10^8\text{ s}^{-1}`$, $`\Delta N_{\text{ss}} = 2.608\times 10^{22}\text{ m}^{-3}`$, $`g_0 = 2.198\times 10^5\text{ m}^{-1}`$, $`\exp(g_0 L) = 2.409`$), the 3D FIT single-pass power gain $`G_{\text{FIT}} = 2.412`$ and internal exponential growth rate $`g_{0,\text{FIT}} = 2.202\times 10^5\text{ m}^{-1}`$ agree with the analytic rate-equation inversion to $`0.15\%`$ ($`1.45\times 10^{-3}`$ relative error); setting $`W_p = 0`$ gives $`G = 1.000000`$.
3. *Standalone rate equations (`test_rate_equations_conservation_and_steady_state`):* For both linear and Pauli-blocked kinetics, $`\sum_{i=0}^3 N_i(t) = N_{\text{total}}`$ is conserved to $`< 10^{-14}`$ relative over 1200 steps, populations converge to `steady_state_populations()` to $`< 10^{-9}`$, and the global truncation error scales at order $`p = 2.00`$ ($`O(\Delta t^2)`$).
4. *Homogeneous saturation law (`test_saturation_law`):* Across two decades of input intensity $`I_{\text{in}}/I_{\text{sat}} \in [0.02, 5.0]`$, the steady-state 3D FIT output intensity of both `SaturableGain` and `FourLevelGain` matches the exact Lambert-$`W`$ curve `amplified_intensity` to $`0.01\%`$–$`0.49\%`$.
5. *1D DBR Fabry–Pérot laser (`test_fabry_perot_laser`, `examples/012_fabry_perot_laser.py`):* For an $`L_{\text{cav}} = 1.2\ \mu\text{m}`$ cavity ($`\lambda_0 = 1.2\ \mu\text{m}`$, $`f_0 = 249.83\text{ THz}`$, $`\Delta z = 25\text{ nm} = \lambda_0/48`$) bounded by 3-layer $`(H L H)`$ quarter-wave DBR mirrors ($`n_H = 2.0`$, $`d_H = 6\Delta z`$; $`n_L = 1.0`$, $`d_L = 12\Delta z`$; $`R = (15/17)^2 = 0.77855`$, $`g_{\text{th}} = 2.086\times 10^5\text{ m}^{-1}`$, $`W_{p,\text{th}} = 1.578\times 10^8\text{ s}^{-1}`$):
   - Cold-cavity ringdown gives $`f_{\text{cav}} = 249.46\text{ THz}`$ ($`0.15\%`$ from $`f_0`$) and $`Q_{\text{cold}} = 34.71`$.
   - Below threshold ($`W_p / W_{p,\text{th}} \in \{0, 0.5, 0.9\}`$), the seed pulse decays to $`I_{\text{out}} < 10^{-10}\text{ W/m}^2`$.
   - Above threshold ($`W_p / W_{p,\text{th}} \in \{1.5, 2.0, 2.5, 3.0\}`$), the cavity lases at $`f_{\text{lase}} = f_{\text{cav}}`$ after damped relaxation oscillations, clamping the homogenized inversion at $`\Delta N_{\text{ss}} / \Delta N_{\text{th}} \in [0.996, 1.019]`$ and matching `fabry_perot_laser_output` to $`< 5\%`$ in both the standing-wave spatial-hole-burning regime ($`R^2 > 0.999`$ linear L–I correlation) and the homogenized regime.
6. *Discrete energy accounting (`test_energy_accounting`):* In a closed PEC cavity with gain off ($`N_{\text{total}} = 0`$ or $`g_0 = 0`$) and $`\sigma = 0`$, the leapfrog field energy $`W_{\text{EM}}^n`$ is conserved to $`4.0\times 10^{-16}`$ relative, and with active gain or absorption the per-step Poynting–polarization work balance closes to $`< 10^{-13}`$.

![1D DBR Fabry–Pérot laser schematic, threshold inversion clamping, and L–I curve](img/fabry_perot_laser_schematic_and_li.png)

![Laser turn-on relaxation oscillations, atomic population dynamics, and emission spectrum](img/fabry_perot_laser_dynamics_and_spectrum.png)

**Limits & failure modes.**
- *Stiff rate equations vs $`\Delta t`$ and oscillator Courant bound.* The central-difference polarization update requires $`\omega_{a,b}\Delta t < 2\sqrt{1 - C^2}`$ (`FourLevelGain.is_stable`); `add_gain_material` raises `ValueError` if $`\Delta t`$ does not resolve the atomic resonance. For the linear rate equations (`pauli_exclusion=False`), the Crank–Nicolson update $`\mathbf{A}_{\text{rate}} = (\mathbf{I} - \tfrac{1}{2}\Delta t\mathbf{M})^{-1}(\mathbf{I} + \tfrac{1}{2}\Delta t\mathbf{M})`$ is unconditionally A-stable and conserves $`\sum N_i = N_{\text{total}}`$ for any $`\Delta t`$, but remains guaranteed non-negative only when $`\Delta t \le 2 / \max_i |M_{ii}| \approx 2\min(\tau_{10}, \tau_{32}, \tau_{21}, W_p^{-1})`$. When fast nonradiative lifetimes $`\tau_{10}, \tau_{32}`$ are chosen comparable to $`\Delta t`$, or when `pauli_exclusion=True` (which uses the explicit second-order Heun predictor–corrector), $`\Delta t`$ must satisfy $`\Delta t < \min(\tau_{10}, \tau_{32})`$.
- *Spatial hole burning resolution.* With `spatial_averaging=False` (default), population inversion is tracked independently in every grid cell and depleted proportional to the local standing-wave intensity $`\sin^2(kz)`$. Resolving the $`\lambda_0 / (2 n_{\text{bg}})`$ spatial-hole-burning grating requires $`\ge 20`$ cells per wavelength inside the gain host ($`\ge 10`$ cells per half-wave lobe). When physical carrier diffusion or atomic thermal motion washes out the standing-wave grating on sub-wavelength scales, pass `spatial_averaging=True` to homogenize the stimulated rate across the gain region.
- *Homogeneous broadening only (inhomogeneous broadening not included).* Each transition is modelled by a single homogeneously broadened Lorentzian oscillator of linewidth $`\gamma_a`$. Doppler-broadened gas lasers or inhomogeneously broadened solid-state/quantum-dot ensembles (where spectral hole burning occurs across a Gaussian distribution of resonance frequencies $`\omega_a`$) are not captured by a single pole and require superimposing multiple detuned gain groups.
- *Spontaneous-emission noise off by default — seeding or `spontaneous_emission=True` required for lasing.* When `spontaneous_emission=False` (the default, preserving deterministic backwards compatibility), the semiclassical Maxwell–Bloch / rate equations have $`\mathbf{P}_a = \mathbf{0}`$ as an exact fixed point when $`\mathbf{E} = \mathbf{0}`$, even when $`N_2 > N_1`$ above threshold. To initiate laser oscillation in a cavity simulation, either pass `spontaneous_emission=True` (see **Noise and time scaling in gain media** below) so lasing starts from Fluctuation–Dissipation-Theorem Langevin noise, or seed the cavity with a weak broadband `CurrentSource` (e.g. a short `GaussianSource` pulse overlapping the cavity mode).
- *Supported solver backends.* `wakis.gain` is currently implemented for the CPU Yee/FIT stepper (standard, CPML, MKL, and MPI). Passing a gain material to `use_gpu=True`, `fused=True`, `scheme='tete'`, or `SubgridFIT2D` raises `NotImplementedError`.

References:
- S.-H. Chang and A. Taflove, "Finite-difference time-domain model of lasing action in a four-level two-electron atomic system", *Opt. Express* **12**(16), 3827–3833 (2004), [doi:10.1364/OPEX.12.003827](https://doi.org/10.1364/OPEX.12.003827).
- A. S. Nagra and R. A. York, "FDTD analysis of wave propagation in nonlinear absorbing and gain media", *IEEE Trans. Antennas Propag.* **46**(3), 334–340 (1998), [doi:10.1109/8.662652](https://doi.org/10.1109/8.662652).
- A. E. Siegman, *Lasers*, University Science Books, Mill Valley, CA, Chs. 2, 7, 8, 13 (1986).
- W. W. Rigrod, "Saturation effects in high-gain lasers", *J. Appl. Phys.* **36**(8), 2487–2490 (1965), [doi:10.1063/1.1714517](https://doi.org/10.1063/1.1714517).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House, Ch. 9 (2005).

### 🔬 Semiconductor gain media (`wakis.gain_semiconductor`)

Semiconductor diode lasers and optical amplifiers differ from atomic four-level gain media in three essential physical respects [Coldren, Corzine & Mašanović, 2012; Henry, 1982; Agrawal & Dutta, 1993]:
1. Optical amplification arises from band-to-band transitions of a shared electron–hole plasma of density $`N(\mathbf{r}, t)`$ $[\text{m}^{-3}]$ driven by electrical current injection $`J(\mathbf{r}, t)`$ $[\text{A/m}^2]$ and depleted by Shockley–Read–Hall (SRH) nonradiative defects ($`A N`$), bimolecular spontaneous radiative recombination ($`B N^2`$), three-carrier Auger recombination ($`C N^3`$), stimulated emission, and ambipolar carrier diffusion ($`D\nabla^2 N`$).
2. The peak material power gain $`g(N)`$ $[1/\text{m}]$ vanishes at a finite transparency carrier density $`N_{\text{tr}} > 0`$ (where quasi-Fermi-level separation equals the photon energy $`\hbar\omega_0`$), being absorbing ($`g < 0`$) for $`N < N_{\text{tr}}`$ and amplifying ($`g > 0`$) for $`N > N_{\text{tr}}`$, with either a linear dependence $`g'(N - N_{\text{tr}})`$ (bulk active layers) or a logarithmic dependence $`g_0 \ln((N + N_s)/(N_{\text{tr}} + N_s))`$ (quantum-well active layers).
3. Because the asymmetric conduction/valence band densities of states shift the Kramers–Kronig refractive index strongly with carrier density $`N`$ near the band edge, carrier modulation produces a large amplitude–phase coupling quantified by Henry's linewidth enhancement factor $`\alpha_H \in [2, 7]`$ [Henry, 1982], which broadens the laser linewidth by $`1 + \alpha_H^2`$ and drives dynamic frequency chirp under current modulation [Koch & Bowers, 1984].

`wakis.gain_semiconductor` implements `SemiconductorGain` (and the chirp helper `adiabatic_chirp`), driven by `GainMixin` on `SolverFIT3D`.

**Carrier rate equation and stimulated field work.** In each active-region grid cell of volume $`V_m`$, the carrier density $`N(\mathbf{r}, t)`$ $[\text{m}^{-3}]$ obeys [Coldren, Corzine & Mašanović, 2012, Chs. 2 & 5]

```math
\frac{\partial N}{\partial t}
= \frac{\eta_i\,J(\mathbf{r}, t)}{q\,d}
- \left(A N + B N^2 + C N^3\right)
- R_{\text{stim}}(\mathbf{r}, t)
+ D \nabla^2 N,
```

where $`\eta_i \in [0, 1]`$ is the internal current injection efficiency, $`q`$ is the elementary charge, $`d`$ $[\text{m}]$ is the active-layer thickness, $`A`$ $[1/\text{s}]$, $`B`$ $[\text{m}^3/\text{s}]$, and $`C`$ $[\text{m}^6/\text{s}]$ are the SRH, bimolecular radiative, and Auger recombination coefficients, and $`D`$ $[\text{m}^2/\text{s}]$ is the ambipolar diffusion coefficient along the active layer (`diffusion_axes`). The stimulated emission rate per unit volume $`R_{\text{stim}}`$ $[\text{m}^{-3}\text{s}^{-1}]$ is given by the electromagnetic work done per unit volume by the resonant gain polarization poles $`\mathbf{P}_p(\mathbf{r}, t)`$ on the electric field $`\mathbf{E}(\mathbf{r}, t)`$:

```math
R_{\text{stim}}(\mathbf{r}, t)
= -\sum_p \frac{1}{\hbar\omega_p}\,\mathbf{E}(\mathbf{r}, t)\cdot\frac{\partial \mathbf{P}_p(\mathbf{r}, t)}{\partial t} .
```

When $`N > N_{\text{tr}}`$ (amplification), the polarization current $`\partial\mathbf{P}_p/\partial t`$ is anti-parallel to $`\mathbf{E}`$, so $`-\mathbf{E}\cdot\partial\mathbf{P}_p/\partial t > 0`$ delivers power from the carrier reservoir to the electromagnetic field and removes one electron–hole pair per generated photon of energy $`\hbar\omega_p`$. When $`N < N_{\text{tr}}`$ (interband absorption), $`-\mathbf{E}\cdot\partial\mathbf{P}_p/\partial t < 0`$ absorbs photons and creates electron–hole pairs ($`R_{\text{stim}} < 0`$).

**Lorentzian ADE gain poles, linear/logarithmic gain models, and bandfilling peak shift.** The resonant interband polarization $`\mathbf{P}(\mathbf{r}, t) = \varepsilon_0 \sum_p \mathbf{p}_p(\mathbf{r}, t)`$ is represented by one or more Lorentzian auxiliary differential equation (ADE) poles $`p = 1, \dots, N_p`$:

```math
\frac{\partial^2 \mathbf{p}_p}{\partial t^2}
+ \gamma_p \frac{\partial \mathbf{p}_p}{\partial t}
+ \omega_p(N)^2 \mathbf{p}_p
= S_p(N)\,\mathbf{E}, \qquad
S_p(N) = -c\,n_{\text{bg}}\,\gamma_p\,g_p(N),
```

where $`n_{\text{bg}} = \sqrt{\varepsilon_\infty}`$ is the host refractive index, $`\gamma_p`$ $[\text{rad/s}]$ is the homogeneous dephasing linewidth, $`\omega_p(N) = \omega_{0,p} + (\partial\omega_p/\partial N)(N - N_{\text{tr},p})`$ incorporates the optional bandfilling blue-shift (`domega_dN`), and the peak pole gain coefficient $`g_p(N)`$ $[1/\text{m}]$ follows either the linear model (`gain_model='linear'`) or the three-parameter logarithmic quantum-well model (`gain_model='logarithmic'`, [Coldren, Corzine & Mašanović, 2012, Eq. (4.86)]):

```math
g_p^{\text{lin}}(N) = w_p\,g_p'\,\big(N - N_{\text{tr},p}\big), \qquad
g_p^{\text{log}}(N) = w_p\,g_{0,p}\,\ln\!\left(\frac{N + N_s}{N_{\text{tr},p} + N_s}\right) .
```

**Henry linewidth enhancement factor $`\alpha_H`$ and Wakis sign convention.** In Wakis's harmonic convention $`\mathbf{E}(t) = \operatorname{Re}[\tilde{\mathbf{E}}\,e^{+i\omega t - i k z}]`$ (see `notation_glossary.md`), each pole contributes the complex susceptibility

```math
\chi_p(\omega, N) = \frac{-c\,n_{\text{bg}}\,\gamma_p\,g_p(N)}{\omega_p(N)^2 - \omega^2 + i\gamma_p\omega}, \qquad
\operatorname{Im}\chi_p\big(\omega_p(N), N\big) = +\frac{c\,n_{\text{bg}}}{\omega_p(N)}\,g_p(N),
```

so active gain ($`g_p > 0`$) corresponds to $`\operatorname{Im}\chi > 0`$ and $`n_i = \operatorname{Im}\sqrt{\varepsilon_r} > 0`$ ($`e^{-i k z} = e^{-i(\omega/c)(n_r + i n_i)z} = e^{+(\omega n_i / c)z} e^{-i(\omega n_r / c)z}`$, power gain $`g(\omega, N) = (2\omega/c)\operatorname{Im}\sqrt{\varepsilon_r(\omega, N)}`$). Increasing the carrier density $`\Delta N > 0`$ increases the gain ($`\Delta g > 0`$, $`\Delta\operatorname{Im}\chi > 0`$) while bandfilling and free-carrier plasma dispersion *reduce* the real refractive index ($`\Delta n_r < 0`$, $`\Delta\operatorname{Re}\chi < 0`$). Henry's linewidth enhancement factor [Henry, 1982] is defined as

```math
\alpha_H \equiv -\frac{\partial n_r / \partial N}{\partial n_i / \partial N}
= -\frac{\partial(\operatorname{Re}\chi)/\partial N}{\partial(\operatorname{Im}\chi)/\partial N}
= -\frac{4\pi}{\lambda_0}\,\frac{\partial n_r / \partial N}{\partial g / \partial N} > 0 .
```

Because a symmetric Lorentzian pole has $`\operatorname{Re}\chi_p(\omega_0, N) = 0`$ at line center, `SemiconductorGain` adds a real, instantaneous carrier-dependent background susceptibility $`\Delta\chi_{\text{bg}}(N)`$ (`SemiconductorGain.delta_chi_bg`):

```math
\Delta\chi_{\text{bg}}(N)
= -\alpha_H\,\operatorname{Im}\chi_{\text{poles}}(\omega_0, N) - \operatorname{Re}\chi_{\text{poles}}(\omega_0, N)
\quad\Longrightarrow\quad
\left.\frac{\partial\operatorname{Re}\chi(\omega_0, N)}{\partial N}\right|
= -\alpha_H\,\left.\frac{\partial\operatorname{Im}\chi(\omega_0, N)}{\partial N}\right| .
```

For a single-pass slab of length $`L`$, the complex transmission phasor $`\tilde{t}(\omega_0, N) \propto \exp(-i(\omega_0/c)\Delta n_c(N)L) = \exp(\tfrac{1}{2}\Delta g(N)L - i(\omega_0/c)\Delta n_r(N)L)`$ satisfies the direct phase–amplitude identity

```math
\Delta\phi_{\text{trans}}(\omega_0) = \arg\!\left(\frac{\tilde{t}(\omega_0, N + \Delta N)}{\tilde{t}(\omega_0, N)}\right)
= -\frac{\omega_0}{c}\,\Delta n_r\,L
= +\alpha_H\,\Delta\ln|\tilde{t}(\omega_0)| .
```

**Fabry–Pérot diode laser L–I curve, relaxation oscillations, and dynamic chirp.** In a Fabry–Pérot diode laser of active length $`L`$, optical confinement factor $`\Gamma`$, internal loss $`\alpha_i`$, and facet reflectances $`R_1, R_2`$ with mirror loss $`\alpha_m = \frac{1}{2L}\ln(1/(R_1 R_2))`$, round-trip gain–loss balance clamps the steady-state modal gain above threshold at $`\Gamma g(N_{\text{th}}) = \alpha_i + \alpha_m`$ (`SemiconductorGain.steady_state_laser`, [Coldren, Corzine & Mašanović, 2012, Ch. 2]):

```math
J_{\text{th}} = \frac{q\,d}{\eta_i}\left(A N_{\text{th}} + B N_{\text{th}}^2 + C N_{\text{th}}^3\right), \qquad
\eta_d = \eta_i\,\frac{\alpha_m}{\alpha_i + \alpha_m}, \qquad
I_{\text{out,tot}}(J) = \frac{\hbar\omega_0}{q}\,\eta_d\,\frac{L}{d}\,(J - J_{\text{th}}) \quad (J > J_{\text{th}}) .
```

With steady-state intracavity photon density $`S_0 = \frac{\Gamma\tau_p}{q d}\eta_i(J - J_{\text{th}})`$ and bare point-mirror photon lifetime $`\tau_p = [v_g(\alpha_i + \alpha_m)]^{-1}`$, small-signal linearization of the coupled carrier–photon rate equations around $`(N_{\text{th}}, S_0)`$ (with nonlinear gain compression $`\varepsilon_{\text{nl}} = 0`$) yields the second-order modulation transfer function (`SemiconductorGain.modulation_transfer_function`, [Coldren, Corzine & Mašanović, 2012, Ch. 5])

```math
H(\omega_m) = \frac{\omega_R^2}{\omega_R^2 - \omega_m^2 + i\omega_m\gamma_{\text{RO}}}, \qquad
\omega_R^2 = \Gamma_z\,\frac{\Gamma\,v_g\,g'(N_{\text{th}})\,S_0}{\tau_p}, \qquad
\gamma_{\text{RO}} = \frac{1}{\tau_{\text{diff}}(N_{\text{th}})} + v_g\,g'(N_{\text{th}})\,S_0,
```

where $`\tau_{\text{diff}}^{-1} = A + 2 B N_{\text{th}} + 3 C N_{\text{th}}^2`$ is the differential carrier recombination rate, and $`\Gamma_z = L / L_{\text{eff}} \le 1`$ (`L_eff` parameter on `steady_state_laser`) accounts for longitudinal field penetration into distributed Bragg reflector (DBR) mirrors ($`L_{\text{eff}} = L + 2 L_{\text{pen}} = v_g \tau_{p,\text{cold}} \ln(1/\sqrt{R_1 R_2})`$, which lengthens the cold-cavity photon lifetime to $`\tau_{p,\text{eff}} = \tau_p / \Gamma_z`$ while leaving threshold gain $`g_{\text{th}}`$ and slope efficiency $`\eta_d`$ unchanged). Because the instantaneous cavity resonance shifts with $`\Delta n_r(N)`$ as $`\Delta\nu(t) = \frac{\alpha_H}{4\pi}\Gamma v_g [g(N(t)) - g_{\text{th}}]`$ while the optical power $`P(t) \propto S(t)`$ obeys $`\frac{d\ln P}{dt} = \Gamma v_g [g(N(t)) - g_{\text{th}}]`$ (for $`\varepsilon_{\text{nl}} = 0`$ and negligible spontaneous-emission coupling into the lasing mode), eliminating $`g(N) - g_{\text{th}}`$ gives the Koch–Bowers dynamic/adiabatic chirp relation (`adiabatic_chirp`, [Koch & Bowers, 1984]):

```math
\Delta\nu(t) = \frac{\alpha_H}{4\pi}\,\frac{d\ln P(t)}{dt} .
```

**Time-level centring, discrete carrier–photon bookkeeping, and $`\alpha_H \neq 0`$ parametric energy balance.** Within each `SolverFIT3D` step $`n \to n+1`$:
1. Each pole $`\mathbf{p}_p^n \to \mathbf{p}_p^{n+1}`$ is advanced by the second-order central difference centred at $`t^n`$ using $`g_p(N^n)`$ and $`\omega_p(N^n)`$, producing the discrete susceptibility `SemiconductorGain.chi_discrete`.
2. Ampère's law advances $`\mathbf{E}^n \to \mathbf{E}^{n+1}`$ centred at $`t^{n+1/2}`$, incorporating the carrier-dependent background permittivity $`\varepsilon_\infty + \Delta\chi_{\text{bg}}(N^n)`$ and polarization currents $`(\mathbf{p}_p^{n+1} - \mathbf{p}_p^n)/\Delta t`$.
3. The stimulated emission rate per cell $`R_{\text{stim},m}^{n+1/2}`$ is evaluated at $`t^{n+1/2}`$ from $`\mathbf{E}^{n+1/2} = \tfrac{1}{2}(\mathbf{E}^{n+1} + \mathbf{E}^n)`$ and $`\partial_t\mathbf{P}_p|^{n+1/2} = \varepsilon_0(\mathbf{p}_p^{n+1} - \mathbf{p}_p^n)/\Delta t`$, weighted by the primary-edge finite volumes $`w_e \Delta V_{E,e}`$.
4. The carrier density $`N_m^n \to N_m^{n+1}`$ is advanced at $`t^{n+1/2}`$ by the implicit midpoint / Crank–Nicolson rule: the linear SRH decay $`A N`$ and finite-volume diffusion operator $`\mathbf{L}_{\text{diff}}`$ (constructed with harmonic-mean inter-cell conductances so that $`\mathbf{V}_{\text{cell}}^T \mathbf{L}_{\text{diff}} = \mathbf{0}`$ identically) are inverted via a pre-factored sparse CSC solver, followed by Newton polishing on the nonlinear $`B (N^{n+1/2})^2 + C (N^{n+1/2})^3`$ terms. Multiplying the update by $`V_m`$ and summing over all active cells gives the exact per-step particle conservation law (`solver.get_gain_bookkeeping()`):
   ```math
   \sum_m V_m\big(N_m^0 - N_m^n\big)
   + \sum_{k=0}^{n-1} \Delta t \sum_m V_m \big(R_{\text{inj},m}^{k+1/2} - R_{\text{rec},m}^{k+1/2}\big)
   = \sum_{k=0}^{n-1} \Delta t \sum_m V_m R_{\text{stim},m}^{k+1/2}
   = \frac{\Delta W_{\text{pol}\to\text{EM}}}{\hbar\omega_0} \quad (\text{single pole})
   ```
   to machine precision ($`\sim 10^{-14}`$; note that when $`J = A = B = C = 0`$, `carriers_removed` and `photons_generated` both accumulate $`R_{\text{stim},m}^{k+1/2}`$, so their agreement is an internal bookkeeping consistency check, whereas comparing the 3D FIT electromagnetic energy change $`\Delta W_{\text{EM}}`$ against $`\Delta W_{\text{pol}\to\text{EM}}`$ is an independent discrete Poynting validation).
5. When $`\alpha_H \neq 0`$ (or multi-pole / `domega_dN != 0`), the real background susceptibility $`\Delta\chi_{\text{bg}}(N^n)`$ varies in time with $`N^n`$. In the discrete Ampère step, the $`\Delta\chi_{\text{bg}}(N^n)`$ displacement current performs work $`\Delta W_{\Delta\chi}^n = -\tfrac{1}{2}\varepsilon_0 \sum_e w_e \Delta V_{E,e} \Delta\chi_{\text{bg},e}^n [(E_e^{n+1})^2 - (E_e^n)^2]`$ (`dchi_work_joules`) on the host-permittivity electromagnetic field $`W_{\text{EM}}^n`$, so the exact per-step discrete Poynting identity is
   ```math
   W_{\text{EM}}^{n+1} - W_{\text{EM}}^n = \Delta W_{\text{pol}\to\text{EM}}^n + \Delta W_{\Delta\chi}^n .
   ```
   Summing by parts over $`n`$ decomposes $`\sum_n \Delta W_{\Delta\chi}^n = W_{\Delta\chi,\text{param}} - \Delta W_{\Delta\chi,\text{stored}}`$, where $`W_{\Delta\chi,\text{stored}}^n = \tfrac{1}{2}\varepsilon_0 \sum_e w_e \Delta V_{E,e} \Delta\chi_{\text{bg},e}^n (E_e^n)^2`$ (`dchi_stored_joules`) is the reactive electrostatic energy stored in $`\Delta\chi_{\text{bg}}`$ and $`W_{\Delta\chi,\text{param}} = \tfrac{1}{2}\varepsilon_0 \sum_{n,e} w_e \Delta V_{E,e}(\Delta\chi_{\text{bg},e}^{n+1} - \Delta\chi_{\text{bg},e}^n)(E_e^{n+1})^2`$ (`dchi_parametric_joules`) is the parametric index-modulation work, which is bounded relative to the resonant stimulated work by
   ```math
   \frac{\big|W_{\Delta\chi,\text{param}}\big|}{\big|W_{\text{pol}\to\text{EM}}\big|}
   \le |\alpha_H|\,\frac{c\,n_{\text{bg}}\,g'}{\omega_0}\,\frac{u_{\text{EM},\max}}{\hbar\omega_0} .
   ```

**Validation** (`tests/test_073_semiconductor_gain.py`, `examples/015_semiconductor_fp_laser.py`):
1. *Small-signal gain spectrum (`test_small_signal_gain_spectrum_slab`):* Across 33 frequencies spanning $`193.4 \pm 18\text{ THz}`$ in a $`1.2\ \mu\text{m}`$ slab ($`\Delta z = 20\text{ nm} = \lambda_0/77.5`$), 3D FIT transmission reproduces the analytical slab transmittance $`|t_{\text{slab}}(\omega, N)|^2`$ to $`5.2\times 10^{-5}`$ (absorption, $`0.25\,N_{\text{tr}}`$), $`0.0`$ (transparency, $`1.0\,N_{\text{tr}}`$), $`1.1\times 10^{-4}`$ (linear gain, $`2.5\,N_{\text{tr}}`$), and $`6.6\times 10^{-5}`$ (logarithmic gain, $`2.5\,N_{\text{tr}}`$), with line-center gain error $`3.7\times 10^{-5}`$–$`2.3\times 10^{-3}`$.
2. *Linewidth enhancement factor $`\alpha_H`$ (`test_henry_alpha_factor_transmission`):* From the 3D FIT complex transmission ratio $`\tilde{t}(N + \Delta N)/\tilde{t}(N)`$ at $`\omega_0`$, the measured phase-to-amplitude slope $`\Delta\phi / \Delta\ln|\tilde{t}|`$ recovers $`\alpha_H \in \{2.0, 4.0, 5.0\}`$ as $`1.9991, 3.9983, 4.9996`$ (relative errors $`4.5\times 10^{-4}`$, $`4.2\times 10^{-4}`$, $`7.2\times 10^{-5}`$).
3. *1D DBR Fabry–Pérot diode laser L–I curve, slope efficiency, and relaxation-oscillation frequency (`test_fabry_perot_diode_laser_li_and_slope_efficiency`):* In a $`1.2\ \mu\text{m}`$ cavity bounded by symmetric 3-layer $`(H L H)`$ quarter-wave DBR mirrors (`n_pairs = 1, extra_high = True`, i.e. 1 $`(H, L)`$ pair + 1 extra $`H`$ layer, $`R = (15/17)^2 = 0.77855`$, $`\eta_i = 0.85`$), the 3D FIT L–I sweep recovers threshold current density $`J_{\text{th}}`$ to $`0.93\%`$, differential quantum slope efficiency $`\eta_{d,\text{FIT}} = 0.8257`$ vs $`\eta_d = 0.8500`$ ($`2.86\%`$ relative error; the $`10^{-14}`$ check of `steady_state_laser()["eta_d"]` is an API formula consistency check), and carrier clamping at $`N_{\text{th}}`$ to $`0.69\%`$ across $`r \in [1.5, 3.0]`$. For the step-bias relaxation-oscillation ringdown at $`r = 2.5`$ (3D FIT $`f_{R,\text{FIT}} = 3.3904\text{ THz}`$), two independent zero-free-parameter evaluations of DBR mirror field penetration are reported: (i) a cold-cavity ringdown (`ResonanceMonitor` + `harminv`, gain off on the identical passive 3-layer $`(H L H)`$ DBR cavity) measures $`f_{\text{cold}} = 249.65\text{ THz}`$, $`Q_{\text{cold}} = 34.732`$, $`\tau_{p,\text{cold}} = 22.1424\text{ fs}`$, and $`L_{\text{eff,cold}} = v_g\tau_{p,\text{cold}}\ln(1/R) = 1.6617\ \mu\text{m}`$ ($`\Gamma_z = L_{\text{cav}}/L_{\text{eff,cold}} = 0.7222`$), predicting $`f_{R,\text{DBR}} = 3.3823\text{ THz}`$ ($`0.24\%`$ relative error vs 3D FIT); and (ii) the asymptotic analytical quarter-wave DBR phase-penetration depth $`L_{\text{pen}} = \lambda_0 / (4(n_H - n_L)) = 0.300\ \mu\text{m}`$ gives $`L_{\text{eff,an}} = L_{\text{cav}} + 2 L_{\text{pen}} = 1.800\ \mu\text{m}`$ ($`\Gamma_{z,\text{an}} = 2/3`$), predicting $`f_{R,\text{an}} = 3.2497\text{ THz}`$ ($`4.33\%`$ relative error vs 3D FIT), whereas neglecting DBR penetration with bare $`L_{\text{eff}} = L_{\text{cav}} = 1.200\ \mu\text{m}`$ overpredicts $`f_{R,\text{bare}} = 3.9801\text{ THz}`$ by $`14.82\%`$.
4. *Modulation response and 3D FIT Koch–Bowers frequency-chirp slope (`test_modulation_response_relaxation_oscillation_and_chirp`):* In the standalone coupled rate-equation ODEs (`step_laser_rate_equations`), small-signal ringdown and sinusoidal modulation reproduce the linearized transfer function `modulation_transfer_function` to $`3.0\times 10^{-4}`$ in $`f_R`$ and $`2.7\times 10^{-6}`$ in `adiabatic_chirp` (consistency checks of the ODE integrator against its own defining equations; the $`10^{-14}`$ check on `steady_state_laser()["omega_R"]` is likewise a formula consistency check). For full-wave 3D FIT physical validation under sinusoidal current modulation above threshold in a symmetric 5-layer $`(H L H L H)`$ DBR cavity (`n_pairs = 2, extra_high = True`, i.e. 2 $`(H, L)`$ pairs + 1 extra $`H`$ layer, $`R = (63/65)^2 = 0.93941`$), demodulating $`E_x(z_{\text{out}}, t)`$ and fitting the linear regression slope $`m_{\text{chirp}}`$ of $`\Delta\nu_{\text{FIT}}(t)`$ versus $`d\ln P_{\text{FIT}}/dt`$ gives $`m_{\text{chirp}} = 0.15897`$ vs $`\alpha_H/(4\pi) = 0.15915`$ ($`0.11\%`$ relative error, $`r = 0.995`$) at $`\alpha_H = 2.0`$ and $`m_{\text{chirp}} = 0.27854`$ vs $`\alpha_H/(4\pi) = 0.27852`$ ($`5.8\times 10^{-5}`$ relative error, $`r = 0.971`$) at $`\alpha_H = 3.5`$, while flipping $`\alpha_H \to -2.0`$ reverses the slope sign ($`m_{\text{chirp}} < 0`$).
5. *Discrete Poynting conservation ($`\alpha_H = 0`$ and $`\alpha_H \neq 0`$), bookkeeping consistency, and carrier diffusion (`test_carrier_photon_conservation_and_diffusion`):* In a closed 3D FIT PEC cavity, the internal bookkeeping counters `carriers_removed` and `photons_generated` agree to $`6.5\times 10^{-14}`$ (consistency check), while the independent discrete Poynting work balance on the 3D FIT fields closes to $`3.3\times 10^{-13}`$ for $`\alpha_H = 0`$ and to $`3.3\times 10^{-13}`$ for $`\alpha_H = 3.5`$ when `dchi_work_joules` is included (with parametric index-modulation work $`W_{\Delta\chi,\text{param}} = 4.06\times 10^{-18}\text{ J} \le 1.46\times 10^{-17}\text{ J}`$ analytical bound, or $`|W_{\Delta\chi,\text{param}}|/|W_{\text{pol}\to\text{EM}}| = 1.02\times 10^{-2} \le 1.95\times 10^{-2}`$). 1D/3D Crank–Nicolson carrier diffusion conserves total carriers to $`2.7\times 10^{-16}`$ and matches analytical Fourier mode decay $`\exp(-D k^2 t)`$ to $`1.7\times 10^{-7}`$.

![Semiconductor small-signal gain spectrum, Henry alpha_H factor, and closed-cavity carrier–photon conservation](img/semiconductor_gain_spectrum_and_alpha.png)

![1D DBR Fabry–Pérot diode laser L–I curve, modulation transfer function, and Koch–Bowers frequency chirp](img/semiconductor_fp_laser_li_and_chirp.png)

**Limits & failure modes.**
- *Lorentzian vs asymmetric microscopic semiconductor gain spectra.* A single Lorentzian pole is symmetric around $`\omega_0(N)`$, whereas microscopic semiconductor gain spectra derived from parabolic or $`\mathbf{k}\cdot\mathbf{p}`$ band structures with Fermi–Dirac occupancies exhibit a sharp low-energy band-edge cutoff at $`\hbar\omega = E_g`$ and a high-energy transparency crossing at $`\hbar\omega = \Delta E_F(N)`$. When wideband spectral asymmetry matters, pass multiple poles via `extra_poles` (e.g. a lower-energy gain pole plus a higher-energy absorbing pole) and `domega_dN > 0`.
- *Background susceptibility $`\Delta\chi_{\text{bg}}(N)`$ and Courant bound.* Because $`\Delta\chi_{\text{bg}}(N)`$ modifies the instantaneous high-frequency permittivity to $`\varepsilon_{\text{eff}}(N) = \varepsilon_\infty + \Delta\chi_{\text{bg}}(N)`$, very large carrier swings with large $`\alpha_H`$ in low-index hosts can reduce $`\varepsilon_{\text{eff}}(N)`$ toward the vacuum Courant limit $`C^2`$. Ensure $`\varepsilon_\infty + \Delta\chi_{\text{bg}}(N) > C^2`$ across the operating carrier density range (for typical III–V semiconductors with $`\varepsilon_\infty \sim 10`$–$`13`$ and $`|\Delta\chi_{\text{bg}}| \ll 1`$, this is satisfied with wide margin).
- *Nonlinear intraband gain compression ($`\varepsilon_{\text{nl}}`$) scope.* Spectral hole burning and carrier heating enter the standalone coupled rate-equation methods (`steady_state_laser`, `modulation_transfer_function`, `step_laser_rate_equations`) through the gain compression factor $`(1 + \varepsilon_{\text{nl}} S)^{-1}`$. In the full-wave 3D FIT ADE solver, gain saturation arises directly from carrier depletion via $`R_{\text{stim}} = -(\hbar\omega_0)^{-1}\mathbf{E}\cdot\partial_t\mathbf{P}`$ on the grid; sub-picosecond intraband carrier-heating dynamics are not evolved as a separate temperature equation on the 3D grid.
- *Supported solver backends.* Like `FourLevelGain` and `SaturableGain`, `SemiconductorGain` is supported on the CPU Yee/FIT stepper (standard, CPML, MKL, and MPI) and raises `NotImplementedError` for `use_gpu=True`, `fused=True`, or `scheme='tete'`.

References:
- L. A. Coldren, S. W. Corzine, and M. L. Mašanović, *Diode Lasers and Photonic Integrated Circuits*, 2nd ed., Wiley, Hoboken, NJ (2012), [doi:10.1002/9781118148167](https://doi.org/10.1002/9781118148167).
- C. H. Henry, "Theory of the linewidth of semiconductor lasers", *IEEE J. Quantum Electron.* **18**(2), 259–264 (1982), [doi:10.1109/JQE.1982.1071522](https://doi.org/10.1109/JQE.1982.1071522).
- T. L. Koch and J. E. Bowers, "Nature of wavelength chirping in directly modulated semiconductor lasers", *Electron. Lett.* **20**(25), 1038–1040 (1984), [doi:10.1049/el:19840709](https://doi.org/10.1049/el:19840709).
- G. P. Agrawal and N. K. Dutta, *Semiconductor Lasers*, 2nd ed., Van Nostrand Reinhold, New York (1993).


### Triangular and hexagonal lattices on Cartesian FIT grids (`wakis.lattices`)

Two-dimensional triangular (Bravais) and honeycomb (two-sublattice) photonic crystals have primitive lattice vectors at $`60^\circ`$, which do not align with orthogonal Cartesian faces. `wakis.lattices` (`HexagonalLattice`, `PWE2D`, `unfold_supercell_weight`, `unfold_signal_pair`, `berry_curvature_from_envelopes`, `dirac_berry_curvature`, `fill_circular_inclusions`, `fit_supercell_bands_at_k`, `fit_berry_curvature_patch`, example `examples/016_triangular_honeycomb_lattices.py`, tutorial `tutorials/07_periodic_structures/07-06_valley_hall_edge_states/`, test `tests/test_073_lattices.py`) maps triangular and honeycomb crystals onto Cartesian `GridFIT3D` meshes via their centred-rectangular supercell, provides an independent 2D plane-wave-expansion (`PWE2D`) solver, unfolds supercell bands back onto the primitive hexagonal Brillouin zone, and evaluates gauge-invariant Berry curvature and valley Chern numbers from both frequency-domain (`PWE2D`) and time-domain (`SolverFIT3D`) eigenfields.

**Primitive hexagonal cell vs centred-rectangular Cartesian supercell.** A 2D triangular Bravais lattice of pitch $`a`$ has primitive translations and reciprocal basis vectors ($`\mathbf{a}_i \cdot \mathbf{b}_j = 2\pi\delta_{ij}`$):

```math
\mathbf{a}_1 = a(1, 0), \qquad
\mathbf{a}_2 = a\!\left(\tfrac{1}{2}, \tfrac{\sqrt{3}}{2}\right), \qquad
\mathbf{b}_1 = \frac{2\pi}{a}\!\left(1, -\frac{1}{\sqrt{3}}\right), \qquad
\mathbf{b}_2 = \frac{2\pi}{a}\!\left(0, \frac{2}{\sqrt{3}}\right),
```

with primitive cell area $`\Omega_{\mathrm{prim}} = \frac{\sqrt{3}}{2}a^2`$ and high-symmetry points $`\boldsymbol{\Gamma} = (0, 0)`$, $`\mathbf{M} = \frac{2\pi}{a}(0, \frac{1}{\sqrt{3}})`$, $`\mathbf{K} = \frac{2\pi}{a}(\frac{2}{3}, 0)`$, and $`\mathbf{K}' = \frac{2\pi}{a}(-\frac{2}{3}, 0)`$. Forming the integer combinations

```math
\mathbf{A}_1 = \mathbf{a}_1 = (a, 0), \qquad
\mathbf{A}_2 = 2\mathbf{a}_2 - \mathbf{a}_1 = (0, \sqrt{3}a), \qquad
\det\begin{pmatrix} 1 & 0 \\ -1 & 2 \end{pmatrix} = 2,
```

yields an orthogonal $`a \times \sqrt{3}a`$ centred-rectangular supercell of area $`\Omega_{\mathrm{sup}} = \sqrt{3}a^2 = 2\Omega_{\mathrm{prim}}`$ containing two Bravais lattice points at $`\mathbf{R}_0 = (0, 0)`$ and $`\boldsymbol{\tau} = \mathbf{a}_2 = (\frac{1}{2}a, \frac{\sqrt{3}}{2}a)`$. For a honeycomb crystal, each Bravais point carries sublattices $`A`$ and $`B`$ separated by $`\pm\mathbf{d}_0 = \pm(0, a/\sqrt{3})`$, giving four rods/holes per rectangular supercell. For any wavevector $`\mathbf{k} = (k_x, k_y)`$ in the primitive hexagonal Brillouin zone, the Cartesian Bloch boundary conditions (`bc_low=["bloch", "bloch", "periodic"]`, `k_bloch=(k_x, k_y, 0.0)`) apply the exact face phases $`\psi(x + a, y) = e^{-i k_x a}\psi(x, y)`$ and $`\psi(x, y + \sqrt{3}a) = e^{-i k_y \sqrt{3}a}\psi(x, y)`$ on the leapfrog time grid ($`\mathbf{E}^n`$ at integer $`t^n = n\Delta t`$, $`\mathbf{H}^{n-1/2}`$ at half-integer $`t^{n-1/2}`$).

**Band unfolding via primitive-translation projection.** Because $`\Omega_{\mathrm{sup}} = 2\Omega_{\mathrm{prim}}`$, the rectangular Brillouin zone has half the area of the hexagonal Brillouin zone and folds each primitive band at $`\mathbf{k}`$ with its partner at $`\mathbf{k} + \mathbf{G}_{\mathrm{sup}}`$ ($`\mathbf{G}_{\mathrm{sup}} = (0, \frac{2\pi}{\sqrt{3}a})`$ with $`e^{i\mathbf{G}_{\mathrm{sup}}\cdot\boldsymbol{\tau}} = -1`$). Under the internal primitive translation $`\hat{T}_{\boldsymbol{\tau}}\psi(\mathbf{r}) = \psi(\mathbf{r} + \boldsymbol{\tau})`$:
- In Wakis's time-domain Bloch convention $`\psi_{\mathbf{k}}(\mathbf{r}) = e^{-i\mathbf{k}\cdot\mathbf{r}}u_{\mathbf{k}}(\mathbf{r})`$ (`wakis/bloch.py`), a true primitive Bloch state satisfies $`\psi_{\mathbf{k}}(\mathbf{r} + \boldsymbol{\tau}) = e^{-i\mathbf{k}\cdot\boldsymbol{\tau}}\psi_{\mathbf{k}}(\mathbf{r})`$, whereas a folded supercell partner satisfies $`\psi_{\mathbf{k}+\mathbf{G}_{\mathrm{sup}}}(\mathbf{r} + \boldsymbol{\tau}) = -e^{-i\mathbf{k}\cdot\boldsymbol{\tau}}\psi_{\mathbf{k}+\mathbf{G}_{\mathrm{sup}}}(\mathbf{r})`$.
- Combining two $`\boldsymbol{\tau}`$-related time-domain probe signals $`s_1(t) = \psi(\mathbf{r}_1, t)`$ and $`s_2(t) = \psi(\mathbf{r}_1 + \boldsymbol{\tau}, t)`$ as (`unfold_signal_pair`, `fit_supercell_bands_at_k`)

```math
s_{\mathrm{unfolded}}(t) = \tfrac{1}{2}\!\left[s_1(t) + e^{+i\mathbf{k}\cdot\boldsymbol{\tau}} s_2(t)\right], \qquad
s_{\mathrm{folded}}(t) = \tfrac{1}{2}\!\left[s_1(t) - e^{+i\mathbf{k}\cdot\boldsymbol{\tau}} s_2(t)\right],
```

cancels folded supercell modes prior to harmonic inversion (`wakis.resonances.harminv`), while on a 2D spatial grid the primitive-zone spectral weight [Popescu & Zunger, 2010; Ku, Berlijn & Lee, 2010] is (`unfold_supercell_weight`, `PWE2D.solve_path(..., unfold_supercell=True)`)

```math
W_n(\mathbf{k}) = \frac{\left\|\tfrac{1}{2}\!\left[\psi_{n\mathbf{k}}(\mathbf{r}) + e^{+i\mathbf{k}\cdot\boldsymbol{\tau}}\psi_{n\mathbf{k}}(\mathbf{r} + \boldsymbol{\tau})\right]\right\|_2^2}{\left\|\psi_{n\mathbf{k}}(\mathbf{r})\right\|_2^2} \in [0, 1],
```

which equals $`W_n = 1`$ for primitive branches and $`W_n = 0`$ for folded supercell branches.

**2D plane-wave-expansion (`PWE2D`) reference solver.** Following Ho, Chan & Soukoulis (1990) and Joannopoulos *et al.* (2008), `PWE2D` expands the periodic dielectric function using exact analytical Bessel Fourier transforms for circular inclusions of radius $`r_j`$ at $`\mathbf{r}_j`$:

```math
\varepsilon(\mathbf{G}) = \varepsilon_{\mathrm{bg}}\delta_{\mathbf{G},\mathbf{0}} + \sum_j (\varepsilon_j - \varepsilon_{\mathrm{bg}})\,f_j\,\frac{2 J_1(|\mathbf{G}|r_j)}{|\mathbf{G}|r_j}\,e^{-i\mathbf{G}\cdot\mathbf{r}_j}, \qquad f_j = \frac{\pi r_j^2}{\Omega_{\mathrm{cell}}},
```

and solves the symmetrized Hermitian eigenvalue problems in `scipy.linalg.eigh`:

```math
\text{TM ($E_z$):}\quad \sum_{\mathbf{G}'} |\mathbf{k}+\mathbf{G}|\,\varepsilon^{-1/2}_{\mathbf{G},\mathbf{G}_1}\varepsilon^{-1/2}_{\mathbf{G}_1,\mathbf{G}'}|\mathbf{k}+\mathbf{G}'|\,\tilde{e}_{\mathbf{G}'} = \left(\frac{\omega}{c}\right)^2 \tilde{e}_{\mathbf{G}}, \qquad
\text{TE ($H_z$):}\quad \sum_{\mathbf{G}'} (\mathbf{k}+\mathbf{G})\cdot(\mathbf{k}+\mathbf{G}')\,\eta_{\mathbf{G}-\mathbf{G}'}\,h_{\mathbf{G}'} = \left(\frac{\omega}{c}\right)^2 h_{\mathbf{G}},
```

with $`\boldsymbol{\eta} = \boldsymbol{\varepsilon}^{-1}`$.

**Honeycomb Dirac cone, valley-Hall gap, and Fukui–Hatsugai–Suzuki Berry curvature.** When sublattices $`A`$ and $`B`$ are identical ($`r_A = r_B = r_0`$, $`\delta = 0`$), $`C_{3v}`$ and inversion symmetry protect a massless Dirac cone at $`\mathbf{K}`$ and $`\mathbf{K}'`$. Breaking inversion symmetry with $`r_A = r_0(1 + \delta)`$, $`r_B = r_0(1 - \delta)`$ [Ma & Shvets, 2016; Gao *et al.*, 2018] introduces a Dirac mass $`m \propto \delta`$ in the effective two-band Hamiltonian $`H_{\mathrm{eff}}(\mathbf{q}) = \omega_D + v_D(\tau_v q_x \sigma_x + q_y \sigma_y) + m\sigma_z`$ ($`\tau_v = \pm 1`$), opening a bandgap $`\Delta\omega_K = 2|m|`$ and generating the lower-band Berry curvature (`dirac_berry_curvature`)

```math
\Omega_1(\mathbf{q}) = -\frac{\tau_v v_D^2 m}{2\left(v_D^2|\mathbf{q}|^2 + m^2\right)^{3/2}}, \qquad
C_{\tau_v} = \frac{1}{2\pi}\int_{\text{valley }\tau_v} \Omega_1(\mathbf{q})\,d^2q = -\frac{1}{2}\,\tau_v\,\mathrm{sgn}(\delta) .
```

Numerically, `PWE2D.berry_curvature`, `berry_curvature_from_envelopes`, and `fit_berry_curvature_patch` evaluate the gauge-invariant Fukui–Hatsugai–Suzuki plaquette phase [Fukui, Hatsugai & Suzuki, 2005] on a discrete $`(k_x, k_y)`$ mesh:

```math
F_{ij} = \mathrm{Im}\,\ln\!\Big(\langle u_{i,j}|u_{i+1,j}\rangle\langle u_{i+1,j}|u_{i+1,j+1}\rangle\langle u_{i+1,j+1}|u_{i,j+1}\rangle\langle u_{i,j+1}|u_{i,j}\rangle\Big), \qquad
\Omega_{ij} = \frac{F_{ij}}{\Delta k_x \Delta k_y},
```

where the cell-periodic envelopes $`u_{\mathbf{k}}(\mathbf{r})`$ are weighted by $`\sqrt{\varepsilon(\mathbf{r})}`$ in TM polarization (`fit_berry_curvature_patch` extracts $`E_z(\mathbf{r}, \omega_1(\mathbf{k}))`$ from single-cell 2D FIT ring-down runs and projects onto the primitive-translation subspace $`\tfrac{1}{2}[u + T_{\boldsymbol{\tau}}u]`$). Across a domain wall between $`\delta > 0`$ and $`\delta < 0`$ (`HexagonalLattice.ribbon_supercell_sites`, `HexagonalLattice.domain_wall_bend_inclusions`), the valley Chern difference $`|\Delta C_{\tau_v}| = |(\pm 1/2) - (\mp 1/2)| = 1`$ guarantees one valley-locked chiral edge mode per valley capable of rounding sharp $`120^\circ`$ Z-bends when the bend preserves the sublattice orientation across all three segments.

**Validation** (`tests/test_073_lattices.py`, `tests/test_tut_07_06_valley_hall_edge_states.py`, `examples/016_triangular_honeycomb_lattices.py`):
- *Supercell band unfolding:* Unfolding the 8 lowest supercell bands of the $`a \times \sqrt{3}a`$ cell onto the primitive hexagonal Brillouin zone along $`\Gamma\text{–}M\text{–}K\text{–}\Gamma`$ matches the 4 primitive-cell bands to $`4.2\times 10^{-8}`$ (`test_pwe_supercell_unfolding_and_mutation`); mutating the $`\boldsymbol{\tau}`$-phase sign (`phase_sign=-1`) selects the folded partner bands and fails the primitive-band assertion (`max |df| > 0.05`).
- *Triangular lattice of air holes ($`r/a = 0.42`$, $`\varepsilon_{\mathrm{bg}} = 13`$):* Reproduces the complete first TE bandgap $`\omega a/(2\pi c) \in [0.290, 0.449]`$ ($`43.2\%`$ gap-to-midgap ratio) and higher-band TM gap [Ho, Chan & Soukoulis, 1990; Plihal & Maradudin, 1991; Joannopoulos *et al.*, 2008], with 2D FIT (`fit_supercell_bands_at_k`) agreeing with `PWE2D` to $`0.17\%`$–$`0.72\%`$ (`test_triangular_air_holes_te_tm_gaps_and_fit_vs_pwe`).
- *Honeycomb Dirac cone and valley-Hall gap ($`r_0/a = 0.18`$, $`\varepsilon_{\mathrm{rod}} = 12`$):* At $`\delta = 0`$, bands 1 and 2 touch linearly at $`K`$ ($`\omega_D a/(2\pi c) = 0.2876`$, degeneracy split $`6.0\times 10^{-6}`$, $`v_D/c = 0.170`$). At $`\delta = 0.12`$, 2D FIT matches `PWE2D` at both band edges to $`0.34\%`$ and $`0.29\%`$, and 3-resolution Richardson extrapolation ($`N_x \in \{18, 24, 30\}`$, $`25.5`$ cells/$`\lambda`$) converges at order $`p = 1.75`$ to within $`0.01\%`$ of `PWE2D`.
- *Berry curvature and $`120^\circ`$ Z-bend transmission:* Both `PWE2D` and 2D FIT (`fit_berry_curvature_patch`) reproduce the sign flip $`C_K(-\delta) = -C_K(+\delta)`$ and $`C_K(\delta=0) \approx 0`$ ($`C_K^{\mathrm{patch}} = \mp 0.1175`$ in 2D FIT vs $`\mp 0.1188`$ in `PWE2D`, $`1.13\%`$ relative error at $`n_{\mathrm{steps}} = 6000`$), and the $`C_3`$-symmetric $`120^\circ`$ valley-Hall Z-bend achieves $`\langle T_{\mathrm{bend}}\rangle = 0.642`$ ($`99.5\%`$ of straight-waveguide transmission, peak $`0.761`$) vs $`0.111`$ for a tuned single-mode trivial defect bend ($`+7.64\text{ dB}`$ bend transmission ratio).

![Triangular air-hole crystal bands, supercell unfolding, and FIT vs PWE convergence](img/triangular_lattice_bands_unfolding.png)

![Honeycomb Dirac cone, valley-Hall gap scaling, and Berry curvature sign reversal](img/honeycomb_dirac_and_valley_hall.png)

**Limits & failure modes.**
- *Even grid dimensions required for exact $`\boldsymbol{\tau}`$-unfolding on the Cartesian supercell.* Because the internal primitive translation is $`\boldsymbol{\tau} = (a/2, \sqrt{3}a/2)`$, mapping $`\mathbf{r}_1 \mapsto \mathbf{r}_1 + \boldsymbol{\tau}`$ onto exact grid nodes without spatial interpolation requires `nx` and `ny` to be even integers (`fit_supercell_bands_at_k` and `translate_supercell_field` raise `ValueError` if `nx` or `ny` is odd). Furthermore, placing all four honeycomb rod centres at exact subgrid positions relative to the cell faces is cleanest when `ny` is a multiple of 6.
- *Large inversion asymmetry ($`|\delta| \gtrsim 0.25`$) and Berry-curvature delocalization.* The quantized half-integer valley Chern number $`C_{\tau_v} = -\frac{1}{2}\tau_v\mathrm{sgn}(\delta)`$ holds in the small-mass Dirac regime ($`|m| \ll v_D |\mathbf{K} - \mathbf{M}|`$) where $`\Omega_1(\mathbf{k})`$ is tightly localized around $`K`$ and $`K'`$. For large asymmetry, Berry curvature spreads across the hexagonal Brillouin zone boundary and overlaps between valleys, reducing the single-valley integral and increasing intervalley scattering at sharp corners.
- *Symmetry protection of $`120^\circ`$ bends vs $`90^\circ`$ bends and sublattice orientation.* Valley-Hall protection relies on conservation of the valley pseudospin $`\tau_v`$ under $`C_3`$-compatible interfaces. A $`90^\circ`$ turn or short-range point defect scatters across $`|\mathbf{K} - \mathbf{K}'| = 4\pi/(3a)`$ and causes back-reflection. Even for a $`120^\circ`$ Z-bend (`domain_wall_bend_inclusions`), the diagonal segment must turn by $`-60^\circ`$ ($`C_3`$ rotation) rather than $`+60^\circ`$ ($`C_6`$ rotation): a $`+60^\circ`$ turn swaps the $`A`$ and $`B`$ sublattices across the diagonal arm, converting a small-rod interface into a large-rod interface whose guided passband lies in the opposite half of the bulk gap.

References:
- K. M. Ho, C. T. Chan and C. M. Soukoulis, "Existence of a photonic gap in periodic dielectric structures", *Phys. Rev. Lett.* **65**, 3152–3155 (1990), [doi:10.1103/PhysRevLett.65.3152](https://doi.org/10.1103/PhysRevLett.65.3152).
- M. Plihal and A. A. Maradudin, "Photonic band structure of two-dimensional systems: The triangular lattice", *Phys. Rev. B* **44**, 8565–8571 (1991), [doi:10.1103/PhysRevB.44.8565](https://doi.org/10.1103/PhysRevB.44.8565).
- T. Ma and G. Shvets, "All-Si valley-Hall photonic topological insulator", *New J. Phys.* **18**, 025012 (2016), [doi:10.1088/1367-2630/18/2/025012](https://doi.org/10.1088/1367-2630/18/2/025012).
- F. Gao, H. Xue, Z. Yang, K. Lai, Y. Yu, X. Lin, Y. Chong, G. Shvets and B. Zhang, "Topologically protected refraction of robust kink states in valley photonic crystals", *Nat. Phys.* **14**, 140–144 (2018), [doi:10.1038/nphys4304](https://doi.org/10.1038/nphys4304).
- T. Fukui, Y. Hatsugai and H. Suzuki, "Chern Numbers in Discretized Brillouin Zone: Efficient Method of Computing (Spin) Hall Conductances", *J. Phys. Soc. Jpn.* **74**, 1674–1677 (2005), [doi:10.1143/JPSJ.74.1674](https://doi.org/10.1143/JPSJ.74.1674).
- V. Popescu and A. Zunger, "Effective Band Structure of Random Alloys", *Phys. Rev. Lett.* **104**, 236403 (2010), [doi:10.1103/PhysRevLett.104.236403](https://doi.org/10.1103/PhysRevLett.104.236403).
- W. Ku, T. Berlijn and C.-C. Lee, "Unfolding First-Principles Band Structures", *Phys. Rev. Lett.* **104**, 216401 (2010), [doi:10.1103/PhysRevLett.104.216401](https://doi.org/10.1103/PhysRevLett.104.216401).
- J. D. Joannopoulos, S. G. Johnson, J. N. Winn and R. D. Meade, *Photonic Crystals: Molding the Flow of Light*, 2nd ed. (Princeton University Press, Princeton, NJ, 2008).


### Kerr ($\chi^{(3)}$) nonlinear media, delayed Raman response, and FIT-informed soliton microcombs (`wakis.nonlinear`)

Centrosymmetric optical dielectrics (such as $\text{Si}_3\text{N}_4$, $\text{SiO}_2$, $\text{AlGaAs}$, and silicon) have vanishing second-order susceptibility ($\chi^{(2)} = 0$) and exhibit a dominant third-order Kerr nonlinearity $\chi^{(3)}$ [$\text{m}^2/\text{V}^2$] responsible for self-phase modulation (SPM), cross-phase modulation (XPM), third-harmonic generation (THG), four-wave mixing (FWM), nonlinear cavity resonance shifts, and dissipative Kerr soliton (DKS) frequency microcombs. `wakis.nonlinear` (`KerrMaterial`, `NonlinearMaterial`, `solver.add_nonlinear_material`, `solve_lle`, `lle_cw_bistability`, `lle_soliton_analytic`, `chi3_to_n2`, `n2_to_chi3`, `spm_phase_shift`, `thg_conversion_efficiency`, `effective_nonlinear_volume`, `kerr_cavity_frequency_shift`; example `examples/013_kerr_nonlinear_optics.py`, tutorial `tutorials/03_nonlinear_and_time_varying_materials/03-04_kerr_microcomb/`, test `tests/test_073_nonlinear_kerr.py`) implements sub-cycle time-domain constitutive updates coupled to `SolverFIT3D` alongside a split-step Fourier Lugiato–Lefever Equation (LLE) solver for microcomb dynamics.

**Constitutive relation: instantaneous electronic Kerr + delayed vibrational Raman + linear ADE poles.** Following Taflove & Hagness [2005, Ch. 9] and Joseph & Taflove [1997], the macroscopic electric displacement $\mathbf{D}(\mathbf{r}, t)$ in a centrosymmetric medium with high-frequency relative permittivity $\varepsilon_\infty$, linear dispersive Drude/Lorentz/Debye poles $\mathbf{P}_{\text{L}} = \sum_p \mathbf{P}_p$, and third-order susceptibility $\chi^{(3)}$ partitioned between an instantaneous electronic fraction $(1 - f_R)$ and a delayed Raman fraction $f_R \in [0, 1]$ is

```math
\mathbf{D}(t) = \varepsilon_0 \varepsilon_\infty \mathbf{E}(t) + \mathbf{P}_{\text{L}}(t) + \varepsilon_0 \chi^{(3)}\Big[(1 - f_R)\big|\mathbf{E}(t)\big|^2 + f_R S(t)\Big]\mathbf{E}(t) .
```

The delayed scalar Raman response $S(t) = \int_0^\infty h_R(\tau)|\mathbf{E}(t-\tau)|^2\,d\tau$ with normalized impulse response $h_R(\tau) = \frac{\tau_1^2 + \tau_2^2}{\tau_1 \tau_2^2} e^{-\tau/\tau_2}\sin(\tau/\tau_1)\,\Theta(\tau)$ ($\int_0^\infty h_R(\tau)\,d\tau = 1$) satisfies the second-order Lorentz auxiliary differential equation (ADE) [Joseph & Taflove, 1997]:

```math
\frac{d^2 S}{dt^2} + 2\Gamma_R \frac{dS}{dt} + \Omega_R^2 S = \Omega_R^2 \big|\mathbf{E}(t)\big|^2, \qquad
\Omega_R = \sqrt{\frac{1}{\tau_1^2} + \frac{1}{\tau_2^2}}, \qquad
\Gamma_R = \frac{1}{\tau_2} .
```

**Time-level centering and per-edge cubic Newton / fixed-point / explicit ADE updates.** On the staggered FIT grid, $\mathbf{E}^n$, the linear auxiliary polarizations $\mathbf{p}_p^n = \mathbf{P}_p^n/\varepsilon_0$, and the Raman state $S^n$ are collocated at integer times $t^n = n\Delta t$, while $\mathbf{H}^{n+1/2}$ lives at half-integer times $t^{n+1/2} = (n + \tfrac{1}{2})\Delta t$. Within each time step $n \to n+1$:

1. *Pre-step capture (`_capture_nonlinear_E`):* Before the standard explicit step overwrites `solver.E`, each registered nonlinear group records $E_{\text{old}} = E^n$ on its edge indices.
2. *Standard leapfrog step:* Faraday's law advances $\mathbf{H}^{n-1/2} \to \mathbf{H}^{n+1/2}$ and Ampère's law computes the trial electric field $E^*$ using the static inverse permittivity $\varepsilon_s^{-1}$ stored in `solver.ieps`.
3. *Raman ADE update centered at $t^n$:* Using second-order central differences, $S^{n+1}$ is updated explicitly from $|\mathbf{E}^n|^2$ before solving for $\mathbf{E}^{n+1}$:
   ```math
   S^{n+1} = \frac{\big(2 - \Omega_R^2\Delta t^2\big)S^n - \big(1 - \Gamma_R\Delta t\big)S^{n-1} + \Omega_R^2\Delta t^2\big|\mathbf{E}^n\big|^2}{1 + \Gamma_R\Delta t} .
   ```
4. *Linear ADE accumulation and cubic constitutive inversion at $t^{n+1}$ (`_update_nonlinear`):* For an edge with subcell fill fraction $w \in (0, 1]$ over background $\varepsilon_{\text{bg}}$, let $\varepsilon_e = (1 - w)\varepsilon_{\text{bg}} + w\varepsilon_\infty$ and $s = \sigma\Delta t/(2\varepsilon_0) + \sum_D \beta_D$. Subtracting the updated linear pole increments defines the known normalized displacement numerator
   ```math
   y_e = \varepsilon_{s,e}\big(E_e^* - E_e^n\big) + \big(\varepsilon_e - w s\big)E_e^n - w\sum_L\big(p_{L,e}^{n+1} - p_{L,e}^n\big) - w\sum_D (\kappa_D - 1)p_{D,e}^n ,
   ```
   which equals $\big[\beta_e + \alpha_e |\mathbf{E}_e^{n+1}|^2\big]E_e^{n+1}$ with
   ```math
   \beta_e = \varepsilon_e + w s + w f_R \chi^{(3)} S_e^{n+1}, \qquad
   \alpha_e = w(1 - f_R)\chi^{(3)} .
   ```
   Because $\mathbf{E}^{n+1}$ is parallel to $\mathbf{y}$, taking the magnitude $x = |\mathbf{E}^{n+1}| \ge 0$ and $Y = |\mathbf{y}| \ge 0$ reduces the vector constitutive inversion to the scalar depressed cubic
   ```math
   f(x) \equiv \alpha_e x^3 + \beta_e x - Y = 0 .
   ```
   Three solver strategies are provided via `KerrMaterial(..., method=...)`:
   - `method='newton'` (default): Vectorized Newton–Raphson iteration starting from the linear trial predictor $x^{(0)} = Y/\beta_e$,
     ```math
     x^{(k+1)} = x^{(k)} - \frac{\alpha_e \big(x^{(k)}\big)^3 + \beta_e x^{(k)} - Y}{3\alpha_e \big(x^{(k)}\big)^2 + \beta_e}, \qquad
     E_e^{n+1} = \frac{y_e}{\beta_e + \alpha_e x^2} ,
     ```
     which converges quadratically to machine precision ($\le 10^{-13}$) in 3–5 iterations and is monotonically well-posed ($f'(x) = 3\alpha_e x^2 + \beta_e > 0$) for all focusing Kerr media ($\alpha_e \ge 0, \beta_e > 0$).
   - `method='fixed_point'`: Picard iteration $x^{(k+1)} = Y / \big(\beta_e + \alpha_e (x^{(k)})^2\big)$ [Taflove & Hagness, Ch. 9].
   - `method='explicit_ade'`: Single-pass evaluation replacing $|\mathbf{E}^{n+1}|^2$ by the linear trial predictor $x^{(0)} = Y/\beta_e$, avoiding iteration at the cost of an $O(\Delta t\,\chi^{(3)}|\mathbf{E}|^2)$ time-lag error.

When $\chi^{(3)} = 0$ and $f_R = 0$, $\alpha_e = 0$ and $E_e^{n+1} = y_e / \beta_e$ reproduces the linear `SolverFIT3D` update **bit-for-bit** (`max |diff| == 0.0`, verified in `test_zero_chi3_bit_for_bit_linear`).

**Relation between $\chi^{(3)}$ and $n_2$ under the $\exp(+i\omega t)$ real-field convention (the $3/4$ factor).** In Wakis's time-domain solver, the electric field is real: for a monochromatic wave $E(z, t) = \operatorname{Re}[\tilde{E}_0 e^{i(\omega_0 t - k z)}] = |\tilde{E}_0|\cos\theta$, cubing the real field gives

```math
E^3(z, t) = |\tilde{E}_0|^3\cos^3\theta = |\tilde{E}_0|^3\left(\frac{3}{4}\cos\theta + \frac{1}{4}\cos 3\theta\right) = \operatorname{Re}\!\left[\frac{3}{4}|\tilde{E}_0|^2\tilde{E}_0\,e^{i\theta} + \frac{1}{4}\tilde{E}_0^3\,e^{i 3\theta}\right] .
```

The fundamental Fourier component at $\omega_0$ therefore experiences the effective relative permittivity $\varepsilon_{\text{eff}}(\omega_0) = \varepsilon_r + \frac{3}{4}\chi^{(3)}|\tilde{E}_0|^2$. Equating $\varepsilon_{\text{eff}} = (n_0 + \Delta n_{\text{NL}})^2 \simeq n_0^2 + 2 n_0 \Delta n_{\text{NL}}$ with $\Delta n_{\text{NL}} = n_2 I$ and the cycle-averaged optical intensity $I = \tfrac{1}{2}c\varepsilon_0 n_0|\tilde{E}_0|^2$ [W/m$^2$] gives (`chi3_to_n2`, `n2_to_chi3`, `spm_phase_shift`) [Boyd, 2020]:

```math
\Delta n_{\text{NL}} = \frac{3\chi^{(3)}}{8 n_0}|\tilde{E}_0|^2 = n_2 I, \qquad
n_2 = \frac{3\chi^{(3)}}{4 c \varepsilon_0 n_0^2}\quad [\text{m}^2/\text{W}], \qquad
\Delta\Phi_{\text{NL}} = n_2 k_0 I L .
```

Simultaneously, the $\tfrac{1}{4}\tilde{E}_0^3 e^{i 3\theta}$ polarization source drives **third-harmonic generation (THG)** at $3\omega_0$. In the undepleted-pump approximation across a slab of thickness $L$ with wavevector mismatch $\Delta k = k(3\omega_0) - 3 k(\omega_0) = (3\omega_0/c)[n(3\omega_0) - n(\omega_0)]$, the THG power conversion efficiency exhibits Maker fringes (`thg_conversion_efficiency`) [Boyd, 2020]:

```math
\eta_{\text{THG}}(L) = \frac{I_{3\omega}(L)}{I_\omega(0)} = \frac{9\omega_0^2\big(\chi^{(3)}\big)^2 I_\omega^2 L^2}{16\varepsilon_0^2 c^4 n_\omega^3 n_{3\omega}}\,\operatorname{sinc}^2\!\left(\frac{\Delta k L}{2}\right), \qquad \operatorname{sinc}(u) \equiv \frac{\sin u}{u} .
```

**Kerr cavity perturbation theory and effective nonlinear mode volume.** For a resonant dielectric cavity mode $\mathbf{E}(\mathbf{r}, t) = \operatorname{Re}[\tilde{\mathbf{E}}(\mathbf{r})e^{i\omega_0 t}]$ storing total electromagnetic energy $U = \tfrac{1}{2}\varepsilon_0\int \varepsilon_r(\mathbf{r})|\tilde{\mathbf{E}}(\mathbf{r})|^2\,dV$ [J], first-order perturbation theory (`effective_nonlinear_volume`, `kerr_cavity_frequency_shift`) gives the Kerr resonance frequency shift:

```math
\frac{\Delta\omega_{\text{NL}}}{\omega_0} = \frac{\Delta f_{\text{NL}}}{f_0} = -\frac{3\chi^{(3)}\int_{\text{NL}} |\tilde{\mathbf{E}}(\mathbf{r})|^4\,dV}{8\int \varepsilon_r(\mathbf{r})|\tilde{\mathbf{E}}(\mathbf{r})|^2\,dV} = -\frac{c n_2 U}{n_0^2 V_{\text{eff,NL}}}, \qquad
V_{\text{eff,NL}} \equiv \frac{\left(\int \varepsilon_r(\mathbf{r})|\tilde{\mathbf{E}}(\mathbf{r})|^2\,dV\right)^2}{n_0^2 \int_{\text{NL}} \varepsilon_r(\mathbf{r})|\tilde{\mathbf{E}}(\mathbf{r})|^4\,dV} .
```

**FIT-informed Lugiato–Lefever Equation (LLE) for soliton microcombs (`solve_lle`).** Because comb formation in high-$Q$ microresonators unfolds over $10^5$–$10^6$ round trips, full-wave FIT supplies the resonator's cold-cavity dispersion $D_{\text{int}}(\mu) = \omega_\mu - \omega_0 - D_1\mu \simeq \tfrac{1}{2}D_2\mu^2 + \tfrac{1}{6}D_3\mu^3$, linewidths $(\kappa_0, \kappa_{\text{ex}}, \kappa = \kappa_0 + \kappa_{\text{ex}})$, and effective nonlinear mode volume $V_{\text{eff,NL}}$ to the dimensionless mean-field Lugiato–Lefever Equation [Herr et al., 2014; Chembo & Menyuk, 2013; Kippenberg et al., 2018]:

```math
\frac{\partial \Psi(\phi, \tau)}{\partial \tau} = -\big(1 + i\zeta_0\big)\Psi + i\frac{d_2}{2}\frac{\partial^2 \Psi}{\partial \phi^2} + \frac{d_3}{6}\frac{\partial^3 \Psi}{\partial \phi^3} + i|\Psi|^2\Psi + f ,
```

where $\tau = \kappa t / 2$, $\zeta_0 = 2(\omega_0 - \omega_p)/\kappa$ is the normalized pump detuning, and $d_2 = 2 D_2 / \kappa > 0$ is the normalized anomalous dispersion. `solve_lle` integrates this equation via a symmetric Strang split-step Fourier method (exact dispersion step in azimuthal mode number $\mu$ + RK4 nonlinear/pump step in angle $\phi$). On the red-detuned soliton step $\zeta_{\min} < \zeta_0 \le \zeta_{\max} = \frac{\pi^2}{8}f^2$, the single dissipative Kerr soliton profile and its $\operatorname{sech}^2$ comb spectrum (`lle_soliton_analytic`) are

```math
\Psi(\phi) \simeq \Psi_{\text{bg}} + \sqrt{2\zeta_0}\,e^{i\phi_0}\operatorname{sech}\!\left(\sqrt{\frac{2\zeta_0}{d_2}}\,\phi\right), \qquad
|\Psi_\mu|^2 = \frac{d_2}{4}\operatorname{sech}^2\!\left(\frac{\pi\mu}{2}\sqrt{\frac{d_2}{2\zeta_0}}\right), \qquad
\Delta\mu_{\text{FWHM}} = \frac{4\operatorname{arccosh}(\sqrt{2})}{\pi}\sqrt{\frac{2\zeta_0}{d_2}} \propto \sqrt{\frac{\zeta_0}{D_2}} .
```

**Validation** (`tests/test_073_nonlinear_kerr.py`, `tests/test_tut_03_04_kerr_microcomb.py`, `examples/013_kerr_nonlinear_optics.py`):
- *(a) 1D self-phase modulation (SPM) & real-field $3/4$ factor:* Across four optical intensities in a $L = 6\ \mu\text{m}$ Kerr slab ($\varepsilon_r = 2.25$, $\chi^{(3)} = 2\times 10^{-18}\ \text{m}^2/\text{V}^2$), the 1D FIT nonlinear phase shift $\Delta\Phi_{\text{NL}}$ agrees with $\Delta\Phi_{\text{NL}} = n_2 k_0 I L$ to **$0.10\%$** max relative error (`1.02e-3`) for both `method='newton'` and `method='fixed_point'`. Mutating the $3/4$ factor to $1$ shifts the slope by $+33\%$ and fails the test.
- *(b) 1D third-harmonic generation (THG) & Maker-fringe $\operatorname{sinc}^2(\Delta k L/2)$:* In a phase-matched slab ($\Delta k = 0$), the $3\omega_0$ conversion efficiency scales as $I_\omega^2 L^2$ within $4.2\%$ of the undepleted-pump formula. With a Lorentz pole introducing index dispersion $\Delta n = n(3\omega_0) - n(\omega_0) \ne 0$, the THG spatial profile oscillates with coherence length $L_c = \pi / |\Delta k|$ (`4.90%` peak error) and vanishes at $L = 2 L_c$.
- *(c) Kerr cavity resonance shift in 1D Fabry–Pérot and 2D microring cavities:* In a 1D PEC cavity ($L = 1.5\ \mu\text{m}$) partially or fully filled with a Kerr dielectric, the `harminv`-extracted frequency shift matches $\Delta f_{\text{NL}} = -f_0 c n_2 U / (n_0^2 V_{\text{eff,NL}})$ to **$1.28\%$** across 3 field amplitudes; in the 2D TM microring ($R = 2.0\ \mu\text{m}, w = 0.60\ \mu\text{m}$), the 2D FIT Kerr shift agrees with $V_{\text{eff,NL}}$ perturbation theory to **$2.01\%$**.
- *(d) Bit-for-bit linear limit at $\chi^{(3)} = 0$:* Setting $\chi^{(3)} = 0$ on `KerrMaterial` (with or without Lorentz poles) reproduces the linear `SolverFIT3D` electric and magnetic field arrays to `max |diff| == 0.0`.
- *(e) Delayed Raman ADE & nonlinear energy positivity:* Under an impulsive step $|\mathbf{E}|^2(t) = E_0^2\Theta(t)$, the discrete Raman state $S^n$ matches the exact analytical step response of the damped oscillator to $2.4\times 10^{-3}$, and the instantaneous Kerr electromagnetic energy $W_{\text{Kerr}} = \int \big(\tfrac{1}{2}\varepsilon_0\varepsilon_\infty E^2 + \tfrac{3}{4}\varepsilon_0\chi^{(3)}E^4 + \tfrac{1}{2}\mu_0 H^2\big)dV$ remains bounded and positive in a closed PEC cavity.
- *(f) FIT-informed LLE microcomb:* 2D FIT + `harminv` extracts the microring WGM resonances ($m = 14\text{--}20$, $f_0 = 214.34\text{ THz}$, $\text{FSR} = 10.32\text{ THz}$) to $0.08\%$–$0.29\%$ at $\Delta x = 20\text{ nm}$ ($0.0009\%$–$0.005\%$ after Richardson extrapolation) and anomalous dispersion $D_2/(2\pi) = +27.89\text{ GHz}$ ($22.44\%$ error at $\Delta x = 30\text{ nm}$, $14.32\%$ at $25\text{ nm}$, $9.59\%$ at $20\text{ nm}$, and $1.19\%$ after Richardson extrapolation to $+30.49\text{ GHz}$ vs $+30.85\text{ GHz}$ Bessel). Deriving $d_2 = 2 D_2/\kappa = 0.1391$ and $f = \sqrt{P_{\text{in}}/P_{\text{th}}} = 2.350$ directly from the FIT bus-coupled $Q_L = 534.2$ ($\kappa/(2\pi) = 401.06\text{ GHz}$) and $V_{\text{eff,NL}} = 1.290\ \mu\text{m}^3$ ($P_{\text{in}} = 3.521\text{ W}$), `solve_lle` produces the MI $\to$ chaotic breather $\to$ single-DKS sequence, matching the analytical $\operatorname{sech}$ pulse width to $6.74\%$, the $\operatorname{sech}^2$ spectral FWHM to $2.08\%$, and the $\Delta\mu_{\text{FWHM}} \propto D_2^{-1/2}$ exponent to $0.45\%$.

![1D FIT Kerr self-phase modulation and Maker-fringe third-harmonic generation](img/kerr_spm_and_thg.png)

![Kerr cavity resonance shift vs perturbation theory and Lugiato–Lefever soliton microcomb](img/kerr_cavity_shift_and_lle.png)

**Placing nonlinear media on arbitrary cells and shapes (octant coupling).** The octant stencil (`Chi2Material(stencil='octant')`, `KerrMaterial(coupling='octant')`) describes a crystal by two numbers per primary cell $`c`$: the volume fill fraction $`f_c\in[0,1]`$ and the mean domain-poling sign $`s_c\in[-1,1]`$ of the filled part. `wakis.chi2_octant.octant_weights` turns them into the linear edge fill $`w_e = \sum_{o\ni e} f_{c(o)} V_o/W_e`$ (with $`V_o = V_c/8`$ the octant volume and $`W_e = \sum_{o\ni e} V_o`$), the signed $`\chi^{(2)}`$ octant weights $`s_c f_c V_o/W_e`$ and the unsigned $`\chi^{(3)}`$ weights $`f_c V_o/W_e`$; partially filled edges mix $`\varepsilon_\infty`$ arithmetically with the background, $`\varepsilon_e = (1-w_e)\varepsilon_\text{bg} + w_e\varepsilon_\infty`$. Every geometry route only computes $`(c, f_c, s_c)`$ and hands them to the same registration (CPML taper, MPI ownership, GPU transfer, overlap with earlier nonlinear or dispersive groups, step-registry module):

| Route | Cells and $`f_c`$ | $`s_c`$ |
|---|---|---|
| `add_nonlinear_material(mat, center, size)` | exact box–cell overlap (`box_cell_fill`) | exact mean of `mat.poling` over cell $`\cap`$ box |
| `add_nonlinear_shape(mat, shape)` | `shape.fill` (`PolySlab`: analytic in $`z`$, $`n_\text{sub}^2`$ in-plane supersampling, $`n_\text{sub}=16`$; periodic images), the rule `assign_materials` uses for $`\varepsilon`$ | exact mean of `mat.poling` over cell $`\cap`$ bounding box |
| `add_nonlinear_cells(mat, cells, fill, sign)` | user-supplied global ids $`i + N_x j + N_xN_y k`$ ($`0\le k\le N_Z-2`$, global $`N_Z`$ under MPI) | user-supplied, or the exact mean of `mat.poling` over the whole cell |
| STL solid with a `NonlinearMaterial` | inside test at cell centres ($`f_c\in\{0,1\}`$) | whole-cell mean |

```python
from wakis.chi2 import Chi2Material, PeriodicPoling
from wakis.templates.photonics import PolySlab

ppln = Chi2Material(eps_inf=[eps_o, eps_o, eps_e], chi2_m_per_V=chi2, stencil="octant",
                    poling=PeriodicPoling(period_m, duty=0.5, axis="z", origin_m=z0))
ridge = PolySlab(trapezoid_xy, z0, z1, 1.0)          # extruded polygon (sloped walls)
solver.add_nonlinear_shape(ppln, ridge)               # fills and signs computed per cell
# or, with your own fills and signs (global ids; every MPI rank passes the same arrays):
solver.add_nonlinear_cells(ppln, cells, fill=fill, sign=sign)
```

`add_nonlinear_cells` validates its input (integer, unique ids inside the global cell range; `fill`, `sign` finite, of the length of `cells` and within $`[0,1]`$, $`[-1,1]`$ up to $`10^{-12}`$ round-off) and, under MPI, each rank keeps the cells whose two $`z`$ nodes are in its local slab (ghost layer included, as the box route does). It is the route Tutorial 3.8 uses for its trapezoidal PPLN ridge. Validation (`tests/test_159_nonlinear_cells_api.py`): the cells of a box with box-clipped signs reproduce `add_nonlinear_material` bit for bit on a graded grid; a Tutorial 3.8-style ridge (shuffled ids) reproduces the internal registration bit for bit; an axis-aligned `PolySlab` matches the box route's edge weights to $`10^{-14}`$; a trapezoidal `PolySlab`'s fills are within $`2/n_\text{sub}`$ of the exact polygon–cell overlap (measured 0.025); MPI with 2 ranks equals serial to $`10^{-12}`$.

*Limits.* `add_nonlinear_shape` clips the poling average to the bounding box, so $`s_c`$ is exact along the poling axis for a prism along that axis (a `PolySlab` poled along $`z`$) but only first order in cut cells of sloped walls transverse to it; the fill of cut cells carries the supersampling error ($`\le 1/n_\text{sub}`$ per straight wall; raise `shape.n_sub_assign` for more). The octant stencil uses arithmetic (not Kottke) mixing of $`\varepsilon_\infty`$ in cut cells, so the linear interface error is first order there; the linear permittivity outside the crystal comes from `solver.ieps` (or `eps_bg`). `'edge'` and `'cell'` coupled materials are not accepted (their per-edge weights come from `add_nonlinear_material`).

**Limits & Failure Modes.**
- *Differential permittivity positivity and defocusing blowup ($\varepsilon_e + 3\alpha |\mathbf{E}|^2 \le 0$).* For a focusing Kerr medium ($\chi^{(3)} > 0$), the instantaneous differential permittivity $\frac{dD}{dE} = \varepsilon_0(\varepsilon_e + 3\alpha |\mathbf{E}|^2)$ increases with field strength, which lowers the local wave speed $v = (\mu_0\,dD/dE)^{-1/2} < c/\sqrt{\varepsilon_e}$ and keeps the vacuum Courant step $\Delta t$ stable while guaranteeing a unique root of $f(x) = \alpha x^3 + \beta x - Y = 0$. For a strong defocusing nonlinearity ($\chi^{(3)} < 0$) or when $|\chi^{(3)}||\mathbf{E}|^2 \gtrsim \varepsilon_e / 3$, $\frac{dD}{dE}$ can approach zero or turn negative, violating hyperbolicity and the Courant limit and causing immediate numerical blowup.
- *Explicit trial-field lag (`method='explicit_ade'`) vs implicit Newton (`method='newton'`).* The single-pass `'explicit_ade'` option evaluates $|\mathbf{E}|^2$ from the linear trial predictor $E^*$ rather than solving the implicit cubic at $t^{n+1}$. When the nonlinear index shift exceeds $\Delta n_{\text{NL}} / n_0 \gtrsim 0.05$, this time lag introduces artificial phase error and high-field instability; use `method='newton'` (the default) for strong fields.
- *Unresolved higher harmonics ($3\omega_0, 5\omega_0, \dots$) and optical carrier shock wave formation.* Because full-wave FIT evolves the real electric field without a slowly varying envelope approximation, cubing $E(t)$ continuously generates odd harmonics ($3\omega_0, 5\omega_0, \dots$) and self-steepening carrier shocks [Taflove & Hagness, Ch. 9]. If the spatial grid resolves only the fundamental wavelength $\lambda_0/n_0$ at $20\text{ cells}/\lambda$ ($\approx 6.7\text{ cells}/\lambda$ at $3\omega_0$), the third harmonic experiences strong numerical grid dispersion; simulations targeting quantitative THG must resolve the shortest harmonic wavelength ($\ge 20\text{ cells}/\lambda_{3\omega}$).
- *Cross-polarization coupling on staggered Yee/FIT edges.* With `coupling='edge'` (default), each electric edge solves its scalar cubic using its own component magnitude $|E_c|^2$, which is exact for linearly polarized 1D/2D TM or TE waves and avoids spatial interpolation across staggered cell locations. For elliptically polarized 3D fields where cross-phase modulation ($|\mathbf{E}|^2 = E_x^2 + E_y^2 + E_z^2$) is required, `coupling='isotropic'` reconstructs $|\mathbf{E}|^2$ at cell centers from the previous step's orthogonal components, introducing an $O(\Delta x^2, \Delta t)$ staggering approximation.
- *Mean-field LLE validity limits.* The Lugiato–Lefever Equation assumes high cavity finesse ($\mathcal{F} = D_1/\kappa \gg 1$), small per-round-trip nonlinear phase shift, and a single transverse mode family. It breaks down when avoided mode crossings with other transverse/polarization families distort $D_{\text{int}}(\mu)$, when normal dispersion ($D_2 < 0$) prevents bright soliton formation, or when the laser detuning exceeds the maximum soliton existence limit $\zeta_{\max} = (\pi^2/8)f^2$.
- *Supported solver backends.* `wakis.nonlinear` runs on the real-field FIT stepper on CPU (standard, CPML, MKL, and MPI) and on GPU with `use_gpu=True, fused=False`. Passing a nonlinear material to `fused=True`, `scheme='tete'`, `AdjointSimulation`, or complex-dtype fields raises `NotImplementedError`.

References:
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House, Norwood, MA, Ch. 9 (2005).
- R. M. Joseph and A. Taflove, "FDTD Maxwell's equations models for nonlinear electrodynamics and optics", *IEEE Trans. Antennas Propag.* **45**(3), 364–374 (1997), [doi:10.1109/8.558652](https://doi.org/10.1109/8.558652).
- R. W. Boyd, *Nonlinear Optics*, 4th ed., Academic Press, San Diego, Chs. 2, 4 (2020).
- T. Herr, V. Brasch, J. D. Jost, C. Y. Wang, N. M. Kondratiev, M. L. Gorodetsky and T. J. Kippenberg, "Temporal solitons in optical microresonators", *Nat. Photonics* **8**(2), 145–152 (2014), [doi:10.1038/nphoton.2013.343](https://doi.org/10.1038/nphoton.2013.343).
- Y. K. Chembo and C. R. Menyuk, "Spatiotemporal Lugiato-Lefever formalism for Kerr-comb generation in whispering-gallery-mode resonators", *Phys. Rev. A* **87**(5), 053852 (2013), [doi:10.1103/PhysRevA.87.053852](https://doi.org/10.1103/PhysRevA.87.053852).
- T. J. Kippenberg, A. L. Gaeta, M. Lipson and M. L. Gorodetsky, "Dissipative Kerr solitons in optical microresonators", *Science* **361**(6402), eaan8083 (2018), [doi:10.1126/science.aan8083](https://doi.org/10.1126/science.aan8083).


### Noise and time scaling in gain media

Real lasers start oscillating from quantum spontaneous emission rather than an external coherent seed pulse, and their atomic upper-state lifetimes ($\tau_{21} \sim \text{ps–ns}$) exceed optical FDTD/FIT timesteps ($\Delta t \sim 0.05\text{–}0.1\text{ fs}$) by four to seven orders of magnitude. `FourLevelGain` (`wakis.gain`, `tests/test_074_gain_noise_and_scaling.py`, `examples/014_laser_noise_and_time_scaling.py`) addresses both problems through (1) a Fluctuation–Dissipation-Theorem (FDT) / quantum-Langevin stochastic polarization force (`spontaneous_emission=True`, `seed=...`) and (2) an explicit rate-equation lifetime acceleration transformation (`time_scale = s`, alias `lifetime_scale = s`).

**1. Langevin noise in the polarization equations (FDT / quantum-Langevin derivation).** Following the stochastic Maxwell–Bloch FDTD formalism of Andreasen, Cao, Taflove, Kumar, and Cao (*Phys. Rev. A* **77**, 023810, 2008), Andreasen and Cao (*J. Lightwave Technol.* **27**, 4530–4535, 2009; *Phys. Rev. A* **82**, 063835, 2010), and Siegman (*Lasers*, 1986, Chs. 2, 7, 13), spontaneous emission into the $1 \leftrightarrow 2$ transition is incorporated by adding a stochastic Langevin force $\mathbf{F}_a(\mathbf{r}, t)$ to the auxiliary polarization oscillator equation:

```math
\frac{\partial^2 \mathbf{P}_a}{\partial t^2} + \gamma_a \frac{\partial \mathbf{P}_a}{\partial t} + \omega_a^2 \mathbf{P}_a = \kappa_a \bigl(N_1(\mathbf{r}, t) - N_2(\mathbf{r}, t)\bigr)\mathbf{E}(\mathbf{r}, t) + \mathbf{F}_a(\mathbf{r}, t) .
```

In the Markovian thermal/quantum-Langevin limit ($\gamma_a \ll \omega_a$), the fluctuation–dissipation theorem relates the two-time correlation of $\mathbf{F}_a$ to the dissipative damping rate $\gamma_a$, the dipole coupling constant $\kappa_a = \frac{6\pi\varepsilon_0 c^3}{\omega_a^2 \tau_{21}}$, and the upper-level population density $N_2(\mathbf{r}, t)$ responsible for downward spontaneous emission:

```math
\bigl\langle F_{a,\mu}(\mathbf{r}, t)\,F_{a,\nu}(\mathbf{r}', t') \bigr\rangle = D_{F,a}(\mathbf{r}, t)\,\delta_{\mu\nu}\,\delta(\mathbf{r} - \mathbf{r}')\,\delta(t - t'), \qquad
D_{F,a}(\mathbf{r}, t) = 2\gamma_a \kappa_a \hbar\omega_a\,\bigl[\max(N_2(\mathbf{r}, t), 0)\bigr]^{2 p_{\text{noise}}},
```

where the physical FDT / quantum-Langevin exponent is $p_{\text{noise}} = \tfrac{1}{2}$ (`noise_exponent=0.5`, so the Langevin force amplitude scales as $\propto \sqrt{N_2}$ and the radiated spontaneous power scales linearly with $N_2$).

*Time-level centring and discrete cell-volume scaling.* On the FIT staggered grid, $\mathbf{P}_a^n = \varepsilon_0 \mathbf{p}_a^n$ lives at integer time levels $t^n = n\Delta t$ on primary electric-field edges $e$ with dual cell volume $\Delta V_e$. Integrating the white-noise Langevin impulse over $(t^n, t^{n+1})$ and spatial dual volume $\Delta V_{\text{eff},e}$ gives a discrete Gaussian kick per timestep with variance $\langle (F_{a,e}^n)^2 \rangle = D_{F,a,e}^{n+1/2} / (\Delta V_{\text{eff},e}\,\Delta t)$. Evaluating the population factor at the Crank–Nicolson half-step midpoint $N_{2,+}^{n+1/2} = \max(\tfrac{1}{2}(N_2^n + N_2^{n+1}), 0)$ (`wakis/gain.py:_update_gain_E`, preserving second-order midpoint accuracy during rapid population transients) yields:

```math
\mathbf{p}_a^{n+1} = b_1\,\mathbf{p}_a^n + b_2\,\mathbf{p}_a^{n-1} + a_E\,(N_1^n - N_2^n)\,\mathbf{E}^n + \frac{\Delta t^2}{\varepsilon_0 (1 + \gamma_a \Delta t / 2)}\,\alpha_{\text{noise}}\sqrt{\frac{2\gamma_a \kappa_a \hbar\omega_a\,(N_{2,+}^{n+1/2})^{2 p_{\text{noise}}}}{\Delta V_{\text{eff}}\,\Delta t}}\,\boldsymbol{\xi}_e^n ,
```

where $\boldsymbol{\xi}_e^n \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ are independent standard normal variates drawn from a dedicated per-group `np.random.Generator(np.random.PCG64(seed))` and $\alpha_{\text{noise}} \ge 0$ is `noise_amplitude` ($0$ when `spontaneous_emission=False`, $1$ when `spontaneous_emission=True`). Auto-detected transverse-uniform plane-wave noise (`transverse_uniform_noise=None`) is restricted strictly to quasi-1D periodic slabs (`bc_low[0] == "periodic"`, `bc_low[1] == "periodic"`, `Nx <= 2`, and `Ny <= 2`), where transverse edges in the same $z$-slice share the plane-wave mode of cross-sectional area $A_\perp = L_x L_y$ and $\Delta V_{\text{eff}} = A_\perp \Delta z$. On 3D periodic grids with `Nx > 2` or `Ny > 2` (such as photonic-crystal, PCSEL, or BIC unit cells), each grid cell draws independent Langevin kicks scaled by its local edge volume $\Delta V_e$.

**2. 1D radiative fraction and spontaneous-emission power.** In three dimensions, a single inverted atom in level $2$ radiates spontaneous power $\hbar\omega_a / \tau_{21}$ into all $4\pi$ steradians. In a 1D-periodic planar waveguide or slab of transverse period area $A_\perp = L_x L_y$ and background refractive index $n_{\text{bg}} = \sqrt{\varepsilon_\infty}$, a uniform current sheet $J_x(\omega)$ of thickness $\Delta z$ radiates plane waves into $\pm z$ with cycle-averaged Poynting flux $P_{\text{rad}} = \frac{A_\perp \Delta z^2}{4 c \varepsilon_0 n_{\text{bg}}} |J_x(\omega)|^2$. Integrating the Lorentzian spectral density of $J_x(\omega) = i\omega P_a(\omega)$ driven by $D_{F,a}$ over all frequencies $\omega \in (0, \infty)$ via the residue theorem $\int_{-\infty}^{\infty} \frac{\omega^2 d\omega}{(\omega_a^2 - \omega^2)^2 + \gamma_a^2 \omega^2} = \frac{\pi}{2\gamma_a}$ gives the exact 1D FDT spontaneous-emission power (`FourLevelGain.spontaneous_emission_power`, `FourLevelGain.radiative_fraction_1d`):

```math
P_{\text{sp,1D}} = f_{\text{rad,1D}}\,V_{\text{gain}} N_2\,\frac{\hbar\omega_a}{\tau_{21}}, \qquad
f_{\text{rad,1D}} = \frac{\kappa_a \tau_{21}}{2\varepsilon_0 c n_{\text{bg}} A_\perp} = \frac{3\pi c^2}{n_{\text{bg}} \omega_a^2 A_\perp} = \frac{3\lambda_0^2}{4\pi n_{\text{bg}} A_\perp} .
```

Here $f_{\text{rad,1D}}$ is the exact fraction of the 3D free-space spontaneous emission rate per polarization captured by the $\pm z$ 1D plane-wave continuum of cross-section $A_\perp$. On the discrete Yee/FIT grid with timestep $\Delta t$, the discrete Lorentzian integral $\int \frac{\tilde{\omega}^2 d\omega}{(\omega_a^2 - \tilde{\omega}^2)^2 + \gamma_a^2 \tilde{\omega}_c^2}$ introduces the second-order finite-timestep factor $1 / [1 - (\omega_a \Delta t / 2)^2]$ (included when `dt` is passed to `spontaneous_emission_power`).

**3. Amplified spontaneous emission (ASE) and spectral gain narrowing.** In a 1D gain slab of length $L$ below threshold with population densities $(N_1, N_2)$, each slice $dz'$ at position $z' \in [0, L]$ emits spontaneous power spectral density proportional to the emission lineshape $g_{\text{sp}}(\omega) = \sigma_{21}(\omega)\,N_2$, which is subsequently amplified by $\exp[g(\omega)(L - z')]$ where $g(\omega) = \sigma_{21}(\omega)(N_2 - N_1)$ is the net power gain coefficient. Integrating over $z' \in [0, L]$ yields the analytical single-pass ASE power spectral density (`ase_spectrum_1d`, `FourLevelGain.ase_spectrum`, [Siegman, 1986, §13.6]):

```math
S_{\text{ASE}}(\omega) \propto \int_0^L g_{\text{sp}}(\omega)\,e^{g(\omega)(L - z')}\,dz' = \frac{e^{g(\omega)L} - 1}{g(\omega)}\,g_{\text{sp}}(\omega) = \frac{e^{g(\omega)L} - 1}{N_2 - N_1}\,N_2 .
```

For $g_0 L \ll 1$, $S_{\text{ASE}}(\omega) \propto g_{\text{sp}}(\omega) L$ retains the full homogeneous Lorentzian FWHM $\Delta\omega_0 = \gamma_a$. As $g_0 L$ increases above unity, preferential exponential amplification at line centre $\omega_a$ narrows the half-maximum of $\exp[g(\omega)L] - 1$ (`FourLevelGain.ase_linewidth`):

```math
\Delta\omega_{\text{ASE}}(g_0 L) = \gamma_a \sqrt{\frac{g_0 L}{\ln\!\left(\frac{e^{g_0 L} + 1}{2}\right)} - 1} \;\underset{g_0 L \gg 1}{\sim}\; \frac{\gamma_a \sqrt{\ln 2}}{\sqrt{g_0 L - \ln 2}} \simeq \gamma_a \sqrt{\frac{\ln 2}{g_0 L}} .
```

**4. Threshold rounding ($\beta_{\text{sp}}$-factor) and multi-mode homogeneous mode competition.** Including the fraction $\beta_{\text{sp}}$ of spontaneous emission coupled into the lasing cavity mode modifies the dimensionless steady-state rate-equation balance between modal gain and cavity loss [Coldren, Corzine & Mašanović, 2012, Ch. 5]:

```math
\left(1 - \frac{r}{1 + s}\right)s = \beta_{\text{sp}}\,\frac{r}{1 + s}
\quad\Longrightarrow\quad
s(r, \beta_{\text{sp}}) = \frac{(r - 1) + \sqrt{(r - 1)^2 + 4\beta_{\text{sp}}\,r}}{2},
```

implemented in `fabry_perot_laser_output(..., beta_sp=...)`. For $\beta_{\text{sp}} = 0$, $s(r, 0) = \max(r - 1, 0)$ has a sharp kink at $r = 1$; for $\beta_{\text{sp}} > 0$, the threshold transition is smoothly rounded with $s(1, \beta_{\text{sp}}) = \sqrt{\beta_{\text{sp}}}$ at threshold and $s(r, \beta_{\text{sp}}) \simeq \beta_{\text{sp}} r / (1 - r)$ below threshold. In a 1D-periodic DBR Fabry–Pérot cavity of active length $L_{\text{cav}}$ bounded by symmetric quarter-wave DBR mirrors with phase penetration depth $L_{\text{pen}} = \lambda_0 / (4(n_H - n_L))$ and effective mode length $L_{\text{eff}} = L_{\text{cav}} + 2 L_{\text{pen}}$ ($\Gamma_z = L_{\text{cav}}/L_{\text{eff}}$), integrating the normalized Lorentzian spontaneous-emission spectrum $\frac{\gamma_a/(2\pi)}{(\omega - \omega_a)^2 + (\gamma_a/2)^2}$ over one longitudinal free spectral range $\Delta\omega_{\text{FSR}} = \pi c / L_{\text{eff}}$ centered on the lasing mode gives the spectral overlap factor $\Gamma_\omega = \frac{2}{\pi}\arctan(\Delta\omega_{\text{FSR}} / \gamma_a)$. The a priori theoretical spontaneous-emission coupling factor at physical FDT noise amplitude (`noise_amplitude=1.0`) is the product of the 1D plane-wave radiative fraction, longitudinal mode confinement, and Lorentzian-FSR spectral overlap:

```math
\beta_{\text{sp,theory}} = f_{\text{rad,1D}}(A_\perp)\,\Gamma_z\,\frac{2}{\pi}\arctan\!\left(\frac{\Delta\omega_{\text{FSR}}}{\gamma_a}\right), \qquad \Delta\omega_{\text{FSR}} = \frac{\pi c}{L_{\text{eff}}} .
```

In a long multi-mode Fabry–Pérot cavity ($L_{\text{cav}} \gg \lambda_0 / 2$) whose longitudinal mode spacing $\Delta f_{\text{FSR}} = c / (2 n_{\text{bg}} L_{\text{cav}})$ is smaller than the homogeneous gain bandwidth $\gamma_a / (2\pi)$, broadband spontaneous emission initially excites multiple longitudinal modes simultaneously; as the intracavity intensity saturates the homogeneous inversion (`spatial_averaging=True`), the central mode closest to $\omega_a$ clamps the gain at $g_{\text{th}}$, leaving all detuned side modes with net round-trip loss $g(\omega_m) - g_{\text{th}} < 0$ so that a single longitudinal mode wins in steady state.

**5. Lifetime acceleration (`time_scale = s`) and scaling analysis.** To bridge the $\sim\text{ns}$ population build-up timescale and the $\sim 0.05\text{ fs}$ FDTD/FIT timestep, `FourLevelGain(..., time_scale=s)` applies the rate-equation time-scaling transformation ($s > 0$):

```math
\tau_{ij} \longrightarrow \frac{\tau_{ij}}{s}, \qquad
W_p \longrightarrow s\,W_p, \qquad
W_{\text{stim}} = \frac{\mathbf{E}\cdot\partial_t \mathbf{P}_a}{\hbar\omega_a} \longrightarrow s\,W_{\text{stim}}, \qquad
\text{with } \kappa_a = \frac{6\pi\varepsilon_0 c^3}{\omega_a^2 \tau_{21,\text{phys}}} \text{ held fixed.}
```

Multiplying the entire right-hand side of the population rate equations by $s$ while keeping the optical susceptibility parameters $(\omega_a, \gamma_a, \kappa_a)$ at their physical unscaled values yields an exact separation between **invariant** steady-state observables and **scaled** transient observables (`FourLevelGain.relaxation_oscillation_parameters`, `FourLevelGain.turn_on_delay`, `FourLevelGain.time_scaling_limits`):

| Observable | Dependence on `time_scale` $s$ | Rate-equation expression / scaling |
| :--- | :--- | :--- |
| Dipole coupling $\kappa_a$ and cross-section $\sigma_{21}$ | **Invariant** ($s^0$) | $\sigma_{21} = \kappa_a / (\varepsilon_0 c n_{\text{bg}} \gamma_a)$ uses physical $\tau_{21}$ |
| Threshold pump rate $W_{p,\text{th}}$ (unscaled user input) | **Invariant** ($s^0$) | $(s W_p)(\tau_{21}/s) = W_p \tau_{21}$ cancels $s$ identically |
| Steady-state populations $\mathbf{N}_{\text{ss}}$ and inversion $\Delta N_{\text{ss}}$ | **Invariant** ($s^0$) | $\mathbf{M}(s)\mathbf{N}_{\text{ss}} = s\,\mathbf{M}(1)\mathbf{N}_{\text{ss}} = \mathbf{0}$ |
| Saturation intensity $I_{\text{sat}}$ | **Invariant** ($s^0$) | $(s W_{\text{stim}})(\tau_{\text{sat}}/s) = I / I_{\text{sat}}$ cancels $s$ identically |
| Steady-state laser output intensity $I_{\text{out}}$ | **Invariant** ($s^0$) | $I_{\text{out}} = \tfrac{1}{2}\ln(1/R)\,s(r)\,I_{\text{sat}}$ |
| Lasing spectrum peak frequency $f_{\text{lase}}$ | **Invariant** ($s^0$) | Determined by $\omega_a$, $\gamma_a$, and cold-cavity resonance $f_{\text{cav}}$ |
| Effective saturation recovery time $\tau_{\text{sat,eff}}(s)$ | **Scales as $s^{-1}$** | $\tau_{\text{sat}}(s) = \tau_{\text{sat}}(1) / s$ |
| Turn-on delay time $t_{\text{th}}(s)$ from ground state | **Scales as $s^{-1}$** | Exact root of $[\exp(\mathbf{M}(1)\,u\,\tau_{21})\mathbf{N}(0)]_{2-1} = \Delta N_{\text{th}}$ gives $t_{\text{th}}(s) = u\,\tau_{21}/s \propto s^{-1}$ |
| Undamped relaxation-oscillation frequency $\omega_{\text{RO},0}(s)$ | **Scales as $\sqrt{s}$** ($s \ll s_{\max,\text{cav}}$) | $\omega_{\text{RO},0}(s) = \sqrt{\frac{s\,(r - 1)}{\tau_{p,\text{disp}} \tau_{\text{sat}}(1)}} = \sqrt{s}\,\omega_{\text{RO},0}(1)$ |
| Relaxation-oscillation damping rate $\Gamma_{\text{RO}}(s)$ | **Scales as $s^1$** | $\Gamma_{\text{RO}}(s) = \frac{s\,r}{2\tau_{\text{sat}}(1)} = s\,\Gamma_{\text{RO}}(1)$ |
| Transient relaxation sideband / Schawlow–Townes width | **Scales with $s$** | Damping envelope broadens as $\Gamma_{\text{RO}}(s) \propto s$; scaled spontaneous rate $\propto s$ |

**Validation** (`tests/test_074_gain_noise_and_scaling.py`, `examples/014_laser_noise_and_time_scaling.py`):
1. *Default deterministic bit-identity, seeded reproducibility, and 3D periodic cell independence (`test_default_noise_off_and_seeded_reproducibility`):* With default `spontaneous_emission=False, time_scale=1.0`, an inverted cavity with no external source remains at $|\mathbf{E}| = |\mathbf{H}| = 0$ identically, and driven pulse propagation is bit-for-bit identical (`assert_array_equal`) to an in-process re-implementation of the deterministic rate-equation step (a regression guard for the noise-off path, not a comparison with the historical pre-F11b code) and to `spontaneous_emission=True, noise_amplitude=0.0` in the same process (avoiding platform-specific OpenBLAS vs macOS Accelerate ULP differences). With `spontaneous_emission=True, seed=42`, two independent runs and a run after `solver.reset_gain_state()` reproduce identical field trajectories ($0.0$ difference), while `seed=99` produces an independent realization. On a 3D periodic grid with `Nx = Ny = 4 > 2`, auto-detection disables transverse synchronization so each cell draws independent Langevin kicks (`corr < 0.15`).
2. *1D spontaneous-emission power vs FDT theory (`test_spontaneous_decay_power_and_noise_scaling`):* For an optically thin inverted layer ($L = 50\text{ nm} = 2\Delta z \ll \lambda_0 = 1.2\ \mu\text{m}$, $\Delta z = 25\text{ nm}$, $A_\perp = 4\ \mu\text{m}^2$, $f_{\text{rad,1D}} = 0.085944$) averaged over an $N_{\text{seeds}} = 8$ ensemble ($0.9\text{ ps} \approx 270/\gamma_a$ averaging window per seed, single-seed standard deviation $\sigma_1 = 7.12\%$, ensemble standard error $\sigma_{\text{SEM}} = \sigma_1/\sqrt{8} = 2.52\%$), the ensemble-averaged 3D FIT Poynting flux $P_{\text{rad,FIT}} = 1855.2 \pm 46.7\text{ fW}$ matches the analytical 1D FDT rate $P_{\text{sp,1D}} = 1898.9\text{ fW}$ to $2.31\%$ ($0.92\,\sigma_{\text{SEM}}$, well within the $3\sigma_{\text{SEM}} \approx 8\%$ statistical tolerance; single seed 42 gives $1868.1\text{ fW}$, $1.62\%$). Scaling $N_2 \to 4 N_2$ or `noise_amplitude` $\alpha \in \{0, 0.5, 1.0, 1.5, 2.0\}$ with a fixed seed scales the radiated power by $4.00000\times$ and $\alpha^2$ (internal linearity consistency checks).
3. *1D gain-slab ASE spectrum & gain narrowing (`test_ase_spectrum_and_noise_exponent_mutation`):* In an $L_{\text{slab}} = 2.4\ \mu\text{m}$ gain slab, the analytical ASE FWHM (`FourLevelGain.ase_linewidth`) narrows from the homogeneous width $\gamma_a/(2\pi) = 55.70\text{ THz}$ to $30.23\text{ THz}$ ($30.14\text{ THz}$ for an ideal Lorentzian) at $g_0 L = 2.80$, while the 3D FIT ASE spectral RMS width narrows from $31.37\text{ THz}$ at $g_0 L = 0.15$ (analytic $30.70\text{ THz}$, $2.20\%$ error) to $23.27\text{ THz}$ at $g_0 L = 2.80$ (analytic $22.56\text{ THz}$, $3.15\%$ error), and the integrated ASE power ratio between $g_0 L = 2.80$ and $g_0 L = 0.15$ ($N_{2,\text{hi}}/N_{2,\text{lo}} = 18.73$) matches `ase_spectrum_1d` within $6\%$. Mutating `noise_exponent` from $p = 0.50$ to $p = 0.55$ shifts the high-to-low ASE power ratio by $(18.73)^{2(0.55 - 0.50)} = 18.73^{0.1} = 1.340\times$ ($+34\%$) and fails the benchmark check.
4. *Fabry–Pérot lasing from noise, $\beta_{\text{sp}}$ sub-threshold/threshold validation, and multi-mode competition (`test_fabry_perot_lasing_from_noise_beta_curve_and_mode_competition`):* Starting from rest with zero external current source and physical FDT noise (`noise_amplitude=1.0`, $A_\perp = 3.6\times 3.6\ \mu\text{m}^2$, $\Delta z = 25\text{ nm}$) in a symmetric 3-layer $(H L H)$ quarter-wave DBR cavity (`n_pairs = 1, extra_high = True`, $R = (15/17)^2 = 0.77855$), the laser self-starts from Langevin noise. Because above-threshold points ($r \ge 1.5$, $I_{\text{out}}$ up to $7.26\text{ MW/m}^2$) follow the stimulated slope $s(r) \simeq r - 1$, the full-range $L_2$ norm across $r \in [0.5, 3.0]$ is insensitive to $\beta_{\text{sp}}$ (`3.120%` for $\beta_{\text{sp,theory}} = 0.01515$, $3.118\%$ for $\beta_{\text{sp,eff}} = 0.01228$, $3.120\%$ out-of-sample, and $6.28\%$ even for $\beta_{\text{sp}} = 0$, despite a $23.3\%$ difference between $\beta_{\text{sp,theory}}$ and $\beta_{\text{sp,eff}}$). Accordingly, $\beta_{\text{sp}}$ is evaluated and claimed **only from the sub-threshold and threshold points ($r \le 1.0$, $r \in \{0.5, 0.85, 1.0\}$)**, where sharp-threshold theory ($\beta_{\text{sp}} = 0$) predicts $I_{\text{out}} = 0$ ($100\%$ error): the zero-free-parameter prediction $\beta_{\text{sp,theory}} = f_{\text{rad,1D}}(A_\perp)\,\Gamma_z\,(2/\pi)\arctan(\Delta\omega_{\text{FSR}}/\gamma_a) = 0.01515$ matches the 3D FIT threshold output $I_{\text{out}}(1.0) = 0.4008\text{ MW/m}^2$ vs $0.4450\text{ MW/m}^2$ to $9.95\%$, $I_{\text{out}}(0.85) = 0.2351\text{ MW/m}^2$ vs $0.2206\text{ MW/m}^2$ to $6.55\%$, and the $r \le 1.0$ $L_2$ norm to $10.80\%$. In a multi-mode cavity of length $L_{\text{cav}} = 4.8\ \mu\text{m} = 8(\lambda_0 / 2)$, side modes at $222\text{ THz}$ and $277\text{ THz}$ are excited during early build-up ($0.05\text{–}0.45\text{ ps}$) and suppressed by $\text{SMSR} = 44.0\text{ dB}$ in steady state ($1.5\text{–}2.4\text{ ps}$), where the central $249.92\text{ THz}$ mode carries $99.99\%$ of the spectral power.
5. *Lifetime acceleration invariants, relaxation-oscillation scaling ($s \le 100$), and $s = 1000$ breakdown (`test_lifetime_acceleration_invariants_and_scalings`):* For a slow upper-state lifetime $\tau_{21} = 15\text{ ps}$ at $r = 3.0$, the exact matrix-exponential `turn_on_delay` $t_{\text{th}}(s) = [6.0918, 0.6092, 0.06092, 0.006092]\text{ ps}$ matches the Crank–Nicolson `step_rate_equations` trajectory ($\Delta t_{\text{rate}} = 0.2\text{ fs}$) with relative errors $3.4\times 10^{-12}$ ($s = 1$), $3.6\times 10^{-10}$ ($s = 10$), $3.8\times 10^{-7}$ ($s = 100$), and $3.9\times 10^{-5}$ ($s = 1000$), scaling as $O((s\Delta t_{\text{rate}})^2)$ (while the $10^{-12}$ checks on `threshold_pump_rate`, `steady_state_inversion`, and `saturation_intensity` verify algebraic scaling consistency). In 3D FIT, independent cold-start runs from rest across $s \in \{1, 5, 20\}$ (evolving for $> 9\tau_{21}(1)$ at $\tau_{21} = 150\text{ fs}$) converge to invariant steady-state output $I_{\text{out}}(s) = [4.488, 4.471, 4.425]\text{ MW/m}^2$ ($1.4\%$ spread, matching analytic $4.520\text{ MW/m}^2$ within $2.1\%$), and warm-start runs at $\tau_{21} = 15\text{ ps}$ give $I_{\text{out}}(s) = [5.876, 5.893, 5.975, 5.989]\text{ MW/m}^2$ (analytic $6.027\text{ MW/m}^2$). For small-perturbation relaxation oscillations on the passive 3-layer $(H L H)$ DBR cavity, a cold-cavity ringdown (`ResonanceMonitor` + `harminv`, gain off) measures $Q_{\text{cold}} = 34.732$, $\kappa_{\text{cav}} = 4.5162\times 10^{13}\text{ s}^{-1}$, and $\tau_{p,\text{cold}} = 22.1424\text{ fs}$. Including active-region Lorentzian slow-light group-delay enhancement $\tau_{p,\text{disp}} = \tau_{p,\text{cold}}(1 + \Gamma_z\kappa_{\text{cav}}/\gamma_a) = 28.809\text{ fs}$ (with $\Gamma_z = L_{\text{cav}}/(L_{\text{cav}} + 2 L_{\text{pen}}) = 2/3$ and $\Gamma_z\kappa_{\text{cav}}/\gamma_a = 0.3011$), the damped 2-ODE dispersive theory (`damped=True`) predicts quarter-periods $t_{1/4,\text{disp}}(s) = 1/(4 f_{\text{RO,disp}}(s)) = [730.94, 233.43, 82.47]\text{ fs}$ for $s \in \{1, 10, 100\}$ (vs bare cold-cavity $t_{1/4,\text{bare}}(1) = 640.65\text{ fs}$), while the undamped dispersive theory (`damped=False`) predicts $t_{1/4,\text{disp},0}(s) = [730.15, 230.89, 73.01]\text{ fs}$ scaling strictly as $1/\sqrt{s}$ ($t_{1/4,\text{disp},0}(1)/t_{1/4,\text{disp},0}(100) = 10.000$). Against the damped 2-ODE quarter-period $t_{1/4,\text{disp}}(s)$, the 3D FIT first zero-crossing times $t_{\text{zc,FIT}}(s) = [726.38, 245.35, 72.60]\text{ fs}$ differ by $-0.62\%$ at $s = 1$ ($726.38$ vs $730.94\text{ fs}$), $+5.11\%$ at $s = 10$ ($245.35$ vs $233.43\text{ fs}$), and $-11.96\%$ at $s = 100$ ($72.60$ vs $82.47\text{ fs}$). In the damped 2-ODE model, $\Gamma_{\text{RO}}(s) = s r / (2\tau_{\text{sat}}) \propto s$ reaches $0.465\,\omega_{\text{RO},0}(100)$ at $s = 100$, lengthening the damped period so that $t_{1/4,\text{disp}}(1)/t_{1/4,\text{disp}}(100) = 8.863$ (and $t_{1/4,\text{disp}}(1)/t_{1/4,\text{disp}}(10) = 3.131$). The FIT ratio $t_{\text{zc,FIT}}(1)/t_{\text{zc,FIT}}(100) = 10.005$ therefore lies close to the undamped $\sqrt{s}$ value, but no two-ODE model we tested reproduces the FIT zero crossings at $s = 10$ and $s = 100$: the damped quarter-period is off by $+5.11\%$ and $-11.96\%$, and adding the first-crossing phase advance $[\pi/2 - \arctan(\Gamma_{\text{RO}}/\omega_{\text{RO}})]/\omega_{\text{RO}}$ over-corrects (FIT is $+2.4\%$, $+16.0\%$ and $+27.2\%$ above it at $s = 1, 10, 100$). The near-$\sqrt{s}$ ratio is therefore an observation, not a confirmation; its explanation is open. At $s = 1000 > s_{\max,\text{cav}} = 677$, $(s/\tau_{\text{sat}})/\kappa_{\text{cav}} = 1.48 > 1$ violates the Class-B hierarchy so the 2-ODE model is overdamped ($f_{\text{RO,disp}}(1000) = 0$) and $t_{\text{zc,FIT}}(100)/t_{\text{zc,FIT}}(1000) = 4.595$ ($15.80\text{ fs}$) departs from $\sqrt{10} = 3.162$ by $+45.3\%$.

![Spontaneous-emission FDT power calibration, 1D slab gain-narrowed ASE spectrum, and Fabry–Pérot L–I curve with beta threshold rounding](img/laser_spontaneous_emission_and_ase.png)

![Multi-mode cavity homogeneous mode competition, lifetime-accelerated turn-on collapse, and relaxation-oscillation time-scaling laws](img/laser_mode_competition_and_time_scaling.png)

**Limits & failure modes.**
- *Cavity photon decay rate vs polarization dephasing rate for `time_scale = s` (`time_scaling_limits`).* Lifetime acceleration compresses the population relaxation rates $s / \tau_{ij}$ and the damped relaxation-oscillation decay rate $\Gamma_{\text{RO}}(s) = s r / (2\tau_{\text{sat}})$ by a factor of $s$, while leaving the cold-cavity photon decay rate $\kappa_{\text{cav}} = 1 / \tau_p$ and the polarization dephasing rate $\gamma_a$ unchanged. Two distinct physical hierarchy limits apply:
  1. **Class-B cavity limit (tighter bound in high-$Q$ cavities):** Underdamped relaxation oscillations with $\omega_{\text{RO}}(s) = \sqrt{\omega_{\text{RO},0}^2(s) - \Gamma_{\text{RO}}^2(s)} \propto \sqrt{s}$ require that the accelerated population recovery rate remain much slower than the cavity photon decay rate,
     ```math
     \frac{s}{\tau_{\text{sat}}} \ll \kappa_{\text{cav}} = \frac{1}{\tau_p} \qquad \left(s \ll s_{\max,\text{cav}} \equiv \frac{\tau_{\text{sat}}}{\tau_p}\right) .
     ```
     When $s / \tau_{\text{sat}} \gtrsim \kappa_{\text{cav}}$ (as demonstrated by the $s = 1000 > s_{\max,\text{cav}} = 677$ counter-case above, where $(s/\tau_{\text{sat}})/\kappa_{\text{cav}} = 1.48$), $\Gamma_{\text{RO}}(s)$ approaches $\omega_{\text{RO},0}(s)$, breaking the $\sqrt{s}$ relaxation-oscillation scaling and transitioning the dynamics toward Class-A adiabatic following (while the final steady-state intensity $I_{\text{out}}$ remains invariant).
  2. **Polarization adiabaticity limit:** The rate-equation description of stimulated emission requires that the accelerated population rates remain much slower than the homogeneous dipole dephasing rate,
     ```math
     \frac{s}{\tau_{21}},\, \frac{s}{\tau_{\text{sat}}} \ll \gamma_a \qquad \left(s \ll s_{\max,\text{deph}} \equiv \gamma_a \tau_{21}\right) .
     ```
     In typical optical cavities where $\kappa_{\text{cav}} \ll \gamma_a$, the cavity bound $s_{\max,\text{cav}} = \tau_{\text{sat}} / \tau_p$ is strictly tighter than $s_{\max,\text{deph}} = \gamma_a \tau_{21}$; both bounds are reported by `FourLevelGain.time_scaling_limits(tau_p)`.
- *Crank–Nicolson positivity limit at large `time_scale`.* Scaling $\tau_{\min} = \min(\tau_{10}, \tau_{32}, \tau_{21}, W_p^{-1})$ by $1/s$ increases the stiffness of the rate matrix $s\mathbf{M}$. To prevent oscillatory overshoot or negative transient populations in the Crank–Nicolson step (or instability in the explicit Heun step when `pauli_exclusion=True`), $s$ must satisfy $(s / \tau_{\min})\Delta t < 2$. If $\tau_{10}$ and $\tau_{32}$ are already chosen on the femtosecond scale ($\sim 10\text{–}20\text{ fs}$), choose $s$ so that $\tau_{10}/s, \tau_{32}/s \gtrsim \Delta t$.
- *Normally ordered excited-state noise vs Wigner-symmetrized vacuum fluctuations.* Because the Langevin variance $D_{F,a} = 2\gamma_a\kappa_a\hbar\omega_a N_2$ depends only on the upper-level population $N_2$ (rather than $N_2 + N_1$), it generates **normally ordered** field correlations in which an unpumped ground-state medium ($N_2 = 0$, $N_1 > 0$) injects strictly zero noise (`P_rad = 0`) and cannot spuriously heat a passive absorber (unlike a Wigner-symmetrized $\tfrac{1}{2}\hbar\omega$ zero-point bath, which requires subtracting vacuum energy; see Andreasen & Cao, 2009). Multi-photon entanglement and sub-Poissonian intensity squeezing are not modelled by this classical stochastic force.

References:
- J. Andreasen, H. Cao, A. Taflove, P. Kumar, and C.-q. Cao, "Finite-difference time-domain simulation of thermal noise in open cavities", *Phys. Rev. A* **77**(2), 023810 (2008), [doi:10.1103/PhysRevA.77.023810](https://doi.org/10.1103/PhysRevA.77.023810).
- J. Andreasen and H. Cao, "Finite-difference time-domain formulation of stochastic noise in macroscopic atomic systems", *J. Lightwave Technol.* **27**(20), 4530–4535 (2009), [doi:10.1109/JLT.2009.2024627](https://doi.org/10.1109/JLT.2009.2024627).
- J. Andreasen and H. Cao, "Numerical study of amplified spontaneous emission and lasing in random media", *Phys. Rev. A* **82**(6), 063835 (2010), [doi:10.1103/PhysRevA.82.063835](https://doi.org/10.1103/PhysRevA.82.063835).
- A. E. Siegman, *Lasers*, University Science Books, Mill Valley, CA, Chs. 2, 7, 11, 13 (1986).
- L. A. Coldren, S. W. Corzine, and M. L. Mašanović, *Diode Lasers and Photonic Integrated Circuits*, 2nd ed., Wiley, Chs. 2, 5 (2012), [doi:10.1002/9781118148167](https://doi.org/10.1002/9781118148167).


### 💠 Three-Dimensional Coupled-Wave Theory for PCSELs (`wakis.pcsel_cwt`)

`wakis.pcsel_cwt` implements the three-dimensional coupled-wave theory (3D-CWT) of Noda and collaborators [Sakai *et al.*, 2010; Liang *et al.*, 2011; Liang *et al.*, 2012] for square-lattice transverse-electric (TE) photonic-crystal surface-emitting lasers (PCSELs), together with the double-lattice Hermitian/non-Hermitian feedback cancellation formalism [Yoshida *et al.*, 2019; Inoue *et al.*, 2022; Yoshida *et al.*, 2023].

**1D vertical slab waveguide and Fourier permittivity expansion.** A PCSEL epitaxial stack (`PCSELLayerStack`) consists of lower/upper claddings ($`n_{\text{clad}}`$), an active waveguide core ($`n_{\text{act}}`$), and a photonic-crystal (PhC) layer ($`z \in [z_{\text{PhC,min}}, z_{\text{PhC,max}}]`$) of host index $`n_{\text{host}}`$ perforated by a 2D square lattice of period $`a`$ and hole index $`n_{\text{hole}}`$. Inside the PhC layer, the relative permittivity is expanded in 2D reciprocal-lattice harmonics $`\mathbf{G}_{m,n} = (m G_0, n G_0)`$ with $`G_0 = \beta_0 = 2\pi / a`$ (`fourier_coefficients_phc`):

```math
\varepsilon(x, y) = \varepsilon_0 + \sum_{(m,n)\neq(0,0)} \xi_{m,n}\,e^{-i(m G_0 x + n G_0 y)}, \qquad
\xi_{m,n} = \frac{1}{a^2}\iint_{[-a/2,a/2]^2} \varepsilon(x,y)\,e^{+i(m G_0 x + n G_0 y)}\,\mathrm{d}x\,\mathrm{d}y .
```

For circular holes of radii $`r_1, r_2`$ centered at $`\mathbf{r}_{1,2} = (\mp d_x/2, \mp d_y/2)`$, the Fourier coefficients evaluate analytically in terms of first-order Bessel functions $`J_1`$:

```math
\xi_{m,n} = (\varepsilon_{\text{hole}} - \varepsilon_{\text{host}})\sum_{j=1}^2 \frac{r_j}{a}\frac{J_1\!\left(2\pi\sqrt{m^2+n^2}\,r_j/a\right)}{\sqrt{m^2+n^2}}\,e^{+i G_0(m x_j + n y_j)} .
```

At the second-order Bragg condition $`\beta_0 = 2\pi / a`$, the fundamental vertically guided $`\text{TE}_0`$ profile $`\Theta_0(z)`$ and effective index $`n_{\text{eff}} = \beta_0 / k_0`$ satisfy (`solve_vertical_slab_mode`):

```math
\left[\frac{\mathrm{d}^2}{\mathrm{d}z^2} + k_0^2 \varepsilon_{\text{slab}}(z)\right]\Theta_0(z) = \beta_0^2 \Theta_0(z), \qquad
\int_{-\infty}^{\infty} |\Theta_0(z)|^2\,\mathrm{d}z = 1, \qquad
\Gamma_{\text{PhC}} = \int_{z_{\text{PhC,min}}}^{z_{\text{PhC,max}}} |\Theta_0(z)|^2\,\mathrm{d}z .
```

**Vertical Green's functions and optical theorem.** First-order diffraction of the four basic waves $`\mathbf{v} = (R_x, S_x, R_y, S_y)^T`$ (propagating along $`\pm x`$ and $`\pm y`$ with TE polarization) by $`\xi_{\pm 1, 0}`$ and $`\xi_{0, \pm 1}`$ drives the $`(0,0)`$ surface-radiating wave $`\Phi_{\text{rad}}(z)`$ at $`\mathbf{K}_{0,0} = \mathbf{0}`$, while diffraction by $`\xi_{\pm 1, \pm 1}`$ drives evanescent waves $`\Phi_{1,1}(z)`$ at $`|\mathbf{K}_{\pm 1,\pm 1}|^2 = 2\beta_0^2`$ (`solve_vertical_greens_functions`):

```math
\left[\frac{\mathrm{d}^2}{\mathrm{d}z^2} + k_0^2\varepsilon_{\text{slab}}(z)\right]\Phi_{\text{rad}}(z) = -k_0^2\mathbf{1}_{\text{PhC}}(z)\Theta_0(z), \qquad
\Phi_{\text{rad}}'(z_{\max,\min}) = \mp i k_0 n_{\text{clad}}\Phi_{\text{rad}}(z_{\max,\min}) .
```

With the overlap integral $`\mathcal{I}_{\text{rad}} = \int_{\text{PhC}} \Theta_0(z)\Phi_{\text{rad}}(z)\,\mathrm{d}z`$ and normalized response $`\chi_{\text{rad}} = \mathcal{I}_{\text{rad}} / \Gamma_{\text{PhC}}`$, integration by parts yields the exact optical theorem:

```math
-\operatorname{Im}(\mathcal{I}_{\text{rad}}) = \frac{n_{\text{clad}}}{k_0}\left(|\Phi_{\text{rad}}(z_{\max})|^2 + |\Phi_{\text{rad}}(z_{\min})|^2\right) > 0 .
```

**Infinite-crystal $`4\times 4`$ CWT eigenproblem and $`C_{4v}`$ band-edge modes.** For the basic wave vector $`\mathbf{v} = (R_x, S_x, R_y, S_y)^T`$ with in-plane wavevectors $`\beta_0(m_\alpha, n_\alpha) \in \{\beta_0(\pm 1,0), \beta_0(0,\pm 1)\}`$ and TE unit vectors $`\hat{\mathbf{e}}_0 = \hat{\mathbf{e}}_1 = \hat{\mathbf{y}}`$ and $`\hat{\mathbf{e}}_2 = \hat{\mathbf{e}}_3 = \hat{\mathbf{x}}`$, the $`4\times 4`$ coupling matrix $`\mathbf{C} = \mathbf{C}_{\text{rad}} + \mathbf{C}_{1\text{D}} + \mathbf{C}_{2\text{D}}`$ (`compute_cwt_coupling_coefficients`) follows Liang *et al.* [2011]:

```math
(\mathbf{C}_{1\text{D}})_{\alpha\beta} = -\frac{k_0^2}{2\beta_0}\Gamma_{\text{PhC}}(\hat{\mathbf{e}}_\alpha\cdot\hat{\mathbf{e}}_\beta)\xi_{m_\alpha - m_\beta, n_\alpha - n_\beta}\;(\alpha\neq\beta), \qquad
(\mathbf{C}_{\text{rad}})_{\alpha\beta} = -\frac{k_0^2}{2\beta_0}\mathcal{I}_{\text{rad}}(\hat{\mathbf{e}}_\alpha\cdot\hat{\mathbf{e}}_\beta)\xi_{m_\alpha, n_\alpha}\xi_{-m_\beta, -n_\beta},
```

```math
(\mathbf{C}_{2\text{D}}^{(T)})_{\alpha\beta} = -\frac{k_0^2}{2\beta_0}\sum_{m^2+n^2 > 1} \mathcal{I}_{m,n}(\hat{\mathbf{e}}_\alpha\cdot\hat{\mathbf{t}}_{m,n})(\hat{\mathbf{t}}_{m,n}\cdot\hat{\mathbf{e}}_\beta)\xi_{m_\alpha - m, n_\alpha - n}\xi_{m - m_\beta, n - n_\beta}, \qquad
\hat{\mathbf{t}}_{m,n} = \frac{n\hat{\mathbf{x}} - m\hat{\mathbf{y}}}{\sqrt{m^2+n^2}} .
```

Here $`\mathcal{I}_{m,n} = \int_{\text{PhC}} \Theta_0(z)\Phi_{m,n}(z)\,\mathrm{d}z > 0`$ is the vertical Green's function overlap of the $`(m,n)`$ evanescent TE diffraction wave at $`|\mathbf{K}_{m,n}|^2 = (m^2+n^2)\beta_0^2`$, and two-step scattering through the $`(\pm 1, \pm 1)`$ orders ($`R_x \to (\pm 1,\pm 1) \to R_y, S_y`$) mediates the leading 2D orthogonal coupling via the first-order harmonics $`\xi_{0,\pm 1}\xi_{\pm 1,0}`$. When `include_longitudinal=True`, `compute_cwt_coupling_coefficients` also adds the higher-order longitudinal (in-plane depolarization, $`\hat{\mathbf{l}}_{m,n} = (m\hat{\mathbf{x}} + n\hat{\mathbf{y}})/\sqrt{m^2+n^2}`$) contribution $`\mathbf{C}_{2\text{D}}^{(L)}`$ associated with the inverse-permittivity harmonics $`\zeta_{m,n}`$ of $`1/\varepsilon(x,y)`$. For an infinite crystal with in-plane Bloch wavevector $`\mathbf{k}_\parallel = (k_x, k_y)`$ relative to $`\Gamma`$, the $`4\times 4`$ eigenvalue problem (`solve_infinite_cwt`, `compute_cwt_band_structure`) is

```math
\big(\operatorname{diag}(+k_x, -k_x, +k_y, -k_y) + \mathbf{C}\big)\mathbf{v}_\nu = \tilde{\delta}_\nu\mathbf{v}_\nu, \qquad
\tilde{\delta}_\nu = \delta_\nu + i\frac{\alpha_{v,\nu}}{2}, \qquad
f_\nu = f_{\text{B}}\!\left(1 + \frac{\delta_\nu}{\beta_0}\right), \qquad
Q_\nu = \frac{\beta_0}{\alpha_{v,\nu}} .
```

For a $`C_{4v}`$-symmetric unit cell at $`\Gamma`$ ($`\mathbf{k}_\parallel = \mathbf{0}`$), Modes A ($`A_2`$, $`\mathbf{v}_A \propto (1,-1,-1,1)^T`$) and B ($`B_2`$, $`\mathbf{v}_B \propto (1,-1,1,-1)^T`$) are symmetry-protected bound states in the continuum ($`\alpha_{v,A} = \alpha_{v,B} = 0`$, $`Q = \infty`$), whereas Modes C and D ($`E`$ doublet, $`\mathbf{v}_C \propto (1,1,0,0)^T`$, $`\mathbf{v}_D \propto (0,0,1,1)^T`$) are degenerate and surface-radiating.

**Finite-size 2D CWT and double-lattice feedback cancellation.** On a finite square cavity $`[-L/2, L/2]^2`$ with open boundaries $`R_x(-L/2, y) = S_x(+L/2, y) = R_y(x, -L/2) = S_y(x, +L/2) = 0`$, the spatial derivatives $`\operatorname{diag}(+i\partial_x, -i\partial_x, +i\partial_y, -i\partial_y)`$ are discretized on a 2D Gauss–Lobatto–Legendre (GLL) grid with Summation-By-Parts (SBP) matrices $`W D + D^T W = \mathbf{e}_N\mathbf{e}_N^T - \mathbf{e}_0\mathbf{e}_0^T`$ and Simultaneous Approximation Term (SAT) upwind boundary penalties (`solve_finite_cwt`). Every eigenmode satisfies the exact discrete Poynting power balance

```math
\alpha_{\text{th}} = 2\operatorname{Im}(\tilde{\delta}) = \alpha_v + \alpha_\parallel
```

to machine precision ($`\sim 10^{-12}`$). In a strongly over-coupled single-lattice PCSEL ($`|C_{12}| L \gg 1`$), the perimeter leakage scales as $`\alpha_\parallel \propto L^{-3}`$ while finite-envelope $`\mathbf{k}_\parallel\cdot\mathbf{p}`$ mixing with the bright upper band produces vertical radiation $`\alpha_v \propto L^{-2}`$, so the threshold gain margin $`\Delta\alpha_{\text{th}}(L) = \Delta\alpha_v(L) + \Delta\alpha_\parallel(L)`$ crosses over from mixed $`L^{-3}/L^{-2}`$ behavior at intermediate $`L`$ to an asymptotic $`\Delta\alpha_{\text{th}} \propto L^{-2}`$ collapse at millimeter apertures. In a double-lattice PCSEL (`double_lattice_coupling_scan`) with a second hole shifted by $`d_x = d_y \approx a/4`$, the $`(2,0)`$ Bragg phase shifts by $`\pi`$ ($`R \to 0`$) while the radius ratio $`r_2/r_1`$ tunes the imaginary Hermitian coupling $`I`$ to balance the radiation-mediated non-Hermitian coupling $`\mu`$ at the unidirectional coupling / exceptional-point root $`C_{12} = R + i(\mu + I) = 0`$ ($`\sqrt{C_{12}C_{21}} = 0`$), expanding the mode across millimeter-scale cavities and restoring a wide single-mode threshold margin $`\Delta\alpha_{\text{th}} / \alpha_{\text{th}}`$ [Yoshida *et al.*, 2019; Inoue *et al.*, 2022; Yoshida *et al.*, 2023].

**Assumptions and limits.** Standard 3D-CWT assumes weak-to-moderate index contrast or fill factor ($`f = \pi r^2/a^2 \lesssim 15\%`$) so that a single mode-independent vertical slab profile $`\Theta_0(z)`$ and lowest-order Fourier harmonics ($`|m|, |n| \le 2`$) suffice. At large hole fill factors ($`r/a \gtrsim 0.24`$, $`f \gtrsim 18\%`$), the antisymmetric modes C/D have field antinodes inside the low-index hole where the effective PhC permittivity $`\varepsilon_0 - |\xi_{2,0}|`$ approaches or drops below $`\varepsilon_{\text{clad}}`$, expelling $`\Theta_{C,D}(z)`$ into the cladding (`dressed_vertical_profile=True` captures the leading-order shift, while full 3D FIT resolves the exact 3D vector field).

References:
- K. Sakai, E. Miyai and S. Noda, "Coupled-wave theory for square-lattice photonic crystal lasers with TE polarization", *IEEE J. Quantum Electron.* **46**(5), 788–795 (2010), [doi:10.1109/JQE.2009.2037597](https://doi.org/10.1109/JQE.2009.2037597).
- Y. Liang, C. Peng, K. Sakai, S. Iwahashi and S. Noda, "Three-dimensional coupled-wave model for square-lattice photonic crystal lasers with transverse electric polarization: A general approach", *Phys. Rev. B* **84**(19), 195119 (2011), [doi:10.1103/PhysRevB.84.195119](https://doi.org/10.1103/PhysRevB.84.195119).
- Y. Liang, C. Peng, K. Sakai, S. Iwahashi and S. Noda, "Three-dimensional coupled-wave analysis for square-lattice photonic crystal surface emitting lasers with transverse-electric polarization: finite-size effects", *Opt. Express* **20**(14), 15945–15961 (2012), [doi:10.1364/OE.20.015945](https://doi.org/10.1364/OE.20.015945).
- M. Yoshida, M. De Zoysa, K. Ishizaki, Y. Tanaka, M. Kawasaki, R. Hatsuda, B. Song, J. Gelleta and S. Noda, "Double-lattice photonic-crystal resonators enabling high-brightness semiconductor lasers with symmetric narrow-divergence beams", *Nat. Mater.* **18**, 121–128 (2019), [doi:10.1038/s41563-018-0242-y](https://doi.org/10.1038/s41563-018-0242-y).
- T. Inoue, M. Yoshida, J. Gelleta, K. Izumi, K. Yoshida, K. Ishizaki, M. De Zoysa and S. Noda, "General recipe to realize photonic-crystal surface-emitting lasers with 100-W-to-1-kW single-mode operation", *Nat. Commun.* **13**, 3262 (2022), [doi:10.1038/s41467-022-30910-7](https://doi.org/10.1038/s41467-022-30910-7).
- M. Yoshida, S. Katsuno, T. Inoue, J. Gelleta, K. Izumi, M. De Zoysa, K. Ishizaki and S. Noda, "High-brightness scalable continuous-wave single-mode photonic-crystal laser", *Nature* **618**, 727–732 (2023), [doi:10.1038/s41586-023-06059-8](https://doi.org/10.1038/s41586-023-06059-8).


### Electromagnetic particle-in-cell (`wakis.particles`)

The `wakis.particles` package provides a self-consistent relativistic electromagnetic particle-in-cell module coupled directly to Wakis's Finite Integration Technique (`SolverFIT3D`) time-domain loop. Note the naming convention: `wakis.particles` refers to charged macroparticle kinematics and self-consistent Vlasov–Maxwell evolution, whereas `wakis.subgrid.photonic_circuit` denotes *photonic integrated circuits*.

#### 1. Discrete charge conservation in FIT notation

In the Finite Integration Technique (FIT), the electric field $\mathbf{E}$ [V/m] and current density $\mathbf{J}$ [A/m$^2$] live on primal edges $e$, while the magnetic field $\mathbf{H}$ [A/m] lives on dual edges $\tilde{e}$. Let $\tilde{\mathbf{A}} = \operatorname{diag}(\tilde{A}_e) = \operatorname{diag}(\mathrm{itA}_e^{-1})$ denote the diagonal matrix of dual face areas [m$^2$] associated with the primal edges. In integral FIT variables, the dual-face electric displacement flux is $\tilde{\mathbf{d}} = \tilde{\mathbf{A}}\,\boldsymbol{\varepsilon}\mathbf{E}$ [C] and the dual-face electric current is $\tilde{\mathbf{i}} = \tilde{\mathbf{A}}\mathbf{J}$ [A]. Discrete Ampère–Maxwell's law on the dual complex reads

```math
\frac{\tilde{\mathbf{d}}^{n+1} - \tilde{\mathbf{d}}^{n}}{\Delta t} = \tilde{\mathbf{C}}\,\hat{\mathbf{h}}^{n+1/2} - \tilde{\mathbf{i}}^{n+1/2},
```

which corresponds to Wakis's primal-edge field update $\mathbf{E}^{n+1} = \mathbf{E}^n + \Delta t\left(\mathbf{B}_{\text{curl}}\mathbf{H}^{n+1/2} - \boldsymbol{\varepsilon}^{-1}\mathbf{J}^{n+1/2}\right)$. Left-multiplying by the dual divergence incidence matrix $\tilde{\mathbf{S}} = -\mathbf{G}^T$ (which sums the outward fluxes through the six dual faces bounding each dual volume / primal node) and invoking the exact topological identity $\tilde{\mathbf{S}}\tilde{\mathbf{C}} = \mathbf{0}$ yields

```math
\frac{\tilde{\mathbf{S}}\tilde{\mathbf{d}}^{n+1} - \tilde{\mathbf{S}}\tilde{\mathbf{d}}^{n}}{\Delta t} = -\tilde{\mathbf{S}}\tilde{\mathbf{i}}^{n+1/2}.
```

Let $\mathbf{q}^n$ [C] be the discrete charge assigned to the primal nodes (dual control volumes) at time $t_n = n\Delta t$. Discrete Gauss's law $\tilde{\mathbf{S}}\tilde{\mathbf{d}}^n = \mathbf{q}^n$ is preserved to floating-point round-off for all time steps $n \ge 0$ if and only if:

1. The initial electric field satisfies $\tilde{\mathbf{S}}\tilde{\mathbf{d}}^0 = \mathbf{q}^0$ (or for a neutral / stationary background with initial charge $\mathbf{q}^0$, $\tilde{\mathbf{S}}(\tilde{\mathbf{d}}^n - \tilde{\mathbf{d}}^0) = \mathbf{q}^n - \mathbf{q}^0$), and
2. The deposited dual-face currents $\tilde{\mathbf{i}}^{n+1/2}$ satisfy the exact discrete continuity equation on the dual complex:

```math
\tilde{\mathbf{S}}\tilde{\mathbf{i}}^{n+1/2} = -\frac{\mathbf{q}^{n+1} - \mathbf{q}^n}{\Delta t}.
```

Define $W_e^{n+1/2} = \Delta t\,\tilde{i}_e^{n+1/2}$ [C] as the net charge that crosses dual face $\tilde{e}$ during the step $t_n \to t_{n+1}$. Then the discrete continuity condition is purely topological in index space:

```math
\sum_{e \in \partial \tilde{V}_{i,j,k}} s_{i,j,k;e}\,W_e^{n+1/2} = -\left(q_{i,j,k}^{n+1} - q_{i,j,k}^n\right),
```

and the current density stored in `solver.J` on primal edge $e$ is obtained by dividing $W_e^{n+1/2}$ by $\Delta t$ and the dual face area $\tilde{A}_e = 1 / \mathrm{itA}_e$:

```math
J_e^{n+1/2} = \frac{W_e^{n+1/2}}{\Delta t\,\tilde{A}_e} = \frac{W_e^{n+1/2}\,\mathrm{itA}_e}{\Delta t} \qquad [\text{A/m}^2].
```

Because $\tilde{\mathbf{S}}\tilde{\mathbf{C}} = \mathbf{0}$ and the divergence sum $\tilde{\mathbf{S}}\mathbf{W}$ depend only on cell connectivity, **exact charge conservation holds on arbitrary non-uniform (graded) tensor-product meshes** provided that both the node charge $q_{i,j,k}$ and the charge flux $W_e$ are evaluated in logical coordinates $\boldsymbol{\xi} = (\xi, \eta, \zeta)$, where

```math
\xi(x) = i + \frac{x - x_i}{\Delta x_i}, \qquad x \in [x_i, x_{i+1}], \qquad \Delta x_i = x_{i+1} - x_i,
```

implemented via `LogicalGridMap` (`np.searchsorted` on the primal node arrays `grid.x, grid.y, grid.z`). The diagnostic `gauss_residual(solver, species)` computes the normalized maximum residual across all interior vacuum primal nodes (`solver.py`):

```math
\mathcal{R}_{\text{Gauss}}^n = \frac{\left\|\left(\tilde{\mathbf{S}}\tilde{\mathbf{d}}^n - (\mathbf{q}_{\text{nodes}}^n + \mathbf{q}_{\text{bg}}^n)\right)\big|_{\text{vac}}\right\|_{\infty}}{\max\!\left(\left\|\mathbf{q}_{\text{nodes}}^n\big|_{\text{vac}}\right\|_{\infty},\; q_{\text{ref}},\; 10^{-30}\right)},
```

where $\mathbf{q}_{\text{bg}}^0 = \tilde{\mathbf{S}}\tilde{\mathbf{d}}^0 - \mathbf{q}_{\text{nodes}}^0$ (`solver._particles_q_bg`) captures any initial immobile background charge and accumulates neutralizing image charges $-\mathbf{q}_{\text{inj}}$ left behind at emitter planes and charges $+\mathbf{q}_{\text{abs}}$ deposited onto boundary or collector surfaces before particle removal, and $q_{\text{ref}} = \|\mathbf{q}_{\text{nodes}}^0\|_{\infty}$ (`solver._particles_q_scale_ref`, or $|\sum q_{\text{inj}}|$ when starting from an empty domain).

#### 2. Leapfrog time-level centring and the `mid_step` hook

Macroparticles store positions $\mathbf{x}_p^n$ [m] at integer time steps $t_n = n\Delta t$ (collocated in time with $\mathbf{E}^n$) and relativistic proper velocities $\mathbf{u}_p^{n-1/2} = \gamma_p^{n-1/2}\mathbf{v}_p^{n-1/2}$ [m/s] at half-integer steps $t_{n-1/2}$ (collocated in time with $\mathbf{H}^{n-1/2}$), where $\gamma = \sqrt{1 + |\mathbf{u}|^2/c^2}$ is the Lorentz factor. `SolverFIT3D` exposes a `mid_step` hook (`solver._mid_step_hooks`, registered via `solver.register_mid_step(fn)`) that executes immediately *after* the magnetic-field update $\mathbf{H}^{n-1/2} \to \mathbf{H}^{n+1/2}$ (including any CPML magnetic flux correction) and *before* the electric-field update $\mathbf{E}^n \to \mathbf{E}^{n+1}$. When no `mid_step` hook is registered, the boolean guard `if self._mid_step_hooks:` executes in $O(1)$ and leaves the field update bit-identical (`np.testing.assert_array_equal`).

During step $n$, `ParticleSolver._mid_step_hook()` (registered on the solver by `ParticleSolver.attach()`) executes the six-stage cycle:

1. **Time-centred magnetic field**: $\mathbf{B}_{\text{grid}}^n = \frac{1}{2}\mu_0\left(\mathbf{H}^{n-1/2} + \mathbf{H}^{n+1/2}\right)$ at dual edges, where $\mathbf{H}^{n-1/2}$ is captured before the magnetic-field update (`solver._capture_mid_step_H()`). On the first step ($n = 0$), `_initialize_species_half_step()` automatically back-pushes any synchronized species (`sp.u_is_synced == True`) by $-\Delta t/2$ from $\mathbf{u}^0$ to $\mathbf{u}^{-1/2}$ using $\mathbf{E}^0$ and $\mathbf{B}^0$. Conversely, `ParticleSolver.kinetic_energy(synchronised=True)` half-pushes $\mathbf{u}^{n-1/2} \to \mathbf{u}^n$ by $+\Delta t/2$ on a temporary copy using $\mathbf{E}^n$ and $\mathbf{B}^n = \frac{1}{2}\mu_0(\mathbf{H}^{n-1/2} + \mathbf{H}^{n+1/2})$ (with $\mathbf{H}^{n+1/2} = \mathbf{H}^{n-1/2} - \Delta t\,\tilde{\mathbf{D}}_s\mathbf{D}_\mu^{-1}\mathbf{D}_A^{-1}\mathbf{C}\mathbf{E}^n$) to evaluate second-order time-centred kinetic energy at $t_n$.
2. **Field gather**: Interpolate $\mathbf{E}^n(\mathbf{x}_p^n)$ and $\mathbf{B}^n(\mathbf{x}_p^n) = \mathbf{B}_{\text{grid}}^n(\mathbf{x}_p^n) + \mathbf{B}_{\text{ext}}(\mathbf{x}_p^n, t_n)$ to each particle's logical position $\boldsymbol{\xi}_p^n$.
3. **Momentum push**: Advance $\mathbf{u}_p^{n-1/2} \to \mathbf{u}_p^{n+1/2}$ over $\Delta t$ using the selected relativistic pusher (`"boris"`, `"vay"`, or `"higuera_cary"`).
4. **Position advance**: Advance $\mathbf{x}_p^{n+1} = \mathbf{x}_p^n + \Delta t\,\mathbf{u}_p^{n+1/2} / \gamma_p^{n+1/2}$ (periodic axes wrap modularly after current deposition).
5. **Current deposition**: Deposit the exact charge flux $W_e^{n+1/2}$ along each straight segment $\boldsymbol{\xi}_p^n \to \boldsymbol{\xi}_p^{n+1}$ via the 3D Esirkepov decomposition and add $J_e^{n+1/2} = W_e^{n+1/2}\,\mathrm{itA}_e/\Delta t$ into `solver.J` (preserving any external `CurrentSource` writing to `solver.J` in `pre_step`).
6. **Boundaries and injection**: Truncate trajectories that cross domain boundaries, CPML inner faces, PEC/solid cells, or user `Collector` regions at the exact entry coordinate $\boldsymbol{\xi}_{\text{stop}}$, record absorbed charge and kinetic energy, compact the `Species` arrays, and inject new macroparticles from `BeamInjector` planes.

#### 3. Relativistic particle pushers

All three pushers solve the discrete Lorentz equation

```math
\frac{\mathbf{u}^{n+1/2} - \mathbf{u}^{n-1/2}}{\Delta t} = \frac{q}{m}\left(\mathbf{E}^n + \bar{\mathbf{v}}^n \times \mathbf{B}^n\right), \qquad \gamma = \sqrt{1 + \frac{|\mathbf{u}|^2}{c^2}},
```

via an electric half-kick $\mathbf{u}^- = \mathbf{u}^{n-1/2} + \boldsymbol{\varepsilon}$, a relativistic magnetic rotation $\mathbf{u}^- \to \mathbf{u}^+$, and a second half-kick $\mathbf{u}^{n+1/2} = \mathbf{u}^+ + \boldsymbol{\varepsilon}$, where $\boldsymbol{\varepsilon} = \frac{q\Delta t}{2m}\mathbf{E}^n$ [m/s] and $\boldsymbol{\tau} = \frac{q\Delta t}{2m}\mathbf{B}^n$ [dimensionless]:

- **Boris pusher** (`push_boris`, default) [Boris, 1970; Birdsall & Langdon, 1991]: Evaluates $\gamma^- = \sqrt{1 + |\mathbf{u}^-|^2/c^2}$ at the intermediate state and rotates by $\mathbf{t} = \boldsymbol{\tau}/\gamma^-$, $\mathbf{s} = 2\mathbf{t}/(1 + |\mathbf{t}|^2)$:

```math
\mathbf{u}' = \mathbf{u}^- + \mathbf{u}^- \times \mathbf{t}, \qquad
\mathbf{u}^+ = \mathbf{u}^- + \mathbf{u}' \times \mathbf{s}.
```

  Boris is volume-preserving in $(\mathbf{x}, \mathbf{u})$ phase space and exact for pure electric or pure magnetic fields up to the time-step phase error $\omega_c^{\text{num}} = (2/\Delta t)\arctan(\omega_c\Delta t / (2\gamma))$, so the discrete guiding-centre Larmor radius $r_L = u_\perp / (\gamma\omega_c)$ has $O(\Delta t^2)$ chord error. However, because $\mathbf{E} + \mathbf{v}\times\mathbf{B} = \mathbf{0}$ does not imply $\mathbf{u}^+ = \mathbf{u}^-$ when $\gamma^-$ differs between the half-kicks, Boris exhibits a spurious $\mathbf{E}\times\mathbf{B}$ drift in crossed relativistic fields ($E_y = v_d B_z$, $\gamma_d = (1 - v_d^2/c^2)^{-1/2} \gg 1$).

- **Vay pusher** (`push_vay`) [Vay, 2008]: Replaces the average velocity in the magnetic term by $\bar{\mathbf{v}} = (\mathbf{v}^{n-1/2} + \mathbf{v}^{n+1/2})/2$, leading to $\mathbf{u}' = \mathbf{u}^{n-1/2} + 2\boldsymbol{\varepsilon} + (\mathbf{u}^{n-1/2}/\gamma^{n-1/2})\times\boldsymbol{\tau}$ and a closed quadratic equation for $(\gamma^{n+1/2})^2$:

```math
\sigma = 1 + \frac{|\mathbf{u}'|^2}{c^2} - |\boldsymbol{\tau}|^2, \qquad
u^* = \frac{\mathbf{u}'\cdot\boldsymbol{\tau}}{c}, \qquad
\gamma^{n+1/2} = \sqrt{\frac{\sigma + \sqrt{\sigma^2 + 4\left(|\boldsymbol{\tau}|^2 + (u^*)^2\right)}}{2}}.
```

  Setting $\mathbf{t} = \boldsymbol{\tau}/\gamma^{n+1/2}$ and $s = (1 + |\mathbf{t}|^2)^{-1}$, the updated momentum is $\mathbf{u}^{n+1/2} = s\left[\mathbf{u}' + (\mathbf{u}'\cdot\mathbf{t})\mathbf{t} + \mathbf{u}'\times\mathbf{t}\right]$. By construction, if $\mathbf{E} + \mathbf{v}^{n-1/2}\times\mathbf{B} = \mathbf{0}$ initially, then $\mathbf{u}^{n+1/2} = \mathbf{u}^{n-1/2}$ **identically**, so Vay reproduces uniform $\mathbf{E}\times\mathbf{B}$ drift to machine precision at arbitrary $\gamma_d$.

- **Higuera–Cary pusher** (`push_higuera_cary`) [Higuera & Cary, 2017]: Retains the symmetric Boris half-kick structure ($\mathbf{u}^- = \mathbf{u}^{n-1/2} + \boldsymbol{\varepsilon}$) so that the Jacobian in $(\mathbf{x}, \mathbf{u})$ phase space is strictly unity ($\det\partial(\mathbf{x}^{n+1},\mathbf{u}^{n+1/2})/\partial(\mathbf{x}^n,\mathbf{u}^{n-1/2}) = 1$), while solving for the intermediate Lorentz factor $\gamma_{\text{new}}$ from

```math
\gamma_-^2 = 1 + \frac{|\mathbf{u}^-|^2}{c^2}, \qquad
\sigma = \gamma_-^2 - |\boldsymbol{\tau}|^2, \qquad
u^* = \frac{\mathbf{u}^-\cdot\boldsymbol{\tau}}{c}, \qquad
\gamma_{\text{new}} = \sqrt{\frac{\sigma + \sqrt{\sigma^2 + 4\left(|\boldsymbol{\tau}|^2 + (u^*)^2\right)}}{2}},
```

  and applying the standard Boris rotation with $\mathbf{t} = \boldsymbol{\tau}/\gamma_{\text{new}}$. Higuera–Cary simultaneously preserves phase-space volume and eliminates the spurious relativistic $\mathbf{E}\times\mathbf{B}$ drift.

#### 4. B-spline shape functions, Esirkepov current deposition, and Galerkin gather

In logical coordinates $\xi = x/\Delta x$, a macroparticle of shape order $p \in \{1, 2, 3\}$ has factorized assignment weight $S^{(p)}(\boldsymbol{\xi}_n - \boldsymbol{\xi}_p) = S^{(p)}(i - \xi_p)\,S^{(p)}(j - \eta_p)\,S^{(p)}(k - \zeta_p)$, where the 1D cardinal B-splines are:

- **Cloud-in-Cell (`p = 1`, CIC, default)**: 2-node stencil around $i_0 = \lfloor\xi\rfloor$ with fractional offset $\delta = \xi - i_0 \in [0, 1)$:

```math
w_0^{(1)} = 1 - \delta, \qquad w_1^{(1)} = \delta.
```

- **Triangular-Shaped Cloud (`p = 2`, TSC)**: 3-node stencil around the nearest integer node $i_0 = \lfloor\xi + 1/2\rfloor$ with offset $\delta = \xi - i_0 \in [-1/2, 1/2)$:

```math
w_{-1}^{(2)} = \frac{1}{2}\left(\frac{1}{2} - \delta\right)^2, \qquad
w_0^{(2)} = \frac{3}{4} - \delta^2, \qquad
w_{+1}^{(2)} = \frac{1}{2}\left(\frac{1}{2} + \delta\right)^2.
```

- **Piecewise Cubic Spline (`p = 3`, PCS)**: 4-node stencil around $i_0 = \lfloor\xi\rfloor - 1$ (`bspline_weights_1d(..., order=3)`).

**Esirkepov 3D decomposition** (`deposit_current_esirkepov`) [Villasenor & Buneman, 1992; Esirkepov, 2001]: Under the CFL condition $|\Delta\xi|, |\Delta\eta|, |\Delta\zeta| \le 1$, a particle moving from $\boldsymbol{\xi}^n$ to $\boldsymbol{\xi}^{n+1}$ overlaps at most $M = p + 3$ stencil nodes per axis anchored at the initial base node $\mathbf{i}_0^n$. Define the 1D weight differences $\Delta S_x(i) = S^{(p)}(i - \xi^{n+1}) - S^{(p)}(i - \xi^n)$ (and analogously $\Delta S_y(j)$, $\Delta S_z(k)$). The 3D change in node charge factorizes into exact telescope differences along the three coordinate axes:

```math
S^{(p)}_{i,j,k}(\boldsymbol{\xi}^{n+1}) - S^{(p)}_{i,j,k}(\boldsymbol{\xi}^n)
= \Delta S_x(i)\,W_{x}(j,k) + \Delta S_y(j)\,W_{y}(i,k) + \Delta S_z(k)\,W_{z}(i,j),
```

with exact transverse weights [Esirkepov, 2001]:

```math
W_x(j,k) = S_y^n(j) S_z^n(k) + \frac{1}{2}\Delta S_y(j) S_z^n(k) + \frac{1}{2}S_y^n(j)\Delta S_z(k) + \frac{1}{3}\Delta S_y(j)\Delta S_z(k),
```

and cyclic permutations for $W_y(i,k)$ and $W_z(i,j)$. The charge $W_{x; i+1/2, j, k}$ crossing the $x$-directed dual face (primal edge $e_x(i,j,k)$) during $\Delta t$ is obtained by cumulative summation over the stencil index:

```math
W_{x; i, j, k}^{n+1/2} = -q_p w_p \sum_{m \le i} \Delta S_x(m)\,W_x(j,k),
```

which guarantees $\tilde{\mathbf{S}}\mathbf{W}^{n+1/2} = -(\mathbf{q}^{n+1} - \mathbf{q}^n)$ to floating-point round-off on every step.

**Galerkin (energy-conserving) vs momentum-conserving gather** (`gather_fields`):
- `gather="galerkin"` (default, energy-conserving): Interpolates $E_x$ using spline order $p-1$ along its staggered axis $x$ (evaluated at cell centres $i + 1/2$) and order $p$ along the nodal axes $y, z$, while dual-edge magnetic fields $B_x$ use order $p$ along $x$ and order $p-1$ along $y, z$. Because the derivative of the order-$p$ node spline is the difference of order-$(p-1)$ edge splines, the Galerkin gather is the exact transpose of the Esirkepov deposit in the small-step limit, ensuring energy consistency and suppressing aliasing-driven finite-grid heating. Because charge/current assignment (order $p$) and longitudinal electric-field interpolation (order $p-1$) use different spline orders, energy-conserving gathers retain a bounded oscillatory electrostatic self-force when a particle is displaced from cell symmetry planes ($x_p \neq i\Delta x, (i + 1/2)\Delta x$), whose magnitude decreases with higher spline order $p$ [Birdsall & Langdon, 1991, Ch. 8 & Ch. 10].
- `gather="momentum"` (momentum-conserving): Uses spline order $p$ along all three axes (evaluating staggered axes at $i + 1/2$). On a collocated symmetric electrostatic field solve where charge assignment and field interpolation share the identical nodal shape function $S^{(p)}$ on centered nodal differences $E_i = -(\phi_{i+1}-\phi_{i-1})/(2\Delta x)$, momentum-conserving gathers eliminate the isolated-particle electrostatic self-force identically [Birdsall & Langdon, 1991, Ch. 8]; on staggered Yee/FIT edges ($E_{i+1/2} = -(\phi_{i+1}-\phi_i)/\Delta x$), evaluating $S^{(p)}$ at $i + 1/2$ uses the higher smoothness of $S^{(p)}$ relative to $S^{(p-1)}$ to reduce the sub-cell self-force compared to `gather="galerkin"`.

![Relativistic particle pushers and Esirkepov charge conservation](img/particles_pushers_and_charge_conservation.png)

#### 5. Cold plasma oscillation dispersion relation (finite grid and finite $\Delta t$)

Consider a 1D cold electron plasma of uniform unperturbed density $n_0$ perturbed by a sinusoidal longitudinal mode $k = 2\pi / L_z$ along $z$ in a periodic box (`examples/017_particles_plasma_oscillation_and_gyration.py`). In the continuum limit ($\Delta z \to 0, \Delta t \to 0$), the plasma oscillates at $\omega_{p0} = \sqrt{n_0 e^2 / (\varepsilon_0 m_e)}$. On a discrete FIT grid with spacing $\Delta z$, time step $\Delta t$, Esirkepov current deposition of order $p$, and Galerkin electric-field gather of longitudinal order $p-1$, Fourier-transforming the linearized discrete equations of motion

```math
\frac{u_z^{n+1/2} - u_z^{n-1/2}}{\Delta t} = \frac{q}{m} E_{z,\text{gathered}}^n(z_p), \qquad
\frac{z_p^{n+1} - z_p^n}{\Delta t} = u_z^{n+1/2}, \qquad
\frac{E_{z,k+1/2}^{n+1} - E_{z,k+1/2}^n}{\Delta t} = -\frac{J_{z,k+1/2}^{n+1/2}}{\varepsilon_0}
```

yields the discrete harmonic oscillator leapfrog dispersion relation [Birdsall & Langdon, 1991, Ch. 4 & Ch. 8]:

```math
\left(\frac{2}{\Delta t}\sin\frac{\omega_p\Delta t}{2}\right)^2 = \omega_{p0}^2\,\kappa_{\text{grid}}^2(k\Delta z),
```

where the spatial grid attenuation factor $\kappa_{\text{grid}}^2(\theta)$ ($\theta \equiv k\Delta z$, $s \equiv \sin(\theta/2)$) is obtained by summing the product of the Fourier symbols of the Esirkepov longitudinal current deposit (order $p-1$ centred at staggered cell midpoints $k + 1/2$, with symbol $\hat{W}_{\text{dep}}(k_m) = e^{-i k_m \Delta z / 2}\operatorname{sinc}^{p}(\theta_m/2)$) and the longitudinal field gather (order $p_g$ centred at $k + 1/2$, where $p_g = p - 1$ for `"galerkin"` and $p_g = p$ for `"momentum"`, with conjugate symbol $\hat{W}_{\text{gat}}^*(k_m) = e^{+i k_m \Delta z / 2}\operatorname{sinc}^{p_g + 1}(\theta_m/2)$) over all Brillouin zone aliases $k_m = k + 2\pi m / \Delta z$ ($\theta_m = \theta + 2\pi m$, $\operatorname{sinc}(x) \equiv \sin x / x$):

```math
\kappa_{\text{grid}}^2(\theta)
= \sum_{m=-\infty}^{\infty} \hat{W}_{\text{dep}}(k_m)\,\hat{W}_{\text{gat}}^*(k_m)
= \sum_{m=-\infty}^{\infty} \left[\operatorname{sinc}\!\left(\frac{\theta}{2} + \pi m\right)\right]^{p + p_g + 1}.
```

Using $\sin(\theta/2 + \pi m) = (-1)^m \sin(\theta/2)$ together with the partial-fraction expansions $\sum_{m=-\infty}^{\infty} (\theta/2 + \pi m)^{-2} = \csc^2(\theta/2)$ (for even exponent $p + p_g + 1 = 2p$, `"galerkin"`) and $\sum_{m=-\infty}^{\infty} (-1)^m (\theta/2 + \pi m)^{-1} = \csc(\theta/2)$ (for odd exponent $p + p_g + 1 = 2p + 1$, `"momentum"`), differentiating with respect to $\theta/2$ yields the exact closed forms implemented in `cold_plasma_dispersion_discrete()`:

- **`p = 1` (CIC), `gather="galerkin"`** ($p_g = 0$, $N = 2$):
```math
\kappa_{\text{grid}}^2(\theta) = \sin^2\!\left(\frac{\theta}{2}\right)\sum_{m=-\infty}^{\infty} \frac{1}{(\theta/2 + \pi m)^2} = 1.
```
- **`p = 2` (TSC), `gather="galerkin"`** ($p_g = 1$, $N = 4$, from $\frac{1}{3!}\frac{\mathrm{d}^2}{\mathrm{d}z^2}\csc^2 z$):
```math
\kappa_{\text{grid}}^2(\theta) = \sin^4\!\left(\frac{\theta}{2}\right)\sum_{m=-\infty}^{\infty} \frac{1}{(\theta/2 + \pi m)^4} = 1 - \frac{2}{3}s^2.
```
- **`p = 1` (CIC), `gather="momentum"`** ($p_g = 1$, $N = 3$, from $\frac{1}{2!}\frac{\mathrm{d}^2}{\mathrm{d}z^2}\csc z$):
```math
\kappa_{\text{grid}}^2(\theta) = \sin^3\!\left(\frac{\theta}{2}\right)\sum_{m=-\infty}^{\infty} \frac{(-1)^m}{(\theta/2 + \pi m)^3} = 1 - \frac{1}{2}s^2.
```
- **`p = 2` (TSC), `gather="momentum"`** ($p_g = 2$, $N = 5$, from $\frac{1}{4!}\frac{\mathrm{d}^4}{\mathrm{d}z^4}\csc z$):
```math
\kappa_{\text{grid}}^2(\theta) = \sin^5\!\left(\frac{\theta}{2}\right)\sum_{m=-\infty}^{\infty} \frac{(-1)^m}{(\theta/2 + \pi m)^5} = 1 - \frac{5}{6}s^2 + \frac{1}{24}s^4.
```

![Cold plasma oscillation dispersion and energy conservation](img/particles_cold_plasma_oscillation.png)

#### 6. Boundaries, collectors, and beam injection

`ParticleBoundaries` handles four particle termination mechanisms at the end of every particle step:

1. **Domain boundaries** (`xmin..xmax`, `ymin..ymax`, `zmin..zmax`): Periodic axes wrap $\mathbf{x}_p^{n+1}$ modularly after depositing current across the periodic seam; non-periodic axes absorb particles at the exact boundary intersection $\boldsymbol{\xi}_{\text{stop}} = \boldsymbol{\xi}^n + \alpha(\boldsymbol{\xi}^{n+1} - \boldsymbol{\xi}^n)$ ($\alpha \in [0, 1]$) so that current is deposited only up to the wall, recording absorbed charge and kinetic energy under `"x_low"`, `"x_high"`, `"y_low"`, `"y_high"`, `"z_low"`, and `"z_high"`.
2. **CPML inner faces**: When any boundary uses `bc="cpml"`, particles are absorbed upon crossing the inner interface between the physical vacuum region and the `n_pml`-cell CPML layer (`x_low`, `x_high`, `y_low`, `y_high`, `z_low`, `z_high`), preventing unphysical charge accumulation inside the auxiliary PML variables.
3. **PEC / solid cell mask**: Any cell where all three primal edge permittivities vanish ($\mathrm{ieps}_x = \mathrm{ieps}_y = \mathrm{ieps}_z = 0$, e.g. from embedded CAD/STL conductors) or where an explicit `solid_mask` is True is flagged as solid. Particles entering a solid cell are truncated at the entry face and recorded under `"pec"`.
4. **User `Collector` regions**: Axis-aligned bounding boxes (`bounds=(xmin, xmax, ymin, ymax, zmin, zmax)`), planes (`plane=(axis, pos, direction)`), or custom predicates (`mask(x, y, z)`) that absorb incident macroparticles and record time-integrated absorbed charge [C] and relativistic kinetic energy $E_k = w(\gamma - 1)m c^2$ [J] on each collector (`col.absorbed_charge`, `col.absorbed_energy`), in the boundary dictionary (`ps.boundaries.absorbed_charge[name]`, `ps.boundaries.absorbed_energy[name]`), and as total scalars via `ps.absorbed_charge()` and `ps.absorbed_energy()`. Because the particle trajectory stops at $\boldsymbol{\xi}_{\text{stop}}$ and its charge $+q$ is added to `solver._particles_q_bg` upon removal, a collector located inside the vacuum interior retains the collected charge as fixed immobile space charge at the collector surface.
5. **`BeamInjector`**: Injects a cold or relativistic beam of current $I$ [A] and kinetic energy `energy_eV` [eV] (or Lorentz factor `gamma`) from a planar emitter `z = z0` with a deterministic fractional-particle accumulator (`_charge_accumulator`), guaranteeing that the time-integrated injected charge matches $\int I\,\mathrm{d}t$. Upon injection, the deposited emitter charge $-q_{\text{inj}}$ is subtracted from `solver._particles_q_bg` at `z = z0`: when `z0` lies on a PEC boundary face (`z = zmin` or `z = zmax` with `bc="pec"`), this represents the physical wall image charge where tangential $\mathbf{E} = 0$; if `z0` is placed inside the vacuum interior, $-q_{\text{inj}}$ remains at `z = z0` as a fixed immobile opposite space-charge sheet balancing the emitted beam charge.

#### 7. Validation summary (`examples/017_particles_plasma_oscillation_and_gyration.py`)

| Benchmark | Physical setup | Reference / theory | Measured Wakis result |
| :--- | :--- | :--- | :--- |
| **V1a: Relativistic gyration** | Electron at $\gamma = 5.0$ in $B_z = 0.10\text{ T}$, $120\text{ steps}/T_c$ | $r_L = 83.5036\text{ mm}$, $\omega_c = 3.51764\times 10^9\text{ rad/s}$ | Relative $r_L$ error: $3.43\times 10^{-4}$ (Boris/Vay), $1.37\times 10^{-5}$ (HC); $\omega_c$ error $\le 2.28\times 10^{-4}$ |
| **V1b: Relativistic $\mathbf{E}\times\mathbf{B}$ drift** | Crossed $E_y = v_d B_z$ at $\gamma_d = 1.1 \to 20$ | Drift displacement $\Delta x = v_d T$ | Boris error grows from $3.44\times 10^{-3}$ ($\gamma_d=1.1$) to $7.24\times 10^{-2}$ ($\gamma_d=20$); Vay & HC $\le 5.16\times 10^{-15}$ |
| **V1c: Hyperbolic motion & order** | Uniform $E_z = 1.5\times 10^7\text{ V/m}$ ($\gamma(T) = 5.10$); $\Delta t$ sweep | $z(T) = (mc^2/qE_z)(\gamma(T)-1)$; slope $= 2$ | $z(T)$ error $4.85\times 10^{-6}$, $u_z(T)$ error $\le 5.6\times 10^{-15}$; convergence order $2.00$ (Boris/Vay/HC) |
| **V2: 3D Esirkepov Gauss's law** | $1024$ relativistic particles ($\bar{\gamma} \approx 2.6$), $1000$ steps, uniform & graded 3D grids | $\mathcal{R}_{\text{Gauss}} \le 10^{-12}$ (machine round-off); naive $\mathbf{J}=q\mathbf{v}$ grows $O(1)$ | $p=1$: $8.86\times 10^{-14}$ (uniform), $2.11\times 10^{-14}$ (graded); $p=2$: $3.74\times 10^{-14}$ (uniform), $8.72\times 10^{-15}$ (graded); naive mutation $= 0.583$ |
| **V3: Cold plasma oscillation** | 1D periodic plasma ($32\text{ cells}/\lambda$, $\omega_{p0}/2\pi = 1.2\text{ GHz}$) | Birdsall–Langdon discrete $\omega_p^{\text{pred}}$; leapfrog osc. $(\omega_p\Delta t)^2/4 = 1.32\times 10^{-3}$ | $\omega_p$ error: $2.31\times 10^{-7}$ ($p=1$), $2.53\times 10^{-5}$ ($p=2$); leapfrog osc. $1.32\times 10^{-3}$ (secular drift $1.41\times 10^{-7}$); $\mathcal{R}_{\text{Gauss}} = 1.03\times 10^{-15}$ |

#### 8. GPU (`CuPy RawKernel`) acceleration and throughput (`examples/018_particles_gpu_throughput.py`)

When `SolverFIT3D(..., use_gpu=True)` is paired with device-resident `Species(..., use_gpu=True)`, `wakis.particles` executes the coupled particle-field cycle on the GPU (`xp = cupy`) via compiled CUDA C++ `RawKernel` routines (`wakis/particles/gpu_kernels.py`). On the standard Esirkepov fast path (periodic/PEC/CPML boundaries, plane or bounding-box collectors, and uniform external fields), `solver.one_step()` enqueues all kernels asynchronously on the current CUDA stream without device-to-host synchronization (`not ev.done`) and performs zero CuPy memory-pool allocations on non-sorting steps (while periodic cell sorting every `sort_every` steps reuses cached blocks in the CuPy memory pool via `cupy.argsort` without growing `pool.total_bytes()`):

1. **Kernel architecture (`wakis/particles/gpu_kernels.py`)**:
   - **Fused gather + relativistic push + position advance** (`gather_and_push_kernel`, `launch_gather_and_push_gpu`): One CUDA thread per active particle (`block_size = 256`) converts the physical position $(x_p^n, y_p^n, z_p^n)$ to logical coordinates $(\xi_p^n, \eta_p^n, \zeta_p^n)$ (by $O(1)$ affine scaling on uniform axes or device binary search on graded axes), evaluates the 1D nodal B-spline weights of order $p \in \{1, 2, 3\}$ and staggered B-spline weights of order $p_{\text{stag}} \in \{p-1, p\}$ (`gather="galerkin"` or `"momentum"`), interpolates the six field components $(E_x, E_y, E_z, B_x, B_y, B_z)$ from the flat Fortran-order FIT field arrays, adds any uniform or callable external field $\mathbf{B}_{\text{ext}}$, advances $\mathbf{u}_p^{n-1/2} \to \mathbf{u}_p^{n+1/2}$ using the selected relativistic pusher (`"boris"`, `"vay"`, or `"higuera_cary"`), and advances $\mathbf{x}_p^{n+1} = \mathbf{x}_p^n + \Delta t\,\mathbf{u}_p^{n+1/2}/\gamma_p^{n+1/2}$ together with $(\xi_p^{n+1}, \eta_p^{n+1}, \zeta_p^{n+1})$ in registers.
   - **Minimal-window 3D Esirkepov current deposition** (`deposit_esirkepov_kernel`, `deposit_current_esirkepov_gpu`): One CUDA thread per particle evaluates the 1D spline weights $S^0, S^1$ and differences $\Delta S = S^1 - S^0$ on the compact $M_{\min} = p + 2$ node window per axis ($3, 4, 5$ nodes for $p = 1, 2, 3$) anchored at $i_{\text{base}} = \min(b_0, b_1)$ (`esirkepov_1d_window_dev`, which also increments a device error counter `d_cfl_error` if $|b_1 - b_0| > 1$), forms the running cumulative sums $F_m = -\sum_{r=0}^m \Delta S_r$ for $m \in \{0, \dots, p\}$ in thread-local registers, and scatters the charge fluxes $(q_p w_p)\,F_m\,W_\perp$ into the primal-edge accumulators `Wx_out`, `Wy_out`, `Wz_out` via hardware `atomicAdd(double*, double)`. A CUDA kernel (`finalize_j_delta_kernel`, `finalize_j_delta_gpu`) converts $(W_x, W_y, W_z)$ into $J_e^{n+1/2} = W_e^{n+1/2}\,\mathrm{itA}_e/\Delta t$ and updates `solver.J` in-place.
   - **Asynchronous boundary ray-casting and 3-pass shared-memory stream compaction** (`boundary_prepare_paths_kernel`, `compact_scan_blocks_kernel`, `compact_scan_totals_kernel`, `compact_scatter_kernel`): Ray-casts each particle segment $\boldsymbol{\xi}_p^n \to \boldsymbol{\xi}_p^{n+1}$ against domain walls, CPML inner faces, PEC/solid cells (`solid_mask`), and user `Collector` boxes/planes entirely on the device, truncating absorbed paths at $\boldsymbol{\xi}_{\text{stop}}$ before current deposition and accumulating absorbed charge and kinetic energy into device arrays (`_d_absorbed_charge`, `_d_absorbed_energy`, `_d_absorbed_count`). Absorbed particles (`keep_mask == 0`) are removed by a 3-pass block prefix-sum (Hillis–Steele shared-memory scan) that writes the surviving count into a 1-element device tensor `_d_n_particles` (marking `_n_dirty_gpu = True`) while keeping the host launch bound `_n_launch_bound` on the CPU without synchronizing the stream.
   - **Hooked fused GPU field step (`wakis/gpu_fused.py`)**: `FusedStep._launch_halves()` calls `s._capture_mid_step_H()` before launching `fused_h`, then invokes `s._run_mid_step()` between `fused_h` and `fused_e`. When mid-step hooks are registered, `FusedLoop.supported()` returns `False` so `emsolve` steps through the hooked `FusedStep` path.

2. **Floating-point atomics, summation determinism, and exact Gauss conservation**:
   - In `gather_and_push_kernel` (compiled with `--fmad=false`), each thread writes exclusively to its own particle index $p$ using IEEE-754 `float64` arithmetic in the identical operation order as the CPU reference, so single-step GPU positions $\mathbf{x}_p^{n+1}$ and momenta $\mathbf{u}_p^{n+1/2}$ match the CPU NumPy reference bitwise ($0.0$ difference, tested against a bound of $8\,\varepsilon_{\text{mach}} = 1.78\times 10^{-15}$ across all $36$ combinations of pushers, gather modes, $p \in \{1, 2, 3\}$, and uniform/graded meshes in `tests/test_080_particles_gpu.py`).
   - In `deposit_esirkepov_kernel`, $n(e)$ non-zero stencil contributions $w_{e,k}$ ($k \in \mathcal{C}(e)$) accumulate into primal edge $e$ via concurrent `atomicAdd(double*, double)`. Because warp scheduling order is non-deterministic, floating-point addition order differs from the deterministic sequential CPU `np.bincount` reduction. By Higham's floating-point summation error bound [Higham, 2002, Sec. 3.1], each summation order of $n(e)$ terms is within $\gamma_{n(e)-1}\sum_{k \in \mathcal{C}(e)} |w_{e,k}|$ of the exact sum, so the single-step discrepancy between the two summation orders ($W_{e,\text{GPU}}$ and $W_{e,\text{CPU}}$) is bounded edge-by-edge by
     ```math
     \left|W_{e,\text{GPU}} - W_{e,\text{CPU}}\right| \le 2\,\gamma_{n(e)-1}\sum_{k \in \mathcal{C}(e)} \left|w_{e,k}\right|, \qquad \gamma_{n(e)-1} = \frac{(n(e)-1)\,u}{1 - (n(e)-1)\,u}, \qquad u = 2^{-53} \approx 1.11\times 10^{-16},
     ```
     where `esirkepov_edge_abs_sum_and_counts` (`wakis/particles/shapes.py`) evaluates both $\sum_{k \in \mathcal{C}(e)} |w_{e,k}|$ and the exact non-zero contribution count $n(e)$ on every primal edge $e$. In `tests/test_080_particles_gpu.py` and `examples/018_particles_gpu_throughput.json` (`validation_metrics.esirkepov_single_step_roundoff`, $N_p = 500$ particles on an $8\times 8\times 8$ periodic grid), the maximum per-edge contribution counts are $\max_e n(e) = 16$ ($\bar{n} = 5.51$) for $p=1$, $\max_e n(e) = 39$ ($\bar{n} = 21.49$) for $p=2$, and $\max_e n(e) = 81$ ($\bar{n} = 54.11$) for $p=3$, with measured relative $L_\infty$ differences $\|\mathbf{W}_{\text{GPU}} - \mathbf{W}_{\text{CPU}}\|_\infty / \|\mathbf{W}_{\text{CPU}}\|_\infty$ of $9.82\times 10^{-17}$ ($p=1$), $1.73\times 10^{-16}$ ($p=2$), and $4.08\times 10^{-16}$ ($p=3$) and maximum edge bound utilization $\max_e |W_{e,\text{GPU}} - W_{e,\text{CPU}}| / \left(2\,\gamma_{n(e)-1}\sum_k |w_{e,k}|\right)$ of $0.338$ ($p=1$), $0.088$ ($p=2$), and $0.032$ ($p=3$). In the coupled 60-step relativistic self-field plasma benchmark on an $8\times 8\times 8$ periodic grid with $N_p = 256$ high-weight macroparticles (`test_gpu_vs_cpu_coupled_v2_and_gauss`, `validation_metrics.coupled_v2_8x8x8_60steps`), the GPU vs CPU relative $L_\infty$ differences after $60$ steps are $9.74\times 10^{-16}$ in $\mathbf{x}$, $2.13\times 10^{-15}$ in $\mathbf{u}$, $5.69\times 10^{-15}$ in $\mathbf{E}$, $7.60\times 10^{-15}$ in $\mathbf{H}$, and $1.29\times 10^{-14}$ in $\mathbf{J}$ for $p=1$ (all below the empirical linear-growth budget $N_{\text{steps}} \times \max_e\!\left(2\,\gamma_{n(e)-1}\sum_k |w_{e,k}|\right) / \max_e \sum_k |w_{e,k}| = 9.33\times 10^{-14}$, `empirical_linear_growth_budget`, with $\mathcal{R}_{\text{Gauss}} = 1.72\times 10^{-15}$ on GPU and $5.56\times 10^{-16}$ on CPU), and $3.54\times 10^{-15}$ in $\mathbf{x}$, $5.88\times 10^{-15}$ in $\mathbf{u}$, $7.27\times 10^{-15}$ in $\mathbf{E}$, $6.77\times 10^{-15}$ in $\mathbf{H}$, and $1.11\times 10^{-14}$ in $\mathbf{J}$ for $p=2$ (all below the empirical linear-growth budget $2.53\times 10^{-13}$, with $\mathcal{R}_{\text{Gauss}} = 8.68\times 10^{-16}$ on GPU and $5.21\times 10^{-16}$ on CPU; note that `empirical_linear_growth_budget` is an empirical linear-growth budget over $60$ steps with the domain lengths $(0.08, 0.08, 0.10)\text{ m}$ used as position scales and no cuSPARSE SpMV round-off term, not a rigorous multi-step Higham bound).
   - Crucially, **non-deterministic atomic summation order does not degrade discrete Gauss's law**: each particle thread computes its own stencil flux differences $F_m - F_{m-1} = \Delta S_m$ in registers before scattering, and the sum of `atomicAdd` contributions on the six dual faces of any node $(i,j,k)$ equals $\sum_p \Delta q_{p;i,j,k}$ up to $O(n(e)\,u)$. Over $1000$ coupled steps on a $6\times 6\times 6$ periodic grid on the GPU (`test_gpu_gauss_residual_1000_steps`, `validation_metrics.gauss_1000_steps_6x6x6`), $\mathcal{R}_{\text{Gauss}}^{1000}$ is $1.03\times 10^{-13}$ (uniform, $p=1$), $4.92\times 10^{-14}$ (graded, $p=1$), $4.03\times 10^{-14}$ (uniform, $p=2$), and $3.05\times 10^{-14}$ (graded, $p=2$), all $\ll 10^{-12}$.

3. **Device memory layout and periodic cell sorting**:
   - `Species` stores its active particle state in contiguous device `float64` struct-of-arrays (SoA) vectors (`_x, _y, _z, _ux, _uy, _uz, _w`: $7 \times 8 = 56\text{ B/particle}$, plus $8\text{ B/particle}$ `int64` `_id` when `track_ids=True`, i.e. $64\text{ B/particle}$). To avoid per-step allocations, `Species._ensure_gpu_scratch()` preallocates only the device scratch buffers required by the active configuration (`species_bytes_per_particle(sp)` in `examples/019_particles_multi_gpu_scaling.py`): for `track_ids=False`, the per-particle footprint is **$216\text{ B/particle}$** with absorbing boundaries or MPI migration and `sort_every=0` (`species_gpu_bytes_per_particle_below_alias_threshold = 216`), **$192\text{ B/particle}$** above `dep_scratch_alias_threshold = 20_000_000` (`species_gpu_bytes_per_particle_above_alias_threshold = 192`, where `_xi1_dep_scratch, _eta1_dep_scratch, _zeta1_dep_scratch` alias `_xi1_scratch, _eta1_scratch, _zeta1_scratch`), **$224\text{ B/particle}$** when `sort_every > 0` below the alias threshold (`species_gpu_bytes_per_particle_sorted_below_alias_threshold = 224`, plus $32\text{ B/particle}$ CuPy `argsort` pool workspace during sorting, or **$200\text{ B/particle}$** above the alias threshold, `species_gpu_bytes_per_particle_sorted_above_alias_threshold = 200`), and **$200\text{ B/particle}$** on a single-rank fully periodic domain with `sort_every=0` (add $+8\text{ B/particle}$ to each configuration when `track_ids=True`).
   - Every `sort_every` steps (default `50`), `Species.sort_by_cell(grid_map)` computes each particle's linear cell index $c_p = i_x + N_x(i_y + N_y i_z)$ (`compute_cell_index_kernel`), sorts `c_p` via `cupy.argsort` (device radix sort), and permutes the SoA arrays in-place (`permute_particles_kernel`). On large grids such as $128^3$ ($2,097,152$ cells, where the three `float64` edge accumulators `Wx, Wy, Wz` occupy $48\text{ MiB}$), sorting clusters particles within the same cell into adjacent threads of the same warps, turning random DRAM `atomicAdd` updates into L2-cache-local updates and accelerating `deposit` by **$2.49\times$ ($p=1$)** and **$3.37\times$ ($p=2$)** at $N_p = 10^7$ (`24.87 ms` vs `62.05 ms` for $p=1$; `50.45 ms` vs `169.95 ms` for $p=2$), while a sort call at $N_p = 10^7$ takes $38.50\text{–}38.54\text{ ms}$ ($0.77\text{ ms/step}$ amortised over `sort_every = 50`, $< 1.6\%$ of the coupled step time).

4. **Measured coupled `solver.one_step()` throughput and speedup vs 1-process, 1-thread unoptimised NumPy M1 CPU baseline (`examples/018_particles_gpu_throughput.json`)**:
   - Measured on this VM (`NVIDIA L4` GPU, $23,034\text{ MiB}$, driver `580.178.04`, CuPy `14.2.0`, CUDA `12.9 (12090)`, `gpu_one_step_variant = "_one_step"`) against the **1-process, 1-thread unoptimised vectorised NumPy M1 CPU baseline on the same VM** (`Intel(R) Xeon(R) CPU @ 2.20GHz`, $8$ vCPUs, `processes = 1`, `MKL_NUM_THREADS = OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 1`, `mkl_get_max_threads = 1`, `cpu_one_step_variant = "_one_step"`). Note that the M1 CPU reference executes unoptimised single-thread vectorised NumPy/SciPy array operations (`~1.56–1.67 µs` per particle-step, `5.98–6.42e5 particle-steps/s` for $p=1$, and `~3.00–3.24 µs` per particle-step, `3.09–3.33e5 particle-steps/s` for $p=2$ at $N_p = 10^7$), so the $23.4\text{–}387.4\times$ coupled speedups reported below measure the CUDA `RawKernel` GPU path against the 1-thread vectorised NumPy CPU baseline rather than a multi-threaded compiled C++/OpenMP CPU code.
   - To fit the $128^3$ + $10^7$-particle CPU benchmark within the $2000\text{ MB}$ `memguard` resident-memory cap while executing genuine `solver.one_step()`, `benchmark_cpu_grid()` runs a stripped CPU solver after `attach()` (`solver.imu`, `solver.sigma`, `solver.itA`, `solver.J_old`, `grid.L`, `grid.iA`, `grid.tL`, `grid.itA`, `ps._q0_buf`, `ps._H_prev`, and `solver._particles_q_bg` set to `None`, `ps._itA_arr` replaced by the uniform-cube scalar `float(n_grid**2)`, and the two curl CSR matrices `tDsiDmuiDaC` and `itDaiDepsDstC` sharing one `indptr` array; recorded in `environment.cpu_stripped_attributes` and `environment.cpu_shared_csr_indptr`) and enables stage timing via the opt-in flag `ParticleSolver(..., profile=True)` (default `profile=False`, which incurs zero `time.perf_counter()` calls during normal production stepping).
   - CPU timings average $5$ timed steps at $N_p = 10^4$ and $3$ timed steps at $N_p \in \{10^5, 10^6, 10^7\}$ (`n_steps_timed`), while GPU timings average $30, 30, 15, 10$ timed steps across $N_p \in \{10^4, 10^5, 10^6, 10^7\}$ using CUDA events. Because `ps.n_particle_steps` is reset to `1` before timing $< 50$ coupled steps (`sort_every = 50`), **coupled `solver.one_step()` timings (`coupled_one_step_s`, `coupled_particle_steps_per_s`, `coupled_speedup`) exclude periodic cell sorting**, whereas the **sum of stage times (`stage_sum_step_s = pg + dep + sort_amort + field`, `stage_sum_particle_steps_per_s`, `stage_sum_speedup`) includes `sort_amortized_s = sort_call_s / 50`** (`environment.coupled_timing_excludes_sorting = true`):

| Grid | Order | $N_p$ | 1T CPU `one_step` [ms] (stage sum [ms]) | L4 GPU `one_step` [ms] (stage sum: `pg`/`dep`/`sort`/`field` [ms]) | 1T CPU coupled rate [part-steps/s] | L4 GPU coupled rate [part-steps/s] | Coupled speedup (vs 1T CPU) | Stage-sum speedup (vs 1T CPU) | Particle-only speedup (vs 1T CPU) |
| :--- | :---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| $32^3$ | $p=1$ | $10^4$ | $14.88$ ($14.47$) | $0.466$ ($0.284$: $0.049 / 0.047 / 0.004 / 0.184$) | $6.719\times 10^{5}$ | $2.147\times 10^{7}$ | **$31.9\times$** | $51.0\times$ | $131.0\times$ |
| $32^3$ | $p=1$ | $10^5$ | $153.01$ ($151.37$) | $0.580$ ($0.594$: $0.146 / 0.260 / 0.005 / 0.184$) | $6.536\times 10^{5}$ | $1.725\times 10^{8}$ | **$264.0\times$** | $254.7\times$ | $365.4\times$ |
| $32^3$ | $p=1$ | $10^6$ | $1494.10$ ($1496.50$) | $4.062$ ($3.815$: $1.402 / 2.184 / 0.045 / 0.184$) | $6.693\times 10^{5}$ | $2.462\times 10^{8}$ | **$367.8\times$** | $392.3\times$ | $411.8\times$ |
| $32^3$ | $p=1$ | $10^7$ | $15574.56$ ($15633.97$) | $40.198$ ($37.881$: $13.90 / 23.03 / 0.771 / 0.184$) | $6.421\times 10^{5}$ | $2.488\times 10^{8}$ | **$387.4\times$** | $412.7\times$ | $414.7\times$ |
| $32^3$ | $p=2$ | $10^4$ | $27.94$ ($27.41$) | $0.473$ ($0.318$: $0.051 / 0.079 / 0.004 / 0.184$) | $3.580\times 10^{5}$ | $2.114\times 10^{7}$ | **$59.1\times$** | $86.1\times$ | $193.7\times$ |
| $32^3$ | $p=2$ | $10^5$ | $304.53$ ($303.82$) | $0.963$ ($1.004$: $0.289 / 0.527 / 0.005 / 0.184$) | $3.284\times 10^{5}$ | $1.039\times 10^{8}$ | **$316.3\times$** | $302.5\times$ | $368.5\times$ |
| $32^3$ | $p=2$ | $10^6$ | $3111.65$ ($3113.88$) | $8.055$ ($7.814$: $2.862 / 4.723 / 0.045 / 0.184$) | $3.214\times 10^{5}$ | $1.241\times 10^{8}$ | **$386.3\times$** | $398.5\times$ | $407.9\times$ |
| $32^3$ | $p=2$ | $10^7$ | $30035.67$ ($30095.79$) | $86.092$ ($83.789$: $27.60 / 55.24 / 0.770 / 0.184$) | $3.329\times 10^{5}$ | $1.162\times 10^{8}$ | **$348.9\times$** | $359.2\times$ | $360.0\times$ |
| $128^3$ | $p=1$ | $10^4$ | $217.58$ ($210.54$) | $9.307$ ($8.668$: $0.472 / 1.798 / 0.005 / 6.393$) | $4.596\times 10^{4}$ | $1.075\times 10^{6}$ | **$23.4\times$** | $24.3\times$ | $30.8\times$ |
| $128^3$ | $p=1$ | $10^5$ | $385.81$ ($379.41$) | $10.165$ ($9.513$: $0.794 / 2.321 / 0.005 / 6.393$) | $2.592\times 10^{5}$ | $9.837\times 10^{6}$ | **$38.0\times$** | $39.9\times$ | $76.6\times$ |
| $128^3$ | $p=1$ | $10^6$ | $1935.26$ ($1890.59$) | $13.434$ ($12.649$: $1.871 / 4.340 / 0.045 / 6.393$) | $5.167\times 10^{5}$ | $7.444\times 10^{7}$ | **$144.1\times$** | $149.5\times$ | $279.8\times$ |
| $128^3$ | $p=1$ | $10^7$ | $16735.20$ ($16674.57$) | $49.411$ ($46.945$: $14.91 / 24.87 / 0.771 / 6.393$) | $5.975\times 10^{5}$ | $2.024\times 10^{8}$ | **$338.7\times$** | $355.2\times$ | $407.7\times$ |
| $128^3$ | $p=2$ | $10^4$ | $238.97$ ($233.23$) | $9.493$ ($8.816$: $0.562 / 1.857 / 0.004 / 6.393$) | $4.185\times 10^{4}$ | $1.053\times 10^{6}$ | **$25.2\times$** | $26.5\times$ | $38.3\times$ |
| $128^3$ | $p=2$ | $10^5$ | $605.23$ ($598.82$) | $11.089$ ($10.446$: $1.167 / 2.882 / 0.005 / 6.393$) | $1.652\times 10^{5}$ | $9.018\times 10^{6}$ | **$54.6\times$** | $57.3\times$ | $113.1\times$ |
| $128^3$ | $p=2$ | $10^6$ | $3532.53$ ($3487.79$) | $17.475$ ($16.829$: $3.435 / 6.956 / 0.045 / 6.393$) | $2.831\times 10^{5}$ | $5.722\times 10^{7}$ | **$202.1\times$** | $207.2\times$ | $320.7\times$ |
| $128^3$ | $p=2$ | $10^7$ | $32369.77$ ($32317.15$) | $89.248$ ($86.313$: $28.70 / 50.45 / 0.771 / 6.393$) | $3.089\times 10^{5}$ | $1.120\times 10^{8}$ | **$362.7\times$** | $374.4\times$ | $402.6\times$ |

![Coupled GPU vs 1-process CPU particle throughput and speedup scaling](img/particles_gpu_throughput_scaling.png)

![GPU kernel stage breakdown and effect of cell sorting on Esirkepov deposit](img/particles_gpu_kernel_breakdown.png)

#### 9. Limits & Failure Modes

- **Single-cell per-step displacement condition ($|\Delta\xi| < 1$)**: The 3D Esirkepov stencil assumes that a particle changes its base cell index by at most $\pm 1$ along each axis per time step ($\max_p |v_{p,a}|\Delta t < \Delta x_a$). For relativistic particles ($|\mathbf{v}| < c$), `ParticleSolver.attach()` enforces the host-side time-step guard $c\Delta t \le \min(\Delta x_{\min}, \Delta y_{\min}, \Delta z_{\min})$, resets `_d_cfl_error` via `ps.reset_cfl_error()`, and raises `ValueError` if violated; `ps.step()` / `solver.one_step()` also re-checks $c\Delta t \le \min(\Delta x_{\min}, \Delta y_{\min}, \Delta z_{\min})$ on the host (with zero GPU stream synchronization) whenever `solver.dt` has changed since `attach()`. In addition, on the CPU `_esirkepov_1d_window()` checks $|b_1 - b_0| \le 1$ directly, while on the GPU `esirkepov_1d_window_dev()` atomically increments the device error flag `_d_cfl_error` whenever $|b_1 - b_0| > 1$; to preserve asynchronous stepping, `_d_cfl_error` is inspected during host-side diagnostics (`gauss_residual()`, which raises `ValueError` if any particle violated $|b_1 - b_0| \le 1$) and can be cleared explicitly with `ps.reset_cfl_error()`.
- **Post-`attach()` field or particle modification (`reset_gauss_reference()`)**: Step 0 re-records the initial Gauss reference state (`solver._particles_q_bg` and `solver._particles_q_scale_ref`) automatically only when species particle counts changed after `attach()`. If electromagnetic fields (`solver.E`) or active particle positions/weights are modified in place after `attach()` without changing particle counts, call `ps.reset_gauss_reference()` before stepping so `gauss_residual()` uses the updated initial state.
- **Vacuum permeability $\mu_0$ in time-centred magnetic field (`_compute_centred_B` / `compute_centred_B_kernel`)**: Both the CPU path (`ParticleSolver._compute_centred_B`) and the GPU kernel (`compute_centred_B_kernel`) compute the time-centred magnetic flux density $\mathbf{B}_{\text{grid}}^n = \frac{1}{2}\mu_0\left(\mathbf{H}^{n-1/2} + \mathbf{H}^{n+1/2}\right)$ using the vacuum permeability $\mu_0$ ($\mu_r = 1$). Consequently, active macroparticles must propagate in non-magnetic ($\mu = \mu_0$) regions; magnetic media with $\mu \neq \mu_0$ (`solver.imu != 1/mu_0`) inside the active particle domain are not supported by `_compute_centred_B`.
- **Boundary stencil truncation for $p \ge 2$ (`_wrap_or_mask_1d`)**: On non-periodic axes, `_wrap_or_mask_1d()` (`wakis/particles/shapes.py`) clips out-of-domain B-spline stencil indices to `[0, N_a - 1]` and zeroes their weights. For spline orders $p \ge 2$, particles within $p / 2$ cells of a non-periodic boundary have their outer stencil tails truncated at the wall; interior vacuum Gauss conservation ($\mathcal{R}_{\text{Gauss}}$ evaluated on `_interior_vacuum_node_mask`) remains exact because the discrete continuity identity holds at every in-domain node.
- **End-cell check for `solid_mask` absorption**: In `ParticleBoundaries.prepare_step_paths()`, solid/PEC cell interception tests `solid_mask[ix1, iy1, iz1]` at the step endpoint $\boldsymbol{\xi}^{n+1}$ before computing the entry-face intersection $\alpha_{\text{pec}}$. A diagonal single-step trajectory that clips the corner of a solid cell while both endpoints `(ix0, iy0, iz0)` and `(ix1, iy1, iz1)` lie in vacuum cells is not caught by the endpoint check.
- **Fixed emitter/collector space charge in `_particles_q_bg`**: `BeamInjector` leaves fixed opposite charge $-q_{\text{inj}}$ at `z = z0` (which should lie on a PEC wall so that $-q_{\text{inj}}$ represents wall image charge rather than an ungrounded interior space-charge sheet), and `Collector` absorption leaves the collected charge $+q_{\text{abs}}$ as fixed immobile space charge at the absorption point unless externally neutralized.
- **Hooked `SolverFIT3D` step variants required**: `ParticleSolver.attach()` requires `solver.one_step` to be a step variant that invokes `_run_mid_step()` (`_one_step`, `_one_step_mkl`, `_one_step_cpml`, `_one_step_cpml_mkl`, or the fused GPU `FusedStep`, optionally wrapped by `_one_step_with_abc`). Specialized field-only step variants (`_one_step_dispersive`, `_one_step_nonlinear`, `_one_step_time_varying`, `_one_step_tete`, `one_step_tensor`, `one_step_network`, or unhooked `FusedLoop`) do not call mid-step hooks and are rejected with a `ValueError` at `attach()`.
- **Synchronised kinetic energy diagnostic (`kinetic_energy(synchronised=True)`) ignores CPML $\boldsymbol{\psi}$ terms and magnetic sources**: When `solver._H_before_update` has not yet been captured by a completed step, `ParticleSolver.kinetic_energy(synchronised=True)` previews $\mathbf{H}^{n+1/2} = \mathbf{H}^{n-1/2} - \Delta t\,\tilde{\mathbf{D}}_s\mathbf{D}_\mu^{-1}\mathbf{D}_A^{-1}\mathbf{C}\mathbf{E}^n$ using the bare curl operator `tDsiDmuiDaC`, which omits auxiliary CPML $\boldsymbol{\psi}_H$ terms and impressed magnetic current sources $\mathbf{M}$.
- **Finite-grid instability (aliasing heating)**: When the plasma Debye length $\lambda_D = v_{\text{th}}/\omega_p$ is under-resolved by the grid ($\lambda_D / \Delta x \lesssim 0.3$ for $p=1$ CIC or $\lesssim 0.1$ for $p=2$ TSC), spatial aliasing between the discrete grid modes $k + 2\pi m/\Delta x$ and particle streaming causes unphysical secular heating until $\lambda_D \sim \Delta x$ [Birdsall & Langdon, 1991]. Use `shape=2` (TSC) and optional binomial current filtering (`filter="binomial"`) for warm or dense beams.
- **Staircase approximation at curved PEC boundaries**: Embedded STL conductors absorb particles via the staircase solid-cell mask (`solid_mask`, recorded under `"pec"`) at first-order spatial accuracy $O(\Delta x)$. Cut-cell fractional embeddings (`use_ect=True`) handle the electromagnetic field update conformally, while sub-cell cut-face particle interception is a higher-order extension.
- **GPU `float64` `atomicAdd` contention, non-deterministic summation order, device memory footprint, and non-fast-path allocations/syncs**:
  1. *Global `float64` atomic throughput and sorting trade-offs*: In `deposit_esirkepov_kernel`, each particle performs $3(p+1)(p+2)^2$ double-precision `atomicAdd` updates ($54, 144, 300$ atomics per particle for $p = 1, 2, 3$), making deposition $1.7\text{–}2.0\times$ more expensive than `gather_and_push_kernel`. On large grids ($128^3$) where `Wx, Wy, Wz` exceed L2 cache capacity, periodic cell sorting improves deposit rate by $2.49\text{–}3.37\times$ at $N_p = 10^7$; conversely, on small grids with high particle-per-cell density ($32^3$ at $N_p = 10^7$, $\approx 305\text{ particles/cell}$, where `Wx, Wy, Wz` occupy only $786\text{ KB}$ and already reside in L2 cache), sorting groups identical-cell particles into the same warp and slightly increases intra-warp atomic serialization.
  2. *Non-deterministic `atomicAdd` summation order*: Concurrent `atomicAdd(double*, double)` updates execute in warp-scheduled order, introducing a $O(n(e)\,u)$ difference in $\mathbf{W}$ and $\mathbf{J}$ per step relative to sequential CPU summation (bounded by $2\,\gamma_{n(e)-1}\sum_{k\in\mathcal{C}(e)} |w_{e,k}|$ per edge) while preserving discrete Gauss's law to $\le 1.03\times 10^{-13}$ over $1000$ steps. Bitwise run-to-run reproducibility of the current deposit would require deterministic fixed-point integer atomics or per-cell segmented reductions.
  3. *Device memory per particle*: Depending on the active configuration (`species_bytes_per_particle(sp)` in `examples/019_particles_multi_gpu_scaling.json`), maintaining preallocated scratch buffers alongside the active `float64` SoA arrays requires ($track\_ids=False$): $216\text{ B/particle}$ with absorbing boundaries or MPI migration and `sort_every=0` (`species_gpu_bytes_per_particle_below_alias_threshold = 216`), $192\text{ B/particle}$ above `dep_scratch_alias_threshold = 20_000_000` (`species_gpu_bytes_per_particle_above_alias_threshold = 192`), $224\text{ B/particle}$ with `sort_every > 0` below the alias threshold (`species_gpu_bytes_per_particle_sorted_below_alias_threshold = 224`, plus $32\text{ B/particle}$ CuPy `argsort` pool workspace during sorting, or $200\text{ B/particle}$ above the alias threshold, `species_gpu_bytes_per_particle_sorted_above_alias_threshold = 200`), and $200\text{ B/particle}$ on a single-rank fully periodic domain with `sort_every=0` (plus $+8\text{ B/particle}$ when `track_ids=True`), alongside the cell-sized solver and `ParticleSolver` field/current buffers.
  4. *Paths that sub-allocate from the CuPy memory pool or synchronize the host*: While non-sorting steps on the standard Esirkepov fast path perform zero CuPy memory-pool allocations and zero host synchronizations (`not ev.done`), (i) `sort_species_by_cell_gpu` (`sort_every > 0`) calls `cupy.argsort(..., kind="stable")`, which sub-allocates temporary permutation and radix-sort workspace buffers ($32\text{ B/particle}$) from the CuPy memory pool without synchronizing the host; (ii) `BeamInjector` queries `inj.species.n_particles` (which calls `.get()` on `_d_n_particles` if prior boundary compaction set `_n_dirty_gpu = True`) and allocates temporary slices for newly injected particles; (iii) if continuous `BeamInjector` emission or MPI particle migration causes `n_particles` to exceed the preallocated `_capacity` (including `capacity_headroom`), `Species._ensure_capacity()` reallocates the SoA and active scratch buffers; and (iv) custom-callable `Collector(mask=...)`, `deposit_scheme="naive"`, `filter="binomial"`, and callable `E_ext`/`B_ext` perform temporary device allocations or host boolean reductions (`bool(xp.any(...))`).
- **Parallel and multi-GPU execution (`use_mpi=True`)**: Domain-decomposed CPU MPI and multi-GPU execution (with NCCL GPU-to-GPU and pinned-host MPI backends) are supported for $p = 1$ (CIC) splines with $N_z^{\text{global}} \bmod \text{size} = 0$ and $N_z^{\text{global}} / \text{size} \ge 2$; see Subsection 10 below for the slab ownership rules, additive guard reduction equations, migration protocol, and parallel failure modes.

#### 10. Parallel and multi-GPU particles

When `GridFIT3D(..., use_mpi=True)` and `SolverFIT3D(..., use_mpi=True)` are enabled across $S = \text{solver.size} > 1$ MPI ranks, `ParticleSolver` decomposes the global domain along the longitudinal $z$ axis into $S$ contiguous slabs and couples particle pushing, charge-conserving Esirkepov current deposition [Esirkepov, 2001], nearest-neighbour particle migration, and additive current guard reduction across CPU processes or multiple GPUs.

##### 10.1 Longitudinal $z$-slab ownership and halo layout

1. **Global divisibility and owned slab**: A global grid of $N_x \times N_y \times N_z^{\text{global}}$ cells is partitioned uniformly across $S$ MPI ranks along $z$. Exact equivalence with a serial run requires $N_z^{\text{global}} \bmod S = 0$ and at least two owned $z$-cells per rank,
   $$n_z^{\text{own}} \;=\; \frac{N_z^{\text{global}}}{S} \;\ge\; 2.$$
   On uniform grids, `GridFIT3D._partition_mpi_grid()` stores the global node array `grid.Z = np.linspace(zmin, zmax, NZ)` once and slices each rank's local node coordinates directly from `grid.Z` so that shared slab-interface node coordinates are bit-identical across neighbouring ranks and identical to the serial grid. On graded grids, `GridFIT3D.mpi_gather_asGrid()` reconstructs the global grid on rank $0$ using the `x`, `y`, and `grid.Z` arrays.
2. **Local cell indices and 1-cell MPI ghosts**: Rank $r \in \{0, \dots, S-1\}$ allocates a local grid of $N_z(r) = n_z^{\text{own}} + n_{\text{ghost,lo}}(r) + n_{\text{ghost,hi}}(r)$ cells along $z$, where
   $$n_{\text{ghost,lo}}(r) = \begin{cases} 1, & r > 0, \\ 0, & r = 0, \end{cases} \qquad n_{\text{ghost,hi}}(r) = \begin{cases} 1, & r < S - 1, \\ 0, & r = S - 1. \end{cases}$$
   The rank's owned cell indices are $k \in [k_{\text{own,start}}(r),\, k_{\text{own,end}}(r))$ with $k_{\text{own,start}}(r) = n_{\text{ghost,lo}}(r)$ and $k_{\text{own,end}}(r) = N_z(r) - n_{\text{ghost,hi}}(r)$.
3. **Half-open spatial ownership interval**: In physical coordinates, rank $r$ owns the half-open longitudinal slab
   $$\Omega_r \;=\; \bigl[\,z_{\text{own,min}}(r),\; z_{\text{own,max}}(r)\,\bigr), \qquad z_{\text{own,min}}(r) = z_{k_{\text{own,start}}(r)},\quad z_{\text{own,max}}(r) = z_{k_{\text{own,end}}(r)},$$
   where $z_{\text{own,max}}(r) \equiv z_{\text{own,min}}(r+1)$ at every internal slab interface $r \in \{0, \dots, S-2\}$. Using strict half-open comparisons $z < z_{\text{own,min}}(r)$ (migrate to $r - 1$) and $z \ge z_{\text{own,max}}(r)$ (migrate to $r + 1$) guarantees that a particle landing exactly on a slab face $z = z_{\text{own,max}}(r)$ or one IEEE-754 floating-point ulp (`np.nextafter`) to either side is owned by one and only one rank.

##### 10.2 Time-level ordering of the coupled MPI step

Within `SolverFIT3D._mpi_one_step()`, electromagnetic field updates, halo exchanges, and `ParticleSolver` hooks execute in the following leapfrog sequence:

1. **Pre-step magnetic capture and $\mathbf{H}$ advance ($t_{n-1/2} \to t_{n+1/2}$)**: Rank $r$ records $\mathbf{H}^{n-1/2}$, advances $\mathbf{H}^{n+1/2} = \mathbf{H}^{n-1/2} - \Delta t\,\tilde{\mathbf{D}}_s\mathbf{D}_\mu^{-1}\mathbf{D}_A^{-1}\mathbf{C}\mathbf{E}^n$, and calls `_mpi_communicate(H)` so that the ghost planes $k = 0$ ($r > 0$) and $k = N_z(r) - 1$ ($r < S - 1$) contain the neighbouring ranks' updated $\mathbf{H}^{n+1/2}$.
2. **Field gather and relativistic push ($t_n \to t_{n+1}$)**: At the start of `_before_e_update()`, each particle currently owned by rank $r$ ($z^n \in \Omega_r$) gathers $\mathbf{E}^n$ and $\mathbf{B}^n = \frac{1}{2}\mu_0(\mathbf{H}^{n-1/2} + \mathbf{H}^{n+1/2})$ from rank $r$'s local grid (including the valid 1-cell ghost planes) and advances $\mathbf{u}^{n-1/2} \to \mathbf{u}^{n+1/2}$ and $\mathbf{x}^n \to \mathbf{x}^{n+1}$.
3. **Boundary interception and Esirkepov flux deposition ($t_{n+1/2}$)**: `ParticleBoundaries.prepare_step_paths()` clips trajectories against global domain walls (`z_low` on $r = 0$, `z_high` on $r = S - 1$, transverse walls, and internal `Collector` / `solid_mask` surfaces), and `deposit_esirkepov()` deposits the single-step integrated dual-face fluxes $\mathbf{W}_r = (W_x, W_y, W_z)$ of every particle that started on rank $r$ into rank $r$'s local owned and guard $z$-planes.
4. **Nearest-neighbour particle migration ($\mathbf{x}^{n+1}$)**: Immediately **after** push and flux deposition and **before** guard reduction and the $\mathbf{E}$ update, `_mpi_migrate_particles()` transfers particles whose updated position $z^{n+1}$ left $\Omega_r$ across the internal slab faces to rank $r - 1$ ($z^{n+1} < z_{\text{own,min}}(r)$) or rank $r + 1$ ($z^{n+1} \ge z_{\text{own,max}}(r)$). Migrating after deposition ensures that a slab-crossing trajectory is deposited once on the rank where $\mathbf{x}^n$ resided, while migrating before step $n + 1$ ensures that at step $n + 1$ the particle's new base cell $b_{0,z}^{n+1}$ lies inside the receiving rank's owned slab.
5. **Additive Esirkepov guard reduction and conversion to current density**: `_mpi_sum_guards()` exchanges the Esirkepov guard $z$-planes of the integrated dual-face flux $\mathbf{W}_r$ between neighbouring ranks and adds them in-place (`dst += src`) into the receiving rank's owned $z$-planes without zeroing or refreshing the local ghost $z$-planes; the receiver then converts the summed flux $\mathbf{W}_r$ to current density $\mathbf{J}_{\text{particles},r}^{n+1/2} = \frac{1}{\Delta t}\,\tilde{\mathbf{D}}_A^{-1}\,\mathbf{W}_r$ (`finalize_j_delta_gpu` on GPU) and adds the delta $\mathbf{J}_{\text{particles},r}^{n+1/2} - \mathbf{J}_{\text{prev},r}$ into `solver.J`.
6. **Electric field advance ($t_n \to t_{n+1}$) and $\mathbf{E}$ halo exchange**: Rank $r$ advances $\mathbf{E}^{n+1}$ on its local grid and calls `_mpi_communicate(E)`, which overwrites the ghost planes $k = 0$ and $k = N_z(r) - 1$ with the neighbour's newly updated owned planes $k^{\text{nb}} = k_{\text{own,end}}(r-1) - 1$ and $k^{\text{nb}} = k_{\text{own,start}}(r+1)$. Because the FIT $\mathbf{E}$ update is strictly edge-local once $\mathbf{H}^{n+1/2}$ and owned $\mathbf{J}^{n+1/2}$ are known and `_mpi_communicate(E)` refreshes the ghost $\mathbf{E}$ planes immediately afterward, neither zeroing nor refreshing the ghost planes of $\mathbf{J}_{\text{particles}}$ is required after `_mpi_sum_guards()`.

##### 10.3 Additive Esirkepov guard reduction equations and why $N_z^{\text{global}} / \text{size} \ge 2$

For $p = 1$ (CIC) B-splines under the single-cell CFL condition ($|b_{1,z} - b_{0,z}| \le 1$), a particle starting in an owned cell $b_{0,z} \in [k_{\text{own,start}}(r),\, k_{\text{own,end}}(r) - 1]$ deposits integrated dual-face flux $\mathbf{W}$ into the 4-point longitudinal window $k = b_{0,z} + d_z$ with $d_z \in \{-1, 0, 1, 2\}$:

- **Low guard plane ($r > 0$)**: For $b_{0,z} = k_{\text{own,start}}(r) = 1$ and $d_z = -1$, the deposit reaches local plane $k = 0$ (the low ghost cell), which represents the top owned plane $k^{\text{nb}} = k_{\text{own,end}}(r-1) - 1$ of rank $r - 1$.
- **Two high guard planes ($r < S - 1$)**: For $b_{0,z} = k_{\text{own,end}}(r) - 1 = N_z(r) - 2$, the offset $d_z = +1$ reaches local plane $k = k_{\text{own,end}}(r) = N_z(r) - 1$ (the high ghost cell), and when the particle crosses into the high ghost cell ($b_{1,z} = b_{0,z} + 1 = k_{\text{own,end}}(r)$), the offset $d_z = +2$ reaches plane $k = k_{\text{own,end}}(r) + 1 = N_z(r)$ (one $xy$-plane of $N_x N_y$ cells beyond the local `Field` array, accumulated in the extended tail `_Wx_buf[N : N + N_x N_y]`, `_Wy_buf[N : N + N_x N_y]`, `_Wz_buf[N : N + N_x N_y]` where $N = N_x N_y N_z(r)$). These two high guard planes represent the first two owned planes $k^{\text{nb}} \in \{k_{\text{own,start}}(r+1),\, k_{\text{own,start}}(r+1) + 1\} = \{1, 2\}$ of rank $r + 1$.

Let $\mathbf{W}_r^{\text{local}}[c, k, :]$ ($c \in \{x, y, z\}$) denote the integrated dual-face flux on rank $r$ before guard reduction (stored in `self.J_particles` reshaped to $(3, N_z(r), N_x N_y)$ during `_mpi_sum_guards()`) and let $\mathbf{W}_r^{\text{extra}}[c, :]$ denote the extra high guard plane at $[N : N + N_x N_y]$ packed by `_pack_second_high_guard_plane()`:
$$\mathbf{W}_r^{\text{guard,lo}}[c, 0, :] \;=\; \mathbf{W}_r^{\text{local}}[c, 0, :] \quad (r > 0),$$
$$\mathbf{W}_r^{\text{guard,hi}}[c, 0, :] \;=\; \mathbf{W}_r^{\text{local}}[c, k_{\text{own,end}}(r), :], \qquad \mathbf{W}_r^{\text{guard,hi}}[c, 1, :] \;=\; \mathbf{W}_r^{\text{extra}}[c, :] \quad (r < S - 1).$$
The additive guard reduction in `_mpi_sum_guards()` / `_mpi_sum_guards_gpu()` accumulates these fluxes into the owned slab planes on rank $r$ via in-place slice addition (`dst += src`):
$$\mathbf{W}_r[c,\, k_{\text{own,end}}(r)-1,\, :] \;\leftarrow\; \mathbf{W}_r^{\text{local}}[c,\, k_{\text{own,end}}(r)-1,\, :] \;+\; \mathbf{W}_{r+1}^{\text{guard,lo}}[c, 0, :] \qquad (r < S - 1),$$
$$\mathbf{W}_r[c,\, k_{\text{own,start}}(r) + m,\, :] \;\leftarrow\; \mathbf{W}_r^{\text{local}}[c,\, k_{\text{own,start}}(r) + m,\, :] \;+\; \mathbf{W}_{r-1}^{\text{guard,hi}}[c, m, :] \qquad (r > 0,\; m \in \{0, 1\}),$$
after which the receiver converts the summed dual-face flux $\mathbf{W}_r$ into current density on its local grid:
$$\mathbf{J}_{\text{particles},r}^{n+1/2}[c, k, :] \;=\; \frac{1}{\Delta t}\,\tilde{\mathbf{D}}_{A,c}^{-1}[k, :]\,\mathbf{W}_r[c, k, :].$$

If a rank owned only $n_z^{\text{own}} = 1$ cell ($k_{\text{own,start}}(r) = 1$, $k_{\text{own,end}}(r) = 2$), the second high guard plane ($m = 1$) received from rank $r - 1$ would land at local plane $k_{\text{own,start}}(r) + 1 = 2 = k_{\text{own,end}}(r)$, which is rank $r$'s high ghost plane rather than an owned plane. During step 6, `_mpi_communicate(E)` overwrites the electric field $\mathbf{E}$ on rank $r$'s high ghost plane $k = k_{\text{own,end}}(r)$ with rank $r + 1$'s owned plane $k^{\text{nb}} = k_{\text{own,start}}(r+1)$ (which never received that $m = 1$ guard contribution from rank $r - 1$), losing the deposited current and violating discrete Gauss's law. Enforcing $n_z^{\text{own}} = N_z^{\text{global}} / S \ge 2$ guarantees $k_{\text{own,start}}(r) + 1 < k_{\text{own,end}}(r)$ on every rank so both high guard planes always land in owned planes.

##### 10.4 NCCL GPU-to-GPU vs pinned-host MPI communication and device binding

1. **Node-local device binding (`MPI.COMM_TYPE_SHARED`)**: `GridFIT3D` determines each rank's node-local rank `local_rank` and node-local communicator size `local_size` via `comm.Split_type(MPI.COMM_TYPE_SHARED)` without importing or initializing CUDA on CPU runs. When `use_gpu=True`, `SolverFIT3D` binds the process to `cp.cuda.Device(local_rank % n_gpus)` before allocating device arrays.
2. **Collective NCCL initialization (`SolverFIT3D._ensure_nccl_comm`)**: On multi-GPU runs (`use_gpu=True`, `use_mpi=True`, `size > 1`), `_ensure_nccl_comm()` first performs collective pre-checks on every rank (verifying `cupy.cuda.nccl` importability and comparing the node-local communicator size against the node GPU count, `local_size <= n_gpus`), reducing the boolean status via `comm.allreduce(ok, op=MPI.MIN)`. If any pre-check fails, all ranks collectively mark `_nccl_unavailable = True` and return `None`. Next, the communicator cache (`SolverFIT3D._nccl_comm_cache`, keyed by `(comm.py2f(), size, rank, dev_id)`) is checked collectively via `comm.allreduce(has_cached, op=MPI.MIN)`. When any rank misses the cache, every rank pops and destroys (`old_comm.destroy()`) any stale entry at `cache[key]` before rank $0$ generates `nccl.get_unique_id()` (verified via `comm.allreduce(uid_ok, op=MPI.MIN)` and broadcast to all ranks), and every rank invokes the collective constructor `nccl.NcclCommunicator(size, uid, rank)` inside a `try/except` block: because `ncclCommInitRank` is itself a blocking collective across all ranks, if the constructor raises an exception on one rank while healthy ranks remain blocked inside `ncclCommInitRank`, reducing a post-constructor flag with `allreduce` would deadlock. Instead, any rank whose `NcclCommunicator` constructor raises prints its rank and error to `stderr` and immediately aborts the world communicator via the module-level helper `_abort_world(comm, msg)` (`comm.Abort(1)`).
3. **Communication backends (`particles_comm="none"`, `"nccl"`, `"mpi"`, or `"auto"`)**:
   - On single-rank runs (`use_mpi=False` or `size == 1`), `ParticleSolver` sets `particles_comm = "none"`.
   - When `particles_comm="nccl"` is requested explicitly on a multi-rank run (`size > 1`), `ParticleSolver` requires `use_gpu=True` and a valid communicator from `solver._ensure_nccl_comm()` (which requires one MPI rank per GPU on each node, `local_size <= n_gpus`); if NCCL is unavailable on any rank (for example, when `local_size > n_gpus` so multiple ranks share a GPU), `ParticleSolver` raises `RuntimeError` collectively across all ranks rather than silently relabelling or falling back. When `particles_comm="auto"` (or `None`, the default) is used and `_ensure_nccl_comm()` returns `None`, `ParticleSolver` emits a `RuntimeWarning` and sets `particles_comm = "mpi"`. When `local_size > n_gpus`, ranks share GPUs via `cp.cuda.Device(local_rank % n_gpus)` and communicate via `particles_comm="mpi"`.
   - **`"nccl"`**: Field halo exchanges (`_mpi_communicate_gpu`), Esirkepov guard flux reductions (`_mpi_sum_guards_gpu`), and particle migration count and payload exchanges (`_mpi_migrate_particles_gpu`) execute directly between device buffers inside `nccl.groupStart()` / `nccl.groupEnd()` without host staging.
   - **`"mpi"`**: Device guard planes, field halos, and packed 8-double migration records `(x, y, z, ux, uy, uz, w, bitcast_id)` are copied into pre-allocated page-locked (pinned) host buffers (`cupyx.empty_pinned`), exchanged via non-blocking `comm.Isend` / `comm.Irecv` + `MPI.Request.Waitall`, and copied back to device memory.

##### 10.5 Floating-point determinism and round-off bounds

- **Single-step communication bit-exactness**: For identical deterministic inputs on device, a single guard-reduction and field-halo exchange step produces bit-identical arrays on the `"nccl"` and `"mpi"` paths (`test_multi_gpu_nccl_vs_pinned_mpi_single_step_bit_exact`), because both paths transfer the same IEEE-754 `float64` guard planes and accumulate them into the owned planes in the same deterministic order via in-place CuPy slice additions (`dst += src` in `_accumulate_guard_plane` and `_accumulate_low_guard_plane`).
- **Multi-step coupled round-off envelope**: Over multi-step coupled runs, decomposing particles across slabs changes the order in which shared slab-face currents are summed (and on GPU, `atomicAdd` in `deposit_esirkepov_kernel` and `classify_and_pack_migration_kernel` orders both current accumulation and migrated particle slots by warp scheduling), while device compilers may fuse multiply-adds (FMA) differently from serial CPU reductions. By standard floating-point error analysis [Higham, 2002, Sec. 3.1], reordering or re-associating a sum of $n + 1$ terms introduces a per-step absolute perturbation bounded by $\gamma_n \sum_{i} |w_i|$ with $\gamma_n = n u / (1 - n u)$ and IEEE-754 `float64` unit roundoff $u = 2^{-53}$, where $n = \max(\text{max\_ppc} - 1, 1)$ bounds the number of per-particle Esirkepov deposits touching a single dual face in one step, and the 4-nonzero curl-times-diagonal-material sparse matrix-vector product (SpMV) in `SolverFIT3D` has inner-product constant $\gamma_k$ with $k = 4$. In `derived_mpi_roundoff_bound` (`tests/test_082_particles_mpi.py`), this coupled leapfrog conditioning is measured on the exact test configuration by integrating $3$ independent deterministic random-sign ($\pm 1$) perturbed serial trajectories (`seeds = (101, 202, 303)`) over $N = n_{\text{steps}}$ coupled time steps against the unperturbed serial trajectory. At each of the $N$ steps, `_run_serial_perturbation_envelope` injects independent random-sign ($\pm 1$) perturbations of magnitude: (i) $\gamma_n \sum_p |w_{p,c}| / (\Delta t\, \tilde{D}_{A,c})$ on the deposited current density $\mathbf{J}_{\text{particles}}$ (using the per-face absolute weight sum $\sum_p |w_{p,c}|$ accumulated in `_deposit_with_abs_sum`); (ii) $u\,|\mathbf{x}|$ on particle positions $\mathbf{x}$ and $u\,|\mathbf{u}|$ on relativistic particle velocity/momentum $\mathbf{u} = \gamma\mathbf{v}$; and (iii) on the FIT field updates (`update_H` and `update_E`), the $\gamma_k$ SpMV rounding term $\Delta t\,\gamma_k (|\mathbf{C}_{\text{curl},H}||\mathbf{E}|)$ plus the $u$ final-scaling (`curl *= dt`) and final-addition (`H -= curl`) rounding terms $u\,(|\Delta t\,\mathbf{C}_{\text{curl},H}\mathbf{E}| + |\mathbf{H}^{n+1/2}|)$ on $\mathbf{H}^{n+1/2}$, and the analogous $\gamma_k$ SpMV term $\Delta t\,\gamma_k (|\mathbf{C}_{\text{curl},E}||\mathbf{H}|)$ plus the $u$ final-scaling and final-addition (`E += curl`) terms $u\,(|\Delta t\,\mathbf{C}_{\text{curl},E}\mathbf{H}| + |\mathbf{E}^{n+1}|)$ on $\mathbf{E}^{n+1}$. Because independent random-sign ($\pm 1$) perturbations accumulate across $N$ steps like a random walk ($\propto \sqrt{N}$) whereas systematic summation-order or FMA differences can grow coherently with $N$, `derived_mpi_roundoff_bound` multiplies the 3-seed maximum relative trajectory/field deviation by a **heuristic $\times 2$** factor (`bound = 2.0 * max_seed_dev`), and `tests/test_082_particles_mpi.py` asserts `obs / bound <= 1.0` alongside discrete Gauss conservation $\mathcal{R}_{\text{Gauss}} \le 10^{-12}$.

##### 10.6 Limits & Failure Modes (Parallel and Multi-GPU)

- **$p = 1$ (CIC) spline requirement under MPI (`shape=1`)**: An order-$p$ B-spline Esirkepov stencil spans $n_{\text{req,lo}} = \lfloor p/2 \rfloor + 1$ low and $n_{\text{req,hi}} = \lfloor (p+1)/2 \rfloor + 1$ high guard planes beyond the owned slab (`n_req_lo = self.shape // 2 + 1` and `n_req_hi = (self.shape + 1) // 2 + 1` in `ParticleSolver.__init__`: $1$ low and $2$ high for $p=1$, $2$ low and $2$ high for $p=2$, and $2$ low and $3$ high for $p=3$). Because `GridFIT3D` allocates 1 MPI ghost layer per slab face, `ParticleSolver` with `use_mpi=True` supports only `shape=1` and raises `ValueError` for `shape in (2, 3)`.
- **Minimum slab thickness $N_z^{\text{global}} / \text{size} \ge 2$ and exact divisibility $N_z^{\text{global}} \bmod \text{size} = 0$**: `GridFIT3D` sets `NZ = Nz - (Nz % size)`. To prevent silent domain truncation compared to serial runs and to ensure the two high Esirkepov guard planes land inside the neighbour's owned slab (rather than in the neighbour's high ghost plane whose $\mathbf{E}$ is overwritten by `_mpi_communicate(E)`), `ParticleSolver.__init__` raises `ValueError` if `Nz % size != 0` or `solver.NZ // solver.size < 2`.
- **Binomial current filtering (`filter="binomial"`) unsupported under MPI**: The two-pass compensated binomial filter ($[1, 2, 1]/4$ followed by $[-1, 6, -1]/4$) along $z$ has a 2-cell stencil radius on each side of a slab interface, whereas `GridFIT3D` provides only 1 ghost cell and `_mpi_sum_guards` only accumulates guard fluxes into each rank's owned planes without refreshing ghost planes. `ParticleSolver.__init__` raises `NotImplementedError` if `filter` is enabled with `use_mpi=True`.
- **Longitudinal periodic boundaries (`bc_low[2]="periodic"`) under MPI**: `SolverFIT3D` raises `NotImplementedError("Longitudinal periodic MPI requires cyclic ghost exchange.")` when `use_mpi=True` is combined with periodic or Bloch boundaries along $z$; transverse periodic boundaries (`bc_low[0]="periodic"`, `bc_low[1]="periodic"`) are fully supported.
- **$>2$ GPUs and multi-node GPU execution**: While `SolverFIT3D._ensure_nccl_comm()` checks the node-local communicator size (`local_size <= n_gpus` via `MPI.COMM_TYPE_SHARED`) so multi-node ranks are not rejected by comparing world `size` against a single node's GPU count, multi-GPU validation and benchmarks (`tests/test_082_particles_mpi.py`, `examples/019_particles_multi_gpu_scaling.py`) are benchmarked on 2 NVIDIA L4 (1 node). The released revision passes all of `tests/test_079_particles_core.py` and `tests/test_080_particles_gpu.py` serially and all of `tests/test_082_particles_mpi.py` at 2 and 4 ranks on 4 NVIDIA T4 (1 node, one GPU per rank, five repeats per rank count, no tests skipped); an earlier revision passed the same MPI tests at 2 and 4 ranks on 4 NVIDIA L4. The scaling numbers in example 019 are L4-only. $>4$ GPUs and multi-node GPU execution across inter-node fabrics are untested.
- **Collective single-cell CFL, per-step status piggybacking, and `python -m mpi4py`**: Nearest-neighbour migration assumes no particle travels beyond the 1-cell ghost layer ($z < z_{\text{ghost,lo}}$ or $z \ge z_{\text{ghost,hi}}$, or $|b_1 - b_0| > 1$) in a single step. If a violation or a per-rank exception (such as a CuPy `OutOfMemoryError` or `MemoryError` during step-0 `_filter_species_to_owned_slab()`, `BeamInjector.inject()`, `Species.sort_by_cell()`, push/deposit, or migration buffer/capacity growth via `_ensure_gpu_mpi_buffers()` and `Species._ensure_capacity()`) occurs on only one rank, raising locally would leave peer ranks blocked in `MPI.Request.Waitall`, `nccl.groupEnd()`, or subsequent `allreduce` collectives. `ParticleSolver` therefore wraps the per-rank particle section of each step in a `try/except` block and piggybacks the per-rank status (`_piggyback_step_status` / `_check_step_cfl_and_status`) onto the single per-step CFL `comm.allreduce(code, op=MPI.MAX)` in `_mpi_migrate_particles` / `_mpi_migrate_particles_gpu` (while one-off `attach()` and `reset_gauss_reference()` checks use `ParticleSolver._collective_check`), raising `ValueError` or `_CollectiveMemoryError` (`RuntimeError`/`MemoryError`) collectively on every rank without extra per-step `allreduce` calls. For unhandled exceptions raised in user scripts outside solver hooks, MPI scripts should be launched with `mpiexec ... python -m mpi4py script.py` so `mpi4py.run` invokes `MPI_Abort` on uncaught exceptions rather than leaving peer ranks waiting in `MPI_Finalize`.
- **GPU scratch preallocation (`capacity_headroom`) and alias threshold (`dep_scratch_alias_threshold`)**: At `ParticleSolver.attach()`, each species preallocates capacity headroom controlled by `capacity_headroom` (default `0.05`, or $\ge 64$ extra particle slots, when `use_mpi=True` and `size > 1`; `0.0` on single-rank runs) and calls `Species._ensure_gpu_scratch(need_tmp=..., need_boundary=True, need_sort=...)`, eagerly allocating boundary/collector scratch (`_alpha_scratch`, `_keep_mask_scratch`, `_scan_out_scratch`) so custom-mask `Collector` absorption never allocates lazily on first use, while omitting `*_tmp` double-buffers when no absorbing boundary, MPI migration, or cell sorting is active and omitting `_cell_idx_scratch` when `sort_every == 0`. Mid-step reallocation via `Species._ensure_capacity()` inside `one_step()` therefore occurs only if continuous `BeamInjector` emission or a migration imbalance exceeds the preallocated `_capacity`. The threshold `Species.DEFAULT_DEP_SCRATCH_ALIAS_THRESHOLD = 20_000_000` is chosen from device memory arithmetic on a $24\text{ GB}$ NVIDIA L4 GPU ($23.66\text{ GB}$ total VRAM): below $2\times 10^7$ particles, the unaliased layout ($216\text{ B/particle}$ for `track_ids=False, sort_every=0` with absorbing boundaries, `species_gpu_bytes_per_particle_below_alias_threshold = 216`, or $224\text{ B/particle}$ with `sort_every > 0`, `species_gpu_bytes_per_particle_sorted_below_alias_threshold = 224`) uses at most $2\times 10^7 \times 216\text{ B} = 4.32\text{ GB}$ ($< 20\%$ of L4 VRAM) and avoids an extra device copy in `prepare_step_paths_gpu`; above $2\times 10^7$ particles (`_capacity > sp.dep_scratch_alias_threshold`), `_xi1_dep_scratch`, `_eta1_dep_scratch`, and `_zeta1_dep_scratch` alias `_xi1_scratch`, `_eta1_scratch`, and `_zeta1_scratch` and `prepare_step_paths_gpu` snapshots pre-clipping logical coordinates into `_x_tmp, _y_tmp, _z_tmp`, reducing per-particle GPU memory by $3 \times 8 = 24\text{ B/particle}$ to $192\text{ B/particle}$ (`species_gpu_bytes_per_particle_above_alias_threshold = 192`, or $200\text{ B/particle}$ with `sort_every > 0`, `species_gpu_bytes_per_particle_sorted_above_alias_threshold = 200`), which saves $1.20\text{ GB}$ at $N_p = 5\times 10^7$ on a single L4 GPU ($9.60\text{ GB}$ vs $10.80\text{ GB}$ of `Species` arrays).
- **Load balance for localized bunches**: Uniform $z$-slab decomposition balances electromagnetic field cells across ranks ($N_z^{\text{global}} / \text{size}$ cells/rank). A spatially uniform plasma distribution achieves ideal best-case particle load balance ($\approx N_p / \text{size}$ particles/rank), whereas a short relativistic beam bunch whose longitudinal length $\sigma_z$ is much smaller than a slab height $(z_{\max} - z_{\min}) / \text{size}$ concentrates particle work on the single rank currently containing the bunch.
- **Round-off envelope omissions, mutation sensitivity, and Gauss-silent limits**:
  - *Omissions in `_run_serial_perturbation_envelope`*: The per-step random-sign perturbation envelope in `derived_mpi_roundoff_bound` omits convolutional perfectly matched layer (CPML) auxiliary updates (if any are active) and omits a separate rounding term for the source/$\mathbf{J}$-to-Ampère subtraction (`-dt * ieps * J` in `ParticleSolver.one_step()`), although the $\pm\gamma_n\sum_p |w_p|$ perturbation already injected onto $\mathbf{J}_{\text{particles}}$ dominates an extra unit-roundoff $u$ on $\mathbf{J}_{\text{particles}}$ whenever $\gamma_n \ge u$.
  - *Upper gather-plane zeroing mutation (`_zero_upper_gather_plane_rank0`)*: In `test_multi_gpu_v2_matches_1gpu_and_cpu_serial`, rank $0$'s upper field-gather plane $k = N_z(0) - 1$ is zeroed before every particle push step (the mutation zeroes plane $N_z - 1$ every step; it does not skip the halo exchange). Because Esirkepov current deposition satisfies discrete continuity for arbitrary particle trajectories, the unmutated and mutated runs sit at the same machine-precision Gauss residual level while the trajectory envelope check `obs / bound <= 1.0` fails by orders of magnitude. This mutation proves that the trajectory check is wired up to detect Gauss-silent field-gather defects, not how sensitive the bound is.
  - *Guard-scale mutation and "Gauss-silent only to the 1e-12 tolerance"*: In `test_multi_gpu_v3_cold_plasma_matches_1gpu_and_cpu_serial` (parametrized over both `particles_comm="nccl"` and the pinned-host `particles_comm="mpi"` guard path), each received high guard current plane in `_accumulate_guard_plane` is multiplied by $(1 + \varepsilon)$ during the 2-GPU V3 cold-plasma oscillation run. Testing consecutive powers of ten identifies the smallest power of ten $\varepsilon$ that drives `obs / bound > 1.0` while the next smaller power of ten remains uncaught (`obs / bound <= 1.0`), and linearly interpolates the critical threshold $\varepsilon_{\text{crit}}$ (and its multiple $\varepsilon_{\text{crit}} / \gamma_n$) between the uncaught and caught powers of ten. Unlike the gather-plane zeroing mutation, scaling a received guard current plane perturbs discrete continuity across the slab interface by $\mathcal{O}(\varepsilon)$, elevating the mutated Gauss residual above the unmutated machine-precision floor while still passing the test threshold $\mathcal{R}_{\text{Gauss}} \le 10^{-12}$ at the critical $\varepsilon$; this guard-scale defect is therefore **Gauss-silent only to the 1e-12 tolerance**. Both the unmutated and mutated Gauss residuals and the interpolated $\varepsilon_{\text{crit}}$ (alongside its multiple of $\gamma_n$) are printed at run time by:
    `mpiexec --allow-run-as-root --oversubscribe -n 2 pytest -v -s -k "test_multi_gpu_v2_matches_1gpu_and_cpu_serial or test_multi_gpu_v3_cold_plasma_matches_1gpu_and_cpu_serial" tests/test_082_particles_mpi.py`
- **Working-set sweep noise classes and sample sizes in `examples/019_particles_multi_gpu_scaling.py`**: Single-run and two-VM timing variations in the 1-L4 fixed-density working-set sweep (interleaved $N_z$ points listed in the JSON `working_set_sweep`, each timed over `n_repeats` repeats) are separated into distinct noise classes rather than pooled: (i) *unsorted within-sweep back-to-back duplicate noise* (`noise_within_sweep_ns_per_particle`), the maximum absolute spread across `n_back_to_back_pairs_unsorted` unsorted back-to-back duplicate pairs (`independent_duplicates_unsorted` run immediately after the sweep against the matching unsorted sweep points at the duplicate $N_z$ values, `duplicate_nz_values`), used for the unsorted L2-step $k\cdot\text{noise}$ test ($k = 3$) and the noise-aware unsorted rise-onset rule (first interval $i$ where the jump at $i$ is $> +k\cdot\text{noise}_{\text{within}}$ and every jump from $i$ onward is $> -k\cdot\text{noise}_{\text{within}}$); (ii) *sorted within-sweep back-to-back duplicate noise* (`noise_within_sweep_sorted_ns_per_particle`), the maximum absolute spread across `n_back_to_back_pairs_sorted` sorted back-to-back duplicate pairs (`independent_duplicates_sorted` against the matching sorted sweep points at the same $N_z$ values), used for the sorted-flatness test over the rising regime; (iii) *within-record median whole-step repeat span* (`median_whole_step_repeat_span_ns_per_particle` and `median_whole_step_repeat_span_sorted_ns_per_particle`), the median across the sweep $N_z$ points of the per-point whole-step repeat span $(\max - \min) / N_p$, recorded and quoted alongside the back-to-back pair estimates to show how optimistic a maximum over a few pairs is (if no back-to-back pairs exist, a warning is emitted, `noise_within_sweep_method` is recorded as `"unavailable"`, and the noise-based step, rise-onset, and flatness tests are skipped); (iv) *unsorted cross-phase duplicate offset* (`noise_cross_phase_ns_per_particle`), the maximum absolute spread across `n_cross_phase_pairs_unsorted` cross-phase pairs comparing the unsorted sweep points at the matching $N_z$ values against the earlier 1-L4 baseline and 1-L4 half-domain control phases; and (v) *cross-VM per-$N_z$ working-set offset* (`working_set_cross_vm_offset_diagnostic`), the per-$N_z$ differences across all sweep points between the primary and repeat cloud-VM runs, reported separately and never pooled into $k\cdot\text{noise}$.

References:
- J. P. Boris, "Relativistic plasma simulation—optimization of a hybrid code", *Proc. Fourth Conf. Numerical Simulation of Plasmas*, Naval Research Laboratory, Washington, D.C., pp. 3–67 (1970).
- J.-L. Vay, "Simulation of beams or plasmas crossing at relativistic velocity", *Phys. Plasmas* **15**(5), 056701 (2008), [doi:10.1063/1.2837054](https://doi.org/10.1063/1.2837054).
- A. V. Higuera and J. R. Cary, "Structure-preserving second-order integration of relativistic charged particle trajectories in electromagnetic fields", *Phys. Plasmas* **24**(5), 052104 (2017), [doi:10.1063/1.4979989](https://doi.org/10.1063/1.4979989).
- T. Zh. Esirkepov, "Exact charge conservation scheme for Particle-in-Cell simulation with an arbitrary form-factor", *Comput. Phys. Commun.* **135**(2), 144–153 (2001), [doi:10.1016/S0010-4655(00)00228-9](https://doi.org/10.1016/S0010-4655(00)00228-9).
- J. Villasenor and O. Buneman, "Rigorous charge conservation for local electromagnetic field solvers", *Comput. Phys. Commun.* **69**(2–3), 306–316 (1992), [doi:10.1016/0010-4655(92)90169-Y](https://doi.org/10.1016/0010-4655(92)90169-Y).
- C. K. Birdsall and A. B. Langdon, *Plasma Physics via Computer Simulation*, Taylor & Francis / IOP Publishing, Bristol (1991), ISBN 978-0-7503-0117-6.
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, Philadelphia (2002), Sec. 3.1, [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027).


```{admonition} Modularity

#### 11. Two-stream instability (with the $\gamma_0^{-3/2}$ longitudinal-mass correction) (`wakis.particles`)

##### 1. Continuum dispersion relation and analytical growth rate

Consider two cold, counter-streaming electron beams of unperturbed lab-frame number densities $n_+ = s_+ n_b$ and $n_- = s_- n_b$ ($s_+ = s_- = 1$ for equal symmetric beams), charge $q = -e$, rest mass $m_e$, and streaming velocities $\mathbf{v}_{0,\pm} = \pm v_0\,\hat{\mathbf{z}}$ ($\gamma_0 = (1 - v_0^2/c^2)^{-1/2}$, proper velocity $u_0 = \gamma_0 v_0$), propagating through a uniform, immobile neutralising background of charge density $\rho_{\text{bg}} = +e(n_+ + n_-)$ (`solver._particles_q_bg`) in a 1D periodic domain of length $L_z$ along $z$. Reference single-beam density $n_b$ defines the non-relativistic plasma frequency

```math
\omega_b \;=\; \sqrt{\frac{n_b e^2}{\varepsilon_0 m_e}}.
```

For longitudinal perturbations $(\delta n_\pm, \delta v_{z,\pm}, \delta E_z) \propto \exp\bigl(i(k z - \omega t)\bigr)$ with wavevector $\mathbf{k} = k\,\hat{\mathbf{z}}$ ($\mathbf{k}_\perp = \mathbf{0}$, $\delta\mathbf{B} = \mathbf{0}$), the linearized 1D continuity equation, momentum equation (with the relativistic longitudinal mass $\gamma_0^3 m_e$ derived in Subsection 3 below, $\omega_{b,\text{rel}} = \gamma_0^{-3/2}\omega_b$), and Gauss's law for the two beams $s \in \{+1, -1\}$ read [Bohm & Gross, 1949; Buneman, 1959; Birdsall & Langdon, 1991]:

```math
-i(\omega - s k v_0)\,\delta n_s + i k n_s\,\delta v_{z,s} = 0, \qquad
-i\gamma_0^3 m_e(\omega - s k v_0)\,\delta v_{z,s} = -e\,\delta E_z, \qquad
i k \varepsilon_0\,\delta E_z = -e(\delta n_+ + \delta n_-).
```

Eliminating $\delta v_{z,s}$ and $\delta n_s$ yields the general 1D two-beam electrostatic dispersion relation implemented in `tests/_two_stream_dispersion.py` (`two_stream_continuum_root` and `two_stream_continuum_growth_rate`):

```math
\varepsilon_\parallel(k, \omega) \;\equiv\; 1 - \omega_{b,\text{rel}}^2\left[\frac{s_+}{(\omega - k v_0)^2} + \frac{s_-}{(\omega + k v_0)^2}\right] \;=\; 0
\qquad \Longleftrightarrow \qquad
1 \;=\; \omega_{b,\text{rel}}^2\left[\frac{s_+}{(\omega - k v_0)^2} + \frac{s_-}{(\omega + k v_0)^2}\right].
```

Multiplying through by $(\omega^2 - k^2 v_0^2)^2$ gives the general quartic polynomial in $\omega$:

```math
\omega^4 - \left[2 k^2 v_0^2 + (s_+ + s_-)\omega_{b,\text{rel}}^2\right]\omega^2 - 2(s_+ - s_-)\omega_{b,\text{rel}}^2 k v_0\,\omega + k^2 v_0^2\left[k^2 v_0^2 - (s_+ + s_-)\omega_{b,\text{rel}}^2\right] \;=\; 0.
```

For symmetric counter-streaming electron beams ($s_+ = s_- = 1$), the linear term in $\omega$ vanishes and the quartic reduces to a biquadratic in $\omega^2$:

```math
\left(\omega^2 - k^2 v_0^2\right)^2 - 2\omega_{b,\text{rel}}^2\left(\omega^2 + k^2 v_0^2\right) \;=\; 0
\qquad \Longleftrightarrow \qquad
\omega_\pm^2(k) \;=\; k^2 v_0^2 + \omega_{b,\text{rel}}^2 \;\pm\; \omega_{b,\text{rel}}\sqrt{\omega_{b,\text{rel}}^2 + 4 k^2 v_0^2}.
```

From these exact roots follow the analytical properties and code-path mutation predictions verified in `tests/test_085_particles_two_stream.py`:

1. **Instability condition ($k v_0 < \sqrt{2}\,\omega_{b,\text{rel}}$)**: The fast branch $\omega_+^2(k) > 0$ is real for all $k$, representing stable high-frequency space-charge oscillations $\omega = \pm\omega_+(k)$. The slow branch $\omega_-^2(k)$ is negative ($\omega = \pm i\gamma(k)$, with one exponentially growing mode $e^{+\gamma t}$ and one exponentially decaying mode $e^{-\gamma t}$) if and only if
   ```math
   k^2 v_0^2\left(k^2 v_0^2 - 2\omega_{b,\text{rel}}^2\right) < 0 \qquad \Longleftrightarrow \qquad 0 < k v_0 < \sqrt{2}\,\omega_{b,\text{rel}}.
   ```
   For $k v_0 \ge \sqrt{2}\,\omega_{b,\text{rel}}$, $\omega_-^2(k) \ge 0$ and all four roots $\pm\omega_\pm(k)$ are purely real ($\gamma(k) = 0$).

2. **Analytical growth rate $\gamma(k)$ and maximum $\gamma_{\max} = \omega_{b,\text{rel}} / 2$ at $k_1 v_0 = (\sqrt{3}/2)\,\omega_{b,\text{rel}}$**: On the unstable interval $0 < k v_0 < \sqrt{2}\,\omega_{b,\text{rel}}$, setting $\omega = +i\gamma(k)$ in $\omega_-^2(k) = -\gamma^2(k)$ gives
   ```math
   \gamma(k) \;=\; \sqrt{\omega_{b,\text{rel}}\sqrt{\omega_{b,\text{rel}}^2 + 4 k^2 v_0^2} - \left(k^2 v_0^2 + \omega_{b,\text{rel}}^2\right)}.
   ```
   Writing $\xi \equiv (k v_0 / \omega_{b,\text{rel}})^2$ and differentiating $\gamma^2/\omega_{b,\text{rel}}^2 = \sqrt{1 + 4\xi} - (1 + \xi)$ with respect to $\xi$,
   ```math
   \frac{\mathrm{d}}{\mathrm{d}\xi}\left(\frac{\gamma^2}{\omega_{b,\text{rel}}^2}\right) \;=\; \frac{2}{\sqrt{1 + 4\xi}} - 1 \;=\; 0
   \qquad \Longleftrightarrow \qquad
   \xi = \frac{3}{4},
   ```
   shows that the growth rate attains its unique maximum at
   ```math
   k_1\,v_0 \;=\; \frac{\sqrt{3}}{2}\,\omega_{b,\text{rel}}, \qquad
   \gamma_{\max} \;=\; \gamma(k_1) \;=\; \omega_{b,\text{rel}}\sqrt{\sqrt{1 + 3} - \left(1 + \frac{3}{4}\right)} \;=\; \frac{\omega_{b,\text{rel}}}{2},
   ```
   while the companion oscillatory root at $k = k_1$ has frequency $\omega_+(k_1) = \frac{\sqrt{15}}{2}\,\omega_{b,\text{rel}}$.

3. **Code-path mutation 1 — opposite force sign on one species ($s_+ = +1, s_- = -1$)**:
   When the momentum push (`push_momentum`) is monkeypatched so the $-v_0$ beam sees the opposite Lorentz force sign ($-q\mathbf{E} = +e\mathbf{E}$) while its charge/current deposition retains the true charge $q = -e$, its susceptibility contribution changes sign ($s_+ = +1, s_- = -1$), yielding the cold-beam dispersion relation
   ```math
   1 \;=\; \frac{\omega_{b,\text{rel}}^2}{(\omega - k v_0)^2} - \frac{\omega_{b,\text{rel}}^2}{(\omega + k v_0)^2}
   \qquad \Longleftrightarrow \qquad
   \left(\omega^2 - k^2 v_0^2\right)^2 \;=\; 4\omega_{b,\text{rel}}^2 k v_0\,\omega,
   ```
   or equivalently the quartic $\omega^4 - 2 k^2 v_0^2 \omega^2 - 4\omega_{b,\text{rel}}^2 k v_0\,\omega + k^4 v_0^4 = 0$. At $k_1 v_0 = (\sqrt{3}/2)\,\omega_{b,\text{rel}}$ ($k_1^2 v_0^2 = \frac{3}{4}\omega_{b,\text{rel}}^2$), this quartic has two positive real roots and one unstable complex-conjugate root pair $\omega / \omega_{b,\text{rel}} = -0.977451 \pm 1.044708\,i$. Both the continuum root and the discrete FIT / leapfrog root (`s_plus=1.0, s_minus=-1.0`) are computed with the same root finder (`two_stream_continuum_growth_rate` and `two_stream_discrete_growth_rate`) and checked against the measured slope in `test_two_stream_mutations_fail_growth_check`.

4. **Code-path mutation 2 — halved longitudinal field gather ($s_+ = s_- = 1/2$)**:
   When `gather_fields` is monkeypatched to return $\frac{1}{2}E_z$, the effective squared plasma frequency of both beams is halved ($\omega_{b,\text{rel}}^2 \to \frac{1}{2}\omega_{b,\text{rel}}^2$, i.e. $s_+ = s_- = 1/2$). Substituting $\omega_{b,\text{rel}}^2 \to \frac{1}{2}\omega_{b,\text{rel}}^2$ into the continuum growth rate at $k_1^2 v_0^2 = \frac{3}{4}\omega_{b,\text{rel}}^2$ gives
   ```math
   \gamma_{\text{cont,gather}}(k_1)
   \;=\; \sqrt{\frac{\omega_{b,\text{rel}}^2}{2}\sqrt{1 + \frac{4 k_1^2 v_0^2}{\omega_{b,\text{rel}}^2 / 2}} - \left(k_1^2 v_0^2 + \frac{\omega_{b,\text{rel}}^2}{2}\right)}
   \;=\; \frac{1}{\sqrt{2}}\sqrt{\sqrt{7} - 2.5}\;\omega_{b,\text{rel}}
   \;\approx\; 0.269955\,\omega_{b,\text{rel}},
   ```
   and its discrete equivalent is obtained from `two_stream_discrete_growth_rate(..., s_plus=0.5, s_minus=0.5)`.

5. **Asymmetric beam density ratio ($n_+ : n_- = 1 : 0.5$, i.e. $s_+ = 1, s_- = 1/2$)**:
   When the two counter-streaming beams have unequal unperturbed densities $n_+ \neq n_-$, the odd linear term $-2(s_+ - s_-)\omega_{b,\text{rel}}^2 k v_0\,\omega$ in the quartic dispersion relation is nonzero, breaking the $\omega \leftrightarrow -\omega$ symmetry so the unstable mode acquires a nonzero real phase velocity ($\omega = \omega_r + i\gamma$ with $\omega_r \neq 0$). For $s_+ = 1, s_- = 1/2$ at $k_1^2 v_0^2 = \frac{3}{4}\omega_{b,\text{rel}}^2$, the quartic
   ```math
   \omega^4 - 3\omega_{b,\text{rel}}^2 \omega^2 - \frac{\sqrt{3}}{2}\omega_{b,\text{rel}}^3 \omega - \frac{9}{16}\omega_{b,\text{rel}}^4 \;=\; 0
   ```
   has the continuum growing root $\omega / \omega_{b,\text{rel}} = -0.131521 + 0.404324\,i$, and its discrete FIT / leapfrog root is obtained from `two_stream_discrete_root(..., s_plus=1.0, s_minus=0.5)`. Since $|E_{z,1}(t)| = |\hat{E}_{z,1}(0)|\,e^{\gamma t}$ is insensitive to the uniform phase rotation $\exp(-i\omega_r t)$ once the non-growing modes have decayed, the growth rate $\gamma$ is fitted directly from $\ln|E_{z,1}(t)|$ over the same rule-defined window (`test_two_stream_linear_growth_and_stable_mode`), ensuring that a sign or species-indexing bug cannot hide behind symmetric beams.

---

##### 2. Discrete FIT and leapfrog dispersion relation

On a discrete FIT grid with longitudinal cell size $\Delta z$, time step $\Delta t$, Esirkepov current deposition [Esirkepov, 2001] of B-spline order $p = \text{order}$, and field gather of longitudinal staggered spline order $p_g$ ($p_g = p - 1$ for `gather="galerkin"` and $p_g = p$ for `gather="momentum"`), the discrete two-stream dispersion relation follows the exact operator-symbol derivation used by `cold_plasma_dispersion_discrete` (`wakis/particles/solver.py`):

1. **Replacement of $k$ by its FIT operator symbol and Brillouin-zone alias weights**:
   - A plane-wave displacement $\delta z_s \propto \exp(i k_m z)$ of beam $s$ at Brillouin-zone alias wavenumber $k_m = k + 2\pi m / \Delta z$ ($m \in \mathbb{Z}$) produces a point-particle charge density perturbation $\delta\rho_s(k_m) = -i k_m n_s q\,\delta z_s$, which is deposited onto primal nodes with the order-$p$ nodal B-spline Fourier symbol $\hat{S}^{(p)}(k_m) = \operatorname{sinc}^{p+1}(k_m\Delta z / 2)$ ($\operatorname{sinc}(x) \equiv \sin x / x$).
   - By Esirkepov's discrete charge-continuity identity $\tilde{\mathbf{S}}\mathbf{J}^{n+1/2} = -(\mathbf{q}^{n+1} - \mathbf{q}^n)/\Delta t$, the 1D discrete Gauss equation $\tilde{\mathbf{S}}_z(\varepsilon_0 \mathbf{E}_z^n) = \mathbf{q}^n + \mathbf{q}_{\text{bg}}$ holds to machine round-off at every step $n$. In Fourier space, the FIT dual divergence operator $\tilde{\mathbf{S}}_z$ replaces the continuum derivative $i k$ by its staggered FIT symbol
     ```math
     i\,\hat{k}_{\text{FIT}}(k)\,e^{-i k\Delta z / 2}, \qquad \hat{k}_{\text{FIT}}(k) \;\equiv\; \frac{2}{\Delta z}\sin\!\left(\frac{k\Delta z}{2}\right).
     ```
   - Dividing the deposited node charge at alias $k_m$ by the FIT divergence symbol $\hat{k}_{\text{FIT}}(k)$ yields the effective Esirkepov edge symbol of order $p - 1$:
     ```math
     \hat{W}_{\text{dep}}(k_m)
     \;=\; \frac{k_m}{\hat{k}_{\text{FIT}}(k)}\,e^{-i k_m \Delta z / 2}\left[\operatorname{sinc}\!\left(\frac{k_m\Delta z}{2}\right)\right]^{p+1}
     \;=\; e^{-i k\Delta z / 2}\left[\operatorname{sinc}\!\left(\frac{k_m\Delta z}{2}\right)\right]^p.
     ```
   - Interpolating the staggered edge field $E_{z,k+1/2}^n$ back to the particle trajectories with longitudinal spline order $p_g$ multiplies by the conjugate gather symbol $\hat{W}_{\text{gat}}^*(k_m) = e^{+i k\Delta z / 2}\operatorname{sinc}^{p_g + 1}(k_m\Delta z / 2)$. The combined deposit-gather spatial weight at alias $m$ is therefore
     ```math
     \hat{W}_{\text{dep}}(k_m)\,\hat{W}_{\text{gat}}^*(k_m) \;=\; \left[\operatorname{sinc}\!\left(\frac{k_m\Delta z}{2}\right)\right]^{p + p_g + 1} \;=\; \left[\operatorname{sinc}\!\left(\frac{k\Delta z}{2} + \pi m\right)\right]^{p + p_g + 1}.
     ```
     In particular, for the fundamental mode ($m = 0$), $\operatorname{sinc}(k\Delta z / 2) \equiv \hat{k}_{\text{FIT}}(k) / k$, so the fundamental grid factor is $\left[\hat{k}_{\text{FIT}}(k) / k\right]^{p + p_g + 1}$.

2. **Leapfrog Doppler-shifted time symbol**:
   Along the unperturbed streaming trajectory $z_{p,0}^n = z_{p,0} + s v_0 n\Delta t$ of beam $s \in \{+1, -1\}$, the $m$-th spatial alias oscillates with Doppler-shifted frequency $\omega - s k_m v_0$. The leapfrog momentum-position advance replaces $-i(\omega - s k_m v_0)$ by $-i\,\Omega_t(\omega - s k_m v_0)$ with
   ```math
   \Omega_t(\varpi) \;\equiv\; \frac{2}{\Delta t}\sin\!\left(\frac{\varpi\,\Delta t}{2}\right).
   ```

3. **Full discrete dispersion relation and reduction to `cold_plasma_dispersion_discrete`**:
   Summing over both beams and all Brillouin-zone aliases $m \in \mathbb{Z}$ gives the discrete two-stream dispersion relation (`two_stream_discrete_root` and `two_stream_discrete_growth_rate` in `tests/_two_stream_dispersion.py`) [Birdsall & Langdon, 1991]:
   ```math
   1 \;=\; \omega_{b,\text{rel}}^2 \sum_{m=-\infty}^{\infty} \left[\operatorname{sinc}\!\left(\frac{k\Delta z}{2} + \pi m\right)\right]^{p + p_g + 1} \left\{ \frac{s_+}{\Omega_t^2(\omega - k_m v_0)} + \frac{s_-}{\Omega_t^2(\omega + k_m v_0)} \right\}.
   ```
   - **Stationary limit ($v_0 \to 0$)**: When $v_0 = 0$ and $s_+ = s_- = 1$, the leapfrog denominator $\Omega_t^2(\omega)$ factors out of the alias sum, yielding $\Omega_t^2(\omega) = 2\omega_{b,\text{rel}}^2\sum_{m=-\infty}^{\infty}\operatorname{sinc}^{p + p_g + 1}(k\Delta z / 2 + \pi m) = \omega_{p0}^2\,\kappa_{\text{grid}}^2(k\Delta z)$ with $\omega_{p0} = \sqrt{2}\,\omega_{b,\text{rel}}$, which is **identically** `cold_plasma_dispersion_discrete` (`wakis/particles/solver.py`, verified in `test_dispersion_identities_and_stationary_limit`).
   - **Leading finite-grid and finite-$\Delta t$ error expansion ($v_0 \neq 0$) and CFL time-step scaling**: For a resolved grid ($k\Delta z \ll 2\pi$), the $m = 0$ weight expands as $\left[\hat{k}_{\text{FIT}}(k)/k\right]^{p + p_g + 1} = 1 - \frac{p + p_g + 1}{24}(k\Delta z)^2 + O\bigl((k\Delta z)^4\bigr)$ and $\Omega_t(\varpi) = \varpi\bigl[1 - \frac{1}{24}(\varpi\Delta t)^2 + O((\varpi\Delta t)^4)\bigr]$. At $k_1 v_0 = (\sqrt{3}/2)\,\omega_{b,\text{rel}}$, the discrete growth rate approaches the continuum prediction at second order in $\Delta z$ and $\Delta t$:
     ```math
     \frac{\gamma_{\text{disc}}(k_1) - \gamma_{\text{cont}}(k_1)}{\gamma_{\text{cont}}(k_1)}
     \;=\; -\frac{p + p_g + 1}{48}\,(k_1\Delta z)^2 \;+\; O\bigl((\omega_b\Delta t)^2,\; (k_1\Delta z)^4\bigr).
     ```
     In `SolverFIT3D` with fixed transverse aspect ratio $\Delta x = \Delta y = 8\Delta z$ and Courant number $\mathrm{CFL} = 0.8$, the 3D Courant–Friedrichs–Lewy (CFL) time step scales strictly linearly with $\Delta z$:
     ```math
     \Delta t \;=\; \frac{\mathrm{CFL}}{c\sqrt{\Delta x^{-2} + \Delta y^{-2} + \Delta z^{-2}}} \;=\; \frac{\mathrm{CFL}}{\sqrt{1 + 2/64}}\,\frac{\Delta z}{c} \;=\; \frac{0.8}{\sqrt{33/32}}\,\frac{\Delta z}{c} \;\approx\; 0.7878\,\frac{\Delta z}{c}.
     ```
     Since $k_1\Delta z = 2\pi / N_z$ and $\omega_b / (k_1 v_0) = \frac{2}{\sqrt{3}}\gamma_0^{3/2}$, the dimensionless time step at $v_0 / c = 0.06$ and $N_z = 16$ ($k_1\Delta z = \pi / 8 \approx 0.3927$) satisfies
     ```math
     \omega_b\Delta t \;=\; \frac{2}{\sqrt{3}}\,\gamma_0^{3/2}\left(\frac{v_0}{c}\right)\frac{\mathrm{CFL}}{\sqrt{33/32}}\,(k_1\Delta z) \;\approx\; 0.02145
     \qquad \Longrightarrow \qquad
     (\omega_b\Delta t)^2 \;\approx\; 4.60\times 10^{-4} \;\approx\; 5\times 10^{-4},
     ```
     so the ratio of temporal to spatial discretization error is $(\omega_b\Delta t / (k_1\Delta z))^2 \approx 3.0\times 10^{-3}$ ($0.3\%$), making the finite-$\Delta t$ error negligible compared with the spatial grid error $(k_1\Delta z)^2 = (\pi / 8)^2 \approx 0.1542$.

---

##### 3. Relativistic longitudinal mass correction ($\gamma_0^{-3/2}$ scaling)

In the relativistic Boris, Vay, and Higuera–Cary pushers (`wakis/particles/pushers.py`), the longitudinal proper velocity $u_z = \gamma v_z$ evolves according to $\frac{\mathrm{d}u_z}{\mathrm{d}t} = \frac{q}{m_e} E_z$. Linearizing $v_z = u_z / \sqrt{1 + u_z^2 / c^2}$ around the unperturbed streaming state $u_{z,0} = \pm \gamma_0 v_0$ gives:

```math
\delta v_z \;=\; \frac{\mathrm{d}v_z}{\mathrm{d}u_z}\Big|_{u_z = \pm\gamma_0 v_0}\,\delta u_z \;=\; \gamma_0^{-3}\,\delta u_z
\qquad \Longrightarrow \qquad
\gamma_0^3 m_e\,\frac{\mathrm{d}\,\delta v_z}{\mathrm{d}t} \;=\; -e\,\delta E_z.
```

Replacing the rest mass $m_e$ by the longitudinal relativistic mass $\gamma_0^3 m_e$ in $\omega_b = \sqrt{n_b e^2 / (\varepsilon_0 m_e)}$ scales the effective plasma frequency, maximum growth rate, and critical wavenumber by $\gamma_0^{-3/2}$:

```math
\omega_{b,\text{rel}} \;=\; \gamma_0^{-3/2}\,\omega_b \;=\; \left(1 - \frac{v_0^2}{c^2}\right)^{3/4}\omega_b \;=\; \omega_b\left[1 - \frac{3}{4}\left(\frac{v_0}{c}\right)^2 + \frac{3}{32}\left(\frac{v_0}{c}\right)^4 + O\!\left(\left(\frac{v_0}{c}\right)^6\right)\right].
```

At $v_0 = 0.06\,c$ ($\gamma_0 = 1.0018049$, used in `tests/test_085_particles_two_stream.py` and `examples/022_particles_two_stream_instability.py`), $1 - \gamma_0^{-3/2} = 2.70\times 10^{-3}$ ($0.27\%$).

---

##### 4. Quiet-start seeding, linear window rule, trapping saturation, and verification

In `tests/test_085_particles_two_stream.py` and `examples/022_particles_two_stream_instability.py`, the periodic box length $L_z = 2\pi / k_1$ is chosen so that the fundamental mode $k_1 = 2\pi / L_z$ sits at $k_1 v_0 = (\sqrt{3}/2)\,\omega_{b,\text{rel}}$. Each beam is initialized on a quiet-start uniform lattice $z_{p,0} = (p + 1/2) L_z / N_p$ ($N_p = N_z N_{\text{ppc},z}$) displaced by a small sinusoidal perturbation

```math
z_\pm(0) \;=\; \left(z_{p,0} - \frac{\varepsilon}{k_1}\sin\!\left(k_1 z_{p,0} \pm \frac{\pi}{3}\right)\right) \bmod L_z,
```

producing initial beam density perturbations $\delta n_\pm(z, 0) = \varepsilon n_\pm \cos(k_1 z \pm \pi/3)$. Prior to calling `ParticleSolver.attach()`, the initial longitudinal electric field $E_z(0)$ is computed by solving the 1D discrete Gauss equation $\tilde{\mathbf{S}}_z(\varepsilon_0 \mathbf{E}_z^0) = \mathbf{q}_{\text{beams}}^0 + \mathbf{q}_{\text{bg}}$ with zero spatial mean.

On a periodic domain, $\sum_{k=0}^{N_z-1} (\tilde{\mathbf{S}}_z \tilde{\mathbf{d}})_k = 0$ identically, so a physically valid periodic load must be charge-neutral ($\sum_k (q_{\text{beams},k}^0 + q_{\text{bg},k}) = 0$). Note that `ParticleSolver.attach()` infers `solver._particles_q_bg = div_d0 - q0` (`wakis/particles/solver.py`), which makes the initial Gauss residual `gauss_init` zero by construction (an algebraic identity); `gauss_final` after time-stepping is the nontrivial Esirkepov charge-conservation check. If a non-neutral load is supplied on a periodic domain, `run_two_stream_simulation` raises `ValueError`, and raw cumulative-sum initialization places a compensating point-charge sheet at node $k = 0$ (`test_two_stream_mutations_fail_growth_check`).

1. **Wave-particle trapping saturation amplitude $E_{\text{trap}}$**:
   In the stationary wave frame ($\operatorname{Re}(\omega) = 0$), beam electrons enter the electrostatic potential well $\phi(z) = (E_1 / k_1)\sin(k_1 z)$ with streaming kinetic energy $\frac{1}{2}\gamma_0^3 m_e v_0^2$. Wave-particle trapping saturates the linear instability when $2 e \phi_{\text{trap}} = 2 e E_{\text{trap}} / k_1 = \frac{1}{2}\gamma_0^3 m_e v_0^2$:
   ```math
   E_{\text{trap}} \;=\; \frac{\gamma_0^3 m_e k_1 v_0^2}{2 e}, \qquad
   \frac{E_0}{E_{\text{trap}}} \;=\; \frac{e n_b \varepsilon / (\varepsilon_0 k_1)}{E_{\text{trap}}} \;=\; \frac{2\omega_{b,\text{rel}}^2}{k_1^2 v_0^2}\,\varepsilon \;=\; \frac{8}{3}\,\varepsilon,
   ```
   where $\gamma_0^3$ cancels identically because $k_1$ is chosen from $\omega_{b,\text{rel}} = \gamma_0^{-3/2}\omega_b$ via $k_1^2 v_0^2 = \frac{3}{4}\omega_{b,\text{rel}}^2 = \frac{3}{4}\gamma_0^{-3}\omega_b^2$.

2. **Normal-mode decomposition of the position-only seed and per-case window bounds $[t_{\text{start}}(\text{case}),\, t_{\text{end}}(\alpha_{\text{sat}})]$ (`two_stream_seed_mode_shares`, `two_stream_window_bounds_wb`)**:
   For initial position displacements $\delta z_a(z, 0) = -(\varepsilon / k)\sin(k z + \phi_a)$ ($\phi_\pm = \pm\pi/3$) and zero initial velocity perturbation $\delta v_{z,a}(z, 0) = 0$ on beam $a \in \{+, -\}$ ($v_\pm = \pm v_0$, relative density weight $d_+ = 1, d_- = n_- / n_+$), Gauss's law $i k \varepsilon_0 \hat{E}_a(0) = -e\widehat{\delta n}_a(0)$ gives the initial complex Fourier harmonic contributed by beam $a$:
   ```math
   \hat{E}_a(0) \;=\; i E_0 d_a e^{i\phi_a}, \qquad E_0 \;\equiv\; \frac{e n_b \varepsilon}{\varepsilon_0 k}, \qquad
   \hat{E}(0) \;=\; \hat{E}_+(0) + \hat{E}_-(0) \;=\; i E_0\left(d_+ e^{i\pi/3} + d_- e^{-i\pi/3}\right).
   ```
   Taking the one-sided Laplace transform $\tilde{f}(\omega) = \int_0^\infty f(t) e^{i\omega t}\,\mathrm{d}t$ ($\operatorname{Im}\omega > \gamma$) of the linearized continuity equation $(\partial_t + i k v_a)\delta n_a + i k n_{a,0}\delta v_{z,a} = 0$ and momentum equation $(\partial_t + i k v_a)\delta v_{z,a} = \bigl(q_a^{\text{push}} / (\gamma_0^3 m_e)\bigr) E_z$ with $\delta v_{z,a}(0) = 0$ yields
   ```math
   \tilde{E}_a(\omega) \;=\; \frac{i \hat{E}_a(0)}{\omega - k v_a} + \frac{s_a \omega_{b,\text{rel}}^2}{(\omega - k v_a)^2}\,\tilde{E}(\omega)
   \qquad \Longrightarrow \qquad
   \tilde{E}(\omega) \;=\; i\,\frac{(\omega^2 - k^2 v_0^2)\left[(\omega + k v_0)\hat{E}_+(0) + (\omega - k v_0)\hat{E}_-(0)\right]}{P(\omega)},
   ```
   where $P(\omega) = (\omega^2 - k^2 v_0^2)^2 \varepsilon_\parallel(k, \omega) = \prod_{j=1}^4 (\omega - \omega_j)$ is the monic quartic dispersion polynomial. Inverting by residues decomposes $\hat{E}(t) = \sum_{j=1}^4 c_j e^{-i\omega_j t}$ with exact mode amplitudes
   ```math
   \frac{c_j}{E_0} \;=\; \frac{(\hat{\omega}_j^2 - \hat{k}^2)\left[(\hat{\omega}_j + \hat{k})\,i d_+ e^{i\phi_+} + (\hat{\omega}_j - \hat{k})\,i d_- e^{i\phi_-}\right]}{P'(\hat{\omega}_j)}, \qquad \hat{\omega}_j \equiv \frac{\omega_j}{\omega_{b,\text{rel}}}, \quad \hat{k} \equiv \frac{k v_0}{\omega_{b,\text{rel}}}.
   ```
   For equal symmetric beams ($s_+ = s_- = 1, d_+ = d_- = 1, \phi_\pm = \pm\pi/3$), $\hat{E}_+(0) + \hat{E}_-(0) = i E_0$ ($|\hat{E}(0)| = E_0$) and $\hat{E}_+(0) - \hat{E}_-(0) = -\sqrt{3}\,E_0$, so $P(\omega) = (\omega^2 + \gamma^2)(\omega^2 - \omega_+^2)$ gives closed-form shares at $\hat{k}_1 = \sqrt{3}/2$ ($\gamma = \frac{1}{2}\omega_{b,\text{rel}}, \omega_+ = \frac{\sqrt{15}}{2}\omega_{b,\text{rel}}$):
   - *Growing mode ($\omega_1 = +i\gamma$)*:
     ```math
     a_{\text{grow}} \;\equiv\; \frac{|c_{\text{grow}}|}{E_0} \;=\; \frac{\gamma^2 + k_1^2 v_0^2}{\gamma^2 + \omega_+^2}\,\frac{\gamma + \sqrt{3} k_1 v_0}{2\gamma} \;=\; \frac{1/4 + 3/4}{1/4 + 15/4}\cdot\frac{1/2 + 3/2}{1} \;=\; \frac{1}{2}.
     ```
   - *Decaying mode ($\omega_2 = -i\gamma$)*:
     ```math
     a_{\text{decay}} \;\equiv\; \frac{|c_{\text{decay}}|}{E_0} \;=\; \frac{\gamma^2 + k_1^2 v_0^2}{\gamma^2 + \omega_+^2}\,\frac{|\gamma - \sqrt{3} k_1 v_0|}{2\gamma} \;=\; \frac{1}{4}.
     ```
   - *Non-decaying oscillatory $\omega_+$ branch ($\omega_{3,4} = \pm\omega_+$)*:
     ```math
     \frac{c_{+,+} e^{-i\omega_+ t} + c_{+,-} e^{+i\omega_+ t}}{i E_0} \;=\; \frac{\omega_+^2 - k_1^2 v_0^2}{\omega_+^2 + \gamma^2}\left[\cos(\omega_+ t) + \frac{\sqrt{3} k_1 v_0}{\omega_+}\sin(\omega_+ t)\right],
     ```
     whose envelope share relative to $E_0$ is
     ```math
     a_{\text{osc}} \;\equiv\; \frac{|c_{+,+}| + |c_{+,-}|}{E_0} \;=\; \frac{\omega_+^2 - k_1^2 v_0^2}{\omega_+^2 + \gamma^2}\sqrt{1 + \frac{3 k_1^2 v_0^2}{\omega_+^2}} \;=\; \frac{3}{4}\sqrt{1 + \frac{3}{5}} \;=\; \frac{3}{\sqrt{10}}, \qquad
     \frac{a_{\text{osc}}}{a_{\text{grow}}} \;=\; \frac{6}{\sqrt{10}} \;=\; 3\sqrt{\frac{2}{5}}.
     ```
   Because the $\omega_+$ branch is undamped ($\operatorname{Im}\omega_+ = 0$), its amplitude relative to the growing mode decays only as $(a_{\text{osc}} / a_{\text{grow}}) e^{-\gamma t}$ (whereas the decaying mode falls as $(a_{\text{decay}} / a_{\text{grow}}) e^{-2\gamma t}$). Both `tests/test_085_particles_two_stream.py` and `examples/022_particles_two_stream_instability.py` therefore compute the linear fit window $[t_{\text{start}}(\text{case}),\, t_{\text{end}}(\text{case})]$ **per case** from `two_stream_window_bounds_wb` in `tests/_two_stream_dispersion.py`:
   - *Per-case start rule (`TRANSIENT_TOL = 1.0e-3`)*: For each case (symmetric, asymmetric, opposite-force mutation, halved-gather mutation), $t_{\text{start}}(\text{case})$ is set from that case's analytic seed shares $(a_{\text{grow}}, a_{\text{osc}})$ and discrete growth rate $\gamma_{\text{disc}}(\text{case})$ (never $\gamma_{\max}$):
     ```math
     \frac{a_{\text{osc}}(\text{case})}{a_{\text{grow}}(\text{case})}\,e^{-\gamma_{\text{disc}}(\text{case})\,t_{\text{start}}(\text{case})} \;\le\; 10^{-3}
     \qquad \Longleftrightarrow \qquad
     t_{\text{start}}(\text{case}) \;=\; \frac{\ln\!\left(10^3\,\dfrac{a_{\text{osc}}(\text{case})}{a_{\text{grow}}(\text{case})}\right)}{\gamma_{\text{disc}}(\text{case})}.
     ```
   - *Per-case end rule (`ALPHA_SAT = 1.0e-2`) and per-case integration horizon (`1.5 * t_end_pred(case)`)*: The linear fit window ends when $|E_{z,1}(t)|$ crosses $\alpha_{\text{sat}} E_{\text{trap}}$ ($\alpha_{\text{sat}} = 10^{-2}$). Since the growing mode starts at amplitude $a_{\text{grow}} E_0 = a_{\text{grow}}\frac{8\varepsilon}{3} E_{\text{trap}}$ (with $\gamma_0^3$ cancelling because $k_1 v_0 = (\sqrt{3}/2)\,\omega_{b,\text{rel}}$), the analytical predicted saturation window end is
     ```math
     t_{\text{end,pred}}(\text{case}) \;=\; \frac{\ln\!\left(\dfrac{3\,\alpha_{\text{sat}}}{8\varepsilon\,a_{\text{grow}}(\text{case})}\right)}{\gamma_{\text{disc}}(\text{case})}.
     ```
     Each unstable verification case integrates to its own per-case horizon $1.5\,t_{\text{end,pred}}(\text{case})$ (with `T_HORIZON_WB` recording the suite maximum $1.5 \times \max_{\text{case}}\bigl(\omega_b t_{\text{end,pred}}(\text{case})\bigr)$ in `two_stream_suite_horizon_wb`), and every test asserts $\omega_b t_{\text{horizon}}(\text{case}) = 1.5\,\omega_b t_{\text{end,pred}}(\text{case}) > \omega_b t_{\text{win,end}}(\text{case})$ and that `"alpha_sat"` ended the window. If fewer than 5 points lie in the window, `AssertionError("no linear window")` is raised (never a `gamma_fit = 0.0` fallback).

3. **Tolerance on the fitted growth rate, stable-mode beat envelope check, and convergence bands**:
   The fitted slope $\gamma_{\text{fit}}$ from ordinary least-squares regression of $\ln|E_{z,1}(t)|$ over $[t_{\text{start}},\, t_{\text{end}}]$ is checked against $\gamma_{\text{disc}}(k_1)$ within the sum of three error bounds:
   ```math
   \left|\gamma_{\text{fit}} - \gamma_{\text{disc}}(k_1)\right| \;\le\; \mathrm{tol}_\gamma \;\equiv\; 3\,\sigma_{\text{fit}} \;+\; \delta\gamma_{\text{nl}} \;+\; \delta\gamma_{\text{lat}},
   ```
   where:
   - $3\,\sigma_{\text{fit}}$ is **empirical (single-run OLS SE)**: three times the ordinary least-squares slope standard error from a single run with autocorrelated residual $e^{-\gamma t}\cos(\omega_+ t)$ beat modulation across the window;
   - $\delta\gamma_{\text{nl}} = \frac{3}{16}|\gamma_{\text{disc}}|\bigl(|E_{z,1}(t_{\text{end}})| / E_{\text{trap}}\bigr)^2$ (`two_stream_nonlinear_bound`) is an **order-of-magnitude** quadratic $O(\text{amplitude}^2)$ weakly nonlinear detuning bound $\delta\gamma_{\text{nl}} / |\gamma_{\text{disc}}| \sim (|\delta v_{z,1}| / v_0)^2$: by spatial translation symmetry $z \to z + \pi/k_1$ ($E_1 \to -E_1$), the leading nonlinear shift in the instantaneous growth rate of the fundamental mode is quadratic in the first-order velocity modulation $|\delta v_{z,1}| / v_0 = \frac{k_1 v_0}{2\sqrt{\gamma^2 + k_1^2 v_0^2}}\frac{|E_1|}{E_{\text{trap}}} = \frac{\sqrt{3}}{4}\frac{|E_1|}{E_{\text{trap}}}$ (using $E_{\text{trap}} = \frac{1}{2}\gamma_0^3 m_e k_1 v_0^2 / e$);
   - $\delta\gamma_{\text{lat}}$ (`two_stream_lattice_alias_bound`) is a **heuristic** particle-lattice alias bound from the alias of the $N_p = N_z N_{\text{ppc},z}$ quiet-start lattice at $k_{\text{lat},m} = (1 + m N_p) k_1 \approx m N_p k_1$ ($m \in \mathbb{Z}\setminus\{0\}$): since $k_{\text{lat},m}\Delta z / 2 = k_1\Delta z / 2 + \pi m N_{\text{ppc},z}$, the deposit-gather B-spline symbol $\operatorname{sinc}^{p + p_g + 1}(k\Delta z / 2)$ attenuates the $m$-th particle-lattice harmonic relative to $k_1$ by $|1 + m N_p|^{-(p + p_g + 1)}$, motivating
     ```math
     \delta\gamma_{\text{lat}} \;=\; |\gamma_{\text{disc}}| \sum_{m=1}^{M_{\text{lat}}} \left[ \frac{1}{(m N_p - 1)^{p + p_g + 1}} + \frac{1}{(m N_p + 1)^{p + p_g + 1}} \right] \;\simeq\; \frac{2\,\zeta(p + p_g + 1)}{N_p^{p + p_g + 1}}\,|\gamma_{\text{disc}}|.
     ```
   At both $N_z = 16$ and $N_z = 32$, $\mathrm{tol}_\gamma < |\gamma_{\text{cont}}(k_1) - \gamma_{\text{disc}}(k_1)|$, confirming that $\mathrm{tol}_\gamma$ separates the discrete FIT dispersion from the continuum prediction. Note that $N_z = 16$ resolves the two-beam plasma wavelength $\lambda_p = 2\pi u_0 / (\sqrt{2}\omega_b)$ with $N_z\sqrt{3}/(2\sqrt{2})$ cells — a deliberate deviation below the $\ge 20$ cells/$\lambda_p$ production guideline in Subsection 5 below (`examples/022_particles_two_stream_instability.py` uses $N_z = 36$ in `--smoke` mode and $N_z = 64$ in full mode, both satisfying $N_z\sqrt{3}/(2\sqrt{2}) \ge 20$) so that the $O((k_1\Delta z)^2)$ discrete shift at $N_z = 16$ is large enough to be cleanly separated from $\mathrm{tol}_\gamma$ and to measure second-order spatial convergence from $N_z = 16$ to $N_z = 32$.
   - *Stable wavenumber $k_2 = 2 k_1$ ($k_2 v_0 = \sqrt{3}\,\omega_{b,\text{rel}} > \sqrt{2}\,\omega_{b,\text{rel}}$) verification (`two_stream_discrete_uhp_root_count`, `two_stream_discrete_complex_roots`, `two_stream_stable_beat_envelope_bound`)*:
     - First, `two_stream_discrete_uhp_root_count` counts the roots with $\operatorname{Im}\omega > 0$ inside the fundamental Nyquist strip $\operatorname{Re}\omega \in [-\pi/\Delta t, +\pi/\Delta t]$ by the argument principle (winding number of the discrete dispersion function with real-axis poles removed around an upper-half-plane rectangular contour bounded by $\pm\pi/\Delta t$), verifying that the upper-half-plane root count is $0$ at $k_2$ and $1$ at $k_1$ (supplemented by `two_stream_discrete_complex_roots`, which searches dominant aliases $|m| \le 4$, not exhaustive).
     - Second, the stable run uses its own derived horizon $T_{\text{stable}} = 3\pi / \omega_{-,\text{disc}}(k_2)$ — the shortest horizon that covers one slow half-period $\pi / \omega_{-,\text{disc}}(k_2)$ in each of the three equal thirds of the run (and $\frac{3}{2}\bigl(\omega_{+,\text{disc}}(k_2)/\omega_{-,\text{disc}}(k_2) - 1\bigr)$ beat periods $2\pi / (\omega_{+,\text{disc}} - \omega_{-,\text{disc}})$) — and asserts $\max_t |E_{z,1}(t)| \le 10^{-3}\,|E_{z,2}(0)|$ so that second-harmonic contamination from the unseeded unstable fundamental mode $k_1$ cannot reach the $k_2$ envelope test.
     - Third, because all roots at $k_2$ are real ($\omega_\mp(k_2) = \sqrt{4 \mp \sqrt{13}}\,\omega_{b,\text{rel}}$ in the continuum limit), $|E_{z,2}(t)|$ is a two-real-frequency beat $\hat{E}_2(t)/(i E_0) = A_-\cos(\omega_{-,\text{disc}} t - \varphi_-) - A_+\cos(\omega_{+,\text{disc}} t - \varphi_+)$ with supremum $A_{\max} = A_- + A_+$. Since the fast extremum of the required opposite sign recurs every $2\pi / \omega_{+,\text{disc}}$, the slow-mode phase offset at the measured maximum in each third can be up to $\Delta\theta = \pi\,\omega_{-,\text{disc}} / \omega_{+,\text{disc}}$. The test compares the envelope maximum over the last third $M_3 = \max_{t \in [2T_{\text{stable}}/3, T_{\text{stable}}]} |E_{z,2}(t)|$ against the first third $M_1 = \max_{t \in [0, T_{\text{stable}}/3]} |E_{z,2}(t)|$ within the derived beat-sampling tolerance
       ```math
       \frac{|M_3 - M_1|}{\max(M_1, M_3)} \;\le\; \mathrm{tol}_{\text{env}} \;\equiv\; \frac{A_-}{A_{\max}}\,\bigl(1 - \cos\Delta\theta\bigr), \qquad \Delta\theta \;=\; \pi\,\frac{\omega_{-,\text{disc}}}{\omega_{+,\text{disc}}},
       ```
       and reports the test's minimum detectable growth rate $\gamma_{\min,\text{detectable}} = \ln(1 + \mathrm{tol}_{\text{env}}) / \Delta t_{13}$ across the midpoint separation $\Delta t_{13} = \frac{2}{3} T_{\text{stable}}$.
   - *Derived convergence order bands (`test_two_stream_grid_and_particle_convergence`)*:
     - For the spatial grid refinement $N_z \in \{16, 32\}$, writing $\Delta\gamma_{N_z} \equiv |\gamma_{\text{disc}}(N_z) - \gamma_{\text{cont}}|$ and using $|\gamma_{\text{fit}}(N_z) - \gamma_{\text{disc}}(N_z)| \le \mathrm{tol}_{N_z}$ bounds the measured continuum error order $p_{\text{grid}} = \log_2\bigl(|\gamma_{\text{fit}}(16) - \gamma_{\text{cont}}| / |\gamma_{\text{fit}}(32) - \gamma_{\text{cont}}|\bigr)$ within the derived interval
       ```math
       \left[\log_2\!\left(\frac{\Delta\gamma_{16} - \mathrm{tol}_{16}}{\Delta\gamma_{32} + \mathrm{tol}_{32}}\right),\; \log_2\!\left(\frac{\Delta\gamma_{16} + \mathrm{tol}_{16}}{\Delta\gamma_{32} - \mathrm{tol}_{32}}\right)\right].
       ```
     - For the macroparticle count refinement $N_{\text{ppc}} \in \{8, 128\}$ across $N_s = 16$ independent random seeds run in parallel, each sample variance of $\gamma_{\text{fit}} - \gamma_{\text{disc}}$ follows $s^2 \sim (\sigma^2 / \nu)\,\chi^2_\nu$ with $\nu = N_s - 1 = 15$. By the delta method on $\ln s$, $\operatorname{Var}\bigl(\ln(s_{\text{low}} / s_{\text{high}})\bigr) = \frac{1}{2\nu} + \frac{1}{2\nu} = \frac{1}{N_s - 1}$, yielding the $\chi^2$-derived $3\sigma_p$ convergence order band around the theoretical Monte-Carlo order $0.5$:
       ```math
       p_{\text{ppc,std}} \;\in\; \left[0.5 - 3\sigma_p,\; 0.5 + 3\sigma_p\right], \qquad \sigma_p \;=\; \frac{1}{\sqrt{N_s - 1}\,\ln(N_{\text{ppc,high}} / N_{\text{ppc,low}})}.
       ```
       This $\chi^2$ band applies strictly to the standard-deviation ratio $s_{\text{low}} / s_{\text{high}}$, and at $N_s = 16$ ($3\sigma_p \approx 0.279$, band $[0.221, 0.779]$) it has low statistical power: it cannot distinguish order $0.5$ from $0.25$ or $0.75$.

4. **Reproducing the verification and example runs**:
   To print the runtime growth rates, convergence orders, Gauss residuals, mutation checks, and generate the figures in `docs/img/`, run:
   ```bash
   pytest tests/test_085_particles_two_stream.py -v -s
   python examples/022_particles_two_stream_instability.py --smoke
   ```

![Two-stream mode amplitude growth and dispersion relation](img/particles_two_stream_growth.png)

![Longitudinal phase-space evolution from linear modulation to trapping vortex](img/particles_two_stream_phase_space.png)

---

##### 5. Limits & Failure Modes

- **Stable-mode detection power**: the stable $k_2$ run uses its own short horizon $T_\text{stable} = 3\pi/\omega_-(k_2)$, so that the second harmonic of the unseeded, round-off-driven $k_1$ mode cannot reach the envelope test. The price is sensitivity: the envelope test detects growth only above $\gamma_\text{min} = \ln(1 + \text{tol}_\text{env})/(\tfrac{2}{3}T_\text{stable})$, a few percent of $\gamma_\text{max}$; the test prints the value. The argument-principle root count (`two_stream_discrete_uhp_root_count`) covers smaller rates, except roots with $0 < \operatorname{Im}\omega < 10^{-4}\,\omega_{b,\text{rel}}$, which lie below its contour.

- **The 1D reduction ($k_\perp = 0$ vs multidimensional oblique and filamentation modes)**:
  The dispersion relation $1 = \omega_{b,\text{rel}}^2 / (\omega - k v_0)^2 + \omega_{b,\text{rel}}^2 / (\omega + k v_0)^2$ assumes purely longitudinal electrostatic wavevectors $\mathbf{k} = k\,\hat{\mathbf{z}}$ ($\mathbf{k}_\perp = \mathbf{0}$, $\delta\mathbf{B} = \mathbf{0}$). In `tests/test_085_particles_two_stream.py` and `examples/022_particles_two_stream_instability.py`, the 1D regime is enforced on the 3D FIT grid by initializing transversely uniform particle sheets on a narrow periodic cross-section ($N_x, N_y \in \{2, 4\}$). In wide 2D/3D domains with transverse perturbations ($\mathbf{k}_\perp \neq \mathbf{0}$), counter-streaming beams also excite electromagnetic current-filamentation (Weibel-type, $\mathbf{k} \perp \mathbf{v}_0$) and oblique two-stream modes; at relativistic speeds ($v_0 \sim c$), the transverse filamentation growth rate $\gamma_{\text{fil}} \sim \omega_b (v_0/c)\gamma_0^{-1/2}$ decays more slowly with $\gamma_0$ than the longitudinal two-stream rate $\gamma_{\parallel} \propto \gamma_0^{-3/2}$ and dominates when $\gamma_0 \gg 1$ [Bret, Firpo & Deutsch, 2005].

- **Noise-seeded vs mode-seeded runs**:
  When counter-streaming beams are initialized with random Monte-Carlo macroparticle positions or thermal velocity noise rather than a coherent quiet-start mode seed:
  1. Every box harmonic $k_m = 2\pi m / L_z$ inside the unstable band $0 < k_m v_0 < \sqrt{2}\,\omega_{b,\text{rel}}$ is excited simultaneously with random initial complex amplitude $|\hat{E}_m(0)| = O(N_{\text{tot}}^{-1/2})$ and random partitioning among the four normal modes ($\pm i\gamma(k_m)$ and $\pm\omega_+(k_m)$).
  2. Multi-mode competition and beating between adjacent unstable harmonics distort the single-mode exponential slope, and if the shot-noise floor $O(N_{\text{ppc}}^{-1/2})$ is too large (e.g. $N_{\text{ppc}} \lesssim 10$), nonlinear particle trapping occurs before the fastest-growing mode $k_1$ has separated cleanly from the initial transient. Quantitative linear growth-rate verification therefore requires a quiet-start regular lattice seeded at a single resolved mode $k_1$ with $\varepsilon \ll 1$, while statistical $N_{\text{ppc}}^{-1/2}$ convergence is measured by superimposing controlled velocity sampling jitter on a quiet-start seed (`test_two_stream_grid_and_particle_convergence`).

- **The nonrelativistic limit**:
  Using the uncorrected non-relativistic formula $\gamma_{\max} = \omega_b / 2$ and $k_{\text{opt}} v_0 = (\sqrt{3}/2)\,\omega_b$ neglects the longitudinal relativistic inertia $\gamma_0^3 m_e$, overpredicting both the growth rate and the unstable wavenumber bandwidth by the fraction
  ```math
  1 - \gamma_0^{-3/2} \;=\; 1 - \left(1 - \frac{v_0^2}{c^2}\right)^{3/4} \;=\; \frac{3}{4}\left(\frac{v_0}{c}\right)^2 + O\!\left(\left(\frac{v_0}{c}\right)^4\right).
  ```
  While this neglect is $\le 0.75\%$ for $v_0 \le 0.1\,c$ ($0.27\%$ at $v_0 = 0.06\,c$), it exceeds the second-order spatial grid error $\frac{1}{24}(k_1\Delta z)^2$ on fine grids ($N_z \ge 32$) unless $\omega_{b,\text{rel}} = \gamma_0^{-3/2}\omega_b$ is used, and becomes $O(1)$ for moderately or ultra-relativistic beams ($\gamma_0 \gtrsim 2$).

- **Finite-grid instability (spatial aliasing) at high $k\Delta z$**:
  In the discrete dispersion relation, Brillouin-zone aliases $k_m = k + 2\pi m / \Delta z$ ($m \neq 0$) couple to the streaming beams through the Doppler-shifted denominators $\Omega_t^2(\omega \mp k_m v_0)$ with weight $\operatorname{sinc}^{p + p_g + 1}(k\Delta z / 2 + \pi m)$. When the grid under-resolves the beam plasma wavelength ($\omega_b \Delta z / v_0 \gtrsim 1$, i.e. $k_1 \Delta z \gtrsim 1$) or when wavenumbers near the Nyquist limit $k\Delta z \sim \pi$ are excited, the $m = -1$ alias $k_{-1} = k - 2\pi / \Delta z$ satisfies $|k_{-1}| \approx k$ and folds back into the Cherenkov resonance $\omega \approx \pm k_m v_0$, driving unphysical numerical aliasing instabilities even for modes whose fundamental wavenumber $k$ lies in the continuum-stable region $k v_0 > \sqrt{2}\,\omega_b$ [Birdsall & Langdon, 1991]. To prevent finite-grid aliasing:
  1. Resolve the beam plasma wavelength $\lambda_p = 2\pi u_0 / \omega_p$ with at least $20$ cells per wavelength ($\Delta z \le \lambda_p / 20$, so $k_1 \Delta z \le \pi / 10$ and $|k_{\pm 1}| v_0 \gg \sqrt{2}\,\omega_b$);
  2. Use energy-conserving field interpolation (`gather="galerkin"`, default) so the deposit-gather alias weight $\operatorname{sinc}^{2p}(k_m\Delta z / 2)$ is strictly non-negative and symmetric; and
  3. Increase the B-spline order to `shape=2` (TSC, $\operatorname{sinc}^4$ alias decay) or `shape=3` (PCS, $\operatorname{sinc}^6$ alias decay), optionally combined with `filter="binomial"`, when simulating warm or high-density streaming beams.

---

##### References

- [Bohm & Gross, 1949] D. Bohm and E. P. Gross, "Theory of Plasma Oscillations. A. Origin of Medium-Like Behavior," *Physical Review*, vol. 75, no. 12, pp. 1851–1864, 1949, doi:10.1103/PhysRev.75.1851.
- [Buneman, 1959] O. Buneman, "Dissipation of Currents in Ionized Media," *Physical Review*, vol. 115, no. 3, pp. 503–517, 1959, doi:10.1103/PhysRev.115.503.
- [Birdsall & Langdon, 1991] C. K. Birdsall and A. B. Langdon, *Plasma Physics via Computer Simulation*, Series in Plasma Physics, Bristol: Institute of Physics Publishing (Taylor & Francis), 1991, ISBN 978-0-7503-0117-6.
- [Esirkepov, 2001] T. Zh. Esirkepov, "Exact charge conservation scheme for Particle-in-Cell simulation with an arbitrary form-factor," *Computer Physics Communications*, vol. 135, no. 2, pp. 144–153, 2001, doi:10.1016/S0010-4655(00)00228-9.
- [Bret, Firpo & Deutsch, 2005] A. Bret, M.-C. Firpo, and C. Deutsch, "Characterization of the initial filamentation of a relativistic electron beam passing through a plasma," *Physical Review Letters*, vol. 94, no. 11, p. 115002, 2005, doi:10.1103/PhysRevLett.94.115002.

#### 12. GPU-Resident and MPI-Aware Particle Diagnostics (`wakis.particles.diagnostics`)

The `wakis.particles.diagnostics` module provides five in-situ particle monitors—`PhaseSpaceMonitor`, `EnergySpectrumMonitor`, `PlaneCurrentProbe`, `EmittanceProbe`, and `TrackRecorder`—attached via `ParticleSolver.add_diagnostic(diag)`.

##### Asynchronous Device Accumulation and Collective Readout

During time stepping (`SolverFIT3D.one_step()`), `ParticleSolver._run_diagnostics(t, dt)` is invoked at the end of each particle step (`_mid_step_hook` on CPU and `_mid_step_hook_gpu` on GPU) after particle pushing, Esirkepov current deposition, boundary absorption/compaction, periodic coordinate wrapping, and MPI $z$-slab migration have completed.

To preserve asynchronous GPU execution:

1. **Zero per-step host synchronization:** On the GPU path (`sp.on_gpu == True`), every monitor launches CUDA kernels from a cached `cupy.RawModule` directly onto the active stream, reading the device-side active particle count `sp._d_n_particles[0]` when asynchronous stream compaction (`sp._n_dirty_gpu == True`) is active. No `.get()`, scalar host casts, or host-blocking reductions occur during `one_step()`.
2. **Zero per-step memory allocations on the GPU path:** On the GPU path, device accumulators and snapshot ring buffers are preallocated when the monitor is bound (`add_diagnostic(diag)` or first sample), and subsequent steps reuse the fixed device buffers in place without dynamic allocation. On the CPU path, monitors accumulate into preallocated host arrays using vectorised NumPy operations that allocate small temporary arrays during per-step reductions and binning.
3. **Sampling interval and species filtering:** Histograms, `EmittanceProbe`, and `TrackRecorder` record on steps $n \equiv 0 \pmod N$ when `every=N` is specified. `PlaneCurrentProbe` runs crossing detection on every step and accumulates into the current slot, advancing the slot every $N$ steps so each slot holds the net charge of $N$ steps and $I = Q_{\text{slot}} / (N\Delta t)$. Each monitor accepts `species=...` (filtering by `Species` instance, species name string, integer index, or `None` for all attached species, except `TrackRecorder` which requires a single species).
4. **Collective MPI semantics:** Under MPI $z$-slab domain decomposition (`use_mpi=True`), each rank accumulates diagnostics over its locally owned post-migration particles without per-step MPI communication. Calling `diag.result()` (or its alias `diag.to_numpy()`) transfers the accumulated device buffers to the host and performs a collective reduction (`MPI.Allreduce` or `comm.allgather`) across `solver.comm`. Because `.result()` is collective across `solver.comm`, all ranks must call it in the same order.

##### Leapfrog Time Levels at Diagnostic Evaluation

In the relativistic leapfrog particle-in-cell cycle (Birdsall & Langdon 2004), at the end of step $n$ (advancing $t_n \to t_{n+1} = t_n + \Delta t$):

$$\mathbf{x}_p = \mathbf{x}_p^{n+1} \quad\text{at } t_{n+1}, \qquad \mathbf{u}_p = \mathbf{u}_p^{n+1/2} = \gamma_p^{n+1/2}\mathbf{v}_p^{n+1/2} \quad\text{at } t_{n+1/2} = t_n + \tfrac{1}{2}\Delta t.$$

All spatial coordinates reported by the monitors are therefore at integer time level $t_{n+1}$, whereas proper velocities $\mathbf{u}$, physical velocities $\mathbf{v} = \mathbf{u}/\gamma$, trace-space slopes $(x', y')$, and kinetic energies $E_k$ are evaluated at the leapfrog half-step time level $t_{n+1/2}$.

---

##### Monitor Definitions and Formulations

###### 1. `PhaseSpaceMonitor(axes=("z", "uz"), bins, ranges, weighted=True)`

Accumulates a two-dimensional histogram over any pair of phase-space coordinates chosen from `("x", "y", "z", "ux", "uy", "uz", "vx", "vy", "vz", "xp", "yp", "gamma", "ek_eV")` on a uniform $B_0 \times B_1$ grid spanning `ranges = ((min_0, max_0), (min_1, max_1))` with bin edges

$$e_{m,k} = a_{m,\min} + \frac{k}{B_m}\left(a_{m,\max} - a_{m,\min}\right), \qquad k = 0, 1, \dots, B_m, \quad m \in \{0, 1\}.$$

To match `numpy.histogram2d` exactly across floating-point rounding boundaries, interior bins $0 \le b < B_m - 1$ are half-open intervals $[e_{m,b}, e_{m,b+1})$ while the uppermost bin $b = B_m - 1$ is closed $[e_{m,B_m-1}, e_{m,B_m}]$. The preliminary index $\hat{b} = \lfloor B_m (v - a_{m,\min}) / (a_{m,\max} - a_{m,\min}) \rfloor$ is refined against the stored `linspace` edge array $e_{m,\hat{b}}$ and $e_{m,\hat{b}+1}$ on the device. Each in-range particle contributes weight $w_p$ when `weighted=True` (or $1$ when `weighted=False`) on the flattened bin index $b_0 B_1 + b_1$ without sorting. On the GPU path, when $B_0 B_1 \le 3072$ ($24\text{ KiB}$ of double-precision shared memory per thread block), each CUDA thread block accumulates into a block-private shared-memory histogram and flushes non-zero bins to global memory once per block; larger bin grids fall back to direct global `atomicAdd`. Particles falling outside $[a_{0,\min}, a_{0,\max}] \times [a_{1,\min}, a_{1,\max}]$ are accumulated into `overflow` (total weight or count) and `overflow_count` (integer particle count) rather than dropped silently. When `ring_size=K` is specified, the monitor also maintains a preallocated device ring buffer of the $K$ most recent individual snapshot frames.

###### 2. `EnergySpectrumMonitor(bins, range_eV)`

Accumulates a one-dimensional histogram of single-particle relativistic kinetic energy in electron-volts (`[eV]`) over `range_eV = (E_min, E_max)`. To avoid catastrophic cancellation at non-relativistic velocities $|\mathbf{u}| \ll c$ where $\gamma - 1 = \sqrt{1 + |\mathbf{u}|^2/c^2} - 1 \to 0$, the kinetic energy is evaluated from the half-step proper velocity $\mathbf{u}_p^{n+1/2}$ via the algebraically equivalent rationalized form:

$$E_{k,p}^{n+1/2}\,[\text{eV}] = \frac{m_s c^2}{e}\left(\gamma_p^{n+1/2} - 1\right) = \frac{m_s |\mathbf{u}_p^{n+1/2}|^2}{e\left(\gamma_p^{n+1/2} + 1\right)}, \qquad \gamma_p^{n+1/2} = \sqrt{1 + \frac{|\mathbf{u}_p^{n+1/2}|^2}{c^2}}.$$

Binning, closed upper-edge treatment, shared-memory privatised block accumulation for `bins <= 3072`, out-of-range overflow tracking (`overflow`, `overflow_count`), optional `ring_size=K` snapshot buffering, and collective `MPI.SUM` reduction in `.result()` follow the same conventions as `PhaseSpaceMonitor`.

###### 3. `PlaneCurrentProbe(z_plane)`

Records the net electric charge $\Delta Q_m$ (`[C]`) and beam current $I_m = \Delta Q_m / (N\Delta t)$ (`[A]`) crossing a transverse plane $z = z_{\text{plane}}$, where crossing detection runs on every step and advances the output slot every $N =$ `every` steps.

* **Leapfrog trajectory reconstruction:** In the leapfrog cycle (Birdsall & Langdon 2004), the momentum pusher updates $\mathbf{u}_p^{n-1/2} \to \mathbf{u}_p^{n+1/2}$ and the position advance immediately computes

  $$\gamma_{p}^{-1} = \frac{1}{\sqrt{1 + |\mathbf{u}_p^{n+1/2}|^2 / c^2}}, \qquad \Delta z_p = (\Delta t \, \gamma_p^{-1}) u_{z,p}^{n+1/2}, \qquad z_p^{n+1} = z_p^n + \Delta z_p$$

  (using $(\Delta t / \gamma_p) u_{z,p}^{n+1/2}$ on the chunked CPU path when $N_p > 65536$). Because $\mathbf{u}_p^{n+1/2}$ is unmodified between the position update and the end-of-step diagnostic hook, reconstructing

  $$z_{p,\text{old}} = z_p^{n+1} - \Delta z_p$$

  uses the same formula as the pusher; agrees to a few $\operatorname{ulp}(z)$ (`same formula as the pusher; agrees to a few ulp(z)`) of IEEE-754 floating-point round-off error. Known differences between the diagnostic reconstruction and the pusher position advance are: (i) the fused CPU path for fully periodic domains (`solver.py` ~l. 2831–2838) always uses `fac = dt/sqrt(...)`; (ii) the $N_p > 65536$ branch test uses the particle count after compaction; and (iii) `nvcc` FMA contraction. By contrast, using the pre-push velocity $v_{z,p}^{n-1/2}$ introduces an $O(\Delta t^2)$ displacement error $(v_{z,p}^{n+1/2} - v_{z,p}^{n-1/2})\Delta t \approx (q_s E_z / \gamma m_s)\Delta t^2$ that misses or double-counts particles accelerating across $z_{\text{plane}}$.
* **Placement warnings and running totals:** Once at bind time (or the first time $\Delta t$ is known), `PlaneCurrentProbe` emits a `UserWarning` if $z_{\text{plane}}$ equals an injector plane $z_0$ or lies within one $c\Delta t$ of an absorbing `Collector` (since crossings absorbed in the same step are removed before diagnostics run and are not counted). In addition to the `capacity`-length ring buffer of per-slot $\Delta Q_m$ and $I_m$, a device-side running total tracks all crossings over the entire simulation so `Q_total` and `Q_cumulative` cover the whole run even when the number of recorded slots exceeds `capacity`.
* **Signed crossing and periodic unwrapping:** For non-periodic $z$, a particle contributes $+q_s w_p$ (and $+1$ to `counts`) if $z_{p,\text{old}} < z_{\text{plane}} \le z_p^{n+1}$, and $-q_s w_p$ (and $-1$ to `counts`) if $z_{p,\text{old}} \ge z_{\text{plane}} > z_p^{n+1}$. The complementary half-open intervals ensure that a particle landing directly on $z_{\text{plane}}$ at step $n$ is counted once and not double-counted on step $n+1$. When the $z$ domain $[z_{\min}, z_{\max})$ of length $L_z = z_{\max} - z_{\min}$ is periodic, `z` has already been wrapped into $[z_{\min}, z_{\max})$ before the diagnostic runs; particles that wrapped during the step ($z_p^{n+1} - \Delta z_p < z_{\min}$ for $\Delta z_p > 0$, or $\ge z_{\max}$ for $\Delta z_p < 0$) have their pre-wrap interval $[z_{p,\text{old}}, z_{\max}) \cup [z_{\min}, z_p^{n+1}]$ tested against $z_{\text{plane}}$.

###### 4. `EmittanceProbe(z_window)`

Computes the transverse geometric RMS trace-space emittances $\varepsilon_x, \varepsilon_y$ (`[m rad]`), trace-space normalized emittances $\varepsilon_{n,x}, \varepsilon_{n,y}$ (`[m rad]`), and momentum-space normalized emittances $\varepsilon_{n,u,x}, \varepsilon_{n,u,y}$ (`[m rad]`) for active particles inside $z \in [z_{\min}, z_{\max}]$ with $u_z \ne 0$. Note that because diagnostics run at the end of the leapfrog step, positions $(x, y)$ are at integer time level $t_{n+1}$ whereas proper velocities $(u_x, u_y, u_z)$ and slopes $(x', y')$ are at half-step time level $t_{n+1/2}$. Defining trace-space slopes $x'_p = u_{x,p} / u_{z,p}$ and $y'_p = u_{y,p} / u_{z,p}$, total window weight $W = \sum_{p \in \mathcal{W}} w_p$, and weighted centroids $\bar{x} = W^{-1}\sum w_p x_p$, $\bar{x}' = W^{-1}\sum w_p x'_p$, $\bar{u}_x = W^{-1}\sum w_p u_{x,p}$, the weighted central second moments are

$$\sigma_x^2 = \frac{1}{W}\sum_{p \in \mathcal{W}} w_p (x_p - \bar{x})^2, \quad \sigma_{x'}^2 = \frac{1}{W}\sum_{p \in \mathcal{W}} w_p (x'_p - \bar{x}')^2, \quad \sigma_{xx'} = \frac{1}{W}\sum_{p \in \mathcal{W}} w_p (x_p - \bar{x})(x'_p - \bar{x}'),$$

$$\sigma_{u_x}^2 = \frac{1}{W}\sum_{p \in \mathcal{W}} w_p (u_{x,p} - \bar{u}_x)^2, \quad \sigma_{x u_x} = \frac{1}{W}\sum_{p \in \mathcal{W}} w_p (x_p - \bar{x})(u_{x,p} - \bar{u}_x),$$

giving the trace-space geometric/normalized emittances and the momentum-space normalized emittance (`momentum_emittance_x` / `norm_emit_u_x`; Reiser 2008):

$$\varepsilon_x = \sqrt{\max\!\left(0,\; \sigma_x^2 \sigma_{x'}^2 - \sigma_{xx'}^2\right)}, \qquad \varepsilon_{n,x} = \langle \beta\gamma \rangle_w \, \varepsilon_x, \qquad \varepsilon_{n,u,x} = \frac{1}{c}\sqrt{\max\!\left(0,\; \sigma_x^2 \sigma_{u_x}^2 - \sigma_{x u_x}^2\right)},$$

where $\langle \beta\gamma \rangle_w = W^{-1}\sum_{p \in \mathcal{W}} w_p |\mathbf{u}_p|/c$. Note that $\langle |\mathbf{u}|/c \rangle_w \varepsilon_x$ equals $\varepsilon_{n,u,x}$ only for a monoenergetic beam (zero longitudinal momentum spread in the paraxial limit).

* **Two-pass central moments on the device (round-off justification):** Evaluating variance via the textbook one-pass shift formula $\langle x^2 \rangle_w - \bar{x}^2$ amplifies round-off error by the squared condition number $\kappa^2 = 1 + \bar{x}^2 / \sigma_x^2$, suffering catastrophic cancellation when the beam has a macroscopic offset $|\bar{x}| \gg \sigma_x$ (Higham 2002; Chan, Golub & LeVeque 1983). Conversely, sequential one-pass Welford recurrences serialize across threads on a GPU. `EmittanceProbe` executes two device passes per sampled step using shared-memory block reductions followed by a single atomic update per thread block: Pass 1 accumulates $(W, \sum w_p x_p, \sum w_p x'_p, \sum w_p y_p, \sum w_p y'_p, \sum w_p \beta\gamma, \sum w_p \beta_z\gamma, N_{\text{cnt}}, \sum w_p u_{x,p}, \sum w_p u_{y,p})$ into a 20-element device slot; Pass 2 reads the means directly on the device without host synchronization and accumulates the central co-moment sums $M_{xx}, M_{x'x'}, M_{xx'}, M_{yy}, M_{y'y'}, M_{yy'}, M_{u_x u_x}, M_{x u_x}, M_{u_y u_y}, M_{y u_y}$. By Chan, Golub & LeVeque (1983), two-pass central summation bounds the relative round-off error at $\lesssim N u + N^2 u^2 \kappa^2$.
* **Cross-rank MPI combination:** When `.result()` is called under MPI, per-rank statistics $(W_A, \bar{x}_A, \bar{x}'_A, M_{xx,A}, M_{x'x',A}, M_{xx',A}, \dots)$ and $(W_B, \bar{x}_B, \bar{x}'_B, M_{xx,B}, M_{x'x',B}, M_{xx',B}, \dots)$ are combined via the parallel central-moment update of Chan, Golub & LeVeque (1983, Eq. 2.1):

  $$W_{AB} = W_A + W_B, \qquad \delta_x = \bar{x}_B - \bar{x}_A, \qquad \delta_{x'} = \bar{x}'_B - \bar{x}'_A,$$

  $$M_{xx,AB} = M_{xx,A} + M_{xx,B} + \frac{W_A W_B}{W_{AB}}\delta_x^2, \qquad M_{xx',AB} = M_{xx',A} + M_{xx',B} + \frac{W_A W_B}{W_{AB}}\delta_x \delta_{x'}.$$

###### 5. `TrackRecorder(ids, every)`

Records the six-dimensional phase-space coordinates $(x_p^{n+1}, y_p^{n+1}, z_p^{n+1}, u_{x,p}^{n+1/2}, u_{y,p}^{n+1/2}, u_{z,p}^{n+1/2})$ of a selected list of macroparticle integer `ids` (requiring `Species(..., track_ids=True)`) into a preallocated device ring buffer of shape `(ring_size, n_ids, 6)`. `TrackRecorder` requires a single resolved species and raises `ValueError` if multiple species match. At each sampled step, the current frame slot is filled with IEEE-754 quiet `NaN` and the per-ID match counter is zeroed on the device before active particles matching `ids` write their coordinates. Consequently, any particle absorbed by a boundary or `Collector` automatically appears as `NaN` on all subsequent frames. In `.result()`, if any `(id, sample)` entry matched more than one particle (`valid_sum > 1`) on CPU or GPU (locally or across MPI ranks), a `ValueError` is raised. Under MPI domain decomposition (`wakis.particles.species`), each rank initializes `_next_id = 0` independently and increments it locally in `Species.add_particles`, so particle `id` values are globally unique across ranks only if the user guarantees it (for example, by seeding tracked particles on a single rank or assigning disjoint `_next_id` offsets per rank).

---

##### Verification and Example Commands

The diagnostic suite is validated in `tests/test_088_particles_diagnostics.py` (covering exact count agreement and Higham round-off agreement with `numpy.histogram2d` and `numpy.histogram`, `PlaneCurrentProbe` charge conservation across `every=1`, `every=3`, and wrapped `capacity` plus wrong-time-level failure, `EmittanceProbe` against the analytical Wishart standard error $\varepsilon / \sqrt{N_{\text{eff}}}$ on correlated bivariate Gaussians with uniform and varying $u_z$, `TrackRecorder` against analytical relativistic Boris gyration and duplicate-ID detection, GPU no-sync/no-allocation verification with the $6 \times 10^7$-cycle device spin kernel while `_n_dirty_gpu` is active, and 2-rank MPI equivalence):

```bash
pytest tests/test_088_particles_diagnostics.py -v
mpiexec --allow-run-as-root --oversubscribe -n 2 python -m pytest tests/test_088_particles_diagnostics.py -v
```

Ballistic velocity bunching of a modulated relativistic electron beam monitored by all five diagnostics (and optional GPU step-time benchmarking with and without all monitors) is demonstrated in `examples/025_particles_phase_space_diagnostics.py`:

```bash
python examples/025_particles_phase_space_diagnostics.py --smoke
python examples/025_particles_phase_space_diagnostics.py --benchmark
```

---

##### Limits & Failure Modes

1. **Histogram binning bias:** Discretizing a continuous phase-space density $f(a_0, a_1)$ onto uniform bins of widths $\Delta a_0, \Delta a_1$ introduces a second-moment discretization bias $\Delta \sigma_m^2 = +\Delta a_m^2 / 12 + O(\Delta a_m^4)$ (Sheppard's correction) and artificially broadens features narrower than a bin width, such as the vertical phase-space caustic formed at a ballistic bunching focus $L_b = \gamma_0^2 / (k_m \alpha_u)$. Use `EmittanceProbe` rather than moments computed from binned `PhaseSpaceMonitor` arrays when accurate RMS beam moments are required. In addition, particles outside `ranges` or `range_eV` are accumulated in `overflow` and `overflow_count` rather than clipped into the boundary bins; always check that `overflow == 0` when expecting the histogram integral to equal the total active species weight.
2. **Half-step energy:** `EnergySpectrumMonitor` (as well as velocity/energy axes in `PhaseSpaceMonitor` and `TrackRecorder`) evaluates kinetic energy directly from the leapfrog half-step proper velocity $\mathbf{u}^{n+1/2}$ at $t_{n+1/2}$ to avoid an extra field gather and pusher call on the diagnostic path. In the presence of a longitudinal electric field $E_z$, the half-step kinetic energy $E_k(t_{n+1/2})$ differs from the integer-step energy $E_k(t_{n+1})$ by $\frac{1}{2} q_s \mathbf{E}(t_{n+1}) \cdot \mathbf{v}^{n+1/2}\Delta t + O(\Delta t^2)$. For exact second-order time-centered energy conservation checks at integer steps $t_n$, use `ParticleSolver.kinetic_energy(synchronised=True)`.
3. **Probe at a slab boundary under MPI:** Because `ParticleSolver._run_diagnostics` executes at the very end of the particle step *after* `_mpi_migrate_particles`, any particle that crosses an internal MPI slab boundary $z_{\text{slab}}$ during step $n$ has already been transferred to its new owning rank before `PlaneCurrentProbe` evaluates $z_{\text{old}} = z^{n+1} - v_z^{n+1/2}\Delta t$. Therefore, a probe placed near or on a slab boundary ($|z_{\text{plane}} - z_{\text{slab}}| \le c\Delta t$) detects crossings on whichever rank owns the particle's post-step coordinate $z^{n+1}$, and all ranks must participate in `_record` and the collective `.result()` reduction. Furthermore, because boundary and `Collector` absorption also occurs before `_run_diagnostics`, particles absorbed during step $n$ are already compacted out of the species arrays; `PlaneCurrentProbe` must be placed in the transmission interior upstream of absorbing planes, whereas current collected on an absorbing wall should be read from `Collector.current_history` or `ParticleSolver.absorbed_charge`.
4. **Memory cost of the ring buffers:** Preallocating device buffers avoids per-step CUDA allocator calls and stream synchronizations, at the cost of fixed device memory proportional to `ring_size` (or `capacity`): `PhaseSpaceMonitor` allocates $8 K B_0 B_1$ bytes for `ring_size = K` and `bins = (B_0, B_1)` (for example, $K = 256$ frames at $512 \times 512$ bins requires $512\text{ MiB}$ of GPU memory), and `TrackRecorder` allocates $48 K N_{\text{ids}}$ bytes for $N_{\text{ids}}$ tracked particles over $K$ frames. When the number of recorded samples exceeds `ring_size`, the ring buffer wraps modulo `ring_size` and silently overwrites the oldest frames, retaining only the most recent `ring_size` snapshots in chronological order.
5. **`TrackRecorder` per-sample search cost:** `TrackRecorder` costs $O(K \cdot N)$ per recorded sample for $K = \text{len}(\text{ids})$ tracked IDs and $N$ active particles: on the GPU path, each of the $N$ particle threads loops over the $K$ target IDs, and the CPU path has a Python loop over `ids` calling `np.flatnonzero(sp_ids == target_id)` for each tracked ID. `TrackRecorder` is therefore intended for a small number of marker particles ($K \ll N$).
6. **Per-step monitor execution overhead:** Running all monitors on every time step (`every=1`) incurs a significant step-time cost from scanning the active particle arrays and executing histogram binning, two-pass central-moment reductions, and marker-ID searches at every step. This overhead is measured by `examples/025_particles_phase_space_diagnostics.py --benchmark` and recorded under `benchmark` in its output JSON (`examples/025_particles_phase_space_diagnostics.json`), together with the GPU name (`gpu_name`) and timing metadata. To reduce this overhead in production runs, users should sample with `every=N` ($N > 1$).

---

##### References

* T. W. Anderson (2003), *An Introduction to Multivariate Statistical Analysis*, 3rd ed., Wiley, Hoboken, NJ.
* C. K. Birdsall and A. B. Langdon (2004), *Plasma Physics via Computer Simulation*, CRC Press, Boca Raton, FL.
* T. F. Chan, G. H. Golub, and R. J. LeVeque (1983), "Algorithms for Computing the Sample Variance: Analysis and Recommendations," *The American Statistician*, 37(3), 242–247, DOI: `10.1080/00031305.1983.10483115`.
* N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, Philadelphia, PA.
* M. Reiser (2008), *Theory and Design of Charged Particle Beams*, 2nd ed., Wiley-VCH, Weinheim.

#### 13. Checkpoint and Restart of Coupled Field and Particle Runs (`wakis.particles.checkpoint`)

Long-running self-consistent electromagnetic particle-in-cell simulations require exact state serialization so that a run of $2N$ steps can be split into $N$ steps, written to disk via `ParticleSolver.save_checkpoint(path)`, and resumed in a new Python process on a freshly constructed `SolverFIT3D` and `ParticleSolver` via `ParticleSolver.load_checkpoint(path)` for the remaining $N$ steps.

##### Complete inter-step state inventory

At the boundary between step $n - 1$ and step $n$, the coupled FIT + particle-in-cell leapfrog integrator is at time $t_n = n\Delta t$:

- Primary electric field edge voltages/fields $\mathbf{E}^n$ and dual electric displacement $\tilde{\mathbf{d}}^n = \mathbf{D}_\varepsilon \mathbf{D}_A \mathbf{E}^n$ are defined at integer time $t_n$.
- Dual magnetic field $\mathbf{H}^{n-1/2}$ is defined at half-integer time $t_{n-1/2}$.
- Particle positions $\mathbf{x}_p^n$ are at $t_n$, and relativistic proper velocities $\mathbf{u}_p^{n-1/2} = \gamma_p^{n-1/2}\mathbf{v}_p^{n-1/2}$ are staggered at $t_{n-1/2}$ (once the step-0 half-step back-push $\mathbf{u}^0 \to \mathbf{u}^{-1/2}$ has executed, indicated by `_initialized_half_step = True` and `sp.u_is_synced = False`).
- Both `solver.J` and `ParticleSolver.J_particles` (plus `ParticleSolver._J_prev` on GPU and `_j_in_solver` on CPU) hold the staggered current density $\mathbf{J}_{\text{particles}}^{n-1/2}$ from step $n - 1$, because `_mid_step_hook` updates `solver.J` by delta ($\mathbf{J}_{\text{solver}} \leftarrow \mathbf{J}_{\text{solver}} - \mathbf{J}_{\text{particles}}^{n-1/2} + \mathbf{J}_{\text{particles}}^{n+1/2}$) so external `CurrentSource` or conductive currents can coexist on the same FIT edges, and under MPI `SolverFIT3D._mpi_one_step` communicates `solver.J` halo planes prior to invoking `_run_mid_step()`.

The module-level tuple `CHECKPOINT_STATE_KEYS` (`CHECKPOINT_STATE_ITEMS`) in `wakis/particles/checkpoint.py` enumerates the 30 inter-step state items saved and restored on every rank:

| Key in `CHECKPOINT_STATE_KEYS` | `.npz` array key(s) | Object attribute(s) | Physical / numerical role |
| :--- | :--- | :--- | :--- |
| `"E"` | `field_E` | `solver.E` | Electric field $\mathbf{E}^n$ [V/m] on primary edges ($3 N_{\text{cells}}$). |
| `"H"` | `field_H` | `solver.H` | Magnetic field $\mathbf{H}^{n-1/2}$ [A/m] on dual faces ($3 N_{\text{cells}}$). |
| `"field_J"` | `field_J` | `solver.J` | Total staggered current density $\mathbf{J}^{n-1/2}$ [A/m$^2$] on primary edges ($3 N_{\text{cells}}$). |
| `"field_J_old"` | `has_field_J_old`, `field_J_old` | `solver.J_old` | Previous-step ohmic conduction current $\sigma\mathbf{E}^{n-1}$ [A/m$^2$] when `solver.use_conductivity=True`. |
| `"solver_step_0"` | `solver_step_0` | `solver.step_0` | First-step solver guard flag (prevents `_set_ghosts_to_0()` and `J_old` reset from re-running after restart). |
| `"cpml_psi"` | `has_cpml_psi`, `cpml_psiHa_*`, `cpml_psiHb_*`, `cpml_psiEa_*`, `cpml_psiEb_*` | `solver.psiHa_*`, `solver.psiHb_*`, `solver.psiEa_*`, `solver.psiEb_*` | Up to 24 convolutional perfectly matched layer (CPML) auxiliary memory arrays across the 6 domain faces. |
| `"J_particles"` | `J_particles` | `ps.J_particles` | Previous step's particle current density $\mathbf{J}_{\text{particles}}^{n-1/2}$ [A/m$^2$] subtracted from `solver.J` on CPU at step $n$. |
| `"j_in_solver"` | `j_in_solver` | `ps._j_in_solver` | Boolean flag indicating whether `solver.J` currently contains $\mathbf{J}_{\text{particles}}^{n-1/2}$ on CPU. |
| `"J_prev"` | `has_J_prev`, `J_prev` | `ps._J_prev` | GPU previous-step particle current buffer $\mathbf{J}_{\text{prev}}^{n-1/2}$ [A/m$^2$] subtracted inside `finalize_j_delta_gpu`. |
| `"q_bg"` | `q_bg` | `solver._particles_q_bg` | Immobile background, cathode-image, and boundary/collector-absorbed node charge $\mathbf{q}_{\text{bg}}$ [C] on primary grid nodes $(N_x, N_y, N_z)$. |
| `"gauss_ref"` | `gauss_q_scale_ref`, `gauss_has_q_scale_ref`, `gauss_init_counts` | `solver._particles_q_scale_ref`, `ps._init_gauss_counts` | Reference node-charge normalisation scale $\max|\mathbf{q}^0|$ [C] and initial species particle counts for `gauss_residual()`. |
| `"species_x"` | `sp_<s>_x` | `sp._x[:n_particles]` | Active macroparticle $x$-coordinates [m]. |
| `"species_y"` | `sp_<s>_y` | `sp._y[:n_particles]` | Active macroparticle $y$-coordinates [m]. |
| `"species_z"` | `sp_<s>_z` | `sp._z[:n_particles]` | Active macroparticle $z$-coordinates [m]. |
| `"species_ux"` | `sp_<s>_ux` | `sp._ux[:n_particles]` | Active macroparticle proper velocities $u_x^{n-1/2} = \gamma v_x$ [m/s]. |
| `"species_uy"` | `sp_<s>_uy` | `sp._uy[:n_particles]` | Active macroparticle proper velocities $u_y^{n-1/2} = \gamma v_y$ [m/s]. |
| `"species_uz"` | `sp_<s>_uz` | `sp._uz[:n_particles]` | Active macroparticle proper velocities $u_z^{n-1/2} = \gamma v_z$ [m/s]. |
| `"species_w"` | `sp_<s>_w` | `sp._w[:n_particles]` | Macroparticle statistical weights $w_p$ [real particles / macroparticle]. |
| `"species_id"` | `sp_<s>_track_ids`, `sp_<s>_id` | `sp.track_ids`, `sp._id[:n_particles]` | Unique `int64` macroparticle identifiers. |
| `"species_n_particles"` | `species_n_particles` | `sp.n_particles` (and `sp._d_n_particles`, `sp._n_launch_bound`) | Active macroparticle count per species on this rank. |
| `"species_next_id"` | `species_next_id` | `sp._next_id` | Monotonic counter for assigning unique IDs to newly injected particles. |
| `"initialized_half_step"` | `initialized_half_step` | `ps._initialized_half_step` | Leapfrog half-step initialization flag (prevents a duplicate $-0.5\Delta t$ back-push and `_particles_q_bg` reset on restart). |
| `"species_u_is_synced"` | `species_u_is_synced` | `sp.u_is_synced` | Per-species momentum synchronization flag (`False` when $\mathbf{u}_p^{n-1/2}$ is half-step staggered relative to $\mathbf{x}_p^n$). |
| `"n_particle_steps"` | `n_particle_steps` | `ps.n_particle_steps` | Integer particle step index $n$, physical time $t_n = n\Delta t$ [s], per-step injector RNG seed index, and cell-sorting schedule counter ($n \bmod \texttt{sort\_every} = 0$). |
| `"solver_nstep"` | `solver_nstep` | `solver.nstep` | Electromagnetic solver step counter `solver.nstep`. |
| `"injector_state"` | `has_injector_state`, `inj_<i>_state_json_u8` | `inj.state_dict()` / `inj.load_state_dict()` | Canonical UTF-8 JSON bytes of each `BeamInjector`'s `state_dict()` (`injected_charge` [C], `injected_energy` [J], `injected_count`, `_charge_accumulator` [real particles], `step_index`, `_next_id`, `emitter_kind`, and `seed`). |
| `"boundary_absorbed"` | `boundary_absorbed_charge`, `boundary_absorbed_energy`, `boundary_absorbed_count` | `ps.boundaries._absorbed_charge`, `_absorbed_energy`, `_absorbed_count` | Cumulative charge [C], kinetic energy [J], and macroparticle count absorbed on each domain boundary face and collector key. |
| `"collector_state"` | `has_collector_state`, `col_<c>_scalars_f64`, `col_<c>_count`, `col_<c>_history` | `col._absorbed_charge`, `col._absorbed_energy`, `col._absorbed_count`, `col.current_history` | Per-collector absorbed charge [C], kinetic energy [J], macroparticle count, and time series $(t_n, \Delta q_n)$ [s, C]. |
| `"energy_work_accum"` | `has_energy_work_accum`, `fw_accum_vec`, `fw_E_prev`, `fw_pending`, `fw_dt` | `ps._fw_accum_vec`, `ps._E_prev_fw`, `ps._fw_pending`, `ps._fw_dt` | Cumulative discrete field-to-particle work vector ($3 N_{\text{cells}}$) and pending step-work state when `ps.track_energy=True`. |
| `"energy_init_snap"` | `has_energy_init_snap`, `energy_has_step0_snap`, `energy_K_particles_0`, `energy_E_init_fw`, `energy_H_prev_init_fw`, `energy_H_curr_init_fw` | `ps._has_step0_field_snap`, `ps._K_particles_0`, `ps._E_init_fw`, `ps._H_prev_init_fw`, `ps._H_curr_init_fw` | Step-0 field and particle kinetic energy reference snapshots ($W_{\text{field}}^0$, $K_{\text{particles}}^0$) for `energy_balance()` closure when `ps.track_energy=True`. |

**Why `SolverFIT3D.save_state` / `load_state` are not used directly.** `SolverFIT3D.save_state` and `load_state` (`wakis/solverFIT3D.py`) write a single HDF5 archive containing only `E`, `H`, and `J`, and under MPI they gather `E`, `H`, and `J` to rank 0 via `mpi_gather_asField` (stripping the 1-cell MPI ghost layers). They omit the 24 CPML convolutional memory arrays (`psiHa_*`, `psiHb_*`, `psiEa_*`, `psiEb_*`), `solver.step_0` (which, if left `True` on a fresh solver after loading a checkpoint at step $n > 0$, triggers `solver._set_ghosts_to_0()` on the first post-restart step and zeroes the upper MPI ghost layer `k = Nz - 1` on interior ranks), `solver.nstep`, and conductive `solver.J_old`. `wakis/particles/checkpoint.py` therefore writes and restores all field, CPML, and solver step flags directly in the per-rank `.npz` archive.

**Why `_H_before_update`, `_H_prev`, and Mur ABC `abc_E_previous` are intra-step scratch rather than inter-step state.** At the start of every `SolverFIT3D.one_step()` call, `SolverFIT3D._capture_mid_step_H()` copies `solver.H.toarray()` ($\mathbf{H}^{n-1/2}$) into `solver._H_before_update` before `_update_H()` advances `solver.H` to $\mathbf{H}^{n+1/2}$. `ParticleSolver._mid_step_hook()` then averages `solver._H_before_update` and `solver.H` to form the time-centred magnetic flux density $\mathbf{B}^n = \frac{1}{2}\mu_0(\mathbf{H}^{n-1/2} + \mathbf{H}^{n+1/2})$. Between completed `one_step()` calls, `_H_before_update` and `_H_prev` are always overwritten from `solver.H` before they are read; on `load_checkpoint`, they are synchronized in-place from the restored `solver.H` buffer just as in `ParticleSolver.attach()`. Likewise, for first-order Mur absorbing boundary conditions (`bc='abc'`), `SolverFIT3D._capture_abc()` (`wakis/boundaries.py`) refills `solver.abc_E_previous` from `solver.E` at the start of every time step prior to `_update_E()`, and `_apply_abc()` consumes that snapshot at the end of the same step; `abc_E_previous` therefore carries no inter-step state across `one_step()` boundaries.

**Injector restart semantics (`BeamInjector.state_dict` / `load_state_dict`).** `BeamInjector` does not store a stateful `BitGenerator`; on each step $n$, transverse profile and thermal velocity draws are seeded deterministically from `np.random.SeedSequence([inj.seed, int(step_index)])`, where `ParticleSolver._mid_step_hook` passes `step_index=self.n_particle_steps` into `inj.inject(t_n, dt, step_index=self.n_particle_steps)` (on non-owning MPI ranks, `inj._plan_step(t_n, dt, step_index=self.n_particle_steps, owning=False)` advances `step_index`, `_charge_accumulator`, and `species._next_id` identically without emitting particles locally). The checkpoint item `"injector_state"` serializes each injector's `state_dict()` (`injected_charge`, `injected_energy`, `injected_count`, `_charge_accumulator`, `step_index`, `_next_id`, `emitter_kind`, and `seed`) as canonical UTF-8 JSON bytes (`inj_<i>_state_json_u8`) and restores it via `inj.load_state_dict()`. Static injector configuration parameters (including `seed`, `emitter_kind`, `rise_shape`, and `velocity_modulation`) are covered by `compute_config_hash(ps)`, and `load_checkpoint` additionally asserts that the saved `seed` and `emitter_kind` in each `inj_<i>_state_json_u8` entry equal the live injector's `seed` and `emitter_kind`.

##### Checkpoint directory format and integrity verification

Calling `ps.save_checkpoint(path)` (or `wakis.particles.save_checkpoint(ps, path)`) requires `ps` to be attached (`ps.attach()` already called; calling `save_checkpoint` on an unattached `ParticleSolver` raises `RuntimeError` rather than calling `attach()` silently). Assuming a shared filesystem across MPI ranks for `path`, `save_checkpoint` writes a directory containing:

1. **One uncompressed token-suffixed NumPy archive per rank (`rank_000000-<token>.npz`, `rank_000001-<token>.npz`, $\dots$)**:
   - Before calling `np.savez`, every collected array is checked to ensure `arr.dtype != object and not arr.dtype.hasobject` (`ValueError` otherwise). Rank 0 generates a per-save token `<token>` and broadcasts it across `solver.comm`. Each rank writes to a temporary file `rank_<rank:06d>-<token>.npz.tmp-<token>`, immediately verifies that the written file can be opened with `np.load(..., allow_pickle=False)` and reads its `.npy` member headers (`np.lib.format.read_magic` / `read_array_header_*`) without materializing array payloads multiple times, and computes its SHA-256 digest. **No `pickle` or object arrays are used anywhere.**
   - Native field and particle array dtypes (`float64`, `float32`, etc.) are preserved without silent casting.
   - Each injector's `state_dict()` dictionary is serialized via canonical UTF-8 JSON (`json.dumps(..., sort_keys=True)`) into a 1D `uint8` byte array (`inj_<i>_state_json_u8`), avoiding Python object pickling while preserving all cumulative injection tallies, `_charge_accumulator`, `step_index`, `_next_id`, `emitter_kind`, and `seed`.
   - On GPU runs (`ps.on_gpu=True`), device arrays are transferred to host memory only inside `save_checkpoint` and restored in-place into the existing device buffers (`cp.copyto(..., casting="no")`) inside `load_checkpoint`.

2. **A JSON manifest (`manifest.json`) written by rank 0**:
   - `"format_version"`: integer schema version (`CHECKPOINT_FORMAT_VERSION = 2`; older format versions raise `ValueError` on load).
   - `"wakis_version"`: package version string (`wakis.__version__`).
   - `"grid_hash"`: 64-character hexadecimal SHA-256 digest (`compute_grid_hash(solver)`) of `(Nx, Ny, Nz, NZ)`, domain bounds `(xmin, xmax, ymin, ymax, zmin, zmax)`, primary node coordinate vectors `x, y, z`, time step `dt`, boundary condition strings `bc_low` and `bc_high`, CPML profile parameters (`activate_cpml`, `n_pml`, `kappa_max`, `alpha_max`, `sigma_factor`, `pml_exp`) and the 24 per-face CPML damping/stretch coefficient arrays (`pml_b_*`, `pml_c_*`, which depend on `sigma_max` and `fmax`), field `dtype`, and material tensors (`ieps`, `imu`, `sigma`, `use_conductivity`, and any solid/STL masks), combined across all MPI ranks via `comm.allgather` when `use_mpi=True`. `grid_hash` and `config_hash` are kept separate so a mismatch error names the specific hash that differed.
   - `"config_hash"`: 64-character hexadecimal SHA-256 digest (`compute_config_hash(ps)`) of `shape`, `pusher`, `deposit_scheme`, `gather`, `filter`, `sort_every`, `capacity_headroom`, `track_energy`, external fields `E_ext` and `B_ext` (constant 3-tuple or callable qualified name plus samples on a fixed 8-point $\times$ 6-time grid), each species' `name`, `charge`, `mass`, `dtype`, and `track_ids`, each injector's parameters (`z0`, `gamma0`, `uz0`, `profile`, `radius`, `x0`, `y0`, `n_macro_per_step`, `rise_time`, `rise_shape`, `direction`, `thermal_u`, `seed`, `emitter_kind`, `current` and `velocity_modulation` callable qualified names plus 8 time samples across $t \in [0, 100\,\Delta t]$, `weight`), and each collector's `name`, `bounds`, `plane`, and evaluated node boolean `mask` when `col.mask` is a callable. Because `compute_config_hash` invokes user-supplied callables (`E_ext`, `B_ext`, injector `current` / `velocity_modulation`, and callable collector `mask`) at every `save_checkpoint` and `load_checkpoint` call, these callables must be cheap to evaluate and free of side effects.
   - `"rank_count"`: positive integer number of MPI ranks $S$.
   - `"species_names"`: ordered list of `Species.name` strings.
   - `"injector_names"`: ordered list of canonical injector identifiers (`"<species>:z0=<z0>:<index>"` or custom `inj.name`).
   - `"collector_names"`: ordered list of `Collector.name` strings.
   - `"state_keys"`: list of keys from `CHECKPOINT_STATE_KEYS`.
   - `"files"`: mapping `"rank_<rank:06d>-<token>.npz": "<sha256_hexdigest>"` for every rank $r \in \{0, \dots, S-1\}$.

3. **Whole-checkpoint atomic commit via `manifest.json` switch and collective MPI exception preservation**:
   - At the start of `save_checkpoint`, rank 0 cleans up any stale `*.tmp-*` files left by previously interrupted saves. Each rank writes `rank_<rank:06d>-<token>.npz.tmp-<token>` and renames it to `rank_<rank:06d>-<token>.npz` via `os.replace` without overwriting any previous checkpoint's rank files (which carry an older token). Rank 0 writes `manifest.json.tmp-<token>` and, only after every rank passes the collective check, atomically switches `manifest.json` last via `os.replace("manifest.json.tmp-<token>", "manifest.json")`. Only after `manifest.json` has been switched and synced across all ranks does rank 0 delete `rank_<rank:06d>-<old_token>.npz` files from earlier checkpoints. Consequently, a crash or I/O error at any point — including after the new rank files are written but before `manifest.json` is switched — leaves the previous checkpoint intact and loadable.
   - Every validation and I/O phase in both `save_checkpoint` and `load_checkpoint` is wrapped in `_checkpoint_collective_check(ps, local_exc)`, which allgathers `(type(exc).__name__, str(exc))` across `solver.comm`. When all failing ranks raise the same exception class (`NotImplementedError`, `ValueError`, `FileNotFoundError`, `OSError`, etc.), that original exception class is re-raised on every rank; when failing ranks raise different exception classes, `RuntimeError` is raised on every rank listing each failing rank's error.

During `load_checkpoint(ps, path)`, `ps.attach()` may run first if `ps` is not yet attached. Verification then proceeds on every rank in strict order before any checkpoint data is copied into solver or particle buffers:
1. Check `_check_supported_solver_features(solver)` (`NotImplementedError` if unsupported auxiliary state is active) and call `ps.attach()` if `not ps._attached`.
2. Verify `manifest.json` exists (`FileNotFoundError` if absent) and parses as a JSON object containing all required keys (`ValueError` if malformed).
3. Verify `manifest["format_version"] == CHECKPOINT_FORMAT_VERSION` (`ValueError` on mismatch, including older format versions) and validate that `manifest["rank_count"]` is a positive integer (`ValueError` on non-integer, boolean, or $< 1$).
4. Verify `int(manifest["rank_count"]) == size` (`NotImplementedError` if the current MPI rank count differs from the saved checkpoint).
5. Verify `manifest["grid_hash"] == compute_grid_hash(solver)` (`ValueError` naming `grid_hash` if grid dimensions, bounds, node coordinates, boundary conditions, CPML parameters or `pml_b_*`/`pml_c_*` coefficient arrays, field `dtype`, materials $\varepsilon/\mu/\sigma$, solid masks, or `dt` differ) and `manifest["config_hash"] == compute_config_hash(ps)` (`ValueError` naming `config_hash` if particle solver settings, `capacity_headroom`, `track_energy`, `E_ext`/`B_ext`, species, injectors, or collectors differ).
6. Verify `species_names`, `injector_names`, and `collector_names` match the target `ParticleSolver` (`ValueError` on mismatch).
7. Locate the rank's active `rank_<rank:06d>-<token>.npz` entry in `manifest["files"]`, verify the file exists on disk (`FileNotFoundError` if missing), recompute its SHA-256 digest, and compare against `manifest["files"][rank_filename]` (`ValueError` on mismatch).
8. Open `rank_<rank:06d>-<token>.npz` with `np.load(..., allow_pickle=False)` and run `_validate_rank_archive(ps, data)` (reading `.npy` member headers via `np.lib.format.read_magic` and `read_array_header_*`) to verify that every required `.npz` key is present with the exact expected shape and native dtype, that the saved `cpml_*` key set equals the active CPML set on `solver`, and that each injector's saved `seed` and `emitter_kind` equal the live injector's (`ValueError` on any mismatch, before any solver array is modified).
9. Copy all validated state arrays in-place via `_copy_into_target` (`np.copyto` / `cp.copyto` with `casting="no"`) and restore each injector via `inj.load_state_dict()`, preserving CPU buffer views (such as `_Wx_buf`, `_Wy_buf`, `_Wz_buf` into `J_particles`) and existing CPU/GPU array pointers for `E`, `H`, `J`, `J_old`, `_particles_q_bg`, `J_particles`, `_J_prev`, `_fw_accum_vec`, and CPML `psi*` arrays.

##### Determinism guarantees per backend

- **CPU serial (`use_gpu=0, use_mpi=False`)**: Restarting from a checkpoint in a new Python process is **bitwise identical** (`np.testing.assert_array_equal` with zero tolerance) to an uninterrupted run of $2N$ steps across all primary and dual fields (`E`, `H`, `J`, `J_particles`), all active CPML memory arrays (`psiHa_*`, `psiHb_*`, `psiEa_*`, `psiEb_*`), background charge `_particles_q_bg`, `gauss_residual()`, boundary/injector/collector histories, `energy_balance()` terms (`W_field`, `K_particles`, `K_injected`, `K_absorbed`, `field_work`, and `residual` when `track_energy=True`), and all species SoA arrays (`x, y, z, ux, uy, uz, w, id`) both in raw memory slot order and sorted by `id`.
- **CPU MPI (`use_gpu=0, use_mpi=True`)**: Restarting with the same MPI rank count $S$ is **bitwise identical on every rank** to an uninterrupted $2N$-step MPI run. Because each rank saves and restores its full local field arrays (including the 1-cell MPI ghost layers $k = 0$ and $k = N_z(r) - 1$), restores `solver.step_0 = False` so `_set_ghosts_to_0()` does not re-run at step $N$, and restores its local slab particles in their exact memory slot order, all subsequent point-to-point halo exchanges, deterministic slice additions in `_mpi_sum_guards()`, and particle migrations execute in the identical floating-point order. (In `pytest`, the MPI restart test runs inside a single `mpiexec` launch where a shared `tmp_path` directory created via `_mpi_tmp_dirs` assumes a single node; a two-phase MPI restart across two separate `mpiexec` invocations is a cloud-suite verification check rather than an in-process `pytest` test.)
- **GPU (`use_gpu=1`)**: **Bitwise equality is not guaranteed on the GPU** because concurrent threads across multiple CUDA warps and thread blocks deposit per-particle current fluxes $\Delta W_{p,e}$ via hardware `atomicAdd(double*, double)` (`deposit_esirkepov_kernel`, `deposit_charge_kernel`, and `boundary_prepare_paths_kernel` in `wakis/particles/gpu_kernels.py`), whose execution order is scheduled by hardware and is non-associative in IEEE-754 `binary64` arithmetic. On the first step after restart from an identical checkpoint state $(\mathbf{E}^N, \mathbf{H}^{N-1/2})$ — comparing the checkpointed run stepped once before restart against a restored solver stepped once after restart, both in-process (`test_gpu_restart`) and in a fresh Python subprocess (`test_gpu_restart_subprocess`) — `gather_and_push_kernel` assigns one thread per particle with no inter-thread atomics so single-step particle positions and velocities match exactly, while the deposited current flux on edge $e$ agrees within Higham's summation error bound [Higham, 2002, Ch. 4, §4.2], $|\widehat{W}_e^{(A)} - \widehat{W}_e^{(B)}| \le 2\,\gamma_{n_e - 1} \sum_{p \in \mathcal{P}_e} |\Delta W_{p,e}|$ (and in current density, $|\widehat{J}_e^{(A)} - \widehat{J}_e^{(B)}| \le 2\,\gamma_{n_e - 1} \sum_{p \in \mathcal{P}_e} |\Delta W_{p,e}| / (\Delta t\,\tilde{A}_e)$), where $\gamma_n = n u / (1 - n u)$ is defined in [Higham, 2002, Ch. 3, §3.1] with $u = 2^{-53}$ and $n_e = |\mathcal{P}_e|$ is the number of particles contributing to edge $e$. In `test_gpu_restart` and `test_gpu_restart_subprocess`, the uniform-sign identity $\sum_{p \in \mathcal{P}_e} |\Delta W_{p,e}| = |\sum_{p \in \mathcal{P}_e} \Delta W_{p,e}|$ holds on edges in the bulk beam subvolume ($\mathbf{u}_p > 0$), and the bound $|\Delta J_e| \le 2\,\gamma_{n_e}\,|J_e^{(A)}| + \text{floor}$ is evaluated per edge $e$ in vectorised form using the per-edge $3\times 3\times 3$ S1 stencil contributor count $n_e$. Over $N_{\text{post}} > 1$ coupled steps, single-step round-off perturbations in $\mathbf{J}$ feed back into $\mathbf{E}$, $\mathbf{H}$, and subsequent particle trajectories, so a single-step summation bound does not strictly bound $N_{\text{post}}$ coupled steps.

Verification commands:
```bash
pytest tests/test_089_particles_checkpoint.py -v
mpiexec --allow-run-as-root --oversubscribe --timeout 300 -n 2 pytest tests/test_089_particles_checkpoint.py -v
```

##### Limits & Failure Modes

- **Shared filesystem assumption and whole-checkpoint atomic write**: `save_checkpoint` and `load_checkpoint` assume `path` resides on a shared filesystem visible to all MPI ranks (rank 0 creates `path` and writes `manifest.json`; every rank $r$ writes and verifies `rank_<rank:06d>-<token>.npz` inside `path`). The MPI test suite's shared `tmp_path` helper (`_mpi_tmp_dirs`) assumes all ranks run on a single node sharing `/tmp`. Because each save uses a fresh `<token>` in the rank filenames and switches `manifest.json` last via `os.replace` before deleting older-token rank files, a crash during rank writes or right before the manifest switch leaves the previous checkpoint intact. A crash between the per-rank rename (`rank_<rank:06d>-<new_token>.npz.tmp-<new_token>` $\to$ `rank_<rank:06d>-<new_token>.npz`) and the `manifest.json` switch leaves the unreferenced new-token `rank_<rank:06d>-<new_token>.npz` rank files on disk alongside the previous checkpoint's rank files until the next successful `save_checkpoint` deletes all `rank_*.npz` files not referenced by the new manifest.
- **No change of MPI rank count ($S_{\text{load}} \ne S_{\text{save}}$)**: Each rank archive `rank_<rank:06d>-<token>.npz` stores the rank-local longitudinal slab $\Omega_r = [z_{\text{own,min}}(r), z_{\text{own,max}}(r))$ together with its local 1-cell MPI ghost planes and rank-local CPML auxiliary arrays. Resuming on a different number of MPI ranks would require global field gathering, ghost-plane reconstruction, CPML face re-slicing, and particle redistribution across new $z$-slab boundaries. This is not supported; `load_checkpoint` raises `NotImplementedError` whenever `int(manifest["rank_count"]) != size` (and raises `ValueError` if `manifest["rank_count"]` is not a valid positive integer).
- **Objects owned by the `emsolve` run loop are not checkpointed**: `save_checkpoint` and `load_checkpoint` operate on `ParticleSolver` and `SolverFIT3D`. Objects passed as arguments into `solver.emsolve(...)` rather than stored on `SolverFIT3D` are **not** serialized in the checkpoint:
  1. External electromagnetic field sources (`sources` list passed to `emsolve` or invoked manually between steps);
  2. Lumped circuit elements and lumped ports (`lumped_elements` / `lumped_ports` in `wakis/lumped.py`, including `LumpedElement` inductor state arrays `J_L`, `J_old`, and `E_n`, as well as recorded history lists `t_rec`, `V_rec`, `I_L_rec`, and `I_s_rec`);
  3. On-the-fly discrete Fourier transform (DFT) field monitors (`monitors`, including their complex spectral accumulator arrays `_acc`).
  Users must re-create these objects when setting up the post-restart run loop, and their internal accumulators/inductor states restart from zero.
- **Limits of callable fingerprinting in `config_hash`**: `compute_config_hash` calls user-supplied callables (`E_ext`, `B_ext`, injector `current(t)` / `velocity_modulation(t)`, and callable collector `mask`) at every `save_checkpoint` and `load_checkpoint` invocation; these callables must therefore be cheap to evaluate and free of side effects (pure functions that do not mutate external state, advance random number generators, or perform I/O). They are fingerprinted without `pickle` by hashing their qualified function name (`__qualname__`) together with evaluations on a fixed sample set ($8\text{ points} \times 6\text{ times}$ for `E_ext`/`B_ext`, 8 times across $[0, 100\,\Delta t]$ for `current(t)` and `velocity_modulation(t)`, and up to an $8\times 8\times 8$ sample grid for `Collector.mask`). If a user modifies a callable or closure while keeping the same qualified name and its output differs only at unsampled times (for example, a delayed pulse active only at $t \gg 100\,\Delta t$) or between the 8 spatial sample points for `E_ext`/`B_ext`, `compute_config_hash` will not detect the change.
- **Unsupported solver auxiliary features refuse with `NotImplementedError`**: Both `save_checkpoint` and `load_checkpoint` inspect `solver` via `_check_supported_solver_features(solver)` and raise `NotImplementedError` if any auxiliary field state on `SolverFIT3D` not serialized by P7a is present or active:
  1. Dispersive electric ADE poles (`solver._dispersive_groups` non-empty);
  2. Dispersive magnetic ADE poles (`solver._dispersive_h_groups` non-empty);
  3. Conformal dispersive subcell network (`solver.dispersive_network is not None`);
  4. Active gain media 4-level atomic population/polarization ADE (`solver._gain_groups` non-empty);
  5. Nonlinear Kerr/Raman media (`solver._nonlinear_groups` non-empty);
  6. Time-varying media (`solver._time_varying_groups`, `solver._time_varying_h_groups`, or `solver._time_varying_installed`);
  7. Active Total-Field / Scattered-Field (TF/SF) plane-wave injection (`solver.injection_done == False` or non-zero `solver.E_trans` / `solver.H_trans`);
  8. Magnetic current density (`solver.M is not None`);
  9. Linearized cold-fluid relativistic beams (`solver._beams` non-empty);
  10. Off-diagonal tensor material operator (`solver.tensor_operator is not None`).
- **No cross-version compatibility guarantee beyond `format_version`**: `load_checkpoint` enforces `manifest["format_version"] == CHECKPOINT_FORMAT_VERSION` and records `wakis_version` in `manifest.json` for provenance, but checkpoints are not guaranteed to be portable across Wakis releases that increment `CHECKPOINT_FORMAT_VERSION` or alter internal operator/buffer conventions.
- **Per-rank checkpoint file size formula in cells and particles**: Let $N_{\text{cells}}(r) = N_x N_y N_z(r)$ denote the number of local grid cells on rank $r$ (including MPI ghost layers when `use_mpi=True`), let $b_{\text{field}} \in \{4, 8\}\text{ B}$ be the byte width of `solver.dtype`, let $n_{\text{pml}}$ be the CPML thickness in cells, let $n_{\text{cpml},\alpha}(r) \in \{0, 1, 2\}$ be the number of active CPML faces along axis $\alpha \in \{x, y, z\}$ present on rank $r$, let $N_{p,s}(r)$ be the number of active macroparticles of species $s$ on rank $r$, and let $N_{\text{hist},c}$ be the number of recorded `(t, dq)` entries in collector $c$. With `np.savez` (uncompressed IEEE-754 binary `.npy` payloads), the byte size $B_{\text{rank}}(r)$ of `rank_<rank:06d>.npz` is:
  $$B_{\text{rank}}(r) \;=\; B_{\text{fields}}(r) \;+\; B_{\text{CPML}}(r) \;+\; B_{\text{particles}}(r) \;+\; B_{\text{collectors}}(r) \;+\; B_{\text{header}}(r),$$
  where:
  1. *Primary/dual fields, background charge, and energy-tracking field buffers*: `field_E`, `field_H`, and `field_J` each occupy $3 N_{\text{cells}}(r) b_{\text{field}}\text{ B}$, `field_J_old` adds $3 N_{\text{cells}}(r) b_{\text{field}}\text{ B}$ when `use_conductivity=True` ($\mathbb{I}_{\sigma} \in \{0, 1\}$), `J_particles` occupies $24 N_{\text{cells}}(r)\text{ B}$, `J_prev` adds $24 N_{\text{cells}}(r)\text{ B}$ when `on_gpu=True` ($\mathbb{I}_{\text{GPU}} \in \{0, 1\}$), `q_bg` occupies $8 N_{\text{cells}}(r)\text{ B}$, and when `track_energy=True` ($\mathbb{I}_{\text{energy}} \in \{0, 1\}$) the 5 `float64` energy buffers (`fw_accum_vec`, `fw_E_prev`, `energy_E_init_fw`, `energy_H_prev_init_fw`, `energy_H_curr_init_fw`, each of length $3 N_{\text{cells}}(r)$) add $120\,\mathbb{I}_{\text{energy}}\,N_{\text{cells}}(r)\text{ B}$:
     $$B_{\text{fields}}(r) \;=\; \Bigl(3\,(3 + \mathbb{I}_{\sigma})\,b_{\text{field}} + 32 + 24\,\mathbb{I}_{\text{GPU}} + 120\,\mathbb{I}_{\text{energy}}\Bigr)\,N_{\text{cells}}(r)\;\text{bytes} \;=\; \bigl(104 + 24\,\mathbb{I}_{\text{GPU}} + 24\,\mathbb{I}_{\sigma} + 120\,\mathbb{I}_{\text{energy}}\bigr)\,N_{\text{cells}}(r)\;\text{bytes}\quad(\text{for }b_{\text{field}}=8).$$
  2. *CPML convolutional memory arrays*: Each active CPML face stores 4 arrays (`psiHa`, `psiHb`, `psiEa`, `psiEb`, $4\,b_{\text{field}}\text{ B}$ per CPML cell):
     $$B_{\text{CPML}}(r) \;=\; 4\,b_{\text{field}}\,\Bigl(n_{\text{cpml},x}(r)\,n_{\text{pml}} N_y N_z(r) \;+\; n_{\text{cpml},y}(r)\,N_x n_{\text{pml}} N_z(r) \;+\; n_{\text{cpml},z}(r)\,N_x N_y n_{\text{pml}}\Bigr)\;\text{bytes}.$$
  3. *Species SoA particle buffers*: Only the active prefix `[:n_particles]` (not the preallocated buffer `_capacity`) is written to disk. Each species $s$ stores 7 floating-point component arrays (`x, y, z, ux, uy, uz, w` of element size $b_{\text{float},s} \in \{4, 8\}\text{ B}$) plus one `int64` `id` array ($8\text{ B}$ when `track_ids=True`, $\mathbb{I}_{\text{id},s} \in \{0, 1\}$):
     $$B_{\text{particles}}(r) \;=\; \sum_{s} N_{p,s}(r)\,\bigl(7\,b_{\text{float},s} + 8\,\mathbb{I}_{\text{id},s}\bigr)\;\text{bytes} \;=\; 64\,\sum_{s} N_{p,s}(r)\;\text{bytes}\quad(\text{for }\texttt{float64},\;\texttt{track\_ids=True}).$$
  4. *Collector histories and per-entry archive headers*: Each collector history array `col_<c>_history` of shape $(N_{\text{hist},c}, 2)$ in `float64` occupies $B_{\text{collectors}}(r) = 16 \sum_c N_{\text{hist},c}\text{ B}$. For an archive with $M_{\text{arrays}}(r) = 21 + \mathbb{I}_{\sigma} + \mathbb{I}_{\text{GPU}} + 9\,\mathbb{I}_{\text{energy}} + 4\,\sum_\alpha n_{\text{cpml},\alpha}(r) + \sum_s (8 + \mathbb{I}_{\text{id},s}) + N_{\text{inj}} + 3\,N_{\text{col}}$ `.npy` entries, each entry $a$ with filename length $L_{\text{name}}(a)$ (including `.npy`) and `.npy` header descriptor length $L_{\text{descr}}(a)$ contributes a 30-byte local ZIP header, a 46-byte central-directory ZIP header, $2\,L_{\text{name}}(a)$ filename bytes, and a 64-byte-aligned `.npy` v1.0 header $H_{\text{npy}}(a) = 64\,\lceil(10 + L_{\text{descr}}(a))/64\rceil\text{ B}$, plus a 22-byte end-of-central-directory record and scalar payload bytes $b_{\text{scalar}}(a)$:
     $$B_{\text{header}}(r) \;=\; 22 \;+\; \sum_{a=1}^{M_{\text{arrays}}(r)} \Bigl(76 + 2\,L_{\text{name}}(a) + 64\,\bigl\lceil(10 + L_{\text{descr}}(a))/64\bigr\rceil + b_{\text{scalar}}(a)\Bigr)\;\text{bytes}.$$
- **GPU determinism caveats**:
  1. *Concurrent `atomicAdd` warp scheduling (no bitwise equality guarantee)*: In `deposit_esirkepov_kernel`, `deposit_charge_kernel`, and `boundary_prepare_paths_kernel` (`wakis/particles/gpu_kernels.py`), multiple CUDA threads deposit per-particle current flux $\Delta W_{p,e}$ [Esirkepov, 2001] or node charge into shared grid edges/nodes via hardware `atomicAdd(double*, double)`. When multiple warps or thread blocks concurrently update the same grid edge $e$, hardware warp scheduling does not guarantee a fixed associative summation order across runs, so bitwise equality is not guaranteed on the GPU. By Higham's summation bound [Higham, 2002, Ch. 4, §4.2, Eq. 4.4] with $\gamma_n = n u / (1 - n u)$ from [Higham, 2002, Ch. 3, §3.1] and $u = 2^{-53}$, two GPU evaluations of a single step's edge-flux sum over the $n_e$ particles $\mathcal{P}_e$ overlapping edge $e$ can differ by up to $2\,\gamma_{n_e - 1} \sum_{p \in \mathcal{P}_e} |\Delta W_{p,e}|$ in edge flux (or $2\,\gamma_{n_e - 1} \sum_{p \in \mathcal{P}_e} |\Delta W_{p,e}| / (\Delta t\,\tilde{A}_e)$ in current density $J_e$). This bound applies to a single step; over $N > 1$ coupled steps, round-off differences in $\mathbf{J}$ couple into $\mathbf{E}$, $\mathbf{H}$, and particle positions/velocities, so a one-step summation bound does not bound $N$ coupled steps (any multi-step growth factor is heuristic).
  2. *Asynchronous GPU stream-compaction launch bound (`_n_launch_bound`)*: On GPU, `compact_species_gpu` updates the device counter `_d_n_particles[0]` without synchronizing the host, leaving `_n_dirty_gpu = True` and keeping the previous upper bound `_n_launch_bound >= _d_n_particles[0]` until a host query (such as `sp.n_particles` in `BeamInjector`) synchronizes `_d_n_particles`. Because `save_checkpoint` reads `_d_n_particles[0]` to write the exact active slice `[:n_particles]` and `load_checkpoint` sets `_n_launch_bound = n_particles` and `_n_dirty_gpu = False`, if a simulation has absorbing boundaries without an injector and `sort_every > 0` triggers `sort_species_by_cell_gpu` while `_n_dirty_gpu` was `True`, the uninterrupted run sorts `_n_launch_bound` slots (with inactive slots `>= _d_n_particles[0]` padded with sentinel key `INT_MAX`) whereas the restarted run sorts `n_particles` slots; the active particle prefix `[:n_particles]` is identical, and any subsequent multi-warp `atomicAdd` differences on the next step remain within the same single-step $\gamma_{n_e - 1} \sum_{p \in \mathcal{P}_e} |\Delta W_{p,e}|$ round-off bound.

References:
- T. Zh. Esirkepov, "Exact charge conservation scheme for Particle-in-Cell simulation with an arbitrary form-factor", *Comput. Phys. Commun.* **135**(2), 144–153 (2001), [doi:10.1016/S0010-4655(00)00228-9](https://doi.org/10.1016/S0010-4655(00)00228-9).
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, Philadelphia (2002), Ch. 3 (§3.1) and Ch. 4 (§4.2), [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027).

#### 14. Relativistic beam self-fields in a PEC pipe (V5) and numerical Cherenkov instability

This section documents the analytical and discrete properties of relativistic space-charge self-fields in a conducting pipe (verification benchmark V5) and the numerical Cherenkov resonance of the Yee/FIT leapfrog solver, validated in `tests/test_084_particles_selffield_cherenkov.py` and `examples/021_particles_numerical_cherenkov.py`.

---

##### 1. Steady self-fields of a $z$-invariant relativistic beam in a PEC pipe (V5)

###### Continuum derivation: $c\mathbf{B}_\perp = \beta_0 \hat{\mathbf{z}} \times \mathbf{E}_\perp$ and $1/\gamma_0^2$ force cancellation

Consider an infinitely long, $z$-invariant, cold, mono-energetic charged-particle beam with charge density $\rho(x, y)$ propagating at constant velocity $\mathbf{v}_0 = v_0 \hat{\mathbf{z}} = \beta_0 c \hat{\mathbf{z}}$ ($\gamma_0 = (1 - \beta_0^2)^{-1/2}$) inside a perfectly conducting (PEC) pipe of arbitrary uniform cross-section $\Omega_\perp$ with boundary $\partial\Omega_\perp$. Because $\partial_t = 0$ and $\partial_z = 0$ in the steady state, the current density is purely longitudinal, $\mathbf{J}(x, y) = \rho(x, y) v_0 \hat{\mathbf{z}}$.

Introducing the electrostatic scalar potential $\phi(x, y)$ ($\mathbf{E}_\perp = -\nabla_\perp \phi$, $E_z = 0$) and the longitudinal magnetostatic vector potential $A_z(x, y)\hat{\mathbf{z}}$ ($\mathbf{B}_\perp = \nabla_\perp \times (A_z \hat{\mathbf{z}}) = \nabla_\perp A_z \times \hat{\mathbf{z}}$, $B_z = 0$), Gauss's law and Ampère's law reduce to two scalar Poisson equations on $\Omega_\perp$:

```math
-\nabla_\perp^2 \phi = \frac{\rho(x, y)}{\varepsilon_0}, \qquad -\nabla_\perp^2 A_z = \mu_0 J_z(x, y) = \mu_0 \beta_0 c \rho(x, y) = \frac{\beta_0}{c}\frac{\rho(x, y)}{\varepsilon_0}.
```

On the PEC pipe wall $\partial\Omega_\perp$, the tangential electric field $E_z = 0$ and tangential component $\mathbf{E}_\perp \cdot \hat{\boldsymbol{\tau}} = -\partial_\tau \phi = 0$ enforce the homogeneous Dirichlet condition $\phi|_{\partial\Omega_\perp} = 0$, while the vanishing normal magnetic flux density $\mathbf{B}_\perp \cdot \hat{\mathbf{n}} = (\nabla_\perp A_z \times \hat{\mathbf{z}})\cdot\hat{\mathbf{n}} = \partial_\tau A_z = 0$ enforces $A_z|_{\partial\Omega_\perp} = 0$. Because $\phi$ and $(c/\beta_0) A_z$ satisfy the identical 2D Poisson equation with the identical homogeneous Dirichlet boundary condition on $\partial\Omega_\perp$, uniqueness of the Dirichlet problem guarantees:

```math
A_z(x, y) = \frac{\beta_0}{c}\,\phi(x, y) \qquad \forall (x, y) \in \Omega_\perp,
```

independently of the pipe cross-section shape $\Omega_\perp$ or the transverse beam profile $\rho(x, y)$. Differentiating yields the exact pointwise relation between the transverse electric and magnetic self-fields:

```math
c\mathbf{B}_\perp = c\,\nabla_\perp A_z \times \hat{\mathbf{z}} = \beta_0\,\nabla_\perp \phi \times \hat{\mathbf{z}} = \beta_0\,\hat{\mathbf{z}} \times \mathbf{E}_\perp,
```

or in cylindrical coordinates $(r, \theta, z)$, $c B_\theta = \beta_0 E_r$ and $c B_r = -\beta_0 E_\theta$.

A co-moving beam particle with velocity $\mathbf{v}_0 = \beta_0 c \hat{\mathbf{z}}$ therefore experiences a magnetic pinch force $q(\mathbf{v}_0 \times \mathbf{B}_\perp) = q(\beta_0 c \hat{\mathbf{z}}) \times \left(\frac{\beta_0}{c}\hat{\mathbf{z}} \times \mathbf{E}_\perp\right) = -\beta_0^2 q \mathbf{E}_\perp$ that opposes the electrostatic space-charge repulsion $q\mathbf{E}_\perp$. The net transverse Lorentz force is suppressed by $1/\gamma_0^2$:

```math
\mathbf{F}_\perp = q\left(\mathbf{E}_\perp + \mathbf{v}_0 \times \mathbf{B}_\perp\right) = q\mathbf{E}_\perp\left(1 - \beta_0^2\right) = \frac{q\mathbf{E}_\perp}{\gamma_0^2}.
```

###### Near-axis radial electric field and square-pipe wall corrections

For an axisymmetric round beam of radius $a$ and uniform charge density $\rho(r) = \rho_0 \Theta(a - r)$ centred at $(x, y) = (0, 0)$ inside any pipe cross-section, the potential inside the beam ($r < a$) decomposes into the free-space parabolic particular solution $\phi_p(r) = -\frac{\rho_0 r^2}{4\varepsilon_0}$ and a homogeneous wall-image potential $\phi_{\text{wall}}(r, \theta)$ satisfying Laplace's equation $\nabla_\perp^2 \phi_{\text{wall}} = 0$ throughout the pipe interior:

```math
\phi(r, \theta) = -\frac{\rho_0 r^2}{4\varepsilon_0} + \phi_{\text{wall}}(r, \theta) \quad (r < a).
```

In a square PEC pipe $\Omega_\perp = [-L/2, L/2]^2$, both the pipe boundary and the centred round beam are invariant under the dihedral group $D_4$ (fourfold rotations $\theta \to \theta + \pi/2$ and reflections $\theta \to -\theta$). Expanding the regular harmonic function $\phi_{\text{wall}}(r, \theta) = \sum_{m=0}^\infty r^m (a_m \cos m\theta + b_m \sin m\theta)$ about the origin, reflection symmetry eliminates all $\sin(m\theta)$ terms and fourfold rotational invariance requires $m \equiv 0 \pmod 4$:

```math
\phi_{\text{wall}}(r, \theta) = C_0 - C_4 \frac{\rho_0 a^2}{2\varepsilon_0} \left(\frac{r}{L/2}\right)^4 \cos(4\theta) - C_8 \frac{\rho_0 a^2}{2\varepsilon_0} \left(\frac{r}{L/2}\right)^8 \cos(8\theta) + \mathcal{O}\!\left(\left(\frac{r}{L/2}\right)^{12}\right),
```

where the dimensionless multipole coefficients $C_{4k}$ follow from the converged 2D method-of-images lattice sum over alternating image line charges $q_{m,n} = (-1)^{m+n}\pi a^2 \rho_0$ at $z_{m,n} = (m + i n)L = 2(m + i n)(L/2)$ for $(m, n) \in \mathbb{Z}^2 \setminus \{(0, 0)\}$:

```math
C_4 = -\frac{1}{64} \sum_{(m, n) \in \mathbb{Z}^2 \setminus \{(0, 0)\}} (-1)^{m+n} \frac{m^4 - 6 m^2 n^2 + n^4}{(m^2 + n^2)^4} \approx 0.073857 \quad (4 C_4 \approx 0.295426).
```

Differentiating with respect to $r$ gives the radial electric field inside the beam ($r < a$):

```math
E_r(r, \theta) = -\frac{\partial \phi}{\partial r} = \frac{\rho_0 r}{2\varepsilon_0}\left[1 + 4 C_4 \left(\frac{a}{L/2}\right)^2\left(\frac{r}{L/2}\right)^2 \cos(4\theta) + \mathcal{O}\!\left(\left(\frac{a}{L/2}\right)^2\left(\frac{r}{L/2}\right)^6\right)\right].
```

The leading square-pipe wall correction to $E_r$ is therefore the octupolar ($m = 4$) term of order **$\mathcal{O}(r^3)$** (scaling as $r^3 / (L/2)^4$). Because the wall correction vanishes as $\mathcal{O}(r^3)$ near the axis, the exact continuum near-axis slope $\left.\partial_r E_r\right|_{r \to 0} = \frac{\rho_0}{2\varepsilon_0}$ is independent of the pipe width $L$.

In the $z$-invariant V5 setup ($\partial_z = 0$) with purely longitudinal particle motion ($\mathbf{J}_\perp = \mathbf{0}$), the transverse electric field $\mathbf{E}_\perp$ decouples from $(E_z, \mathbf{H}_\perp)$ in Maxwell's curl equations and remains at its 2D 5-point discrete FIT Poisson initial value $\mathbf{E}_\perp(0) = -\mathbf{G}_\perp \boldsymbol{\phi}$. Because the 5-point discrete Laplacian $-\Delta_\perp^{(5)}$ is exact on the quadratic particular potential $\phi_p(x, y) = -\frac{\rho_0(x^2 + y^2)}{4\varepsilon_0}$, check V5(b) serves as an identity check of the discrete Poisson initialiser combined with `deposit_charge`:
- **Innermost cell ($r_0 = \Delta x / 2$):** The 5-point discrete mean-value property $(\Delta_\perp^{(5)}\phi_{\text{hom}})_{0,0} = 0$ combined with $D_4$ symmetry ($\phi_{\text{hom}}(\pm\Delta x, 0) = \phi_{\text{hom}}(0, \pm\Delta x)$) gives $\phi_{\text{hom}}(\Delta x, 0) = \phi_{\text{hom}}(0, 0)$ identically, so $E_r(r_0)/r_0 = \frac{\rho_0}{2\varepsilon_0}$ to machine round-off.
- **Fixed-$r$ least-squares slope shift ($r \le r_{\text{fit}} = a/2$) and $m = 4$ edge-charge multipole moment:** On a Cartesian grid of spacing $\Delta x$, the staircased, area-fraction-weighted disk edge at $r \approx a$ carries a grid-dependent $\mathcal{O}(\Delta x / a)$ octupolar ($m = 4$) charge moment $M_{4,\text{edge}}$ in the deposited nodal charge $\mathbf{q}_{\text{nodes}}$. For each dual cell $C_{i,j} = [x_i - \Delta x/2, x_i + \Delta x/2] \times [y_j - \Delta x/2, y_j + \Delta x/2]$ outside a uniform square core $\mathcal{C}_K = [-X_K, X_K]^2$ ($X_K = (K + \frac{1}{2})\Delta x$, where $q_{i,j} = q_{\text{core}} = \rho_0 \Delta x^2 \Delta z$), using the exact identity $\frac{\cos(4\theta)}{r^4} = -\frac{1}{3}\frac{\partial^2}{\partial x\,\partial y}\!\left(\frac{x y}{(x^2 + y^2)^2}\right)$ with corner antiderivative $F(x, y) = -\frac{x y}{3(x^2 + y^2)^2}$ gives the cell-averaged weight $w_{4;i,j} = \langle\cos(4\theta)/r^4\rangle_{C_{i,j}}$ and the core-independent edge moment:

```math
M_{4,\text{edge}} = \sum_{(i, j) \notin \mathcal{C}_K} q_{i,j}\,w_{4;i,j} - \frac{q_{\text{core}}}{3\Delta x^2 X_K^2},
```

where $\frac{q_{\text{core}}}{3\Delta x^2 X_K^2} = \iint_{B(0, a) \setminus [-X_K, X_K]^2} \frac{q_{\text{core}}}{\Delta x^2}\frac{\cos(4\theta)}{r^4}\,\mathrm{d}x\,\mathrm{d}y$ subtracts the exact geometric moment of the uniform annulus between the square core $\mathcal{C}_K$ and the circular boundary $r = a$ (note that the sign of $M_{4,\text{edge}}$ oscillates with the fractional part of $a/\Delta x$, a Gauss-circle-type lattice effect). By the 2D interior multipole expansion of $-\frac{q'}{2\pi\varepsilon_0\Delta z}\ln|\mathbf{r} - \mathbf{r}'|$ for $r < r'$, this edge moment generates the interior harmonic potential $\phi_{\text{edge}}^{(4)}(r, \theta) = +\frac{M_{4,\text{edge}}}{8\pi\varepsilon_0\Delta z} r^4 \cos(4\theta)$ and radial field $E_{r,\text{edge}}^{(4)}(r, \theta) = -\frac{M_{4,\text{edge}}}{2\pi\varepsilon_0\Delta z} r^3 \cos(4\theta)$, which has the **same $r^3\cos(4\theta)$ interior-field form** as the $m = 4$ wall-image field. Least-squares fitting $E_r(r_m, 0)$ against $r_m$ on $r_m \le r_{\text{fit}} = a/2$ across three resolutions $N \in \{16, 32, 64\}$ multiplies both $r^3$ terms by the identical discrete least-squares factor $\langle r^2\rangle_{\text{fit}} = \frac{\sum_{r_m \le r_{\text{fit}}} r_m^4}{\sum_{r_m \le r_{\text{fit}}} r_m^2} = \frac{3}{5} r_{\text{fit}}^2 + \mathcal{O}(\Delta x^2)$:

```math
\delta_{\text{pred}} = \delta_{\text{wall}} + \delta_{\text{edge}} = \left[\frac{4 C_4 a^2}{(L/2)^4} - \frac{M_{4,\text{edge}}}{\pi \rho_0 \Delta z}\right]\langle r^2\rangle_{\text{fit}}.
```

- **Leading-order $\mathcal{O}(\Delta x^2)$ residual prediction, uncomputed remainders, and convergence checks:** On the 5-point discrete Laplacian stencil, the continuum degree-4 harmonic polynomial $x^4 - 6x^2y^2 + y^4$ satisfies $\Delta_\perp^{(5)}(x^4 - 6x^2y^2 + y^4) = 4\Delta x^2 \neq 0$; the unique degree-4 $D_4$-symmetric discrete harmonic polynomial inside the uniform core is $P_4^{(h)}(x, y) = (x^4 - 6x^2y^2 + y^4) - \Delta x^2(x^2 + y^2)$, whose primal-edge difference along $+x$ ($y = 0$) at $r_m = (m + \frac{1}{2})\Delta x$ is $4 r_m(r_m^2 - \frac{\Delta x^2}{4})$ rather than $4 r_m^3$. Using the continuum $r^3$ interior-field form in $\delta_{\text{pred}}$ therefore leaves the leading-order $\mathcal{O}(\Delta x^2)$ 5-point stencil prediction for the residual $\text{res}_N = \delta_{\text{meas},N} - \delta_{\text{pred},N}$:

```math
\delta_{\text{stencil}}^{(2)} = -\frac{\Delta x^2}{4\langle r^2\rangle_{\text{fit}}}\,\delta_{\text{pred}} = -\left[\frac{C_4 a^2}{(L/2)^4} - \frac{M_{4,\text{edge}}}{4\pi\rho_0\Delta z}\right]\Delta x^2
```

(whereas the grid-independent $m = 8$ wall-image term $8 C_8 (a/(L/2))^2 \langle r^6\rangle_{\text{fit}} / (L/2)^6$ is two orders of magnitude smaller on $N \in \{16, 32, 64\}$). Here $\delta_{\text{stencil}}^{(2)}$ is the leading-order $\mathcal{O}(\Delta x^2)$ term of $\text{res}_N$ (not a bound with no free parameters): there are three uncomputed $\mathcal{O}(\Delta x^2)$ remainder terms—(i) the 2D lattice Green's function versus the continuum wall-image coefficient $C_4$, (ii) nodal point charges in the discrete Poisson solve versus the dual-cell average kernel $w_4$, and (iii) the $\mathcal{O}(\Delta x^2/r^6)$ cell-averaging remainder—which together shift $\text{res}_N / \delta_{\text{stencil},N}^{(2)}$ by about $-15\%$ (giving $\text{res}_N / \delta_{\text{stencil},N}^{(2)} \approx 0.836, 0.887, 0.848$ at $N = 16, 32, 64$). Accordingly, `tests/test_084_particles_selffield_cherenkov.py` tests the residual as a prediction via: (a) $\operatorname{sign}(\text{res}_N) = \operatorname{sign}(\delta_{\text{stencil},N}^{(2)})$ at each $N$; (b) the heuristic "leading term dominates" check $0.5 \le \text{res}_N / \delta_{\text{stencil},N}^{(2)} \le 1.5$ at each $N$; (c) the falsifiable $\mathcal{O}(\Delta x^2)$ ratio-constancy statement $|\text{ratio}_N - \text{ratio}_{2N}| \le \Delta x_N / a$ for $N = 16 \to 32$ and $32 \to 64$ (confirming that $\text{res}_N / \delta_{\text{stencil},N}^{(2)}$ is constant up to $\mathcal{O}(\Delta x/a)$); and (d) second-order convergence within the **heuristic** order band $[2 - \Delta x_{16}/a,\, 2 + \Delta x_{16}/a]$ (where the $\mathcal{O}(\Delta x/a)$ variation of $M_{4,\text{edge}}$ and the uncomputed $\mathcal{O}(\Delta x^2)$ remainders shift the log-ratio order by $\approx 0.17 c$ for an unknown $\mathcal{O}(1)$ coefficient $c$), alongside a **model ablation** check omitting $M_{4,\text{edge}} \to 0$ from the test's own prediction.

###### Discrete equivalence on FIT: uniform versus graded grids

In the Finite Integration Technique (FIT), for $z$-invariant fields ($\partial_z = 0$):
- The scalar potential $\phi_{i,j}$ resides on primal nodes $(x_i, y_j)$, with primal electric edge voltages $e_{x;i+1/2,j} = \Delta x_i E_{x;i+1/2,j} = -(\phi_{i+1,j} - \phi_{i,j})$ and $e_{y;i,j+1/2} = \Delta y_j E_{y;i,j+1/2} = -(\phi_{i,j+1} - \phi_{i,j})$.
- The longitudinal vector potential $A_{z;i,j}$ resides on primal $z$-edges passing through the **same** transverse node coordinates $(x_i, y_j)$, with primal magnetic fluxes $b_{x;i,j+1/2} = \Delta y_j \Delta z B_{x;i,j+1/2} = \Delta z (A_{z;i,j+1} - A_{z;i,j})$ and $b_{y;i+1/2,j} = \Delta x_i \Delta z B_{y;i+1/2,j} = -\Delta z (A_{z;i+1,j} - A_{z;i,j})$.

Discrete Gauss's law on dual volumes ($\widetilde{\mathbf{S}}\mathbf{M}_\varepsilon \mathbf{E} = \mathbf{q}_{\text{nodes}}$) and the $z$-component of discrete magnetostatic Ampère's law on dual $z$-faces ($\widetilde{\mathbf{C}}\mathbf{M}_\mu^{-1}\mathbf{B} = \mathbf{I}_z$) at interior node $(i, j)$ take the form:

```math
-\left[\tilde{L}_{y,j}\frac{\phi_{i+1,j}-\phi_{i,j}}{\Delta x_i} - \tilde{L}_{y,j}\frac{\phi_{i,j}-\phi_{i-1,j}}{\Delta x_{i-1}} + \tilde{L}_{x,i}\frac{\phi_{i,j+1}-\phi_{i,j}}{\Delta y_j} - \tilde{L}_{x,i}\frac{\phi_{i,j}-\phi_{i,j-1}}{\Delta y_{j-1}}\right] = \frac{q_{i,j}}{\varepsilon_0 \Delta z},
```

```math
-\left[\tilde{L}_{y,j}\frac{A_{z;i+1,j}-A_{z;i,j}}{\Delta x_i} - \tilde{L}_{y,j}\frac{A_{z;i,j}-A_{z;i-1,j}}{\Delta x_{i-1}} + \tilde{L}_{x,i}\frac{A_{z;i,j+1}-A_{z;i,j}}{\Delta y_j} - \tilde{L}_{x,i}\frac{A_{z;i,j}-A_{z;i,j-1}}{\Delta y_{j-1}}\right] = \mu_0 I_{z;i,j}.
```

On a **uniform** transverse grid ($\Delta x_i = \tilde{L}_{x,i} = \Delta x$, $\Delta y_j = \tilde{L}_{y,j} = \Delta y$), both equations share the identical 5-point discrete Laplacian $-\Delta_\perp^{(5)}$. Moreover, for particles streaming purely along $z$ ($\Delta x_p = \Delta y_p = 0$), Esirkepov current deposition assigns longitudinal current flux using the exact same transverse B-spline nodal weights $S^{(p)}_x(\xi_p) S^{(p)}_y(\eta_p)$ as nodal charge deposition (`deposit_charge`), so $I_{z;i,j} = v_0 q_{i,j}/\Delta z$ when the $z$-column is translation-invariant. With PEC Dirichlet conditions $\phi = A_z = 0$ on the boundary nodes, $A_{z;i,j} = (\beta_0/c)\phi_{i,j}$ and $c B_{y;i+1/2,j} = \beta_0 E_{x;i+1/2,j}$, $c B_{x;i,j+1/2} = -\beta_0 E_{y;i,j+1/2}$ hold **discretely** on the staggered FIT edges. Initialising both $\mathbf{E}_\perp(0) = -\mathbf{G}_\perp \boldsymbol{\phi}$ and $\mathbf{H}_\perp(0)$ from the discrete $A_z = (\beta_0/c)\phi$ ($H_x = -\frac{\beta_0}{\mu_0 c}E_y$, $H_y = +\frac{\beta_0}{\mu_0 c}E_x$) starts the solver directly in the discrete magnetostatic steady state without exciting transverse TM cavity modes, so $\mathbf{E}_\perp$, $\mathbf{H}_\perp$, and $c B_\theta / E_r = \beta_0$ remain stationary at floating-point round-off over the run. In check V5(c), the radial Lorentz force $F_{\text{edge}}$ on outer-interior beam particles is verified both against the absolute prediction $\frac{q\,\rho_{0,\text{disc}}\langle r\rangle}{2\varepsilon_0\gamma_0^2}$ within the 2nd-order finite-cell smoothing bound $\frac{1}{2}(\Delta x/a)^2$ (because a fractional error $\delta_B$ in $B_\theta$ shifts $F_r = q(E_r - v_0 B_\theta)$ by $-\frac{\beta_0^2}{1 - \beta_0^2}\delta_B$, this absolute check has a detection threshold of about $0.4\%$ $B$ error at $\beta_0 = 0.9$ and about $2.5\%$ at $\beta_0 = 0.5$) and in ratio between $\beta_0 = 0.5$ and $\beta_0 = 0.9$ (which cancels the $\beta_0$-independent spatial discretisation error to round-off and serves as the sharp $B$ check).

On **graded** (non-uniform) grids, this discrete cancellation is broken by two mechanisms:
1. *Staggered primal-versus-dual interpolation mismatch*: While $E_{x;i+1/2,j}$ and $B_{y;i+1/2,j}$ share the same cell index $(i, j)$, $E_x$ is a primal edge average along $[x_i, x_{i+1}]$ at node $y_j$, whereas $H_y = (\mathbf{M}_\mu^{-1}\mathbf{b})_y$ is scaled by the dual edge length $\tilde{L}_{y,j} = (\Delta y_{j-1} + \Delta y_j)/2$ and staggered dual area. In `gather_fields`, `gather="galerkin"` interpolates $E_x$ and $B_y$ with complementary spline orders $(p-1, p, p)$ versus $(p, p-1, p-1)$ in logical coordinates $(\xi, \eta, \zeta)$; when $\Delta x_i \neq \Delta x_{i+1}$ or $\Delta y_{j-1} \neq \Delta y_j$, the logical midpoint does not coincide with the physical dual-edge centre, introducing an $\mathcal{O}(\Delta x_{i+1} - \Delta x_i)$ discrepancy between $c\mathbf{B}_\perp(\mathbf{x}_p)$ and $\beta_0\hat{\mathbf{z}}\times\mathbf{E}_\perp(\mathbf{x}_p)$.
2. *Logical-coordinate spline assignment*: Because `GridMap.to_logical` maps particle coordinates cell-by-cell to logical indices $(\xi, \eta, \zeta)$ where B-splines are unit-partitioned in index space rather than physical volume, a physically uniform charge density $\rho_0$ deposits nodal charges $q_{i,j}$ proportional to primal cell widths $(\Delta x_{i-1} + \Delta x_i)/2$ only to first order when cell widths vary, and longitudinal grading ($\Delta z_k \neq \Delta z_{k+1}$) causes the logical step $\Delta\zeta = v_0 \Delta t / \Delta z_k$ to vary as particles cross cell interfaces.

---

##### 2. Numerical Cherenkov instability and binomial current filtering

###### 3D FIT/Yee discrete dispersion relation and minimum phase velocity $v_{\min}$

In vacuum on a uniform Cartesian grid with spacings $(\Delta x, \Delta y, \Delta z)$ and leapfrog time step $\Delta t$, plane-wave eigenmodes $\propto \exp(i(k_x x + k_y y + k_z z - \omega_d t))$ of the FIT/Yee update equations obey the discrete dispersion relation [Yee, 1966; Taflove & Hagness, 2005, Ch. 4]:

```math
\left(\frac{2}{c\Delta t}\sin\frac{\omega_d \Delta t}{2}\right)^2 = \left(\frac{2}{\Delta x}\sin\frac{k_x \Delta x}{2}\right)^2 + \left(\frac{2}{\Delta y}\sin\frac{k_y \Delta y}{2}\right)^2 + \left(\frac{2}{\Delta z}\sin\frac{k_z \Delta z}{2}\right)^2.
```

On a uniform cubic grid $\Delta x = \Delta y = \Delta z = \Delta$ with 1D Courant ratio $\sigma \equiv c\Delta t / \Delta \le 1/\sqrt{3}$, this simplifies to:

```math
\sin^2\!\left(\frac{\omega_d \Delta t}{2}\right) = \sigma^2 \left(\sin^2\frac{k_x\Delta}{2} + \sin^2\frac{k_y\Delta}{2} + \sin^2\frac{k_z\Delta}{2}\right).
```

For on-axis propagation ($k_x = k_y = 0$, $k_z \in (0, \pi/\Delta]$), the discrete frequency is:

```math
\omega_d(0, 0, k_z) = \frac{2}{\Delta t}\arcsin\!\left(\sigma \sin\frac{k_z\Delta}{2}\right).
```

Because $\sigma \le 1/\sqrt{3} < 1$, the function $u \mapsto \arcsin(\sigma \sin u) / u$ is strictly decreasing on $u = k_z\Delta / 2 \in (0, \pi/2]$. Consequently, the on-axis discrete phase velocity $v_p(k_z) = \omega_d(0, 0, k_z) / k_z$ decreases monotonically from $c$ at $k_z \to 0$ to its global minimum $v_{\min}$ at the longitudinal Nyquist wavenumber $k_z = \pi/\Delta$ ($u = \pi/2$):

```math
v_{\min} = \frac{\omega_d(0, 0, \pi/\Delta)}{\pi/\Delta} = \frac{2}{c\Delta t}\arcsin\!\left(\frac{c\Delta t}{\Delta}\right)\frac{\Delta}{\pi}\,c = \frac{2}{\pi\sigma}\arcsin(\sigma)\,c.
```

At 90% of the 3D Courant limit ($\Delta t = 0.9\,\Delta / (\sqrt{3}\,c)$, $\sigma = 0.9/\sqrt{3} \approx 0.5196$), this yields $v_{\min}/c = \frac{2}{\pi\sigma}\arcsin(\sigma) \approx 0.6694$.

###### Resonance condition, fundamental ($m = 0$) sub-$v_{\min}$ cutoff, and aliased beam harmonics ($m = \pm 1$)

A relativistic beam streaming along $+z$ at velocity $v_0 = \beta_0 c$ on a discrete longitudinal grid of spacing $\Delta$ drives the grid Fourier mode $k_z \in [-\pi/\Delta, \pi/\Delta]$ at the spatial-harmonic frequencies [Godfrey, 1974; Birdsall & Langdon, 1991, Ch. 8]:

```math
\omega_m(k_z) = \left(k_z + \frac{2\pi m}{\Delta}\right) v_0 = \left(k_z + \frac{2\pi m}{\Delta}\right) \beta_0 c, \qquad m \in \mathbb{Z}.
```

A numerical Cherenkov resonance on harmonic $m$ occurs wherever $|\omega_m(k_z)|$ matches the discrete grid electromagnetic dispersion relation:

```math
\omega_d(k_x, k_y, k_z) = \left|k_z + \frac{2\pi m}{\Delta}\right| v_0.
```

**Proposition (Oblique modes and fundamental $m = 0$ sub-$v_{\min}$ cutoff).**
1. *At any fixed $k_z \in (0, \pi/\Delta]$, nonzero transverse wavenumbers $\mathbf{k}_\perp = (k_x, k_y) \neq \mathbf{0}$ strictly increase $\omega_d(k_x, k_y, k_z)$.*
   *Proof:* Let $S_\perp^2(k_x, k_y) \equiv \sin^2(k_x\Delta/2) + \sin^2(k_y\Delta/2) \ge 0$ and $S_z^2(k_z) \equiv \sin^2(k_z\Delta/2) > 0$. For any $\mathbf{k}$ in the Brillouin zone $[-\pi/\Delta, \pi/\Delta]^3$, $\sigma^2(S_\perp^2 + S_z^2) \le 3\sigma^2 \le 1$. Since $\arcsin$ is strictly increasing on $[0, 1]$ and $\sqrt{S_\perp^2 + S_z^2} > |S_z|$ whenever $S_\perp^2 > 0$,
   ```math
   \omega_d(k_x, k_y, k_z) = \frac{2}{\Delta t}\arcsin\!\left(\sigma\sqrt{S_\perp^2 + S_z^2}\right) \ge \frac{2}{\Delta t}\arcsin\!\left(\sigma |S_z|\right) = \omega_d(0, 0, k_z),
   ```
   with strict inequality whenever $\sin^2(k_x\Delta/2) + \sin^2(k_y\Delta/2) > 0$. $\square$

2. *For the fundamental ($m = 0$) beam harmonic $\omega_0(k_z) = k_z v_0$, a beam with $\beta_0 > v_{\min}/c$ (< 1) intersects the on-axis dispersion branch at a unique resonant wavenumber $k_{\text{res}} \in (0, \pi/\Delta)$, whereas a beam with $\beta_0 < v_{\min}/c$ has no $m = 0$ resonance in the Brillouin zone.*
   *Proof:* On axis ($S_\perp = 0$), the continuous function $g(k_z) \equiv \omega_d(0, 0, k_z)/k_z$ decreases strictly from $\lim_{k_z\to 0^+} g(k_z) = c$ to $g(\pi/\Delta) = v_{\min}$. By the intermediate value theorem, for any $v_0 = \beta_0 c \in (v_{\min}, c)$, there exists a unique $k_{\text{res}} \in (0, \pi/\Delta)$ such that $g(k_{\text{res}}) = v_0$, determined by the transcendental equation in $u_{\text{res}} \equiv k_{\text{res}}\Delta \in (0, \pi)$:
   ```math
   \sin\!\left(\frac{1}{2}\beta_0 \sigma u_{\text{res}}\right) = \sigma \sin\!\left(\frac{1}{2}u_{\text{res}}\right).
   ```
   Conversely, if $\beta_0 < v_{\min}/c$, then for $m = 0$ and every $0 < |k_z| \le \pi/\Delta$,
   ```math
   \frac{\omega_d(k_x, k_y, k_z)}{|k_z|} \ge \frac{\omega_d(0, 0, k_z)}{|k_z|} \ge v_{\min} > \beta_0 c = v_0,
   ```
   so $\omega_d(\mathbf{k}) > |k_z| v_0$ and no $m = 0$ Cherenkov resonance exists. $\square$

In a rectangular PEC pipe of transverse width $L_x = L_y = N_\perp \Delta$, $k_\perp = 0$ is not a PEC-pipe waveguide mode; the lowest waveguide branch is $(1, 1)$ with $S_{\perp,11}^2 = 2\sin^2(\pi/(2N_\perp))$, shifting the $m = 0$ resonant dimensionless wavenumber to the root of $\sin(\frac{1}{2}\beta_0\sigma u) = \sigma\sqrt{S_{\perp,11}^2 + \sin^2(\frac{1}{2}u)}$ (at $\beta_0 = 0.86$, $\sigma = 0.9/\sqrt{3}$, and $N_\perp = 16$: $u_{\text{res},0}^{\text{1D}} \approx 2.0789\text{ rad}$ and $u_{\text{res},0}^{\text{3D}} \approx 2.1575\text{ rad}$, resolved on $N_z \ge 64$ where the FFT bin spacing $\Delta u = 2\pi/N_z \le 0.0982\text{ rad}$ separates the 1D and 3D predictions).

###### Aliased beam harmonics ($m = \pm 1$)

On the positive half-Brillouin zone $u \equiv k_z\Delta \in (0, \pi]$, the first spatial-alias branches ($m = \pm 1$) have frequencies $\omega_{+1}(u) = (2\pi + u)\beta_0 c/\Delta$ (forward alias) and $\omega_{-1}(u) = (u - 2\pi)\beta_0 c/\Delta < 0$ (backward alias coupling to $-\omega_d$, or equivalently $|\omega_{-1}(u)| = (2\pi - u)\beta_0 c/\Delta$ for the conjugate mode at $-k_z$). Their intersections with $\omega_d(\mathbf{k}_\perp, u/\Delta)$ satisfy:

```math
\sin\!\left(\frac{1}{2}\beta_0 \sigma (2\pi \pm u)\right) = \sigma\sqrt{S_\perp^2 + \sin^2\!\left(\frac{1}{2}u\right)}, \qquad u \in (0, \pi].
```

At the Nyquist boundary $u = \pi$, the folded $m = -1$ branch $|\omega_{-1}(\pi)| = \pi\beta_0 c/\Delta$ meets the fundamental $m = 0$ branch $\omega_0(\pi) = \pi\beta_0 c/\Delta$:
- **Super-$v_{\min}$ beam ($\beta_0 = 0.86 > v_{\min}/c$):** On the on-axis ($k_\perp = 0$) and $(1, 1)$ waveguide ($k_\perp = k_{\perp,11}$) branches at $u = \pi$, $|\omega_{-1}(\pi)| = \omega_0(\pi) = \pi\beta_0 c/\Delta > \omega_d(k_{\perp,11}, \pi/\Delta)$ ($\pi\beta_0\sigma \approx 1.403\text{ rad}$ versus $\omega_d(k_{\perp,11}, \pi/\Delta)\Delta t \approx 1.102\text{ rad}$). Because $|\omega_{-1}(u)| = (2\pi - u)\beta_0 c/\Delta$ decreases monotonically with $u$ while $\omega_d(k_{\perp,11}, u/\Delta)$ increases monotonically with $u$, $|\omega_{-1}(u)| \ge \pi\beta_0 c/\Delta > \omega_d(k_{\perp,11}, u/\Delta)$ for all $u \in [0, \pi]$, and $\omega_{+1}(u) = (2\pi + u)\beta_0 c/\Delta > |\omega_{-1}(u)|$. Thus on the $(1, 1)$ branch neither $m = -1$ nor $m = +1$ has a root in $u \in (0, \pi]$. Across the full 3D Brillouin zone, however, the global maximum $\omega_{d,\max}\Delta t = 2\arcsin(\sqrt{3}\sigma) \approx 2.240\text{ rad}$ exceeds $\pi\beta_0\sigma \approx 1.403\text{ rad}$, so higher-$k_\perp$ oblique branches can resonate with the $m = -1$ alias (in our benchmark, the smooth $\cos(\pi x/L_x)\cos(\pi y/L_y)$ transverse profile excites only the $(1, 1)$ waveguide mode).
- **Sub-$v_{\min}$ control beam ($\beta_0 = 0.50 < v_{\min}/c$):** On the $(1, 1)$ waveguide branch, for $m = +1$, $\omega_{+1}(u)\Delta t = (2\pi + u)\beta_0\sigma \ge 2\pi(0.50)\sigma \approx 1.632\text{ rad} > \omega_d(k_{\perp,11}, \pi/\Delta)\Delta t \approx 1.102\text{ rad}$, so $m = +1$ has no root on the $(1, 1)$ branch in $u \in (0, \pi]$ (whereas high-$k_\perp$ oblique branches can resonate because the 3D maximum $2\arcsin(\sqrt{3}\sigma) \approx 2.240\text{ rad}$ exceeds $2\pi\beta_0\sigma \approx 1.632\text{ rad}$). For $m = -1$ on the $(1, 1)$ branch, $|\omega_{-1}(u)|$ decreases from $2\pi\beta_0 c/\Delta > \omega_d(k_{\perp,11}, 0)$ at $u = 0$ to $\pi\beta_0 c/\Delta < \omega_d(0, 0, \pi/\Delta) < \omega_d(k_{\perp,11}, \pi/\Delta)$ at $u = \pi$, and therefore crosses $\omega_d(k_{\perp,11}, u/\Delta)$ at a unique resonant wavenumber $u_{\text{res}, m=-1} \in (0, \pi)$. At $\beta_0 = 0.50$, $\sigma = 0.9/\sqrt{3}$, and $N_\perp = 16$, solving $\sin(\frac{1}{2}\beta_0\sigma(2\pi - u)) = \sigma\sqrt{S_\perp^2 + \sin^2(u/2)}$ yields $u_{\text{res}, m=-1}^{\text{1D}} \approx 2.3953\text{ rad}$ ($u/\pi \approx 0.7624$) on axis and $u_{\text{res}, m=-1}^{\text{3D}} \approx 2.3697\text{ rad}$ ($u/\pi \approx 0.7543$) on the $(1, 1)$ waveguide branch. Under CIC ($p = 1$) charge assignment and force interpolation, the two-way spatial-alias power weight at $k_m\Delta = u + 2\pi m$ is $\operatorname{sinc}^4((u + 2\pi m)/2) = \left[\frac{\sin((u + 2\pi m)/2)}{(u + 2\pi m)/2}\right]^4 \approx 0.0503$ at $u_{\text{res}, m=-1}^{\text{3D}}$.

###### Co-moving two-window radiation diagnostic, frozen neutralizing background $\mathbf{q}_{\text{bg}}$, and resonant versus off-resonance response

Unlike the V5 space-charge benchmark, the numerical Cherenkov runs start from $\mathbf{E}(0) = \mathbf{0}$ and $\mathbf{H}(0) = \mathbf{0}$ without a Poisson solve. At `ParticleSolver.attach()`, `_record_initial_gauss_state` therefore records a frozen immobile neutralizing background charge $\mathbf{q}_{\text{bg}} = \widetilde{\mathbf{S}}\mathbf{M}_\varepsilon\mathbf{E}(0) - \mathbf{q}_{\text{nodes}}(0) = -\mathbf{q}_{\text{nodes}}(0)$ on the grid. As the beam streams through the periodic domain, the total electric field decomposes into:
1. the stationary co-moving self-field of the streaming beam ($\propto \exp(-i k_z v_0 t)$ in the lab frame),
2. the static lab-frame field of the frozen background $\mathbf{q}_{\text{bg}}$ ($\omega = 0$ in the lab frame), and
3. radiated waveguide modes ($\propto \exp(-i\omega_d(\mathbf{k}_\perp, k_z)t)$).

To separate radiated Cherenkov waves from the stationary co-moving self-field of the beam, the longitudinal Fourier mode $\hat{E}_x(k_z, t)$ is transformed to the $m = 0$ co-moving frame $\tilde{E}_x(k_z, t) = \exp(+i k_z v_0 t)\hat{E}_x(k_z, t)$ (in which the co-moving beam self-field is time-independent and cancels identically between the two equal-length half-windows $[0, T/2]$ and $[T/2, T]$, while the frozen $\mathbf{q}_{\text{bg}}$ contribution oscillates at $\exp(+i k_z v_0 t)$ and is suppressed by $\mathcal{O}(1/(k_z v_0 T/2))$, bounded by $4/(k_z v_0 T/2)$). In this frame, a mode with detuning $\Delta\omega(k_z) = \omega_d(\mathbf{k}_\perp, k_z) - k_z v_0$ driven by a rigid shot-noise source $s(k_z)$ obeys:

```math
\frac{\mathrm{d}a}{\mathrm{d}t} = i\Delta\omega\,a + s \implies a(t) = s\,\frac{e^{i\Delta\omega t} - 1}{i\Delta\omega}.
```

Taking the difference $\Delta\tilde{E}_x(k_z) = \langle a(t)\rangle_{[T/2, T]} - \langle a(t)\rangle_{[0, T/2]}$ of the means over the second and first halves of a run of duration $T$ cancels any steady co-moving component and yields:

```math
\Delta a(k_z) = s\,\frac{\left(e^{i\Delta\omega T/2} - 1\right)^2}{(i\Delta\omega)^2 (T/2)} \approx \begin{cases} \dfrac{1}{2} s T, & |\Delta\omega| T \ll 1 \text{ (on resonance)}, \\[8pt] \mathcal{O}\!\left(\dfrac{|s|}{\Delta\omega^2 T}\right), \quad |\Delta a| \le \dfrac{8|s|}{\Delta\omega^2 T}, & |\Delta\omega| T \gg 1 \text{ (off resonance)}. \end{cases}
```

The per-mode power ratio between a resonant mode and an off-resonance mode therefore scales as $\sim \Delta\omega^4 T^4 / 256$, where on a finite periodic domain $L_z = N_z\Delta$ the nearest discrete FFT bin $k_{\text{bin}} = 2\pi n / L_z$ has small nonzero detuning and the stochastic shot-noise source amplitude $|s(k_z)|$ varies between independent runs (note that on the $(1, 1)$ branch for $\beta_0 = 0.50$, $\Delta\omega(u) > 0$ is not monotone across the upper Brillouin zone: $\Delta\omega\cdot\Delta t$ is $\approx 0.360$ at $u_{\text{med}} = \pi/2$, reaches $\approx 0.404$ near $u_{\text{res}}$, and decreases to $\approx 0.277$ at $u = \pi$). Accordingly, `tests/test_084_particles_selffield_cherenkov.py` asserts a heuristic off-resonance threshold on the control's $|\Delta\tilde{E}_x(k_{\text{res}})|^2 / \operatorname{median}_{k_z > 0}|\Delta\tilde{E}_x(k_z)|^2$ (combining $(\Delta\omega(u_{\text{med}})/\Delta\omega(u_{\text{res}}))^4$ with the exponential shot-noise quantile $-\ln(10^{-3})/\ln 2$) together with the radiated energy ordering $E_{\text{rad}}(\beta_0 = 0.86) > E_{\text{rad}}(\beta_0 = 0.50)$.

###### Transfer function of the 1-2-1 binomial filter at $k_{\text{bin}}$

A single three-point binomial smoothing pass along $z$ with stencil weights $(\frac{1}{4}, \frac{1}{2}, \frac{1}{4})$ (`alpha = 0.25`) acts on a discrete Fourier mode $\exp(i k_z m \Delta)$ as multiplication by the uncompensated transfer function [Birdsall & Langdon, 1991, App. C]:

```math
T_{\text{uncomp}}(k_z\Delta) = \frac{1}{2} + \frac{1}{2}\cos(k_z\Delta) = \cos^2\!\left(\frac{k_z\Delta}{2}\right) = 1 - \sin^2\!\left(\frac{k_z\Delta}{2}\right).
```

To reduce long-wavelength passband attenuation ($k_z\Delta \ll 1$, where $T_{\text{uncomp}}(k_z\Delta) = 1 - \frac{1}{4}(k_z\Delta)^2 + \mathcal{O}((k_z\Delta)^4)$), `ParticleSolver(..., filter="binomial")` applies a second sharpening pass with $\alpha_2 = -1/6$, whose symbol is $1 - 4\alpha_2\sin^2(k_z\Delta/2) = 1 + \frac{2}{3}\sin^2(k_z\Delta/2)$. The resulting two-pass **compensated** 1-2-1 binomial filter transfer function is:

```math
T_{\text{comp}}(k_z\Delta) = \cos^2\!\left(\frac{k_z\Delta}{2}\right)\left(1 + \frac{2}{3}\sin^2\frac{k_z\Delta}{2}\right) = 1 - \frac{1}{3}\sin^2\frac{k_z\Delta}{2} - \frac{2}{3}\sin^4\frac{k_z\Delta}{2}.
```

At the Nyquist limit $k_z\Delta = \pi$, both filters vanish identically ($T_{\text{uncomp}}(\pi) = T_{\text{comp}}(\pi) = 0$). Because `apply_binomial_filter_3d` is linear and translation-invariant in periodic $z$ and applies the 1D filter along all three axes $(x, y, z)$, at the measured resonant FFT bin $k_{\text{bin}}$ of the $(1, 1)$ transverse waveguide mode ($k_x = k_y = \pi/(N_\perp\Delta)$) the radiated spectral power $|\Delta\tilde{E}_x(k_{\text{bin}})|^2$ is multiplied by the 3D power transfer factor:

```math
\frac{|\Delta\tilde{E}_{x,\text{filt}}(k_{\text{bin}})|^2}{|\Delta\tilde{E}_{x,\text{unfilt}}(k_{\text{bin}})|^2} = \left|T_{\text{comp}}(k_{\text{bin}}\Delta)\right|^2 \, T_\perp^4, \qquad T_\perp \equiv T_{\text{comp}}\!\left(\frac{\pi}{N_\perp}\right),
```

Because the transverse beam profile $\cos(\pi x / L_x)\cos(\pi y / L_y) = \sin(\pi i / N_\perp)\sin(\pi j / N_\perp)$ vanishes on the PEC wall nodes $i, j \in \{0, N_\perp\}$, it is an exact eigenvector of the Dirichlet-truncated 1D stencil in `_filter_1d_axis` with eigenvalue $T_\perp = T_{\text{comp}}(\pi / N_\perp)$ along each transverse axis; there is therefore no PEC wall boundary correction, and the equality holds up to floating-point round-off plus the small self-consistent particle trajectory nonlinearity $\mathcal{O}(\omega_{p,\perp}^2 T^2)$ (tested in `tests/test_084_particles_selffield_cherenkov.py` with the stated factor-of-10 margin $10\,\omega_{p,\perp}^2 T^2 + 10^{-12}$).

The diagnostic values for both the V5 self-field benchmark and the numerical Cherenkov test (including the solver mutation and model-ablation failure checks) are printed at run time by:
- `pytest -v -s tests/test_084_particles_selffield_cherenkov.py`
- `python examples/021_particles_numerical_cherenkov.py --smoke`

---

##### Limits & Failure Modes

- **Quiet start versus random start**:
  - In equilibrium self-field benchmarks such as V5, random Monte-Carlo particle loading with $N_{\text{ppc}}$ macroparticles per cell introduces uncorrelated Poisson density fluctuations $\delta\rho/\rho_0 \sim N_{\text{ppc}}^{-1/2}$. These fluctuations excite broadband cavity oscillations and short-wavelength Cherenkov modes whose amplitude ($\sim \mathcal{O}(N_{\text{ppc}}^{-1/2})$) overwhelms percent- and sub-percent-level checks of $c B_\theta / E_r = \beta_0$, $\mathcal{O}(\Delta x^2)$ near-axis slope convergence, and $1/\gamma_0^2$ force cancellation unless $N_{\text{ppc}} \gtrsim 10^6$. V5 therefore requires a deterministic **quiet start** (regular sub-cell lattice or low-discrepancy sequence) so that interior cells have zero initial density variance ($\delta\rho = 0$).
  - Conversely, the numerical Cherenkov benchmark in `examples/021_particles_numerical_cherenkov.py` relies on high-wavenumber current harmonics $\hat{J}_z(k_z)$ near $k_{\text{res}} \sim 2/\Delta z$ to seed the resonance. A longitudinally uniform quiet start sets $\hat{J}_z(k_z) = 0$ at all $k_z > 0$ (except multiples of the lattice wavenumber $2\pi / \Delta z_p$), suppressing the initial seed until round-off grows; a **random start** in $z$ is therefore required when testing shot-noise-driven Cherenkov radiation.
- **Uniform grid only**:
  - Both the exact discrete FIT identity $A_{z;i,j} = (\beta_0/c)\phi_{i,j} \implies c\mathbf{B}_\perp = \beta_0\hat{\mathbf{z}}\times\mathbf{E}_\perp$ and the analytical plane-wave dispersion relation $\omega_d(\mathbf{k})$ assume a **uniform** Cartesian grid ($\Delta x_i = \Delta x$, $\Delta y_j = \Delta y$, $\Delta z_k = \Delta z$). On graded meshes, the staggered dual-to-primal metric ratios $\tilde{L}/\Delta$, logical-coordinate B-spline deposition (`GridMap.to_logical`), and spatially varying local Nyquist cutoffs $\pi/\Delta z_k$ break the exact discrete self-field cancellation at $\mathcal{O}(\Delta x_{i+1} - \Delta x_i)$ and broaden the Cherenkov resonance across a band of wavenumbers.
- **Effect of the binomial filter on the physical beam spectrum**:
  - `apply_binomial_filter_3d` is a linear spatial low-pass filter applied to all three deposited current components $(W_x, W_y, W_z)$ along all three axes. While the compensation pass ($\alpha_2 = -1/6$) reduces the leading $\mathcal{O}((k\Delta)^2)$ long-wavelength attenuation of the uncompensated 1-2-1 stencil by a factor of three ($1 - T_{\text{comp}}(k\Delta) = \frac{1}{12}(k\Delta)^2 + \frac{5}{144}(k\Delta)^4 + \mathcal{O}((k\Delta)^6)$, versus $1 - T_{\text{uncomp}}(k\Delta) = \frac{1}{4}(k\Delta)^2 + \mathcal{O}((k\Delta)^4)$), any physical beam bunch structure, microbunching, or sharp transverse beam edge with significant spectral content at $k\Delta \gtrsim 1$ is still attenuated by $T_{\text{comp}}(k_x\Delta x) T_{\text{comp}}(k_y\Delta y) T_{\text{comp}}(k_z\Delta z)$. Resolving physical beam features with $\ge 20$ cells per wavelength keeps $k_{\text{phys}}\Delta \le \pi/10$, where $1 - T_{\text{comp}}(\pi/10) < 9\times 10^{-3}$.
- **Co-moving two-window diagnostic is blind to aliased ($m \neq 0$) branches**:
  - The co-moving two-window diagnostic $\tilde{E}_x(k_z, t) = \exp(+i k_z v_0 t)\hat{E}_x(k_z, t)$ demodulates at the fundamental ($m = 0$) beam frequency $\omega_0(k_z) = k_z v_0$ and is therefore blind to $m \neq 0$ spatial-alias branches by construction [Godfrey, 1974]. A grid mode driven by an $m \neq 0$ spatial alias at $\omega_m(k_z) = (k_z + 2\pi m/\Delta)v_0$ retains the rapid relative phase factor $\exp(i\,2\pi m v_0 t / \Delta)$ in the $m = 0$ co-moving frame and averages out over each half-window $[0, T/2]$ and $[T/2, T]$. For the $\beta_0 = 0.50 < v_{\min}/c$ control beam, although the $m = 0$ branch is strictly non-resonant, the $m = -1$ backward alias resonates at $u_{\text{res}, m=-1}^{\text{3D}} \approx 2.3697\text{ rad}$ with CIC alias power weight $\operatorname{sinc}^4((u_{\text{res}, m=-1}^{\text{3D}} - 2\pi)/2) \approx 0.0503$; when the same control run is demodulated at $\omega_{-1}(k_z) = (k_z - 2\pi/\Delta)v_0$, this $m = -1$ resonance measurably radiates at the predicted bin (reported at run time by `pytest -v -s tests/test_084_particles_selffield_cherenkov.py` and `python examples/021_particles_numerical_cherenkov.py --smoke`).
- **Oblique Cherenkov in 3D covered only through the $k_z$ argument**:
  - The fundamental ($m = 0$) resonance condition $\omega_d(k_x, k_y, k_z) = k_z v_0$ is parametrized here by the longitudinal wavenumber $k_z$ for a fixed transverse waveguide mode $\mathbf{k}_\perp = (k_x, k_y)$. As proved above, oblique propagation ($S_\perp^2 = \sin^2(k_x\Delta/2) + \sin^2(k_y\Delta/2) > 0$) raises $\omega_d(\mathbf{k})$ at a given $k_z$, which guarantees that no $m = 0$ oblique resonance can occur when $\beta_0 < v_{\min}/c$ and shifts the $m = 0$ resonant longitudinal wavenumber $k_{\text{res}}(k_\perp)$ of higher transverse modes toward the Nyquist boundary $k_z = \pi/\Delta$. However, in a 3D beam with sharp transverse edges or uncorrelated 3D particle noise, multiple oblique waveguide branches $(m_\perp, n_\perp)$ with $S_{\perp,m_\perp n_\perp}^2 \le (\sin^2(\beta_0\sigma\pi/2)/\sigma^2 - 1)$ can resonate simultaneously at distinct longitudinal wavenumbers $k_{\text{res}}(k_{\perp,m_\perp n_\perp}) > k_{\text{res}}(0)$ and undergo additional transverse filter attenuation $|T_{\text{comp}}(k_x\Delta) T_{\text{comp}}(k_y\Delta)|^2$; full 3D $(k_x, k_y, k_z)$ directional Cherenkov cones and Godfrey's finite-grid plasma instability growth rates at high beam density are outside the scope of this single-$k_z$ cold-beam analysis.

##### References

- B. B. Godfrey, "Numerical Cherenkov instabilities in electromagnetic particle codes", *J. Comput. Phys.* **15**(4), 504–521 (1974), [doi:10.1016/0021-9991(74)90076-X](https://doi.org/10.1016/0021-9991(74)90076-X).
- K. S. Yee, "Numerical solution of initial boundary value problems involving Maxwell's equations in isotropic media", *IEEE Trans. Antennas Propag.* **14**(3), 302–307 (1966), [doi:10.1109/TAP.1966.1138693](https://doi.org/10.1109/TAP.1966.1138693).
- T. Weiland, "A discretization method for the solution of Maxwell's equations for six-component fields", *Electronics and Communication (AEÜ)* **31**, 116–120 (1977).
- A. Taflove and S. C. Hagness, *Computational Electrodynamics: The Finite-Difference Time-Domain Method*, 3rd ed., Artech House (2005), Ch. 4.
- C. K. Birdsall and A. B. Langdon, *Plasma Physics via Computer Simulation*, Taylor & Francis / IOP Publishing, Bristol (1991), ISBN 978-0-7503-0117-6.

#### 15. Beam injection and discrete FIT energy balance (`wakis.particles`)

This section documents the planar relativistic `BeamInjector` model (emitter plane classification, rank-independent deterministic sampling, rise-time envelopes, and proper-velocity modulation) and derives the exact discrete electromagnetic energy identity and total particle-field energy closure implemented in `ParticleSolver.field_work()` and `ParticleSolver.energy_balance()`.

##### 1. Injector protocol (`InjectorProtocol`) and planar `BeamInjector` model

All particle injectors and surface emitters attached via `ParticleSolver(..., injectors=[...])` satisfy the runtime-checkable `InjectorProtocol` defined in `wakis/particles/boundaries.py`:

- `species: Species`: target particle species receiving emitted macroparticles;
- `z0: float`: longitudinal emission plane $z = z_0$ [m];
- `emitter_kind: Optional[str]`: `"pec_wall"` or `"interior_sheet"` once bound (`None` before `_bind(solver)` runs);
- `_bind(solver) -> None`: validates the emission plane against the `SolverFIT3D` grid and boundary conditions and sets `emitter_kind`;
- `inject(t, dt, step_index=None, *, owning=True) -> int`: emits macroparticles on the rank owning $z_0$ (`owning=True`) or advances deterministic step/ID counters without appending particles on non-owning MPI ranks (`owning=False`);
- `injected_charge: float`, `injected_energy: float`: cumulative emitted charge [C] and kinetic energy [J];
- `state_dict() -> dict`, `load_state_dict(state) -> None`: checkpoint/restart serialization of cumulative counters, step index, and accumulators.

Both `ParticleSolver._mid_step_hook()` (CPU) and `ParticleSolver._mid_step_hook_gpu()` (GPU) execute every injector in `self.injectors` through this protocol without per-class branches: binding via `inj._bind(s)` when `inj.emitter_kind is None`, invoking `inj.inject(t_n, dt, step_index=self.n_particle_steps)` on the rank that owns `inj.z0` and `inj.inject(t_n, dt, step_index=self.n_particle_steps, owning=False)` on non-owning MPI ranks, depositing birth nodal counter-charge into `solver._particles_q_bg`, and applying `_backpush_injected_slice()` to shift the newly injected slice by $-\Delta t / 2$ to the leapfrog velocity level $t_{n-1/2}$.

`BeamInjector` emits charged macroparticles of a target `Species` (charge $q$, rest mass $m$) across a transverse plane $z = z_0$ into the computational domain during each coupled time step $[t_n, t_n + \Delta t]$ (`wakis/particles/boundaries.py`).

###### 1.1 Emitter plane validation and `emitter_kind`

When `ParticleSolver.attach()` (or the first coupled step for a late injector appended after `attach()`) binds an injector to a `SolverFIT3D` instance via `BeamInjector._bind(solver)` (which is **collective under MPI** across `solver.comm` and wrapped in `ParticleSolver._collective_check()`):

1. **Physical domain, boundary condition, and direction checks**: Let $[z_{\min}^{\text{phys}}, z_{\max}^{\text{phys}}]$ denote the global physical $z$-extent of the grid, and let $\zeta_0 \in [0, N_z^{\text{phys}}]$ be the logical $z$-coordinate of $z_0$ obtained via piecewise-linear interpolation on the primal node array. `_bind(solver)` validates that:
   - $z_0 \in [z_{\min}^{\text{phys}}, z_{\max}^{\text{phys}}]$;
   - the global longitudinal boundary conditions are known on all ranks: under MPI (`use_mpi=True`), internal slab faces overwrite `solver.bc_low[2]` / `solver.bc_high[2]` with `"mpi"`, so `_bind(solver)` collectively broadcasts the global low-$z$ and high-$z$ boundary types from ranks `0` and `size - 1` via `solver.comm.bcast` (caching `solver._global_bc_z`, never inspecting `solver.logger`) before any rank-local check and raises `ValueError` if either global $z$ boundary type is unknown or unresolved;
   - neither longitudinal boundary is `"abc"` (first-order absorbing boundary conditions are rejected with `ValueError`);
   - $z_0$ does not lie within an active low-$z$ ($\zeta_0 \le n_{\text{pml}}$) or high-$z$ ($\zeta_0 \ge N_z^{\text{phys}} - n_{\text{pml}}$) convolutional perfectly matched layer (`bc="cpml"`);
   - when $z_0$ lies on a domain boundary face, `direction` points into the computational domain ($z_0 = z_{\min}^{\text{phys}}$ requires $\text{direction} = +1$; $z_0 = z_{\max}^{\text{phys}}$ requires $\text{direction} = -1$, so a `pec_wall` at $z_{\max}^{\text{phys}}$ must emit with $\text{direction} = -1$), raising `ValueError` otherwise;
   - the transverse emitter footprint satisfies the boundary-dependent transverse extent rules on $[x_{\min}^{\text{phys}}, x_{\max}^{\text{phys}}] \times [y_{\min}^{\text{phys}}, y_{\max}^{\text{phys}}]$ (computed from the grid's physical node extents `grid.x` and `grid.y`): on a periodic $x$ or $y$ axis (`bc_low == "periodic"` and `bc_high == "periodic"`, period $L_x = x_{\max}^{\text{phys}} - x_{\min}^{\text{phys}}$ or $L_y = y_{\max}^{\text{phys}} - y_{\min}^{\text{phys}}$), there are no domain edges (particle coordinates wrap periodically across cell indices during field gather and charge/current deposition and are wrapped into $[\min, \max)$ at the end of each coupled step by `ParticleBoundaries.apply_periodic_wrap`), so `_bind(solver)` requires that the footprint fits within one period—$2R \le L_{\text{axis}}$ for `"uniform"` and `"lattice"`, and $2R \le L_x$ with unconstrained $y_0$ for `"sheet"` and `"sheet_lattice"`; on a non-periodic $x$ or $y$ axis, the footprint must lie within $[x_{\min}^{\text{phys}}, x_{\max}^{\text{phys}}]$ / $[y_{\min}^{\text{phys}}, y_{\max}^{\text{phys}}]$ and outside any transverse convolutional perfectly matched layer (`bc="cpml"`, excluding the $n_{\text{pml}}$ absorbing cells $[x_{\min}^{\text{phys}}, x_{n_{\text{pml}}}]$ and $[x_{N_x^{\text{phys}} - n_{\text{pml}}}, x_{\max}^{\text{phys}}]$ and analogously on $y$, using the same `solver.n_pml` source as the longitudinal check). On non-periodic, non-CPML faces (such as PEC walls), disk/lattice and sheet-$x$ endpoints may touch the boundary (measure-zero boundary set under continuous uniform/stratified sampling, and strict interior midpoint nodes for `"lattice"` and `"sheet_lattice"`), whereas for `"sheet"` and `"sheet_lattice"` on a non-periodic $y$ axis, $y_{\min}^{\text{phys}} < y_0 < y_{\max}^{\text{phys}}$ is required strictly because every particle has $y_k = y_0$ (measure 1) and the wall crossing check in `ParticleBoundaries.prepare_step_paths` is strict ($c_1 < c_{\min}$ / $c_1 > c_{\max}$); for `"gaussian"`, no transverse bound is enforced because the 2D Gaussian has unbounded support, though Gaussian tails beyond $[x_{\min}^{\text{phys}}, x_{\max}^{\text{phys}}] \times [y_{\min}^{\text{phys}}, y_{\max}^{\text{phys}}]$ can leave a non-periodic domain;
   - no grid cell under the emitter footprint at $z_0$—the disk of radius $R = \text{radius}$ for `"uniform"` and `"lattice"`, the Gaussian $3\sigma$ disk $R = 3\,\text{radius}$ for `"gaussian"`, or the 1D strip $[x_0 - R, x_0 + R] \times \{y_0\}$ ($|dx_{\text{close}}| \le R$ and $|dy_{\text{close}}| \le 0$) for `"sheet"` and `"sheet_lattice"`—overlaps an embedded PEC solid cell (`use_stl`, `use_conductors`, or `solid_mask`): embedded solid cathodes are unsupported and rejected with `ValueError`.
2. **Emitter classification (`self.emitter_kind`)**: To preserve discrete Gauss's law $\tilde{\mathbf{S}}\tilde{\mathbf{d}}^n = \mathbf{q}_{\text{nodes}}^n + \mathbf{q}_{\text{bg}}^n$ when a charge $\Delta q_{\text{inj}}$ is introduced at $z_0$, `ParticleSolver` subtracts the equal-and-opposite charge $-\Delta q_{\text{inj}}$ from the immobile background array `solver._particles_q_bg` at the injection stencil nodes. `_bind(solver)` classifies the physical meaning of this opposite charge into two cases:
   - `"pec_wall"`: $z_0$ coincides with the lower ($z_0 = z_{\min}^{\text{phys}}$, $\zeta_0 = 0$, $\text{direction} = +1$) or upper ($z_0 = z_{\max}^{\text{phys}}$, $\zeta_0 = N_z^{\text{phys}}$, $\text{direction} = -1$) domain boundary and the corresponding longitudinal boundary condition is PEC (`"pec"` or `"electric"`). Tangential electric fields vanish on the conducting wall, so $-\Delta q_{\text{inj}}$ represents the physical wall image / surface charge drawn from the metallic cathode.
   - `"interior_sheet"`: $z_0$ lies strictly in the domain interior (or on a non-PEC boundary face with inward `direction`). Here $-\Delta q_{\text{inj}}$ remains at $z = z_0$ as a fixed, immobile neutralizing charge sheet ($\mathbf{v}_{\text{sheet}} = \mathbf{0}$, $\mathbf{J}_{\text{sheet}} = \mathbf{0}$) that balances the mobile beam charge in discrete Gauss's law.

Correction (2026-10-31): Previously, `BeamInjector` did not reject negative `radius` at construction (`BeamInjector.__init__`) and `BeamInjector._bind` did not validate transverse emitter footprints against the transverse domain or CPML layers: footprints that leave a non-periodic transverse domain or enter a transverse CPML layer (`n_pml` cells) are now rejected with `ValueError`, footprints wider than one period ($2\,\text{radius} > L_{\text{axis}}$) on periodic axes are now rejected, sheet profiles (`"sheet"`, `"sheet_lattice"`) with $y_0$ on a non-periodic $y$ boundary (PEC, PMC or CPML) are now rejected, and `radius < 0` now raises `ValueError` at construction.

###### 1.2 Rank-independent deterministic injection

To ensure that the injected macroparticle ensemble at step $n$ is bitwise identical across serial runs, MPI domain-decomposed runs (`use_mpi=True`), and when rebuilding the injector within the same run:

1. **Per-step solver-seeded RNG and deterministic transverse profiles**: Rather than maintaining a stateful random number generator on the injector, step $s$ instantiates an independent NumPy `Generator` seeded exclusively by the pair $(\text{seed}, s)$:

```math
\text{rng}_s = \operatorname{default\_rng}\!\left(\operatorname{SeedSequence}\!\left([\text{seed},\, s]\right)\right),
```

   where $s = \text{ps.n\_particle\_steps}$ is passed from the solver's public step counter `ParticleSolver.n_particle_steps` (exposed for checkpoint/restart persistence; when `BeamInjector.inject(t, dt)` is called standalone outside `ParticleSolver`, $s$ defaults to `inj.step_index`). Because the stream at step $s$ depends only on $(\text{seed}, s)$ and the deterministic charge accumulator, rebuilding a fresh `BeamInjector` within the same run at step $k$ (keeping the same `ParticleSolver` and `Species`) and restoring its state via `BeamInjector.state_dict()` / `BeamInjector.load_state_dict(state)` (which persist `injected_charge`, `injected_energy`, `injected_count`, `_charge_accumulator`, `step_index`, `species._next_id`, `emitter_kind`, and `seed`) continues bitwise identically to a continuous run from step $0$, including `K_injected` and the `energy_balance()` closure residual. Full simulation restarts across separate solver runs require the checkpoint module to save injector state via `state_dict()` alongside `ParticleSolver`-level state (`n_particle_steps`, `_fw_accum_vec`, the initial $W_{\text{field}}^0$ and $K_{\text{particles}}^0$ snapshots, boundary/collector absorbed energies, and `solver._particles_q_bg`). For $\Delta t$-convergence studies that must eliminate Monte Carlo shot noise across different time steps, `BeamInjector` also supports `profile="lattice"`, which places the $n_{\text{macro}}$ macroparticles on a deterministic uniform-area Fibonacci disk lattice of radius $R = \text{radius}$:

```math
r_k = R\sqrt{\frac{k + 1/2}{n_{\text{macro}}}}, \qquad
\theta_k = 2\pi k\,\varphi_{\text{gold}}, \qquad
\varphi_{\text{gold}} = \frac{3 - \sqrt{5}}{2}, \qquad k = 0, \dots, n_{\text{macro}} - 1,
```

   centered to zero discrete dipole moment ($\sum_k \Delta x_k = \sum_k \Delta y_k = 0$) for $n_{\text{macro}} > 1$. For planar sheet-beam geometries and 2D ($N_y = 1$) studies, `BeamInjector` additionally provides two strip profiles at $y_k = y_0$ with sheet half-width $R = \text{radius}$ along $x$:
   - **`profile="sheet"` (stratified strip sampling)**: partitions $[x_0 - R, x_0 + R]$ into $n_{\text{macro}}$ equal strata of width $\Delta x_s = 2R / n_{\text{macro}}$ and draws $u_k \sim \mathcal{U}(0, 1)$ independently from $\text{rng}_s$:

```math
x_k = x_0 + R\!\left(\frac{2(k + u_k)}{n_{\text{macro}}} - 1\right), \qquad y_k = y_0, \qquad k = 0, \dots, n_{\text{macro}} - 1.
```

     Placing one draw in each stratum keeps the empirical transverse charge density uniform to $\mathcal{O}(1 / n_{\text{macro}})$ per step. Because each within-stratum draw has variance $\operatorname{Var}(x_k) = \Delta x_s^2 / 12 = R^2 / (3 n_{\text{macro}}^2)$ rather than the unstratified i.i.d. uniform variance $\operatorname{Var}_{\text{iid}}(x_k) = (2R)^2 / 12 = R^2 / 3$, the variance of the per-step sample mean $\bar{x} = \frac{1}{n_{\text{macro}}}\sum_{k=0}^{n_{\text{macro}}-1} x_k$ is reduced from $\operatorname{Var}_{\text{iid}}(\bar{x}) = \frac{R^2}{3 n_{\text{macro}}}$ to

```math
\operatorname{Var}_{\text{strat}}(\bar{x}) = \frac{1}{n_{\text{macro}}^2}\sum_{k=0}^{n_{\text{macro}}-1}\operatorname{Var}(x_k) = \frac{R^2}{3 n_{\text{macro}}^3} = \frac{1}{n_{\text{macro}}^2}\operatorname{Var}_{\text{iid}}(\bar{x}),
```

     a variance reduction by a factor of $n_{\text{macro}}^2$.
   - **`profile="sheet_lattice"` (deterministic strip lattice)**: places the $n_{\text{macro}}$ macroparticles deterministically at the stratum midpoints with zero transverse shot noise (the planar sheet analogue of `"lattice"`):

```math
x_k = x_0 + R\!\left(\frac{2(k + 1/2)}{n_{\text{macro}}} - 1\right), \qquad y_k = y_0, \qquad k = 0, \dots, n_{\text{macro}} - 1.
```

     **Charge normalisation for sheet profiles**: For `"sheet"` and `"sheet_lattice"`, `current` $I$ [A] is the **total** current carried by the strip of full width $2R$ (in amperes [A], not linear current density in [A/m]), so the linear (surface) current density is $K = I / (2R)$ [A/m] and each macroparticle has weight $w = N_{\text{real}} / n_{\text{macro}}$ ($N_{\text{real}} = |I|\,\Delta t / |q| + \text{accumulator}$) just as for the other profiles. In a 2D slab setup ($N_y = 1$ with periodic $y$ of period $L_y$), the $|I|\,\Delta t / |q|$ real particles emitted over $\Delta t$ occupy the slab volume $\Delta V = 2R\,L_y\,v_{z0}\,\Delta t$, where $v_{z0} = \beta_0 c$ is the axial drift speed (not the code's momentum per mass $u_{z0} = \gamma_0 v_{z0}$), so the number density is $n = |I| / (|q|\,2R\,L_y\,v_{z0})$ [m$^{-3}$] and the charge density is $\rho = I / (2R\,L_y\,v_{z0})$ [C/m$^3$].
2. **Half-open slab ownership and unified step planning**: On an $S$-rank longitudinal $z$-slab decomposition where rank $r \in \{0, \dots, S-1\}$ owns $[z_{\text{own,min}}(r),\, z_{\text{own,max}}(r)]$, `ParticleSolver._owns_z_coord(inj.z0)` assigns ownership of $z_0$ using the half-open interval

```math
z_0 \in \begin{cases}
\bigl[\,z_{\text{own,min}}(r),\; z_{\text{own,max}}(r)\,\bigr), & 0 \le r < S - 1, \\
\bigl[\,z_{\text{own,min}}(S-1),\; z_{\text{own,max}}(S-1)\,\bigr], & r = S - 1.
\end{cases}
```

   Since $z_{\text{own,max}}(r) = z_{\text{own,min}}(r+1)$ at every internal slab interface, any valid $z_0 \in [z_{\min}^{\text{phys}}, z_{\max}^{\text{phys}}]$—including an emitter placed exactly on a slab boundary—is owned by one and only one rank. Both `inject(t_n, dt, step_index=...)` on the owning rank (`owning=True`) and `inject(t_n, dt, step_index=..., owning=False)` on non-owning ranks execute the same `BeamInjector._plan_step()` accumulator path to advance `step_index`, `_charge_accumulator`, and (for non-owning ranks) `species._next_id` in lockstep, so gathered particle arrays sorted by `id` are bitwise identical to a serial run.

###### 1.3 Rise-time envelopes and charge accounting

For a constant nominal current magnitude $I_0 = |\text{current}|$ [A] and rise time $\tau_r = \text{rise\_time} \ge 0$ [s], `current_at(t)` evaluates the instantaneous current at the step midpoint $t_{n+1/2} = t_n + \Delta t / 2$:

- **`rise_shape="linear"` (default)**:

```math
I(t) = I_0 \min\!\left(\max\!\left(\frac{t}{\tau_r},\, 0\right),\, 1\right), \qquad
\int_0^T I(t)\,\mathrm{d}t = I_0\left(T - \frac{1}{2}\tau_r\right) \quad (T \ge \tau_r).
```

- **`rise_shape="cos2"` (smooth turn-on with $I(0) = 0$ and $\mathrm{d}I/\mathrm{d}t|_{t=0,\tau_r} = 0$)**:

```math
I(t) = \begin{cases}
0, & t \le 0, \\
I_0 \sin^2\!\left(\dfrac{\pi t}{2\tau_r}\right), & 0 < t < \tau_r, \\
I_0, & t \ge \tau_r,
\end{cases}
\qquad
\int_0^T I(t)\,\mathrm{d}t = I_0\left(T - \frac{1}{2}\tau_r\right) \quad (T \ge \tau_r).
```

Alternatively, `current` may be passed as a custom callable $I(t)$; passing both a callable `current` and `rise_time > 0` raises `ValueError` at construction so that a user-specified `rise_time` is never silently ignored. At each step, the number of real charges to emit is $N_{\text{real}}^{n+1/2} = I(t_{n+1/2})\Delta t / |q| + \mathcal{A}_q$, where $\mathcal{A}_q$ is the fractional-charge accumulator (`_charge_accumulator`). For midpoint step sizes $\Delta t = \tau_r / M$ ($M \in \mathbb{Z}^+$), both the linear ramp and the $\sin^2(\pi t / (2\tau_r))$ envelope integrate symmetrically about $\tau_r / 2$, so the midpoint Riemann sum $\sum_n I(t_{n+1/2})\Delta t$ equals the analytic integral $\int_0^T I(t)\,\mathrm{d}t$ to floating-point round-off.

###### 1.4 Proper-velocity (energy) modulation

For klystron bunching and travelling-wave-tube (TWT) interaction studies, `BeamInjector` accepts an optional `velocity_modulation: callable(t) -> float` (default `None`, which leaves the unmodulated code path bitwise unchanged). When provided, the callable returns the relative longitudinal proper-velocity modulation $\delta(t) = \Delta u_z / u_{z0}$ evaluated at the step midpoint $t_{n+1/2} = t_n + \Delta t / 2$:

```math
u_z(t_{n+1/2}) = u_{z0}\bigl(1 + \delta(t_{n+1/2})\bigr), \qquad u_{z0} = \text{direction}\cdot \gamma_0 \beta_0 c.
```

The cumulative `injected_energy` is evaluated directly from the modulated proper velocity $\mathbf{u} = (u_x, u_y, u_z(t_{n+1/2}))$ via the cancellation-free relativistic kinetic energy formula

```math
\Delta K_{\text{inj}} = \sum_{p=1}^{n_{\text{macro}}} w_p m\,\frac{|\mathbf{u}_p|^2}{\gamma_p + 1}, \qquad \gamma_p = \sqrt{1 + \frac{|\mathbf{u}_p|^2}{c^2}}.
```

For a sinusoidal modulation $\delta(t) = \delta_0 \sin(\omega t)$ ($\langle \delta \rangle = 0$, $\langle \delta^2 \rangle = \delta_0^2 / 2$) on a cold beam ($u_x = u_y = 0$) over one modulation period $T_{\text{mod}} = 2\pi / \omega$:

1. **Period-averaged proper velocity**: Since $u_z(t)$ is linear in $\delta(t)$, the period average equals $u_{z0}$ identically ($\langle u_z \rangle = u_{z0}$, with zero $\mathcal{O}(\delta_0^2)$ coefficient).
2. **Period-averaged Lorentz factor and kinetic energy**: Expanding $\gamma(u_z) = \sqrt{1 + u_z^2/c^2}$ in powers of $\delta$ around $u_{z0} = \gamma_0 \beta_0 c$ ($\mathrm{d}\gamma/\mathrm{d}u_z = \beta/c$, $\mathrm{d}^2\gamma/\mathrm{d}u_z^2 = 1/(\gamma^3 c^2)$) gives

```math
\gamma\bigl(u_{z0}(1 + \delta)\bigr) = \gamma_0 + \gamma_0 \beta_0^2\,\delta + \frac{\beta_0^2}{2\gamma_0}\,\delta^2 + \mathcal{O}(\delta^3),
\qquad
\langle \gamma \rangle - \gamma_0 = \frac{\beta_0^2}{4\gamma_0}\,\delta_0^2 + \mathcal{O}(\delta_0^4),
```

   and the effective proper velocity $u_{\text{eff}}(\langle\gamma\rangle) = c\sqrt{\langle\gamma\rangle^2 - 1}$ associated with the mean injected energy satisfies

```math
\frac{u_{\text{eff}}(\langle\gamma\rangle) - |u_{z0}|}{|u_{z0}|} = \frac{1}{4\gamma_0^2}\,\delta_0^2 + \mathcal{O}(\delta_0^4).
```

3. **Period-averaged physical coordinate velocity $v_z = u_z / \gamma$**: Using $\mathrm{d}^2 v_z / \mathrm{d}u_z^2 = -3 u_z / (\gamma^5 c^2)$ yields

```math
\frac{\langle v_z \rangle - v_{z0}}{v_{z0}} = -\frac{3\beta_0^2}{4\gamma_0^2}\,\delta_0^2 + \mathcal{O}(\delta_0^4).
```

###### 1.5 Half-step back-push of newly injected particles (correction to released behaviour)

In the initial P1–P3 release (`origin/main`), `BeamInjector.inject(t_n, dt)` appended newly emitted macroparticles at $\mathbf{x}_p^n = (x_p, y_p, z_0)$ with their emission proper velocity $\mathbf{u}_p(t_n) = (u_{x,p}, u_{y,p}, u_z(t_{n+1/2}))$, and the subsequent species loop in `_mid_step_hook` immediately applied a full-step momentum push $+\Delta t$ as though $\mathbf{u}_p(t_n)$ were already at the staggered half-step time level $t_{n-1/2}$.

1. **What changed and why**: In the leapfrog integrator, positions $\mathbf{x}^n$ reside at integer times $t_n$ while proper velocities $\mathbf{u}^{n-1/2}$ reside at half-integer times $t_{n-1/2}$. Pre-existing particles loaded before step 0 are shifted from $t_0$ to $t_{-1/2}$ by `ParticleSolver._initialize_species_half_step()`. To place particles injected at step $n \ge 0$ by **any** injector satisfying `InjectorProtocol` (`BeamInjector` as well as the cathode surface emitters `SpaceChargeLimitedEmitter`, `ThermionicEmitter`, and `FowlerNordheimEmitter`) on the same staggered time level before the species loop advances $\mathbf{u}^{n-1/2} \to \mathbf{u}^{n+1/2}$, `ParticleSolver._backpush_injected_slice()` gathers $\mathbf{E}^n(\mathbf{x}_p^n) + \mathbf{E}_{\text{ext}}(\mathbf{x}_p^n, t_n)$ and $\mathbf{B}^n(\mathbf{x}_p^n) + \mathbf{B}_{\text{ext}}(\mathbf{x}_p^n, t_n)$ at the newly injected slice and applies a $-\Delta t / 2$ momentum back-push $\mathbf{u}_p(t_n) \to \mathbf{u}_p^{n-1/2}$. Following the full-step $+\Delta t$ push in the species loop, the newly injected particle reaches the second-order-accurate half-step velocity $\mathbf{u}_p^{n+1/2}$ after its first step.
2. **Size of the old error**: Without the $-\Delta t / 2$ back-push, treating $\mathbf{u}_p(t_n)$ as $\mathbf{u}_p^{n-1/2}$ over-accelerates every newly injected particle by $+\Delta t / 2$ during its emission step, introducing a first-step proper-velocity error and single-particle kinetic-energy error of

```math
\delta\mathbf{u}_p^{n+1/2}
= \mathbf{u}_{p,\text{old}}^{n+1/2} - \mathbf{u}_{p,\text{exact}}^{n+1/2}
= \frac{q\,\Delta t}{2m}\Bigl(\mathbf{E}^n(\mathbf{x}_p^n) + \mathbf{v}_p(t_n)\times\mathbf{B}^n(\mathbf{x}_p^n)\Bigr) + \mathcal{O}(\Delta t^2),
```

```math
\delta K_p^{n+1/2}
= m c^2\,\delta\gamma_p^{n+1/2}
= \frac{1}{2}\,q\,\mathbf{v}_p(t_n)\cdot\mathbf{E}^n(\mathbf{x}_p^n)\,\Delta t + \mathcal{O}(\Delta t^2),
\qquad \mathbf{v}_p(t_n) = \frac{\mathbf{u}_p(t_n)}{\gamma_p(t_n)}.
```

   Summed over $N_{\text{steps}} = T / \Delta t$ injection steps with emitted charge per step $q_n = \operatorname{sgn}(q)\,I(t_{n+1/2})\Delta t$, this uncompensated half-step impulse produces a non-vanishing $\mathcal{O}(\Delta t)$ error in the global energy balance residual:

```math
\delta\mathcal{R}_{\text{energy}}(T)
= -\frac{\Delta t}{2}\int_0^T \operatorname{sgn}(q)\,I(t)\,\mathbf{v}_0(t)\cdot\mathbf{E}(z_0, t)\,\mathrm{d}t + \mathcal{O}(\Delta t^2).
```

##### 2. Discrete FIT electromagnetic energy identity and total energy closure

###### 2.1 Derivation of the exact discrete FIT Poynting / energy identity

In `SolverFIT3D`, let $\mathbf{e}^n \in \mathbb{R}^{3N}$ and $\mathbf{h}^{n-1/2} \in \mathbb{R}^{3N}$ denote the vectors of electric-field and magnetic-field components on primal edges and dual edges, respectively. Let $\mathbf{L} = \operatorname{diag}(L_e)$, $\tilde{\mathbf{L}} = \operatorname{diag}(\tilde{L}_f)$, $\mathbf{A} = \operatorname{diag}(A_f) = \operatorname{diag}(\mathrm{iA}_f^{-1})$, and $\tilde{\mathbf{A}} = \operatorname{diag}(\tilde{A}_e) = \operatorname{diag}(\mathrm{itA}_e^{-1})$ be the primal/dual edge length and face area matrices, and let $\boldsymbol{\varepsilon}^{-1} = \operatorname{diag}(\mathrm{ieps}_e)$ and $\boldsymbol{\mu}^{-1} = \operatorname{diag}(\mathrm{imu}_f)$ be the inverse constitutive diagonals. Define the symmetric positive semi-definite diagonal FIT energy weight matrices (zeroed on inactive/ghost edges where $\mathrm{ieps}_e = 0$ or $\mathrm{imu}_f = 0$):

```math
\mathbf{M}_\varepsilon = \mathbf{L}\,\tilde{\mathbf{A}}\,\boldsymbol{\varepsilon} = \operatorname{diag}\!\left(\frac{L_e}{\mathrm{ieps}_e\,\mathrm{itA}_e}\right), \qquad
\mathbf{M}_\mu = \tilde{\mathbf{L}}\,\mathbf{A}\,\boldsymbol{\mu} = \operatorname{diag}\!\left(\frac{\tilde{L}_f}{\mathrm{imu}_f\,\mathrm{iA}_f}\right),
```

and the edge dual-cell volume diagonal $\mathbf{V}_E = \mathbf{M}_\varepsilon\,\boldsymbol{\varepsilon}^{-1} = \mathbf{L}\,\tilde{\mathbf{A}} = \operatorname{diag}(L_e / \mathrm{itA}_e)$. With the topological primal curl matrix $\mathbf{C}$ and dual curl matrix $\tilde{\mathbf{C}} = \mathbf{C}^{\mathsf{H}}$ (`self.C.conj().transpose()` in `SolverFIT3D`), the code matrix operators are

```math
\mathbf{B}_{\text{curl},H} \equiv \mathbf{tDsiDmuiDaC} = \mathbf{A}^{-1}\boldsymbol{\mu}^{-1}\mathbf{C}\mathbf{L} = \mathbf{M}_\mu^{-1}\tilde{\mathbf{L}}\mathbf{C}\mathbf{L}, \qquad
\mathbf{B}_{\text{curl},E} \equiv \mathbf{itDaiDepsDstC} = \boldsymbol{\varepsilon}^{-1}\tilde{\mathbf{A}}^{-1}\tilde{\mathbf{C}}\tilde{\mathbf{L}} = \mathbf{M}_\varepsilon^{-1}\mathbf{L}\tilde{\mathbf{C}}\tilde{\mathbf{L}}.
```

Because `SolverFIT3D` constructs the dual curl as the Hermitian transpose $\tilde{\mathbf{C}} = \mathbf{C}^{\mathsf{H}}$ (to conjugate Floquet–Bloch phase factors when `k_bloch` is nonzero), the algebraic transpose relation $\tilde{\mathbf{C}} = \mathbf{C}^\top$ (equivalently $\tilde{\mathbf{C}}^\top = \mathbf{C}$) holds only for real fields (`dtype=np.float64` with real $\mathbf{C}$). In a lossless real-field domain without CPML auxiliary variables or magnetic currents, one leapfrog FIT step (`solver.one_step()`) updates

```math
\mathbf{h}^{n+1/2} = \mathbf{h}^{n-1/2} - \Delta t\,\mathbf{M}_\mu^{-1}\tilde{\mathbf{L}}\mathbf{C}\mathbf{L}\mathbf{e}^n,
```

```math
\mathbf{e}^{n+1} = \mathbf{e}^n + \Delta t\,\mathbf{M}_\varepsilon^{-1}\!\left(\mathbf{L}\mathbf{C}^\top\tilde{\mathbf{L}}\mathbf{h}^{n+1/2} - \mathbf{V}_E \mathbf{J}^{n+1/2}\right).
```

Define the **half-step-staggered discrete FIT field energy** at integer time level $n$ (`ParticleSolver._staggered_field_energy()`, returned as `"W_field"` by `ParticleSolver.energy_balance()`):

```math
W_{\text{field}}^n = \frac{1}{2}\left(\mathbf{e}^n \cdot \mathbf{M}_\varepsilon \mathbf{e}^n + \mathbf{h}^{n-1/2} \cdot \mathbf{M}_\mu \mathbf{h}^{n+1/2}\right).
```

By contrast, `ParticleSolver.field_energy()` (which delegates to `SolverFIT3D.field_energy()`) evaluates the **un-staggered leapfrog storage quadratic form**

```math
W_{\text{storage}}^n = \frac{1}{2}\left(\mathbf{e}^n \cdot \mathbf{M}_\varepsilon \mathbf{e}^n + \mathbf{h}^{n-1/2} \cdot \mathbf{M}_\mu \mathbf{h}^{n-1/2}\right),
```

which differs from $W_{\text{field}}^n$ by $-\frac{1}{2}\Delta t\,\mathbf{h}^{n-1/2}\cdot\tilde{\mathbf{L}}\mathbf{C}\mathbf{L}\mathbf{e}^n = \mathcal{O}(\Delta t)$ and therefore does not telescope exactly over a leapfrog step. Note also that $W_{\text{field}}^n$ does not include convolutional CPML auxiliary $\boldsymbol{\psi}$ terms.

Taking the single-step difference $\Delta W_{\text{field}}^n = W_{\text{field}}^{n+1} - W_{\text{field}}^n$ gives

```math
\Delta W_{\text{field}}^n
= \frac{1}{2}\left(\mathbf{e}^{n+1} - \mathbf{e}^n\right) \cdot \mathbf{M}_\varepsilon \left(\mathbf{e}^{n+1} + \mathbf{e}^n\right)
+ \frac{1}{2}\,\mathbf{h}^{n+1/2} \cdot \mathbf{M}_\mu \left(\mathbf{h}^{n+3/2} - \mathbf{h}^{n-1/2}\right).
```

From the Faraday updates at steps $n$ and $n+1$,

```math
\mathbf{h}^{n+3/2} - \mathbf{h}^{n-1/2} = \left(\mathbf{h}^{n+3/2} - \mathbf{h}^{n+1/2}\right) + \left(\mathbf{h}^{n+1/2} - \mathbf{h}^{n-1/2}\right)
= -\Delta t\,\mathbf{M}_\mu^{-1}\tilde{\mathbf{L}}\mathbf{C}\mathbf{L}\left(\mathbf{e}^{n+1} + \mathbf{e}^n\right).
```

Substituting $\mathbf{M}_\varepsilon(\mathbf{e}^{n+1} - \mathbf{e}^n)$ from the Ampère–Maxwell update and $\mathbf{M}_\mu(\mathbf{h}^{n+3/2} - \mathbf{h}^{n-1/2})$ from the combined Faraday update into $\Delta W_{\text{field}}^n$, and writing $\bar{\mathbf{e}}^{n+1/2} = \frac{1}{2}(\mathbf{e}^n + \mathbf{e}^{n+1})$, yields

```math
\Delta W_{\text{field}}^n
= \Delta t\left(\mathbf{L}\bar{\mathbf{e}}^{n+1/2}\right) \cdot \mathbf{C}^\top\!\left(\tilde{\mathbf{L}}\mathbf{h}^{n+1/2}\right)
- \Delta t\left(\tilde{\mathbf{L}}\mathbf{h}^{n+1/2}\right) \cdot \mathbf{C}\!\left(\mathbf{L}\bar{\mathbf{e}}^{n+1/2}\right)
- \Delta t\,\mathbf{J}^{n+1/2} \cdot \mathbf{V}_E \bar{\mathbf{e}}^{n+1/2}.
```

In a closed PEC (or periodic) real-field domain, the transpose identity $(\mathbf{x})\cdot(\mathbf{C}^\top\mathbf{y}) = (\mathbf{y})\cdot(\mathbf{C}\mathbf{x})$ holds identically on the active primal/dual complex, so the two curl inner products cancel explicitly:

```math
\left(\mathbf{L}\bar{\mathbf{e}}^{n+1/2}\right) \cdot \mathbf{C}^\top\!\left(\tilde{\mathbf{L}}\mathbf{h}^{n+1/2}\right)
- \left(\tilde{\mathbf{L}}\mathbf{h}^{n+1/2}\right) \cdot \mathbf{C}\!\left(\mathbf{L}\bar{\mathbf{e}}^{n+1/2}\right) = 0.
```

We thus obtain the **exact discrete FIT field energy identity**:

```math
\Delta W_{\text{field}}^n = W_{\text{field}}^{n+1} - W_{\text{field}}^n
= -\Delta t \sum_{e} V_{E,e}\,J_e^{n+1/2}\,\frac{E_e^n + E_e^{n+1}}{2},
\qquad V_{E,e} = L_e\,\tilde{A}_e,
```

and summing over steps $m = 0, \dots, n-1$ gives

```math
\left(W_{\text{field}}^n - W_{\text{field}}^0\right) + W_{\text{work}}^n = 0,
\qquad
W_{\text{work}}^n \equiv \sum_{m=0}^{n-1} \Delta t \sum_{e} V_{E,e}\,J_e^{m+1/2}\,\frac{E_e^m + E_e^{m+1}}{2}.
```

`ParticleSolver.field_work()` returns $W_{\text{work}}^n$ [J]. Energy tracking is **opt-in** via `ParticleSolver(..., track_energy=False)` (default `False`):

- When `track_energy=False` (the default), `ParticleSolver` allocates zero energy-tracking buffers and performs zero extra array passes during `solver.one_step()`, leaving the default time-stepping path bitwise unchanged; calling `field_work()` or `energy_balance()` raises a `RuntimeError`/`ValueError`.
- When `track_energy=True`, `ParticleSolver` allocates nine $3 N_x N_y N_z$ `float64` edge arrays (`_m_eps_arr`, `_m_mu_arr`, `_vol_E_fw`, `_E_prev_fw`, `_fw_scratch`, `_fw_accum_vec`, `_E_init_fw`, `_H_prev_init_fw`, `_H_curr_init_fw`), with a memory cost per grid cell of

```math
\text{cost}_{\text{energy}}
= 9 \times 3 \times \operatorname{sizeof}(\text{float64})
= 27 \times 8\;\text{bytes/cell}
= 216\;\text{bytes/cell}.
```

To preserve the zero-allocation, zero-synchronization GPU fast path during `solver.one_step()`, per-step work is accumulated in-place on device/host edge vectors (`_fw_accum_vec`, `_E_prev_fw`, `_fw_scratch`) and reduced via `xp.sum(_fw_accum_vec * _vol_E_fw)` (followed by `MPI.SUM` when `use_mpi=True`) only when `field_work()` or `energy_balance()` is called. Under MPI (`use_mpi=True` and `solver.size > 1`), both `field_work()` and `energy_balance()` are **collective** across `solver.comm` and must be called simultaneously by all ranks.

###### 2.2 Total particle-field energy closure ($\mathcal{O}(\Delta t^2)$ before absorption, $\mathcal{O}(\Delta t)$ with absorption)

When `track_energy=True`, `ParticleSolver.energy_balance()` returns a dictionary with keys:

- `"W_field"`: half-step-staggered discrete FIT field energy $W_{\text{field}}^n$ [J] (excluding CPML $\boldsymbol{\psi}$ terms; compare `ParticleSolver.field_energy()` for the un-staggered storage energy $W_{\text{storage}}^n$);
- `"K_particles"`: time-synchronised relativistic particle kinetic energy $K_{\text{particles}}^n = \text{ps.kinetic\_energy(synchronised=True)}$ [J];
- `"K_injected"`: cumulative pre-kick injected kinetic energy $K_{\text{injected}}^n = \text{ps.injected\_energy()}$ [J];
- `"K_absorbed"`: cumulative boundary and collector absorbed kinetic energy $K_{\text{absorbed}}^n = \text{ps.absorbed\_energy()}$ [J];
- `"field_work"`: cumulative discrete field work $W_{\text{work}}^n = \text{ps.field\_work()}$ [J];
- `"W_wall_closure"`: cumulative discrete work $W_{\text{wall\_closure}}^n = \text{ps.wall\_closure\_work()}$ [J] done by the electric field on the PEC wall-closure currents $\mathbf{J}_{\text{cl}}^{m+1/2}$ (energy delivered to the PEC wall/emitter);
- `"K_wall_kick"`: cumulative kinetic-energy change $K_{\text{wall\_kick}}^n = \text{ps.wall\_kick\_energy()}$ [J] applied to newly injected macroparticles at PEC-wall emitters for shape order $p \ge 2$;
- `"residual"`: total energy closure residual [J],

```math
\mathcal{R}_{\text{energy}}^n
= \left(K_{\text{injected}}^n + K_{\text{particles}}^0 + W_{\text{field}}^0\right)
- K_{\text{absorbed}}^n - K_{\text{particles}}^n - W_{\text{field}}^n - W_{\text{wall\_closure}}^n + K_{\text{wall\_kick}}^n.
```

When starting from vacuum with no initial particles ($W_{\text{field}}^0 = 0$, $K_{\text{particles}}^0 = 0$), $\mathcal{R}_{\text{energy}}^n = K_{\text{injected}}^n - K_{\text{absorbed}}^n - K_{\text{particles}}^n - W_{\text{field}}^n - W_{\text{wall\_closure}}^n + K_{\text{wall\_kick}}^n$. Note that any fixed emitter space-charge sheet $-\mathbf{q}_{\text{inj}}$ recorded in `solver._particles_q_bg` is stationary ($\mathbf{v}_{\text{sheet}} = \mathbf{0}$, $\mathbf{J}_{\text{sheet}} = \mathbf{0}$), so the electromagnetic field performs zero mechanical work on the fixed sheet; all electrostatic potential energy associated with charge separation between the mobile beam and the emitter sheet or PEC wall is contained within $W_{\text{field}}^n = \frac{1}{2}\mathbf{e}^n\cdot\mathbf{M}_\varepsilon\mathbf{e}^n + \frac{1}{2}\mathbf{h}^{n-1/2}\cdot\mathbf{M}_\mu\mathbf{h}^{n+1/2}$.

When particles with B-spline shape order $p \ge 2$ are created at a `"pec_wall"` emitter or absorbed at a PEC domain wall, the 1D normal-axis telescoping wall-closure flux $\Delta\mathbf{W}_{\text{cl}}$ (`_pec_wall_closure_1d`) transfers the interior B-spline stencil tail between the conductor wall node $k_w$ and the adjacent vacuum nodes so that discrete Gauss's law holds on the wall-adjacent planes. After undergoing the same MPI guard-cell reduction, optional binomial current filtering, and $\text{itA}/\Delta t$ scaling as the total flux, the resulting closure current $\mathbf{J}_{\text{cl}}^{m+1/2}$ is part of `ps.J_particles`, so the electromagnetic field performs work on it (included in $W_{\text{work}}^n$). `ParticleSolver.wall_closure_work()` (returned as `"W_wall_closure"` by `energy_balance()`) accumulates this work separately as $W_{\text{wall\_closure}}^n = \sum_{m=0}^{n-1}\Delta t\sum_e V_{E,e}\,J_{\text{cl},e}^{m+1/2}\,\frac{1}{2}(E_e^m + E_e^{m+1})$ (identically zero for $p = 1$ with injection or absorption on the wall plane $\zeta \in \{0, N_n\}$). For `"pec_wall"` injection with $p \ge 2$ (`_ENABLE_PEC_WALL_KICK = True`; skipped for $p = 1$ so $p = 1$ remains bit-identical), without a birth kinetic-energy correction the particle starts with effective potential energy $q\sum_{\mathbf{k}} W_{\mathbf{k}}^{(p)}\phi_{\mathbf{k}} \ne q\phi_{\text{wall}}$ and reaches the bulk with excess kinetic energy (in slow `test_087` V7 `M3 DEPCHECK` with the wall-closure current alone, the measured bulk DC depression was $\delta_{\text{meas}} = 1.053027\times 10^{-2}$ vs the discrete model $\delta_{\text{disc}} = 1.094299\times 10^{-2}$). `ParticleSolver._apply_pec_wall_birth_kick` therefore builds the normal-axis line integral $\Psi[k] = \sum_{e=k_w}^{k-1} E_n^m[e]\,\Delta l_e$ on a low face ($\Psi[k] = -\sum_{e=k}^{k_w-1} E_n^m[e]\,\Delta l_e$ on a high face, $\Psi[k_w] = 0$), gathers $\Delta K_i = q_i w_i \sum_{\mathbf{k}} W^{(p)}(\mathbf{x}_i - \mathbf{x}_{\mathbf{k}})\,\Psi_{\mathbf{k}}$ (satisfying the exact identity $\sum_i \Delta K_i = \sum_e \Delta W_{\text{cl},e}\,E_n^m[e]\,\Delta l_e$ over the event's closure edges), updates each injected particle's birth momentum at constant direction via $\gamma_i' = \gamma_i + \Delta K_i / (w_i m_s c^2)$ and $\mathbf{u}_i' = \mathbf{u}_i \sqrt{{\gamma_i'}^2 - 1}/\sqrt{\gamma_i^2 - 1}$ (`ValueError` if $\gamma_i' < 1$), and accumulates $K_{\text{wall\_kick}}^n = \sum \Delta K_i$ (`ParticleSolver.wall_kick_energy()`, returned as `"K_wall_kick"` and persisted as `"wall_kick"` in checkpoints). Subtracting $W_{\text{wall\_closure}}^n$ and adding $K_{\text{wall\_kick}}^n$ in $\mathcal{R}_{\text{energy}}^n$ closes the total energy balance.

Because $W_{\text{field}}^n - W_{\text{field}}^0 = -W_{\text{work}}^n$ holds to machine round-off in a closed PEC box, the total closure residual simplifies to the discrepancy between the discrete particle-motion field work $W_{\text{work}}^n - W_{\text{wall\_closure}}^n$ (deposited via Esirkepov current along $\mathbf{x}^m \to \mathbf{x}^{m+1}$ paired with $\frac{1}{2}(\mathbf{E}^m + \mathbf{E}^{m+1})$) and the net post-kick change in particle kinetic energy $\Delta K^n = K_{\text{particles}}^n + K_{\text{absorbed}}^n - (K_{\text{injected}}^n + K_{\text{wall\_kick}}^n) - K_{\text{particles}}^0$ (advanced via the second-order leapfrog pusher using $\mathbf{E}^m(\mathbf{x}^m)$). **Before particle absorption** at boundaries or collectors ($K_{\text{absorbed}}^n = 0$), both `"pec_wall"` and `"interior_sheet"` emitters close the total energy budget at second order in $\Delta t$:

```math
\mathcal{R}_{\text{energy}}^n = W_{\text{work}}^n - W_{\text{wall\_closure}}^n - \Delta K^n = \mathcal{O}(\Delta t^2) \qquad (\text{before absorption, } K_{\text{absorbed}}^n = 0).
```

Halving $\Delta t$ across $0.8, 0.4, 0.2, 0.1$ of the 3D FIT CFL limit at a fixed spatial grid and physical time $T$ before collector impact therefore reduces $|\mathcal{R}_{\text{energy}}|$ at second order in $\Delta t$. Once particles reach an absorbing collector or wall ($K_{\text{absorbed}}^n > 0$), sub-step path truncation of Esirkepov current versus full-step velocity evaluation at absorption reduces the total closure to first order, $\mathcal{R}_{\text{energy}}^n = \mathcal{O}(\Delta t)$ (see Section 3). In the deterministic lattice-beam convergence sweeps (`_run_dt_closure_sweep` in `tests/test_083_particles_beams.py` and `run_dt_convergence` in `examples/020_particles_beam_energy_balance.py`), the parameters are chosen for the following physical and numerical reasons:

- **Transverse grid $16 \times 16 \times 16$ over $L_x = L_y = L_z = 0.08\text{ m}$ ($\Delta x = \Delta y = \Delta z = 0.005\text{ m}$) with beam radius $R = 0.020\text{ m}$**: resolves the beam radius with $R / \Delta x = 4 \ge 4$ cells while leaving a 4-cell ($0.5 L_x - R = 4\Delta x > 2\Delta x$) clearance between the outer lattice ring and the transverse PEC walls so the 4-point cubic B-spline stencil (`shape=3`, support radius $2\Delta x$) remains strictly inside the domain interior (increasing the transverse box from $12 \times 12$ over $0.06\text{ m}$, which left only $2\Delta x$ clearance).
- **Pre-absorption collector distance and duration ($z_{\text{col}} = 0.075\text{ m}$, $N_{\text{steps,base}} = 8$ at $\text{CFL} = 0.8$)**: per-step displacement satisfies $v_{z0}\Delta t < 0.4\,\Delta z \ll \Delta z$ and total travel $v_{z0} T \approx 3.1\,\Delta z \approx 0.016\text{ m} \ll z_{\text{col}} - z_0$, so the beam does not reach the collector within $T$ ($K_{\text{absorbed}} = 0$).
- **Default Lorentz factor $\gamma_0 = 1.9$ in `_run_dt_closure_sweep` ($\gamma_0 = 1.8$ in Example 020) is an empirical choice**: at $\gamma_0 = 2.0$, $\beta_0\,\text{CFL}/\sqrt{3}$ is rational on the CFL ladder $(0.8, 0.4, 0.2, 0.1)$, giving $(0.4, 0.2, 0.1, 0.05)$ cells per step, so sheets emitted from the $z = 0$ wall land on B-spline knots, where the shapes are only $C^{p-1}$. The closure residual is then not a smooth function of $\Delta t$ and the strict monotone local-slope criterion fails. $\gamma_0 = 1.9$ (and 1.8 in the example) avoids this commensurability; the criterion is fragile on lattice beams.
- **Absorbing collector sweep ($z_{\text{col}} = 0.010\text{ m} = 2\Delta z$, $E_0 = 1.0\times 10^4\text{ V/m}$, `shape=2`, $\gamma_0 = 2.0$, $N_{\text{steps,base}} = 10$)**: placing the collector at $2\Delta z$ ensures the beam reaches it within $T$ ($K_{\text{absorbed}} > 0$). $E_0 = 1.0\times 10^4\text{ V/m}$ is an empirical choice: at $2.0\times 10^5\text{ V/m}$ the four-level sweep fails the strict monotone local-slope check. Both values are small perturbations of the beam energy, so that is not the reason; the mechanism is not understood (most likely the collector-impact step shifting between $\Delta t$ levels with the lattice knot positions).

The verification tests and example script can be run with:

```bash
pytest tests/test_083_particles_beams.py -v
python examples/020_particles_beam_energy_balance.py --smoke
```

##### 3. Limits & Failure Modes

- **Macroparticle shot noise of the injector**: `BeamInjector` samples $n_{\text{macro}} = \text{n\_macro\_per\_step}$ random transverse positions $(x_p, y_p)$ (and optional Maxwellian thermal velocities $u_x, u_y$) per time step, each carrying macro-weight $w_p \propto I(t_{n+1/2})\Delta t / (|q|\,n_{\text{macro}})$. Finite $n_{\text{macro}}$ introduces Monte Carlo shot noise of order $\mathcal{O}(n_{\text{macro}}^{-1/2})$ in the transverse charge/current moments and discrete particle-particle fluctuations in the self-fields. In $\Delta t$-convergence studies at fixed $n_{\text{macro}}$ with nonzero beam radius, changing the number of steps $N_{\text{steps}} = T / \Delta t$ draws a different sequence of per-step transverse samples $(\text{seed}, s)$, which imposes a statistical shot-noise floor on $|\mathcal{R}_{\text{energy}}(\Delta t)|$ unless $n_{\text{macro}}$ is chosen large enough that the $\mathcal{O}(\Delta t^2)$ pusher/gather truncation error dominates the sampling variance.
- **What the energy closure does not cover (CPML, ABC, conductive media, and open boundaries without a Poynting flux monitor)**:
  1. *CPML and absorbing field boundaries*: The exact identity $\Delta W_{\text{field}}^n + \Delta t\,\mathbf{J}^{n+1/2}\cdot\mathbf{V}_E\bar{\mathbf{e}}^{n+1/2} = 0$ requires conservative curl duality $\tilde{\mathbf{C}}^\top = \mathbf{C}$ with lossless boundary conditions (`bc="pec"`, `"pmc"`, or `"periodic"`). When convolutional perfectly matched layers (`bc="cpml"`) or first-order absorbing boundary conditions (`bc="abc"`) are active, electromagnetic wave energy radiated by the beam is absorbed by the auxiliary CPML $\boldsymbol{\psi}_E, \boldsymbol{\psi}_H$ variables or boundary impedance. `ParticleSolver.energy_balance()` does **not** integrate the outward Poynting flux $\oint_{\partial\Omega} (\mathbf{E}\times\mathbf{H})\cdot\mathrm{d}\mathbf{A}$ across the CPML inner interface or track the energy dissipated inside the CPML auxiliary fields; closing the energy budget on an open/CPML domain requires subtracting the time-integrated Poynting flux through a closed bounding surface monitor surrounding the active region.
  2. *Ohmic conductivity, time-varying materials, and dispersive/nonlinear media*: Ohmic conduction currents $\sigma\mathbf{E}$ (`solver.sigma`) and dispersive or nonlinear polarization currents are not included in `ParticleSolver.field_work()`, which integrates only the macroparticle current `ps.J_particles`. In addition, the staggered field energy $W_{\text{field}}^n$ (`_staggered_field_energy`) uses static constitutive weights $\mathbf{M}_\varepsilon$ and $\mathbf{M}_\mu$ cached from `solver.ieps` and `solver.imu` at attachment (`_init_energy_weights`), so time-varying material groups break the discrete field energy identity.
  3. *Sub-step absorption timing at collectors and walls*: When a particle crosses a `Collector` or PEC boundary at fractional step coordinate $\alpha \in [0, 1)$, Esirkepov current deposition is truncated at $\boldsymbol{\xi}_{\text{stop}} = \boldsymbol{\xi}^n + \alpha(\boldsymbol{\xi}^{n+1} - \boldsymbol{\xi}^n)$ (so the field exchanges work with the particle over $\alpha\Delta t$), whereas `absorbed_energy` is evaluated from the half-step velocity $\mathbf{u}^{n+1/2}$ pushed over the full step $\Delta t$ (offset by $(\frac{1}{2} - \alpha)\Delta t$ from the impact instant $t_n + \alpha\Delta t$). For a macroparticle of charge $q$ (or macro-charge $w_p q$) and velocity $\mathbf{v}$ absorbed in an electric field $\mathbf{E}$, this sub-step timing mismatch contributes a per-macroparticle $\mathcal{O}(\Delta t)$ absorption kinetic-energy error bounded by $|\delta K| \lesssim \frac{1}{2}\,|q|\,|\mathbf{v}\cdot\mathbf{E}|\,\Delta t$ for steps in which particles are actively absorbed.
  4. *PEC wall-closure work for shape $p \ge 2$*: The closure work per creation or absorption event on a PEC wall scales as $q\,w_1 E_{\text{wall}}\,h$, so $W_{\text{wall\_closure}} / K_{\text{injected}} = \mathcal{O}(h)$ is a grid artefact that vanishes as $h \to 0$ and does not depend on $\Delta t$. For injection the work is given to the particle (birth kick, `K_wall_kick`), whereas for absorption it is reported as `W_wall_closure` (the particle is already gone), and `interior_sheet` emitters and in-vacuum `Collector`s are not closed (intentional).

##### References

- T. Weiland, "A discretization method for the solution of Maxwell's equations for six-component fields", *Electronics and Communications (AEÜ)* **31**(3), 116–120 (1977).
- M. Clemens and T. Weiland, "Discrete electromagnetism with the Finite Integration Technique", *Progress In Electromagnetics Research (PIER)* **32**, 65–87 (2001), [doi:10.2528/PIER00080103](https://doi.org/10.2528/PIER00080103).
- C. K. Birdsall and A. B. Langdon, *Plasma Physics via Computer Simulation*, Taylor & Francis / IOP Publishing, Bristol (1991), ISBN 978-0-7503-0117-6.
- T. Zh. Esirkepov, "Exact charge conservation scheme for Particle-in-Cell simulation with an arbitrary form-factor", *Comput. Phys. Commun.* **135**(2), 144–153 (2001), [doi:10.1016/S0010-4655(00)00228-9](https://doi.org/10.1016/S0010-4655(00)00228-9).
- N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, Philadelphia (2002), Sec. 3.1, [doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027).

#### 16. Cathode surface emission models and the Child–Langmuir diode (`wakis/particles/emission.py`)

`wakis.particles` provides three self-consistent cathode surface emission models in `wakis/particles/emission.py`—`SpaceChargeLimitedEmitter`, `ThermionicEmitter`, and `FowlerNordheimEmitter`—together with their standalone analytical helper functions (`child_langmuir_current_density`, `schottky_barrier_lowering`, `richardson_dushman_current_density`, `forbes_barrier_functions`, and `fowler_nordheim_current_density`). Every surface emitter implements `InjectorProtocol` (`wakis/particles/boundaries.py`—providing `species`, `z0`, `emitter_kind = "pec_wall"`, `_bind(solver)`, `inject(t, dt, step_index=None, *, owning=True) -> int`, `injected_charge`, `injected_energy`, `state_dict()`, and `load_state_dict(state)`) so that cathode emission plugs directly into the electromagnetic particle-in-cell loop and checkpoint/restart pipeline on CPU, GPU, and MPI $z$-slab decompositions.

##### 1. Injector interface, leapfrog time level, and boundary half-cell surface field

1. **Cathode node/dual-cell geometry, `_bind(solver)`, and emission patches**:
   - The cathode is the lower longitudinal PEC boundary plane $z_0 = z_{\min}$ (`solver.bc_low[2]` in `{"pec", "electric"}`), so `_bind(solver)` classifies every cathode surface emitter as `emitter_kind = "pec_wall"`.
   - On the staggered FIT grid (`GridFIT3D` / `SolverFIT3D`), the primary longitudinal electric-field component `solver.E[i, j, 0, "z"]` sits at transverse **primal node** $(x_i, y_j)$ for $(i, j) \in [0, \text{solver.Nx} - 1] \times [0, \text{solver.Ny} - 1]$ and spans $[z_{\min}, z_{\min} + \Delta z_0]$. In discrete Gauss's law $\tilde{\mathbf{S}}\tilde{\mathbf{d}} = \mathbf{q}$, each primary edge $E_z[i, j, 0]$ is paired with the transverse **dual face area**
     ```math
     \tilde{A}_z[i, j] = \frac{1}{\mathrm{itA}_z[i, j, 0]} = \tilde{L}_x[i]\,\tilde{L}_y[j] \qquad [\text{m}^2],
     ```
     which equals $\Delta x_i \Delta y_j$ on interior nodes and $\frac{1}{2}\Delta x_0 \Delta y_j$ (or $\frac{1}{4}\Delta x_0 \Delta y_0$) on non-periodic boundary edges/corners, with $\sum_{i, j} \tilde{A}_z[i, j] = (x_{\max} - x_{\min})(y_{\max} - y_{\min})$.
   - Emission takes place from the active cathode primal nodes $(i, j)$ whose coordinates $(x_i, y_j)$ lie inside an optional rectangular patch (`x_bounds=(x_min, x_max)`, `y_bounds=(y_min, y_max)`) or circular disk patch (`radius=R`, `center=(x_0, y_0)`). Each active node $(i, j)$ has dual face area $\tilde{A}_z[i, j]$ and emits $M = \text{n\_macro\_per\_cell}$ macroparticles per step at the primal node $(x_i, y_j, z_0)$ so that every emitted macroparticle deposits its full transverse Cloud-in-Cell ($p = 1$) weight onto node $(i, j)$ consistently with the dual-cell Gauss pillbox.
   - Under MPI longitudinal $z$-slab decomposition (`solver.use_mpi == True`), `ParticleSolver._owns_z_coord(inj.z0)` assigns ownership of $z_0 = z_{\min}^{\text{global}}$ to rank $r = 0$. On each coupled step, rank $0$ calls `inj.inject(t_n, dt, step_index=self.n_particle_steps)` (`owning=True`), while non-owning ranks $r > 0$ call `inj.inject(t_n, dt, step_index=self.n_particle_steps, owning=False)`, which returns `0` after advancing `step_index` (and `species._next_id` by $N_{\text{emit}} = N_{\text{nodes}} \times M$ within active $[t_{\text{start}}, t_{\text{end}}]$ windows when `species._track_ids` is enabled) to keep counters consistent across ranks. Checkpoint persistence via `state_dict()` / `load_state_dict(state)` saves and restores `injected_charge`, `injected_energy`, `injected_count`, `step_index`, `species._next_id`, `emitter_kind`, and `voltage_source_work`.

2. **Time level of the electric field read by `inject(t, dt)` and $-\Delta t / 2$ leapfrog back-push**:
   - Within `ParticleSolver._mid_step_hook()` (CPU) and `ParticleSolver._mid_step_hook_gpu()` (GPU) (`wakis/particles/solver.py`), `inj.inject(t_n, dt, step_index=self.n_particle_steps)` executes at the **start** of the mid-step hook on step $n$: after the magnetic field half-step advance $\mathbf{H}^{n-1/2} \to \mathbf{H}^{n+1/2}$, and **before** the field gather at $t_n$, relativistic Boris momentum push $\mathbf{u}^{n-1/2} \to \mathbf{u}^{n+1/2}$, position advance $\mathbf{x}^n \to \mathbf{x}^{n+1}$, boundary absorption, Esirkepov current deposition $\mathbf{J}^{n+1/2}$, and the FIT electric-field update $\mathbf{E}^n \to \mathbf{E}^{n+1}$.
   - Immediately after `inj.inject(...)` appends newly emitted particles at $z = z_{\min}$ with launch proper velocity $\mathbf{u}_p(t_n) = (0, 0, u_{\text{th}})$, `ParticleSolver` deposits their birth nodal charge into `_particles_q_bg` (`_particles_q_bg -= q_inj_nodes`) to represent the stationary image/counter-charge left behind on the PEC cathode, and then calls `ParticleSolver._backpush_injected_slice(sp, slice(n_before, n_after), dt, t_n)` to shift the newly emitted particles' proper velocities by $-\Delta t / 2$ to the staggered leapfrog level $\mathbf{u}_p^{n-1/2}$ before the species loop advances $\mathbf{u}^{n-1/2} \to \mathbf{u}^{n+1/2}$ and $\mathbf{x}^n \to \mathbf{x}^{n+1}$ over step $n$.
   - Consequently, both `inj.inject(...)` and `_backpush_injected_slice(...)` read the grid electric field at **integer time level $t_n = n\Delta t$**, i.e. $\mathbf{E}^n$.

3. **Boundary half-cell Gauss pillbox reconstruction of $E_z(z_{\min}^+)$**:
   - On the staggered FIT grid, `solver.E[i, j, 0, "z"]` resides at the primary edge midpoint $z_{1/2} = z_{\min} + \frac{1}{2}\Delta z_0$ at transverse primal node $(x_i, y_j)$, whereas the cathode surface is at node $k = 0$ ($z = z_{\min}$).
   - Applying discrete Gauss's law to the boundary dual half-cell pillbox of transverse area $\tilde{A}_z[i, j]$ and longitudinal extent $[z_{\min}, z_{\min} + \frac{1}{2}\Delta z_0]$ enclosing the interior side of cathode node $(i, j, 0)$ gives the jump between the surface normal field $E_z(x_i, y_j, z_{\min}^+)$ immediately inside the vacuum gap and the staggered edge field $E_z[i, j, 0]^n$:
     ```math
     \varepsilon_0 \tilde{A}_z[i, j]\left(E_z[i, j, 0]^n - E_z(x_i, y_j, z_{\min}^+)\right) = q_0^n[i, j],
     ```
     where $q_0^n[i, j]$ [C] is the linear Cloud-in-Cell ($p = 1$, `shape=1`) space charge assigned to cathode node $(i, j, 0)$ by active particles currently in the first longitudinal cell $\zeta_p \in [0, 1)$, computed via `grid_map.to_logical(x_p, y_p, z_p)` and `bspline_weights_1d(..., order=1, staggered=False)` so that graded transverse and longitudinal meshes are supported:
     ```math
     q_0^n[i, j] = \sum_{p:\;\zeta_p \in [0, 1)} q_s w_p\,W_x^{(1)}(\xi_p - i)\,W_y^{(1)}(\eta_p - j)\,(1 - \zeta_p), \qquad
     E_z(x_i, y_j, z_{\min}^+) = E_z[i, j, 0]^n - \frac{q_0^n[i, j]}{\varepsilon_0 \tilde{A}_z[i, j]}.
     ```
     Because the boundary half-cell pillbox derivation uses the two-point CIC nodal partition $1 = (1 - \zeta_p) + \zeta_p$ on $[z_{\min}, z_{\min} + \Delta z_0]$, `_cathode_node_charge()` requires `psolver.shape == 1` and raises `NotImplementedError` if attached to a `ParticleSolver` with `shape != 1`.
   - For a species of charge $q_s$ (with $q_s = -e < 0$ for electrons), the inward-pulling normal field magnitude that accelerates particles off the cathode into the $+z$ domain is
     ```math
     E_n[i, j] = \max\!\left(-\operatorname{sgn}(q_s)\,E_z(x_i, y_j, z_{\min}^+),\; 0\right) \qquad [\text{V/m}].
     ```
   - Subtracting the half-cell nodal charge term $q_0^n / (\varepsilon_0 \tilde{A}_z)$ is essential: while an emitted particle sits in $[z_{\min}, z_{\min} + \frac{1}{2}\Delta z_0]$, Esirkepov current deposition has screened $E_z[i, j, 0]$ by only fraction $\zeta_p$, whereas $q_0^n[i, j]$ carries the remaining unscreened fraction $1 - \zeta_p$ on node $k = 0$. Immediately after `SpaceChargeLimitedEmitter.inject(t, dt)`, $q_0[i, j]$ increases by $\varepsilon_0 E_n[i, j] \tilde{A}_z[i, j]$ and drives $E_z(x_i, y_j, z_{\min}^+) \to 0$ on every emitting node to machine round-off (an algebraic identity of the emitter definition), while independently the cathode-plane dual electric flux minus the deposited cathode nodal charge $(\tilde{\mathbf{S}}\tilde{\mathbf{d}})_{i, j, 0} - q_{0,\text{deposit}}[i, j]$ (the residual PEC surface charge computed via `compute_dual_divergence_d` and `deposit_charge`) also vanishes to machine round-off.

4. **Fixed anode-to-cathode voltage enforcement (`maintain_voltage`) and energy balance in DC planar diodes**:
   - In a pure time-domain electromagnetic FIT solver with PEC plates at $z_{\min}$ and $z_{\max}$ and no external circuit source, transit current $\mathbf{J}_z$ across the gap discharges the initial vacuum electric field $E_z^0 = -V / d$ as an open-circuit parallel-plate capacitor ($\frac{\mathrm{d}V_{\text{gap}}}{\mathrm{d}t} = -\frac{1}{C_{\text{gap}}}\int J_z\,\mathrm{d}A$).
   - Passing `voltage=V` initializes a uniform longitudinal electric field $E_z = -V / d$ across the gap of length $d = z_{\max} - z_{\min}$ at construction if and only if `solver.E` is currently zero (identically on CPU and GPU). By default, `maintain_voltage=False` so the emitter never alters the interior field evolution automatically.
   - When `maintain_voltage=True` is explicitly enabled (restricted to planar periodic-transverse diodes with `bc_low/high[0, 1]` in `{"periodic", "bloch"}`, PEC anode `bc_high[2]` in `{"pec", "electric"}`, and no embedded STL solids or solid conductors, raising `ValueError` if `use_stl=True`, `use_conductors=True`, `grid.stl_solids` / `grid.sheets` are present, or any longitudinal gap edge has `ieps_z == 0`), `_enforce_gap_voltage()` models an **ideal external voltage source** holding the area-averaged potential difference
     ```math
     V_{\text{curr}} = -\frac{1}{A_{\text{domain}}}\int_{\Omega} E_z\,\mathrm{d}V = V
     ```
     by applying a single spatially uniform longitudinal shift $\Delta E_z = -(V - V_{\text{curr}}) / d$ across the entire physical domain. Because $\Delta E_z$ is independent of $(x, y, z)$, it adds identically zero $\nabla \times \mathbf{E}$ and leaves discrete Gauss's law $\tilde{\mathbf{S}}\tilde{\mathbf{d}} = \mathbf{q}$ unchanged at all interior nodes $1 \le k \le N_z - 1$ to machine round-off. At the PEC boundary nodes $k = 0$ (cathode) and $k = N_z$ (anode), $\Delta E_z$ modifies the boundary electric flux by $\pm\varepsilon_0 \Delta E_z \tilde{A}_z$ (representing the surface charge delivered to the plates by the external voltage source); accordingly, when `maintain_voltage=True` is active, `gauss_residual(solver, species)` evaluates discrete Gauss's law on the interior vacuum nodes $1 \le k \le N_z - 2$ (of the `Nz`-sized solver array, a subset of $1 \le k \le N_z - 1$) and does not check the cathode boundary node $k = 0$.
   - Physically, the shift $\Delta E_z$ over step $\Delta t$ corresponds to an external circuit return current density $J_{\text{ext}} = \varepsilon_0\,\Delta E_z / \Delta t$ and injects electrostatic field energy according to the **algebraic identity**
     ```math
     \delta W_{\text{src}} = \frac{1}{2}\varepsilon_0 \int_{\Omega}\left[(E_z + \Delta E_z)^2 - E_z^2\right]\mathrm{d}V = -\varepsilon_0 A_{\text{domain}}\,\Delta E_z\,\frac{V + V_{\text{curr}}}{2} = \Delta W_{\text{field}},
     ```
     which equals the exact single-clamp change in gap electrostatic field energy $\Delta W_{\text{field}}$ to machine round-off for any 3D field $E_z(x, y, z)$ (an algebraic identity of the quadratic field energy difference) and is accumulated in `emitter.voltage_source_work` [J]. Over any steady-state window $[t_1, t_2]$ in the V6 planar diode, the total work supplied by the voltage source and injected particle kinetic energy closes against the kinetic energy absorbed at the anode (`absorbed_energy["z_high"]`), the kinetic energy absorbed back at the cathode (`absorbed_energy["z_low"]`), the change in kinetic energy of particles in flight in the gap ($\Delta K_{\text{gap}} = K_{\text{gap}}(t_2) - K_{\text{gap}}(t_1)$), and the change in gap electromagnetic field energy ($\Delta W_{\text{field}} = W_{\text{field}}(t_2) - W_{\text{field}}(t_1)$):
     ```math
     \Delta W_{\text{in}} = \Delta W_{\text{src}} + \Delta K_{\text{inj}} = \Delta K_{\text{anode}} + \Delta K_{\text{cathode}} + \Delta K_{\text{gap}} + \Delta W_{\text{field}} + \mathcal{O}\!\left(\frac{\Delta z}{d}\right).
     ```
     Note the $\mathcal{O}(\Delta t)$ leapfrog endpoint mismatch at the window boundaries $t_1$ and $t_2$: in-flight particle kinetic energy $K_{\text{gap}}$ is evaluated at half-integer velocity time level $\mathbf{u}^{n+1/2}$, whereas the gap field energy $W_{\text{field}}$ is evaluated at integer electric-field time level $\mathbf{E}^{n+1}$. Across the window, the relative energy-closure residual is bounded at each resolution by the **semi-empirical** first-order bound
     ```math
     \frac{|\Delta W_{\text{out}} - \Delta W_{\text{in}}|}{\Delta W_{\text{in}}} \le \frac{\frac{1}{6} + \frac{4}{3}\,\text{CFL}\,(v_{\max}/c)}{N_z},
     ```
     built from the sum of two $\mathcal{O}(N_z^{-1})$ estimates: (i) $\frac{1}{6 N_z}$ from the boundary half-cell linear gather clipping $-\frac{1}{8}(|E_z(d)| - |E_z(0)|)\Delta z / V = -\frac{1}{6}/N_z$ between the piecewise-linear `gather_cic` work integral across $[0, d]$ and the clamped potential $V = -\sum_{k=0}^{N_z-1} E_z[k]\Delta z$ (using the Child–Langmuir endpoint fields $|E_z(d)| = \frac{4}{3}V / d$ and $|E_z(0)| = 0$), and (ii) $\frac{4}{3}\,\text{CFL}\,(v_{\max}/c)/N_z$ from the single-step leapfrog anode-crossing overshoot $|E_z(d)|\,v_{\max}\Delta t / V$ with $\Delta t = \text{CFL}\,\Delta z / c$. Across $N_z \in \{12, 24, 48\}$, the energy residual converges with theoretical first-order spatial rate $p_{\text{energy,th}} = 1$ (tested against the empirical three-grid order band $p_{\text{energy}} \in [0.75, 1.40]$).
   - Under MPI longitudinal $z$-slab decomposition (`use_mpi=True`), `_gap_d`, `_Nz_phys`, and `_dz_vec` represent only the local rank's slab; passing `voltage != None`, `maintain_voltage=True`, or querying `emitter.gap_d` raises `NotImplementedError` on every rank.

##### 2. GPU execution, emitter zero-host-sync design, and zero-weight macroparticle handling

When `solver.use_gpu` or `species.on_gpu` is `True`, all surface emitters operate on CuPy device arrays (`xp = cupy`, requiring **CuPy $\ge 13$** so `cp.add.at` is available for unbuffered scatter-addition in `_cathode_node_charge()`) and **the emitter itself adds no host-device synchronization** (`cp.ndarray.get`, `float(d_arr)`, or host boolean branches) inside `inject(t, dt)`:

1. **Direct device field view**: To avoid the host copy performed by `Field.__getitem__` when indexing a single slice on GPU, `_SurfaceEmitterBase._ez_3d_view()` reshapes the underlying device slice `solver.E.array[2*N : 3*N]` in Fortran order directly on `xp`.
2. **Fixed-count device injection and solver-side compaction sync**: At every active GPU step, `inject(t, dt)` appends a fixed deterministic count of $N_{\text{emit}} = N_{\text{nodes}} \times M$ macroparticles using preallocated device coordinate/velocity buffers (`_x_emit, _y_emit, _z_emit, _ux_emit, _uy_emit, _uz_emit`) and device-computed weights
   ```math
   w_{\text{node}}[i, j] = \frac{|q_{\text{node}}[i, j]|}{|q_s|\,M}.
   ```
   Cumulative `injected_charge`, `injected_energy`, and `voltage_source_work` are accumulated in 0-D device arrays wrapped by `_DeviceScalar`, which supports in-place device addition without synchronizing the CUDA stream and converts to a Python `float` only when explicitly inspected on the host. Note that at the solver call site (`wakis/particles/solver.py` ~l.2373), `ParticleSolver._mid_step_hook_gpu()` queries `n_before = inj.species.n_particles` before calling `inj.inject(t_n, dt)`; when boundary absorption on the preceding step sets `species._n_dirty_gpu = True`, reading `species.n_particles` performs a 1-scalar device-to-host sync to resolve the compacted particle count. The emitter itself introduces no additional host syncs.
3. **Zero-weight macroparticles on CPU vs GPU and boundary compaction behavior**:
   - **CPU (`on_gpu=False`)**: When every emitting node has zero or retarding field ($w_p = 0$ for all $p$, e.g. $E_z \equiv 0$), `inject(t, dt)` skips `species.add_particles` and returns `0`, leaving `species.n_particles == 0` and preventing zero-weight particle pile-up at $z = z_{\min}$ when $E \equiv 0$.
   - **GPU (`on_gpu=True`)**: To avoid a device-to-host boolean sync (`cp.any(w_emit > 0)`), `inject(t, dt)` appends all $N_{\text{emit}}$ slots on every active step and assigns $w_p = 0$ on nodes where $E_n[i, j] \le 0$ (so `species.n_particles` increases by $N_{\text{emit}}$ on GPU vs `0` on CPU when all weights are zero, while total emitted charge is identically `0.0` on both). Each zero-weight particle occupies $56\text{ B}$ in the `Species` SoA arrays ($64\text{ B}$ when `track_ids=True`, or $192\text{–}224\text{ B}$ including preallocated GPU scratch buffers) and participates in `gather_and_push_kernel` and `deposit_esirkepov_kernel`, contributing $q_s w_p = 0$ to `Wx, Wy, Wz` and zero electromagnetic self-field.
   - **Compaction behavior**: The solver's boundary stream compaction (`ParticleBoundaries.apply` on CPU and `compact_scatter_kernel` in `wakis/particles/gpu_kernels.py` on GPU) filters particles strictly by **spatial domain/obstacle absorption** (`keep_mask`) and **does not** automatically drop in-domain particles solely because $w_p = 0$. When the cathode field is strictly retarding ($E_z(z_{\min}^+) > 0$ for electrons) and particles are emitted with $u_z = 0$ at $z = z_{\min}$, the retarding electric half-kick pushes those zero-weight particles toward $z < z_{\min}$ on the following step, where the PEC boundary condition at `z_low` absorbs and compacts them out of `Species` automatically. If the surface field on GPU is identically zero ($E_z \equiv 0$) with $u_z = 0$, zero-weight particles remain stationary at $z = z_{\min}$ and accumulate at $N_{\text{emit}}$ slots per step until pulled inward or explicitly compacted via `species.keep(species.w > 0)`.

##### 3. Physical emission models and derivations

###### 3.1 `SpaceChargeLimitedEmitter` (Gauss-law emission) and the Child–Langmuir law

At each time step, `SpaceChargeLimitedEmitter` emits from each active cathode node $(i, j)$ the charge magnitude that drives the normal electric field immediately outside the cathode surface to zero:
```math
|q_{\text{node}}[i, j]| = \begin{cases}
\varepsilon_0 E_n[i, j]\,\tilde{A}_z[i, j], & E_n[i, j] > 0, \\
0, & E_n[i, j] \le 0.
\end{cases}
```
Macroparticles are initialized at $(x_i, y_j, z_{\min})$ with proper velocity $\mathbf{u} = (0, 0, u_{\text{th}})$, where `thermal_u` ($u_{\text{th}} \ge 0$, default `0.0`) provides an optional small longitudinal launch velocity.

**Derivation of convergence to space-charge-limited flow** [Child, 1911; Langmuir, 1913]:
In a 1D planar diode of gap $d$ along $z \in [0, d]$ with cathode potential $\phi(0) = 0$ and anode potential $\phi(d) = V > 0$, injected charge sheets accumulate near $z = 0^+$ until the cathode surface field is fully screened, $E_z(0^+) = -\left.\frac{\mathrm{d}\phi}{\mathrm{d}z}\right|_{z=0^+} = 0$. In the non-relativistic electrostatic steady state ($\frac{\partial}{\partial t} = 0$, $e V \ll m_s c^2$) with cold emission ($v(0) = 0$):
1. Conservation of single-particle energy gives $\frac{1}{2} m_s v(z)^2 = |q_s|\,\phi(z)$, or $v(z) = \sqrt{\frac{2|q_s|\phi(z)}{m_s}}$.
2. Steady continuity $\frac{\mathrm{d}J_z}{\mathrm{d}z} = 0$ with current density magnitude $J = |\rho(z)|\,v(z)$ gives the space-charge density $\rho(z) = -\operatorname{sgn}(q_s)\frac{J}{v(z)} = -\operatorname{sgn}(q_s) J \sqrt{\frac{m_s}{2|q_s|\phi(z)}}$.
3. Substituting $\rho(z)$ into 1D Poisson's equation $\frac{\mathrm{d}^2\phi}{\mathrm{d}z^2} = -\frac{\rho(z)}{\varepsilon_0}$ for electrons ($q_s = -e < 0$, $\rho < 0$) yields
   ```math
   \frac{\mathrm{d}^2\phi}{\mathrm{d}z^2} = \frac{J}{\varepsilon_0}\sqrt{\frac{m_s}{2|q_s|}}\,\phi(z)^{-1/2}.
   ```
4. Multiplying by $2\frac{\mathrm{d}\phi}{\mathrm{d}z}$ and integrating from $z = 0$ using the Gauss-law space-charge-limited boundary conditions $\phi(0) = 0$ and $\frac{\mathrm{d}\phi}{\mathrm{d}z}(0) = -E_z(0^+) = 0$ gives
   ```math
   \left(\frac{\mathrm{d}\phi}{\mathrm{d}z}\right)^2 = \frac{4 J}{\varepsilon_0}\sqrt{\frac{m_s}{2|q_s|}}\,\phi(z)^{1/2}
   \quad\Longrightarrow\quad
   \phi^{-1/4}\frac{\mathrm{d}\phi}{\mathrm{d}z} = 2\sqrt{\frac{J}{\varepsilon_0}}\left(\frac{m_s}{2|q_s|}\right)^{1/4}.
   ```
5. Integrating a second time from $z = 0$ to $z$ and enforcing $\phi(d) = V$ yields the Child–Langmuir current density `child_langmuir_current_density(voltage, gap)` and steady-state profiles:
   ```math
   J_{\text{CL}} = \frac{4\varepsilon_0}{9}\sqrt{\frac{2|q_s|}{m_s}}\,\frac{V^{3/2}}{d^2}, \qquad
   \phi_{\text{CL}}(z) = V\left(\frac{z}{d}\right)^{4/3}, \qquad
   \rho_{\text{CL}}(z) = -\frac{4\varepsilon_0 V}{9 d^2}\left(\frac{z}{d}\right)^{-2/3}.
   ```

**Weakly relativistic correction** [Jory & Trivelpiece, 1969]:
Because the `ParticleSolver` pusher uses relativistic Boris kinematics $\gamma(z) = 1 + \frac{|q_s|\phi(z)}{m_s c^2} = 1 + u(z)^2/c^2$ with $v(z)/c = \frac{\sqrt{\gamma^2 - 1}}{\gamma} = \sqrt{\frac{2|q_s|\phi}{m_s c^2}}\left(1 - \frac{3}{8}\frac{|q_s|\phi}{m_s c^2} + \mathcal{O}(\theta^2)\right)$ where $\theta = \frac{|q_s| V}{m_s c^2}$, integrating $\frac{\mathrm{d}^2\phi}{\mathrm{d}z^2} = \frac{J}{\varepsilon_0 v(\phi)}$ twice from $z = 0$ to $z = d$ gives the leading weakly relativistic Jory–Trivelpiece correction:
```math
\frac{J_{\text{rel}}}{J_{\text{CL}}} = 1 - \frac{3}{28}\,\frac{|q_s|\,V}{m_s c^2} + \mathcal{O}\!\left(\left(\frac{|q_s|\,V}{m_s c^2}\right)^2\right).
```
For non-relativistic diode voltages $\theta = |q_s| V / (m_s c^2) \ll 1$ (printed at run time by `pytest tests/test_086_particles_emission.py -v -s`), the relativistic shift $-\frac{3}{28}\theta$ is more than an order of magnitude smaller than the first-order spatial discretization error $\mathcal{O}(\Delta z / d)$ on coarse-to-medium particle-in-cell grids ($N_z \le 48$).

**Two-term $\mathcal{O}((\Delta z / d)^{2/3}) + \mathcal{O}(\Delta z / d)$ spatial convergence model and Richardson extrapolation** [Birdsall & Langdon, 1991, Ch. 16; Watrous et al., 2001]:
The leading $\mathcal{O}((\Delta z / d)^{2/3})$ current error is **spatial** (not $\Delta t$-driven) and arises from the finite-grid discretization of the singular Child–Langmuir cathode boundary layer ($\phi_{\text{CL}}(z) = V(z/d)^{4/3}$, $E_{z,\text{CL}}(z) = -\frac{4V}{3d}(z/d)^{1/3} \propto z^{1/3}$, $\rho_{\text{CL}}(z) \propto z^{-2/3}$) across the first cell $z \in [0, \Delta z]$:
1. **(a) $J$ is linearly sensitive to the velocity at the end of the first cell ($z = \Delta z$)**: Treat the flow beyond the first cell ($z \ge \Delta z$) as Child–Langmuir flow with zero entry field and entry kinetic energy $|q_s| V_0 = \frac{1}{2} m_s v_1^2$ (with total kinetic-energy potential $\tilde{\phi} = \phi + V_0$ and $v_{\max} = \sqrt{2|q_s|V / m_s}$). The first integral of Poisson's equation is
   ```math
   \left(\frac{\mathrm{d}\phi}{\mathrm{d}z}\right)^2 = \frac{4 J}{\varepsilon_0}\sqrt{\frac{m_s}{2|q_s|}}\left(\tilde{\phi}^{1/2} - V_0^{1/2}\right),
   ```
   which integrates across the gap to give
   ```math
   \frac{J}{J_{\text{CL}}} \approx 1 + 3\sqrt{\frac{V_0}{V}} = 1 + 3\,\frac{v_1}{v_{\max}}.
   ```
   A velocity error $\delta v_1$ at $z = \Delta z$ therefore produces a linear relative current shift $\delta J / J_{\text{CL}} \approx 3\,\delta v_1 / v_{\max}$. In continuum Child–Langmuir flow, $v(\Delta z) / v_{\max} = \sqrt{\phi_{\text{CL}}(\Delta z)/V} = (\Delta z / d)^{2/3}$.
2. **(b) $\delta v_1 / v_1$ is the same at every spatial resolution**: Near the cathode the electric field follows the power law $E_z(z) \propto z^{1/3}$. Normalized by $E_z(\Delta z)$ in terms of the logical coordinate $\zeta = z / \Delta z \in [0, 1]$, the Cloud-in-Cell gathered field across the first cell has a shape that does not depend on $\Delta z$: $E_{z,\text{gathered}}(\zeta) = (\frac{1}{2} + \zeta)\,E_z[0]$ on $\zeta \in [0, 1/2)$ (because the exterior stencil edge $k = -1$ is masked on the PEC boundary), then linear up to $E_z[1]$ on $\zeta \in [1/2, 1]$, with resolution-independent ratios
   ```math
   \frac{E_z[0]}{E_z(\Delta z)} = 2^{-1/3}, \qquad \frac{E_z[1]}{E_z(\Delta z)} = \left(\frac{3}{2}\right)^{1/3}.
   ```
   Because this normalized profile is independent of $\Delta z$, the relative exit-velocity error $\delta v_1 / v_1$ is constant across resolutions, giving
   ```math
   e_{2/3}(\Delta z) = 3\,\left(\frac{\delta v_1}{v_1}\right)\left(\frac{\Delta z}{d}\right)^{2/3} = a\left(\frac{\Delta z}{d}\right)^{2/3}.
   ```
3. **(c) The cathode-field route gives the same order**: Equivalently, a residual first-cell field error $E_c \propto E_z(\Delta z) \propto (\Delta z / d)^{1/3}(V / d)$ enters the first integral $(\mathrm{d}\phi / \mathrm{d}z)^2 - E_c^2 = \frac{4J}{\varepsilon_0}\sqrt{\frac{m_s}{2|q_s|}}\,\phi^{1/2}$ quadratically as $(E_c d / V)^2$, which is again $\mathcal{O}((\Delta z / d)^{2/3})$.
4. **Limits of the argument**: The spatial order $(\Delta z / d)^{2/3}$ is derived, but the sign and the coefficient $a$ are not: feeding the exact continuum Child–Langmuir field $E_z[0] = 2^{-1/3} E_{\text{CL}}(\Delta z)$ and $E_z[1] = (3/2)^{1/3} E_{\text{CL}}(\Delta z)$ through the piecewise-linear CIC gather yields a first-cell work integral $(\frac{3}{4} 2^{-1/3} + \frac{1}{8}(3/2)^{1/3})|E_{\text{CL}}(\Delta z)|\Delta z < \frac{3}{4}|E_{\text{CL}}(\Delta z)|\Delta z = \phi_{\text{CL}}(\Delta z)$, i.e. a velocity deficit ($\delta v_1 / v_1 < 0$), whereas the measured self-consistent bias is positive ($a > 0$) because the discrete space-charge density and edge fields adjust self-consistently in the first cell. Thus $a$ stays fitted, with $\delta v_1 / v_1 = a / 3$ (both $a$ and $\delta v_1 / v_1$ are printed at run time by `pytest tests/test_086_particles_emission.py -v -s`).
5. **Effect of the $-\Delta t / 2$ leapfrog back-push on emitted particles and the first-cell velocity error**:
   - When a cold macroparticle ($u_z(t_n) = 0$) is emitted at the cathode plane $z_p^n = z_{\min} = 0$, the Cloud-in-Cell field gather at $\zeta = 0$ evaluates $E_{z,\text{gathered}}(0) = \frac{1}{2} E_z[0]^n$ (since the exterior edge $k = -1$ is masked on the PEC boundary), corresponding to birth acceleration $a_0 = \frac{q_s E_{z,\text{gathered}}(0)}{m_s} = \frac{|q_s|\,|E_z[0]^n|}{2 m_s} > 0$.
   - **Without** the $-\Delta t / 2$ back-push (pre-P4a emission behaviour), the newly emitted particle entered the species loop with $u_z^{n-1/2} = 0$ and received a full-step impulse in its first push,
     ```math
     u_{z,\text{no-backpush}}^{n+1/2} = \frac{q_s E_{z,\text{gathered}}(0)\,\Delta t}{m_s} = a_0\,\Delta t, \qquad \Delta z_p^{(1),\text{no-backpush}} = a_0\,(\Delta t)^2,
     ```
     over-accelerating the particle by $+\frac{1}{2} a_0 \Delta t$ relative to the exact half-step velocity at $t_{n+1/2}$.
   - **With** `_backpush_injected_slice()` applied to all injectors, the $-\Delta t / 2$ back-push sets $u_z^{n-1/2} = -\frac{1}{2} a_0 \Delta t$ at $z_p^n = 0$, so the subsequent full-step $+\Delta t$ push in the species loop yields the leapfrog-consistent half-step kick and exact constant-acceleration first-step displacement from rest:
     ```math
     u_z^{n+1/2} = u_z^{n-1/2} + a_0\,\Delta t = \frac{1}{2}\,a_0\,\Delta t = \frac{q_s E_{z,\text{gathered}}(0)\,\Delta t}{2 m_s}, \qquad \Delta z_p^{(1)} = \frac{1}{2}\,a_0\,(\Delta t)^2.
     ```
   - Across the first cell $z \in [0, \Delta z]$, replacing the full-step initial kick $a_0\Delta t$ with the half-step kick $\frac{1}{2} a_0\Delta t$ removes the spurious initial velocity excess $\delta v_0 = -\frac{1}{2} a_0\Delta t$ (equivalent to a half-step trajectory delay $\Delta t / 2$ over the first-cell transit time $t_1 = T(\Delta z / d)^{1/3} = \frac{3d}{v_{\max}}(\Delta z / d)^{1/3}$). Using $|E_z[0]| \sim 2^{-1/3} |E_{\text{CL}}(\Delta z)| = \frac{4}{3} 2^{-1/3} \frac{V}{d}(\Delta z / d)^{1/3}$, $v_{\max}^2 = 2|q_s|V / m_s$, and $\Delta t = \text{CFL}\,\Delta z / c$, the resulting change in the first-cell exit velocity $v_1 = v_{\max}(\Delta z / d)^{2/3}$ scales as
     ```math
     \frac{\delta v_{1,\text{backpush}}}{v_1} \sim -\frac{a_0\,\Delta t}{2 v_1} = -\frac{2^{-1/3}}{6}\,\text{CFL}\left(\frac{v_{\max}}{c}\right)\left(\frac{\Delta z}{d}\right)^{2/3} = \mathcal{O}\!\left(n_1^{-1}\right),
     ```
     and via $\delta J / J_{\text{CL}} \approx 3\,\delta v_1 / v_{\max} = 3(\delta v_1 / v_1)(\Delta z / d)^{2/3}$ shifts the relative steady current error $e(\Delta z) = (J_{\text{steady}}(\Delta z) - J_{\text{CL}}) / J_{\text{CL}}$ by
     ```math
     \Delta e_{\text{backpush}}(\Delta z) = 3\,\frac{\delta v_{1,\text{backpush}}}{v_{\max}} \sim -\frac{2^{-1/3}}{2}\,\text{CFL}\left(\frac{v_{\max}}{c}\right)\left(\frac{\Delta z}{d}\right)^{4/3} = \mathcal{O}\!\left(\text{CFL}\left(\frac{v_{\max}}{c}\right)\left(\frac{\Delta z}{d}\right)^{4/3}\right).
     ```
   - Because $\Delta e_{\text{backpush}}(\Delta z)$ enters at higher order $\mathcal{O}((\Delta z / d)^{4/3})$ (decreasing by a factor of $2^{4/3}$ per grid doubling) and is suppressed by $\text{CFL}\,(v_{\max}/c) \ll 1$, the asymptotic leading spatial order $(\Delta z / d)^{2/3}$ is unchanged, while at any finite $N_z$ the steady current $J(N_z)$ is slightly lower (closer to $J_{\text{CL}}$) and the two-term coefficients $(a, b)$ fitted on the finite pair $N_z \in \{12, 24\}$ shift slightly by absorbing the $\mathcal{O}((\Delta z / d)^{4/3})$ change. Writing the change as $\Delta e = c\,h^{4/3}$ with $h = \Delta z / d$ and $x = h^{1/3}$, the two-term basis $\{h^{2/3}, h\} = \{x^2, x^3\}$ fitted at the two grids $x_1, x_2$ absorbs it as $\Delta a = -c\,x_1 x_2$ and $\Delta b = c\,(x_1 + x_2)$ (the unique solution of $\Delta a\,x_i^2 + \Delta b\,x_i^3 = c\,x_i^4$, $i = 1, 2$). For $N_z \in \{12, 24\}$ this gives $\Delta b / \Delta a = -(x_1 + x_2)/(x_1 x_2) \approx -5$: a small $c < 0$ shifts $b$ several times more than $a$, so a visible change in $b$ alone is the expected signature of the back-push, not a change of the leading order.

In addition, the regular first-order spatial field and midpoint quadrature bias across the concave $E_{z,\text{CL}}(z) = -\frac{4 V}{3 d}(z / d)^{1/3}$ profile contributes a linear term $b\,(\Delta z / d)$. Combining both spatial terms yields the physical two-term relative current-error expansion
```math
e(\Delta z) = \frac{J_{\text{steady}}(\Delta z) - J_{\text{CL}}}{J_{\text{CL}}} = a\left(\frac{\Delta z}{d}\right)^{2/3} + b\left(\frac{\Delta z}{d}\right) + \mathcal{O}\!\left(\left(\frac{\Delta z}{d}\right)^{4/3}\right).
```
Because $e(\Delta z)$ is a sum of $(\Delta z / d)^{2/3}$ and $(\Delta z / d)^1$ terms with $a, b > 0$, the product $N_z\,e(\Delta z) = a\,N_z^{1/3} + b$ is **not** constant but increases with $N_z$, and the effective three-grid convergence order $p_{\text{fit}}$ on a finite mesh triplet lies in the derived physical band
```math
p_{\text{fit}} \in \left[\frac{2}{3},\; 1\right].
```
Fitting $(a, b)$ on the coarser pair $N_z \in \{12, 24\}$ predicts the finest-grid error $e_{\text{pred}}(48) = a(1/48)^{2/3} + b(1/48) = (2^{-2/3} + 2^{-1})\,e(24) - 2^{-5/3}\,e(12)$, which is verified in `tests/test_086_particles_emission.py` against the measured $e(48)$ within the propagated statistical standard error $\sqrt{\sigma_{e,48}^2 + (2^{-2/3} + 2^{-1})^2\sigma_{e,24}^2 + (2^{-5/3})^2\sigma_{e,12}^2}$. The primary continuum-limit validation is Richardson extrapolation at the fitted order $p = p_{\text{fit}}$:
```math
J_{\infty} = J_{48} + \frac{J_{48} - J_{24}}{2^p - 1},
```
where $|J_{\infty} - J_{\text{CL}}|$ is asserted to lie within $\text{tol} = |J_{\infty} - J_{\infty,\text{2term}}| + \sigma_{J_{\infty}}$, combining the model spread $|J_{\infty} - J_{\infty,\text{2term}}|$ between the single-$p$ and two-term extrapolations with the per-grid statistical errors `J_stat_err` propagated through the factor $r_p = 1 / (2^p - 1)$ as $\sigma_{J_{\infty}} = \sqrt{(1 + r_p)^2\sigma_{48}^2 + r_p^2\sigma_{24}^2}$ (with each term printed at run time by `pytest tests/test_086_particles_emission.py -v -s`).
- **Experimental confirmation via fixed-$\Delta z$ CFL halving ($\text{CFL} = 0.95$ vs $\text{CFL} = 0.475$ at $N_z = 24$)**: This experiment confirms that the $a(\Delta z / d)^{2/3}$ term is spatial rather than $\Delta t$-driven. In continuum Child–Langmuir flow, a cold particle follows the cubic trajectory $z(t) = d(t/T)^3$ ($T = 3d / v_{\max}$) and crosses the first cell in time $t_1 = T(\Delta z / d)^{1/3}$, taking $n_1 = t_1 / \Delta t = \frac{3c}{\text{CFL}\,v_{\max}}(d / \Delta z)^{2/3}$ steps; if the $(\Delta z / d)^{2/3}$ error came from $\Delta t$ (as $1/n_1 \propto \text{CFL}\,(\Delta z / d)^{2/3}$), halving $\text{CFL}$ at fixed $\Delta z$ would halve the $a$-term $e(\Delta z) - b(\Delta z / d)$. Running $N_z = 24$ at $\text{CFL} = 0.95$ and $\text{CFL} = 0.475$ in `tests/test_086_particles_emission.py` shows instead that the steady current is identical to 6 digits and $e(\Delta z)$ is invariant within statistical/round-off error (reported as a `FINDING` in the test output), because $z(t) = d(t/T)^3$ is a smooth polynomial in $t$ and $n_1 \gg 1$ time steps already resolve the first-cell crossing at non-relativistic $v_{\max}/c \ll 1$.

Both the anode current diagnostic (calibrated against fixed-current injection via `BeamInjector` at $0.9\,J_{\text{CL}}$, where `absorbed_charge` is zero on every boundary face except `z_high` and $J_{\text{anode}} = 0.9\,J_{\text{CL}}$ within statistical error) and the space-charge-limited diode run for $\ge 8$ space-charge-limited transits ($N_{\text{tr}} = 10$, $T = 3 d / v_{\max}$) with primary averaging window $[n_{\text{steps}} // 2, n_{\text{steps}}]$. Stationarity is verified using **disjoint** windows—asserting that the two disjoint halves $[0.50\,n_{\text{steps}}, 0.75\,n_{\text{steps}})$ and $[0.75\,n_{\text{steps}}, n_{\text{steps}})$ of the primary window agree within $\sqrt{\operatorname{Var}(J_1)/N_1 + \operatorname{Var}(J_2)/N_2 + (J / N_{\text{win}})^2}$, and that the disjoint early window $[0.30\,n_{\text{steps}}, 0.50\,n_{\text{steps}})$ agrees with $[0.50\,n_{\text{steps}}, n_{\text{steps}})$ within their combined uncorrelated standard error (whereas comparing nested suffix windows $[f_w n_{\text{steps}}, n_{\text{steps}})$ for $f_w \in \{0.30, 0.40, 0.50, 0.60, 0.70\}$ directly against $[0.50\,n_{\text{steps}}, n_{\text{steps}})$ via `hypot(err(f_w), err(0.50))` overstates the uncertainty of their difference because nested suffix windows share the tail of the run and are positively correlated).

**Self-correction of multiplicative single-step charge scaling ($s \in (0, 1)$) vs the `drop_pillbox` numerical gather-trap artefact**:
If a single-step Gauss-law emitter is mutated to emit $|\Delta q^n| = s\,\varepsilon_0 E_n^n \tilde{A}_z$ with a constant factor $s \in (0, 1)$ (e.g. $s = 0.9$), the closed-loop electrostatic boundary condition self-corrects on subsequent steps: in steady state where $|\Delta q^n| / \tilde{A}_z = J\,\Delta t$, the pre-injection surface field equilibrates at $E_n^{\text{steady}} = \frac{J\,\Delta t}{s\,\varepsilon_0} = \frac{J\,\Delta t}{\varepsilon_0} + \frac{1 - s}{s}\frac{J\,\Delta t}{\varepsilon_0}$. The residual unscreened cathode field $E_c = \delta E_n$ relative to the mean diode field $V / d$ is
```math
\frac{\delta E_n}{V / d} = \frac{1 - s}{s}\,\frac{J\,\Delta t}{\varepsilon_0 V / d} = \frac{4}{9}\,\frac{1 - s}{s}\,\frac{v_{\max}\Delta t}{d}.
```
Integrating 1D Poisson's equation $\frac{\mathrm{d}^2\phi}{\mathrm{d}z^2} = \frac{J}{\varepsilon_0}\sqrt{\frac{m_s}{2|q_s|}}\,\phi^{-1/2}$ with a non-zero cathode surface field $-\frac{\mathrm{d}\phi}{\mathrm{d}z}(0^+) = -E_c$ gives $(\mathrm{d}\phi / \mathrm{d}z)^2 - E_c^2 = \frac{4 J}{\varepsilon_0}\sqrt{\frac{m_s}{2|q_s|}}\,\phi^{1/2}$. Because $E_c = 0$ is an extremum of $(\mathrm{d}\phi / \mathrm{d}z)^2$, the cathode-field perturbation to the steady current $J$ is **quadratic** in $E_c d / V$ (so an earlier linear estimate $\mathcal{O}(\delta E_n d / V)$ over-estimates it):
```math
\frac{\Delta J}{J_{\text{CL}}} = \mathcal{O}\!\left(\left(\frac{\delta E_n\,d}{V}\right)^2\right) = \mathcal{O}\!\left(\left(\frac{4}{9}\,\frac{1 - s}{s}\,\frac{v_{\max}\Delta t}{d}\right)^2\right).
```
Because $v_{\max}\Delta t / d = \text{CFL}\,(v_{\max}/c)\,\Delta z / d \ll \Delta z / d$ in a non-relativistic electromagnetic particle-in-cell step, a single-step scaling $s \in (0, 1)$ produces a negligible $\mathcal{O}((v_{\max}\Delta t / d)^2)$ shift that is many orders of magnitude smaller than the $\mathcal{O}(\Delta z / d)$ spatial discretization error and therefore cannot discriminate in a convergence-tolerance test. By contrast, omitting the boundary half-cell pillbox term $-q_0 / (\varepsilon_0 \tilde{A}_z)$ in $E_z(z_{\min}^+) = E_z[i, j, 0] - q_0 / (\varepsilon_0 \tilde{A}_z)$ (`drop_pillbox=True`) triggers a **numerical half-cell gather trap (artefact)**: without $-q_0 / (\varepsilon_0 \tilde{A}_z)$, the emitter reads $E_z[0]$ directly as $E_z(z_{\min}^+)$ and over-emits charge sheets on every step until Esirkepov current deposition from sheets inside $\zeta \in [0, 1/2)$ drives $E_z[0]$ near $0$ (and slightly positive/retarding). Once $E_z[0]$ is held near $0$, any charge inside $[0, \Delta z_0 / 2)$ gathers $E_{z,\text{gathered}}(\zeta) = (\frac{1}{2} + \zeta)\,E_z[0] \approx 0$ (or retarding) and never leaves the first half-cell $[0, \Delta z_0 / 2)$, choking the transmitted anode current to $J_{\text{anode}} = 0$ ($\Delta J_{\text{anode}} / J_{\text{CL}} = -1$) as a discretization artefact of the boundary half-cell gather.

![Anode current density vs time and spatial convergence in the V6 planar Child–Langmuir diode](img/particles_child_langmuir_current_vs_time.png)

![Steady electrostatic potential and space-charge density profiles in the V6 planar Child–Langmuir diode](img/particles_child_langmuir_profiles.png)

###### 3.2 `ThermionicEmitter` (Richardson–Dushman with Schottky barrier lowering)

`ThermionicEmitter` models thermal electron emission over a surface potential barrier reduced by the classical image-charge force (`richardson_dushman_current_density` and `schottky_barrier_lowering`) [Richardson, 1916; Dushman, 1923; Schottky, 1914]:
```math
J_{\text{RD}}(F, T) = \lambda_R A_0 T^2 \exp\!\left(-\frac{\max(W - \Delta W_S(F),\; 0)}{k_B T}\right),
```
where:
- $T > 0$ [K] is the absolute cathode temperature;
- $W = e\,\phi_{\text{eV}} > 0$ [J] is the zero-field material work function (`work_function_eV` in [eV]);
- $A_0 = \frac{4\pi m_e k_B^2 e}{h^3} \approx 1.20173\times 10^6\text{ A m}^{-2}\text{ K}^{-2}$ is the universal Sommerfeld–Richardson constant (`RICHARDSON_A0`);
- $\lambda_R > 0$ [-] is the material-specific Richardson correction factor (`lambda_R`, default `1.0`);
- $\Delta W_S(F)$ [J] is the **Schottky barrier lowering** (`schottky_barrier_lowering`): an electron at distance $z > 0$ from a planar PEC surface experiences the attractive image force $F_{\text{img}}(z) = -\frac{e^2}{16\pi\varepsilon_0 z^2}$ and external pulling force $-e F$ ($F = E_n > 0$), giving potential energy $U(z) = W - \frac{e^2}{16\pi\varepsilon_0 z} - e F z$. Maximizing $U(z)$ with respect to $z$ locates the barrier peak at $z_m = \sqrt{\frac{e}{16\pi\varepsilon_0 F}}$ and lowers the barrier maximum by
  ```math
  \Delta W_S(F) = W - U(z_m) = \sqrt{\frac{e^3 \max(F, 0)}{4\pi\varepsilon_0}} \qquad [\text{J}].
  ```

At each step, `ThermionicEmitter` emits charge $|q_{\text{node}}| = J_{\text{RD}}(E_n, T)\,\tilde{A}_z\,\Delta t$ into nodes with pulling field $E_n > 0$, and emits **identically zero** where $E_n \le 0$ (even though the standalone formula `richardson_dushman_current_density(0.0, ...)` evaluates the non-zero zero-field thermal current $J_{\text{RD}}(0, T) > 0$). Consequently, `ThermionicEmitter` does not inject thermal electrons against a retarding surface field and therefore does not model a **virtual cathode** potential minimum ($\phi_{\min} < 0$ at $z_m > 0$ with $E_z(0^+) > 0$). When `space_charge_limit=True`, the single-step emitted charge is capped by the Gauss-law space-charge limit:
```math
|q_{\text{node}}[i, j]| = \min\!\left(J_{\text{RD}}(E_n[i, j], T)\,\tilde{A}_z[i, j]\,\Delta t,\; \varepsilon_0 E_n[i, j]\,\tilde{A}_z[i, j]\right).
```

###### 3.3 `FowlerNordheimEmitter` (Murphy–Good cold field emission with Forbes 2006 barrier functions)

`FowlerNordheimEmitter` models quantum-mechanical cold field emission through a Schottky–Nordheim image-rounded triangular barrier using the zero-temperature Murphy–Good (1956) equation with the Forbes (2006) analytical approximations for the special barrier functions $v(f)$ and $t(f)$ (`fowler_nordheim_current_density` and `forbes_barrier_functions`) [Fowler & Nordheim, 1928; Murphy & Good, 1956; Forbes, 2006].

Given macroscopic pulling normal field $E_n > 0$ [V/m], geometric field-enhancement factor $\beta_{\text{FE}} > 0$ [-] (`beta_fe`, default `1.0`), and work function $\phi_{\text{eV}} = \phi / e > 0$ [eV] (`work_function_eV`), the local barrier field is $F_{\text{loc}} = \beta_{\text{FE}} E_n$ [V/m] and the dimensionless **scaled barrier field** $f$ is the square of the ratio of the Schottky lowering to the work function:
```math
f = \frac{e^3 F_{\text{loc}}}{4\pi\varepsilon_0 \phi^2} = \left(\frac{\Delta W_S(F_{\text{loc}})}{e\,\phi_{\text{eV}}}\right)^2 \qquad [-].
```
The Murphy–Good emission current density is
```math
J_{\text{FN}}(E_n) = \frac{a_{\text{FN}}\,F_{\text{loc}}^2}{\phi_{\text{eV}}\,t(f)^2} \exp\!\left(-\frac{b_{\text{FN}}\,\phi_{\text{eV}}^{3/2}}{F_{\text{loc}}}\,v(f)\right) \qquad [\text{A/m}^2],
```
with universal first and second Fowler–Nordheim constants (expressed for $\phi_{\text{eV}}$ in [eV] and $F_{\text{loc}}$ in [V/m]):
```math
a_{\text{FN}} = \frac{e^2}{16\pi^2 \hbar} \approx 1.541434\times 10^{-6}\ \text{A eV V}^{-2}, \qquad
b_{\text{FN}} = \frac{4\sqrt{2 m_e e}}{3\hbar} \approx 6.830890\times 10^{9}\ \text{eV}^{-3/2}\ \text{V m}^{-1},
```
and the Forbes (2006) simple good approximations for the principal Schottky–Nordheim barrier function $v(f)$ and pre-exponential function $t(f) = v(f) - \frac{4}{3} f \frac{\mathrm{d}v}{\mathrm{d}f}$:
```math
v(f) = 1 - f + \frac{1}{6}\,f \ln f, \qquad
t(f) = 1 + \frac{f}{9} - \frac{1}{18}\,f \ln f.
```
In terms of the complete elliptic integrals of the first and second kinds $K(m)$ and $E(m)$ (`scipy.special.ellipk(m)` and `scipy.special.ellipe(m)` with parameter $m = k^2 = \frac{2s}{1 + s}$ and $s = \sqrt{1 - f}$ for $0 < f \le 1$), the exact Schottky–Nordheim functions are [Murphy & Good, 1956, Eqs. (55)–(58); Forbes & Deane, 2007]:
```math
v_{\text{exact}}(f) = \sqrt{\frac{1 + s}{2}}\,\left[E(m) - (1 - s)\,K(m)\right], \qquad
t_{\text{exact}}(f) = v_{\text{exact}}(f) - \frac{4}{3} f \frac{\mathrm{d}v_{\text{exact}}}{\mathrm{d}f} = \sqrt{\frac{1 + s}{2}}\,E(m).
```
Across $0 \le y = \sqrt{f} \le 1$, Forbes (2006), *Appl. Phys. Lett.* **89**, 113122 states the following relative-error bounds for Eqs. (189)–(190) against the exact elliptic-integral functions (checked against the paper, `literature/papers/ch08_vacuum_electronics/`):
- For $v(f)$ [Forbes, 2006, p. 113122-1 (abstract) and p. 113122-2, Eq. (5) and Table I]: relative error "better than 0.33%" over $0 \le y \le 1$. Table I lists exact and Eq. (5) values at $y = 0, 0.1, \dots, 1.0$ to five decimals; `tests/test_086_particles_emission.py` reproduces both columns to within the table's rounding. The paper states no absolute bound.
  - **Finding on the continuous $v(f)$ relative error**: On the 9-point Table I grid $y = \sqrt{f} \in \{0.1, 0.2, \dots, 0.9\}$ (`f = y^2`), the exact bound $|v(f) - v_{\text{exact}}(f)| / v_{\text{exact}}(f) \le 0.0033$ holds strictly. However, on a dense continuous grid over $f \in (0, 1)$, the relative error slightly exceeds $0.0033$ inside the inter-grid interval between the Table I points $y = 0.5$ ($f = 0.25$) and $y = 0.6$ ($f = 0.36$) (where the reported window $(0.25, 0.36)$ was chosen after seeing the measured excess interval, whilst satisfying $\le 0.0033$ everywhere outside that window); `tests/test_086_particles_emission.py` asserts the exact $0.0033$ bound on the Table I grid and outside $(0.25, 0.36)$ and reports the continuous peak excess as a `FINDING` at run time (indicating that the paper's $0.33\%$ figure was rounded to two significant digits or evaluated on a discrete grid such as Table I).
- For $t(f)$ [Forbes, 2006, p. 113122-2, Eq. (9)]: relative error "better than 0.4%" over $0 \le y \le 1$. Since $t_{\text{exact}} \le \pi/(2\sqrt{2}) < 10/9$ on $[0, 1]$, this implies the absolute bound $|t(f) - t_{\text{exact}}(f)| \le 0.004 \times \frac{10}{9}$ (our derivation, not stated in the paper).
The identity $t_{\text{exact}}(f) = v_{\text{exact}}(f) - \frac{4}{3} f \frac{\mathrm{d}v_{\text{exact}}}{\mathrm{d}f}$ is cross-checked in `tests/test_086_particles_emission.py` against a central finite difference of $v_{\text{exact}}(f)$ within the derived Taylor + round-off bound from the Schottky–Nordheim differential equation $f(1 - f)v''(f) = \frac{3}{16}v(f)$ [Forbes & Deane, 2007, p. 2913, Eq. (2.8)].

Key analytical limits and over-the-barrier behavior of `forbes_barrier_functions(f)`:
- **Triangular-barrier limit ($f \to 0^+$)**: $\lim_{f \to 0^+} (f \ln f) = 0$, so $v(0) = 1$ and $t(0) = 1$ (inputs $f \le 0$ are clamped to $0$), recovering the unrounded Fowler–Nordheim (1928) triangular barrier formula.
- **Barrier-top limit ($f = 1$) and over-barrier clamping ($f \ge 1$)**: At the critical field $F_{\text{ref}} = \frac{4\pi\varepsilon_0 \phi^2}{e^3}$ where $\Delta W_S(F_{\text{ref}}) = \phi$, the Schottky–Nordheim barrier top drops to the Fermi level and $v(1) = 0$, $t(1) = \frac{10}{9}$, whereas the exact elliptic-integral limit is $t_{\text{exact}}(1) = \frac{\pi}{2\sqrt{2}}$ (from the elliptic-integral form above at $f = 1$, where $s = m = 0$ and $E(0) = \pi/2$; not stated in Forbes 2006), giving a non-zero barrier-top relative discrepancy $|10/9 - \pi/(2\sqrt{2})| / (\pi/(2\sqrt{2}))$ that sets a strict lower bound on any uniform relative error bound for $t(f)$ on $[0, 1]$. When any input element satisfies $f \ge 1$, `forbes_barrier_functions(f)` emits a `RuntimeWarning` on host (NumPy/scalar) inputs and clamps $f$ to $[0, 1]$ so that $v(f) = 0$ and $t(f) = 10/9$ (avoiding host synchronization on CuPy device arrays during `FowlerNordheimEmitter.inject`).

As in `ThermionicEmitter`, setting `space_charge_limit=True` caps the emitted charge per node per step by $\varepsilon_0 E_n \tilde{A}_z$.

##### 4. Verification commands

The unit tests, discrete Gauss's law checks, GPU/CPU equivalence checks, MPI multi-rank checks, V6 planar Child–Langmuir diode convergence suite, and Example 023 benchmark are executed via:
```bash
pytest tests/test_086_particles_emission.py -v
mpiexec -n 2 pytest tests/test_086_particles_emission.py -k test_mpi_global_z_features_raise_on_every_rank -v
python examples/023_particles_child_langmuir_diode.py --smoke
python examples/023_particles_child_langmuir_diode.py
```

##### 5. Limits & Failure Modes

- **Two-term $\mathcal{O}((\Delta z / d)^{2/3}) + \mathcal{O}(\Delta z / d)$ cathode boundary-layer bias**: Because `SpaceChargeLimitedEmitter` resolves the singular cathode boundary layer $\rho(z) \propto z^{-2/3}$, $E_z(z) \propto z^{1/3}$ using a single half-cell Gauss pillbox on $[z_{\min}, z_{\min} + \frac{1}{2}\Delta z_0]$ and piecewise-linear CIC field gather, the steady diode current exhibits a positive two-term truncation error $(J_{\text{steady}} - J_{\text{CL}}) / J_{\text{CL}} = a(\Delta z / d)^{2/3} + b(\Delta z / d) + \mathcal{O}((\Delta z / d)^{4/3})$ with effective convergence order $p \in [2/3, 1]$ (so $N_z \cdot \text{err}$ is not constant). Sub-cell analytical Child–Langmuir field weighting in the first cell [Watrous et al., 2001] would be required to achieve second-order $\mathcal{O}(\Delta z^2)$ cathode emission accuracy.
- **Ideal voltage source clamp (`maintain_voltage`) restricted to 1D periodic-transverse PEC-$z$ planar diodes without embedded conductors**: `maintain_voltage` defaults to `False` and never activates automatically. When `maintain_voltage=True` is explicitly passed, the transverse BCs (`bc_low[0:2]`, `bc_high[0:2]`) must be `"periodic"` or `"bloch"`, the anode BC (`bc_high[2]`) must be `"pec"` or `"electric"`, and no embedded STL solids or solid conductors may be present (`use_stl`, `use_conductors`, `grid.stl_solids`, `grid.sheets`, or internal `ieps_z == 0` raise `ValueError`). The clamp applies a spatially uniform shift $\Delta E_z$ across the entire domain (equivalent to an external circuit return current $J_{\text{ext}} = \varepsilon_0\,\Delta E_z / \Delta t$ with single-clamp work identity $\delta W_{\text{src}} = \Delta W_{\text{field}}$ tracked in `emitter.voltage_source_work`), leaves discrete Gauss's law unchanged at all interior nodes $1 \le k \le N_z - 1$, alters the boundary electric flux at the PEC boundary nodes $k = 0$ (cathode) and $k = N_z$ (anode) (so `gauss_residual` checks interior vacuum nodes $1 \le k \le N_z - 2$ of the `Nz`-sized solver array and does not check the cathode node $k = 0$), and is not a general 3D cavity or non-periodic port boundary condition.
- **CuPy $\ge 13$ requirement on GPU (`xp.add.at`)**: On multi-node transverse grids (`Nx > 1` or `Ny > 1`), `_cathode_node_charge()` accumulates first-cell CIC nodal charge onto `_q0_grid` via `xp.add.at`. On GPU (`xp = cupy`), `cp.add.at` requires **CuPy $\ge 13.0$**.
- **MPI global-$z$ features not implemented (`use_mpi=True`)**: Under MPI longitudinal $z$-slab decomposition, `_gap_d`, `_Nz_phys`, and `_dz_vec` on each rank describe only the local slab. Passing `voltage != None`, `maintain_voltage=True`, or accessing `emitter.gap_d` when `solver.use_mpi` is `True` raises `NotImplementedError` on every rank. Local surface emission (`voltage=None, maintain_voltage=False`) is executed by rank $0$ on the global cathode face $z_{\min}$.
- **Cloud-in-Cell (`shape=1`) restriction on boundary pillbox charge**: The cathode node charge calculation `_cathode_node_charge()` uses the two-node CIC partition $1 - \zeta_p$ on $[z_{\min}, z_{\min} + \Delta z_0]$. If a surface emitter is attached to a `ParticleSolver` configured with higher-order splines (`shape=2` TSC or `shape=3` PCS), `_cathode_node_charge()` raises `NotImplementedError`.
- **Zero-weight macroparticles when $E \equiv 0$ on GPU vs CPU**: On CPU (`on_gpu=False`), `inject(t, dt)` checks `np.any(w_emit > 0)` and skips `add_particles` (returning `0`) when the surface field is zero or retarding everywhere, preventing zero-weight particle pile-up at $z = z_{\min}$. On GPU (`on_gpu=True`), `inject(t, dt)` appends all $N_{\text{emit}} = N_{\text{nodes}} \times M$ slots without a host sync; if $E_z \equiv 0$ and $u_{\text{th}} = 0$, those zero-weight slots remain stationary at $z = z_{\min}$ ($56\text{–}64\text{ B}$ per particle in `Species`, $192\text{–}224\text{ B}$ including GPU scratch buffers) until pulled inward, pushed into `z_low` by a retarding field, or compacted via `species.keep(species.w > 0)`.
- **Thermionic zero emission for $E_n \le 0$ (no virtual-cathode potential minimum)**: `ThermionicEmitter` emits only on nodes with pulling surface field $E_n > 0$ and sets $|q_{\text{node}}| = 0$ when $E_n \le 0$. Because thermal electrons are not launched against a retarding surface field with a Maxwell–Boltzmann velocity spread, virtual-cathode potential minima ($\phi_{\min} < 0$ inside the gap with $E_z(0^+) > 0$) are not modelled.
- **Fowler–Nordheim / Forbes (2006) validity range and $f \ge 1$ clamping**: The Murphy–Good (1956) WKB tunneling integral and the Forbes (2006) algebraic approximations $v(f)$ and $t(f)$ apply to sub-barrier tunneling in $0 \le f < 1$ (where $\max |v - v_{\text{exact}}| / v_{\text{exact}} \le 0.0033$ [Forbes, 2006, p. 113122-2, Eq. (5) and Table I]—with a small excess above $0.0033$ on the continuous interval between the Table I points $y = 0.5$ and $y = 0.6$, reported as a `FINDING` by `tests/test_086_particles_emission.py`—and $\max_{f \in [0, 1]} |t - t_{\text{exact}}| / t_{\text{exact}} \le 0.004$ [Forbes, 2006, p. 113122-2, Eq. (9)], with the derived absolute bound $0.004 \times \frac{10}{9}$). For over-the-barrier fields $f \ge 1$ ($F_{\text{loc}} \ge \frac{4\pi\varepsilon_0 \phi^2}{e^3}$), `forbes_barrier_functions(f)` issues a `RuntimeWarning` on host inputs and clamps $f$ to $[0, 1]$ ($v = 0, t = 10/9$), where physical WKB tunneling ceases to hold.
- **Planar cathodes on the lower $z$-face only (`z0 = grid.zmin`) and no SEE**: Emission is supported only from the planar PEC boundary $z_0 = z_{\min}$ along $+z$ with uniform work function $\phi$ and $\beta_{\text{FE}}$; curved/embedded STL cathodes and impact-driven secondary electron emission (SEE) are not supported.

##### 6. References

- C. D. Child (1911), "Discharge from hot CaO," *Physical Review (Series I)*, **32**(5), 492–494, doi:10.1103/PhysRevSeriesI.32.492.
- I. Langmuir (1913), "The effect of space charge and residual gases on thermionic currents in high vacuum," *Physical Review*, **2**(6), 450–486, doi:10.1103/PhysRev.2.450.
- W. Schottky (1914), "Über den Einfluß von Strukturwirkungen, besonders der Thomsonschen Bildkraft, auf die Elektronenemission der Metalle," *Physikalische Zeitschrift*, **15**, 872–878.
- O. W. Richardson (1916), *The Emission of Electricity from Hot Bodies*, Longmans, Green and Co., London.
- S. Dushman (1923), "Electron emission from metals as a function of temperature," *Physical Review*, **21**(6), 623–636, doi:10.1103/PhysRev.21.623.
- R. H. Fowler and L. Nordheim (1928), "Electron emission in intense electric fields," *Proceedings of the Royal Society of London. Series A*, **119**(781), 173–181, doi:10.1098/rspa.1928.0091.
- E. L. Murphy and R. H. Good, Jr. (1956), "Thermionic emission, field emission, and the transition region," *Physical Review*, **102**(6), 1464–1473, doi:10.1103/PhysRev.102.1464.
- H. R. Jory and A. W. Trivelpiece (1969), "Exact relativistic solution for the one-dimensional planar diode," *Journal of Applied Physics*, **40**(10), 3924–3926, doi:10.1063/1.1657117.
- C. K. Birdsall and A. B. Langdon (1991), *Plasma Physics via Computer Simulation*, Taylor & Francis, New York, Ch. 16.
- J. J. Watrous, J. W. Luginsland, and G. E. Sasser III (2001), "An improved space-charge-limited emission algorithm for use in particle-in-cell codes," *Physics of Plasmas*, **8**(1), 289–296, doi:10.1063/1.1329152.
- R. G. Forbes (2006), "Simple good approximations for the special elliptic functions in standard Fowler–Nordheim tunneling theory for a Schottky–Nordheim barrier," *Applied Physics Letters*, **89**(11), 113122, doi:10.1063/1.2354582.
- R. G. Forbes and J. H. B. Deane (2007), "Reformulation of the standard theory of Fowler–Nordheim tunnelling and cold field electron emission," *Proceedings of the Royal Society A*, **463**(2087), 2907–2927, doi:10.1098/rspa.2007.0030.

#### 🧪 Open-Source Compatibility

The wake and impedance analysis is performed within the `WakeSolver` class in `Wakesolver.py`. Even if this module is tailored for Wakis, it is completely modular and can be used with other EM solvers besides Wakis' `SolverFIT3D` output:
- It has been tested with **WarpX** EM fields. WarpX is a powerful open-source PIC solver for full 3D EM fields
- **Interoperability**: Wakis can read field maps in HDF5, CSV, or NumPy format
- **Subvolume extraction** and interpolation are supported for field-based post-processing
```
