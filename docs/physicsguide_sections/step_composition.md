# Time-step composition: the step registry

Wakis combines many models in one FIT time step: dispersive and magnetic-dispersive ADEs, Kerr/Raman/chi2
nonlinearity, gain, time-varying media, conformal tensor averaging, sub-capacitor networks, lumped elements, beams,
particles, ABC/periodic/CPML boundaries, MPI, GPU. `wakis.step_registry` composes them from declarations instead of
from a chain of wrappers. This section derives the order the step must have, the rules that make any two models
composable, and what the framework does not do.

## 1. What the leapfrog step is made of

FIT writes the integral Maxwell equations exactly on the primary/dual grid pair (edge voltages `e`, dual-edge
magnetomotive forces `h`, dual-face electric fluxes `d`, primary-face magnetic fluxes `b`, curl incidence matrix `C`):

```math
\frac{d}{dt}\,\mathbf b = -\mathbf C\,\mathbf e - \mathbf m_{src},\qquad
\frac{d}{dt}\,\mathbf d = \mathbf C^{T}\mathbf h - \mathbf j .
```

These laws are topological: no material and no metric enters them. Every approximation sits in the material relations
$`\mathbf d = \mathbf M_\varepsilon \mathbf e + \mathbf p[\mathbf e]`$, $`\mathbf b = \mathbf M_\mu \mathbf h + \mathbf m[\mathbf h]`$.
The leapfrog step integrates each law with the midpoint rule,

```math
\text{(F)}\ \ \mathbf b^{n+1/2}-\mathbf b^{n-1/2} = -\Delta t\,(\mathbf C\mathbf e^{n}+\mathbf m_{src}^{n}),\qquad
\text{(A)}\ \ \mathbf d^{n+1}-\mathbf d^{n} = \Delta t\,(\mathbf C^{T}\mathbf h^{n+1/2}-\mathbf j^{n+1/2}).
```

Wakis stores $`E, H`$, not $`d, b`$, and folds the static diagonal material into its curl operators, so the base step
returns the fields a static diagonal medium ($`\varepsilon_s`$, $`\mu_s`$) would give:

```math
H^{*} = H^{n-1/2} - \Delta t\,A\,E^{n} - \Delta t\,\mu_s^{-1}M^{n},\qquad
E^{*} = E^{n} + \Delta t\,(B\,H^{n+1/2} - \varepsilon_s^{-1}J^{n+1/2}).
```

The exact flux increments of (F) and (A) are therefore recoverable edge by edge,

```math
\Delta D = \varepsilon_0\varepsilon_s\,(E^{*}-E^{n}),\qquad \Delta B = \mu_0\mu_s\,(H^{*}-H^{n-1/2}),
```

and every material model is a **local constitutive solve**: given $`\Delta D`$ on its edges, $`E^n`$ and its auxiliary
state, find $`E^{n+1}`$ with $`D(E^{n+1},\mathrm{aux}^{n+1}) - D(E^{n},\mathrm{aux}^{n}) = \Delta D`$ (and the same with
$`B`$, $`H`$ for magnetic models). Lorentz/Debye ADEs, Kerr/Raman Newton solves, gain rate equations, D-conserving
time-varying media and lumped elements are all of this form.

## 2. The phase order is forced, not chosen

Which quantity each equation needs fixes the order of one step $`E^n, H^{n-1/2} \to E^{n+1}, H^{n+1/2}`$:

| # | Phase (`Phase.`) | Reads | Writes | Why here |
|---|---|---|---|---|
| 10 | `SOURCES` | $`E^n`$, $`H^{n-1/2}`$, $`t_n`$ | $`J^{n+1/2}`$, $`M^n`$ | O1: impressed currents are terms of (A), (F) |
| 30 | H curl (base) | $`E^n`$, $`M^n`$ | $`H^*`$ | (F) |
| 40 | `H_CONSTITUTIVE` | $`H^*`$, $`H^{n-1/2}`$, aux | $`H^{n+1/2}`$ | O2: (A) needs the final $`H^{n+1/2}`$ |
| 50 | H halo (base) | | ghost $`H`$ | O5 |
| 60 | `CURRENTS` | $`E^n`$, particles | $`J^{n+1/2}`$ | O6: state-dependent currents before the E curl |
| 70 | E curl (base) | $`H^{n+1/2}`$, $`J^{n+1/2}`$ | $`E^*`$ | (A) |
| 80 | `E_CONSTITUTIVE` | $`E^*`$, $`E^n`$, aux | $`E^{n+1}`$ | the local solves |
| 90 | E halo | | ghost $`E^{n+1}`$ | O5: once, after the last writer |
| 100 | `BOUNDARY` | $`E^{n+1}`$ | boundary rows | O3: Mur, periodic copies read $`E^{n+1}`$ |

- **O1** A current added after the constitutive solve would be scaled by $`\varepsilon_s^{-1}`$ instead of the
  material's response, i.e. wrong by $`\varepsilon_s/\varepsilon_{\mathrm{eff}}`$ on every material edge.
- **O2** A magnetic correction applied after the E update (defect D1, time-varying $`\mu`$) makes the scheme
  first-order dissipative for $`\mu(t)>\mu_s`$ and unconditionally unstable for $`\mu(t)<\mu_s`$: a Fourier mode then
  obeys $`|z|^2 = 1-b\,\theta^2`$, $`b=\mu/\mu_s-1`$, $`\theta^2 = 4(v\Delta t/\Delta z)^2\sin^2(k\Delta z/2)`$.
- **O3** Everything that reads $`E^{n+1}`$ (Mur closure, periodic copies, ghost exchange, monitors) runs after the last
  electric solve. The registry places the composed step in the innermost slot, inside the ABC and periodic wrappers,
  whatever the time a material is added.
- **O4 (commutation).** Inside `E_CONSTITUTIVE` module $`m`$ writes rows $`W_m`$ and reads $`E^*`$ on rows $`R_m`$. If
  $`W_m \cap (R_{m'} \cup W_{m'}) = \emptyset`$ for all $`m \ne m'`$, every output element is computed from the same
  inputs by the same instructions whatever the order: the phase commutes **bit for bit**. If not, one module applies
  its formula to another module's $`E^{n+1}`$, and $`\varepsilon_s(E^{n+1}_{\text{other}}-E^n)`$ is not a flux increment:
  the result is wrong in every order. Overlap is therefore resolved by partition, not by ordering.
- **O5** A ghost exchange of a field goes after its last writer and before the first reader of ghost rows.

## 3. Ownership: how any two models compose

One ownership map per field (`solver.step_registry.owners("E")`, `int16[3N]`, exposed as `solver._edge_owners`)
records which module family owns each row. Three policies:

| Policy | Rule | Families |
|---|---|---|
| `paint` | the later material takes the shared rows from the earlier one; one `StepOverlapWarning` per take-over (also between two boxes of the same family) | `dispersive_e`, `dispersive_h`, `nonlinear`, `gain`, `time_varying_e` |
| `yield` | owns what nobody else owns, re-resolved at every `compile()` | `tensor` (couplings to rows of other owners are dropped) |
| `exclusive` | shares no row: any overlap raises `StepCompositionError` | `network` (conformal dispersive solids), lumped elements (M6) |

Further rules, checked at `register()` so that both add orders fail with both names in the message:
R1 capabilities (a module declares why it does not support `gpu`, `mpi`, `fused`, `tete`, ...), R2 declared pair
rejections, R3 one owner per row (above), R4 two polarization mechanisms on one edge only inside ONE owner whose
local solve contains all terms (Kerr + chi2 + linear poles in the nonlinear owner), R5 a module that reads $`E^*`$ on
foreign rows must declare them and read a snapshot, R7 a source that writes $`H`$ directly (`TFSFSource`) may not
touch rows with an $`H`$ owner, R8 MPI declared per module, R9 no silent adjoint.

Two materials on one edge are never summed by the framework: which $`\varepsilon_\infty`$ wins and whether
susceptibilities add is a modelling decision only a composite material can state (R4).

The compatibility matrix is generated from the declarations (`wakis.step_registry.compat_matrix()`);
`"supported"` means composable on any rows (paint/yield resolve overlaps), anything else is the reason:

Pairs (ok = composable on any rows; excl = disjoint rows only, shared rows raise):

| | `dispersive_e` | `dispersive_h` | `gain` | `nonlinear` | `time_varying_e` | `tensor` | `network` | `beam` |
|---|---|---|---|---|---|---|---|---|
| `dispersive_e` | ok | ok | ok | ok | ok | ok | excl | ok |
| `dispersive_h` | ok | ok | ok | ok | ok | ok | ok | ok |
| `gain` | ok | ok | ok | ok | ok | ok | excl | ok |
| `nonlinear` | ok | ok | ok | ok | ok | ok | excl | ok |
| `time_varying_e` | ok | ok | ok | ok | ok | ok | excl | ok |
| `tensor` | ok | ok | ok | ok | ok | ok | ok | ok |
| `network` | excl | ok | excl | excl | excl | ok | ok | ok |
| `beam` | ok | ok | ok | ok | ok | ok | ok | ok |

Capabilities (ok = supported; no = rejected at registration with the module's reason):

| | gpu | fused | mpi | mkl | cpml | abc | periodic | bloch | complex_fields | float32 | tete |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dispersive_e` | ok | ok | ok | ok | ok | ok | ok | ok | ok | ok | no |
| `dispersive_h` | ok | no | ok | ok | ok | ok | ok | ok | ok | ok | no |
| `gain` | no | no | ok | ok | ok | ok | ok | ok | ok | ok | no |
| `nonlinear` | ok | no | ok | ok | ok | ok | ok | no | no | ok | no |
| `time_varying_e` | no | no | no | ok | ok | ok | ok | ok | ok | ok | no |
| `tensor` | ok | ok | ok | ok | ok | ok | ok | ok | ok | ok | ok |
| `network` | ok | no | no | ok | ok | ok | ok | ok | ok | ok | ok |
| `beam` | ok | no | no | ok | ok | ok | ok | ok | ok | ok | ok |

Modules not yet in the registry (lumped elements: M6; time-varying permeability: M5; particles: M8) are not listed.

## 4. Magnetic phase, MPI, state

- Magnetic modules (`dispersive_h`, later time-varying $`\mu`$) run at the inline site between the H curl update and
  the H halo; `_capture_dispersive_H` / `_update_dispersive_H` delegate to the registered H modules in canonical order.
  Gain and the magnetic poles run inline and leave `one_step` the bare base step.
- MPI: modules declare `mpi="replica"` (edge-local; ghost rows evolve as copies of the owner's rows),
  `mpi="iterative"` (the module issues collective calls inside `apply()` through `ctx.exchange(field)` and
  `ctx.allreduce_max(value)` when a coupled stencil reaches beyond the ghost layer), or `"none"` (rejected under MPI),
  and `halo=("E",)` when ghost rows must be refreshed after them. The registry places **one** final E exchange after
  the last registry-run writer instead of one per wrapper. In `NonlinearModule` (`mpi="iterative"`), octant-coupled
  groups exchange ghost `E` before each Jacobi sweep via `solver._nonlinear_sweep_exchange()` and update only owned
  rows during the sweeps so the next exchange brings the owner's iterate (while edge- and cell-coupled groups are
  edge-local); the Newton, fixed-point, and Jacobi solvers reduce their stopping residual over owned z-planes via
  `solver._mpi_allreduce_max` (retaining empty local groups in the same order on every rank) so that all ranks perform
  the same sweep count as the serial run, and `nonlinear_field_energy()` sums the extra nonlinear and
  permittivity-difference energy over owned rows only and reduces it with `solver._mpi_allreduce_sum`.
- `reset_fields()` resets every module and the step counter; `SolverState` (checkpointing) captures every module's
  auxiliary arrays through `step_registry.state_dict()` and the step counter.
- Memory: `module.memory_bytes()` (live state + per-step capture) and `Module.estimate_bytes(n_rows, ...)`;
  `wakis.estimate.estimate(..., modules=[(name, n_rows, params)])` adds them to the preflight.

**Measured (D7, dispersive E under MPI).** The dispersive ADE has no ghost exchange of its own. Ghost rows are
updated as replicas: after the base step's E exchange the ghost $`E^*`$ equals the owner's, the captured $`E^n`$ and
the auxiliary polarizations start equal, and the element-wise ADE arithmetic then reproduces the owner's values.
`tests/test_128_step_registry_halo_memory.py::test_mpi_matches_serial` checks this for `dispersive_e`,
`dispersive_h`, `nonlinear` and `gain` boxes that cross the slab boundaries (7 x 5 x 30 cells, 150 steps, 2 and 3
ranks): the gathered E matches the serial run within $`10^{-8}\max|E|`$, and each material changes the serial field by
more than $`10^{-3}\max|E|`$ (control). Dispersive E is therefore supported under MPI without an extra exchange. With
any registry-run module that declares `halo=("E",)` (tensor, nonlinear) the step performs exactly two E exchanges
(base + one coalesced); before M4 a tensor + Kerr solver performed three.

## 5. Assumptions

- Every constitutive model is a local solve on its own rows driven by the flux increment of the base step (true for
  all present models; a model coupling to neighbours' $`E^{n+1}`$ implicitly cannot be expressed and is rejected).
- Level-$`n`$ values may be read anywhere; level-$`*`$ values only on own rows or through a declared snapshot.
- Static material ($`\varepsilon_s`$, $`\mu_s`$) is the diagonal the base step was built with; material added after
  construction does not change it.

## 6. Limits & Failure Modes

- **Tensor couplings to ADE edges are dropped.** The tensor operator yields every row owned by a material module; on
  interfaces with a dispersive, nonlinear, gain or time-varying neighbour the off-diagonal coupling is lost (first
  order in the interface fill fraction). Use the conformal dispersive network for dispersive interfaces.
- **No implicit coupling across owners.** Two models cannot share an edge unless one composite owner solves both
  (R4). Overlapping boxes are painted, not mixed: the later material replaces the earlier one on shared edges and the
  user is warned. The warning, not the physics, is the contract: a user who wants a mixture must build it.
- **Boundary rows keep their owners.** On rows that Mur or periodic copies overwrite, an owner's auxiliary state
  evolves from the pre-boundary value and cell-coupled owners (Kerr with `coupling="cell"`, gain populations) use the
  pre-boundary $`E`$ there. Stripping those rows would change the normal-edge update of the same cell, so it is not done.
- **MPI support is per module.** Supported: tensor, nonlinear, dispersive E/H, gain (`"replica"` with collective
  owned-row termination and energy reduction for `nonlinear`, or `"iterative"` with `ctx.exchange` and
  `ctx.allreduce_max` for multi-sweep coupled stencils; see the measured serial-vs-MPI comparison above); rejected:
  time-varying media, network, beam. TF/SF sources reject MPI, and `nonlinear` rejects the legacy beam TFSF/PML block
  (`legacy_tfsf`) and Bloch boundaries (`bloch`).
- **Direct writes.** Only `TFSFSource` is checked (R7). Other legacy sources that write E or H directly are not.
- **Adjoint.** Modules without a transposed step (nonlinear, gain, time-varying) are refused by the registry-built
  adjoint (milestone M7); until then the adjoint uses its own block list.
- **Checkpoint limit.** Gain spontaneous-emission noise draws from a random generator whose state is not captured:
  a restored run with noise is statistically, not bitwise, equal.
- **Warnings are not errors.** With `overlap_policy="error"` the registry raises instead of painting.

## 7. Verification

| Check | Test |
|---|---|
| bit-for-bit composition vs the legacy wrapper chain over the suite | digest A/B (`--step-digest`, `studies/step-registry/compare_step_digests.py`) |
| paint with warning for every cross-family pair, gain included, against hand-clipped references | `tests/test_126_step_registry_modules.py`, `tests/test_127_step_composition_matrix.py` |
| same-family overlap warns; matrix complete and equal to what `register()` enforces; TF/SF rule both orders | `tests/test_127_step_composition_matrix.py` |
| magnetic phase bitwise equal to the legacy path; memory accounting; MPI vs serial; one E exchange per step | `tests/test_128_step_registry_halo_memory.py` |
| reset and checkpoint round trip (nonlinear, time-varying) bitwise | `tests/test_128_step_registry_state_mpi.py` |

References: T. Weiland, "A discretization method for the solution of Maxwell's equations for six-component fields",
AEÜ 31 (1977) 116-120; M. Clemens and T. Weiland, "Discrete electromagnetism with the Finite Integration Technique",
PIER 32 (2001) 65-87; A. Taflove and S. C. Hagness, *Computational Electrodynamics: The FDTD Method*, 3rd ed.,
Artech House (2005), ch. 9 (ADE dispersive media).
