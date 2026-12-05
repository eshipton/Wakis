# Nonlinear Module Memory and Runtime Calibration (`studies/chi2-backends`)

## Purpose

`calibrate_nonlinear.py` calibrates the pre-construction memory and step-time
models of `wakis.nonlinear.NonlinearModule`:

* `NonlinearModule.estimate_bytes(n_rows, dtype="float64", **params)` (`"static"`
  and `"scratch"` byte counts [B]), and
* `NonlinearModule.estimate_seconds(n_rows, **params)` (single-core CPU step
  time [s/step]).

The module-level constants `_NL_STATIC_*`, `_NL_SCRATCH_BYTES_PER_ROW`, and
`_NL_STEP_SECONDS_PER_ROW` in `wakis/nonlinear.py` come directly from running
this script. After merging backend changes to `_apply_nonlinear_groups`, rerun
this calibration on Batch and update those constants in `wakis/nonlinear.py`.

## Configurations and Grids

Five representative nonlinear configurations are benchmarked across three grid
sizes (`21x19x23`, `33x31x35`, and `51x49x53` primal nodes, yielding `15,718`,
`64,444`, and `241,924` owned nonlinear E rows; the held-out `31x27x35`
acceptance grid and power-of-two sizes are excluded):

1. `chi2_edge`: `Chi2Material` (`stencil="edge"`, `chi2 != 0`, `chi3 != 0`,
   1 Lorentz pole).
2. `chi2_only`: `Chi2Material` (`stencil="edge"`, `chi2 != 0`, `chi3 = 0`,
   closed-form quadratic update).
3. `kerr_edge`: `KerrMaterial` (`coupling="edge"`, instantaneous Kerr).
4. `kerr_edge_raman`: `KerrMaterial` (`coupling="edge"`, instantaneous Kerr +
   delayed Raman response).
5. `kerr_cell_raman_debye`: `KerrMaterial` (`coupling="cell"`, instantaneous
   Kerr + delayed Raman + 1 Debye pole).

## How to Run

### Local Quick Check (`--quick`)

```bash
OMP_NUM_THREADS=1 /root/computational-electromagnetics/bin/memguard -m 2000 -- \
  /root/computational-electromagnetics/wakis/.venv/bin/python \
  studies/chi2-backends/calibrate_nonlinear.py --quick
```

### Full Local CPU Calibration

```bash
OMP_NUM_THREADS=1 /root/computational-electromagnetics/bin/memguard -m 2000 -- \
  /root/computational-electromagnetics/wakis/.venv/bin/python \
  studies/chi2-backends/calibrate_nonlinear.py --out /tmp/nonlinear_calibration.json
```

### Batch / GPU Calibration (`--gpu`)

On a Batch worker with CuPy and a GPU (or CPU-only if GPU support is not active
in the current branch; `--gpu` skips cleanly when `NonlinearModule` refuses GPU
or no CUDA device is present):

```bash
OMP_NUM_THREADS=1 python studies/chi2-backends/calibrate_nonlinear.py \
  --gpu --out /tmp/nonlinear_calibration.json
```

Do not commit the generated `.json` file to the repository.

## Meaning of Each Reported Quantity

* `n_rows`: number of owned electric edges in the nonlinear module (`mod.rows().size`).
* `n_cells`: number of unique Yee cells touched by those edges (`sum(g["n_cells"])`).
* `state_bytes` [B]: summed `nbytes` of live `mod.state()` arrays (`p_nl`, Lorentz/Debye
  auxiliary polarizations, and Raman states `S^(n)`, `S^(n-1)`).
* `static_bytes` [B]: exact summed `nbytes` of all distinct non-state arrays in
  `solver._nonlinear_groups` (`idx_host`, `inv`, `cells`, `weight`, `eps_s`,
  `eps_e`, `a1`, `den`, `chi2_aaa`, and pole scalar coefficients), matching
  `mod.memory_bytes()["static"]`.
* `scratch_bytes` [B]: peak temporary allocation measured by `tracemalloc` during
  one warmed-up `solver._apply_nonlinear_groups(E_n)` call after initializing
  `E` with a random field of amplitude `10 V/m` (`np.random.default_rng(3)`) and
  one warm-up `solver.one_step()`.
* `median_seconds` [s]: median wall-clock duration of `_apply_nonlinear_groups(E_n)`
  over 15 repetitions following 3 warm-up calls (`OMP_NUM_THREADS=1` on CPU, or
  CUDA event elapsed time on GPU).
* `static b [B/row]`, `scratch b [B/row]`, `time b [ns/row]`: ordinary least-squares
  slopes `b` of `y = a + b * n_rows` across the three grid sizes, used in
  `wakis/nonlinear.py` (`_NL_SCRATCH_BYTES_PER_ROW` and `_NL_STEP_SECONDS_PER_ROW`).
