# External Solver File-Exchange Protocol and Licence Boundary

## Licence Boundary

* External solvers (including GPL-licensed FEM codes) live outside the `wakis`
  package, are never imported by it, run in their own virtual environment with
  their own requirements file, and exchange only data files with the benchmark
  harness.
* The runner for a GPL tool is a separate program under that tool's licence
  terms; no GPL source is read, translated, or copied into Wakis.
* Each external runner names its tool and pins its version only in this
  folder's own `README.md` and requirements file, as a tool dependency.
* No runner for a real external tool exists yet in Milestone 1; only the
  protocol specification, the `wakis.benchmarks.rf.external.ExternalArm`
  subprocess adapter, and the synthetic test double `fake_external_solver.py`
  (standard library + NumPy only, no `wakis` import) are included here.

## Subprocess File-Exchange Protocol

1. **Input (`case.json`)**:
   The harness writes `case.json` containing the plain JSON dictionary of
   `RFCase.to_dict()` plus `"resolution": <rung_resolution>`.
2. **Invocation**:
   The harness starts
   ```
   COMMAND --case-json PATH --out DIR
   ```
   as a subprocess using an `argv` list (`shell=False`) in the external tool's
   own interpreter and environment.
3. **Outputs in `DIR`**:
   * For S-parameter cases (`kind == "sparams"`): `DIR/result.s2p` in
     Touchstone v1 format at the exact case frequencies `freqs_hz` (`1e-9`
     relative tolerance), with port 1 at `z = -l_ref_m` and port 2 at
     `z = +l_ref_m` in the `exp(+j w t)` convention (2-port line order
     `S11 S21 S12 S22`).
   * For radar cross section cases (`kind == "rcs"`): `DIR/rcs.csv` with header
     `freq_hz,rcs_m2` at the exact case frequencies `freqs_hz` (`1e-9` relative
     tolerance).
   * Optional `DIR/cost.json`:
     `{"setup_s": ..., "solve_s": ..., "post_s": ..., "unknowns": ..., "peak_rss_bytes": ...}`.
     The harness also records `external_wall_s` and the child process peak RSS
     from `resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss`.
   * A non-zero exit code records a run error and never produces a scored
     result.
