# Auxiliary Memory Calibration (`wakis.estimate`)

CPU calibration harness for the auxiliary-material and tensor-averaging host
memory terms in `wakis.estimate` (`nonlinear`, `gain`, `gain_semiconductor`,
`time_varying`, `plasma`, and `tensor_averaging`).

## How to Run

On a GCP Batch VM (`n2-standard-4`, 16 GB RAM, CPU):

```bash
python studies/estimate-aux-calibration/calibrate_aux.py \
    --machine n2-standard-4 \
    --sizes 32,48,64 \
    --steps 5 \
    --dtype float64
```

This writes `studies/estimate-aux-calibration/summary.json` after verifying all
calibration assertions.

## What Is Measured and Predicted

For each grid size (`32^3`, `48^3`, `64^3`) and each module (plus a plain
`baseline` solver on the same grid and `dtype`), `calibrate_aux.py` spawns a
fresh Python subprocess:

1. **Measurement (`tracemalloc`)**:
   - Calls `tracemalloc.start()` after module imports, right before building
     `GridFIT3D` and `SolverFIT3D`.
   - Builds the solver and installs the auxiliary material or
     `TensorOperator`, records `build_peak_traced_bytes = tracemalloc.get_traced_memory()[1]`,
     then calls `tracemalloc.reset_peak()` right before the time-stepping loop.
   - Runs `--steps` steps of `solver.one_step()` and records
     `peak_traced_bytes = tracemalloc.get_traced_memory()[1]`.
   - Computes two separate phase deltas per case (against the `baseline` run on
     the same grid and `dtype`):
     - `measured_step_aux_bytes = peak_traced_bytes(module) - peak_traced_bytes(baseline)` (step phase).
     - `measured_setup_aux_bytes = build_peak_traced_bytes(module) - build_peak_traced_bytes(baseline)` (setup phase).
   - Records `ru_maxrss_bytes` and `baseline_ru_maxrss_bytes` from
     `resource.getrusage` as diagnostic fields only.

2. **Prediction (`estimate_from_solver`) and Ratios**:
   - Inspects the built `solver` via `estimate_from_solver(solver, steps=steps, safety=1.0)`
     with the module active and with that module's count zeroed via keyword
     override (`estimate_from_solver(solver, steps=steps, safety=1.0, **{aux_arg: 0})`).
   - Computes `predicted_aux_bytes` as the host-peak difference (`host_bytes`)
     between `estimate_from_solver` with and without the module.
   - Computes `ratio_step_pred_over_meas = predicted_aux_bytes / measured_step_aux_bytes`.
   - Computes `ratio_setup_pred_over_meas = predicted_aux_bytes / measured_setup_aux_bytes`
     only when `measured_setup_aux_bytes > 0` and the case is
     `tensor_averaging`; otherwise records `null` (because the setup delta of
     the other modules is below the baseline setup peak and is not resolved at
     these grid sizes, so no setup ratio is claimed).
   - Records the actual counts held by the solver's groups/operators
     (`n_edges_in_groups`, `solver_counts`, `tensor_cells`,
     `tensor_operator_distinct_cells`, `tensor_operator_edges`) alongside
     `nominal_count` for reference, and runs `preflight` against
     `wakis.estimate.MACHINES`.

3. **Assertions**:
   - Every case must satisfy `measured_step_aux_bytes > 0` and
     `ratio_step_pred_over_meas >= 1.0` (the steady-state term never
     under-predicts).
   - For `tensor_averaging`, `measured_setup_aux_bytes > 0` must hold;
     `ratio_setup_pred_over_meas` is recorded without a `>= 1.0` assertion.
   - If any assertion fails, the failing case entry is printed to `stderr` and
     the script exits non-zero without writing `summary.json`.

## Calibration Findings (`summary.json`)

All per-case numbers are recorded in `studies/estimate-aux-calibration/summary.json`
by the Batch calibration run:

- **Step ratio `>= 1.0` for all modules**: across all three grid sizes,
  `ratio_step_pred_over_meas >= 1.0` holds for every module.
- **Steady-state ratios for analytical edge models**:
  - `nonlinear`, `gain_semiconductor`, `time_varying`, and `plasma` have steady
    step ratios (`ratio_step_pred_over_meas`) in the range 1.11–1.28 across the
    three grid sizes (see `summary.json` for each case's measured and predicted
    values).
  - `gain` (`FourLevelGain`) over-predicts by about 37 % (`ratio_step_pred_over_meas`
    of 1.37 at all three sizes in `summary.json`) because `_GAIN_BYTES = 200.0`
    B/edge is sized for the 16-temporary `SemiconductorGain` step rather than
    the 7-temporary `FourLevelGain` step; this is accepted as conservative.
- **Unresolved setup transient for edge modules**: the setup transient for
  `nonlinear`, `gain`, `gain_semiconductor`, `time_varying`, and `plasma` is
  not resolved at these grid sizes (`32^3`, `48^3`, `64^3`) because `GridFIT3D`
  and `SolverFIT3D` construction peaks above the subsequent `add_*_material`
  allocation, so `ratio_setup_pred_over_meas` is `null` for those modules.
- **Tensor-averaging 3-grid fit**: the tensor constants (`_TENSOR_BYTES = 3240.0`
  B/cell steady and `_TENSOR_TRANSIENT = 5910.0` B/cell setup transient) are
  fitted to these three grids (`summary.json`, run `estaux-cal3`) and must be
  re-measured after the `wakis/tensor_averaging.py` octant-overlap fix lands.
- **GPU status**: GPU auxiliary memory is untested (`summary.json` sets
  `gpu.status = "untested"`).

## Per-array accounting

Auxiliary material and tensor-averaging memory coefficients in `wakis/estimate.py`
(bytes per owned edge or cell in `float64`; scaled by `factor` in `estimate()`,
with arrays that are always real/integer noted below):

1. **Nonlinear Kerr/Raman edges** (`wakis/nonlinear.py`, CPU-only: GPU rejected
   at `wakis/nonlinear.py:1163`, complex rejected at `wakis/nonlinear.py:1168`;
   `_NONLINEAR_BYTES = 208.0` B/edge, `_NONLINEAR_TRANSIENT = 240.0` B/edge):
   - Persistent in `group` (`wakis/nonlinear.py:1262-1280`):
     `idx_host` (`wakis/nonlinear.py:1264`, `int64`, 8 B, always integer;
     `idx` at `wakis/nonlinear.py:1265` aliases `idx_host` and is excluded),
     `weight` (`wakis/nonlinear.py:1266`, 8 B), `eps_s` (`1267`, 8 B),
     `eps_e` (`1268`, 8 B), `a1` (`1269`, 8 B), `den` (`1270`, 8 B),
     1 Lorentz pole `(p, p_old)` (`1271`, 2 x 8 = 16 B), 1 Debye pole
     `(p_deb,)` (`1272`, 8 B), `p_nl` (`1273`, 8 B), Raman `S` and `S_old`
     (`wakis/nonlinear.py:1240, 1258-1259, 1274`, 2 x `float64` = 16 B, always
     real), `inv` (`wakis/nonlinear.py:1236, 1276`, `int64`, 8 B, always
     integer) = 13 x 8 = 104 B/edge (`cells` at `1236, 1275` is excluded
     from the per-edge count because it is cell-indexed, `n_cells <= n_e/3`).
   - Simultaneous step + Newton temporaries (`wakis/nonlinear.py:1293-1373`
     and `_solve_cubic_kerr_edge` at `wakis/nonlinear.py:1014-1030`):
     `En` (`1293`, 8 B), `acc_lin` (`1309`, 8 B), `e2_n` (`1329`, 8 B, always
     real), `b_edge` (`1349`, 8 B), `a_edge` (`1350`, 8 B), `rhs` (`1351`,
     8 B), plus Newton locals `e2_init` (`1014`, 8 B), `denom0` (`1015`,
     8 B), `E` (`1016`, 8 B), `e2` (`1018`, 8 B), `deriv` (`1019`, 8 B),
     `f_val` (`1025`, 8 B), `dE` (`1026`, 8 B) = 13 x 8 = 104 B/edge.
     Excluded from peak: `p_new` (`1312`) and `s_new` (`1332`) replace
     `p_old` and `s_old` in place before the Newton call; `s_edge` (`1334`)
     aliases `s_new` in edge coupling; `e2_new` (`1376`) and `p_nl_new`
     (`1379`) are allocated after `_solve_cubic_kerr_edge` returns and frees
     its 7 locals; `_solve_cubic_kerr_cell` (`1033`), `_solve_fixed_point_kerr`
     (`1076`), and `explicit_ade` (`1391`) are mutually exclusive branches.
   - Setup transient (`wakis/nonlinear.py:1134, 1206-1285` and
     `wakis/dispersive.py:793-813`): 104 B persistent + 136 B setup
     temporaries (`_box_edges` at `dispersive.py:793-813` = 104 B, `np.unique`
     buffers at `nonlinear.py:1236` = 16 B, `zeros_e` at `1238` = 8 B,
     `zeros_real` at `1239` = 8 B) = 240 B/edge.

2. **Gain media** (`wakis/gain.py` and `wakis/gain_semiconductor.py`, CPU-only:
   GPU rejected at `wakis/gain.py:2008`; `_GAIN_BYTES = 200.0` B/edge,
   `_GAIN_TRANSIENT = 240.0` B/edge):
   - Persistent in `group` (`wakis/gain.py:2060-2073` and
     `wakis/gain_semiconductor.py:1353-1378`):
     `idx_host` (`wakis/gain.py:2062`, `int64`, 8 B, always integer; `idx` at
     `2063` aliases `idx_host` and is excluded), `weight` (`2064`, 8 B),
     `eps_s` (`2065`, 8 B), `a1` (`2066`, 8 B), `den` (`2067`, 8 B), `inv`
     (`2053, 2069`, `int64`, 8 B, always integer), `w_dV_edge`
     (`wakis/gain_semiconductor.py:1347, 1353`, `float64`, 8 B, always real),
     and 1 pole `(p, p_old)` (`wakis/gain_semiconductor.py:1374-1375`, 2 x 8
     = 16 B; `FourLevelGain` `lorentz_a` at `wakis/gain.py:2087-2088` and
     `SaturableGain` `lorentz` at `wakis/gain.py:2124` allocate the same
     16 B pole pair) = 9 x 8 = 72 B/edge. Cell-indexed `cells` (`2068`),
     `cell_weight` (`2071`), `cell_vol` (`gain_semiconductor.py:1354`), and
     populations `N` (`gain.py:2108`, `gain_semiconductor.py:1381`, always
     real) are excluded from the per-edge count (`n_cells <= n_e/3`).
   - Simultaneous step locals in `_capture_gain_E` / `_update_gain_E`
     (`wakis/gain.py:2145, 2173`) and `SemiconductorGain._step_solver_group`
     (`wakis/gain_semiconductor.py:1400-1505`):
     `En` (`gain.py:2145`, 8 B), `acc` (`gain.py:2173`, 8 B), `dchi_edge`
     (`gain_semiconductor.py:1411`, `float64`, 8 B, always real), `w_dchi`
     (`1412`, 8 B), `den` (`1414`, 8 B), `g_p_edge` (`1425`, `float64`, 8 B,
     always real), `dp` (`1438`, 8 B; `p_new` at `1433` replaces `p_old` at
     `1440` and is excluded), `E_new` (`1444`, 8 B), `e_half` (`1448`,
     `float64`, 8 B, always real), `stim_edge_rate` (`1452`, `float64`, 8 B,
     always real), `em_power_edge` (`1453`, `float64`, 8 B, always real),
     `p_dot` (`1456`, `float64`, 8 B, always real), `pow_density` (`1457`,
     `float64`, 8 B, always real), `e_new_sq` (`1495`, `float64`, 8 B, always
     real), `e_old_sq` (`1496`, `float64`, 8 B, always real), `dchi_next_edge`
     (`1501`, `float64`, 8 B, always real) = 16 x 8 = 128 B/edge. Excluded:
     `FourLevelGain` (`wakis/gain.py:2175-2200`, 7 step arrays) and
     `SaturableGain` (`wakis/gain.py:2277-2295`, 6 step arrays) are mutually
     exclusive `if/elif` branches bounded by the 16-array semiconductor step.
   - Setup transient (`wakis/gain.py:1985, 2026-2138` and
     `wakis/gain_semiconductor.py:1329-1356`): 72 B persistent + 168 B setup
     temporaries (`_box_edges` at `dispersive.py:793-813` = 104 B,
     `np.unique` at `gain.py:2053` = 24 B, `zeros_e` at `gain.py:2058` and
     `gain_semiconductor.py:1336` = 16 B, `itA, L_arr, tA, dV_E` at
     `gain_semiconductor.py:1343-1346` = 24 B) = 240 B/edge.

3. **Time-varying media** (`wakis/time_varying.py`, CPU-only: GPU rejected at
   `wakis/time_varying.py:973`; `_TIME_VARYING_BYTES = 152.0` B/edge,
   `_TIME_VARYING_TRANSIENT = 184.0` B/edge):
   - Persistent in `group` (`wakis/time_varying.py:1152-1164`, or magnetic
     H-group at `1189-1199`):
     `idx_host` (`wakis/time_varying.py:1154`, `int64`, 8 B, always integer;
     `idx` at `1155` aliases `idx_host` and is excluded), `weight` (`1156`,
     8 B), `eps_s` (`1157`, 8 B), `bg` (`1158`, 8 B), `eps_eff_current`
     (`1159`, 8 B), 1 `TimeVaryingDrude` pole `[pole, p, p_old]` (`1145,
     1160`, 2 x 8 = 16 B; `debye` at `1150, 1161` is excluded in the 1-Drude
     default), `D_before_switch` (`1162`, 8 B), `D_after_switch` (`1163`,
     8 B) = 9 x 8 = 72 B/edge.
   - Simultaneous step locals in `_one_step_time_varying`
     (`wakis/time_varying.py:1227-1285`):
     `En` (`1227`, 8 B), `eps_n` (`1254`, 8 B), `eps_np1` (`1255`, 8 B),
     `s_hat` (`1256`, 8 B), `beta_sum` (`1257`, 8 B), `delta_d_curl` (`1261`,
     8 B), `d_np1_minus` (`1262`, 8 B), `acc` (`1263`, 8 B), `den` (`1275`,
     8 B), `E_new` (`1276`, 8 B) = 10 x 8 = 80 B/edge. Excluded: `p_new`
     (`1267`) immediately replaces `p_old` at `1270`; `D_before_switch`,
     `D_after_switch`, and `eps_eff_current` are overwritten in place at
     `1281-1283`.
   - Setup transient (`wakis/time_varying.py:1066, 1115-1168` and
     `wakis/dispersive.py:793-813`): 72 B persistent + `zeros` (`1142`, 8 B)
     + `_box_edges` temporaries (`dispersive.py:793-813`, 104 B) = 184 B/edge.

4. **Cold plasma** (`wakis/plasma.py:57-79`, creating a 1-pole Drude
   `DispersiveMaterial` at `wakis/plasma.py:78` registered via
   `wakis/dispersive.py:863-945`, host and GPU; `_PLASMA_BYTES = 88.0` B/edge,
   `_PLASMA_TRANSIENT = 160.0` B/edge):
   - Persistent in `group` (`wakis/dispersive.py:932-942`):
     `idx_host` (`wakis/dispersive.py:934`, `int64`, 8 B, always integer; `idx`
     at `935` aliases `idx_host` on CPU and is an 8 B `int64` device array on
     GPU), `weight` (`936`, 8 B), `eps_s` (`937`, 8 B), `a1` (`938`, 8 B),
     `den` (`939`, 8 B), and 1 Drude pole `(p, p_old)` (`940`, 2 x 8 = 16 B;
     `debye` at `941` is empty for `cold_plasma` and excluded) = 7 x 8 =
     56 B/edge.
   - Simultaneous step locals in `_one_step_dispersive`
     (`wakis/dispersive.py:1037-1053`):
     `En` (`1037`, 8 B), `acc` (`1043`, 8 B), `p_new` (`1045`, 8 B), `E_new`
     (`1050`, 8 B) = 4 x 8 = 32 B/edge.
   - Setup transient (`wakis/dispersive.py:793, 872-942`): 160 B/edge
     (`bg, eps_e, beta_sum, s_hat, zeros` at `889-923` are freed on return).

5. **Tensor averaging coupling matrices** (`wakis/tensor_averaging.py` and
   `wakis/tensor_dispersive.py`, per cell holding 3 E edges and coupled edge
   pairs; `_TENSOR_BYTES = 3240.0` B/cell, `_TENSOR_GPU_BYTES = 456.0` B/cell,
   `_TENSOR_TRANSIENT = 5910.0` B/cell):
   - Host steady (`_TENSOR_BYTES = 3240.0` B/cell) and setup transient
     (`_TENSOR_TRANSIENT = 5910.0` B/cell) are the 3-grid mean fit to the
     traced calibration grids (`cells = 35937, 117649, 274625` with
     `tensor_cells = 17500, 59318, 140454` in
     `studies/estimate-aux-calibration/summary.json`, run `estaux-cal3`), not a
     held-out check, and must be re-measured after the
     `wakis/tensor_averaging.py` octant-overlap fix lands:
     - step-phase `measured_step_aux_bytes / tensor_cells` covers the
       504 B/cell `TensorOperator` and 264 B/cell `DispersiveNetwork`
       analytical terms plus the full-grid `self.W` / `_assembled["ieps"]`
       (`wakis/tensor_averaging.py:232-242, 290, 401`), multi-octant
       `pair_a, pair_b, pair_coef` / `Kp_host`
       (`wakis/tensor_averaging.py:400-415`), and `MaterialGrid` objects
       retained in the step phase;
     - setup-phase `measured_setup_aux_bytes / tensor_cells` covers
       multi-octant assembly buffers `recs_a, recs_b, recs_w`, `ea, eb, cw`,
       `_unique_rows`, and `coo_matrix`
       (`wakis/tensor_averaging.py:67-93, 168-196, 302-415`) on top of the
       built solver.
   - GPU share (`_TENSOR_GPU_BYTES = 456.0` B/cell) is unchanged: device arrays
     in `TensorOperator._to_backend` / `correct`
     (`wakis/tensor_averaging.py:423-424, 474-482`: `rows_dev` 24 B + `Kp`
     96 B + `e_old, delta, Kp @ delta` 72 B = 192 B/cell) plus
     `DispersiveNetwork._to_backend` / `reset`
     (`wakis/tensor_dispersive.py:125-156`: 264 B/cell) = 456 B/cell.
