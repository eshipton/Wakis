# Study: Cross-Solver RF Benchmark Suite (`studies/rf-bench`)

CLI driver (`run_rf_bench.py`), mutation verification script
(`run_mutations.py`), figure generator (`plot_rf_bench.py`), and external-tool
protocol (`external/`) for `wakis.benchmarks.rf`.

## Pre-Registered Predictions (`wakis.benchmarks.rf.cases.PREDICTIONS`)

* **P1**: `sphere-rcs`, `wakis-cart-conformal`: reaches `0.5` dB at or before
  `15` cells per radius; error about first order.
* **P2**: `sphere-rcs`, `wakis-cart-staircase`: does not reach `0.5` dB on the
  ladder (radius error `O(h)`, `sigma ~ a^6` at the Rayleigh end).
* **P3**: `wr90-slab`: error about second order in `h` (grid dispersion);
  `0.05` reached at or before `31` cells across `a`.
* **P4**: `wr90-post`: conformal reaches `0.05` at or before `46` cells across
  `a`; staircase is worse at equal resolution and about first order.
* **P5**: `wr90-empty`: error `<= 0.05` from `20` cells across `a`.
* **P6**: the largest RCS dB error of a converging arm sits near the first
  minimum of the Mie curve, not at the Rayleigh end.

## Command-Line Usage (`studies/rf-bench/run_rf_bench.py`)

```bash
# List all active and control (case, arm, rung) tasks with preflight estimates:
python studies/rf-bench/run_rf_bench.py list

# Run R fresh-process repeats of a single task sequentially:
python studies/rf-bench/run_rf_bench.py run \
    --case wr90-slab --arm wakis-cart-conformal --rung 0 --repeats 3 --out rfb_out

# Run the quick check (rungs 0-1 for wakis-cart-conformal, rung 0 for
# wakis-cart-staircase, timing_valid=false, self_check == 1000):
python studies/rf-bench/run_rf_bench.py quick --out rfb_quick --jobs 4

# Merge per-task JSON records from a directory:
python studies/rf-bench/run_rf_bench.py merge \
    --indir rfb_out --out rfb_merged.json

# Build a reference file from uncontended ladder records (requires R >= 3):
python studies/rf-bench/run_rf_bench.py make-reference \
    --records rfb_merged.json --arm wakis-cart-conformal --out rfb_ref.json

# Score an arm against a reference in ladder or pinned mode:
python studies/rf-bench/run_rf_bench.py score \
    --records rfb_merged.json --reference rfb_ref.json \
    --mode ladder --arm wakis-cart-conformal --out rfb_score.json

# Print Cloud Batch job commands for the coordinator:
python studies/rf-bench/run_rf_bench.py batch-plan \
    --arms wakis-cart-conformal wakis-cart-staircase \
    --repeats 3 --worktree wt-w5-bench --prefix rfb1 --machine n2-standard-4

# Render figures (rf_bench_spectra.png, rf_bench_convergence.png, rf_bench_score.png):
python studies/rf-bench/plot_rf_bench.py \
    --results rfb_quick/rf_bench_quick.json --outdir rfb_figs

# Run mutation checks MU1-MU10:
python studies/rf-bench/run_mutations.py
```

## Record, Reference, Suite, and Score JSON Schemas

* **Record (`schema: "rfbench-record/1"`)**:
  `suite_version`, `case`, `arm`, `rung`, `resolution`, `repeat`, `metrics`
  (`metric`, `error`, `error_unit`, `gate`, `gate_pass`, `target_pass`,
  `argmax_freq_hz`, `reference_uncertainty`, `diagnostics`, `spectra`),
  `cost` (`setup_s`, `solve_s`, `post_s`, `total_s`, `cells`, `unknowns`,
  `steps`, `dt_s`, `peak_rss_bytes`, `baseline_rss_bytes`, `n_solves`,
  `backend`, `threads`, `info`), `machine` (`machine_type`, `provisioning`,
  `cpu`, `cores`, `ram_bytes`, `os`, `arch`, `python`, `numpy`, `scipy`),
  `commit`, `preflight`, `synthetic`, `timing_valid`, `import_s`, `wall_s`.
* **Suite (`schema: "rfbench-suite/1"`)**:
  `suite_version`, `quick`, `predictions`, `records`, `table`, `self_check`.
* **Reference (`schema: "rfbench-reference/1"`)**:
  `suite_version`, `arm`, `machine` (`machine_type`, `cpu`), `cases`
  (`certified_rung`, `resolution`, `time_s`, `ln_time_se`, `error`,
  `n_repeats`).
* **Score (`schema: "rfbench-score/1"`)**:
  `suite_version`, `arm`, `mode`, `reference`, `score`, `complete`,
  `partial_score`, `ln_score_se`, `ratios`, `times_s`, `invalid`, `n_cases`,
  `n_repeats`.
