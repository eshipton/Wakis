#!/bin/bash
# Profile job: one process at a time (clean single-core timings), then equivalence checks.
cd "$(dirname "$0")"; O=perf_out/profile; mkdir -p $O; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="python -u perf_harness.py"
for nz in 1311 5244 20976; do
  st=$(( nz==1311 ? 4000 : (nz==5244 ? 1500 : 500) ))
  $P profile --nz $nz --steps $st --out $O/prof_nz${nz}_base.json
  $P profile --nz $nz --steps $st --exonly --out $O/prof_nz${nz}_exonly.json
  $P profile --nz $nz --steps $st --nx 1 --out $O/prof_nz${nz}_nx1.json
  $P profile --nz $nz --steps $st --nx 1 --exonly --out $O/prof_nz${nz}_nx1_exonly.json
  $P equivalence --nz $nz --steps $st --out $O/eq_nz${nz}_base.json
  $P equivalence --nz $nz --steps $st --nx 1 --exonly --out $O/eq_nz${nz}_nx1_exonly.json
done
# same-dt equivalence of transverse variants (Nz=1311, 4000 steps)
$P equivalence --steps 4000 --exonly --out $O/eq_exonly.json
$P equivalence --steps 4000 --nx 1 --out $O/eq_nx1.json
$P equivalence --steps 4000 --dxt-factor 40 --out $O/eq_dxt40.json
echo done
