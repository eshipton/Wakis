#!/bin/bash
# One-factor-at-a-time diagnostics for the Maker-fringe residual (run on Cloud Batch, one process per core).
set -u
cd "$(dirname "$0")"; mkdir -p results
cat <<'L' | xargs -P "$(nproc)" -L 1 bash -c 'OMP_NUM_THREADS=1 python maker_diagnostics.py "$@" --out results/$0.json > results/$0.log 2>&1'
baseline
later12 --extra-periods 12
later24 --extra-periods 24
avg12 --n-avg 12
hann12 --n-avg 12 --window hann
matched --entry matched
cpw20 --cpw 20
cpw60 --cpw 60
cpw80 --cpw 80
de040 --delta-eps 0.40
de120 --delta-eps 1.20
L
tail -n 2 results/*.log
