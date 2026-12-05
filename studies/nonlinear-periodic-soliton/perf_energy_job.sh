#!/bin/bash
# M0 (f_R = 0, lossless) energy-diagnostic history vs dt: oscillation (diagnostic time-level error) or secular drift?
cd "$(dirname "$0")"; O=perf_out/energy; mkdir -p $O; export OMP_NUM_THREADS=1
P="python -u perf_harness.py stability --f_R 0 --noise 0 --every 50"
$P --steps 66000 --s1d 0.2598 --out $O/E_s026.json > $O/a.log 2>&1 &
$P --steps 33000 --out $O/E_s052.json > $O/b.log 2>&1 &
$P --steps 19100 --dxt-factor 40 --s1d 0.8994 --out $O/E_s090.json > $O/c.log 2>&1 &
$P --steps 11500 --dxt-factor 40 --s1d 1.5 --out $O/E_s150.json > $O/d.log 2>&1 &
wait; echo done
