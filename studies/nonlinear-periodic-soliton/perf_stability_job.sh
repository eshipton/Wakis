#!/bin/bash
# Stability job: long Kerr+Raman+Lorentz runs with 1e-6 seeded noise in all components, in parallel.
cd "$(dirname "$0")"; O=perf_out/stability; mkdir -p $O; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P="python -u perf_harness.py stability --noise 1e-6 --every 2000"
$P --steps 100000 --out $O/S1_base_s052.json > $O/S1.log 2>&1 &
$P --steps 400000 --dxt-factor 40 --s1d 0.8994 --out $O/S2_dxt40_s090.json > $O/S2.log 2>&1 &
$P --steps 400000 --s1d 0.9 --out $O/S3_dxt1_s090.json > $O/S3.log 2>&1 &
$P --steps 400000 --dxt-factor 40 --s1d 1.5 --out $O/S4_dxt40_s150.json > $O/S4.log 2>&1 &
$P --steps 400000 --dxt-factor 40 --s1d 1.9 --out $O/S6_dxt40_s190.json > $O/S6.log 2>&1 &
$P --steps 40000 --s1d 1.2 --force --every 100 --out $O/S5_ctrl_dxt1_s120.json > $O/S5.log 2>&1 &
$P --steps 40000 --dxt-factor 40 --s1d 2.05 --force --every 100 --out $O/S7_ctrl_dxt40_s205.json > $O/S7.log 2>&1 &
wait; tail -n 12 $O/*.log; echo done
