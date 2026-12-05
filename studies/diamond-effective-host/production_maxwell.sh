#!/bin/bash
# Production Maxwell runs (case A, Melchert-fit host) + BFME/FME references. One single-threaded process per run.
set -u
export OMP_NUM_THREADS=1
OUT=${1:-results/maxwell_prod}
mkdir -p "$OUT"
T="--dx-transverse-nm 1000 --nx-transverse 1 --nl-ex-edges-only --courant 0.9"
for DZ in 25 12p5; do
  H=results/host_melchert_fig1_discrete_dz${DZ}nm.json; R=results/diamond_raman_host_melchert_fig1_discrete_dz${DZ}nm.json
  for V in melchert phonon_line; do
    python run_diamond_maxwell.py --host-json $H --raman-json $R --mode nonlinear --raman-variant $V $T --box-t0-multiple 100 --z-max-mm 3 --tag prod_dz${DZ}_${V}_z3 --out "$OUT" > "$OUT/prod_dz${DZ}_${V}_z3.log" 2>&1 &
    python run_diamond_maxwell.py --host-json $H --raman-json $R --mode nonlinear --raman-variant $V $T --box-t0-multiple 150 --z-max-mm 6 --tag prod_dz${DZ}_${V}_z6 --out "$OUT" > "$OUT/prod_dz${DZ}_${V}_z6.log" 2>&1 &
  done
done
python bfme_diamond.py --host-json results/host_melchert_fig1_discrete_dz25nm.json --raman-json results/diamond_raman_host_melchert_fig1_discrete_dz25nm.json --variants melchert,phonon_line,none --box-t0-multiple 100 --z-max-mm 3 --tag prod_dz25_z3 --out "$OUT" > "$OUT/bfme.log" 2>&1 &
wait
ls -la "$OUT"
