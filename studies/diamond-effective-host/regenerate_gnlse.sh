#!/bin/bash
# GNLSE reference runs (deterministic). Run from this folder after regenerate_fits.sh.
set -eu
export OMP_NUM_THREADS=1
OUT=${1:-results/gnlse}
mkdir -p "$OUT"
HM=results/host_melchert_fig1_discrete_dz25nm.json
HR=results/host_modesolver_richardson_discrete_dz25nm.json
python gnlse_diamond.py --case B --raman none,melchert,phonon_line --dispersion target --tag caseB --out "$OUT" &
python gnlse_diamond.py --case A --raman none,melchert,phonon_line --dispersion target,host --host-json "$HM" --tag caseA_melchertfit --out "$OUT" &
python gnlse_diamond.py --case A --raman melchert,phonon_line --dispersion host --host-json "$HM" --prefactor maxwell_1d --tag caseA_melchertfit_mx1d --out "$OUT" &
python gnlse_diamond.py --case A --raman melchert,phonon_line --dispersion host --host-json "$HR" --tag caseA_richardsonfit --out "$OUT" &
wait
python plot_gnlse.py "$OUT"/gnlse_caseA_melchertfit.json "$OUT"/gnlse_caseB.json --out figures
ls -la "$OUT" figures
