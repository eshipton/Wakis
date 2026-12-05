#!/bin/bash
# Regenerate all host-fit results and figures (deterministic, no LLM). Run from this folder.
set -eu
export OMP_NUM_THREADS=1
OUT=results
mkdir -p "$OUT" figures
for T in melchert_fig1 modesolver_richardson; do
  for DZ in 25 12.5; do
    python fit_host.py --target "$T" --dz-nm "$DZ" --out "$OUT"
  done
  python fit_host.py --target "$T" --dz-nm 25 --fit-mode continuous --out "$OUT"
done
# wide-band variant (shows where the Lorentz host diverges when asked to cover the DW band)
mkdir -p "$OUT/wideband"
python fit_host.py --target melchert_fig1 --dz-nm 25 --band-lo-nm 650 --band-hi-nm 1400 --out "$OUT/wideband"
# modesolver target forced to the ZDW-Richardson value (832 nm)
mkdir -p "$OUT/zdw832"
Z=$(python -c "import json;print(json.load(open('targets/richardson_peter_modesolver.json'))['zdw_extrapolated'][0])")
python fit_host.py --target modesolver_richardson --dz-nm 25 --zdw-target-nm "$Z" --out "$OUT/zdw832"
for H in "$OUT"/host_*_discrete_*.json; do python diamond_raman.py --host-json "$H" --out "$OUT"; done
python plot_fit.py "$OUT"/host_melchert_fig1_discrete_dz25nm.json "$OUT"/host_modesolver_richardson_discrete_dz25nm.json "$OUT"/wideband/host_*.json --out figures
ls -la "$OUT" figures
