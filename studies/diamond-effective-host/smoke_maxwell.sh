#!/bin/bash
# Maxwell smoke on Batch: linear k_d check, mutation control, short nonlinear runs, timing, production configs.
set -u
export OMP_NUM_THREADS=1
OUT=${1:-results/maxwell_smoke}
mkdir -p "$OUT"
F="--box-t0-multiple 23 --dx-transverse-nm 1000 --nx-transverse 1 --nl-ex-edges-only"
H25=results/host_melchert_fig1_discrete_dz25nm.json;   R25=results/diamond_raman_host_melchert_fig1_discrete_dz25nm.json
H12=results/host_melchert_fig1_discrete_dz12p5nm.json; R12=results/diamond_raman_host_melchert_fig1_discrete_dz12p5nm.json
python run_diamond_maxwell.py --host-json $H25 --raman-json $R25 --mode linear $F --n-passes 4 --tag lin_dz25 --out "$OUT" > "$OUT/lin_dz25.log" 2>&1 &
python run_diamond_maxwell.py --host-json $H12 --raman-json $R12 --mode linear $F --n-passes 4 --tag lin_dz12p5 --out "$OUT" > "$OUT/lin_dz12p5.log" 2>&1 &
python run_diamond_maxwell.py --host-json $H25 --raman-json $R25 --mode linear $F --n-passes 2 --mutate-ir-pole-scale 1.02 --tag lin_dz25_mut --out "$OUT" > "$OUT/lin_mut.log" 2>&1 &
python run_diamond_maxwell.py --host-json $H25 --raman-json $R25 --mode nonlinear --raman-variant melchert $F --z-max-mm 0.5 --tag nl_dz25_melchert --out "$OUT" > "$OUT/nl_m.log" 2>&1 &
python run_diamond_maxwell.py --host-json $H25 --raman-json $R25 --mode nonlinear --raman-variant phonon_line $F --z-max-mm 0.5 --tag nl_dz25_phonon --out "$OUT" > "$OUT/nl_p.log" 2>&1 &
python run_diamond_maxwell.py --host-json $H25 --raman-json $R25 --mode nonlinear --raman-variant melchert --box-t0-multiple 100 --dx-transverse-nm 1000 --nx-transverse 1 --nl-ex-edges-only --z-max-mm 0.35 --tag nl_dz25_box100_timing --write-production-configs --prod-host-json $H25 --prod-host-json $H12 --out "$OUT" > "$OUT/nl_box100.log" 2>&1 &
python run_diamond_maxwell.py --host-json $H12 --raman-json $R12 --mode nonlinear --raman-variant melchert --box-t0-multiple 100 --dx-transverse-nm 1000 --nx-transverse 1 --nl-ex-edges-only --z-max-mm 0.35 --tag nl_dz12p5_box100_timing --out "$OUT" > "$OUT/nl_box100_12.log" 2>&1 &
wait
tail -3 "$OUT"/*.log
ls -la "$OUT"
