#!/usr/bin/env bash
# Tutorial 3.15 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator/batch_build.sh sweeps        # cross-section sweeps -> data/
#   bash .../batch_build.sh td3d CPW NSLOT                                       # 3D slot phase-shift run -> data/td_3d_cpwCPW.json
#   bash .../batch_build.sh notebook                                             # figures + executed .ipynb
#
# Launch from the laptop (project root), e.g.:
#   bin/batch-run tut315-sweeps WT tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator/data \
#       --machine n2-highmem-16 --no-race -- bash -c 'bash tutorials/.../03-15_soh_slot_modulator/batch_build.sh sweeps'
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-15_soh_slot_modulator
case "${1:-}" in
  sweeps)
    nproc
    python "$TUT/run_sweeps.py" --group all --jobs "$(nproc)" --out "$TUT/data"
    ;;
  td3d)
    python "$TUT/td_check.py" --cpw "${2:-12}" --n-slot "${3:-8}" --volts 5 --out "$TUT/data/td_3d_cpw${2:-12}.json"
    ;;
  notebook)
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb soh_slot_modulator.py -o soh_slot_modulator.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("soh_slot_modulator.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "soh_slot_modulator.ipynb")
print("executed soh_slot_modulator.ipynb")
PY
    ;;
  *)
    echo "usage: $0 sweeps|td3d CPW NSLOT|notebook" >&2
    exit 2
    ;;
esac
