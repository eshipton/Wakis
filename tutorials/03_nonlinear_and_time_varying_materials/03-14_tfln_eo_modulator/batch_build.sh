#!/usr/bin/env bash
# Tutorial 3.14 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator/batch_build.sh sweeps   # cross-section sweeps -> data/
#   bash .../batch_build.sh td1d                                   # 1D Chi2Material Pockels check -> data/td_1d*.json
#   bash .../batch_build.sh td3d CPW                               # 3D rib phase-shift run -> data/td_3d_cpwCPW.json
#   bash .../batch_build.sh notebook                               # figures + executed .ipynb
#
# Launch from the laptop (project root), e.g.:
#   bin/batch-run tut314-sweeps WT tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator/data \
#       --machine n2-highmem-32 --no-race -- bash -c 'bash tutorials/.../03-14_tfln_eo_modulator/batch_build.sh sweeps'
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-14_tfln_eo_modulator
case "${1:-}" in
  sweeps)
    nproc
    python "$TUT/run_sweeps.py" --group all --jobs "$(nproc)" --out "$TUT/data"
    ;;
  td1d)
    python "$TUT/td_check.py" 1d --out "$TUT/data/td_1d.json" &
    python "$TUT/td_check.py" 1d_mutants --out "$TUT/data/td_1d_mutants.json" &
    wait
    ;;
  td3d)
    python "$TUT/td_check.py" 3d --cpw "${2:-16}" --volts 100 --out "$TUT/data/td_3d_cpw${2:-16}.json"
    ;;
  notebook)
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb tfln_eo_modulator.py -o tfln_eo_modulator.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("tfln_eo_modulator.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "tfln_eo_modulator.ipynb")
print("executed tfln_eo_modulator.ipynb")
PY
    ;;
  *)
    echo "usage: $0 sweeps|td1d|td3d CPW|notebook" >&2
    exit 2
    ;;
esac
