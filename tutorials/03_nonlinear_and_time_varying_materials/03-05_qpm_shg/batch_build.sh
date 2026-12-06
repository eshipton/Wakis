#!/usr/bin/env bash
# Tutorial 3.5 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/batch_build.sh sweeps    # all sweeps -> data/
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/batch_build.sh notebook  # figures + executed .ipynb
#
# Launch from the laptop (project root), e.g.:
#   bin/batch-run tut35-sweeps WT tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg/data \
#       --machine n2-standard-32 --no-race -- bash -c 'bash tutorials/.../03-05_qpm_shg/batch_build.sh sweeps'
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-05_qpm_shg
case "${1:-}" in
  sweeps)
    nproc
    python "$TUT/run_sweeps.py" --group all --jobs "$(nproc)" --out "$TUT/data"
    ;;
  notebook)
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb qpm_shg.py -o qpm_shg.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("qpm_shg.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "qpm_shg.ipynb")
print("executed qpm_shg.ipynb")
PY
    ;;
  *)
    echo "usage: $0 sweeps|notebook" >&2
    exit 2
    ;;
esac
