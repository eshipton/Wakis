#!/usr/bin/env bash
# Tutorial 3.13 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/batch_build.sh notebook  # figures + executed .ipynb
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability/batch_build.sh check     # tests
#
# The simulations: python $TUT/run_batch.py <case> (one Batch job per case, see the notebook, "Reproduce").
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-13_phc_bistability
case "${1:-}" in
  notebook)
    python "$TUT/analyse.py"
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb phc_bistability.py -o phc_bistability.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("phc_bistability.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "phc_bistability.ipynb")
print("executed phc_bistability.ipynb")
PY
    ;;
  check)
    python -m pytest -q -p no:cacheprovider tests/test_tut_03_13_phc_bistability.py
    ;;
  *)
    echo "usage: $0 notebook|check" >&2
    exit 2
    ;;
esac
