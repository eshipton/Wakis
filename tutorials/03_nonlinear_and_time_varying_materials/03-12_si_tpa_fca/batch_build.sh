#!/usr/bin/env bash
# Tutorial 3.12 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/batch_build.sh notebook  # figures + executed .ipynb
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca/batch_build.sh check     # tests
#
# The simulations: python $TUT/run_batch.py (one n2-standard-32 job, see the notebook, "Reproduce").
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-12_si_tpa_fca
case "${1:-}" in
  notebook)
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb si_tpa_fca.py -o si_tpa_fca.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("si_tpa_fca.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "si_tpa_fca.ipynb")
print("executed si_tpa_fca.ipynb")
PY
    ;;
  check)
    python -m pytest -q -p no:cacheprovider tests/test_tut_03_12_si_tpa_fca.py tests/test_164_tpa_free_carriers.py
    ;;
  *)
    echo "usage: $0 notebook|check" >&2
    exit 2
    ;;
esac
