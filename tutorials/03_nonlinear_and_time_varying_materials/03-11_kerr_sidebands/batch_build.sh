#!/usr/bin/env bash
# Tutorial 3.11 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands/batch_build.sh notebook  # figures + executed .ipynb
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands/batch_build.sh check     # tests
#
# The FIT runs are one Batch job each (see the notebook, "Reproduce"):
#   python $TUT/run_studies.py --run main|main40|base|pp_half|pp_double|ps_half|ps_double|chi3_zero|deg_4_3|swap|dt_half|cpw10|cpw40|cpw80
#   python $TUT/run_studies.py --summarize
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-11_kerr_sidebands
case "${1:-}" in
  notebook)
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb kerr_sidebands.py -o kerr_sidebands.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("kerr_sidebands.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "kerr_sidebands.ipynb")
print("executed kerr_sidebands.ipynb")
PY
    ;;
  check)
    python -m pytest -q -p no:cacheprovider tests/test_tut_03_11_kerr_sidebands.py
    ;;
  *)
    echo "usage: $0 notebook|check" >&2
    exit 2
    ;;
esac
