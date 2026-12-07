#!/usr/bin/env bash
# Tutorial 3.8 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg/batch_build.sh notebook  # figures + executed .ipynb
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg/batch_build.sh check     # tests + mutation evidence
#
# The studies run one Batch job per group / time-domain case (see the notebook, "Reproduce"):
#   python $TUT/run_studies.py --group conv|spectrum|geometry|modal [--h 10e-9] --jobs N
#   python $TUT/run_studies.py --group td --h 30e-9 --n-periods 3 [--period-scale s] [--d-zero] --tag _name
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-08_tfln_shg
case "${1:-}" in
  notebook)
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb tfln_shg.py -o tfln_shg.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("tfln_shg.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "tfln_shg.ipynb")
print("executed tfln_shg.ipynb")
PY
    ;;
  check)
    python -m pytest -q -p no:cacheprovider tests/test_tut_03_08_tfln_shg.py
    python "$TUT/mutation_check.py"
    ;;
  *)
    echo "usage: $0 notebook|check" >&2
    exit 2
    ;;
esac
