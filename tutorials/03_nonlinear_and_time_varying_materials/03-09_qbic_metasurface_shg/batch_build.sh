#!/usr/bin/env bash
# Tutorial 3.9 Batch entry points (run from the repository root on a Cloud Batch VM).
#
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg/batch_build.sh notebook  # summary, figures, executed .ipynb
#   bash tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg/batch_build.sh check     # tests + mutation evidence
#
# The studies run as separate Batch jobs, launched from the laptop (see the notebook, "Reproduce"):
#   python $TUT/run_studies.py --group calib_linear --jobs 16                 # one n2-standard-16 job
#   python $TUT/run_studies.py --group shg --case a10 --n-per <n*> --jobs 4    # one job per SHG case
set -euo pipefail
TUT=tutorials/03_nonlinear_and_time_varying_materials/03-09_qbic_metasurface_shg
case "${1:-}" in
  notebook)
    python "$TUT/summarize.py"
    python "$TUT/make_figures.py"
    cd "$TUT"
    jupytext --to ipynb qbic_metasurface_shg.py -o qbic_metasurface_shg.ipynb
    python - <<'PY'
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("qbic_metasurface_shg.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "qbic_metasurface_shg.ipynb")
print("executed qbic_metasurface_shg.ipynb")
PY
    ;;
  check)
    python -m pytest -q -p no:cacheprovider tests/test_tut_03_09_qbic_metasurface_shg.py
    python "$TUT/mutation_check.py"
    ;;
  *)
    echo "usage: $0 notebook|check" >&2
    exit 2
    ;;
esac
