#!/bin/bash
# Figures + executed notebook of Tutorial 3.2 (run on Cloud Batch after run_batch.py has written data/).
set -euo pipefail
cd "$(dirname "$0")"
python make_figures.py
jupytext --to ipynb shg_maker_fringes.py -o shg_maker_fringes.ipynb
python - <<'PY'
import nbformat
from nbclient import NotebookClient
nb = nbformat.read("shg_maker_fringes.ipynb", as_version=4)
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
nbformat.write(nb, "shg_maker_fringes.ipynb")
PY
