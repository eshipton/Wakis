"""Extract the digitized Melchert et al. (2023) Fig. 1(b) beta2 polyline from the audit table.

Reads ``melchert2023_parameters.md`` (section "Exact Digitized beta_2(lambda) Curve", decoded from the
vector stream of ``fig01_OM.pdf`` in arXiv:2211.00492v1; values are INFERRED from the plot) and writes
``../targets/melchert_fig1_beta2.json`` with wavelength [nm] and beta2 [ps^2/m].
"""

import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
text = (here / "melchert2023_parameters.md").read_text()
section = text.split("### Exact Digitized")[1].split("\n---")[0]
pairs = re.findall(r"`([0-9.]+)`\s*\|\s*`([+-][0-9.]+)`", section)
lam = [float(a) for a, _ in pairs]
b2 = [float(b) for _, b in pairs]
order = sorted(range(len(lam)), key=lam.__getitem__)
out = {
    "source": "arXiv:2211.00492v1 fig01_OM.pdf vector polyline, via notes/lit/melchert2023_parameters.md",
    "evidence_class": "INFERRED (digitized from vector plot)",
    "units": {"wavelength": "nm", "beta2": "ps^2/m"},
    "wavelength_nm": [lam[i] for i in order],
    "beta2_ps2_per_m": [b2[i] for i in order],
}
(here.parent / "targets" / "melchert_fig1_beta2.json").write_text(json.dumps(out, indent=1))
print(len(lam), "points")
