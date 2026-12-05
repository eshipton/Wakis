import json, re, sys
src = sys.argv[1]; out = sys.argv[2]
lines = open(src).read().splitlines()
# digitized beta2 table: rows with backticked numbers in 6 columns
pts = []
for ln in lines:
    cells = re.findall(r"`([+-]?\d+\.\d+)`", ln)
    if (ln.startswith("| `") or ln.startswith("| — | — | `")) and len(cells) in (4, 6):
        for i in range(0, len(cells), 2):
            pts.append((float(cells[i]), float(cells[i + 1])))
pts.sort()
def find(pattern):
    for i, ln in enumerate(lines, 1):
        m = re.search(pattern, ln)
        if m:
            return float(m.group(1)), i
    raise SystemExit("not found: " + pattern)
scal = {}
for key, pat in {
    "zdw1_nm": r"lambda_\{\\mathrm\{Z1\}\}\\approx (\d+)\\,\\mathrm\{nm\}",
    "zdw2_nm": r"lambda_\{\\rm\{Z2\}\}\\approx (\d+)\\,\\mathrm\{nm\}",
    "caseB_beta2_ps2_per_m": r"beta_2\(\\omega_0\)\\approx (-\d\.\d+)\\,\\mathrm\{ps\^2/m\}",
    "caseB_lambda0_nm_arxiv": r"operating wavelength \$\\lambda_0=(\d+)\\,\\mathrm\{nm\}",
    "caseA_lambda0_nm": r"\(\$\\lambda_0=(\d+)\\,\\mathrm\{nm\}\$\)\"",
    "caseA_beta2_vector_ps2_per_m": r"\*\*\$\\beta_2 = (-\d\.\d+)\\,\\mathrm\{ps\^2/m\}\$\*\*",
    "gamma_w_per_m": r"We further use \$\\gamma=(\d+\.\d+)\\,",
    "caseA_t0_fs": r"t_0=(\d+)\\,\\mathrm\{fs\}\$\"` \(L542\)",
    "caseA_N": r"soliton of order \$N=(\d+)\$",
    "caseB_t0_ps": r"duration \$t_0=(\d\.\d+)\\,\\mathrm\{ps\}\$",
    "f_R_diamond": r"we here use \$f_\{R\}=(\d\.\d+)\$",
    "tau1_fs_diamond": r"\\tau_1 = (\d\.\d+)~\\mathrm\{fs\}",
    "tau2_fs_diamond": r"\\tau_2=(\d\.\d+)~\\mathrm\{fs\}",
}.items():
    v, ln = find(pat)
    scal[key] = {"value": v, "line": ln}
json.dump({"source": "notes/lit/melchert2023_parameters.md (main repo), parameter audit of arXiv:2211.00492v1 and doi:10.1016/j.diamond.2023.109939",
           "beta2_digitized_from_fig01_OM_pdf": {"note": "INFERRED in the audit: polyline vertices tabulated in the audit, decoded from the vector Fig. 1(b) of arXiv:2211.00492v1", "wavelength_nm": [p[0] for p in pts], "beta2_ps2_per_m": [p[1] for p in pts]},
           "scalars": scal}, open(out, "w"), indent=1)
print(len(pts), json.dumps(scal))
