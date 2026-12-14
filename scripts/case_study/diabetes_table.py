"""Case-study table (tab:case in the main text): every number of the diabetes comparison.

Usage:
    python scripts/case_study/diabetes_table.py              -> tab_case.tex (main text)
    python scripts/case_study/diabetes_table.py _nonproper   -> tab_case_nonproper.tex

The argument is the --tag given to diabetes_analysis.py.
Reads:  results/case_study/diabetes_summary<tag>.json.
Writes: manuscript/tables/tab_case<tag>.tex, and prints the table.
"""
import json, os, sys
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
S = json.load(open(os.path.join("results", "case_study", f"diabetes_summary{TAG}.json")))
A = S["algos"]
f3 = lambda x: f"{x:.3f}".replace("-", "$-$")
rows = [("AG", "ag"), ("ARI", "ari"), ("MCD", "mcd"), ("MVD", "mvd"), (r"$\Delta G$", "dgini"), ("RVD", "rvd")]
L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
     r" & \multicolumn{3}{c}{$k$-means} & \multicolumn{3}{c}{Ward} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Metric & Synthetic & Bootstrap & Excess & Synthetic & Bootstrap & Excess \\", r"\midrule"]
for lab, m in rows:
    c = []
    for a in ("km", "hc"):
        e = A[a][m]; c += [f3(e["syn"]), f3(e["boot"]), f3(e["excess"])]
    L.append(f"{lab} & " + " & ".join(c) + r" \\")
    if m == "ari":
        L.append(r"\addlinespace")
L.append(r"\addlinespace")
c = []
for a in ("km", "hc"):
    e = A[a]["ari_clin"]; c += [f3(e["syn"]), f3(e["boot"]), f3(e["excess"])]
L.append(r"ARI (clinical) & " + " & ".join(c) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join("manuscript", "tables", f"tab_case{TAG}.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
