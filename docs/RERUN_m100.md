# Repeat the separate m = 100 run

Supplementary Section S8 compares the main study (m = 1000) with a
separate run of the same design at m = 100. That run keeps the main
study's original datasets and draws 100 new synthetic datasets per
original replicate with seeds the main study does not use. Its output is
`results/khat_fidelity_full_m100.parquet` (72,000 rows), which
`analyze/08_numbers.py extra` compares with the main table.

The synthesis seed is `base + g * 10000000 + r * 100000 + offset + d`.
This run sets `random_seed_base` to 20016, so the last five digits are
20017–20116. The main study uses 00017–01016 (proper) and 50017–51016
(nonproper); the n = 50 run uses 10017–10116. No seed is shared.

The base also seeds the original datasets, so do not run stage 01 here:
copy the main study's originals instead. Stage 02 checks the file order
against `results/scenario_index.csv` and ignores its `scenario_seed`.
Allow about 2.1 GB for the synthetic files.

Use the R packages of the main study. `make setup` installs any missing
package from CRAN, at its newest version, so first point `R_LIBS_USER`
(and `R_LIBS`, if used) at the library the main study used. Then check
that the versions printed at the end of `results/logs/00.log` match the
main study's `00.log`.

Run from the root of the committed study, with `SYNTHCLUST_DATA` set to
the main study's data root.

```bash
set -euo pipefail
study=$PWD
data="${SYNTHCLUST_DATA:?set SYNTHCLUST_DATA to the main data root}"
run=$(mktemp -d -p "$(dirname "$PWD")")
git archive HEAD Makefile README.md pyproject.toml uv.lock config.json \
    simulate analyze checks results/scenario_index.csv | tar -x -C "$run"
mkdir -p "$run/data"
cp -a "$data/data/original" "$run/data/"
cd "$run"
unset SYNTHCLUST_RESULTS SYNTHCLUST_ARM
export SYNTHCLUST_DATA="$run"
make setup
.venv/bin/python - <<'PY'
import json
from pathlib import Path

path = Path("config.json")
design = json.loads(path.read_text())
design["simulation"].update(m=100, random_seed_base=20016)
path.write_text(json.dumps(design, indent=2))
PY
make 02 04
cp results/khat_fidelity_full.parquet "$study/results/khat_fidelity_full_m100.parquet"
```

Then, in the study, rerun `.venv/bin/python -m analyze.08_numbers extra`
(proper arm) to refresh `results/v5_extra_numbers.json`. Supplement S8 prints
`m100_vs_m1000_max_abs_diff_marginal_means_separate_run`, rounded up to four
decimals. Last, run `manuscript/joc_prep/verify_numbers.py` and check that the
"Supp S8" row reads OK.
