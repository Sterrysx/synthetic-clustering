# Repeat the n = 50, m = 100 comparison

This check uses 50 original replicates and 100 synthetic draws per
scenario. The total stays at 720,000 pairs. Allow about 22 GB for the
synthetic files. Use a fresh copy on a disk with enough space.

This run uses seed base 10016 and bootstrap seed 20261001. The main
study uses 16 and 20260929. The bootstrap seed is the first entry in
each Python seed vector. R starts a new shuffle and draws new scenario
seeds with `set.seed(10016)`. None of the 144 seeds occur in the main
study's `results/scenario_index.csv`. Keep that file for the filename
order (`g`) only. Stage 02 checks this order and ignores `scenario_seed`.

The synthesis seed is `base + g * 10000000 + r * 100000 + offset + d`.
The last five digits in the main study are 00017–01016 (proper) or
50017–51016 (nonproper). Here they are 10017–10116 (proper). These
ranges stay separate for every scenario and replicate.

Use the R packages of the main study. `make setup` installs any missing
package from CRAN, at its newest version, so first point `R_LIBS_USER`
(and `R_LIBS`, if used) at the library the main study used. Then check
that the versions printed at the end of `results/logs/00.log` match the
main study's `00.log`.

Run from the root of the committed study. The commands copy only code,
configuration and the seed index. All generated files stay in the copy.

```bash
set -euo pipefail
study=$PWD
run=$(mktemp -d -p "$(dirname "$PWD")")
git archive HEAD Makefile README.md pyproject.toml uv.lock config.json \
    simulate analyze checks results/scenario_index.csv | tar -x -C "$run"
cd "$run"
unset SYNTHCLUST_RESULTS SYNTHCLUST_ARM
export SYNTHCLUST_DATA="$run"
make setup
.venv/bin/python - <<'PY'
import json
from pathlib import Path

path = Path("config.json")
design = json.loads(path.read_text())
design["simulation"].update(n=50, m=100, random_seed_base=10016, bootstrap_seed=20261001)
path.write_text(json.dumps(design, indent=2))
PY
make 01 02 04 05
.venv/bin/python -m analyze.08_numbers bootstrap
diff -u "$study/results/n50_m100/bootstrap_summary.json" results/bootstrap_summary.json || true
diff -u "$study/results/n50_m100/fullrange_summary.json" results/fullrange_summary.json || true
```

The two stored summaries are in `results/n50_m100/`. Inspect any differences
before using new values. To adopt them, copy both files into the main
study's `results/n50_m100/`, then run `.venv/bin/python -m analyze.08_numbers extra`
and `.venv/bin/python -m analyze.09_tables` there: the first reads the stored
bootstrap summary for `results/v5_extra_numbers.json`, the second writes
`manuscript/tables/tabS_n50.tex`.
Keep the main configuration and the archived inputs unchanged.
