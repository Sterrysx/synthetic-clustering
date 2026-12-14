# Repeat the n = 50, m = 100 comparison

This check uses 50 original replicates and 100 synthetic draws per
scenario. The total stays at 720,000 pairs. Allow about 22 GB for the
synthetic files. Use a fresh copy on a disk with enough space.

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
design["simulation"].update(n=50, m=100)
path.write_text(json.dumps(design, indent=2))
PY
make 01 02 04 05
.venv/bin/python -m analyze.08_numbers bootstrap
diff -u "$study/results/n50_m100/bootstrap_summary.json" results/bootstrap_summary.json
diff -u "$study/results/n50_m100/fullrange_summary.json" results/fullrange_summary.json
```

The two stored summaries are in `results/n50_m100/`. Inspect any differences
before using new values. The main study reads the stored bootstrap summary
in `analyze/09_tables.py` to write `manuscript/tables/tabS_n50.tex`.
Keep the main configuration and the archived inputs unchanged.
