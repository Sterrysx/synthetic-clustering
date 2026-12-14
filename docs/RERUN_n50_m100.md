# Rerun with n = 50 original datasets and m = 100 synthetic draws per scenario

The supplementary material reports this rerun as a robustness check. It keeps
the number of synthetic-versus-original pairs of the main run
(144 × 50 × 100 = 720,000), so compute and disk are about the same:

* wall time about 9.3–10.5 h with 18 workers (Supplementary Table S9), plus
  about 1 h for the bootstrap floor (7,200 original datasets × B = 30);
* about 22 GB of synthetic Parquet.

Its summaries are in `results/n50_m100/`. `scripts/checks_v5/n50_table.py`
compares them with the main run and writes `manuscript/tables/tabS_n50.tex`.

**Do not run it in place.** `config.json`, `results/` and `data/` are shared by
every stage, so a run in the main checkout would overwrite the m = 1000 results
the article is built on. Use a separate copy:

```bash
# 1. a separate working copy, without data or results (but with the seed table)
rsync -a --exclude data --exclude results --exclude .venv ./ ../synthclust-n50/
mkdir -p ../synthclust-n50/results && cp results/scenario_index.csv ../synthclust-n50/results/
cd ../synthclust-n50
# 2. design: n = 50 replicates, m = 100 draws, everything else unchanged
python - <<'EOF'
import json; c = json.load(open("config.json"))
c["simulation"]["n"] = 50; c["simulation"]["m"] = 100
json.dump(c, open("config.json", "w"), indent=2)
EOF
# 3. data in a folder of your choice
export SYNTHCLUST_DATA=/path/to/n50-data
mkdir -p "$SYNTHCLUST_DATA"
# 4. every stage
make all
# 5. copy the two summaries back
cp results/bootstrap_summary.json results/fullrange_summary.json <main checkout>/results/n50_m100/
```

Notes

* Synthetic seeds are `16 + g·10^7 + r·10^5 + d`; with r ≤ 50 and d ≤ 100 no two
  draws share a seed. The scenario index g follows R's sort order, which
  `R/common.R` fixes for every locale.
* Some labels in the output of `bootstrap_null summarize` and `tables` say
  "720" datasets or n = 5. They do not change any number.
