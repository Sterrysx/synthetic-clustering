# Cluster analysis of CART-synthesised data

Code for the article in `manuscript/`. It asks how well k-means and Ward's
method find the same groups in synthetic data (synthpop CART) as in the
original data.

The design crosses five factors into 144 scenarios: number of groups, group
separation, dimension, correlation and distribution (Normal or Gamma). Each
scenario has 5 original datasets and 1000 synthetic draws of each, so 720,000
original–synthetic pairs. A bootstrap of the original data gives the floor:
the change that resampling alone causes. A case study repeats the analysis on
the Reaven & Miller (1979) diabetes data.

## What is in the repository

| shipped | not shipped (made by the pipeline) |
|---|---|
| all code (R and Python), `config.json` | the datasets: 144 original and 144,000 synthetic Parquet files, 21 GB |
| the summaries every number in the article comes from: `results/*.json` | the large result tables `results/*.parquet` (about 160 MB) |
| the table and figure files: `manuscript/tables/`, `manuscript/figures/` | |
| the seed of every scenario: `results/scenario_index.csv` | |
| the m = 100 rerun table `results/khat_fidelity_full_m100.parquet`, read by `v5_tables.py` | |
| the case-study original data `results/case_study/diabetes_original.csv` | |

## Software

The stored results were made with:

- Python 3.12.13: scikit-learn 1.9.0, numpy 2.5.1, scipy 1.18.0, pandas 3.0.5,
  pyarrow 25.0.0, statsmodels 0.15.0. `uv.lock` pins every package.
- R 4.5.2: synthpop 1.9.2, rpart 4.1.24, arrow 25.0.0, mvtnorm, jsonlite;
  rrcov 1.7.7 for the case study.

## Install

You need [uv](https://docs.astral.sh/uv/) and R.

```bash
uv sync --extra dev     # Python environment in .venv (dev adds pytest)
Rscript R/setup.R       # R packages, into your personal R library
```

`R/setup.R` installs only what is missing and never writes to the system
library. It also prints which Parquet codecs `arrow` supports. The
default codec is `uncompressed`. To use ZSTD instead, set
`SYNTHCLUST_PARQUET_CODEC=zstd`; `R/setup.R` says how to get an `arrow` build
that supports it. `uv run convert-codec` rewrites existing files from one codec
to the other without changing a value.

## Reproduce

One command runs every stage, from the data to the PDFs:

```bash
make all          # runs scripts/pipeline.py
make watch        # in a second terminal: progress, read only
make status       # what exists now
```

The pipeline has 11 phases. Each one is skipped when its output exists and is
newer than its input. A killed run continues where it stopped: the data
generators skip files that exist, and the analysis stages keep one checkpoint
per (scenario, replicate) unit in `results/.partial_<stage>/`. Start at a later
phase with `uv run python scripts/pipeline.py --from N`.

| | phase | command run by the pipeline | wall time, 18 workers |
|---|---|---|---|
| 1 | environment | `Rscript R/setup.R`, `uv sync` | |
| 2 | original data | `Rscript R/generate_original.R` | seconds |
| 3 | synthetic data | `Rscript R/generate_synthetic.R` | 1.24 h |
| 4 | clustering | `uv run run-clustering` | 3.6–4.8 h |
| 5 | fidelity metrics | `uv run recompute-metrics` | 4.44 h |
| 6 | bootstrap floor | `python -m synthclust.bootstrap_null boot` | 6 min |
| 7 | scale-free metrics | `python -m synthclust.bootstrap_null relative` | 12 min |
| 8 | partition agreement (ARI) | `python -m synthclust.ari_null run` | |
| 9 | case study | `scripts/case_study/diabetes_synth.R`, `diabetes_orders.R`, `diabetes_analysis.py` | minutes |
| 10 | tables and figures | `bootstrap_null summarize` and `tables`, `ari_null summarize` and `table`, `v5_tables`, `make-supp-table`, `make-figures`, the case-study tables | 20 s |
| 11 | manuscript | `manuscript/build.sh main`, `build.sh supplementary` | 5 s |

Times are from an AMD Ryzen 9 9900X (12 cores, 46 GiB); Supplementary Table S9
gives how each was measured. No later phase reads the output of phase 4. It
stays because the article reports its cost. Cost grows linearly with `m` and
with the number of scenarios, and with the square of `N`.

## Check that the code still gives the stored results

```bash
make check-same   # about 2 minutes
```

`check_same` has four parts. `rows` recomputes a fixed sample of rows from the
raw data and compares them with the stored tables, value for value. `outputs`
rebuilds every summary, table and figure and compares it with the committed
file. `original` and `synthesis` run the R generators again (all 144 original
datasets, and draw 1 of every scenario) and compare the files. Run it after any
change to the code. It needs the datasets and the stored result tables.

The original datasets are equal to the stored ones in 120 of 144 files. The
other 24, the correlated Normal scenarios, differ by at most 4e-15, the last
digit, because their eigen decomposition depends on the LAPACK build.

## Seeds

`config.json` sets `random_seed_base = 16`. The seed of a synthetic draw is

    base + g * 10^7 + r * 10^5 + offset + d

with g the scenario's position in R's sorted file list, r the replicate and d
the draw. The offset is 0 for the main arm and 50,000 for the non-proper arm,
so the two arms never share a seed while m ≤ 50,000. R's `sort()` depends on
the locale, so `R/common.R` fixes the sort order (ICU, en_US) in the generator
and its workers. `results/scenario_index.csv` lists g, the Python index s used
by the bootstrap seeds, and the seed of each scenario; `generate_synthetic.R`
stops if its file order differs from that table. Checked: the synthesis gives
the same files under the C, C.UTF-8 and en_US.UTF-8 locales.

## Workers and memory

`SYNTHCLUST_WORKERS` sets the number of worker processes for every stage, R and
Python. The default is the number of cores minus 2. Each worker holds the
pairwise distances of one dataset, about `(N/1000)^2 × 8 MB`: small at the
default `N = 1000`, but 800 MB at `N = 10000`.

## The non-proper arm

`synthpop::syn()` resamples the data before it fits each variable's tree when
`proper = TRUE`, the setting used in the main study. The non-proper arm repeats
the study with `proper = FALSE` and splits the distortion into a tree part and a
resampling part:

```bash
REFERENCE=<folder with this arm's pilot draws> bash scripts/run_nonproper_arm.sh
```

It writes `data/synthetic_nonproper/`, `results/nonproper/`,
`results/arm_split.json` and `manuscript/tables/tabS_arms.tex`, and never
changes the main arm's files. Run it again after a kill: each step continues or
is skipped when done.

## Layout

```
config.json               the design: N, p, k, rho, separation, m, seeds
R/                        data generation: generate_original.R, generate_synthetic.R, setup.R
src/synthclust/           the Python stages (one module per stage) and paths.py
scripts/pipeline.py       runs every stage in order
scripts/case_study/       the diabetes case study
scripts/checks_v5/        checks cited in the supplementary material
scripts/run_nonproper_arm.sh   the non-proper arm
results/                  summaries (JSON), case-study results, seed table
manuscript/               the article, its tables and figures
docs/RERUN_n50_m100.md    how the n = 50, m = 100 rerun was made
tests/                    tests of the checkpoint and resume code
```

## Notes

- Two stages standardise the data in different ways, on purpose.
  `run_clustering.py` scales each dataset on its own. `recompute_metrics.py`
  fits the scaler on the original data and applies it to the synthetic data,
  so MCD and MVD are distances in one coordinate system. Its docstring says
  why.
- `manuscript/build.sh` runs `latexmk -pdf` and exits non-zero when LaTeX fails.
