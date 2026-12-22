# Cluster analysis of CART-synthesised data

The study compares k-means and Ward clustering on original and synthetic
data. It crosses five factors in 144 scenarios. Each scenario has five
original datasets and 1,000 CART draws per dataset, for 720,000 pairs.
A bootstrap measures how much clustering changes from resampling alone.
The diabetes case study repeats the comparison for six variable orders.

> **Review copy.** This anonymised copy leaves out the manuscript sources.
> It keeps the generated tables and figures in `manuscript/tables/`,
> `manuscript/figures/` and `manuscript/supp_table.tex`. The `manuscript`
> stage cannot run here, so use `make simulate analyze` instead of `make all`.

## Run the study

Use GNU Make, Bash, uv, Python 3.13 (`.python-version`) and R with ICU. The papers need
latexmk, pdfLaTeX and BibTeX. Run these commands from the repository root.
Use a separate copy to keep published results intact.

```bash
make setup
make test
make all WORKERS=18
```

Setup runs `uv sync --locked --extra dev` and `Rscript simulate/00_setup.R`.
It installs missing R packages in your personal library and checks Arrow
on available files. `uv.lock` pins the Python packages. R packages are
unpinned. The study used R 4.5.2, synthpop 1.9.2, rpart 4.1.24,
mvtnorm 1.4.2, Arrow 25.0.0 and rrcov 1.7.7 (also recorded in
`results/logs/00.log` and `results/case_study/diabetes_synth_info.json`).
Exact reproduction needs these versions.

Plan for about 21 GB of datasets, and another 26 GB for the non-proper arm. Set `SYNTHCLUST_DATA` to their parent
directory before running Make. By default the generators create a directory
named `data` in the repository. Set `SYNTHCLUST_WORKERS` or pass `WORKERS`
to limit parallel processes. Each analysis worker uses one numerical thread.
Parquet files default to uncompressed. To change the original files in place,
use `make convert-codec SYNTHCLUST_PARQUET_CODEC=zstd` after checking R
supports ZSTD. Add `ARGS=--synthetic` to include synthetic files.

## Stages

`make all` runs `make simulate`, `make analyze` and `make manuscript` in order.
A numbered target such as `make 04` runs one stage with existing inputs.

| Target | Work |
|---|---|
| 00 | Install packages and check codecs |
| 01 | Generate 144 original files |
| 02 | Generate 144,000 synthetic files |
| 03 | Synthesize diabetes data in six orders |
| 04 | Measure cluster count agreement and geometric fidelity |
| 05 | Compute the bootstrap floor and relative metrics |
| 06 | Measure partition agreement with the adjusted Rand index (ARI) |
| 07 | Analyse all six case orders |
| 08 | Write summaries and sensitivity results |
| 09 | Write LaTeX tables and the Markdown appendix |
| 10 | Draw nine figures in PDF and PNG |
| manuscript | Build both papers with `manuscript/build.sh` |

The R stages live in `simulate/`, the Python stages in `analyze/`.
For example, run `.venv/bin/python -m analyze.05_floor boot` for the
bootstrap alone. The analysis scales both datasets with the original
dataset's mean and standard deviation.

Use `make status` for one snapshot or `make watch` in another terminal for
progress and estimated time left. Each stage logs under `results/` in a
directory named `logs`. Restart with the same command. Make checks each
completion stamp and its outputs. The generators keep completed files.
Analysis stages keep a checkpoint per scenario and replicate until merge.
Resume checks the configuration, arm, data path and code against each
checkpoint folder's `manifest.json`. If it is missing or differs, delete
the reported folder to recompute that stage. `make clean-results` removes
all checkpoints, merged tables and stamps for the selected arm.
`make all FROM=05` checks earlier outputs before continuing at 05.
Use a fresh copy and dataset root when changing the design.

## Inputs and outputs

`config.json` sets the grid, simulation and case synthesis seeds, CART
minimum leaf size, and simulation bootstrap seed and count. The two arms
share the case bootstrap seed (`case_study.seed_proper`).
`results/scenario_index.csv` records the main study's scenario seeds and
order. The n = 50 check uses its own seeds and the same filename order.
The main study's synthetic seed is
`16 + g × 10000000 + r × 100000 + offset + d`. Here g is the one-based
ICU sort position, r the replicate and d the draw. The offset is zero
for proper synthesis and 50,000 for nonproper synthesis.

Git includes the summaries in `results/`, the case original in
`results/case_study/diabetes_original.csv`, and the paper's tables and
figures in `manuscript/tables/` and `manuscript/figures/`. Generate the
five large analysis tables and case draws locally. Keep these inputs
for the sensitivity analyses and scaling plot.

- `results/khat_fidelity_full_m100.parquet` (see `docs/RERUN_m100.md`)
- `results/n50_m100/` (see `docs/RERUN_n50_m100.md`)
- `results/scaling_timings.json` (`make timing`)

## Checks

`make verify` checks dataset names, readability and row counts. With the
datasets and merged tables in place, run `make check`. It compares 12 units
at draws 1, 500 and 1,000 and bootstrap indices 0 and 29. It rebuilds
outputs, originals and the first synthetic draw in temporary directories.
Rows and draws must match exactly. The 24 correlated Normal originals can
differ by up to 4e-15 across LAPACK builds. For historical summaries the
check allows relative rounding of 1e-9. If figure bytes differ it compares
pixels, using pdftoppm for PDFs.

Use `make check-full BASE="$BASE"` with an independent complete reference
tree. This runs `checks/compare.py` with exact values and figure bytes.
`make seeds` checks independent seeds. `make diagnose` times one R task.

Run `make timing` for the strong-scaling curve of Supplementary Figure S2
(writes `results/scaling_timings.json`) and `make timing-threads` for the
thread benchmark. Run them on an otherwise idle machine. These times are
excluded from the default run. `docs/RERUN_m100.md` repeats the separate
m = 100 run (`results/khat_fidelity_full_m100.parquet`).

## Nonproper synthesis

After completing the proper study, run `make arm ARM=nonproper`.
This disables resampling before fitting each tree. It checks both arms,
the case data and both bootstrap floors. It keeps separate datasets,
results and logs, adds a nonproper suffix to the case files and writes
the cross-arm split and two extra tables. Then run `make manuscript` to
rebuild the PDFs with those tables. Use `make status ARM=nonproper`
and `make check ARM=nonproper`.

To compare against pilot draws, set `PILOT` to a directory containing
nonproper draws 1–10 for all 144 scenarios and run
`make arm ARM=nonproper REFERENCE="$PILOT"`. Without `REFERENCE`, only
the pilot checks are skipped.
