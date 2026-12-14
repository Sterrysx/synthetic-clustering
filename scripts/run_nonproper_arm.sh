#!/usr/bin/env bash
# Purpose: Full run of the non-proper synthesis arm: syn(..., proper = FALSE), the
#          synthpop default, with everything else as in the main study (144 scenarios
#          x 5 replicates x m draws, m from config.json). From the synthesis to the
#          three-way table (bootstrap floor, non-proper, proper) and the case study.
# Usage:   REFERENCE=<folder with the pilot draws of this arm> bash scripts/run_nonproper_arm.sh
#          WORKERS=12 REFERENCE=... bash scripts/run_nonproper_arm.sh      (default 18)
#          PYTHON=<interpreter> overrides .venv/bin/python.
#          After a kill, start it again: every step resumes, or is skipped when done.
# Author:  the authors
# Date:    2026-12-10
#
# Writes:  data/synthetic_nonproper/          144 x m parquet files
#          results/nonproper/                 tables, summaries, logs/
#          results/arm_split.json             manuscript/tables/tabS_arms.tex
#          results/case_study/*_nonproper*    manuscript/tables/tab_case_nonproper.tex
#                                             (main order, then the five other orders)
# Reads and never writes: data/original/, data/synthetic/, all other files in results/.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
DATA="${SYNTHCLUST_DATA:-$REPO}/data"
OUT="$REPO/results/nonproper"
LOGS="$OUT/logs"
WORKERS="${WORKERS:-18}"
PY="${PYTHON:-$REPO/.venv/bin/python}"
: "${REFERENCE:?set REFERENCE to the folder with the pilot draws of this arm}"
M="$("$PY" -c "import json; print(json.load(open('config.json'))['simulation']['m'])")"

export LC_ALL=en_US.UTF-8          # the scenario index g in the seed follows R's sort order
export PYTHONPATH="$REPO/src" PYTHONDONTWRITEBYTECODE=1 SYNTHCLUST_WORKERS="$WORKERS"
unset SYNTHCLUST_ARM               # arm() sets it for one command; checks across arms run without it

arm() { SYNTHCLUST_ARM=nonproper "$@"; }

run() {                            # run <log name> <command...>: output goes to the log
  local log="$LOGS/$1.log" t=$SECONDS; shift
  echo "$(date '+%F %T')  $*"
  "$@" > "$log" 2>&1 || { tail -n 5 "$log"; echo "FAILED: see $log"; exit 1; }
  echo "                     $(tail -n 1 "$log" | cut -c1-110)   [$((SECONDS - t)) s]"
}

# The paper states the software of each arm. This step also stops the run at the
# start, not hours later, when rrcov (case study) or statsmodels (summarize) is missing.
versions() {
  Rscript -e 'cat(R.version.string, "\n")
              for (p in c("synthpop", "rpart", "arrow", "rrcov")) cat(p, as.character(packageVersion(p)), "\n")'
  "$PY" -c 'import sys, sklearn, numpy, scipy, pandas, pyarrow, statsmodels
print("Python", sys.version.split()[0])
for m in (sklearn, numpy, scipy, pandas, pyarrow, statsmodels): print(m.__name__, m.__version__)'
}

# 1. The software and the seed order are those of the main study: draw 1 of the
#    proper arm, made again now, equals the stored files. Draw 1 of the non-proper arm
#    equals the pilot's. The generator takes m from config.json, so it runs from a
#    copy of R/ with m = 1 and writes to a temporary folder.
preflight() {
  run versions versions
  local T; T="$(mktemp -d)"
  mkdir -p "$T/repo" "$T/root/data"
  cp -r R "$T/repo/R"
  mkdir -p "$T/repo/results" && cp results/scenario_index.csv "$T/repo/results/"   # seed-order check (R/common.R)
  "$PY" -c "import json, sys; c = json.load(open('config.json')); c['simulation']['m'] = 1
json.dump(c, open(sys.argv[1], 'w'))" "$T/repo/config.json"
  ln -s "$DATA/original" "$T/root/data/original"
  SYNTHCLUST_DATA="$T/root" run preflight_proper Rscript "$T/repo/R/generate_synthetic.R"
  run preflight_proper_same "$PY" -m synthclust.arm_check same-files "$T/root/data/synthetic" "$DATA/synthetic"
  SYNTHCLUST_DATA="$T/root" run preflight_nonproper arm Rscript "$T/repo/R/generate_synthetic.R"
  run preflight_nonproper_same "$PY" -m synthclust.arm_check same-files "$T/root/data/synthetic_nonproper" "$REFERENCE"
  preflight_case "$T/repo"
  rm -r "${T:?}"
}

# The same check for the case study. Its script writes below the working folder, so
# the proper draws are made again inside the temporary copy (which holds R/arm.R).
# They must equal the stored file: then both arms of the case study come from one
# software as well.
preflight_case() {                 # preflight_case <folder with a copy of R/>
  (cd "$1" && run preflight_case Rscript "$REPO/scripts/case_study/diabetes_synth.R")
  run preflight_case_same cmp "$1/results/case_study/diabetes_synthetic.csv" \
                              results/case_study/diabetes_synthetic.csv
}

# 2. The Python side of the same check: both arms are scored in one environment.
#    The floor does not depend on the arm, so computing it again must give the
#    stored table, value for value. It is also the floor that bootstrap_null
#    summarize reads in the arm's folder.
floor() {
  [ -f "$OUT/bootstrap_null.parquet" ] ||
    run boot     arm "$PY" -m synthclust.bootstrap_null boot --B 30 --workers "$WORKERS"
  run boot_floor "$PY" -m synthclust.arm_check floor bootstrap_null
}

# 3. 144 x m files. Existing files are kept, so a second start continues.
synthesize() {
  run synthesis arm Rscript R/generate_synthetic.R
}

# 4. Complete (144 x m files of N x n rows), made with proper = FALSE, and the
#    pilot's draws are reproduced value for value.
check_files() {
  run verify_data arm "$PY" -m synthclust.verify_data --quiet
  run fingerprint arm "$PY" -m synthclust.arm_check fingerprint
  run reference   "$PY" -m synthclust.arm_check same-files "$REFERENCE" "$DATA/synthetic_nonproper"
}

# 5. k-hat and MCD, MVD, dG; then RVD and the scale-free metrics; then ARI.
#    Each stage discards its checkpoints when it finishes, so it is skipped once
#    its table exists.
metrics() {
  [ -f "$OUT/khat_fidelity_full.parquet" ] ||
    run metrics  arm "$PY" -m synthclust.recompute_metrics --workers "$WORKERS"
  [ -f "$OUT/relative_metrics.parquet" ] ||
    run relative arm "$PY" -m synthclust.bootstrap_null relative --draws "$M" --workers "$WORKERS"
  [ -f "$OUT/ari_pairs.parquet" ] && [ -f "$OUT/ari_boot.parquet" ] ||
    run ari      arm "$PY" -m synthclust.ari_null run --workers "$WORKERS"
  run ari_floor  "$PY" -m synthclust.arm_check floor ari_boot
  run selftest   arm "$PY" -m synthclust.bootstrap_null selftest
}

# 6. The arm's own summaries (same JSON files as the main arm, in results/nonproper/),
#    then the three-way split. summarize stops unless there are 720,000 pairs.
summarize() {
  run summarize     arm "$PY" -m synthclust.bootstrap_null summarize
  run tables        arm "$PY" -m synthclust.bootstrap_null tables
  run ari_summarize arm "$PY" -m synthclust.ari_null summarize
  run arm_split     "$PY" -m synthclust.arm_split
}

# 7. Case study: same script, seeds 20360930 + m, files with the suffix _nonproper.
case_study() {
  run case_synthesis arm Rscript scripts/case_study/diabetes_synth.R
  run case_analysis  "$PY" scripts/case_study/diabetes_analysis.py --workers "$WORKERS" \
                           --synth diabetes_synthetic_nonproper.csv --tag _nonproper
  run case_table     "$PY" scripts/case_study/diabetes_table.py _nonproper
}

# 8. Case study, the other synthesis orders of the three variables (same seeds).
#    The first order of diabetes_orders.R is the main order: it must give the file
#    of step 7 again. The five names below are the other orders of that script.
case_orders() {
  local dir=results/case_study o
  run case_orders      arm Rscript scripts/case_study/diabetes_orders.R
  run case_orders_same cmp "$dir/diabetes_synthetic_nonproper.csv" \
                           "$dir/diabetes_synthetic_nonproper_glucose-insulin-sspg.csv"
  for o in glucose-sspg-insulin insulin-glucose-sspg insulin-sspg-glucose \
           sspg-glucose-insulin sspg-insulin-glucose; do
    run "case_analysis_$o" "$PY" scripts/case_study/diabetes_analysis.py --workers "$WORKERS" \
                                 --synth "diabetes_synthetic_nonproper_$o.csv" --tag "_nonproper_$o"
  done
}

main() {
  mkdir -p "$LOGS"
  echo "logs: $LOGS"
  preflight
  floor
  synthesize
  check_files
  metrics
  summarize
  case_study
  case_orders
  echo "$(date '+%F %T')  done: results/arm_split.json, manuscript/tables/tabS_arms.tex"
}

main "$@"
