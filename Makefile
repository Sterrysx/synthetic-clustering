# Purpose: Run the study one stage at a time with one worker budget.
# Usage:   make help
# Reads:   config.json, simulation inputs and stored results.
# Writes:  datasets, results, logs, completion stamps and manuscript files.
SHELL := bash
.SHELLFLAGS := -euo pipefail -c
.ONESHELL:
.NOTPARALLEL:
.DELETE_ON_ERROR:
.DEFAULT_GOAL := all

PY := .venv/bin/python
UV ?= uv
RSCRIPT ?= Rscript
ARM ?= proper
DATA_ROOT ?= $(or $(SYNTHCLUST_DATA),$(CURDIR))
export SYNTHCLUST_DATA := $(abspath $(DATA_ROOT))
export SYNTHCLUST_ARM := $(ARM)
export SYNTHCLUST_PARQUET_CODEC ?= uncompressed
export PYTHONDONTWRITEBYTECODE := 1
export REFERENCE BASE
ifneq ($(WORKERS),)
export SYNTHCLUST_WORKERS := $(WORKERS)
endif
OUT := results$(if $(filter nonproper,$(ARM)),/nonproper)
LOG := $(OUT)/logs
PROGRESS := $(PY) -m checks.progress
PROPER := SYNTHCLUST_ARM=proper
NUMBERS := 00 01 02 03 04 05 06 07 08 09 10

ifneq ($(ARM),proper)
ifneq ($(ARM),nonproper)
$(error ARM must be proper or nonproper)
endif
ifneq ($(filter all simulate analyze manuscript,$(or $(MAKECMDGOALS),all)),)
$(error Use make arm ARM=nonproper [REFERENCE=DIR])
endif
endif
ifneq ($(FROM),)
ifneq ($(filter $(NUMBERS),$(firstword $(FROM))),$(FROM))
$(error FROM must be 00 through 10)
endif
endif
STAGES := $(subst 05,05-boot 05-relative,$(NUMBERS)) manuscript split case-table
EARLIER := $(subst 05,05-boot 05-relative,$(wordlist 1,$(or $(FROM),0),$(NUMBERS)))

.PHONY: all simulate analyze $(NUMBERS) 05-boot 05-relative manuscript help status watch
.PHONY: setup original synthetic metrics figures check-same
.PHONY: arm preflight boot-floor pilot ari-floor split case-table
.PHONY: check check-full test verify convert-codec timing timing-threads diagnose seeds
.PHONY: clean-results clean-data distclean

help:
	@cat <<'HELP'
	make all [FROM=05]    proper study, then both papers. Check earlier stages before FROM.
	make simulate         00 setup, 01 original, 02 synthetic, 03 case synthesis
	make analyze          04 fidelity, 05 bootstrap and relative metrics, 06 ARI
	Stages 07 to 10       07 case analysis, 08 numbers, 09 tables and Markdown, 10 figures
	make 00 ... make 10   one stage. Aliases: setup original synthetic metrics figures
	make manuscript       build main and supplementary PDFs
	make arm ARM=nonproper [REFERENCE=DIR]
	    Check versions, proper inputs and case. Set REFERENCE to compare pilot draws.
	    Run both floors, synthesis, verification, metrics, summaries,
	    arm split and all six case orders.
	make status | watch   read disk progress and ETA. Use ARM=nonproper for the other arm.
	make check            sample rows, outputs, originals and first draws (alias check-same)
	make check-full BASE=DIR   compare the full study against a reference tree
	make test | verify | convert-codec | diagnose | seeds
	make timing | timing-threads                 optional benchmarks
	make clean-results | clean-data | distclean   require confirmation
	HELP

# 1. Run independent stages in order, even under make -j.
all: simulate analyze manuscript
simulate: 00 01 02 03
analyze: 04 05 06 07 08 09 10
05: 05-boot 05-relative
setup: 00
original: 00 01
synthetic: original 02
metrics: 04
figures: 10
check-same: check

# 2. A stamp is valid only with all outputs present. Keep the log on failure.
define start
mkdir -p "$(LOG)"
log="$(LOG)/$@.log"
stamp="$(LOG)/$@.done"
echo "$@  $$log"
rm -f "$$stamp"
{
endef
define finish
} >>"$$log" 2>&1
touch "$$stamp"
echo "$@  done in $${SECONDS}s"
endef

define cmd.00
$(UV) sync --locked --extra dev
$(RSCRIPT) simulate/00_setup.R
endef
cmd.01 = $(RSCRIPT) simulate/01_original.R
cmd.02 = $(RSCRIPT) simulate/02_synthetic.R
define cmd.03
$(RSCRIPT) simulate/03_case_study.R
casefile=results/case_study/diabetes_synthetic$(if $(filter nonproper,$(ARM)),_nonproper)
cmp "$$casefile.csv" "$${casefile}_glucose-insulin-sspg.csv"
endef
cmd.04 = $(PY) -m analyze.04_fidelity
cmd.05-boot = $(PY) -m analyze.05_floor boot
cmd.05-relative = $(PY) -m analyze.05_floor relative
cmd.06 = $(PY) -m analyze.06_ari
cmd.07 = $(PY) -m analyze.07_case_study
cmd.08 = $(PY) -m analyze.08_numbers
cmd.09 = $(PY) -m analyze.09_tables $(if $(filter nonproper,$(ARM)),md)
cmd.10 = $(PY) -m analyze.10_figures
define cmd.manuscript
manuscript/build.sh main
manuscript/build.sh supplementary
endef
define cmd.split
$(PROPER) $(PY) -m analyze.08_numbers --split
$(PROPER) $(PY) -m analyze.09_tables arm-split
endef
cmd.case-table = $(PROPER) $(PY) -m analyze.09_tables case --tag _nonproper

# Rebuild downstream outputs after a prerequisite finishes again.
inputs.02 = 01
inputs.04 = 02
inputs.05-boot = 01
inputs.05-relative = 02
inputs.06 = 02
inputs.07 = 03
inputs.08 = 04 05-boot 05-relative 06
inputs.09 = 08 $(if $(filter proper,$(ARM)),07)
inputs.10 = 01 02 04 05-boot 05-relative 07 08
files.10 = results/scaling_timings.json
# Proper 08 and 09 read the separate m = 100 and n = 50 runs; the non-proper arm reads proper stamps.
files.08 = $(if $(filter proper,$(ARM)),results/khat_fidelity_full_m100.parquet results/n50_m100/bootstrap_summary.json)
files.09 = $(if $(filter proper,$(ARM)),results/n50_m100/bootstrap_summary.json)
files.02 = $(if $(filter nonproper,$(ARM)),results/logs/01.done)
files.05-boot = $(if $(filter nonproper,$(ARM)),results/logs/01.done)
files.split = results/logs/08.done
inputs.split = 08
inputs.case-table = 07

$(EARLIER):
	@$(PROGRESS) --require $@

$(filter-out $(EARLIER),$(STAGES)):
	@stamp="$(LOG)/$@.done"
	if [[ "$@" != 00 && "$@" != manuscript && -f "$$stamp" ]]; then
	    fresh=yes
	    for input in config.json $(files.$@) $(addprefix $(LOG)/,$(addsuffix .done,$(inputs.$@))); do
	        if [[ "$$input" -nt "$$stamp" ]]; then fresh=no; fi
	    done
	    if [[ "$$fresh" == yes ]] && $(PROGRESS) --require $@; then echo "$@  complete"; exit 0; fi
	fi
	$(start)
	$(cmd.$@)
	$(PROGRESS) --require $@
	$(finish)

# 3. Keep the main arm read-only during the nonproper study.
arm: preflight 05-boot boot-floor 02 pilot 04 05-relative 06 ari-floor 08 09 split 03 07 case-table

preflight:
	@[[ "$(ARM)" == nonproper && -z "$(FROM)" ]] || {
	    echo "Use make arm ARM=nonproper [REFERENCE=DIR]" >&2; exit 1
	}
ifneq ($(REFERENCE),)
	[[ -d "$$REFERENCE" ]] || { echo "Missing pilot directory $$REFERENCE" >&2; exit 1; }
endif
	$(start)
	$(PROPER) $(PROGRESS) --require 01 02 03 04 05-boot 05-relative 06 07 08
	$(PROPER) $(PY) -m checks.verify --quiet --complete
	$(PROPER) $(PY) -m checks.arm fingerprint
ifneq ($(REFERENCE),)
	while IFS=, read -r g s tag rest; do
	    [[ "$$g" != g ]] || continue
	    for d in {1..10}; do
	        file="$$REFERENCE/SD_cart_$${tag}_syn$$d.parquet"
	        [[ -f "$$file" ]] || { echo "Missing pilot file $$file"; exit 1; }
	    done
	done < results/scenario_index.csv
endif
	$(RSCRIPT) -e 'print(R.version.string); for (p in c("synthpop","rpart","arrow","rrcov")) cat(p, as.character(packageVersion(p)), "\n")'
	$(PY) -c 'import sys, sklearn, numpy, scipy, pandas, pyarrow, statsmodels; print(sys.version); [print(m.__name__, m.__version__) for m in (sklearn, numpy, scipy, pandas, pyarrow, statsmodels)]'
	$(PY) -m checks.arm preflight$(if $(REFERENCE), --reference "$$REFERENCE")
	scratch=$$(mktemp -d)
	trap 'rm -rf "$${scratch:?}"' EXIT
	$(PROPER) SYNTHCLUST_RESULTS="$$scratch" $(RSCRIPT) simulate/03_case_study.R
	cmp "$$scratch/case_study/diabetes_synthetic.csv" results/case_study/diabetes_synthetic.csv
	$(finish)

boot-floor:
	@$(start)
	$(PY) -m checks.arm floor bootstrap_null
	$(finish)

pilot:
	@$(start)
	$(PY) -m checks.verify --quiet --complete
	$(PY) -m checks.arm fingerprint
ifneq ($(REFERENCE),)
	$(PY) -m checks.arm same-files "$$REFERENCE" "$$SYNTHCLUST_DATA/data/synthetic_nonproper"
endif
	$(finish)

ari-floor:
	@$(start)
	$(PY) -m checks.arm floor ari_boot
	$(PY) -m analyze.05_floor selftest
	$(finish)

# 4. Read-only views and standalone checks.
status watch:
	@$(PROGRESS) $(if $(filter watch,$@),--watch)
check:
	$(PY) -m checks.same
check-full:
	@: "$${BASE:?set BASE to the reference tree}"
	scratch=$$(mktemp -d)
	trap 'rm -rf "$${scratch:?}"' EXIT
	ln -s "$$SYNTHCLUST_DATA/data" "$$PWD/results" "$$PWD/manuscript" "$$scratch/"
	$(PY) -m checks.compare --only data,rows,outputs --arm $(ARM) "$$BASE" "$$scratch"
test:
	$(PY) -m pytest -q tests
verify:
	$(PY) -m checks.verify --complete
convert-codec:
	$(PY) -m checks.convert_codec --codec "$$SYNTHCLUST_PARQUET_CODEC" $(ARGS)
timing:
	$(PY) -m checks.timing scaling
timing-threads:
	$(PY) -m checks.timing threads
diagnose:
	$(RSCRIPT) checks/timing.R
seeds:
	$(PY) -m checks.seeds

# 5. Keep original datasets, archived inputs and tracked paper files.
clean-results distclean:
	@read -rp "Delete merged $(ARM) tables, checkpoints and stamps$(if $(filter distclean,$@), and the virtual environment)? Type yes: " answer
	[[ "$$answer" == yes ]]
	rm -f $(OUT)/{khat_fidelity_full,bootstrap_null,relative_metrics,ari_pairs,ari_boot}.parquet $(LOG)/*.done
	rm -rf "$(OUT)"/.partial_*/
	if [[ "$@" == distclean ]]; then rm -rf .venv; fi

clean-data:
	@dir="$$SYNTHCLUST_DATA/data/synthetic$(if $(filter nonproper,$(ARM)),_nonproper)"
	read -rp "Delete synthetic draws under $$dir? Type yes: " answer
	[[ "$$answer" == yes ]]
	find "$$dir" -maxdepth 1 -name 'SD_cart_*.parquet' -delete
	rm -f $(LOG)/*.done
