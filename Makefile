# Pipeline for the synthetic-data clustering study: per-stage targets, from
# the R data generators to the manuscript PDFs.
#
#   make all        run every phase that is not done yet (scripts/pipeline.py)
#   make help       list targets
#   make status     show which datasets and results exist now
#
# Reads config.json (m). Writes data/ (under SYNTHCLUST_DATA, default the repo),
# results/ and manuscript/.
#
# Stages are guarded by their outputs, so `make all` after an interrupted run
# continues rather than restarting. Every stage also resumes mid-stage:
# synthesis skips SD files that already exist, clustering checkpoints each of
# the 144 design scenarios, and metrics checkpoints each of the 720 (scenario,
# replicate) units. So a kill costs ~9 min of metrics work, not the ~43 min a
# whole scenario takes.
#
# ESTIMATED wall times at m = 1000, 18 workers, on a 24-core workstation. Each
# is a per-unit cost measured on that machine, multiplied out:
#   synthesis   ~1.1 h   from 37.7 files/s measured during an m = 1000 synthesis
#   clustering  ~1.4 h   from 0.65 s/SD file, timed over p=2/5/10 on m=100 data
#   recompute   ~5.2 h   from 26.1 ms/pair, from a complete m = 100 run (1880 s)

SHELL      := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DELETE_ON_ERROR:

REPO       := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
# Where data/ lives. The R and Python code read SYNTHCLUST_DATA, so it is exported.
DATA_ROOT  ?= $(or $(SYNTHCLUST_DATA),$(REPO))
export SYNTHCLUST_DATA := $(DATA_ROOT)
UV         ?= uv
RSCRIPT    ?= Rscript

# Uncompressed by default: ZSTD saves only ~2-4% disk here, and a minimal
# `arrow` build cannot read it. Override with `make all SYNTHCLUST_PARQUET_CODEC=zstd`.
SYNTHCLUST_PARQUET_CODEC ?= uncompressed
export SYNTHCLUST_PARQUET_CODEC

OD_DIR     := $(DATA_ROOT)/data/original
SD_DIR     := $(DATA_ROOT)/data/synthetic
RESULTS    := $(REPO)/results
MANUSCRIPT := $(REPO)/manuscript

CLUSTER_OUT  := $(RESULTS)/clustering_results.parquet
FIDELITY_OUT := $(RESULTS)/khat_fidelity_full.parquet
SUPP_TABLE   := $(MANUSCRIPT)/supp_table.tex
MAIN_PDF     := $(MANUSCRIPT)/main.pdf

# Expected file counts, read from config.json -- the single source of truth for m.
M      := $(shell python3 -c "import json;print(json.load(open('$(REPO)/config.json'))['simulation']['m'])")
N_OD   := 144
N_SD   := $(shell echo $$(( $(N_OD) * $(M) )) )

# count <dir> <pattern>: finished data files only (not .tmp files); 0 when <dir> is absent.
count = find $(1) -maxdepth 1 -name '$(2)' 2>/dev/null | wc -l || true
N_OD_NOW = $(call count,$(OD_DIR),OD_*.parquet)
N_SD_NOW = $(call count,$(SD_DIR),SD_*.parquet)

.PHONY: all help watch setup original synthetic cluster metrics figures manuscript \
        verify test check-same status clean-results clean-data distclean

# scripts/pipeline.py runs every phase. It prints "phase i/N", reads each stage's
# progress from disk to show an ETA, logs stage output under results/logs/, and
# resumes where a kill left off. The per-stage targets below run one stage by hand.
all:
	$(UV) run python $(REPO)/scripts/pipeline.py
	@$(MAKE) --no-print-directory status

# Read-only view of the same phase table, safe to attach mid-run from any terminal.
watch:
	@$(UV) run python $(REPO)/scripts/pipeline.py --watch

help:
	@echo "Targets:"
	@echo "  all          every phase, data to PDFs, with progress + ETA (scripts/pipeline.py)"
	@echo "  watch        read-only phase view; attach any time, any terminal"
	@echo "  setup        install R packages, check arrow has the needed codec"
	@echo "  original     generate the $(N_OD) original datasets"
	@echo "  synthetic    generate the $(N_SD) synthetic datasets (resumable)"
	@echo "  cluster      run clustering       (resumes per scenario)"
	@echo "  metrics      recompute fidelity   (resumes per scenario x replicate)"
	@echo "  figures      figures + supplementary table"
	@echo "  manuscript   build both PDFs"
	@echo "  verify       check every parquet is readable and complete"
	@echo "  test         run the resume/checkpoint regression tests"
	@echo "  status       what exists now"
	@echo "  clean-results  delete derived results, keep the datasets"
	@echo "  clean-data     delete the synthetic datasets"
	@echo
	@echo "Current: m = $(M), expecting $(N_OD) OD and $(N_SD) SD files"
	@echo "Codec:   $(SYNTHCLUST_PARQUET_CODEC)"

# ---- environment ------------------------------------------------------------
# Runs every time. It is safe to repeat (it installs only what is missing), and
# it is the step that catches an `arrow` without the codec the datasets need.
setup:
	@echo "==> R packages and arrow codec support"
	$(RSCRIPT) $(REPO)/R/setup.R
	@echo "==> python environment"
	$(UV) sync

# ---- data -------------------------------------------------------------------
# Guarded on the count of finished files, so an interrupted synthesis is not
# mistaken for a finished one.
original: setup
	@n=$$($(N_OD_NOW)); \
	if [ "$$n" -eq "$(N_OD)" ]; then \
	  echo "==> original data present ($$n files), skipping"; \
	else \
	  echo "==> generating original data ($$n/$(N_OD) present)"; \
	  $(RSCRIPT) $(REPO)/R/generate_original.R; \
	fi

synthetic: original
	@n=$$($(N_SD_NOW)); \
	if [ "$$n" -eq "$(N_SD)" ]; then \
	  echo "==> synthetic data complete ($$n files), skipping"; \
	else \
	  echo "==> generating synthetic data ($$n/$(N_SD) present; existing files are kept)"; \
	  $(RSCRIPT) $(REPO)/R/generate_synthetic.R; \
	fi

# ---- analysis ---------------------------------------------------------------
# A stamp file records which m the datasets were built for. Without it, results
# from another m would satisfy make's file guards, the analysis would be skipped,
# and the manuscript would show numbers from the other design. Changing m in
# config.json changes the stamp name and forces both stages to rerun.
STAMP := $(RESULTS)/.design-m$(M)

$(STAMP): | synthetic
	@n=$$($(N_SD_NOW)); \
	if [ "$$n" -ne "$(N_SD)" ]; then \
	  echo "synthetic data incomplete ($$n/$(N_SD)); not stamping" >&2; exit 1; \
	fi
	@mkdir -p $(RESULTS) && rm -f $(RESULTS)/.design-m* && touch $@
	@echo "==> datasets complete for m = $(M)"

$(CLUSTER_OUT): $(STAMP)
	@echo "==> clustering (checkpoints each scenario; a kill loses only those in flight)"
	$(UV) run run-clustering

cluster: $(CLUSTER_OUT)

$(FIDELITY_OUT): $(CLUSTER_OUT)
	@echo "==> recomputing fidelity metrics (checkpoints each scenario)"
	$(UV) run recompute-metrics

metrics: $(FIDELITY_OUT)

# ---- outputs ----------------------------------------------------------------
$(SUPP_TABLE): $(FIDELITY_OUT)
	$(UV) run make-supp-table

figures: $(FIDELITY_OUT) $(SUPP_TABLE)
	@echo "==> figures"
	$(UV) run make-figures

$(MAIN_PDF): figures
	@echo "==> manuscript"
	cd $(MANUSCRIPT) && ./build.sh main && ./build.sh supplementary

manuscript: $(MAIN_PDF)

# ---- checks -----------------------------------------------------------------
verify:
	$(UV) run verify-data

test:
	$(UV) run --extra dev python -m pytest tests/ -q

# About 2 minutes: sampled rows, every rebuilt output and synthesis draw 1 must equal
# the stored results. Run it after any code change and after a rerun.
check-same:
	PYTHONPATH=$(REPO)/src $(UV) run python -m synthclust.check_same

status:
	@printf "  %-26s %s\n" "config m"        "$(M)"
	@printf "  %-26s %s / %s\n" "original files" "$$($(N_OD_NOW))" "$(N_OD)"
	@printf "  %-26s %s / %s\n" "synthetic files" "$$($(N_SD_NOW))" "$(N_SD)"
	@for f in $(CLUSTER_OUT) $(FIDELITY_OUT) $(MAIN_PDF); do \
	  if [ -f "$$f" ]; then s=$$(date -r "$$f" '+%Y-%m-%d %H:%M'); else s="ABSENT"; fi; \
	  printf "  %-26s %s\n" "$$(basename $$f)" "$$s"; \
	done

# ---- cleaning ---------------------------------------------------------------
# `all` never deletes data/ or results/: regenerating them takes hours of
# compute. Each clean target names exactly what it removes.
clean-results:
	rm -f $(CLUSTER_OUT) $(FIDELITY_OUT)
	rm -f $(MANUSCRIPT)/figures/*.pdf $(MANUSCRIPT)/figures/*.png $(SUPP_TABLE)
	@echo "Derived results removed. Datasets kept. *_m100.* backups kept."

# The original data is kept. It takes seconds to make, but on another LAPACK
# build 24 files differ in the last digit, and the synthesis starts from them.
clean-data:
	@echo "This deletes $(N_SD) synthetic files (hours to regenerate)."
	@read -p "Type yes to continue: " a; [ "$$a" = yes ]
	find $(SD_DIR) -maxdepth 1 -name 'SD_*.parquet' -delete

distclean: clean-results
	rm -rf $(REPO)/.venv $(MANUSCRIPT)/*.aux $(MANUSCRIPT)/*.log \
	       $(MANUSCRIPT)/*.bbl $(MANUSCRIPT)/*.blg $(MANUSCRIPT)/*.out
