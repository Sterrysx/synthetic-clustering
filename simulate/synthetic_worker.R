# Purpose: Generate one CART draw for each replicate in a claimed task.
# Usage:   Rscript simulate/synthetic_worker.R QUEUE PROGRESS RESULTS
# Reads:   QUEUE settings and tasks, and data/original/OD_*.parquet.
# Writes:  One Parquet file per draw in the selected arm's output directory.

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script), "common.R"))

main <- function() {
  # 1. Load the numerical libraries with one thread per worker.
  limit_threads()
  suppressPackageStartupMessages({
    library(jsonlite)
    library(synthpop)
    library(arrow)
  })
  lock_collation()

  # 2. List 200 candidates at a time and claim each draw separately.
  run_worker(generate_draw, batch_size = 200L)
}

# PRE: g indexes the full sorted list. The configured seed ranges are disjoint.
# POST: Return one synthetic replicate, with its original replicate number.
synthesize_rep <- function(od_full, r, task, settings) {
  od_rep <- od_full[od_full$rep == r, ]
  od_rep$rep <- NULL
  sim <- settings$simulation
  syn_seed <- sim$random_seed_base + task$g * sim$scenario_seed_stride +
    r * sim$replicate_seed_stride + settings$arm_offset + task$draw

  sd <- synthesize_cart(od_rep, syn_seed, settings$proper, settings$minbucket)
  sd$rep <- as.integer(r)
  sd
}

# PRE: task$file holds all original replicates for one scenario.
# POST: Stack the synthetic replicates in ascending order.
generate_draw <- function(task, settings) {
  od_full <- tryCatch(as.data.frame(read_parquet(task$file)), error = function(e) {
    stop(basename(task$file), ": ", conditionMessage(e), call. = FALSE)
  })
  reps <- sort(unique(od_full$rep))
  sd_list <- list()
  for (r in reps) {
    sd_list[[length(sd_list) + 1L]] <- synthesize_rep(od_full, r, task, settings)
  }
  do.call(rbind, sd_list)
}

main()
