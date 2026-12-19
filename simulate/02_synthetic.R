# Purpose: Plan one CART draw for all replicates of each original dataset.
# Usage:   Rscript simulate/02_synthetic.R
#          SYNTHCLUST_ARM=nonproper Rscript simulate/02_synthetic.R
# Reads:   config.json, results/scenario_index.csv and data/original/OD_*.parquet.
# Writes:  SD_cart_<scenario>_syn<draw>.parquet under data/synthetic/ or
#          data/synthetic_nonproper/. SYNTHCLUST_DATA sets the root of data/.

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script), "common.R"))

main <- function() {
  # 1. Reserve separate seed ranges and output directories for the two arms.
  limit_threads()
  config <- read_config("synthpop")
  simulation <- config$simulation
  m <- simulation$m
  offset <- simulation$nonproper_seed_offset
  stride <- simulation$replicate_seed_stride
  if (m > offset || offset + m > stride || simulation$n * stride > simulation$scenario_seed_stride) {
    stop("Synthesis seeds overlap across arms, replicates or scenarios", call. = FALSE)
  }
  arm_dir <- if (ARM_PROPER) "synthetic" else "synthetic_nonproper"
  arm_offset <- if (ARM_PROPER) 0L else offset
  cat(sprintf("[INFO] arm:       %s (proper = %s, seed offset %d)\n",
              ARM, ARM_PROPER, arm_offset))

  # 2. Check the full order before shuffling or skipping files.
  od_files <- original_files(file.path(DATA_ROOT, "data", "original"))
  total <- length(od_files) * m
  cat(sprintf("[INFO] Found %d OD file(s) x %d syn reps = %d SD file(s) to generate.\n",
              length(od_files), m, total))

  # 3. Queue each draw and run the pool.
  queue <- new_queue(file.path(DATA_ROOT, "data", arm_dir),
                     simulation = simulation, minbucket = config$cart_minbucket,
                     proper = ARM_PROPER, arm_offset = arm_offset)
  plan_draws(queue, od_files, m)
  run_pool(queue, "synthetic_worker.R", total)
}

# POST: The position of each file is its one-based seed index g.
original_files <- function(input_dir) {
  lock_collation()
  files <- sort(list.files(input_dir, pattern = "^OD_.*[.]parquet$", full.names = TRUE))
  if (!length(files)) {
    stop("No OD parquet files found in: ", input_dir,
         "\nRun Rscript simulate/01_original.R first.")
  }
  check_order(files, file.path(REPO, "results", "scenario_index.csv"))
  files
}

# PRE: od_files is in seed order. POST: Shuffling affects only the task order.
plan_draws <- function(queue, od_files, m) {
  task_i <- 1L
  set.seed(999)  # Only shuffles tasks. Each draw has its own seed.
  shuffled_od <- sample(od_files)
  for (od_path in shuffled_od) {
    g <- match(od_path, od_files)
    scenario <- sub("^OD_", "", sub("[.]parquet$", "", basename(od_path)))
    for (d in seq_len(m)) {
      name <- sprintf("SD_cart_%s_syn%d", scenario, d)
      enqueue(queue, task_i, name, file = od_path, g = g, draw = d)
      task_i <- task_i + 1L
    }
  }
}

main()
