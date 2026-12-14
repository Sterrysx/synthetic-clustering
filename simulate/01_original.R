# Purpose: Plan one original dataset per scenario, with all replicates together.
# Usage:   Rscript simulate/01_original.R
# Reads:   config.json, SYNTHCLUST_DATA, SYNTHCLUST_WORKERS and SYNTHCLUST_PARQUET_CODEC.
# Writes:  data/original/OD_N<N>_p<p>_k<k>_rho<rho>_sep<sep>_<dist>.parquet.

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script), "common.R"))

main <- function() {
  # 1. Load the design.
  limit_threads()
  config <- read_config("mvtnorm")
  distributions <- distribution_list(config$parameters$distribution)
  dist_names <- vapply(distributions, function(d) d$name, character(1))
  cat(sprintf("[INFO] Distributions: %s\n", paste(dist_names, collapse = ", ")))

  # 2. Assign seeds before workers can skip any files.
  grid <- scenario_grid(config, length(distributions))
  cat(sprintf("[INFO] Parameter grid: %d unique scenarios (x %d reps each).\n",
              nrow(grid), config$simulation$n))

  # 3. Write one task per scenario and run the pool.
  N <- as.integer(config$simulation$N)
  queue <- new_queue(file.path(DATA_ROOT, "data", "original"),
                     chunk_size = N, n_reps = config$simulation$n)
  plan_originals(queue, grid, distributions, N)
  run_pool(queue, "original_worker.R", nrow(grid))
}

distribution_list <- function(distributions) {
  if (is.data.frame(distributions)) {
    return(lapply(seq_len(nrow(distributions)), function(i) {
      as.list(distributions[i, , drop = FALSE])
    }))
  }
  if (is.list(distributions)) return(distributions)
  list(list(name = "normal"))
}

scenario_grid <- function(config, n_distributions) {
  params <- config$parameters
  grid <- expand.grid(
    p = params$p,
    k = params$k,
    sep = params$separation,
    rho = params$rho,
    dist_idx = seq_len(n_distributions),
    stringsAsFactors = FALSE
  )

  # Shuffle the grid, then restart the random stream for the scenario seeds.
  base_seed <- config$simulation$random_seed_base
  set.seed(base_seed)
  grid <- grid[sample(nrow(grid)), ]
  rownames(grid) <- NULL
  set.seed(base_seed)
  grid$scenario_seed <- sample.int(.Machine$integer.max, nrow(grid))
  grid
}

# PRE: Every grid row has its seed. POST: Each task owns all n replicates.
plan_originals <- function(queue, grid, distributions, N) {
  for (i in seq_len(nrow(grid))) {
    row <- grid[i, ]
    dist <- distributions[[row$dist_idx]]
    name <- sprintf("OD_N%d_p%d_k%d_rho%s_sep%s_%s",
                    N, row$p, row$k, row$rho, row$sep, dist$name)
    enqueue(queue, i, name,
            N = N,
            p = as.integer(row$p),
            k = as.integer(row$k),
            sep = row$sep,
            rho = row$rho,
            dist = dist,
            seed = row$scenario_seed)
  }
}

main()
