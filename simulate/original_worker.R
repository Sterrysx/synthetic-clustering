# Purpose: Generate the replicates of each claimed scenario in sequence.
# Usage:   Rscript simulate/original_worker.R QUEUE PROGRESS RESULTS
# Reads:   Scenario tasks and output settings from QUEUE.
# Writes:  One Parquet file per scenario with one row group per replicate.

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script), "common.R"))

main <- function() {
  # 1. Load the numerical libraries with one thread per worker.
  limit_threads()
  suppressPackageStartupMessages({
    library(mvtnorm)
    library(arrow)
  })

  # 2. Claim one scenario at a time.
  run_worker(generate_scenario, batch_size = 1L)
}

generate_centroids <- function(k, p, separation) {
  centroids <- matrix(NA, nrow = k, ncol = p)
  centroids[1, ] <- rep(0, p)
  if (k > 1) {
    for (i in 2:k) {
      tries <- 0
      repeat {
        vec <- rnorm(p)
        vec <- vec / sqrt(sum(vec^2)) * separation
        dists <- sqrt(rowSums((centroids[1:(i-1), , drop = FALSE] -
                                 matrix(vec, nrow = i-1, ncol = p, byrow = TRUE))^2))
        # Row 1 is the origin: vec lies at distance separation from it by construction, and
        # rounding must not reject it. Check only the earlier non-origin centroids.
        if (all(dists[-1] >= separation)) {
          centroids[i, ] <- vec
          break
        }
        tries <- tries + 1
        if (tries > 1000) stop("Cannot generate centroids k=", k, " p=", p)
      }
    }
  }
  centroids
}

generate_one <- function(N, p, rho, sep, k, dist) {
  centroids <- generate_centroids(k, p, sep)
  R <- matrix(rho, nrow = p, ncol = p)
  diag(R) <- 1
  base_n <- floor(N / k)
  remainder <- N %% k
  csizes <- rep(base_n, k)
  if (remainder > 0) csizes[1:remainder] <- csizes[1:remainder] + 1

  if (dist$name == "normal") {
    clusters <- lapply(1:k, function(i) rmvnorm(csizes[i], mean = centroids[i,], sigma = R))
  } else if (dist$name == "gamma") {
    shape_p <- dist$shape
    rate_p <- dist$rate
    clusters <- lapply(1:k, function(i) {
      gd <- matrix(rgamma(csizes[i] * p, shape = shape_p, rate = rate_p),
                   nrow = csizes[i], ncol = p)
      # Use population moments so group means and SDs retain sampling error.
      gd <- (gd - shape_p / rate_p) / (sqrt(shape_p) / rate_p)
      gd <- gd %*% chol(R)
      sweep(gd, 2, centroids[i,], "+")
    })
  } else {
    stop("Unknown distribution: ", dist$name)
  }

  df <- as.data.frame(do.call(rbind, clusters))
  colnames(df) <- paste0("X", 1:p)
  df$group <- factor(rep(1:k, times = csizes))
  df
}

generate_scenario <- function(task, settings) {
  set.seed(task$seed)
  rep_list <- vector("list", settings$n_reps)
  for (r in seq_len(settings$n_reps)) {
    df <- generate_one(task$N, task$p, task$rho, task$sep, task$k, task$dist)
    df$rep <- as.integer(r)
    rep_list[[r]] <- df
  }
  do.call(rbind, rep_list)
}

main()
