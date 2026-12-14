# Purpose: Time one CART synthesis task, check write access and project full wall time.
# Usage:   Rscript checks/timing.R
# Reads:   config.json and one file in data/original/ (SYNTHCLUST_DATA sets the root).
# Writes:  One temporary probe parquet in data/synthetic/, deleted immediately.

suppressWarnings(suppressPackageStartupMessages({
  library(jsonlite)
  library(synthpop)
  library(arrow)
}))

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_repo <- if (length(script_arg)) {
  dirname(dirname(normalizePath(sub("^--file=", "", script_arg[1]))))
} else {
  normalizePath(".")
}
source(file.path(script_repo, "simulate", "common.R"))

print_context <- function(cfg, in_dir, out_dir) {
  cat("repo      :", REPO, "\n")
  cat("data root :", DATA_ROOT, "\n")
  env_data <- Sys.getenv("SYNTHCLUST_DATA")
  cat("SYNTHCLUST_DATA env:", if (nzchar(env_data)) env_data else "(unset)", "\n")
  cat("config m  :", cfg$simulation$m, "\n\n")
  cat("input  dir:", in_dir, "exists =", dir.exists(in_dir), "\n")
  cat("output dir:", out_dir, "exists =", dir.exists(out_dir),
      "writable =", dir.exists(out_dir) && file.access(out_dir, 2) == 0, "\n")
  cat("output dir currently holds", length(list.files(out_dir)), "files\n\n")
}

pick_target <- function(in_dir) {
  od_files <- sort(list.files(in_dir, pattern = "^OD_.*[.]parquet$", full.names = TRUE))
  if (!length(od_files)) stop("no OD files in ", in_dir, call. = FALSE)
  cat("OD files found:", length(od_files), "\n")
  # Pick a p = 10 scenario (slowest case) so projected runtimes are upper bounds.
  target <- grep("p10", od_files, value = TRUE)[1]
  if (is.na(target)) target <- od_files[1]
  cat("using:", basename(target), "\n\n")
  list(target = target, n_files = length(od_files))
}

time_one_task <- function(od_full) {
  reps <- sort(unique(od_full$rep))
  cat("dims:", nrow(od_full), "x", ncol(od_full),
      "| columns:", paste(names(od_full), collapse = ", "), "\n")
  cat("replicates:", paste(reps, collapse = ", "), "\n\n")
  cat("--- timing 5 syn() calls (one task) ---\n")
  t_task <- system.time({
    for (r in reps) {
      od_rep <- od_full[od_full$rep == r, ]
      od_rep$rep <- NULL
      t1 <- system.time({
        res <- tryCatch({
          invisible(capture.output({
            suppressMessages(suppressWarnings(
              syn(od_rep, method = "cart", m = 1, seed = 12345 + r,
                  print.flag = FALSE, proper = TRUE, cart.minbucket = 10)
            ))
          }))
          "ok"
        }, error = function(e) paste("ERROR:", conditionMessage(e)))
      })
      cat(sprintf("  rep %d: %5.2f s  %s\n", r, t1[["elapsed"]], res))
      if (startsWith(res, "ERROR")) quit(status = 1)
    }
  })
  per_task <- t_task[["elapsed"]]
  cat(sprintf("\none task (5 reps): %.1f s\n", per_task))
  per_task
}

check_write <- function(od_full, out_dir) {
  cat("\n--- write test ---\n")
  probe <- file.path(out_dir, ".diagnose_probe.parquet")
  status <- tryCatch({
    write_parquet(od_full, probe)
    sz <- file.size(probe)
    file.remove(probe)
    sprintf("ok, %.0f KB", sz / 1024)
  }, error = function(e) paste("ERROR:", conditionMessage(e)))
  cat("  write_parquet:", status, "\n")
}

print_projections <- function(n_od, cfg_m, per_task) {
  cat("\n--- projected wall time ---\n")
  for (nw in c(6, 12, 18)) {
    for (m in unique(c(100, cfg_m))) {
      tasks <- n_od * m
      cat(sprintf("  m=%-5d %2d workers: %6.1f h  (%d tasks)\n",
                  m, nw, tasks * per_task / nw / 3600, tasks))
    }
  }
  cat("\nNote: p=10 is the slowest scenario, so these are upper bounds.\n")
}

main <- function() {
  # 1. Load config and report paths.
  cfg <- fromJSON(file.path(REPO, "config.json"))
  in_dir <- file.path(DATA_ROOT, "data", "original")
  out_dir <- file.path(DATA_ROOT, "data", "synthetic")
  print_context(cfg, in_dir, out_dir)

  # 2. Pick a p = 10 original file and read it.
  picked <- pick_target(in_dir)
  od_full <- as.data.frame(read_parquet(picked$target))

  # 3. Time one task (five replicates) and test parquet write access.
  per_task <- time_one_task(od_full)
  check_write(od_full, out_dir)

  # 4. Print projected wall times across worker counts.
  print_projections(picked$n_files, cfg$simulation$m, per_task)
}

main()
