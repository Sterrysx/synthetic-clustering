# ==============================================================================
# Generate the synthetic data (SD): m CART draws (synthpop syn(), method "cart",
# m from config.json) of every replicate in every original-data file.
# One task = one (OD file, draw) pair = one output file with that draw for all
# replicates. Background worker processes take tasks from a shared queue.
#
# Usage:   Rscript R/generate_synthetic.R          (or `make synthetic`)
#          SYNTHCLUST_ARM=nonproper Rscript R/generate_synthetic.R
#          SYNTHCLUST_WORKERS=12 Rscript R/generate_synthetic.R
# Reads:   config.json (m, random_seed_base), data/original/OD_*.parquet.
# Writes:  data/synthetic/SD_cart_<scenario>_syn<draw>.parquet, or
#          data/synthetic_nonproper/ for the non-proper arm (R/arm.R).
#          SYNTHCLUST_DATA sets where data/ is. SYNTHCLUST_PARQUET_CODEC sets the
#          codec (default uncompressed). Files that already exist are kept, so a
#          second start continues an interrupted run.
#
# Seeds: each syn() call gets its own seed (syn_seed in the worker code below).
# set.seed(999) only shuffles the order of the task queue.
# ==============================================================================

# 1. Setup & Imports
# ------------------------------------------------------------------------------
# Required packages are NOT installed here. Installing into a system library
# needs root, and a reproducibility script should not write to /usr/local/lib/R
# without asking. Install them once with  Rscript R/setup.R
local({
  need <- c("jsonlite", "synthpop", "arrow")
  miss <- need[!(need %in% rownames(installed.packages()))]
  if (length(miss)) {
    stop("missing R packages: ", paste(miss, collapse = ", "),
         "\n  install them with:\n    Rscript R/setup.R",
         "\n  library paths currently searched:\n    ",
         paste(.libPaths(), collapse = "\n    "), call. = FALSE)
  }
})
suppressWarnings(suppressPackageStartupMessages(library(jsonlite)))

# 2. Locate the repository, independently of the working directory
# ------------------------------------------------------------------------------
# Found from this script's own path, so the script runs from any directory
# (repo root, R/, or by absolute path). SYNTHCLUST_DATA sets where the datasets
# are, as in src/synthclust/paths.py.
script_path <- local({
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (length(f)) normalizePath(f[1]) else NA_character_
})
REPO <- if (!is.na(script_path)) dirname(dirname(script_path)) else normalizePath("..")
DATA_ROOT <- Sys.getenv("SYNTHCLUST_DATA", unset = REPO)

config_path <- file.path(REPO, "config.json")
if (!file.exists(config_path)) stop("config.json not found at: ", config_path)

config     <- fromJSON(config_path)
m_syn      <- config$simulation$m             # number of synthetic reps per OD rep
base_seed  <- config$simulation$random_seed_base

# Synthesis arm (R/arm.R). The non-proper arm writes to its own folder. Its
# seeds start 50000 places into each replicate's block of 100000 seeds (see
# syn_seed in the worker). So the two arms never share a seed while m <= 50000.
source(file.path(REPO, "R", "arm.R"))
arm_dir         <- if (ARM_PROPER) "synthetic" else "synthetic_nonproper"
arm_seed_offset <- if (ARM_PROPER) 0L else 50000L
if (m_syn > 50000L) {
  stop("m = ", m_syn, " exceeds 50000: the two arms would share seeds", call. = FALSE)
}
cat(sprintf("[INFO] arm:       %s (proper = %s, seed offset %d)\n",
            ARM, ARM_PROPER, arm_seed_offset))

# Parquet codec for the outputs. The default is uncompressed. On this data ZSTD
# saves only ~2.4% (random float64 values hardly compress). An `arrow` built
# without ZSTD support, which is common when it builds from source, cannot read
# or write ZSTD files at all. The 2.4% is not worth that dependency. Override with:
#   export SYNTHCLUST_PARQUET_CODEC=zstd
PARQUET_CODEC <- Sys.getenv("SYNTHCLUST_PARQUET_CODEC", unset = "uncompressed")
local({
  # Fail now, not 10,000 files into the run. R arrow calls "no compression"
  # "uncompressed" and pyarrow calls it "none"; accept either.
  valid <- c("uncompressed", "none", "snappy", "gzip", "zstd", "lz4", "brotli")
  if (!(PARQUET_CODEC %in% valid)) {
    stop("SYNTHCLUST_PARQUET_CODEC='", PARQUET_CODEC, "' is not recognised.\n",
         "  valid: ", paste(valid, collapse = ", "), call. = FALSE)
  }
  if (PARQUET_CODEC == "zstd" && !isTRUE(arrow::arrow_info()$capabilities[["zstd"]])) {
    stop("codec 'zstd' requested but this arrow build lacks ZSTD support.\n",
         "  run  Rscript R/setup.R  for the fix, or use the default",
         " (uncompressed).", call. = FALSE)
  }
})
if (PARQUET_CODEC == "none") PARQUET_CODEC <- "uncompressed"   # R arrow's spelling
cat(sprintf("[INFO] parquet codec: %s\n", PARQUET_CODEC))

cat(sprintf("[INFO] repo:      %s\n", REPO))
cat(sprintf("[INFO] data root: %s\n", DATA_ROOT))
cat(sprintf("[INFO] Synthetic reps per OD rep: %d (method = cart)\n", m_syn))

# 3. Discover OD files
# ------------------------------------------------------------------------------
input_dir  <- file.path(DATA_ROOT, "data", "original")
output_dir <- file.path(DATA_ROOT, "data", arm_dir)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

od_files <- sort(list.files(input_dir, pattern = "^OD_.*\\.parquet$", full.names = TRUE))
if (length(od_files) == 0) {
  stop("[ERROR] No OD parquet files found in: ", input_dir,
       "\n        Run 01_generate_original_data.R first.")
}

# Each OD file generates m_syn SD files
total_tasks <- length(od_files) * m_syn
cat(sprintf("[INFO] Found %d OD file(s) x %d syn reps = %d SD file(s) to generate.\n",
            length(od_files), m_syn, total_tasks))

# 4. Build the task queue: one .rds file per (OD file, draw) in todo_dir
# ------------------------------------------------------------------------------
# Worker processes. Override with SYNTHCLUST_WORKERS to match your machine;
# see "Adapting the parallelism to your hardware" in the README.
.w <- Sys.getenv("SYNTHCLUST_WORKERS")
NUM_CORES <- if (nzchar(.w)) max(1L, as.integer(.w)) else max(1L, parallel::detectCores() - 6L)

todo_dir  <- file.path(tempdir(), "sd_clust_tasks_todo")
doing_dir <- file.path(tempdir(), "sd_clust_tasks_doing")
unlink(todo_dir, recursive = TRUE); unlink(doing_dir, recursive = TRUE)
dir.create(todo_dir, showWarnings = FALSE)
dir.create(doing_dir, showWarnings = FALSE)

task_i <- 1L
set.seed(999)
shuffled_od <- sample(od_files)

for (od_path in shuffled_od) {
  for (syn_idx in seq_len(m_syn)) {
    task_data <- list(file = od_path, syn_idx = syn_idx)
    saveRDS(task_data, file.path(todo_dir, sprintf("task_%05d.rds", task_i)))
    task_i <- task_i + 1L
  }
}

cat(sprintf("[INFO] Dynamic Queue built. %d tasks ready for %d cores.\n\n",
            total_tasks, NUM_CORES))

# 5. Write the worker script
# ------------------------------------------------------------------------------
worker_script <- file.path(tempdir(), "sd_clust_worker.R")
worker_code <- c(
  "args <- commandArgs(trailingOnly = TRUE)",
  "progress_file <- args[1]",
  "result_file <- args[2]",
  "todo_dir <- args[3]",
  "doing_dir <- args[4]",
  "",
  "Sys.setenv(OMP_NUM_THREADS = '1')",
  "Sys.setenv(OPENBLAS_NUM_THREADS = '1')",
  "Sys.setenv(MKL_NUM_THREADS = '1')",
  "",
  "suppressWarnings(suppressPackageStartupMessages({",
  "  library(jsonlite)",
  "  library(synthpop)",
  "  library(arrow)",
  "}))",
  "arrow::set_cpu_count(1)",
  "",
  sprintf("config <- fromJSON('%s')", config_path),
  "base_seed <- config$simulation$random_seed_base",
  sprintf("output_dir <- '%s'", output_dir),
  sprintf("arm_proper <- %s", ARM_PROPER),
  sprintf("arm_seed_offset <- %dL", arm_seed_offset),
  "",
  sprintf("full_od_files <- sort(list.files('%s',", input_dir),
  "                                  pattern = '^OD_.*[.]parquet$', full.names = TRUE))",
  "",
  "results <- list()",
  "writeLines('READY', progress_file)",
  "",
  "# Work-stealing loop: claim a task by moving its file from todo_dir to",
  "# doing_dir. file.rename() succeeds for only one worker.",
  "#",
  "# The queue is listed in batches of 200. One listing of 144,000 task files",
  "# takes ~36 ms, so a listing per task would cost over an hour in total.",
  "batch <- character(0)",
  "repeat {",
  "  if (!length(batch)) {",
  "    batch <- list.files(todo_dir, full.names = TRUE)[seq_len(200)]",
  "    batch <- batch[!is.na(batch)]",
  "    if (!length(batch)) break",
  "  }",
  "",
  "  target_task <- batch[1]",
  "  batch <- batch[-1]",
  "  if (!file.exists(target_task)) next   # claimed by another worker",
  "  claimed_task <- file.path(doing_dir, basename(target_task))",
  "",
  "  if (file.rename(target_task, claimed_task)) {",
  "    task <- readRDS(claimed_task)",
  "    od_path  <- task$file",
  "    syn_idx  <- task$syn_idx",
  "    od_name  <- basename(od_path)",
  "",
  "    # Build SD output name: SD_cart_<scenario>_syn<idx>.parquet",
  "    scenario_tag <- sub('^OD_', '', sub('[.]parquet$', '', od_name))",
  "    sd_name <- sprintf('SD_cart_%s_syn%d', scenario_tag, syn_idx)",
  "",
  "    out_path <- file.path(output_dir, paste0(sd_name, '.parquet'))",
  "    if (file.exists(out_path)) {",
  "      # Already present: not regenerated. Reported separately so a run that",
  "      # only re-checks existing files cannot look like a successful synthesis.",
  "      results[[length(results) + 1L]] <- list(status = 'skipped', file = sd_name)",
  "      file.remove(claimed_task)",
  "      next",
  "    }",
  "",
  "    writeLines(paste('CART |', scenario_tag, 'syn', syn_idx), progress_file)",
  "",
  "    tryCatch({",
  "      od_full <- as.data.frame(read_parquet(od_path))",
  "      global_idx <- match(od_path, full_od_files)",
  "",
  "      x_cols <- grep('^X[0-9]+$', names(od_full), value = TRUE)",
  "      reps <- sort(unique(od_full$rep))",
  "",
  "      sd_list <- list()",
  "      for (r in reps) {",
  "        od_rep <- od_full[od_full$rep == r, ]",
  "        od_rep$rep <- NULL",
  "",
  "        # Seed layout: 10^7 seeds per scenario, 100000 per replicate. The",
  "        # proper arm uses slots 1..m, the non-proper arm 50001..50000+m.",
  "        # With m <= 50000 no two (scenario, replicate, arm, draw) share a seed.",
  "        syn_seed <- base_seed + (global_idx * 10000000L) + (r * 100000L) +",
  "          arm_seed_offset + syn_idx",
  "",
  "        invisible(capture.output({",
  "          syn_obj <- suppressMessages(suppressWarnings(",
  "            syn(od_rep, method = 'cart', m = 1, seed = syn_seed,",
  "                print.flag = FALSE, proper = arm_proper, cart.minbucket = 10)",
  "          ))",
  "        }))",
  "        sd <- syn_obj$syn",
  "        sd$rep <- as.integer(r)",
  "        sd_list[[length(sd_list) + 1L]] <- sd",
  "      }",
  "",
  "      combined <- do.call(rbind, sd_list)",
  "      # Write to a temporary file, then rename. rename() is atomic within a",
  "      # filesystem, so the final path never holds a half-written file. A",
  "      # killed run thus never leaves a truncated parquet that the resume",
  "      # check (file.exists) would accept as finished.",
  "      tmp_out <- paste0(out_path, '.tmp', Sys.getpid())",
  sprintf("      write_parquet(combined, tmp_out, compression = '%s')", PARQUET_CODEC),
  "      if (!file.rename(tmp_out, out_path)) {",
  "        unlink(tmp_out)",
  "        stop('could not rename temporary output to ', out_path)",
  "      }",
  "",
  "      results[[length(results) + 1L]] <- list(status = 'ok', file = sd_name)",
  "    }, error = function(e) {",
  "      results[[length(results) + 1L]] <<- list(status = 'error',",
  "                                                message = e$message, file = od_name)",
  "    })",
  "",
  "    file.remove(claimed_task)",
  "  }",
  "}",
  "",
  "writeLines('DONE', progress_file)",
  "saveRDS(results, result_file)"
)
writeLines(worker_code, worker_script)

# 6. Launch background workers
# ------------------------------------------------------------------------------
progress_files <- character(NUM_CORES)
result_files   <- character(NUM_CORES)

for (i in seq_len(NUM_CORES)) {
  progress_files[i] <- file.path(tempdir(), sprintf("sd_clust_prog_%02d.txt", i))
  result_files[i]   <- file.path(tempdir(), sprintf("sd_clust_res_%02d.rds", i))

  writeLines("STARTING", progress_files[i])
  if (file.exists(result_files[i])) file.remove(result_files[i])

  system2(file.path(R.home("bin"), "Rscript"), args = c(worker_script, progress_files[i], result_files[i],
                               todo_dir, doing_dir), wait = FALSE)
}

# 7. Show live progress until every worker has written its result file
# ------------------------------------------------------------------------------
BAR_WIDTH <- 40L

make_bar <- function(done, total) {
  if (total == 0L) return(strrep("-", BAR_WIDTH))
  filled <- as.integer(round(done / total * BAR_WIDTH))
  paste0(strrep("=", filled), strrep("-", BAR_WIDTH - filled))
}

start_ts <- proc.time()[[3]]

cat(sprintf("Global Progress: [ Waiting... ]\n"))
cat(strrep("-", 80), "\n")
for (i in seq_len(NUM_CORES)) {
  cat(sprintf("   Core %-3d : STARTING\033[K\n", i))
}

repeat {
  Sys.sleep(0.5)

  cat(sprintf("\033[%dA", NUM_CORES + 2L))

  todo_count  <- length(list.files(todo_dir))
  doing_count <- length(list.files(doing_dir))
  done_count  <- total_tasks - todo_count - doing_count

  pct     <- if (total_tasks > 0) as.integer(round(done_count / total_tasks * 100)) else 0
  bar     <- make_bar(done_count, total_tasks)
  elapsed <- as.integer(proc.time()[[3]] - start_ts)

  cat(sprintf("\r\033[2K[INFO] [%s] %3d%% (%d/%d) | %ds elapsed\n",
              bar, pct, done_count, total_tasks, elapsed))
  cat(strrep("-", 80), "\n")

  n_finish <- 0L

  for (i in seq_len(NUM_CORES)) {
    status <- "WAITING"
    if (file.exists(progress_files[i])) {
      lines <- readLines(progress_files[i], warn = FALSE)
      if (length(lines) > 0) status <- lines[1]
    }
    if (file.exists(result_files[i])) {
      status <- "DONE"; n_finish <- n_finish + 1L
    }
    if (nchar(status) > 65) status <- paste0(substr(status, 1, 62), "...")
    cat(sprintf("\r\033[2K   Core %-3d : %s\n", i, status))
  }

  if (n_finish == NUM_CORES) break
}

# 8. Collect results
# ------------------------------------------------------------------------------
count   <- 0L
skipped <- 0L
errors  <- 0L
warns   <- character(0)

for (i in seq_len(NUM_CORES)) {
  res_file <- result_files[i]
  if (!file.exists(res_file)) {
    errors <- errors + 1L
    warns <- c(warns, sprintf("  [FATAL] Core %d crashed entirely without saving output.", i))
    next
  }
  task_results <- readRDS(res_file)
  for (r in task_results) {
    if (r$status == "ok") count <- count + 1L
    else if (r$status == "skipped") skipped <- skipped + 1L
    else {
      errors <- errors + 1L
      warns <- c(warns, sprintf("  [WARN] %s: %s", r$file, r$message))
    }
  }
}

if (length(warns) > 0L) cat("\n", paste(warns, collapse = "\n"), "\n", sep = "")

elapsed_total <- proc.time()[[3]] - start_ts
cat(sprintf("\n[DONE] %d written, %d already present (skipped), %d errors.  Wall time: %.0fs\n",
            count, skipped, errors, elapsed_total))
if (count == 0L && skipped > 0L) {
  cat("\n[NOTE] Nothing was generated -- every output file already existed.\n")
  cat(sprintf("       Output directory: %s\n", output_dir))
  cat(sprintf("       config.json has m = %d, so %d files are expected.\n",
              m_syn, length(od_files) * m_syn))
  cat("       To regenerate: move the directory aside first, e.g.\n")
  cat(sprintf("         mv %s %s_old\n", output_dir, output_dir))
}
if (errors > 0L) quit(status = 1)
