# Purpose: Share paths, seed checks and a file queue across the generators.
# Usage:   source(file.path(REPO, "simulate", "common.R"))
# Reads:   config.json, results/scenario_index.csv and SYNTHCLUST_* settings.
# Writes:  Tasks, progress and results in tempdir(), Parquet files under data/.

REPO <- dirname(dirname(normalizePath(sys.frame(1)$ofile)))
DATA_ROOT <- Sys.getenv("SYNTHCLUST_DATA", unset = REPO)

ARM <- Sys.getenv("SYNTHCLUST_ARM", unset = "proper")
if (!(ARM %in% c("proper", "nonproper"))) {
  stop("SYNTHCLUST_ARM='", ARM, "' is not 'proper' or 'nonproper'", call. = FALSE)
}
ARM_PROPER <- ARM == "proper"

# Set these in the parent so each Rscript inherits them before loading BLAS.
limit_threads <- function() {
  Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1")
}

# PRE: The generator names its numerical package.
# POST: All required packages are installed and the design is loaded.
read_config <- function(package) {
  missing <- setdiff(c("jsonlite", package, "arrow"), rownames(installed.packages()))
  if (length(missing)) {
    stop("missing R packages: ", paste(missing, collapse = ", "),
         "\n  install them with Rscript simulate/00_setup.R",
         "\n  library paths currently searched:\n    ",
         paste(.libPaths(), collapse = "\n    "), call. = FALSE)
  }
  path <- file.path(REPO, "config.json")
  if (!file.exists(path)) stop("config.json not found at: ", path)
  cat(sprintf("[INFO] repo:      %s\n[INFO] data root: %s\n", REPO, DATA_ROOT))
  jsonlite::fromJSON(path)
}

# PRE: The input columns are in synthesis order. POST: Return one CART draw.
synthesize_cart <- function(od, seed, proper, minbucket) {
  # synthpop evaluates CART options in its own scope. Pass their values.
  invisible(capture.output({
    draw <- suppressMessages(suppressWarnings(do.call(synthpop::syn, list(
      data = od, method = "cart", m = 1, seed = seed, print.flag = FALSE,
      proper = proper, cart.minbucket = minbucket
    ))))
  }))
  draw$syn
}

# POST: Return the Arrow codec name or fail before starting the pool.
parquet_codec <- function() {
  codec <- Sys.getenv("SYNTHCLUST_PARQUET_CODEC", unset = "uncompressed")
  valid <- c("uncompressed", "none", "snappy", "gzip", "zstd", "lz4", "brotli")
  if (!(codec %in% valid)) {
    stop("SYNTHCLUST_PARQUET_CODEC='", codec, "' is not recognised.\n",
         "  valid: ", paste(valid, collapse = ", "), call. = FALSE)
  }
  if (codec == "zstd" && !isTRUE(arrow::arrow_info()$capabilities[["zstd"]])) {
    stop("codec 'zstd' requested but this arrow build lacks ZSTD support.\n",
         "  run Rscript simulate/00_setup.R or use the default (uncompressed).",
         call. = FALSE)
  }
  if (codec == "none") "uncompressed" else codec
}

# The C locale sorts by byte. The published seeds use ICU en_US order.
lock_collation <- function() {
  if (!capabilities("ICU")) stop("The synthetic seeds require ICU sort order.")
  for (loc in c("en_US.UTF-8", "C.UTF-8", "en_US.utf8")) {
    if (nzchar(Sys.setlocale("LC_COLLATE", loc))) {
      icuSetCollate(locale = "en_US")
      return(invisible(TRUE))
    }
  }
  stop("no UTF-8 locale available (tried en_US.UTF-8, C.UTF-8).", call. = FALSE)
}

# PRE: od_files is the full sorted list, including completed scenarios.
# POST: Each file's one-based position equals g in the seed table.
check_order <- function(od_files, index_csv) {
  idx <- utils::read.csv(index_csv, stringsAsFactors = FALSE)
  want <- paste0("OD_", idx$scenario[order(idx$g)], ".parquet")
  if (!identical(sort(idx$g), seq_along(od_files)) ||
      !identical(basename(od_files), want)) {
    stop("OD file order differs from ", index_csv,
         ". The synthetic seeds would not match the stored data.", call. = FALSE)
  }
  invisible(TRUE)
}

# 1. Build a private queue. Each task names one output file.
new_queue <- function(output_dir, ...) {
  codec <- parquet_codec()
  cat(sprintf("[INFO] parquet codec: %s\n", codec))
  if (!dir.exists(output_dir) && !dir.create(output_dir, recursive = TRUE)) {
    stop("cannot create ", output_dir)
  }
  # A killed earlier run can leave partial files; no worker of this run has started yet.
  stale <- list.files(output_dir, pattern = "\\.tmp[0-9]+$", full.names = TRUE)
  if (length(stale)) {
    cat(sprintf("[INFO] removing %d stale temporary files\n", length(stale)))
    stopifnot(all(file.remove(stale)))
  }
  queue <- tempfile("tasks-")
  stopifnot(dir.create(queue), dir.create(file.path(queue, "todo")),
            dir.create(file.path(queue, "doing")))
  saveRDS(list(output_dir = output_dir, codec = codec, ...),
          file.path(queue, "settings.rds"))
  queue
}

enqueue <- function(queue, i, name, ...) {
  saveRDS(list(name = name, ...), file.path(queue, "todo", sprintf("task_%05d.rds", i)))
}

# 2. Start one persistent R process per worker.
# PRE: The queue is complete. Workers take the queue, progress and result paths.
# POST: Each worker has a separate progress file and result path.
start_workers <- function(queue, worker, total) {
  workers <- Sys.getenv("SYNTHCLUST_WORKERS")
  cores <- if (nzchar(workers)) as.integer(workers) else parallel::detectCores() - 6L
  ids <- seq_len(max(1L, cores))
  progress <- file.path(queue, sprintf("progress_%02d.txt", ids))
  results <- file.path(queue, sprintf("results_%02d.rds", ids))
  cat(sprintf("[INFO] %d tasks ready for %d cores.\n\n", total, length(ids)))

  script <- file.path(REPO, "simulate", worker)
  if (!file.exists(script)) stop("worker not found: ", script)
  for (i in ids) {
    writeLines("STARTING", progress[i])
    args <- shQuote(c(script, queue, progress[i], results[i]))
    system2(file.path(R.home("bin"), "Rscript"), args, wait = FALSE)
  }
  list(progress = progress, results = results)
}

# 3. Publish complete files only. A later run skips existing outputs.
publish <- function(partial, path) {
  if (!file.rename(partial, path)) {
    unlink(partial)
    stop("could not rename temporary output to ", path)
  }
}

# PRE: generate returns all replicates of one task in row order.
# POST: Skip an existing file or publish one complete Parquet file.
write_task <- function(task, settings, progress, generate) {
  path <- file.path(settings$output_dir, paste0(task$name, ".parquet"))
  if (file.exists(path)) return("skipped")

  writeLines(task$name, progress)
  combined <- generate(task, settings)
  partial <- paste0(path, ".tmp", Sys.getpid())
  arrow::write_parquet(combined, partial, compression = settings$codec,
                       chunk_size = settings$chunk_size)
  publish(partial, path)
  "written"
}

# PRE: The parent has finished writing the queue.
# POST: Count each task once, even if it fails.
process_queue <- function(queue, progress, generate, batch_size) {
  settings <- readRDS(file.path(queue, "settings.rds"))
  writeLines("READY", progress)
  counts <- c(written = 0L, skipped = 0L)
  errors <- character()

  repeat {
    # Listing the whole queue for each draw is costly at 144,000 files.
    batch <- head(list.files(file.path(queue, "todo"), full.names = TRUE), batch_size)
    if (!length(batch)) break
    for (path in batch) {
      if (!file.exists(path)) next
      claimed <- file.path(queue, "doing", basename(path))
      # Only one worker can move this task. Others try the next file.
      if (!suppressWarnings(file.rename(path, claimed))) {
        if (file.exists(path)) stop("cannot claim ", path)
        next
      }
      label <- basename(claimed)
      status <- tryCatch({
        task <- readRDS(claimed)
        label <- task$name
        write_task(task, settings, progress, generate)
      }, error = function(e) e)
      if (inherits(status, "error")) {
        errors <- c(errors, paste0(label, ": ", conditionMessage(status)))
      } else {
        counts[status] <- counts[status] + 1L
      }
      stopifnot(file.remove(claimed))
    }
  }
  list(counts = counts, errors = errors)
}

# PRE: The parent supplies the three paths from start_workers.
# POST: Publish the worker report after processing the queue.
run_worker <- function(generate, batch_size) {
  args <- commandArgs(trailingOnly = TRUE)
  stopifnot(length(args) == 3L)
  arrow::set_cpu_count(1)
  report <- tryCatch(process_queue(args[1], args[2], generate, batch_size),
                     error = function(e) {
                       list(counts = c(written = 0L, skipped = 0L),
                            errors = conditionMessage(e))
                     })
  writeLines("DONE", args[2])
  partial <- paste0(args[3], ".tmp")
  saveRDS(report, partial)
  publish(partial, args[3])
}

# 4. Show progress until every worker publishes its results.
show_progress <- function(queue, workers, total, start) {
  ids <- seq_along(workers$progress)
  cat("Global Progress: [ Waiting... ]\n", strrep("-", 80), "\n", sep = "")
  for (i in ids) cat(sprintf("   Core %-3d : STARTING\n", i))
  repeat {
    Sys.sleep(0.5)
    doing <- length(list.files(file.path(queue, "doing")))
    todo <- length(list.files(file.path(queue, "todo")))
    done <- total - todo - doing
    fraction <- if (total) done / total else 0
    filled <- round(fraction * 40)
    bar <- paste0(strrep("=", filled), strrep("-", 40 - filled))
    cat(sprintf("\033[%dA\r\033[2K[INFO] [%s] %3d%% (%d/%d) | %ds elapsed\n",
                length(ids) + 2L, bar, round(fraction * 100), done, total,
                as.integer(proc.time()[[3]] - start)))
    cat(strrep("-", 80), "\n")
    finished <- file.exists(workers$results)
    for (i in ids) {
      status <- readLines(workers$progress[i], n = 1L, warn = FALSE)
      if (!length(status)) status <- "WAITING"
      cat(sprintf("\r\033[2K   Core %-3d : %s\n", i, strtrim(status, 65)))
    }
    if (all(finished)) break
  }
}

# 5. Count all tasks, including skipped files and worker errors.
# PRE: total is the number of tasks in the queue.
# POST: Exit nonzero on any failure or missing outcome.
run_pool <- function(queue, worker, total) {
  workers <- start_workers(queue, worker, total)
  start <- proc.time()[[3]]
  show_progress(queue, workers, total, start)
  reports <- lapply(workers$results, readRDS)
  counts <- Reduce(`+`, lapply(reports, `[[`, "counts"))
  errors <- unlist(lapply(reports, `[[`, "errors"))
  for (error in errors) cat("[WARN]", error, "\n")
  cat(sprintf("\n[DONE] %d written, %d already present (skipped), %d errors.  Wall time: %.0fs\n",
              counts["written"], counts["skipped"], length(errors), proc.time()[[3]] - start))
  if (length(errors)) quit(status = 1)
  if (sum(counts) != total) stop("incomplete queue: ", sum(counts), " of ", total)
  if (total && counts["skipped"] == total) {
    cat("[NOTE] All output files already exist. Move the output directory to regenerate.\n")
  }
}
