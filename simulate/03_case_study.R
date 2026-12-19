# Purpose: Synthesize the Reaven & Miller (1979) diabetes data in all six variable orders.
# Usage:   Rscript simulate/03_case_study.R [M]
#          SYNTHCLUST_ARM=nonproper Rscript simulate/03_case_study.R [M]
# Reads:   rrcov::diabetes, SYNTHCLUST_ARM and optional SYNTHCLUST_RESULTS.
#          The nonproper arm validates results/case_study/diabetes_original.csv.
# Writes:  results/case_study/diabetes_original.csv (proper arm only),
#          diabetes_synthetic[suffix].csv, diabetes_synthetic[suffix]_<order>.csv
#          for all six orders, and diabetes_synth_info[suffix].json.

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script), "common.R"))

suppressPackageStartupMessages({
  library(rrcov)
  library(synthpop)
})

COLS <- c("glucose", "insulin", "sspg", "group")
ORDERS <- list(
  c("glucose", "insulin", "sspg"),
  c("glucose", "sspg", "insulin"),
  c("insulin", "glucose", "sspg"),
  c("insulin", "sspg", "glucose"),
  c("sspg", "glucose", "insulin"),
  c("sspg", "insulin", "glucose")
)

main <- function() {
  # 1. Parse draw count and arm settings.
  M <- parse_draws()
  base_seed <- if (ARM_PROPER) 20260930L else 20360930L
  suffix <- if (ARM_PROPER) "" else "_nonproper"
  out_dir <- case_dir()
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
  stopifnot(dir.exists(out_dir))

  # 2. Load the diabetes data and write or validate the original CSV.
  od0 <- prepare_original(out_dir)

  # 3. Synthesize each variable order once and publish the main duplicate.
  for (i in seq_along(ORDERS)) {
    order <- ORDERS[[i]]
    tag <- paste(order, collapse = "-")
    t0 <- Sys.time()
    sd <- synthesize_order(od0, order, M, base_seed)
    elapsed <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
    order_path <- file.path(out_dir, sprintf("diabetes_synthetic%s_%s.csv", suffix, tag))
    if (i == 1L) {
      main_path <- file.path(out_dir, sprintf("diabetes_synthetic%s.csv", suffix))
      write.csv(sd, main_path, row.names = FALSE)
      stopifnot(file.copy(main_path, order_path, overwrite = TRUE))
      write_info(out_dir, suffix, M, base_seed, nrow(od0), elapsed)
      cat(sprintf("%d draws, %.0f s\n", M, elapsed))
    } else {
      write.csv(sd, order_path, row.names = FALSE)
    }
    cat(order_path, "\n")
  }
}

parse_draws <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (!length(args)) return(1000L)
  M <- suppressWarnings(as.integer(args[1]))
  if (is.na(M) || M < 1L) {
    stop("M must be a positive integer, got: ", args[1], call. = FALSE)
  }
  M
}

case_dir <- function() {
  root <- Sys.getenv("SYNTHCLUST_RESULTS", unset = "")
  if (nzchar(root)) file.path(root, "case_study") else file.path(REPO, "results", "case_study")
}

# Use rrcov::diabetes (glucose area, insulin area, SSPG, clinical group).
prepare_original <- function(out_dir) {
  data("diabetes", package = "rrcov", envir = environment())
  od <- diabetes[, COLS]
  orig_csv <- file.path(out_dir, "diabetes_original.csv")
  if (ARM_PROPER) {
    write.csv(od, orig_csv, row.names = FALSE)
  } else {
    if (!file.exists(orig_csv)) stop("missing stored original: ", orig_csv, call. = FALSE)
    stored <- read.csv(orig_csv)
    stopifnot(
      isTRUE(all.equal(stored[, 1:3], od[, 1:3], check.attributes = FALSE)),
      identical(stored$group, as.character(od$group))
    )
  }
  od
}

# Keep the clinical class last in every synthesis order and restore column order.
synthesize_order <- function(od0, order, M, base_seed) {
  od <- od0[, c(order, "group")]
  draws <- vector("list", M)
  for (m in seq_len(M)) {
    invisible(capture.output({
      s <- suppressMessages(suppressWarnings(
        syn(od, method = "cart", m = 1, seed = base_seed + m, print.flag = FALSE,
            proper = ARM_PROPER, cart.minbucket = 10)
      ))
    }))
    x <- s$syn[, COLS]
    x$syn <- m
    draws[[m]] <- x
  }
  do.call(rbind, draws)
}

write_info <- function(out_dir, suffix, M, base_seed, n, elapsed) {
  info <- list(
    M = M,
    base_seed = base_seed,
    proper = ARM_PROPER,
    n = n,
    seconds = elapsed,
    R = R.version.string,
    synthpop = as.character(packageVersion("synthpop")),
    rpart = as.character(packageVersion("rpart")),
    rrcov = as.character(packageVersion("rrcov"))
  )
  info_path <- file.path(out_dir, sprintf("diabetes_synth_info%s.json", suffix))
  jsonlite::write_json(info, info_path, auto_unbox = TRUE, pretty = TRUE)
}

main()
