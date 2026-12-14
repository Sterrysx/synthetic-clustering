# Helpers shared by the two data generators and their worker processes.
#
# Usage:   source(file.path(REPO, "R", "common.R"))
# Reads:   SYNTHCLUST_PARQUET_CODEC (environment).
#          results/scenario_index.csv (check_order).
# Defines: parquet_codec(), lock_collation(), check_order().

# Parquet codec for the outputs. The default is uncompressed. On this data ZSTD
# saves only ~2.4% (random float64 values hardly compress). An `arrow` built
# without ZSTD support, which is common when it builds from source, cannot read
# or write ZSTD files at all. Override with: export SYNTHCLUST_PARQUET_CODEC=zstd
# Fails at start, not thousands of files into a run.
parquet_codec <- function() {
  codec <- Sys.getenv("SYNTHCLUST_PARQUET_CODEC", unset = "uncompressed")
  # R arrow calls "no compression" "uncompressed"; pyarrow calls it "none".
  valid <- c("uncompressed", "none", "snappy", "gzip", "zstd", "lz4", "brotli")
  if (!(codec %in% valid)) {
    stop("SYNTHCLUST_PARQUET_CODEC='", codec, "' is not recognised.\n",
         "  valid: ", paste(valid, collapse = ", "), call. = FALSE)
  }
  if (codec == "zstd" && !isTRUE(arrow::arrow_info()$capabilities[["zstd"]])) {
    stop("codec 'zstd' requested but this arrow build lacks ZSTD support.\n",
         "  run  Rscript R/setup.R  for the fix, or use the default",
         " (uncompressed).", call. = FALSE)
  }
  if (codec == "none") "uncompressed" else codec
}

# The synthetic seed uses each OD file's position in sort(list.files(...)).
# R sorts strings with ICU, except in the C locale, where it compares bytes and
# gets another order. The stored data use the ICU en_US order. Fix it here, so
# every machine gets the same order and the same seeds.
# results/scenario_index.csv lists that order (column g); check_order() checks it.
lock_collation <- function() {
  if (!capabilities("ICU")) stop("this R build has no ICU; the synthetic seeds",
                                 " depend on ICU sort order.", call. = FALSE)
  ok <- FALSE
  for (loc in c("en_US.UTF-8", "C.UTF-8", "en_US.utf8")) {
    if (!identical(Sys.setlocale("LC_COLLATE", loc), "")) { ok <- TRUE; break }
  }
  if (!ok) stop("no UTF-8 locale available (tried en_US.UTF-8, C.UTF-8).", call. = FALSE)
  icuSetCollate(locale = "en_US")
  invisible(TRUE)
}

# Stop unless the sorted OD files are in the order of results/scenario_index.csv.
check_order <- function(od_files, index_csv) {
  idx <- utils::read.csv(index_csv, stringsAsFactors = FALSE)
  want <- paste0("OD_", idx$scenario[order(idx$g)], ".parquet")
  if (!identical(basename(od_files), want)) {
    stop("OD file order differs from ", index_csv, " (the 144 published",
         " scenarios); the synthetic seeds would not match the stored data.",
         call. = FALSE)
  }
  invisible(TRUE)
}
