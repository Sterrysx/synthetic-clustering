# Helpers shared by the two data generators and their worker processes.
#
# Usage:   source(file.path(REPO, "R", "common.R"))
# Reads:   SYNTHCLUST_PARQUET_CODEC (environment).
# Defines: parquet_codec(), lock_collation().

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
# R's sort() follows the locale's collation, and the stored data were made
# under en_US.UTF-8. Fix that collation, so every machine gets the same order
# and the same seeds. results/scenario_index.csv lists the resulting order.
lock_collation <- function() {
  if (identical(Sys.setlocale("LC_COLLATE", "en_US.UTF-8"), "")) {
    stop("locale en_US.UTF-8 is not installed; the synthetic seeds depend on",
         " its sort order. Install it (e.g. locale-gen en_US.UTF-8).", call. = FALSE)
  }
  invisible(TRUE)
}
