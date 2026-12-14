# Install the R packages that the generation and case-study scripts need.
# Then check that arrow can read this project's parquet files, and print the
# software versions and citations that the manuscript reports.
#
# Usage:   Rscript R/setup.R          (also run by `make setup`)
# Reads:   one parquet file from data/original/ and one from data/synthetic/, if
#          they exist (SYNTHCLUST_DATA sets where data/ is).
# Writes:  packages into your personal R library (R_LIBS_USER). It creates the
#          library if needed and never touches the system library, so no root is
#          needed. Run once per machine.
#
# Rscript, unlike an interactive R session, does not offer to create a personal
# library. It fails with "lib is not writable". So this script works out the
# path and creates it.

# Find the repository from this script's own path, so it works from any
# directory (as in the generation scripts). SYNTHCLUST_DATA moves the datasets
# without moving the code.
.args <- commandArgs(trailingOnly = FALSE)
.f <- grep("^--file=", .args, value = TRUE)
REPO <- if (length(.f)) {
  dirname(dirname(normalizePath(sub("^--file=", "", .f[1]))))
} else {
  normalizePath("..")
}
DATA_ROOT <- Sys.getenv("SYNTHCLUST_DATA", unset = REPO)

lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(lib) || lib == "NULL") {
  lib <- file.path(
    "~", "R",
    paste0(R.version$platform, "-library"),
    paste(R.version$major,
          strsplit(R.version$minor, ".", fixed = TRUE)[[1]][1],
          sep = ".")
  )
}
lib <- path.expand(lib)

if (!dir.exists(lib)) {
  dir.create(lib, recursive = TRUE, showWarnings = FALSE)
  cat("created personal library:", lib, "\n")
}
if (file.access(lib, 2) != 0) {
  stop("personal library is not writable: ", lib, call. = FALSE)
}
.libPaths(c(lib, .libPaths()))

cat("installing into:", lib, "\n\n")

needed <- c("jsonlite", "mvtnorm", "arrow", "synthpop", "rrcov")   # rrcov: case study
missing <- needed[!(needed %in% rownames(installed.packages()))]

if (!length(missing)) {
  cat("all packages already present\n")
} else {
  cat("missing:", paste(missing, collapse = ", "), "\n\n")
  install.packages(missing, lib = lib, repos = "https://cloud.r-project.org")
}

cat("\n--- result ---\n")
still <- needed[!(needed %in% rownames(installed.packages()))]
for (p in needed) {
  cat(sprintf("  %-10s %s\n", p,
              if (p %in% still) "MISSING" else
                as.character(packageVersion(p, lib.loc = .libPaths()))))
}

# A minimal arrow build (what you get when it builds from source without
# libarrow) lacks some parquet codecs. It fails only when it reads a file, with
# "Support for codec 'x' not built".
#
# So the test reads a real dataset file. It does not demand one fixed codec:
# the project writes uncompressed parquet by default, so requiring zstd would
# reject a setup that works.
if (!("arrow" %in% still)) {
  cat("\n--- arrow parquet support ---\n")
  caps <- tryCatch(arrow::arrow_info()$capabilities,
                   error = function(e) NULL)
  if (!is.null(caps)) {
    for (cc in c("uncompressed", "snappy", "gzip", "zstd")) {
      if (cc %in% names(caps)) cat(sprintf("  %-14s %s\n", cc, caps[[cc]]))
    }
  }

  # Read a real file if any dataset exists yet. This tests the codec that the
  # data on disk uses.
  probe <- character(0)
  for (d in c(file.path(DATA_ROOT, "data", "original"),
              file.path(DATA_ROOT, "data", "synthetic"))) {
    if (dir.exists(d)) {
      f <- head(list.files(d, pattern = "\\.parquet$", full.names = TRUE), 1)
      if (length(f)) probe <- c(probe, f)
    }
  }

  if (!length(probe)) {
    cat("  no dataset files yet -- codec support will be exercised on first read\n")
  } else {
    for (f in probe) {
      res <- tryCatch({
        d <- arrow::read_parquet(f)
        sprintf("OK (%d rows)", nrow(d))
      }, error = function(e) paste("FAILED:", conditionMessage(e)))
      cat(sprintf("  read %-22s %s\n", basename(dirname(f)), res))
      if (grepl("^FAILED", res)) {
        cat("\n  arrow cannot read this project's parquet files.\n")
        if (grepl("codec", res)) {
          codec <- sub(".*codec '([^']+)'.*", "\\1", res)
          cat(sprintf("  The missing codec is '%s'. Two options:\n\n", codec))
          cat(sprintf(
            "  1. Convert the data to uncompressed (fast, ~4%% more disk):\n"))
          cat("       uv run convert-codec --codec uncompressed\n")
          cat("       uv run convert-codec --codec uncompressed --synthetic\n\n")
          cat("  2. Rebuild arrow with full codec support:\n")
          cat("       Rscript -e 'Sys.setenv(LIBARROW_MINIMAL=\"false\");",
              "install.packages(\"arrow\", repos=\"https://cloud.r-project.org\")'\n")
          cat("     If that still builds minimal:",
              "sudo apt install libarrow-dev libparquet-dev\n")
        }
        quit(status = 1)
      }
    }
  }
}

if (length(still)) {
  cat("\nStill missing:", paste(still, collapse = ", "), "\n")
  cat("'arrow' sometimes needs system libraries to build from source. On Debian\n")
  cat("or Ubuntu try:  sudo apt install libcurl4-openssl-dev libssl-dev\n")
  cat("then re-run this script.\n")
  quit(status = 1)
}

# Print the exact software versions and the R citation. The manuscript
# states them. citation() is the official source for how to cite R.
cat("\n--- versions for the manuscript ---\n")
cat(sprintf("  %s\n", R.version.string))
cat(sprintf("  platform  %s\n", R.version$platform))
for (p in needed) {
  if (!(p %in% still)) {
    cat(sprintf("  %-10s %s\n", p,
                as.character(packageVersion(p, lib.loc = .libPaths()))))
  }
}
cat("\n--- how to cite R (from citation()) ---\n")
print(utils::citation(), style = "text")
cat("\n--- how to cite synthpop ---\n")
if (!("synthpop" %in% still)) print(utils::citation("synthpop"), style = "text")

cat("\nReady. Next:  Rscript R/generate_synthetic.R\n")
