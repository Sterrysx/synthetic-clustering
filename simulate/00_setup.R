# Purpose: Install R packages, check Parquet support and print versions and citations.
# Usage:   Rscript simulate/00_setup.R
# Reads:   One file each from data/original/ and data/synthetic/ if present.
#          SYNTHCLUST_DATA sets the root of data/.
# Writes:  Missing packages into the personal R library (R_LIBS_USER).

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script), "common.R"))

main <- function() {
  # 1. Install missing packages in a writable personal library.
  lib <- personal_library()
  needed <- c("jsonlite", "mvtnorm", "arrow", "synthpop", "rpart", "rrcov")
  missing <- install_missing(needed, lib)

  # 2. Test the codecs in use on disk.
  if (!("arrow" %in% missing)) check_arrow()
  if (length(missing)) {
    cat("\nStill missing:", paste(missing, collapse = ", "), "\n")
    cat("'arrow' sometimes needs system libraries to build from source. On Debian\n")
    cat("or Ubuntu try:  sudo apt install libcurl4-openssl-dev libssl-dev\n")
    cat("then re-run this script.\n")
    quit(status = 1)
  }

  # 3. Report the versions and citations for the manuscript.
  print_versions(needed)
  cat("\nReady. Next:  Rscript simulate/02_synthetic.R\n")
}

# POST: The first library is writable, even on a fresh R installation.
personal_library <- function() {
  lib <- Sys.getenv("R_LIBS_USER")
  if (!nzchar(lib) || lib == "NULL") {
    minor <- strsplit(R.version$minor, ".", fixed = TRUE)[[1]][1]
    lib <- file.path("~", "R", paste0(R.version$platform, "-library"),
                     paste(R.version$major, minor, sep = "."))
  }
  lib <- path.expand(lib)
  if (!dir.exists(lib)) {
    if (!dir.create(lib, recursive = TRUE)) stop("cannot create ", lib)
    cat("created personal library:", lib, "\n")
  }
  if (file.access(lib, 2) != 0) {
    stop("personal library is not writable: ", lib, call. = FALSE)
  }
  .libPaths(c(lib, .libPaths()))
  lib
}

# PRE: lib is writable. POST: Return the names still missing after installation.
install_missing <- function(needed, lib) {
  cat("installing into:", lib, "\n\n")
  missing <- setdiff(needed, rownames(installed.packages()))
  if (!length(missing)) {
    cat("all packages already present\n")
  } else {
    cat("missing:", paste(missing, collapse = ", "), "\n\n")
    install.packages(missing, lib = lib, repos = "https://cloud.r-project.org")
  }
  cat("\n--- result ---\n")
  missing <- setdiff(needed, rownames(installed.packages()))
  print_packages(needed, missing)
  missing
}

print_packages <- function(needed, missing = character()) {
  for (p in needed) {
    version <- if (p %in% missing) "MISSING" else as.character(packageVersion(p))
    cat(sprintf("  %-10s %s\n", p, version))
  }
}

# POST: Exit nonzero if Arrow cannot read either sample file.
check_arrow <- function() {
  cat("\n--- arrow parquet support ---\n")
  caps <- tryCatch(arrow::arrow_info()$capabilities, error = function(e) {
    warning(conditionMessage(e))
    NULL
  })
  for (cc in c("uncompressed", "snappy", "gzip", "zstd")) {
    if (cc %in% names(caps)) cat(sprintf("  %-14s %s\n", cc, caps[[cc]]))
  }

  probe <- character()
  for (dir in c("original", "synthetic")) {
    files <- list.files(file.path(DATA_ROOT, "data", dir), pattern = "[.]parquet$",
                        full.names = TRUE)
    probe <- c(probe, head(files, 1))
  }
  if (!length(probe)) {
    cat("  no dataset files yet -- codec support will be exercised on first read\n")
  }
  for (f in probe) {
    rows <- tryCatch(nrow(arrow::read_parquet(f)), error = function(e) {
      cat(sprintf("  read %-22s FAILED: %s\n", basename(dirname(f)), conditionMessage(e)))
      cat("\n  arrow cannot read this project's parquet files.\n")
      if (grepl("codec", conditionMessage(e))) codec_help(conditionMessage(e))
      quit(status = 1)
    })
    cat(sprintf("  read %-22s OK (%d rows)\n", basename(dirname(f)), rows))
  }
}

codec_help <- function(message) {
  codec <- sub(".*codec '([^']+)'.*", "\\1", message)
  cat(sprintf("  The missing codec is '%s'. Two options:\n\n", codec))
  cat("  1. Convert the data to uncompressed (fast, ~4% more disk):\n")
  cat("       uv run convert-codec --codec uncompressed\n")
  cat("       uv run convert-codec --codec uncompressed --synthetic\n\n")
  cat("  2. Rebuild arrow with full codec support:\n")
  cat("       Rscript -e 'Sys.setenv(LIBARROW_MINIMAL=\"false\");",
      "install.packages(\"arrow\", repos=\"https://cloud.r-project.org\")'\n")
  cat("     If that still builds minimal:",
      "sudo apt install libarrow-dev libparquet-dev\n")
}

print_versions <- function(needed) {
  cat("\n--- versions for the manuscript ---\n")
  cat(sprintf("  %s\n", R.version.string))
  cat(sprintf("  platform  %s\n", R.version$platform))
  print_packages(needed)
  cat("\n--- how to cite R (from citation()) ---\n")
  print(utils::citation(), style = "text")
  cat("\n--- how to cite synthpop ---\n")
  print(utils::citation("synthpop"), style = "text")
}

main()
