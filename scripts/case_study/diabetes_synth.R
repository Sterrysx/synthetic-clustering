# Case study: M CART synthetic draws of the Reaven & Miller (1979) diabetes data.
#
# Usage:   Rscript scripts/case_study/diabetes_synth.R [M]       (default M = 1000)
#          SYNTHCLUST_ARM=nonproper Rscript scripts/case_study/diabetes_synth.R
#          Run from the repository root: all paths are relative to it.
# Reads:   rrcov::diabetes. The non-proper arm also reads the stored
#          results/case_study/diabetes_original.csv and checks it, never rewrites it.
# Writes:  results/case_study/diabetes_original.csv (proper arm only),
#          diabetes_synthetic.csv (M draws, long format, column `syn` = draw) and
#          diabetes_synth_info.json (seeds, timing, software versions).
#          With SYNTHCLUST_ARM=nonproper (R/arm.R): proper = FALSE, and the files
#          diabetes_synthetic_nonproper.csv and diabetes_synth_info_nonproper.json.
#
# Data: rrcov::diabetes. The mclust copy has its columns shifted: its "glucose"
# is fasting plasma glucose, "insulin" is the glucose area, "sspg" the insulin area.
# Variables: glucose, insulin, sspg (the three used by Reaven & Miller). The
# clinical class comes last in the synthesis sequence, as in the simulation.
# Seeds: draw m uses seed 20260930 + m (proper) or 20360930 + m (non-proper).
suppressPackageStartupMessages({library(rrcov); library(synthpop)})
args <- commandArgs(trailingOnly = TRUE)
M    <- if (length(args)) as.integer(args[1]) else 1000L
source(file.path("R", "arm.R"))
BASE <- if (ARM_PROPER) 20260930L else 20360930L
SUF  <- if (ARM_PROPER) "" else "_nonproper"
out  <- file.path("results", "case_study")
dir.create(out, showWarnings = FALSE, recursive = TRUE)
data(diabetes, package = "rrcov")
od <- diabetes[, c("glucose", "insulin", "sspg", "group")]
orig_csv <- file.path(out, "diabetes_original.csv")
if (ARM_PROPER) {
  write.csv(od, orig_csv, row.names = FALSE)
} else {   # the stored original belongs to the main arm: check it, never rewrite it
  stored <- read.csv(orig_csv)
  stopifnot(isTRUE(all.equal(stored[, 1:3], od[, 1:3], check.attributes = FALSE)),
            identical(stored$group, as.character(od$group)))
}
t0 <- Sys.time()
sd <- vector("list", M)
for (m in seq_len(M)) {
  invisible(capture.output({
    s <- suppressMessages(suppressWarnings(
      syn(od, method = "cart", m = 1, seed = BASE + m, print.flag = FALSE,
          proper = ARM_PROPER, cart.minbucket = 10)))
  }))
  x <- s$syn; x$syn <- m; sd[[m]] <- x
}
sd <- do.call(rbind, sd)
write.csv(sd, file.path(out, sprintf("diabetes_synthetic%s.csv", SUF)), row.names = FALSE)
info <- list(M = M, base_seed = BASE, proper = ARM_PROPER, n = nrow(od), seconds = as.numeric(difftime(Sys.time(), t0, units = "secs")),
             R = R.version.string, synthpop = as.character(packageVersion("synthpop")),
             rpart = as.character(packageVersion("rpart")), rrcov = as.character(packageVersion("rrcov")))
jsonlite::write_json(info, file.path(out, sprintf("diabetes_synth_info%s.json", SUF)), auto_unbox = TRUE, pretty = TRUE)
cat(sprintf("%d draws, %.0f s\n", M, info$seconds))
