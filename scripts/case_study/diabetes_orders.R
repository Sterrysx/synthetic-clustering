# Case study robustness: synthesise the diabetes data in each of the six orders
# of the three variables (clinical class always last). Same settings and seeds
# as diabetes_synth.R.
#
# Usage:   Rscript scripts/case_study/diabetes_orders.R [M]      (default M = 1000)
#          SYNTHCLUST_ARM=nonproper Rscript scripts/case_study/diabetes_orders.R
#          Run from the repository root, after diabetes_synth.R (it creates
#          results/case_study/).
# Reads:   rrcov::diabetes.
# Writes:  results/case_study/diabetes_synthetic_<order>.csv for all six orders,
#          e.g. diabetes_synthetic_glucose-sspg-insulin.csv. The order
#          glucose-insulin-sspg is the main one: its file must equal
#          diabetes_synthetic.csv. With SYNTHCLUST_ARM=nonproper:
#          diabetes_synthetic_nonproper_<order>.csv.
suppressPackageStartupMessages({library(rrcov); library(synthpop)})
args <- commandArgs(trailingOnly = TRUE)
M    <- if (length(args)) as.integer(args[1]) else 1000L
source(file.path("R", "arm.R"))
BASE <- if (ARM_PROPER) 20260930L else 20360930L
SUF  <- if (ARM_PROPER) "" else "_nonproper"
out  <- file.path("results", "case_study")
data(diabetes, package = "rrcov")
od0  <- diabetes[, c("glucose", "insulin", "sspg", "group")]
# The first entry makes diabetes_synthetic.csv again, as a reproducibility check.
perm <- list(c("glucose","insulin","sspg"), c("glucose","sspg","insulin"), c("insulin","glucose","sspg"), c("insulin","sspg","glucose"),
             c("sspg","glucose","insulin"), c("sspg","insulin","glucose"))
for (v in perm) {
  od <- od0[, c(v, "group")]
  sd <- vector("list", M)
  for (m in seq_len(M)) {
    invisible(capture.output({
      s <- suppressMessages(suppressWarnings(
        syn(od, method = "cart", m = 1, seed = BASE + m, print.flag = FALSE,
            proper = ARM_PROPER, cart.minbucket = 10)))
    }))
    x <- s$syn[, c("glucose", "insulin", "sspg", "group")]; x$syn <- m; sd[[m]] <- x
  }
  f <- file.path(out, sprintf("diabetes_synthetic%s_%s.csv", SUF, paste(v, collapse = "-")))
  write.csv(do.call(rbind, sd), f, row.names = FALSE)
  cat(f, "\n")
}
