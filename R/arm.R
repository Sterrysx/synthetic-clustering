# Choose the synthesis arm. Sourced by R/generate_synthetic.R and by the
# case-study scripts diabetes_synth.R and diabetes_orders.R.
#
# Usage:   source(file.path(REPO, "R", "arm.R"))
#          SYNTHCLUST_ARM=nonproper Rscript R/generate_synthetic.R
# Reads:   the environment variable SYNTHCLUST_ARM (default "proper"). It has the
#          same name and values as in src/synthclust/paths.py.
# Defines: ARM (the arm name) and ARM_PROPER (TRUE for the proper arm).
#   proper     the main study: syn(..., proper = TRUE)
#   nonproper  the same call with proper = FALSE, the synthpop default
ARM <- Sys.getenv("SYNTHCLUST_ARM", unset = "proper")
if (!(ARM %in% c("proper", "nonproper"))) {
  stop("SYNTHCLUST_ARM='", ARM, "' is not 'proper' or 'nonproper'", call. = FALSE)
}
ARM_PROPER <- ARM == "proper"
