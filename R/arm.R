# Synthesis arm, read by every R script that calls syn(). Same variable and same
# names as src/synthclust/paths.py.
#   proper     the main study: syn(..., proper = TRUE)
#   nonproper  the same call with proper = FALSE, the synthpop default
ARM <- Sys.getenv("SYNTHCLUST_ARM", unset = "proper")
if (!(ARM %in% c("proper", "nonproper"))) {
  stop("SYNTHCLUST_ARM='", ARM, "' is not 'proper' or 'nonproper'", call. = FALSE)
}
ARM_PROPER <- ARM == "proper"
