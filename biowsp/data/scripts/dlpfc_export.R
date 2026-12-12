# The HumanPilot DLPFC Visium object of spatialLIBD (Maynard et al. 2021) -> plain files for biowsp/data/dlpfc.py.
# Needs the Bioconductor packages spatialLIBD, ExperimentHub, SpatialExperiment and Matrix.
#
#   Rscript dlpfc_export.R RDATA_DIR OUT_DIR HUB_CACHE
#
# RDATA_DIR holds Human_DLPFC_Visium_processedData_sce_scran_spatialLIBD.Rdata, the file spatialLIBD::fetch_data()
# downloads; fetch_data(type = "spe", destdir = RDATA_DIR) loads it from there and makes the SpatialExperiment.
# OUT_DIR gets:
#   counts.mtx.gz  genes x spots UMI counts (Matrix Market); rows follow genes.csv, columns follow spots.csv
#   genes.csv      row, the rowData columns (gene_id, gene_name, ...)
#   spots.csv      key (<sample_id>_<barcode>, unique), barcode, the colData columns, the spatial coordinates,
#                  umi_total, genes_detected
suppressPackageStartupMessages({
  library(ExperimentHub); library(SpatialExperiment); library(spatialLIBD); library(Matrix)
})
if (packageVersion("spatialLIBD") != "1.24.0")
  warning("the published splits were exported with spatialLIBD 1.24.0 (found ", packageVersion("spatialLIBD"), ")")
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3)
rdata_dir <- args[1]
out <- args[2]
cache <- args[3]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
dir.create(cache, recursive = TRUE, showWarnings = FALSE)
eh <- ExperimentHub(cache = cache, ask = FALSE)
spe <- fetch_data(type = "spe", destdir = rdata_dir, eh = eh)

cnt <- counts(spe)
if (!is(cnt, "dgCMatrix")) cnt <- as(cnt, "dgCMatrix")
stopifnot(all(cnt@x == round(cnt@x)), all(cnt@x >= 0))
rd <- as.data.frame(rowData(spe))
genes <- data.frame(row = rownames(spe), rd, check.names = FALSE)
genes <- genes[, vapply(genes, function(x) is.atomic(x) && !is.matrix(x), logical(1)), drop = FALSE]
cd <- as.data.frame(colData(spe))
sc <- as.data.frame(spatialCoords(spe))
# Visium barcodes repeat across sections; key = <sample_id>_<barcode> is the unique spot id
spots <- data.frame(key = cd$key, barcode = colnames(spe), cd[, setdiff(names(cd), "key")], sc,
                    check.names = FALSE)
stopifnot(!anyDuplicated(spots$key), identical(spots$key, paste0(spots$sample_id, "_", spots$barcode)))
spots <- spots[, vapply(spots, function(x) is.atomic(x) && !is.matrix(x), logical(1)), drop = FALSE]
spots$umi_total <- Matrix::colSums(cnt)
spots$genes_detected <- Matrix::colSums(cnt > 0)

mtx <- file.path(out, "counts.mtx")
writeMM(cnt, mtx)
system2("gzip", c("-f", "-n", mtx))
write.csv(genes, file.path(out, "genes.csv"), row.names = FALSE)
write.csv(spots, file.path(out, "spots.csv"), row.names = FALSE, na = "")
cat("dlpfc_export: genes x spots", nrow(cnt), "x", ncol(cnt), "  nonzero", length(cnt@x), "\n")
