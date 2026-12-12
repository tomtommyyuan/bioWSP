# Export one HDCytoData SummarizedExperiment (.rda, as served by ExperimentHub) to plain files for
# biowsp/data/cytometry.py. Needs the Bioconductor package SummarizedExperiment.
#
#   Rscript cytometry_export.R RDA OUT_DIR
#
# OUT_DIR gets:
#   exprs.npy     cells x columns, little-endian float64, C order: assay "exprs" exactly as stored, untransformed;
#                 includes the non-protein columns (marker_class "none")
#   columns.csv   col (0-based column of exprs.npy), channel_name, marker_name, marker_class (the colData)
#   cells.csv.gz  cell (0-based row of exprs.npy), then every rowData column as stored (population_id, patient_id,
#                 sample_id, group_id where present)
suppressPackageStartupMessages(library(SummarizedExperiment))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
path <- args[1]
out_dir <- args[2]

env <- new.env()
objs <- load(path, envir = env)
stopifnot(length(objs) == 1)
se <- get(objs, envir = env)
stopifnot(is(se, "SummarizedExperiment"))
se <- updateObject(se)                    # objects serialised in 2019; refreshes the S4 internals, not the values

x <- assay(se, "exprs")
stopifnot(is.matrix(x), is.numeric(x), identical(assayNames(se), "exprs"))
cd <- as.data.frame(colData(se))
rd <- as.data.frame(rowData(se))
stopifnot(nrow(cd) == ncol(x), nrow(rd) == nrow(x))

write_npy <- function(m, file) {          # NPY format 1.0, little-endian float64, C order
  storage.mode(m) <- "double"
  hdr <- sprintf("{'descr': '<f8', 'fortran_order': False, 'shape': (%d, %d), }", nrow(m), ncol(m))
  pad <- (64 - (10 + nchar(hdr) + 1) %% 64) %% 64
  hdr <- paste0(hdr, strrep(" ", pad), "\n")
  con <- file(file, "wb")
  on.exit(close(con))
  writeBin(c(as.raw(0x93), charToRaw("NUMPY"), as.raw(c(1, 0))), con)
  writeBin(nchar(hdr), con, size = 2, endian = "little")
  writeBin(charToRaw(hdr), con)
  writeBin(as.vector(t(unname(m))), con, size = 8, endian = "little")
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
write_npy(x, file.path(out_dir, "exprs.npy"))

cols <- data.frame(col = seq_len(ncol(x)) - 1L, channel_name = as.character(cd$channel_name),
                   marker_name = as.character(cd$marker_name), marker_class = as.character(cd$marker_class),
                   stringsAsFactors = FALSE)
stopifnot(identical(colnames(x), cols$marker_name))
write.csv(cols, file.path(out_dir, "columns.csv"), row.names = FALSE)

cells <- data.frame(cell = seq_len(nrow(x)) - 1L, lapply(rd, as.character), check.names = FALSE,
                    stringsAsFactors = FALSE)
gz <- gzfile(file.path(out_dir, "cells.csv.gz"), "w")
write.csv(cells, gz, row.names = FALSE)
close(gz)
cat(sprintf("cytometry_export: %s -> %s: %d cells x %d columns, rowData: %s\n", basename(path), out_dir, nrow(x),
            ncol(x), paste(names(rd), collapse = ",")))
