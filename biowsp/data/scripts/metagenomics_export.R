# curatedMetagenomicData 3.20.0 (Bioconductor 3.23): relative abundance of every study and sampleMetadata -> plain
# files for biowsp/data/metagenomics.py. Needs the Bioconductor packages curatedMetagenomicData (3.20.0),
# ExperimentHub, SummarizedExperiment and Matrix.
#
#   Rscript metagenomics_export.R OUT_DIR HUB_CACHE
#
# Resources: the latest dated relative_abundance resource per study, the rule curatedMetagenomicData() applies.
# OUT_DIR gets:
#   relative_abundance.mtx.gz  samples x taxa, MetaPhlAn3 percent, every row of every resource (all seven ranks
#                              k__..s__); columns kept only where sampleMetadata has the sample, as the package does
#   samples.tsv.gz             row, sample_key (sample_id, or sample_id.study_name where a sample_id repeats)
#   taxa.tsv.gz                col, lineage
#   sample_metadata.tsv.gz     sample_key, every sampleMetadata field, has_relative_abundance
#   resources.tsv              title, date, study_name, ExperimentHub id and cached file of every resource used
suppressPackageStartupMessages({
  library(curatedMetagenomicData); library(ExperimentHub); library(Matrix)
})
if (packageVersion("curatedMetagenomicData") != "3.20.0")  # its sampleMetadata holds the labels
  stop("curatedMetagenomicData 3.20.0 is required (found ", packageVersion("curatedMetagenomicData"), "); install ",
       "https://bioconductor.org/packages/3.23/data/experiment/src/contrib/curatedMetagenomicData_3.20.0.tar.gz")
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
out <- args[1]
cache <- args[2]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
dir.create(cache, recursive = TRUE, showWarnings = FALSE)

ns <- asNamespace("curatedMetagenomicData")
titles <- grep("\\.relative_abundance$", get("resourceTitles", ns), value = TRUE)
p <- do.call(rbind, strsplit(titles, ".", fixed = TRUE))
res <- data.frame(title = titles, date = p[, 1], study_name = p[, 2])
res <- res[order(res$study_name, as.Date(res$date), decreasing = c(FALSE, TRUE), method = "radix"), ]
res <- res[!duplicated(res$study_name), ]
cat(length(titles), "relative_abundance titles,", nrow(res), "studies (latest version each)\n")

eh <- ExperimentHub(cache = cache, ask = FALSE)
q <- query(eh, "curatedMetagenomicData")
q <- q[mcols(q)$preparerclass == "curatedMetagenomicData" & mcols(q)$title %in% res$title]
stopifnot(length(q) == nrow(res), !anyDuplicated(mcols(q)$title))
res$eh_id <- names(q)[match(res$title, mcols(q)$title)]

sm <- as.data.frame(curatedMetagenomicData::sampleMetadata)
# a unique sample key, built as returnSamples() builds it: sample_id, or sample_id.study_name where sample_id repeats
dup <- sm$sample_id %in% sm$sample_id[duplicated(sm$sample_id)]
sm$sample_key <- ifelse(dup, paste(sm$sample_id, sm$study_name, sep = "."), sm$sample_id)
stopifnot(!anyDuplicated(sm$sample_key))

mats <- vector("list", nrow(res))
res$cache_file <- NA_character_
for (k in seq_len(nrow(res))) {
  x <- suppressMessages(q[[res$eh_id[k]]])
  res$cache_file[k] <- unname(cache(q[res$eh_id[k]]))  # the downloaded .rda (its sha256 is checked by the caller)
  if (is(x, "SummarizedExperiment")) x <- SummarizedExperiment::assay(x)
  x <- as.matrix(x)
  stopifnot(is.numeric(x), !anyNA(x), !anyDuplicated(rownames(x)), !anyDuplicated(colnames(x)))
  ids <- sm$sample_id[sm$study_name == res$study_name[k]]
  keys <- setNames(sm$sample_key[sm$study_name == res$study_name[k]], ids)
  x <- x[, colnames(x) %in% ids, drop = FALSE]
  colnames(x) <- keys[colnames(x)]
  mats[[k]] <- as(x, "CsparseMatrix")  # taxa x samples, exact zeros dropped
  cat(sprintf("%3d %-45s %5d taxa %5d samples\n", k, res$title[k], nrow(x), ncol(x)))
}

taxa <- sort(unique(unlist(lapply(mats, rownames))), method = "radix")
big <- do.call(cbind, lapply(mats, function(x) {
  s <- summary(x)
  sparseMatrix(i = match(rownames(x), taxa)[s$i], j = s$j, x = s$x, dims = c(length(taxa), ncol(x)),
               dimnames = list(taxa, colnames(x)))
}))
stopifnot(!anyDuplicated(colnames(big)))
cat("combined:", ncol(big), "samples x", nrow(big), "taxa,", length(big@x), "non-zero\n")

tmp <- file.path(tempdir(), "relative_abundance.mtx")
invisible(writeMM(t(big), tmp))   # full-precision values
system2("gzip", c("-f", "-n", tmp))
stopifnot(file.copy(paste0(tmp, ".gz"), file.path(out, "relative_abundance.mtx.gz"), overwrite = TRUE))

tsv <- function(df, name) {
  con <- gzfile(file.path(out, name), "w")
  write.table(df, con, sep = "\t", quote = TRUE, qmethod = "double", na = "", row.names = FALSE)
  close(con)
}
tsv(data.frame(row = seq_len(ncol(big)), sample_key = colnames(big)), "samples.tsv.gz")
tsv(data.frame(col = seq_along(taxa), lineage = taxa), "taxa.tsv.gz")
sm$has_relative_abundance <- sm$sample_key %in% colnames(big)
tsv(sm[, c("sample_key", setdiff(names(sm), "sample_key"))], "sample_metadata.tsv.gz")
write.table(res, file.path(out, "resources.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("sampleMetadata:", nrow(sm), "rows,", length(unique(sm$study_name)), "studies;",
    sum(sm$has_relative_abundance), "with relative abundance\n")
