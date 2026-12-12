#!/usr/bin/env Rscript
# Every promoter-capture design pair of 3DG-03, left-joined to the authors' stored monocyte CHiCAGO object.
#
#   Rscript hic_pchic_design_window.R Mon_merged.rds <design dir> <output prefix>
#
# <design dir> holds Digest_Human_HindIII.rmap, Digest_Human_HindIII_baits_e75_ID.baitmap and
# Human_HindIII_proxOE.poe from human_PCHiC_hg19_HindIII_design.tar.gz. A proximal design pair is kept when it is
# autosomal and cis, 20 kb to 1 Mb apart by the design's own distance, its bait carries an Ensembl v75 promoter
# name and its other end is not a bait; no stored score is read for that. Each kept pair gets the stored row's N,
# score, fit fields and replicate counts, or NA where the object has no row for it (observed_in_object = FALSE):
# such a pair has no read at all and is unknown, never a negative. A stored row is scored only when N > 0 and its
# score is finite; score >= 5 is label 1 and score < 5 is label 0. The caller is not rerun: the object's own
# settings are kept.
#
# Writes <prefix>.audit.txt (facts about the whole object, written before any row), <prefix>.settings.rds,
# <prefix>.pairs.tsv.gz (renamed into place only once complete) and <prefix>.complete.tsv. An existing output
# prefix is refused. Needs R with the Bioconductor package Chicago and data.table (the published splits were
# made with R 4.6.1, Chicago 1.40.0 and data.table 1.18.6.1); readRDS of the 7.1 GB object takes about 75 GB of
# memory.

score_status <- function(observed, n, score) {
  if (!(length(observed) == length(n) && length(n) == length(score))) stop("length mismatch")
  eligible <- !is.na(observed) & observed & is.finite(n) & n > 0 & is.finite(score)
  if (any(eligible & score < 0)) stop("negative CHiCAGO score")
  label <- rep(NA_integer_, length(score))
  label[eligible] <- as.integer(score[eligible] >= 5)
  list(eligible=eligible, label=label)
}

design_keep <- function(chr_b, chr_o, promoter, other_is_bait, distance) {
  a <- sub("^chr", "", as.character(chr_b))
  b <- sub("^chr", "", as.character(chr_o))
  out <- a %in% as.character(1:22) & a == b & promoter & !other_is_bait &
    is.finite(distance) & distance >= 20000 & distance <= 1000000
  out[is.na(out)] <- FALSE
  out
}

sha256 <- function(path) {
  exe <- Sys.which("sha256sum")
  if (nzchar(exe)) out <- system2(exe, shQuote(path), stdout=TRUE)
  else {
    exe <- Sys.which("shasum")
    if (!nzchar(exe)) stop("sha256sum or shasum required")
    out <- system2(exe, c("-a", "256", shQuote(path)), stdout=TRUE)
  }
  if (!is.null(attr(out, "status"))) stop("source checksum command failed")
  digest <- strsplit(out[[1]], "[[:space:]]+")[[1]][[1]]
  if (!grepl("^[0-9a-f]{64}$", digest)) stop("invalid source checksum")
  digest
}

main <- function(args) {
  if (length(args) != 3) stop("usage: hic_pchic_design_window.R Mon_merged.rds design_dir output_prefix")
  if (!requireNamespace("Chicago", quietly=TRUE) || !requireNamespace("data.table", quietly=TRUE))
    stop("the R packages Chicago (Bioconductor) and data.table are required; none is installed automatically")
  input <- args[[1]]; folder <- args[[2]]; prefix <- args[[3]]
  if (length(Sys.glob(paste0(prefix, ".*")))) stop("refusing an existing output prefix, including partial files")
  dir.create(dirname(prefix), recursive=TRUE, showWarnings=FALSE)
  paths <- c(input=input,
    rmap=file.path(folder, "Digest_Human_HindIII.rmap"),
    baitmap=file.path(folder, "Digest_Human_HindIII_baits_e75_ID.baitmap"),
    poe=file.path(folder, "Human_HindIII_proxOE.poe"))
  if (!all(file.exists(paths))) stop("source or design file missing")
  hashes <- vapply(paths, sha256, "")
  expected <- c(input="2fb838715940548fc94b059a84b340162fdce2126a189b762cda587fec5c9d12",
    rmap="5f852836fbd0af9b4f8991402600bbb3e69eb60a655c283ca435df195c27ac77",
    baitmap="1b3eb51908e49f71349c48d122ea5d5f1d5c78a13ef2b2f4510c6f40a57e18c5")
  if (!all(hashes[names(expected)] == expected)) stop("not the published Mon object / capture design")
  header <- readLines(paths[["poe"]], n=1)
  for (value in c("minFragLen=150", "maxFragLen=40000", "removeb2b=True", "removeAdjacent=True"))
    if (!grepl(value, header, fixed=TRUE)) stop(paste("unexpected design header:", value))
  r <- data.table::fread(paths[["rmap"]], header=FALSE)
  b <- data.table::fread(paths[["baitmap"]], header=FALSE, na.strings=c("NA", ""))
  if (ncol(r) != 4 || ncol(b) != 5) stop("unexpected rmap/baitmap schema")
  data.table::setnames(r, c("chr", "start", "end", "fragmentID"))
  data.table::setnames(b, c("chr", "start", "end", "fragmentID", "annotation"))
  if (anyDuplicated(r$fragmentID) || anyDuplicated(b$fragmentID)) stop("duplicate design fragment ids")
  if (!all(b$fragmentID %in% r$fragmentID)) stop("bait outside restriction map")
  ri <- match(b$fragmentID, r$fragmentID)
  if (!all(b$chr == r$chr[ri] & b$start == r$start[ri] & b$end == r$end[ri]))
    stop("bait/rmap coordinate mismatch")
  p <- data.table::fread(paths[["poe"]], skip=1L, header=FALSE)
  if (ncol(p) != 3) stop("unexpected proxOE schema")
  data.table::setnames(p, c("baitID", "otherEndID", "distance"))
  if (!all(vapply(p, is.numeric, TRUE)) || anyNA(p) || any(p$distance < 0)) stop("invalid design pair ids/distance")
  if (anyDuplicated(p, by=c("baitID", "otherEndID"))) stop("duplicate design pair")
  n_design <- nrow(p)
  ib <- match(p$baitID, b$fragmentID); io <- match(p$otherEndID, r$fragmentID)
  if (anyNA(ib) || anyNA(io)) stop("proxOE pair absent from maps")
  keep <- design_keep(b$chr[ib], r$chr[io], !is.na(b$annotation[ib]) & b$annotation[ib] != ".",
                      p$otherEndID %in% b$fragmentID, p$distance)
  p <- p[keep]
  p[, chromosome := sub("^chr", "", as.character(b$chr[ib[keep]]))]
  rm(ib, io, keep); gc()
  # The design filters above never read N, a score or another cell's outcome.
  cd <- readRDS(input)
  x <- Chicago::intData(cd)
  required <- c("baitID", "otherEndID", "N", "score")
  if (!all(required %in% names(x))) stop("unexpected Chicago schema")
  if (anyDuplicated(x, by=c("baitID", "otherEndID"))) stop("duplicate stored directional pairs; no implicit aggregation")
  settings <- Chicago::settings(cd)
  saveRDS(settings, paste0(prefix, ".settings.rds"))
  # The whole-object facts are written before any row, so an interrupted write cannot lose them.
  audit_path <- paste0(prefix, ".audit.txt")
  capture.output({
    cat("status: whole object loaded, rows not yet written\n")
    cat("input source hashes:\n"); print(hashes)
    cat("proxOE original header:\n", header, "\n")
    cat("original proxOE rows:", n_design, "\n")
    cat("autosomal cis promoter/nonbait design pairs 20kb..1Mb:", nrow(p), "\n")
    cat("full stored rows:", nrow(x), "\n")
    cat("full unique baits:", length(unique(x$baitID)), "\n")
    cat("full N>0 / N=0 / N<0 / nonfinite:", sum(is.finite(x$N) & x$N>0),
        sum(is.finite(x$N) & x$N==0), sum(is.finite(x$N) & x$N<0), sum(!is.finite(x$N)), "\n")
    cat("full score>=5 / score<5 / nonfinite:", sum(is.finite(x$score) & x$score>=5),
        sum(is.finite(x$score) & x$score<5), sum(!is.finite(x$score)), "\n")
    cat("object columns / replicate columns:\n"); print(names(x)); print(grep("^N\\.[0-9]+$", names(x), value=TRUE))
    cat("original settings (the caller is not rerun):\n"); dput(settings)
    cat("versions:\n"); print(utils::packageVersion("Chicago")); print(utils::packageVersion("data.table")); print(sessionInfo())
  }, file=audit_path)
  # A left join keeps EVERY design pair. Absent rows keep NA, never N=0 or label=0.
  hits <- x[p, on=c("baitID", "otherEndID"), which=TRUE, nomatch=NA_integer_]
  if (length(hits) != nrow(p)) stop("join cardinality changed")
  cols <- unique(c("N", "score", intersect(c("distSign", "otherEndLen", "s_i", "s_j", "Bmean", "Tmean", "isBait2bait"), names(x)),
                   grep("^N\\.[0-9]+$", names(x), value=TRUE)))
  p[, observed_in_object := !is.na(hits)]
  for (name in cols) data.table::set(p, j=name, value=x[[name]][hits])
  state <- score_status(p$observed_in_object, p$N, p$score)
  p[, eligible_observed_score := state$eligible]
  p[, label := state$label]
  p[, status := ifelse(!observed_in_object, "absent_unknown",
                      ifelse(!eligible_observed_score, "observed_unusable_unknown", "observed_finite_score"))]
  capture.output({
    cat("selection census before write:\n")
    print(p[, .N, by=c("chromosome", "status", "label")])
    cat("No enhancer annotation is applied here: every promoter/non-bait design pair of the window is written.\n")
    cat("N, score and every fit field are label information only, never inputs.\n")
  }, file=audit_path, append=TRUE)
  tmp <- paste0(prefix, ".pairs.partial.tsv.gz")
  final <- paste0(prefix, ".pairs.tsv.gz")
  data.table::fwrite(p, tmp, sep="\t", na="NA", compress="gzip")
  if (!file.rename(tmp, final)) stop("atomic completion rename failed")
  completion <- data.frame(status="complete", rows=nrow(p),
                           bytes=file.info(final)$size, sha256=sha256(final), cell="Mon")
  data.table::fwrite(completion, paste0(prefix, ".complete.tsv"), sep="\t")
  cat("status: complete\n", file=audit_path, append=TRUE)
}

if (sys.nframe() == 0L) main(commandArgs(trailingOnly=TRUE))
