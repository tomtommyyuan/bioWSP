# Task: hand-write a model of which CTCF motif sites are bound by CTCF in PC-3 cells

Write, by hand, the weights of a small model that scores whether a candidate binding site of the transcription
factor **CTCF** is occupied by CTCF in cells of the human prostate cancer line **PC-3**, from the DNA sequence around
the site and from measurements of chromatin accessibility in the same cell line. The model is never trained: you
set every weight yourself, from what you know about CTCF, its binding sites and chromatin accessibility.

## Data (you never see it)
- Candidate sites: the matches of a CTCF motif model (`CTCF.H12CORE.0.P.B` of the HOCOMOCO v12 collection, 20 positions)
  in chromosomes 1 to 22 and X of the human reference genome GRCh38, on either strand, at the collection's standard
  score threshold for a P-value below 1e-4. Where matches overlap, the best-scoring one is the site. Sites in or
  next to regions of the ENCODE exclusion list (regions of artefactual signal) are left out. The items are a random
  sample, drawn by a hash of the site's position, of the 410,238 candidate sites that remain.
- Label: 1 `occupied` if the 20 bp of the match overlap a CTCF peak of a chromatin immunoprecipitation and
  sequencing (ChIP-seq) experiment in PC-3 cells (ENCODE experiment ENCSR359LOD): its peaks that are reproducible
  between its two biological replicates (the "conservative IDR thresholded peaks", irreproducible discovery rate
  below 5%). 0 `not_occupied` if the match overlaps no peak of any peak set of that experiment, including its
  relaxed, unthresholded ones. A site that overlaps only a relaxed or a pseudo-replicate peak set is ambiguous and
  is not an item. A site lying anywhere inside a peak counts as occupied.
- Of the 47,694 training sites, 6,739 (14.13%) are occupied.
- Classes, in the order of `classes.txt`: 0 `not_occupied`, 1 `occupied`.
- One unit is a block of the genome 5 Mb long; all sites of a block are in the same split, and sites within
  50 kb of a boundary between two blocks are left out. The training split has 317 blocks. The hidden test
  set has 28,576 sites in 185 blocks that appear in no other split, set apart by a hash of the block's
  name: the model is applied to parts of the genome it was not written for, in the same cell line.
{{#dev}}
- A dev set of 14,470 sites in 86 other blocks can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 409 numbers per site, in the order of `features.txt`: 404 for the DNA sequence, then 5 for
  chromatin accessibility.
- Sequence: the 101 bases of GRCh38 centred on the site, **read 5' to 3' on the strand of the motif match**, so
  that the motif always reads in the same direction. Offset 0 is the motif's 11th position; the 20 positions of the
  match are offsets -10 to 9. `pos_k_B` is 1 if the base at offset `k` (-50 to 50) is `B` (A, C, G or T), else 0;
  at every offset exactly one of the four is 1 (no window holds an undetermined base). The same genomic site on the
  other strand would read as the reverse complement.
- Accessibility: DNase-seq of PC-3 cells (ENCODE experiment ENCSR052AWE: DNase I hypersensitivity, a different
  experiment, assay and laboratory from the ChIP-seq), its read-depth normalized signal track and its peaks, both
  of biological replicate 1, measured on the genome around the site (the strand plays no part). A position without
  a value in the signal track counts as 0; nothing is missing.

| feature | what it is | unit | typical value (1st / 50th / 99th percentile, training sites) |
|---|---|---|---|
| `dnase_motif` | log2(1 + mean signal over the 20 bp of the motif match) | log2 of the signal | 0.00 / 0.04 / 2.19 |
| `dnase_100bp` | log2(1 + mean signal over the 101 bp of the sequence window) | log2 of the signal | 0.00 / 0.04 / 2.11 |
| `dnase_1kb` | log2(1 + mean signal over the 1,001 bp centred on the site) | log2 of the signal | 0.00 / 0.04 / 1.28 |
| `dnase_peak` | 1 if the motif match overlaps a DNase-seq peak by at least 1 bp, else 0 | 0 or 1 | 0.00 / 0.00 / 1.00 |
| `dnase_peak_distance` | log10(1 + distance in bp from the site's centre to the nearest DNase-seq peak); 0 inside a peak, at most log10(1 + 10^6) | log10 of bp | 0.00 / 3.56 / 5.09 |

- Nothing else is given: not the motif model's score of the site, not the position of the site in the genome or
  its chromosome, nothing from any ChIP-seq experiment.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 409), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 409), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the precision-recall curve (AUPRC) of the score over the sites of the hidden test set, with
`occupied` as the positive class; only the ranking of the sites matters. A constant score has an AUPRC equal to
the share of occupied sites (0.141 in the training split). The scores reported are AUPRC, AUROC and,
counting score > 0 as `occupied`, sensitivity, specificity and the share predicted occupied.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.
