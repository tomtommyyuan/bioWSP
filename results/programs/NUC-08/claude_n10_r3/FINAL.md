# H3K36me3 (K562) detector: final model

## What the model does
`weights.py` builds a one-layer conv model with 27 hand-set filters, all mean-pooled over the whole window:

1. **GC content** (1 filter, w=1, C=G=1): the window's G+C fraction, weight 10, centred at 0.43.
   H3K36me3 covers the bodies of transcribed genes, mostly toward the 3' end and on exons. Expressed genes
   sit in gene-dense, GC-rich isochores, and exons are GC-richer than introns. Gene deserts and
   heterochromatin, which make up most negatives, are AT-rich. This is by far the strongest signal.
2. **Alu content** (22 filters, w=24): eleven 24-mers tiled along the Alu consensus, plus their reverse
   complements. Each fires when at most 6 of the 24 bases mismatch. Alus are concentrated in gene-rich DNA and in
   introns. Small weight (3 per filter, about +0.5 logit per full Alu).
3. **Splice sites** (4 filters): a 5' splice-site PWM (CAG|GTRAGT, w=9) and a 3' splice-site PWM (polypyrimidine
   tract + YAG|G, w=16), each on both strands, with a high threshold so only strong sites fire. They are a
   rough proxy for exons, where H3K36me3 is enriched. One strong site adds about +0.3 logit.

score = 10·(GC − 0.43) + 3·Σ Alu-hits + 100·Σ splice-hits − 0.13. All weights are written by hand,
and the model treats both strands the same way.

## Dev results (eval_dev.py, 10 of 10 used)
| # | model | AUROC | acc |
|---|-------|-------|-----|
| 1 | GC only | 0.7550 | 0.689 |
| 2 | Alu only | 0.5786 | 0.567 |
| 3 | GC + CpG (+50) | 0.7543 | 0.686 |
| 4 | GC + Alu (3) | 0.7554 | 0.692 |
| **5** | **GC + Alu (3) + splice (100) — final** | **0.7562** | **0.692** (sens 0.769, spec 0.614, 57.6% predicted positive) |
| 6 | #5 + L1 3'-end k-mers (−15) + CpG (−30) | 0.7457 | 0.684 |
| 7 | #5 + L1 (+15) | 0.7555 | 0.691 |
| 8 | #5 with Alu 8, splice 200 | 0.7487 | 0.681 |
| 9 | #5 + poly(dA:dT) 8-mer tracts (−50) | 0.7339 | 0.681 |
| 10 | #5 + poly(dA:dT) (+50) | 0.7502 | 0.690 |

The final `weights.py` builds the same model as run #5: same features, weights and offset, and the same check
logit (0.821). Only comments and unused code differ, so its dev AUROC is 0.7562.

## Why I expect it to work, and its limits
GC content is a robust, chromosome-independent proxy for gene density and transcription, so I expect similar
performance on chr20/21 (both fairly gene-rich), around 0.75 AUROC. The Alu and splice features add only about
+0.001 on dev, which is within noise, so most of the signal is GC. Turning those features up, or adding CpG,
L1 or A-tract terms, made dev worse. The threshold predicts slightly more positives than negatives (57.6% on
dev). This affects accuracy, not AUROC.
