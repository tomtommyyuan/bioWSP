# Hand-written enhancer detector — final model

`weights.py` builds a one-layer convolutional model with 59 hand-set filters. Nothing was trained. Every weight is a
constant or comes from a rule applied to a consensus sequence.

## What the model does
score = (weighted sum of the features below) + bias. The `no_enhancer` logit is always 0.

1. **GC content** (1-bp G/C indicator, mean-pooled). One filter covers the whole window and one covers the central
   200 bp (positions 100–300). 60% of the weight goes to the central filter. Enhancer-like cCREs sit in GC-richer,
   gene-rich DNA. The negatives, taken from the rest of the genome, are mostly AT-rich.
2. **CpG frequency** (C-then-G 2-bp filter with bias −1, so it fires only on "CG"; mean-pooled). It has the same
   whole/centre split. Active regulatory DNA keeps CpGs that the rest of the genome has lost, and proximal enhancers
   sit near CpG-island promoters. Its weight is small (15) because many of the motif filters already contain CpGs.
3. **GC-rich core** (30-bp filter, max-pooled). It fires when some 30-bp stretch is more than 60% G/C, and its output
   grows with how far above 60% that stretch goes. The idea is that the nucleosome-free, TF-bound core of an enhancer
   is usually a local GC peak.
4. **TF binding sites** (max-pooled; both strands, or a single filter for palindromes). Weights are +1 for a
   consensus base and −1 for any other base, scaled so an exact match gives 1. Long motifs (CTCF, YY1, HNF4/RXR DR1,
   HNF1, RFX, p53/p63, ZNF143) also give partial credit for a few mismatches. Motifs included: AP-1, CRE/ATF,
   ETS (two variants), SP/KLF GC-box, KLF, CTCF (two variants), NRF1, NF-Y, C/EBP, RUNX, FOX, GATA, TEAD, E-box
   (CACGTG and CAGCTG), NF-κB, YY1, NR DR1, HNF1, MEF2, OCT, IRF, STAT, RFX, p53/p63, ZNF143, GRHL and AP-2.
   Each motif adds 0.25–1.0 to the score.
5. **Repeat penalties** (negative weights): two conserved Alu segments, matched with up to 4 mismatches, and (CA)n
   microsatellites. Alus are GC-rich but are seldom mappable DHS/cCREs, so they would otherwise look like positives.

The bias puts the cut-off at a typical GC-poor window, so score > 0 means "enhancer".

## Why I expect it to work
The SCREEN enhancer classes (pELS and dELS) are defined by open chromatin plus H3K27ac. These marks favour GC-rich,
CpG-retaining DNA that is dense in binding sites for common TFs (AP-1, ETS, SP/KLF, CTCF, CREB, …). Random genomic
negatives are mostly AT-rich, CpG-depleted, repeat-rich DNA. The model has no cell-type-specific motif grammar, so
I expected a moderate AUROC (around 0.75) rather than a high one.

## Dev results (all 10 allowed evaluations; 4,000 dev windows)
| # | change | AUROC |
|---|--------|-------|
| 1 | GC + CpG (CpG weight 40) + 15 motifs + repeat penalties | 0.7147 |
| 2 | ablation: GC + CpG only | 0.6900 |
| 3 | +15 more motifs, motif weight ×2 | 0.7349 |
| 4 | motif weight ×3.5 | 0.7348 (no further gain; set to ×2.5) |
| 5 | extra weight on the central 200 bp | 0.7374 |
| 6 | CpG weight 80 | 0.7247 (worse) |
| 7 | CpG weight 20 | 0.7411 |
| 8 | CpG weight 12 | 0.7412 (plateau; set to 15) |
| 9 | + GC-rich-core feature, bias +0.5 | 0.7423 |
| 10 | **final**: bias +0.3 (cut-off only) | **0.7423** |

Final dev scores: **AUROC 0.7423**, accuracy 0.678, sensitivity 0.683, specificity 0.673, predicted positive 50.5%.

The bias was moved after evaluations 9 and 10 using the reported share of windows called positive. Bias does not
change AUROC. Gains from changes 7–9 are small (about 0.001–0.004) and may be within dev-set noise. Because I chose
among a few hand-picked settings using the dev set, the test AUROC may be slightly lower than the dev value.

`test_model.py` is a helper I used with `run.py` to check, on sequences I built myself, that each motif filter fires
on its planted site. It is not part of the model.
