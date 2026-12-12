# Hand-written pancreatic cell-type classifier (Baron et al. 2016, inDrop)

## What the model does
`logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)`, with H = 9 hidden units. Every weight is a constant
written from prior biological knowledge. Nothing was fitted.

**Linear part (W0): marker-gene means.** Each class gets a hand-picked set of known marker genes
with weights from 0.2 to 2. Its logit is 4 × the weighted mean of the log-normalised expression of
those genes:
- alpha: GCG, IRX2, ARX, TTR, LOXL4, TM4SF4, GC, CRYBA2, ...
- beta: INS, IAPP, MAFA, HADH, G6PC2, DLK1, NPTX2, ADCYAP1, ERO1B, ...
- delta: SST, HHEX, LEPR, BCHE, GHSR, RBP4, ...
- gamma: PPY, SERTM1, CARTPT, SLITRK6, AQP3, ...
- acinar: PRSS1, CPA1, CELA3A/B, CTRB1/2, PNLIP, CPB1, CEL, GP2, SYCN, CTRC, SERPINI2, ...
- ductal: KRT19, SPP1, KRT7, CFTR, MMP7, ANXA4, SOX9, SERPINA3, TFF1, WFDC2, ...
- endothelial: PLVAP, PECAM1, VWF, FLT1, KDR, CDH5, CD93, SPARCL1, ...
- stellate: COL1A1/1A2/3A1, PDGFRB, RGS5, SPARC, DCN, LUM, ACTA2, BGN, ...

The linear scale is lower for the endocrine classes (×0.7) and for acinar (×0.4). Those classes rely
mainly on the gated detectors described next.

**Hidden layer: gated detectors for transcripts that leak into other droplets.** In droplet data
from islet preparations, ambient RNA ("soup") from the most abundant transcripts (INS, GCG, SST, PPY
and the digestive enzymes) ends up in every droplet. A linear weight on these genes therefore
pushes ductal, endothelial and stellate cells toward endocrine classes. Each hidden unit is a ReLU on:
- a single hormone, threshold ln(1+CP10k) = 5, so that only hormone-producing cells pass; or
- the mean of 8 major acinar enzymes, threshold 4.

Four further units cap the hormone contribution above 7, so that a hormone signals "endocrine of
this type" but cannot outweigh everything else.

**Biases:** a small prior toward the large alpha/beta classes, and +0.5 to +1 for the
non-endocrine classes, whose marker signal is weaker.

## Why I expect it to work
These cell types differ by large, well-known transcript programmes: hormones, digestive enzymes,
ductal keratins and transporters, endothelial and collagen genes. Most of the error came from
ambient contamination, and the thresholded units remove that. I also checked hand-built prototype
cells, with and without ambient RNA, using `python3 run.py synth_test.py`.

## Dev results (7 of 10 evaluations used)
| version | macro-F1 | accuracy |
|---|---|---|
| 1. linear marker means only | 0.9045 | 0.9355 |
| 2. + hormone ReLU gates, lower linear hormone weights, tighter ductal markers | 0.9440 | 0.9580 |
| 3. + acinar enzyme gate, no pan-endocrine bonus | 0.9585 | 0.9680 |
| 4. stronger gates, lower linear scale for endocrine/acinar | 0.9649 | 0.9722 |
| 5. wider endothelial/stellate/ductal marker sets | 0.9648 | 0.9722 |
| 6. + hormone saturation (no change on dev) | 0.9648 | 0.9722 |
| 7. **final**: higher biases for non-endocrine classes | **0.9655** | **0.9728** |

Final per-class F1 on dev:
- alpha 0.986, beta 0.986, delta 0.972, gamma 0.990
- acinar 0.953, ductal 0.938, endothelial 0.938, stellate 0.961

The final `weights.py` gives exactly the same predictions as version 7. Afterwards I only removed an
unused constant and edited a comment.

The remaining errors fall into three groups:
- acinar ↔ ductal (8 + 8 cells), probably cells between the two states
- a few ductal, endothelial and stellate cells that carry strong hormone signal (likely doublets or
  endocrine contamination)
- beta/alpha mixups (4 + 2)
