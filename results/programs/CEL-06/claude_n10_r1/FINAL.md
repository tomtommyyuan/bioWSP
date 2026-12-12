# Hand-written pancreatic cell-type classifier

## What the model does
`weights.py` builds a marker-gene scoring model (no training, every weight is a constant written by hand):

- **Linear part (W0, b):** each class has a list of known marker genes with small positive weights.
  The logit is a weighted sum of their log-normalized expression.
  - alpha: GCG, IRX2, ARX, LOXL4, GC, DPP4, TTR, CRYBA2, F10, PTGER3, ...
  - beta: INS, IAPP, MAFA, NPTX2, ADCYAP1, G6PC2, NKX6-1, HADH, DLK1, ERO1B, ...
  - delta: SST, HHEX, LEPR, RBP4, BCHE, GHSR, CASR, ...
  - gamma: PPY, SERTM1, SLITRK6, ETV1, CARTPT, AQP3, ARX, ...
  - acinar: PRSS1/2/3, CPA1/2, CELA2/3, CTRB1/2, PNLIP, CEL, CTRC, RBPJL, PTF1A, BHLHA15, SERPINI2, ...
  - ductal: KRT19, KRT7, CFTR, SOX9, MMP7, SPP1, SLC4A4, TACSTD2, ANXA4, ...
  - endothelial: PECAM1, PLVAP, VWF, CD93, ESAM, KDR, FLT1, CDH5, ...
  - stellate: COL1A1/1A2/3A1, PDGFRB, RGS5, SFRP2, BGN, DCN, LUM, COL6A*, ...
  - The 4 endocrine classes share small weights on pan-endocrine genes (CHGA, CHGB, SCG2/5, ...).
- **Handling ambient RNA:** in droplet data, hormone transcripts and the main acinar enzymes leak into
  every droplet. So the linear weights on these genes are kept small (0.15 for the hormones, 0.05 for each
  abundant enzyme). Most of their evidence comes through 5 hidden ReLU units instead:
  `relu(GCG − 5.5)`, `relu(INS − 5.5)`, `relu(SST − 5.5)`, `relu(PPY − 5.5)` and
  `relu(mean of 13 abundant acinar enzymes − 5)`. Each unit feeds only its own class. A unit fires only
  when the gene is far above ambient levels (a cell that makes the hormone sits around ln-expression 7–8).
- **Penalties:** strong non-endocrine identity genes (collagens, PECAM1/PLVAP/VWF, KRT19/KRT7/CFTR/MMP7)
  have small negative weights on the endocrine logits. Ductal genes have small negative weights on the
  acinar logit. The ductal, endothelial and stellate marker sets are scaled up a little (×1.3, ×1.2, ×1.2).

## Why I expect it to work
These marker genes are the textbook, highly specific identity genes of each pancreatic population. The
main failure mode of a plain marker sum is ambient hormone and enzyme RNA, which made non-endocrine
cells score as endocrine. The thresholded hidden units fix that. Nothing was fit to data, so the model
should behave about the same on the test set as on dev. The few changes made after looking at dev
scores were coarse (thresholds, a few scale factors, some penalties), not per-cell tuning.

## Dev results (5 of 10 evaluations used)
| version | macro-F1 | accuracy |
|---|---|---|
| 1. linear marker sums | 0.9059 | 0.9366 |
| 2. + thresholded hormone/acinar hidden units | 0.9610 | 0.9698 |
| 3. lower linear hormone weight, scale up non-endocrine sets | 0.9688 | 0.9763 |
| 4. + non-endocrine penalty on endocrine logits, ARX shared with gamma | 0.9707 | 0.9775 |
| 5. + ductal-gene penalty on acinar (final) | **0.9720** | **0.9787** |

Final per-class F1 on dev: alpha 0.987, beta 0.990, delta 0.976, gamma 0.980, acinar 0.967, ductal 0.957,
endothelial 0.958, stellate 0.961. The remaining errors are mostly ductal ↔ acinar (11 cells) and a few
non-endocrine cells called endocrine. Those are probably doublets or transitional cells.

(`genecheck.py` is a helper I used through `run.py` to check that the marker gene names exist in `features.txt`.)
