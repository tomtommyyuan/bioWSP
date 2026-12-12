# Final model: hand-set marker-gene hypomethylation detectors

## What the model does
- **Biology it relies on.** A gene expressed in only one cell type, with a CpG-poor promoter, is usually
  methylated everywhere except in the cells that express it. Promoters that are CpG islands (many CpGs, low
  median) stay unmethylated in nearly every cell, so I mostly left them out. X-linked genes (e.g. ELK1) were
  also left out, because their values mainly reflect sex.
- **Hidden layer: 64 units, one per marker gene.** Each unit computes the gene's
  `drop = (median - x) / max(median - 1st pct, 0.2)` from the label-free table in TASK.md, then outputs
  `relu(drop - 0.4)`. So a unit fires once the promoter is about 40% of the way from the typical value
  down to the lowest training values.
- **Output layer.** `W2` adds each unit to the logit of its lineage with a weight I set by hand: 1–2 for
  well-known markers, 0.3–0.8 for less certain ones. `W0` is zero.
- **Fallback.** Epithelium gets a bias of 0.1, so a sample with no marker firing is called epithelial. It
  is the largest and most varied class, and some of its cell types (e.g. thyroid) have no marker in the panel.
- **Markers by lineage:**
  - **Epithelial (26 units):** acinar CELA3A/CELA2B/AMY2A; hepatocyte CCL16/CYP8B1/ANGPTL6/MBL2; gut
    AQP8/MS4A12/RBP2/MEP1B; lung SFTPA1/SFTPA2/SFTPC; ciliated CROCC2; urothelium UPK1A/UPK3B; kidney
    CLTRN/FXYD4/SLC22A6; stomach GKN1/ATP4B; keratinocyte LIPN/KPRP; prostate ACP3/KLK3.
  - **Endothelial:** FABP4, MMRN1, SELE, CD300LG.
  - **Lymphoid:** TRAF1, MS4A1, FCRL1, NCR1, VPREB3.
  - **Myeloid:** FPR2, LILRA5, CD177, DEFA1B, TREM2, PLD4, plus erythroid GYPB and SLC4A1.
  - **Mesenchymal:** KCNMB1, CCL11, VEGFD, IBSP, ADRB3, LRRC15, plus FABP4 at low weight (adipocytes).
  - **Neural:** OPALIN, MOG, S100B, GRIP1, PCDH15, ST18. ST18 has low weight because islets also express it.
  - **Endocrine:** SLC30A8, INS, PYY, GHRL.
  - **Striated muscle:** MYBPC3, TECRL, MYH2, MYL1. TNNT2 was dropped because smooth muscle also expresses it.

## Why I expect it to work
- Each unit is a one-gene test for a single cell type.
- Each lineage's logit adds up the evidence from its own cell types, so one marker that fires strongly is
  enough to make the call.
- Using the 1st percentile as the scale makes the threshold mean roughly the same thing for every promoter.

## How I got here (9 of the 10 dev runs used)
| # | model | dev macro F1 | accuracy |
|---|---|---|---|
| 1 | one unit per cell type, averaging its markers' drops, threshold 0.25 | 0.438 | 0.509 |
| 2 | same, threshold 0.5 | 0.421 | 0.453 |
| 3–4 | probes: epithelial / neural units switched off | 0.463, 0.361 | – |
| 5 | probe: one or a few single genes per lineage | 0.553 | 0.604 |
| 6 | one unit per gene (53 genes) | 0.726 | 0.717 |
| 7 | removed TNNT2, down-weighted ST18 and FABP4, more weight on endocrine/mesenchymal, fallback 0.1 | 0.814 | 0.774 |
| 8 | added 10 epithelial markers and GHRL, removed MYOG | 0.824 | 0.792 |
| 9 (final) | removed AGER (RAGE is also expressed on leukocytes), added erythroid GYPB and SLC4A1 | **0.844** | **0.811** |

Final dev recall: epithelial 0.76, endothelial 1.00, lymphoid 1.00, myeloid 1.00, mesenchymal 0.50,
neural 1.00, endocrine 0.62, striated muscle 1.00.

## Caveats
- The probes showed that averaging many markers dilutes the few that really lose methylation, so I
  switched to one unit per gene.
- Every change after run 5 was chosen from biology, but I kept changes that helped on dev. The dev score
  is therefore somewhat optimistic for the test set, especially for the small classes (2–6 dev samples).
- The weakest classes are mesenchymal, where the panel has few clean fibroblast or smooth-muscle markers,
  and endocrine, where enteroendocrine cells probably resemble the gut epithelium they came from.
