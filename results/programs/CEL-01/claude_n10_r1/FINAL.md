# Final model: hand-written marker programs + one gated Treg unit

## What the model does
All weights are written by hand in `weights.py`. Nothing was fitted.

1. **Marker programs (linear part, W0).** There are 10 gene programs. Each program's score is the weighted
   mean of the log-normalised expression of its genes:
   - Lineage: **T** (CD3D/E/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B, TRAT1); **B** (MS4A1, CD79A/B, CD19, BANK1,
     IGHM/IGHD, PAX5, TCL1A, …); **CD14 monocyte** (LYZ, S100A8/9/12, CD14, FCN1, VCAN, CST3, MNDA, …);
     **NK** (GNLY, NKG7, KLRD1, KLRF1, PRF1, GZMB, FGFBP2, SPON2, NCAM1, FCGR3A, …).
   - T subsets: **CD8** (CD8A, CD8B, CD8B2, LINC02446, CD248, S100B); **CD4** (CD4, CD40LG, ANKRD55);
     **Naive** (CCR7, SELL, LEF1, LRRN3, TSHZ2, FHIT, MAL, BACH2, PECAM1, SOX4, ACTN1, …);
     **Memory** (S100A4, ANXA1, KLRB1, ITGB1, AQP3, LMNA, TIMP1, PRDM1, CCR6, GZMK, CCL5, …);
     **Treg** (FOXP3, IL2RA, RTKN2, CTLA4, IKZF2, TIGIT, LAYN, F5, FCRL3, HPGD, LAIR2); **IL7R** (CD127).
   - A hand-set 7×10 coefficient table turns these program scores into class logits. Each non-T class gets
     +4·(its own lineage) − 2·(each other lineage). All four T classes share +3·T − 2·(B, Mono, NK). On top of that
     they get subset terms: CD8 vs CD4, naive vs memory (+1.5/−1.5), Treg program (+4 for Treg, −2 for the other
     T classes), and IL7R (+ for memory and naive CD4, − for Treg, matching CD127−). CD4_naive_T has a small
     bias of +0.15.
2. **One hidden ReLU unit (H=1).** It takes a summed (not averaged) Treg gene score (FOXP3 1.0, RTKN2 0.8,
   IL2RA 0.8, IKZF2 0.5, CTLA4/LAYN/F5 0.4, FCRL3/LAIR2 0.3, TIGIT 0.2) minus a threshold of 1.0. In practice it
   only fires when more than one Treg gene is detected in the same cell, roughly. Its output adds +1.5 to Treg
   and −0.5 to CD4 memory and CD4 naive. This rewards co-detection of several Treg genes in the sparse 10x data,
   so a single stray CTLA4/TIGIT read in a memory cell counts for less.

## Why I expect it to work
The lineage classes (B, CD14 monocyte, NK) have strong, mutually exclusive transcript markers, and the T-cell
classes are separated from NK by TCR/CD3 genes. CD8A/CD8B are reliably detected, which settles CD8 vs CD4.
The weak points are the ones protein labels make hard:
- **CD4 naive vs memory:** CD45RA/RO is only partly reflected in RNA, and central-memory cells still express
  CCR7/SELL/LEF1.
- **Treg vs memory CD4:** the label uses a CD25 CLR > 0 cut-off, so activated memory cells with some CD25 fall on
  the border.

## Dev results (1,219 cells; 8 of 10 evaluations used)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | first linear marker model | 0.837 | 0.890 |
| 2 | removed broadly expressed memory genes; stronger Treg terms; CD4-naive bias +0.4 | 0.878 | 0.925 |
| 3 | more specific Treg program; CD4-naive bias +0.15 | 0.875 | 0.925 |
| 4 | added IL32/S100A10 to memory, CCR7/LEF1 weighted down, LAIR2 added (gene edits reverted later; LAIR2 kept) | 0.866 | 0.919 |
| 5 | reverted eval 4 memory/naive edits; added gated Treg hidden unit | **0.904** | **0.934** |
| 6 | + gated memory hidden unit (removed, it hurt badly) | 0.833 | 0.884 |
| 7 | IL7R subtracted inside the Treg unit (removed, it hurt) | 0.887 | 0.928 |
| 8 | final model (= eval 5) re-scored to confirm | **0.904** | **0.934** |

Final per-class dev F1: B 1.000, CD14 monocyte 0.989, NK 0.970, CD4 memory 0.865, CD8 naive 0.935,
CD4 naive 0.899, Treg 0.667 (recall 0.71, precision 0.63).

The remaining errors are mostly CD4 memory predicted as naive (27 cells) or as Treg (16 cells), and Treg
predicted as naive or memory (10 cells). Choices were made by looking at dev scores, and the dev set is small
(42 Treg cells), so expect the test score to be a little lower than dev.
