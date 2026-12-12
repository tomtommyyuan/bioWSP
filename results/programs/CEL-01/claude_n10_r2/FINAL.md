# Hand-written PBMC CITE-seq cell-type classifier

## What the model does
`weights.py` builds a **Bernoulli naive-Bayes-style classifier with hand-specified parameters**. Nothing was trained.

- I wrote a table (`TABLE`) of 122 marker genes. For each gene I give my estimate, from what I know about 10x 3'
  PBMC data, of the fraction of cells in each of the 7 classes where the gene is detected (≥1 UMI). This covers:
  - lineage markers: B (CD79A/B, MS4A1, IGHM/IGHD, TCL1A …), CD14 monocytes (LYZ, S100A8/9, FCN1, VCAN, CD14 …),
    NK (GNLY, NKG7, KLRF1, PRF1, FGFBP2 …) and T cells (CD3D/E/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B …).
  - CD4 vs CD8 markers: CD8A, CD8B, S100B, LINC02446, NELL2, CRTAM vs CD4, CD40LG.
  - naive vs memory markers: CCR7, SELL, LEF1, TCF7, NOSIP, LRRN3, FHIT, MAL, TSHZ2 … vs S100A4, ANXA1, LGALS1,
    KLRB1, AQP3, IL32, ITGB1, VIM, AHNAK, TIMP1, CCL5, GZMK …
  - Treg markers: FOXP3, IL2RA, CTLA4, TIGIT, RTKN2, IKZF2, FCRL3, LAIR2, TNFRSF4/18, BATF, ICOS, CCR4, and low IL7R
    (CD127−).
- The input `x/1.25` is used as a soft "detected" indicator (one UMI gives x ≈ 1.1–1.4). Each class logit is
  `Σ_g (x_g/1.25)·logit(p_cg) + Σ_g log(1−p_cg)`, with p clipped to [0.01, 0.99]. This is the linear layer `W0`, `b`.
- **Mixture components via the hidden layer (H = 2).** Some protein-defined classes mix two RNA states. I wrote a
  second profile for each and take the class score as `max(main, comp) = main + relu(comp − main)`:
  1. `CD8_naive_T` (CD45RA+RO−) also contains cytotoxic CD8 **TEMRA** cells (GNLY, NKG7, GZMH, CCL5 high; CCR7, LEF1
     low). Mixture log-weight −1.3.
  2. `CD4_memory_T` also contains cytotoxic / effector-memory CD4 cells (CCL5, GZMK, NKG7, KLRB1). Mixture log-weight
     −1.0.
- Priors are uniform, which suits macro-F1. The only manual nudge is +0.5 on the CD4_naive_T logit.

## Why I expect it to work
Lineage separation (B, monocyte, NK, T) rests on strong, well-known markers. The naive-Bayes sum pools evidence
across many sparse genes, which makes it robust to scRNA-seq dropout. The hard part is telling apart the T-cell
subsets defined by surface protein (CD4 vs CD8, CD45RA vs RO, CD25/CD127). For that, the model uses the transcriptional
correlates of those protein states. The mixture components cover the known case where a protein gate holds
transcriptionally distinct cells: CD45RA+ effector CD8 cells look NK-like.

## Dev results (eval_dev.py, 6 of 10 runs used)
| run | change | macro-F1 | accuracy |
|---|---|---|---|
| 1 | linear naive-Bayes table | 0.8783 | 0.9114 |
| 2 | + CD8 TEMRA component (fixed 16 CD8→NK errors) | 0.8970 | 0.9196 |
| 3 | + CD4 effector-memory component | 0.9032 | 0.9253 |
| 4 | higher "memory gene" rates in naive cells, +0.5 bias on CD4-naive and Treg | 0.9017 | 0.9278 |
| 5 | Treg bias removed, TEMRA weight −1.0 → −1.3 | **0.9084** | **0.9311** |
| 6 | + naive-Treg component (no gain, removed) | 0.9073 | 0.9311 |

The final `weights.py` is numerically the same as run 5. Its hash differs only because of an added comment and the
unused naive-Treg table. Per-class F1 in run 5: B 1.000, CD14 mono 0.991, NK 0.969, CD4 memory 0.873, CD8 naive 0.891,
CD4 naive 0.875, Treg 0.759.

Main remaining errors: CD4 naive ↔ CD4 memory (~19/17 cells each way), Treg vs other CD4 cells, and a few NK cells
called CD8. The Treg errors are expected, since the label depends on a CD25 protein threshold (CLR > 0) that RNA
reflects only partly. Run 4 and run 5 changed some guessed rates and biases after seeing dev scores. Those changes are
small, but the dev score may be slightly optimistic for the test set.
