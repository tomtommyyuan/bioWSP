# Hand-written PBMC classifier — final model

Final `weights.py` sha256 prefix `3e0a6bd8cfb1` (identical to dev evaluation 6).

## What the model does
No training: every weight comes from marker-gene knowledge. Each "set score" is a weighted
mean of log-normalised expression over a curated gene list (weights hand-chosen, normalised to sum 1).

**Lineage (linear part, W0):**
- B: CD79A/B, MS4A1, CD19, BANK1, CD22, PAX5, VPREB3, FCRLA, BLK, IGHM, IGHD, TNFRSF13C, ...
- CD14 monocyte: CD14, LYZ, S100A8/9/12, FCN1, VCAN, CSF3R, MNDA, CD68, CST3, ...
- NK: GNLY, NKG7, KLRD1, KLRF1, NCAM1, PRF1, GZMB, SH2D1B, SPON2, ... plus an NK-specific set
  (KLRF1, SH2D1B, NCAM1, FCER1G, TYROBP). There is a penalty for T-only genes (CD3D/G, TRAC, CD5, CD6, CD28...).

**T cells (hidden layer, H = 4, one ReLU unit per T class):**
`h_c = relu(T-gate + subtype_c + bias_c)`. The T-gate is
+TCR/CD3 genes − NK-specific genes − B/myeloid genes. Its job is to stop myeloid, NK and B
expression of "memory" genes (S100A4, ANXA1, LGALS1...) or "naive" genes (CCR7, SELL, BACH2...)
from leaking into the T-class logits. Subtype terms:
- CD4 memory: +memory set (S100A4, ITGB1, AQP3, ANXA1, IL32, KLRB1, GZMK, CCL5, TIMP1, LGALS1, ...)
  − naive set (CCR7, LEF1, SELL, TCF7, NOSIP, LRRN3, FHIT, PIK3IP1, TSHZ2, CHI3L2, ...) − CD8 − Treg − cytotoxic.
- CD4 naive: the reverse naive/memory contrast, − CD8 − Treg − cytotoxic.
- CD8 "naive": CD8A, CD8B, LINC02446, ... with no naive/memory term. The protein definition
  (CD8+ CD45RA+ CD45RO−) also captures CD8 TEMRA effectors, so the class gets a small *plus* for
  the cytotoxic set (GZMH, FGFBP2, GNLY, ...).
- Treg: a strong Treg set (FOXP3, RTKN2, IL2RA, CTLA4, IKZF2, LAIR2, FCRL3, TIGIT, AC133644.2,
  TNFRSF1B, TBC1D4, ...) minus IL7R (CD127−), with half the memory/naive contrast because most
  Tregs are memory-phenotype.

## Why I expect it to work
B cells, monocytes and NK cells have strong, well-detected markers, and their lineage scores are far apart.
Inside T cells, the CD8 vs CD4 split rests on CD8A/CD8B, and Treg rests on FOXP3/RTKN2/IL2RA. Naive vs
memory CD4 is the hardest split: the RNA difference between the protein-defined naive and memory
populations is gradual (TCM cells still express CCR7, SELL and LEF1), and that split is where most
of the remaining errors are. Treg is also limited because FOXP3 and RTKN2 are often not detected.

## Dev results (852 cells; 7 of 10 evaluations used)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | first gated model | 0.773 | 0.837 |
| 2 | NK-specific penalty in T gate; CD8 class without naive/memory terms | 0.799 | 0.857 |
| 3 | Treg set focused, cytotoxic set, more naive/memory genes | 0.794 | 0.852 |
| 4 | Treg gets half memory contrast; +VIM, S100A6 (hurt naive) | 0.799 | 0.839 |
| 5 | removed VIM/S100A6; more Treg genes | 0.822 | 0.859 |
| **6** | **+CCL5/GZMA/GZMK (memory), stronger CCR7/LEF1 → FINAL** | **0.829** | **0.864** |
| 7 | looser CD8/Treg biases (worse, reverted) | 0.817 | 0.858 |

Final (eval 6) per-class F1: B 0.977, CD14 mono 0.977, NK 0.925, CD4 memory 0.779,
CD8 naive 0.822, CD4 naive 0.789, Treg 0.533.
Main remaining confusions: CD4 naive ↔ CD4 memory (32 / 34 cells), Treg → CD4 memory (10 of 25),
and NK → monocyte (5).

`sim.py` is a sanity-check script. It runs the model on synthetic cells drawn from my own guessed
expression profiles and was used only to check scales. Nothing was fitted.
