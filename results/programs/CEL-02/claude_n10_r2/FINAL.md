# Final model: hand-written marker-gene linear classifier

`weights.py` builds a **linear** model (`logits = W0 @ x + b`, no hidden layer) with 578 nonzero weights.
I chose every weight by hand from immunology knowledge, and nothing was fitted.

## Structure
- **Lineage modules.** Each lineage gets its own positive markers, plus negative weights on the markers of the
  other lineages:
  - B cells: MS4A1, CD79A/B, CD19, BANK1, PAX5, IGHD, ...
  - CD14 monocytes: CD14, FCN1, VCAN, LYZ, S100A8/9/12, MNDA, CSF3R, ...
  - NK cells: KLRF1, NKG7, GNLY, PRF1, SH2D1B, NCAM1, ... NK is penalised for CD3/TRAC/CD5/CD28, CD8B,
    LEF1 and CCR7.
  - T cells: CD3D/E/G, TRAC, CD5, CD6, CD28, BCL11B, ... This T module is shared by all 4 T classes, which are
    also penalised for NK, myeloid and B markers.
- **T subtype modules**, added on top of the shared T module:
  - CD4 vs CD8: CD4, CD40LG vs CD8A, CD8B (plus LINC02446, S100B, CD248, ...).
  - Naive (CD4 naive and CD8 naive): CCR7, SELL, LEF1, LRRN3, NOSIP, FHIT, BACH2, SATB1, ...
  - CD4 memory: S100A4, ANXA1, ITGB1, AQP3, KLRB1, IL32, FAS, CCL5, GZMK, ...
  - Ribosomal-protein genes: a small weight (0.02) on each of 73 cytosolic RP genes for the naive classes,
    because naive T cells carry a higher ribosomal transcript load. A bias offset cancels the baseline.
  - Treg: FOXP3, RTKN2, IL2RA, CTLA4, IKZF2, LAIR2, MAGEH1, TIGIT, ..., with a strong negative weight on
    IL7R (Tregs are CD127-). Treg also gets the memory module (×0.9), except the effector/CD127 genes
    (CCL5, GZMK, KLRB1, IL7R, ...). So Treg vs CD4 memory is decided only by Treg-specific evidence.
- **Biases.** Hand-set thresholds, e.g. Treg -1.2, so that one stray count is not enough to call a Treg.

## Why I expect it to work
- The lineage classes (B, monocyte, NK vs T) differ in many highly expressed, specific genes, so summing many
  markers makes them robust to dropout.
- Within CD4 T cells the labels come from CD45RA/RO and CD25/CD127 protein. The RNA differences there are
  graded rather than on/off, so these three classes are the main source of error.

## Dev results (852 cells, 8 of 10 evaluations used)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | first marker model | 0.788 | 0.863 |
| 2 | more Treg/memory genes, CD8 bias -0.6 | 0.786 | 0.845 |
| 3 | + ribosomal naive term, CD8 bias restored, NELL2 removed | 0.800 | 0.851 |
| 4 | RP baseline 3.0, Treg bias -0.6 | 0.801 | 0.856 |
| 5 | more Treg genes, IL7R penalty, RP baseline 2.8 | 0.808 | 0.860 |
| 6 | Treg gets the full non-effector memory module | 0.823 | 0.871 |
| 7 | Treg bias -0.9, RP baseline 2.45 | 0.824 | 0.874 |
| 8 (final) | Treg bias -1.2 | **0.830** | **0.877** |

Final per-class F1 on dev:

| class | F1 |
|---|---|
| B cell | 0.984 |
| CD14 monocyte | 0.975 |
| NK cell | 0.905 |
| CD4 memory T | 0.820 |
| CD8 naive T | 0.789 |
| CD4 naive T | 0.809 |
| Treg | 0.524 (recall 0.44, precision 0.65) |

The main remaining errors:
- CD4 naive ↔ CD4 memory: 30 and 20 cells.
- Tregs called CD4 memory: 12 of 25.
- CD8 naive called CD4 memory or NK: 6 and 3 cells.

The final biases (RP baseline, Treg bias) were set by hand while looking at these dev results, so the test score
may come out a bit below the dev score.

`probe.py` is a helper I used through `run.py`. It checks that every marker gene exists in `features.txt` and runs
the model on hand-made synthetic cells. It does not fit anything.
