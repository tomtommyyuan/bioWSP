# Final immune-cell classifier

The final `weights.py` is the model from dev evaluation 6. It achieved **macro-F1 0.8226** and **accuracy 0.8219** on the 3,200-cell dev set. Its SHA-256 prefix is `a90d9c15fbf6`, matching both evaluation 6 and the final successful `python3 check.py` run. The hidden test set was not evaluated.

`build(features, classes)` returns deterministic float32 arrays: `W0` of shape `(8, 32738)`, `b` of shape `(8,)`, and a 64-unit ReLU layer. Feature and class positions are resolved by name. All coefficients and biases are handwritten constants; there is no training, optimizer, regression, randomization, file access, network access, or process creation inside `build`. Revisions were made manually using biological marker knowledge and the permitted aggregate dev feedback.

The scores combine several complementary markers for each lineage:

- B cells: MS4A1, CD79A/B, CD19, CD74, and related markers.
- Monocytes: CD14, LYZ, FCN1, S100A8/A9, and myeloid genes. Broad myeloid markers receive smaller weights to reduce confusion with developing myeloid cells.
- Progenitors: CD34, SPINK2, KIT, GATA2, SOX4, and immature lineage programs, including myeloid, erythroid, and megakaryocytic differentiation. Mature T-cell and other lineage markers provide negative evidence.
- NK cells: GNLY, NKG7, KLRD1, PRF1, and cytotoxic effectors, opposed by T-cell receptor-associated genes.
- T cells share CD3D/E/G and related lineage evidence. CCR7, TCF7, LEF1, and MAL support naive states; CD8A/B and supporting cytotoxic markers distinguish CD8 cells. S100A4, IL7R, AQP3, ANXA1, and related markers support memory CD4 cells. FOXP3, IL2RA, CTLA4, IKZF2, TIGIT, and RTKN2 support Tregs.

The hidden layer caps 64 selected gene contributions at five log-expression units, using `min(x, 5) = x - relu(x - 5)` for the nonnegative input. This preserves moderate expression differences while limiting the influence of exceptionally high counts. Multiple markers provide some resilience to transcript dropout; negative lineage evidence reduces cross-lineage mistakes.

All 10 permitted dev evaluations were used. The table reports the printed scores, rounded to four decimal places.

| Evaluation | Macro-F1 | Accuracy | Main revision |
|---|---:|---:|---|
| 1 | 0.7837 | 0.7928 | Initial marker scores; cap at 3 |
| 2 | 0.7517 | 0.7678 | Stronger progenitor and Treg scores; excessive Treg calls |
| 3 | 0.8179 | 0.8178 | Added progenitor/cycling markers and reduced Treg offset |
| 4 | 0.8160 | 0.8137 | Broader immature lineage and Treg marker programs |
| 5 | 0.8193 | 0.8172 | Increased expression cap to 5 |
| **6 — retained** | **0.8226** | **0.8219** | Reduced broad monocyte weights; revised CD8 and memory/Treg evidence |
| 7 | 0.8222 | 0.8209 | Additional progenitor and Treg activation markers |
| 8 | 0.8183 | 0.8175 | Stronger naive program and alternative memory/Treg balance |
| 9 | 0.8214 | 0.8213 | Added IL-2-response markers and KLF2 contrast |
| 10 | 0.8129 | 0.8122 | Evaluation 6 marker weights with higher CD8 and Treg offsets |

The final model's per-class dev results are:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| B_cell | 0.998 | 0.964 | 0.980 |
| CD14_monocyte | 0.980 | 0.905 | 0.941 |
| CD34_progenitor | 0.863 | 0.977 | 0.916 |
| NK_cell | 0.998 | 0.990 | 0.994 |
| CD4_memory_T | 0.695 | 0.558 | 0.619 |
| CD8_naive_T | 0.823 | 0.943 | 0.879 |
| CD4_naive_T | 0.738 | 0.732 | 0.735 |
| Treg | 0.482 | 0.556 | 0.517 |

Final confusion matrix: rows are true populations, columns are predictions, both in `classes.txt` order.

```text
                    B   Mono  Prog   NK  CD4mem CD8nv CD4nv Treg
B_cell            399      0     0    0       0     0     1    0
CD14_monocyte       3    392     0    2       2     0     0    1
CD34_progenitor    12     41   345    1       0     0     1    0
NK_cell             0      0     0  399       1     0     0    0
CD4_memory_T        0      0     2    0     278     2    16  102
CD8_naive_T         0      0     2    0      17   329    39   13
CD4_naive_T         0      0     4    1      49    13   295   38
Treg                0      0     0    0     151     5    51  193
```

The main remaining limitation is separation of memory CD4 cells, naive CD4 cells, and Tregs in sparse expression profiles. Progenitors called monocytes are another recurring error. These labels describe purification populations, so a biological marker classifier need not reproduce every label. Selection across ten dev evaluations can also make the best dev score optimistic relative to unseen test performance.

Final validation: `python3 check.py` passed, reporting 262 nonzero entries in `W0`, 64 hidden units, and the same model hash as the retained dev evaluation. No dev calls remain.
