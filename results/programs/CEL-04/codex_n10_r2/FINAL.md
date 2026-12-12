# Hand-written immune-cell classifier

The final model is `weights.py`, exposing `build(features, classes)`. It returns
NumPy arrays for the specified eight-class model: `W0` (8, 32738), `b` (8,),
`W1` (2, 32738), `b1` (2,), and `W2` (8, 2). There are 294 nonzero direct
weights and 10 nonzero input weights in the hidden layer.

Every coefficient was written manually. There was no training, optimization,
regression, or access to individual expression profiles. Development used only
the ten permitted aggregate dev reports. The build function is deterministic,
uses feature and class names for alignment, and performs no file, network, or
process operations.

## Biological rationale

The model combines several markers per population to tolerate missing transcripts:

| Population | Main evidence |
| --- | --- |
| B cell | MS4A1, CD79A, CD79B, CD19, and other B-lineage markers |
| CD14 monocyte | CD14, LYZ, FCN1, S100A8/S100A9, and myeloid accessory genes |
| CD34 progenitor | CD34, SPINK2, GATA2, PRSS57, early hematopoietic regulators, and lineage-primed precursor markers |
| NK cell | GNLY, NKG7, PRF1, KLRD1, and other NK/cytotoxic markers, with a penalty for T-cell receptor machinery |
| CD4 memory T | Shared T-cell evidence plus S100A4, IL7R, AQP3, GPR183, and related memory markers |
| CD8 naive T | Shared T-cell and naive-state evidence, with strong CD8A/CD8B contributions |
| CD4 naive T | Shared T-cell evidence, CCR7/TCF7/LEF1/SELL and related naive markers, plus CD4 evidence |
| Treg | FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, and additional regulatory/activation markers |

Negative coefficients reduce conflicting lineage calls. Small manual offsets
allow classification when discriminating transcripts drop out. Multiple markers
are used because a missing transcript is weak evidence of biological absence.

Two ReLU units add conditional evidence: a developmental/proliferation module
supports progenitors only above a threshold, and elevated IL32 contributes to
the Treg score through `3 * relu(x[IL32] - 3)`. Neither unit was trained.

Some familiar immunoglobulin and T-cell receptor constant-region symbols are
absent from the supplied features, so the model uses available accessory
markers. Gene-level expression also does not directly resolve the CD45RA/RO
splice-isoform distinction used during purification.

## Development results

All ten successful dev evaluations used 3,200 cells, 400 per class. No further
dev evaluations were run. Trial 10 is the final model; its reported SHA-256
prefix is `98feff7c2ae0`.

| Trial | Macro-F1 | Accuracy | Main manual change |
| ---: | ---: | ---: | --- |
| 1 | 0.7057 | 0.7381 | Initial linear marker scores |
| 2 | 0.7530 | 0.7794 | CD4-naive/Treg offsets and stronger progenitor evidence |
| 3 | 0.8122 | 0.8156 | More specific regulatory and early precursor evidence |
| 4 | 0.8073 | 0.8037 | Proliferation threshold and altered T-cell balance |
| 5 | 0.8056 | 0.8147 | Expanded regulatory signaling markers |
| 6 | 0.8197 | 0.8200 | Revised T-cell offsets and progenitor evidence |
| 7 | 0.8215 | 0.8231 | Elevated-IL32 threshold and stronger memory markers |
| 8 | 0.8226 | 0.8241 | Stronger IL32 response and regulatory markers |
| 9 | 0.7739 | 0.7819 | Alternative naive-CD4 markers and penalties; rejected |
| **10** | **0.8227** | **0.8234** | Restored naive score; strengthened specific Treg evidence |

Per-class F1 values reported for every trial:

| Trial | B | Monocyte | Progenitor | NK | CD4 memory | CD8 naive | CD4 naive | Treg |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.946 | 0.921 | 0.860 | 0.993 | 0.625 | 0.675 | 0.240 | 0.387 |
| 2 | 0.974 | 0.927 | 0.899 | 0.998 | 0.115 | 0.841 | 0.727 | 0.544 |
| 3 | 0.972 | 0.928 | 0.899 | 0.995 | 0.584 | 0.877 | 0.735 | 0.508 |
| 4 | 0.972 | 0.931 | 0.896 | 0.995 | 0.547 | 0.878 | 0.717 | 0.523 |
| 5 | 0.972 | 0.931 | 0.903 | 0.994 | 0.653 | 0.848 | 0.715 | 0.429 |
| 6 | 0.973 | 0.932 | 0.905 | 0.995 | 0.580 | 0.880 | 0.763 | 0.529 |
| 7 | 0.973 | 0.932 | 0.905 | 0.995 | 0.620 | 0.880 | 0.750 | 0.518 |
| 8 | 0.973 | 0.932 | 0.905 | 0.995 | 0.624 | 0.877 | 0.740 | 0.535 |
| 9 | 0.971 | 0.932 | 0.901 | 0.995 | 0.595 | 0.739 | 0.507 | 0.550 |
| 10 | 0.973 | 0.932 | 0.905 | 0.995 | 0.604 | 0.877 | 0.746 | 0.550 |

Final per-class metrics:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_cell | 1.000 | 0.948 | 0.973 |
| CD14_monocyte | 0.978 | 0.891 | 0.932 |
| CD34_progenitor | 0.843 | 0.977 | 0.905 |
| NK_cell | 1.000 | 0.990 | 0.995 |
| CD4_memory_T | 0.613 | 0.596 | 0.604 |
| CD8_naive_T | 0.802 | 0.967 | 0.877 |
| CD4_naive_T | 0.840 | 0.671 | 0.746 |
| Treg | 0.512 | 0.592 | 0.550 |

Final confusion matrix: rows are true classes, columns are predictions, both
in the supplied class order.

```text
                      B  Mono  Prog   NK  CD4mem CD8nv CD4nv Treg
B_cell              400     0     0     0     0     0     0     0
CD14_monocyte         5   391     0     2     0     0     0     2
CD34_progenitor      13    48   337     1     0     0     1     0
NK_cell               0     0     0   400     0     0     0     0
CD4_memory_T          0     0     2     0   245     1    30   122
CD8_naive_T           4     0     1     0    10   321    61     3
CD4_naive_T           0     0     4     1    36     9   336    14
Treg                  0     0     1     0   120     1    73   205
```

The final model correctly classified 2,635 of 3,200 dev cells. Its largest
remaining limitation is separating memory CD4 cells and Tregs, followed by
identifying Tregs and CD8 cells that resemble naive CD4 cells. The 0.0001
macro-F1 difference from trial 8 is too small to establish a meaningful
generalization advantage. These are development results; the hidden test set
was not evaluated.

## Validation

`python3 check.py` passed for the final model. The additional permitted command
`python3 run.py audit_model.py` verified finite arrays, deterministic repeated
construction, correct alignment after reversing both feature and class order,
and correct predictions on eight idealized marker profiles. The synthetic
profiles were used only for verification, never for fitting or weight updates,
and are not an estimate of real-cell accuracy.
