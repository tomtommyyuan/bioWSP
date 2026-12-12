# Final hand-written classifier

The final model is `weights.py`, evaluation 10, with reported SHA-256 prefix
`cb72aadad38c`. Its development macro-F1 is **0.9846** and accuracy is
**0.9934** on 24,155 cells. This was the best of the ten permitted evaluations.
The final `python3 check.py` passed for this exact source.

## Model and biological rationale

`build(features, classes)` returns deterministic NumPy arrays for the specified
architecture. `W0` is zero. The hidden layer has 50 units representing 25 graded
marker gates. Each gate uses two ReLUs to implement

```
gate(x; low, high) = relu((x - low)/(high - low))
                  - relu((x - high)/(high - low))
```

This equals a ramp clipped to [0, 1]. All thresholds are in the supplied
asinh(signal/5) coordinates. A class logit is a hand-written intercept plus
weighted gates. Several markers have separate gates for dim positivity and
bright expression. Bounded gates prevent an exceptionally bright, incidental
marker from dominating all other lineage evidence. Feature and class indices
are resolved by name.

The rules encode these immunophenotypes:

- **Stem and progenitor populations:** CD34 positivity, absence of mature
  lineage markers, and sequential separation by CD38 and CD123. The HSC score
  also suppresses mature myeloid-marker expression.
- **B-cell stages:** CD19 and CD22 provide lineage evidence. CD34 supports pro-B
  cells, bright CD38 supports early B cells, and CD20 plus stronger CD22 support
  mature B cells. CD3, CD7, CD14, and CD64 oppose B-cell assignments.
- **Plasma cells:** very bright CD38, with penalties for HLA-DR, CD45RA, CD20,
  CD34, and T/NK/myeloid markers. This separates plasma cells from CD38-positive
  precursors and activated lymphocytes.
- **T cells:** CD3 with CD4 or CD8, supported by CD7. The final model uses
  bounded coreceptor gates; an attempted raw-intensity tie-break was discarded
  after worsening the development results.
- **NK cells:** CD7 with low CD3 and B/myeloid-marker expression, split by CD16.
  CD8 provides additional support because some NK cells express it. CD56 is
  not part of the supplied panel.
- **pDCs:** CD123, HLA-DR, and CD4, with penalties for progenitor and mature
  myeloid markers.
- **Monocytes:** CD14, CD64, CD33, CD11b, and CD11c.
- **Basophils:** CD123 with low HLA-DR, supported by CD33/CD11b and opposed by
  CD14, CD64, and CD11c.

These combinations should transfer better than dependence on any one marker,
because they reflect lineage and maturation distinctions used in manual gating.
All parameters were written manually. Revisions used biological reasoning and
the permitted aggregate development reports; no individual real-cell vectors
were accessed, and no optimizer, regression, gradient step, or automatic
parameter search was used. `build()` performs no file, network, or process I/O.

## Development evaluation history

All ten calls completed successfully. Scores below are rounded as printed by
the evaluator.

| Evaluation | Source hash prefix | Macro-F1 | Accuracy | Main revision |
| --- | --- | ---: | ---: | --- |
| 1 | 7094713212f5 | 0.7436 | 0.9140 | Initial lineage and maturation gates |
| 2 | e9651bef2241 | 0.8465 | 0.9568 | Dim CD19, progenitor gates, HLA-DR discrimination |
| 3 | 44a043fa6c24 | 0.9456 | 0.9819 | B-cell maturation and plasma-cell rules |
| 4 | 19a6b21e4978 | 0.9413 | 0.9679 | CD45RA and stricter pro-B/pDC evidence |
| 5 | c68757efac80 | 0.9724 | 0.9888 | Revised CD38 gates and B-stage score balance |
| 6 | 9b8a04bf1938 | 0.9761 | 0.9910 | Stronger early-B CD38 evidence and lineage exclusions |
| 7 | 8aac8324127d | 0.9724 | 0.9826 | HSC/NK refinements; unsuccessful T-cell intensity tie-break |
| 8 | 0e4591741314 | 0.9779 | 0.9925 | Removed intensity tie-break; required clearer B-lineage evidence |
| 9 | 24ba7ef12f8d | 0.9816 | 0.9931 | Improved pro-B, plasma, pDC, and basophil specificity |
| 10 | cb72aadad38c | **0.9846** | **0.9934** | Pro-B CD20 exclusion and stronger plasma/pDC lineage exclusions |

## Final per-class development results

| Index | Class | Recall | Precision | F1 |
| ---: | --- | ---: | ---: | ---: |
| 0 | CD34+CD38lo_HSCs | 1.000 | 0.991 | 0.996 |
| 1 | CD34+CD38+CD123-_HSPCs | 0.999 | 0.993 | 0.996 |
| 2 | CD34+CD38+CD123+_HSPCs | 0.967 | 0.983 | 0.975 |
| 3 | Pro_B_cells | 0.926 | 0.955 | 0.940 |
| 4 | Pre_B_cells | 0.963 | 0.985 | 0.974 |
| 5 | Mature_B_cells | 0.997 | 0.991 | 0.994 |
| 6 | Plasma_B_cells | 0.975 | 0.975 | 0.975 |
| 7 | CD4_T_cells | 0.998 | 0.992 | 0.995 |
| 8 | CD8_T_cells | 0.994 | 0.997 | 0.995 |
| 9 | CD16-_NK_cells | 0.979 | 0.993 | 0.986 |
| 10 | CD16+_NK_cells | 0.983 | 0.986 | 0.985 |
| 11 | pDCs | 0.995 | 0.969 | 0.982 |
| 12 | Monocytes | 0.995 | 0.999 | 0.997 |
| 13 | Basophils | 0.990 | 0.997 | 0.994 |

Final confusion matrix: rows are true classes, columns are predicted classes,
in the index order above.

```
       0   1  2  3    4    5  6    7    8   9  10  11   12  13
 0   222   0  0  0    0    0  0    0    0   0   0   0    0   0
 1     0 688  1  0    0    0  0    0    0   0   0   0    0   0
 2     0   1 59  0    0    0  0    0    0   0   0   1    0   0
 3     0   0  0 63    5    0  0    0    0   0   0   0    0   0
 4     0   0  0  1 1076   38  2    0    0   0   0   0    0   0
 5     0   0  0  2    5 4095  0    0    0   0   0   0    5   0
 6     0   0  0  0    2    0 79    0    0   0   0   0    0   0
 7     0   0  0  0    0    0  0 6033   11   0   0   0    0   0
 8     0   0  0  0    0    0  0   26 4376   0   0   0    0   0
 9     0   0  0  0    0    0  0    6    4 849   8   0    0   0
10     1   0  0  0    1    0  0    3    0   5 583   0    0   0
11     0   0  0  0    1    0  0    0    0   0   0 218    0   0
12     1   4  0  0    2    0  0   15    0   1   0   3 5343   1
13     0   0  0  0    0    0  0    0    0   0   0   3    0 312
```

The remaining errors are concentrated in neighboring B-cell stages and the
CD4/CD8 distinction. Pro-B cells have the lowest class F1. These are development
results from one donor, with manual choices informed by that donor's aggregate
scores; they do not establish the hidden test donor's performance. Fixed
intensity thresholds may be sensitive to donor-specific staining differences.
