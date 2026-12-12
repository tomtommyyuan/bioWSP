# Hand-written breast tissue compartment classifier

The final model is `weights.py`, exposing `build(features, classes)`. It is the
model from dev evaluation 10, which achieved the highest observed macro-F1:
**0.6431**, with **0.7902 accuracy** on 1,020 dev spots. The checker reported
weights.py SHA-256 prefix `be80cd3f4df0`.

## Model and rationale

The model uses manually chosen gene panels, a linear expression score for each
compartment, and 42 ReLU units. `W0` has shape `(3, 18714)` with 84 nonzero
entries; `W1` has shape `(42, 18714)`, `b1` has shape `(42,)`, and `W2` has shape
`(3, 42)`. Biases in the supplied class order are `[0.20, 0.00, 0.05]`.

- **Invasive cancer:** EPCAM and KRT8/18/19 provide the main epithelial signal.
  Claudins, CDH1, MUC1, ELF3, TACSTD2 and KRT7 support epithelial identity.
  Separate basal keratin and luminal breast differentiation panels help cover
  both triple-negative and estrogen-receptor-positive disease.
- **Stroma:** COL1A1/2, COL3A1, DCN and LUM provide the main matrix/fibroblast
  signal. Collagen VI, FBLN1, DPT, C1S, PDGFRA and SFRP2 add fibroblast evidence.
  Smaller panels cover vascular/smooth-muscle tissue and quiescent connective
  tissue, including APOD, CFD, C1R, CXCL12 and SPARCL1.
- **Lymphocytes:** Pan-immune, T-cell and B-cell panels provide complementary
  evidence. The B-cell panel emphasizes MS4A1 and CD79A/B; CD74/HLA-DRA and
  cytotoxic markers provide smaller contributions. LST1/TYROBP/FCER1G and
  C1QA/B/C reduce confusion with macrophage-rich tissue. Immunoglobulin and
  lymphoid-organizing chemokine evidence are each limited by independent
  immune-cell expression.

Forty hidden units cap selected individual gene contributions using
`x - relu(x - ceiling) = min(x, ceiling)`. Most ceilings are 4 log-expression
units; the individual CXCL13 contribution is capped at 3. This limits domination
by highly abundant transcripts while preserving evidence from multiple genes.
The other two hidden units implement:

```
immune = mean(CD52, CD37, PTPRC, CD79A)
Ig = mean(IGKC, IGLC2, JCHAIN)
organizers = mean(CXCL13, CCL19, CCL21)
additional lymphocyte score = 0.40 * min(Ig, immune)
                           + 0.50 * min(organizers, immune)
```

These two terms use `min(a, b) = a - relu(a - b)`. They allow plasma-rich and
organized lymphoid tissue to contribute without letting isolated immunoglobulin
or stromal chemokine expression provide unlimited lymphocyte evidence.

All weights are explicit biological heuristics or equal shares of hand-written
panel strengths. There was no training, regression, optimizer, gradient update,
or fitting on real or synthetic expression profiles. The build function uses
only NumPy and its arguments; it performs no file, network or process access.
The dev summaries were used to compare ten manually designed variants and retain
the best observed variant.

## Final dev result

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| invasive_cancer | 0.853 | 0.899 | 0.875 |
| stroma | 0.580 | 0.541 | 0.560 |
| lymphocytes | 0.594 | 0.423 | 0.494 |

Confusion matrix: rows are true classes, columns are predictions, in the order
`invasive_cancer`, `stroma`, `lymphocytes`.

```
[[667, 73, 42],
 [ 57, 98, 14],
 [ 18, 10, 41]]
```

## All dev evaluations

Exactly **10 of 10** permitted dev evaluations were used. Each row describes the
evaluated variant; comparisons did not always proceed from the preceding row.

| Evaluation | Main design | Macro-F1 | Accuracy | Cancer F1 | Stroma F1 | Lymphocyte F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Broad linear lineage panels | 0.6169 | 0.7873 | 0.868 | 0.562 | 0.420 |
| 2 | Core markers and individual expression caps | 0.6024 | 0.7873 | 0.872 | 0.543 | 0.392 |
| 3 | Antigen presentation and immune-limited Ig support | 0.6167 | 0.7814 | 0.873 | 0.532 | 0.444 |
| 4 | Thresholded lineage/subtype panels and broader stroma | 0.5097 | 0.7833 | 0.874 | 0.479 | 0.176 |
| 5 | Broader stroma and cytotoxic support without lineage thresholds | 0.6311 | 0.7833 | 0.871 | 0.570 | 0.453 |
| 6 | Additional nonlinear epithelial support | 0.6307 | 0.7882 | 0.876 | 0.563 | 0.454 |
| 7 | More B-cell/TLS emphasis | 0.6317 | 0.7814 | 0.870 | 0.576 | 0.449 |
| 8 | Stronger macrophage-specific penalties | 0.6382 | 0.7873 | 0.874 | 0.567 | 0.473 |
| 9 | More stromal weight on DCN/LUM relative to collagens | 0.6201 | 0.7794 | 0.871 | 0.532 | 0.457 |
| 10 | Immune-limited organizing chemokines; less generic HLA support | **0.6431** | **0.7902** | **0.875** | **0.560** | **0.494** |

Per-class recall and precision, each in cancer/stroma/lymphocyte order:

| Evaluation | Recall | Precision |
| ---: | --- | --- |
| 1 | 0.868 / 0.562 / 0.420 | 0.868 / 0.562 / 0.420 |
| 2 | 0.884 / 0.485 / 0.435 | 0.861 / 0.617 / 0.357 |
| 3 | 0.863 / 0.438 / 0.696 | 0.884 / 0.679 / 0.327 |
| 4 | 0.917 / 0.438 / 0.116 | 0.836 / 0.529 / 0.364 |
| 5 | 0.847 / 0.556 / 0.623 | 0.897 / 0.584 / 0.355 |
| 6 | 0.859 / 0.533 / 0.609 | 0.892 / 0.596 / 0.362 |
| 7 | 0.841 / 0.550 / 0.667 | 0.901 / 0.604 / 0.338 |
| 8 | 0.849 / 0.562 / 0.638 | 0.901 / 0.572 / 0.376 |
| 9 | 0.853 / 0.491 / 0.652 | 0.891 / 0.580 / 0.352 |
| 10 | 0.853 / 0.580 / 0.594 | 0.899 / 0.541 / 0.423 |

Confusion matrices for evaluations 1–9, with the same class ordering:

```
1: [[679, 67, 36], [70, 95,  4], [33,  7, 29]]
2: [[691, 45, 46], [79, 82,  8], [33,  6, 30]]
3: [[675, 34, 73], [69, 74, 26], [20,  1, 48]]
4: [[717, 54, 11], [92, 74,  3], [49, 12,  8]]
5: [[662, 60, 60], [57, 94, 18], [19,  7, 43]]
6: [[672, 54, 56], [61, 90, 18], [20,  7, 42]]
7: [[658, 55, 69], [55, 93, 21], [17,  6, 46]]
8: [[664, 63, 55], [56, 95, 18], [17,  8, 44]]
9: [[667, 54, 61], [64, 83, 22], [18,  6, 45]]
```

## Verification and limits

`python3 check.py` passed for the final model. `python3 run.py verify_model.py`
also passed determinism, finite-value, hidden-size, and feature/class permutation
checks. Illustrative luminal, basal, fibroblast, T-cell, B-cell, epithelial plus
ambient-Ig, and macrophage-containing stromal profiles all produced the intended
compartment. These synthetic profiles were diagnostic examples, not training
examples or estimates of real-data accuracy; no weights were revised afterward.

The model should transfer through shared lineage markers and coverage of multiple
breast cancer and stromal phenotypes. Its main limitation is that mixed RNA
profiles do not directly encode the pathologist's morphological compartment:
invasive cancer can contain abundant stroma and immune cells. Stromal and
lymphocyte discrimination remain imperfect. The dev set contains one patient
and was used for model selection, so these scores are not independent estimates
of performance on the three hidden test patients. No hidden test result was seen.
