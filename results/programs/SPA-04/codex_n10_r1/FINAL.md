The final model is `weights.py`, with `build(features, classes)` returning numpy
arrays for the specified architecture. It achieved **dev macro-F1 0.6467** and
**accuracy 0.7833**. This is the best macro-F1 among the ten manually specified
candidates evaluated. The final source was restored exactly to evaluation 2;
`python3 check.py` confirmed its SHA-256 prefix is `a5c113189eef`.

## Model and biological rationale

The model uses weighted averages of named gene panels. All marker weights,
coefficients, biases, and thresholds are hand-written constants. Panel weights
are normalized over the genes available in `features`. There is no training,
parameter fitting, randomness, file access, network access, or process creation
inside `build()`.

The three scores are:

```text
cancer = 0.20 + 1.30 epithelial + 0.25 max(luminal, basal)
stroma = 0.05 + 1.45 matrix + 0.10 activated_stroma + 0.10 vascular
lymphocytes = 0.05 + 1.10 pan_lymphoid + 1.20 max(T_cells, B_cells)
              + 0.15 lymphoid_support + 0.15 max(plasma - 1.0, 0)
```

Each panel operates directly on the supplied log-normalized expression values.
The largest score determines the class. The exact genes and their relative
weights are in `weights.py`.

- **Cancer:** EPCAM, KRT8/18/19, epithelial junction genes, MUC1, ELF3, MAL2,
  and AGR2 provide the main epithelial signal. A supplementary maximum of
  luminal markers (including TFF1/3, SCGB2A1/2, ESR1, and FOXA1) and basal
  keratins supports both luminal and basal breast cancers. The small cancer
  bias reflects the task's common cancer class and its inclusion of mixed spots.
- **Stroma:** COL1A1/2, COL3A1, DCN, LUM, and related extracellular-matrix
  genes provide the main connective-tissue signal. Activated fibroblast and
  vascular panels make smaller contributions because these cells also occur
  within invasive-cancer regions.
- **Lymphocytes:** Broad lymphoid markers combine with the stronger of a
  T-cell program (CD3 genes, TRAC/TRBC, CD2, and related genes) and a B-cell
  program (MS4A1, CD79A/B, and related genes). This accommodates aggregates
  with different T/B proportions. Antigen-presentation and TLS-associated
  markers have small weights, since they are not restricted to lymphocytes.
  A thresholded plasma-cell panel supplies a modest additional contribution.

Three ReLU units implement these alternatives and the plasma-cell threshold,
using `max(a,b) = a + relu(b-a)`. The final shapes are `W0=(3,18714)`, `b=(3,)`,
`W1=(3,18714)`, `b1=(3,)`, and `W2=(3,3)`. `W0` has 70 nonzero entries and
`W1` has 38. Feature and class indices are resolved by name.

These programs should generalize better across patients than a dependency on
one subtype-specific marker. They remain imperfect proxies for histological
annotations: a mixed spot can contain substantial fibroblast or immune RNA
while still being annotated invasive cancer. Normal glands and DCIS were
excluded by the task; this model is not intended to distinguish those from
invasive carcinoma.

## Development evaluations

Exactly **10 of 10** permitted scoring calls were used. Only aggregate evaluator
outputs were available; no real expression profiles or spot-level predictions
were read. Variants were written manually and the final choice was based on
the reported macro-F1. No automated parameter search or fitting was used.

| Call | Hand-written candidate | Macro-F1 | Accuracy |
| --- | --- | ---: | ---: |
| 1 | Initial broad marker programs | 0.5678 | 0.7833 |
| **2** | **Stronger matrix and lymphoid scores; final model** | **0.6467** | **0.7833** |
| 3 | Added a thresholded epithelial-expression bonus | 0.6381 | 0.7716 |
| 4 | Broader epithelial markers, stronger secretory panel, myeloid penalty | 0.6446 | 0.7814 |
| 5 | More quiescent-stromal markers and B/plasma-cell weighting | 0.6221 | 0.7784 |
| 6 | Larger matrix and lymphoid coefficients using the original panels | 0.6171 | 0.7441 |
| 7 | More specific T/B panels, TLS organizers, and proliferation support | 0.6348 | 0.7794 |
| 8 | Compact epithelial and extracellular-matrix panels | 0.6420 | 0.7833 |
| 9 | Original broad panels with stronger lymphoid scores and myeloid penalty | 0.6424 | 0.7814 |
| 10 | Capped individual epithelial contributions at expression 2.0 | 0.6408 | 0.7863 |

The selected model's reported per-class metrics are:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| invasive_cancer | 0.827 | 0.907 | 0.866 |
| stroma | 0.651 | 0.547 | 0.595 |
| lymphocytes | 0.609 | 0.396 | 0.480 |

Its confusion matrix has true classes as rows and predictions as columns:

| True class | invasive_cancer | stroma | lymphocytes |
| --- | ---: | ---: | ---: |
| invasive_cancer | 647 | 82 | 53 |
| stroma | 48 | 110 | 11 |
| lymphocytes | 18 | 9 | 42 |

For completeness, the confusion matrices from every scoring call are below.
Rows and columns always follow `[invasive_cancer, stroma, lymphocytes]`.
These counts also preserve the information needed to recompute each trial's
per-class recall, precision, and F1 without the evaluator's rounding.

```text
 1: [[703, 49, 30], [90,  76,  3], [43,  6, 20]]
 2: [[647, 82, 53], [48, 110, 11], [18,  9, 42]]
 3: [[627, 95, 60], [39, 118, 12], [14, 13, 42]]
 4: [[650, 84, 48], [56, 107,  6], [21,  8, 40]]
 5: [[662, 75, 45], [64,  96,  9], [23, 10, 36]]
 6: [[593,109, 80], [29, 120, 20], [11, 12, 46]]
 7: [[649, 79, 54], [47, 103, 19], [16, 10, 43]]
 8: [[649, 77, 56], [48, 109, 12], [19,  9, 41]]
 9: [[647, 82, 53], [48, 108, 13], [18,  9, 42]]
10: [[659, 73, 50], [56, 104,  9], [22,  8, 39]]
```

This dev set contains only one patient. Its scores support model selection
within the allowed budget, but do not establish performance on the three
hidden-test patients. Lymphocyte precision is the largest remaining weakness.

## Validation

- `python3 check.py`: passed on the restored final model; shape, value,
  sandbox-construction, and evaluator-provided random synthetic checks passed.
- `python3 run.py verify_model.py`: passed nine fixed, hand-constructed profiles
  covering luminal and basal epithelium, fibrous stroma, T/B aggregates, cancer
  with stromal/lymphoid/myeloid signals, and stroma with antigen presentation.
  Determinism and invariance to feature/class reordering also passed.

The fixed profiles are sanity checks, not estimates of biological accuracy,
and no parameters were fitted or changed using them.
