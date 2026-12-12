The final model is in `weights.py`. Its best development result was **macro-F1 0.9721 and accuracy 0.9856**, on 24,155 cells. This is the model from evaluation 9; its SHA-256 prefix is `e4c3fa2cec69`. Evaluation 10 had slightly higher accuracy but lower macro-F1, so evaluation 9 was restored. The final restored file passed `python3 check.py`, with the same hash as evaluation 9.

`build(features, classes)` returns deterministic NumPy arrays for the specified model: `W0` has shape (14, 32), `b` has shape (14,), and the hidden layer has 50 units. `W0` is zero. The hidden units implement 25 bounded marker ramps across 21 distinct proteins. For a marker value x and hand-selected thresholds l < u, a pair of units computes

`relu((x-l)/(u-l)) - relu((x-u)/(u-l)) = clip((x-l)/(u-l), 0, 1)`.

Each class receives a manually specified bias and weighted sum of these ramps. All thresholds, biases, and coefficients are explicit constants. The code uses feature and class names to construct the arrays, and performs no file access, network access, process execution, randomness, training, or fitting. Revisions were made by hand after reviewing the permitted aggregate development reports; no cell-level data were accessed, and no optimizer, regression, gradient update, or automated parameter search was used.

The rules reflect established immunophenotypes:

- CD34 supports stem and progenitor populations, with CD38 and CD123 distinguishing their three labeled subsets. Strong CD34 requirements and exclusion markers reduce contamination by mature lineages.
- CD19 supports B lineage. CD34 and high CD38 support pro-B cells; brighter CD20, CD22, and CD45 favor mature B cells. A separate CD38 intensity ramp distinguishes pre-B from mature B cells, and a much brighter CD38 ramp supports plasma cells.
- CD3 with CD4 or CD8 identifies T-cell subsets. CD7 with absent CD3 supports NK cells, subdivided by CD16.
- Strong CD123 with HLA-DR supports pDCs; CD123 with low HLA-DR supports basophils. CD14, CD64, CD33, CD11b, and CD11c support monocytes.

Bounded marker contributions prevent a single exceptionally bright shared marker from overwhelming lineage evidence. Multiple supporting and exclusion markers should help the rules transfer between donors, although the exact staining intensities and manual gates can differ. Hidden-test performance was not measured.

All 10 allowed development evaluations were used:

| Evaluation | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| 1 | 0.7989 | 0.9219 |
| 2 | 0.8158 | 0.9101 |
| 3 | 0.9010 | 0.9473 |
| 4 | 0.9137 | 0.9655 |
| 5 | 0.9441 | 0.9676 |
| 6 | 0.9516 | 0.9723 |
| 7 | 0.9552 | 0.9739 |
| 8 | 0.9665 | 0.9814 |
| **9 (retained)** | **0.9721** | **0.9856** |
| 10 | 0.9717 | 0.9868 |

Per-class development results for the retained model, as rounded by the evaluator:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| CD34+CD38lo_HSCs | 1.000 | 0.965 | 0.982 |
| CD34+CD38+CD123-_HSPCs | 0.996 | 0.991 | 0.993 |
| CD34+CD38+CD123+_HSPCs | 0.967 | 0.983 | 0.975 |
| Pro_B_cells | 0.926 | 0.851 | 0.887 |
| Pre_B_cells | 0.875 | 0.977 | 0.923 |
| Mature_B_cells | 0.994 | 0.969 | 0.981 |
| Plasma_B_cells | 0.951 | 0.939 | 0.945 |
| CD4_T_cells | 0.989 | 0.990 | 0.989 |
| CD8_T_cells | 0.989 | 0.984 | 0.986 |
| CD16-_NK_cells | 0.971 | 0.995 | 0.983 |
| CD16+_NK_cells | 0.987 | 0.985 | 0.986 |
| pDCs | 1.000 | 0.986 | 0.993 |
| Monocytes | 0.997 | 0.999 | 0.998 |
| Basophils | 0.990 | 0.984 | 0.987 |

The largest remaining error is 129 pre-B cells classified as mature B cells. Pro-B cells have the lowest per-class F1, with 63 correct predictions, 5 false negatives, and 11 false positives. Complete reports, including every confusion matrix, are preserved in `DEV_RESULTS.md`.
