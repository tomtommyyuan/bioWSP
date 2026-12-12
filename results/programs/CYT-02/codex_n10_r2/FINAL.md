# Final handwritten classifier

The submitted `weights.py` is the exact model from development evaluation 9
(SHA-256 prefix `5c134d02b646`). It achieved **macro-F1 0.8287** and
**accuracy 0.8985** on the 16,350-cell development set. Evaluation 10 was worse,
so evaluation 9 was restored. All 10 permitted development evaluations were used.
The hidden test set was not evaluated.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays for the requested
architecture: `W0` (23, 13), `b` (23,), `W1` (44, 13), `b1` (44,), and
`W2` (23, 44). Marker and class names determine the array indices. The function
does not access files, networks, processes, or random generators.

The model implements soft gates. Each class receives a negative penalty for
marker levels outside its manually specified intervals. For example, a lower
bound contributes `-weight * relu(threshold - x)`, while an upper bound contributes
`-weight * relu(x - threshold)`. The identity
`relu(t - x) = relu(x - t) - x + t` lets both use the same hidden unit. Forty-three
hidden units implement individual marker thresholds; one implements a weak
combined CD38/CD90/CD45/CD33 signal for the erythroid/megakaryocyte distinction.
The largest logit selects the population with the smallest total penalty.

The starting rules used familiar immunophenotypes:

- CD3 and CD4/CD8 identify T cells; CD45RA separates naive and mature subsets.
- CD19 identifies B-lineage cells. CD34, CD20, and graded CD38 distinguish early
  precursors, immature cells, mature subsets, and very bright CD38 plasma cells.
- CD34, CD38, CD90, CD45RA, and CD123 distinguish progenitor populations.
- CD33 and CD11b distinguish myeloid cells and monocyte maturation stages.
- CD123 with CD4 and CD45RA supports plasmacytoid dendritic cells.
- NK cells favor CD45/CD45RA positivity with weak competing lineage markers.
- Weak leukocyte and lineage-marker signals support erythroid/megakaryocyte calls.

All thresholds, penalties, and revisions were hand specified. There was no
optimizer, regression, gradient update, synthetic-data fitting, or access to
individual real cells. Revisions used the permitted aggregate development
scores and confusion matrices. Soft penalties allow noisy or incomplete marker
patterns without requiring every gate to pass perfectly.

Some final rules are specific to these development labels: the CMP/MEP CD123
orientation is reversed from the initial textbook rule, and GMP includes a weak
positive CD8 term. These choices should not be interpreted as universal
biological definitions. The final model is a classifier for the supplied gated
population labels.

## Development history

| Evaluation | Macro-F1 | Accuracy | Main revision |
|---:|---:|---:|---|
| 1 | 0.4400 | 0.7106 | Initial immunophenotypic interval gates |
| 2 | 0.4875 | 0.8235 | CD38 ranges and monocyte CD11b boundaries |
| 3 | 0.6684 | 0.8385 | B-cell maturation and progenitor distinctions |
| 4 | 0.7522 | 0.8763 | CD123 population assignment and myeloid gates |
| 5 | 0.7420 | 0.8250 | Lineage penalties and alternative CD45 split |
| 6 | 0.7737 | 0.8648 | Early B cells, GMP exclusions, and monocyte boundaries |
| 7 | 0.7906 | 0.8920 | Immature-B specificity and combined erythroid signal |
| 8 | 0.8152 | 0.8940 | Early B-cell and progenitor refinements |
| **9** | **0.8287** | **0.8985** | **Selected: B-cell boundaries and progenitor specificity** |
| 10 | 0.8168 | 0.8976 | Additional progenitor and dendritic restrictions; rejected |

## Selected model: per-class development results

Values below are rounded as printed by the evaluator.

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| HSC | 0.904 | 0.839 | 0.870 |
| MPP | 0.800 | 0.585 | 0.676 |
| CMP | 0.843 | 0.796 | 0.819 |
| GMP | 0.400 | 0.400 | 0.400 |
| MEP | 0.795 | 0.886 | 0.838 |
| Pre-B_I | 0.958 | 0.821 | 0.885 |
| Pre-B_II | 0.955 | 0.896 | 0.925 |
| Immature_B | 0.750 | 0.688 | 0.718 |
| Mature_CD38mid_B | 0.951 | 0.885 | 0.917 |
| Mature_CD38lo_B | 0.980 | 0.981 | 0.981 |
| Plasma_cell | 0.936 | 0.946 | 0.941 |
| Naive_CD4+_T | 0.997 | 0.999 | 0.998 |
| Mature_CD4+_T | 1.000 | 0.986 | 0.993 |
| Naive_CD8+_T | 0.996 | 1.000 | 0.998 |
| Mature_CD8+_T | 0.999 | 0.982 | 0.991 |
| NK | 0.889 | 0.955 | 0.921 |
| Plasmacytoid_DC | 0.746 | 0.537 | 0.624 |
| Myelocyte | 0.780 | 0.703 | 0.740 |
| CD11b-_Monocyte | 0.934 | 0.825 | 0.876 |
| CD11bmid_Monocyte | 0.902 | 0.909 | 0.906 |
| CD11bhi_Monocyte | 0.994 | 0.999 | 0.996 |
| Erythroblast | 0.675 | 0.780 | 0.724 |
| Megakaryocyte | 0.361 | 0.295 | 0.325 |

The largest unresolved error is erythroblast/megakaryocyte confusion: 623 true
erythroblasts were called megakaryocytes and 397 true megakaryocytes were called
erythroblasts. Eight of the 15 GMP cells were called NK. Twenty-seven NK cells
were called plasmacytoid dendritic cells. These weaknesses, small progenitor
sample sizes, and selection using the development set limit confidence in
generalization; the development result is not a hidden-test estimate.

## Selected model: confusion matrix

Rows are true classes and columns are predicted classes, both in `classes.txt`
order (indices 0–22).

```text
0:  47 0 2 1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0
1:  0 24 2 0 0 0 0 0 0 0 0 0 1 0 0 0 0 1 0 0 0 2 0
2:  0 0 43 0 1 3 0 0 0 0 0 0 1 0 0 0 0 2 1 0 0 0 0
3:  0 0 0 6 0 1 0 0 0 0 0 0 0 0 0 8 0 0 0 0 0 0 0
4:  2 1 3 1 31 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0
5:  0 0 0 0 0 46 1 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0
6:  0 0 0 0 0 2 190 0 0 0 3 0 0 0 0 2 0 0 0 2 0 0 0
7:  0 0 0 0 0 0 2 75 0 2 0 0 2 0 1 4 1 7 0 0 0 6 0
8:  0 0 0 0 0 0 3 0 116 0 1 0 0 0 0 1 0 0 0 0 0 1 0
9:  0 0 0 0 0 0 6 7 9 1528 0 0 0 0 1 0 3 2 0 0 0 3 0
10: 0 0 0 0 0 1 5 0 0 0 88 0 0 0 0 0 0 0 0 0 0 0 0
11: 0 0 0 0 0 0 0 0 0 0 0 1393 0 0 0 0 4 0 0 0 0 0 0
12: 0 0 0 0 0 0 0 0 0 0 0 0 2792 0 1 0 0 0 0 0 0 0 0
13: 0 0 0 1 0 0 0 0 0 0 0 0 0 1905 0 7 0 0 0 0 0 0 0
14: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1563 1 0 0 0 0 0 0 0
15: 1 1 0 3 0 1 1 6 6 17 0 2 0 0 0 687 27 2 3 8 1 6 1
16: 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 44 6 2 5 1 0 0
17: 1 0 0 0 0 0 0 12 0 4 0 0 24 0 17 5 0 472 16 0 0 43 11
18: 1 1 3 0 0 0 0 0 0 0 0 0 1 0 0 1 2 3 170 0 0 0 0
19: 0 3 1 3 2 0 0 0 0 0 0 0 0 0 0 1 1 1 13 231 0 0 0
20: 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 7 1348 0 0
21: 2 6 0 0 0 0 3 1 0 4 0 0 12 0 8 1 0 120 0 1 0 1625 623
22: 2 4 0 0 0 1 1 8 0 2 0 0 0 0 0 1 0 54 1 0 0 397 266
```

## Validation

`python3 check.py` passed for every evaluated model and again after restoring
the selected model. The final check confirmed the required shapes, finite
weights, 44 hidden units, and execution on the checker's synthetic inputs.
