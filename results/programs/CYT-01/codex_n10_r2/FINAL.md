The final model is in `weights.py`. Development evaluation 10 was the best
of the 10 permitted evaluations: **macro-F1 0.9910, accuracy 0.9925** on
24,155 cells. It classified 23,975 cells correctly. The final model passed
`python3 check.py`; its reported SHA-256 prefix is `0e0e116bc6ca`.

`build(features, classes)` returns deterministic NumPy arrays for the specified
architecture. The direct linear matrix `W0` is zero. The hidden layer has 48
units, implementing 24 bounded responses across 20 measured markers. Each
response uses two ReLUs:

```
r(x; lo, hi) = (relu(x - lo) - relu(x - hi)) / (hi - lo)
```

This response is zero below `lo`, rises linearly, and saturates at one above
`hi`. The output layer combines these responses with explicit positive-marker
rewards, negative-marker penalties, and class biases. Bounding each response
keeps very bright expression in one channel from overwhelming the rest of an
immunophenotype. Separate CD38 responses represent progenitor expression,
B-cell maturation, and the very bright expression characteristic of plasma
cells.

The biological rules are:

- HSCs and HSPCs require CD34, with supporting CD133/CD117 expression and
  exclusion of differentiated lineages. Their CD38 boundary is 2.0 in the
  supplied transformed units. A shared CD123 score envelope makes that boundary
  independent of CD123. The two HSPC classes separate at CD123 = 2.1.
- Pro-B cells combine B-lineage expression with CD34 and low CD20. Pre-B cells
  favor CD19/CD22 with strong CD38 and reduced CD34. Mature B cells favor lower
  CD38, with CD20 providing additional maturation evidence. CD123 and myeloid
  markers oppose B-cell calls.
- Plasma cells favor exceptionally bright CD38, with penalties for CD20,
  CD34, CD3, CD7, CD16, CD14, and CD22.
- T cells require CD3 and separate by CD4 versus CD8. NK cells favor CD7 and
  lack of CD3, with CD16 separating their two populations.
- pDCs favor CD123, HLA-DR, CD4, and Flt3 while excluding CD34 and monocyte
  markers. Monocytes combine CD14, CD64, CD33, CD11b, CD11c, and HLA-DR.
  Basophils favor CD123 with low HLA-DR and low expression of other lineage
  markers.

All coefficients and breakpoints were written manually. Development score
summaries guided manual revisions of these biological rules. No optimizer,
regression, gradient calculation, or fitting to synthetic inputs was used.
No individual development or test cells were accessed. `build()` does not
read files, access the network, or start processes.

These rules are appropriate because the target populations are defined by
surface-marker gating. Shared lineage evidence and exclusions should transfer
between healthy donors. Absolute signal thresholds and borderline populations
can still differ between donors; the hidden test donor was not evaluated.
The reported development results also reflect selection using those same
development summaries.

All development evaluations, in order:

| Evaluation | Macro-F1 | Accuracy | Main manual revision |
|---:|---:|---:|---|
| 1 | 0.8406 | 0.9226 | Initial bounded immunophenotype scores |
| 2 | 0.8903 | 0.9822 | Separate B-cell CD38 response; stronger pDC exclusions |
| 3 | 0.9558 | 0.9858 | More sensitive CD19 response; revised plasma brightness |
| 4 | 0.9745 | 0.9870 | Stronger progenitor CD19 exclusion and CD123 separation |
| 5 | 0.9753 | 0.9868 | Shared CD123 envelope; pro-B and plasma exclusions |
| 6 | 0.9803 | 0.9855 | Independent CD38 boundary; tested CD45 maturation evidence |
| 7 | 0.9788 | 0.9878 | Removed CD45; tested CD4, CD34, and plasma thresholds |
| 8 | 0.9839 | 0.9889 | Less CD20-dependent B maturation; revised plasma response |
| 9 | 0.9864 | 0.9913 | Stronger lineage exclusions and pro-B specificity |
| 10 | **0.9910** | **0.9925** | B-cell CD123 exclusion; further maturation and plasma refinements |

Final per-class results, as reported by evaluation 10:

| Index | Class | Recall | Precision | F1 |
|---:|---|---:|---:|---:|
| 0 | CD34+CD38lo_HSCs | 1.000 | 0.996 | 0.998 |
| 1 | CD34+CD38+CD123-_HSPCs | 0.999 | 0.999 | 0.999 |
| 2 | CD34+CD38+CD123+_HSPCs | 0.984 | 0.984 | 0.984 |
| 3 | Pro_B_cells | 0.985 | 0.985 | 0.985 |
| 4 | Pre_B_cells | 0.979 | 0.991 | 0.985 |
| 5 | Mature_B_cells | 0.998 | 0.992 | 0.995 |
| 6 | Plasma_B_cells | 0.988 | 0.988 | 0.988 |
| 7 | CD4_T_cells | 0.988 | 0.993 | 0.991 |
| 8 | CD8_T_cells | 0.993 | 0.983 | 0.988 |
| 9 | CD16-_NK_cells | 0.978 | 0.994 | 0.986 |
| 10 | CD16+_NK_cells | 0.992 | 0.987 | 0.989 |
| 11 | pDCs | 1.000 | 0.991 | 0.995 |
| 12 | Monocytes | 0.997 | 1.000 | 0.998 |
| 13 | Basophils | 1.000 | 0.987 | 0.994 |

Final confusion matrix; rows are true classes and columns are predicted
classes, using the indices above:

```
       0    1   2   3    4    5   6    7    8   9  10  11   12  13
 0   222    0   0   0    0    0   0    0    0   0   0   0    0   0
 1     0  688   1   0    0    0   0    0    0   0   0   0    0   0
 2     0    1  60   0    0    0   0    0    0   0   0   0    0   0
 3     0    0   0  67    1    0   0    0    0   0   0   0    0   0
 4     0    0   0   1 1093   22   1    0    0   0   0   0    0   0
 5     0    0   0   0    7 4100   0    0    0   0   0   0    0   0
 6     0    0   0   0    1    0  80    0    0   0   0   0    0   0
 7     0    0   0   0    0    0   0 5974   70   0   0   0    0   0
 8     0    0   0   0    0    0   0   33 4369   0   0   0    0   0
 9     0    0   0   0    0    0   0    6    4 848   8   0    0   1
10     0    0   0   0    0    0   0    0    0   5 588   0    0   0
11     0    0   0   0    0    0   0    0    0   0   0 219    0   0
12     1    0   0   0    1   10   0    1    0   0   0   2 5352   3
13     0    0   0   0    0    0   0    0    0   0   0   0    0 315
```

The largest remaining confusion is between CD4 and CD8 T cells (103 cells),
followed by pre-B versus mature B cells (29 cells). All 10 development calls
were successful; no evaluation calls remain.
