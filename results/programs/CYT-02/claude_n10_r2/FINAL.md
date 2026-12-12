# Final model: hand-written diagonal-Gaussian (QDA-style) classifier

## What it does
Each of the 23 populations has a hand-set **expected level** for every one of the 13 markers (asinh(v/5)
scale), plus a **spread** (default sd 0.6 for negative markers and 0.75 for positive markers, with overrides for some
classes and markers). The logit of a class is the log-likelihood of a diagonal Gaussian plus a log prior:

    logit_c = log prior_c + bias_c - sum_m [ (x_m - mu_cm)^2 / (2 s_cm^2) + log s_cm ]

- The terms that are linear in x and the constant terms go into `W0` and `b`.
- The x^2 term is built from the hidden layer. Its 52 ReLU units are `relu(x_m - t)` with knots t = 0, 1.5, 3, 4.5 for
  each marker, and together they form a piecewise-linear approximation of x_m^2. `W2` scales that approximation by
  -1/(2 s_cm^2), so every class can have its own spread on every marker.
- Priors are the class frequencies given in TASK.md.

## The marker profiles (from haematopoiesis biology)
- **T cells**: CD45 very high, CD3+. CD4+ or CD8+, and CD45RA+ (naive) or CD45RA- (mature).
- **NK cells**: CD3-, CD45RA+, CD38+, CD8 and CD11b dim.
- **B lineage**:
  - Pre-B I: CD34+ CD19+ CD38hi.
  - Pre-B II: CD34- CD19+ CD20- CD38hi.
  - Immature B: CD20 dim.
  - Mature B: CD19+ CD20+ CD45RA+, split into CD38 mid and CD38 lo.
  - Plasma cells: CD38 very high, CD19 and CD20 low.
- **Progenitors**: CD34+.
  - HSC: CD38 low, CD90+.
  - MPP: CD38 low, CD90-.
  - CMP and MEP: CD38+, CD45RA-. Separated by CD123 and CD33.
  - GMP: CD38+, CD45RA+.
- **pDC**: CD123 high, CD45RA+, CD4 dim.
- **Monocytes**: CD33 high, CD4 dim, split into three classes by CD11b (negative, mid, high).
- **Myelocyte**: CD45 intermediate, CD33, CD11b and CD38 dim.
- **Erythroblasts and megakaryocytes**: CD45 low to negative, all other markers near background.

## Changes made after looking at the dev confusion matrices
No fitting was done. Between evaluations I changed hand-set constants after reading the confusion matrix:
- **CMP vs MEP**: I swapped their CD123/CD33 levels because the two classes came out swapped.
- **CD38**: raised for the B-cell subsets and the progenitors.
- **Megakaryocyte vs Erythroblast**: Megakaryocytes are modelled as tightly near zero on every marker, and erythroblasts
  as slightly raised background with a wider spread.
- **Myelocyte**: CD45 lowered.
- **Bias offsets**: Megakaryocyte +1.5, pDC -2.5, MEP -1.0, CD38mid B -0.4.

## Dev results (macro-F1 / accuracy)
| eval | macro-F1 | accuracy |
|---|---|---|
| 1 (first, biology-only profiles) | 0.533 | 0.826 |
| 2 | 0.512 | 0.754 |
| 3 | 0.618 | 0.866 |
| 4 | 0.636 | 0.876 |
| 5 | 0.655 | 0.870 |
| 6 | 0.667 | 0.873 |
| 7 (final `weights.py`) | 0.666 | 0.873 |

Evaluation 6 scored 0.001 higher than the final model. The difference is a few cells in small classes, i.e. noise.

**Final model per class on dev:**
- **Strong (F1 ≥ 0.85)**: T-cell subsets and CD11bhi monocytes (0.97-0.99), mature CD38lo B (0.95), NK (0.90), CD11b- and
  CD11bmid monocytes (0.85-0.88).
- **Middling (F1 0.5-0.8)**: Pre-B I and Pre-B II, plasma cells, CMP, Erythroblast, pDC, CD38mid B, MEP, Megakaryocyte.
- **Weak**: Myelocyte 0.46, HSC 0.40, and near zero for MPP, GMP and Immature B.

## Why I expect it to work, and its limits
The gates were drawn on marker levels, so a model built from expected marker levels per population fits the problem.
The large, well-defined populations score highly.

The weak classes are those whose defining markers are missing from this 13-marker panel (for example CD235/CD71 for
erythroblasts, CD61 for megakaryocytes, CD15/CD16 for myelocytes, and IgM/CD10 for immature B), or which sit on gate
boundaries within one continuum (HSC/MPP/CMP/MEP, GMP vs NK). I expect test macro-F1 near the dev value of about 0.66,
perhaps slightly lower, because the bias offsets were chosen while looking at the dev set.
