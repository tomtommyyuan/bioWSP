The final model is `weights.py`, restored exactly to evaluation 9: **macro-F1
0.8326 and accuracy 0.9483** on the 16,350-cell dev set. Its reported SHA-256
prefix is `3b9bf6c18fd5`. Evaluation 10 scored lower, so it was discarded.

`build(features, classes)` returns deterministic NumPy arrays for the specified
architecture, with 57 shared ReLU units. Each class has a manually specified
expression interval for selected markers. Its logit is the negative weighted
distance outside those intervals:

`score(c) = -sum_m weight(c,m) * (relu(lower(c,m)-x[m]) + relu(x[m]-upper(c,m)))`.

Missing bounds contribute nothing. Shared units compute `relu(x[m]-threshold)`;
lower-bound penalties use the identity `relu(t-x) = relu(x-t)-x+t`. Thus the
interval rules compile exactly into `W0`, `b`, `W1`, `b1`, and `W2`, without
parameter estimation. Feature and class names determine array indexing.

The initial rules used known immunophenotypes: CD3/CD4/CD8 for T lineages,
CD45RA for naive versus mature T cells, CD19/CD20/CD38 for B-cell stages,
CD34/CD38/CD90/CD45RA for stem and progenitor populations, CD123/CD4 for
plasmacytoid dendritic cells, and CD33/CD11b for monocytes. Negative lineage
markers also contribute. Soft penalties accommodate measurement variation
without requiring every gate to pass perfectly.

Thresholds and gate choices were revised manually using the permitted aggregate
dev reports. Every model coefficient is a written constant or an algebraic
consequence of those constants; there was no optimizer, regression, gradient
calculation, synthetic-data fitting, or access to individual real cells.
`build()` performs no file access, network access, or process creation.

Some retained rules are specific to these distributed labels and signal scales.
In particular, the CMP/MEP CD123 assignment differs from the initial textbook
rule, and the CD45-low erythroblast/megakaryocyte split uses differences in low
CD3-channel signal. That numerical split is not evidence of biological T-lineage
CD3 expression in those populations. The model aims to reproduce this dataset's
gated labels; its constants should not be assumed to transfer to another panel
or donor.

All ten permitted dev evaluations were used:

| Evaluation | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| 1 | 0.4758 | 0.7131 |
| 2 | 0.5413 | 0.7547 |
| 3 | 0.6624 | 0.8179 |
| 4 | 0.6824 | 0.8434 |
| 5 | 0.7308 | 0.8771 |
| 6 | 0.7575 | 0.8262 |
| 7 | 0.8241 | 0.9280 |
| 8 | 0.8082 | 0.9031 |
| **9 (retained)** | **0.8326** | **0.9483** |
| 10 | 0.8295 | 0.9477 |

The retained model's complete evaluator output, including per-class recall,
precision, F1, and the confusion matrix, is saved in [dev_best.txt](dev_best.txt).
GMP remains the weakest class (F1 0.222; only 15 dev cells), followed by
Immature_B (0.492) and Plasmacytoid_DC (0.658). The strongest results include
the T-cell populations (F1 0.975–0.992), CD11b-high monocytes (0.988), mature
CD38-low B cells (0.975), and erythroblasts (0.954).

`python3 check.py` passed for the retained model, verifying the array shapes,
finite values, sandboxed construction, and synthetic-input execution. No hidden
test evaluation was performed; selecting among ten dev candidates can make dev
performance optimistic relative to the hidden test set.
