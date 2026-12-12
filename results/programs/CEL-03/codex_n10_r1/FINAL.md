# Final model

`weights.py` contains the selected hand-written classifier, version **v10**
(SHA-256 prefix **dc3bdb397156**). It achieved **0.9148 macro-F1** and
**0.9692 accuracy** on the 6,001-cell dev set, the highest macro-F1 among the
ten evaluated candidates. The hidden test set was not accessed.

## What the model does

`build(features, classes)` returns deterministic NumPy `float32` arrays:
`W0` (7, 33538), `b` (7,), `W1` (62, 33538), `b1` (62,), and `W2` (7, 62).
Gene and class names determine array positions. The function performs no file
access, network access, process execution, randomness, training, or fitting.
Every marker coefficient, intercept, and saturation threshold is hand-written.

The scores combine established RNA marker panels:

| Class or distinction | Main positive evidence |
|---|---|
| B cells | MS4A1, CD79A, CD79B, CD19, CD22, BANK1 |
| CD14 monocytes | CD14, LYZ, S100A8/S100A9, FCN1, VCAN, LST1 |
| NK cells | NKG7, GNLY, KLRD1, PRF1, KLRF1, FCER1G, TYROBP, IL2RB |
| Shared T-cell identity | CD3D, CD3E, CD3G, TRAC, TRBC1/TRBC2 |
| Naive T-cell state | CCR7, LEF1, TCF7, MAL, SELL, PIK3IP1 |
| CD4 memory state | S100A4, ANXA1, IL7R, GPR183, AQP3, KLRB1 |
| CD8 identity | CD8A and CD8B, supported by naive-state evidence |
| Regulatory T cells | FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, TIGIT, TNFRSF4 |

Opposing-lineage markers subtract from a class's score. Tregs also receive an
IL7R penalty, consistent with the CD127-negative protein definition, and a
modest naive-state contribution to recognize resting regulatory cells. CD8
identity is weighted strongly because a CD45RA-positive protein gate can also
include effector cells.

The hidden layer implements marker saturation exactly:
`x[g] - relu(x[g] - cap) = min(x[g], cap)` for the nonnegative input. The 62
selected marker channels use a cap of 2.5, except S100A4, which uses 4.0 to
retain more of the expression difference between naive and memory cells.
This limits domination by a single abundant transcript while combining
evidence from several markers. Other marker contributions remain linear.

## Development results

Only the evaluator's aggregate metrics and confusion matrices were inspected.
Candidates were revised manually; no optimizer, regression, gradient step,
automatic parameter search, or fitting to synthetic profiles was used.
All ten permitted dev evaluations were used.

| Evaluation | Macro-F1 | Accuracy |
|---|---:|---:|
| 1 | 0.8406 | 0.9603 |
| 2 | 0.9126 | 0.9673 |
| 3 | 0.9006 | 0.9653 |
| 4 | 0.8942 | 0.9672 |
| 5 | 0.9091 | 0.9682 |
| 6 | 0.9050 | 0.9678 |
| 7 | 0.9056 | 0.9672 |
| 8 | 0.9033 | 0.9670 |
| 9 | 0.9052 | 0.9667 |
| **10 — final** | **0.9148** | **0.9692** |

Final per-class metrics, as printed by the evaluator:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| B_cell | 0.992 | 1.000 | 0.996 |
| CD14_monocyte | 1.000 | 0.994 | 0.997 |
| NK_cell | 0.985 | 0.989 | 0.987 |
| CD4_memory_T | 0.918 | 0.912 | 0.915 |
| CD8_naive_T | 0.916 | 0.981 | 0.947 |
| CD4_naive_T | 0.909 | 0.835 | 0.871 |
| Treg | 0.655 | 0.731 | 0.691 |

Final confusion matrix, with true classes in rows and predicted classes in
columns, both in `classes.txt` order:

```text
                  B  Mono    NK  CD4mem CD8naive CD4naive Treg
B_cell          951     5     1       2        0        0    0
CD14_monocyte     0  2196     0       0        0        0    0
NK_cell           0     9  1010       4        2        0    0
CD4_memory_T      0     0     0     694        1       56    5
CD8_naive_T       0     0     9      31      566       12    0
CD4_naive_T       0     0     0      28        8      380    2
Treg              0     0     1       2        0        7   19
```

`DEV_RESULTS.md` records the rationale, metrics, and confusion matrix for
every evaluation. `weights_v01.py` through `weights_v10.py` preserve the exact
evaluated sources. `verify_archives.py` checks their evaluator-reported hashes
and verifies that `weights.py` equals the selected checkpoint.

Final validation passed with `python3 check.py`: 207 nonzero entries in `W0`,
62 hidden units, and valid synthetic-input outputs. The separate command
`python3 run.py verify_archives.py` also passed for all ten checkpoints and
confirmed that the final source exactly matches the evaluated v10 model.

## Why this should transfer, and remaining limits

The classifier uses established lineage and differentiation markers rather
than donor identifiers, vaccine-response genes, or fitted expression patterns.
Redundant marker panels and saturation reduce dependence on any one measured
transcript. The strong dev performance on the broad lineages supports this
approach.

RNA dropout and RNA/protein disagreement still limit the fine T-cell calls.
Gene-level 3-prime RNA measurements do not directly identify the CD45RA/RO
splice isoforms, so the model uses naive/memory programs as proxies. Treg
estimates are particularly uncertain because the dev set contains only 29
Tregs. These are model-selection dev scores; performance on the unseen donors
and their different class proportions remains unmeasured.
