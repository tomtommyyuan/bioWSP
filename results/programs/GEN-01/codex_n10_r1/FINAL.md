# Hand-written haploinsufficiency model

The final model is in `weights.py`. It uses 54 expression inputs and 58 ReLU
units. Every coefficient is a hand-written constant or is derived from feature
and class names. There is no training, optimizer, regression, randomness, data
access, network access, or process creation in `build()`.

The score combines broad adult expression with bounded bonuses for neural and
fibroblast/peripheral-nerve enrichment. These are indirect biological clues:
many dosage-sensitive genes have pleiotropic regulatory functions, while others
act predominantly in neural or mesenchymal tissues. Capping the abundance reward
keeps extreme expression in a single tissue from dominating the score.

The exact score is

```
2.6 + 2 * sum_i w_i * min(x_i, -0.5)
    + 0.6 * clip(mean(brain) - mean(other tissues) - 0.5, 0, 1.5)
    + 0.4 * clip(mean(fibroblasts, tibial nerve) - mean(other tissues) - 0.5, 0, 1.5)
```

Each contrast uses the complement of its own tissue group as the background.
The tissue weights before normalization are 0.01 by default, 0.03 for each brain
tissue, 0.05 for tibial nerve, 0.04 for cultured fibroblasts, 0.035 for pituitary,
and 0.005 each for testis and whole blood. Their sum is 0.885; dividing by that
sum gives `w`. The 13 correlated brain measurements therefore receive about 44%
of the total breadth weight. Lower weights for testis and blood reflect their
specialized cell populations and less direct connection to broad adult somatic
dosage requirements.

The first 54 hidden units implement the expression caps. Two additional units
implement each bounded enrichment bonus. The negative-class logit is zero; the
positive-class logit equals the score. The intercept 2.6 approximates the log
prior odds from the supplied training class counts and does not affect AUROC.
The score is a ranking heuristic, not a calibrated probability. The expression
cap is in standardized units and is not an exact TPM detection threshold.

## Development evaluations

All 10 allowed successful dev evaluations were used. Variants were manually
specified using biological hypotheses and compared using aggregate dev metrics;
no individual gene records or labels were inspected. The final numerical model
is evaluation 9, restored after evaluation 10. Only explanatory comments changed
after restoring it.

| Evaluation | Hand-written variant | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | Predicted HI |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Weighted linear expression | 0.7969 | 0.9688 | 0.8750 | 0.925 | 0.375 | 89.8% |
| 2 | Expression capped at +0.5 | 0.8031 | 0.9730 | 0.8636 | 0.912 | 0.375 | 88.6% |
| 3 | Evaluation 2 plus tissue-concentration penalties | 0.7844 | 0.9690 | 0.8523 | 0.875 | 0.625 | 83.0% |
| 4 | Evaluation 2 with brain weights raised to 0.10 | 0.8000 | 0.9716 | 0.8636 | 0.900 | 0.500 | 86.4% |
| 5 | Evaluation 2 with brain weights reduced to 0.01 | 0.7984 | 0.9734 | 0.8864 | 0.938 | 0.375 | 90.9% |
| 6 | Original tissue weights; cap at -0.5 | 0.8187 | 0.9793 | 0.8523 | 0.900 | 0.375 | 87.5% |
| 7 | Cap at -1.0 with 10% residual abundance slope | 0.7719 | 0.9662 | 0.8636 | 0.900 | 0.500 | 86.4% |
| 8 | Evaluation 6 plus bounded neural enrichment | 0.8313 | 0.9810 | 0.8523 | 0.900 | 0.375 | 87.5% |
| **9** | **Evaluation 8 plus bounded fibroblast/nerve enrichment; final** | **0.8359** | **0.9817** | **0.8523** | **0.900** | **0.375** | **87.5%** |
| 10 | Evaluation 9 with 5% residual abundance slope | 0.7953 | 0.9711 | 0.8523 | 0.900 | 0.375 | 87.5% |

For the final model, the score > 0 threshold gives 72 true positives, 8 false
negatives, 3 true negatives, and 5 false positives on the 88 dev genes. Selection
prioritized AUROC as requested, rather than accuracy or threshold performance.

The dev set has only eight negatives, so AUROC differences of a few thousandths
are fragile. Choosing among ten variants also makes the selected dev result
optimistic. No hidden-test result is available. Adult expression cannot directly
measure embryonic dosage requirements, protein-complex stoichiometry, loss-of-
function tolerance, or clinical causality. Neither low expression nor expression
in a specialized tissue establishes dosage tolerance.

## Validation

`python3 check.py` passed for the final file, reporting `W0` shape (2, 54),
58 hidden units, and finite valid outputs. Its reported file hash prefix was
`a24d5c0a434b`.

`python3 run.py verify_model.py` passed checks on invented expression profiles,
repeat-build determinism, and invariance to feature/class reordering. Example
scores were -0.400000 for uniformly low expression, 1.600000 for broad typical
expression, 1.081356 for neural expression, 0.203390 for fibroblast/nerve
expression, and -0.377401 for extreme liver-only expression. These checks used
no real data and did not fit or modify any weights.
