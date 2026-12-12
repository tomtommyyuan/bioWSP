The final model is in `weights.py`. It is a deterministic NumPy model with
54 ReLU hidden units and entirely hand-written parameters. Its score is

`score(x) = 1 + sum_j a[j] * min(x[j], -0.5)`

where each of the 13 brain tissues receives weight `0.40 / 13`, and each of
the 41 other tissues receives weight `0.60 / 41`. Thus the weights sum to one.
Feature and class positions are resolved from their names.

The network implements the cap with
`x - relu(x + 0.5) = min(x, -0.5)`. Its arrays are `W1 = I`, `b1 = 0.5`,
`W0[HI] = a/2`, `W0[unlikely] = -a/2`, `W2 = -W0`, and class biases
`b[HI] = 0.5`, `b[unlikely] = -0.5`. The constant score offset affects the
zero-threshold predictions but has no effect on AUROC. Scores are ranking
heuristics, not calibrated probabilities.

The biological hypothesis is that broadly expressed genes are more likely
to participate in regulatory functions or complexes whose activity can be
sensitive to losing one working copy. The extra total weight for brain
expression reflects the prevalence of neurological phenotypes among
haploinsufficient disorders. Averaging the brain tissues keeps their many
correlated measurements within a fixed contribution. The expression cap
prevents exceptional abundance in a single specialized tissue from
compensating for very low expression elsewhere.

The cap is in standardized expression units. A value of -0.5 is not a TPM
threshold or evidence of biological absence. The model measures relative
expression breadth among these curated genes. Adult expression is an
imperfect proxy: it cannot directly identify developmental expression,
protein stoichiometry, population constraint, or clinical dosage sensitivity.
Developmental genes with little adult expression can receive low scores,
and broadly expressed dosage-tolerant genes can receive high scores. Genes
above the cap in every tissue tie at a score of 0.5.

All ten candidate recipes below were specified before the first dev call.
No optimizer, regression, gradient update, or fitting was used. Dev scores
were used only to select among these fixed, manually specified recipes.
Let P be the mean over nonbrain tissues, N the brain mean, F cultured
fibroblast expression, and E EBV-transformed lymphocyte expression.
For capped candidates, the cap is applied to each input before these means
and individual tissue contributions are calculated.

| Call | Candidate | Base weights (P, N, F, E) | Cap | Additional score terms |
|---|---|---|---|---| 
| 1 | Balanced abundance | (0.60, 0.40, 0, 0) | None | None |
| 2 | Neural abundance | (0.20, 0.80, 0, 0) | None | None |
| 3 | Peripheral abundance | (0.85, 0.15, 0, 0) | None | None |
| 4 | Proliferative abundance | (0.35, 0.25, 0.25, 0.15) | None | None |
| 5 | Specialization penalty | (0.40, 0.40, 0.15, 0.05) | None | -0.60 S |
| 6 | Saturating breadth | (0.60, 0.40, 0, 0) | +0.50 | None |
| 7 | Low-threshold expression breadth, selected | (0.60, 0.40, 0, 0) | -0.50 | None |
| 8 | Saturating proliferative expression | (0.35, 0.25, 0.25, 0.15) | +0.50 | None |
| 9 | Neural relative expression | (-0.40, 1.00, 0.25, 0.15) | None | None |
| 10 | Developmental rescue | (0.40, 0.40, 0.15, 0.05) | None | -0.60 S + 0.80 R |

Every candidate used a score offset of +1. The specialization term S was
the weighted sum of `relu(tissue_expression - P - 0.50)` for liver (0.30),
testis (0.20), skeletal muscle (0.15), whole blood (0.10), pancreas (0.10),
and the mean of the two skin tissues (0.15). The rescue term was
`R = relu(-0.60 P - 0.40 N - 0.90)`. These are hypotheses about tissue
specialization and low adult expression, not statements that expression
in any of these tissues establishes dosage tolerance.

The following are all dev results, transcribed at the precision reported
by `python3 eval_dev.py`. The set contains 88 genes: 80 haploinsufficient
and 8 dosage-sensitivity-unlikely genes. Threshold metrics use score > 0.

| Call | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | Predicted HI |
|---|---|---|---|---|---|---|
| 1 | 0.7969 | 0.9687 | 0.8523 | 0.887 | 0.500 | 85.2% |
| 2 | 0.8016 | 0.9708 | 0.7841 | 0.812 | 0.500 | 78.4% |
| 3 | 0.7781 | 0.9661 | 0.8182 | 0.863 | 0.375 | 84.1% |
| 4 | 0.8016 | 0.9717 | 0.8409 | 0.875 | 0.500 | 84.1% |
| 5 | 0.7859 | 0.9685 | 0.8295 | 0.850 | 0.625 | 80.7% |
| 6 | 0.8031 | 0.9737 | 0.8409 | 0.875 | 0.500 | 84.1% |
| **7** | **0.8281** | **0.9806** | **0.7727** | **0.800** | **0.500** | **77.3%** |
| 8 | 0.8172 | 0.9778 | 0.8295 | 0.863 | 0.500 | 83.0% |
| 9 | 0.7875 | 0.9699 | 0.7500 | 0.762 | 0.625 | 72.7% |
| 10 | 0.7766 | 0.9677 | 0.8523 | 0.900 | 0.375 | 87.5% |

Candidate 7 had the highest dev AUROC and was selected for the requested
ranking objective. Its threshold counts are 64 true positives, 16 false
negatives, 4 true negatives, and 4 false positives. The intercept was not
retuned for threshold accuracy. The positive-class prevalence is 90.9%,
which is relevant when interpreting the high AUPRC. With only eight
negative dev genes and selection among ten candidates, these dev results
are uncertain and can be optimistic. Hidden-test performance was not
measured, and transfer to unseen paralog families remains unverified.

Validation completed successfully:

- `python3 check.py` accepted the final model, including its shapes,
  finite values, sandboxed build, and synthetic execution. The final
  weights.py source SHA-256 prefix reported by the checker was `dad35571e777`.
- `python3 run.py verify_model.py` verified the score formula, deterministic
  arrays, feature-order invariance, class-order invariance, and exact array
  equality with the construction used for dev candidate 7. Uniform synthetic
  inputs at -0.5, -1.5, and 0 gave scores 0.5, -0.5, and 0.5 respectively.

The evaluated candidate 7 source had SHA-256 prefix `67ba79d6e766`.
The final source is simpler but constructs exactly the same parameter arrays;
no extra dev evaluation was used after simplification. All 10 of the 10
allowed dev evaluations were used. No real gene-level data were accessed.
