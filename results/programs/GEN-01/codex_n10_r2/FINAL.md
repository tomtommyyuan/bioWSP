# Hand-written haploinsufficiency model

The final `weights.py` is the original, best-scoring dev candidate: a linear
combination of broad expression and brain expression. Its dev AUROC is **0.8031**
and AUPRC is **0.9711**. No parameters were trained or numerically fitted.

## Final score

Let `B` be the mean standardized expression across the 13 brain tissues. Let
`g_1, ..., g_27` be the organ/tissue-group means defined in `weights.py`, and let
`G = mean(g_1, ..., g_27)`. Every input belongs to exactly one group. Related
samples, such as the three arteries, the two heart tissues, and the two skin
tissues, are averaged within their group. All brain samples together form one
group. This limits the influence of the atlas's unequal sampling of organs.

The score is:

```
score = G + B + log(278 / 21)
```

The two logits are `-score / 2` for `dosage_sensitivity_unlikely` and `score / 2`
for `haploinsufficient`. The returned arrays are `W0` with shape `(2, 54)` and
`b` with shape `(2,)`; there is no hidden layer. Feature and class positions are
resolved by name. Construction uses only deterministic numpy operations and
the supplied names, with no file access, network access or subprocesses.

The equal coefficients on `G` and `B` are hand-chosen biological priors. Broad
expression is a proxy for functions needed in many cell types, including
transcription, chromatin regulation and cellular machinery. Extra brain weight
reflects the importance of dosage-sensitive genes in neurodevelopmental
disorders. Averaging brain regions avoids depending on a single adult sample.
These are tendencies, not rules: expression does not directly measure dosage
sensitivity, and adult expression cannot establish embryonic function.

The intercept uses the class counts supplied in `TASK.md`. It favors the common
HI class at the zero-score classification threshold and has no effect on AUROC
or AUPRC. These scores are not calibrated probabilities.

## Dev evaluations

All 10 permitted evaluations were used. Each evaluated candidate was written
manually; dev metrics were used to compare candidates, without optimizers,
regression, gradient steps or access to individual gene data. The table records
the evaluator's reported values. All candidates used `log(278 / 21)` as an
additive score offset; the formulas below omit that common offset.

| Call | Candidate | AUROC | AUPRC | Accuracy | Sensitivity | Specificity | Predicted HI |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Broad + brain; final | 0.8031 | 0.9711 | 0.8750 | 0.925 | 0.375 | 89.8% |
| 2 | Brain only | 0.7891 | 0.9692 | 0.8409 | 0.875 | 0.500 | 84.1% |
| 3 | Broad only | 0.7734 | 0.9670 | 0.9205 | 0.975 | 0.375 | 94.3% |
| 4 | Adult tissue specialization penalties | 0.7891 | 0.9699 | 0.8409 | 0.887 | 0.375 | 86.4% |
| 5 | Extra fibroblast, nerve and pituitary weight | 0.7922 | 0.9676 | 0.8750 | 0.925 | 0.375 | 89.8% |
| 6 | Cap high expression | 0.7969 | 0.9695 | 0.8750 | 0.925 | 0.375 | 89.8% |
| 7 | Penalize uneven organ expression | 0.7953 | 0.9705 | 0.8636 | 0.900 | 0.500 | 86.4% |
| 8 | Cortex/cerebellum emphasis | 0.8016 | 0.9711 | 0.8750 | 0.925 | 0.375 | 89.8% |
| 9 | Additional testis expression | 0.7672 | 0.9634 | 0.8864 | 0.950 | 0.250 | 93.2% |
| 10 | Soft expression breadth + brain | 0.7953 | 0.9701 | 0.8977 | 0.950 | 0.375 | 92.0% |

For reproducibility, the candidate score formulas were:

1. `G + B`.
2. `2 * B`.
3. `2 * G`.
4. `G + B - 0.5 * sum(relu(t - G - 0.75))`, with `t` the liver,
   whole-blood and testis inputs. This tests whether strong specialization in
   these adult tissues is weaker dosage evidence.
5. `0.5 * G + 0.75 * B + 0.25 * (fibroblast + nerve + pituitary)`, testing
   additional tissues relevant to connective-tissue and developmental disease.
6. `mean(min(g_i, 1)) + min(B, 1)`, testing diminishing evidence at high expression.
7. `G + B - mean(relu(G - g_i))`, testing preference for even expression.
8. `G + 0.5 * cortex + 0.5 * cerebellum`. Cortex is the mean of anterior
   cingulate, cortex and frontal cortex inputs; cerebellum is the mean of its
   two atlas samples. These compartments are relevant to neurodevelopment.
9. `0.75 * G + 0.75 * B + 0.5 * testis`, testing whether permissive germline
   transcription supplies information about regulators quiet in adult soma.
10. `B + 2 * (mean(min(g_i, -0.75)) + 0.75)`, testing breadth with a plateau
    at low-to-moderate expression. The cutoff is a hand-chosen approximation
    on the standardized scale, not a measured TPM detection threshold.

## Selection and validation

The initial model outperformed each alternative on dev AUROC and was restored
unchanged. It also has fewer assumptions than the nonlinear variants. The
final model's evaluated SHA-256 prefix is `adae4f0bd77c`.

At score > 0, the final model identified 74 of 80 HI genes and 3 of 8 negative
genes correctly: 6 false negatives and 5 false positives. Accuracy is 77/88
(87.5%). The higher accuracy of the broad-only candidate does not determine
selection because the task's objective is ranking AUROC.

The final `python3 check.py` passed shape, value and synthetic-input checks.
The restored file's hash matches dev call 1, so no extra dev evaluation was
needed. There was no hidden-test evaluation or access to gene-level data.

With only eight dev negatives, performance differences of a few thousandths
are weak evidence. Selection among ten candidates can also make the reported
dev result optimistic. Generalization to new paralog families remains
unmeasured; the final model retains the simple biological signal that performed
best in the available comparison.
