# Final model

`weights.py` supplies a deterministic, NumPy-only `build(features, classes)`.
It returns `W0`, `b`, `W1`, `b1`, and `W2`, with one ReLU hidden unit.
Feature and class positions are resolved by name. The function does not read
files, use the network, start processes, or fit parameters.

Let `s = pS6`, `e = pErk`, and
`P = pPlcg2 + 0.5*pBtk + 0.25*pZap70`. The final score is

```text
score = 0.75*s + 0.25*e + 0.5*min(s, e) - 0.25*P - 1.5
```

The implementation uses `min(s, e) = s - relu(s - e)`. The two logits
are `-score/2` for Reference and `score/2` for BCR-XL. All other marker
coefficients are zero. Every coefficient and threshold was hand-specified;
the allowed dev evaluations selected among the candidate hypotheses below.
No cell-level observations, optimization, regression, or synthetic-data
fitting were used.

## Biological rationale and limits

BCR and Fc receptor signalling can activate the ERK and S6 branches. S6
phosphorylation can integrate downstream signalling, making it a plausible
readout at the experiment's 30-minute time point. The model gives S6 the
larger individual contribution and adds a term for joint ERK/S6 activity.

The small proximal subtraction tests the hypothesis that downstream
activity relative to proximal phosphorylation helps distinguish a sustained
response from tonic or lineage-associated signalling. Its negative weights
do not assert that PLC-gamma-2, BTK, or ZAP70 inhibit receptor signalling.
They are an uncalibrated contrast, not a measurement of total protein or a
validated normalization. The available marker names do not establish
antibody epitope specificity or cross-reactivity.

The model scores all PBMCs without surface markers or a cell-type gate.
Many cells may not respond even though their sample is labelled stimulated.
The score is therefore a ranking heuristic, not a calibrated probability or
a reliable individual-cell response label. The fixed intercept was not
calibrated to prevalence or optimized for accuracy.

## All dev evaluations

All evaluations used the supplied dev donor with 20,505 cells. Exactly ten
successful evaluations were made, exhausting the allowance. These results
are model-selection results on one donor, not hidden-test estimates.

Define `D = s + 0.5*e`,
`T = pStat1 + pStat3 + pStat5`, and
`J = 0.75*s + 0.25*e + 0.5*min(s, e)`.
The broad score in evaluation 1 used coefficients, in the supplied feature
order, `[0.75, 0.35, -0.10, 0.40, -0.15, 0.10, 0.35, -0.10, 0.15, 0.60,
1.00, 0.75, 0.10, 1.20]`, with intercept `-3.0`.
For evaluation 8,
`f(t) = 0.1*t + 0.9*relu(t - 0.5) - 0.9*relu(t - 3.0)`.

| Evaluation | Hand-specified score | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Broad pathway score | 0.5157 | 0.4853 | 0.587 | 0.413 | 58.7% |
| 2 | `P - 1.5` | 0.4770 | 0.5407 | 0.289 | 0.720 | 28.3% |
| 3 | `D - 1.5` | 0.6479 | 0.6316 | 0.351 | 0.832 | 24.4% |
| 4 | `e - 1.0` | 0.5737 | 0.6036 | 0.219 | 0.878 | 16.3% |
| 5 | `s - 1.0` | 0.6364 | 0.6281 | 0.392 | 0.797 | 28.2% |
| 6 | `D - 0.25*T - 1.5` | 0.6440 | 0.6258 | 0.297 | 0.861 | 20.5% |
| 7 | `D + 0.5*pNFkB + 0.25*pp38 + 0.25*pAkt - 1.5` | 0.5494 | 0.5014 | 0.616 | 0.420 | 59.5% |
| 8 | `f(s) + 0.5*f(e) - 1.0` | 0.6461 | 0.6297 | 0.356 | 0.825 | 25.1% |
| 9 | `J - 1.5` | 0.6487 | 0.6309 | 0.291 | 0.873 | 19.5% |
| **10 (retained)** | **`J - 0.25*P - 1.5`** | **0.6635** | **0.6288** | **0.250** | **0.899** | **16.3%** |

Evaluation 10 was retained because AUROC is the requested objective. At the
required `score > 0` threshold, its sensitivity is only 25.0%; this model
should not be interpreted as a high-sensitivity classifier. The small
difference between evaluations 3 and 9 is not evidence of a robust benefit
from the joint-activity term. Transfer to the three hidden donors remains
unmeasured.

## Validation

`python3 check.py` passed for the initial linear model, the four-unit
nonlinear candidate, and the retained final model. The final check reported
`CHECK OK`, `W0 (2, 14)`, hidden width `H=1`, and weights-file SHA-256 prefix
`c25aff69383f`. The checker uses synthetic inputs only. Only documentation
and comments changed after evaluation 10; its coefficients were retained
exactly.
