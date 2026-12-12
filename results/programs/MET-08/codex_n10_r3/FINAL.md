# Final model

`weights.py` implements a hand-specified additive score:

```text
score = -0.24 + sum_j coefficient[j] * clip(x[j], -2.5, 2.5)
```

The supplied standardized log2 abundances are used directly. The coefficients
are listed by feature name in `weights.py`. Positive scores predict
`lung_adenocarcinoma`. The two logits are minus and plus half the score, in the
corresponding named class positions. A 52-unit ReLU layer implements clipping
exactly; there are no learned interactions. The intercept approximates the
log odds of the stated 44% training prevalence and does not affect AUROC.

The final model is the `serum_depletion` candidate from dev evaluation 3.
All ten candidate definitions, including their numerical constants, were
written before the first dev evaluation. Their source is retained in
`candidate_models.py`, with the selected candidate restored. No patient
measurements or individual predictions were inspected, and no optimizer,
regression, gradient steps, or synthetic-data fitting were used. The allowed
aggregate dev feedback selected among these fixed hypotheses.

## Biological rationale

- Higher lactate, pyruvate, alanine, and 2-ketobutyrate receive positive
  contributions, reflecting hypotheses about glycolysis, transamination,
  and redox-related metabolism.
- Lower hypoxanthine, xanthine, and related nucleobase/nucleoside pools
  receive positive cancer contributions, consistent with a possible role
  for substrate demand and salvage.
- Lower medium-chain acylcarnitines and fatty acids contribute positively,
  motivated by altered lipid use and circulating substrate availability.
  Several related acylcarnitines receive modest individual weights to limit
  the influence of one correlated metabolic pathway. Decanoylcarnitine is
  downweighted because the task reports especially broad variation.
- Lower kynurenine, serotonin, homoarginine, and 1-methylnicotinamide are
  included as a circulating-pool depletion hypothesis. Tumor pathway activity
  alone does not establish a serum direction; the alternative turnover
  hypothesis was also evaluated.
- Sulfated steroids receive modest negative coefficients. Several less
  interpretable library assignments receive very small coefficients, and
  ecgonine receives zero because its putative identity supplies no persuasive
  cancer-specific biological direction.
- Clipping at 2.5 standardized units limits extreme individual measurements
  and sensitivity to assay tails. This threshold was chosen by hand using
  the broad ranges supplied in TASK.md, before any dev feedback.

These are mechanistic hypotheses, not established causal relationships or
directions recovered from the study. In particular, healthy-reference ratios
do not identify differences between the two nodule classes. Combining several
plausible pathways may provide ranking information while modest coefficients
and clipping reduce reliance on individual uncertain measurements.

## All dev results

Exactly 10 successful evaluations were used, each on the specified 104 dev
patients, including 30 adenocarcinomas. Values below preserve the evaluator's
reported precision. Accuracy, sensitivity, and specificity are proportions;
the last column is the percentage predicted positive using score > 0.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Turnover | 0.6860 | 0.7404 | 0.467 | 0.851 | 24.0% |
| 2 | Purine salvage | 0.6559 | 0.7212 | 0.400 | 0.851 | 22.1% |
| 3 | **Serum depletion — selected** | **0.7532** | **0.7692** | **0.567** | **0.851** | **26.9%** |
| 4 | Substrate consumption | 0.6302 | 0.6058 | 0.500 | 0.649 | 39.4% |
| 5 | Glycolysis dominant | 0.6901 | 0.6635 | 0.300 | 0.811 | 22.1% |
| 6 | Purine dominant | 0.6144 | 0.6442 | 0.600 | 0.662 | 41.3% |
| 7 | Lipid dominant | 0.7365 | 0.7692 | 0.567 | 0.851 | 26.9% |
| 8 | Oxidation overflow | 0.5081 | 0.6250 | 0.300 | 0.757 | 26.0% |
| 9 | Confirmed identities only | 0.7279 | 0.7212 | 0.433 | 0.838 | 24.0% |
| 10 | Serum depletion without clipping | 0.7428 | 0.7500 | 0.567 | 0.824 | 28.8% |

The selected model has the highest observed dev AUROC. Dev selection among
ten candidates can make this estimate optimistic. The hidden external test
set was not accessed or scored; its hospital and analytical batch differ.
The score is a ranking heuristic, not a calibrated malignancy probability.

## Verification

The supplied `python3 check.py` checks array shapes and synthetic inference.
`python3 run.py verify_model.py` checks exact equality between the final model
arrays and the archived evaluated candidate, deterministic finite outputs,
the clipping formula at its knots and in its tails, saturation, the zero
ecgonine contribution, and invariance to feature and class reordering.
All these checks use synthetic inputs only.

Both commands passed for the final artifact. The checker reported final
`weights.py` SHA-256 prefix `081081ce9e42`, shapes `W0=(2,27)` and `H=52`.
The verification script confirmed exact array equality to dev candidate 3
(archived source SHA-256 prefix `1f7fd0b77206`) and checked 281 synthetic
profiles. No additional dev evaluation was needed after simplifying the
selected candidate into the standalone final file.
