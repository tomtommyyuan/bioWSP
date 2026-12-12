# Final model

`weights.py` contains the final deterministic NumPy `build(features, classes)`.
It returns the required two-class linear weights and a 15-unit ReLU layer.
Every coefficient and threshold was specified by hand. No training records,
individual development records, optimizers, regression, or fitted parameters
were used. Development feedback was limited to the ten permitted aggregate
evaluations below, used to select among manually specified models.

The score combines pre-pregnancy diabetes and hypertension, low and high BMI,
prior losses, missing-information indicators, and small interactions between
prior losses and prior live births. Class and feature positions are resolved
by name. The negative-class logit is zero; the positive-class intercept is
-4.2, which does not affect AUROC. Scores are intended for ranking and are not
validated probabilities or a clinical decision rule.

## Hand-written effects

| Factor | Contribution to the positive-class score |
|---|---|
| Pre-pregnancy diabetes | Approximately +1.00 for present versus absent |
| Pre-pregnancy hypertension | Approximately +1.30 for present versus absent |
| Low BMI | +0.25 per standardized unit below -1.25 |
| High BMI | Increases from zero at standardized BMI 0 to +0.48 at 3; capped thereafter |
| Prior fetal deaths | +0.80 at approximately one death, another +0.30 at two; capped thereafter |
| Prior other terminations | +0.30 at approximately one, another +0.30 by three; capped thereafter |
| Losses relative to prior live births | Up to +0.20 separately for each loss type when its approximate count exceeds the prior-live-birth count |
| Missing BMI | +0.50 |
| Missing reproductive-history fields | +0.15 per field |
| Missing diabetes or hypertension indicators | +0.25 per field |

Count conversions use the rounded standardized reference values supplied in
`TASK.md`: prior-live-birth count approximately `(x + 0.85) / 0.75`, prior-death
count `(x + 0.08) / 5.90`, and prior-termination count `(x + 0.48) / 1.45`.
Each interaction is 0.20 times the excess loss count clipped to [0, 1].
Missing measurements suppress their nonlinear contributions; interactions
are also suppressed when either relevant history field is missing.

Age has no direct effect in the selected model. Prior live births affect only
the loss-history interactions. Trials with direct age and parity effects had
lower development AUROC.

Diabetes and hypertension can increase respiratory morbidity through fetal
effects and early delivery. BMI extremes and adverse reproductive history
can mark elevated preterm-birth risk. Capping history effects avoids assigning
unlimited risk to large counts. The interactions represent a modest extra
penalty for losses without a comparable history of successful births.
Missingness penalties are hypotheses about incomplete antepartum information
and care patterns, rather than biological effects; they may vary by year or
reporting practice.

## Development results

All evaluations used the supplied 2023 development set: 35,702 births,
including 796 positives. Descriptions identify cumulative changes from the
referenced candidate, not fitted estimates.

| Call | Hand-written candidate | AUROC | Accuracy |
|---|---|---:|---:|
| 1 | Initial chronic-condition, age, BMI, and reproductive-history model | 0.5718 | 0.9777 |
| 2 | Candidate 1 with modest missingness penalties | 0.5790 | 0.9777 |
| 3 | Candidate 2 with stronger history effects and a small linear age effect | 0.5807 | 0.9777 |
| 4 | Candidate 3 with stronger chronic-condition effects and a broader BMI penalty | 0.5799 | 0.9776 |
| 5 | Candidate 3 with no linear age effect and broader young-age/low-BMI penalties | 0.5783 | 0.9777 |
| 6 | Candidate 3 with stronger missingness penalties | 0.5804 | 0.9777 |
| 7 | Candidate 3 with an increasing parity effect replacing the nulliparity penalty | 0.5794 | 0.9777 |
| 8 | Candidate 7 with direct age and parity effects removed | 0.5881 | 0.9777 |
| 9 | Candidate 8 with the increasing BMI penalty starting at -0.80 | 0.5857 | 0.9777 |
| **10** | **Candidate 8 with capped loss-versus-live-birth interactions; selected** | **0.5892** | **0.9777** |

Reported sensitivity was 0.000 and specificity was 1.000, to the evaluator's
printed precision, for every call. High accuracy largely reflects class
imbalance; AUROC was the selection criterion. Differences between these
aggregate scores do not establish statistical significance. The 2024 test
set was not accessed, and its performance is unknown.

## Validation

- `python3 check.py` passed for the final model: W0 (2, 13), hidden width 15.
- `python3 run.py verify.py` passed constructed-example checks for risk
  direction, loss-history interactions, missing BMI, effect caps,
  determinism, and reordered feature/class names. No real records were used.
- After call 10, seven hidden units with exactly zero output weights were
  removed. This leaves its mathematical score unchanged. The evaluated
  source hash prefix was `e08f99081f65`; the final checked source hash prefix
  is `8e9f2994e44e`.
- Exactly 10 development evaluations were used; none remain.
