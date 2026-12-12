# Final model

`weights.py` implements `build(features, classes)` using NumPy. It returns `W0`,
`b`, `W1`, `b1`, and `W2`, with shapes `(2, 78)`, `(2,)`, `(47, 78)`, `(47,)`,
and `(2, 47)`. The survival-class logit is zero; the death-class logit is the
ranking score. Feature and class positions are resolved by name.

All coefficients, thresholds, and curve values were hand specified. There was
no training, regression, optimization, or access to individual real records.
The build function is deterministic and performs no file, network, or process
operations. Dev access consisted of the ten permitted aggregate evaluations.

## Why this model

Gestational age is the main predictor, represented by a piecewise linear curve
with a steep risk increase around the limit of viability, declining risk through
39 weeks, and a modest post-term increase. Birth weight enters through:

- A deficit below `145 * gestational_age_weeks - 2700` grams.
- An additional penalty for severe restriction below
  `75 * gestational_age_weeks - 1200` grams.
- Further risk below 750 and 500 grams, and modest risk above 4,500 grams.
- An adjustment for an unusually large infant paired with an extremely early
  gestational age, where the recorded measures may be discordant.

These are approximate expert rules, not estimated growth percentiles. They
distinguish prematurity from growth restriction and preserve strong risk for an
extremely small infant even when the gestational-age value looks ordinary.

Smaller modifiers describe prenatal care, maternal history and illness, infant
sex, plurality, presentation, delivery circumstances, and maternal transfer.
Prenatal visit adequacy and pregnancy weight gain are assessed relative to
pregnancy duration. Several numeric effects saturate to prevent extreme counts
from dominating. Steroid exposure and cesarean delivery have gestational-age
interactions. Maternal demographic and socioeconomic coefficients are small
conditional associations; the Black maternal race indicator also has a
gestational-age interaction. These and treatment coefficients express proposed
predictive associations, not causal effects or treatment recommendations.

The model uses only the supplied birth-time features. Some features have zero
weight because they are redundant or have an uncertain residual association
after gestational age and size are accounted for. The third-trimester smoking
item is unused, avoiding its gestational-age-dependent missingness pattern.

## Dev results

All evaluations used the supplied 200,000-birth 2022 dev set, with 755 neonatal
deaths (0.3775%). Values below reproduce the evaluator's displayed precision.
Sensitivity, specificity, and predicted-positive share use `score > 0`.

| Candidate | Change | AUROC | AUPRC | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 01 | Initial gestation/weight curves and clinical modifiers | 0.9241 | 0.4610 | 0.375 | 0.999 | 0.21% |
| 02 | Stronger delivery-complication and illness modifiers | 0.9217 | 0.4469 | 0.404 | 0.999 | 0.24% |
| 03 | More absolute-weight influence, less growth-deficit influence | 0.9223 | 0.4585 | 0.371 | 0.999 | 0.20% |
| 04 | More gestational-age influence and stronger growth deficit | 0.9249 | 0.4620 | 0.381 | 0.999 | 0.21% |
| 05 | Revised conditional prematurity and treatment modifiers | 0.9249 | 0.4578 | 0.354 | 1.000 | 0.18% |
| 06 | Candidate 04 with secondary modifiers halved | 0.9245 | 0.4706 | 0.384 | 0.999 | 0.21% |
| 07 | Candidate 06 retaining selected larger clinical modifiers | 0.9244 | 0.4679 | 0.412 | 0.999 | 0.24% |
| 08 | Gestation curve, growth deficit, and extreme-weight terms | 0.9254 | 0.4680 | 0.413 | 0.999 | 0.24% |
| 09 | Candidate 08 with revised maternal background modifiers | 0.9256 | 0.4672 | 0.409 | 0.999 | 0.24% |
| **10** | **Candidate 09 with extra severe growth-restriction risk** | **0.9256** | **0.4677** | **0.430** | **0.999** | **0.26%** |

Candidate 10 is the final model. It ties for the highest displayed AUROC and
has the higher AUPRC among those tied candidates. Candidate 06 has the highest
AUPRC overall, but AUROC is the stated selection objective. All ten candidates
are preserved in `candidate_01.py` through `candidate_10.py`.

The evaluated final `weights.py` SHA-256 prefix is `ad5496291034`. No dev
evaluations remain. Small differences between candidates are not evidence of
statistical significance; selection on this dev set can be optimistic. The
hidden 2023 test set was not evaluated. The score is not a calibrated clinical
probability, and specificity displayed as `1.000` is rounded.

## Validation

`python3 check.py` passed during development and for the final 47-unit model.
`python3 run.py review_model.py` passed its checks of exact array equality with
candidate 10, determinism, finite values, the hidden-unit limit, feature/class
reordering, and synthetic maturity, weight, and selected clinical directions.
Its synthetic cases contain no real records and were not used for fitting.
