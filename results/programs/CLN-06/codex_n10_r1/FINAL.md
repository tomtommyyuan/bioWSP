# Hand-written neonatal mortality model

The final `weights.py` implements `build(features, classes)` with NumPy arrays
`W0` (2, 78), `b` (2,), `W1` (49, 78), `b1` (49,), and `W2` (2, 49).
The no-death logit is zero; the neonatal-death logit is the ranking score.
Feature and class positions are resolved by name. Construction is deterministic
and performs no file access, network access, or process execution.

All coefficients and breakpoints were specified by hand. No training records,
individual development records, labels, optimizers, regressions, or parameter
fitting were used. The permitted aggregate development evaluations were used to
compare ten manually specified epidemiologic hypotheses and select the final
candidate.

## What the model does

- Gestational age supplies the largest maturity-related gradient. A continuous
  piecewise-linear curve rises sharply below viability and at extremely preterm
  gestations, assigns smaller increases to late-preterm and early-term birth,
  and has a modest post-term increase.
- Birth weight supplies a separate nonlinear gradient, steepest at very low
  weights. It is approximately flat at 3500–4000 g and rises slightly for very
  large infants. Both maturity and weight are partial effects, to limit double
  counting of prematurity.
- Two joint gestation/weight hinges increase risk for infants small relative to
  gestation. The approximate lower growth boundary is `190 * weeks - 4420`
  grams, mainly useful in later gestation. This distinguishes a small term
  infant from an appropriately sized preterm infant.
- Smaller effects represent sex, maternal age, pregnancy history, diabetes,
  infection, care, transfer, presentation, and delivery circumstances. Prenatal
  visit shortfall is measured against a rough expectation depending on gestation
  and when care began, and its contribution is capped.
- Steroid, cesarean, and induction associations vary with gestation. An additional
  interaction marks spontaneous vaginal breech delivery. These are predictive
  associations conditional on the other inputs, not estimated treatment effects.
- Weakly supported predictors have zero coefficients, including all race/origin
  indicators. Most demographic effects are deliberately small after accounting
  for maturity, size, and recorded clinical circumstances.

Immaturity and very low birth weight account for a large fraction of neonatal
mortality. Growth restriction and birth circumstances provide additional ranking
information when maturity alone cannot distinguish infants. These relationships
should remain informative in the following birth cohort, although hidden-test
performance has not been observed. The intercept is a hand-set rare-event baseline;
the score and its sigmoid have not been calibrated as individual probabilities.

## Development results

Exactly 10 development evaluations were used, each on the supplied 200,000-birth
development set. Values below are reported at the evaluator's printed precision.
Sensitivity and specificity use `score > 0`; the last column is the percentage
of births predicted positive. Constant-score AUPRC was reported as 0.0038.

| Call | Candidate | AUROC | AUPRC | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial maturity, weight, and clinical model | 0.9206 | 0.4651 | 0.393 | 0.999 | 0.22% |
| 2 | Added growth restriction and stronger near-term maturity gradient | 0.9223 | 0.4662 | 0.397 | 0.999 | 0.22% |
| 3 | Stronger delivery-context effects and conditional multiple-birth adjustment | 0.9204 | 0.4590 | 0.415 | 0.999 | 0.24% |
| 4 | Restored smaller clinical effects; revised near-term maturity and weight curves | 0.9225 | 0.4652 | 0.397 | 0.999 | 0.22% |
| 5 | Greater weight contribution, smaller gestational-age contribution | 0.9209 | 0.4632 | 0.407 | 0.999 | 0.23% |
| **6** | **Greater gestational-age contribution, smaller weight contribution; final** | **0.9233** | **0.4663** | **0.392** | **0.999** | **0.22%** |
| 7 | Further emphasis on gestational age | 0.9233 | 0.4662 | 0.385 | 0.999 | 0.21% |
| 8 | Candidate 6 with stronger very-preterm care interactions | 0.9227 | 0.4596 | 0.358 | 1.000 | 0.18% |
| 9 | Candidate 6 with all secondary effects halved | 0.9226 | 0.4675 | 0.399 | 0.999 | 0.21% |
| 10 | Candidate 6 with absolute visit-count curve and revised care/history effects | 0.9231 | 0.4663 | 0.417 | 0.999 | 0.24% |

Candidate 6 was retained: it tied candidate 7 for the highest printed AUROC and
had slightly higher AUPRC. Candidate 9's higher AUPRC did not take precedence over
the stated AUROC objective. These small differences on a reused development set
are not evidence of a statistically established advantage.

## Verification

`python3 check.py` passed for every evaluated candidate. The final model was
restored to candidate 6 and checked again; its SHA-256 prefix is
`055e3c77bbe6`, matching the evaluated candidate. `python3 run.py synthetic_check.py`
checks deterministic construction, finite scores for illustrative birth cases,
monotonic weight effects up to 3500 g at several gestations, and increased risk
with absent prenatal care. All these checks use synthetic inputs only.
