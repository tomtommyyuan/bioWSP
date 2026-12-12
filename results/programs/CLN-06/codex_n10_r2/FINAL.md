The final model is in `weights.py`. Its `build(features, classes)` returns NumPy
arrays for the specified linear-plus-ReLU architecture: `W0` is `(2, 78)`, `b` is
`(2,)`, `W1` is `(49, 78)`, `b1` is `(49,)`, and `W2` is `(2, 49)`. The survivor
logit is zero; the death logit is the risk score. Feature and class positions are
resolved by name. All weights are explicit hand-written constants or arithmetic
combinations of those constants. The builder is deterministic and performs no
file access, network access, process execution, training, or fitting.

Gestational age and birth weight supply the main risk signal. Piecewise linear
curves increase risk progressively more steeply toward extreme prematurity and
extremely low birth weight. The selected version emphasizes gestational maturity,
including a distinct increase at 37–38 completed weeks and a modest post-term
increase. Birth-weight risk rises below 3500 grams, steepens at lower thresholds,
and has a small high-weight penalty. An additional hinge penalizes weight below
the approximate gestation-dependent envelope `170 * weeks - 3800` grams. This is
a rough growth-restriction signal, not an estimated fetal-growth percentile.

Smaller contributions represent maternal conditions, prenatal care, smoking,
pregnancy history, presentation, delivery circumstances, infant sex, plurality,
and background associations. Prenatal visit shortfall depends on gestational age
so that early delivery alone does not imply the same care shortfall as a term
delivery with equally few visits. Several continuous effects saturate to prevent
extreme values from dominating. Features without a sufficiently clear additional
association receive zero weight.

Four binary-by-gestation interactions change the associations of antenatal
steroids, cesarean delivery, induction, and maternal non-Hispanic Black grouping
between very preterm and later births. Their coefficients represent conditional
predictive judgments, not causal effects or biological interpretations of race.
Treatment and delivery circumstances can mark both clinical risk and care received.

This structure is expected to rank well because extreme prematurity and small
birth size dominate neonatal mortality, while the smaller terms distinguish
infants with similar maturity and weight. The intercept is hand-set to -7.10;
the score is not a validated or fitted probability. Unobserved congenital anomalies
and other unavailable infant findings limit what can be predicted from these inputs.

All ten permitted development evaluations were used. Each candidate was changed
by hand; no optimizer, regression, gradient calculation, or per-record development
data was used. Candidate 10 was retained because it had the highest reported AUROC,
the specified selection objective. Its evaluated `weights.py` SHA-256 prefix is
`f7a94e7af090`. No model changes were made after that evaluation.

| Evaluation | Hand-specified comparison | AUROC | AUPRC | Sensitivity | Specificity | Predicted death |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial maturity, weight, and conditional context model | 0.9203 | 0.4631 | 0.364 | 0.999 | 0.19% |
| 2 | Early-term risk and stronger delivery-context associations | 0.9230 | 0.4554 | 0.416 | 0.999 | 0.25% |
| 3 | Version 2 with stronger growth-restriction and capped weight/gestation-discordance terms | 0.9227 | 0.4514 | 0.417 | 0.999 | 0.26% |
| 4 | Version 2 with additional preterm context interactions and revised treatment interactions | 0.9223 | 0.4555 | 0.375 | 0.999 | 0.20% |
| 5 | Version 2 with greater gestational-age and smaller birth-weight contributions | 0.9238 | 0.4582 | 0.458 | 0.999 | 0.30% |
| 6 | Version 2 with smaller gestational-age and greater birth-weight contributions | 0.9228 | 0.4576 | 0.494 | 0.998 | 0.38% |
| 7 | Version 5 with stronger care and delivery-setting adjustments | 0.9205 | 0.4539 | 0.448 | 0.999 | 0.29% |
| 8 | Version 5 without race/ethnicity, nativity, education, WIC, and payer associations | 0.9217 | 0.4593 | 0.460 | 0.999 | 0.30% |
| 9 | Version 5 with an extra, saturating moderately-low-weight penalty | 0.9232 | 0.4578 | 0.522 | 0.998 | 0.44% |
| **10 (final)** | **Version 5 with sharper early-term and modest additional post-term risk** | **0.9245** | **0.4584** | **0.489** | **0.998** | **0.35%** |

These are the evaluator's rounded results on 200,000 development births, including
755 neonatal deaths (0.3775%). Sensitivity, specificity, and predicted-death share
use `score > 0`. The initial version had the highest AUPRC, but AUROC determined
the final choice. These development comparisons do not establish performance on
the hidden 2023 cohort, and small differences may not generalize.

Validation uses only the permitted commands. `python3 check.py` checks the builder,
shapes, finite weights, and random synthetic inputs. `python3 run.py inspect_model.py`
checks determinism, dimensions, finite values, decreasing risk as low birth weight
increases, ordering across constructed maturity/weight examples, selected clinical
comparisons, and invariance to reordering feature and class names. It reads only
the local feature and class lists and uses no real birth records.
Both validation commands passed for the final model, including the SHA-256 match
to development evaluation 10.
