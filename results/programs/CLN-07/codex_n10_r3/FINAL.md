# Final handwritten hepatic-steatosis model

The final model is `weights.py`, evaluated as source SHA256 prefix
`4080a9ae114f`. Its development AUROC was **0.8551**, the highest of the ten
permitted evaluations. Development accuracy was **0.7609**, sensitivity
**0.737**, specificity **0.775**, and the share predicted positive **41.7%**,
using score > 0. The hidden test set was not accessed.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays implementing the
specified affine-plus-ReLU architecture, with **56 hidden units**. The negative
class logit is zero; the positive class logit is the risk score. Features and
classes are resolved by name. Building the weights requires no files, network,
processes, participant data, or random numbers.

The model emphasizes adiposity and metabolic dysfunction, the principal routine
clinical signals of hepatic fat accumulation. Its main centered linear terms
are:

| Input | Coefficient | Reference value |
|---|---:|---:|
| BMI | 0.11 | 28 |
| Waist circumference | 0.0725 | 96 cm |
| Hip circumference | -0.015 | 103 cm |
| Height | -0.012 | 166 cm |
| Male | 0.18 | 0 |
| Reported diabetes | 0.425 | 0 |
| Reported borderline diabetes | 0.16 | 0 |

Waist size reflects central adiposity; BMI adds overall adiposity information.
The modest hip and height adjustments distinguish abdominal enlargement from
larger body size and peripheral fat distribution.

Additional terms approximate logarithms by continuous linear splines:
`0.55 log(TG/110) + 0.325 log(GGT/20) + 1.1 log(ALT/20)
- 0.55 log(AST/22)`. Each function is held constant beyond its outer knots.
Triglycerides and GGT supply metabolic and hepatic signals. ALT receives more
weight; the conditional negative AST term emphasizes ALT-predominant enzyme
patterns. It does not imply that elevated AST is generally healthy. Logarithmic
effects and endpoint caps prevent extreme enzyme or triglyceride values from
dominating the score.

Separate capped splines add moderate effects for HbA1c, serum glucose and uric
acid. These support the insulin-resistance signal while limiting repeated
counting of severe hyperglycemia. The age term starts lower in adolescence,
rises into middle age and declines slightly at older ages. This is a
hand-specified accommodation for the survey's inclusion of adolescents, not a
pediatric calibration. Fasting glucose is unused because it is available only
in a subsample and fasting duration is unavailable. Other unused measurements
have exactly zero weight.

Hip-circumference and HbA1c missing indicators cancel their imputation offsets,
so missing measurements contribute the same as their reference values. The
baseline constant is `log(0.3/0.7)`, chosen as an approximate clinical anchor
for an overweight adult with fairly normal metabolic markers. It does not
affect ranking. Neither the score nor its sigmoid is a validated probability.

## Manual development and observed results

Every coefficient and knot was specified by hand from clinical reasoning or
the known Fatty Liver Index formula. There was no training, optimization,
regression, or fitting on real or synthetic records. Only the allowed
aggregate development feedback was used to compare manually specified
alternatives. The final specification equally averages the score effects of
candidates 2 and 6, with the baseline and missing-value adjustments described
above. The mixing weight was fixed at one half, not estimated.

All **10 of 10** development calls were used; each evaluated 1,610 participants.

| Call | Specification | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Published FLI coefficients with spline logarithms | 0.8439 | 0.7503 | 0.825 | 0.706 | 49.3% |
| 2 | Adiposity, liver injury, age, glycemia, uric acid | 0.8541 | 0.7596 | 0.816 | 0.726 | 47.8% |
| 3 | More waist emphasis, less BMI, stronger height adjustment | 0.8537 | 0.7621 | 0.823 | 0.726 | 48.0% |
| 4 | Candidate 2 with stronger age and glycemic effects | 0.8541 | 0.7584 | 0.831 | 0.715 | 49.0% |
| 5 | Candidate 4 with stronger ALT/AST and weaker TG/GGT effects | 0.8544 | 0.7528 | 0.815 | 0.716 | 48.3% |
| 6 | Candidate 5 with waist/hip distribution adjustment | 0.8545 | 0.7516 | 0.820 | 0.711 | 48.8% |
| 7 | Candidate 6 with shallower slopes in severe obesity | 0.8537 | 0.7522 | 0.818 | 0.713 | 48.6% |
| 8 | Candidate 6 with an age-by-sex menopause approximation | 0.8536 | 0.7429 | 0.848 | 0.680 | 51.8% |
| 9 | Candidate 6 with stronger uric acid, added WBC, revised baseline | 0.8528 | 0.7658 | 0.747 | 0.777 | 41.9% |
| **10** | **Equal blend of 2 and 6; final adjustments** | **0.8551** | **0.7609** | **0.737** | **0.775** | **41.7%** |

The final AUROC exceeds the initial FLI approximation by 0.0112 on development.
Differences among the augmented candidates are small; selecting among them
using the same dev set can yield optimistic comparisons. No confidence
intervals or subgroup results were available, and hidden-test performance
remains unknown.

## Verification

- `python3 check.py` passed for the final, unchanged evaluated source:
  `W0 (2,114)`, `b (2,)`, `W1 (56,114)`, `b1 (56,)`, `W2 (2,56)`.
- `python3 run.py validate_model.py` passed 192 synthetic spline boundary and
  endpoint comparisons against a direct interpolation implementation. It also
  checked finite deterministic arrays, input/class reordering, missing-value
  neutrality, and expected directional effects.
- Illustrative synthetic scores were -3.9007 for a lean adult with favorable
  markers, -0.8636 for the reference adult, and 4.0121 for central obesity with
  diabetes and elevated ALT. These were implementation checks, not fitting data.

`dev_results.md` records the evaluation history and source hashes. Saved
`candidate_*.py` files preserve the intermediate augmented specifications.
