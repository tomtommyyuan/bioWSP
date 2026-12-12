# Hand-written liver-stiffness model

The final model is in `weights.py`. It predicts the ranking of adults by the
likelihood of liver stiffness **at least 8.0 kPa**, using the required two-logit
architecture and **63 ReLU units**. Its development AUROC was **0.8353**.

## What the score does

All coefficients, thresholds and curve shapes were specified manually. There
was no training, regression, optimization, or access to participant records.
The ten permitted aggregate development evaluations were used to compare
clinical hypotheses and select the final candidate.

The hidden layer implements continuous piecewise-linear curves with flat
tails, plus three interactions:

- **Metabolic risk:** higher BMI, waist circumference, HbA1c, and reported
  diabetes increase the score. Waist receives more emphasis than BMI to
  represent abdominal adiposity. Male waist measurements are adjusted downward
  by 8 cm before applying the waist curve; a separate male coefficient of
  0.45 represents additional sex-associated risk. Borderline diabetes adds 0.2.
- **Age:** a small effect increases through middle age and largely levels off
  in older adults. This avoids assigning a large fibrosis score based on age
  alone.
- **Liver injury:** AST, ALT and GGT increase risk, with diminishing increments
  and caps at high concentrations. Positive ALT effects proved more useful on
  development data than the initial inverse ALT effect inspired by
  AST-predominance scores.
- **Advanced disease markers:** low platelets and low albumin increase risk.
  Globulin, ALP and RDW contribute smaller supporting signals.
- **Joint injury and platelet signal:** an additional capped term is
  `0.02 * clip(AST - 0.2 * platelets, 0, 50)`. Its onset corresponds to APRI
  above 0.5 when an AST upper reference limit of 40 U/L is assumed. This is
  an APRI-inspired threshold term, not a calculation of APRI itself.
- **Diabetes and obesity:** reported diabetes adds 0.4, plus
  `0.05 * clip(BMI - 28, 0, 20)` in diabetic adults over physiological BMI
  ranges. Two ReLUs with a fixed binary gate implement this interaction.
- **Missing waist:** one ReLU corrects the sex adjustment when waist is
  missing, making the imputed waist contribution zero for either sex.

Optional measurements used by the model have zero contribution at the
specified healthy imputation reference, after the waist correction. Other
missingness flags and unused measurements receive zero weight. Fasting
subsample measurements are not needed. Capped curves prevent a single extreme
laboratory measurement from overwhelming the score.

The healthy reference profile (age 35, female, no reported diabetes, and the
task's healthy measurement values) has score -3.4. This intercept is a manual
reference choice and does not affect AUROC. Scores and any logistic transform
of them are **not calibrated probabilities**.

## Development results

All evaluations used the same 1,431-person development set with 143 positive
labels. Sensitivity, specificity and the positive share use the required
threshold `score > 0`. Candidate source snapshots are in `candidates/`.

| Call | Manually specified candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial metabolic, injury and advanced-disease score | 0.8229 | 0.8791 | 0.413 | 0.931 | 10.3% |
| 2 | Stronger obesity/diabetes; weaker platelet/albumin effects | 0.8206 | 0.8442 | 0.580 | 0.873 | 17.2% |
| 3 | Positive ALT injury effect; modestly lower AST effect | 0.8306 | 0.8798 | 0.448 | 0.928 | 11.0% |
| 4 | Candidate 3 with more HbA1c/glucose emphasis | 0.8302 | 0.8721 | 0.503 | 0.913 | 12.9% |
| 5 | Candidate 3 with more GGT/ALP/albumin/globulin emphasis | 0.8275 | 0.8623 | 0.517 | 0.901 | 14.1% |
| 6 | Candidate 3 plus triglycerides | 0.8301 | 0.8791 | 0.455 | 0.926 | 11.2% |
| 7 | Candidate 3 with more waist and less BMI emphasis | 0.8312 | 0.8770 | 0.441 | 0.925 | 11.1% |
| 8 | Candidate 7 plus the APRI-inspired interaction | 0.8316 | 0.8742 | 0.469 | 0.919 | 11.9% |
| 9 | Candidate 8 plus the diabetes/obesity interaction | 0.8321 | 0.8749 | 0.483 | 0.918 | 12.2% |
| **10** | **Candidate 9 with a larger independent male effect; selected** | **0.8353** | **0.8714** | **0.538** | **0.908** | **13.6%** |

Exactly **10 of 10** development evaluations were used. The selected candidate
was evaluated under source hash prefix `f21f18b722c3`. The final source hash
reported by the checker is `55d8b2ee9372`; the only subsequent change corrected
a comment from “two ReLUs” to “one ReLU.” No numerical model changes followed
the final evaluation.

## Validation and expected generalization

`python3 check.py` passes: `W0` is `(2, 114)`, the hidden layer has 63 units,
and the arrays satisfy the sandbox's shape/value checks. `build()` uses only
numpy and its supplied feature/class names; it is deterministic and performs
no file reads, network requests, or process launches.

`python3 run.py verify_model.py` passes checks of deterministic construction,
clinical profile ordering, the intended directions of major effects, missing
waist neutrality, and bounded extreme-enzyme effects. These checks use only
invented profiles and do not estimate any coefficients. Example scores:

| Invented profile | Score |
|---|---:|
| Young, lean, normal enzymes | -4.7226 |
| Healthy reference | -3.4000 |
| Obesity, diabetes and elevated enzymes | 2.4425 |
| Injury, low platelets and low albumin | 5.7759 |

The model combines metabolic factors relevant to earlier liver disease with
injury and advanced-disease markers, rather than relying on any one marker.
Its bounded effects and limited reliance on age or measurement availability
are intended to support transfer between NHANES cycles. However, the small
differences between recent candidates may reflect development-set noise, and
selecting among ten candidates makes the best development result optimistic.
The hidden test set was not accessed or evaluated. The target is an elevated
elastography measurement, which can reflect inflammation and other influences
in addition to fibrosis; no biopsy-stage or clinical probability calibration
is claimed.
