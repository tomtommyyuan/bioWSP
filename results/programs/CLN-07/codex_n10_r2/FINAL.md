# Hand-written hepatic steatosis model

The final model is `weights.py`, exposing `build(features, classes)`. It returns
NumPy arrays for the specified residual ReLU architecture, with 57 hidden units.
Class 0 has a zero logit; the class 1 logit is the steatosis ranking score.
Feature and class positions are looked up by name. The build function is
deterministic and does not read files, access the network, or start processes.

## Model and rationale

All coefficients and clinical breakpoints were specified manually. There was no
training, regression, optimizer, gradient computation, or fitting to synthetic
examples. Development feedback was used to compare ten manually specified
variants and select the highest reported AUROC.

- BMI and waist circumference represent overall and central adiposity. Waist
  is adjusted by one quarter of the height difference from 165 cm. Both curves
  have diminishing increments at large values and constant tails.
- Piecewise linear approximations to logarithms represent ALT, AST, GGT and
  triglycerides. The final enzyme contributions have coefficients 1.35 for
  log ALT, -0.80 for log AST and 0.30 for log GGT, each centered at 20 U/L.
  The ALT and AST terms favor ALT-predominant enzyme elevation. Triglycerides
  contribute 0.50 times a log-like curve centered at 100 mg/dL.
- Reported diabetes adds 0.45 and borderline diabetes adds 0.20. HbA1c,
  serum glucose and fasting-subsample glucose provide modest, bounded additional
  signals. The supplied missing HbA1c value of 5.4 and missing fasting glucose
  value of 95 produce exactly zero contributions from those curves. The
  fasting-subsample result has only a small contribution because fasting duration
  is not available.
- Age contributes less risk in adolescence, rises into later adulthood, and
  decreases slightly after age 65. Uric acid and WBC provide weak supplementary
  metabolic signals. Uric acid is adjusted downward by 1 mg/dL in males before
  scoring; there is no other independent sex coefficient.
- Unused measurements and all missingness indicators have zero weights.
  Bounded curves prevent extreme enzyme or lipid concentrations from dominating
  the score. No elastography information is used.

These terms capture the association of liver fat with adiposity, insulin
resistance, dyslipidemia and ALT-predominant liver enzyme elevation. The curve
shapes allow normal enzymes in someone with substantial metabolic risk and
limit the influence of extreme abnormalities with other possible causes.

## Development results

All evaluations used the supplied development set of 1,610 participants, including
604 positives. Exactly 10 scored calls were made. Accuracy and other threshold
metrics use score > 0. No hidden-test results were available.

| Call | Manual variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial clinical model | 0.8550 | 0.7665 | 0.798 | 0.748 | 45.7% |
| 2 | Initial model, adiposity contributions scaled by 1.35 | 0.8514 | 0.7615 | 0.816 | 0.729 | 47.6% |
| 3 | Initial model, adiposity contributions scaled by 0.75 | 0.8558 | 0.7646 | 0.767 | 0.763 | 43.5% |
| 4 | Call 3 with doubled age contribution | 0.8514 | 0.7609 | 0.767 | 0.757 | 43.9% |
| 5 | Call 3 with hip circumference adjustment to waist | 0.8551 | 0.7683 | 0.743 | 0.783 | 41.4% |
| 6 | Call 3 with weaker ALT and stronger GGT, triglycerides and glycemia | 0.8541 | 0.7547 | 0.791 | 0.733 | 46.4% |
| **7** | **Call 3 with stronger ALT/AST contrast; final model** | **0.8560** | **0.7658** | **0.763** | **0.767** | **43.2%** |
| 8 | Call 7 with weak hemoglobin and bilirubin terms | 0.8554 | 0.7571 | 0.767 | 0.751 | 44.3% |
| 9 | Call 7 with a flatter adult age contribution | 0.8559 | 0.7702 | 0.758 | 0.777 | 42.4% |
| 10 | Call 9 with stronger diabetes and HbA1c contributions | 0.8553 | 0.7634 | 0.773 | 0.757 | 44.2% |

The final file restores call 7 exactly, with SHA-256 prefix `26306b239f01`.
Its reported development AUROC is **0.8560**. Small differences between variants
are not evidence of a reliable population improvement, and choosing on this
development set can make the reported result optimistic. The score is a ranking
index, not a calibrated clinical probability; the intercept was hand-specified.

## Verification

`python3 check.py` validates the final arrays and runs the provided synthetic
checks. `python3 run.py verify_model.py` checks determinism, finite weights,
feature and class reordering, intended risk directions, saturation, ignored
inputs, ordering of fictional clinical profiles, and the exact final file hash.
Synthetic profiles are used solely for implementation checks, never to derive
or fit coefficients.

Both verification commands passed on the restored final model. Its complete
SHA-256 is `26306b239f01a61073d4a3d6cfb64a741347636959f2cee538fb386d980fdc88`.
