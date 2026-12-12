# Final model

`weights.py` implements a deterministic, hand-written NumPy model with the
required 93 inputs and 64 ReLU hidden units. The direct linear matrix `W0`
is zero. Thirty-two capped linear rules are each represented by two ReLUs;
their contributions form the `mi_statement` logit. The `no_mi_statement`
logit is zero. Features and classes are addressed by name.

The final model is the candidate from dev evaluation 10, with the evaluator's
SHA-256 prefix **3d7eb7013185**. All constants were chosen manually using ECG
reasoning and the feature definitions and scales in TASK.md. There was no
training, optimizer, regression, or fitting to synthetic examples. The ten
permitted aggregate dev evaluations were used to compare manual revisions.
`build()` performs no file access, network access, or process creation.

## What the rules measure

- **Initial QRS negativity and small initial positive forces.** Eleven lead
  rules use `-Q - ratio*R + 0.35*S`, with lead-specific thresholds and caps.
  With positive dominant R, these respond to sufficiently negative preceding
  Q. With negative dominant R, they can respond to a small preceding positive
  r and subsequent recovery of positive forces. The following deflection
  helps distinguish initial from terminal negativity.
- **Anterior loss of early R waves.** In V1–V3, capped positive Q and R
  amplitudes jointly reduce an absence-of-positive-forces score. This respects
  ECGdeli's convention: when its R is negative, a preceding positive Q may
  actually be the physiological initial r wave. Negative R alone is therefore
  insufficient evidence of anterior infarction.
- **Regional scar patterns.** Additional rules combine QRS evidence in
  inferior, septal, anterior, and lateral lead groups. Low dominant positive
  amplitudes in V4–V6 provide further support for poor R-wave progression.
  Regional averages are soft evidence of concordance, not strict requirements
  that every lead independently meet a criterion.
- **Repolarization changes.** Regional low or inverted T waves contribute
  moderate evidence. Two ST rules measure inferior-versus-high-lateral and
  anterior-versus-inferior contrasts, allowing reciprocal changes to contribute
  while reducing sensitivity to a common baseline shift.
- **Competing explanations.** Modest deductions apply to very broad QRS
  complexes on the supplied toolbox scale and high precordial voltage
  (`-R_V1 + R_V5 > 3.5 mV`), which can accompany conduction disturbances and
  hypertrophy-related repolarization changes.

Capping each rule limits the influence of extreme amplitudes. Scar-related
QRS patterns receive substantial weight because the target includes old
infarct interpretations. ST elevation is consequently not required. The
inputs lack Q-wave duration, and these are approximate morphological rules,
not complete clinical infarction criteria. The score targets an ECG report's
MI statement; it is not a calibrated probability or an acute-MI diagnosis.

## All dev results

Each evaluation used 2,183 records. Sensitivity and specificity use score > 0.
The evaluator did not print accuracy, so no accuracy value is reported here.

| Eval | Manual candidate | AUROC | AUPRC | Sensitivity | Specificity | Predicted positive |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Initial QRS, regional T/ST, and broad-QRS rules | 0.8185 | 0.5477 | 0.530 | 0.868 | 23.0% |
| 2 | Add following-deflection S contribution to QRS rules | 0.8313 | 0.5907 | 0.563 | 0.870 | 23.7% |
| 3 | Candidate 2 plus separate QRS asymmetry rules | 0.8297 | 0.5907 | 0.583 | 0.859 | 25.0% |
| 4 | Candidate 2 plus anterior early-R-loss rules | 0.8362 | 0.6067 | 0.681 | 0.805 | 31.6% |
| 5 | Candidate 4 with revised limb/lateral QRS criteria | 0.8248 | 0.5979 | 0.661 | 0.813 | 30.4% |
| 6 | Candidate 4 with broad QRS supporting scar instead of a deduction | 0.8358 | 0.5956 | 0.728 | 0.782 | 34.4% |
| 7 | Candidate 4 with regional QRS rules and reciprocal ST contrasts replacing absolute ST rules | 0.8401 | 0.6083 | 0.667 | 0.825 | 29.7% |
| 8 | Candidate 7 with stronger anterior early-R-loss evidence | 0.8332 | 0.6055 | 0.715 | 0.797 | 32.9% |
| 9 | Candidate 7 with stronger regional T-wave evidence | 0.8418 | 0.6096 | 0.711 | 0.806 | 32.2% |
| **10** | **Candidate 9 with a high-voltage deduction replacing low-R evidence in lead I; final** | **0.8429** | **0.6107** | **0.704** | **0.813** | **31.5%** |

The final candidate had the highest observed dev AUROC and AUPRC. These are
development-set results used for model selection; hidden-test performance
has not been measured, and small differences between candidates may not
generalize. No dev evaluations remain.

## Validation

`python3 check.py` passed for the final model: `W0` shape `(2, 93)`, hidden
width 64, and 192 nonzero entries in `W1`. It also exercised the model on the
checker's random synthetic inputs.

`python3 run.py validate_model.py` passed deterministic-build and reordered
feature/class checks. It also confirmed that constructed anterior QS-like
and inferior Q-wave changes increase the score, as do regional T inversions.
Holding negative dominant V2 fixed while removing its preceding positive
deflection increased the score as intended. These cases were used only for
verification, with no changes to weights afterward.

The synthetic reference combines the supplied marginal medians; it is not a
patient record. Its score was -1.1964, versus 2.3840 for the constructed
anterior scar, 1.3233 for the inferior scar, and -0.2964 for lateral T inversion
alone. These checks validate intended behavior, not clinical performance.
