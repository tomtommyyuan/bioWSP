# Final model

`weights.py` contains the hand-written **08_prolonged_exposure** model. Its
development AUROC was **0.7485**, tied for the best reported result across ten
manual designs. It was selected over the interaction variant because it uses
60 rather than 64 hidden units. The final source matches the evaluated
version, with SHA-256 prefix `decffe28c3e1`.

## How it works

The no-sepsis logit is zero. The sepsis logit is a constant of -4.5 plus 30
bounded clinical and duration contributions, medical/surgical ICU offsets,
and small bonuses for selected measurements recorded in the current hour.
Every bounded contribution has the form

`weight * clip((value - normal) / (severe - normal), 0, 1)`.

Two ReLU units implement each contribution exactly. Reversing the normal and
severe endpoints handles low values. The arrays have shapes `W0=(2,80)`,
`b=(2,)`, `W1=(60,80)`, `b1=(60,)`, and `W2=(2,60)` for the supplied feature
and class lists. Name-based indexing also supports reordered lists.

The main contributions are:

- Inflammation: fever, tachycardia, tachypnea, leukocytosis, leukopenia, and
  hypothermia. Fever contributes up to 3 points, respiratory rate up to 2,
  and heart rate up to 1.5.
- Perfusion and organ dysfunction: hypotension, oxygenation abnormalities,
  lactate, BUN, creatinine, bilirubin, platelets, acid-base measurements, and
  smaller contributions from glucose, AST, PTT, and hematocrit. Correlated
  and nonspecific abnormalities receive modest weights.
- Context: age, hospital time before ICU admission, and ICU type. ICU
  duration contributes progressively across 6–24, 24–72, 72–168, 168–336,
  and 336–720 hours, with respective increases of 0.5, 1.5, 2.5, 1.5, and
  1 point. All duration effects eventually plateau.
- Current measurements: small bonuses for lactate, temperature, WBC,
  creatinine, bilirubin, pH, and FiO2 being measured this hour. A missing
  flag is interpreted only as absence of a current-hour measurement; it
  does not mean the carried-forward value has never been measured.

These features reflect inflammatory physiology and organ dysfunction, while
bounded contributions prevent an extreme value from dominating the score.
Duration provides context for prolonged critical illness and hospital-acquired
infection. It also matches this benchmark's outcome definition: labels remain
positive after sepsis onset, so the task includes established sepsis as well
as the six hours before onset.

## Development results

Every evaluation used the same 156,152 development hours. Sensitivity and
specificity below use the task's fixed threshold, `score > 0`.

| Call | Manual design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Clinical baseline | 0.7068 | 0.9668 | 0.062 | 0.987 | 1.4% |
| 2 | Stronger duration effects | 0.7192 | 0.9435 | 0.213 | 0.960 | 4.4% |
| 3 | More emphasis on inflammation | 0.7261 | 0.8981 | 0.356 | 0.910 | 9.6% |
| 4 | ICU type and revised duration curve | 0.7302 | 0.8353 | 0.470 | 0.843 | 16.3% |
| 5 | Larger current-measurement bonuses | 0.7283 | 0.7827 | 0.545 | 0.788 | 21.9% |
| 6 | Broader temperature response | 0.7267 | 0.6702 | 0.670 | 0.670 | 33.7% |
| 7 | More emphasis on later ICU days | 0.7470 | 0.8655 | 0.442 | 0.875 | 13.2% |
| **8** | **Prolonged ICU exposure; selected** | **0.7485** | **0.8643** | **0.457** | **0.873** | **13.4%** |
| 9 | Added joint clinical stress terms | 0.7485 | 0.8620 | 0.459 | 0.871 | 13.6% |
| 10 | More emphasis on persistent organ dysfunction | 0.7432 | 0.8400 | 0.493 | 0.848 | 16.0% |

All ten allowed development evaluations were used. No patient records were
read, no weights were trained or fitted, and no optimizer, regression, or
gradient procedure was used. Each variant was manually specified from
clinical reasoning; aggregate development metrics were used to compare
variants and choose the final model. The evaluation history is also recorded
in `development_results.md`.

## Verification and limits

The model passed `python3 check.py` and the synthetic checks in
`python3 run.py review_model.py`, including deterministic construction,
finite outputs, expected ordering of representative clinical scenarios,
and invariance to reordered features and classes. `build()` uses NumPy and
constants only; it performs no file access, network access, or process calls.

The score is an uncalibrated ranking, not an estimated sepsis probability.
The zero threshold was not calibrated. A single carried-forward vector cannot
recover trends, distinguish acute from chronic organ dysfunction reliably,
or determine how long ago a laboratory value was measured. Strong duration
effects can elevate scores in long stable stays. ICU type and measurement
patterns may not transfer to other hospitals. Selection among ten designs can
make the development result optimistic; hidden-test performance is unknown.
