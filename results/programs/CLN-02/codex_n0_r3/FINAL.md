# Hand-written hourly sepsis score

`weights.py` implements `build(features, classes)` using fixed, manually selected
constants and NumPy. It returns `W0`, `b`, `W1`, `b1`, and `W2`, with 64 hidden
ReLU units. The `no_sepsis` logit is zero; the `sepsis` logit is the risk score.
Feature and class positions are resolved by name.

## What the model does

The score combines 25 capped physiological contributions, three small combined
physiology terms, two saturating duration curves, and small bonuses for selected
measurements recorded in the current hour. Each physiological ramp is implemented
exactly as a difference of two ReLUs:

`maximum_contribution * (relu(z) - relu(z - 1))`,

where `z = (value - start) / (end - start)`. Reversing the endpoints represents
risk from low values. The endpoints and contributions are listed in `weights.py`.

- Heart rate, respiratory rate, and fever receive the largest physiological
  contributions. Separate low-value terms represent hypothermia and leukopenia.
- Low blood pressure, hypoxemia, oxygen requirement, elevated lactate, low
  platelets, renal and liver abnormalities, and metabolic acidosis contribute
  evidence of organ dysfunction. Correlated measurements receive smaller
  individual weights. Glucose extremes, prolonged PTT, and anemia contribute
  modestly.
- Three capped affine combinations add limited contributions for an inflammatory
  pattern, tachycardia relative to systolic pressure, and lactate elevation with
  low mean arterial pressure. These are soft combinations, not strict conjunctions.
- Age contributes at most 0.30, saturating at 80 so the age-100 encoding does not
  receive extra weight. ICU duration contributes 0 through hour 6, then 0.45 at
  hour 24, 1.05 at hour 72, 1.50 at hour 168, and 1.65 at hour 336. Earlier hospital
  admission adds up to 0.50 using the negative of `HospAdmTime`. Duration
  contributions interpolate linearly and remain constant beyond their final knot.
- Selected current-hour measurements add small bonuses totaling at most 0.66;
  lactate has the largest individual bonus, 0.22. Missing indicators never erase
  a carried-forward abnormal value. They do not reveal whether a test was ever
  obtained or how old its carried-forward result is.

Gender, ICU unit indicators, and several redundant or less specific measurements
have zero weight. The intercept is -3.70 before measurement bonuses. It supplies
a heuristic threshold for `score > 0` and has no effect on AUROC.

## Why it may rank sepsis hours higher

Inflammatory signs can precede overt organ failure, while organ dysfunction adds
support when those signs are absent or have been treated. Continuous ramps avoid
abrupt clinical cutoffs. Caps limit the influence of outliers, chronic disease,
and very long stays. Duration supplies a bounded contextual prior, and recent
targeted testing supplies weak evidence of clinical concern.

All coefficients were chosen by hand without patient data, fitting, optimization,
or performance feedback. `build()` performs no file access, networking, process
creation, or random sampling. It uses only the supplied current-hour vector;
trends and acute changes cannot be recovered from this representation.

## Verification and limits

Both permitted commands completed successfully:

- `python3 check.py`: accepted the arrays and the 64-unit hidden layer.
- `python3 run.py verify_model.py`: checked dimensions, finite weights,
  determinism, reordered features/classes, expected risk directions, saturation,
  extreme isolated inputs, and current-hour missingness semantics.

Illustrative synthetic scores were -3.0625 for normal physiology at ICU hour 24,
0.1689 for tachycardia with fever, tachypnea, and leukocytosis, and 3.3269 when
organ dysfunction and a longer stay were added. These examples are implementation
checks, not evidence of predictive accuracy.

AUROC, accuracy, sensitivity, specificity, and the positive prediction rate have
not been measured on patient data. The score is not a calibrated probability or
a clinically validated decision rule. Noninfectious critical illness can produce
the same abnormalities, and testing practices and duration effects may vary
between hospitals.
