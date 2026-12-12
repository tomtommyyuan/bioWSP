# Hand-written hourly sepsis score

`weights.py` implements a deterministic, manually specified model using numpy.
Every coefficient is a fixed clinical judgment; no patient data, training,
fitting, optimization, or performance feedback was used. `build()` only builds
arrays from constants and the supplied feature and class names. It does not
read files, access the network, or start processes.

## Model

The `no_sepsis` logit is zero. The `sepsis` logit, and therefore the score, is

    -4.5 + clinical contributions + duration/age contributions
         + combined-pattern bonuses + current-measurement bonuses

There are 64 hidden ReLU units, with the required `W0`, `b`, `W1`, `b1`, and
`W2` arrays. Feature and class positions are resolved by name.

Twenty-eight bounded ramps use 56 hidden units. Each contributes

    amplitude * clip((value - start) / (end - start), 0, 1)

implemented exactly as a difference of two ReLUs. Descending endpoints encode
increasing risk as a measurement falls. Caps prevent a single extreme value
from increasing the score without limit. The largest contributions are:

| Finding | Ramp starts | Ramp reaches cap | Maximum contribution |
|---|---:|---:|---:|
| Fever, deg C | 37.2 | 39.2 | 1.60 |
| Tachypnea, breaths/min | 18 | 30 | 1.10 |
| Lactate elevation, mmol/L | 1.5 | 5 | 1.00 |
| Tachycardia, beats/min | 85 | 125 | 0.90 |
| Leukocytosis, thousands/uL | 10 | 24 | 0.80 |
| Hypothermia, deg C | 36 | 34.5 | 0.70 |
| Low MAP, mm Hg | 75 | 50 | 0.60 |
| Leukopenia, thousands/uL | 4 | 1 | 0.55 |
| Thrombocytopenia, thousands/uL | 150 | 50 | 0.55 |

Smaller contributions cover oxygenation/support, systolic pressure, renal and
hepatic abnormalities, acid-base changes, glucose extremes, prolonged PTT,
low hematocrit, and low calcium. Related abnormalities have modest individual
weights to limit double counting. Age adds at most 0.25 between 45 and 85
years; time in hospital before ICU admission adds at most 0.40 between one
and ten days. All endpoints and amplitudes are explicit in `weights.py`.

Four hidden units encode a piecewise linear ICU-duration prior: contributions
are 0, 0.75, 1.20, and 1.45 at hours 1, 24, 72, and 168, respectively, and
remain capped thereafter. This is an assumed prior for accumulating risk,
not an estimate of this dataset's time-dependent prevalence.

The remaining four units add two small bounded bonuses: one combines heart
rate, respiratory rate, and temperature; the other combines leukocyte count,
lactate, and low MAP. These projections favor combined abnormal patterns but
are not strict conjunctions: one sufficiently extreme component can activate
them. Their maximum contributions are 0.40 and 0.35.

Fourteen missingness indicators provide small bonuses for measurements
recorded in the current hour, totaling at most 0.66. Lactate measurement has
the largest individual bonus, 0.20. These weakly represent contemporaneous
assessment. Carried-forward values retain their full clinical contributions;
an absent current measurement is not interpreted as a normal result. Gender
and ICU unit identifiers have no direct effect.

## Rationale and limitations

Sepsis often combines inflammation, abnormal breathing and circulation, and
organ dysfunction. The model gives the greatest weight to those patterns,
including hypothermic and leukopenic presentations. Gradual ramps can detect
moderate abnormalities before severe thresholds are reached. Bounded
contributions should reduce sensitivity to extreme outliers, while duration
and measurement indicators add limited context.

These are plausible ranking rules, not learned associations. Noninfectious
critical illness can produce the same abnormalities. The supplied vector
does not provide trends, baseline organ function, treatment details, or the
time since each carried-forward measurement; the model cannot reconstruct
Sepsis-3 criteria or establish that deterioration is new. Measurement and
duration effects may reflect hospital workflow and may not generalize.

The score is not a calibrated probability. The -4.5 offset supplies a
conservative hand-set decision threshold for `score > 0`; changing a constant
offset does not change AUROC. Real-data AUROC, accuracy, sensitivity,
specificity, and predicted-positive share remain unknown.

## Verification

Both permitted checks passed:

- `python3 check.py`: accepted all array shapes and values and ran its
  synthetic forward passes; the model has 64 hidden units.
- `python3 run.py verify_model.py`: verified determinism, finite arrays and
  example outputs, feature/class reordering, intended risk directions,
  saturation, and retained effects of carried-forward abnormalities.

Illustrative synthetic scores, with age 65, ICU hour 24, and all current-hour
missingness indicators set to one unless stated otherwise:

| Constructed profile | Score |
|---|---:|
| Normal physiology | -3.6250 |
| Isolated fever | -2.5850 |
| Inflammatory pattern | -0.5312 |
| Inflammation with organ dysfunction | 1.3596 |
| Hypothermia and leukopenia with organ dysfunction | 0.8261 |
| Isolated chronic renal impairment | -2.9250 |
| Normal physiology, all variables currently measured | -2.9650 |

The exact constructed inputs are in `verify_model.py`. These checks validate
implementation behavior only; they are not evidence of predictive accuracy.
No weights were adjusted using their results.
