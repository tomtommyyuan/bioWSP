# Task: hand-write an in-hospital mortality score from the first 48 hours of an ICU stay

Write, by hand, the weights of a small model that scores how likely an adult ICU patient is to die in hospital, from
the descriptors, vital signs and laboratory values recorded in the first 48 hours of the ICU stay. The model is never
trained: you set every weight yourself, from what you know about critical care and severity of illness.

## Data (you never see it)
- ICU stays of the PhysioNet/Computing in Cardiology Challenge 2012. As the challenge describes them, the patients
  were adults admitted for a wide variety of reasons to cardiac, medical, surgical and trauma ICUs; stays of less than
  48 hours were excluded, and patients with do-not-resuscitate or comfort-measures-only orders were not. Each stay is
  one item.
- Label 1 (`in_hospital_death`): the patient died in hospital; label 0 (`survivor`): the patient survived the
  hospital stay. About 14% of the stays have label 1.
- Classes, in the order of `classes.txt`: 0 `survivor`, 1 `in_hospital_death`.
- Input: a vector `x` of 159 numbers per stay, in the order of `features.txt`:
  - `x[0]` to `x[10]`, recorded at ICU admission: `Age` (years), `Gender` (0 female, 1 male), `Height` (cm),
    `AdmissionWeight` (kg); `Gender_missing`, `Height_missing`, `AdmissionWeight_missing`, each 1 if that descriptor
    was not recorded (the value is then 0.5, 170 and 80, respectively) and 0 otherwise; the ICU type, one-hot:
    `ICUType_CCU` (coronary care unit), `ICUType_CSRU` (cardiac surgery recovery unit),
    `ICUType_MICU` (medical ICU), `ICUType_SICU` (surgical ICU).
  - `x[11]` to `x[121]`: for each of the 37 time series of the table, in its order, the minimum, maximum and last
    recorded value over the first 48 hours (`<name>_min`, `<name>_max`, `<name>_last`).
  - `x[122]` to `x[158]`: one indicator per time series, in the same order (`<name>_missing`): 1 if the
    variable was never recorded in the 48 hours (its three values are then the value in the last column, a normal
    adult value), 0 if it was.
- Values are in the units of the table, as the challenge recorded them. The challenge marks a missing value with -1
  and has no valid negative values, so negative entries count as not recorded; nothing else was cleaned, and, as the
  challenge says, occasional outliers should be expected. A variable may be recorded from hourly to daily or at
  irregular times; blood pressure may be recorded by more than one method at about the same time.

| index (min / max / last / indicator) | variable | meaning | unit | value if never recorded |
|---|---|---|---|---|
| 11 / 12 / 13 / 122 | Albumin | albumin | g/dL | 4.0 |
| 14 / 15 / 16 / 123 | ALP | alkaline phosphatase | IU/L | 70 |
| 17 / 18 / 19 / 124 | ALT | alanine transaminase | IU/L | 25 |
| 20 / 21 / 22 / 125 | AST | aspartate transaminase | IU/L | 25 |
| 23 / 24 / 25 / 126 | Bilirubin | bilirubin | mg/dL | 0.7 |
| 26 / 27 / 28 / 127 | BUN | blood urea nitrogen | mg/dL | 14 |
| 29 / 30 / 31 / 128 | Cholesterol | cholesterol | mg/dL | 180 |
| 32 / 33 / 34 / 129 | Creatinine | serum creatinine | mg/dL | 0.9 |
| 35 / 36 / 37 / 130 | DiasABP | invasive diastolic arterial blood pressure | mmHg | 70 |
| 38 / 39 / 40 / 131 | FiO2 | fractional inspired O2 | fraction, 0.21 = room air | 0.21 |
| 41 / 42 / 43 / 132 | GCS | Glasgow Coma Score | 3 to 15 | 15 |
| 44 / 45 / 46 / 133 | Glucose | serum glucose | mg/dL | 100 |
| 47 / 48 / 49 / 134 | HCO3 | serum bicarbonate | mmol/L | 24 |
| 50 / 51 / 52 / 135 | HCT | hematocrit | % | 42 |
| 53 / 54 / 55 / 136 | HR | heart rate | beats per minute | 80 |
| 56 / 57 / 58 / 137 | K | serum potassium | mEq/L | 4.2 |
| 59 / 60 / 61 / 138 | Lactate | lactate | mmol/L | 1.0 |
| 62 / 63 / 64 / 139 | Mg | serum magnesium | mg/dL | 2.0 |
| 65 / 66 / 67 / 140 | MAP | invasive mean arterial blood pressure | mmHg | 85 |
| 68 / 69 / 70 / 141 | MechVent | mechanical ventilation | 1 = yes (the files contain only the value 1) | 0 |
| 71 / 72 / 73 / 142 | Na | serum sodium | mEq/L | 140 |
| 74 / 75 / 76 / 143 | NIDiasABP | non-invasive diastolic arterial blood pressure | mmHg | 70 |
| 77 / 78 / 79 / 144 | NIMAP | non-invasive mean arterial blood pressure | mmHg | 85 |
| 80 / 81 / 82 / 145 | NISysABP | non-invasive systolic arterial blood pressure | mmHg | 120 |
| 83 / 84 / 85 / 146 | PaCO2 | partial pressure of arterial CO2 | mmHg | 40 |
| 86 / 87 / 88 / 147 | PaO2 | partial pressure of arterial O2 | mmHg | 95 |
| 89 / 90 / 91 / 148 | pH | arterial pH |  | 7.4 |
| 92 / 93 / 94 / 149 | Platelets | platelet count | cells/nL (= 10^3 per uL) | 250 |
| 95 / 96 / 97 / 150 | RespRate | respiration rate | breaths per minute | 16 |
| 98 / 99 / 100 / 151 | SaO2 | O2 saturation in hemoglobin | % | 97 |
| 101 / 102 / 103 / 152 | SysABP | invasive systolic arterial blood pressure | mmHg | 120 |
| 104 / 105 / 106 / 153 | Temp | temperature | deg C | 37.0 |
| 107 / 108 / 109 / 154 | TroponinI | troponin-I | ug/L | 0.01 |
| 110 / 111 / 112 / 155 | TroponinT | troponin-T | ug/L | 0.01 |
| 113 / 114 / 115 / 156 | Urine | urine output, per charted entry | mL | 60 |
| 116 / 117 / 118 / 157 | WBC | white blood cell count | cells/nL (= 10^3 per uL) | 7.5 |
| 119 / 120 / 121 / 158 | Weight | weight, as a time series (often measured hourly, for estimating fluid balance) | kg | 80 |

- The hidden test set is the challenge's set C: 4,000 stays, 585 of which ended in death in hospital.
{{#dev}}
- A dev set of 4,000 stays (the challenge's set B; 568 died in hospital), disjoint from the test set, can be scored
  with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 159), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 159), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.

## Goal
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of the stays
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a positive prediction,
accuracy, sensitivity, specificity and the share predicted positive.
