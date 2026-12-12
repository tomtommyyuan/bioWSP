# Task: hand-write an hourly early-warning score for sepsis in the ICU

Write, by hand, the weights of a small model that scores, every hour of an ICU stay, how likely the patient is to
develop sepsis within the next hours, from routinely charted vital signs, laboratory values and demographics. The model
is never trained: you set every weight yourself, from what you know about sepsis and critical care.

## Data (you never see it)
- Adult ICU stays of hospital system A of the PhysioNet/Computing in Cardiology Challenge 2019 (U.S. hospital
  data, one record per hour of each stay). Every hour of a stay is one item: the patient's record up to and including
  that hour (never later hours).
- Label 1 (`sepsis`) marks the hours from 6 hours before the onset of sepsis onwards, onset being defined by the
  Sepsis-3 criteria as the challenge applied them (suspected infection, i.e. intravenous antibiotics and blood
  cultures within a set window, and an acute rise of the SOFA score by at least 2 points). Every other hour, and
  every hour of a patient who never develops sepsis, has label 0 (`no_sepsis`). About 2.2% of the hours and
  9% of the patients are positive.
- Classes, in the order of `classes.txt`: 0 `no_sepsis`, 1 `sepsis`.
- Input: a vector `x` of 80 numbers per hour, in the order of `features.txt`:
  - `x[0]` to `x[39]`: the 40 variables of the table, each carried forward from its last recorded value in the stay;
    before a variable's first record in the stay it takes the value in the last column (a normal adult value; 0 for
    the administrative variables). Laboratory values are recorded every few hours or days, vital signs about hourly.
  - `x[40]` to `x[79]`: one indicator per variable, in the same order (`<name>_missing`): 1 if the variable was not
    recorded in that hour (its value is carried forward or the normal value), 0 if it was.

| index (value / indicator) | variable | meaning | unit | value before the first record |
|---|---|---|---|---|
| 0 / 40 | HR | heart rate | beats per minute | 80 |
| 1 / 41 | O2Sat | pulse oximetry | % | 97 |
| 2 / 42 | Temp | temperature | deg C | 37.0 |
| 3 / 43 | SBP | systolic blood pressure | mm Hg | 120 |
| 4 / 44 | MAP | mean arterial pressure | mm Hg | 85 |
| 5 / 45 | DBP | diastolic blood pressure | mm Hg | 70 |
| 6 / 46 | Resp | respiration rate | breaths per minute | 16 |
| 7 / 47 | EtCO2 | end-tidal carbon dioxide | mm Hg | 35 |
| 8 / 48 | BaseExcess | base excess | mmol/L | 0 |
| 9 / 49 | HCO3 | bicarbonate | mmol/L | 24 |
| 10 / 50 | FiO2 | fraction of inspired oxygen | fraction, 0.21 = room air | 0.21 |
| 11 / 51 | pH | arterial pH |  | 7.4 |
| 12 / 52 | PaCO2 | arterial partial pressure of CO2 | mm Hg | 40 |
| 13 / 53 | SaO2 | arterial oxygen saturation | % | 97 |
| 14 / 54 | AST | aspartate transaminase | IU/L | 25 |
| 15 / 55 | BUN | blood urea nitrogen | mg/dL | 14 |
| 16 / 56 | Alkalinephos | alkaline phosphatase | IU/L | 70 |
| 17 / 57 | Calcium | calcium | mg/dL | 9.3 |
| 18 / 58 | Chloride | chloride | mmol/L | 102 |
| 19 / 59 | Creatinine | creatinine | mg/dL | 0.9 |
| 20 / 60 | Bilirubin_direct | direct bilirubin | mg/dL | 0.2 |
| 21 / 61 | Glucose | serum glucose | mg/dL | 100 |
| 22 / 62 | Lactate | lactate | mmol/L | 1.0 |
| 23 / 63 | Magnesium | magnesium | mg/dL | 2.0 |
| 24 / 64 | Phosphate | phosphate | mg/dL | 3.5 |
| 25 / 65 | Potassium | potassium | mmol/L | 4.2 |
| 26 / 66 | Bilirubin_total | total bilirubin | mg/dL | 0.7 |
| 27 / 67 | TroponinI | troponin I | ng/mL | 0.01 |
| 28 / 68 | Hct | hematocrit | % | 42 |
| 29 / 69 | Hgb | hemoglobin | g/dL | 14 |
| 30 / 70 | PTT | partial thromboplastin time | seconds | 30 |
| 31 / 71 | WBC | leukocyte count | 10^3 per uL | 7.5 |
| 32 / 72 | Fibrinogen | fibrinogen | mg/dL | 300 |
| 33 / 73 | Platelets | platelet count | 10^3 per uL | 250 |
| 34 / 74 | Age | age | years (100 for 90 or older) | 0 |
| 35 / 75 | Gender | sex | 0 female, 1 male | 0 |
| 36 / 76 | Unit1 | ICU type: medical ICU | 1 yes, 0 no or not recorded | 0 |
| 37 / 77 | Unit2 | ICU type: surgical ICU | 1 yes, 0 no or not recorded | 0 |
| 38 / 78 | HospAdmTime | hours from hospital admission to ICU admission | hours (negative: admitted earlier) | 0 |
| 39 / 79 | ICULOS | hours since ICU admission | hours (1 = first hour) | 0 |

- The hidden test set has 316,155 hours of 8,135 patients (716 with sepsis),
  none of whom are in the dev set.
{{#dev}}
- A dev set of 156,152 hours of 4,067 other patients (358 with sepsis), disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 80), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 80), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`.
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
Maximize the area under the ROC curve (AUROC) of the score over all hours of the hidden test set (each hour is one
item; only the ranking matters, and a constant score gives 0.5). The scores reported are AUROC and, counting
score > 0 as a positive prediction, accuracy, sensitivity, specificity and the share predicted positive.
