# Task: hand-write a model that flags a stiff liver (liver fibrosis) from routine blood tests

Write, by hand, the weights of a small model that scores how likely a U.S. adult is to have a stiff liver on
transient elastography, a non-invasive marker of liver fibrosis, from routine blood tests, body measures, age, sex and
diabetes status. The model is never trained: you set every weight yourself, from what you know about liver disease and
laboratory medicine.

## Data (you never see it)
- Participants aged 18 or over of the U.S. National Health and Nutrition Examination Survey (NHANES) who had a
  complete liver elastography exam (FibroScan, vibration-controlled transient elastography, in the NHANES mobile
  examination center) and whose age, AST, ALT, platelet count, albumin and BMI are recorded and who answered yes, no
  or borderline to the diabetes question below. NHANES defines a complete exam as one with a fasting time of at least
  3 hours, 10 or more complete stiffness measurements, and an interquartile range of the stiffness measurements below
  30% of their median.
- Label 1 (`lsm_8_or_more`): median liver stiffness of 8.0 kPa or more; label 0 (`lsm_below_8`): below 8.0 kPa.
  The 8.0 kPa threshold was chosen by the experimenter; NHANES states none. About 10% of the 2017-March 2020
  participants have label 1.
- Classes, in the order of `classes.txt`: 0 `lsm_below_8`, 1 `lsm_8_or_more`.
- Input: a vector `x` of 114 numbers per participant, in the order of `features.txt`:
  - `x[0]` to `x[3]`: `age` (years at screening; NHANES codes ages of 80 and over as 80), `male` (1 male, 0 female),
    `told_diabetes` and `told_borderline_diabetes`: the answer to NHANES's question whether a doctor or health
    professional ever told the participant (other than during pregnancy) that they have diabetes or sugar diabetes;
    `told_diabetes` is 1 for "yes", `told_borderline_diabetes` is 1 for "borderline", and both are 0 for "no".
  - `x[4]` to `x[58]`: the 55 laboratory and body measurements of the table, in its order and in the units of
    NHANES's description (U/L and IU/L are the same unit). `serum_glucose` is the glucose of the standard biochemistry
    profile; `fasting_glucose` was measured only in a fasting subsample of the participants.
  - `x[59]` to `x[113]`: one indicator per measurement, in the same order (`<name>_missing`): 1 if it was not
    made for the participant (the measurement then takes the value in the last column, a typical healthy adult value
    chosen by the experimenter), 0 if it was. Values are as NHANES released them, with no outlier removal or
    rounding; the only change is that a magnitude below 1e-30 is written as 0.

| index (value / indicator) | name | NHANES variable | NHANES description (unit) | value if not measured |
|---|---|---|---|---|
| 4 / 59 | ALT | LBXSATSI | Alanine Aminotransferase (ALT) (U/L) | 25 |
| 5 / 60 | albumin | LBXSAL | Albumin, refrigerated serum (g/dL) | 4.2 |
| 6 / 61 | ALP | LBXSAPSI | Alkaline Phosphatase (ALP) (IU/L) | 70 |
| 7 / 62 | AST | LBXSASSI | Aspartate Aminotransferase (AST) (U/L) | 25 |
| 8 / 63 | bicarbonate | LBXSC3SI | Bicarbonate (mmol/L) | 25 |
| 9 / 64 | BUN | LBXSBU | Blood Urea Nitrogen (mg/dL) | 14 |
| 10 / 65 | chloride | LBXSCLSI | Chloride (mmol/L) | 102 |
| 11 / 66 | CPK | LBXSCK | Creatine Phosphokinase (CPK) (IU/L) | 100 |
| 12 / 67 | creatinine | LBXSCR | Creatinine, refrigerated serum (mg/dL) | 0.9 |
| 13 / 68 | globulin | LBXSGB | Globulin (g/dL) | 2.8 |
| 14 / 69 | serum_glucose | LBXSGL | Glucose, refrigerated serum (mg/dL) | 95 |
| 15 / 70 | GGT | LBXSGTSI | Gamma Glutamyl Transferase (GGT) (IU/L) | 25 |
| 16 / 71 | iron | LBXSIR | Iron, refrigerated serum (ug/dL) | 90 |
| 17 / 72 | LDH | LBXSLDSI | Lactate Dehydrogenase (LDH) (IU/L) | 150 |
| 18 / 73 | osmolality | LBXSOSSI | Osmolality (mmol/Kg) | 280 |
| 19 / 74 | phosphorus | LBXSPH | Phosphorus (mg/dL) | 3.5 |
| 20 / 75 | potassium | LBXSKSI | Potassium (mmol/L) | 4.2 |
| 21 / 76 | sodium | LBXSNASI | Sodium (mmol/L) | 140 |
| 22 / 77 | total_bilirubin | LBXSTB | Total Bilirubin (mg/dL) | 0.6 |
| 23 / 78 | calcium | LBXSCA | Total Calcium (mg/dL) | 9.5 |
| 24 / 79 | cholesterol | LBXSCH | Cholesterol, refrigerated serum (mg/dL) | 180 |
| 25 / 80 | total_protein | LBXSTP | Total Protein (g/dL) | 7.0 |
| 26 / 81 | triglycerides | LBXSTR | Triglycerides, refrig serum (mg/dL) | 120 |
| 27 / 82 | uric_acid | LBXSUA | Uric acid (mg/dL) | 5.0 |
| 28 / 83 | WBC | LBXWBCSI | White blood cell count (1000 cells/uL) | 7.0 |
| 29 / 84 | lymphocyte_pct | LBXLYPCT | Lymphocyte percent (%) | 30 |
| 30 / 85 | monocyte_pct | LBXMOPCT | Monocyte percent (%) | 7 |
| 31 / 86 | neutrophil_pct | LBXNEPCT | Segmented neutrophils percent (%) | 60 |
| 32 / 87 | eosinophil_pct | LBXEOPCT | Eosinophils percent (%) | 2.5 |
| 33 / 88 | basophil_pct | LBXBAPCT | Basophils percent (%) | 0.5 |
| 34 / 89 | lymphocyte_count | LBDLYMNO | Lymphocyte number (1000 cells/uL) | 2.1 |
| 35 / 90 | monocyte_count | LBDMONO | Monocyte number (1000 cells/uL) | 0.5 |
| 36 / 91 | neutrophil_count | LBDNENO | Segmented neutrophils num (1000 cell/uL) | 4.2 |
| 37 / 92 | eosinophil_count | LBDEONO | Eosinophils number (1000 cells/uL) | 0.2 |
| 38 / 93 | basophil_count | LBDBANO | Basophils number (1000 cells/uL) | 0.05 |
| 39 / 94 | RBC | LBXRBCSI | Red blood cell count (million cells/uL) | 4.7 |
| 40 / 95 | hemoglobin | LBXHGB | Hemoglobin (g/dL) | 14.0 |
| 41 / 96 | hematocrit | LBXHCT | Hematocrit (%) | 42 |
| 42 / 97 | MCV | LBXMCVSI | Mean cell volume (fL) | 90 |
| 43 / 98 | MCHC | LBXMC | Mean Cell Hgb Conc. (g/dL) | 33.5 |
| 44 / 99 | MCH | LBXMCHSI | Mean cell hemoglobin (pg) | 30 |
| 45 / 100 | RDW | LBXRDW | Red cell distribution width (%) | 13 |
| 46 / 101 | platelets | LBXPLTSI | Platelet count (1000 cells/uL) | 250 |
| 47 / 102 | MPV | LBXMPSI | Mean platelet volume (fL) | 8.5 |
| 48 / 103 | nucleated_RBC | LBXNRBC | Nucleated red blood cells (/100 WBC) | 0 |
| 49 / 104 | HbA1c | LBXGH | Glycohemoglobin (%) | 5.4 |
| 50 / 105 | fasting_glucose | LBXGLU | Fasting Glucose (mg/dL) | 95 |
| 51 / 106 | weight | BMXWT | Weight (kg) | 70 |
| 52 / 107 | height | BMXHT | Standing Height (cm) | 170 |
| 53 / 108 | BMI | BMXBMI | Body Mass Index (kg/m**2) | 24 |
| 54 / 109 | upper_leg_length | BMXLEG | Upper Leg Length (cm) | 40 |
| 55 / 110 | upper_arm_length | BMXARML | Upper Arm Length (cm) | 37 |
| 56 / 111 | arm_circumference | BMXARMC | Arm Circumference (cm) | 31 |
| 57 / 112 | waist_circumference | BMXWAIST | Waist Circumference (cm) | 88 |
| 58 / 113 | hip_circumference | BMXHIP | Hip Circumference (cm) | 100 |

- Participants are not weighted (the NHANES survey weights are not used).
- The hidden test set is the next NHANES cycle, August 2021-August 2023: all 4,911 participants who meet
  the same criteria, 597 of them with label 1.
{{#dev}}
- A dev set of 1,431 participants from the 2017-March 2020 cycle (143 with label 1), disjoint from the test set, can be
  scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 114), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 114), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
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
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of the participants
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a positive prediction,
accuracy, sensitivity, specificity and the share predicted positive.
