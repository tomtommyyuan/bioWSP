# Task: hand-write a model that flags a fatty liver from routine blood tests and body measures

Write, by hand, the weights of a small model that scores how likely a person is to have hepatic steatosis (a fatty
liver), as shown by the ultrasound attenuation measured in a liver elastography exam, from routine blood tests, body
measures, age, sex and reported diabetes status. The model is never trained: you set every weight yourself, from
what you know about fatty liver disease and laboratory medicine.

## Data (you never see it)
- Participants of the U.S. National Health and Nutrition Examination Survey (NHANES), 2017-March 2020, who had a
  complete liver ultrasound transient elastography exam in the survey's mobile examination center (FibroScan model
  502 V2 Touch with a medium or an extra-large probe). The exam was offered to participants aged 12 or over and was
  not done in participants who were or might be pregnant, could not lie on the exam table, had an implanted
  electronic medical device, or had a bandage or lesion where the measurements are taken. NHANES calls an exam
  complete if the participant had fasted for at least 3 hours, 10 or more complete stiffness measurements were
  obtained, and the interquartile range of the stiffness measurements was below 30% of their median.
- One item is one participant. Kept are the participants with a complete exam and a recorded attenuation value whose
  ALT, AST, GGT, triglycerides, BMI and waist circumference were measured and who answered yes, no or borderline to
  the diabetes question below. Of the 4,828 training participants, 629 are aged 12 to 17.
- Label: the exam's controlled attenuation parameter (CAP) is the attenuation of the ultrasound signal in the liver
  in decibels per metre (dB/m); it rises with the fat content of the liver, and the device reports the median of the
  exam's measurements. 1 `cap_274_or_more`: a median CAP of 274 dB/m or more; 0 `cap_below_274`: below 274 dB/m.
  NHANES states no cut-off. 274 dB/m is a published one for this type of device: in a study of adults with suspected
  fatty liver disease it detected steatosis of any grade on liver biopsy with a sensitivity of 90%. Of the
  4,828 training participants, 1,912 have label 1.
- Classes, in the order of `classes.txt`: 0 `cap_below_274`, 1 `cap_274_or_more`.
- Participants are not weighted: the survey's sampling weights are not used.
- The hidden test set has 1,610 other participants of the same survey cycle. Participants were assigned
  to the sets by a hash of their survey number.
{{#dev}}
- A dev set of 1,610 other participants of the same survey cycle (604 with label 1) can be scored
  with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 114 numbers per participant, in the order of `features.txt`:
  - `x[0]` to `x[3]`: `age` (years at the screening interview; NHANES codes ages of 80 and over as 80; training
    median 45, 1st to 99th percentile 12 to 80), `male` (1 male, 0 female; 1 for
    49.0% of the training participants), `told_diabetes` and `told_borderline_diabetes`: the answer
    to NHANES's question whether a doctor or health professional ever told the participant (other than during
    pregnancy) that they have diabetes or sugar diabetes; `told_diabetes` is 1 for "yes"
    (11.5% of the training participants), `told_borderline_diabetes` is 1 for "borderline"
    (2.9%), and both are 0 for "no".
  - `x[4]` to `x[58]`: the 55 laboratory and body measurements of the table, in its order, each as the
    value NHANES released, in the unit of NHANES's description (U/L and IU/L are the same unit), so a larger number
    is more of what the description names. A few of them NHANES calculates from other values; its pages say so of
    globulin, osmolality and BMI.
  - `x[59]` to `x[113]`: one indicator per measurement, in the same order (`<name>_missing`): 1 if the
    measurement was not made for the participant, 0 if it was. Where it was not made, the measurement's own entry
    holds the value in the last column of the table: a typical healthy adult value written by the experimenter,
    the same for every participant and not computed from the data.
- Blood was drawn in the examination center. `serum_glucose`, `cholesterol` and `triglycerides` are the values of the
  standard biochemistry profile, which was run on every participant's serum whatever the time since the last meal;
  `fasting_glucose` was measured only in the survey's fasting subsample, about half of the participants; NHANES
  releases it also for the participants of that subsample who had not fasted for 8 to less than 24 hours.
- Values are as NHANES released them, with no outlier removal or rounding; the only change is that a magnitude below
  1e-30 is written as 0.

| index (value / indicator) | name | NHANES variable | NHANES description (unit) | median (1st to 99th percentile) where measured, training participants | measured in | value if not measured |
|---|---|---|---|---|---|---|
| 4 / 59 | ALT | LBXSATSI | Alanine Aminotransferase (ALT) (U/L) | 17 (7 to 83.46) | 100.0% | 25 |
| 5 / 60 | albumin | LBXSAL | Albumin, refrigerated serum (g/dL) | 4.1 (3.3 to 4.9) | 100.0% | 4.2 |
| 6 / 61 | ALP | LBXSAPSI | Alkaline Phosphatase (ALP) (IU/L) | 76 (37 to 328.5) | 100.0% | 70 |
| 7 / 62 | AST | LBXSASSI | Aspartate Aminotransferase (AST) (U/L) | 19 (11 to 67) | 100.0% | 25 |
| 8 / 63 | bicarbonate | LBXSC3SI | Bicarbonate (mmol/L) | 25 (20 to 31) | 100.0% | 25 |
| 9 / 64 | BUN | LBXSBU | Blood Urea Nitrogen (mg/dL) | 13 (6 to 32) | 100.0% | 14 |
| 10 / 65 | chloride | LBXSCLSI | Chloride (mmol/L) | 102 (94 to 108) | 100.0% | 102 |
| 11 / 66 | CPK | LBXSCK | Creatine Phosphokinase (CPK) (IU/L) | 117 (33.27 to 988.2) | 100.0% | 100 |
| 12 / 67 | creatinine | LBXSCR | Creatinine, refrigerated serum (mg/dL) | 0.81 (0.45 to 1.77) | 100.0% | 0.9 |
| 13 / 68 | globulin | LBXSGB | Globulin (g/dL) | 3 (2.2 to 4.2) | 100.0% | 2.8 |
| 14 / 69 | serum_glucose | LBXSGL | Glucose, refrigerated serum (mg/dL) | 92 (72 to 257.9) | 100.0% | 95 |
| 15 / 70 | GGT | LBXSGTSI | Gamma Glutamyl Transferase (GGT) (IU/L) | 19 (7 to 186.2) | 100.0% | 25 |
| 16 / 71 | iron | LBXSIR | Iron, refrigerated serum (ug/dL) | 83 (21 to 193.9) | 100.0% | 90 |
| 17 / 72 | LDH | LBXSLDSI | Lactate Dehydrogenase (LDH) (IU/L) | 153 (96 to 253) | 98.0% | 150 |
| 18 / 73 | osmolality | LBXSOSSI | Osmolality (mmol/Kg) | 281 (269 to 294.7) | 100.0% | 280 |
| 19 / 74 | phosphorus | LBXSPH | Phosphorus (mg/dL) | 3.6 (2.4 to 5.3) | 100.0% | 3.5 |
| 20 / 75 | potassium | LBXSKSI | Potassium (mmol/L) | 4.1 (3.3 to 5) | 100.0% | 4.2 |
| 21 / 76 | sodium | LBXSNASI | Sodium (mmol/L) | 141 (134 to 146) | 100.0% | 140 |
| 22 / 77 | total_bilirubin | LBXSTB | Total Bilirubin (mg/dL) | 0.4 (0.1 to 1.5) | 100.0% | 0.6 |
| 23 / 78 | calcium | LBXSCA | Total Calcium (mg/dL) | 9.3 (8.5 to 10.3) | 100.0% | 9.5 |
| 24 / 79 | cholesterol | LBXSCH | Cholesterol, refrigerated serum (mg/dL) | 178 (103 to 290.7) | 100.0% | 180 |
| 25 / 80 | total_protein | LBXSTP | Total Protein (g/dL) | 7.2 (6.127 to 8.2) | 100.0% | 7.0 |
| 26 / 81 | triglycerides | LBXSTR | Triglycerides, refrig serum (mg/dL) | 105 (37.27 to 481) | 100.0% | 120 |
| 27 / 82 | uric_acid | LBXSUA | Uric acid (mg/dL) | 5.2 (2.6 to 9.2) | 100.0% | 5.0 |
| 28 / 83 | WBC | LBXWBCSI | White blood cell count (1000 cells/uL) | 6.8 (3.3 to 12.9) | 100.0% | 7.0 |
| 29 / 84 | lymphocyte_pct | LBXLYPCT | Lymphocyte percent (%) | 31.7 (13.02 to 55.68) | 99.9% | 30 |
| 30 / 85 | monocyte_pct | LBXMOPCT | Monocyte percent (%) | 7.9 (4.224 to 14.7) | 99.9% | 7 |
| 31 / 86 | neutrophil_pct | LBXNEPCT | Segmented neutrophils percent (%) | 56.8 (31.42 to 77.6) | 99.9% | 60 |
| 32 / 87 | eosinophil_pct | LBXEOPCT | Eosinophils percent (%) | 2.2 (0.3 to 10.1) | 99.9% | 2.5 |
| 33 / 88 | basophil_pct | LBXBAPCT | Basophils percent (%) | 0.7 (0.2 to 1.8) | 99.9% | 0.5 |
| 34 / 89 | lymphocyte_count | LBDLYMNO | Lymphocyte number (1000 cells/uL) | 2.1 (0.9 to 4.5) | 99.9% | 2.1 |
| 35 / 90 | monocyte_count | LBDMONO | Monocyte number (1000 cells/uL) | 0.5 (0.2 to 1.1) | 99.9% | 0.5 |
| 36 / 91 | neutrophil_count | LBDNENO | Segmented neutrophils num (1000 cell/uL) | 3.8 (1.3 to 8.9) | 99.9% | 4.2 |
| 37 / 92 | eosinophil_count | LBDEONO | Eosinophils number (1000 cells/uL) | 0.2 (0 to 0.8) | 99.9% | 0.2 |
| 38 / 93 | basophil_count | LBDBANO | Basophils number (1000 cells/uL) | 0.1 (0 to 0.1) | 99.9% | 0.05 |
| 39 / 94 | RBC | LBXRBCSI | Red blood cell count (million cells/uL) | 4.74 (3.67 to 5.95) | 100.0% | 4.7 |
| 40 / 95 | hemoglobin | LBXHGB | Hemoglobin (g/dL) | 14 (9.6 to 17.1) | 100.0% | 14.0 |
| 41 / 96 | hematocrit | LBXHCT | Hematocrit (%) | 41.7 (30.05 to 50.5) | 100.0% | 42 |
| 42 / 97 | MCV | LBXMCVSI | Mean cell volume (fL) | 88.4 (66.63 to 100.3) | 100.0% | 90 |
| 43 / 98 | MCHC | LBXMC | Mean Cell Hgb Conc. (g/dL) | 33.6 (30.9 to 35.4) | 100.0% | 33.5 |
| 44 / 99 | MCH | LBXMCHSI | Mean cell hemoglobin (pg) | 29.8 (21 to 34.3) | 100.0% | 30 |
| 45 / 100 | RDW | LBXRDW | Red cell distribution width (%) | 13.5 (12.1 to 19) | 100.0% | 13 |
| 46 / 101 | platelets | LBXPLTSI | Platelet count (1000 cells/uL) | 243 (122 to 429.7) | 100.0% | 250 |
| 47 / 102 | MPV | LBXMPSI | Mean platelet volume (fL) | 8.2 (6.5 to 10.7) | 100.0% | 8.5 |
| 48 / 103 | nucleated_RBC | LBXNRBC | Nucleated red blood cells (/100 WBC) | 0.1 (0 to 0.3) | 99.9% | 0 |
| 49 / 104 | HbA1c | LBXGH | Glycohemoglobin (%) | 5.5 (4.6 to 10.7) | 99.9% | 5.4 |
| 50 / 105 | fasting_glucose | LBXGLU | Fasting Glucose (mg/dL) | 101 (81 to 278.6) | 49.9% | 95 |
| 51 / 106 | weight | BMXWT | Weight (kg) | 77.5 (41.83 to 146.5) | 100.0% | 70 |
| 52 / 107 | height | BMXHT | Standing Height (cm) | 166 (145.3 to 189.9) | 100.0% | 170 |
| 53 / 108 | BMI | BMXBMI | Body Mass Index (kg/m**2) | 27.85 (17.1 to 50.47) | 100.0% | 24 |
| 54 / 109 | upper_leg_length | BMXLEG | Upper Leg Length (cm) | 39.2 (31 to 48.3) | 99.0% | 40 |
| 55 / 110 | upper_arm_length | BMXARML | Upper Arm Length (cm) | 37.3 (31.02 to 44.3) | 99.9% | 37 |
| 56 / 111 | arm_circumference | BMXARMC | Arm Circumference (cm) | 32.7 (22.02 to 47.66) | 99.9% | 31 |
| 57 / 112 | waist_circumference | BMXWAIST | Waist Circumference (cm) | 96.7 (64.5 to 143) | 100.0% | 88 |
| 58 / 113 | hip_circumference | BMXHIP | Hip Circumference (cm) | 103.3 (79.4 to 150.2) | 99.8% | 100 |

- Nothing that the elastography exam measured or recorded is an input: not the attenuation, the liver stiffness, the
  probe, or the number or spread of the measurements. Nor is any answer about liver disease, alcohol or medication,
  the time since the last meal, race or ethnicity.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 114), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 114), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score over the participants of the hidden test set; only the
ranking of the participants matters (a constant score gives 0.5). The scores reported are AUROC and, counting
score > 0 as a positive prediction, accuracy, sensitivity, specificity and the share predicted positive.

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
