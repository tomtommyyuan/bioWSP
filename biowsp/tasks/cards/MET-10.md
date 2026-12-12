# Task: hand-write a model that detects colorectal cancer from a faecal lipid profile

Write, by hand, the weights of a small model that scores how likely a person has colorectal cancer,
rather than being a control or having an advanced adenoma, from the measured abundances of 127 faecal lipid
species. The model is never trained: you set every weight yourself, from what you know about lipid metabolism in
colorectal carcinogenesis.

## Data (you never see it)
- Participants of one deposited faecal lipidomics study. The inputs are the deposited normalized
  abundances of named lipid species. **An advanced adenoma counts as a negative**, not as a positive and not as
  an excluded participant: the comparison is cancer against everyone else in the study.
- One item is one participant. Label: 1 `crc`, 0 `ctrl_or_aa`. Of the 105 training items,
  37 are positive and 68 are negative.
- Classes, in the order of `classes.txt`: 0 `ctrl_or_aa`, 1 `crc`.
- The hidden test set holds 53 participants from 53 independent units.
{{#dev}}
- A dev set of 53 participants (19 positive) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 127 numbers per item, in the order of `features.txt`. Each is the deposited normalized abundance of one named lipid
  species, transformed with `log1p`, median-imputed and standardized with the training participants' mean and standard deviation, so **each input is roughly
  standard-normal across participants and a larger value means more of that species relative to the cohort**.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `Cer(d18:1/16:0)` | -0.18 (-1.46 to +2.45) |
| 1 | `Cer(d18:1/20:0)` | -0.35 (-0.95 to +3.89) |
| 2 | `Cer(d18:1/22:0)` | -0.32 (-0.83 to +4.28) |
| 3 | `Cer(d18:1/23:0)` | -0.30 (-0.85 to +4.09) |
| 4 | `Cer(d18:1/24:0)` | -0.27 (-0.91 to +5.24) |
| 5 | `Cer(d18:1/24:1)+Cer(d18:2/24:0)` | -0.38 (-0.91 to +4.39) |
| 6 | `Cer(d18:1/18:0)` | -0.16 (-1.16 to +2.99) |
| 7 | `Cholesterol sulfate` | +0.02 (-2.44 to +2.07) |
| 8 | `CE(18:1)` | -0.29 (-0.99 to +3.55) |
| 9 | `CE(18:2)` | -0.39 (-0.58 to +4.37) |
| 10 | `CE(20:2)` | -0.20 (-1.15 to +3.57) |
| 11 | `CE(20:4)` | -0.36 (-0.46 to +4.73) |
| 12 | `CE(20:5)` | -0.30 (-0.66 to +3.57) |
| 13 | `CE(22:4)` | -0.31 (-0.88 to +3.85) |
| 14 | `CE(22:5)` | -0.29 (-0.81 to +3.62) |
| 15 | `CE(22:6)` | -0.42 (-0.74 to +3.66) |
| 16 | `GlcCer(d18:1/22:0)` | -0.27 (-0.94 to +3.22) |
| 17 | `GlcCer(d18:1/24:0)` | -0.36 (-0.82 to +3.73) |
| 18 | `PC(16:0/16:0)` | -0.28 (-0.49 to +5.19) |
| 19 | `PC(16:0/16:1) + PC(14:1/18:0) + PC(14:0/18:1)` | -0.26 (-0.41 to +5.88) |
| 20 | `PC(16:0/18:0)` | -0.20 (-0.63 to +6.04) |
| 21 | `PC(16:0/18:1)` | -0.29 (-0.48 to +5.56) |
| 22 | `PC(16:0/18:2)` | -0.30 (-0.43 to +4.61) |
| 23 | `PC(18:0/18:1)` | -0.32 (-0.47 to +5.68) |
| 24 | `PC(18:0/18:2)` | -0.30 (-0.39 to +4.69) |
| 25 | `PC(18:2/18:2)` | -0.23 (-0.28 to +3.57) |
| 26 | `PC(16:0/20:4)` | -0.26 (-0.33 to +5.33) |
| 27 | `PC(16:0/20:5)` | -0.20 (-0.34 to +4.56) |
| 28 | `PC(18:0/20:4)` | -0.23 (-0.26 to +4.81) |
| 29 | `PC(18:1/20:4) + PC(16:0/22:5)` | -0.17 (-0.21 to +2.04) |
| 30 | `PC(16:0/22:6)` | -0.26 (-0.33 to +5.95) |
| 31 | `PC(36:3)` | -0.30 (-0.40 to +4.73) |
| 32 | `PC(16:0/14:0) + PC(14:0/16:0)` | -0.26 (-0.97 to +3.53) |
| 33 | `PC(18:0/18:0) + PC(20:0/16:0) + small contribution PC(16:0/20:0)` | -0.15 (-0.76 to +4.87) |
| 34 | `PE(16:0/18:1)` | -0.30 (-1.28 to +2.43) |
| 35 | `PE(16:0/18:2)` | -0.28 (-1.23 to +3.47) |
| 36 | `PC(16:0/17:0)` | -0.19 (-1.19 to +3.75) |
| 37 | `PE(18:1/18:2)` | -0.21 (-0.58 to +3.30) |
| 38 | `PE(16:0/20:4)` | -0.41 (-0.91 to +3.38) |
| 39 | `PE(18:2/18:2)` | -0.27 (-0.59 to +4.45) |
| 40 | `PE(16:0/16:1)` | -0.51 (-0.52 to +3.51) |
| 41 | `DG(16:0_16:1_0:0)+ DG (14:0_18:1_0:0)` | -0.05 (-1.48 to +2.64) |
| 42 | `DG(16:0_18:0_0:0)` | -0.14 (-1.61 to +3.94) |
| 43 | `DG(16:0_18:1_0:0)` | -0.31 (-1.18 to +3.06) |
| 44 | `DG(16:0_18:2_0:0)` | -0.33 (-0.96 to +3.53) |
| 45 | `DG(18:1_18:1_0:0)` | -0.42 (-0.70 to +3.03) |
| 46 | `DG(18:1_18:2_0:0)` | -0.46 (-0.72 to +3.56) |
| 47 | `DG(18:2_18:2_0:0)` | -0.28 (-1.14 to +2.81) |
| 48 | `DG(18:0_18:1_0:0) + DG(16:0_20:1_0:0)` | -0.32 (-1.33 to +2.66) |
| 49 | `PC(O-16:0/16:0)` | -0.24 (-0.38 to +5.20) |
| 50 | `PC(O-16:0/18:1) + PC(18:1e/16:0)` | -0.27 (-0.34 to +3.96) |
| 51 | `PC(O-16:0/18:2)` | -0.27 (-0.34 to +3.33) |
| 52 | `PC(P-16:0/18:1)` | -0.29 (-0.49 to +4.71) |
| 53 | `PC(P-16:0/18:2)` | -0.27 (-0.44 to +4.11) |
| 54 | `PC(O-18:0/18:2)` | -0.26 (-0.38 to +4.42) |
| 55 | `PC(P-16:0/20:4)` | -0.26 (-0.43 to +3.54) |
| 56 | `PC(O-16:0/22:4)` | -0.28 (-0.52 to +3.38) |
| 57 | `PE(O-16:0/18:1)` | -0.25 (-0.81 to +4.60) |
| 58 | `PE(P-16:0/18:2)` | -0.21 (-0.94 to +4.85) |
| 59 | `PE(P-18:0/18:1)` | -0.28 (-0.71 to +4.63) |
| 60 | `PE(P-18:0/20:4)` | -0.21 (-0.44 to +4.87) |
| 61 | `MG(18:0/0:0/0:0)` | -0.05 (-1.50 to +3.08) |
| 62 | `SM(d18:0/16:0)` | -0.35 (-0.85 to +4.18) |
| 63 | `SM(d18:0/18:0)` | -0.31 (-0.95 to +3.50) |
| 64 | `SM(d18:0/22:0)` | -0.33 (-0.88 to +4.01) |
| 65 | `SM(d17:1/16:0) + SM(d18:1/15:0)` | -0.29 (-0.50 to +4.01) |
| 66 | `SM(d18:1/16:0)` | -0.29 (-0.42 to +3.99) |
| 67 | `SM(d18:2/16:0)` | -0.29 (-0.54 to +4.99) |
| 68 | `SM(d18:1/17:0)` | -0.28 (-0.61 to +4.33) |
| 69 | `SM(d18:1/18:0)` | -0.30 (-0.51 to +2.80) |
| 70 | `SM(d18:1/18:1) + SM(d18:2/18:0)` | -0.28 (-0.47 to +5.20) |
| 71 | `SM(d18:1/22:0)` | -0.33 (-0.44 to +5.16) |
| 72 | `SM(d18:1/23:0)` | -0.27 (-0.39 to +4.94) |
| 73 | `SM(d18:1/24:1) + SM(d18:2/24:0)` | -0.27 (-0.34 to +4.69) |
| 74 | `SM(d18:2/24:1) + SM(d18:1/24:2)` | -0.26 (-0.32 to +4.66) |
| 75 | `SM(42:1)` | -0.31 (-0.46 to +5.06) |
| 76 | `TG(17:0_17:0_17:0) + TG(16:0_17:0_18:0)` | -0.33 (-0.81 to +4.69) |
| 77 | `TG(14:0_12:0_16:0)` | -0.32 (-0.74 to +4.54) |
| 78 | `TG(12:0_18:1_16:0)` | -0.30 (-0.72 to +4.25) |
| 79 | `TG(14:0_18:2_14:0) + TG(16:1_18:1_12:0)` | -0.32 (-1.02 to +4.36) |
| 80 | `TG(18:2_16:1_12:0) + TG(18:1_16:2_12:0) + TG(10:0_18:2_18:1)` | -0.23 (-1.32 to +2.59) |
| 81 | `TG(12:0_16:0_12:0) + TG(10:0_16:0_14:0)` | -0.13 (-1.53 to +3.14) |
| 82 | `TG(16:0_16:0_15:0)` | -0.33 (-1.14 to +2.95) |
| 83 | `TG(18:1_14:0_15:0) + TG(16:1_17:0_14:0)` | -0.27 (-0.98 to +3.24) |
| 84 | `TG(16:0/16:0/16:0)` | -0.36 (-0.44 to +3.96) |
| 85 | `TG(14:0_18:1_16:0) + TG(16:0_16:1_16:0)` | -0.35 (-0.71 to +4.68) |
| 86 | `TG(18:1_18:1_19:0) + TG(18:0_18:1_19:1)` | -0.27 (-0.55 to +4.88) |
| 87 | `TG(14:0_18:1_16:1) + TG(16:0_18:2_14:0)` | -0.25 (-0.98 to +4.86) |
| 88 | `TG(16:0_17:0_16:0) + TG(18:0_17:0_14:0)` | -0.38 (-1.07 to +3.17) |
| 89 | `TG(15:0_18:1_16:0)` | -0.29 (-1.05 to +3.88) |
| 90 | `TG(15:0_18:2_16:0) + TG(18:1_16:1_15:0) + TG(18:1_14:0_17:1) + TG(16:0_18:2_15:0)` | -0.30 (-0.96 to +3.69) |
| 91 | `TG(16:0_16:0_18:0)` | -0.42 (-0.56 to +4.05) |
| 92 | `TG(16:0_18:1_16:0)` | -0.37 (-0.72 to +3.68) |
| 93 | `TG(16:0_18:1_16:1) + TG(18:1_18:1_14:0) + TG(16:0_18:2_16:0)` | -0.37 (-0.65 to +3.41) |
| 94 | `TG(16:1_18:1_16:1) + TG(16:0_18:2_16:1)` | -0.38 (-0.70 to +4.12) |
| 95 | `TG(16:1_18:2_16:1) + TG(16:1_18:3_16:0) + TG(18:1_18:3_14:0) + TG(14:0_18.4_18:0)` | -0.31 (-0.44 to +3.70) |
| 96 | `TG(16:0_17:0_18:1)` | -0.32 (-0.78 to +4.16) |
| 97 | `TG(16:0_17:1_18:1)` | -0.33 (-0.52 to +4.95) |
| 98 | `TG(16:0_17:1_18:2) + TG(18:2_18:1_15:0)` | -0.29 (-0.42 to +5.15) |
| 99 | `TG(18:2_18:2_15:0) + TG(17:1_18:2_16:1) + TG(17:1_18:3_16:0)` | -0.29 (-0.53 to +4.25) |
| 100 | `TG(16:0_18:0_18:0)` | -0.37 (-0.65 to +4.52) |
| 101 | `TG(16:0_18:1_18:0)` | -0.42 (-0.63 to +5.05) |
| 102 | `TG(16:0_18:1_18:1)` | -0.42 (-0.54 to +3.73) |
| 103 | `TG(16:0_18:1_18:2)` | -0.41 (-0.49 to +3.93) |
| 104 | `TG(16:0_18:2_18:2)` | -0.43 (-0.49 to +3.89) |
| 105 | `TG(16:0_18:2_18:3)` | -0.34 (-0.38 to +5.01) |
| 106 | `TG(17:0_18:0_18:0) + TG(20:0_17:0_16:0)` | -0.26 (-1.22 to +3.87) |
| 107 | `TG(18:0_18:1_17:0)` | -0.30 (-0.70 to +5.04) |
| 108 | `TG(18:1_18:1_17:0)` | -0.31 (-0.38 to +4.41) |
| 109 | `TG(18:2_18:1_17:0) + TG(18:1_18:1_17:1)` | -0.28 (-0.32 to +4.24) |
| 110 | `TG(18:0/18:0/18:0)` | -0.36 (-0.81 to +4.02) |
| 111 | `TG(18:0_18:1_18:0)` | -0.32 (-0.56 to +4.81) |
| 112 | `TG(18:0_18:1_18:1)` | -0.35 (-0.42 to +4.54) |
| 113 | `TG(20:2_20:1_14:0) + TG(20:2_18:1_16:0) + TG(20:1_18:2_16:0) + TG(18:2_18:1_18:0)` | -0.45 (-0.53 to +3.79) |
| 114 | `TG(18:2_18:1_18:1) + TG(18:2_18:2_18:0)` | -0.42 (-0.48 to +3.52) |
| 115 | `TG(18:2_18:2_18:1)` | -0.43 (-0.48 to +3.19) |
| 116 | `TG(18:2_18:3_18:1)` | -0.47 (-0.58 to +3.66) |
| 117 | `TG(18:2_18:3_18:2)` | -0.42 (-0.50 to +3.46) |
| 118 | `TG(22:0_18:1_16:0) + TG(24:0_16:1_16:0)` | -0.32 (-0.43 to +4.49) |
| 119 | `TG(18:1_20:1_18:0)` | -0.35 (-0.46 to +4.56) |
| 120 | `TG(18:1_20:1_18:1)` | -0.34 (-0.45 to +4.61) |
| 121 | `TG(24:0_18:1_16:0)` | -0.32 (-0.57 to +4.37) |
| 122 | `TG(18:1_22:0_18:1)` | -0.33 (-0.55 to +4.31) |
| 123 | `TG(22:1_18:1_18:1) + TG(22:1_18:2_18:0)` | -0.30 (-0.46 to +4.65) |
| 124 | `TG(22:0_18:2_18:2)` | -0.30 (-0.51 to +4.73) |
| 125 | `TG(24:0_18:0_18:1)` | -0.26 (-0.73 to +4.84) |
| 126 | `TG(24:0_18:1_18:1)` | -0.28 (-0.70 to +4.33) |

- Nothing else is an input: not the source group, not endoscopy findings, not age, sex or any
  other clinical variable, and not the sample name, plate or run order.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 127), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 127), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) over the hidden test items; only the ranking matters (a constant
score gives 0.5). The scores reported are AUROC and, counting score > 0 as a predicted positive, accuracy,
sensitivity, specificity and the share predicted positive.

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
