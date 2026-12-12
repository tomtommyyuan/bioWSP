# Task: hand-write a model that tells liver cancer from cirrhosis by the serum N-glycome

Write, by hand, the weights of a small model that scores how likely a patient with chronic liver disease has
hepatocellular carcinoma rather than cirrhosis alone, from the measured abundances of 62 N-glycan compositions
released from that patient's serum glycoproteins. The model is never trained: you set every weight yourself, from
what you know about serum protein N-glycosylation in chronic liver disease and liver cancer.

## Data (you never see it)
- Patients of three cohorts of one published serum N-glycome study. Serum N-glycans were released enzymatically,
  derivatized and measured by MALDI mass spectrometry; the input is the peak area of each named glycan
  composition in that patient's spectrum.
- One item is one patient. Only patients whose recorded group is hepatocellular carcinoma or cirrhosis are items:
  healthy controls, chronic hepatitis B patients and quality-control samples of the same cohorts are **not** in
  this comparison at all.
- Label: 1 `hcc` the patient's group is hepatocellular carcinoma, 0 `lc` the patient's group is liver cirrhosis.
  Of the 422 training patients, 310 have HCC and 112 have cirrhosis.
- Classes, in the order of `classes.txt`: 0 `lc`, 1 `hcc`.
- The hidden test set is a separate cohort of 82 patients measured at another centre, so the model
  must hold across centres; the three cohorts are fixed and no patient is in two of them.
{{#dev}}
- A dev set of 126 patients of the second cohort (96 with HCC) can be scored
  with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 62 numbers per patient, in the order of `features.txt`. Each is the measured peak area of
  one glycan composition, after a fixed processing step that was fitted on the training cohort only: areas are
  normalized within the patient (a median quotient against the training median profile), `log1p` transformed and
  standardized, so **each input is roughly standard-normal across patients and a larger value means more of that
  glycan relative to the patient's own glycome**, not an absolute concentration.
- A composition name says how many monosaccharide units the glycan has: `Hex` hexose (mannose or galactose),
  `HexNAc` N-acetylhexosamine (mostly N-acetylglucosamine), `dHex` deoxyhexose (fucose) and `NeuAc`
  N-acetylneuraminic acid (sialic acid, measured on a derivatized form, hence the mass label in the name). For
  example `Hex(5)HexNAc(4)dHex(1)NeuAc[+13.0316](1)` is a mono-fucosylated, mono-sialylated biantennary complex
  glycan, and `Hex(5)HexNAc(2)` is the oligomannose Man5 glycan.
- Where a composition was not detected in a patient, its area was imputed from that patient's own smallest
  detected area and then processed like the others: a low value means little or none detected, not a missing field.
- The table gives, for the training cohort only, how often each composition was detected and its typical size.

| index | glycan composition | detected in training patients | median Area where detected | standardized training median (1st to 99th percentile) |
|---|---|---|---|---|
| 0 | `Hex(7)HexNAc(6)dHex(1)NeuAc[+13.0316](4)` | 96.0% | 13,437 | +0.04 (-2.73 to +2.17) |
| 1 | `Hex(7)HexNAc(6)NeuAc[+13.0316](4)` | 98.1% | 13,193 | +0.09 (-2.51 to +2.06) |
| 2 | `Hex(7)HexNAc(6)dHex(1)NeuAc[+13.0316](3)` | 96.2% | 8,573 | +0.07 (-2.42 to +1.96) |
| 3 | `Hex(7)HexNAc(6)NeuAc[+13.0316](3)` | 97.6% | 10,186 | +0.11 (-2.68 to +2.18) |
| 4 | `Hex(6)HexNAc(5)dHex(2)NeuAc[+13.0316](3)` | 96.4% | 10,366 | +0.09 (-3.53 to +1.98) |
| 5 | `Hex(7)HexNAc(6)dHex(1)NeuAc[+13.0316](2)` | 93.1% | 6,436 | +0.13 (-3.06 to +1.92) |
| 6 | `Hex(6)HexNAc(6)dHex(1)NeuAc[+13.0316](2)` | 86.3% | 4,715 | +0.06 (-3.21 to +2.43) |
| 7 | `Hex(6)HexNAc(5)dHex(1)NeuAc[+13.0316](3)` | 100.0% | 185,259 | +0.12 (-2.79 to +1.99) |
| 8 | `Hex(7)HexNAc(6)NeuAc[+13.0316](2)` | 97.4% | 10,768 | +0.08 (-2.52 to +1.95) |
| 9 | `Hex(6)HexNAc(5)NeuAc[+13.0316](3)` | 100.0% | 235,228 | +0.10 (-3.02 to +1.98) |
| 10 | `Hex(6)HexNAc(5)dHex(1)NeuAc[+13.0316](2)` | 100.0% | 30,487 | +0.02 (-2.50 to +2.47) |
| 11 | `Hex(7)HexNAc(6)NeuAc[+13.0316](1)` | 63.7% | 4,043 | +0.15 (-1.91 to +1.76) |
| 12 | `Hex(3)HexNAc(3)dHex(1)` | 92.2% | 3,190 | +0.08 (-2.20 to +2.12) |
| 13 | `Hex(4)HexNAc(3)` | 96.2% | 3,727 | -0.04 (-2.05 to +2.68) |
| 14 | `Hex(6)HexNAc(4)NeuAc[+13.0316](2)` | 96.4% | 10,332 | +0.04 (-4.86 to +2.07) |
| 15 | `Hex(6)HexNAc(5)NeuAc[+13.0316](2)` | 100.0% | 46,482 | +0.07 (-2.52 to +2.14) |
| 16 | `Hex(5)HexNAc(2)` | 99.5% | 13,954 | +0.07 (-2.45 to +1.84) |
| 17 | `Hex(3)HexNAc(4)` | 97.9% | 3,722 | -0.10 (-1.94 to +2.65) |
| 18 | `Hex(5)HexNAc(5)dHex(1)NeuAc[+13.0316](2)` | 100.0% | 96,503 | +0.07 (-3.00 to +2.37) |
| 19 | `Hex(3)HexNAc(3)` | 87.4% | 3,503 | +0.07 (-3.81 to +2.17) |
| 20 | `Hex(4)HexNAc(4)` | 99.8% | 12,048 | -0.07 (-1.71 to +2.62) |
| 21 | `Hex(4)HexNAc(3)dHex(1)` | 90.3% | 3,153 | +0.01 (-2.24 to +2.40) |
| 22 | `Hex(5)HexNAc(4)dHex(2)` | 61.6% | 2,823 | +0.33 (-2.13 to +1.38) |
| 23 | `Hex(4)HexNAc(5)dHex(1)NeuAc[+13.0316](1)` | 87.2% | 17,279 | +0.32 (-2.85 to +0.94) |
| 24 | `Hex(6)HexNAc(2)` | 100.0% | 23,793 | +0.06 (-2.46 to +2.35) |
| 25 | `Hex(6)HexNAc(5)` | 65.6% | 3,736 | +0.32 (-2.07 to +1.57) |
| 26 | `Hex(5)HexNAc(3)` | 95.5% | 2,852 | -0.04 (-2.12 to +2.40) |
| 27 | `Hex(4)HexNAc(2)` | 85.8% | 800 | -0.23 (-1.56 to +3.07) |
| 28 | `Hex(3)HexNAc(4)dHex(1)` | 100.0% | 66,789 | +0.06 (-2.57 to +2.11) |
| 29 | `Hex(3)HexNAc(5)` | 99.5% | 6,150 | -0.02 (-2.03 to +2.63) |
| 30 | `Hex(6)HexNAc(5)dHex(1)NeuAc[+13.0316](1)` | 100.0% | 14,241 | -0.02 (-2.25 to +2.49) |
| 31 | `Hex(5)HexNAc(5)NeuAc[+13.0316](2)` | 100.0% | 12,956 | +0.01 (-2.20 to +3.54) |
| 32 | `Hex(5)HexNAc(4)` | 100.0% | 23,293 | +0.01 (-1.90 to +2.81) |
| 33 | `Hex(5)HexNAc(4)dHex(1)NeuAc[+13.0316](2)` | 100.0% | 209,375 | +0.02 (-2.50 to +2.46) |
| 34 | `Hex(6)HexNAc(5)NeuAc[+13.0316](1)` | 99.8% | 23,193 | +0.05 (-2.31 to +2.14) |
| 35 | `Hex(5)HexNAc(3)dHex(1)NeuAc[+13.0316](1)` | 87.7% | 5,096 | +0.02 (-3.00 to +3.08) |
| 36 | `Hex(4)HexNAc(3)NeuAc[+13.0316](1)` | 100.0% | 21,983 | +0.02 (-2.37 to +2.06) |
| 37 | `Hex(7)HexNAc(2)` | 100.0% | 11,549 | +0.04 (-2.34 to +2.07) |
| 38 | `Hex(6)HexNAc(3)` | 92.7% | 2,846 | +0.08 (-2.44 to +2.06) |
| 39 | `Hex(5)HexNAc(5)NeuAc[+13.0316](1)` | 100.0% | 51,492 | -0.10 (-2.01 to +2.70) |
| 40 | `Hex(6)HexNAc(3)dHex(1)NeuAc[+13.0316](1)` | 73.0% | 3,781 | +0.22 (-2.63 to +1.86) |
| 41 | `Hex(4)HexNAc(4)dHex(1)` | 100.0% | 120,821 | +0.06 (-2.50 to +2.19) |
| 42 | `Hex(5)HexNAc(5)dHex(1)NeuAc[+13.0316](1)` | 100.0% | 86,603 | +0.02 (-2.34 to +2.24) |
| 43 | `Hex(5)HexNAc(4)NeuAc[+13.0316](2)` | 100.0% | 1,534,101 | +0.08 (-3.12 to +2.11) |
| 44 | `Hex(5)HexNAc(5)` | 99.5% | 8,518 | -0.09 (-2.24 to +2.18) |
| 45 | `Hex(4)HexNAc(3)dHex(1)NeuAc[+13.0316](1)` | 77.0% | 5,896 | +0.40 (-2.44 to +1.08) |
| 46 | `Hex(3)HexNAc(5)dHex(1)` | 100.0% | 14,544 | -0.01 (-2.40 to +2.32) |
| 47 | `Hex(5)HexNAc(4)dHex(2)NeuAc[+13.0316](1)` | 63.3% | 5,553 | +0.46 (-1.86 to +1.46) |
| 48 | `Hex(4)HexNAc(5)` | 100.0% | 9,906 | -0.04 (-2.29 to +2.44) |
| 49 | `Hex(4)HexNAc(4)NeuAc[+13.0316](1)` | 99.8% | 17,448 | +0.04 (-1.97 to +1.64) |
| 50 | `Hex(5)HexNAc(3)NeuAc[+13.0316](1)` | 99.8% | 10,912 | +0.03 (-1.87 to +2.72) |
| 51 | `Hex(4)HexNAc(4)dHex(1)NeuAc[+13.0316](1)` | 99.5% | 17,707 | +0.04 (-1.84 to +1.86) |
| 52 | `Hex(4)HexNAc(5)dHex(1)` | 100.0% | 30,903 | -0.04 (-2.42 to +2.40) |
| 53 | `Hex(8)HexNAc(2)` | 100.0% | 23,967 | +0.00 (-2.32 to +2.53) |
| 54 | `Hex(5)HexNAc(4)dHex(1)NeuAc[+13.0316](1)` | 100.0% | 151,168 | +0.07 (-2.47 to +2.32) |
| 55 | `Hex(5)HexNAc(4)dHex(1)` | 100.0% | 75,072 | +0.06 (-2.47 to +2.15) |
| 56 | `Hex(4)HexNAc(5)NeuAc[+13.0316](1)` | 100.0% | 12,400 | -0.02 (-2.11 to +2.51) |
| 57 | `Hex(6)HexNAc(3)NeuAc[+13.0316](1)` | 98.8% | 13,573 | -0.06 (-2.40 to +3.08) |
| 58 | `Hex(5)HexNAc(4)NeuAc[+13.0316](1)` | 100.0% | 238,883 | +0.05 (-2.46 to +2.12) |
| 59 | `Hex(5)HexNAc(5)dHex(1)` | 100.0% | 21,492 | +0.07 (-2.42 to +2.49) |
| 60 | `Hex(9)HexNAc(2)` | 100.0% | 26,048 | +0.03 (-2.31 to +2.44) |
| 61 | `Hex(6)HexNAc(6)dHex(1)NeuAc[+13.0316](1)` | 72.3% | 3,019 | +0.30 (-2.66 to +1.39) |

- Nothing else is an input: not the group label, not stage, tumour markers (AFP), virology, liver function tests or
  any other clinical variable, not the cohort, plate, measurement position or sample identifier, and no other
  omics layer. The quality-control samples are not items.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 62), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 62), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score over the patients of the hidden test cohort; only the
ranking of the patients matters (a constant score gives 0.5). The scores reported are AUROC and, counting
score > 0 as a predicted HCC, accuracy, sensitivity, specificity and the share predicted HCC.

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
