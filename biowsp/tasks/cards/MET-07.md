# Task: hand-write a model that detects cancer-associated muscle wasting from a serum NMR profile

Write, by hand, the weights of a small model that scores how likely a cancer patient has
cancer-associated muscle wasting, from the measured concentrations of 63 serum metabolites. The model is never
trained: you set every weight yourself, from what you know about catabolic metabolism in cancer cachexia.

## Data (you never see it)
- Patients of one deposited serum NMR metabolomics study of cancer-associated muscle wasting. The
  inputs are the deposited metabolite concentrations; the wasting class is the depositors' own, and the exact
  cutoff behind it is not reconstructed here.
- One item is one patient. Label: 1 `wasting`, 0 `not_wasting`. Of the 47 training items,
  31 are positive and 16 are negative.
- Classes, in the order of `classes.txt`: 0 `not_wasting`, 1 `wasting`.
- The hidden test set holds 15 patients from 15 independent units.
{{#dev}}
- A dev set of 15 patients (9 positive) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 63 numbers per item, in the order of `features.txt`. Each is the deposited NMR concentration of one named
  metabolite, transformed with `log1p`, median-imputed and standardized with the training patients' mean and standard deviation, so **each input is roughly
  standard-normal across patients**.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `1,6-Anhydro-beta-D-glucose` | -0.15 (-2.03 to +1.99) |
| 1 | `1-Methylnicotinamide` | +0.11 (-1.57 to +2.53) |
| 2 | `2-Aminobutyrate` | +0.04 (-1.68 to +2.68) |
| 3 | `2-Hydroxyisobutyrate` | +0.34 (-2.06 to +1.41) |
| 4 | `2-Oxoglutarate` | +0.06 (-1.76 to +2.58) |
| 5 | `3-Aminoisobutyrate` | -0.12 (-1.71 to +2.48) |
| 6 | `3-Hydroxybutyrate` | -0.03 (-1.97 to +2.28) |
| 7 | `3-Hydroxyisovalerate` | +0.14 (-2.06 to +1.63) |
| 8 | `3-Indoxylsulfate` | -0.13 (-1.92 to +1.76) |
| 9 | `4-Hydroxyphenylacetate` | -0.05 (-1.76 to +2.11) |
| 10 | `Acetate` | -0.06 (-1.82 to +1.91) |
| 11 | `Acetone` | -0.15 (-1.49 to +3.27) |
| 12 | `Adipate` | -0.12 (-1.69 to +2.79) |
| 13 | `Alanine` | +0.29 (-2.51 to +1.57) |
| 14 | `Asparagine` | +0.02 (-2.05 to +1.81) |
| 15 | `Betaine` | +0.28 (-3.03 to +1.54) |
| 16 | `Carnitine` | -0.05 (-2.07 to +2.06) |
| 17 | `Citrate` | +0.32 (-2.67 to +1.66) |
| 18 | `Creatine` | -0.16 (-1.73 to +2.25) |
| 19 | `Creatinine` | +0.19 (-2.07 to +1.48) |
| 20 | `Dimethylamine` | +0.20 (-2.17 to +1.80) |
| 21 | `Ethanolamine` | +0.05 (-1.99 to +1.50) |
| 22 | `Formate` | +0.08 (-2.45 to +1.61) |
| 23 | `Fucose` | +0.15 (-2.16 to +1.87) |
| 24 | `Fumarate` | -0.11 (-1.50 to +3.02) |
| 25 | `Glucose` | +0.05 (-1.64 to +2.65) |
| 26 | `Glutamine` | +0.16 (-2.06 to +1.75) |
| 27 | `Glycine` | +0.01 (-2.33 to +1.80) |
| 28 | `Glycolate` | +0.09 (-2.15 to +1.66) |
| 29 | `Guanidoacetate` | +0.07 (-2.21 to +1.69) |
| 30 | `Hippurate` | +0.04 (-2.21 to +2.21) |
| 31 | `Histidine` | +0.18 (-2.34 to +1.58) |
| 32 | `Hypoxanthine` | -0.05 (-2.43 to +1.71) |
| 33 | `Isoleucine` | +0.08 (-1.76 to +2.18) |
| 34 | `Lactate` | +0.10 (-1.90 to +2.16) |
| 35 | `Leucine` | +0.06 (-2.16 to +2.18) |
| 36 | `Lysine` | -0.01 (-1.64 to +2.05) |
| 37 | `Methylamine` | +0.09 (-1.86 to +1.48) |
| 38 | `Methylguanidine` | -0.09 (-1.50 to +2.27) |
| 39 | `N,N-Dimethylglycine` | +0.23 (-2.51 to +1.51) |
| 40 | `O-Acetylcarnitine` | +0.03 (-1.69 to +2.69) |
| 41 | `Pantothenate` | -0.05 (-1.77 to +2.52) |
| 42 | `Pyroglutamate` | -0.01 (-2.18 to +1.84) |
| 43 | `Pyruvate` | +0.23 (-2.09 to +1.51) |
| 44 | `Quinolinate` | +0.00 (-2.51 to +1.72) |
| 45 | `Serine` | +0.10 (-2.10 to +2.15) |
| 46 | `Succinate` | +0.04 (-1.84 to +1.58) |
| 47 | `Sucrose` | -0.27 (-1.39 to +2.60) |
| 48 | `Tartrate` | -0.21 (-1.56 to +2.87) |
| 49 | `Taurine` | +0.03 (-1.99 to +1.79) |
| 50 | `Threonine` | +0.10 (-2.11 to +1.80) |
| 51 | `Trigonelline` | +0.06 (-1.97 to +1.90) |
| 52 | `Trimethylamine N-oxide` | -0.04 (-1.95 to +2.47) |
| 53 | `Tryptophan` | +0.21 (-1.97 to +1.78) |
| 54 | `Tyrosine` | +0.07 (-2.24 to +1.70) |
| 55 | `Uracil` | +0.15 (-1.90 to +2.07) |
| 56 | `Valine` | +0.30 (-2.10 to +1.61) |
| 57 | `Xylose` | -0.09 (-1.55 to +3.07) |
| 58 | `cis-Aconitate` | +0.32 (-1.89 to +2.00) |
| 59 | `myo-Inositol` | +0.01 (-1.74 to +2.03) |
| 60 | `trans-Aconitate` | -0.05 (-1.83 to +2.08) |
| 61 | `pi-Methylhistidine` | +0.05 (-2.08 to +2.08) |
| 62 | `tau-Methylhistidine` | +0.15 (-2.14 to +1.63) |

- Nothing else is an input: not the wasting class, not the source-class prefix of the sample
  name, not weight, body composition, tumour type, stage or any other clinical variable, and not the acquisition
  or batch fields.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 63), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 63), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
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
