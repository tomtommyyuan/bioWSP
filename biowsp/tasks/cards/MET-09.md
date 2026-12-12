# Task: hand-write a model that detects early gastric cancer from a 12-metabolite serum panel

Write, by hand, the weights of a small model that scores how likely a participant has **early**
gastric cancer rather than belonging to one of the other groups of the study (benign gastric disease, advanced
gastric cancer, or healthy), from the measured concentrations of 12 serum metabolites. The model is never
trained: you set every weight yourself.

## Data (you never see it)
- Participants of one deposited serum metabolomics study with a modelling cohort and a separate
  external validation cohort. The 12 inputs are the panel the depositors selected on their own discovery and
  modelling participants; the hidden test is the **external** cohort, which took no part in that selection.
- One item is one participant. Label: 1 `early_gastric_cancer`, 0 `other`. Of the 393 training items,
  199 are positive and 194 are negative.
- Classes, in the order of `classes.txt`: 0 `other`, 1 `early_gastric_cancer`.
- The hidden test set holds 144 participants from 144 independent units.
{{#dev}}
- A dev set of 98 participants (48 positive) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 12 numbers per item, in the order of `features.txt`. Each is the deposited concentration of one named serum
  metabolite, transformed with `log1p`, median-imputed and standardized with the training participants' mean and standard deviation, so **each input is
  roughly standard-normal across participants**.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `Taurine` | -0.31 (-1.66 to +1.99) |
| 1 | `Azelaic acid` | +0.22 (-2.36 to +1.53) |
| 2 | `Phenylacetylglutamine` | +0.09 (-2.30 to +2.62) |
| 3 | `Traumatic acid` | -0.08 (-1.82 to +2.37) |
| 4 | `9,12,13-TODEA` | -0.43 (-0.83 to +3.02) |
| 5 | `12-HETE` | -0.45 (-1.09 to +2.64) |
| 6 | `Monoethylhexyl phthalic acid` | -0.24 (-1.21 to +3.01) |
| 7 | `Hypoxanthine` | -0.05 (-3.75 to +2.69) |
| 8 | `Sphingosine` | -0.32 (-1.51 to +2.41) |
| 9 | `5'-Methylthioadenosine` | +0.10 (-1.97 to +2.60) |
| 10 | `Glycyl-Phenylalanine` | -0.52 (-1.06 to +2.79) |
| 11 | `Niacinamide` | -0.17 (-2.89 to +1.95) |

- Nothing else is an input: not the source group, not clinical stage or any other clinical
  variable, not the cohort or participant identifier.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 12), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 12), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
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
