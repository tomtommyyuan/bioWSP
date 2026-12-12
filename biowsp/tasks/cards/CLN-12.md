# Task: hand-write a model that predicts a newborn's need for prolonged assisted ventilation from antepartum variables alone

Write, by hand, the weights of a small model that scores how likely a newborn needed assisted ventilation for more than six hours, from 13 numbers known
**before** labour: the mother's age, her pre-pregnancy body-mass index, her obstetric history and two
pre-pregnancy risk factors. The model is never trained: you set every weight yourself, from what you know about
perinatal risk.

## Data (you never see it)
- Birth records of the national natality files. One item is one birth record.
- Label: 1 `ventilated_over_6h`, 0 `not_ventilated_over_6h`, as the birth certificate records it. Of the 36,424 training births,
  672 are positive and 35,752 are negative. A record whose
  reporting flag is not set, or whose value is unknown, is **not in the data at all**.
- Classes, in the order of `classes.txt`: 0 `not_ventilated_over_6h`, 1 `ventilated_over_6h`.
- Train is 2022, dev is 2023 and the hidden test set is 36,208 births of 2024: the model must hold
  in a later year.
{{#dev}}
- A dev set of 35,702 births of the next year (796 positive) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 13 numbers per birth, in the order of `features.txt`.
- `MAGER` is the mother's age in years; `BMI` her pre-pregnancy body-mass index; `PRIORLIVE`, `PRIORDEAD` and
  `PRIORTERM` the numbers of prior live births, prior fetal deaths and prior other terminations; `RF_PDIAB` and
  `RF_PHYPE` are 1 / 0 indicators of **pre-pregnancy** diabetes and hypertension.
- `missing__*` is 1 where that field was missing, out of its codebook range, or not reported, and 0 otherwise.
  When it is 1 the field itself holds the **training** median, so a missing value is a stated state and not a
  measurement.
- The seven base inputs (not the unscaled 0/1 missingness indicators) are standardized with the training year's mean and standard deviation, so each is roughly
  standard-normal and a larger value means more of that quantity than the 2022 average.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `MAGER` | +0.09 (-1.99 to +2.17) |
| 1 | `BMI` | -0.20 (-1.50 to +3.12) |
| 2 | `PRIORLIVE` | -0.10 (-0.85 to +3.64) |
| 3 | `PRIORDEAD` | -0.08 (-0.08 to +5.82) |
| 4 | `PRIORTERM` | -0.48 (-0.48 to +3.87) |
| 5 | `RF_PDIAB` | -0.11 (-0.11 to +9.37) |
| 6 | `RF_PHYPE` | -0.17 (-0.17 to +5.80) |
| 7 | `missing__BMI` | +0.00 (+0.00 to +1.00) |
| 8 | `missing__PRIORLIVE` | +0.00 (+0.00 to +0.00) |
| 9 | `missing__PRIORDEAD` | +0.00 (+0.00 to +0.00) |
| 10 | `missing__PRIORTERM` | +0.00 (+0.00 to +0.00) |
| 11 | `missing__RF_PDIAB` | +0.00 (+0.00 to +0.00) |
| 12 | `missing__RF_PHYPE` | +0.00 (+0.00 to +0.00) |

- Nothing else is an input: **no intrapartum or postpartum information at all** -- not the length of the
  pregnancy at delivery, not plurality, not the mode of delivery, not birthweight, not delivery complications,
  not the Apgar score -- and not the other neonatal endpoint, nor the record's year or row number.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 13), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 13), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) over the hidden test births; only the ranking matters (a constant
score gives 0.5). The positive class is rare, so a model that predicts everyone negative still scores 0.5.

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
