# Task: hand-write a model that predicts how much a bronchodilator raises someone's FEV1

Write, by hand, the weights of a small model that predicts, **in millilitres**, how much a person's forced
expiratory volume in one second (FEV1) changes after they inhale a bronchodilator, from 13 numbers measured
**before** the bronchodilator. The model is never trained: you set every weight yourself, from what you know
about airway reversibility.

## Data (you never see it)
- Adults aged 18 to 79 examined in a national health survey, who completed spirometry both before and after a
  bronchodilator, with all four quality grades A or B.
- One item is one person. The target is the **measured** change `post FEV1 - pre FEV1` in millilitres. It is a
  real signed quantity: of the 366 training people the change runs from
  -299 mL to 1,227 mL with a median of 143 mL.
  **Negative changes are kept** -- some people measure slightly worse after the bronchodilator.
- Train is the 2007-2008 cycle, dev the 2009-2010 cycle, and the hidden test set is 276 people of
  the 2011-2012 cycle: the model must hold in a later cycle.
{{#dev}}
- A dev set of 334 people of the next survey cycle can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 13 numbers per person, in the order of `features.txt`.
- `baseline_fev1_ml`, `baseline_fvc_ml`, `baseline_pef_ml_s` and `baseline_fef25_75_ml_s` are the
  **pre**-bronchodilator measurements; `baseline_fev1_fvc` is their ratio FEV1/FVC, the usual obstruction index.
  `age_years`, `sex_code` (raw NHANES code 1 male, 2 female; a larger standardized value denotes female) and `height_cm` set how large a normal lung is for this person.
  `ever_100_cigarettes`, `current_smoker` and `wheeze_past_year` are 1 / 0 items.
- `missing__*` is 1 where that item was missing and 0 otherwise; when it is 1 the item holds the **training**
  median.
- The eleven measurement/status inputs are standardized with the training people's mean and standard
  deviation. Missingness indicators remain unscaled 0/1. A larger standardized measurement means more
  of that quantity than the training average.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `age_years` | +0.16 (-1.86 to +1.61) |
| 1 | `sex_code` | -0.79 (-0.79 to +1.27) |
| 2 | `height_cm` | -0.05 (-2.05 to +2.21) |
| 3 | `baseline_fev1_ml` | -0.02 (-1.98 to +2.37) |
| 4 | `baseline_fvc_ml` | -0.02 (-1.94 to +2.33) |
| 5 | `baseline_pef_ml_s` | -0.03 (-2.12 to +2.25) |
| 6 | `baseline_fef25_75_ml_s` | -0.15 (-1.66 to +2.56) |
| 7 | `baseline_fev1_fvc` | +0.15 (-3.17 to +1.91) |
| 8 | `ever_100_cigarettes` | +0.73 (-1.36 to +0.73) |
| 9 | `current_smoker` | -0.72 (-0.72 to +1.39) |
| 10 | `wheeze_past_year` | -0.54 (-0.54 to +1.86) |
| 11 | `missing__ever_100_cigarettes` | +0.00 (+0.00 to +1.00) |
| 12 | `missing__current_smoker` | +0.00 (+0.00 to +1.00) |

- Nothing else is an input: **no post-bronchodilator measurement of any kind**, no post-test quality flag, no
  obstruction-selection flag, and **not the survey stratum, primary sampling unit or examination weight** --
  those exist in the source and are used only for a separate, pre-declared sensitivity analysis.

## The model
    prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)
- `W0`: shape (1, 13), `b`: shape (1,). The output is the predicted change **in millilitres**, not a z-score.
- Optional hidden layer: `W1`: (H, 13), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these three keys out
  for a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these
keys. `features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`.

## Goal
**Minimize** the mean absolute error, in millilitres, over the hidden test people. Predicting the same number
for everyone is allowed and is one of the comparators; the training median change is
143 mL.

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
