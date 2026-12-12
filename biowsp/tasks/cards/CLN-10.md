# Task: hand-write a model that predicts five-year mortality after a breast-cancer diagnosis

Write, by hand, the weights of a small model that scores how likely a woman diagnosed with breast cancer died
of any cause within five years, from 25 numbers describing her tumour at diagnosis: seven routine clinical
variables and the expression of fifteen genes measured in the same tumour. The model is never trained: you set
every weight yourself, from what you know about breast-cancer prognosis.

## Data (you never see it)
- People of one large public breast-cancer cohort with matched clinical annotation and tumour expression
  profiling.
- One item is one person. Label: 1 `died_within_5y` (death from any cause within five years of diagnosis),
  0 `alive_at_5y`. Of the 1,129 training people, 254 died within five
  years and 875 did not. A person whose follow-up ended before five years without a
  death is **not** in the data at all: she is neither a 1 nor a 0.
- Classes, in the order of `classes.txt`: 0 `alive_at_5y`, 1 `died_within_5y`.
- The hidden test set holds 380 people, none of them in training.
{{#dev}}
- A dev set of 407 people (95 deaths) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 25 numbers per person, in the order of `features.txt`.
- `age_years`, `tumor_size_mm`, `positive_nodes` and `histologic_grade` are the routine baseline measurements.
  `er_positive`, `pr_positive` and `her2_positive` are 1 / 0 receptor-status indicators.
- `expr_*` are **log2 expression intensities** of fifteen genes measured in the same tumour: the proliferation
  genes `MKI67`, `AURKA`, `BIRC5`, `CCNB1`, `MYBL2`; the hormone-receptor and HER2 genes `ESR1`, `PGR`, `ERBB2`,
  `GRB7`; and `BCL2`, `SCUBE2`, `BAG1`, `MMP11`, `CD68`, `GSTM1`.
- `missing__*` is 1 where that measurement was missing for this person and 0 where it was present. When it is 1
  the measurement itself has been filled with the **training** median, so a missing value is a stated state.
- The 22 measurement/status inputs are standardized with the training people's mean and standard deviation.
  Missingness indicators remain unscaled 0/1. A larger standardized measurement means more of that quantity
  than the training average.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `age_years` | +0.07 (-2.32 to +1.99) |
| 1 | `tumor_size_mm` | -0.24 (-1.35 to +3.30) |
| 2 | `positive_nodes` | -0.48 (-0.48 to +4.25) |
| 3 | `histologic_grade` | +0.86 (-2.27 to +0.86) |
| 4 | `er_positive` | +0.55 (-1.82 to +0.55) |
| 5 | `pr_positive` | +0.90 (-1.11 to +0.90) |
| 6 | `her2_positive` | -0.37 (-0.37 to +2.67) |
| 7 | `expr_ERBB2` | -0.16 (-1.91 to +2.71) |
| 8 | `expr_ESR1` | +0.29 (-1.95 to +1.42) |
| 9 | `expr_PGR` | -0.31 (-1.16 to +2.77) |
| 10 | `expr_MKI67` | -0.18 (-1.68 to +3.04) |
| 11 | `expr_AURKA` | -0.09 (-1.76 to +2.50) |
| 12 | `expr_BIRC5` | -0.14 (-1.70 to +2.61) |
| 13 | `expr_CCNB1` | -0.07 (-1.81 to +2.65) |
| 14 | `expr_MYBL2` | -0.03 (-2.38 to +2.62) |
| 15 | `expr_BCL2` | +0.11 (-2.23 to +2.01) |
| 16 | `expr_SCUBE2` | -0.00 (-1.61 to +2.11) |
| 17 | `expr_BAG1` | -0.18 (-1.59 to +3.62) |
| 18 | `expr_MMP11` | +0.20 (-2.59 to +1.68) |
| 19 | `expr_CD68` | -0.21 (-1.45 to +2.88) |
| 20 | `expr_GSTM1` | -0.57 (-0.89 to +2.90) |
| 21 | `expr_GRB7` | -0.29 (-1.39 to +3.37) |
| 22 | `missing__tumor_size_mm` | +0.00 (+0.00 to +1.00) |
| 23 | `missing__positive_nodes` | +0.00 (+0.00 to +1.00) |
| 24 | `missing__histologic_grade` | +0.00 (+0.00 to +1.00) |

- Nothing else is an input: not the survival status or follow-up duration, not the treatment received, not any
  post-baseline recurrence, not the inferred molecular subtype, and not the cohort or sample identifier.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 25), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 25), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) over the hidden test people; only the ranking matters (a constant
score gives 0.5).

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
