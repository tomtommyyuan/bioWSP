# Task: hand-write a model that tells parkinsonian gait from a control's, from foot-force signals

Write, by hand, the weights of a small model that scores how likely a person has Parkinson's disease rather than
being a control, from 14 numbers summarising the vertical ground reaction force under their two feet during one
usual-paced walk. The model is never trained: you set every weight yourself, from what you know about how
Parkinson's disease changes walking.

## Data (you never see it)
- Subjects of a public gait database. Force-sensitive insoles under each foot recorded the vertical ground
  reaction force while the subject walked at their own usual pace on level ground.
- One item is one subject's usual-paced walk. Label: 1 `parkinsons`, 0 `control`, as the database records it.
  Of the 99 training subjects, 58 have Parkinson's disease and
  41 are controls.
- Classes, in the order of `classes.txt`: 0 `control`, 1 `parkinsons`.
- The hidden test set holds 32 subjects, none of them in training.
{{#dev}}
- A dev set of 32 subjects (18 with Parkinson's disease) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 14 numbers per subject, in the order of `features.txt`. For each foot
  (`left_`, `right_`): the mean stride time in seconds, the coefficient of variation of stride time (how
  irregular the rhythm is), the stance fraction (the share of the gait cycle the foot is on the ground) and the
  normalized mean load. Two further inputs summarise left-right asymmetry.
- Every input is standardized with the training subjects' mean and standard deviation, so each is roughly
  standard-normal across subjects. A larger `*_stride_cv` means a more variable rhythm; a larger
  `*_stance_fraction` means longer double support.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `left_stride_mean_s` | -0.11 (-1.44 to +3.80) |
| 1 | `left_stride_cv` | -0.25 (-1.19 to +2.85) |
| 2 | `left_stance_fraction` | -0.16 (-1.47 to +1.83) |
| 3 | `left_normalized_mean_load` | -0.03 (-2.20 to +2.41) |
| 4 | `left_normalized_force_p95` | -0.17 (-1.90 to +2.74) |
| 5 | `left_normalized_force_iqr` | -0.00 (-1.70 to +2.57) |
| 6 | `right_stride_mean_s` | -0.13 (-1.52 to +3.87) |
| 7 | `right_stride_cv` | -0.21 (-1.34 to +2.47) |
| 8 | `right_stance_fraction` | -0.15 (-1.79 to +3.14) |
| 9 | `right_normalized_mean_load` | +0.03 (-2.41 to +2.20) |
| 10 | `right_normalized_force_p95` | -0.14 (-1.85 to +2.96) |
| 11 | `right_normalized_force_iqr` | +0.02 (-2.37 to +2.07) |
| 12 | `stride_time_asymmetry` | -0.53 (-0.59 to +4.06) |
| 13 | `stance_fraction_asymmetry` | -0.22 (-1.05 to +3.84) |

- Nothing else is an input: not the group label, not the subject identifier (its `Pt` / `Co` element **is** the
  label), and **not age, sex, height or weight** -- those four fields enter only a separate demographic
  comparator. Disease stage, UPDRS, TUAG and study identity enter neither model.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 14), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 14), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) over the hidden test subjects; only the ranking matters (a
constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a predicted patient,
accuracy, sensitivity and specificity.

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
