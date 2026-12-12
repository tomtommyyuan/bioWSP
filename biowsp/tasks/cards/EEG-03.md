# Task: hand-write a model of imagined left-fist versus right-fist movement from scalp EEG

Write, by hand, the weights of a small model that tells whether a person was imagining a movement of the left fist
or of the right fist during one trial, from 48 measurements of the sensorimotor rhythms of their scalp EEG in that
trial. The model is never trained: you set every weight yourself, from what you know about how imagined hand
movement changes these rhythms.

## Data (you never see it)
- EEG Motor Movement/Imagery Dataset 1.0.0 (PhysioNet; recorded with BCI2000): healthy volunteers, 64 electrodes of
  the international 10-10 system, 160 Hz. In the three runs used here a target appeared on the left or on the right
  side of a screen and the volunteer **imagined** opening and closing the fist of that side until the target
  disappeared, about 4 s later, then relaxed for about 4 s. The runs with executed movement, the runs with both
  fists or both feet and the rest recordings are not used.
- One item is one trial: 15 per run, 45 per person. Classes, in the order of `classes.txt`: 0 `left_fist` (target
  on the left), 1 `right_fist` (target on the right). In the training split 49.4% of
  the 1,710 trials (38 persons) are `right_fist`.
- One unit is one person; all trials of a person are in the same split. 5 of the 109 volunteers were
  left out before anything was scored because their files are not in the documented format (sampling rate, run
  length, event list). The hidden test set has 2,250 trials from 50 other persons, set apart by
  a hash of the subject identifier. The model is applied to people it has never seen, with no calibration trial
  from them.
{{#dev}}
- A dev set of 720 trials from 16 other persons can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 48 numbers per trial, in the order of `features.txt`, computed from the EEG of that trial by fixed
  code. The time at which the target appeared was used to cut the trial; which side it appeared on was not, and no
  event code or annotation is an input. Values are in dB and are not standardised.
- Sites: nine positions over the sensorimotor cortex, FC3, FCz, FC4, C3, Cz, C4, CP3, CPz, CP4. Odd numbers are over the
  left hemisphere, even numbers over the right, `z` is the midline. Each is taken as a local (Laplacian)
  derivation: the electrode minus the mean of its four nearest neighbours.
- Bands: mu (8 to 13 Hz) and beta (13 to 30 Hz); power is a Welch estimate (1 s Hann segments, half overlapping).
- `<band>_<site>_db`: power of the band at the site during imagery, from 0.5 s to 4 s after the
  target appeared (the first half second, which holds the visual response to the target, is not used), in
  dB re 1 uV^2.
- `<band>_<site>_erd_db`: that power minus the power in the 2 s before the target appeared (the end of
  the preceding rest), in dB. Negative: the rhythm was weaker during imagery than just before it (event-related
  desynchronisation); positive: stronger.
- `<band>_<left>_minus_<right>_db` and `<band>_<left>_minus_<right>_erd_db`: the value at the left-hemisphere site
  minus the value at its mirror site on the right.
- No artefact is removed and no channel is rejected. A missing value cannot occur: every trial has all 48 values.

| feature | what it is | unit | typical range (1st to 99th percentile, training split) |
|---|---|---|---|
| mu_FC3_db | mu power at FC3 during imagery | dB re 1 uV^2 | -9.3 to 17.3 |
| mu_FCz_db | mu power at FCz during imagery | dB re 1 uV^2 | -11.7 to 18.3 |
| mu_FC4_db | mu power at FC4 during imagery | dB re 1 uV^2 | -8.46 to 28.6 |
| mu_C3_db | mu power at C3 during imagery | dB re 1 uV^2 | -11.7 to 15.2 |
| mu_Cz_db | mu power at Cz during imagery | dB re 1 uV^2 | -14.9 to 20.1 |
| mu_C4_db | mu power at C4 during imagery | dB re 1 uV^2 | -11.3 to 40.4 |
| mu_CP3_db | mu power at CP3 during imagery | dB re 1 uV^2 | -9.99 to 15.4 |
| mu_CPz_db | mu power at CPz during imagery | dB re 1 uV^2 | -14.3 to 16.2 |
| mu_CP4_db | mu power at CP4 during imagery | dB re 1 uV^2 | -11.2 to 28.3 |
| beta_FC3_db | beta power at FC3 during imagery | dB re 1 uV^2 | -5.77 to 23.8 |
| beta_FCz_db | beta power at FCz during imagery | dB re 1 uV^2 | -6.05 to 19.1 |
| beta_FC4_db | beta power at FC4 during imagery | dB re 1 uV^2 | -6.15 to 28.7 |
| beta_C3_db | beta power at C3 during imagery | dB re 1 uV^2 | -9.04 to 21.2 |
| beta_Cz_db | beta power at Cz during imagery | dB re 1 uV^2 | -10.4 to 20.7 |
| beta_C4_db | beta power at C4 during imagery | dB re 1 uV^2 | -9.42 to 39.9 |
| beta_CP3_db | beta power at CP3 during imagery | dB re 1 uV^2 | -6.43 to 15.7 |
| beta_CPz_db | beta power at CPz during imagery | dB re 1 uV^2 | -7.72 to 15.1 |
| beta_CP4_db | beta power at CP4 during imagery | dB re 1 uV^2 | -6.76 to 28.1 |
| mu_FC3_erd_db | mu power at FC3, imagery minus the 2 s before the cue | dB | -6.88 to 6.56 |
| mu_FCz_erd_db | mu power at FCz, imagery minus the 2 s before the cue | dB | -7.28 to 6.51 |
| mu_FC4_erd_db | mu power at FC4, imagery minus the 2 s before the cue | dB | -7.64 to 6.84 |
| mu_C3_erd_db | mu power at C3, imagery minus the 2 s before the cue | dB | -10.8 to 6.98 |
| mu_Cz_erd_db | mu power at Cz, imagery minus the 2 s before the cue | dB | -7.66 to 7.31 |
| mu_C4_erd_db | mu power at C4, imagery minus the 2 s before the cue | dB | -11 to 8.74 |
| mu_CP3_erd_db | mu power at CP3, imagery minus the 2 s before the cue | dB | -9.92 to 7.22 |
| mu_CPz_erd_db | mu power at CPz, imagery minus the 2 s before the cue | dB | -8.3 to 7.1 |
| mu_CP4_erd_db | mu power at CP4, imagery minus the 2 s before the cue | dB | -8.84 to 8.03 |
| beta_FC3_erd_db | beta power at FC3, imagery minus the 2 s before the cue | dB | -5.28 to 4.45 |
| beta_FCz_erd_db | beta power at FCz, imagery minus the 2 s before the cue | dB | -4.83 to 4.57 |
| beta_FC4_erd_db | beta power at FC4, imagery minus the 2 s before the cue | dB | -5.08 to 4.6 |
| beta_C3_erd_db | beta power at C3, imagery minus the 2 s before the cue | dB | -6.98 to 5.91 |
| beta_Cz_erd_db | beta power at Cz, imagery minus the 2 s before the cue | dB | -5.52 to 5.23 |
| beta_C4_erd_db | beta power at C4, imagery minus the 2 s before the cue | dB | -7.72 to 5.81 |
| beta_CP3_erd_db | beta power at CP3, imagery minus the 2 s before the cue | dB | -5.78 to 5.2 |
| beta_CPz_erd_db | beta power at CPz, imagery minus the 2 s before the cue | dB | -5.4 to 4.68 |
| beta_CP4_erd_db | beta power at CP4, imagery minus the 2 s before the cue | dB | -5.26 to 5.93 |
| mu_FC3_minus_FC4_db | mu power during imagery, FC3 minus FC4 | dB | -12.7 to 10.2 |
| mu_C3_minus_C4_db | mu power during imagery, C3 minus C4 | dB | -30.3 to 11.7 |
| mu_CP3_minus_CP4_db | mu power during imagery, CP3 minus CP4 | dB | -17.6 to 7.8 |
| beta_FC3_minus_FC4_db | beta power during imagery, FC3 minus FC4 | dB | -12 to 7.35 |
| beta_C3_minus_C4_db | beta power during imagery, C3 minus C4 | dB | -28.9 to 10.8 |
| beta_CP3_minus_CP4_db | beta power during imagery, CP3 minus CP4 | dB | -16.6 to 5.71 |
| mu_FC3_minus_FC4_erd_db | mu change from before the cue, FC3 minus FC4 | dB | -7.44 to 7.9 |
| mu_C3_minus_C4_erd_db | mu change from before the cue, C3 minus C4 | dB | -9.64 to 9.95 |
| mu_CP3_minus_CP4_erd_db | mu change from before the cue, CP3 minus CP4 | dB | -9.51 to 7.87 |
| beta_FC3_minus_FC4_erd_db | beta change from before the cue, FC3 minus FC4 | dB | -5.34 to 5.08 |
| beta_C3_minus_C4_erd_db | beta change from before the cue, C3 minus C4 | dB | -5.7 to 6.87 |
| beta_CP3_minus_CP4_erd_db | beta change from before the cue, CP3 minus CP4 | dB | -5.42 to 4.51 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the larger logit (`right_fist` when logits[1] > logits[0])
- `W0`: shape (2, 48), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 48), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the balanced accuracy on the hidden test set: the mean of the share of left-fist trials answered
`left_fist` and the share of right-fist trials answered `right_fist`. A model that gives one answer for every trial
scores 0.5. The scores reported are balanced accuracy, accuracy, the recall of each class, the AUROC of the score
and the share of trials answered `right_fist`.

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
