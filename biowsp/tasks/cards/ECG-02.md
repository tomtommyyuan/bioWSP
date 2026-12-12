# Task: hand-write a detector of atrial fibrillation from measurements of 30-second ECG windows

Write, by hand, the weights of a small model that scores whether the heart rhythm in a 30-second window of an
ambulatory ECG is atrial fibrillation, from 14 measurements of the window. The model is never trained: you set
every weight yourself, from what you know about how atrial fibrillation shows in the timing of heartbeats and in
the ECG before each beat.

## Data (you never see it)
- MIT-BIH Atrial Fibrillation Database 1.0.0 (PhysioNet): ten-hour two-channel ambulatory ECG recordings, sampled
  at 250 Hz, of persons with atrial fibrillation, mostly paroxysmal. The 23 records that have signals are used.
  Rhythm was annotated by hand as atrial fibrillation, atrial flutter, AV junctional rhythm or "all other rhythms".
- One item is one 30-second window of a record. Windows do not overlap, and every complete window of every record
  is kept, including windows in which the rhythm changes and windows with noise or without signal.
- Classes, in the order of `classes.txt`: 0 `other_rhythm`, 1 `atrial_fibrillation`. A window is
  `atrial_fibrillation` when atrial fibrillation is annotated for at least half of it. Everything else is
  `other_rhythm`, which includes atrial flutter and junctional rhythm as well as sinus rhythm.
- The 14,607 training windows come from 12 records; 51% of them are `atrial_fibrillation`, and the share differs
  widely between records (from 1% to 100%).
- The hidden test set has 9,816 windows of 8 other records. All windows of a record
  are in one split. The database does not say which records come from the same person.
{{#dev}}
- A dev set of 3,681 windows of 3 further records, which are in neither the training nor the test set, can be
  scored with `python3 eval_dev.py` (see Rules); 7% of its windows are `atrial_fibrillation`.
{{/dev}}

## The input
- Input: a vector `x` of 14 numbers per window, in the order of `features.txt`, measured by fixed code that never
  sees a rhythm annotation:
  - beats are found in the record's first ECG signal by the GQRS detector of the WFDB software at its default
    settings (not the beat file distributed with the database), and the time of a beat is the peak of the main
    deflection of its QRS complex;
  - the RR intervals of a window are the intervals between consecutive beats of that window;
  - the last two measurements look at the signal (0.67 to 40 Hz band-pass filtered) in the window from 280 to 100 ms
    before each beat, where a P wave precedes a conducted beat. The recordings are not calibrated: mV assume the
    WFDB default of 200 analogue-to-digital units per mV.
- Every value is in the unit given; nothing is standardised. Every measurement except `n_beats` needs at least
  5 beats in the window. Where there are fewer it is missing and is replaced by the training median of that
  feature, which happens in 0.5% of the training windows.

| feature | what it is | unit | 1st percentile | median | 99th percentile |
|---|---|---|---|---|---|
| n_beats | detected beats in the 30-second window | count | 25 | 40 | 68 |
| rr_mean_ms | mean of the RR intervals between consecutive beats of the window | ms | 443 | 752 | 1157 |
| rr_median_ms | median RR interval | ms | 420 | 752 | 1152 |
| rr_sd_ms | standard deviation of the RR intervals | ms | 5.69 | 103 | 313 |
| rr_cv | rr_sd_ms / rr_mean_ms | ratio | 0.007 | 0.155 | 0.402 |
| rr_mad_ms | median absolute deviation of the RR intervals from their median | ms | 4 | 40 | 168 |
| rmssd_ms | root mean square of the differences between successive RR intervals | ms | 6.33 | 142 | 466 |
| rmssd_norm | rmssd_ms / rr_mean_ms | ratio | 0.008 | 0.211 | 0.600 |
| pnn20 | share of successive RR differences larger than 20 ms in absolute value | share | 0 | 0.745 | 1 |
| pnn50 | share of successive RR differences larger than 50 ms in absolute value | share | 0 | 0.521 | 0.932 |
| rr_entropy_bits | Shannon entropy of the RR intervals counted in 50 ms bins | bits | 0 | 2.35 | 3.67 |
| rr_tpr | turning-point ratio: share of interior RR intervals that are larger, or smaller, than both of their neighbours | share | 0.273 | 0.591 | 0.829 |
| p_avg_ptp_mv | largest minus smallest value of the beat-averaged signal in the window from 280 to 100 ms before each beat, each beat's straight-line trend removed first | mV | 0.004 | 0.061 | 0.296 |
| p_corr_mean | mean Pearson correlation of each beat's detrended pre-beat window with the average of the other beats' windows | correlation | -0.169 | 0.347 | 0.981 |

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
Maximize the area under the precision-recall curve (AUPRC, average precision) of the score for
`atrial_fibrillation` on the hidden test set; only the ranking of the windows matters. A constant score gives the
share of positive windows. The scores reported are AUPRC, the area under the ROC curve (AUROC) and, counting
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
