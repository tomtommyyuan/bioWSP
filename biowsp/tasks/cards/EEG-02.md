# Task: hand-write a seizure detector for windows of scalp EEG

Write, by hand, the weights of a small model that scores whether a 4-second window of a patient's scalp EEG lies
inside an epileptic seizure, from 37 measurements of that window. The model is never trained: you set every weight
yourself, from what you know about how seizures and the background EEG look in such measurements.

## Data (you never see it)
- CHB-MIT Scalp EEG Database 1.0.0 (PhysioNet): continuous scalp EEG of children and young adults (1.5 to 22 years)
  with intractable seizures, monitored for up to several days after withdrawal of anti-seizure medication. 256 Hz,
  electrodes of the international 10-20 system in a bipolar montage.
- One item is one 4-second window. Every recording file is cut into consecutive, non-overlapping windows from its
  first sample, and every window is an item: the whole monitoring stream is scored, day and night, with its
  artefacts, not only the files that hold a seizure. Nothing is subsampled.
- Label: 1 `ictal` when at least half of the window lies between the start and the end of a seizure as the
  clinicians of the source annotated them, 0 `non_ictal` otherwise. In the training split 0.47% of
  the windows are ictal: 1,733 of 369,140, from 106 seizures in
  410 hours of 11 patients.
- Classes, in the order of `classes.txt`: 0 `non_ictal`, 1 `ictal`.
- One unit is one patient; all recordings of a patient are in the same split. The hidden test set has
  425,603 windows (473 hours) from 8 other patients, set apart by a hash of
  the patient identifier. The model is applied to patients it has never seen.
{{#dev}}
- A dev set of 70,700 windows (79 hours, 29 seizures) from 3 other patients can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 37 numbers per window, in the order of `features.txt`, computed from the signal of that window by
  fixed code that never saw a seizure annotation. Values are in physical units and are not standardised.
- Channels: 18 bipolar channels of the 10-20 system,
  FP1-F7, F7-T7, T7-P7, P7-O1, FP1-F3, F3-C3, C3-P3, P3-O1, FP2-F4,
  F4-C4, C4-P4, P4-O2, FP2-F8, F8-T8, T8-P8, P8-O2, FZ-CZ, CZ-PZ.
  Every quantity is measured on each channel and then summarised over the channels: `_mean` is the mean, `_max`
  the largest and `_min` the smallest value among the channels. A channel that is flat in the window is left out
  of the summaries. No artefact is removed.
- `line_length`: the mean absolute difference between consecutive samples times the sampling rate (uV per second),
  as 20 * log10. `rms`: the standard deviation of the window in uV, as 20 * log10. Both are taken after a
  0.5 to 45 Hz band-pass. `delta`, `theta`, `alpha`, `beta`, `gamma`: Welch band power
  (2 s Hann segments, half overlapping) in dB re 1 uV^2.
- `_rel_db`: the value minus the median of the same quantity over all windows of the same recording file (a file
  is one to four hours long): how far the window is from that file's typical level, in dB. This is the only
  normalisation; it uses the signal alone and is the same in every split.
- `mobility` (Hz): the standard deviation of the sample-to-sample difference over that of the signal, times
  256 / (2 pi): the frequency of a sine with that ratio. `complexity`: the mobility of the difference signal over
  the mobility of the signal (1 for a sine, larger for an irregular signal). Both after the band-pass. `entropy`:
  Shannon entropy of the power spectrum between 0.5 and 45 Hz divided by its largest
  possible value: near 0 for a single rhythm, 1 for a flat spectrum.
- A missing value cannot occur. A window in which no channel is recording gets -40 dB for the amplitude summaries
  and 0 for mobility, complexity and entropy.

| feature | what it is | unit | typical range (1st to 99th percentile, training split) |
|---|---|---|---|
| line_length_mean_db | line length, mean over the channels | dB re 1 uV/s | 50.5 to 85.4 |
| line_length_max_db | line length, largest over the channels | dB re 1 uV/s | 53.3 to 89.7 |
| rms_mean_db | RMS amplitude, mean over the channels | dB re 1 uV | 18.9 to 42.7 |
| rms_max_db | RMS amplitude, largest over the channels | dB re 1 uV | 21.8 to 46.9 |
| delta_mean_db | delta power (0.5 to 4 Hz), mean over the channels | dB re 1 uV^2 | 14.7 to 38.9 |
| delta_max_db | delta power (0.5 to 4 Hz), largest over the channels | dB re 1 uV^2 | 18.3 to 46.8 |
| theta_mean_db | theta power (4 to 8 Hz), mean over the channels | dB re 1 uV^2 | 10.4 to 31.9 |
| theta_max_db | theta power (4 to 8 Hz), largest over the channels | dB re 1 uV^2 | 13.7 to 38.5 |
| alpha_mean_db | alpha power (8 to 13 Hz), mean over the channels | dB re 1 uV^2 | 6.99 to 33.4 |
| alpha_max_db | alpha power (8 to 13 Hz), largest over the channels | dB re 1 uV^2 | 10.5 to 38.5 |
| beta_mean_db | beta power (13 to 30 Hz), mean over the channels | dB re 1 uV^2 | 6.67 to 38.6 |
| beta_max_db | beta power (13 to 30 Hz), largest over the channels | dB re 1 uV^2 | 9.95 to 42.9 |
| gamma_mean_db | gamma power (30 to 45 Hz), mean over the channels | dB re 1 uV^2 | -0.616 to 41.1 |
| gamma_max_db | gamma power (30 to 45 Hz), largest over the channels | dB re 1 uV^2 | 2.32 to 46.5 |
| line_length_mean_rel_db | line length, mean over the channels, minus the file's median window | dB | -7.33 to 11.8 |
| line_length_max_rel_db | line length, largest over the channels, minus the file's median window | dB | -10.2 to 15.3 |
| rms_mean_rel_db | RMS amplitude, mean over the channels, minus the file's median window | dB | -7.04 to 9.62 |
| rms_max_rel_db | RMS amplitude, largest over the channels, minus the file's median window | dB | -10.7 to 12.1 |
| delta_mean_rel_db | delta power (0.5 to 4 Hz), mean over the channels, minus the file's median window | dB | -7.91 to 11.4 |
| delta_max_rel_db | delta power (0.5 to 4 Hz), largest over the channels, minus the file's median window | dB | -13.3 to 13.6 |
| theta_mean_rel_db | theta power (4 to 8 Hz), mean over the channels, minus the file's median window | dB | -5.85 to 8.96 |
| theta_max_rel_db | theta power (4 to 8 Hz), largest over the channels, minus the file's median window | dB | -9.1 to 11.4 |
| alpha_mean_rel_db | alpha power (8 to 13 Hz), mean over the channels, minus the file's median window | dB | -7.5 to 9.67 |
| alpha_max_rel_db | alpha power (8 to 13 Hz), largest over the channels, minus the file's median window | dB | -9.27 to 13 |
| beta_mean_rel_db | beta power (13 to 30 Hz), mean over the channels, minus the file's median window | dB | -6.59 to 12.8 |
| beta_max_rel_db | beta power (13 to 30 Hz), largest over the channels, minus the file's median window | dB | -10.4 to 14.5 |
| gamma_mean_rel_db | gamma power (30 to 45 Hz), mean over the channels, minus the file's median window | dB | -11.8 to 17.6 |
| gamma_max_rel_db | gamma power (30 to 45 Hz), largest over the channels, minus the file's median window | dB | -15.1 to 19.4 |
| mobility_mean_hz | Hjorth mobility, mean over the channels | Hz | 3.14 to 28.7 |
| mobility_min_hz | Hjorth mobility, smallest over the channels | Hz | 2.1 to 23 |
| mobility_max_hz | Hjorth mobility, largest over the channels | Hz | 4.18 to 34.4 |
| complexity_mean | Hjorth complexity, mean over the channels | - | 1.23 to 5.17 |
| complexity_min | Hjorth complexity, smallest over the channels | - | 1.11 to 3.66 |
| complexity_max | Hjorth complexity, largest over the channels | - | 1.42 to 8.78 |
| entropy_mean | spectral entropy (0.5 to 45 Hz), mean over the channels | 0 to 1 | 0.456 to 0.865 |
| entropy_min | spectral entropy (0.5 to 45 Hz), smallest over the channels | 0 to 1 | 0.289 to 0.752 |
| entropy_max | spectral entropy (0.5 to 45 Hz), largest over the channels | 0 to 1 | 0.553 to 0.964 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 37), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 37), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the precision-recall curve (AUPRC, average precision) of the score on the hidden test set,
at the prevalence the monitoring stream has; only the ranking of the windows matters. A constant score gives the
share of ictal windows, about 0.0047 in the training split. The scores reported are AUPRC and AUROC, and,
counting score > 0 as a flagged window: sensitivity and specificity over windows, the share of windows flagged, the
number of seizures with at least one flagged window, and false alarms per hour (a false alarm is a run of
consecutive flagged windows none of which touches a seizure).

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
