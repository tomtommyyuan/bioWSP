# Task: hand-write a classifier of heartbeat types from measurements of single-lead ECG beats

Write, by hand, the weights of a small model that assigns each heartbeat of an ambulatory ECG to one of four types,
from 17 measurements of the beat. The model is never trained: you set every weight yourself, from what you know
about how ectopic beats differ from normal beats in their timing and their shape.

## Data (you never see it)
- MIT-BIH Arrhythmia Database 1.0.0 (PhysioNet): half-hour two-channel ambulatory ECG recordings digitised at
  360 Hz, in which two cardiologists labelled every beat. The four records with paced beats are left out, as the
  AAMI recommended practice for testing arrhythmia detectors does; 44 records of 43 patients are used.
- One item is one beat found by an automatic QRS detector in the lead called MLII (a modified limb lead II), not a
  beat position marked by a person. The beat takes the type of the cardiologists' beat label within 150 ms of it.
  Detected beats without such a label and beats the cardiologists called unclassifiable are not scored, and a
  labelled beat that the detector missed is not an item.
- Classes, in the order of `classes.txt`, grouped as the AAMI EC57 standard groups the database's beat labels:
  0 `normal`: normal beats and bundle-branch-block beats (left, right or unspecified);
  1 `supraventricular_ectopic`: atrial, aberrated atrial, nodal (junctional) and supraventricular premature
    beats, and atrial, nodal and supraventricular escape beats;
  2 `ventricular_ectopic`: premature ventricular contractions, R-on-T ones included, and ventricular escape beats;
  3 `fusion`: fusion of a ventricular and a normal beat.
- The 51,386 training beats come from 22 patients: `normal` 45,518 beats in 22 patients; `supraventricular_ectopic`
  1,242 beats in 16 patients; `ventricular_ectopic` 3,866 beats in 14 patients; `fusion` 760 beats in 7 patients.
- The hidden test set has 37,713 beats of 15 other patients. All beats of a patient
  are in one split, so no test patient has a beat among the training beats.
{{#dev}}
- A dev set of 11,259 beats of 6 further patients, who are in neither the training nor the test set, can be scored
  with `python3 eval_dev.py` (see Rules): `normal` 9,743 beats in 6 patients; `supraventricular_ectopic` 1,419
  beats in 3 patients; `ventricular_ectopic` 90 beats in 5 patients; `fusion` 7 beats in 2 patients.
{{/dev}}

## The input
- Input: a vector `x` of 17 numbers per beat, in the order of `features.txt`, measured by fixed code that never
  sees a label:
  - beats are found by the GQRS detector of the WFDB software at its default settings, and the time of a beat is
    its fiducial point, the peak of the main deflection of its QRS complex;
  - shape is measured on the signal after a 0.67 to 40 Hz band-pass filter, in mV relative to the filter's baseline;
    "local" quantities compare the beat with its neighbours in the same recording (the 10 RR intervals around
    it, or the 20 measured beats around it), so they are relative to that patient's rhythm and beat shape at that
    time, whatever those are.
- Every value is in the unit given; nothing is standardised and no value is missing.

| feature | what it is | unit | 1st percentile | median | 99th percentile |
|---|---|---|---|---|---|
| rr_prev_ms | interval from the previous detected beat to this one | ms | 375 | 750 | 1314 |
| rr_next_ms | interval from this beat to the next detected beat | ms | 375 | 750 | 1314 |
| rr_local_ms | median of the 10 intervals around the beat (the 5 before it and the 5 after it) | ms | 442 | 746 | 1192 |
| rr_prev_ratio | rr_prev_ms / rr_local_ms | ratio | 0.574 | 1 | 1.63 |
| rr_next_ratio | rr_next_ms / rr_local_ms | ratio | 0.570 | 1 | 1.62 |
| r_amp_mv | signed amplitude of the main QRS deflection, at the beat's fiducial point | mV | -1.34 | 1.48 | 2.81 |
| qrs_ptp_mv | largest minus smallest value within 100 ms of the fiducial point | mV | 0.590 | 1.88 | 3.48 |
| qrs_area_abs_mvms | area under the absolute signal within 100 ms of the fiducial point | mV*ms | 16.2 | 65.7 | 221 |
| qrs_area_net_mvms | signed area of the signal within 100 ms of the fiducial point | mV*ms | -71.5 | 12.1 | 159 |
| r_halfwidth_ms | width of the main deflection at 50% of its peak amplitude | ms | 16.1 | 24.4 | 87.2 |
| qrs_width_ms | extent of the QRS complex: from the first to the last instant, within 150 ms of the fiducial point, at which the absolute slope averaged over 20 ms is at least 20% of its maximum | ms | 47.2 | 66.7 | 222 |
| qrs_max_slope_mv_s | largest absolute slope within 100 ms of the fiducial point | mV/s | 32.8 | 104 | 213 |
| qrs_corr_local | Pearson correlation of the beat's QRS (within 100 ms of the fiducial point) with the point-by-point median QRS of the 20 neighbouring beats | correlation | -0.655 | 0.995 | 1.000 |
| qrs_width_ratio | qrs_width_ms / the median qrs_width_ms of the 20 neighbouring beats | ratio | 0.513 | 1 | 2.82 |
| p_ptp_mv | largest minus smallest value in the window from 280 to 100 ms before the fiducial point, after removing the window's straight-line trend | mV | 0.030 | 0.166 | 0.551 |
| p_corr_local | Pearson correlation of that detrended window with the point-by-point median of the same window of the 20 neighbouring beats | correlation | -0.763 | 0.899 | 0.994 |
| stt_mean_mv | mean of the signal from 120 to 320 ms after the fiducial point | mV | -0.760 | -0.009 | 0.369 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = argmax(logits)
- `W0`: shape (4, 17), `b`: shape (4,).
- Optional hidden layer: `W1`: (H, 17), `b1`: (H,), `W2`: (4, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize macro-F1 on the hidden test set: the unweighted mean over the four classes of each class's F1, so a rare
class counts as much as the common one. In the training beats 89% are `normal`; a model that answers
`normal` for every beat of such a set has a macro-F1 of 0.23. The scores reported are
macro-F1, accuracy, recall and precision per class, and the confusion matrix.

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
