# Task: hand-write a model of a myocardial-infarction ECG interpretation from 12-lead ECG measurements

Write, by hand, the weights of a small model that scores whether a 12-lead ECG record carries a
myocardial-infarction interpretation, from 93 measurements of its waveform. The model is never trained: you set
every weight yourself, from what you know about how an infarction changes the electrocardiogram.

## Data (you never see it)
- PTB-XL 1.0.3 (PhysioNet): 21,799 clinical 12-lead ECG records of 10 seconds from 18,869
  patients. Each record carries statements of the SCP-ECG standard, taken from a report that a cardiologist wrote
  or that the recording device's automatic interpretation produced; a statement can carry a likelihood. A
  cardiologist validated 67% of the training records, and the
  dataset's authors state that every record of the folds used here for dev and test was checked by one.
- Classes, in the order of `classes.txt`: 0 `no_mi_statement`, 1 `mi_statement`. A record is `mi_statement` when
  its statements include at least one of the 14 statements of the dataset's diagnostic class
  "MI", whatever likelihood is attached: inferior, inferolateral, inferoposterior, inferoposterolateral,
  anteroseptal, anterior, anterolateral, lateral or posterior myocardial infarction, or subendocardial injury in
  the anteroseptal, anterolateral, inferior, inferolateral or lateral leads. Every other record is
  `no_mi_statement`: normal ECGs and ECGs with other findings (ST/T changes, conduction disturbances, hypertrophy)
  are all kept.
- The label is an interpretation of the ECG, old infarctions included. It is not a diagnosis of an acute
  infarction, and no clinical outcome or laboratory result is behind it.
- The training set is the dataset's folds 1 to 8: 17,418 records of 15,023 patients, of which
  25% are `mi_statement`. A patient can have several records.
- The hidden test set is the dataset's fold 10: 2,198 records of 1,904 other
  patients. The folds are the dataset's own and keep all records of a patient together.
{{#dev}}
- A dev set, the dataset's fold 9 (2,183 records of 1,942 further patients, 25% of them `mi_statement`), can be
  scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 93 numbers per record, in the order of `features.txt`: measurements of the record's
  waveform made by the open-source ECGdeli toolbox (version 1.1) and released with the dataset (PTB-XL+ 1.0.1).
  ECGdeli marks the onset, peak and end of the P wave, the QRS complex and the T wave of every beat in every
  lead; each value here is the median over the beats of the record. Amplitudes are in mV, intervals and durations
  in ms, as released.
- 9 values describe the record as a whole (names ending in `_Global`). The other
  84 are 7 measurements in each of the 12 leads (names ending in the lead:
  I, II, III, aVR, aVL, aVF, V1 to V6). Each kind of measurement is given once: where the release has a
  whole-record value, its per-lead versions are not given.
- The values are the toolbox's own and can differ from textbook reference values measured by hand; the table
  gives the 1st percentile, the median and the 99th percentile of each over the training records.
- What the release calls the R amplitude of a lead is the amplitude at the main deflection of the QRS complex in
  that lead, whatever its sign, and the Q and S amplitudes are the amplitudes at the turning points before and
  after it. In the training records the R amplitude is the largest of the three in absolute value in at least
  92% of the records of every lead, it is negative in most
  records in III, aVR, V1, V2 and V3, and the Q and S amplitudes usually have the opposite sign to it.
- A value the toolbox did not produce is missing and is replaced by the training median of that feature. The last
  column gives how often that happens in the training records.
- Not among the inputs: age, sex and every other patient or recording field, any statement or report text, and
  the output of any automatic interpretation program.

| feature | what it is | unit | 1st percentile | median | 99th percentile | missing in training |
|---|---|---|---|---|---|---|
| RR_Mean_Global | R-R interval (Mean value during study) (ECGdeli `RRi_max`) | ms | 444 | 842 | 1294 | 0.0% |
| PQ_Int_Global | max PQ interval across all leads (ECGdeli `PQi_max`) | ms | 160 | 214 | 346 | 0.0% |
| PR_Int_Global | P-R Interval (ECGdeli `PRi_max`) | ms | 216 | 272 | 414 | 0.0% |
| P_Dur_Global | P wave duration (ECGdeli `PWd_max`) | ms | 150 | 198 | 342 | 0.0% |
| QRS_Dur_Global | QRS duration (ECGdeli `QRSd_max`) | ms | 124 | 160 | 229 | 0.0% |
| QT_Int_Global | Q-T interval (ECGdeli `QTi_max`) | ms | 344 | 506 | 741 | 0.0% |
| QT_IntFramingham_Global | Q-T interval corrected based on Framingham formula (ECGdeli `QTci_max`) | ms | 406 | 530 | 704 | 0.0% |
| T_Dur_Global | T duration (ECGdeli `TWd_max`) | ms | 158 | 288 | 510 | 0.0% |
| HA__Global | electrical heart axis (1: left axis deviation, 2: horizontal axis, 3: normal axis, 4: vertical axis, 5: right axis, 6: extreme right axis deviation) (ECGdeli `elHA`) | code | 1 | 2 | 6 | 0.0% |
| P_Amp_I | P wave amplitude in lead I (ECGdeli `PWa_X`) | mV | -0.075 | 0.025 | 0.130 | 0.0% |
| P_Amp_II | P wave amplitude in lead II (ECGdeli `PWa_X`) | mV | -0.100 | 0.060 | 0.210 | 0.0% |
| P_Amp_III | P wave amplitude in lead III (ECGdeli `PWa_X`) | mV | -0.120 | 0.040 | 0.180 | 0.0% |
| P_Amp_aVR | P wave amplitude in lead aVR (ECGdeli `PWa_X`) | mV | -0.140 | -0.040 | 0.070 | 0.0% |
| P_Amp_aVL | P wave amplitude in lead aVL (ECGdeli `PWa_X`) | mV | -0.100 | 0 | 0.100 | 0.0% |
| P_Amp_aVF | P wave amplitude in lead aVF (ECGdeli `PWa_X`) | mV | -0.100 | 0.050 | 0.190 | 0.0% |
| P_Amp_V1 | P wave amplitude in lead V1 (ECGdeli `PWa_X`) | mV | -0.150 | -0.010 | 0.150 | 0.0% |
| P_Amp_V2 | P wave amplitude in lead V2 (ECGdeli `PWa_X`) | mV | -0.180 | -0.010 | 0.284 | 0.0% |
| P_Amp_V3 | P wave amplitude in lead V3 (ECGdeli `PWa_X`) | mV | -0.210 | -0.020 | 0.295 | 0.0% |
| P_Amp_V4 | P wave amplitude in lead V4 (ECGdeli `PWa_X`) | mV | -0.200 | -0.015 | 0.240 | 0.0% |
| P_Amp_V5 | P wave amplitude in lead V5 (ECGdeli `PWa_X`) | mV | -0.170 | -0.010 | 0.160 | 0.0% |
| P_Amp_V6 | P wave amplitude in lead V6 (ECGdeli `PWa_X`) | mV | -0.155 | 0 | 0.134 | 0.0% |
| P_Morph_I | P wave morphology in lead I (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 1 | 1.50 | 39.3% |
| P_Morph_II | P wave morphology in lead II (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 1 | 2 | 39.3% |
| P_Morph_III | P wave morphology in lead III (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 1 | 2 | 39.3% |
| P_Morph_aVR | P wave morphology in lead aVR (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1.50 | -1 | 1 | 39.3% |
| P_Morph_aVL | P wave morphology in lead aVL (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -2 | 1 | 2 | 39.3% |
| P_Morph_aVF | P wave morphology in lead aVF (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 1 | 2 | 39.3% |
| P_Morph_V1 | P wave morphology in lead V1 (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 0 | 2 | 39.3% |
| P_Morph_V2 | P wave morphology in lead V2 (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -2 | 1 | 2 | 39.3% |
| P_Morph_V3 | P wave morphology in lead V3 (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -2 | 1 | 2 | 39.3% |
| P_Morph_V4 | P wave morphology in lead V4 (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 1 | 2 | 39.3% |
| P_Morph_V5 | P wave morphology in lead V5 (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 1 | 2 | 39.3% |
| P_Morph_V6 | P wave morphology in lead V6 (-3: negative m-shaped, -2: negative biphasic, -1: negative monophasic, 1: positive monophasic, 2: positive biphasic, 3: positive m-shaped) (ECGdeli `PWm_X`) | code | -1 | 1 | 1.50 | 39.3% |
| Q_Amp_I | Q wave amplitude in lead I (ECGdeli `QPa_X`) | mV | -0.280 | -0.075 | 0.420 | 0.0% |
| Q_Amp_II | Q wave amplitude in lead II (ECGdeli `QPa_X`) | mV | -0.329 | -0.080 | 0.580 | 0.0% |
| Q_Amp_III | Q wave amplitude in lead III (ECGdeli `QPa_X`) | mV | -0.450 | 0.010 | 0.494 | 0.0% |
| Q_Amp_aVR | Q wave amplitude in lead aVR (ECGdeli `QPa_X`) | mV | -0.284 | 0.080 | 0.235 | 0.0% |
| Q_Amp_aVL | Q wave amplitude in lead aVL (ECGdeli `QPa_X`) | mV | -0.310 | -0.040 | 0.450 | 0.0% |
| Q_Amp_aVF | Q wave amplitude in lead aVF (ECGdeli `QPa_X`) | mV | -0.335 | -0.040 | 0.555 | 0.0% |
| Q_Amp_V1 | Q wave amplitude in lead V1 (ECGdeli `QPa_X`) | mV | -0.340 | 0.125 | 0.590 | 0.0% |
| Q_Amp_V2 | Q wave amplitude in lead V2 (ECGdeli `QPa_X`) | mV | -0.255 | 0.260 | 1.21 | 0.0% |
| Q_Amp_V3 | Q wave amplitude in lead V3 (ECGdeli `QPa_X`) | mV | -0.280 | 0.160 | 1.43 | 0.0% |
| Q_Amp_V4 | Q wave amplitude in lead V4 (ECGdeli `QPa_X`) | mV | -0.365 | -0.070 | 1.51 | 0.0% |
| Q_Amp_V5 | Q wave amplitude in lead V5 (ECGdeli `QPa_X`) | mV | -0.380 | -0.090 | 1.06 | 0.0% |
| Q_Amp_V6 | Q wave amplitude in lead V6 (ECGdeli `QPa_X`) | mV | -0.350 | -0.090 | 0.640 | 0.0% |
| R_Amp_I | R wave amplitude in lead I (ECGdeli `RPa_X`) | mV | -0.445 | 0.710 | 1.79 | 0.0% |
| R_Amp_II | R wave amplitude in lead II (ECGdeli `RPa_X`) | mV | -1.12 | 0.620 | 1.84 | 0.0% |
| R_Amp_III | R wave amplitude in lead III (ECGdeli `RPa_X`) | mV | -1.96 | -0.285 | 1.32 | 0.0% |
| R_Amp_aVR | R wave amplitude in lead aVR (ECGdeli `RPa_X`) | mV | -1.54 | -0.670 | 0.420 | 0.0% |
| R_Amp_aVL | R wave amplitude in lead aVL (ECGdeli `RPa_X`) | mV | -0.670 | 0.460 | 1.62 | 0.0% |
| R_Amp_aVF | R wave amplitude in lead aVF (ECGdeli `RPa_X`) | mV | -1.49 | 0.260 | 1.48 | 0.0% |
| R_Amp_V1 | R wave amplitude in lead V1 (ECGdeli `RPa_X`) | mV | -2.51 | -0.820 | 1.02 | 0.0% |
| R_Amp_V2 | R wave amplitude in lead V2 (ECGdeli `RPa_X`) | mV | -3.73 | -1.14 | 1.67 | 0.0% |
| R_Amp_V3 | R wave amplitude in lead V3 (ECGdeli `RPa_X`) | mV | -3.58 | -0.790 | 2.40 | 0.0% |
| R_Amp_V4 | R wave amplitude in lead V4 (ECGdeli `RPa_X`) | mV | -2.43 | 1.08 | 3.30 | 0.0% |
| R_Amp_V5 | R wave amplitude in lead V5 (ECGdeli `RPa_X`) | mV | -1.20 | 1.22 | 3.16 | 0.0% |
| R_Amp_V6 | R wave amplitude in lead V6 (ECGdeli `RPa_X`) | mV | -0.715 | 0.970 | 2.45 | 0.0% |
| S_Amp_I | S wave amplitude in lead I (ECGdeli `SPa_X`) | mV | -0.440 | -0.090 | 0.284 | 0.0% |
| S_Amp_II | S wave amplitude in lead II (ECGdeli `SPa_X`) | mV | -0.529 | -0.100 | 0.130 | 0.0% |
| S_Amp_III | S wave amplitude in lead III (ECGdeli `SPa_X`) | mV | -0.360 | 0 | 0.410 | 0.0% |
| S_Amp_aVR | S wave amplitude in lead aVR (ECGdeli `SPa_X`) | mV | -0.114 | 0.100 | 0.394 | 0.0% |
| S_Amp_aVL | S wave amplitude in lead aVL (ECGdeli `SPa_X`) | mV | -0.390 | -0.040 | 0.240 | 0.0% |
| S_Amp_aVF | S wave amplitude in lead aVF (ECGdeli `SPa_X`) | mV | -0.424 | -0.040 | 0.210 | 0.0% |
| S_Amp_V1 | S wave amplitude in lead V1 (ECGdeli `SPa_X`) | mV | -0.690 | 0.050 | 0.290 | 0.0% |
| S_Amp_V2 | S wave amplitude in lead V2 (ECGdeli `SPa_X`) | mV | -1.25 | -0.010 | 0.260 | 0.0% |
| S_Amp_V3 | S wave amplitude in lead V3 (ECGdeli `SPa_X`) | mV | -1.43 | -0.075 | 0.190 | 0.0% |
| S_Amp_V4 | S wave amplitude in lead V4 (ECGdeli `SPa_X`) | mV | -1.36 | -0.330 | 0.140 | 0.0% |
| S_Amp_V5 | S wave amplitude in lead V5 (ECGdeli `SPa_X`) | mV | -1.01 | -0.210 | 0.100 | 0.0% |
| S_Amp_V6 | S wave amplitude in lead V6 (ECGdeli `SPa_X`) | mV | -0.660 | -0.110 | 0.129 | 0.0% |
| ST_Elev_I | ST elevation/depression from multiple Gaussian fits in lead I (ECGdeli `STc_X`) | mV | -0.730 | 0 | 0.810 | 15.5% |
| ST_Elev_II | ST elevation/depression from multiple Gaussian fits in lead II (ECGdeli `STc_X`) | mV | -0.809 | -0.030 | 0.830 | 15.5% |
| ST_Elev_III | ST elevation/depression from multiple Gaussian fits in lead III (ECGdeli `STc_X`) | mV | -0.770 | -0.050 | 0.780 | 15.5% |
| ST_Elev_aVR | ST elevation/depression from multiple Gaussian fits in lead aVR (ECGdeli `STc_X`) | mV | -0.584 | 0.020 | 0.769 | 15.5% |
| ST_Elev_aVL | ST elevation/depression from multiple Gaussian fits in lead aVL (ECGdeli `STc_X`) | mV | -0.700 | 0.025 | 0.790 | 15.5% |
| ST_Elev_aVF | ST elevation/depression from multiple Gaussian fits in lead aVF (ECGdeli `STc_X`) | mV | -0.790 | -0.040 | 0.820 | 15.5% |
| ST_Elev_V1 | ST elevation/depression from multiple Gaussian fits in lead V1 (ECGdeli `STc_X`) | mV | -0.719 | 0.255 | 0.920 | 15.5% |
| ST_Elev_V2 | ST elevation/depression from multiple Gaussian fits in lead V2 (ECGdeli `STc_X`) | mV | -0.669 | 0.230 | 0.950 | 15.5% |
| ST_Elev_V3 | ST elevation/depression from multiple Gaussian fits in lead V3 (ECGdeli `STc_X`) | mV | -0.730 | 0.165 | 0.940 | 15.5% |
| ST_Elev_V4 | ST elevation/depression from multiple Gaussian fits in lead V4 (ECGdeli `STc_X`) | mV | -0.790 | 0.070 | 0.910 | 15.5% |
| ST_Elev_V5 | ST elevation/depression from multiple Gaussian fits in lead V5 (ECGdeli `STc_X`) | mV | -0.855 | 0 | 0.880 | 15.5% |
| ST_Elev_V6 | ST elevation/depression from multiple Gaussian fits in lead V6 (ECGdeli `STc_X`) | mV | -0.854 | -0.030 | 0.855 | 15.5% |
| T_Amp_I | T wave amplitude in lead I (ECGdeli `TWa_X`) | mV | -0.330 | 0.090 | 0.370 | 0.0% |
| T_Amp_II | T wave amplitude in lead II (ECGdeli `TWa_X`) | mV | -0.230 | 0.110 | 0.430 | 0.0% |
| T_Amp_III | T wave amplitude in lead III (ECGdeli `TWa_X`) | mV | -0.260 | 0.030 | 0.490 | 0.0% |
| T_Amp_aVR | T wave amplitude in lead aVR (ECGdeli `TWa_X`) | mV | -0.350 | -0.110 | 0.225 | 0.0% |
| T_Amp_aVL | T wave amplitude in lead aVL (ECGdeli `TWa_X`) | mV | -0.390 | 0.020 | 0.260 | 0.0% |
| T_Amp_aVF | T wave amplitude in lead aVF (ECGdeli `TWa_X`) | mV | -0.200 | 0.070 | 0.390 | 0.0% |
| T_Amp_V1 | T wave amplitude in lead V1 (ECGdeli `TWa_X`) | mV | -0.330 | 0.020 | 0.690 | 0.0% |
| T_Amp_V2 | T wave amplitude in lead V2 (ECGdeli `TWa_X`) | mV | -0.349 | 0.290 | 1.22 | 0.0% |
| T_Amp_V3 | T wave amplitude in lead V3 (ECGdeli `TWa_X`) | mV | -0.400 | 0.280 | 1.20 | 0.0% |
| T_Amp_V4 | T wave amplitude in lead V4 (ECGdeli `TWa_X`) | mV | -0.470 | 0.200 | 0.920 | 0.0% |
| T_Amp_V5 | T wave amplitude in lead V5 (ECGdeli `TWa_X`) | mV | -0.490 | 0.130 | 0.630 | 0.0% |
| T_Amp_V6 | T wave amplitude in lead V6 (ECGdeli `TWa_X`) | mV | -0.450 | 0.090 | 0.460 | 0.0% |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 93), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 93), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score for `mi_statement` on the hidden test set; only the
ranking of the records matters (a constant score gives 0.5). The scores reported are AUROC, the area under the
precision-recall curve (AUPRC) and, counting score > 0 as a positive prediction, accuracy, sensitivity, specificity
and the share predicted positive.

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
