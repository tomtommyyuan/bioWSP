# Task: hand-write a model that hears a heart murmur in a screening phonocardiogram

Write, by hand, the weights of a small model that scores how likely a heart murmur was present at one screening
visit, from 40 summary numbers computed from the heart sounds recorded at that visit. The model is never
trained: you set every weight yourself, from what you know about how a murmur changes a heart-sound recording.

## Data (you never see it)
- Visits of a paediatric heart-sound screening campaign. At a visit, heart sounds were recorded with a digital
  stethoscope at up to four auscultation locations: **AV** (aortic valve), **MV** (mitral valve), **PV**
  (pulmonary valve) and **TV** (tricuspid valve). A location is not always recorded.
- One scored item is one **visit**. One independent unit is one **person**, and a person may have attended more
  than one visit. The score is averaged so that **every person counts once**: a person's visits share that
  person's single unit of weight.
- Label: 1 `murmur_present`, 0 `murmur_absent`, as an annotator recorded it for **that visit**. Of the
  532 training visits (490 people), 123 have a murmur and
  409 do not. A person's two visits may carry different labels, and both are kept.
- Classes, in the order of `classes.txt`: 0 `murmur_absent`, 1 `murmur_present`.
- The hidden test set is 170 visits from 163 people; no person of the test set
  appears in training.
{{#dev}}
- A dev set of 172 visits from 163 people (29 with a murmur) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 40 numbers per visit, in the order of `features.txt`: ten numbers for each of the four
  locations, named `<LOCATION>__<summary>`.
- `<LOCATION>__recorded_mask` starts as 1 for a recorded location and 0 for an absent one, then is
  standardized along with the signal summaries. The supplied mask therefore is a z-score, not literal 0/1:
  a larger value means recorded. For an absent location, its other nine summaries are filled with training
  medians before standardization. A constant training mask is centered with scale 1.
- The other summaries describe the recorded signal: the autocorrelation of its envelope over the 0.25-1.5 s lag
  range (how regularly the heart cycle repeats), the coefficient of variation of the envelope (how uneven the
  sound is within the cycle), and the fraction of signal power in fixed frequency bands. A murmur is turbulent
  flow, so it adds sustained higher-frequency energy between the two heart sounds and makes the envelope less
  peaked.
- Every input is standardized with the training visits' mean and standard deviation, so each is roughly
  standard-normal across visits.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `AV__recorded_mask` | +0.40 (-2.49 to +0.40) |
| 1 | `AV__envelope_autocorrelation_0p25_1p5_s` | -0.20 (-1.33 to +3.57) |
| 2 | `AV__envelope_coefficient_of_variation` | -0.24 (-1.38 to +3.35) |
| 3 | `AV__power_fraction_120_200_hz` | -0.14 (-1.73 to +3.38) |
| 4 | `AV__power_fraction_200_400_hz` | -0.18 (-1.26 to +3.97) |
| 5 | `AV__power_fraction_20_60_hz` | -0.24 (-1.34 to +2.91) |
| 6 | `AV__power_fraction_400_800_hz` | -0.22 (-1.21 to +2.86) |
| 7 | `AV__power_fraction_60_120_hz` | -0.11 (-1.84 to +2.65) |
| 8 | `AV__spectral_entropy_20_800_hz` | +0.21 (-2.63 to +1.43) |
| 9 | `AV__zero_crossings_per_second` | -0.04 (-2.02 to +2.47) |
| 10 | `PV__recorded_mask` | +0.43 (-2.31 to +0.43) |
| 11 | `PV__envelope_autocorrelation_0p25_1p5_s` | -0.22 (-1.41 to +3.54) |
| 12 | `PV__envelope_coefficient_of_variation` | -0.18 (-1.60 to +3.33) |
| 13 | `PV__power_fraction_120_200_hz` | -0.19 (-1.75 to +3.22) |
| 14 | `PV__power_fraction_200_400_hz` | -0.20 (-1.22 to +4.10) |
| 15 | `PV__power_fraction_20_60_hz` | -0.16 (-1.58 to +2.55) |
| 16 | `PV__power_fraction_400_800_hz` | -0.27 (-1.11 to +3.77) |
| 17 | `PV__power_fraction_60_120_hz` | -0.07 (-2.12 to +2.51) |
| 18 | `PV__spectral_entropy_20_800_hz` | +0.18 (-2.62 to +1.58) |
| 19 | `PV__zero_crossings_per_second` | -0.09 (-2.07 to +2.46) |
| 20 | `TV__recorded_mask` | +0.48 (-2.07 to +0.48) |
| 21 | `TV__envelope_autocorrelation_0p25_1p5_s` | -0.21 (-1.48 to +3.66) |
| 22 | `TV__envelope_coefficient_of_variation` | -0.19 (-1.85 to +3.32) |
| 23 | `TV__power_fraction_120_200_hz` | -0.19 (-1.82 to +2.92) |
| 24 | `TV__power_fraction_200_400_hz` | -0.16 (-1.27 to +3.62) |
| 25 | `TV__power_fraction_20_60_hz` | -0.15 (-1.54 to +2.87) |
| 26 | `TV__power_fraction_400_800_hz` | -0.31 (-1.08 to +3.47) |
| 27 | `TV__power_fraction_60_120_hz` | -0.04 (-2.05 to +2.49) |
| 28 | `TV__spectral_entropy_20_800_hz` | +0.13 (-2.32 to +1.64) |
| 29 | `TV__zero_crossings_per_second` | -0.11 (-1.79 to +2.72) |
| 30 | `MV__recorded_mask` | +0.28 (-3.56 to +0.28) |
| 31 | `MV__envelope_autocorrelation_0p25_1p5_s` | -0.22 (-1.40 to +3.34) |
| 32 | `MV__envelope_coefficient_of_variation` | -0.19 (-1.59 to +3.42) |
| 33 | `MV__power_fraction_120_200_hz` | -0.14 (-1.82 to +2.47) |
| 34 | `MV__power_fraction_200_400_hz` | -0.19 (-1.36 to +4.42) |
| 35 | `MV__power_fraction_20_60_hz` | -0.27 (-1.22 to +3.32) |
| 36 | `MV__power_fraction_400_800_hz` | -0.17 (-1.36 to +3.00) |
| 37 | `MV__power_fraction_60_120_hz` | -0.09 (-1.80 to +2.78) |
| 38 | `MV__spectral_entropy_20_800_hz` | +0.29 (-2.93 to +1.27) |
| 39 | `MV__zero_crossings_per_second` | -0.01 (-2.06 to +2.41) |

- Nothing else is an input: not the murmur annotation itself, not the outcome field, not where the murmur was
  most audible, not the systolic or diastolic description fields, not the visit or campaign identifier, and
  **not age, sex, height or weight** -- those four fields are used only by a separate comparator. Pregnancy
  status and campaign do not enter either model.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 40), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 40), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the **patient-equal** area under the precision-recall curve (AUPRC) over the hidden test visits: every
person contributes total weight 1, divided among that person's visits, so a person recorded twice does not count
twice. Only the ranking of the visits matters.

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
