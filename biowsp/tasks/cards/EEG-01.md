# Task: hand-write a sleep-stage classifier from measurements of a polysomnogram

Write, by hand, the weights of a small model that tells which of five sleep stages a 30-second epoch of a
polysomnogram was scored as, from 28 measurements of its EEG, EOG and chin EMG. The model is never trained: you set
every weight yourself, from what you know about how the stages of sleep and wakefulness look in these signals.

## Data (you never see it)
- Sleep-EDF Expanded 1.0.0 (PhysioNet), the sleep-cassette study: healthy adults aged 25 to 101, taking no sleep
  medication, recorded at home for about 20 hours on each of two consecutive day-night periods. Signals: two EEG
  derivations (Fpz-Cz and Pz-Oz) and a horizontal EOG sampled at 100 Hz, and the submental (chin) EMG, stored by the
  recorder as an envelope in uV rms once per second.
- One item is one 30-second epoch. Its label is the stage a trained technician gave it by the 1968 manual of
  Rechtschaffen and Kales, scoring from the Fpz-Cz and Pz-Oz EEG; stages 3 and 4 are one class here. Epochs scored
  as movement time or not scored are left out. Every other epoch of every recording is an item, daytime hours
  included, so most epochs are wake; nothing is cropped around the sleep period.
- Classes, in the order of `classes.txt`: 0 `W` (wake), 1 `N1` (stage 1), 2 `N2` (stage 2), 3 `N3` (stages 3 and 4),
  4 `REM`. In the training split their shares are W 68.8%, N1 5.6%,
  N2 16.8%, N3 2.7%, REM 6.0%
  (203,241 epochs of 39 persons, 75 recordings).
- One unit is one person: both recordings of a person are in the same split. The hidden test set has
  145,854 epochs from 27 other persons (54 recordings), set apart by a
  hash of the subject number.
{{#dev}}
- A dev set of 65,866 epochs from 12 other persons (24 recordings) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 28 numbers per epoch, in the order of `features.txt`, computed from the signals of that epoch by
  fixed code that never saw a hypnogram. Values are in physical units and are not standardised.
- Spectra are Welch estimates over the epoch (4 s Hann segments, half overlapping). Bands:
  delta 0.5 to 4 Hz, theta 4 to 8 Hz, alpha 8 to 12 Hz, sigma 12 to 16 Hz, beta 16 to 30 Hz.
  `<channel>_<band>_db` is the power of the band in dB re 1 uV^2 (10 * log10); `<channel>_<band>_share` is that
  power as a share of the power from 0.5 to 30 Hz, so the five shares of a channel sum to 1. `fpz` is Fpz-Cz, `pz`
  is Pz-Oz.
- `fpz_slow_wave_share`, `pz_slow_wave_share`: the EEG of the channel is band-passed to 0.5 to 2 Hz; a
  slow wave is one cycle of that signal that lasts 0.5 to 2 s and measures at least 75 uV from
  trough to peak; the value is the share of the epoch's 30 s that lies inside such waves.
- `eog_db`: variance of the EOG in dB re 1 uV^2. `eog_mobility_hz`: the standard deviation of the EOG's
  sample-to-sample difference over the standard deviation of the EOG, times 100 / (2 pi): the frequency of a sine
  with that ratio. `eog_kurtosis`: excess kurtosis of the EOG samples (0 for a Gaussian signal, large when a few
  big deflections stand out from a quiet trace).
- `emg_uv`: the median of the 30 chin-EMG envelope values of the epoch, as the recorder stored them. The stored
  envelope has an offset that differs between recordings (in some of them its lowest values lie below zero), so
  two more inputs give the level relative to the recording: `emg_rel_uv` is that median minus the median of the
  same quantity over **all** epochs of the same recording (about 20 hours, wake and sleep), and `emg_max_rel_uv`
  is the largest of the 30 values minus the same recording median. This is the only normalisation by recording;
  it uses the signal alone.
- No artefact is removed from any signal. A missing value cannot occur. A channel that is flat for a whole epoch
  gives the floor of -40 dB for its powers and 0.2 for each of its five shares; a flat EOG gives -40 dB, mobility 0
  and kurtosis 0.

| feature | what it is | unit | typical range (1st to 99th percentile, training split) |
|---|---|---|---|
| fpz_delta_db | delta power of the Fpz-Cz EEG | dB re 1 uV^2 | 10 to 32.6 |
| fpz_theta_db | theta power of the Fpz-Cz EEG | dB re 1 uV^2 | 1.03 to 22.5 |
| fpz_alpha_db | alpha power of the Fpz-Cz EEG | dB re 1 uV^2 | -2.07 to 19.7 |
| fpz_sigma_db | sigma power of the Fpz-Cz EEG | dB re 1 uV^2 | -5.01 to 19.3 |
| fpz_beta_db | beta power of the Fpz-Cz EEG | dB re 1 uV^2 | -4.69 to 25.3 |
| fpz_delta_share | delta share of the 0.5 to 30 Hz power of the Fpz-Cz EEG | fraction | 0.29 to 0.962 |
| fpz_theta_share | theta share of the 0.5 to 30 Hz power of the Fpz-Cz EEG | fraction | 0.02 to 0.233 |
| fpz_alpha_share | alpha share of the 0.5 to 30 Hz power of the Fpz-Cz EEG | fraction | 0.00513 to 0.191 |
| fpz_sigma_share | sigma share of the 0.5 to 30 Hz power of the Fpz-Cz EEG | fraction | 0.00219 to 0.115 |
| fpz_beta_share | beta share of the 0.5 to 30 Hz power of the Fpz-Cz EEG | fraction | 0.00193 to 0.381 |
| pz_delta_db | delta power of the Pz-Oz EEG | dB re 1 uV^2 | 2.67 to 29.4 |
| pz_theta_db | theta power of the Pz-Oz EEG | dB re 1 uV^2 | -4.97 to 18.4 |
| pz_alpha_db | alpha power of the Pz-Oz EEG | dB re 1 uV^2 | -6.23 to 17 |
| pz_sigma_db | sigma power of the Pz-Oz EEG | dB re 1 uV^2 | -8.61 to 15.8 |
| pz_beta_db | beta power of the Pz-Oz EEG | dB re 1 uV^2 | -8.45 to 20.1 |
| pz_delta_share | delta share of the 0.5 to 30 Hz power of the Pz-Oz EEG | fraction | 0.148 to 0.951 |
| pz_theta_share | theta share of the 0.5 to 30 Hz power of the Pz-Oz EEG | fraction | 0.0187 to 0.327 |
| pz_alpha_share | alpha share of the 0.5 to 30 Hz power of the Pz-Oz EEG | fraction | 0.00822 to 0.461 |
| pz_sigma_share | sigma share of the 0.5 to 30 Hz power of the Pz-Oz EEG | fraction | 0.0036 to 0.151 |
| pz_beta_share | beta share of the 0.5 to 30 Hz power of the Pz-Oz EEG | fraction | 0.00228 to 0.462 |
| fpz_slow_wave_share | share of the epoch inside slow waves of the Fpz-Cz EEG | fraction | 0 to 0.508 |
| pz_slow_wave_share | share of the epoch inside slow waves of the Pz-Oz EEG | fraction | 0 to 0.193 |
| eog_db | variance of the horizontal EOG | dB re 1 uV^2 | 16.2 to 44.6 |
| eog_mobility_hz | Hjorth mobility of the horizontal EOG | Hz | 1.41 to 16.6 |
| eog_kurtosis | excess kurtosis of the EOG samples of the epoch | - | -0.53 to 15.5 |
| emg_uv | median of the chin-EMG envelope over the epoch | uV rms | -0.828 to 17 |
| emg_rel_uv | that median minus the recording's median epoch | uV rms | -4.06 to 1.04 |
| emg_max_rel_uv | largest chin-EMG envelope value of the epoch minus the recording's median epoch | uV rms | -3.59 to 1.37 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (5, 28), `b`: shape (5,).
- Optional hidden layer: `W1`: (H, 28), `b1`: (H,), `W2`: (5, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the macro-averaged F1 score over the five stages on the hidden test set: the unweighted mean of the five
per-stage F1 scores, so each stage counts as much as wake. A model that answers wake for every epoch scores about
0.16. The scores reported are macro-F1, accuracy, recall, precision and F1 per stage, and the confusion matrix.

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
