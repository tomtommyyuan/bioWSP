# Hand-written sleep-stage model

## What it does
`weights.py` builds an additive, naive-Bayes-like model written entirely by hand. Nothing was trained or fitted.

1. **Eight composite measures**, each a fixed linear combination of the inputs (W1 rows). Most are dB differences,
   i.e. log power ratios, so they do not depend on a person's overall EEG amplitude (which changes a lot with age):
   | composite | definition | what it detects |
   |---|---|---|
   | emg | 0.8·emg_rel + 0.2·emg_max_rel | muscle tone: wake ≈ 0, sleep below that, REM lowest (atonia) |
   | slow | mean over both channels of delta_db − beta_db | EEG slowing: W < N1 ≈ REM < N2 < N3 |
   | sws | fpz + pz slow-wave share | R&K stage 3/4 rule (≥20% of the epoch in ≥75 µV waves) |
   | spin | sigma_db − ½(alpha_db + beta_db), both channels | sleep spindles (N2) |
   | alpha | pz alpha_db − ½(theta_db + sigma_db) | occipital alpha of relaxed wake |
   | theta | theta_db − ½(delta_db + alpha_db), both channels | low-voltage theta of N1 and REM |
   | eog | eog_db − fpz_delta_db | eye movements (saccades, slow rolling eye movements, REMs) beyond what frontal EEG explains |
   | kurt | eog_kurtosis | bursts of rapid eye movements or blinks on a quiet trace |
2. **For each composite and each stage** I wrote down a log-likelihood curve: a mean and spread from physiology
   and the R&K rules (a Gaussian with linear Huber tails beyond 2 SD), or a short table of log-densities (slow-wave
   share, kurtosis). Each composite feeds 7–8 ReLU units with knots at fixed values, and W2 holds the slopes, so
   each stage gets a piecewise-linear version of its curve. The curve stays flat outside the knot range, so one
   extreme value (an artefact) can only add a bounded amount of evidence.
3. **Per-composite weights** (0.4–1.0) partly make up for the composites being correlated (they all come from the
   same spectra).
4. **Priors**: the training class shares raised to the power 0.5. This flattens them, because macro-F1 rewards
   predicting the rare stages (N1, N3, REM) more often than the plain Bayes rule would.
5. **Flat EEG channel** (−40 dB floor): one extra ReLU per EEG channel adds a large bonus to wake, since a
   disconnected signal is almost always during the day.

H = 59 hidden units, and W0 = 0.

## Why I expect it to work
The composites encode the cues a technician uses under R&K. Wake shows high chin EMG relative to the recording
(the recording median is a wake value, since most epochs are wake), fast activity or occipital alpha, and eye
movements. N1 shows a theta-dominated, low-voltage EEG with alpha gone and EMG somewhat lower. N2 shows spindles,
more delta and a quiet EOG. N3 has high-amplitude slow waves. REM has a theta EEG like N1, but with the lowest EMG
and bursts of rapid eye movements.

Using log power ratios and recording-relative EMG makes the model mostly independent of differences in amplitude
between persons and recordings. The flat Huber tails keep it robust to the artefacts found in daytime wake.

## How I checked it
- `python3 check.py` passes.
- `proto_test.py`, run with `python3 run.py proto_test.py`, builds prototype epochs that I made up for each stage
  (eyes-closed, active and night-time wake; normal and "old" N2; deep and light N3; phasic and tonic REM). All ten
  are classified correctly. Under random jitter, confusions show up mainly between N1 and W/REM and between light
  N3 and N2, which is the known pattern for this task.

These checks only show that the model behaves as designed. The numbers are educated guesses that have never been
compared with real data. The likely failure points are the assumed EMG scale and the assumed EOG/EEG offset, and
N1 will stay the weakest stage.
