# Hand-written sleep-stage classifier

`weights.py` returns the specified model with 60 ReLU units. Thirty pairs of
units implement bounded, piecewise-linear physiological cues; class scores are
their weighted sums plus small fixed biases. Every threshold and weight was
chosen by hand, without data, fitting, or parameter search. The function uses
only NumPy and its arguments and maps both features and classes by name.

- **Wake:** posterior alpha, widespread beta, preserved or increased relative
  chin EMG, and large eye signals with preserved muscle tone.
- **N1:** theta replacing alpha, low-amplitude EEG, and slow eye movements,
  without strong spindle, slow-wave, or atonia evidence.
- **N2:** sigma prominence relative to alpha and beta, supported by quiet eyes
  and some delta activity or sparse high-amplitude slow waves.
- **N3:** high-amplitude slow-wave occupancy, with the main transition centered
  on the R&K 20% criterion. Posterior slow waves and delta power add support.
- **REM:** low-amplitude, theta-rich EEG and reduced chin EMG, strengthened by
  eye activity. Sustained muscle suppression also supports tonic REM.

Band-power differences in dB provide amplitude-resistant spectral contrasts.
EMG cues use the recording-relative inputs; the offset-dependent `emg_uv` is
unused. Each cue saturates so that a single extreme measurement has bounded
influence. Additional cues reduce the tendency to mistake large frontal eye
movements for deep sleep. The wake bias is modest because macro-F1 weights
every stage equally despite the large number of daytime wake epochs.

These cues follow established sleep-stage physiology, but epoch-level summary
features cannot directly establish spindle morphology, K complexes, or stage
continuity. N1 versus tonic REM, artifacts, and differences between individuals
remain sources of uncertainty. No accuracy or F1 estimate is available: only
the permitted structural and synthetic checks can be performed.

## Validation performed

`python3 check.py` passed: all arrays have valid shapes and finite values, with
60 hidden units. `python3 run.py validate_model.py` also passed, checking
determinism, feature/class reordering, equality to the intended bounded-cue
formula, independence from the raw EMG offset, and finite outputs for flat
signals and extreme artifacts. Seven invented examples covering active and
alpha-rich wake, N1, N2, N3, and phasic and tonic REM gave the intended stage
predictions. No weights were changed or fitted using those examples, and these
checks do not measure performance on recordings.
