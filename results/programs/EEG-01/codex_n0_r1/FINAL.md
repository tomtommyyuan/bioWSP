# Hand-written sleep-stage model

`weights.py` implements `build(features, classes)` using NumPy and fixed,
physiologically motivated constants. It returns the required arrays with
`W0.shape == (5, 28)` and a 42-unit hidden layer. `W0` is zero; the class biases
and hidden layer supply the scores. Features and classes are resolved by name.
The function is deterministic and performs no file access, process execution,
network access, training, or fitting.

Each pair of hidden units implements a bounded ramp:

```
clip((a @ x - low) / (high - low), 0, 1)
  = relu((a @ x - low) / (high - low))
    - relu((a @ x - high) / (high - low))
```

Consequently, an individual measurement or spectral contrast has a limited
contribution even when an artefact makes it extreme. Several physiological
cues can reinforce or counteract one another.

## Stage evidence

- **W:** posterior alpha prominence, broad beta activity relative to theta,
  high absolute beta power, and elevated relative chin EMG. A modest wake bias
  reflects the daytime-inclusive recordings without letting the full wake
  prevalence overwhelm the minority stages.
- **N1:** theta replacing alpha, modest muscle relaxation, and slow eye
  movements, with little spindle or large-slow-wave evidence. N1 is the
  intermediate state when stronger evidence for another stage is absent.
- **N2:** a sigma peak relative to alpha and beta, delta dominance, occasional
  large slow waves, and relaxed muscle tone. Very low absolute sigma power
  discounts the spindle proxy.
- **N3:** the same underlying NREM evidence as N2, plus a strong slow-wave
  duration contribution. The N3/N2 crossover is near 20% frontal slow-wave
  occupancy under typical supporting conditions, following the R&K criterion.
  Posterior slow waves and delta dominance corroborate it; strong fast activity
  and muscle activation make an artefact-driven N3 decision less likely.
- **REM:** theta-rich EEG, weak spindle/slow-wave evidence, and sustained EMG
  suppression. Both median and maximum EMG relative to the recording median
  matter. Smooth EOG activity exceeding frontal delta strengthens REM modestly;
  quiet, tonic REM can also be selected.

Spectral dB differences describe power ratios without assuming a common EEG
amplitude across people. Redundant EEG band shares are unused. Absolute
`emg_uv` is unused because of its recording-dependent offset. EOG kurtosis is
also unused because isolated deflections can represent REM, waking blinks,
or artefacts. Extremely low EEG power adds a capped wake preference for failed
channels, where the physiological evidence is unreliable.

## Checks and limits

Validation commands:

```
python3 check.py
python3 run.py verify_model.py
```

The official checker passed. The verification script checks determinism,
finite arrays and outputs, feature/class reordering, invariance to absolute
EMG offset, and equivalence of the paired ReLUs to bounded ramps. It also
prints decisions on manually constructed physiological illustrations,
including muscle artefacts, flat channels, and REM with quiet eyes. These
illustrations are not data and were not used to fit parameters.

There was no real-data evaluation or scoring feedback. The constants other
than the approximate slow-wave scoring criterion are physiological heuristics,
not estimated class statistics. N1 versus REM remains particularly ambiguous:
the illustration combining theta, slow eyes, and partial tone suppression
nearly ties those classes. Epoch-averaged spectra cannot identify individual
spindles or K complexes reliably, and the model lacks temporal context and
per-recording EMG scale normalization. Hidden-test macro-F1 is unknown.
