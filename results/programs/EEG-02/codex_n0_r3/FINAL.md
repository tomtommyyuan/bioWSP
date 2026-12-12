# Hand-written EEG seizure scoring model

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-written constants. It returns the specified arrays with 52 ReLU units.
Feature and class positions are resolved by name. The non-ictal logit is zero;
the ictal logit is the score described below. No data, fitting, random weight
generation, file access, network access, or subprocesses are used by `build()`.

## What the model does

The score starts at -7 and adds 26 bounded rule contributions. Each contribution
has the form `gain * clip(projection(x) - onset, 0, width)`. Two ReLU units
implement each clipped ramp exactly. `W0` is zero; `W1`, `b1`, and `W2` encode
the rules. All thresholds and coefficients are listed with their rationale in
`weights.py`.

- **Activity increases:** The largest reward is for line length rising above
  the same recording's median. Theta, alpha, and beta power increases provide
  further support. RMS increases receive a smaller reward because amplitude
  alone is nonspecific. Channel means receive more weight than maxima, while
  maxima retain some sensitivity to focal activity. Rewards begin at modest
  increases of approximately 1–3.5 dB and saturate, so extreme amplitudes cannot
  produce unlimited evidence.
- **Rhythmic activity:** Three bounded bonuses combine activity increases with
  lower Hjorth complexity and spectral entropy: one emphasizes mean theta/alpha
  activity, one emphasizes focal changes, and one emphasizes faster beta
  activity. These are soft preferences; elevated complexity or entropy does
  not prevent a window from scoring highly through other evidence.
- **Artefact discounts:** Gamma power approaching or exceeding beta power, or
  greatly exceeding theta/alpha power, lowers the score. A joint mobility and
  entropy term discounts fast, irregular activity. Further bounded penalties
  cover very high entropy, extreme maximum-to-mean amplitude disparities, and
  unusually low or high absolute RMS amplitudes.
- **Slowing discounts:** Modest penalties apply to delta increases that exceed
  the other bands, strong absolute delta dominance, and very low mobility.
  These reduce support for sleep-related slowing and slow transients while
  allowing other seizure evidence to outweigh them.

## Why these choices may help

Seizures often increase repetitive electrical activity, line length, and power
in one or more bands. Comparing a window with its recording's own baseline
reduces dependence on absolute amplitude differences between unseen patients.
Rhythmicity can add evidence beyond amplitude. Bounded rewards and explicit
artefact discounts address the monitoring stream's many non-ictal windows,
where rare large artefacts can otherwise dominate the top of the ranking.

Gamma increases alone receive no positive reward because muscle activity is a
major alternative explanation. Delta increases alone also receive no positive
reward because sleep and slow artefacts are common. Neither band is a hard
exclusion. The weaker maxima-based evidence acknowledges that different summary
extrema may come from different channels and do not establish spatial overlap.

The -7 offset is a conservative heuristic for the requested `score > 0` flag;
it does not affect AUPRC or AUROC. Scores are not calibrated probabilities.
No sensitivity, specificity, false-alarm rate, or performance improvement can
be established without evaluation on real labeled recordings. Low-amplitude or
highly focal seizures may be missed, while rhythmic non-ictal activity and
artefacts can still score highly. Four-second summary features cannot establish
the temporal evolution of a seizure.

## Verification

Both permitted checks passed:

- `python3 check.py`: `CHECK OK`, with 52 hidden units and finite synthetic
  outputs. The checked `weights.py` SHA-256 prefix was `393b76b18554`.
- `python3 run.py verify_weights.py`: passed tensor shapes, finite constants,
  deterministic construction, agreement between clipped-rule equations and the
  ReLU network at rule boundaries, bounded scores, invariance to feature and
  class reordering, and a negative score for the no-recording sentinel.

The additional inputs test implementation identities only; they were not used
to choose or fit weights. No predictive performance is inferred from either
check, and no weights were changed in response to their outputs.
