# Hand-written seizure detector

`weights.py` implements `build(features, classes)` using NumPy. It returns the
specified two-class network with 47 ReLU units, a zero linear branch, and a
nonzero ictal output branch. Every coefficient and threshold is written by
hand. Building the arrays is deterministic and does not read files, access the
network, start processes, inspect examples, or fit parameters. Features and
classes are addressed by name.

The main evidence is increased line length and theta, alpha, and beta power
relative to the recording's median. RMS increases provide weaker support.
Channel means receive more weight than maxima, while maxima retain some
sensitivity to focal seizures. Each amplitude contribution starts after a
small increase and saturates after a larger increase, preventing arbitrarily
large transients from dominating through amplitude alone.

Differences of ReLU units add activity-dependent corrections for spectral
entropy and Hjorth complexity. An unusually regular rhythm strengthens the
score mainly when line length has also increased. These corrections are soft:
very low entropy can contribute slightly at baseline. Their magnitude is
bounded by the morphology cue rather than growing indefinitely with amplitude.
A weaker correction uses minimum entropy to support focal rhythms.

Soft penalties address gamma-rich, fast, broad-spectrum muscle activity;
diffuse very fast activity; RMS increases dominated by slowing; excessive
delta dominance; isolated channel excursions; extreme absolute amplitudes;
and nearly absent signals. These patterns overlap with some seizures, so they
reduce evidence without imposing an unconditional veto.

The expectation is that sustained ictal recruitment will often increase
amplitude and line length while concentrating activity into more regular
rhythms. Recording-relative features reduce dependence on patients' baseline
amplitudes. Bounded contributions and artefact penalties aim to improve
precision in the very sparse continuous-monitoring setting.

The ictal bias is -5, giving a conservative heuristic threshold at score > 0.
It does not affect ranking or AUPRC; the score is not a calibrated probability.
The model has no temporal context and cannot establish rhythmic evolution,
spatial synchrony, or whether channel extrema arise on the same electrode.
Subtle focal, low-amplitude, very slow, or very fast seizures can be missed;
rhythmic physiological activity and artefacts can still resemble seizures.

Validation uses only the permitted structural checker and fixed illustrative
synthetic inputs in `audit_model.py`. The latter checks determinism, feature
and class reordering, absent signals, and qualitative responses to activity
and muscle-like cues. No real EEG, labels, optimization, or performance
feedback is used. Hidden-test AUPRC, AUROC, sensitivity, specificity, seizure
coverage, and false alarms per hour remain unknown.

Both permitted checks completed successfully:

- `python3 check.py`: `CHECK OK`; W0 has shape (2, 37), and H = 47.
- `python3 run.py audit_model.py`: all assertions passed. Illustrative scores
  were -5.0000 for background, 1.9012 for a rhythmic activity increase,
  and -6.6448 for the same core increase with muscle-like cues. These examples
  verify intended behavior only and are not performance estimates. The model
  constants were not adjusted in response to either check.
