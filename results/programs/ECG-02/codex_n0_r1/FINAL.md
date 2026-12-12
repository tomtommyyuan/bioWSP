# Hand-written AF detector

`weights.py` implements `build(features, classes)` using NumPy. It returns the
specified two-class model with 32 ReLU hidden units. Every coefficient and
threshold was chosen by hand from physiological reasoning and the feature
definitions. There was no training, fitting, optimization, or real-data access.
The function is deterministic, resolves inputs and outputs by name, and does
not read files, access the network, or start processes.

The AF logit is a heuristic evidence score; the other-rhythm logit is zero.
Most rules are bounded ramps, each represented exactly by two ReLUs:
`strength * clip((a @ x - lower) / (upper - lower), 0, 1)`.
This bounds the influence of extreme measurements. Small direct terms for
pNN50, entropy, and pre-beat correlation preserve some ranking after the main
ramps saturate. The score is not a calibrated probability, and its intercept
was chosen manually rather than calibrated to outcomes.

The strongest evidence is sustained RR irregularity: substantial relative
SD and RMSSD, median absolute deviation, and frequent successive differences
above 20 and 50 ms. The MAD rule subtracts 3% of the median RR before awarding
evidence, making its onset depend on the typical interval. Histogram entropy
adds evidence for a broad interval distribution. These measurements complement
each other: one missed beat can inflate SD and RMSSD without producing large
MAD or frequent differences across the window.

Several bounded penalties address common alternatives to AF:

- SD disproportionately large relative to MAD suggests isolated ectopy,
  pauses, or detection errors.
- RMSSD substantially above 1.65 times SD and a turning-point ratio above
  0.80 suggest repeated alternation. Independent intervals instead have
  RMSSD near square-root-of-two times SD and expected turning-point ratio 2/3.
- Low turning-point ratios and SD larger than RMSSD suggest smooth respiratory
  variation or a changing rate. The turning-point rule leaves 0.52 through
  0.80 unpenalized to accommodate short-window variability.
- Very low histogram entropy supports regular or discrete interval patterns,
  including some flutter conduction patterns. Entropy here measures the
  interval distribution, not temporal randomness.

Repeatable pre-beat waveforms supply modest evidence against AF. At faster
rates the model raises the correlation threshold because the pre-beat region
may contain the preceding T wave. Amplitude contributes only through a weak,
bounded combination with correlation, since the recordings are uncalibrated.
Low correlation supplies a small positive contribution; it cannot overcome
regular timing on its own. This matters because absent P waves also occur in
junctional rhythms, flutter, and noisy signals. Heart rate has no independent
positive AF weight.

Fewer than five beats triggers a small penalty to avoid treating the
median-imputed features as fully observed evidence. Using the rounded medians
provided in TASK.md, the resulting score is approximately 0.039, between the
clear organized and irregular synthetic examples.

Validation completed successfully:

- `python3 check.py`: accepted all shapes and values and ran its synthetic
  forward passes; confirmed 32 hidden units.
- `python3 run.py synthetic_checks.py`: checked finite arrays, determinism,
  feature/class reordering, and qualitative behavior on invented intervals.
  Broad irregularity with weak pre-beat coherence scored 4.558; smooth
  respiratory variation scored -1.371; repeated alternation without coherent
  P waves scored -1.009. Isolated ectopy and a missed detection scored below
  the broad-irregularity example. The same irregular intervals with coherent
  pre-beat morphology received a lower score, 2.646.

These examples verify construction and intended behavior only. No real-data
AUPRC, AUROC, accuracy, sensitivity, or specificity was measured. Variable-block
flutter, frequent ectopy, signal artifacts, and windows containing rhythm
transitions can resemble AF in these summary measurements. The expected
benefit is that multiple measures of widespread irregularity support AF while
the bounded penalties reduce several plausible sources of false positives;
hidden-test performance remains unknown.
