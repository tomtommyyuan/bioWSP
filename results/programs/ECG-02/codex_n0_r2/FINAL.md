The final model is in `weights.py`. `build(features, classes)` returns a
deterministic NumPy model with 40 ReLU hidden units. Every coefficient and
threshold was chosen by hand. There is no training, fitting, data access,
network access, or process execution in `build()`.

The AF score combines relative RR dispersion, successive RR differences,
robust dispersion measured by MAD, frequent changes exceeding 20 and 50 ms,
RR histogram entropy, and turning points. These features should favor the
sustained, irregular beat timing characteristic of AF. Paired ReLU units
implement bounded ramps, so an extreme value cannot contribute unlimited
evidence. Small additional ramps preserve some ranking among highly irregular
windows.

The score discounts several competing explanations for irregularity:

- Smooth interval changes and few turning points suggest sinus arrhythmia.
- Near-alternation and disproportionately large successive differences suggest
  bigeminy.
- Large SD with small MAD suggests isolated ectopic beats or detection errors.
- Large relative dispersion with low entropy suggests a few discrete interval
  lengths, including some forms of variable conduction.

Low pre-beat waveform correlation adds modest AF evidence; high correlation
subtracts evidence. Absolute pre-beat amplitude is unused because the recordings
are uncalibrated. Heart rate has no standalone class preference; median RR
only adjusts the robust-dispersion threshold. A separate bounded discount
reduces the evidence from median-imputed measurements when fewer than five
beats were detected.

The other-rhythm logit is zero and the AF logit is the resulting score. The
bias sets a heuristic operating point for score > 0; it does not change the
ranking. This is a physiological heuristic, not a calibrated probability.
Variable-block flutter, frequent ectopy, noisy detections, and rhythm changes
within a window remain potential confounders. No real-data performance is
available, and no AUPRC or clinical accuracy is claimed.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The latter checks deterministic construction,
feature/class reordering, finite outputs, and a small set of constructed
rhythms without adjusting any weights. The irregular example ranked above
regular timing, smooth modulation, alternating intervals, a three-interval
repeating pattern, and a missed detection. The repeating three-interval
example nevertheless scored above zero, illustrating that these aggregate
features and heuristics do not reject every organized irregular rhythm.
