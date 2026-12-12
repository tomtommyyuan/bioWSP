# Final model

A linear score: no hidden layer. All weights are in the malignant row of `W0` and `b`; the benign row is zero.

**How it works.** Every input used is put on a rough standard-deviation scale, (p99 − p1) / 4.65, using the
percentiles in TASK.md. Each one is centred on the midpoint between the values I remember as typical for benign and
for malignant masses in this data set. It is then multiplied by a weight I chose from what is known about how the two
kinds of nuclei differ. The weight per SD is folded back into raw units (`w / sd`, with bias `−w·mid / sd`), so the
model works on the raw, unscaled inputs.

**Weights per SD** (these are what decide the ranking):
- **Concave contour** (strongest signal): concave_points_worst 1.0, concave_points_mean 0.6, concavity_worst 0.3,
  concavity_mean 0.25.
- **Nuclear size** (the "worst" summaries weighted more than the means): perimeter_worst 0.6, radius_worst 0.55,
  area_worst 0.45, radius/perimeter/area_mean 0.2/0.2/0.15.
- **Size variability between nuclei**: area_se 0.25, radius_se 0.15, perimeter_se 0.1.
- **Chromatin texture**: texture_worst 0.6, texture_mean 0.3.
- **Boundary irregularity and asymmetry**: smoothness_worst 0.35, symmetry_worst 0.3, smoothness_mean 0.1,
  compactness_worst 0.1, symmetry_mean 0.05.
- **Small negative weights**: compactness_se −0.15 and fractal_dimension_se −0.05. Once size and concavity are
  known, these carry little signal, or signal in the reverse direction.
- Seven inputs get a weight of zero: texture_se, smoothness_se, concavity_se, concave_points_se, symmetry_se,
  fractal_dimension_mean and compactness_mean. These differ little between the classes, or repeat what other
  inputs already say.

**Why I expect it to work.** In this data set, malignancy is separated mainly by large nuclei, concave or indented
outlines, and coarse texture. A few of these features can almost separate the classes on their own. I spread each
group's weight over several correlated inputs rather than relying on one. That makes the score less sensitive to noise
in any single measurement and to errors in the class means I recalled. Because only the ranking matters for AUROC, a
sensible summed score of this kind should do well; I expect a test AUROC of roughly 0.97–0.99. That is an estimate,
not a measurement: there was no data to check it against.

**Threshold.** The cut-off sits at the midpoint between the classes. On made-up typical records it scores −4.7 for a
typical benign record and +4.7 for a typical malignant one. That should give a reasonable split at score > 0 for
accuracy, sensitivity and specificity.

**Checks.** `check.py` passes. `sanity.py` scores the typical benign and malignant records above; it is a test only and
fits nothing.
