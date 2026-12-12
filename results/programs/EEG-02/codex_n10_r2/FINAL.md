The final model is `weights.py`, candidate `10_morphology_weighted` (checked
SHA-256 prefix `bb97901a5b9d`). It had the highest dev AUPRC among the ten
manually authored candidates: **0.0273**, with **AUROC 0.8133**. All ten allowed
dev evaluations were used. No training examples, per-window predictions, or
labels were inspected; no optimizer, regression, gradient computation, or
automated parameter search was used. Dev summaries informed the manual choice
of subsequent hypotheses and the final candidate.

The model returns NumPy arrays for the specified residual ReLU architecture,
with 17 hidden units, a zero linear matrix, and a zero non-ictal logit.
`build(features, classes)` looks up names, is deterministic, and does not read
files, access the network, or launch processes. All coefficients and breakpoints
are handwritten constants.

Its main evidence is an increase in mean and maximum line length relative to
the recording's median, supported by an increase in mean RMS. These features
measure increased signal amplitude and variation without relying solely on
absolute voltage, which differs between patients and recordings. Clipping
limits the influence of extreme excursions. A mean increase receives more
weight than a maximum increase because an isolated bad channel can dominate
the maximum.

The model also gives bounded support to increased mean and maximum Hjorth
complexity and mean spectral entropy. A sharp spike combined with a slow wave
contains multiple frequency components; it need not resemble a low-complexity,
low-entropy sinusoid. This is a heuristic for some ictal morphologies, not a
property of every seizure. Low-complexity rhythm models underperformed on dev.
The final model penalizes extreme RMS, high gamma power, high mean mobility,
and very weak absolute line length, to reduce responses to large transients,
muscle activity, and weak signals.

For an exact description, let `C(x, a, b) = min(max(x, a), b)` and
`R(x) = max(x, 0)`. With feature names abbreviated only in this formula:

```text
score = -9
  + 0.7 C(line_length_mean_rel_db, -8, 12)
  + 0.3 C(line_length_max_rel_db,  -8, 12)
  + 0.2 C(rms_mean_rel_db,         -8, 10)
  + 2.0 [C(complexity_mean, 2, 5.5) - 3]
  + 0.5 [C(complexity_max,  3, 9)   - 5]
  + 8.0 [C(entropy_mean, 0.45, 0.85) - 0.70]
  - 0.6 R(rms_mean_db - 42)
  - 0.6 R(rms_max_db - 52)
  - 0.15 R(gamma_mean_db - 25)
  - 0.15 R(mobility_mean_hz - 18)
  - 0.25 R(58 - line_length_mean_db)
```

Each clip uses two ReLUs and a constant offset; the five remaining penalties
each use one ReLU. The bias fixes the reported score-zero operating point and
does not affect ranking. Scores are not calibrated probabilities.

All dev results below are the evaluator's printed, rounded values. The dev set
contains 70,700 windows, 29 seizures, about 79 hours, and 0.383% ictal windows.
Sensitivity, specificity, flagged share, seizure detections, and false alarms
use the evaluator's `score > 0` rule. Candidate snapshots preserve the exact
evaluated code, including each candidate's bias.

| Call | Candidate | AUPRC | AUROC | Sensitivity | Specificity | Flagged | Seizures detected | False alarms/h (count) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Relative line length | 0.0170 | 0.7694 | 0.092 | 0.9878 | 1.25% | 4/29 | 6.59 (518) |
| 2 | Spectral activity | 0.0123 | 0.7152 | 0.041 | 0.9777 | 2.24% | 4/29 | 9.46 (743) |
| 3 | Rhythmic structure | 0.0061 | 0.5952 | 0.007 | 0.9920 | 0.80% | 2/29 | 4.99 (392) |
| 4 | Fast recruitment | 0.0065 | 0.5901 | 0.015 | 0.9875 | 1.25% | 3/29 | 6.71 (527) |
| 5 | Relative amplitude | 0.0157 | 0.8197 | 0.085 | 0.9822 | 1.81% | 3/29 | 6.84 (537) |
| 6 | Bounded activation | 0.0196 | 0.7893 | 0.362 | 0.9454 | 5.58% | 10/29 | 21.26 (1670) |
| 7 | Absolute and relative | 0.0186 | 0.7708 | 0.351 | 0.9438 | 5.73% | 14/29 | 25.13 (1974) |
| 8 | Focal recruitment | 0.0101 | 0.7191 | 0.052 | 0.9685 | 3.16% | 5/29 | 13.94 (1095) |
| 9 | Spike and wave | 0.0244 | 0.8056 | 0.380 | 0.9461 | 5.51% | 9/29 | 20.46 (1607) |
| 10 | Morphology weighted, final | **0.0273** | **0.8133** | **0.269** | **0.9687** | **3.22%** | **9/29** | **13.32 (1046)** |

The final dev AUPRC is about 7.1 times the constant-score prevalence baseline,
but absolute precision remains low, many seizures are missed at score zero,
and the false-alarm burden is substantial. Selection using ten dev summaries
can be optimistic for those three patients; performance on the eight hidden
test patients is unknown. The features cannot establish temporal evolution or
identify whether several per-channel maxima came from the same electrode.

Both `python3 check.py` and `python3 run.py verify_model.py` passed on the final
unchanged weights. The latter checks determinism, finite outputs, feature/class order invariance,
and responses to illustrative manually constructed windows. These synthetic
windows were not used to fit or adjust weights and do not establish clinical
performance.

Illustrative synthetic scores were -9.000 for the background, 6.640 for an
activated spike-and-wave-like window, -6.900 for smooth slow activity, -0.250
for muscle-like activity, -7.400 for an electrode-like artefact, and -38.500
for absent signal.
