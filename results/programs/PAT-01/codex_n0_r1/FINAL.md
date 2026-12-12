The final model is in `weights.py`. `build(features, classes)` returns a
deterministic NumPy model with a linear term and 20 ReLU units. Every parameter
is specified by hand; there is no training, fitting, or access to records.

The malignant-minus-benign score combines these sources of evidence:

| Measurements | Role |
| --- | --- |
| Worst and mean radius | Strong evidence from nuclear enlargement |
| Worst and mean concave points | Strong evidence from indented nuclear contours |
| Mean and worst concavity | Smaller supporting contour evidence |
| Mean and worst texture | Moderate evidence from heterogeneous nuclear gray levels |
| Radius standard error | Moderate supporting evidence from size variation; standard error also depends on the number of nuclei |
| Worst smoothness | Modest evidence from local variation in radius, as defined by the source |

Each input is centered at its supplied training median and divided by a manually
chosen scale in the input's actual numerical units. The full constants are in
`_TERMS` in `weights.py`. Each contribution is linear in its central range and
has gentler, positive slopes outside that range. Two ReLU units per selected
feature implement these continuous functions exactly. Extreme contour values
receive particularly reduced slopes, so one extreme measurement has less
influence on the ranking. Very large radius retains a stronger positive slope.

The model emphasizes the largest nuclei because a malignant aspirate can contain
an atypical nuclear subpopulation. Mean measurements provide additional evidence
about how widespread the changes are. Enlargement, contour irregularity, and
texture heterogeneity are biologically plausible indicators of malignancy;
combining them should rank lesions better than any single measurement.

Unused features have zero weight. Area and perimeter largely repeat size
information; compactness overlaps contour information and has an undocumented
numerical definition. The model does not treat concave-point fractions as counts.
It omits symmetry and fractal dimension because their independent direction is
less clear, and omits most standard errors because they are indirect measures
of variation and depend on sampling.

The score at the supplied median vector is -1, a modest benign offset consistent
with benign cases being the majority. This is a heuristic decision threshold,
not a calibrated probability or an estimate of the malignant prevalence. The
offset does not affect AUROC.

Validation passed with both permitted commands:

- `python3 check.py`: valid shapes, finite values, and synthetic inference;
  20 hidden units.
- `python3 run.py verify_model.py`: agreement with the piecewise formula across
  every knot, feature/class reordering, determinism, the median-vector score,
  and increasing scores with increasing selected measurements.

Synthetic checks do not measure diagnostic performance. No real-data AUROC or
other diagnostic metrics are available in this setting.
