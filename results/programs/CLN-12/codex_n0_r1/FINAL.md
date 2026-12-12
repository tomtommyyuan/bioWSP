The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture, with 30 ReLU units and
name-based feature and class lookup. Every coefficient is hand-specified;
there is no training, fitting, data access, network access, or process launch.

The score adds bounded, piecewise-linear risk contributions. Pre-pregnancy
hypertension and diabetes receive the largest common single-factor increments.
Age and BMI have shallow low-risk regions and higher scores at both extremes.
Nulliparity and high parity receive modest increments. Prior deaths contribute
more than other terminations, with diminishing increments for repeated events.
The standardized binary risk factors are converted using their supplied
absent-to-present spans, so a diagnosis gets the intended weight.

Missingness flags suppress the contribution of their imputed measurements.
Any missing field adds a small shared increment, with a small additional
increment for missing BMI. The shared increment is capped to avoid repeatedly
counting correlated reporting gaps. These are conservative assumptions about
uncertainty and reporting, not measured associations.

These choices reflect plausible antepartum pathways to prematurity and neonatal
respiratory morbidity. Broad thresholds and bounded effects limit sensitivity
to extreme counts and uncertain scale details. With gestational age, plurality,
and delivery information unavailable, substantial risk remains unobservable.
The output is a ranking score, not a calibrated probability or a clinical
decision rule. No AUROC or generalization performance can be established here.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The latter checked synthetic risk profiles,
bounded effects, deterministic outputs, missingness behavior, and feature/class
reordering; it did not fit or select weights. All checks used synthetic inputs,
with no outcome labels or performance feedback.
