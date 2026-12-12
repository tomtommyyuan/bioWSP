# Hand-written myocardial-infarction interpretation model

The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the requested architecture: `W0` has shape `(2, 93)`,
`b` has shape `(2,)`, `W1` has shape `(64, 93)`, `b1` has shape `(64,)`, and
`W2` has shape `(2, 64)`. Features and classes are addressed by name.

All parameters are hand-specified constants or arithmetic combinations of those
constants. There is no training, fitting, optimization, randomness, file access,
network access, or process execution inside `build()`.

## What the score measures

The score is `-1.50` plus 32 bounded evidence terms. Each term has the form
`gain * clip((a @ x - threshold) / width, 0, 1)`, implemented exactly with two
ReLU units. `W0` and the negative-class logit are zero. The offset affects the
zero-threshold predictions but not AUROC; it is not a calibrated probability.

The largest contributions concern QRS morphology, including old infarction:

- Ten local rules assess initial negative deflections or loss of the initial
  positive deflection before a dominant negative complex.
- Six regional rules combine evidence in anteroseptal, anterior, anterolateral,
  inferior, high-lateral, and lateral leads. These are soft averages, not strict
  requirements that two individual leads meet diagnostic criteria.
- Three smaller rules assess dominant negativity extending into V4–V6.

The central morphology expression is `-Q_Amp - rho * R_Amp`. ECGdeli's `R_Amp`
is the signed main QRS deflection, not necessarily the conventional positive R
wave. When it is positive, the expression measures initial negative amplitude
relative to the main positive amplitude. When it is negative, the expression
becomes `rho * abs(R_Amp) - Q_Amp`, measuring a small initial positive deflection
relative to the main negative amplitude. This allows evidence for QS-like
patterns without treating every normally negative V1–V3 complex as infarction.
V1 has no standalone rule, and isolated III receives little weight.

Five weaker rules assess regional T-wave flattening/inversion. Four assess
regional ST elevation with reciprocal changes, or diffuse ST depression with
an aVR component. The ST contrasts are centered using the medians supplied in
TASK.md, including the substantial positive anterior offsets. These rules use
conservative margins and bounded gains because the Gaussian-fit measurements
are variable and ST/T changes also occur in the negative class.

One additional rule provides weak evidence for a posterior mirror pattern;
another supports concordant inferior QRS and T-wave abnormalities. Two bounded
penalties address very wide QRS complexes and high precordial voltage. The QRS
penalty begins at 185 ms, accounting for the released measurement's 160-ms
median rather than applying a conventional 120-ms cutoff. P-wave features,
heart-axis category codes, and other global intervals have zero weight.

## Why this may rank records usefully

The target includes old infarction interpretations, so regional Q/QS-like
morphology should be more useful than a score dominated by acute ST elevation.
Related-lead evidence receives additional weight, and saturation limits the
influence of a single extreme measurement. Modest repolarization terms allow
support for injury interpretations while limiting their contribution in records
with nonspecific ST/T changes. The wide-QRS and voltage penalties address two
common alternative explanations for abnormal depolarization and repolarization.

The measurements do not include Q-wave duration or enough waveform detail to
distinguish every Qr, rS, conduction, or lead-placement pattern. Regional averages
can also be driven by one unusual lead. The rules and penalties are therefore
heuristics, and genuine infarctions can coexist with the penalized findings.
Neither predictive performance nor calibration has been established.

## Validation performed

- `python3 check.py` passed: valid arrays, finite values, and 64 hidden units.
- `python3 run.py sanity_checks.py` passed: deterministic construction,
  invariance to feature reordering, correct class reordering, and constructed
  sign/morphology checks.

For illustration, the vector of supplied marginal medians scored approximately
`-1.473`; removing early positive anterior deflections while retaining its ST/T
values scored `0.895`; constructed inferior Q waves scored `0.528`; isolated III
changes scored `-1.409`; and early transition with small initial q waves retained
the reference score. These are arithmetic sanity checks, not clinical records,
performance estimates, or fitting targets. No weights were adjusted using these
outputs. No real data were accessed, and no AUROC or other dataset metric was
measured.
