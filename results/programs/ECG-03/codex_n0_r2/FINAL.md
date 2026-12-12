The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture with 64 hidden ReLU units.
All coefficients and thresholds are hand-specified. There is no fitting,
randomness, file access, network access, or process execution in `build()`.
Feature and output positions are resolved by name. The direct linear matrix
`W0` is zero; the score comes from the bias and the hidden rules.

The model emphasizes QRS morphology because the target includes old infarction
interpretations, which may have no ongoing ST elevation or T inversion. It
accounts for ECGdeli's convention that its R amplitude is the dominant signed
deflection, rather than necessarily the anatomical positive R wave.

- Sixteen hidden units measure loss of early positive deflections in V1–V4.
  For each lead, support is proportional to
  `1 - clip(Q/a, 0, 1) - clip(R/a, 0, 1)`, with hand-selected amplitude scales
  of 0.08, 0.20, 0.25, and 0.40 mV respectively. Positive R normally supplies
  the positive deflection in a positive dominant complex; positive Q often
  supplies the early r in a negative dominant complex. Thus a negative R
  alone is not treated as an anterior infarction. V1 receives less weight.
- Eighteen units assess initial-deflection abnormalities using
  `-Q - 0.22*R + 0.10*S`. For positive dominant complexes, this favors a deep
  preceding negative Q relative to R. For negative dominant complexes, it
  favors a small preceding positive deflection, with modest support from a
  following positive deflection. Seven rules average neighboring leads in
  inferior, anterior, and lateral territories; two give additional modest
  weight to II and aVF. Lead III has no standalone rule. This expression is
  a morphology proxy, not a literal pathological-Q criterion.
- Eighteen units add modest evidence from regional ST elevation, reciprocal
  changes, ST depression, and T inversion. Higher anterior ST thresholds
  account for the positive anterior medians and broad measurement ranges
  supplied in the task. Isolated T inversion in III, aVR, or V1 is ignored.
- Two units give weak support to a posterior mirror pattern: positive dominant
  V1/V2 complexes with anterior ST depression, discounted by QRS widening.
- Four units apply small discounts for very broad QRS complexes and a high
  precordial voltage pattern, which can accompany competing interpretations.
  The QRS discount begins at 190 ms, accounting for the toolbox's 160 ms
  median rather than applying a conventional 120 ms threshold.
- Six units add evidence when QRS abnormalities and T inversion occur in the
  same territory.

Each bounded ramp is implemented exactly by a pair of ReLUs:
`clip((z-low)/(high-low), 0, 1)`. Capping the individual rules limits domination
by extreme amplitudes or noisy ST fits. Regional averages encourage consistent
evidence but do not enforce a two-lead conjunction: one large abnormality can
still activate a regional rule. The same-territory QRS/T rules are also affine
combinations, not logical conjunctions.

Atrial measurements, axis codes, heart rate, and most intervals receive zero
weight because they are not sufficiently specific for this interpretation.
The intercept is a hand-selected decision offset; it does not affect AUROC.
The score is an uncalibrated ranking margin, not an infarction probability.

Validation completed successfully with `python3 check.py` and
`python3 run.py sanity_check.py`. The checker accepted all arrays and synthetic
forward passes. Fixed illustrative examples gave scores of -1.3620 for the
featurewise-median baseline, 2.1689 for an anterior QS pattern, 0.6373 for an
inferior Q pattern, and 0.0107 for a lateral Q pattern. Adding anterior ST
elevation and T inversion raised the anterior example to 3.0192. The script
also checked determinism and invariance to reordering feature and class names.
These constructed examples were used only for verification, not fitting.

The expected advantage is sensitivity to loss of initial ventricular forces
and regional QRS abnormalities that can persist after infarction, with weaker
support from repolarization findings. Important limits remain: Q-wave duration
and full waveform morphology are unavailable; conduction disease, hypertrophy,
axis variation, low voltage, and lead placement can resemble these patterns.
No real records or labels were accessed, and no AUROC, AUPRC, or clinical
performance has been measured. The intended target is an ECG infarction
statement, including old infarctions, not a diagnosis of acute infarction.
