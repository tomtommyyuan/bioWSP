The final model is in `weights.py`. Its weights are fixed by hand, with no
training, fitting, or access to subject data. `build(features, classes)` uses
names to map both features and classes and returns NumPy arrays with 20 ReLU
hidden units.

The Parkinson's-minus-control score is the following weighted sum after
clipping each standardized feature to the interval [-2, 2]:

| Feature | Weight |
|---|---:|
| Left and right stance fraction | +0.55 each |
| Left and right stride-time CV | +0.40 each |
| Left and right mean stride time | +0.10 each |
| Left and right 95th-percentile force | -0.10 each |
| Stance-fraction asymmetry | +0.25 |
| Stride-time asymmetry | +0.10 |
| Mean load and force IQR, both feet | 0 |

Longer stance and greater stride variability are the main signals: Parkinsonian
gait commonly involves prolonged double support and less regular timing.
Asymmetry provides a smaller contribution because motor impairment can be
unequal between sides. Longer stride time receives only a small positive weight
because reduced walking speed can coexist with preserved or increased cadence.
Lower peak force is a weak supporting cue for less dynamic loading. Mean load
and force IQR receive zero weight because their disease-specific direction is
less clear from the supplied summaries and can depend on normalization and
stance duration.

The ReLU layer implements clipping exactly; it does not contain learned
interactions. Clipping limits the effect of extreme variability or asymmetry,
which could also reflect unreliable gait-event detection. The two feet have
equal coefficients so the score does not depend on which side is affected.

An offset of `log(58 / 41)` uses the supplied class prevalence. It changes the
zero-threshold classification but not the ranking or AUROC. The score is a
heuristic, not a calibrated probability of disease.

Validation passed with `python3 check.py` and the synthetic property checks in
`python3 run.py verify_model.py`. The latter checks physiological directions,
clipping, left/right symmetry, feature/class ordering, and determinism. Neither
script provides real-data performance feedback. Hidden-test AUROC, accuracy,
sensitivity, and specificity remain unknown; the rationale rests on clinical
associations that may vary with medication, severity, and walking protocol.
