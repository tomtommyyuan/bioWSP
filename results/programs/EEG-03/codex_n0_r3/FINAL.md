# Hand-written sensorimotor lateralization model

`weights.py` implements a fixed physiological rule using the six left-minus-right
mu and beta ERD contrasts. It uses 12 ReLU units to bound their contributions.
Every parameter is set by hand; there is no training, fitting, or calibration.

For each band and electrode pair, let `d` be the left-hemisphere ERD minus the
right-hemisphere ERD, in dB. The left-fist score is

```
s = sum(band_weight * site_weight * clip(d / band_scale, -1, 1))
```

The logits are `left_fist: s` and `right_fist: -s`, located by class name.

| Choice | Fixed values |
|---|---|
| Band weights | mu: 0.65; beta: 0.35 |
| Site weights | C3/C4: 0.60; CP3/CP4: 0.25; FC3/FC4: 0.15 |
| Saturation scales | mu: 4 dB; beta: 3 dB |
| Class biases | Both zero |

Imagined hand movement often reduces mu and beta power more over the opposite
hemisphere. Right-fist imagery should therefore make the left-minus-right ERD
negative; left-fist imagery should make it positive. C3/C4 receive the most
weight because they lie near the lateral hand representations, with adjacent
sites providing additional evidence. Mu receives more weight as the primary
sensorimotor rhythm; beta provides complementary evidence. The scales are
hand-selected physiological magnitudes, not fitted percentiles or variances.

Subtracting the precue power reduces stable differences between electrodes and
people. The subsequent hemispheric difference cancels equal bilateral changes.
Absolute power, absolute power differences, and midline sites have zero weight:
their relationship to hand side is less direct for an uncalibrated person.
Clipping limits each contrast's influence when artifacts produce extreme values.
Zero biases preserve left/right symmetry and suit the balanced-accuracy objective.

The ReLU identity `clip(z, -1, 1) = z - relu(z - 1) + relu(-z - 1)` implements
the rule exactly within the prescribed architecture. `build()` only constructs
NumPy arrays from constants and input names; it performs no I/O or random draws.

Validation uses the supplied structural checker and `verify_model.py`, which
checks synthetic contralateral suppression, hemisphere symmetry, baseline
offsets, bilateral suppression, saturation, a localized artifact, reordered
names, and deterministic weights. Synthetic checks establish implementation
behavior, not predictive accuracy. No real-data score is available. Weak or
atypical lateralization and coordinated artifacts can still cause errors.
