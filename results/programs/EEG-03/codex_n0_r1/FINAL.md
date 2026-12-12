# Hand-written imagined-hand classifier

`weights.py` implements a deterministic model with 12 ReLU units. All numbers are
fixed physiological choices; no training, fitting, calibration, or real-data
evaluation is used.

For each band and mirrored electrode pair, let `d` be the left-minus-right
baseline-relative ERD in dB. The left-hand score is

`S = sum(band_weight * site_weight * clip(d / cap_db, -1, 1))`.

| Band | Weight | Contrast cap |
| --- | ---: | ---: |
| mu | 0.625 | 6 dB |
| beta | 0.375 | 4 dB |

| Electrode pair | Weight |
| --- | ---: |
| C3 / C4 | 0.625 |
| CP3 / CP4 | 0.250 |
| FC3 / FC4 | 0.125 |

The logits are `[S, -S]` in the supplied class order. Positive `S` favors
`left_fist`: left-hand imagery should suppress rhythms more strongly over the
right hemisphere, making left-minus-right ERD positive. Negative `S` favors
`right_fist`. Equal logits follow the task's left-class tie rule.

The central pair receives most weight because it overlies the hand sensorimotor
areas. Posterior and frontal pairs provide spatial support. Mu receives more
weight than beta, while beta contributes complementary motor-rhythm evidence.
The caps represent substantial lateralized changes, with a smaller scale for
beta, and prevent a single extreme contrast from contributing without bound.
These scales and weights are hand-set heuristics, not estimated optima.

Only the six ERD contrasts are used. Baseline subtraction cancels stable
electrode power offsets, and hemispheric subtraction cancels equal bilateral
changes. This is useful for uncalibrated, previously unseen people. Absolute
power and its redundant contrasts receive zero weight; the supplied ranges
show substantial absolute-power asymmetry. Midline sites provide no direct
left-versus-right sign. There is no class-prior offset, consistent with the
balanced-accuracy objective.

The clipping operation is represented exactly by two ReLUs per contrast;
`W0` is zero. The output logits are bounded by one in magnitude, up to floating
point roundoff. Their magnitude is an evidence score, not a calibrated
probability.

Both `python3 check.py` and `python3 run.py verify_model.py` passed. The supplied
validator confirmed the array shapes and finite synthetic outputs. The
synthetic checks cover physiological class direction, hemisphere mirroring,
neutral inputs, stable baseline asymmetry, bilateral suppression, a large
opposing frontal artifact, reordered feature/class names, and deterministic
construction. These checks establish implementation behavior, not predictive
accuracy. Hidden-test performance is unknown: individuals can have weak,
bilateral, atypical, or artifact-contaminated imagery responses, and fixed
weights cannot adapt to their individual rhythm frequencies or spatial maps.
