# Final hand-written model

`weights.py` defines deterministic `build(features, classes)` using numpy only.
It returns `W0`, `b`, `W1`, `b1`, and `W2`, with 12 ReLU units. All coefficients
are hand-set constants; there is no training, fitting, file access, network
access, or process execution in the model. Dev scores were used to select among
10 manually specified variants, not to estimate coefficients or a threshold.

For each band and left/right electrode pair, let `A` be the imagery-power
left-minus-right difference and `E` the corresponding ERD difference. The model
forms `z = (A + E) / 2` and clips it to [-4, 4] dB. Its right-hand score is

```
score = -sum(band_weight * pair_weight * clip(z, -4, 4))
```

Band weights are mu 0.65 and beta 0.35. Pair weights are FC3/FC4 0.15, C3/C4
0.60, and CP3/CP4 0.25. The left-fist logit is `-score / 2`; the right-fist
logit is `score / 2`. Output rows and input columns are located by their names.
Both output biases are zero. Midline features and individual-site features
have zero weights; the supplied differences already contain the needed signals.

Imagining a hand movement commonly reduces sensorimotor rhythm power over the
opposite hemisphere. Lower left-hemisphere power therefore supports right-fist
imagery. C3/C4 receive the largest weight because they lie near the hand motor
areas; nearby frontal and parietal pairs contribute supporting evidence. Mu is
weighted more than beta, while both bands contribute.

Since ERD equals imagery power minus resting power, averaging `A` and `E`
subtracts half the resting asymmetry. This balances correction for persistent
hemisphere differences against noise in the short resting estimate. Clipping
limits the influence of extreme differences in these uncleaned recordings.
The 4 dB limit represents a substantial, roughly 2.5-fold power ratio. Each clip
is represented exactly as `z - relu(z - 4) + relu(-z - 4)`. Symmetric logits and
zero output biases suit the balanced-accuracy objective.

## Dev evaluations

All evaluations used the same 720-trial, 16-person dev set. Entries below are
the printed metrics; recall and predicted-share values have the evaluator's
reported precision. Exactly 10 of the 10 permitted evaluations were used.

Unless stated otherwise, variants use the band and pair weights above. In
variants 2–8, clipping means clipping each component separately at +/-4 dB.

| Call | Manually specified variant | Balanced accuracy | Accuracy | Recall left | Recall right | AUROC | Predicted right |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Linear ERD differences only | 0.5570 | 0.5569 | 0.543 | 0.571 | 0.5795 | 51.4% |
| 2 | Clipped ERD differences only | 0.5528 | 0.5528 | 0.540 | 0.565 | 0.5794 | 51.2% |
| 3 | Clipped imagery-power differences only | 0.5722 | 0.5722 | 0.590 | 0.554 | 0.6065 | 48.2% |
| 4 | Equal mixture of clipped imagery power and clipped ERD | 0.5764 | 0.5764 | 0.565 | 0.588 | 0.6082 | 51.1% |
| 5 | Equal mixture of clipped imagery mu-minus-beta difference and clipped two-band ERD | 0.5640 | 0.5639 | 0.512 | 0.616 | 0.5893 | 55.1% |
| 6 | Variant 4 using mu only | 0.5654 | 0.5653 | 0.532 | 0.599 | 0.6016 | 53.3% |
| 7 | Variant 4 using beta only | 0.5625 | 0.5625 | 0.560 | 0.565 | 0.5936 | 50.3% |
| 8 | Variant 4 using C3/C4 only | 0.5723 | 0.5722 | 0.548 | 0.596 | 0.6038 | 52.4% |
| **9** | **Average imagery power and ERD before clipping at +/-4 dB; final model** | **0.5806** | **0.5806** | **0.571** | **0.591** | **0.6029** | **51.0%** |
| 10 | Variant 9 with clipping at +/-2 dB | 0.5764 | 0.5764 | 0.560 | 0.593 | 0.6004 | 51.7% |

Variant 9 was restored unchanged because it had the highest observed balanced
accuracy. Its evaluated `weights.py` SHA-256 prefix is `d3f7ab4316ce`.
The final `python3 check.py` validates shapes, finite values, sandbox execution,
and predictions on random synthetic inputs.

The final dev balanced accuracy is 58.06%. Selecting among several candidates
on one small dev cohort can make this estimate optimistic. Hidden-test
performance is unknown; the model cannot calibrate individual motor rhythms or
fully remove artefacts.
