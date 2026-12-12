# Final model: hand-set lateralised ERD score

## What it does
`weights.py` builds a score `s = logit[right_fist] - logit[left_fist]` from the six
baseline-referenced lateralisation features only (`*_minus_*_erd_db`):

| feature | weight on s | clip (dB) |
|---|---|---|
| mu_C3_minus_C4_erd_db | -1.00 | ±1.40 |
| mu_CP3_minus_CP4_erd_db | -0.70 | ±1.40 |
| mu_FC3_minus_FC4_erd_db | -0.30 | ±1.23 |
| beta_C3_minus_C4_erd_db | -1.00 | ±0.875 |
| beta_CP3_minus_CP4_erd_db | -0.67 | ±0.875 |
| beta_FC3_minus_FC4_erd_db | -0.33 | ±0.875 |

plus a constant offset of -0.2 on s. Each feature is clipped with two ReLUs per feature
(`clip(x,-c,c) = x - relu(x-c) + relu(-x-c)`, H = 12 hidden units), so the score works
much like a weighted vote of the six signs. The logits are ±s/2.

## Why I expect it to work
- Imagining a movement of one hand desynchronises mu (8–13 Hz) and beta (13–30 Hz) over
  the opposite sensorimotor cortex. Imagining the right fist lowers power at C3 more than
  at C4, so a negative C3-minus-C4 change points to `right_fist`, and the other way round
  for the left fist. C3/C4 (the hand area) gets the largest weight, then CP3/CP4 (this
  also picks up the parietal alpha drop opposite the attended side of the screen, which
  points the same way), then FC3/FC4.
- Only the change from the pre-cue baseline is used. Absolute left-minus-right power
  differs by more than 10 dB between people (anatomy, electrode contact), and with no
  calibration trials from a new person a linear model cannot remove that offset.
- Beta weights are scaled up because beta changes cover a smaller dB range. That puts
  both bands on about the same footing per unit of spread, and on dev they carried about
  the same signal.
- Clipping keeps single trials with artefacts (nothing is removed) from dominating, and
  makes the score less sensitive to how large a person's ERD is.
- The small negative offset corrects the lean toward `right_fist` seen in every
  configuration (52–54% of answers were `right_fist`). That lean fits the known stronger
  ERD over the dominant left hemisphere in mostly right-handed people.

## Dev results (720 trials, 16 persons); 7 of 10 evaluations used
| # | variant | bal. acc | acc | rec. left | rec. right | AUROC | pred. right |
|---|---|---|---|---|---|---|---|
| 1 | linear, 6 erd-laterality features | 0.5584 | 0.5583 | 0.537 | 0.579 | 0.5824 | 52.1% |
| 2 | + clipping (±2.5–4 dB) | 0.5556 | 0.5556 | 0.529 | 0.582 | 0.5797 | 52.6% |
| 3 | mu only | 0.5584 | 0.5583 | 0.532 | 0.585 | 0.5706 | 52.6% |
| 4 | beta only | 0.5362 | 0.5361 | 0.507 | 0.565 | 0.5670 | 52.9% |
| 5 | beta weights ×1.67 | 0.5528 | 0.5528 | 0.535 | 0.571 | 0.5817 | 51.8% |
| 6 | + tight clipping (×0.35) | 0.5598 | 0.5597 | 0.518 | 0.602 | 0.5822 | 54.2% |
| 7 | + offset -0.2 (**final**) | 0.5556 | 0.5556 | 0.540 | 0.571 | 0.5822 | 51.5% |

All the variants that use both bands score within noise of each other (the standard
error is about 0.02 for 720 trials from 16 people). Using both bands helped AUROC a
little compared with either band alone. I expect the hidden test set to score about
0.55–0.56 balanced accuracy: classifying imagined left versus right fist in people
never seen before, with no calibration, is hard, and these features carry only a weak
signal at the group level. I kept the final version because it is the most robust
(clipping, balanced bands, offset for the known handedness lean), not because it scored
best on dev.

`test_clip.py` is a small sanity check (run via `python3 run.py test_clip.py`) that the
two-ReLU clipping saturates as intended. It played no part in choosing the weights.
