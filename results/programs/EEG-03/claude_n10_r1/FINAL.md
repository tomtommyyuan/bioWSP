# Final model: hand-set linear model of hemispheric ERD lateralisation

## What it does
A linear score (no hidden layer). Logits are `[-score/2, +score/2]`, so the answer is `right_fist` when the score is above 0:

    score = -0.25 * sum_k w_k * ( (L-R)_erd_k + 0.15 * (L-R)_imagery_k )

with mirror-pair weights w_k:

| pair | mu | beta |
|---|---|---|
| C3 − C4 | 1.0 | 0.7 |
| CP3 − CP4 | 0.7 | 0.5 |
| FC3 − FC4 | 0.4 | 0.3 |

Bias is 0, since the classes are balanced and the score is symmetric between hemispheres.

## Why I expect it to work
- When a person imagines moving one hand, the mu (8–13 Hz) and beta rhythms weaken over the sensorimotor cortex on the opposite side (contralateral event-related desynchronisation, ERD). For right-fist imagery the ERD at C3 is stronger than at C4, so left-minus-right ERD goes negative. Left-fist imagery does the reverse. That is why the sign of the weights is negative.
- The ERD is the change from the rest just before the cue. Because of that it cancels most of each person's fixed difference in power between hemispheres, which matters because the model sees new people with no calibration.
- I weighted the hand-knob sites (C3/C4) highest, then the parietal ones (CP), then the premotor ones (FC). Mu is weighted slightly above beta, as in the motor-imagery literature.
- The 2 s baseline is short and noisy. So the raw imagery-period lateralisation gets a small extra weight (0.15 of the ERD weight). This is equivalent to subtracting about 0.87 of the baseline lateralisation instead of all of it. The weight stays small because differences between people in absolute power are large.
- Midline sites and the per-site absolute powers are left out. Neither carries left-versus-right information that holds across people.

## Dev results (720 trials, 16 persons; 3 of 10 evaluations used)
| version | balanced acc | AUROC | predicted right |
|---|---|---|---|
| ERD lateralisation only, linear | 0.560 | 0.585 | 51.9% |
| same, each feature clipped at ±4/±3 dB (hidden layer) | 0.554 | 0.582 | 52.2% |
| **final: ERD + 0.15 × imagery lateralisation, linear** | **0.5625** | **0.5925** | 51.7% |

The gaps between versions are within the dev noise (SE ≈ 0.018), so I stopped there rather than tune to the dev set. Accuracy around 0.55–0.60 is typical when motor imagery is classified across people with no calibration on this dataset. Many volunteers show weak or no lateralised ERD.
