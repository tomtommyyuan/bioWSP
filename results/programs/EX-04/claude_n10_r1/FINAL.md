# Final model: hand-set linear predictor of peak VO2 (mL/kg/min)

`weights.py` (sha256 19f02c22cb0e) is a linear model with no hidden layer:

    pred = 46.5 - 2.5*age - 3.2*sex_code - 4.5*weight + 2.7*height - 1.5*hr_final_30sec - 0.5*hr_mean

(all inputs are training-standardized z-scores; the other 6 inputs have weight 0). No weights were fitted.

## Why these numbers
- **Intercept 46.5**: the training participant-weighted median. The inputs are centred, so the
  prediction for an average person is the typical value, which suits an MAE objective.
- **Sex (-3.2 per SD)**: the code-1 group is about 14% of tests (worked out from the standardized median
  -0.41), which fits female in this athletic lab population. The binary's SD is about 0.35, so -3.2 per SD
  means roughly 9 mL/kg/min lower for women, about the usual sex gap in relative VO2max.
- **Age (-2.5 per SD)**: adult VO2max falls by about 0.25–0.35 mL/kg/min per year. An age SD of about 9–10
  years gives this value. A lower age-predicted HRmax also means a given submaximal HR is a larger
  fraction of maximum.
- **Weight (-4.5) and height (+2.7)**: VO2 is expressed per kg, so at a fixed height extra mass (mostly fat)
  lowers it. These two terms roughly copy a BMI effect: about 1.2 mL/kg/min per BMI unit, with weight SD
  about 11 kg and height SD about 8 cm.
- **Heart rate (-1.5 for the last 30 s of the window, -0.5 for the mean)**: in a shared ramp, a fitter heart
  sits lower for the same work. I kept these weights small because individual HRmax varies widely, which
  makes the submaximal-HR signal noisy.
- **Speed features weight 0**: in theory, more work at the same HR means more fitness. On dev, though,
  speed made the model worse whether its weight was positive or negative, and also as a ReLU on the
  low-speed tail only. The early-window speed seems to mostly reflect which protocol was used and odd
  starts, not fitness, so I left it out.

## Dev results (participant-equal MAE, 159 tests / 141 participants), 7 of 10 evaluations used
| # | model | PE-MAE | R2 |
|---|---|---|---|
| 1 | demographics + HR + speed (+), first guess | 6.285 | 0.117 |
| 2 | demographics only | 6.078 | 0.241 |
| 3 | demographics + HR | 6.043 | 0.211 |
| 4 | #3 + speed_final negative | 6.184 | 0.184 |
| 5 | stronger demographics (BMI-like) + HR | 5.918 | 0.240 |
| 6 | **even stronger demographics + HR (final)** | **5.909** | **0.244** |
| 7 | #6 + ReLU on low speed tail | 5.983 | 0.223 |

The final model is #6. Its dev participant-equal MAE is 5.91 (unweighted 6.11), with R2 0.24. I did not
score a constant 46.5 prediction on dev, so I have no measured baseline. Dev was used to pick between
several hand-written hypotheses, so the 5.91 is slightly optimistic for the hidden test set. Most of the
signal comes from body size, sex and age; the early heart-rate data adds only a little.
