# Final model: peak VO2 from the first four minutes of a treadmill test

## What the model does
`weights.py` is a hand-set, almost linear model (no training). The output is in mL/kg/min. Each coefficient is
mL/kg/min per training SD of the standardized input:

| input | weight | reason |
|---|---|---|
| age_years | -2.0 | VO2max per kg falls with age (~0.2–0.3 mL/kg/min per year), partly because HRmax falls |
| sex_code (+ = female, ~14 % of tests) | -1.4 | ≈ -4 mL/kg/min for women once body size and HR are in the model (lower Hb, more fat mass) |
| weight_kg | -1.5 | heavier for a given height means more non-oxidative mass, so lower mL/kg/min |
| height_cm | +0.8 | together with weight this works like a BMI penalty |
| hr_start_30sec | -1.0 | HR at the start of the window, at walking/jogging pace: a low HR at easy effort marks a trained heart (bigger stroke volume) |
| hr_final_30sec | -1.5, capped at +2.5 SD | HR after four minutes: a higher HR means more of the HR reserve is already used at this workload. The cap (one ReLU unit) keeps extreme or artefact HR values from pulling the prediction too far |
| HR SD/slope/mean, all three speed inputs | 0 | collinear with the HR terms above, or (for speed) not informative; see below |

The intercept is set so that a person at the training medians of every input gets 47.0 mL/kg/min (training
median 47.2, participant-weighted median 46.5).

## Why I expect it to work, and what didn't
My first design used submaximal-extrapolation physiology: estimate VO2 from treadmill speed, then scale it up by
the unused HR reserve. That gives large positive speed weights and large negative HR weights. On dev it was
clearly worse than demographics alone. Probing showed that:
- The speed inputs add nothing. A positive speed weight and a negative one both made dev MAE worse. In this
  window, speed seems to reflect the protocol (warm-up and ramp layout) more than the person's fitness.
- The HR inputs help only a little, and only with small weights. Early in a ramp, HR is still in its on-kinetics,
  so it is a noisy measure of relative intensity.

So the final model leans on well-established demographic and body-size effects, plus small, conservative HR
terms. Small weights keep the error on the hidden test set close to what dev shows.

## Dev results (participant-equal MAE, mL/kg/min; 159 tests / 141 participants)
| # | variant | MAE | unweighted MAE | R² |
|---|---|---|---|---|
| 1 | full physiology model (HR -3.5/-1.0, speed +3/+1, demographics) | 6.706 | 6.883 | 0.020 |
| 2 | demographics only (final demographic weights) | 6.461 | 6.546 | 0.161 |
| 3 | demographics + hr_final -2.5 | 6.422 | 6.588 | 0.129 |
| 4 | demographics + speed_final +2.0 | 6.537 | 6.597 | 0.146 |
| 5 | stronger demographics (age -3 with a floor at about age 25, sex -2.2, wt -2.5, ht +1.2) + hr_final -1.5 | 6.451 | 6.647 | 0.127 |
| 6 | constant 46.5 (comparator) | 7.266 | 7.309 | -0.006 |
| 7 | demographics + hr_start -1.5, hr_final -1.0 | 6.447 | 6.603 | 0.137 |
| 8 | #7 + speed_final -1.5 | 6.546 | 6.713 | 0.107 |
| 9 | **final**: demographics + hr_start -1.0, hr_final -1.5 | **6.427** | 6.586 | 0.137 |

I used 9 of the 10 dev evaluations. Against the constant predictor the final model gains about 0.84 mL/kg/min
of MAE. Variants 2, 3, 5, 7 and 9 differ by less than dev noise. I picked #9 because it mixes the HR terms I
trust on physiological grounds, and its MAE is about tied for best. The low R² shows that most of the spread
in peak VO2 can't be predicted from these 12 early-window numbers.

`weights_const.py` is a leftover helper from the comparator run. It is not used.
