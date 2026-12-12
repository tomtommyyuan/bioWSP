# Final model: hand-set linear predictor of peak VO2 (mL/kg/min)

`prediction = b + W0 @ x`, with b = 46.0 (about the population's mean peak VO2) and no hidden layer.
Each coefficient is in mL/kg/min per training-SD of the standardized input:

| input | weight | rationale |
|---|---|---|
| age_years | -3.0 | VO2max per kg falls roughly 0.3-0.5 mL/kg/min per year |
| sex_code | -2.5 | female (z ~ +2.45) vs male (z ~ -0.41) is about 7 mL/kg/min lower |
| weight_kg | -3.0 | VO2 is divided by body mass; extra mass is mostly non-oxidative tissue |
| height_cm | +1.0 | at a given weight, taller means leaner (lower BMI) |
| hr_mean | -0.5 | a higher HR for the same early workload means less cardiac reserve and fitness |
| hr_final_30sec | -1.5 | HR at the end of minute 4, the main marker of submaximal strain |
| hr_slope_per_min | -0.5 | an HR that climbs faster means less reserve |
| hr_sd, hr_start_30sec | 0 | redundant or noisy |
| speed_mean_kmh | +1.0 | more external work in the same window means fitter (or a faster protocol chosen for fitter people) |
| speed_final_kmh | +1.5 | same reasoning |
| speed_slope_kmh_per_min | +0.5 | same reasoning |

Why I expect it to work: body composition and demographics (age, sex, mass, height) drive most of the
between-person variation in VO2 per kg. The early heart-rate response relative to speed adds a smaller
submaximal fitness signal. The weights are kept modest and of similar size, so the model should not overreact to
noisy single features.

## Dev results (participant-equal MAE, 159 tests / 141 participants)
1. First guess (age -2, weight -2.5, HR final -2, HR mean -1): **6.135** (R2 0.174)
2. Stronger HR (final -3.5, mean -1.5): 6.598 (R2 0.052), worse
3. Weaker HR (final -1.0, mean -0.5): 6.186 (R2 0.208)
4. HR final -1.5 plus stronger speed (final 3.0, mean 1.5): 6.600 (R2 0.099), worse
5. Speed back to 1.0/1.5, age -3, weight -3: **6.095** (R2 0.210), **final model**
6. Sex -3.2, height +1.5: 6.115 (R2 0.199), slightly worse, so reverted

The final `weights.py` has the same coefficients as evaluation 5. Its sha256 differs only because of whitespace
in the comments. I used 6 of the 10 dev evaluations and adjusted only a few hand-chosen knobs in coarse steps,
to avoid overfitting the small dev set. Strong HR or speed weights hurt clearly, so the early cardio-mechanical
signal is weak here, and demographics and body size carry most of the predictive power.
