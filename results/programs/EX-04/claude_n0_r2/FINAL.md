# Hand-written peak-VO2 model

`weights.py` holds a mostly linear model with one ReLU hidden unit. It predicts peak VO2 in mL/kg/min. No weight was
fitted. Each one comes from exercise-physiology rules of thumb, converted to the standardized inputs using raw
spreads I assumed for this population: age about 28 ± 11 y, about 14% women (from the sex-code percentiles),
weight about 72 ± 12 kg, height about 175 ± 8 cm.

| term | weight (per z) | reasoning |
|---|---|---|
| intercept | 47.8 | A typical young man (about 86% of tests) comes out near 48 and the group as a whole near 46.5, the participant-weighted median. |
| sex_code (1 = female) | -2.1 | Women score about 6 mL/kg/min lower at the same submaximal heart rate. Their higher heart rate at a given speed already accounts for part of the raw gap of about 9. |
| weight_kg / height_cm | -2.4 / +1.3 | About -0.6 mL/kg/min per BMI unit: heavier at the same height means more fat mass per kg. |
| hr_final_30sec / hr_mean | -2.5 / -1.0 | This is the HR-reserve logic: at a speed the protocol fixes, a lower heart rate means a lower share of VO2max is being used. That works out to about -0.25 mL/kg/min per bpm after allowing for noise and heart-rate lag. |
| speed_final_kmh / speed_mean_kmh | +0.8 / +0.4 | If the protocol pushed less (the long low-speed tail), a low heart rate is not a sign of fitness, so the prediction is pulled down. |
| hidden unit: relu(age − 22 y) | -0.28 per year (-3.1 per z) | Peak VO2 per kg is roughly flat in youth and falls by about 0.3 per year in adults. The age effect also covers the fall in maximum heart rate, which makes the same submaximal heart rate a larger fraction of capacity. |

hr_sd, hr_start_30sec, hr_slope_per_min and speed_slope_kmh_per_min get no weight. They mostly repeat what hr_final, hr_mean and the speed terms already carry.

## Why I expect it to work
The weights follow the standard non-exercise and submaximal predictors of VO2max: sex, age, body size, and heart
rate at a known workload. Each is set conservatively, below its "ideal physiology" size, because unfitted weights
that are too large cost more absolute error than ones that are too small. On hand-made profiles the model gives
about 48 for a median man, 41 for a typical woman, 54 for a man with a low heart rate and 36 for an older, heavier
man. On random inputs the predictions have a spread (SD) of about 5. That is narrower than the likely spread of the
target, which keeps predictions close to the median and suits the absolute-error goal. The main uncertainties are
my assumed raw scales and how the speed protocol varies across tests.
