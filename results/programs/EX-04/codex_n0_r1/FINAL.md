The model in `weights.py` predicts peak VO2 in mL/kg/min from the twelve standardized early-exercise inputs. Every coefficient is hand-set; there is no training, fitting, or data access.

Before bounding, its prediction is:

```text
46.5 - 3.0*age_years - 3.0*weight_kg + 1.5*height_cm
     - 1.5*hr_mean - 3.5*hr_final_30sec
     + 3.5*speed_mean_kmh + 3.0*speed_final_kmh
```

These are standardized feature values, not raw years, kilograms, heart rates, or speeds. Two ReLU units bound the result to 15–85 mL/kg/min. The bounds are population-specific plausibility limits, not universal physiological limits.

The intercept uses the supplied participant-weighted median. Faster running at a given heart rate suggests greater aerobic capacity; higher heart rate at a given speed suggests less remaining reserve. Final heart rate receives more weight than mean heart rate because the start of exercise is affected by transient responses. Modest age and body-size terms reflect declining aerobic capacity with age and the target's normalization by body mass. Height partly adjusts the mass penalty for body size. The magnitudes are conservative physiological judgments, not calibrated conversions from raw measurements.

The model gives zero weight to `sex_code` because its category mapping is unspecified. It also omits separate effects for initial heart rate, heart-rate variability, and the two slopes: they overlap with the selected summaries, and their independent effects depend on protocol and response timing.

Both `python3 check.py` and `python3 run.py validate_model.py` passed. The former confirms accepted shapes and finite synthetic predictions. The latter checks illustrative predictions, bounds, feature ordering, and deterministic construction without fitting. No real data or score is available, so predictive accuracy and improvement over the constant comparator remain unverified.
