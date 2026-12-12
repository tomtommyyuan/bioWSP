# Hand-written early-exercise VO2peak model

`weights.py` supplies a deterministic NumPy `build(features, classes)` function.
Every coefficient is fixed by hand. It reads no files, starts no processes,
uses no network or randomness, and performs no training or fitting.

For standardized inputs, its initial estimate is:

```
q = 46.5
    - 3.0 * age_years
    - 2.0 * weight_kg + 1.3 * height_cm
    - 2.4 * hr_mean - 3.6 * hr_final_30sec
    + 2.475 * speed_mean_kmh + 3.025 * speed_final_kmh
```

All output values are in mL/kg/min. The baseline is the supplied
participant-weighted median. A joint one-standard-deviation increase in mean
and final speed adds 5.5; the corresponding increase in heart rate subtracts
6.0. The final measurements get slightly more weight because they occur later
in the four-minute window, when the initial heart-rate transient may be smaller.

The physiological premise is that greater treadmill speed at a comparable
heart rate suggests greater aerobic capacity. Higher heart rate at the same
speed suggests less remaining reserve. Age receives a modest negative effect.
Weight and height jointly provide a weak body-size adjustment: greater mass at
fixed height tends to reduce oxygen uptake per kilogram. These are deliberately
approximate effects because raw feature scales, treadmill grade, resting heart
rate, and individual maximal heart rate are unavailable.

The sex coefficient is zero because the category mapping is unspecified.
Heart-rate variability, starting heart rate, and both slopes receive zero
additional weight: their interpretation depends on protocol and kinetics, and
they overlap with the mean and final measurements already used.

Four ReLU units keep the estimate unchanged between 30 and 65, halve its slope
outside that interval, and bound the final prediction to 18–80. This limits
extreme extrapolation from an uncalibrated physiological prior. It can also
underpredict unusually high capacity and overpredict unusually low capacity.

Both validation commands passed: `python3 check.py` and
`python3 run.py verify_model.py`. The latter checks constructed profiles,
monotonicity, bounds, feature-order independence, and determinism; it does not
estimate predictive accuracy. Its reference profile predicts 46.5, a profile
with faster speed and lower heart rate predicts 58.0, and the opposite profile
predicts 35.0 mL/kg/min.
There is no real-data evaluation or hidden-test feedback, so improvement over
the constant-median comparator remains unverified.
