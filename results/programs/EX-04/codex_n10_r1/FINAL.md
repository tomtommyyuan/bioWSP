# Final model

`weights.py` contains the final deterministic NumPy `build(features, classes)`.
It returns `W0` (1, 12), `b` (1,), `W1` (2, 12), `b1` (2,), and `W2` (1, 2).
Every coefficient is hand-written. There is no training, optimizer, regression,
randomness, or file/network/process access in `build()`.

For standardized inputs, define:

```
contrast = (speed_mean_kmh + speed_final_kmh
            - hr_mean - hr_final_30sec) / 2

prediction = 46.5
             - 3.0 * age_years
             - 3.5 * sex_code
             - 3.5 * weight_kg
             + 2.0 * height_cm
             + 1.5 * clip(contrast, -1.5, 1.5)
```

The output is peak VO2 in mL/kg/min. Two ReLU units implement the clipping
exactly within the required model form. The other four inputs have zero weights.

The intercept is the task's supplied participant-weighted training median.
Age reflects declining aerobic capacity; weight and height together approximate
relative body size, with additional mass at fixed height reducing relative VO2.
The negative sex coefficient assumes the less frequent, higher-coded group is
female; the task does not explicitly provide the coding convention. These are
conservative physiological judgments, not published equations converted using
unknown raw-unit standard deviations.

Greater treadmill speed at a given heart rate can indicate greater aerobic
capacity. Averaging the mean and final measurements limits duplication of
related signals. The early adjustment is capped at +/-2.25 mL/kg/min because
protocol choice, heart-rate lag, and other transient effects limit inference
from four minutes. Heart-rate variability, start, and slope, and speed slope,
receive no separate effects because their additional interpretation is uncertain.

# Dev evaluations

All 10 scored evaluations were used. The same dev set contains 159 tests from
141 participants. Models were compared by participant-equal MAE; each candidate's
constants were chosen manually. `model_variants.py` preserves the ten hypotheses
for inspection; the final `weights.py` is self-contained and does not import it.

| Call | Manual hypothesis | Participant-equal MAE | Unweighted MAE | Reported R2 |
|---|---|---:|---:|---:|
| 1 | Strong linear physiology, intercept 47.0 | 8.001 | 8.032 | -0.3401 |
| 2 | Constant training median, 46.5 | 7.266 | 7.309 | -0.0055 |
| 3 | Conservative linear physiology | 6.276 | 6.363 | 0.1789 |
| 4 | Conservative demographics only | 6.241 | 6.327 | 0.2113 |
| 5 | Moderate demographic physiology | 6.013 | 6.162 | 0.2408 |
| 6 | Model 5 plus early heart-rate penalty | 6.444 | 6.658 | 0.1159 |
| 7 | Model 5 plus early speed credit | 6.287 | 6.334 | 0.2085 |
| 8 | Stronger age and relative-mass prior | 6.120 | 6.312 | 0.2104 |
| 9 | Bounded age and relative-mass effects | 6.067 | 6.210 | 0.2325 |
| 10 | Model 5 plus capped workload/heart-rate contrast; retained | **5.952** | **6.096** | **0.2522** |

MAEs are in mL/kg/min. The retained model improves participant-equal dev MAE by
1.314 mL/kg/min, approximately 18.1%, over the constant reference. This is a
dev-selected result; hidden-test performance has not been measured.

One additional evaluation attempt failed before scoring because an imported
local helper was unavailable in the build sandbox. The evaluator explicitly
reported that it did not count. Subsequent submissions were self-contained.

`python3 check.py` passed for the retained model, including array validation and
finite predictions on synthetic inputs. No real test records were accessed.
