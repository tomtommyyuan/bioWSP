# Final model

`weights.py` contains a deterministic NumPy model with a linear branch and six
ReLU units. Every coefficient and threshold was specified by hand. `build()`
only constructs arrays from constants and feature names; it performs no file
access, network access, process execution, training, or fitting.

The model predicts peak VO2 in mL/kg/min. With all inputs standardized as in
the task, define:

- `a = age_years`, `s = sex_code`.
- `q = weight_kg - (2/3.5)*height_cm`, a relative-mass index, not physical BMI.
- `h = (2*hr_mean + hr_final_30sec)/3`.
- `v = speed_mean_kmh`.

The exact prediction is:

```text
46.5 - 4.5*max(a, -1) - 3*s - 3.5*max(q, -1)
     - 1.5*clip(h, -1.5, 1.5) + clip(v, -1.5, 1.5)
```

The intercept is the supplied training participant-weighted median. Age and
mass relative to stature reduce expected aerobic capacity per kilogram.
Benefits from youth and low relative mass plateau to avoid extrapolating
indefinitely. Higher heart rate during early exercise indicates less remaining
cardiovascular reserve; higher workload suggests greater capacity. These early
signals receive small, bounded effects because protocol selection and initial
heart-rate transients make them imperfect proxies for fitness. The negative
sex coefficient assumes the higher code denotes female sex; the task does not
explicitly provide the coding convention. No raw-unit normalization parameters
were available, so these are qualitative physiological rules rather than a
calibrated physiological equation.

The remaining features receive zero weight. The final arrays reproduce
candidate 8 below, selected for the lowest participant-equal dev MAE.

# Dev results

All ten permitted evaluations were used, each on 159 tests from 141
participants. MAEs are in mL/kg/min; R2 is reported as printed by the evaluator.

| Call | Hand-written candidate | Participant-equal MAE | Unweighted MAE | R2 |
|---|---|---:|---:|---:|
| 1 | Initial workload/heart-rate model | 6.986 | 7.016 | -0.0389 |
| 2 | Conservative coefficients | 6.470 | 6.537 | 0.1217 |
| 3 | Constant 46.5 comparator | 7.266 | 7.309 | -0.0055 |
| 4 | Stronger demographics, modest early signals | 6.248 | 6.326 | 0.1933 |
| 5 | Demographics only | 6.233 | 6.377 | 0.1947 |
| 6 | Demographics and heart rate | 6.206 | 6.380 | 0.1600 |
| 7 | Larger demographic effects, weak early signals | 6.108 | 6.298 | 0.2050 |
| **8** | **Plateaus and bounded early signals; final model** | **6.082** | **6.277** | **0.2015** |
| 9 | Stronger age/mass effects, intercept 47.5 | 6.259 | 6.435 | 0.1947 |
| 10 | Greater emphasis on final heart rate and speed | 6.138 | 6.333 | 0.1828 |

The selected model improves dev participant-equal MAE by 1.184 mL/kg/min
(16.3%) relative to the constant comparator. This is a dev comparison used for
selection; hidden-test performance has not been measured. Exact candidate
coefficients and nonlinear rules are recorded in `dev_notes.md`.

# Verification

Run `python3 check.py` for the prescribed sandbox and shape checks.
`python3 run.py verify_model.py` checks determinism, the ReLU encoding against
the stated formula on 257 synthetic inputs, and invariance to feature-list
reordering. These checks use no real data and perform no optimization.
Both checks passed on the final model. The final checker reported `W0 (1, 12)`
and a hidden layer of size 6; the final file checksum prefix was `e71f00284cae`.
