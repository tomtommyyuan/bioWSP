# Hand-written early-exercise VO2peak model

`weights.py` provides a deterministic NumPy `build(features, classes)` function.
All coefficients are hand-set constants. It reads no files, starts no processes,
uses no network, and performs no training or fitting.

The model starts at **46.5 mL/kg/min**, the supplied participant-weighted median.
Its adjustments per standardized input unit are:

| Feature | Adjustment (mL/kg/min) |
|---|---:|
| age_years | -3.4 |
| sex_code | 0.0 |
| weight_kg | -2.3 |
| height_cm | +1.2 |
| hr_mean | -2.8 |
| hr_sd | 0.0 |
| hr_start_30sec | -0.8 |
| hr_final_30sec | -2.4 |
| hr_slope_per_min | -0.4 |
| speed_mean_kmh | +3.8 |
| speed_final_kmh | +4.2 |
| speed_slope_kmh_per_min | +0.4 |

Higher treadmill workload at a given heart rate suggests greater aerobic
capacity; higher heart rate at the same workload suggests less remaining
cardiovascular reserve. Workload and heart-rate effects are distributed across
their correlated summaries. Slope effects are small because they also depend on
the protocol and early adaptation to exercise.

Age reduces predicted capacity, including the expected reduction in maximal
heart rate. Weight has a modest negative effect on capacity expressed per
kilogram, partly offset by height as a rough allowance for body frame. These are
physiological priors, not measured relationships in this database. Sex has no
effect because the code's meaning is unspecified; heart-rate standard deviation
has no effect because its relationship to fitness is ambiguous.

Two ReLU units clip the linear prediction to **15–85 mL/kg/min**, just outside
the supplied training target range. This limits extreme extrapolation while
preserving the linear prediction within those bounds. No unprovided raw-unit
means or standard deviations are assumed.

The expected benefit over a constant is capturing workload relative to heart
rate while keeping demographic adjustments modest. The model uses only the
twelve permitted early-window inputs. Its accuracy and participant-equal MAE
cannot be established without held-out observations; the chosen coefficients
are not calibrated to data.

Both validation commands passed: the supplied `python3 check.py` accepted all
array shapes and values, and `python3 run.py validate_model.py` passed the fixed
synthetic checks for physiological directions, clipping, feature-order
independence, and deterministic output. At an otherwise average profile, the
model predicts 46.50; increasing all three speed summaries by one standardized
unit yields 54.90, and increasing the four used heart-rate summaries by one unit
yields 40.10 mL/kg/min. These checks do not estimate predictive accuracy or fit
weights.
