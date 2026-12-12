"""Hand-set, bounded physiological adjustments to a 143 mL reference."""

import numpy as np


def build(features, classes):
    """Return fixed weights for predicting post-minus-pre FEV1 in mL.

    Inputs are already standardized. No reference equations in physical units
    are applied to them, and no parameters are estimated from observations.
    """
    idx = {name: position for position, name in enumerate(features)}
    n_features = len(features)

    # name, mL per standardized unit, reference median, lower cap, upper cap
    # All values below are chosen by hand. Reference medians are from TASK.md.
    terms = (
        ("baseline_fev1_fvc", -45.0, 0.15, -2.0, 1.5),
        ("baseline_fvc_ml", 35.0, -0.02, -2.0, 2.0),
        ("age_years", -20.0, 0.16, -1.8, 1.6),
        ("baseline_fef25_75_ml_s", -8.0, -0.15, -1.5, 2.0),
    )

    w0 = np.zeros((1, n_features), dtype=np.float64)
    bias = 143.0
    w1 = np.zeros((2 * len(terms), n_features), dtype=np.float64)
    b1 = np.zeros(2 * len(terms), dtype=np.float64)
    w2 = np.zeros((1, 2 * len(terms)), dtype=np.float64)

    for k, (name, slope, reference, lower, upper) in enumerate(terms):
        j = idx[name]
        w0[0, j] = slope
        bias -= slope * reference

        # clip(z, lower, upper) = z - relu(z-upper) + relu(lower-z).
        # This limits extrapolation while retaining an ordinary linear region.
        w1[2 * k, j] = 1.0
        b1[2 * k] = -upper
        w2[0, 2 * k] = -slope
        w1[2 * k + 1, j] = -1.0
        b1[2 * k + 1] = lower
        w2[0, 2 * k + 1] = slope

    # A 0 -> 1 change in wheeze is approximately 2.40 standardized units,
    # giving a deliberately modest 43.2 mL increase.
    w0[0, idx["wheeze_past_year"]] = 18.0
    bias -= 18.0 * -0.54

    # Other inputs intentionally have zero weight. FVC supplies lung-size
    # information, while the ratio supplies obstruction information. Further
    # strong effects for correlated spirometry/demographics would double-count
    # these signals. Smoking alone has an uncertain direction for reversibility;
    # neither it nor its imputation indicators changes this prediction.
    return {
        "W0": w0,
        "b": np.array([bias], dtype=np.float64),
        "W1": w1,
        "b1": b1,
        "W2": w2,
    }
