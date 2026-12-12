import numpy as np


def build(features, classes):
    """Return fixed, hand-written weights for scalar peak VO2 prediction.

    Inputs are standardized; the output is in mL/kg/min. Age and body-size
    effects form a conservative prior. Higher early speed relative to heart
    rate adds a small adjustment, limited to +/-2.25 mL/kg/min because the
    first four minutes need not represent a physiological steady state.
    No data access, estimation, or randomness is used here.
    """
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    direct = np.zeros(n, dtype=np.float64)
    # Hand-set demographic effects, not raw-unit regression coefficients.
    direct[idx['age_years']] = -3.0
    direct[idx['sex_code']] = -3.5
    direct[idx['weight_kg']] = -3.5
    direct[idx['height_cm']] = 2.0
    contrast = np.zeros(n, dtype=np.float64)
    # Average related measurements instead of giving each a full effect.
    contrast[idx['speed_mean_kmh']] = 0.5
    contrast[idx['speed_final_kmh']] = 0.5
    contrast[idx['hr_mean']] = -0.5
    contrast[idx['hr_final_30sec']] = -0.5
    direct += 1.5 * contrast
    # clip(z, low, high) = z + relu(low-z) - relu(z-high).
    return {
        'W0': direct.reshape(1, n),
        'b': np.array([46.5], dtype=np.float64),
        'W1': np.array([-contrast, contrast]),
        'b1': np.array([-1.5, -1.5], dtype=np.float64),
        'W2': np.array([[1.5, -1.5]], dtype=np.float64),
    }
