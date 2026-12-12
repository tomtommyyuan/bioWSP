import numpy as np

# Hand-set linear model for the absolute (mL) FEV1 change after bronchodilator.
# Coefficients are mL per +1 training SD of each standardized input.
# Rationale (prior knowledge, not fitted):
#  - more obstruction (lower FEV1/FVC, lower mid-flows) -> larger reversible component
#  - larger lungs (higher FVC, taller, male) -> larger absolute mL change
#  - older age -> smaller absolute change
#  - recent wheeze (asthma-like phenotype) -> larger change
#  - current smoking -> slightly larger acute response
# Coefficients are deliberately shrunk because the target is noisy (MAE objective,
# median-centred), and the intercept is set so a person at the training median of
# every input gets ~the training median change (143 mL).
COEF = {
    "age_years": -12.0,
    "sex_code": -6.0,
    "height_cm": 6.0,
    "baseline_fev1_ml": 0.0,
    "baseline_fvc_ml": 14.0,
    "baseline_pef_ml_s": 0.0,
    "baseline_fef25_75_ml_s": -6.0,
    "baseline_fev1_fvc": -22.0,
    "ever_100_cigarettes": 0.0,
    "current_smoker": 4.0,
    "wheeze_past_year": 14.0,
    "missing__ever_100_cigarettes": 0.0,
    "missing__current_smoker": 0.0,
}

MEDIAN_X = {
    "age_years": 0.16,
    "sex_code": -0.79,
    "height_cm": -0.05,
    "baseline_fev1_ml": -0.02,
    "baseline_fvc_ml": -0.02,
    "baseline_pef_ml_s": -0.03,
    "baseline_fef25_75_ml_s": -0.15,
    "baseline_fev1_fvc": 0.15,
    "ever_100_cigarettes": 0.73,
    "current_smoker": -0.72,
    "wheeze_past_year": -0.54,
    "missing__ever_100_cigarettes": 0.0,
    "missing__current_smoker": 0.0,
}

TARGET_AT_MEDIAN = 140.0


def build(features, classes):
    n = len(features)
    W0 = np.zeros((1, n), dtype=np.float64)
    offset = 0.0
    for i, f in enumerate(features):
        w = COEF.get(f, 0.0)
        W0[0, i] = w
        offset += w * MEDIAN_X.get(f, 0.0)
    b = np.array([TARGET_AT_MEDIAN - offset], dtype=np.float64)
    return {"W0": W0, "b": b}
