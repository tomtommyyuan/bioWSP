import numpy as np

# Hand-set linear model of the bronchodilator FEV1 change (mL).
# Coefficients are mL per training standard deviation of each standardized input
# (or per unit for the 0/1 missingness flags). They encode prior physiology:
#  - absolute (mL) reversibility scales with lung size -> FVC (+), male (+)
#  - more obstruction (lower FEV1/FVC, lower mid-flows) -> larger response
#  - recent wheeze (asthma-like phenotype) -> larger response
#  - current smoking -> slightly larger acute response; older age -> smaller
# The intercept is set so the training-median person gets ~ the training median
# change (143 mL), since the goal is mean absolute error.

TARGET_AT_MEDIAN = 143.0
SCALE = 1.0  # global multiplier on COEF (1.6 was tried on dev and gave worse MAE)

COEF = {
    "age_years": -18.0,
    "sex_code": -8.0,            # larger = female; men respond more in mL
    "height_cm": 5.0,
    "baseline_fev1_ml": 0.0,
    "baseline_fvc_ml": 45.0,
    "baseline_pef_ml_s": 0.0,
    "baseline_fef25_75_ml_s": -5.0,
    "baseline_fev1_fvc": -12.0,
    "ever_100_cigarettes": 0.0,
    "current_smoker": 5.0,
    "wheeze_past_year": 22.0,
    "missing__ever_100_cigarettes": 0.0,
    "missing__current_smoker": 0.0,
}

MEDIAN = {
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


def build(features, classes):
    W0 = np.zeros((1, len(features)), dtype=float)
    offset = 0.0
    for i, f in enumerate(features):
        c = SCALE * COEF.get(f, 0.0)
        W0[0, i] = c
        offset += c * MEDIAN.get(f, 0.0)
    b = np.array([TARGET_AT_MEDIAN - offset], dtype=float)
    return {"W0": W0, "b": b}
