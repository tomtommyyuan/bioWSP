import numpy as np

# Hand-set linear model of the absolute bronchodilator response (post - pre FEV1, mL).
# Inputs are training-standardized z-scores (binary items too), so coefficients are mL per SD.
#
# Prior knowledge used (NHANES 2007-2012 gave the bronchodilator mainly to people whose
# pre-test FEV1/FVC was low, so this is an obstruction-enriched sample):
#  * absolute response (mL) grows with lung size: larger FVC -> more volume to recruit;
#    men and taller people respond more in mL; it falls with age.
#  * at a given size, more obstruction (lower FEV1/FVC, lower FEF25-75) -> larger response.
#  * recent wheeze (asthma-like, reversible disease) -> larger response; current smoking
#    a little larger (acute bronchomotor tone).
#  * the target is right-skewed and noisy; for MAE the coefficients are kept modest and the
#    intercept is anchored so that a median-profile person gets about the training median.

COEF = {
    "age_years": -12.0,
    "sex_code": -12.0,          # larger = female -> smaller mL response
    "height_cm": 6.0,
    "baseline_fev1_ml": 0.0,
    "baseline_fvc_ml": 22.0,
    "baseline_pef_ml_s": 0.0,
    "baseline_fef25_75_ml_s": -8.0,
    "baseline_fev1_fvc": -18.0,  # more obstruction -> more reversibility
    "ever_100_cigarettes": 0.0,
    "current_smoker": 4.0,
    "wheeze_past_year": 12.0,
    "missing__ever_100_cigarettes": 0.0,
    "missing__current_smoker": 0.0,
}

# standardized training medians (TASK.md) used to anchor the intercept
MEDIAN = {
    "age_years": 0.16, "sex_code": -0.79, "height_cm": -0.05,
    "baseline_fev1_ml": -0.02, "baseline_fvc_ml": -0.02, "baseline_pef_ml_s": -0.03,
    "baseline_fef25_75_ml_s": -0.15, "baseline_fev1_fvc": 0.15,
    "ever_100_cigarettes": 0.73, "current_smoker": -0.72, "wheeze_past_year": -0.54,
    "missing__ever_100_cigarettes": 0.0, "missing__current_smoker": 0.0,
}

TARGET_AT_MEDIAN = 140.0


def build(features, classes):
    W0 = np.zeros((1, len(features)))
    anchor = 0.0
    for i, f in enumerate(features):
        c = COEF.get(f, 0.0)
        W0[0, i] = c
        anchor += c * MEDIAN.get(f, 0.0)
    b = np.array([TARGET_AT_MEDIAN - anchor])
    return {"W0": W0, "b": b}
