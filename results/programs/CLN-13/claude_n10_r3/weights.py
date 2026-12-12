import numpy as np

# Hand-set linear model of the absolute bronchodilator FEV1 response (mL).
# Population: NHANES adults who received post-bronchodilator spirometry
# (largely people with a low baseline FEV1/FVC).  Coefficients are per one
# training standard deviation of each standardized input.
COEFS = {
    "age_years": -12.0,               # older -> smaller absolute response
    "sex_code": -8.0,                 # women -> slightly smaller mL response
    "height_cm": 0.0,                 # size enters through FVC
    "baseline_fev1_ml": 0.0,
    "baseline_fvc_ml": 30.0,          # larger vital capacity -> more room to gain in mL
    "baseline_pef_ml_s": 0.0,
    "baseline_fef25_75_ml_s": -5.0,   # low small-airway flow -> more reversible
    "baseline_fev1_fvc": -22.0,       # more obstruction -> larger response
    "ever_100_cigarettes": 0.0,
    "current_smoker": 4.0,
    "wheeze_past_year": 15.0,         # asthma-like symptoms -> more reversibility
    "missing__ever_100_cigarettes": 0.0,
    "missing__current_smoker": 0.0,
}
INTERCEPT = 140.0  # a little under the 143 mL median: MAE rewards conditional medians


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    W0 = np.zeros((1, len(features)), dtype=float)
    for f, v in COEFS.items():
        W0[0, idx[f]] = v
    return {"W0": W0, "b": np.array([INTERCEPT])}
