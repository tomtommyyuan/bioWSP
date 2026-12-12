import numpy as np

# Hand-set linear model of the absolute bronchodilator FEV1 response (mL).
# Effects are in mL per +1 standardized unit, deliberately shrunk toward zero
# because the target is noisy and the loss is absolute error (conditional median).
EFFECTS = {
    "age_years": -10.0,             # older -> smaller absolute reversibility
    "sex_code": -10.0,              # female (higher code) -> ~20 mL less beyond lung size
    "height_cm": 5.0,               # body size beyond measured FVC
    "baseline_fev1_ml": 0.0,        # carried by FVC x ratio (avoid collinearity)
    "baseline_fvc_ml": 40.0,        # bigger lungs -> bigger absolute mL change
    "baseline_pef_ml_s": 0.0,
    "baseline_fef25_75_ml_s": -5.0, # worse small-airway flow -> more reversible
    "baseline_fev1_fvc": -30.0,     # more obstruction -> larger response
    "ever_100_cigarettes": 0.0,
    "current_smoker": 0.0,
    "wheeze_past_year": 8.0,        # ~+20 mL for wheeze yes (2.4 SD jump)
    "missing__ever_100_cigarettes": 0.0,
    "missing__current_smoker": 0.0,
}

# Standardized training medians from TASK.md (used to anchor the intercept).
MEDIANS = {
    "age_years": 0.16, "sex_code": -0.79, "height_cm": -0.05,
    "baseline_fev1_ml": -0.02, "baseline_fvc_ml": -0.02,
    "baseline_pef_ml_s": -0.03, "baseline_fef25_75_ml_s": -0.15,
    "baseline_fev1_fvc": 0.15, "ever_100_cigarettes": 0.73,
    "current_smoker": -0.72, "wheeze_past_year": -0.54,
}

TARGET_AT_MEDIAN = 140.0  # training median change is 143 mL


def build(features, classes):
    w = np.array([[EFFECTS.get(f, 0.0) for f in features]], dtype=float)
    offset = sum(EFFECTS.get(f, 0.0) * MEDIANS.get(f, 0.0) for f in features)
    b = np.array([TARGET_AT_MEDIAN - offset], dtype=float)
    return {"W0": w, "b": b}
