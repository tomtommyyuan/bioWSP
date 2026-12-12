"""Hand-set model for CAP >= 274 dB/m (hepatic steatosis) from routine labs and body measures.

Structure: a Fatty-Liver-Index-like logistic score (ln TG, BMI, ln GGT, waist), extended with
ALT/AST (as in the Hepatic Steatosis Index), glycaemia (HbA1c, diabetes), sex, age, hip
circumference and uric acid. Log transforms and clipping are built from ReLU hinge units
in the hidden layer; everything else is linear. No weight is fitted to data.
"""
import numpy as np


# Median values from TASK.md (used only to place the intercept).
MEDIANS = {
    "age": 45, "male": 0.5, "ALT": 17, "AST": 19, "GGT": 19, "triglycerides": 105,
    "BMI": 27.85, "waist_circumference": 96.7, "hip_circumference": 103.3, "HbA1c": 5.5,
    "serum_glucose": 92, "uric_acid": 5.2, "WBC": 6.8,
}


def _log_hinges(knots):
    """Hinge slopes a_k so that sum_k a_k*relu(x-t_k) = ln(clip(x, t0, tn)) - ln(t0)."""
    t = np.asarray(knots, float)
    s = np.diff(np.log(t)) / np.diff(t)          # segment slopes
    a = np.empty(len(t))
    a[0] = s[0]
    a[1:-1] = np.diff(s)
    a[-1] = -s[-1]
    return t, a


def _lin_hinges(lo, hi):
    """relu(x-lo) - relu(x-hi) = clip(x, lo, hi) - lo."""
    return np.array([lo, hi], float), np.array([1.0, -1.0])


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("cap_274_or_more")
    neg = 1 - pos

    # ---- hidden units: (feature, knots, hinge slopes, coefficient on the transformed value)
    units = []

    def add(feat, knots_slopes, coef):
        t, a = knots_slopes
        for tk, ak in zip(t, a):
            units.append((feat, tk, coef * ak))

    geo = lambda lo, hi, k: np.geomspace(lo, hi, k)
    # log-transformed liver / lipid markers (clipped at plausible extremes)
    add("triglycerides", _log_hinges(geo(35, 600, 8)), 0.95)    # FLI: 0.953 ln TG
    add("GGT", _log_hinges(geo(8, 250, 7)), 0.50)               # FLI 0.718, shared with ALT here
    add("ALT", _log_hinges(geo(8, 200, 7)), 0.75)               # ALT/AST ratio (HSI)
    add("AST", _log_hinges(geo(10, 200, 7)), -0.60)
    # clipped linear terms
    add("HbA1c", _lin_hinges(4.8, 8.5), 0.35)
    add("serum_glucose", _lin_hinges(75, 200), 0.004)
    add("age", _lin_hinges(12, 55), 0.018)                      # rises through adulthood, then plateaus
    add("uric_acid", _lin_hinges(2.5, 9.5), 0.10)
    add("WBC", _lin_hinges(3.0, 12.0), 0.03)

    H = len(units)
    assert H <= 64, H
    W1 = np.zeros((H, n)); b1 = np.zeros(H); W2 = np.zeros((2, H))
    for h, (feat, tk, w) in enumerate(units):
        W1[h, idx[feat]] = 1.0
        b1[h] = -tk
        W2[pos, h] = w

    # ---- linear terms
    W0 = np.zeros((2, n)); b = np.zeros(2)
    lin = {
        "BMI": 0.12,                     # FLI: 0.139
        "waist_circumference": 0.050,    # FLI: 0.053
        "hip_circumference": -0.015,     # at fixed waist, larger hips = less visceral fat
        "male": 0.30,
        "told_diabetes": 0.45,
        "told_borderline_diabetes": 0.30,
    }
    for f, w in lin.items():
        W0[pos, idx[f]] = w

    # ---- intercept: logit about -0.75 for a person at the training medians
    # (right-skewed risk factors put the median person below the mean risk; prevalence ~40%)
    xm = np.zeros(n)
    for f, v in MEDIANS.items():
        xm[idx[f]] = v
    hm = np.maximum(W1 @ xm + b1, 0)
    lm = (W0 @ xm + W2 @ hm)
    b[pos] = -0.75 - (lm[pos] - lm[neg])

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
