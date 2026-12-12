import numpy as np

# Hand-set additive log-odds model for liver stiffness >= 8 kPa.
# Each continuous predictor contributes a piecewise-linear curve (built from ReLU
# hinges in the hidden layer, constant outside the outer knots so outliers are
# capped). Simple predictors enter linearly through W0.

# (feature, knots, contribution in logits at each knot)
def _log_curve(c, ref, knots):
    return [c * np.log(k / ref) for k in knots]


CURVES = [
    # AST: the strongest lab signal of liver injury / fibrosis (log scale)
    ("AST", [12, 18, 25, 35, 50, 80, 150, 300],
     _log_curve(1.5, 22.0, [12, 18, 25, 35, 50, 80, 150, 300])),
    # ALT: steatohepatitis activity, weaker than AST once AST is known
    ("ALT", [10, 20, 40, 90, 250],
     _log_curve(0.35, 22.0, [10, 20, 40, 90, 250])),
    # GGT: cholestasis / NAFLD / alcohol, strong marker of stiff liver
    ("GGT", [10, 25, 45, 90, 200, 600],
     _log_curve(0.6, 25.0, [10, 25, 45, 90, 200, 600])),
    # Platelets: low count = portal hypertension / advanced fibrosis
    ("platelets", [50, 100, 150, 200, 250, 350],
     [2.0, 1.2, 0.6, 0.2, 0.0, -0.15]),
    # Albumin: low synthetic function
    ("albumin", [2.5, 3.5, 4.0, 4.5, 5.0],
     [2.0, 0.9, 0.3, -0.05, -0.15]),
    # Total bilirubin
    ("total_bilirubin", [0.2, 1.0, 1.5, 3.0, 6.0],
     [0.0, 0.0, 0.25, 0.7, 1.0]),
    # ALP
    ("ALP", [35, 70, 120, 200, 400],
     _log_curve(0.5, 70.0, [35, 70, 120, 200, 400])),
    # Central obesity: biggest driver of high LSM in the general population
    ("waist_circumference", [70, 85, 100, 115, 130, 150],
     [-1.2, -0.55, 0.25, 1.05, 1.8, 2.6]),
    ("BMI", [20, 30, 40, 50, 60],
     [-0.2, 0.1, 0.6, 1.1, 1.4]),
    # Glycaemia
    ("HbA1c", [4.5, 5.5, 6.5, 8.0, 10.0],
     [-0.2, 0.0, 0.35, 0.7, 0.9]),
    # Triglycerides (metabolic syndrome)
    ("triglycerides", [50, 120, 300, 700],
     [-0.12, 0.0, 0.15, 0.25]),
    # RDW (chronic liver disease, heart failure / congestion)
    ("RDW", [12, 13.5, 16, 20],
     [-0.05, 0.0, 0.25, 0.45]),
]

LINEAR = {
    "age": 0.015,
    "male": 0.3,
    "told_diabetes": 0.6,
    "told_borderline_diabetes": 0.25,
    "globulin": 0.15,
    "uric_acid": 0.04,
}

# Typical healthy adult values used to centre the bias.
CENTRE = {"age": 50, "globulin": 2.8, "uric_acid": 5.0}
BIAS = -3.2


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    units = []  # (feature index, knot, slope change)
    const = 0.0
    for name, knots, vals in CURVES:
        k = np.asarray(knots, float)
        v = np.asarray(vals, float)
        s = np.diff(v) / np.diff(k)
        # g(x) = v0 + sum_i (s_i - s_{i-1}) relu(x - k_i) - s_{n-1} relu(x - k_n)
        prev = 0.0
        for i in range(len(s)):
            units.append((idx[name], k[i], s[i] - prev))
            prev = s[i]
        units.append((idx[name], k[-1], -prev))
        const += v[0]
    H = len(units)
    assert H <= 64, H
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (j, knot, slope) in enumerate(units):
        W1[h, j] = 1.0
        b1[h] = -knot
        W2[1, h] = slope
    W0 = np.zeros((2, D))
    b = np.zeros(2)
    lin_const = 0.0
    for name, w in LINEAR.items():
        W0[1, idx[name]] = w
        lin_const -= w * CENTRE.get(name, 0.0)
    b[1] = BIAS + const + lin_const
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
