import numpy as np

# Hand-set score for liver stiffness >= 8 kPa (VCTE) in U.S. adults.
# score = sum of per-feature piecewise-linear log-odds contributions (built from ReLU hinges,
# flat outside the outermost knots) + a few linear terms + bias.
# All numbers below are chosen from clinical knowledge, not fitted.

# (feature, [(knot, log-odds contribution), ...]) -- contributions are relative to a typical healthy value.
def _log_curve(c, ref, knots):
    return [(k, c * np.log(k / ref)) for k in knots]


CURVES = [
    # Liver injury / fibrosis markers (roughly log-linear effects)
    ("AST", _log_curve(1.1, 25.0, [12, 20, 30, 45, 80, 200])),
    ("ALT", _log_curve(0.35, 25.0, [8, 20, 40, 80, 200])),
    ("GGT", _log_curve(0.5, 25.0, [10, 25, 60, 150, 500])),
    # Low platelets: portal hypertension / advanced fibrosis
    ("platelets", [(100, 1.2), (150, 0.6), (200, 0.2), (250, 0.0), (400, -0.2)]),
    # Low albumin: impaired synthetic function
    ("albumin", [(3.0, 0.9), (3.5, 0.5), (4.0, 0.1), (4.3, 0.0), (5.0, -0.1)]),
    # Adiposity: steatosis/steatohepatitis and measurement effect of obesity on LSM
    ("BMI", [(20, 0.0), (25, 0.3), (30, 0.7), (35, 1.15), (45, 1.85), (60, 2.25)]),
    ("waist_circumference", [(75, 0.0), (140, 2.0)]),
    ("age", [(20, 0.0), (40, 0.3), (60, 0.8), (80, 1.1)]),
    # Glycaemia (on top of diagnosed diabetes)
    ("HbA1c", [(5.0, 0.0), (5.7, 0.1), (6.5, 0.4), (9.0, 0.9)]),
    ("serum_glucose", [(90, 0.0), (126, 0.2), (250, 0.6)]),
    # Cholestasis / bilirubin / globulins (advanced liver disease)
    ("total_bilirubin", [(0.3, -0.05), (0.6, 0.0), (1.2, 0.15), (3.0, 0.6)]),
    ("ALP", [(50, -0.1), (70, 0.0), (120, 0.3), (300, 0.8)]),
    ("globulin", [(2.8, 0.0), (3.5, 0.2), (4.5, 0.5)]),
    # Congestion / chronic illness
    ("RDW", [(13, 0.0), (15, 0.3), (18, 0.6)]),
    ("creatinine", [(0.9, 0.0), (1.5, 0.2), (3.0, 0.5)]),
    ("triglycerides", [(80, -0.1), (250, 0.15)]),
]

LINEAR = {
    "told_diabetes": 0.8,
    "told_borderline_diabetes": 0.35,
    "male": 0.25,
}
LINEAR_CENTERED = {
    "uric_acid": (0.05, 5.0),
}

BIAS = -4.3


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    pos = classes.index("lsm_8_or_more")

    W0 = np.zeros((2, D))
    b = np.zeros(2)
    rows_w1, rows_b1, w2 = [], [], []

    const = BIAS
    for name, pts in CURVES:
        ks = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        slopes = [(vs[i + 1] - vs[i]) / (ks[i + 1] - ks[i]) for i in range(len(ks) - 1)]
        const += vs[0]
        # coefficient on relu(x - k_i)
        coefs = [slopes[0]]
        for i in range(1, len(slopes)):
            coefs.append(slopes[i] - slopes[i - 1])
        coefs.append(-slopes[-1])
        for k, c in zip(ks, coefs):
            w = np.zeros(D)
            w[idx[name]] = 1.0
            rows_w1.append(w)
            rows_b1.append(-float(k))
            w2.append(c)

    for name, c in LINEAR.items():
        W0[pos, idx[name]] += c
    for name, (c, ref) in LINEAR_CENTERED.items():
        W0[pos, idx[name]] += c
        const -= c * ref
    b[pos] = const

    W1 = np.array(rows_w1)
    b1 = np.array(rows_b1)
    W2 = np.zeros((2, len(w2)))
    W2[pos] = np.array(w2)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
