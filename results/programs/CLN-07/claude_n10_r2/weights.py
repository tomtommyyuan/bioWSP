import numpy as np

# Hand-set model of hepatic steatosis (CAP >= 274 dB/m).
# Score = log-odds-like sum, inspired by the Fatty Liver Index (ln TG, BMI, ln GGT, waist)
# and the Hepatic Steatosis Index (ALT/AST ratio, BMI, diabetes, sex), plus glycaemia,
# uric acid and fat distribution.  Logs are approximated by piecewise-linear ReLU sums
# (clipped at the ends for robustness).  Everything is centred at the training medians.

# linear terms: name -> (coef per unit, centre)
LINEAR = {
    "waist_circumference": (0.065, 96.7),
    "BMI": (0.07, 27.85),
    "hip_circumference": (-0.025, 103.3),
    "age": (0.012, 45.0),
    "male": (0.35, 0.49),
    "told_diabetes": (0.55, 0.115),
    "told_borderline_diabetes": (0.3, 0.029),
    "uric_acid": (0.10, 5.2),
    "WBC": (0.03, 6.8),
    "cholesterol": (0.002, 178.0),
}

# log terms: name -> (coef per ln-unit, knots, centre)
LOGS = {
    "triglycerides": (0.85, [40, 60, 90, 135, 200, 300, 450], 105.0),
    "GGT": (0.40, [8, 13, 20, 32, 50, 80, 150], 19.0),
    "ALT": (0.75, [8, 12, 17, 25, 37, 55, 90], 17.0),
    "AST": (-0.55, [11, 15, 20, 27, 40, 70], 19.0),
}

# hinge terms on glycaemia: name -> list of (knot, slope change)
HINGES = {
    "HbA1c": [(5.2, 0.45), (8.0, -0.45)],          # rises 5.2 -> 8.0 then flat
    "serum_glucose": [(95.0, 0.006), (200.0, -0.006)],
}

PRIOR = -1.0# median participant is below the cut-off (prevalence ~40%)


def _pwlog(knots):
    """Return list of (knot, slope-change) and value at first knot for clipped piecewise ln."""
    k = np.array(knots, dtype=float)
    s = np.diff(np.log(k)) / np.diff(k)
    terms = []
    prev = 0.0
    for i in range(len(s)):
        terms.append((k[i], s[i] - prev))
        prev = s[i]
    terms.append((k[-1], -prev))
    return terms, np.log(k[0])


def _eval_hinges(terms, base, v):
    return base + sum(c * max(v - kn, 0.0) for kn, c in terms)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    W0 = np.zeros((2, D))
    b = np.zeros(2)
    units = []  # (feature index, knot, output weight)
    bias = PRIOR

    for name, (c, centre) in LINEAR.items():
        W0[1, idx[name]] += c
        bias -= c * centre

    for name, (c, knots, centre) in LOGS.items():
        terms, base = _pwlog(knots)
        for kn, sc in terms:
            units.append((idx[name], kn, c * sc))
        bias -= c * (_eval_hinges(terms, base, centre) - base)

    for name, terms in HINGES.items():
        for kn, sc in terms:
            units.append((idx[name], kn, sc))

    H = len(units)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (fi, kn, w) in enumerate(units):
        W1[h, fi] = 1.0
        b1[h] = -kn
        W2[1, h] = w
    b[1] = bias
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
