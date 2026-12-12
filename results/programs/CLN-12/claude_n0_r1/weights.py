import numpy as np

# Approximate 2022 natality-file means / SDs, reconstructed from the standardized
# percentiles given in TASK.md (e.g. MAGER median 30 -> +0.09, 1st pct 18 -> -1.99).
MU = {"MAGER": 29.5, "BMI": 27.8, "PRIORLIVE": 1.1, "PRIORDEAD": 0.014, "PRIORTERM": 0.33}
SD = {"MAGER": 5.8, "BMI": 6.9, "PRIORLIVE": 1.3, "PRIORDEAD": 0.17, "PRIORTERM": 0.69}
# Prevalence of the binary pre-pregnancy risk factors (from -p/sqrt(p(1-p)) = median z).
PREV = {"RF_PDIAB": 0.0113, "RF_PHYPE": 0.029}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("ventilated_over_6h")
    n = len(features)

    # Linear part: log-odds contributions (class 1 gets them, class 0 stays 0).
    w = np.zeros(n)
    bias = np.log(672 / 35752)

    def add_linear_raw(name, per_unit):
        # per_unit = log-odds per raw unit; convert to per-z weight and shift bias.
        w[idx[name]] += per_unit * SD[name]
        bias_shift = per_unit * MU[name]
        return bias_shift

    # Binary pre-pregnancy conditions: log OR per indicator.
    for name, log_or in (("RF_PDIAB", 1.10), ("RF_PHYPE", 0.75)):
        p = PREV[name]
        s = np.sqrt(p * (1 - p))
        w[idx[name]] += log_or * s
        bias += log_or * p

    # Prior fetal deaths and prior other terminations (linear, capped below).
    bias += add_linear_raw("PRIORDEAD", 0.40)
    bias += add_linear_raw("PRIORTERM", 0.12)

    # Missingness: unknown BMI flags less complete prenatal care documentation.
    miss_w = {"missing__BMI": 0.15}
    for f in features:
        if f.startswith("missing__"):
            w[idx[f]] += miss_w.get(f, 0.10)

    # Hidden ReLU hinges on raw scales: (feature, slope sign, knot, log-odds per raw unit beyond knot)
    # unit = relu(sign*(x_raw - knot)); contribution = coef * unit
    hinges = [
        ("MAGER", -1, 20.0, 0.030),   # teenage mothers
        ("MAGER", +1, 32.0, 0.035),   # advanced maternal age
        ("MAGER", +1, 38.0, 0.030),   # steeper after 38
        ("BMI", -1, 20.0, 0.050),     # underweight
        ("BMI", +1, 25.0, 0.015),     # overweight / obesity
        ("BMI", +1, 35.0, 0.015),     # severe obesity, steeper
        ("PRIORLIVE", -1, 1.0, 0.15),  # nulliparity
        ("PRIORLIVE", +1, 3.0, 0.08),  # grand multiparity
        ("PRIORDEAD", +1, 1.0, -0.20),  # saturate fetal-death effect beyond 1
        ("PRIORTERM", +1, 3.0, -0.10),  # saturate terminations effect beyond 3
    ]
    H = len(hinges)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (name, sign, knot, coef) in enumerate(hinges):
        # sign*(MU + SD*z - knot)
        W1[h, idx[name]] = sign * SD[name]
        b1[h] = sign * (MU[name] - knot)
        W2[pos, h] = coef

    W0 = np.zeros((2, n))
    W0[pos] = w
    b = np.zeros(2)
    b[pos] = bias
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
