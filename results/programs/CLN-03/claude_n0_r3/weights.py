"""Hand-written in-hospital mortality score (PhysioNet/CinC 2012), no training.

score = logit-scale risk = sum of per-variable contributions.
 * Bounded variables (age, GCS, ICU type, mechanical ventilation, missingness flags) enter linearly via W0.
 * Continuous labs / vitals enter as clamped piecewise-linear curves built from ReLU hinges in the hidden
   layer: f(x) = y0 + sum_k d_k * relu(x - t_k), flat outside the outermost knots, so outliers cannot
   produce unbounded contributions, and the "never recorded" default value always lands in the zero region.
"""
import numpy as np

# ---------------------------------------------------------------------------------------------------------
# Piecewise-linear risk curves: feature -> list of (value, logit contribution), sorted by value.
# Contribution is held constant beyond the first and last knot.
# ---------------------------------------------------------------------------------------------------------
CURVES = [
    # renal / metabolic
    ("BUN_last",        [(18, 0.0), (40, 0.55), (100, 1.0)]),
    ("Creatinine_max",  [(1.5, 0.0), (4.0, 0.25)]),
    ("Urine_max",       [(50, 0.8), (150, 0.25), (300, 0.0)]),
    ("Urine_last",      [(0, 0.3), (30, 0.0)]),
    ("Lactate_last",    [(1.5, 0.0), (4.0, 0.7), (10.0, 1.4)]),
    ("Lactate_max",     [(2.0, 0.0), (8.0, 0.3)]),
    ("HCO3_last",       [(12, 0.7), (18, 0.35), (22, 0.0)]),
    # values below ~6.7 are physiologically implausible (charting errors) -> no credit
    ("pH_min",          [(6.6, 0.0), (6.8, 0.7), (7.05, 0.7), (7.25, 0.25), (7.33, 0.0)]),
    ("Na_last",         [(124, 0.3), (133, 0.0), (145, 0.0), (155, 0.7)]),
    # haematology / liver / nutrition
    ("WBC_last",        [(1.0, 0.6), (4.0, 0.0), (12.0, 0.0), (30.0, 0.6)]),
    ("Platelets_min",   [(20, 0.7), (100, 0.25), (150, 0.0)]),
    ("Bilirubin_max",   [(1.2, 0.0), (4.0, 0.45), (15.0, 0.85)]),
    ("AST_max",         [(40, 0.0), (600, 0.35)]),
    ("Albumin_min",     [(1.8, 0.7), (3.4, 0.0)]),
    # haemodynamics
    ("HR_last",         [(85, 0.0), (130, 0.6)]),
    ("SysABP_last",     [(75, 0.6), (100, 0.0)]),
    ("NISysABP_last",   [(75, 0.6), (100, 0.0)]),
    # temperatures below ~25 C are almost always charting / probe errors -> no credit
    ("Temp_min",        [(25.0, 0.0), (27.0, 0.6), (33.5, 0.6), (36.0, 0.0)]),
    # respiratory
    ("FiO2_last",       [(0.4, 0.0), (0.8, 0.5)]),
    ("PaO2_min",        [(45, 0.4), (70, 0.0)]),
    ("RespRate_last",   [(22, 0.0), (35, 0.45)]),
]

# Linear terms (logit per unit), with the reference value the term is centred on.
LINEAR = [
    ("Age",            0.030, 65.0),
    ("GCS_last",      -0.130, 15.0),
    ("GCS_min",       -0.030, 15.0),
    ("MechVent_max",   0.40,  0.0),   # 1 if ventilated at any time in 48 h, 0 if never recorded
    ("ICUType_CCU",   -0.20,  0.0),
    ("ICUType_CSRU",  -1.10,  0.0),
    ("ICUType_MICU",   0.20,  0.0),
    ("ICUType_SICU",   0.00,  0.0),
    # measurement intensity: a lactate / arterial line / albumin being drawn marks a sicker patient,
    # never being measured marks a less acute one (small effects)
    ("Lactate_missing", -0.15, 0.0),
    ("Albumin_missing", -0.10, 0.0),
    ("Bilirubin_missing", -0.05, 0.0),
]

INTERCEPT = -2.3


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    k_pos = classes.index("in_hospital_death")

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    bias = INTERCEPT

    for name, w, ref in LINEAR:
        W0[k_pos, idx[name]] += w
        bias -= w * ref

    rows, b1, w2 = [], [], []
    for name, knots in CURVES:
        xs = [float(k[0]) for k in knots]
        ys = [float(k[1]) for k in knots]
        bias += ys[0]
        slopes = [(ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1)]
        prev = 0.0
        for i, t in enumerate(xs):
            s = slopes[i] if i < len(slopes) else 0.0
            d = s - prev
            prev = s
            if d == 0.0:
                continue
            r = np.zeros(n)
            r[idx[name]] = 1.0
            rows.append(r)
            b1.append(-t)
            w2.append(d)

    H = len(rows)
    W1 = np.array(rows)
    W2 = np.zeros((2, H))
    W2[k_pos] = np.array(w2)
    b[k_pos] = bias

    return {"W0": W0, "b": b, "W1": W1, "b1": np.array(b1), "W2": W2}
