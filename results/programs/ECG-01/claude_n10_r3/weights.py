import numpy as np

# Hand-set beat classifier. Hidden ReLU units are "evidence" detectors built from
# clinical rules; the output layer adds them up into per-class scores (normal = 0).

# hidden units: (name, {feature: coef}, bias)  ->  relu(sum coef*x + bias)
UNITS = [
    ("prem",      {"rr_prev_ratio": -1.0}, 0.90),       # premature (shorter than local rhythm)
    ("prem2",     {"rr_prev_ratio": -1.0}, 0.80),        # clearly premature
    ("pause",     {"rr_next_ratio": 1.0}, -1.08),        # followed by a pause (compensatory)
    ("morph",     {"qrs_corr_local": -1.0}, 0.97),       # QRS shape differs from neighbours
    ("morph2",    {"qrs_corr_local": -1.0}, 0.85),       # clearly different
    ("morph3",    {"qrs_corr_local": -1.0}, 0.60),       # grossly different
    ("wide",      {"qrs_width_ratio": 1.0}, -1.12),      # wider than neighbours
    ("wide2",     {"qrs_width_ratio": 1.0}, -1.40),      # much wider
    ("p_bad",     {"p_corr_local": -1.0}, 0.70),         # P-wave window differs from neighbours
    ("p_good",    {"p_corr_local": 1.0}, -0.70),         # normal P wave preceding
    ("short_long", {"rr_next_ratio": 1.0, "rr_prev_ratio": -1.0}, -0.15),  # short-then-long pattern
    ("late",      {"rr_prev_ratio": 1.0}, -1.10),        # late beat
    ("next_short", {"rr_next_ratio": -1.0}, 0.90),       # an early beat follows (e.g. normal beat in bigeminy)
    ("abs_wide",  {"qrs_width_ms": 1.0 / 100.0}, -1.30), # absolutely wide QRS (>130 ms)
]

# output weights per class: {unit: weight}, bias
OUT = {
    "normal": ({}, 0.0),
    "supraventricular_ectopic": (
        {"prem": 15, "prem2": 10, "p_bad": 2, "short_long": 4,
         "morph": -30, "morph2": -20, "wide": -10, "abs_wide": -2},
        -1.0),
    "ventricular_ectopic": (
        {"morph": 6, "morph2": 12, "wide": 6, "wide2": 3, "prem": 1, "pause": 2,
         "abs_wide": 1, "late": -4, "next_short": -4},
        -2.0),
    "fusion": (
        {"morph": 15, "morph2": -20, "morph3": -10, "wide": 2, "p_good": 3,
         "prem2": -10, "pause": -5, "late": -5, "next_short": -3},
        -2.0),
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    H = len(UNITS)
    nF, nC = len(features), len(classes)
    W1 = np.zeros((H, nF))
    b1 = np.zeros(H)
    uidx = {}
    for h, (name, coefs, bias) in enumerate(UNITS):
        uidx[name] = h
        for f, c in coefs.items():
            W1[h, idx[f]] = c
        b1[h] = bias
    W2 = np.zeros((nC, H))
    b = np.zeros(nC)
    for cname, (ws, bias) in OUT.items():
        k = cidx[cname]
        for u, w in ws.items():
            W2[k, uidx[u]] = w
        b[k] = bias
    W0 = np.zeros((nC, nF))
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
