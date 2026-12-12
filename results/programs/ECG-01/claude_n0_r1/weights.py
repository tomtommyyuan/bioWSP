import numpy as np

# Hand-set heartbeat classifier.  Normal is the reference class (logit 0); each
# other class gets a score built from hinge ("relu") units on the rhythm- and
# shape-relative features:
#   c  = qrs_corr_local   (1 = same QRS shape as neighbours)
#   w  = qrs_width_ratio  (1 = same QRS width as neighbours)
#   p  = rr_prev_ratio    (<1 = premature)
#   n  = rr_next_ratio    (>1 = pause after the beat)

# (name, feature, sign, threshold):  unit = relu(sign * (x - threshold))
UNITS = [
    ("d",   "qrs_corr_local",  -1, 0.97),   # any departure from local QRS shape
    ("d2",  "qrs_corr_local",  -1, 0.75),   # shape clearly beyond a fusion beat
    ("wr",  "qrs_width_ratio", +1, 1.10),   # QRS wider than neighbours
    ("wr2", "qrs_width_ratio", +1, 1.60),   # QRS much wider than neighbours
    ("pe",  "rr_prev_ratio",   -1, 0.92),   # prematurity (for VEB / fusion)
    ("ps",  "rr_prev_ratio",   -1, 0.95),   # prematurity (for SVEB)
    ("nx",  "rr_next_ratio",   +1, 1.05),   # pause after the beat
    ("pc",  "p_corr_local",    -1, 0.80),   # P-wave window unlike neighbours
    ("wa",  "qrs_width_ms",    +1, 130.0),  # absolutely wide QRS (ms)
    ("ns",  "rr_next_ratio",   -1, 1.00),   # next interval also short (AF-like)
]

BIAS = {"normal": 0.0, "supraventricular_ectopic": -2.6,
        "ventricular_ectopic": -3.0, "fusion": -2.5}

# output weight of each unit for each class
OUT = {
    "supraventricular_ectopic": {"ps": 20.0, "nx": 4.0, "pc": 1.0, "d": -12.0,
                                 "wr": -6.0, "ns": -10.0},
    "ventricular_ectopic": {"d": 10.0, "d2": 10.0, "wr": 5.0, "pe": 8.0,
                            "nx": 3.0, "wa": 0.02},
    "fusion": {"d": 22.0, "d2": -25.0, "wr": 3.0, "wr2": -4.0, "pe": -15.0,
               "nx": -2.0},
}


def build(features, classes):
    fi = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    H = len(UNITS)
    W1 = np.zeros((H, len(features)))
    b1 = np.zeros(H)
    uidx = {}
    for h, (name, feat, sign, thr) in enumerate(UNITS):
        W1[h, fi[feat]] = sign
        b1[h] = -sign * thr
        uidx[name] = h
    W2 = np.zeros((len(classes), H))
    for cls, ws in OUT.items():
        for name, v in ws.items():
            W2[ci[cls], uidx[name]] = v
    W0 = np.zeros((len(classes), len(features)))
    b = np.array([BIAS[c] for c in classes], dtype=float)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
