import numpy as np

# Hand-set rule model.  Each piece of evidence is a "clipped ramp" of one input (or of a fixed linear
# combination of inputs) that goes from 0 at value `a` to 1 at value `c` (a > c gives a decreasing ramp),
# built from two ReLU units:  ramp = relu(s*(x-a)) - relu(s*(x-a) - 1),  s = 1/(c-a).
# The class logits are additive evidence scores; `normal` is the reference (logit 0).

# name: (input combination {feature: coef}, a, c)
RAMPS = {
    # timing
    "prem":     ({"rr_prev_ratio": 1.0}, 0.88, 0.72),   # premature beat
    "sprem":    ({"rr_prev_ratio": 1.0}, 0.75, 0.60),   # strongly premature
    "mprem":    ({"rr_prev_ratio": 1.0}, 1.00, 0.90),   # slightly early (fusion timing)
    "late":     ({"rr_prev_ratio": 1.0}, 1.05, 1.25),   # beat after a pause
    "pause":    ({"rr_next_ratio": 1.0}, 1.05, 1.25),   # followed by a (compensatory) pause
    "diffrr":   ({"rr_next_ratio": 1.0, "rr_prev_ratio": -1.0}, 0.15, 0.45),  # short-long pattern
    # QRS morphology relative to the patient's own beats
    "d1":       ({"qrs_corr_local": 1.0}, 0.98, 0.90),  # mild shape deviation
    "d2":       ({"qrs_corr_local": 1.0}, 0.90, 0.60),  # strong shape deviation
    "d3":       ({"qrs_corr_local": 1.0}, 0.75, 0.50),  # very different shape (not fusion)
    "wfus":     ({"qrs_width_ratio": 1.0}, 1.05, 1.25), # slightly wider than neighbours
    "wide":     ({"qrs_width_ratio": 1.0}, 1.15, 1.50), # much wider than neighbours
    "narrow":   ({"qrs_width_ratio": 1.0}, 0.90, 0.70), # narrower than neighbours
    # absolute QRS width
    "absw":     ({"qrs_width_ms": 1.0}, 100.0, 140.0),
    "halfw":    ({"r_halfwidth_ms": 1.0}, 35.0, 60.0),
    # atrial activity relative to neighbours
    "pabn":     ({"p_corr_local": 1.0}, 0.75, 0.30),
}

# class: (bias, {ramp: weight})
SCORES = {
    "normal": (0.0, {}),
    "supraventricular_ectopic": (-2.6, {
        "prem": 1.8, "sprem": 0.8, "diffrr": 1.0, "pabn": 0.8, "pause": 0.3,
        "d1": -0.8, "d2": -3.0, "wide": -2.0, "absw": -0.3,
    }),
    "ventricular_ectopic": (-3.0, {
        "d2": 3.0, "d1": 1.0, "wide": 2.0, "absw": 1.0, "halfw": 0.8,
        "prem": 0.6, "pause": 0.6, "late": -0.6, "narrow": -0.5,
    }),
    "fusion": (-2.8, {
        "d1": 2.2, "d3": -1.5, "wfus": 0.8, "wide": -1.2, "mprem": 0.4,
        "sprem": -1.0, "late": -0.8, "halfw": 0.3,
    }),
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    names = list(RAMPS)
    H = 2 * len(names)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    for k, name in enumerate(names):
        comb, a, c = RAMPS[name]
        s = 1.0 / (c - a)
        for f, coef in comb.items():
            W1[2 * k, idx[f]] = s * coef
            W1[2 * k + 1, idx[f]] = s * coef
        b1[2 * k] = -s * a
        b1[2 * k + 1] = -s * a - 1.0
    W0 = np.zeros((len(classes), nf))
    b = np.zeros(len(classes))
    W2 = np.zeros((len(classes), H))
    for ci, cname in enumerate(classes):
        bias, ws = SCORES[cname]
        b[ci] = bias
        for name, w in ws.items():
            k = names.index(name)
            W2[ci, 2 * k] = w
            W2[ci, 2 * k + 1] = -w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
