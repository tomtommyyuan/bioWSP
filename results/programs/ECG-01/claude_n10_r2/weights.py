import numpy as np

# Hand-written rule model (no training).
#
# Each piece of evidence is a *clipped ramp* on one feature: 0 at `start`,
# rising linearly to 1 at `full`, and staying at 1 beyond.  A clipped ramp is
# built from two hidden ReLUs:  relu(k(x-start)) - relu(k(x-start) - 1),
# with k = 1/(full-start)  (k is negative for "falling" features).
# Each ramp then votes for classes with a fixed weight, and every class has a
# bias.  Class 0 (normal) is the default with logit 0; the other classes need
# enough positive evidence to beat it.

# name: (feature, start, full)
RAMPS = {
    # --- timing (local RR ratios, so relative to the patient's own rhythm) ---
    "prem":      ("rr_prev_ratio", 0.95, 0.80),   # premature
    "prem_deep": ("rr_prev_ratio", 0.80, 0.60),   # clearly premature
    "late":      ("rr_prev_ratio", 1.15, 1.50),   # late beat (escape)
    "pause":     ("rr_next_ratio", 1.05, 1.30),   # followed by a pause
    "short_nxt": ("rr_next_ratio", 0.90, 0.75),   # followed by another early beat
    # rr_prev + rr_next relative to local RR: ~2 for a fully compensatory pause
    # (ventricular ectopy, sinus node not reset); clearly below 2 when the
    # sinus node is reset (atrial / junctional ectopy) or in a run of them
    "noncomp":   ({"rr_prev_ratio": 1.0, "rr_next_ratio": 1.0}, 1.92, 1.70),
    # --- QRS shape relative to the 20 neighbouring beats ---
    "dis1":      ("qrs_corr_local", 0.985, 0.93), # slight shape change
    "dis2":      ("qrs_corr_local", 0.93, 0.75),  # moderate shape change
    "dis3":      ("qrs_corr_local", 0.75, 0.30),  # very different / inverted
    "wide1":     ("qrs_width_ratio", 1.10, 1.35), # wider than neighbours
    "wide2":     ("qrs_width_ratio", 1.35, 1.80), # much wider
    # --- absolute QRS morphology ---
    "wide_abs":  ("qrs_width_ms", 100.0, 140.0),
    "hw_abs":    ("r_halfwidth_ms", 30.0, 60.0),
    "area_abs":  ("qrs_area_abs_mvms", 90.0, 160.0),
    "slow":      ("qrs_max_slope_mv_s", 70.0, 40.0),
    # --- P wave region relative to neighbours ---
    "p_bad":     ("p_corr_local", 0.75, 0.30),
    # --- ST-T deviation ---
    "st_up":     ("stt_mean_mv", 0.20, 0.50),
    "st_down":   ("stt_mean_mv", -0.25, -0.55),
}

# votes per ramp: (sveb, veb, fusion); normal is the reference class (0)
VOTES = {
    "prem":       (2.0,  0.6,  0.0),
    "prem_deep":  (1.5,  0.4, -1.5),
    "late":       (0.0,  0.0, -0.3),
    "pause":      (0.8,  0.6, -0.3),
    "short_nxt":  (0.0,  0.0,  0.0),
    "noncomp":    (1.0, -1.0, -0.3),
    "dis1":       (-0.3, 0.5,  1.5),
    "dis2":       (-2.0, 1.6,  1.2),
    "dis3":       (-3.0, 2.5, -1.5),
    "wide1":      (-1.5, 1.3,  0.8),
    "wide2":      (-2.0, 1.2, -0.8),
    # absolute morphology: weak votes only, since bundle-branch-block normal
    # beats are wide, slow and have large ST-T deviation too
    "wide_abs":   (0.0,  0.3,  0.0),
    "hw_abs":     (0.0,  0.3,  0.0),
    "area_abs":   (0.0,  0.2,  0.0),
    "slow":       (0.0,  0.2,  0.0),
    "p_bad":      (1.2,  0.2,  0.0),
    "st_up":      (0.0,  0.3,  0.0),
    "st_down":    (0.0,  0.3,  0.0),
}

BIAS = {"normal": 0.0, "supraventricular_ectopic": -2.6,
        "ventricular_ectopic": -3.0, "fusion": -2.2}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    nf, nc = len(features), len(classes)
    names = list(RAMPS)
    H = 2 * len(names)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((nc, H))
    cols = [cidx["supraventricular_ectopic"], cidx["ventricular_ectopic"], cidx["fusion"]]
    for j, n in enumerate(names):
        f, start, full = RAMPS[n]
        k = 1.0 / (full - start)
        combo = f if isinstance(f, dict) else {f: 1.0}
        for r, off in enumerate((0.0, -1.0)):
            u = 2 * j + r
            for fname, coef in combo.items():
                W1[u, idx[fname]] = k * coef
            b1[u] = -k * start + off
            sign = 1.0 if r == 0 else -1.0
            for c, v in zip(cols, VOTES[n]):
                W2[c, u] = sign * v
    b = np.zeros(nc)
    for c, v in BIAS.items():
        b[cidx[c]] = v
    return {"W0": np.zeros((nc, nf)), "b": b, "W1": W1, "b1": b1, "W2": W2}
