"""Hand-written heartbeat-type classifier (no training).

Layer 1 builds clipped ramps: each ramp r = clip((x - a) / (b - a), 0, 1) is the difference of two ReLUs,
so it is 0 on one side of a threshold band [a, b] and 1 on the other.  The logits are hand-set linear scores
of these ramps ("evidence points"), with `normal` as the reference class at logit 0.

Ramps (named after the clinical cue they encode):
  prem_s   rr_prev_ratio 0.92 -> 0.72   beat comes early (supraventricular prematurity)
  prem_v   rr_prev_ratio 0.95 -> 0.75   beat comes early (looser, for ventricular beats)
  pause    rr_next_ratio 1.00 -> 1.20   followed by a longer-than-usual interval (reset / compensatory pause)
  early_nx rr_next_ratio 0.92 -> 0.75   next beat is also early (irregular rhythm such as AF, or a run)
  late     rr_prev_ratio 1.15 -> 1.40   beat comes late (after a pause / escape)
  morph    qrs_corr_local 0.97 -> 0.70  QRS shape clearly differs from the neighbours
  morph1   qrs_corr_local 0.985 -> 0.90 QRS shape mildly differs
  morph_x  qrs_corr_local 0.88 -> 0.70  QRS shape strongly differs (too much for a fusion beat)
  wide     qrs_width_ratio 1.10 -> 1.50 QRS clearly wider than the neighbours
  wide1    qrs_width_ratio 1.04 -> 1.20 QRS mildly wider
  wide_x   qrs_width_ratio 1.40 -> 1.80 QRS much wider (too much for a fusion beat)
  p_abn    p_corr_local 0.75 -> 0.30    P-wave window unlike the neighbours' (ectopic / absent P)
  p_ok     p_corr_local 0.80 -> 0.92    P-wave window like the neighbours' (sinus P present)
  wabs     qrs_width_ms 110 -> 150      absolutely wide QRS
  hw       r_halfwidth_ms 35 -> 60      broad main deflection
  stt_neg  stt_mean_mv -0.20 -> -0.50   large negative ST-T (discordant repolarisation)
  stt_pos  stt_mean_mv 0.25 -> 0.50     large positive ST-T
  negr     r_amp_mv 0.0 -> -0.5         main deflection negative in MLII
"""
import numpy as np

RAMPS = [
    # name, feature, a (ramp = 0), b (ramp = 1)
    ("prem_s", "rr_prev_ratio", 0.95, 0.75),
    ("prem_v", "rr_prev_ratio", 0.95, 0.75),
    ("pause", "rr_next_ratio", 0.98, 1.15),
    ("early_nx", "rr_next_ratio", 0.97, 0.80),
    ("late", "rr_prev_ratio", 1.15, 1.40),
    ("morph", "qrs_corr_local", 0.97, 0.70),
    ("morph1", "qrs_corr_local", 0.985, 0.90),
    ("morph_x", "qrs_corr_local", 0.88, 0.70),
    ("wide", "qrs_width_ratio", 1.10, 1.50),
    ("wide1", "qrs_width_ratio", 1.04, 1.20),
    ("wide_x", "qrs_width_ratio", 1.40, 1.80),
    ("p_abn", "p_corr_local", 0.75, 0.30),
    ("p_ok", "p_corr_local", 0.80, 0.92),
    ("wabs", "qrs_width_ms", 110.0, 150.0),
    ("hw", "r_halfwidth_ms", 35.0, 60.0),
    ("stt_neg", "stt_mean_mv", -0.20, -0.50),
    ("stt_pos", "stt_mean_mv", 0.25, 0.50),
    ("negr", "r_amp_mv", 0.0, -0.5),
]

# Evidence points per class: bias and ramp weights.  `normal` is the reference (all zero).
SCORES = {
    "normal": {"bias": 0.0},
    "supraventricular_ectopic": {
        "bias": -3.2,
        "prem_s": 3.0, "pause": 1.2, "p_abn": 0.6, "early_nx": -1.5,
        "morph": -4.0, "morph1": -1.0, "wide": -2.5, "wide1": -1.0,
    },
    "ventricular_ectopic": {
        "bias": -3.5,
        "morph": 3.0, "morph1": 1.0, "wide": 2.0, "prem_v": 1.2, "p_abn": 0.5,
        "wabs": 0.5, "hw": 0.3, "stt_neg": 0.4, "stt_pos": 0.4, "negr": 0.4,
    },
    "fusion": {
        "bias": -4.2,
        "morph1": 2.5, "wide1": 2.0, "p_ok": 1.0,
        "morph_x": -3.5, "wide_x": -2.0, "prem_v": -1.5,
    },
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf, nc = len(features), len(classes)
    nr = len(RAMPS)
    H = 2 * nr
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((nc, H))
    W0 = np.zeros((nc, nf))
    b = np.zeros(nc)

    for k, (name, feat, a, bb) in enumerate(RAMPS):
        j = idx[feat]
        s = 1.0 / (bb - a)  # ramp = relu(s*(x-a)) - relu(s*(x-bb)); sign of s handles direction
        W1[2 * k, j] = s
        b1[2 * k] = -s * a
        W1[2 * k + 1, j] = s
        b1[2 * k + 1] = -s * bb
        for ci, c in enumerate(classes):
            w = SCORES[c].get(name, 0.0)
            W2[ci, 2 * k] += w
            W2[ci, 2 * k + 1] -= w

    for ci, c in enumerate(classes):
        b[ci] = SCORES[c].get("bias", 0.0)

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
