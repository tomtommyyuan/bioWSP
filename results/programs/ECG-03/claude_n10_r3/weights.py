import numpy as np

# Hand-written MI-statement scorer. Every number below is a hand-chosen constant.
#
# Each hidden unit is a hinge  relu(sum_k a_k * x_k + c)  on a few measurements (mV), encoding one
# classic ECG sign of (old or acute) myocardial infarction; its output is added to the MI logit
# with weight w.  Conventions of the release: R_Amp = main QRS deflection (any sign), Q_Amp = turning
# point before it, S_Amp = turning point after it.
#   - lead with positive main deflection (qR): Q_Amp < 0 is the q wave depth.
#   - lead with negative main deflection (rS / QS): Q_Amp > 0 is the initial r; ~0 means QS.
#     S_Amp > 0 there is a terminal r after a dominant Q (Qr pattern).

UNITS = [
    # ---- pathological Q waves, inferior leads (deep q relative to R, or QS) ----
    # (weight, bias, {feature: coef})
    (3.0, -0.05, {"Q_Amp_III": -1.0, "R_Amp_III": -0.25}),
    (4.0, -0.03, {"Q_Amp_aVF": -1.0, "R_Amp_aVF": -0.25}),
    (4.0, -0.03, {"Q_Amp_II": -1.0, "R_Amp_II": -0.20}),
    # Qr pattern: dominant negative wave followed by a positive terminal r
    (3.0, -0.05, {"S_Amp_III": 1.0}),
    (4.0, -0.03, {"S_Amp_aVF": 1.0}),
    # ---- anterior / septal: loss of the initial r wave (QS) in V1-V3, q in V4 ----
    (1.0, 0.03, {"Q_Amp_V1": -1.0}),
    (4.0, 0.10, {"Q_Amp_V2": -1.0}),
    (3.0, 0.05, {"Q_Amp_V3": -1.0}),
    (3.0, -0.05, {"Q_Amp_V4": -1.0, "R_Amp_V4": -0.15}),
    # poor R-wave progression: main deflection still negative in V4
    (1.0, 0.0, {"R_Amp_V4": -1.0}),
    # ---- lateral Q waves ----
    (3.0, -0.03, {"Q_Amp_I": -1.0, "R_Amp_I": -0.25}),
    (2.0, -0.08, {"Q_Amp_aVL": -1.0, "R_Amp_aVL": -0.30}),
    (3.0, -0.05, {"Q_Amp_V5": -1.0, "R_Amp_V5": -0.20}),
    (3.0, -0.05, {"Q_Amp_V6": -1.0, "R_Amp_V6": -0.20}),
    # ---- T-wave inversion where T is normally upright ----
    (3.0, 0.0, {"T_Amp_I": -1.0}),
    (1.5, -0.05, {"T_Amp_aVL": -1.0}),
    (2.0, 0.0, {"T_Amp_II": -1.0}),
    (2.0, 0.0, {"T_Amp_aVF": -1.0}),
    (1.0, -0.05, {"T_Amp_III": -1.0}),
    (2.0, 0.0, {"T_Amp_V2": -1.0}),
    (3.0, 0.0, {"T_Amp_V3": -1.0}),
    (3.0, 0.0, {"T_Amp_V4": -1.0}),
    (2.0, 0.0, {"T_Amp_V5": -1.0}),
    (2.0, 0.0, {"T_Amp_V6": -1.0}),
    # ---- ST elevation (acute / aneurysm) ----
    (2.0, -0.40, {"ST_Elev_V2": 1.0}),
    (2.0, -0.35, {"ST_Elev_V3": 1.0}),
    (1.5, -0.10, {"ST_Elev_II": 1.0}),
    (1.5, -0.10, {"ST_Elev_III": 1.0}),
    (1.5, -0.10, {"ST_Elev_aVF": 1.0}),
]

# ST hinge units dropped; T-inversion units kept at reduced weight (v1 vs Q-only ablation showed
# they add little and push non-MI ST/T-change records to the top).
UNITS = [(w * 0.4 if any(k.startswith("T_Amp") for k in co) else w, c, co)
         for (w, c, co) in UNITS if not any(k.startswith("ST_") for k in co)]

# Continuous "normality" terms (break ties among records with no hinge active):
# a larger initial r in V2, taller R in V4-V6 and in aVF argue against an infarct.
LINEAR = {
    "Q_Amp_V2": -2.0,
    "R_Amp_V4": -0.4,
    "R_Amp_V5": -0.3,
    "R_Amp_V6": -0.3,
    "R_Amp_aVF": -0.3,
    "QT_IntFramingham_Global": 0.004,
    # v4 additions
    "Q_Amp_V1": -1.0,     # initial r in V1
    "Q_Amp_V3": -0.5,     # initial r in V3 (or q when R upright)
    "Q_Amp_I": -1.0,      # q depth in I (positive main deflection in most records)
    "Q_Amp_V6": -1.0,     # q depth in V6
    "R_Amp_II": -0.3,
    "T_Amp_I": -1.0,      # upright T where it should be upright argues against MI
    "T_Amp_II": -1.0,
    "T_Amp_aVF": -0.5,
    "T_Amp_V4": -1.0,
    "T_Amp_V5": -1.0,
    "T_Amp_V6": -1.0,
    # v5 additions
    "Q_Amp_II": -1.0,     # inferior q depth
    "Q_Amp_aVF": -0.5,
    "Q_Amp_V5": -1.0,     # lateral q depth
    "Q_Amp_aVL": -0.5,
    "T_Amp_V3": -0.5,
    "R_Amp_I": -0.2,
    "QRS_Dur_Global": 0.003,
}
LIN_SCALE = 1.0  # 2.0 tried: dev AUROC 0.7872 vs 0.7911

# Very wide QRS (bundle-branch block, mostly LBBB) produces QS in V1-V3 and secondary lateral
# T inversion that mimic infarction; damp the score for it.
UNITS.append((-0.02, -185.0, {"QRS_Dur_Global": 1.0}))
Q_LIN_SCALE = 1.0  # extra weight on the Q / initial-r terms only (1.5 tried: dev AUROC 0.7840)
LINEAR = {f: a * LIN_SCALE * (Q_LIN_SCALE if f.startswith("Q_Amp") else 1.0) for f, a in LINEAR.items()}
# training medians (TASK.md table) used only to centre the linear terms, so the bias stays readable
MEDIAN = {
    "Q_Amp_V1": 0.125, "Q_Amp_V2": 0.26, "Q_Amp_V3": 0.16, "Q_Amp_I": -0.075, "Q_Amp_V6": -0.09,
    "R_Amp_II": 0.62, "R_Amp_aVF": 0.26, "R_Amp_V4": 1.08, "R_Amp_V5": 1.22, "R_Amp_V6": 0.97,
    "T_Amp_I": 0.09, "T_Amp_II": 0.11, "T_Amp_aVF": 0.07, "T_Amp_V4": 0.20, "T_Amp_V5": 0.13,
    "T_Amp_V6": 0.09, "QT_IntFramingham_Global": 530.0, "QRS_Dur_Global": 160.0,
    "Q_Amp_II": -0.08, "Q_Amp_aVF": -0.04, "Q_Amp_V5": -0.09, "Q_Amp_aVL": -0.04, "T_Amp_V3": 0.28,
    "R_Amp_I": 0.71,
}
BIAS0 = -1.0
BIAS = BIAS0 - sum(a * MEDIAN[f] for f, a in LINEAR.items())


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("mi_statement")
    H = len(UNITS)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (w, c, coefs) in enumerate(UNITS):
        for f, a in coefs.items():
            W1[h, idx[f]] = a
        b1[h] = c
        W2[pos, h] = w
    W0 = np.zeros((2, n))
    for f, a in LINEAR.items():
        W0[pos, idx[f]] = a
    b = np.zeros(2)
    b[pos] = BIAS
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
