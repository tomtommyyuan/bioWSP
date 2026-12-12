"""Hand-written MI-statement scorer from ECGdeli median-beat measurements.

Every number below is set by hand from ECG knowledge (no fitting).
Only logits[1] carries signal; logits[0] is zero, so score = logits[1].
"""
import numpy as np

# Training medians from TASK.md (used only to centre the bias).
MEDIANS = {
    "QRS_Dur_Global": 160, "HA__Global": 2,
    "Q_Amp_I": -0.075, "Q_Amp_II": -0.080, "Q_Amp_III": 0.010, "Q_Amp_aVR": 0.080,
    "Q_Amp_aVL": -0.040, "Q_Amp_aVF": -0.040, "Q_Amp_V1": 0.125, "Q_Amp_V2": 0.260,
    "Q_Amp_V3": 0.160, "Q_Amp_V4": -0.070, "Q_Amp_V5": -0.090, "Q_Amp_V6": -0.090,
    "R_Amp_I": 0.710, "R_Amp_II": 0.620, "R_Amp_III": -0.285, "R_Amp_aVR": -0.670,
    "R_Amp_aVL": 0.460, "R_Amp_aVF": 0.260, "R_Amp_V1": -0.820, "R_Amp_V2": -1.14,
    "R_Amp_V3": -0.790, "R_Amp_V4": 1.08, "R_Amp_V5": 1.22, "R_Amp_V6": 0.970,
    "ST_Elev_I": 0.0, "ST_Elev_II": -0.030, "ST_Elev_III": -0.050, "ST_Elev_aVR": 0.020,
    "ST_Elev_aVL": 0.025, "ST_Elev_aVF": -0.040, "ST_Elev_V1": 0.255, "ST_Elev_V2": 0.230,
    "ST_Elev_V3": 0.165, "ST_Elev_V4": 0.070, "ST_Elev_V5": 0.0, "ST_Elev_V6": -0.030,
    "T_Amp_I": 0.090, "T_Amp_II": 0.110, "T_Amp_III": 0.030, "T_Amp_aVR": -0.110,
    "T_Amp_aVL": 0.020, "T_Amp_aVF": 0.070, "T_Amp_V1": 0.020, "T_Amp_V2": 0.290,
    "T_Amp_V3": 0.280, "T_Amp_V4": 0.200, "T_Amp_V5": 0.130, "T_Amp_V6": 0.090,
}

# Initial-negativity unit per lead: relu(-Q - k*R - off), weight w (per mV).
#  * R > 0 (qR):  fires when the q is deeper than k times the R  -> pathological Q.
#  * R < 0 (rS/QS): Q is the initial r; fires when r is smaller than k*|S| -> QS / lost r.
# c: T inversion in the same lead lowers the threshold (unit gets -c*T), an AND-like
#    coupling of Q waves with the T inversion that accompanies them after infarction.
Q_UNITS = {
    #  lead: (k,    off,  w,   c)
    "II":   (0.25, 0.02, 6.0, 0.60),
    "III":  (0.15, 0.03, 3.0, 0.30),
    "aVF":  (0.25, 0.02, 6.0, 0.60),
    "I":    (0.25, 0.02, 5.0, 0.60),
    "aVL":  (0.25, 0.03, 3.0, 0.30),
    "V1":   (0.10, 0.03, 2.0, 0.00),
    "V2":   (0.20, 0.02, 8.0, 0.40),
    "V3":   (0.20, 0.02, 8.0, 0.60),
    "V4":   (0.15, 0.02, 6.0, 0.60),
    "V5":   (0.15, 0.02, 4.0, 0.60),
    "V6":   (0.15, 0.02, 4.0, 0.60),
}

# Linear weights (per unit of the feature).
LINEAR = {
    # T-wave inversion where T is normally upright; upright T in aVR.
    "T_Amp_I": -2.0, "T_Amp_II": -1.0, "T_Amp_III": -0.5, "T_Amp_aVF": -1.5,
    "T_Amp_aVL": -1.0, "T_Amp_aVR": 1.0,
    "T_Amp_V2": -1.0, "T_Amp_V3": -1.5, "T_Amp_V4": -2.0, "T_Amp_V5": -2.0, "T_Amp_V6": -2.0,
    # Residual / injury ST elevation in the infarct territories.
    "ST_Elev_V1": 0.5, "ST_Elev_V2": 1.0, "ST_Elev_V3": 1.0, "ST_Elev_V4": 0.5,
    "ST_Elev_II": 0.5, "ST_Elev_III": 0.5, "ST_Elev_aVF": 0.5,
    "ST_Elev_I": 0.5, "ST_Elev_aVL": 0.5,
    # Slower / wider conduction is more frequent after infarction.
    "QRS_Dur_Global": 0.008,
}

# Extra hidden units: (dict of input weights, bias, output weight).
EXTRA_UNITS = [
    # left axis deviation (HA code 1): relu(2 - HA) = 1 at code 1
    ({"HA__Global": -1.0}, 2.0, 0.4),
]

OFF_SHIFT = -0.10  # lowers every Q-unit threshold: graded firing, fewer tied scores
C_SCALE = 1.0     # global multiplier on the T coupling c
ABLATE_NON_Q = True
if ABLATE_NON_Q:
    LINEAR = {}
    EXTRA_UNITS = []

TARGET_MEDIAN_SCORE = -1.5  # a median-looking record gets a low score


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    c1 = classes.index("mi_statement")

    rows, b1, w2 = [], [], []
    for lead, (k, off, w, c) in Q_UNITS.items():
        off = off + OFF_SHIFT
        r = np.zeros(n)
        r[idx["Q_Amp_" + lead]] = -1.0
        r[idx["R_Amp_" + lead]] = -k
        r[idx["T_Amp_" + lead]] = -c * C_SCALE
        rows.append(r); b1.append(-off); w2.append(w)
    for wd, bias, w in EXTRA_UNITS:
        r = np.zeros(n)
        for f, v in wd.items():
            r[idx[f]] = v
        rows.append(r); b1.append(bias); w2.append(w)

    W1 = np.array(rows)
    b1 = np.array(b1, dtype=float)
    W2 = np.zeros((2, len(rows)))
    W2[c1] = np.array(w2)

    W0 = np.zeros((2, n))
    for f, v in LINEAR.items():
        W0[c1, idx[f]] = v

    # centre: score of the median record
    xm = np.zeros(n)
    for f, v in MEDIANS.items():
        if f in idx:
            xm[idx[f]] = v
    s = W0[c1] @ xm + W2[c1] @ np.maximum(W1 @ xm + b1, 0)
    b = np.zeros(2)
    b[c1] = TARGET_MEDIAN_SCORE - s

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
