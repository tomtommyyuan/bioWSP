"""Hand-written MI-statement scorer from ECGdeli median-beat measurements (PTB-XL+).

Structure: score = sum of clinical "evidence" units (pathological Q waves / QS complexes,
loss of septal r waves, T-wave inversion, ST elevation), each a clipped ReLU of a linear
combination of a few measurements, plus a few linear terms (QRS width, lateral voltage, axis)
and penalty units for patterns that mimic infarction (LBBB, LVH voltage).
No weight is fitted; every constant is a clinical rule of thumb adapted to the ECGdeli scale
given in TASK.md.
"""
import numpy as np

# training medians from TASK.md (used to centre linear terms)
MEDIAN = {
    "QRS_Dur_Global": 160.0, "HA__Global": 2.0,
    "R_Amp_V1": -0.82, "R_Amp_V2": -1.14, "R_Amp_V5": 1.22, "R_Amp_V6": 0.97,
    "R_Amp_I": 0.71,
}


def _units():
    """List of (coefs dict, bias, scale, cap, out_weight).

    unit value = min(relu((coefs.x + bias) / scale), cap); contributes out_weight * value.
    """
    U = []

    def add(coefs, bias, scale, cap, w):
        U.append((coefs, bias, scale, cap, w))

    # ---------- pathological Q / QS in inferior leads ----------
    # q deeper than 0.25 * R (and > ~0.04 mV); if the main deflection is negative (QS),
    # the -0.25*R term turns the unit on, while an rS (positive r before S) stays off.
    add({"Q_Amp_II": -1, "R_Amp_II": -0.25}, -0.04, 0.08, 3, 0.55)
    add({"Q_Amp_aVF": -1, "R_Amp_aVF": -0.25}, -0.04, 0.08, 3, 0.70)
    add({"Q_Amp_III": -1, "R_Amp_III": -0.25}, -0.07, 0.08, 3, 0.35)

    # ---------- anterior / anteroseptal: loss of r, QS, q in V2-V4 ----------
    # For an S-dominant V1-V3 the "Q" value is the initial r wave (positive, median 0.13/0.26/0.16).
    add({"Q_Amp_V1": -1}, 0.03, 0.05, 2, 0.25)
    add({"Q_Amp_V2": -1}, 0.08, 0.06, 3, 0.60)
    add({"Q_Amp_V3": -1}, 0.03, 0.06, 3, 0.50)
    # septal r lost in both V1 and V2 together (QS V1-V2)
    add({"Q_Amp_V1": -1, "Q_Amp_V2": -1}, 0.12, 0.08, 3, 0.40)
    add({"Q_Amp_V4": -1, "R_Amp_V4": -0.15}, -0.05, 0.08, 3, 0.45)
    # poor R-wave progression: V4 still S-dominant
    add({"R_Amp_V4": -1}, -0.2, 0.4, 3, 0.35)

    # ---------- lateral Q ----------
    add({"Q_Amp_I": -1, "R_Amp_I": -0.25}, -0.04, 0.06, 3, 0.45)
    add({"Q_Amp_aVL": -1, "R_Amp_aVL": -0.3}, -0.08, 0.08, 3, 0.25)
    add({"Q_Amp_V5": -1, "R_Amp_V5": -0.2}, -0.06, 0.08, 3, 0.35)
    add({"Q_Amp_V6": -1, "R_Amp_V6": -0.2}, -0.06, 0.08, 3, 0.35)

    # ---------- T-wave inversion ----------
    # (no cap needed: T amplitudes are physiologically bounded, the 1st percentile gives <= ~5 units)
    add({"T_Amp_I": -1}, 0.0, 0.08, None, 0.25)
    add({"T_Amp_II": -1}, 0.0, 0.08, None, 0.15)
    add({"T_Amp_III": -1}, -0.05, 0.08, None, 0.12)
    add({"T_Amp_aVF": -1}, 0.0, 0.08, None, 0.25)
    add({"T_Amp_aVL": -1}, -0.05, 0.08, None, 0.15)
    add({"T_Amp_V2": -1}, 0.0, 0.10, None, 0.30)
    add({"T_Amp_V3": -1}, 0.0, 0.10, None, 0.35)
    add({"T_Amp_V4": -1}, 0.0, 0.10, None, 0.35)
    add({"T_Amp_V5": -1}, 0.0, 0.08, None, 0.22)
    add({"T_Amp_V6": -1}, 0.0, 0.08, None, 0.18)

    # ---------- ST elevation (persistent / acute); missing -> median -> unit off ----------
    add({"ST_Elev_V2": 1}, -0.45, 0.15, None, 0.15)
    add({"ST_Elev_V3": 1}, -0.40, 0.15, None, 0.20)
    add({"ST_Elev_V4": 1}, -0.30, 0.15, None, 0.20)
    add({"ST_Elev_II": 1}, -0.15, 0.10, None, 0.10)
    add({"ST_Elev_III": 1}, -0.15, 0.10, None, 0.15)
    add({"ST_Elev_aVF": 1}, -0.15, 0.10, None, 0.15)
    add({"ST_Elev_I": 1}, -0.15, 0.10, None, 0.08)
    add({"ST_Elev_aVL": 1}, -0.15, 0.10, None, 0.08)

    # ---------- mimics (penalties) ----------
    # LBBB: very wide QRS with a deep negative V1 -> QS V1-V3, discordant ST/T everywhere.
    add({"QRS_Dur_Global": 1 / 15.0, "R_Amp_V1": -2.0}, -190 / 15.0 - 1.6, 1.0, 4, -1.2)
    # LVH voltage (Sokolow-like: S V1 depth + R V5), strain T inversions and V1-V3 ST elevation
    add({"R_Amp_V1": -1, "R_Amp_V5": 1}, -3.0, 0.5, 4, -0.45)
    add({"R_Amp_V2": -1, "R_Amp_V5": 1}, -3.8, 0.5, 4, -0.25)
    return U


# linear terms (per unit of the raw feature), centred at the training median
LINEAR = {
    "QRS_Dur_Global": 0.008,   # IVCD / wider QRS more common after infarction
    "R_Amp_V5": -0.30,         # lost lateral forces / low voltage
    "R_Amp_V6": -0.20,
    "R_Amp_I": -0.15,
    "R_Amp_V1": 0.10,          # deep S in V1 is LVH-like
}
AXIS_LAD_W = 0.15             # relu(2 - axis code): left axis deviation (inferior MI)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    F = len(features)
    units = _units()

    rows, b1, w2 = [], [], []
    for coefs, bias, scale, cap, w in units:
        r = np.zeros(F)
        for name, c in coefs.items():
            r[idx[name]] = c / scale
        bb = bias / scale
        # min(relu(z), cap) = relu(z) - relu(z - cap)
        rows.append(r.copy()); b1.append(bb); w2.append(w)
        if cap is not None:
            rows.append(r.copy()); b1.append(bb - cap); w2.append(-w)

    # axis: relu(2 - HA) -> 1 for left axis deviation
    r = np.zeros(F); r[idx["HA__Global"]] = -1.0
    rows.append(r); b1.append(2.0); w2.append(AXIS_LAD_W)

    W1 = np.array(rows)
    b1 = np.array(b1)
    H = W1.shape[0]
    assert H <= 64, H
    W2 = np.zeros((2, H))
    pos = classes.index("mi_statement")
    W2[pos] = np.array(w2)

    W0 = np.zeros((2, F))
    bias_lin = 0.0
    for name, c in LINEAR.items():
        W0[pos, idx[name]] = c
        bias_lin -= c * MEDIAN[name]

    b = np.zeros(2)
    b[pos] = bias_lin - 1.6   # threshold offset: a median record scores clearly negative
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
