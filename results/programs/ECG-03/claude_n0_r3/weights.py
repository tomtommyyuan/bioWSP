import numpy as np

# Hand-set model for "MI statement" from ECGdeli median-beat measurements.
# Every hidden unit is a relu of a hand-written linear combination of a few
# inputs (mV or ms); its output weight is how many logit units one unit of
# activation adds to the MI score.  No number here was fitted to data.

# Training medians from TASK.md (used only to centre the few linear terms).
MED = {
    "QT_IntFramingham_Global": 530.0,
}


def _units():
    """List of (output_weight, bias, {feature: coefficient}, comment)."""
    U = []

    # --- Pathological Q / QS detector, valid whatever the sign of the main
    # deflection R:  relu(-Q - 0.25*R - 0.05)
    #   R>0 (qR):  fires when the q is deeper than ~1/4 of R (+0.05 mV)
    #   R<0:       fires when the initial r (Q>0) is absent/tiny -> QS
    #   R<0 with a real r wave (rS, e.g. left anterior fascicular block) -> 0
    def qdet(lead, w, ratio=0.25, margin=0.05):
        U.append((w, -margin, {f"Q_Amp_{lead}": -1.0, f"R_Amp_{lead}": -ratio},
                  f"pathological Q/QS in {lead}"))

    # inferior wall (most frequent MI statement in PTB-XL)
    qdet("II", 7.0, ratio=0.3, margin=0.03)
    qdet("aVF", 7.0, ratio=0.3, margin=0.03)
    qdet("III", 3.0, ratio=0.3, margin=0.08)   # isolated Q in III is often normal
    # lateral wall
    qdet("I", 6.0, margin=0.03)
    qdet("aVL", 2.5, margin=0.08)          # QS in aVL is common with vertical axis
    qdet("V5", 6.0, margin=0.03)
    qdet("V6", 6.0, margin=0.03)
    # anterior
    qdet("V4", 6.0)

    # --- Anteroseptal: absent / tiny r wave in V1-V3 (QS pattern).
    # Normally R (main deflection) is the negative S and Q is the small r.
    U.append((8.0, 0.10, {"Q_Amp_V2": -1.0, "R_Amp_V2": -0.10}, "QS / no r in V2"))
    U.append((7.0, 0.07, {"Q_Amp_V3": -1.0, "R_Amp_V3": -0.12}, "QS / no r in V3"))
    U.append((3.0, 0.00, {"Q_Amp_V1": -1.0, "R_Amp_V1": -0.10}, "QS / q in V1"))
    # a dominant positive R in V2 (early transition, RBBB R') argues against
    # anteroseptal QS and cancels the false firing of the V2 unit above
    U.append((-1.5, 0.0, {"R_Amp_V2": 1.0}, "positive main deflection V2"))

    # --- T-wave inversion in leads where T is normally upright
    tinv = {"I": 2.0, "aVL": 1.0, "II": 2.0, "aVF": 2.5, "III": 1.0,
            "V2": 2.0, "V3": 2.5, "V4": 2.5, "V5": 2.0, "V6": 1.5}
    for lead, w in tinv.items():
        U.append((w, 0.0, {f"T_Amp_{lead}": -1.0}, f"T inversion {lead}"))

    # --- ST elevation (acute / evolving infarction); ECGdeli ST values are
    # noisy, so small weights and thresholds well above the medians.
    U.append((2.0, -0.20, {"ST_Elev_II": 1.0, "ST_Elev_III": 1.0, "ST_Elev_aVF": 1.0},
              "inferior ST elevation"))
    U.append((1.5, -1.00, {"ST_Elev_V2": 1.0, "ST_Elev_V3": 1.0, "ST_Elev_V4": 1.0},
              "anterior ST elevation"))
    U.append((1.5, -0.30, {"ST_Elev_I": 1.0, "ST_Elev_aVL": 1.0, "ST_Elev_V5": 1.0,
                           "ST_Elev_V6": 1.0}, "lateral ST elevation"))

    # --- Confounders that mimic QS / repolarisation changes
    # very wide QRS (LBBB / IVCD): QS in V1-V3 and lateral T inversion without MI
    U.append((-0.06, -180.0, {"QRS_Dur_Global": 1.0}, "wide QRS (per ms above 180)"))
    # LVH voltage (Sokolow-Lyon S_V1 + R_V5): poor r progression / strain
    U.append((-1.5, -3.0, {"R_Amp_V1": -1.0, "R_Amp_V5": 1.0}, "LVH voltage"))
    return U


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    units = _units()
    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (w_out, bias, coefs, _) in enumerate(units):
        for f, c in coefs.items():
            W1[h, idx[f]] = c
        b1[h] = bias
        W2[1, h] = w_out

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    # longer corrected QT: mild positive association (ischaemic repolarisation)
    W0[1, idx["QT_IntFramingham_Global"]] = 0.004
    # Intercept: a record with all-median values should sit near logit -1.6
    # (MI prevalence 25%, and most of the median record's evidence is zero).
    b[1] = -1.6 - 0.004 * MED["QT_IntFramingham_Global"]

    pos = classes.index("mi_statement")
    if pos != 1:  # keep the MI score on the right row whatever the order
        W0 = W0[::-1].copy(); b = b[::-1].copy(); W2 = W2[::-1].copy()
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
