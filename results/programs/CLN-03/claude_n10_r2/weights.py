"""Hand-written in-hospital mortality score (PhysioNet 2012), SAPS/APACHE-style.

The score is a sum of log-odds contributions. Monotone, bounded inputs (age, GCS, flags,
ICU type) enter linearly through W0. Physiological derangements enter through "hinge"
hidden units relu(+-(x - t)), which give zero risk inside the normal range and a linear
rise outside it. Most hinges are capped (a second, opposite unit cancels the slope beyond
a plausible extreme) so recording outliers cannot dominate the score.
"""
import numpy as np

HINGE_SCALE = 0.75  # overall weight of the physiology hinges relative to the linear terms


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    death = classes.index("in_hospital_death")
    surv = classes.index("survivor")

    w_lin = np.zeros(D)
    units = []  # (feature, sign, threshold, weight): weight * relu(sign * (x - threshold))

    def lin(name, w):
        w_lin[idx[name]] += w

    def up(name, t, slope, cap=None):
        """slope * (x - t) for x > t, flat beyond cap."""
        units.append((name, +1.0, t, slope))
        if cap is not None:
            units.append((name, +1.0, cap, -slope))

    def down(name, t, slope, cap=None):
        """slope * (t - x) for x < t, flat below cap."""
        units.append((name, -1.0, t, slope))
        if cap is not None:
            units.append((name, -1.0, cap, -slope))

    # ---- descriptors ------------------------------------------------------------
    lin("Age", 0.035)                # ~OR 1.3 per decade
    lin("ICUType_CSRU", -0.9)         # elective cardiac surgery: low mortality
    lin("ICUType_CCU", -0.1)
    lin("ICUType_MICU", 0.2)
    lin("ICUType_SICU", 0.0)

    # ---- neurological: GCS (strongest single predictor) ---------------------------
    lin("GCS_last", -0.16)
    lin("GCS_min", -0.03)
    lin("GCS_max", -0.05)

    # ---- renal ------------------------------------------------------------------
    up("BUN_last", 20, 0.028, cap=90)
    up("BUN_max", 25, 0.006, cap=100)
    up("Creatinine_max", 1.5, 0.05, cap=6)   # mostly captured by BUN
    down("Urine_max", 200, 0.003)    # largest single charted output small -> oliguria
    lin("Urine_missing", -0.42 * HINGE_SCALE)         # undo the fill value's hinge contribution

    # ---- perfusion / metabolic ----------------------------------------------------
    up("Lactate_max", 2.0, 0.12, cap=12)
    up("Lactate_last", 2.0, 0.15, cap=10)
    lin("Lactate_missing", -0.2)
    down("HCO3_last", 22, 0.06)
    down("pH_min", 7.32, 2.5, cap=6.9)
    down("pH_last", 7.35, 2.0, cap=7.0)

    # ---- cardiovascular -------------------------------------------------------------
    up("HR_max", 110, 0.008, cap=180)
    up("HR_last", 95, 0.015, cap=150)
    down("SysABP_last", 100, 0.012, cap=60)
    down("NISysABP_last", 100, 0.015, cap=60)
    down("MAP_last", 70, 0.015, cap=45)
    down("NIMAP_last", 70, 0.015, cap=45)
    up("TroponinT_max", 0.1, 0.4, cap=3.0)
    up("TroponinI_max", 1.0, 0.03, cap=30)

    # ---- respiratory ----------------------------------------------------------------
    lin("MechVent_max", 0.35)
    up("FiO2_last", 0.4, 1.5, cap=1.0)
    up("FiO2_max", 0.5, 0.4, cap=1.0)
    down("PaO2_last", 75, 0.01, cap=40)
    up("RespRate_last", 22, 0.04, cap=40)
    up("PaCO2_max", 55, 0.01, cap=90)

    # ---- hepatic / nutrition ---------------------------------------------------------
    up("Bilirubin_max", 1.2, 0.12, cap=8)
    up("AST_max", 80, 0.0006, cap=1500)
    down("Albumin_min", 3.4, 0.45)

    # ---- haematology / inflammation -------------------------------------------------
    down("Platelets_min", 120, 0.006)
    up("WBC_max", 12, 0.03, cap=40)
    down("WBC_min", 4, 0.12)
    down("Temp_min", 36.0, 0.3, cap=33.5)

    # ---- electrolytes -----------------------------------------------------------------
    up("Na_last", 145, 0.06, cap=165)
    down("Na_last", 134, 0.03, cap=120)
    up("K_max", 5.5, 0.2, cap=7.5)

    # ---- body size / care-pattern flags -----------------------------------------------
    down("Weight_last", 70, 0.01, cap=40)    # low weight -> frailty
    lin("Cholesterol_missing", 0.25)         # cholesterol drawn mostly in cardiac work-ups
    lin("DiasABP_missing", -0.1)

    H = len(units)
    assert 1 <= H <= 64, H
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    v = np.zeros(H)
    for j, (name, s, t, w) in enumerate(units):
        W1[j, idx[name]] = s
        b1[j] = -s * t
        v[j] = HINGE_SCALE * w

    W0 = np.zeros((2, D))
    W0[death] = 0.5 * w_lin
    W0[surv] = -0.5 * w_lin
    W2 = np.zeros((2, H))
    W2[death] = 0.5 * v
    W2[surv] = -0.5 * v

    # intercept: a typical 65-year-old with GCS 15, normal labs scores ~0 + intercept
    intercept = -2.3
    b = np.zeros(2)
    b[death] = 0.5 * intercept
    b[surv] = -0.5 * intercept
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
