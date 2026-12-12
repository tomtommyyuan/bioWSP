import numpy as np

# Hand-set log-odds model for ventilation > 6 h from antepartum maternal variables.
# All inputs are z-scores (2022 mean/SD); approximate raw scales used to pick weights:
#   MAGER  ~ 29.5 +/- 5.8 y      BMI ~ 27.5 +/- 6.8
#   PRIORLIVE ~ 1.1 +/- 1.25     PRIORDEAD: 1 event ~ +5.9 units
#   PRIORTERM: 1 event ~ +1.1 units
#   RF_PDIAB: yes - no ~ 9.5 units  RF_PHYPE: yes - no ~ 6.0 units


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("ventilated_over_6h")

    # ---- linear part (log-odds per standardized unit) ----
    lin = np.zeros(n)
    lin[idx["MAGER"]] = 0.04          # mild overall rise with age
    lin[idx["BMI"]] = 0.07            # obesity -> preterm, diabetes, macrosomia, NICU
    lin[idx["PRIORLIVE"]] = 0.0
    lin[idx["PRIORDEAD"]] = 0.09      # prior stillbirth: OR ~1.7 per event
    lin[idx["PRIORTERM"]] = 0.07      # prior losses/terminations: OR ~1.1-1.2 per event
    lin[idx["RF_PDIAB"]] = 0.11       # pregestational diabetes: OR ~2.8 (RDS, prematurity)
    lin[idx["RF_PHYPE"]] = 0.13       # chronic hypertension: OR ~2.2 (iatrogenic preterm, FGR)
    lin[idx["missing__BMI"]] = 0.15   # missing data ~ poorer care / reporting
    for f in ["missing__PRIORLIVE", "missing__PRIORDEAD", "missing__PRIORTERM",
              "missing__RF_PDIAB", "missing__RF_PHYPE"]:
        lin[idx[f]] = 0.10

    # ---- hidden hinge units for non-linear (U-shaped) effects ----
    hinges = [
        # (feature, sign, threshold, output weight)
        ("MAGER", +1, 0.95, 0.35),     # advanced maternal age (>= ~35; also ART multiples)
        ("MAGER", -1, 1.30, 0.25),     # teen mothers (<= ~22)
        ("BMI", +1, 0.80, 0.12),       # obesity class II+ (>= ~33)
        ("BMI", -1, 1.20, 0.15),       # underweight (<= ~19)
        ("PRIORLIVE", +1, 2.40, 0.15), # grand multiparity (>= ~4 prior births)
        ("PRIORLIVE", -1, 0.50, 0.30), # nulliparity (value 0 -> -0.85)
    ]
    H = len(hinges)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (f, s, t, w) in enumerate(hinges):
        W1[k, idx[f]] = s
        b1[k] = -t
        W2[pos, k] = w

    W0 = np.zeros((2, n))
    W0[pos] = lin
    b = np.zeros(2)
    b[pos] = -4.0  # base rate ~1.8%

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
