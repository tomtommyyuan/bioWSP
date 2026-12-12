import numpy as np


def build(features, classes):
    """Hand-set risk score for neonatal assisted ventilation > 6 h from antepartum variables.

    All weights are approximate conditional log-odds ratios (per standardized unit) taken
    from perinatal epidemiology; logits[0] is held at 0 and the score lives in logits[1].
    """
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("ventilated_over_6h")
    D = len(features)

    W0 = np.zeros((2, D))
    b = np.zeros(2)

    # Linear terms (log-OR per standardized unit).
    # Indicator SDs: pre-preg diabetes ~0.105 (prevalence ~1.1%), chronic HTN ~0.168 (~2.9%).
    lin = {
        "BMI": 0.12,          # obesity -> preterm, RDS, NICU (per ~6.7 kg/m2)
        "PRIORDEAD": 0.09,    # prior fetal death: logOR ~0.55 per loss * sd ~0.17
        "PRIORTERM": 0.07,    # prior other terminations: logOR ~0.1 per event * sd ~0.7
        "RF_PDIAB": 0.105,    # pregestational diabetes: OR ~2.7 -> 1.0 * 0.105
        "RF_PHYPE": 0.14,     # chronic hypertension: OR ~2.3 -> 0.83 * 0.168
        "missing__BMI": 0.15, # missing BMI: less complete prenatal care / reporting
    }
    for f, w in lin.items():
        if f in idx:
            W0[pos, idx[f]] = w

    # Nonlinear (hinge) terms through the hidden layer: (input, sign, threshold, output weight)
    hinges = [
        ("MAGER", +1.0, 0.95, 0.35),    # advanced maternal age (> ~35 y), rising
        ("MAGER", -1.0, 1.50, 0.25),    # teenage mother (< ~20 y)
        ("BMI", +1.0, 0.90, 0.08),      # extra risk for severe obesity (> ~33)
        ("BMI", -1.0, 1.30, 0.25),      # underweight (< ~18.5)
        ("PRIORLIVE", +1.0, 1.50, 0.12),  # grand multiparity
        ("PRIORLIVE", -1.0, 0.50, 0.20),  # nulliparity (std -0.85 -> 0.35 * 0.2 = 0.07)
    ]
    H = len(hinges)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (f, s, t, w) in enumerate(hinges):
        W1[h, idx[f]] = s
        b1[h] = -t
        W2[pos, h] = w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
