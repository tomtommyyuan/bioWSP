"""Fixed biological priors for CRC versus controls and advanced adenomas.

No training, file access, randomness, or participant data are used by build().
All coefficients and nonlinearities are specified below by hand.
"""

import numpy as np


# Within the ceramide family, favor C16:0 because of the plausible contribution
# of CerS6-associated remodeling. Do not assume tissue apoptosis effects give
# the direction of an extracellular, fecal ceramide measurement.
CERAMIDE_WEIGHTS = {
    "Cer(d18:1/16:0)": 0.30,
    "Cer(d18:1/20:0)": 0.16,
    "Cer(d18:1/22:0)": 0.16,
    "Cer(d18:1/23:0)": 0.16,
    "Cer(d18:1/24:0)": 0.16,
    "Cer(d18:1/24:1)+Cer(d18:2/24:0)": 0.16,
    "Cer(d18:1/18:0)": 0.10,
}

GLUCOSYLCERAMIDE_WEIGHTS = {
    "GlcCer(d18:1/22:0)": 0.30,
    "GlcCer(d18:1/24:0)": 0.30,
}

# Cholesterol storage/turnover is a weaker prior than sphingolipid remodeling.
# Dietary and omega-3-containing esters receive particularly small weights.
CHOLESTERYL_ESTER_WEIGHTS = {
    "CE(18:1)": 0.10,
    "CE(18:2)": 0.08,
    "CE(20:2)": 0.04,
    "CE(20:4)": 0.08,
    "CE(20:5)": 0.02,
    "CE(22:4)": 0.04,
    "CE(22:5)": 0.02,
    "CE(22:6)": 0.02,
}

PHOSPHATIDYLETHANOLAMINE_WEIGHTS = {
    "PE(16:0/18:1)": 0.075,
    "PE(16:0/18:2)": 0.060,
    "PE(18:1/18:2)": 0.040,
    "PE(16:0/20:4)": 0.075,
    "PE(18:2/18:2)": 0.025,
    "PE(16:0/16:1)": 0.025,
}


def build(features, classes):
    """Return the prescribed residual ReLU model, resolving inputs by name.

    Each scalar module t contributes coefficient * robust(t), where
      robust(t) = t + 0.9*relu(-t - 2) - 0.9*relu(t - 2).
    This is linear between -2 and +2, with slope 0.1 in both tails.
    Family means give families comparable influence despite different sizes.
    """
    if len(features) != 127 or len(set(features)) != len(features):
        raise ValueError("Expected 127 distinct lipid feature names")
    if len(classes) != 2 or set(classes) != {"ctrl_or_aa", "crc"}:
        raise ValueError("Expected ctrl_or_aa and crc classes")

    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    modules = []

    def species(name):
        vector = np.zeros(n, dtype=np.float64)
        vector[idx[name]] = 1.0
        return vector

    def family(prefix, exclude=()):
        members = [i for i, name in enumerate(features)
                   if name.startswith(prefix) and not name.startswith(exclude)]
        if not members:
            raise ValueError("Missing lipid family: " + str(prefix))
        vector = np.zeros(n, dtype=np.float64)
        vector[members] = 1.0 / len(members)
        return vector

    # Individually attenuate tails for the higher-priority measured species.
    for weight_table in (CERAMIDE_WEIGHTS, GLUCOSYLCERAMIDE_WEIGHTS,
                         CHOLESTERYL_ESTER_WEIGHTS,
                         PHOSPHATIDYLETHANOLAMINE_WEIGHTS):
        for name, coefficient in weight_table.items():
            modules.append((species(name), coefficient))
    modules.append((species("Cholesterol sulfate"), 0.35))

    cer = family("Cer(")
    sm = family("SM(")
    pc = family("PC(", exclude=("PC(O-", "PC(P-"))
    pe = family("PE(", exclude=("PE(O-", "PE(P-"))
    ether_pc = family(("PC(O-", "PC(P-"))
    ether_pe = family(("PE(O-", "PE(P-"))
    dg = family("DG(")
    tg = family("TG(")

    # Weak broad priors: epithelial membrane shedding and lipid turnover.
    # TG gets a small negative coefficient, given dietary/absorption ambiguity.
    # The single MG species receives zero weight for lack of a clear direction.
    modules.extend([
        (pc, 0.10),
        (sm, 0.10),
        (ether_pc, 0.05),
        (ether_pe, 0.05),
        (dg, 0.10),
        (tg, -0.15),
        # Differences of standardized family means, NOT molecular ratios.
        (cer - sm, 0.20),
        (pe - pc, 0.10),
    ])

    # Each of the 32 fixed modules needs two hidden neurons. No parameters
    # are estimated. The negative class has an identically zero logit.
    h = 2 * len(modules)
    if h > 64:
        raise ValueError("Hidden layer exceeds the task limit")
    w0 = np.zeros((2, n), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    w1 = np.zeros((h, n), dtype=np.float64)
    b1 = np.full(h, -2.0, dtype=np.float64)
    w2 = np.zeros((2, h), dtype=np.float64)
    positive = classes.index("crc")

    # The supplied 37:68 class count only sets the score's origin. It has no
    # effect on AUROC and does not imply calibrated probabilities.
    b[positive] = np.log(37.0 / 68.0)
    for k, (vector, coefficient) in enumerate(modules):
        w0[positive] += coefficient * vector
        w1[2 * k] = -vector
        w1[2 * k + 1] = vector
        w2[positive, 2 * k] = 0.9 * coefficient
        w2[positive, 2 * k + 1] = -0.9 * coefficient

    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
