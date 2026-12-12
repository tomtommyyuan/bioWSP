"""Hand-specified serum metabolite score; no learned parameters."""

import numpy as np


# Positive coefficients favor adenocarcinoma. Units are standardized log2
# abundance. These are qualitative biological priors, not published estimates.
COEFFICIENTS = {
    "Alanine": -0.20,
    "2-Ketobutyric_acid": 0.20,
    "Pyruvic_acid": 0.20,
    "Lactic_acid": 0.20,
    "Hypoxanthine": 0.20,
    "Xanthine": 0.20,
    "17-Hydroxypregnenolone_sulfate": -0.10,
    "Pregnenolone_sulfate": -0.10,
    "Dihydrothymine": -0.20,
    "Octanoylcarnitine_(C8)": -0.10,
    "Decadienoylcarnitine_(C10:2)": -0.10,
    "Decanoylcarnitine_(C10)": -0.05,
    "Octenoylcarnitine_(C8:1)": -0.10,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.10,
    "Arabinosylhypoxanthine": -0.20,
    "Kynurenine": -0.30,
    "Serotonin": -0.30,
    "Homo-L-arginine": -0.30,
    "3-Chlorotyrosine": -0.20,
    "Cyclohexaneacetic_acid": -0.20,
    "Choline_Sulfate": -0.20,
    "Trimethylamine_N-oxide": -0.20,
    "1-Methylnicotinamide": -0.20,
    "Ecgonine": 0.0,
    "Docosahexaenoic_acid_(C22:6)": -0.20,
    "Ethyl_3-oxohexanoate": -0.20,
    "Eleostearic_acid_(C18:3)": -0.20,
}


def build(features, classes):
    """Return a fixed additive score, clipping each input to [-1, 1]."""
    if len(features) != 27 or set(features) != set(COEFFICIENTS):
        raise ValueError("Expected the 27 named serum metabolites")
    if len(classes) != 2 or set(classes) != {
        "benign_nodule", "lung_adenocarcinoma"
    }:
        raise ValueError("Unexpected class names")
    c = np.array([COEFFICIENTS[f] for f in features], dtype=np.float64)
    n = len(features)
    cancer = classes.index("lung_adenocarcinoma")
    benign = classes.index("benign_nodule")
    w0 = np.zeros((2, n), dtype=np.float64)
    w0[cancer] = 0.5 * c
    w0[benign] = -0.5 * c
    # clip(x, -t, t) = x - relu(x-t) + relu(-x-t).
    w1 = np.concatenate((np.eye(n), -np.eye(n)), axis=0)
    b1 = np.full(2 * n, -1.0, dtype=np.float64)
    correction = np.concatenate((-c, c))
    w2 = np.zeros((2, 2 * n), dtype=np.float64)
    w2[cancer] = 0.5 * correction
    w2[benign] = -0.5 * correction
    b = np.zeros(2, dtype=np.float64)
    # Approximate training class log-odds; affects the threshold, not AUROC.
    b[cancer] = -0.12
    b[benign] = 0.12
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
