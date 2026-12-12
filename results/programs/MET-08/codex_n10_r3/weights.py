"""Hand-specified, bounded additive score for the 27 serum metabolites."""

import numpy as np


# Coefficients act on the supplied standardized log2 relative abundances.
# All magnitudes and directions were specified before dev evaluation.
COEFFICIENTS = {
    "Alanine": 0.20,
    "2-Ketobutyric_acid": 0.30,
    "Pyruvic_acid": 0.50,
    "Lactic_acid": 0.60,
    "Hypoxanthine": -0.45,
    "Xanthine": -0.35,
    "17-Hydroxypregnenolone_sulfate": -0.18,
    "Pregnenolone_sulfate": -0.18,
    "Dihydrothymine": -0.15,
    "Octanoylcarnitine_(C8)": -0.24,
    "Decadienoylcarnitine_(C10:2)": -0.16,
    "Decanoylcarnitine_(C10)": -0.10,
    "Octenoylcarnitine_(C8:1)": -0.16,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.18,
    "Arabinosylhypoxanthine": -0.10,
    "Kynurenine": -0.35,
    "Serotonin": -0.30,
    "Homo-L-arginine": -0.25,
    "3-Chlorotyrosine": -0.05,
    "Cyclohexaneacetic_acid": -0.05,
    "Choline_Sulfate": -0.10,
    "Trimethylamine_N-oxide": -0.10,
    "1-Methylnicotinamide": -0.25,
    "Ecgonine": 0.0,
    "Docosahexaenoic_acid_(C22:6)": -0.18,
    "Ethyl_3-oxohexanoate": -0.05,
    "Eleostearic_acid_(C18:3)": -0.08,
}
CAP = 2.5
INTERCEPT = -0.24  # Rounded log odds of the supplied 44% training prevalence.


def build(features, classes):
    """Encode score = -0.24 + sum_j w_j * clip(x_j, -2.5, 2.5).

    Returns deterministic float64 NumPy arrays. There is no fitting, file
    access, network access, process execution, or patient-specific state.
    """
    if len(features) != len(set(features)) or set(features) != set(COEFFICIENTS):
        raise ValueError("Expected the 27 distinct named metabolites")
    if len(classes) != 2 or set(classes) != {"benign_nodule", "lung_adenocarcinoma"}:
        raise ValueError("Expected the two named nodule classes")

    w = np.array([COEFFICIENTS[name] for name in features], dtype=np.float64)
    cancer = classes.index("lung_adenocarcinoma")
    benign = classes.index("benign_nodule")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    w0[cancer] = 0.5 * w
    w0[benign] = -0.5 * w
    b = np.zeros(2, dtype=np.float64)
    b[cancer] = 0.5 * INTERCEPT
    b[benign] = -0.5 * INTERCEPT

    # x - relu(x-c) + relu(-x-c) is clip(x, -c, c).
    # Two hidden units per nonzero coefficient give H=52, within the limit.
    active = np.flatnonzero(w)
    h = 2 * len(active)
    w1 = np.zeros((h, len(features)), dtype=np.float64)
    b1 = np.full(h, -CAP, dtype=np.float64)
    w2 = np.zeros((2, h), dtype=np.float64)
    for k, j in enumerate(active):
        w1[2 * k, j] = 1.0
        w1[2 * k + 1, j] = -1.0
        w2[cancer, 2 * k] = -0.5 * w[j]
        w2[cancer, 2 * k + 1] = 0.5 * w[j]
    w2[benign] = -w2[cancer]
    return {"W0": w0, "b": b, "W1": w1, "b1": b1, "W2": w2}
