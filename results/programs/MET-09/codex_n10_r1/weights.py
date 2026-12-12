"""Hand-written serum-metabolite scoring rules; no fitted parameters."""

import numpy as np


def build(features, classes):
    # Pool broad depletion, capping high concentrations at +1 standardized unit
    # so a single elevated marker cannot dominate the combined evidence.
    effects = {
        "Taurine": -1.00,
        "Azelaic acid": -1.00,
        "Phenylacetylglutamine": -1.00,
        "Traumatic acid": -1.00,
        "9,12,13-TODEA": -1.00,
        "12-HETE": -1.00,
        "Monoethylhexyl phthalic acid": -0.25,
        "Hypoxanthine": -1.00,
        "Sphingosine": -1.00,
        "5'-Methylthioadenosine": -1.00,
        "Glycyl-Phenylalanine": -1.00,
        "Niacinamide": -1.00,
    }
    w = np.array([effects[f] for f in features], dtype=float)
    W0 = np.zeros((len(classes), len(features)), dtype=float)
    positive = classes.index("early_gastric_cancer")
    W0[positive] = w
    b = np.zeros(len(classes), dtype=float)
    # min(x, 1) = x - relu(x - 1).
    n = len(features)
    W1 = np.eye(n, dtype=float)
    b1 = -np.ones(n, dtype=float)
    W2 = np.zeros((len(classes), n), dtype=float)
    W2[positive] = -w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
