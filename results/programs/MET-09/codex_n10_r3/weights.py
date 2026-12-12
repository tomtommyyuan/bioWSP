"""Handwritten model: score = -sum(clip(x_i, -1.5, 1.5)).

All 12 standardized metabolites receive equal depletion weights. Fixed clipping
limits each marker's influence. No parameters are estimated and no data are read.
"""

import numpy as np


NAMES = (
    "Taurine", "Azelaic acid", "Phenylacetylglutamine", "Traumatic acid",
    "9,12,13-TODEA", "12-HETE", "Monoethylhexyl phthalic acid",
    "Hypoxanthine", "Sphingosine", "5'-Methylthioadenosine",
    "Glycyl-Phenylalanine", "Niacinamide",
)


def build(features, classes):
    if len(features) != len(NAMES) or set(features) != set(NAMES):
        raise ValueError("Expected the specified 12-metabolite panel")
    if len(classes) != 2 or set(classes) != {"other", "early_gastric_cancer"}:
        raise ValueError("Expected other and early_gastric_cancer classes")

    width = len(features)
    positive = classes.index("early_gastric_cancer")
    w0 = np.zeros((2, width), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)

    # -clip(x, -1.5, 1.5) = 1.5 - relu(x+1.5) + relu(x-1.5).
    w1 = np.concatenate((np.eye(width), np.eye(width)))
    b1 = np.concatenate((np.full(width, 1.5), np.full(width, -1.5)))
    w2 = np.zeros((2, 2 * width), dtype=np.float64)
    w2[positive, :width] = -1.0
    w2[positive, width:] = 1.0
    bias[positive] = 1.5 * width
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
