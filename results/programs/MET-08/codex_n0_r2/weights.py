"""Fixed biological priors for the serum-metabolite nodule task.

All coefficients are hand specified. No observations, fitting, file access,
network access, or processes are used by build().
"""

import numpy as np


# Contributions to the adenocarcinoma-minus-benign score per standardized
# feature unit. Correlated metabolites share a modest pathway contribution.
# Zero means that the serum direction or compound identity is too uncertain.
_COEFFICIENTS = {
    "Alanine": 0.20,
    "2-Ketobutyric_acid": 0.20,
    "Pyruvic_acid": 0.50,
    "Lactic_acid": 0.35,
    "Hypoxanthine": 0.16,
    "Xanthine": 0.12,
    "17-Hydroxypregnenolone_sulfate": -0.08,
    "Pregnenolone_sulfate": -0.08,
    "Dihydrothymine": 0.06,
    "Octanoylcarnitine_(C8)": -0.16,
    "Decadienoylcarnitine_(C10:2)": -0.10,
    "Decanoylcarnitine_(C10)": -0.07,
    "Octenoylcarnitine_(C8:1)": -0.10,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.12,
    "Arabinosylhypoxanthine": 0.0,
    "Kynurenine": 0.30,
    "Serotonin": -0.10,
    "Homo-L-arginine": -0.10,
    "3-Chlorotyrosine": 0.0,
    "Cyclohexaneacetic_acid": 0.0,
    "Choline_Sulfate": 0.0,
    "Trimethylamine_N-oxide": 0.0,
    "1-Methylnicotinamide": 0.08,
    "Ecgonine": 0.0,
    "Docosahexaenoic_acid_(C22:6)": -0.10,
    "Ethyl_3-oxohexanoate": 0.0,
    "Eleostearic_acid_(C18:3)": 0.0,
}

_CLIP = 2.5


def build(features, classes):
    """Encode a bounded additive score in the specified residual ReLU model.

    score(x) = log(136 / 170) + sum_j c_j * clip(x_j, -2.5, 2.5)

    The class prior uses the counts supplied in TASK.md; it affects the zero
    threshold but does not affect ranking. Array positions follow the supplied
    names, including if either list is reordered.
    """
    features = list(features)
    classes = list(classes)
    if len(features) != len(_COEFFICIENTS) or set(features) != set(_COEFFICIENTS):
        raise ValueError("Expected the 27 distinct metabolite names from the task")
    if len(classes) != 2 or set(classes) != {
        "benign_nodule", "lung_adenocarcinoma"
    }:
        raise ValueError("Expected the benign_nodule and lung_adenocarcinoma classes")

    coef = np.array([_COEFFICIENTS[name] for name in features], dtype=np.float64)
    active = np.flatnonzero(coef)
    # Two ReLUs per active feature implement clipping exactly:
    # clip(x, -t, t) = x - relu(x - t) + relu(-x - t).
    width = 2 * len(active)
    W1 = np.zeros((width, len(features)), dtype=np.float64)
    b1 = np.full(width, -_CLIP, dtype=np.float64)
    hidden_score = np.zeros(width, dtype=np.float64)
    for k, j in enumerate(active):
        W1[2 * k, j] = 1.0
        W1[2 * k + 1, j] = -1.0
        hidden_score[2 * k] = -coef[j]
        hidden_score[2 * k + 1] = coef[j]

    # Center the two logits without changing their difference.
    class_sign = np.array(
        [0.5 if name == "lung_adenocarcinoma" else -0.5 for name in classes],
        dtype=np.float64,
    )
    return {
        "W0": class_sign[:, None] * coef[None, :],
        "b": class_sign * np.log(136.0 / 170.0),
        "W1": W1,
        "b1": b1,
        "W2": class_sign[:, None] * hidden_score[None, :],
    }
