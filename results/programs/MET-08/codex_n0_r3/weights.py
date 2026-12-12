"""Fixed biological priors for serum metabolites; no learned parameters.

The malignant-minus-benign logit is
    -0.2231435513142097 + sum_j weight[j] * clip(x[j], -2.5, 2.5).
The ReLU branch implements the clipping exactly.
"""

import numpy as np


# Coefficients refer to standardized log abundances, not concentrations.
# Positive coefficients favor lung adenocarcinoma. These directions and
# magnitudes are hypotheses, not effects estimated from the study.
_COEFFICIENTS = {
    # Glycolysis and associated amino-acid / redox metabolism.
    "Alanine": 0.30,
    "2-Ketobutyric_acid": 0.25,
    "Pyruvic_acid": 0.65,
    "Lactic_acid": 0.60,
    # Purine turnover; the shared pathway receives a limited total weight.
    "Hypoxanthine": 0.50,
    "Xanthine": 0.40,
    # Weak endocrine and pyrimidine-catabolism priors.
    "17-Hydroxypregnenolone_sulfate": -0.15,
    "Pregnenolone_sulfate": -0.15,
    "Dihydrothymine": 0.10,
    # A modest, distributed prior for lower circulating acylcarnitines.
    # C10 receives less weight because of its unusually broad log scale.
    "Octanoylcarnitine_(C8)": -0.25,
    "Decadienoylcarnitine_(C10:2)": -0.15,
    "Decanoylcarnitine_(C10)": -0.10,
    "Octenoylcarnitine_(C8:1)": -0.15,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.15,
    "Arabinosylhypoxanthine": 0.0,
    # Tryptophan catabolism / immune signaling, with weaker related priors.
    "Kynurenine": 0.50,
    "Serotonin": -0.15,
    "Homo-L-arginine": -0.15,
    # Uncertain identity, nonspecific exposure, or ambiguous direction.
    "3-Chlorotyrosine": 0.0,
    "Cyclohexaneacetic_acid": 0.0,
    "Choline_Sulfate": 0.0,
    "Trimethylamine_N-oxide": 0.0,
    # Weak NAD-metabolism and lipid-remodeling priors.
    "1-Methylnicotinamide": 0.15,
    "Ecgonine": 0.0,
    "Docosahexaenoic_acid_(C22:6)": -0.15,
    "Ethyl_3-oxohexanoate": 0.0,
    "Eleostearic_acid_(C18:3)": 0.0,
}

_CAP = 2.5
# log(136 / 170), using only the class counts supplied in TASK.md.
_PRIOR_LOG_ODDS = -0.2231435513142097


def build(features, classes):
    """Return fresh numpy arrays in the caller's feature and class order."""
    if len(features) != 27 or len(set(features)) != 27:
        raise ValueError("Expected 27 distinct metabolite names")
    if set(features) != set(_COEFFICIENTS):
        raise ValueError("Metabolite names do not match the specified panel")
    if len(classes) != 2 or set(classes) != {
        "benign_nodule", "lung_adenocarcinoma"
    }:
        raise ValueError("Expected the two specified diagnostic classes")

    benign = classes.index("benign_nodule")
    malignant = classes.index("lung_adenocarcinoma")
    coefficients = np.array([_COEFFICIENTS[f] for f in features], dtype=np.float64)
    active = np.flatnonzero(coefficients)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W0[malignant] = coefficients / 2.0
    W0[benign] = -coefficients / 2.0
    b = np.zeros(2, dtype=np.float64)
    b[malignant] = _PRIOR_LOG_ODDS / 2.0
    b[benign] = -_PRIOR_LOG_ODDS / 2.0

    W1 = np.zeros((2 * len(active), len(features)), dtype=np.float64)
    b1 = np.full(2 * len(active), -_CAP, dtype=np.float64)
    W2 = np.zeros((2, 2 * len(active)), dtype=np.float64)
    for k, j in enumerate(active):
        upper, lower = 2 * k, 2 * k + 1
        # clip(x, -c, c) = x - relu(x-c) + relu(-x-c).
        W1[upper, j] = 1.0
        W1[lower, j] = -1.0
        W2[malignant, upper] = -coefficients[j] / 2.0
        W2[malignant, lower] = coefficients[j] / 2.0
        W2[benign, upper] = coefficients[j] / 2.0
        W2[benign, lower] = -coefficients[j] / 2.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
