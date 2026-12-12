"""Hand-set, bounded serum-metabolite evidence for early adenocarcinoma.

All coefficients are biological priors, not estimates from patient data.
The ReLU layer implements per-feature clipping at +/-2.5 training SDs.
"""

import numpy as np


# Contribution to the malignant-minus-benign score per standardized unit.
# Related metabolites share a pathway's influence; these are not independent
# estimates of diagnostic effect sizes. Zero explicitly denotes abstention.
_EVIDENCE = {
    # Glycolysis and associated carbon/redox metabolism. Alanine's circulating
    # direction is especially uncertain, so it receives only a small weight.
    "Alanine": 0.10,
    "2-Ketobutyric_acid": 0.20,
    "Pyruvic_acid": 0.35,
    "Lactic_acid": 0.50,
    # Purine turnover: modest positive evidence, shared across the two bases.
    "Hypoxanthine": 0.30,
    "Xanthine": 0.20,
    # Weak endocrine priors; age, sex and adrenal physiology are confounders.
    "17-Hydroxypregnenolone_sulfate": -0.06,
    "Pregnenolone_sulfate": -0.06,
    "Dihydrothymine": 0.08,
    # Tentative depletion of circulating medium-chain acylcarnitines. Treat
    # these as one pathway, with less weight on putative identities and the
    # unusually dispersed C10 measurement.
    "Octanoylcarnitine_(C8)": -0.22,
    "Decadienoylcarnitine_(C10:2)": -0.12,
    "Decanoylcarnitine_(C10)": -0.08,
    "Octenoylcarnitine_(C8:1)": -0.12,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.16,
    "Arabinosylhypoxanthine": 0.0,
    # Immune-associated tryptophan catabolism. Serum serotonin is influenced
    # strongly by platelets, so its opposite-direction contribution is small.
    "Kynurenine": 0.40,
    "Serotonin": -0.12,
    "Homo-L-arginine": -0.12,
    "3-Chlorotyrosine": 0.0,
    "Cyclohexaneacetic_acid": 0.0,
    "Choline_Sulfate": 0.0,
    # Diet, microbiome and renal clearance make a cancer-specific TMAO sign
    # too uncertain to assert for this population.
    "Trimethylamine_N-oxide": 0.0,
    "1-Methylnicotinamide": 0.16,
    "Ecgonine": 0.0,
    "Docosahexaenoic_acid_(C22:6)": -0.12,
    "Ethyl_3-oxohexanoate": 0.0,
    "Eleostearic_acid_(C18:3)": 0.0,
}

_CAP = 2.5


def build(features, classes):
    """Return fixed numpy parameters, respecting the supplied name order.

    score(x) = log(136 / 170) + sum_j w[j] * clip(x[j], -2.5, 2.5).
    Neither the reference-serum ratios nor the unlabeled training summaries
    are interpreted as malignant-versus-benign effect sizes.
    """
    features = list(features)
    classes = list(classes)
    if len(features) != len(_EVIDENCE) or set(features) != set(_EVIDENCE):
        raise ValueError("Expected the 27 distinct task metabolite names")
    if len(classes) != 2 or set(classes) != {
        "benign_nodule", "lung_adenocarcinoma"
    }:
        raise ValueError("Expected benign_nodule and lung_adenocarcinoma")

    benign = classes.index("benign_nodule")
    malignant = classes.index("lung_adenocarcinoma")
    w = np.array([_EVIDENCE[name] for name in features], dtype=np.float64)
    active = np.flatnonzero(w)
    n_active = len(active)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W0[malignant] = 0.5 * w
    W0[benign] = -0.5 * w

    # This supplied prevalence only sets the zero-score decision threshold;
    # it has no effect on ranking and does not establish calibration.
    prior_log_odds = np.log(136.0 / 170.0)
    b = np.zeros(2, dtype=np.float64)
    b[malignant] = 0.5 * prior_log_odds
    b[benign] = -0.5 * prior_log_odds

    # clip(x, -c, c) = x - relu(x-c) + relu(-x-c).
    # Two hidden units per nonzero coefficient: H = 38, below the limit of 64.
    W1 = np.zeros((2 * n_active, len(features)), dtype=np.float64)
    rows = np.arange(n_active)
    W1[rows, active] = 1.0
    W1[n_active + rows, active] = -1.0
    b1 = np.full(2 * n_active, -_CAP, dtype=np.float64)

    correction = np.concatenate((-w[active], w[active]))
    W2 = np.zeros((2, 2 * n_active), dtype=np.float64)
    W2[malignant] = 0.5 * correction
    W2[benign] = -0.5 * correction

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
