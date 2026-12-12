"""Hand-written serum cachexia ranking model; no trained parameters.

The score combines amino-acid release, muscle turnover and weaker energy /
inflammation priors. Each contributing standardized input saturates at +/-2.
"""

import numpy as np


# Each coefficient is an a priori contribution per standardized concentration.
# pi-methylhistidine is primarily dietary; tau-methylhistidine also reflects
# myofibrillar turnover. Neither is a specific diagnostic marker on its own.
MUSCLE = {
    'tau-Methylhistidine': 0.65,
    'pi-Methylhistidine': -0.10,
    'Creatine': 0.45,
    'Creatinine': -0.65,
}

# Proteolysis can increase circulating amino acids when their release exceeds
# consumption. Tryptophan and histidine have separate inflammation priors;
# glutamine can be consumed by tumour, immune cells and gluconeogenesis.
RELEASE = {
    'Isoleucine': 0.20,
    'Leucine': 0.20,
    'Valine': 0.20,
    'Histidine': -0.30,
    'Tryptophan': -0.35,
    'Glutamine': -0.15,
    'Alanine': 0.25,
    'Glycine': 0.10,
    'Serine': 0.05,
    'Threonine': 0.10,
    'Lysine': 0.10,
    'Asparagine': 0.05,
    'Tyrosine': 0.20,
}

ENERGY = {
    '3-Hydroxybutyrate': 0.25,
    'Acetone': 0.15,
    'Adipate': 0.10,
    'O-Acetylcarnitine': 0.15,
    'Carnitine': -0.10,
    'Lactate': 0.35,
    'Pyruvate': 0.10,
    'Citrate': -0.15,
}

STRESS = {
    'Quinolinate': 0.15,
    '2-Aminobutyrate': 0.10,
    'Pyroglutamate': 0.10,
    'Hypoxanthine': 0.10,
}

def build(features, classes):
    """Return deterministic weights in the supplied feature and class order."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError('Feature names must be unique')
    if len(classes) != 2 or set(classes) != {'not_wasting', 'wasting'}:
        raise ValueError('Expected the two task classes')

    # Fasting, intake, processing and comorbidities make the energy/stress
    # signals less specific to wasting, hence their smaller group weights.
    groups = ((MUSCLE, 1.0), (RELEASE, 1.0),
              (ENERGY, 0.25), (STRESS, 0.5))
    w = np.zeros(len(features), dtype=np.float64)
    for group, multiplier in groups:
        for name, coefficient in group.items():
            if name not in idx:
                raise ValueError('Missing required feature: ' + name)
            w[idx[name]] += multiplier * coefficient

    # This prior changes the decision threshold, never the AUROC ranking.
    intercept = np.log(31.0 / 16.0)
    signs = np.array([1.0 if c == 'wasting' else -1.0 for c in classes])
    result = {'W0': 0.5 * signs[:, None] * w[None, :],
              'b': 0.5 * signs * intercept}

    active = np.flatnonzero(w)
    h = 2 * len(active)
    if h > 64:
        raise ValueError('Too many bounded features')
    w1 = np.zeros((h, len(features)), dtype=np.float64)
    b1 = np.full(h, -2.0, dtype=np.float64)
    correction = np.zeros(h, dtype=np.float64)
    for k, j in enumerate(active):
        # clip(x,-2,2) = x - relu(x-2) + relu(-x-2).
        w1[2 * k, j] = 1.0
        w1[2 * k + 1, j] = -1.0
        correction[2 * k] = -w[j]
        correction[2 * k + 1] = w[j]
    result.update(W1=w1, b1=b1,
                  W2=0.5 * signs[:, None] * correction[None, :])
    return result
