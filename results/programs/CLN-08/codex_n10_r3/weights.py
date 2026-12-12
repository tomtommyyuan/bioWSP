"""Hand-set blood host-response score; no learned parameters.

Positive evidence is a coordinated type-I/III interferon response. Negative
evidence is neutrophil activation, emergency granulopoiesis and IL-1 signaling.
Every coefficient is a biological prior on a standardized gene measurement.

score = weighted_mean(clip(antiviral_genes, -3, 3))
        - 0.6 * weighted_mean(clip(bacterial_genes, -3, 3))

This ranks samples; it is not a calibrated probability or clinical diagnostic.
"""

import numpy as np


# Canonical antiviral-response biomarkers get the greatest weight.
# Within a module, normalization prevents gene-list length from setting its scale.
ANTIVIRAL = {
    'IFI27': 3.0,
    'IFI44L': 3.0,
    'RSAD2': 2.0,
    'IFIT1': 2.0,
    'IFIT3': 2.0,
    'MX1': 2.0,
    'OAS1': 1.5,
    'OAS2': 1.5,
    'IFI44': 1.5,
    'IFI6': 1.5,
    'ISG15': 1.5,
    'USP18': 1.0,
}

# Avoid FCGR1A/B: they are also induced by interferon, including in viral illness.
# Granule genes are evidence of a bacterial response, but also track severity.
BACTERIAL = {
    'IL1R2': 2.0,
    'IL1RN': 1.0,
    'S100A12': 1.5,
    'MMP8': 1.5,
    'LCN2': 1.0,
    'OLFM4': 1.0,
    'CD177': 1.0,
    'RETN': 1.5,
    'HK3': 2.0,
    'CEACAM8': 0.5,
}


def build(features, classes):
    """Return a deterministic model, resolving both genes and classes by name."""
    index = {name: i for i, name in enumerate(features)}
    viral = classes.index('viral')
    bacterial = classes.index('bacterial')
    n_features = len(features)
    n_classes = len(classes)
    coefficients = {}
    for module, strength in ((ANTIVIRAL, 1.0), (BACTERIAL, -0.6)):
        present = {g: weight for g, weight in module.items() if g in index}
        total = sum(present.values())
        if total:
            for gene, weight in present.items():
                coefficients[index[gene]] = strength * weight / total

    w0 = np.zeros((n_classes, n_features), dtype=np.float64)
    bias = np.zeros(n_classes, dtype=np.float64)
    if not coefficients:
        return {'W0': w0, 'b': bias}

    # clip(x, -3, 3) = x + relu(-x - 3) - relu(x - 3).
    # Twenty-two genes need forty-four units, within the sixty-four-unit limit.
    # Clipping limits the influence of an extreme probe or residual batch error.
    h = 2 * len(coefficients)
    w1 = np.zeros((h, n_features), dtype=np.float64)
    b1 = np.full(h, -3.0, dtype=np.float64)
    w2 = np.zeros((n_classes, h), dtype=np.float64)
    for k, (column, coefficient) in enumerate(coefficients.items()):
        w0[viral, column] = coefficient / 2.0
        w0[bacterial, column] = -coefficient / 2.0
        w1[2 * k, column] = -1.0
        w1[2 * k + 1, column] = 1.0
        w2[viral, 2 * k] = coefficient / 2.0
        w2[viral, 2 * k + 1] = -coefficient / 2.0
        w2[bacterial, 2 * k] = -coefficient / 2.0
        w2[bacterial, 2 * k + 1] = coefficient / 2.0
    return {'W0': w0, 'b': bias, 'W1': w1, 'b1': b1, 'W2': w2}
