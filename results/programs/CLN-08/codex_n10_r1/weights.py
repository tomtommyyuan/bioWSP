"""Hand-written whole-blood viral versus bacterial response score.

Score = 0.5 * antiviral_effectors + 0.5 * diagnostic_markers - bacterial_response.
Each module is a weighted average of available, standardized gene expressions.
All coefficients are fixed constants; build uses only feature and class names.
"""

import numpy as np


# Specific antiviral effectors receive more weight than general IFN regulators.
ANTIVIRAL = {
    'IFI27': 2.0,
    'IFI44L': 2.0,
    'RSAD2': 1.5,
    'IFIT1': 1.5,
    'ISG15': 1.5,
    'MX1': 1.5,
    'IFI44': 1.0,
    'IFI6': 1.0,
    'IFIT2': 1.0,
    'IFIT3': 1.0,
    'OAS1': 1.0,
    'OAS2': 1.0,
    'OAS3': 1.0,
    'OASL': 1.0,
    'USP18': 1.0,
    'HERC5': 1.0,
    'MX2': 0.75,
    'DDX58': 0.75,
    'IFIH1': 0.75,
    'RTP4': 0.75,
    'XAF1': 0.5,
    'TRIM22': 0.5,
    'LY6E': 0.5,
    'EIF2AK2': 0.5,
}

# Complementary granulocyte activation / emergency granulopoiesis evidence.
# Activation and immature-granulocyte markers outweigh abundance markers.
BACTERIAL = {
    'IL1R2': 1.5,
    'MMP8': 1.5,
    'S100A12': 1.5,
    'LCN2': 1.0,
    'RETN': 1.0,
    'CD177': 1.0,
    'OLFM4': 1.0,
    'ARG1': 1.0,
    'HK3': 1.0,
    'TNFAIP6': 0.75,
    'CAMP': 0.75,
    'LTF': 0.75,
    'S100A9': 0.5,
    'S100A8': 0.5,
    'CEACAM8': 0.5,
    'TLR5': 0.5,
}


def build(features, classes):
    """Return logits whose viral-minus-bacterial contrast is the module score."""
    idx = {gene: i for i, gene in enumerate(features)}
    score = np.zeros(len(features), dtype=np.float64)
    for genes, strength in (
        (ANTIVIRAL, 0.5),
        ({'IFI27': 1.0, 'IFI44L': 1.0}, 0.5),
        (BACTERIAL, -1.0),
    ):
        total = sum(weight for gene, weight in genes.items() if gene in idx)
        if total:
            for gene, weight in genes.items():
                if gene in idx:
                    score[idx[gene]] += strength * weight / total

    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    w0[classes.index('viral')] = score / 2.0
    w0[classes.index('bacterial')] = -score / 2.0
    return {'W0': w0, 'b': np.zeros(len(classes), dtype=np.float64)}
