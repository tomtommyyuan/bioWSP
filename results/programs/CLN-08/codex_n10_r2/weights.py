"""Hand-written, bounded antiviral-versus-bacterial host-response score.

Every parameter is a biological choice or a fixed clipping threshold. The
builder uses only feature/class names and does no I/O, fitting, or sampling.
"""

import numpy as np


# Strong, direct antiviral effectors receive the greatest weight. All weights
# are hand chosen; module normalization depends only on available gene names.
ANTIVIRAL = {
    'IFI27': 4.0, 'IFI44L': 4.0, 'IFI44': 2.0,
    'IFIT1': 2.0, 'IFIT2': 1.0, 'IFIT3': 2.0, 'IFIT5': 0.5,
    'ISG15': 2.0, 'RSAD2': 3.0, 'MX1': 3.0, 'MX2': 1.0,
    'OAS1': 2.0, 'OAS2': 2.0, 'OAS3': 1.0, 'OASL': 2.0,
    'HERC5': 1.0, 'HERC6': 0.5, 'DDX58': 1.0, 'IFIH1': 0.75,
    'XAF1': 1.0, 'RTP4': 0.75, 'LY6E': 1.0, 'USP18': 1.0,
    'IFI6': 2.0, 'ISG20': 0.5, 'TRIM22': 0.5,
}

# Neutrophil activation, emergency granulopoiesis, and inflammatory metabolism
# complement the interferon axis. These are not exclusive to bacterial disease.
BACTERIAL = {
    'HK3': 3.0, 'IL1R2': 2.0, 'S100A12': 2.0, 'MMP8': 2.0,
    'CD177': 1.0, 'OLFM4': 1.0, 'LCN2': 1.0, 'RETN': 2.0,
    'ARG1': 1.0, 'CEACAM8': 1.0, 'TCN1': 0.5, 'LTF': 1.0,
    'DEFA4': 0.5, 'VNN1': 0.5, 'TLR5': 0.5, 'ANXA3': 0.5,
    'TNFAIP6': 1.0, 'GYG1': 1.0, 'AQP9': 1.0, 'SLC2A3': 0.5,
    'TREM1': 0.5, 'C3AR1': 0.5, 'IL1B': 0.5, 'CEBPE': 0.5,
    'MS4A3': 0.5, 'TLR2': 0.5, 'VNN2': 0.5,
}

ADAPTIVE = {
    'CD3D': 1.0, 'CD3E': 1.0, 'CD247': 1.0, 'TRAC': 1.0,
    'IL7R': 1.0, 'LTB': 1.0, 'CCR7': 1.0, 'LAX1': 1.0,
}


def _module(n_features, idx, genes):
    """Normalize fixed biological weights over the genes that are available."""
    vector = np.zeros(n_features, dtype=np.float64)
    total = sum(weight for gene, weight in genes.items() if gene in idx)
    if total:
        for gene, weight in genes.items():
            if gene in idx:
                vector[idx[gene]] = weight / total
    return vector


def build(features, classes):
    idx = {gene: i for i, gene in enumerate(features)}
    antiviral = _module(len(features), idx, ANTIVIRAL)
    bacterial = _module(len(features), idx, BACTERIAL)
    adaptive = _module(len(features), idx, ADAPTIVE)
    # Lymphocyte depletion is less specific, so give that axis a small weight.
    score = antiviral - bacterial + 0.25 * adaptive
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    w0[classes.index('viral')] = 0.5 * score
    w0[classes.index('bacterial')] = -0.5 * score
    result = {'W0': w0, 'b': np.zeros(len(classes), dtype=np.float64)}

    # clip(z, -t, t) = z - relu(z-t) + relu(-z-t).
    # Individual interferon signals saturate beyond +/-2.5 standardized units;
    # supporting modules saturate at +/-2. There are at most 56 hidden units.
    rows, biases, output = [], [], []
    for gene in ANTIVIRAL:
        if gene not in idx:
            continue
        vector = np.zeros(len(features), dtype=np.float64)
        vector[idx[gene]] = 1.0
        coefficient = antiviral[idx[gene]]
        rows.extend((vector, -vector))
        biases.extend((-2.5, -2.5))
        output.extend((-coefficient, coefficient))
    if np.any(bacterial):
        rows.extend((bacterial, -bacterial))
        biases.extend((-2.0, -2.0))
        output.extend((1.0, -1.0))
    if np.any(adaptive):
        rows.extend((adaptive, -adaptive))
        biases.extend((-2.0, -2.0))
        output.extend((-0.25, 0.25))
    if rows:
        w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
        w2[classes.index('viral')] = 0.5 * np.array(output)
        w2[classes.index('bacterial')] = -0.5 * np.array(output)
        result.update(W1=np.array(rows), b1=np.array(biases), W2=w2)
    return result
