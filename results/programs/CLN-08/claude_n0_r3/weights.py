"""Hand-set linear viral-vs-bacterial score from whole-blood expression (no fitting).

score = 1.0 * weighted mean z(type-I interferon / viral module)
      - 0.7 * weighted mean z(bacterial / neutrophil-activation module)
      + bias

The model is linear on purpose: any per-gene constant offset left over from the batch
correction only adds a constant to every test patient's score, so the ranking (AUPRC/AUROC)
is unaffected.
"""
import numpy as np

# Type-I interferon-stimulated genes (higher in viral infection), plus Sweeney's viral-side
# genes JUP and LAX1. Relative weights within the module.
VIRAL = {
    'IFI27': 2.0, 'IFI44L': 1.5, 'RSAD2': 1.5, 'ISG15': 1.2, 'IFI44': 1.2, 'MX1': 1.0,
    'OAS1': 1.0, 'OAS2': 1.0, 'OAS3': 1.0, 'OASL': 1.0, 'IFIT1': 1.0, 'IFIT3': 1.0,
    'IFIT2': 0.6, 'IFIT5': 0.6, 'IFI6': 1.0, 'HERC5': 1.0, 'HERC6': 0.7, 'SIGLEC1': 1.0,
    'LY6E': 0.8, 'XAF1': 0.8, 'USP18': 0.8, 'SERPING1': 0.6, 'LAMP3': 0.7, 'RTP4': 0.7,
    'SPATS2L': 0.5, 'OTOF': 0.6, 'DDX60': 0.6, 'EIF2AK2': 0.5, 'MX2': 0.7, 'CMPK2': 0.8,
    'EPSTI1': 0.8, 'SAMD9L': 0.5, 'JUP': 0.7, 'LAX1': 0.7,
}

# Bacterial side: Sweeney's bacterial-side genes (HK3, TNIP1, GPAA1, CTSB), neutrophil
# activation / acute-phase genes and immature-granulocyte (left-shift) granule genes.
BACTERIAL = {
    'HK3': 1.0, 'TNIP1': 0.8, 'GPAA1': 0.6, 'CTSB': 0.6,
    'CD177': 1.0, 'MMP8': 1.0, 'MMP9': 0.8, 'ARG1': 0.8, 'ANXA3': 0.8, 'IL1R2': 0.8,
    'HP': 0.8, 'LCN2': 0.8, 'OLFM4': 0.7, 'LTF': 0.7, 'CEACAM8': 0.7, 'DEFA4': 0.5,
    'TCN1': 0.6, 'S100A12': 0.7, 'KCNJ15': 0.6, 'PFKFB2': 0.5, 'ORM1': 0.6, 'VNN1': 0.5,
    'CAMP': 0.4, 'CEACAM6': 0.4, 'ELANE': 0.3, 'MPO': 0.3, 'BPI': 0.5,
}

W_VIRAL = 1.0
W_BACT = 0.7
BIAS = 0.25  # training-mean patient is 62% viral; midpoint of class means sits slightly below 0


def _module(idx, genes, n):
    w = np.zeros(n)
    present = {g: v for g, v in genes.items() if g in idx}
    tot = sum(present.values())
    for g, v in present.items():
        w[idx[g]] = v / tot
    return w


def build(features, classes):
    n = len(features)
    idx = {g: i for i, g in enumerate(features)}
    s = W_VIRAL * _module(idx, VIRAL, n) - W_BACT * _module(idx, BACTERIAL, n)
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((2, n))
    W0[ci['viral']] = s / 2
    W0[ci['bacterial']] = -s / 2
    b = np.zeros(2)
    b[ci['viral']] = BIAS / 2
    b[ci['bacterial']] = -BIAS / 2
    return {'W0': W0, 'b': b}
