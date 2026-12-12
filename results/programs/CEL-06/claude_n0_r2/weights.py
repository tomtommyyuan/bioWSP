"""Hand-written marker-gene classifier for human pancreatic islet / exocrine cell types (Baron et al. 2016).

logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)

* Linear part (W0): for each class, a weighted average of the log-normalised expression of
  well-known, specific marker genes (weights reflect how specific / reliably detected the gene is),
  scaled by LIN_SCALE.  Averaging over many markers makes the score robust to dropout.
* Hidden part: thresholded "high expression" detectors for the dominant secreted products
  (INS, GCG, SST, PPY, digestive enzymes, ...).  These genes leak into every droplet as ambient
  RNA in inDrop data, so only expression well above the ambient level (relu(x - t)) counts as evidence.
All numbers are set by hand from biological knowledge; nothing is fitted.
"""
import numpy as np

LIN_SCALE = 2.0

# class -> {gene: weight}; weights = specificity/reliability, positive evidence.
MARKERS = {
    'alpha': {
        'ARX': 2.0, 'IRX2': 2.0, 'IRX1': 1.0, 'TM4SF4': 1.5, 'LOXL4': 2.0, 'GC': 2.0,
        'DPP4': 1.0, 'CRYBA2': 1.5, 'PTPRT': 1.0, 'KCTD12': 1.0, 'TTR': 0.5, 'FEV': 0.5,
        'SLC7A2': 1.0, 'FAP': 0.5, 'PCSK2': 0.5,
    },
    'beta': {
        'IAPP': 0.5, 'MAFA': 2.0, 'NPTX2': 1.5, 'HADH': 1.5, 'G6PC2': 1.5,
        'ADCYAP1': 1.5, 'PFKFB2': 1.0, 'DLK1': 1.0, 'ERO1B': 1.0, 'NKX6-1': 1.5, 'PCSK1': 0.5,
        'PDX1': 0.5, 'SYT13': 0.5, 'GLP1R': 0.5,
    },
    'delta': {
        'HHEX': 2.0, 'LEPR': 1.5, 'BCHE': 1.5, 'RBP4': 1.0, 'GHSR': 1.0, 'CASR': 1.0,
        'POU3F1': 0.5, 'MS4A8': 0.5, 'PCSK1': 0.5, 'PDX1': 0.5,
    },
    'gamma': {
        'ETV1': 1.0, 'SLITRK6': 1.5, 'SERTM1': 1.5, 'THSD7A': 1.0, 'AQP3': 0.5,
        'MEIS2': 0.5, 'CARTPT': 0.5, 'ARX': 0.5, 'PAX6': 0.3, 'ID4': 0.3,
    },
    'acinar': {
        # the most abundant enzymes are also the main ambient contaminants -> lower linear weight
        'PRSS1': 0.4, 'CELA3A': 0.5, 'CELA3B': 0.7, 'CPA1': 0.5, 'CPA2': 1.0, 'CTRB1': 0.7,
        'CTRB2': 0.5, 'CPB1': 0.7, 'PNLIP': 0.5, 'PNLIPRP1': 1.0, 'CEL': 1.0, 'CTRC': 1.0,
        'CLPS': 0.5, 'PLA2G1B': 0.7, 'CELA2A': 0.7, 'CELA2B': 1.0, 'PRSS2': 0.4, 'PRSS3': 0.7,
        'GP2': 1.0, 'CUZD1': 1.0, 'SERPINI2': 1.0, 'KLK1': 0.7, 'SYCN': 1.0, 'RBPJL': 1.0,
        'PTF1A': 1.0, 'BHLHA15': 1.0,
    },
    'ductal': {
        'KRT19': 2.0, 'KRT7': 1.5, 'SOX9': 1.0, 'CFTR': 1.5, 'MMP7': 1.5, 'SPP1': 1.0,
        'TFF1': 1.0, 'TFF2': 0.7, 'ANXA4': 1.0, 'LCN2': 0.7, 'SERPINA3': 0.7, 'CLDN4': 1.0,
        'KRT23': 0.7, 'DEFB1': 1.0, 'CA2': 1.0, 'SLC4A4': 1.0, 'HNF1B': 0.7, 'MUC1': 0.7,
        'CXCL17': 0.7, 'PIGR': 0.7, 'LGALS4': 0.5, 'ANXA3': 1.0, 'SDC4': 0.5, 'PMEPA1': 0.5,
        'ONECUT1': 0.3, 'TACSTD2': 0.7, 'ELF3': 0.5, 'CD44': 0.3, 'KRT17': 0.5, 'CLDN1': 0.5,
    },
    'endothelial': {
        'PLVAP': 2.0, 'PECAM1': 2.0, 'VWF': 2.0, 'CDH5': 2.0, 'ESAM': 1.5, 'KDR': 1.5,
        'FLT1': 1.5, 'CD93': 1.5, 'ENG': 1.0, 'SOX18': 1.0, 'EMCN': 1.0, 'TIE1': 1.0, 'TEK': 1.0,
        'CLDN5': 1.0, 'ESM1': 0.7, 'ROBO4': 1.0, 'RAMP2': 1.0, 'CALCRL': 1.0, 'S1PR1': 0.7,
        'CD34': 1.0, 'EGFL7': 1.0, 'PODXL': 0.5, 'GJA4': 0.5, 'ACKR1': 0.5,
    },
    'stellate': {
        'COL1A1': 2.0, 'COL1A2': 2.0, 'COL3A1': 2.0, 'COL6A1': 1.0, 'COL6A2': 1.0, 'COL6A3': 1.0,
        'PDGFRB': 2.0, 'RGS5': 1.5, 'DCN': 1.0, 'LUM': 1.0, 'SFRP2': 1.0, 'ACTA2': 1.0,
        'TAGLN': 1.0, 'MYL9': 0.7, 'FN1': 0.7, 'BGN': 1.0, 'POSTN': 1.0, 'PDGFRA': 1.0,
        'THY1': 1.0, 'NDUFA4L2': 1.0, 'CSPG4': 1.0, 'COL5A1': 1.0, 'COL5A2': 1.0, 'NOTCH3': 1.0,
        'MMP2': 0.7, 'KCNJ8': 0.7, 'SPARC': 0.5, 'TIMP1': 0.3,
    },
}

# Hidden "high expression" detectors: (genes averaged, threshold, {class: weight}).
# Thresholds sit above typical ambient-RNA levels of these very abundant transcripts.
HIDDEN = [
    (['GCG'], 5.5, {'alpha': 1.5}),
    (['INS'], 6.0, {'beta': 1.5}),
    (['SST'], 5.5, {'delta': 2.0}),
    (['PPY'], 5.5, {'gamma': 2.5}),
    (['IAPP'], 4.5, {'beta': 0.5}),
    (['PRSS1', 'CELA3A', 'CPA1', 'CTRB2', 'PNLIP', 'CLPS', 'CPB1', 'CELA2A'], 4.0, {'acinar': 1.5}),
    (['KRT19', 'SPP1', 'MMP7', 'KRT7', 'TFF1', 'ANXA4'], 1.5, {'ductal': 1.5}),
    (['COL1A1', 'COL1A2', 'COL3A1', 'PDGFRB', 'RGS5', 'SPARC'], 1.5, {'stellate': 1.5}),
    (['PLVAP', 'PECAM1', 'VWF', 'CDH5', 'ESAM', 'FLT1'], 1.5, {'endothelial': 1.5}),
]


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    C, G = len(classes), len(features)
    cidx = {c: k for k, c in enumerate(classes)}

    W0 = np.zeros((C, G))
    for c, genes in MARKERS.items():
        present = {g: w for g, w in genes.items() if g in idx}
        tot = sum(present.values())
        for g, w in present.items():
            W0[cidx[c], idx[g]] += LIN_SCALE * w / tot
    b = np.zeros(C)

    H = len(HIDDEN)
    W1 = np.zeros((H, G))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for h, (genes, thr, outs) in enumerate(HIDDEN):
        present = [g for g in genes if g in idx]
        for g in present:
            W1[h, idx[g]] = 1.0 / len(present)
        b1[h] = -thr
        for c, w in outs.items():
            W2[cidx[c], h] = w

    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
