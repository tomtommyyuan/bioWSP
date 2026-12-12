import numpy as np

# Hand-written marker genes per class with weights (from pancreas biology knowledge).
# Hormone genes carry the most weight for the endocrine classes; every class has a set of
# specific secondary markers that are not abundant enough to leak much as ambient RNA.

ENDO_COMMON = {'CHGA': 0.1, 'CHGB': 0.1, 'SCG2': 0.05, 'SCG5': 0.05, 'PCSK1N': 0.05, 'SCGN': 0.05}

MARKERS = {
    'alpha': {
        'GCG': 1.0, 'TTR': 0.15, 'IRX2': 0.3, 'ARX': 0.3, 'LOXL4': 0.3, 'DPP4': 0.2, 'GC': 0.3,
        'TM4SF4': 0.15, 'CRYBA2': 0.2, 'FEV': 0.1, 'KCTD12': 0.1, 'PTGER3': 0.15, 'SMARCA1': 0.1,
        'F10': 0.15, 'IRX1': 0.15, 'FAP': 0.1, 'PLCE1': 0.1,
    },
    'beta': {
        'INS': 1.0, 'IAPP': 0.25, 'MAFA': 0.3, 'NPTX2': 0.25, 'HADH': 0.2, 'DLK1': 0.2, 'PCSK1': 0.15,
        'ADCYAP1': 0.25, 'G6PC2': 0.25, 'ERO1LB': 0.2, 'ERO1B': 0.2, 'PFKFB2': 0.15, 'NKX6-1': 0.25,
        'PDX1': 0.15, 'SAMD11': 0.15, 'SYT13': 0.05, 'TSPAN1': 0.0, 'GSN': 0.0, 'PRUNE2': 0.1,
        'SLC2A2': 0.15, 'MAFB': 0.0,
    },
    'delta': {
        'SST': 1.0, 'HHEX': 0.35, 'LEPR': 0.25, 'RBP4': 0.25, 'BCHE': 0.25, 'PRG4': 0.15, 'CASR': 0.15,
        'GHSR': 0.25, 'UNC5B': 0.15, 'LY6H': 0.1, 'POU3F1': 0.15, 'PCP4': 0.1, 'RGS2': 0.0,
    },
    'gamma': {
        'PPY': 1.0, 'SERTM1': 0.25, 'ETV1': 0.15, 'CARTPT': 0.15, 'AQP3': 0.15, 'THSD7A': 0.15,
        'ID4': 0.1, 'SLITRK6': 0.25, 'ARX': 0.05, 'MEIS2': 0.1, 'PAX6': 0.05, 'ENTPD2': 0.1,
        'FXYD2': 0.0,
    },
    'acinar': {
        'PRSS1': 0.15, 'PRSS2': 0.1, 'PRSS3': 0.1, 'CPA1': 0.15, 'CPA2': 0.15, 'CELA3A': 0.15,
        'CELA3B': 0.15, 'CTRB1': 0.15, 'CTRB2': 0.15, 'PNLIP': 0.15, 'CEL': 0.15, 'CLPS': 0.1,
        'PLA2G1B': 0.1, 'CTRC': 0.15, 'SYCN': 0.1, 'GP2': 0.1, 'CPB1': 0.15, 'CUZD1': 0.1,
        'RBPJL': 0.1, 'PNLIPRP1': 0.1, 'PNLIPRP2': 0.1, 'KLK1': 0.05, 'SERPINI2': 0.1,
        'AQP12A': 0.1, 'CELA2A': 0.15, 'CELA2B': 0.1, 'PTF1A': 0.1, 'BHLHA15': 0.1,
    },
    'ductal': {
        'KRT19': 0.25, 'KRT7': 0.2, 'CFTR': 0.25, 'SOX9': 0.15, 'MMP7': 0.2, 'SPP1': 0.15, 'TFF1': 0.1,
        'ANXA4': 0.15, 'LGALS4': 0.1, 'SERPINA3': 0.1, 'CLDN4': 0.1, 'KRT23': 0.1, 'ONECUT2': 0.1,
        'SLC4A4': 0.15, 'CA2': 0.1, 'TACSTD2': 0.15, 'CLDN1': 0.1, 'DEFB1': 0.1, 'MUC1': 0.1,
        'BICC1': 0.1, 'KRT8': 0.05, 'KRT18': 0.05, 'CXCL17': 0.05, 'LCN2': 0.05, 'AMBP': 0.1,
        'SCTR': 0.1, 'HNF1B': 0.1, 'CD24': 0.05,
    },
    'endothelial': {
        'PECAM1': 0.2, 'PLVAP': 0.2, 'VWF': 0.2, 'CD93': 0.15, 'ESAM': 0.15, 'KDR': 0.15, 'FLT1': 0.15,
        'SOX18': 0.1, 'ENG': 0.1, 'CDH5': 0.15, 'EMCN': 0.1, 'RAMP2': 0.1, 'CLDN5': 0.1, 'ESM1': 0.1,
        'CD34': 0.1, 'EGFL7': 0.1, 'ROBO4': 0.1, 'TIE1': 0.1, 'SOX17': 0.05, 'PASK': 0.05,
        'S1PR1': 0.05, 'ACVRL1': 0.1, 'NOTCH4': 0.05, 'TEK': 0.05,
    },
    'stellate': {
        'COL1A1': 0.2, 'COL1A2': 0.2, 'COL3A1': 0.2, 'PDGFRB': 0.15, 'RGS5': 0.1, 'SFRP2': 0.1,
        'BGN': 0.1, 'DCN': 0.1, 'LUM': 0.1, 'COL6A1': 0.1, 'COL6A2': 0.1, 'THY1': 0.1,
        'PDGFRA': 0.1, 'TAGLN': 0.1, 'MYL9': 0.05, 'ACTA2': 0.1, 'NDUFA4L2': 0.05, 'FN1': 0.05,
        'TIMP3': 0.05, 'COL5A1': 0.1, 'POSTN': 0.1, 'MMP2': 0.1, 'COL4A1': 0.05, 'SPARC': 0.05,
        'COL6A3': 0.1, 'PDGFRL': 0.05, 'FABP4': 0.0,
    },
}

# ARX is shared by alpha and PP (gamma) cells.
MARKERS['alpha']['ARX'] = 0.15
MARKERS['gamma']['ARX'] = 0.15

# Strong non-endocrine identity genes (not ambient-prone) count against the endocrine classes.
NON_ENDO_PENALTY = {g: -0.1 for g in ['COL1A1', 'COL1A2', 'COL3A1', 'PECAM1', 'PLVAP', 'VWF',
                                       'KRT19', 'CFTR', 'MMP7', 'KRT7']}
for c in ['alpha', 'beta', 'delta', 'gamma']:
    for g, w in list(ENDO_COMMON.items()) + list(NON_ENDO_PENALTY.items()):
        MARKERS[c][g] = MARKERS[c].get(g, 0.0) + w

# Hormones and the most abundant acinar enzymes leak into every droplet as ambient RNA, so
# their linear weight is kept small and most of their evidence enters through thresholded
# hidden units: relu(level - T) only fires at levels far above the ambient background.
HORMONE_LINEAR = 0.15
HORMONE_T = 5.5
HORMONE_OUT = 1.2
# Non-endocrine marker sets are scaled up a bit relative to the endocrine ones.
CLASS_SCALE = {'ductal': 1.3, 'endothelial': 1.2, 'stellate': 1.2}
for c, s in CLASS_SCALE.items():
    MARKERS[c] = {g: w * s for g, w in MARKERS[c].items()}
HORMONES = {'alpha': 'GCG', 'beta': 'INS', 'delta': 'SST', 'gamma': 'PPY'}
for c, g in HORMONES.items():
    MARKERS[c][g] = HORMONE_LINEAR

ACINAR_ABUNDANT = ['PRSS1', 'PRSS2', 'CPA1', 'CELA3A', 'CELA3B', 'CTRB1', 'CTRB2', 'PNLIP', 'CLPS',
                   'CPB1', 'CEL', 'PLA2G1B', 'CELA2A']
for g in ACINAR_ABUNDANT:
    MARKERS['acinar'][g] = 0.05
ACINAR_T = 5.0
# Ductal identity genes (not ambient-prone) count against acinar.
for g in ['KRT19', 'CFTR', 'MMP7', 'KRT7', 'SLC4A4', 'TFF1']:
    MARKERS['acinar'][g] = MARKERS['acinar'].get(g, 0.0) - 0.1

# (unit name, {gene: weight}, threshold, {class: output weight})
HIDDEN = [
    ('GCG_hi', {'GCG': 1.0}, HORMONE_T, {'alpha': HORMONE_OUT}),
    ('INS_hi', {'INS': 1.0}, HORMONE_T, {'beta': HORMONE_OUT}),
    ('SST_hi', {'SST': 1.0}, HORMONE_T, {'delta': HORMONE_OUT}),
    ('PPY_hi', {'PPY': 1.0}, HORMONE_T, {'gamma': HORMONE_OUT}),
    ('ACINAR_hi', {g: 1.0 / len(ACINAR_ABUNDANT) for g in ACINAR_ABUNDANT}, ACINAR_T, {'acinar': 1.5}),
]

BIAS = {c: 0.0 for c in MARKERS}


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for ci, c in enumerate(classes):
        for g, w in MARKERS[c].items():
            if g in idx:
                W0[ci, idx[g]] += w
        b[ci] = BIAS[c]
    H = len(HIDDEN)
    W1 = np.zeros((H, len(features)), dtype=np.float64)
    b1 = np.zeros(H, dtype=np.float64)
    W2 = np.zeros((len(classes), H), dtype=np.float64)
    cidx = {c: i for i, c in enumerate(classes)}
    for h, (_, genes, thr, outs) in enumerate(HIDDEN):
        for g, w in genes.items():
            if g in idx:
                W1[h, idx[g]] += w
        b1[h] = -thr
        for c, w in outs.items():
            W2[cidx[c], h] = w
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
