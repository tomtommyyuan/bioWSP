import numpy as np


def build(features, classes):
    """Hand-set laminar marker scores; no data access or learned parameters."""
    idx = {gene: i for i, gene in enumerate(features)}
    rows = {label: i for i, label in enumerate(classes)}
    markers = {
        'L1': {'RELN': 1.1, 'LAMP5': .25, 'NDNF': .4, 'CXCL14': .3,
               'AQP4': .65, 'GFAP': .2, 'HOPX': .25, 'GJA1': .15,
               'SLC17A7': -.8, 'CAMK2A': -.25, 'NEFM': -.15, 'HPCAL1': -.3,
               'MOBP': -.25, 'MBP': -.2},
        'L2': {'CUX2': .75, 'LINC00507': .8, 'HPCAL1': .8,
               'CALB1': .3, 'CBLN2': .4, 'FREM3': .2, 'CUX1': .15,
               'RORB': -.15, 'PCP4': -.15, 'NEFH': -.3, 'NEFM': -.2,
               'MBP': -.15, 'MOBP': -.15},
        'L3': {'NEFH': .45, 'NEFM': .35, 'FREM3': .5,
               'LINC00507': .35, 'CUX2': .3, 'RASGRF2': .25,
               'ENC1': .15, 'PCP4': -.3, 'RORB': -.3, 'MBP': -.15, 'MOBP': -.15},
        'L4': {'RORB': 1.8, 'SCN4B': .3, 'IL1RAPL2': .2,
               'CUX2': .1, 'TRABD2A': .35, 'KCNH8': .2, 'DAPK2': .2, 'CUX1': .3,
               'NEFH': .2, 'NEFM': .25, 'ENC1': .1, 'LINC00507': -.1,
               'FEZF2': -.15, 'TLE4': -.15, 'PCP4': -.6, 'MBP': -.1, 'MOBP': -.1},
        'L5': {'PCP4': 1.1, 'FEZF2': .7, 'BCL11B': .25,
               'ETV1': .2, 'CRYM': .2, 'POU3F1': .15,
               'NEFH': .12, 'NEFM': .1, 'ENC1': .1,
               'CUX2': -.4, 'HPCAL1': -.2, 'LINC00507': -.15, 'RORB': -.15,
               'RASGRF2': -.15},
        'L6': {'TLE4': .8, 'FOXP2': .55, 'SYT6': .8,
               'SULF1': .35, 'TSHZ2': .25, 'TBR1': .15,
               'OPRK1': .15, 'CTGF': .15, 'MBP': .08, 'MOBP': .12,
               'KRT17': 1.0, 'THEMIS': .35, 'NR4A2': .15,
               'CUX2': -.2, 'RORB': -.15},
        'WM': {'MBP': .55, 'PLP1': .45, 'MOBP': .65,
               'MOG': .25, 'MAG': .2, 'CLDN11': .15,
               'SNAP25': -.5, 'SLC17A7': -.5, 'CAMK2A': -.35},
    }
    offsets = {'L1': 1.8, 'L2': -.15, 'L3': 1.1, 'L4': .95,
               'L5': .2, 'L6': .65, 'WM': .65}
    w = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)
    for label, genes in markers.items():
        row = rows[label]
        b[row] = offsets[label]
        for gene, value in genes.items():
            if gene in idx:
                w[row, idx[gene]] += value
    # Bound each marker's influence in a mixed-cell spot. The logarithmic
    # input is already compressed; only unusually high expression is capped.
    used = sorted({gene for genes in markers.values() for gene in genes if gene in idx})
    assert len(used) + 2 <= 64
    w1 = np.zeros((len(used) + 2, len(features)), dtype=np.float32)
    b1 = np.full(len(used) + 2, -4.0, dtype=np.float32)
    w2 = np.zeros((len(classes), len(used) + 2), dtype=np.float32)
    for hidden, gene in enumerate(used):
        column = idx[gene]
        w1[hidden, column] = 1.0
        if gene in {'MBP', 'PLP1', 'MOBP', 'MOG', 'MAG', 'CLDN11'}:
            b1[hidden] = -6.0
        w2[:, hidden] = -w[:, column]
    # Intracortical myelination increases towards layer 6. Require a
    # substantial, combined signal before giving deep cortex this bonus.
    for gene, value in {'MBP': .4, 'PLP1': .3, 'MOBP': .3}.items():
        if gene in idx:
            w1[-2:, idx[gene]] = value
    b1[-2] = -1.8
    b1[-1] = -3.3
    w2[rows['L6'], -2] = .8
    w2[rows['L6'], -1] = -.8
    return {'W0': w, 'b': b, 'W1': w1, 'b1': b1, 'W2': w2}
