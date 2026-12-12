"""Hand-specified pancreatic lineage signatures; no training or data access."""

import numpy as np


def build(features, classes):
    genes = {gene: i for i, gene in enumerate(features)}
    labels = {label: i for i, label in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.array([-6.0 if c in ('alpha', 'beta', 'delta', 'gamma') else -2.0
                  for c in classes], dtype=np.float64)
    hidden_genes, hidden_biases, hidden_outputs = [], [], []

    def linear(label, signature):
        for gene, weight in signature.items():
            if gene in genes:
                W0[labels[label], genes[gene]] += weight

    def above(label, gene, weight, threshold):
        if gene in genes:
            hidden_genes.append(genes[gene])
            hidden_biases.append(-threshold)
            hidden_outputs.append((labels[label], weight))

    # Shared endocrine differentiation supports cells with hormone dropout.
    endocrine = {'CHGA': 0.50, 'CHGB': 0.50, 'SCG5': 0.40,
                 'SCG3': 0.40, 'SCG2': 0.20, 'NEUROD1': 0.30,
                 'PAX6': 0.20, 'ISL1': 0.20}
    for label in ('alpha', 'beta', 'delta', 'gamma'):
        linear(label, endocrine)

    # A hormone must exceed low ambient expression before supporting a subtype.
    for label, gene, weight in [('alpha', 'GCG', 3.0), ('beta', 'INS', 3.0),
                                ('delta', 'SST', 3.0), ('gamma', 'PPY', 4.0)]:
        above(label, gene, weight, 3.0)
    linear('alpha', {'ARX': 0.65, 'IRX2': 0.50, 'TTR': 0.35,
                     'MAFB': 0.15, 'PCSK2': 0.15, 'CRYBA2': 0.25})
    above('beta', 'IAPP', 0.85, 1.5)
    above('beta', 'G6PC2', 0.65, 1.0)
    linear('beta', {'MAFA': 0.45, 'PDX1': 0.30, 'NKX6-1': 0.40,
                    'SLC30A8': 0.25, 'PCSK1': 0.20, 'DLK1': 0.15})
    linear('delta', {'HHEX': 0.65, 'RBP4': 0.15, 'LEPR': 0.25,
                     'GHSR': 0.30, 'CCKBR': 0.30, 'BCHE': 0.20})
    above('gamma', 'PYY', 0.65, 1.5)
    linear('gamma', {'CARTPT': 0.25, 'ETV1': 0.20})

    # Digestive enzymes form a redundant acinar signature. Thresholding
    # reduces contributions from extracellular RNA in other lineages.
    for gene in ('PRSS1', 'PRSS2', 'CPA1', 'CPA2', 'CPB1', 'CTRB1',
                 'CTRB2', 'CELA3A', 'CELA3B', 'PNLIP', 'AMY2A', 'CELA2A'):
        above('acinar', gene, 0.75, 3.0)
    linear('acinar', {'RBPJL': 0.65, 'PTF1A': 0.60, 'SYCN': 0.65,
                      'GP2': 0.35, 'PNLIPRP1': 0.30, 'SPINK1': 0.15})
    for gene, weight, threshold in [('CEL', 0.50, 2.0), ('CTRC', 0.50, 2.0),
                                    ('REG1A', 0.25, 3.0), ('REG1B', 0.25, 3.0),
                                    ('REG3A', 0.25, 3.0), ('TFF2', 0.35, 1.0)]:
        above('acinar', gene, weight, threshold)

    for gene, weight in {'KRT19': 0.95, 'KRT7': 0.80, 'SPP1': 0.65,
                         'CFTR': 0.85, 'MUC1': 0.65, 'SOX9': 0.60,
                         'ANXA4': 0.60, 'CLDN4': 0.65, 'CLDN7': 0.50,
                         'KRT23': 0.55, 'KRT17': 0.50, 'SLC4A4': 0.55}.items():
        above('ductal', gene, weight, 1.0)
    linear('ductal', {'KRT8': 0.15, 'KRT18': 0.15, 'LGALS3': 0.25,
                      'TACSTD2': 0.35, 'MMP7': 0.35, 'KLF5': 0.25,
                      'TFF1': 0.20, 'TFF3': 0.20})

    for gene, weight in {'PLVAP': 0.85, 'PECAM1': 0.85, 'VWF': 0.85,
                         'KDR': 0.65, 'FLT1': 0.55, 'EMCN': 0.65,
                         'RAMP2': 0.65, 'ESAM': 0.65, 'CLDN5': 0.80,
                         'CDH5': 0.80, 'EGFL7': 0.60, 'RGCC': 0.45}.items():
        above('endothelial', gene, weight, 1.0)
    linear('endothelial', {'ENG': 0.30, 'RAMP3': 0.20, 'ADGRL4': 0.45,
                           'ECSCR': 0.45, 'CLEC14A': 0.45, 'GNG11': 0.60,
                           'AQP1': 0.35, 'PTPRB': 0.55, 'TIE1': 0.50,
                           'TEK': 0.50, 'ROBO4': 0.50, 'CD34': 0.35,
                           'SPARCL1': 0.15})

    # Matrix-producing and quiescent/perivascular stellate states are merged.
    for gene, weight in {'COL1A1': 0.65, 'COL1A2': 0.65, 'COL3A1': 0.65,
                         'COL6A1': 0.45, 'COL6A2': 0.45, 'COL6A3': 0.45,
                         'DCN': 0.75, 'LUM': 0.75, 'PDGFRB': 0.60,
                         'RGS5': 0.65, 'RBP1': 0.50, 'CYGB': 0.50,
                         'C7': 0.45, 'CFD': 0.45, 'COL14A1': 0.50}.items():
        above('stellate', gene, weight, 1.0)
    linear('stellate', {'SPARC': 0.20, 'PDGFRA': 0.40, 'ACTA2': 0.30,
                        'TAGLN': 0.30, 'DES': 0.20, 'C1S': 0.20,
                        'C1R': 0.20, 'COL15A1': 0.25, 'FBLN1': 0.30,
                        'FBLN2': 0.25, 'FN1': 0.15, 'SERPINF1': 0.35,
                        'ADIRF': 0.15, 'APOD': 0.20})

    # Evidence for mutually exclusive differentiation programs discounts
    # assignments driven by ambient secreted transcripts.
    for label in ('alpha', 'beta', 'delta', 'gamma'):
        linear(label, {'KRT19': -0.25, 'KRT7': -0.20, 'CFTR': -0.15,
                       'PECAM1': -0.35, 'VWF': -0.20, 'CDH5': -0.30,
                       'COL1A1': -0.20, 'DCN': -0.20, 'LUM': -0.20})
    for label in ('acinar', 'ductal', 'endothelial', 'stellate'):
        linear(label, {'CHGA': -0.15, 'CHGB': -0.15, 'NEUROD1': -0.30,
                       'G6PC2': -0.35, 'IAPP': -0.15})
    linear('acinar', {'KRT19': -0.50, 'KRT7': -0.35,
                      'CFTR': -0.35, 'SOX9': -0.35})
    linear('ductal', {'RBPJL': -0.50, 'PTF1A': -0.50, 'SYCN': -0.25})
    linear('endothelial', {'KRT19': -0.25, 'KRT7': -0.20,
                           'RBPJL': -0.30, 'PTF1A': -0.30, 'SYCN': -0.15})

    # Structural lineage programs need multiple modestly expressed markers;
    # their aggregate evidence should outweigh abundant ambient secretions.
    lineage_gain = {'alpha': 1.0, 'beta': 1.0, 'delta': 1.0, 'gamma': 1.0,
                    'acinar': 0.8, 'ductal': 2.2, 'endothelial': 2.1,
                    'stellate': 1.8}
    for label, gain in lineage_gain.items():
        W0[labels[label]] *= gain

    H = len(hidden_genes)
    W1 = np.zeros((H, len(features)), dtype=np.float64)
    W2 = np.zeros((len(classes), H), dtype=np.float64)
    for unit, (gene, (label, weight)) in enumerate(zip(hidden_genes, hidden_outputs)):
        W1[unit, gene] = 1.0
        W2[label, unit] = weight * lineage_gain[classes[label]]
    return {'W0': W0, 'b': b, 'W1': W1,
            'b1': np.array(hidden_biases, dtype=np.float64), 'W2': W2}
