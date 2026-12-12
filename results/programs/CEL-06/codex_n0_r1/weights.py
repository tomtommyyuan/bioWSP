"""Hand-specified pancreatic cell markers; no estimation or training.

All coefficients and thresholds below are fixed biological heuristics for
log1p(10,000 * UMI / library size) expression.  build only uses its arguments.
"""

import numpy as np


HORMONES = {
    # gene, minimum log expression, coefficient
    # INS has the strongest ambient background; PPY needs more weight because
    # gamma cells have fewer reliable independent subtype markers.
    "alpha": ("GCG", 3.0, 2.25),
    "beta": ("INS", 4.0, 2.50),
    "delta": ("SST", 2.5, 2.55),
    "gamma": ("PPY", 2.5, 2.80),
}

ENDOCRINE = {
    "CHGA": 0.28, "CHGB": 0.25, "CPE": 0.22, "PCSK2": 0.18,
    "SCG5": 0.17, "SCG3": 0.17, "SCG2": 0.12, "SYP": 0.12,
    "PTPRN": 0.12, "PTPRN2": 0.06, "NEUROD1": 0.10,
    "ISL1": 0.08, "PAX6": 0.06, "INSM1": 0.08,
}

SUBTYPES = {
    "alpha": {
        "TTR": 0.50, "GC": 0.40, "ARX": 0.42, "IRX2": 0.30,
        "MAFB": 0.22, "DPP4": 0.20, "LOXL4": 0.20, "FAP": 0.12,
        "SLC7A2": 0.12, "CRYBA2": 0.12, "TM4SF4": 0.12,
    },
    "beta": {
        "IAPP": 0.65, "G6PC2": 0.55, "PCSK1": 0.40, "MAFA": 0.35,
        "NKX6-1": 0.35, "PDX1": 0.20, "DLK1": 0.20,
        "SLC30A8": 0.18, "NPTX2": 0.18, "ERO1B": 0.18,
        "ENTPD3": 0.15,
    },
    "delta": {
        "HHEX": 0.65, "GHSR": 0.45, "LEPR": 0.30, "RBP4": 0.22,
        "BCHE": 0.22, "CRHR2": 0.22, "ERBB4": 0.25,
    },
    "gamma": {"PYY": 0.70},
}

LINEAGES = {
    "acinar": {
        "PRSS1": 0.50, "PRSS2": 0.45, "CPA1": 0.60, "CPA2": 0.30,
        "CPB1": 0.45, "CTRB1": 0.40, "CTRB2": 0.40,
        "CELA3A": 0.40, "CELA3B": 0.40, "CELA2A": 0.25,
        "CELA2B": 0.20, "CTRC": 0.25, "CLPS": 0.45, "PNLIP": 0.50,
        "CEL": 0.25, "PNLIPRP1": 0.20, "PNLIPRP2": 0.10,
        "AMY2A": 0.12, "AMY2B": 0.12,
        # REG genes can also mark injured ductal cells, so get little weight.
        "REG1A": 0.10, "REG1B": 0.10, "REG3A": 0.08,
        "GP2": 0.35, "SYCN": 0.45, "RBPJL": 0.40,
        "BHLHA15": 0.30, "PTF1A": 0.30,
    },
    "ductal": {
        "KRT19": 0.95, "KRT7": 0.65, "CFTR": 0.75, "ANXA4": 0.55,
        "SPP1": 0.45, "MUC1": 0.45, "KRT23": 0.40, "KRT17": 0.35,
        "CLDN4": 0.35, "CLDN7": 0.25, "TACSTD2": 0.30,
        "WFDC2": 0.30, "SOX9": 0.45, "SLC4A4": 0.35,
        "MMP7": 0.30, "LCN2": 0.20, "TFF1": 0.12, "TFF2": 0.12,
        "TFF3": 0.18, "SLC3A1": 0.15, "EPCAM": 0.15,
        # Simple epithelial keratins also occur in endocrine cells.
        "KRT8": 0.10, "KRT18": 0.10,
        "HNF1B": 0.25, "KLF5": 0.15, "ONECUT1": 0.15,
    },
    "endothelial": {
        "VWF": 0.95, "PECAM1": 0.90, "CDH5": 0.85, "EMCN": 0.65,
        "PLVAP": 0.65, "KDR": 0.60, "ESAM": 0.45, "CLDN5": 0.65,
        "FLT1": 0.45, "RAMP2": 0.45, "ENG": 0.30, "EGFL7": 0.40,
        "CLEC14A": 0.40, "ROBO4": 0.45, "PTPRB": 0.45,
        "ECSCR": 0.35, "ADGRL4": 0.30, "SOX17": 0.20,
        "EPAS1": 0.12, "SPARCL1": 0.12, "RBP7": 0.15, "ESM1": 0.20,
    },
    "stellate": {
        # Matrix-producing and activated stellate cells.
        "COL1A1": 0.60, "COL1A2": 0.60, "COL3A1": 0.55,
        "DCN": 0.70, "LUM": 0.60, "COL6A1": 0.30,
        "COL6A2": 0.30, "COL6A3": 0.35,
        "PDGFRA": 0.45, "PDGFRB": 0.45,
        "FBLN1": 0.25, "FBLN2": 0.25, "COL14A1": 0.30,
        "CCDC80": 0.25, "SERPINF1": 0.30,
        # Retinoid/lipid and mural-cell programs cover quiescent stellates.
        "RBP1": 0.50, "CYGB": 0.45, "ADIRF": 0.35, "RGS5": 0.45,
        "DES": 0.25, "ACTA2": 0.25, "TAGLN": 0.25,
        "CFD": 0.25, "C7": 0.15, "C1S": 0.15, "C1R": 0.10,
        "RARRES2": 0.25, "ABCC9": 0.25, "NOTCH3": 0.20,
        "CSPG4": 0.15, "FABP4": 0.20, "PLIN1": 0.15,
        # Less specific stromal markers are deliberately weak.
        "FN1": 0.15, "SPARC": 0.15, "BGN": 0.15, "THY1": 0.15,
        "COL4A1": 0.10, "COL4A2": 0.10, "GSN": 0.08,
        "LGALS1": 0.08, "TPM2": 0.08, "MYL9": 0.08,
    },
}


def build(features, classes):
    """Return the fixed 22-hidden-unit model in the supplied name order."""
    gene_index = {gene: i for i, gene in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    expected = set(HORMONES) | set(LINEAGES)
    if len(classes) != 8 or set(classes) != expected:
        raise ValueError("Expected the eight pancreatic cell classes")
    if len(gene_index) != len(features):
        raise ValueError("Feature names must be unique")

    input_rows = []
    hidden_biases = []
    output_columns = []

    def hinge(markers, threshold, targets, scale):
        row = np.zeros(len(features), dtype=np.float32)
        for gene, coefficient in markers.items():
            position = gene_index.get(gene)
            if position is not None:
                row[position] += coefficient
        column = np.zeros(len(classes), dtype=np.float32)
        for target in targets:
            column[class_index[target]] = scale
        input_rows.append(row)
        hidden_biases.append(-threshold)
        output_columns.append(column)

    def module(markers, targets, floor, knee, tail):
        # For s = weighted marker sum:
        # relu(s-floor) - (1-tail)*relu(s-floor-knee).
        # Large programs keep a small positive slope, avoiding hard-cap ties
        # and preventing the number of correlated markers from dominating.
        hinge(markers, floor, targets, 1.0)
        hinge(markers, floor + knee, targets, -(1.0 - tail))

    for name, (gene, floor, coefficient) in HORMONES.items():
        hinge({gene: 1.0}, floor, (name,), coefficient)

    module(ENDOCRINE, tuple(HORMONES), floor=1.0, knee=4.5, tail=0.10)

    for name, markers in SUBTYPES.items():
        module(markers, (name,), floor=0.5, knee=6.0, tail=0.10)

    for name, markers in LINEAGES.items():
        # Digestive enzymes are abundant ambient transcripts in pancreas.
        floor = 6.0 if name == "acinar" else 3.0
        module(markers, (name,), floor=floor, knee=20.0, tail=0.12)

    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float32),
        "b": np.zeros(len(classes), dtype=np.float32),
        "W1": np.stack(input_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float32),
        "W2": np.stack(output_columns, axis=1),
    }
