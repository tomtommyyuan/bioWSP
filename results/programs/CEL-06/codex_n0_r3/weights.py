"""Pancreatic cell classifier specified entirely from biological markers.

All coefficients and expression thresholds below are hand-written constants.
There is no training, data access, randomness, or parameter estimation.
"""

import numpy as np


def build(features, classes):
    """Return the linear terms and one ReLU layer in the requested format."""
    gene_index = {gene: i for i, gene in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    required = (
        "alpha", "beta", "delta", "gamma", "acinar", "ductal",
        "endothelial", "stellate",
    )
    if len(classes) != len(required) or set(classes) != set(required):
        raise ValueError("Expected the eight pancreatic cell classes")

    n_genes = len(features)
    n_classes = len(classes)
    W0 = np.zeros((n_classes, n_genes), dtype=np.float32)
    b = np.zeros(n_classes, dtype=np.float32)
    hidden_rows = []
    hidden_biases = []
    output_columns = []

    def hinge(markers, threshold, outputs):
        """Add outputs[c] * relu(sum(markers[g] * x[g]) - threshold)."""
        row = np.zeros(n_genes, dtype=np.float32)
        for gene, weight in markers.items():
            if gene in gene_index:
                row[gene_index[gene]] += weight
        column = np.zeros(n_classes, dtype=np.float32)
        for name, weight in outputs.items():
            column[class_index[name]] = weight
        hidden_rows.append(row)
        hidden_biases.append(-threshold)
        output_columns.append(column)

    def bounded(markers, threshold, ceiling, outputs):
        """Add outputs[c] * clip(marker_sum - threshold, 0, ceiling)."""
        hinge(markers, threshold, outputs)
        hinge(
            markers, threshold + ceiling,
            {name: -weight for name, weight in outputs.items()},
        )

    # Low-level hormone RNA is common outside its cell of origin. INS gets
    # the highest onset because insulin transcripts are especially abundant.
    # A small linear term retains information below onset and above the cap.
    hormone_rules = (
        ("alpha", "GCG", 3.0, 9.0, 2.20),
        ("beta", "INS", 4.0, 9.5, 2.50),
        ("delta", "SST", 2.5, 8.5, 2.25),
        ("gamma", "PPY", 2.0, 8.0, 2.30),
    )
    for name, gene, onset, saturation, weight in hormone_rules:
        if gene in gene_index:
            W0[class_index[name], gene_index[gene]] = 0.15
        bounded({gene: 1.0}, onset, saturation - onset, {name: weight})

    # Shared endocrine evidence helps distinguish an endocrine cell from a
    # nonendocrine cell carrying ambient hormone RNA. It cancels exactly
    # when comparing the four endocrine subtypes.
    bounded(
        {
            "CHGA": 0.45, "CHGB": 0.45, "SCG5": 0.30,
            "SCG3": 0.25, "PCSK1N": 0.25, "ISL1": 0.35,
            "PAX6": 0.30, "NEUROD1": 0.35, "INSM1": 0.25,
            "SYP": 0.20, "RFX6": 0.35, "SCG2": 0.10,
        },
        1.0, 6.0,
        {name: 1.0 for name in ("alpha", "beta", "delta", "gamma")},
    )

    # Secondary markers provide limited support when hormones drop out.
    # The common cap prevents a long list from dominating a primary hormone.
    # MAFB is also expressed in human beta cells; TTR is not alpha-exclusive.
    endocrine_support = {
        "alpha": {
            "ARX": 0.60, "IRX2": 0.55, "GC": 0.40,
            "LOXL4": 0.35, "CRYBA2": 0.30, "TTR": 0.18,
            "MAFB": 0.15, "TM4SF4": 0.15,
        },
        "beta": {
            "IAPP": 0.70, "G6PC2": 0.65, "NKX6-1": 0.65,
            "MAFA": 0.50, "PDX1": 0.35, "SLC30A8": 0.35,
            "PCSK1": 0.30, "ENTPD3": 0.30, "PPP1R1A": 0.35,
            "DLK1": 0.15, "HADH": 0.15,
        },
        "delta": {
            "HHEX": 0.85, "GHSR": 0.70, "BCHE": 0.45,
            "LEPR": 0.40, "CASR": 0.35, "GABRG2": 0.35,
        },
        "gamma": {
            "PYY": 1.10, "SLC6A4": 0.55, "ETV1": 0.45,
            "ARX": 0.20,
        },
    }
    for name, markers in endocrine_support.items():
        bounded(markers, 0.5, 4.0, {name: 1.0})

    # Acinar digestive enzymes are compelling as a coordinated program, but
    # individual low counts often reflect ambient RNA. Threshold each gene
    # separately. REG genes and SPINK1 are deliberately not used: they can
    # also mark ductal cells or injury responses.
    acinar_enzymes = (
        ("PRSS1", 0.55, 2.5), ("PRSS2", 0.45, 2.5),
        ("CPA1", 0.55, 2.5), ("CPB1", 0.55, 2.5),
        ("CPA2", 0.45, 2.0), ("CELA3A", 0.45, 2.0),
        ("CELA3B", 0.45, 2.0), ("CTRB1", 0.40, 2.0),
        ("CTRB2", 0.40, 2.0), ("CTRC", 0.35, 2.0),
        ("CELA2A", 0.35, 2.0), ("CELA2B", 0.30, 2.0),
        ("PNLIP", 0.45, 2.0), ("CLPS", 0.40, 2.0),
        ("AMY2A", 0.35, 2.0), ("AMY2B", 0.35, 2.0),
        ("CEL", 0.30, 2.0), ("PNLIPRP1", 0.40, 2.0),
        ("PNLIPRP2", 0.30, 2.0),
    )
    for gene, weight, onset in acinar_enzymes:
        hinge({gene: 1.0}, onset, {"acinar": weight})
    bounded(
        {
            "PTF1A": 1.10, "RBPJL": 0.90, "BHLHA15": 0.80,
            "SYCN": 0.70, "CUZD1": 0.60, "GP2": 0.45,
            "ERP27": 0.30,
        },
        0.5, 6.0, {"acinar": 1.0},
    )

    # Duct-specific epithelial markers carry most of this score. Broad
    # keratins and EPCAM receive only a small, separately capped contribution
    # because endocrine cells can also express them.
    bounded(
        {
            "KRT19": 1.10, "KRT7": 0.90, "CFTR": 0.85,
            "SPP1": 0.55, "ANXA4": 0.60, "MUC1": 0.50,
            "KRT23": 0.45, "CLDN4": 0.55, "SOX9": 0.60,
            "HNF1B": 0.45, "SLC4A4": 0.40, "BICC1": 0.40,
            "PKHD1": 0.35, "SCTR": 0.40, "WFDC2": 0.45,
            "KRT17": 0.40, "MMP7": 0.40, "S100P": 0.35,
            "TFF1": 0.25, "TFF2": 0.20,
        },
        1.5, 18.0, {"ductal": 1.0},
    )
    bounded(
        {
            "EPCAM": 0.25, "TACSTD2": 0.35,
            "KRT8": 0.12, "KRT18": 0.12, "CLDN7": 0.25,
            "CLDN10": 0.20, "KLF5": 0.20, "ANXA2": 0.08,
            "TSPAN8": 0.15, "MUC13": 0.25, "MUC20": 0.25,
        },
        1.0, 3.0, {"ductal": 1.0},
    )

    # Endothelial identity markers are separated from less specific vascular
    # markers, some of which are shared with stromal cells.
    bounded(
        {
            "VWF": 1.00, "PECAM1": 1.05, "CDH5": 1.00,
            "CLDN5": 0.85, "EMCN": 0.70, "ESAM": 0.70,
            "KDR": 0.70, "FLT1": 0.65, "PLVAP": 0.80,
            "EGFL7": 0.65, "CLEC14A": 0.70, "ECSCR": 0.65,
            "ROBO4": 0.70, "ADGRL4": 0.70,
        },
        1.0, 18.0, {"endothelial": 1.0},
    )
    bounded(
        {
            "RAMP2": 0.40, "RGCC": 0.35, "ENG": 0.25,
            "EPAS1": 0.20, "GNG11": 0.30, "CD34": 0.35,
            "SOX17": 0.30, "SOX18": 0.30, "TFPI": 0.20,
            "AQP1": 0.20, "RAMP3": 0.25, "TM4SF1": 0.20,
            "SPARCL1": 0.10,
        },
        1.5, 4.0, {"endothelial": 1.0},
    )

    # Stellate includes both activated matrix-producing cells and quiescent
    # stellate/perivascular programs. Either program can supply evidence.
    bounded(
        {
            "COL1A1": 0.80, "COL1A2": 0.85, "COL3A1": 0.80,
            "DCN": 1.00, "LUM": 1.00, "COL6A3": 0.60,
            "PDGFRA": 0.60, "FBLN1": 0.50, "FBLN2": 0.45,
            "COL14A1": 0.60, "CCDC80": 0.45, "ISLR": 0.50,
            "COL5A1": 0.40, "COL5A2": 0.40, "SERPINF1": 0.45,
            "BGN": 0.25, "C1R": 0.20, "C1S": 0.20,
            "C7": 0.40, "CFD": 0.40, "CXCL12": 0.40,
            "PDGFRB": 0.70, "RGS5": 0.90, "CSPG4": 0.65,
            "NOTCH3": 0.65, "DES": 0.55, "ACTA2": 0.40,
            "TAGLN": 0.30, "MYL9": 0.20, "MYH11": 0.40,
            "ABCC9": 0.70, "KCNJ8": 0.60, "RBP1": 0.60,
            "CYGB": 0.65, "ADIRF": 0.70, "FABP4": 0.45,
            "LPL": 0.25, "FBLN5": 0.30,
            "GUCY1A3": 0.40, "GUCY1B3": 0.30,
        },
        1.5, 18.0, {"stellate": 1.0},
    )
    bounded(
        {
            "COL6A1": 0.40, "COL6A2": 0.40, "SPARC": 0.20,
            "MGP": 0.20, "THY1": 0.30, "COL4A1": 0.10,
            "COL4A2": 0.10, "SPON2": 0.20, "COL15A1": 0.20,
        },
        1.0, 4.0, {"stellate": 1.0},
    )

    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float32),
        "W2": np.stack(output_columns, axis=1),
    }
