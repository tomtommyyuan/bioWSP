import numpy as np

# Hand-set marker-gene model for human pancreatic islet preparations (inDrop, Baron et al. 2016).
#
# logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
#  * Linear part: each class gets a weighted sum of specific marker genes (weights per class
#    normalised to a common total so classes are comparable). Genes that are extremely abundant
#    and therefore leak into every droplet as ambient RNA (hormones, acinar enzymes) get little
#    or no linear weight.
#  * Hidden part: thresholded units relu(x_g - t) for the ambient-prone dominant transcripts
#    (INS, GCG, SST, PPY, mean of acinar enzymes). The threshold sits above typical ambient
#    levels, so only cells that really make the transcript get the bonus.

LINEAR_TOTAL = 3.0       # total weight of class-specific linear markers per class
ENDO_SHARED_TOTAL = 1.0  # total weight of pan-endocrine markers, added to the 4 endocrine classes

MARKERS = {
    "alpha": {
        "IRX2": 1.0, "ARX": 1.0, "LOXL4": 1.0, "GC": 1.0, "CRYBA2": 0.7, "TM4SF4": 0.5,
        "FAP": 0.7, "DPP4": 0.5, "IRX1": 0.7, "F10": 0.5, "PCSK2": 0.3,
        "KCNJ3": 0.3, "PTPRT": 0.3,
    },
    "beta": {
        "MAFA": 1.0, "NPTX2": 1.0, "DLK1": 0.6, "HADH": 0.8, "ADCYAP1": 1.0,
        "PFKFB2": 0.7, "G6PC2": 0.8, "ENTPD3": 0.8, "SAMD11": 0.6, "NKX6-1": 1.0,
        "PDX1": 0.4, "ERO1LB": 0.6, "ERO1B": 0.6, "GLRA1": 0.5, "PCSK1": 0.3,
        "SYT13": 0.3, "HHATL": 0.4,
    },
    "delta": {
        "HHEX": 1.0, "LEPR": 1.0, "RBP4": 0.8, "BCHE": 1.0, "GHSR": 0.7, "CASR": 0.6,
        "UNC5B": 0.5, "PCSK1": 0.3, "PDX1": 0.3, "LY6H": 0.3,
    },
    "gamma": {
        "SERTM1": 1.0, "AQP3": 0.8, "ETV1": 0.8, "ID4": 0.5, "CARTPT": 0.7, "THSD7A": 0.6,
        "SLITRK6": 0.6, "ABCC9": 0.4, "PTGFR": 0.5, "ARX": 0.3, "MEIS2": 0.2,
    },
    "acinar": {
        # low-abundance, acinar-specific (less ambient)
        "GP2": 1.0, "CUZD1": 1.0, "SERPINI2": 1.0, "BHLHA15": 0.8, "RBPJL": 0.8,
        "PTF1A": 0.8, "AQP8": 0.6, "KLK1": 0.6, "SYCN": 0.6, "CTRC": 0.6,
        "PNLIPRP1": 0.5, "PNLIPRP2": 0.5, "CTRL": 0.5,
        # the highly abundant secreted enzymes (ambient-prone) are only used through the
        # thresholded hidden unit below
    },
    "ductal": {
        "KRT19": 1.0, "KRT7": 1.0, "SPP1": 0.8, "CFTR": 1.0, "SOX9": 0.8, "MMP7": 0.8,
        "TACSTD2": 0.8, "ANXA4": 0.6, "SERPINA3": 0.6, "CA2": 0.6, "SLC4A4": 0.6,
        "DEFB1": 0.6, "MUC1": 0.4, "LGALS4": 0.5, "CLDN4": 0.5, "KRT23": 0.4,
        "LCN2": 0.4, "TFF1": 0.4, "HNF1B": 0.6, "BICC1": 0.6, "ONECUT2": 0.4,
        "SCTR": 0.5, "CD44": 0.4, "CLDN1": 0.4, "PROM1": 0.4,
    },
    "endothelial": {
        "PECAM1": 1.0, "PLVAP": 1.0, "VWF": 1.0, "CD93": 1.0, "ESAM": 1.0, "FLT1": 0.8,
        "KDR": 1.0, "SOX18": 0.8, "CDH5": 1.0, "ENG": 0.6, "EMCN": 0.8, "RAMP2": 0.6,
        "CLDN5": 1.0, "ESM1": 0.8, "TIE1": 0.8, "TEK": 0.6, "ROBO4": 0.8, "EGFL7": 0.6,
        "CD34": 0.6, "ECSCR": 0.6, "SOX17": 0.6, "MMRN2": 0.6, "PODXL": 0.4, "ACKR1": 0.4,
    },
    "stellate": {
        "COL1A1": 1.0, "COL1A2": 1.0, "COL3A1": 1.0, "COL5A1": 0.6, "COL6A1": 0.6,
        "COL6A2": 0.6, "COL6A3": 0.6, "DCN": 0.8, "LUM": 0.8, "PDGFRB": 1.0, "SFRP2": 0.6,
        "POSTN": 0.6, "THY1": 0.6, "RGS5": 0.8, "NOTCH3": 0.8, "ACTA2": 0.6, "TAGLN": 0.6,
        "MYL9": 0.4, "PDGFRA": 0.6, "BGN": 0.5, "CSPG4": 0.6, "FN1": 0.4, "MMP2": 0.6,
        "COL5A2": 0.6,
    },
}

ENDO_SHARED = {
    "CHGA": 1.0, "CHGB": 1.0, "SCG5": 1.0, "SCG2": 0.7, "PCSK1N": 0.7, "PTPRN": 0.7,
    "SCGN": 0.7, "NEUROD1": 0.7, "ISL1": 0.7, "PAX6": 0.7, "SCG3": 0.5,
}
ENDOCRINE = ["alpha", "beta", "delta", "gamma"]

ACINAR_ENZYMES = ["PRSS1", "PRSS2", "CPA1", "CPA2", "CELA3A", "CELA3B", "CTRB1", "CTRB2",
                  "PNLIP", "CLPS", "CPB1", "PLA2G1B", "CEL"]

# (class, genes averaged, threshold, output weight)
HIDDEN = [
    ("beta", ["INS"], 6.0, 2.5),
    ("alpha", ["GCG"], 5.5, 2.5),
    ("delta", ["SST"], 4.5, 2.0),
    ("gamma", ["PPY"], 4.5, 2.0),
    ("acinar", ACINAR_ENZYMES, 4.0, 3.0),
    ("beta", ["IAPP"], 4.5, 0.7),
    ("alpha", ["TTR"], 4.5, 0.4),
]

ENDOCRINE_BIAS = -1.0  # endocrine classes must earn their score from hormone / endocrine genes


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    C, G = len(classes), len(features)

    W0 = np.zeros((C, G), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)

    def add_set(cls, weights, total):
        present = {g: w for g, w in weights.items() if g in idx}
        s = sum(present.values())
        if s <= 0:
            return
        for g, w in present.items():
            W0[cidx[cls], idx[g]] += total * w / s

    for cls, m in MARKERS.items():
        add_set(cls, m, LINEAR_TOTAL)
    for cls in ENDOCRINE:
        add_set(cls, ENDO_SHARED, ENDO_SHARED_TOTAL)
        b[cidx[cls]] += ENDOCRINE_BIAS

    H = len(HIDDEN)
    W1 = np.zeros((H, G), dtype=np.float64)
    b1 = np.zeros(H, dtype=np.float64)
    W2 = np.zeros((C, H), dtype=np.float64)
    for h, (cls, genes, thr, w) in enumerate(HIDDEN):
        present = [g for g in genes if g in idx]
        for g in present:
            W1[h, idx[g]] = 1.0 / len(present)
        b1[h] = -thr
        W2[cidx[cls], h] = w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
