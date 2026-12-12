import numpy as np

# Hand-specified marker-gene model for human pancreatic islet / exocrine cell types.
# Each class logit is a weighted mean of the log-normalised expression of that class's
# known marker genes (weights reflect specificity / expected abundance), plus a hidden
# layer of thresholded detectors for the ambient-prone, very abundant transcripts
# (hormones, digestive enzymes).  No data was used to set any number.

MARKERS = {
    "alpha": {
        "GCG": 0.75, "TTR": 1.0, "IRX2": 1.5, "ARX": 1.5, "LOXL4": 1.0, "TM4SF4": 1.0,
        "GC": 1.0, "CRYBA2": 1.0, "PCSK2": 0.5, "KCTD12": 0.5, "DPP4": 0.5, "FAP": 0.5,
    },
    "beta": {
        "INS": 0.75, "IAPP": 1.5, "MAFA": 1.5, "HADH": 1.0, "G6PC2": 1.0, "DLK1": 1.0,
        "NPTX2": 1.0, "ADCYAP1": 1.0, "PCSK1": 0.5, "ERO1B": 1.0, "PFKFB2": 0.5,
        "SCGB2A1": 0.5,
    },
    "delta": {
        "SST": 0.75, "HHEX": 1.5, "LEPR": 1.0, "BCHE": 1.0, "RBP4": 0.5, "GHSR": 1.0,
        "CASR": 0.5, "PCP4": 0.5,
    },
    "gamma": {
        "PPY": 0.75, "SERTM1": 1.0, "AQP3": 0.5, "CARTPT": 1.0, "SLITRK6": 1.0,
        "THSD7A": 0.5, "ETV1": 0.5, "PAX6": 0.3,
    },
    "acinar": {
        "PRSS1": 1.0, "CPA1": 1.0, "CELA3A": 1.0, "CTRB1": 1.0, "CTRB2": 0.5, "PNLIP": 1.0,
        "CPB1": 1.0, "CEL": 1.0, "CLPS": 0.5, "PLA2G1B": 0.5, "GP2": 1.0, "SYCN": 1.0,
        "CTRC": 1.0, "CELA2A": 1.0, "CELA3B": 1.0, "CPA2": 1.0, "SERPINI2": 1.0,
        "PNLIPRP1": 0.5, "CUZD1": 0.5, "RBPJL": 0.5, "PTF1A": 0.5, "BHLHA15": 0.5,
        "AQP8": 0.5,
    },
    "ductal": {
        "KRT19": 2.0, "KRT7": 1.0, "SPP1": 1.5, "CFTR": 1.0, "MMP7": 1.0, "SOX9": 0.5,
        "ANXA4": 1.0, "CA2": 0.5, "SLC4A4": 0.5, "KRT23": 0.5, "TFF1": 0.5,
        "SERPINA3": 0.5, "CXCL17": 0.5, "DEFB1": 0.5, "CLDN4": 0.5, "TACSTD2": 0.5,
        "KRT8": 0.5, "KRT18": 0.5, "WFDC2": 0.5, "SCTR": 0.3, "PKHD1": 0.3,
        "CLDN1": 0.3, "CLDN10": 0.3, "FXYD3": 0.3, "PDZK1IP1": 0.3, "MUC20": 0.3,
        "LCN2": 0.3, "CEACAM1": 0.2, "ANPEP": 0.3, "SLC3A1": 0.3, "AMBP": 0.3,
        "CTSH": 0.2, "ADH1C": 0.2, "C3": 0.2, "SERPING1": 0.2, "CD9": 0.2,
        "TINAGL1": 0.2, "GDF15": 0.2, "S100A6": 0.2, "PROM1": 0.2,
    },
    "endothelial": {
        "PECAM1": 1.0, "PLVAP": 1.5, "VWF": 1.0, "FLT1": 1.0, "KDR": 1.0, "ESM1": 0.5,
        "CDH5": 1.0, "CD93": 1.0, "SOX18": 0.5, "ENG": 0.5, "EMCN": 0.5, "CLDN5": 0.5,
        "EGFL7": 0.5, "ESAM": 0.5, "PLAT": 0.3, "ACKR1": 0.3,
        "SPARCL1": 0.7, "IGFBP7": 0.5, "RAMP2": 0.5, "ECSCR": 0.5, "MMRN2": 0.3,
        "ROBO4": 0.3, "ADGRL4": 0.5, "SOX17": 0.3, "CD34": 0.3, "TM4SF1": 0.3,
        "GNG11": 0.3, "COL4A1": 0.3, "COL4A2": 0.3, "HSPG2": 0.3, "ACVRL1": 0.3,
        "SPARC": 0.3, "CAV1": 0.3, "IFI27": 0.2, "RAMP3": 0.2,
    },
    "stellate": {
        "COL1A1": 1.0, "COL1A2": 1.0, "COL3A1": 1.0, "PDGFRB": 1.0, "SPARC": 0.5,
        "RGS5": 0.5, "DCN": 0.5, "LUM": 0.5, "PDGFRA": 0.5, "ACTA2": 0.5, "TAGLN": 0.5,
        "MYL9": 0.3, "THY1": 0.5, "COL6A1": 0.5, "COL6A2": 0.5, "COL5A1": 0.5,
        "BGN": 0.5, "POSTN": 0.3, "SFRP2": 0.3, "NOTCH3": 0.3, "CSPG4": 0.3,
        "HIGD1B": 0.3, "FN1": 0.3, "C7": 0.2,
        "IGFBP7": 0.5, "MGP": 0.3, "CALD1": 0.3, "TPM2": 0.5, "COL4A1": 0.3,
        "COL4A2": 0.3, "COL18A1": 0.3, "NDUFA4L2": 0.3, "TIMP1": 0.3, "TIMP3": 0.3,
        "COL15A1": 0.3, "MYH11": 0.2, "PRRX1": 0.3, "LAMB1": 0.2, "NID1": 0.2,
        "CYR61": 0.2, "CTGF": 0.2, "IGFBP4": 0.2, "VIM": 0.3, "LGALS1": 0.2,
    },
}

# Pan-endocrine genes (shared by alpha/beta/delta/gamma): small bonus to endocrine classes.
ENDOCRINE = {"CHGA": 1.0, "CHGB": 0.5, "SCG5": 0.5, "SCG3": 0.3, "PCSK2": 0.3, "INSM1": 0.3,
             "NEUROD1": 0.3, "ISL1": 0.3, "SCG2": 0.3, "SYT13": 0.3}

GATES = [  # (genes averaged, class, threshold on ln(1+CP10k), weight)
    (["GCG"], "alpha", 5.0, 2.0),
    (["INS"], "beta", 5.0, 2.0),
    (["SST"], "delta", 5.0, 2.0),
    (["PPY"], "gamma", 5.0, 2.0),
    # saturation: subtract the excess above 7, so each hormone adds at most 2*2=4
    (["GCG"], "alpha", 7.0, -2.0),
    (["INS"], "beta", 7.0, -2.0),
    (["SST"], "delta", 7.0, -2.0),
    (["PPY"], "gamma", 7.0, -2.0),
    (["PRSS1", "CELA3A", "CPA1", "CTRB2", "PNLIP", "CLPS", "CPB1", "CELA2A"],
     "acinar", 4.0, 2.0),
]
CLASS_SCALE = {"acinar": 0.4, "alpha": 0.7, "beta": 0.7, "delta": 0.7, "gamma": 0.7}

SCALE = 4.0         # logit scale for own-marker mean
ENDO_W = 0.0
BIAS = {"alpha": 0.1, "beta": 0.1, "delta": 0.0, "gamma": 0.0,
        "acinar": 0.5, "ductal": 1.0, "endothelial": 1.0, "stellate": 1.0}


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    C, G = len(classes), len(features)

    # normalised marker vectors per class
    vec = {}
    for c in classes:
        v = np.zeros(G)
        tot = 0.0
        for g, w in MARKERS[c].items():
            if g in idx:
                v[idx[g]] += w
                tot += w
        vec[c] = v / tot
    endo = np.zeros(G)
    tot = 0.0
    for g, w in ENDOCRINE.items():
        if g in idx:
            endo[idx[g]] += w
            tot += w
    endo /= tot

    W0 = np.zeros((C, G))
    for k, c in enumerate(classes):
        W0[k] += SCALE * CLASS_SCALE.get(c, 1.0) * vec[c]
        if c in ("alpha", "beta", "delta", "gamma"):
            W0[k] += SCALE * ENDO_W * endo
    b = np.array([BIAS[c] for c in classes], dtype=float)

    # Hidden layer: thresholded detectors.  Ambient (soup) mRNA of the most abundant
    # transcripts (hormones, digestive enzymes) reaches every droplet at low-moderate
    # levels; only cells that truly make them exceed the threshold, so the ReLU adds
    # nothing for ambient levels.  Each unit reads the weighted mean of its genes.
    H = len(GATES)
    W1 = np.zeros((H, G))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for j, (genes, c, thr, w) in enumerate(GATES):
        present = [g for g in genes if g in idx]
        for g in present:
            W1[j, idx[g]] = 1.0 / len(present)
        b1[j] = -thr
        W2[classes.index(c), j] = w
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
